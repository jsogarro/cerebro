"""Unit tests for proof_bundle verdict rules, parsers, and receipt evaluators."""

from __future__ import annotations

import base64
import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from scripts import proof_bundle as pb


def _b64_json(obj: Any) -> str:
    return base64.b64encode(json.dumps(obj).encode("utf-8")).decode("ascii")


def _write_junit(path: Path, cases: list[dict[str, str]]) -> Path:
    failures = sum(1 for c in cases if c["outcome"] == "failed")
    errors = sum(1 for c in cases if c["outcome"] == "error")
    skipped = sum(
        1 for c in cases if c["outcome"] in {"skipped", "xfailed", "xpassed_skip"}
    )
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<testsuites>",
        f'  <testsuite name="pytest" tests="{len(cases)}" errors="{errors}" failures="{failures}" skipped="{skipped}" time="1.0">',
    ]
    for case in cases:
        cls = case["classname"]
        name = case["name"]
        outcome = case["outcome"]
        if outcome == "passed":
            lines.append(f'    <testcase classname="{cls}" name="{name}" time="0.1"/>')
        elif outcome == "failed":
            lines.append(
                f'    <testcase classname="{cls}" name="{name}" time="0.1">'
                f'<failure message="boom">trace</failure></testcase>'
            )
        elif outcome == "error":
            lines.append(
                f'    <testcase classname="{cls}" name="{name}" time="0.1">'
                f'<error message="err">trace</error></testcase>'
            )
        elif outcome == "skipped":
            lines.append(
                f'    <testcase classname="{cls}" name="{name}" time="0.1">'
                f'<skipped type="pytest.skip" message="skip"/>'
                f"</testcase>"
            )
        elif outcome == "xfailed":
            lines.append(
                f'    <testcase classname="{cls}" name="{name}" time="0.1">'
                f'<skipped type="pytest.xfail" message="known defect"/>'
                f"</testcase>"
            )
        elif outcome == "xpassed":
            lines.append(
                f'    <testcase classname="{cls}" name="{name}" time="0.1">'
                f'<failure message="[XPASS(strict)] unexpected pass"/>'
                f"</testcase>"
            )
    lines.append("  </testsuite>")
    lines.append("</testsuites>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _green_python_cases() -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    # Keep an auth case at index 0 and journey cases starting at index 1 so existing
    # tests indexing cases[0] (non-journey) and cases[2] (journey) target the right kinds.
    auth_identities = list(pb.OFFLINE_SUBSYSTEM_SPECS[0].pytest_matchers)
    ordered_identities = [auth_identities[0]]
    for spec in pb.OFFLINE_SUBSYSTEM_SPECS[1:]:
        ordered_identities.extend(spec.pytest_matchers)
    ordered_identities.extend(auth_identities[1:])

    for identity in ordered_identities:
        prefix = identity.split("[", 1)[0]
        classname = prefix.rsplit(".", 1)[0]
        name = identity[len(classname) + 1 :]
        cases.append({"classname": classname, "name": name, "outcome": "passed"})
    return cases


def _green_playwright_payload(
    *,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    overrides = overrides or {}
    specs: list[dict[str, Any]] = []
    for title in pb.EXPECTED_PLAYWRIGHT_IDENTITIES:
        ov = overrides.get(title, {})
        test_status = ov.get("test_status", "expected")
        result_status = ov.get("result_status", "passed")
        if "attachments" in ov:
            attachments = ov["attachments"]
        elif title == pb.API_ONLY_IDENTITY:
            attachments = [
                {
                    "name": "http-receipt",
                    "contentType": "application/json",
                    "body": _b64_json(
                        {"method": "GET", "path": "/health", "status": 200}
                    ),
                }
            ]
        elif title == pb.PRICED_PROVIDER_IDENTITY:
            attachments = []
        else:
            expected_http = [
                failure.replace(
                    pb.RUN_ID_PLACEHOLDER, "602bdbca-ff1b-4743-9481-3ae6605752d7"
                )
                for failure in pb.EXPECTED_HTTP_FAILURES.get(title, [])
            ]
            attachments = [
                {
                    "name": "runtime-evidence",
                    "contentType": "application/json",
                    "body": _b64_json(
                        {
                            "consoleErrors": [],
                            "pageErrors": [],
                            "requestFailures": [],
                            "unexpectedHttpFailures": [],
                            "expectedHttpFailures": expected_http,
                        }
                    ),
                }
            ]
        specs.append(
            {
                "title": title,
                "ok": test_status == "expected",
                "tests": [
                    {
                        "expectedStatus": "passed",
                        "status": test_status,
                        "results": [
                            {
                                "status": result_status,
                                "attachments": attachments,
                            }
                        ],
                    }
                ],
            }
        )
    return {
        "suites": [
            {
                "title": "real-backend",
                "file": "real.spec.ts",
                "specs": specs,
            }
        ]
    }


def _write_playwright_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _green_offline_manifest(
    tmp_path: Path,
    *,
    python_cases: list[dict[str, str]] | None = None,
    pw_overrides: dict[str, dict[str, Any]] | None = None,
    receipt_overrides: dict[str, dict[str, str]] | None = None,
    phases: dict[str, dict[str, Any]] | None = None,
    git_dirty: bool = False,
) -> dict[str, Any]:
    junit = pb.parse_junit(
        _write_junit(
            tmp_path / "junit.xml",
            python_cases if python_cases is not None else _green_python_cases(),
        )
    )
    pw = pb.parse_playwright_json(
        _write_playwright_json(
            tmp_path / "pw.json", _green_playwright_payload(overrides=pw_overrides)
        )
    )
    receipts: dict[str, dict[str, str]] = {
        name: {"status": "pass", "detail": "ok"}
        for name in pb.REQUIRED["offline"].receipts
    }
    receipts["browser_runtime"] = pb.browser_runtime_receipt(pw).to_dict()
    if receipt_overrides:
        receipts.update(receipt_overrides)

    default_phases = {
        phase: {"exit_code": 0, "timed_out": False}
        for phase in pb.REQUIRED["offline"].phases
    }
    if phases is not None:
        default_phases = phases

    return {
        "schema_version": 2,
        "tier": "offline",
        "git_sha": "a" * 40,
        "git_dirty": git_dirty,
        "alembic_head": {
            "expected": ["d4e9f2a7c1b8"],
            "database": ["d4e9f2a7c1b8"],
            "match": True,
        },
        "phases": default_phases,
        "tests": {
            "python": junit.to_manifest_dict(),
            "playwright": pw.to_manifest_dict(),
        },
        "subsystems": pb.classify_subsystems(junit, pw, tier="offline"),
        "receipts": receipts,
        "sanitization": {
            "needles": 5,
            "redactions": 2,
            "withheld": [],
            "scan": "clean",
        },
    }


def _populate_sanitized_browser_tree(
    sanitized_dir: Path,
    *,
    missing_screenshot: str | None = None,
    extra_trace: str | None = None,
    omit_must_publish_trace: str | None = None,
) -> list[str]:
    shots_dir = sanitized_dir / "playwright" / "screenshots"
    traces_dir = sanitized_dir / "playwright" / "traces"
    shots_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    valid_png = _valid_png_bytes()
    for shot_name in pb.EXPECTED_SCREENSHOTS:
        if shot_name == missing_screenshot:
            continue
        (shots_dir / shot_name).write_bytes(valid_png)

    withheld: list[str] = []
    for title in pb.MUST_PUBLISH_TRACE_IDENTITIES:
        slug = pb.TRACE_SLUG_BY_TITLE[title]
        if title == omit_must_publish_trace:
            withheld.append(f"playwright/traces/{slug}: auth_sequence")
            continue
        (traces_dir / slug).write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    for title in pb.AUTH_SEQUENCE_IDENTITIES:
        slug = pb.TRACE_SLUG_BY_TITLE[title]
        if title == extra_trace:
            (traces_dir / slug).write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        else:
            withheld.append(f"playwright/traces/{slug}: auth_sequence")

    return withheld


def test_all_green_inputs_yield_pass(tmp_path: Path) -> None:
    manifest = _green_offline_manifest(tmp_path)
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "pass", failures
    assert failures == []


def test_a_failed_test_fails_the_verdict(tmp_path: Path) -> None:
    cases = _green_python_cases()
    cases[0] = {**cases[0], "outcome": "failed"}
    manifest = _green_offline_manifest(tmp_path, python_cases=cases)
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("failed" in f.lower() for f in failures)


def test_an_xfailed_journey_fails_the_verdict(tmp_path: Path) -> None:
    cases = _green_python_cases()
    cases[2] = {**cases[2], "outcome": "xfailed"}
    manifest = _green_offline_manifest(tmp_path, python_cases=cases)
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("xfail" in f.lower() for f in failures)


def test_an_xpassed_journey_fails_the_verdict(tmp_path: Path) -> None:
    cases = _green_python_cases()
    cases[2] = {**cases[2], "outcome": "xpassed"}
    manifest = _green_offline_manifest(tmp_path, python_cases=cases)
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("xpass" in f.lower() for f in failures)


def test_a_skipped_journey_fails_the_verdict(tmp_path: Path) -> None:
    cases = _green_python_cases()
    cases[2] = {**cases[2], "outcome": "skipped"}
    manifest = _green_offline_manifest(tmp_path, python_cases=cases)
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("skipped" in f.lower() for f in failures)


def test_missing_subsystem_fails_the_verdict(tmp_path: Path) -> None:
    cases = [c for c in _green_python_cases() if "test_j15_mcp" not in c["classname"]]
    manifest = _green_offline_manifest(tmp_path, python_cases=cases)
    mcp_entry = next(s for s in manifest["subsystems"] if s["id"] == "mcp")
    assert mcp_entry["status"] == "missing"
    assert mcp_entry["passed"] == 0
    assert mcp_entry["expected"] >= 1
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("mcp" in f for f in failures)


def test_missing_junit_is_missing_not_zero(tmp_path: Path) -> None:
    missing = pb.parse_junit(tmp_path / "does-not-exist.xml")
    assert missing.status == "missing"
    assert missing.to_manifest_dict()["status"] == "missing"
    manifest = _green_offline_manifest(tmp_path)
    manifest["tests"]["python"] = missing.to_manifest_dict()
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("junit" in f.lower() or "python" in f.lower() for f in failures)


def test_a_skipped_browser_spec_fails_the_verdict(tmp_path: Path) -> None:
    title = "the seeded spend row is shown with its run and amount"
    manifest = _green_offline_manifest(
        tmp_path,
        pw_overrides={title: {"test_status": "skipped", "result_status": "skipped"}},
    )
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any(title in f or "skipped" in f.lower() for f in failures)


def test_a_flaky_browser_test_fails_the_verdict(tmp_path: Path) -> None:
    title = "a stored entry is listed and filtered"
    manifest = _green_offline_manifest(
        tmp_path,
        pw_overrides={title: {"test_status": "flaky", "result_status": "passed"}},
    )
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("flaky" in f.lower() or title in f for f in failures)


def test_a_page_driven_test_without_runtime_evidence_fails(tmp_path: Path) -> None:
    title = "the seeded spend row is shown with its run and amount"
    pw = pb.parse_playwright_json(
        _write_playwright_json(
            tmp_path / "pw.json",
            _green_playwright_payload(overrides={title: {"attachments": []}}),
        )
    )
    receipt = pb.browser_runtime_receipt(pw)
    assert receipt.status == "fail"
    assert title in receipt.detail


def test_unexpected_console_error_fails_browser_runtime(tmp_path: Path) -> None:
    title = "a stored entry is listed and filtered"
    pw = pb.parse_playwright_json(
        _write_playwright_json(
            tmp_path / "pw.json",
            _green_playwright_payload(
                overrides={
                    title: {
                        "attachments": [
                            {
                                "name": "runtime-evidence",
                                "contentType": "application/json",
                                "body": _b64_json(
                                    {
                                        "consoleErrors": ["Uncaught TypeError"],
                                        "pageErrors": [],
                                        "requestFailures": [],
                                        "unexpectedHttpFailures": [],
                                        "expectedHttpFailures": [],
                                    }
                                ),
                            }
                        ]
                    }
                }
            ),
        )
    )
    receipt = pb.browser_runtime_receipt(pw)
    assert receipt.status == "fail"
    assert "consoleErrors" in receipt.detail or title in receipt.detail


def test_the_api_only_health_test_passes_with_an_http_receipt_and_no_runtime_evidence(
    tmp_path: Path,
) -> None:
    manifest = _green_offline_manifest(tmp_path)
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "pass", failures

    pw_503 = pb.parse_playwright_json(
        _write_playwright_json(
            tmp_path / "pw_503.json",
            _green_playwright_payload(
                overrides={
                    pb.API_ONLY_IDENTITY: {
                        "attachments": [
                            {
                                "name": "http-receipt",
                                "contentType": "application/json",
                                "body": _b64_json(
                                    {"method": "GET", "path": "/health", "status": 503}
                                ),
                            }
                        ]
                    }
                }
            ),
        )
    )
    assert pb.browser_runtime_receipt(pw_503).status == "fail"

    pw_none = pb.parse_playwright_json(
        _write_playwright_json(
            tmp_path / "pw_none.json",
            _green_playwright_payload(
                overrides={pb.API_ONLY_IDENTITY: {"attachments": []}}
            ),
        )
    )
    assert pb.browser_runtime_receipt(pw_none).status == "fail"


def test_the_priced_provider_identity_must_pass_without_runtime_evidence(
    tmp_path: Path,
) -> None:
    manifest_ok = _green_offline_manifest(tmp_path)
    assert manifest_ok["receipts"]["browser_runtime"]["status"] == "pass"
    verdict_ok, failures_ok = pb.decide(manifest_ok, pb.REQUIRED["offline"])
    assert verdict_ok == "pass", failures_ok

    for bad_status in ("skipped", "unexpected"):
        manifest_bad = _green_offline_manifest(
            tmp_path,
            pw_overrides={
                pb.PRICED_PROVIDER_IDENTITY: {
                    "test_status": bad_status,
                    "result_status": "skipped" if bad_status == "skipped" else "failed",
                }
            },
        )
        spend_sub = next(
            s for s in manifest_bad["subsystems"] if s["id"] == "spend_cap_costs"
        )
        assert spend_sub["passed"] == spend_sub["expected"] - 1
        assert spend_sub["status"] != "pass"
        verdict_bad, _ = pb.decide(manifest_bad, pb.REQUIRED["offline"])
        assert verdict_bad == "fail"


def test_an_expected_http_failure_list_that_differs_from_the_registered_one_fails(
    tmp_path: Path,
) -> None:
    clean_title = "password sign-in lands on the workflow catalogue"
    pw_extra = pb.parse_playwright_json(
        _write_playwright_json(
            tmp_path / "pw_extra.json",
            _green_playwright_payload(
                overrides={
                    clean_title: {
                        "attachments": [
                            {
                                "name": "runtime-evidence",
                                "contentType": "application/json",
                                "body": _b64_json(
                                    {
                                        "consoleErrors": [],
                                        "pageErrors": [],
                                        "requestFailures": [],
                                        "unexpectedHttpFailures": [],
                                        "expectedHttpFailures": [
                                            "POST /api/v1/auth/login — 401"
                                        ],
                                    }
                                ),
                            }
                        ]
                    }
                }
            ),
        )
    )
    assert pb.browser_runtime_receipt(pw_extra).status == "fail"

    wrong_pw_title = "a wrong password shows an error and stores no token"
    pw_missing = pb.parse_playwright_json(
        _write_playwright_json(
            tmp_path / "pw_missing.json",
            _green_playwright_payload(
                overrides={
                    wrong_pw_title: {
                        "attachments": [
                            {
                                "name": "runtime-evidence",
                                "contentType": "application/json",
                                "body": _b64_json(
                                    {
                                        "consoleErrors": [],
                                        "pageErrors": [],
                                        "requestFailures": [],
                                        "unexpectedHttpFailures": [],
                                        "expectedHttpFailures": [],
                                    }
                                ),
                            }
                        ]
                    }
                }
            ),
        )
    )
    assert pb.browser_runtime_receipt(pw_missing).status == "fail"


def test_a_missing_expected_screenshot_fails_browser_artifacts(tmp_path: Path) -> None:
    sanitized = tmp_path / "sanitized"
    withheld = _populate_sanitized_browser_tree(
        sanitized, missing_screenshot="costs.png"
    )
    receipt = pb.browser_artifacts_receipt(
        sanitized, withheld, opener_fn=lambda _paths: (True, "ok")
    )
    assert receipt.status == "fail"
    assert "costs.png" in receipt.detail


def test_a_must_publish_trace_that_is_withheld_fails_browser_artifacts(
    tmp_path: Path,
) -> None:
    sanitized = tmp_path / "sanitized"
    withheld = _populate_sanitized_browser_tree(
        sanitized,
        omit_must_publish_trace="the seeded spend row is shown with its run and amount",
    )
    receipt = pb.browser_artifacts_receipt(
        sanitized, withheld, opener_fn=lambda _paths: (True, "ok")
    )
    assert receipt.status == "fail"


def test_a_published_trace_for_an_auth_identity_fails_browser_artifacts(
    tmp_path: Path,
) -> None:
    sanitized = tmp_path / "sanitized"
    withheld = _populate_sanitized_browser_tree(
        sanitized,
        extra_trace="password sign-in lands on the workflow catalogue",
    )
    receipt = pb.browser_artifacts_receipt(
        sanitized, withheld, opener_fn=lambda _paths: (True, "ok")
    )
    assert receipt.status == "fail"


def test_a_trace_that_does_not_open_fails_browser_artifacts(tmp_path: Path) -> None:
    sanitized = tmp_path / "sanitized"
    withheld = _populate_sanitized_browser_tree(sanitized)
    receipt = pb.browser_artifacts_receipt(
        sanitized,
        withheld,
        opener_fn=lambda paths: (False, f"trace viewer failed to load {paths[0].name}"),
    )
    assert receipt.status == "fail"
    assert "failed to load" in receipt.detail


def test_an_opener_that_cannot_run_fails_browser_artifacts(tmp_path: Path) -> None:
    sanitized = tmp_path / "sanitized"
    withheld = _populate_sanitized_browser_tree(sanitized)

    def _boom(_paths: Any) -> tuple[bool, str]:
        raise FileNotFoundError("node not found")

    receipt = pb.browser_artifacts_receipt(sanitized, withheld, opener_fn=_boom)
    assert receipt.status == "fail"
    assert "node not found" in receipt.detail


def test_live_readiness_accepts_a_disabled_grammar_check() -> None:
    body = {
        "checks": {
            "database": "ok",
            "redis": "ok",
            "audit_logger": "ok",
            "jwt_keys": "ok",
            "snapshot_store": "ok",
            "qdrant": "ok",
            "grammar": "disabled",
        }
    }
    receipt = pb.ready_receipt(body, tier="live")
    assert receipt.status == "pass", receipt.detail


def test_offline_readiness_rejects_a_disabled_grammar_check() -> None:
    body = {
        "checks": {
            "database": "ok",
            "redis": "ok",
            "audit_logger": "ok",
            "jwt_keys": "ok",
            "snapshot_store": "ok",
            "qdrant": "ok",
            "grammar": "disabled",
        }
    }
    receipt = pb.ready_receipt(body, tier="offline")
    assert receipt.status == "fail"
    assert "grammar" in receipt.detail


def test_citation_with_unavailable_snapshot_fails() -> None:
    report = {
        "citation_binding": "run_bound",
        "citations": [
            {
                "evidence_id": "ev-1",
                "evidence_sha256": "a" * 64,
                "locator": "char:0-10",
                "in_text": "(Smith, 2024)",
            }
        ],
    }
    excerpts = {
        "ev-1": {
            "evidence_id": "ev-1",
            "availability": "unavailable",
            "content_sha256": "a" * 64,
            "locator": "char:0-10",
        }
    }
    receipt = pb.verify_citations(report, excerpts, "<p>Claim (Smith, 2024).</p>")
    assert receipt.status == "fail"
    assert "unavailable" in receipt.detail


def test_citation_with_a_wrong_digest_fails() -> None:
    report = {
        "citation_binding": "run_bound",
        "citations": [
            {
                "evidence_id": "ev-1",
                "evidence_sha256": "a" * 64,
                "locator": "char:0-10",
                "in_text": "(Smith, 2024)",
            }
        ],
    }
    excerpts = {
        "ev-1": {
            "evidence_id": "ev-1",
            "availability": "available",
            "content_sha256": "b" * 64,
            "locator": "char:0-10",
        }
    }
    receipt = pb.verify_citations(report, excerpts, "<p>Claim (Smith, 2024).</p>")
    assert receipt.status == "fail"
    assert "digest" in receipt.detail.lower() or "sha256" in receipt.detail.lower()


def test_citation_naming_unknown_evidence_fails() -> None:
    report = {
        "citation_binding": "run_bound",
        "citations": [
            {
                "evidence_id": "ev-missing",
                "evidence_sha256": "a" * 64,
                "locator": "char:0-10",
                "in_text": "(Smith, 2024)",
            }
        ],
    }
    receipt = pb.verify_citations(report, {}, "<p>Claim (Smith, 2024).</p>")
    assert receipt.status == "fail"
    assert "ev-missing" in receipt.detail


def test_zero_citations_fails() -> None:
    report = {"citation_binding": "run_bound", "citations": []}
    receipt = pb.verify_citations(report, {}, "<p>No citations</p>")
    assert receipt.status == "fail"


def test_a_bypassrls_api_session_fails_the_rls_receipt() -> None:
    identity = {
        "runtime": {
            "current_user": "cerebro_app",
            "rolsuper": False,
            "rolbypassrls": False,
            "backend_pid": 101,
            "client_addr": "172.20.0.5",
        }
    }
    activity_rows = [
        {
            "pid": 101,
            "usename": "cerebro_app",
            "client_addr": "172.20.0.5",
            "rolsuper": False,
            "rolbypassrls": False,
        },
        {
            "pid": 102,
            "usename": "cerebro_app",
            "client_addr": "172.20.0.5",
            "rolsuper": False,
            "rolbypassrls": True,
        },
    ]
    receipt = pb.rls_receipt(
        identity,
        activity_rows,
        {"visible_own": 1, "visible_other": 0, "visible_unset": 0},
    )
    assert receipt.status == "fail"


def test_a_superuser_session_from_another_address_does_not_fail_it() -> None:
    identity = {
        "runtime": {
            "current_user": "cerebro_app",
            "rolsuper": False,
            "rolbypassrls": False,
            "backend_pid": 101,
            "client_addr": "172.20.0.5",
        }
    }
    activity_rows = [
        {
            "pid": 101,
            "usename": "cerebro_app",
            "client_addr": "172.20.0.5",
            "rolsuper": False,
            "rolbypassrls": False,
        },
        {
            "pid": 103,
            "usename": "cerebro_maint",
            "client_addr": "172.20.0.5",
            "rolsuper": False,
            "rolbypassrls": False,
        },
        {
            "pid": 200,
            "usename": "research",
            "client_addr": "172.20.0.1",
            "rolsuper": True,
            "rolbypassrls": True,
        },
    ]
    receipt = pb.rls_receipt(
        identity,
        activity_rows,
        {"visible_own": 1, "visible_other": 0, "visible_unset": 0},
    )
    assert receipt.status == "pass", receipt.detail


def test_identity_pid_absent_from_activity_fails() -> None:
    identity = {
        "runtime": {
            "current_user": "cerebro_app",
            "rolsuper": False,
            "rolbypassrls": False,
            "backend_pid": 999,
            "client_addr": "172.20.0.5",
        }
    }
    activity_rows = [
        {
            "pid": 101,
            "usename": "cerebro_app",
            "client_addr": "172.20.0.5",
            "rolsuper": False,
            "rolbypassrls": False,
        }
    ]
    receipt = pb.rls_receipt(
        identity,
        activity_rows,
        {"visible_own": 1, "visible_other": 0, "visible_unset": 0},
    )
    assert receipt.status == "fail"
    assert "999" in receipt.detail


def test_reachable_external_target_fails_the_egress_receipt() -> None:
    probe = {
        "targets": [
            {
                "name": "cloudflare-dns",
                "host": "1.1.1.1",
                "port": 443,
                "reachable": True,
            },
            {
                "name": "example-com",
                "host": "example.com",
                "port": 443,
                "reachable": False,
            },
            {
                "name": "gemini-api",
                "host": "generativelanguage.googleapis.com",
                "port": 443,
                "reachable": False,
            },
            {
                "name": "languagetool",
                "host": "languagetool-e2e",
                "port": 8010,
                "reachable": True,
            },
            {"name": "otlp-sink", "host": "otlp-sink", "port": 4318, "reachable": True},
        ]
    }
    assert pb.egress_receipt(probe).status == "fail"


def test_unreachable_in_stack_target_fails_it() -> None:
    probe = {
        "targets": [
            {
                "name": "cloudflare-dns",
                "host": "1.1.1.1",
                "port": 443,
                "reachable": False,
            },
            {
                "name": "example-com",
                "host": "example.com",
                "port": 443,
                "reachable": False,
            },
            {
                "name": "gemini-api",
                "host": "generativelanguage.googleapis.com",
                "port": 443,
                "reachable": False,
            },
            {
                "name": "languagetool",
                "host": "languagetool-e2e",
                "port": 8010,
                "reachable": False,
            },
            {"name": "otlp-sink", "host": "otlp-sink", "port": 4318, "reachable": True},
        ]
    }
    assert pb.egress_receipt(probe).status == "fail"


def test_alembic_mismatch_fails() -> None:
    receipt = pb.alembic_receipt(["d4e9f2a7c1b8"], ["000000000000"])
    assert receipt.status == "fail"
    ok = pb.alembic_receipt(["d4e9f2a7c1b8"], ["d4e9f2a7c1b8"])
    assert ok.status == "pass"


def test_a_phase_with_no_exit_code_fails(tmp_path: Path) -> None:
    manifest = _green_offline_manifest(tmp_path)
    del manifest["phases"]["python_e2e"]
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("python_e2e" in f for f in failures)


def test_a_timed_out_phase_fails(tmp_path: Path) -> None:
    manifest = _green_offline_manifest(tmp_path)
    manifest["phases"]["playwright"] = {"exit_code": 124, "timed_out": True}
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("playwright" in f for f in failures)


def test_live_tier_requires_only_its_own_receipts() -> None:
    live_manifest: dict[str, Any] = {
        "schema_version": 2,
        "tier": "live",
        "git_sha": "b" * 40,
        "git_dirty": False,
        "alembic_head": {"expected": [], "database": [], "match": True},
        "phases": {
            phase: {"exit_code": 0, "timed_out": False}
            for phase in pb.REQUIRED["live"].phases
        },
        "tests": {
            "python": {
                "status": "ok",
                "total": 2,
                "passed": 2,
                "failed": 0,
                "errors": 0,
                "skipped": 0,
                "xfailed": 0,
                "xpassed": 0,
                "journey_skipped": 0,
                "journey_xfailed": 0,
                "journey_xpassed": 0,
            },
            "playwright": {"status": "not_required"},
        },
        "subsystems": [],
        "receipts": {
            name: {"status": "pass", "detail": "ok"}
            for name in pb.REQUIRED["live"].receipts
        },
        "sanitization": {
            "needles": 2,
            "redactions": 1,
            "withheld": [],
            "scan": "clean",
        },
    }
    verdict_live, failures_live = pb.decide(live_manifest, pb.REQUIRED["live"])
    assert verdict_live == "pass", failures_live

    verdict_offline, failures_offline = pb.decide(live_manifest, pb.REQUIRED["offline"])
    assert verdict_offline == "fail"
    assert failures_offline


def test_dirty_tree_fails_when_clean_tree_is_expected(tmp_path: Path) -> None:
    manifest = _green_offline_manifest(tmp_path, git_dirty=True)
    verdict_relaxed, _ = pb.decide(
        manifest, pb.REQUIRED["offline"], expect_clean_tree=False
    )
    assert verdict_relaxed == "pass"

    verdict_strict, failures = pb.decide(
        manifest, pb.REQUIRED["offline"], expect_clean_tree=True
    )
    assert verdict_strict == "fail"
    assert any("dirty" in f.lower() for f in failures)


def test_summary_lists_every_required_item_and_the_zero_xfail_line(
    tmp_path: Path,
) -> None:
    manifest = _green_offline_manifest(tmp_path)
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    manifest["verdict"] = verdict
    manifest["failures"] = failures

    summary = pb.render_summary(manifest)
    for sub in pb.REQUIRED["offline"].subsystems:
        assert sub in summary, f"missing subsystem {sub} in SUMMARY.md"
    for receipt_name in pb.REQUIRED["offline"].receipts:
        assert receipt_name in summary, f"missing receipt {receipt_name} in SUMMARY.md"
    assert "0 xfailed" in summary.lower() or "xfailed: 0" in summary.lower()


def _valid_png_bytes() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (2, 2), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_a_truncated_screenshot_fails_browser_artifacts(tmp_path: Path) -> None:
    sanitized = tmp_path / "sanitized"
    withheld = _populate_sanitized_browser_tree(sanitized)
    shots_dir = sanitized / "playwright" / "screenshots"
    valid_png = _valid_png_bytes()
    for shot_name in pb.EXPECTED_SCREENSHOTS:
        (shots_dir / shot_name).write_bytes(valid_png)
    (shots_dir / "costs.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    receipt = pb.browser_artifacts_receipt(
        sanitized, withheld, opener_fn=lambda _paths: (True, "ok")
    )
    assert receipt.status == "fail"
    assert "costs.png" in receipt.detail


def test_missing_or_incomplete_rls_probe_fails_the_rls_receipt() -> None:
    identity = {
        "runtime": {
            "current_user": "cerebro_app",
            "rolsuper": False,
            "rolbypassrls": False,
            "backend_pid": 101,
            "client_addr": "172.20.0.5",
        }
    }
    activity_rows = [
        {
            "pid": 101,
            "usename": "cerebro_app",
            "client_addr": "172.20.0.5",
            "rolsuper": False,
            "rolbypassrls": False,
        }
    ]
    assert pb.rls_receipt(identity, activity_rows).status == "fail"
    assert (
        pb.rls_receipt(
            identity, activity_rows, {"visible_own": 1, "visible_other": 0}
        ).status
        == "fail"
    )
    assert (
        pb.rls_receipt(
            identity, activity_rows, {"visible_own": 1, "visible_unset": 0}
        ).status
        == "fail"
    )
    assert (
        pb.rls_receipt(
            identity, activity_rows, {"visible_other": 0, "visible_unset": 0}
        ).status
        == "fail"
    )
    assert (
        pb.rls_receipt(
            identity,
            activity_rows,
            {"visible_own": True, "visible_other": False, "visible_unset": False},
        ).status
        == "fail"
    )
    assert (
        pb.rls_receipt(
            identity,
            activity_rows,
            {"visible_own": 1, "visible_other": 0, "visible_unset": 0},
        ).status
        == "pass"
    )


def test_empty_costs_and_unbound_run_snapshots_fail(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    snaps = staging / "snapshots"
    otel = staging / "otel"
    snaps.mkdir(parents=True)
    otel.mkdir(parents=True)
    (otel / "summary.json").write_text(
        json.dumps({"run_id": "run-123", "span_count": 2}), encoding="utf-8"
    )

    # Empty costs snapshot must fail
    (snaps / "costs.json").write_text("{}", encoding="utf-8")
    (snaps / "run-run-123.json").write_text(
        json.dumps({"status": "succeeded"}), encoding="utf-8"
    )
    res_empty = pb._costs_and_run_receipts(staging)
    assert res_empty["costs"]["status"] == "fail"
    assert res_empty["run"]["status"] == "fail"

    # Missing http_status on costs must fail
    (snaps / "costs.json").write_text(
        json.dumps({"daily_budget_limit_usd": "10.00"}), encoding="utf-8"
    )
    # Run with mismatched run_id against bundle run_id must fail
    (snaps / "run-run-123.json").write_text(
        json.dumps({"http_status": 200, "run_id": "run-other", "status": "succeeded"}),
        encoding="utf-8",
    )
    res_mismatch = pb._costs_and_run_receipts(staging)
    assert res_mismatch["costs"]["status"] == "fail"
    assert res_mismatch["run"]["status"] == "fail"

    # Run snapshot bound to different run_id than otel summary must fail
    (snaps / "run-run-123.json").unlink()
    (snaps / "run-run-999.json").write_text(
        json.dumps({"http_status": 200, "run_id": "run-999", "status": "succeeded"}),
        encoding="utf-8",
    )
    res_wrong_bundle = pb._costs_and_run_receipts(staging)
    assert res_wrong_bundle["run"]["status"] == "fail"


def test_citations_fail_when_published_report_is_missing_or_disagrees(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from tests.unit.test_proof_bundle_packaging import _build_green_staging

    monkeypatch.setattr(pb, "_git_info_from_repo", lambda: ("c" * 40, False))

    # 1. Missing research-brief.json must fail citations through finalization
    staging_miss, publish_miss = _build_green_staging(tmp_path / "missing")
    (staging_miss / "report" / "research-brief.json").unlink()
    rc_miss = pb.finalize(
        staging_miss, publish_miss, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc_miss == 1
    manifest_miss = json.loads(
        (publish_miss / "bundle" / "verification-manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest_miss["receipts"]["citations"]["status"] == "missing"

    # 2. Two individually valid but different reports must fail specifically for disagreement
    staging_dis, publish_dis = _build_green_staging(tmp_path / "disagree")
    digest_a = "1" * 64
    digest_b = "2" * 64
    report_a = {
        "id": "rep-a",
        "citation_binding": "run_bound",
        "citations": [
            {
                "evidence_id": "ev-1",
                "evidence_sha256": digest_a,
                "locator": "char:0-10",
                "in_text": "(Fixture A, 2026)",
            }
        ],
    }
    report_b = {
        "id": "rep-b",
        "citation_binding": "run_bound",
        "citations": [
            {
                "evidence_id": "ev-2",
                "evidence_sha256": digest_b,
                "locator": "char:10-20",
                "in_text": "(Fixture B, 2026)",
            }
        ],
    }
    excerpts = {
        "ev-1": {
            "evidence_id": "ev-1",
            "availability": "available",
            "content_sha256": digest_a,
            "locator": "char:0-10",
        },
        "ev-2": {
            "evidence_id": "ev-2",
            "availability": "available",
            "content_sha256": digest_b,
            "locator": "char:10-20",
        },
    }
    html = "<p>Claim A (Fixture A, 2026) and Claim B (Fixture B, 2026).</p>"
    assert pb.verify_citations(report_a, excerpts, html).status == "pass"
    assert pb.verify_citations(report_b, excerpts, html).status == "pass"

    report_dir = staging_dis / "report"
    (report_dir / "research-brief.html").write_text(html, encoding="utf-8")
    (report_dir / "research-brief.json").write_text(
        json.dumps(report_b), encoding="utf-8"
    )
    (report_dir / "citation-digest-verification.json").write_text(
        json.dumps({"report": report_a, "excerpts": excerpts}), encoding="utf-8"
    )
    rc_dis = pb.finalize(
        staging_dis, publish_dis, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc_dis == 1
    manifest_dis = json.loads(
        (publish_dis / "bundle" / "verification-manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest_dis["receipts"]["citations"]["status"] == "fail"
    assert "disagrees" in manifest_dis["receipts"]["citations"]["detail"]

    # 3. Sanitized report is re-checked during finalization (staging valid, sanitized HTML breaks in_text)
    staging_san, publish_san = _build_green_staging(tmp_path / "sanitized_check")
    san_report_dir = staging_san / "report"
    (san_report_dir / "research-brief.html").write_text(
        "<html><body><p>Supported claim (Fixture, 2026)</p></body></html>",
        encoding="utf-8",
    )
    assert pb._evaluate_citations_from_dir(san_report_dir).status == "pass"
    # Needle spans the closing tag so only the sanitized HTML loses the citation in_text.
    with (staging_san / "needles" / "python.txt").open("a", encoding="utf-8") as fh:
        fh.write("2026)</p>\n")
    rc_san = pb.finalize(
        staging_san, publish_san, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc_san == 1
    manifest_san = json.loads(
        (publish_san / "bundle" / "verification-manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest_san["receipts"]["citations"]["status"] == "fail"
    assert "absent from HTML" in manifest_san["receipts"]["citations"]["detail"]


def test_partial_junit_results_for_a_multi_test_subsystem_fail(tmp_path: Path) -> None:
    cases = [
        {
            "classname": "tests.e2e.journeys.test_j3_crash_restart",
            "name": "test_interrupted_run_restarts_as_a_linked_new_run",
            "outcome": "passed",
        }
    ]
    junit = pb.parse_junit(_write_junit(tmp_path / "partial.xml", cases))
    pw = pb.PlaywrightReport(status="ok")
    subsystems = pb.classify_subsystems(junit, pw, tier="offline")
    crash = next(s for s in subsystems if s["id"] == "crash_restart")
    assert crash["expected"] == 2
    assert crash["passed"] == 1
    assert crash["status"] == "missing"


def test_live_receipts_reject_status_pass_without_observations(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    live_dir = staging / "live"
    live_dir.mkdir(parents=True)
    for name in ("live_research", "live_critique", "live_spend"):
        (live_dir / f"{name}.json").write_text(
            json.dumps({"status": "pass"}), encoding="utf-8"
        )

    receipts = pb._live_staging_receipts(staging)
    assert receipts["live_research"]["status"] == "fail"
    assert receipts["live_critique"]["status"] == "fail"
    assert receipts["live_spend"]["status"] == "fail"

    # Full valid live receipts must pass
    (live_dir / "live_spend.json").write_text(
        json.dumps(
            {
                "cap_usd": "0.05",
                "daily_budget_limit_usd": "0.05",
                "total_counted_cost_usd": "0.02",
                "total_counted_tokens": 500,
                "known_calls": 6,
                "unknown_calls": 0,
                "open_calls": 0,
                "runs": [
                    {
                        "owner_kind": "research_run",
                        "owner_id": "run-live-1",
                        "call_count": 1,
                        "unknown_call_count": 0,
                        "open_call_count": 0,
                    },
                    {
                        "owner_kind": "document_job",
                        "owner_id": "crit-live-1",
                        "call_count": 5,
                        "unknown_call_count": 0,
                        "open_call_count": 0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "live_research.json").write_text(
        json.dumps(
            {
                "run_id": "run-live-1",
                "workflow_id": "research.single-worker",
                "model": "gemini-2.5-flash",
                "serving_model": "gemini-3.5-flash-lite",
                "status": "succeeded",
                "provider_calls": 1,
                "tokens": 100,
                "cost_usd": "0.005",
                "citation_verified": True,
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "live_critique.json").write_text(
        json.dumps(
            {
                "critique_id": "crit-live-1",
                "model": "gemini-2.5-flash",
                "serving_model": "gemini-3.5-flash-lite",
                "status": "succeeded",
                "provider_calls": 5,
                "tokens": 400,
                "cost_usd": "0.015",
                "findings": 2,
            }
        ),
        encoding="utf-8",
    )
    ok_receipts = pb._live_staging_receipts(staging)
    assert ok_receipts["live_research"]["status"] == "pass", ok_receipts[
        "live_research"
    ]
    assert ok_receipts["live_critique"]["status"] == "pass", ok_receipts[
        "live_critique"
    ]
    assert ok_receipts["live_spend"]["status"] == "pass", ok_receipts["live_spend"]


def test_omitting_one_parametrized_tenant_isolation_route_fails_verdict(
    tmp_path: Path,
) -> None:
    # Build an otherwise complete JUnit report containing all 8 route cases and both admin cases.
    base_cases = [
        c
        for c in _green_python_cases()
        if not c["name"].startswith("test_run_read_route_is_served_and_isolated")
        and not c["name"].startswith(
            "test_a_tenant_user_cannot_read_global_audit_or_alerts"
        )
    ]
    route_ids = (
        "runs",
        "detail",
        "tasks",
        "evidence",
        "evidence-excerpt",
        "artifacts",
        "evaluations",
        "event-history",
    )
    admin_paths = ("/api/v1/admin/alerts", "/api/v1/admin/audit-events")
    j2_cls = "tests.e2e.journeys.test_j2_tenant_isolation"
    base_cases.extend(
        {
            "classname": j2_cls,
            "name": f"test_run_read_route_is_served_and_isolated[{route_id}]",
            "outcome": "passed",
        }
        for route_id in route_ids
        if route_id != "event-history"
    )
    base_cases.extend(
        {
            "classname": j2_cls,
            "name": f"test_a_tenant_user_cannot_read_global_audit_or_alerts[{admin_path}]",
            "outcome": "passed",
        }
        for admin_path in admin_paths
    )

    manifest = _green_offline_manifest(tmp_path / "omit_route", python_cases=base_cases)
    tenant_sub = next(
        s for s in manifest["subsystems"] if s["id"] == "tenant_isolation"
    )
    assert tenant_sub["status"] == "missing", tenant_sub
    assert tenant_sub["passed"] == tenant_sub["expected"] - 1
    verdict, failures = pb.decide(manifest, pb.REQUIRED["offline"])
    assert verdict == "fail"
    assert any("tenant_isolation" in f for f in failures)

    # Also verify omitting one of the two parametrized admin routes fails tenant_isolation.
    admin_omit_cases = [
        c
        for c in base_cases
        if c["name"]
        != "test_a_tenant_user_cannot_read_global_audit_or_alerts[/api/v1/admin/audit-events]"
    ]
    admin_omit_cases.append(
        {
            "classname": j2_cls,
            "name": "test_run_read_route_is_served_and_isolated[event-history]",
            "outcome": "passed",
        }
    )
    manifest2 = _green_offline_manifest(
        tmp_path / "omit_admin", python_cases=admin_omit_cases
    )
    tenant_sub2 = next(
        s for s in manifest2["subsystems"] if s["id"] == "tenant_isolation"
    )
    assert tenant_sub2["status"] == "missing", tenant_sub2
    assert tenant_sub2["passed"] == tenant_sub2["expected"] - 1


def test_live_receipts_require_explicit_research_success_and_spend_corroboration(
    tmp_path: Path,
) -> None:
    base_spend: dict[str, Any] = {
        "cap_usd": "0.05",
        "daily_budget_limit_usd": "0.05",
        "total_counted_cost_usd": "0.02",
        "total_counted_tokens": 500,
        "known_calls": 6,
        "unknown_calls": 0,
        "open_calls": 0,
        "runs": [
            {
                "owner_kind": "research_run",
                "owner_id": "run-live-1",
                "call_count": 1,
                "unknown_call_count": 0,
                "open_call_count": 0,
            },
            {
                "owner_kind": "document_job",
                "owner_id": "crit-live-1",
                "call_count": 5,
                "unknown_call_count": 0,
                "open_call_count": 0,
            },
        ],
    }
    base_research: dict[str, Any] = {
        "run_id": "run-live-1",
        "workflow_id": "research.single-worker",
        "model": "gemini-2.5-flash",
        "serving_model": "gemini-3.5-flash-lite",
        "status": "succeeded",
        "provider_calls": 1,
        "unknown_call_count": 0,
        "open_call_count": 0,
        "tokens": 100,
        "cost_usd": "0.005",
        "citation_verified": True,
    }
    base_critique: dict[str, Any] = {
        "critique_id": "crit-live-1",
        "model": "gemini-2.5-flash",
        "serving_model": "gemini-3.5-flash-lite",
        "status": "succeeded",
        "provider_calls": 5,
        "unknown_call_count": 0,
        "open_call_count": 0,
        "tokens": 400,
        "cost_usd": "0.015",
        "findings": 2,
    }

    # 1. Absent research status must fail
    no_status_research = {k: v for k, v in base_research.items() if k != "status"}
    assert pb.live_research_receipt(no_status_research, base_spend).status == "fail"

    # 2. Missing spend owner for research must fail (no fallback to self-reported counters)
    spend_without_research = {
        **base_spend,
        "runs": [r for r in base_spend["runs"] if r["owner_id"] != "run-live-1"],
    }
    assert (
        pb.live_research_receipt(base_research, spend_without_research).status == "fail"
    )
    assert pb.live_research_receipt(base_research, None).status == "fail"

    # 3. Missing spend owner for critique must fail (no fallback to self-reported counters)
    spend_without_critique = {
        **base_spend,
        "runs": [r for r in base_spend["runs"] if r["owner_id"] != "crit-live-1"],
    }
    assert (
        pb.live_critique_receipt(base_critique, spend_without_critique).status == "fail"
    )
    assert pb.live_critique_receipt(base_critique, None).status == "fail"

    # 4. Spend row missing owner_id must fail live_spend_receipt
    spend_missing_owner_id = {
        **base_spend,
        "runs": [
            {
                "owner_kind": "research_run",
                "call_count": 1,
                "unknown_call_count": 0,
                "open_call_count": 0,
            },
            base_spend["runs"][1],
        ],
    }
    assert pb.live_spend_receipt(spend_missing_owner_id).status == "fail"


def test_viewer_rejection_removes_only_rejected_trace_and_records_withheld(
    tmp_path: Path,
) -> None:
    sanitized = tmp_path / "sanitized"
    withheld = _populate_sanitized_browser_tree(sanitized)
    shots_dir = sanitized / "playwright" / "screenshots"
    valid_png = _valid_png_bytes()
    for shot_name in pb.EXPECTED_SCREENSHOTS:
        (shots_dir / shot_name).write_bytes(valid_png)

    rejected_slug = pb.TRACE_SLUG_BY_TITLE[pb.COSTS_SEEDED_IDENTITY]

    def _reject_costs_only(paths: Any) -> tuple[bool, str]:
        if any(p.name == rejected_slug for p in paths):
            return False, f"corrupt trace {rejected_slug}"
        return True, "ok"

    receipt = pb.browser_artifacts_receipt(
        sanitized, withheld, opener_fn=_reject_costs_only
    )
    assert receipt.status == "fail"
    traces_dir = sanitized / "playwright" / "traces"
    assert not (traces_dir / rejected_slug).exists()
    for title in pb.MUST_PUBLISH_TRACE_IDENTITIES:
        slug = pb.TRACE_SLUG_BY_TITLE[title]
        if slug != rejected_slug:
            assert (traces_dir / slug).is_file()
    assert f"playwright/traces/{rejected_slug}: trace_open_failed" in withheld


def test_live_receipts_require_matching_owner_kind_in_spend_rows() -> None:
    base_spend: dict[str, Any] = {
        "cap_usd": "0.05",
        "daily_budget_limit_usd": "0.05",
        "total_counted_cost_usd": "0.02",
        "total_counted_tokens": 500,
        "known_calls": 6,
        "unknown_calls": 0,
        "open_calls": 0,
        "runs": [
            {
                "owner_kind": "research_run",
                "owner_id": "run-live-1",
                "call_count": 1,
                "unknown_call_count": 0,
                "open_call_count": 0,
            },
            {
                "owner_kind": "document_job",
                "owner_id": "crit-live-1",
                "call_count": 5,
                "unknown_call_count": 0,
                "open_call_count": 0,
            },
        ],
    }
    base_research: dict[str, Any] = {
        "run_id": "run-live-1",
        "workflow_id": "research.single-worker",
        "model": "gemini-2.5-flash",
        "serving_model": "gemini-3.5-flash-lite",
        "status": "succeeded",
        "provider_calls": 1,
        "tokens": 100,
        "cost_usd": "0.005",
        "citation_verified": True,
    }
    base_critique: dict[str, Any] = {
        "critique_id": "crit-live-1",
        "model": "gemini-2.5-flash",
        "serving_model": "gemini-3.5-flash-lite",
        "status": "succeeded",
        "provider_calls": 5,
        "tokens": 400,
        "cost_usd": "0.015",
        "findings": 2,
    }

    assert pb.live_research_receipt(base_research, base_spend).status == "pass"
    assert pb.live_critique_receipt(base_critique, base_spend).status == "pass"
    assert pb.live_spend_receipt(base_spend).status == "pass"

    # Changing only owner_kind on the research spend row must fail live_research_receipt.
    wrong_kind_for_research = {
        **base_spend,
        "runs": [
            {**base_spend["runs"][0], "owner_kind": "document_job"},
            base_spend["runs"][1],
        ],
    }
    assert (
        pb.live_research_receipt(base_research, wrong_kind_for_research).status
        == "fail"
    )

    # Changing only owner_kind on the critique spend row must fail live_critique_receipt.
    wrong_kind_for_critique = {
        **base_spend,
        "runs": [
            base_spend["runs"][0],
            {**base_spend["runs"][1], "owner_kind": "research_run"},
        ],
    }
    assert (
        pb.live_critique_receipt(base_critique, wrong_kind_for_critique).status
        == "fail"
    )

    # Missing owner_kind must fail live_spend_receipt, live_research_receipt, and live_critique_receipt.
    missing_kind_spend = {
        **base_spend,
        "runs": [
            {k: v for k, v in base_spend["runs"][0].items() if k != "owner_kind"},
            {k: v for k, v in base_spend["runs"][1].items() if k != "owner_kind"},
        ],
    }
    assert pb.live_spend_receipt(missing_kind_spend).status == "fail"
    assert pb.live_research_receipt(base_research, missing_kind_spend).status == "fail"
    assert pb.live_critique_receipt(base_critique, missing_kind_spend).status == "fail"

    # Two rows with the same owner_id under different owner_kinds must each corroborate only their own kind.
    shared_id_spend = {
        **base_spend,
        "runs": [
            {
                "owner_kind": "research_run",
                "owner_id": "shared-owner-1",
                "call_count": 1,
                "unknown_call_count": 0,
                "open_call_count": 0,
            },
            {
                "owner_kind": "document_job",
                "owner_id": "shared-owner-1",
                "call_count": 5,
                "unknown_call_count": 0,
                "open_call_count": 0,
            },
        ],
    }
    assert pb.live_spend_receipt(shared_id_spend).status == "pass"
    assert (
        pb.live_research_receipt(
            {**base_research, "run_id": "shared-owner-1"}, shared_id_spend
        ).status
        == "pass"
    )
    assert (
        pb.live_critique_receipt(
            {**base_critique, "critique_id": "shared-owner-1"}, shared_id_spend
        ).status
        == "pass"
    )


def test_redact_text_removes_session_tokens_the_scan_would_reject() -> None:
    # A login response body or app log carries the session JWT and bearer
    # header, which are not registered needles.
    segments = ({"alg": "HS256"}, {"sub": "user-1", "exp": 1})
    jwt = (
        ".".join(
            base64.urlsafe_b64encode(json.dumps(s).encode()).decode().rstrip("=")
            for s in segments
        )
        + ".c2lnbmF0dXJlLXZhbHVl"
    )
    text = json.dumps({"access_token": jwt, "note": f"Bearer {jwt}"})

    redacted, count = pb.redact_text(text, needles=[])

    hits: list[str] = []
    pb._scan_text_blob("body", redacted, [], hits)
    assert hits == []
    assert jwt not in redacted
    assert count >= 2


CI_OTHER_TENANT_RUN_ID = "602bdbca-ff1b-4743-9481-3ae6605752d7"
OTHER_TENANT_TITLE = "another tenant sees no runs and cannot open the run"
TOTP_TITLE = "TOTP sign-in requires and accepts a code"
_OTHER_TENANT_RUN_SUFFIXES = (
    "",
    "/artifacts",
    "/evaluations",
    "/event-history",
    "/evidence",
    "/tasks",
)


def _other_tenant_failures(run_id: str = CI_OTHER_TENANT_RUN_ID) -> list[str]:
    # Every RunDetail query retries twice, so each path is observed three times.
    return [
        f"GET /api/v1/runs/{run_id}{suffix} — 404"
        for suffix in _OTHER_TENANT_RUN_SUFFIXES
        for _ in range(3)
    ]


def _runtime_evidence_override(expected_http: list[str]) -> dict[str, Any]:
    return {
        "attachments": [
            {
                "name": "runtime-evidence",
                "contentType": "application/json",
                "body": _b64_json(
                    {
                        "consoleErrors": [],
                        "pageErrors": [],
                        "requestFailures": [],
                        "unexpectedHttpFailures": [],
                        "expectedHttpFailures": expected_http,
                    }
                ),
            }
        ]
    }


def _browser_runtime_status(tmp_path: Path, overrides: dict[str, Any]) -> pb.Receipt:
    pw = pb.parse_playwright_json(
        _write_playwright_json(
            tmp_path / "pw.json", _green_playwright_payload(overrides=overrides)
        )
    )
    return pb.browser_runtime_receipt(pw)


def test_the_totp_spec_expected_failures_registered_in_the_packager_pass(
    tmp_path: Path,
) -> None:
    receipt = _browser_runtime_status(
        tmp_path,
        {
            TOTP_TITLE: _runtime_evidence_override(
                ["POST /api/v1/auth/login — 401", "POST /api/v1/auth/login — 401"]
            )
        },
    )
    assert receipt.status == "pass", receipt.detail


def test_the_other_tenant_spec_expected_failures_pass_for_whichever_run_it_probed(
    tmp_path: Path,
) -> None:
    for run_id in (CI_OTHER_TENANT_RUN_ID, "11111111-2222-4333-8444-555555555555"):
        receipt = _browser_runtime_status(
            tmp_path,
            {
                OTHER_TENANT_TITLE: _runtime_evidence_override(
                    _other_tenant_failures(run_id)
                )
            },
        )
        assert receipt.status == "pass", receipt.detail


def test_the_other_tenant_expected_failures_must_match_the_registration_exactly(
    tmp_path: Path,
) -> None:
    complete = _other_tenant_failures()
    two_runs = [
        *complete[:-1],
        complete[-1].replace(CI_OTHER_TENANT_RUN_ID, "other-run"),
    ]
    wrong_status = [f.replace("404", "403") for f in complete]
    for observed in (
        complete[:-1],
        complete + complete[-1:],
        two_runs,
        wrong_status,
        [],
    ):
        receipt = _browser_runtime_status(
            tmp_path, {OTHER_TENANT_TITLE: _runtime_evidence_override(observed)}
        )
        assert receipt.status == "fail", observed
        assert OTHER_TENANT_TITLE in receipt.detail


def test_the_totp_spec_cannot_observe_a_different_failure_than_it_registered(
    tmp_path: Path,
) -> None:
    for observed in (
        ["POST /api/v1/auth/login — 401"],
        ["POST /api/v1/auth/login — 401", "POST /api/v1/auth/login — 500"],
        [],
    ):
        receipt = _browser_runtime_status(
            tmp_path, {TOTP_TITLE: _runtime_evidence_override(observed)}
        )
        assert receipt.status == "fail", observed


def test_every_real_spec_screenshot_is_taken_in_its_owner_test() -> None:
    import re

    real_dir = Path(__file__).resolve().parents[2] / "cerebro/web/tests/e2e/real"
    taken: dict[str, str] = {}
    for spec in sorted(real_dir.glob("*.real.spec.ts")):
        source = spec.read_text(encoding="utf-8")
        tests = list(re.finditer(r"\btest\(\s*'([^']+)'", source))
        for i, match in enumerate(tests):
            end = tests[i + 1].start() if i + 1 < len(tests) else len(source)
            for shot in re.finditer(
                r"\bshot\(\s*page,\s*testInfo,\s*'([^']+)'", source[match.end() : end]
            ):
                taken[f"{shot.group(1)}.png"] = match.group(1)

    assert taken == pb.SCREENSHOT_OWNER_BY_NAME


def test_collect_registration_passwords_pass_the_server_rules() -> None:
    from src.auth.password_service import PasswordService

    rules = PasswordService.__new__(PasswordService)
    for _ in range(5000):
        password = pb._collect_password()
        assert not rules._has_sequential_chars(password), password
        assert not rules._has_repeating_chars(password), password


def test_collect_registration_accepts_letter_only_uuid_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.auth.models import RegisterRequest
    from src.auth.password_service import PasswordService

    fixed = uuid.UUID("abcdefab-cdef-4abc-8abc-abcdefabcdef")
    monkeypatch.setattr(pb.uuid, "uuid4", lambda: fixed)
    password = pb._collect_password()
    RegisterRequest(
        email="collector@example.com",
        username="collector",
        password=password,
        confirm_password=password,
        accept_terms=True,
    )
    rules = PasswordService.__new__(PasswordService)
    assert not rules._has_sequential_chars(password)
    assert not rules._has_repeating_chars(password)


def test_a_rejected_collect_registration_is_recorded(tmp_path: Path) -> None:
    import asyncio

    class Rejected:
        status_code = 400

        def json(self) -> dict[str, Any]:
            return {"detail": "Password contains sequential characters"}

    class Client:
        async def post(self, *_: Any, **__: Any) -> Rejected:
            return Rejected()

    (tmp_path / "snapshots").mkdir()
    (tmp_path / "needles").mkdir()

    asyncio.run(pb._collect_register_and_costs(Client(), tmp_path, "pw"))

    costs = json.loads((tmp_path / "snapshots" / "costs.json").read_text())
    assert costs["http_status"] == 400
    assert "register" in costs["error"]
