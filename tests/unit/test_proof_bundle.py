"""Unit tests for proof_bundle verdict rules, parsers, and receipt evaluators."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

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
    return [
        {
            "classname": "tests.e2e.test_auth_e2e.TestAuthE2E",
            "name": "test_complete_auth_happy_path",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j2_tenant_isolation",
            "name": "test_projects_are_invisible_across_organizations",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j2_tenant_isolation",
            "name": "test_application_database_role_is_subject_to_row_level_security",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j1_golden_run",
            "name": "test_workflow_catalogue_is_served",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j1_golden_run",
            "name": "test_live_run_can_be_started",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j1_golden_run",
            "name": "test_run_detail_shows_verifier_rounds",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j1_golden_run",
            "name": "test_claim_verdicts_are_exposed",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j1_golden_run",
            "name": "test_report_is_generated_and_downloadable",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j3_crash_restart",
            "name": "test_interrupted_run_restarts_as_a_linked_new_run",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j4_degraded_dependencies",
            "name": "test_readiness_reports_grammar_checker",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j5_uploads_grammar_critique",
            "name": "test_grammar_findings_have_correct_slices",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j5_uploads_grammar_critique",
            "name": "test_critique_runs_on_a_fixture_model",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j5_uploads_grammar_critique",
            "name": "test_upload_is_usable_as_run_evidence",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j6_security_audit",
            "name": "test_failed_logins_are_audited_and_the_account_is_locked_out",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j7_cli",
            "name": "test_cli_health_reports_the_stack_healthy_and_ready",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j8_spend_cap",
            "name": "test_run_is_refused_at_the_daily_cap_and_ledger_matches",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j9_memory_recall_erasure",
            "name": "test_recall_returns_the_matching_entry_and_only_the_callers",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j10_revision_deletion_fence",
            "name": "test_revision_applies_only_the_accepted_edit",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j11_tabular_correlation",
            "name": "test_spearman_matches_the_closed_form",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j12_online_ab",
            "name": "test_assignment_is_sticky_for_a_subject",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j13_model_catalog_reload",
            "name": "test_a_reload_moves_manager_and_router_to_the_same_new_hash",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j14_otel_spans",
            "name": "test_a_run_exports_workflow_and_agent_spans",
            "outcome": "passed",
        },
        {
            "classname": "tests.e2e.journeys.test_j15_mcp",
            "name": "test_an_initialized_client_lists_the_four_tools",
            "outcome": "passed",
        },
    ]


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
            expected_http = list(pb.EXPECTED_HTTP_FAILURES.get(title, []))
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

    for shot_name in pb.EXPECTED_SCREENSHOTS:
        if shot_name == missing_screenshot:
            continue
        (shots_dir / shot_name).write_bytes(b"\x89PNG\r\n\x1a\n")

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
    receipt = pb.rls_receipt(identity, activity_rows)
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
    receipt = pb.rls_receipt(identity, activity_rows)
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
    receipt = pb.rls_receipt(identity, activity_rows)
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
