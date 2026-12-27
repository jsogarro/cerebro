"""Unit tests for proof_bundle sanitization, packaging, and atomic promotion."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

import pytest

from scripts import proof_bundle as pb
from tests.unit.test_proof_bundle import (
    _b64_json,
    _green_playwright_payload,
    _green_python_cases,
    _write_junit,
    _write_playwright_json,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNTH_PASSWORD = "SynthPass9!UniqueValue"
SYNTH_JWT = ".".join(
    [
        base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}')
        .decode("ascii")
        .rstrip("="),
        base64.urlsafe_b64encode(b'{"sub":"user-123"}').decode("ascii").rstrip("="),
        "sig1234567890",
    ]
)
SYNTH_TOTP_SEED = "JBSWY3DPEHPK3PXP"


@pytest.fixture(autouse=True)
def _stub_git_info(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pb, "_git_info_from_repo", lambda: ("c" * 40, False))


SYNTH_RECOVERY = "RECOV-ABCD-1234-WXYZ"
SYNTH_PAT = "crb_pat_0123456789abcdef0123456789abcdef"
SYNTH_CONTROL_TOKEN = "f" * 48


def _make_trace_zip(path: Path, members: dict[str, bytes | str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def _clean_trace_members(
    extra: dict[str, bytes | str] | None = None,
) -> dict[str, bytes | str]:
    members: dict[str, bytes | str] = {
        "trace.trace": json.dumps(
            {
                "type": "before",
                "callId": "call@1",
                "apiName": "page.goto",
                "params": {"url": "http://127.0.0.1:15173/app/costs"},
            }
        )
        + "\n",
        "trace.network": json.dumps(
            {
                "type": "resource-snapshot",
                "snapshot": {
                    "request": {
                        "method": "GET",
                        "url": "http://127.0.0.1:18000/api/v1/costs",
                        "headers": [
                            {"name": "Authorization", "value": f"Bearer {SYNTH_JWT}"},
                            {"name": "Accept", "value": "application/json"},
                        ],
                    },
                    "response": {"status": 200, "headers": []},
                },
            }
        )
        + "\n",
    }
    if extra:
        members.update(extra)
    return members


def _auth_trace_members() -> dict[str, bytes | str]:
    return {
        "trace.trace": json.dumps(
            {
                "type": "before",
                "callId": "call@1",
                "apiName": "locator.fill",
                "params": {"selector": "#login-password", "value": SYNTH_PASSWORD},
            }
        )
        + "\n",
        "trace.network": json.dumps(
            {
                "type": "resource-snapshot",
                "snapshot": {
                    "request": {
                        "method": "POST",
                        "url": "http://127.0.0.1:18000/api/v1/auth/login",
                        "headers": [],
                        "postData": {
                            "text": json.dumps(
                                {"email": "a@example.com", "password": SYNTH_PASSWORD}
                            )
                        },
                    },
                    "response": {"status": 200, "headers": []},
                },
            }
        )
        + "\n",
    }


def _build_green_staging(
    run_dir: Path,
    *,
    write_control_needle: bool = True,
    python_cases: list[dict[str, str]] | None = None,
    pw_overrides: dict[str, dict[str, Any]] | None = None,
    screenshot_bytes: dict[str, bytes] | None = None,
) -> tuple[Path, Path]:
    staging = run_dir / "staging"
    publish = run_dir / "publish"
    pb.write_diagnostic_bootstrap(publish, tier="offline", git_sha="c" * 40)

    # Exit codes
    exit_dir = staging / "exit"
    exit_dir.mkdir(parents=True, exist_ok=True)
    for phase in pb.REQUIRED["offline"].phases:
        (exit_dir / f"{phase}.code").write_text("0\n", encoding="utf-8")

    # Needles
    needles_dir = staging / "needles"
    needles_dir.mkdir(parents=True, exist_ok=True)
    if write_control_needle:
        (needles_dir / "control.txt").write_text(
            f"{SYNTH_CONTROL_TOKEN}\n", encoding="utf-8"
        )
    (needles_dir / "python.txt").write_text(
        "\n".join(
            [SYNTH_PASSWORD, SYNTH_JWT, SYNTH_TOTP_SEED, SYNTH_RECOVERY, SYNTH_PAT]
        )
        + "\n",
        encoding="utf-8",
    )

    # Screenshots (built before Playwright JSON so each spec records approved capture digests)
    shots_dir = staging / "playwright" / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    clean_png = _png_bytes_with_optional_metadata()
    shot_overrides = screenshot_bytes or {}
    digests_by_owner: dict[str, dict[str, str]] = {}
    for shot in pb.EXPECTED_SCREENSHOTS:
        raw_png = shot_overrides.get(shot, clean_png)
        (shots_dir / shot).write_bytes(raw_png)
        owner = pb.SCREENSHOT_OWNER_BY_NAME[shot]
        digests_by_owner.setdefault(owner, {})[shot] = hashlib.sha256(
            raw_png
        ).hexdigest()

    # JUnit + Playwright JSON
    _write_junit(
        staging / "junit" / "python-e2e.xml",
        python_cases if python_cases is not None else _green_python_cases(),
    )
    (staging / "junit" / "playwright.xml").write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pw" tests="11" failures="0" errors="0" skipped="0"/></testsuites>',
        encoding="utf-8",
    )
    pw_payload = _green_playwright_payload(overrides=pw_overrides)
    explicit_attachment_titles = {
        title for title, ov in (pw_overrides or {}).items() if "attachments" in ov
    }
    for suite in pw_payload["suites"]:
        for spec in suite["specs"]:
            title = spec["title"]
            if title in explicit_attachment_titles:
                continue
            owned_digests = digests_by_owner.get(title)
            if not owned_digests:
                continue
            spec["tests"][0]["results"][0]["attachments"].append(
                {
                    "name": "screenshot-receipt",
                    "contentType": "application/json",
                    "body": _b64_json({"screenshots": owned_digests}),
                }
            )
    _write_playwright_json(staging / "playwright" / "results.json", pw_payload)

    # Traces (5 clean must-publish, 4 auth-sequence)
    traces_dir = staging / "playwright" / "traces"
    for title in pb.MUST_PUBLISH_TRACE_IDENTITIES:
        slug = pb.TRACE_SLUG_BY_TITLE[title]
        _make_trace_zip(traces_dir / slug, _clean_trace_members())
    for title in pb.AUTH_SEQUENCE_IDENTITIES:
        slug = pb.TRACE_SLUG_BY_TITLE[title]
        _make_trace_zip(traces_dir / slug, _auth_trace_members())

    # Report & citations
    report_dir = staging / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    digest = "1" * 64
    report_json = {
        "id": "rep-1",
        "citation_binding": "run_bound",
        "citations": [
            {
                "evidence_id": "ev-1",
                "evidence_sha256": digest,
                "locator": "char:0-10",
                "in_text": "(Fixture, 2026)",
            }
        ],
    }
    (report_dir / "research-brief.json").write_text(
        json.dumps(report_json), encoding="utf-8"
    )
    (report_dir / "research-brief.html").write_text(
        "<html><body><p>Supported claim (Fixture, 2026).</p></body></html>",
        encoding="utf-8",
    )
    (report_dir / "citation-digest-verification.json").write_text(
        json.dumps(
            {
                "report": report_json,
                "excerpts": {
                    "ev-1": {
                        "evidence_id": "ev-1",
                        "availability": "available",
                        "content_sha256": digest,
                        "locator": "char:0-10",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Snapshots
    snap_dir = staging / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "ready.json").write_text(
        json.dumps(
            {
                "http_status": 200,
                "checks": {
                    "database": "ok",
                    "redis": "ok",
                    "audit_logger": "ok",
                    "jwt_keys": "ok",
                    "snapshot_store": "ok",
                    "qdrant": "ok",
                    "grammar": "ok",
                },
            }
        ),
        encoding="utf-8",
    )
    (snap_dir / "costs.json").write_text(
        json.dumps({"http_status": 200, "daily_budget_limit_usd": "10.00"}),
        encoding="utf-8",
    )
    (snap_dir / "run-run-123.json").write_text(
        json.dumps({"http_status": 200, "run_id": "run-123", "status": "succeeded"}),
        encoding="utf-8",
    )
    (snap_dir / "egress-probe.json").write_text(
        json.dumps(
            {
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
                        "reachable": True,
                    },
                    {
                        "name": "otlp-sink",
                        "host": "otlp-sink",
                        "port": 4318,
                        "reachable": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # OTel
    otel_dir = staging / "otel"
    otel_dir.mkdir(parents=True, exist_ok=True)
    spans = [
        {
            "name": "invoke_workflow research.single-worker",
            "attributes": {"cerebro.run_id": "run-123"},
        },
        {
            "name": "invoke_agent draft",
            "attributes": {"cerebro.run_id": "run-123"},
        },
    ]
    (otel_dir / "spans.jsonl").write_text(
        "\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8"
    )
    (otel_dir / "summary.json").write_text(
        json.dumps({"run_id": "run-123", "span_count": len(spans)}), encoding="utf-8"
    )

    # DB receipts
    db_dir = staging / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    (db_dir / "rls-receipt.json").write_text(
        json.dumps(
            {
                "identity": {
                    "runtime": {
                        "current_user": "cerebro_app",
                        "rolsuper": False,
                        "rolbypassrls": False,
                        "backend_pid": 42,
                        "client_addr": "172.20.0.5",
                    }
                },
                "activity_rows": [
                    {
                        "pid": 42,
                        "usename": "cerebro_app",
                        "client_addr": "172.20.0.5",
                        "rolsuper": False,
                        "rolbypassrls": False,
                    }
                ],
                "rls_probe": {"visible_own": 1, "visible_other": 0, "visible_unset": 0},
            }
        ),
        encoding="utf-8",
    )
    (db_dir / "alembic-head.json").write_text(
        json.dumps(
            {"expected": ["d4e9f2a7c1b8"], "database": ["d4e9f2a7c1b8"], "match": True}
        ),
        encoding="utf-8",
    )

    # Backup + Logs
    backup_dir = staging / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    (backup_dir / "verify_restore.log").write_text(
        "Disposable restore verification PASSED (drill-1).\n", encoding="utf-8"
    )
    (backup_dir / "restore-receipt.json").write_text(
        json.dumps({"status": "pass", "detail": "ok"}), encoding="utf-8"
    )

    logs_dir = staging / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "docker-compose.log").write_text("api started\n", encoding="utf-8")

    return staging, publish


def _read_all_text_including_zips(root: Path) -> str:
    chunks: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                chunks.extend(
                    zf.read(info.filename).decode("utf-8", errors="ignore")
                    for info in zf.infolist()
                )
        else:
            chunks.append(path.read_bytes().decode("utf-8", errors="ignore"))
    return "\n".join(chunks)


def test_a_credential_in_a_nested_trace_resource_is_redacted(tmp_path: Path) -> None:
    staging, publish = _build_green_staging(tmp_path)
    costs_slug = pb.TRACE_SLUG_BY_TITLE[
        "the seeded spend row is shown with its run and amount"
    ]
    _make_trace_zip(
        staging / "playwright" / "traces" / costs_slug,
        _clean_trace_members(
            {
                "resources/deadbeef.json": json.dumps(
                    {
                        "pat": SYNTH_PAT,
                        "totp": SYNTH_TOTP_SEED,
                        "recovery": SYNTH_RECOVERY,
                    }
                )
            }
        ),
    )

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 0
    published_zip = publish / "bundle" / "playwright" / "traces" / costs_slug
    with zipfile.ZipFile(published_zip, "r") as zf:
        nested = zf.read("resources/deadbeef.json").decode("utf-8")
    for secret in (SYNTH_PAT, SYNTH_TOTP_SEED, SYNTH_RECOVERY):
        assert secret not in nested
    assert "[redacted]" in nested


def test_a_url_encoded_and_a_base64_credential_are_redacted(tmp_path: Path) -> None:
    staging, publish = _build_green_staging(tmp_path)
    url_enc = urllib.parse.quote(SYNTH_PASSWORD, safe="")
    b64_enc = base64.b64encode(SYNTH_PASSWORD.encode("utf-8")).decode("ascii")
    (staging / "logs" / "docker-compose.log").write_text(
        f"url={url_enc} b64={b64_enc}\n", encoding="utf-8"
    )

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 0
    log_text = (publish / "bundle" / "logs" / "docker-compose.log").read_text(
        encoding="utf-8"
    )
    assert url_enc not in log_text
    assert b64_enc not in log_text
    assert "[redacted]" in log_text


def test_image_members_are_removed_from_traces(tmp_path: Path) -> None:
    staging, publish = _build_green_staging(tmp_path)
    costs_slug = pb.TRACE_SLUG_BY_TITLE[
        "the seeded spend row is shown with its run and amount"
    ]
    _make_trace_zip(
        staging / "playwright" / "traces" / costs_slug,
        _clean_trace_members(
            {
                "resources/frame1.png": b"\x89PNG\r\n\x1a\n",
                "resources/frame2.jpeg": b"\xff\xd8\xff",
                "resources/frame3.jpg": b"\xff\xd8\xff",
                "resources/frame4.webp": b"RIFF",
            }
        ),
    )

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 0
    published_zip = publish / "bundle" / "playwright" / "traces" / costs_slug
    with zipfile.ZipFile(published_zip, "r") as zf:
        names = zf.namelist()
    assert not any(
        n.lower().endswith((".png", ".jpeg", ".jpg", ".webp")) for n in names
    )


def test_the_control_token_in_a_costs_trace_is_removed(tmp_path: Path) -> None:
    bare_hex_token = "a1b2c3d4" * 6
    costs_slug = pb.TRACE_SLUG_BY_TITLE[
        "the seeded spend row is shown with its run and amount"
    ]
    network_entry = {
        "type": "resource-snapshot",
        "snapshot": {
            "request": {
                "method": "POST",
                "url": "http://127.0.0.1:18000/__e2e__/seed-cost",
                "headers": [
                    {"name": "X-E2E-Control-Token", "value": bare_hex_token},
                    {"name": "Authorization", "value": f"Bearer {SYNTH_JWT}"},
                ],
            },
            "response": {"status": 200, "headers": []},
        },
    }
    members = {
        "trace.trace": json.dumps({"type": "before", "apiName": "page.goto"}) + "\n",
        "trace.network": json.dumps(network_entry) + "\n",
    }

    # Pass 1: control token registered as needle
    dir1 = tmp_path / "with_needle"
    staging1, publish1 = _build_green_staging(dir1)
    (staging1 / "needles" / "control.txt").write_text(
        f"{bare_hex_token}\n", encoding="utf-8"
    )
    _make_trace_zip(staging1 / "playwright" / "traces" / costs_slug, members)
    assert (
        pb.finalize(
            staging1,
            publish1,
            tier="offline",
            opener_fn=lambda _p: (True, "ok"),
        )
        == 0
    )
    all_text1 = _read_all_text_including_zips(publish1 / "bundle")
    assert bare_hex_token not in all_text1
    assert SYNTH_JWT not in all_text1

    # Pass 2: bare_hex_token is NOT in needles (header-name rule must remove it on its own)
    dir2 = tmp_path / "header_rule_only"
    staging2, publish2 = _build_green_staging(dir2)
    (staging2 / "needles" / "control.txt").write_text(f"{'9' * 48}\n", encoding="utf-8")
    _make_trace_zip(staging2 / "playwright" / "traces" / costs_slug, members)
    assert (
        pb.finalize(
            staging2,
            publish2,
            tier="offline",
            opener_fn=lambda _p: (True, "ok"),
        )
        == 0
    )
    all_text2 = _read_all_text_including_zips(publish2 / "bundle")
    assert bare_hex_token not in all_text2
    assert SYNTH_JWT not in all_text2


def test_finalize_refuses_to_run_without_the_control_needle(tmp_path: Path) -> None:
    dir_absent = tmp_path / "absent"
    staging1, publish1 = _build_green_staging(dir_absent, write_control_needle=False)
    rc1 = pb.finalize(
        staging1,
        publish1,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc1 == 4
    assert not (publish1 / "bundle").exists()
    assert (publish1 / "diagnostic" / "finalize-failure.json").is_file()

    dir_empty = tmp_path / "empty"
    staging2, publish2 = _build_green_staging(dir_empty, write_control_needle=True)
    (staging2 / "needles" / "control.txt").write_text("   \n", encoding="utf-8")
    rc2 = pb.finalize(
        staging2,
        publish2,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc2 == 4
    assert not (publish2 / "bundle").exists()
    assert (publish2 / "diagnostic" / "finalize-failure.json").is_file()


def test_a_golden_run_login_trace_is_withheld_by_content(tmp_path: Path) -> None:
    staging, publish = _build_green_staging(tmp_path)
    golden_slug = pb.TRACE_SLUG_BY_TITLE[
        "starts and inspects the fixture-backed Golden Run without intercepted workbench APIs"
    ]
    # Also plant an auth sequence in a non-auth trace name to prove content decides, not title.
    custom_trace = staging / "playwright" / "traces" / "unlisted-login-check.zip"
    _make_trace_zip(custom_trace, _auth_trace_members())

    result = pb.rewrite_trace_zip(
        custom_trace, tmp_path / "out.zip", needles=[SYNTH_PASSWORD]
    )
    assert result.withheld_reason == "auth_sequence"
    assert not (tmp_path / "out.zip").exists()

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 0
    assert not (publish / "bundle" / "playwright" / "traces" / golden_slug).exists()
    manifest = json.loads(
        (publish / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    assert any(
        golden_slug in item and "auth_sequence" in item
        for item in manifest["sanitization"]["withheld"]
    )


def test_a_trace_with_only_get_requests_under_auth_is_not_withheld() -> None:
    records = [
        {
            "type": "resource-snapshot",
            "snapshot": {
                "request": {
                    "method": "GET",
                    "url": "http://127.0.0.1:18000/api/v1/auth/me",
                    "headers": [],
                }
            },
        }
    ]
    assert pb.has_auth_sequence(records) is False


def test_a_password_field_in_an_action_parameter_withholds_the_trace() -> None:
    records = [
        {
            "type": "before",
            "apiName": "locator.fill",
            "params": {"selector": "#login-password", "password": "secret"},
        }
    ]
    assert pb.has_auth_sequence(records) is True


def test_a_credential_in_an_attachment_and_in_a_log_is_redacted(tmp_path: Path) -> None:
    title = "the seeded spend row is shown with its run and amount"
    staging, publish = _build_green_staging(
        tmp_path,
        pw_overrides={
            title: {
                "attachments": [
                    {
                        "name": "runtime-evidence",
                        "contentType": "application/json",
                        "body": _b64_json(
                            {
                                "consoleErrors": [f"token leaked: {SYNTH_PAT}"],
                                "pageErrors": [],
                                "requestFailures": [],
                                "unexpectedHttpFailures": [],
                                "expectedHttpFailures": [],
                            }
                        ),
                    }
                ]
            }
        },
    )
    (staging / "logs" / "docker-compose.log").write_text(
        f"header Authorization: Bearer {SYNTH_JWT}\n", encoding="utf-8"
    )

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 1  # verdict fails due to consoleError, but bundle is still sanitized
    bundle = publish / "bundle"
    assert bundle.is_dir()
    runtime_text = (bundle / "playwright" / "runtime-errors.json").read_text(
        encoding="utf-8"
    )
    log_text = (bundle / "logs" / "docker-compose.log").read_text(encoding="utf-8")
    assert SYNTH_PAT not in runtime_text
    assert SYNTH_JWT not in log_text
    assert "[redacted]" in runtime_text
    assert "[redacted]" in log_text


def test_only_allowlisted_paths_are_published(tmp_path: Path) -> None:
    staging, publish = _build_green_staging(tmp_path)
    (staging / "playwright" / "screenshots" / "unexpected-failure.png").write_bytes(
        b"\x89PNG\r\n\x1a\n"
    )
    (staging / "playwright" / "test-failed-1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (staging / "stack-owner.env").write_text(
        f"E2E_CONTROL_TOKEN={SYNTH_CONTROL_TOKEN}\n", encoding="utf-8"
    )

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 0
    published_files = {
        str(p.relative_to(publish)) for p in publish.rglob("*") if p.is_file()
    }
    assert not any("unexpected-failure.png" in p for p in published_files)
    assert not any("test-failed-1.png" in p for p in published_files)
    assert not any("needles" in p for p in published_files)
    assert not any("exit/" in p for p in published_files)
    assert not any("stack-owner.env" in p for p in published_files)


def test_a_failed_journey_still_yields_a_sanitized_bundle(tmp_path: Path) -> None:
    cases = _green_python_cases()
    cases[0] = {**cases[0], "outcome": "failed"}
    staging, publish = _build_green_staging(tmp_path, python_cases=cases)
    junit_path = staging / "junit" / "python-e2e.xml"
    junit_path.write_text(
        junit_path.read_text(encoding="utf-8").replace(
            "boom", f"boom with token {SYNTH_JWT}"
        ),
        encoding="utf-8",
    )

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 1
    assert (publish / "bundle" / "verification-manifest.json").is_file()
    pub_junit = (publish / "bundle" / "junit" / "python-e2e.xml").read_text(
        encoding="utf-8"
    )
    assert SYNTH_JWT not in pub_junit
    assert "[redacted]" in pub_junit


def test_scan_failure_publishes_only_a_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    (staging / "logs" / "docker-compose.log").write_text(
        f"leaked {SYNTH_PASSWORD}\n", encoding="utf-8"
    )
    bootstrap_bytes = (publish / "diagnostic" / "diagnostic-manifest.json").read_bytes()
    monkeypatch.setattr(pb, "redact_text", lambda text, _needles: (text, 0))

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 4
    assert not (publish / "bundle").exists()
    diag_dir = publish / "diagnostic"
    assert sorted(p.name for p in diag_dir.iterdir()) == [
        "diagnostic-manifest.json",
        "finalize-failure.json",
    ]
    assert (diag_dir / "diagnostic-manifest.json").read_bytes() == bootstrap_bytes
    failure_text = (diag_dir / "finalize-failure.json").read_text(encoding="utf-8")
    assert SYNTH_PASSWORD not in failure_text
    assert pb.select_upload_dir(publish) == diag_dir


def test_an_exception_during_packaging_publishes_only_a_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    bootstrap_bytes = (publish / "diagnostic" / "diagnostic-manifest.json").read_bytes()

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("disk exploded")

    monkeypatch.setattr(pb, "rewrite_trace_zip", _boom)

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 4
    assert not (publish / "bundle").exists()
    diag_dir = publish / "diagnostic"
    assert (diag_dir / "diagnostic-manifest.json").read_bytes() == bootstrap_bytes
    assert (diag_dir / "finalize-failure.json").is_file()
    assert pb.select_upload_dir(publish) == diag_dir


def test_a_generic_token_pattern_with_no_needle_fails_the_scan(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "leak.log").write_text(
        "otpauth://totp/Cerebro:alice@example.com?secret=ABCDEF\n", encoding="utf-8"
    )
    hits = pb.scan_tree(root, needles=[])
    assert hits
    assert all("ABCDEF" not in h for h in hits)


def test_the_whole_sequence_starts_from_the_bootstrap_diagnostic(
    tmp_path: Path,
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    diag_file = publish / "diagnostic" / "diagnostic-manifest.json"
    bootstrap_bytes = diag_file.read_bytes()
    assert not (publish / "bundle").exists()
    assert pb.select_upload_dir(publish) == publish / "diagnostic"

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 0
    assert diag_file.read_bytes() == bootstrap_bytes
    assert pb.select_upload_dir(publish) == publish / "bundle"
    manifest = json.loads(
        (publish / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["verdict"] == "pass"
    assert manifest["receipts"]["browser_artifacts"]["status"] == "pass"
    assert manifest["receipts"]["secret_scan"]["status"] == "pass"


def test_promotion_is_exactly_one_rename_and_touches_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    recorded: list[tuple[str, str, str]] = []

    real_rename = os.rename
    real_replace = os.replace
    real_move = shutil.move
    real_rmtree = shutil.rmtree

    def _rec_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        recorded.append(("rename", str(src), str(dst)))
        real_rename(src, dst, *args, **kwargs)

    def _rec_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        recorded.append(("replace", str(src), str(dst)))
        real_replace(src, dst, *args, **kwargs)

    def _rec_move(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        recorded.append(("move", str(src), str(dst)))
        return real_move(src, dst, *args, **kwargs)

    def _rec_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        recorded.append(("rmtree", str(path), ""))
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(os, "rename", _rec_rename)
    monkeypatch.setattr(os, "replace", _rec_replace)
    monkeypatch.setattr(shutil, "move", _rec_move)
    monkeypatch.setattr(shutil, "rmtree", _rec_rmtree)

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 0

    publish_str = str(publish)
    diag_str = str(publish / "diagnostic")
    publish_dest_ops = [op for op in recorded if op[2].startswith(publish_str)]
    assert publish_dest_ops == [
        ("rename", str(staging / "sanitized.tmp"), str(publish / "bundle"))
    ]
    for _op, src, dst in recorded:
        assert diag_str not in src and diag_str not in dst
        assert publish_str not in {src, dst}


def test_termination_at_the_promotion_boundary_leaves_the_diagnostic_selected(
    tmp_path: Path,
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    diag_file = publish / "diagnostic" / "diagnostic-manifest.json"
    bootstrap_bytes = diag_file.read_bytes()

    code = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from scripts import proof_bundle as pb
pb._git_info_from_repo = lambda: ("c" * 40, False)
pb._promote = lambda src, dst: os._exit(137)
pb.finalize(
    Path({str(staging)!r}),
    Path({str(publish)!r}),
    tier="offline",
    opener_fn=lambda _p: (True, "ok"),
)
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False)
    assert proc.returncode == 137
    assert not (publish / "bundle").exists()
    assert diag_file.read_bytes() == bootstrap_bytes
    assert pb.select_upload_dir(publish) == publish / "diagnostic"

    sel = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "proof_bundle.py"),
            "select",
            "--publish",
            str(publish),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sel.returncode == 0
    assert sel.stdout.strip() == str(publish / "diagnostic")


def test_termination_right_after_promotion_selects_a_complete_bundle(
    tmp_path: Path,
) -> None:
    staging, publish = _build_green_staging(tmp_path)

    code = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from scripts import proof_bundle as pb
real_promote = pb._promote
def _promote_then_die(src, dst):
    real_promote(src, dst)
    os._exit(137)
pb._git_info_from_repo = lambda: ("c" * 40, False)
pb._promote = _promote_then_die
pb.finalize(
    Path({str(staging)!r}),
    Path({str(publish)!r}),
    tier="offline",
    opener_fn=lambda _p: (True, "ok"),
)
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False)
    assert proc.returncode == 137
    assert pb.select_upload_dir(publish) == publish / "bundle"
    manifest = json.loads(
        (publish / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["verdict"] == "pass"
    assert manifest["sanitization"]["scan"] == "clean"


def test_finalize_refuses_an_existing_bundle_directory(tmp_path: Path) -> None:
    staging, publish = _build_green_staging(tmp_path)
    existing_bundle = publish / "bundle"
    existing_bundle.mkdir(parents=True)
    marker = existing_bundle / "keep.txt"
    marker.write_text("untouched", encoding="utf-8")

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 4
    assert marker.read_text(encoding="utf-8") == "untouched"
    failure = json.loads(
        (publish / "diagnostic" / "finalize-failure.json").read_text(encoding="utf-8")
    )
    assert (
        "exists" in failure["reason"].lower() or "bundle" in failure["reason"].lower()
    )


def test_select_prefers_the_bundle_only_when_its_manifest_exists(
    tmp_path: Path,
) -> None:
    publish = tmp_path / "publish"
    pb.write_diagnostic_bootstrap(publish, tier="offline", git_sha="d" * 40)
    (publish / "bundle").mkdir()
    assert pb.select_upload_dir(publish) == publish / "diagnostic"

    (publish / "bundle" / "verification-manifest.json").write_text(
        "{}", encoding="utf-8"
    )
    assert pb.select_upload_dir(publish) == publish / "bundle"


def test_the_manifest_is_never_written_before_the_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    # Plant a generic secret pattern not in needles (cannot be redacted by needle list).
    (staging / "logs" / "docker-compose.log").write_text(
        "-----BEGIN PRIVATE KEY-----\nMIIE\n", encoding="utf-8"
    )
    manifest_written_at_scan: list[bool] = []
    real_scan = pb.scan_tree

    def _spy_scan(root: Path, needles: Any) -> list[str]:
        manifest_written_at_scan.append((root / "verification-manifest.json").exists())
        return real_scan(root, needles)

    monkeypatch.setattr(pb, "scan_tree", _spy_scan)

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 4
    assert manifest_written_at_scan and manifest_written_at_scan[0] is False
    for path in tmp_path.rglob("verification-manifest.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.get("verdict") != "pass"


def _png_bytes_with_optional_metadata(secret_text: str | None = None) -> bytes:
    import io

    from PIL import Image, PngImagePlugin

    buf = io.BytesIO()
    img = Image.new("RGB", (4, 4), color=(12, 34, 56))
    if secret_text is not None:
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", secret_text)
        img.save(buf, format="PNG", pnginfo=info)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _secret_free_trace_members(
    extra: dict[str, bytes | str] | None = None,
) -> dict[str, bytes | str]:
    members: dict[str, bytes | str] = {
        "trace.trace": json.dumps(
            {
                "type": "before",
                "callId": "call@1",
                "apiName": "page.goto",
                "params": {"url": "http://127.0.0.1:15173/app/costs"},
            }
        )
        + "\n",
        "trace.network": json.dumps(
            {
                "type": "resource-snapshot",
                "snapshot": {
                    "request": {
                        "method": "GET",
                        "url": "http://127.0.0.1:18000/api/v1/costs",
                        "headers": [{"name": "Accept", "value": "application/json"}],
                    },
                    "response": {"status": 200, "headers": []},
                },
            }
        )
        + "\n",
    }
    if extra:
        members.update(extra)
    return members


def test_zip_scan_catches_unredacted_nested_resource_when_redaction_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Designated M5 test: nested JSON resource is the sole secret source when redaction is disabled."""
    costs_slug = pb.TRACE_SLUG_BY_TITLE[pb.COSTS_SEEDED_IDENTITY]
    monkeypatch.setattr(pb, "redact_text", lambda text, _needles: (text, 0))

    # Negative control: identical secret-free traces with redaction disabled must finalize cleanly.
    ctrl_staging, ctrl_publish = _build_green_staging(tmp_path / "control")
    for title in pb.MUST_PUBLISH_TRACE_IDENTITIES:
        slug = pb.TRACE_SLUG_BY_TITLE[title]
        _make_trace_zip(
            ctrl_staging / "playwright" / "traces" / slug,
            _secret_free_trace_members(),
        )
    ctrl_rc = pb.finalize(
        ctrl_staging,
        ctrl_publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert ctrl_rc == 0

    # Target: only resources/deadbeef.json inside costs trace contains a secret.
    staging, publish = _build_green_staging(tmp_path / "target")
    for title in pb.MUST_PUBLISH_TRACE_IDENTITIES:
        slug = pb.TRACE_SLUG_BY_TITLE[title]
        extra = (
            {"resources/deadbeef.json": json.dumps({"pat": SYNTH_PAT})}
            if slug == costs_slug
            else None
        )
        _make_trace_zip(
            staging / "playwright" / "traces" / slug,
            _secret_free_trace_members(extra),
        )

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 4
    assert not (publish / "bundle").exists()
    failure_path = publish / "diagnostic" / "finalize-failure.json"
    assert failure_path.is_file()
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    assert failure["reason"] == "secret_scan_failed"
    assert pb.select_upload_dir(publish) == publish / "diagnostic"


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("secret", ["registered-name-only", "crb_pat_unregistered"])
def test_secret_in_trace_member_name_refuses_promotion(
    tmp_path: Path, nested: bool, secret: str
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    (staging / "needles" / "names.txt").write_text("registered-name-only\n")
    members: dict[str, bytes | str] = {f"resources/{secret}.json": "{}"}
    if nested:
        inner = _make_trace_zip(tmp_path / "inner.zip", members)
        members = {"resources/inner.zip": inner.read_bytes()}
    slug = pb.TRACE_SLUG_BY_TITLE[pb.COSTS_SEEDED_IDENTITY]
    _make_trace_zip(
        staging / "playwright" / "traces" / slug, _clean_trace_members(members)
    )

    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )

    assert rc == 4
    assert not (publish / "bundle").exists()
    failure = json.loads((publish / "diagnostic" / "finalize-failure.json").read_text())
    assert failure["reason"] == "secret_scan_failed"


def test_compressed_inner_archive_and_unsupported_binary_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    costs_slug = pb.TRACE_SLUG_BY_TITLE[pb.COSTS_SEEDED_IDENTITY]

    # Build a compressed inner ZIP holding both a secret and an image
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w", compression=zipfile.ZIP_DEFLATED) as zinner:
        zinner.writestr("inner_secret.json", json.dumps({"secret": SYNTH_PAT}))
        zinner.writestr("inner_shot.png", _png_bytes_with_optional_metadata())
    inner_bytes = inner_buf.getvalue()

    # Direct scan_tree must descend into compressed inner archive
    scan_dir = tmp_path / "scan_only"
    _make_trace_zip(
        scan_dir / "outer.zip",
        _clean_trace_members({"resources/inner.zip": inner_bytes}),
    )
    hits = pb.scan_tree(scan_dir, needles=[SYNTH_PAT])
    assert any("needle" in h or "pat_prefix" in h for h in hits), hits
    assert any("image" in h for h in hits), hits

    # Unrewritten binary member in sanitized tree is still flagged by scan_tree,
    # while finalize drops non-text binary members so they are never published.
    bin_scan_dir = tmp_path / "bin_scan"
    _make_trace_zip(
        bin_scan_dir / "outer.zip",
        _clean_trace_members({"resources/payload.bin": b"\x00\x01\x02\xffbinary"}),
    )
    bin_hits = pb.scan_tree(bin_scan_dir, needles=[])
    assert bin_hits

    staging_bin, publish_bin = _build_green_staging(tmp_path / "run_bin")
    _make_trace_zip(
        staging_bin / "playwright" / "traces" / costs_slug,
        _clean_trace_members({"resources/payload.bin": b"\x00\x01\x02\xffbinary"}),
    )
    rc_bin = pb.finalize(
        staging_bin,
        publish_bin,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc_bin == 0
    with zipfile.ZipFile(
        publish_bin / "bundle" / "playwright" / "traces" / costs_slug, "r"
    ) as zf:
        assert "resources/payload.bin" not in zf.namelist()

    # A member claiming a text extension but containing a NUL is still refused.
    staging_nul, publish_nul = _build_green_staging(tmp_path / "run_nul_text")
    _make_trace_zip(
        staging_nul / "playwright" / "traces" / costs_slug,
        _clean_trace_members({"resources/payload.json": b"\x00\x01\x02\xffbinary"}),
    )
    rc_nul = pb.finalize(
        staging_nul,
        publish_nul,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc_nul == 4
    assert not (publish_nul / "bundle").exists()

    # Compressed inner archive with redaction disabled must fail finalize with exit 4
    staging_inner, publish_inner = _build_green_staging(
        tmp_path / "run_inner_no_redact"
    )
    _make_trace_zip(
        staging_inner / "playwright" / "traces" / costs_slug,
        _clean_trace_members({"resources/inner.zip": inner_bytes}),
    )
    monkeypatch.setattr(pb, "redact_text", lambda text, _needles: (text, 0))
    rc_inner = pb.finalize(
        staging_inner,
        publish_inner,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc_inner == 4
    assert not (publish_inner / "bundle").exists()


def test_structured_cookie_arrays_and_log_headers_are_redacted_without_needles(
    tmp_path: Path,
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    costs_slug = pb.TRACE_SLUG_BY_TITLE[pb.COSTS_SEEDED_IDENTITY]
    req_cookie = "opaque-req-session-991122"
    resp_cookie = "opaque-resp-session-883344"
    log_cookie = "opaque-log-cookie-775566"
    log_set_cookie = "opaque-set-cookie-667788"
    log_ctrl = "0123456789abcdef0123456789abcdef0123456789abcdef"
    log_auth = "opaque-custom-auth-559900"

    network_entry = {
        "type": "resource-snapshot",
        "snapshot": {
            "request": {
                "method": "GET",
                "url": "http://127.0.0.1:18000/api/v1/costs",
                "headers": [{"name": "Cookie", "value": f"sid={req_cookie}"}],
                "cookies": [{"name": "sid", "value": req_cookie}],
            },
            "response": {
                "status": 200,
                "headers": [
                    {"name": "Set-Cookie", "value": f"sid={resp_cookie}; HttpOnly"}
                ],
                "cookies": [{"name": "sid", "value": resp_cookie, "httpOnly": True}],
            },
        },
    }
    _make_trace_zip(
        staging / "playwright" / "traces" / costs_slug,
        {
            "trace.trace": json.dumps({"type": "before", "apiName": "page.goto"})
            + "\n",
            "trace.network": json.dumps(network_entry) + "\n",
        },
    )
    (staging / "logs" / "docker-compose.log").write_text(
        "\n".join(
            [
                f"2026-12-27 INFO Cookie: sid={log_cookie}; theme=dark",
                f"2026-12-27 INFO Set-Cookie: sid={log_set_cookie}; Path=/; HttpOnly",
                f"2026-12-27 INFO X-E2E-Control-Token: {log_ctrl}",
                f"2026-12-27 INFO Authorization: Custom {log_auth}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc == 0
    all_text = _read_all_text_including_zips(publish / "bundle")
    for leaked in (
        req_cookie,
        resp_cookie,
        log_cookie,
        log_set_cookie,
        log_ctrl,
        log_auth,
    ):
        assert leaked not in all_text


def test_unreadable_needle_file_fails_packaging_with_diagnostic_only(
    tmp_path: Path,
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    needle_file = staging / "needles" / "python.txt"
    needle_file.chmod(0o000)
    try:
        rc = pb.finalize(
            staging,
            publish,
            tier="offline",
            opener_fn=lambda _p: (True, "ok"),
        )
    finally:
        needle_file.chmod(0o600)

    assert rc == 4
    assert not (publish / "bundle").exists()
    assert (publish / "diagnostic" / "finalize-failure.json").is_file()
    assert pb.select_upload_dir(publish) == publish / "diagnostic"


def test_failure_diagnostic_never_discloses_member_names_paths_or_exception_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    costs_slug = pb.TRACE_SLUG_BY_TITLE[pb.COSTS_SEEDED_IDENTITY]

    # 1. Scan failure with secret in archive member name and dynamic snapshot filename
    staging1, publish1 = _build_green_staging(tmp_path / "scan_leak")
    _make_trace_zip(
        staging1 / "playwright" / "traces" / costs_slug,
        _clean_trace_members(
            {
                "resources/SECRET_MEMBER_NAME_1.json": "-----BEGIN PRIVATE KEY-----\nMIIE\n"
            }
        ),
    )
    (staging1 / "snapshots" / "run-SECRET_PATH_TOKEN_3.json").write_text(
        json.dumps(
            {
                "http_status": 200,
                "run_id": "SECRET_PATH_TOKEN_3",
                "status": "succeeded",
            }
        ),
        encoding="utf-8",
    )
    rc1 = pb.finalize(
        staging1, publish1, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc1 == 4
    failure1_text = (publish1 / "diagnostic" / "finalize-failure.json").read_text(
        encoding="utf-8"
    )
    assert "SECRET_MEMBER_NAME_1" not in failure1_text
    assert "SECRET_PATH_TOKEN_3" not in failure1_text
    failure1 = json.loads(failure1_text)
    assert failure1["reason"] == "secret_scan_failed"

    # 2. Packaging exception containing secret text
    staging2, publish2 = _build_green_staging(tmp_path / "exc_leak")

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("boom secret=SECRET_EXCEPTION_TEXT_2")

    monkeypatch.setattr(pb, "rewrite_trace_zip", _boom)
    rc2 = pb.finalize(
        staging2, publish2, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc2 == 4
    failure2_text = (publish2 / "diagnostic" / "finalize-failure.json").read_text(
        encoding="utf-8"
    )
    assert "SECRET_EXCEPTION_TEXT_2" not in failure2_text
    failure2 = json.loads(failure2_text)
    assert failure2["reason"] == "packaging_error"


def test_screenshots_are_reencoded_without_metadata_and_invalid_or_untrusted_withheld(
    tmp_path: Path,
) -> None:
    # 1. Valid PNG with credential in PNG tEXt metadata chunk recorded by capture
    # must be re-encoded without metadata
    staging1, publish1 = _build_green_staging(
        tmp_path / "meta",
        screenshot_bytes={
            "costs.png": _png_bytes_with_optional_metadata(f"leaked={SYNTH_PASSWORD}")
        },
    )
    rc1 = pb.finalize(
        staging1, publish1, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc1 == 0
    pub_costs_png = (
        publish1 / "bundle" / "playwright" / "screenshots" / "costs.png"
    ).read_bytes()
    assert SYNTH_PASSWORD.encode("utf-8") not in pub_costs_png
    assert b"tEXt" not in pub_costs_png

    # 2. Truncated 8-byte PNG (even when recorded in capture) must be withheld and fail browser_artifacts
    staging2, publish2 = _build_green_staging(
        tmp_path / "truncated",
        screenshot_bytes={"costs.png": b"\x89PNG\r\n\x1a\n"},
    )
    rc2 = pb.finalize(
        staging2, publish2, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc2 == 1
    assert not (
        publish2 / "bundle" / "playwright" / "screenshots" / "costs.png"
    ).exists()
    manifest2 = json.loads(
        (publish2 / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    assert manifest2["receipts"]["browser_artifacts"]["status"] == "fail"
    assert (
        "playwright/screenshots/costs.png: invalid_image"
        in manifest2["sanitization"]["withheld"]
    )

    # 3. Screenshot whose owning Playwright spec failed must be withheld as untrusted
    staging3, publish3 = _build_green_staging(
        tmp_path / "untrusted",
        pw_overrides={
            pb.COSTS_SEEDED_IDENTITY: {
                "test_status": "unexpected",
                "result_status": "failed",
            }
        },
    )
    rc3 = pb.finalize(
        staging3, publish3, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc3 == 1
    assert not (
        publish3 / "bundle" / "playwright" / "screenshots" / "costs.png"
    ).exists()
    manifest3 = json.loads(
        (publish3 / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    assert any(
        "costs.png" in item and "untrusted_capture" in item
        for item in manifest3["sanitization"]["withheld"]
    )


def test_finalize_removes_viewer_rejected_trace_before_promotion(
    tmp_path: Path,
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    rejected_slug = pb.TRACE_SLUG_BY_TITLE[pb.COSTS_SEEDED_IDENTITY]

    def _reject_costs(paths: Any) -> tuple[bool, str]:
        if any(p.name == rejected_slug for p in paths):
            return False, f"viewer rejected {rejected_slug}"
        return True, "ok"

    rc = pb.finalize(staging, publish, tier="offline", opener_fn=_reject_costs)
    assert rc == 1
    traces_dir = publish / "bundle" / "playwright" / "traces"
    assert not (traces_dir / rejected_slug).exists()
    for title in pb.MUST_PUBLISH_TRACE_IDENTITIES:
        slug = pb.TRACE_SLUG_BY_TITLE[title]
        if slug != rejected_slug:
            assert (traces_dir / slug).is_file()
    manifest = json.loads(
        (publish / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["receipts"]["browser_artifacts"]["status"] == "fail"
    assert (
        f"playwright/traces/{rejected_slug}: trace_open_failed"
        in manifest["sanitization"]["withheld"]
    )


def test_replaced_screenshot_after_capture_is_withheld_for_digest_mismatch(
    tmp_path: Path,
) -> None:
    import io

    from PIL import Image

    staging, publish = _build_green_staging(tmp_path / "replaced")
    # Replace costs.png with a different valid PNG after the passing Playwright report was recorded.
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(200, 10, 10)).save(buf, format="PNG")
    (staging / "playwright" / "screenshots" / "costs.png").write_bytes(buf.getvalue())

    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc == 1
    assert not (
        publish / "bundle" / "playwright" / "screenshots" / "costs.png"
    ).exists()
    manifest = json.loads(
        (publish / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["receipts"]["browser_artifacts"]["status"] == "fail"
    assert (
        "playwright/screenshots/costs.png: digest_mismatch"
        in manifest["sanitization"]["withheld"]
    )

    # A passing spec with no recorded screenshot digest attachment must also withhold the file.
    staging_no_att, publish_no_att = _build_green_staging(
        tmp_path / "missing_digest",
        pw_overrides={
            pb.COSTS_SEEDED_IDENTITY: {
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
        },
    )
    rc_no_att = pb.finalize(
        staging_no_att,
        publish_no_att,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc_no_att == 1
    assert not (
        publish_no_att / "bundle" / "playwright" / "screenshots" / "costs.png"
    ).exists()
    manifest_no_att = json.loads(
        (publish_no_att / "bundle" / "verification-manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        "playwright/screenshots/costs.png: untrusted_capture"
        in manifest_no_att["sanitization"]["withheld"]
    )


def test_unreadable_needle_directory_fails_packaging_with_diagnostic_only(
    tmp_path: Path,
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    needles_dir = staging / "needles"
    # Traverse-only (0o111): control.txt can still be read, but directory listing is denied.
    needles_dir.chmod(0o111)
    try:
        assert (needles_dir / "control.txt").read_text(encoding="utf-8").strip()
        with pytest.raises(PermissionError):
            pb.load_needles(needles_dir)
        rc = pb.finalize(
            staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
        )
    finally:
        needles_dir.chmod(0o700)

    assert rc == 4
    assert not (publish / "bundle").exists()
    failure_path = publish / "diagnostic" / "finalize-failure.json"
    assert failure_path.is_file()
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    assert failure["reason"] == "packaging_error"
    assert pb.select_upload_dir(publish) == publish / "diagnostic"


def test_missing_pillow_fails_finalization_with_finalize_failure_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    staging, publish = _build_green_staging(tmp_path)
    real_import = builtins.__import__

    def _block_pil(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PIL" or name.startswith("PIL."):
            raise ModuleNotFoundError("No module named 'PIL'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pil)
    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc == 4
    assert not (publish / "bundle").exists()
    failure_path = publish / "diagnostic" / "finalize-failure.json"
    assert failure_path.is_file()
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    assert failure["reason"] == "packaging_error"
    assert pb.select_upload_dir(publish) == publish / "diagnostic"


def test_decompression_bomb_screenshot_is_withheld_and_fails_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    staging, publish = _build_green_staging(tmp_path)
    costs_src = staging / "playwright" / "screenshots" / "costs.png"
    real_open = Image.open
    bomb_bytes = costs_src.read_bytes()

    def _bomb_on_costs(fp: Any, *args: Any, **kwargs: Any) -> Any:
        if hasattr(fp, "getvalue") and fp.getvalue() == bomb_bytes:
            raise Image.DecompressionBombError("Image size exceeds limit")
        return real_open(fp, *args, **kwargs)

    monkeypatch.setattr(Image, "open", _bomb_on_costs)
    assert pb._validate_clean_png(costs_src) is False

    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc == 1
    assert not (
        publish / "bundle" / "playwright" / "screenshots" / "costs.png"
    ).exists()
    manifest = json.loads(
        (publish / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["receipts"]["browser_artifacts"]["status"] == "fail"
    assert (
        "playwright/screenshots/costs.png: invalid_image"
        in manifest["sanitization"]["withheld"]
    )


def test_nested_zip_disguised_with_network_extension_still_withholds_auth_sequence(
    tmp_path: Path,
) -> None:
    import io

    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w", compression=zipfile.ZIP_DEFLATED) as zinner:
        for name, data in _auth_trace_members().items():
            zinner.writestr(name, data)
    inner_zip = inner_buf.getvalue()

    for disguised_name in ("disguised.network", "disguised.trace"):
        src = tmp_path / f"outer_{disguised_name}.zip"
        dst = tmp_path / f"out_{disguised_name}.zip"
        _make_trace_zip(src, {disguised_name: inner_zip})
        res = pb.rewrite_trace_zip(src, dst, needles=[SYNTH_PASSWORD])
        assert res.written is False
        assert res.withheld_reason == "auth_sequence"
        assert not dst.exists()


def test_disappearing_needles_dir_between_precheck_and_load_aborts_packaging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Direct load_needles must fail closed when directory or control.txt is absent.
    missing_dir = tmp_path / "no_such_needles"
    with pytest.raises((OSError, ValueError)):
        pb.load_needles(missing_dir)

    no_control_dir = tmp_path / "no_control"
    no_control_dir.mkdir()
    (no_control_dir / "other.txt").write_text("some-other-secret\n", encoding="utf-8")
    with pytest.raises((OSError, ValueError)):
        pb.load_needles(no_control_dir)

    # Simulate needles/ disappearing after finalize starts (e.g., during sanitized.tmp cleanup).
    run_dir = tmp_path / "toctou"
    staging, publish = _build_green_staging(run_dir)
    control_token = "control-only-token-value-1234567890"
    (staging / "needles" / "control.txt").write_text(
        f"{control_token}\n", encoding="utf-8"
    )
    log_path = staging / "logs" / "docker-compose.log"
    log_path.write_text(f"leaked value: {control_token}\n", encoding="utf-8")
    sanitized_tmp = staging / "sanitized.tmp"
    sanitized_tmp.mkdir(parents=True, exist_ok=True)

    real_rmtree = shutil.rmtree

    def _rmtree_and_drop_needles(path: Any, *args: Any, **kwargs: Any) -> Any:
        result = real_rmtree(path, *args, **kwargs)
        if Path(path) == sanitized_tmp and (staging / "needles").exists():
            real_rmtree(staging / "needles")
        return result

    monkeypatch.setattr(pb.shutil, "rmtree", _rmtree_and_drop_needles)

    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc == 4
    assert not (publish / "bundle").exists()
    assert (publish / "diagnostic" / "finalize-failure.json").is_file()
    assert pb.select_upload_dir(publish) == publish / "diagnostic"


def test_control_needle_is_read_once_during_finalize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    control_path = (staging / "needles" / "control.txt").resolve()
    reads = 0
    real_read_text = Path.read_text

    def _counting_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal reads
        if self.resolve() == control_path:
            reads += 1
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _counting_read_text)
    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )
    assert rc == 0
    assert reads == 1


def test_real_shaped_playwright_trace_drops_binaries_redacts_text_and_passes_finalize(
    tmp_path: Path,
) -> None:
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "real_shaped_playwright_trace.zip"
    assert fixture_path.is_file()

    rewritten_dir = tmp_path / "rewritten"
    rewritten_zip = rewritten_dir / "trace.zip"
    res = pb.rewrite_trace_zip(fixture_path, rewritten_zip, needles=[SYNTH_PASSWORD])

    assert res.written is True
    assert res.dropped_images == 1
    assert res.dropped_binary == 4
    assert res.redactions > 0

    with zipfile.ZipFile(rewritten_zip, "r") as zf:
        names = set(zf.namelist())
        assert {
            "test.trace",
            "0-trace.trace",
            "0-trace.network",
            "0-trace.stacks",
            "resources/src@a1b2c3d4e5f60718293a4b5c6d7e8f9012345678.txt",
            "resources/1111111111111111111111111111111111111111.html",
            "resources/2222222222222222222222222222222222222222.css",
            "resources/3333333333333333333333333333333333333333.js",
            "resources/4444444444444444444444444444444444444444.svg",
            "resources/5555555555555555555555555555555555555555.json",
        } == names
        joined = "\n".join(zf.read(n).decode("utf-8") for n in sorted(names))
        for secret in (
            SYNTH_PASSWORD,
            "opaque-fixture-cookie-123",
            "opaque-fixture-auth-456",
            "txt-header-secret-789",
            "json-cookie-secret-321",
        ):
            assert secret not in joined

    assert pb.scan_tree(rewritten_dir, needles=[SYNTH_PASSWORD]) == []

    staging, publish = _build_green_staging(tmp_path / "finalize_real_trace")
    costs_slug = pb.TRACE_SLUG_BY_TITLE[pb.COSTS_SEEDED_IDENTITY]
    shutil.copy2(fixture_path, staging / "playwright" / "traces" / costs_slug)

    opened_slugs: list[str] = []

    def _check_opened_trace(paths: list[Path] | tuple[Path, ...]) -> tuple[bool, str]:
        for path in paths:
            opened_slugs.append(path.name)
            with zipfile.ZipFile(path, "r") as zf:
                member_names = set(zf.namelist())
                if path.name == costs_slug:
                    assert "test.trace" in member_names
                    assert "0-trace.trace" in member_names
                    events = [
                        json.loads(line)
                        for line in zf.read("0-trace.trace")
                        .decode("utf-8")
                        .splitlines()
                        if line.strip()
                    ]
                    assert any(ev.get("type") == "context-options" for ev in events)
                    assert any(ev.get("type") == "before" for ev in events)
        return True, "ok"

    rc = pb.finalize(
        staging,
        publish,
        tier="offline",
        opener_fn=_check_opened_trace,
    )
    assert rc == 0
    assert costs_slug in opened_slugs
    published_trace = publish / "bundle" / "playwright" / "traces" / costs_slug
    assert published_trace.is_file()
    with zipfile.ZipFile(published_trace, "r") as zf:
        assert not any(
            Path(name).suffix.lower() in {".woff2", ".dat", ".bin", ".jpeg", ""}
            for name in zf.namelist()
        )


def test_text_extension_member_with_nul_and_fixed_value_error_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    costs_slug = pb.TRACE_SLUG_BY_TITLE[pb.COSTS_SEEDED_IDENTITY]

    # 1. Text extension containing NUL byte is refused with fixed error_reason (no member/content leak)
    staging_nul, publish_nul = _build_green_staging(tmp_path / "nul_in_text")
    _make_trace_zip(
        staging_nul / "playwright" / "traces" / costs_slug,
        _clean_trace_members(
            {"resources/SECRET_MEMBER_NUL.json": b'{"ok":true}\x00SECRET_NUL_CONTENT'}
        ),
    )
    rc_nul = pb.finalize(
        staging_nul,
        publish_nul,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc_nul == 4
    assert not (publish_nul / "bundle").exists()
    diag_nul_text = (publish_nul / "diagnostic" / "finalize-failure.json").read_text(
        encoding="utf-8"
    )
    assert "SECRET_MEMBER_NUL" not in diag_nul_text
    assert "SECRET_NUL_CONTENT" not in diag_nul_text
    diag_nul = json.loads(diag_nul_text)
    assert diag_nul["reason"] == "packaging_error"
    assert diag_nul["error_type"] == "ValueError"
    assert diag_nul["error_reason"] == "unsupported binary member in trace archive"

    # 2. Nested zip exceeding max depth records its fixed ValueError reason
    staging_depth, publish_depth = _build_green_staging(tmp_path / "deep_zip")
    import io

    payload = b'{"ok":true}'
    for idx in range(pb._MAX_ZIP_DEPTH + 2):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"level{idx}.json" if idx == 0 else f"level{idx}.zip", payload)
        payload = buf.getvalue()
    (staging_depth / "playwright" / "traces" / costs_slug).write_bytes(payload)
    rc_depth = pb.finalize(
        staging_depth,
        publish_depth,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc_depth == 4
    diag_depth = json.loads(
        (publish_depth / "diagnostic" / "finalize-failure.json").read_text(
            encoding="utf-8"
        )
    )
    assert diag_depth["reason"] == "packaging_error"
    assert diag_depth["error_type"] == "ValueError"
    assert diag_depth["error_reason"] == "zip nesting depth exceeded"

    # 3. Arbitrary non-constant ValueError message must NOT be recorded in error_reason
    staging_arb, publish_arb = _build_green_staging(tmp_path / "arb_value_error")

    def _arb_boom(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("unexpected secret=SECRET_ARBITRARY_VALUE_ERROR")

    monkeypatch.setattr(pb, "rewrite_trace_zip", _arb_boom)
    rc_arb = pb.finalize(
        staging_arb,
        publish_arb,
        tier="offline",
        opener_fn=lambda _p: (True, "ok"),
    )
    assert rc_arb == 4
    diag_arb_text = (publish_arb / "diagnostic" / "finalize-failure.json").read_text(
        encoding="utf-8"
    )
    assert "SECRET_ARBITRARY_VALUE_ERROR" not in diag_arb_text
    diag_arb = json.loads(diag_arb_text)
    assert diag_arb["reason"] == "packaging_error"
    assert diag_arb["error_type"] == "ValueError"
    assert "error_reason" not in diag_arb


def _rewrite_screenshot_attachments(staging: Path, make: Any) -> None:
    results = staging / "playwright" / "results.json"
    payload = json.loads(results.read_text(encoding="utf-8"))
    for suite in payload["suites"]:
        for spec in suite["specs"]:
            owned = [
                shot
                for shot in pb.EXPECTED_SCREENSHOTS
                if pb.SCREENSHOT_OWNER_BY_NAME[shot] == spec["title"]
            ]
            result = spec["tests"][0]["results"][0]
            result["attachments"] = [
                att
                for att in result["attachments"]
                if not str(att.get("name", "")).startswith("screenshot")
            ]
            for shot in owned:
                result["attachments"].extend(make(staging, shot))
    results.write_text(json.dumps(payload), encoding="utf-8")


def _withheld(publish: Path) -> list[str]:
    manifest = json.loads(
        (publish / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    return manifest["sanitization"]["withheld"]


def test_screenshots_attached_by_path_only_are_withheld_as_untrusted(
    tmp_path: Path,
) -> None:
    # The shape CI's shot() produced: a path-based PNG attachment, no digest receipt.
    staging, publish = _build_green_staging(tmp_path)

    def path_only(root: Path, shot: str) -> list[dict[str, Any]]:
        return [
            {
                "name": f"screenshot-{Path(shot).stem}",
                "contentType": "image/png",
                "path": str(root / "playwright" / "screenshots" / shot),
            }
        ]

    _rewrite_screenshot_attachments(staging, path_only)
    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )

    assert rc == 1
    assert {
        f"playwright/screenshots/{shot}: untrusted_capture"
        for shot in pb.EXPECTED_SCREENSHOTS
    } <= set(_withheld(publish))


def test_screenshots_with_a_per_capture_digest_receipt_are_published(
    tmp_path: Path,
) -> None:
    # The shape shot() attaches: one `screenshot-receipt:<name>` JSON body per capture.
    staging, publish = _build_green_staging(tmp_path)

    def per_capture_receipt(root: Path, shot: str) -> list[dict[str, Any]]:
        raw = (root / "playwright" / "screenshots" / shot).read_bytes()
        return [
            {
                "name": f"screenshot-receipt:{Path(shot).stem}",
                "contentType": "application/json",
                "body": _b64_json(
                    {"name": shot, "sha256": hashlib.sha256(raw).hexdigest()}
                ),
            }
        ]

    _rewrite_screenshot_attachments(staging, per_capture_receipt)
    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )

    assert rc == 0
    published = publish / "bundle" / "playwright" / "screenshots"
    assert sorted(p.name for p in published.iterdir()) == sorted(
        pb.EXPECTED_SCREENSHOTS
    )


def test_auth_traces_recorded_as_trace_attachments_are_withheld_by_content(
    tmp_path: Path,
) -> None:
    # `--trace=on` leaves each trace as a `trace` attachment path, not under staging/traces.
    staging, publish = _build_green_staging(tmp_path)
    traces_dir = staging / "playwright" / "traces"
    recorded = tmp_path / "test-results"
    auth_slugs = {pb.TRACE_SLUG_BY_TITLE[t]: t for t in pb.AUTH_SEQUENCE_IDENTITIES}
    for slug in auth_slugs:
        _make_trace_zip(recorded / slug, _auth_trace_members())
        (traces_dir / slug).unlink()

    results = staging / "playwright" / "results.json"
    payload = json.loads(results.read_text(encoding="utf-8"))
    for suite in payload["suites"]:
        for spec in suite["specs"]:
            slug = pb.TRACE_SLUG_BY_TITLE.get(spec["title"])
            if slug in auth_slugs:
                spec["tests"][0]["results"][0]["attachments"].append(
                    {
                        "name": "trace",
                        "contentType": "application/zip",
                        "path": str(recorded / slug),
                    }
                )
    results.write_text(json.dumps(payload), encoding="utf-8")

    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )

    assert rc == 0
    for slug in auth_slugs:
        assert f"playwright/traces/{slug}: auth_sequence" in _withheld(publish)
        assert not (publish / "bundle" / "playwright" / "traces" / slug).exists()


def test_auth_traces_that_were_never_recorded_fail_browser_artifacts(
    tmp_path: Path,
) -> None:
    staging, publish = _build_green_staging(tmp_path)
    for title in pb.AUTH_SEQUENCE_IDENTITIES:
        (staging / "playwright" / "traces" / pb.TRACE_SLUG_BY_TITLE[title]).unlink()

    rc = pb.finalize(
        staging, publish, tier="offline", opener_fn=lambda _p: (True, "ok")
    )

    assert rc == 1
    manifest = json.loads(
        (publish / "bundle" / "verification-manifest.json").read_text(encoding="utf-8")
    )
    detail = manifest["receipts"]["browser_artifacts"]["detail"]
    for title in pb.AUTH_SEQUENCE_IDENTITIES:
        assert (
            f"auth-sequence trace not listed as withheld(auth_sequence): "
            f"{pb.TRACE_SLUG_BY_TITLE[title]}"
        ) in detail
