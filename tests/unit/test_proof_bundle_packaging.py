"""Unit tests for proof_bundle sanitization, packaging, and atomic promotion."""

from __future__ import annotations

import base64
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

    # JUnit + Playwright JSON
    _write_junit(
        staging / "junit" / "python-e2e.xml",
        python_cases if python_cases is not None else _green_python_cases(),
    )
    (staging / "junit" / "playwright.xml").write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pw" tests="11" failures="0" errors="0" skipped="0"/></testsuites>',
        encoding="utf-8",
    )
    _write_playwright_json(
        staging / "playwright" / "results.json",
        _green_playwright_payload(overrides=pw_overrides),
    )

    # Screenshots
    shots_dir = staging / "playwright" / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    for shot in pb.EXPECTED_SCREENSHOTS:
        (shots_dir / shot).write_bytes(b"\x89PNG\r\n\x1a\n")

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
