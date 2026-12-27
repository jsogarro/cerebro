"""Unit tests for E2E control-token handling, build-context exclusions, and BASE_URL overrides."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_top_level_e2e_modules_honor_base_url_override() -> None:
    probe = (
        "import importlib, json, sys\n"
        "mods = [\n"
        "  'tests.e2e.test_auth_e2e',\n"
        "  'tests.e2e.test_research_project_e2e',\n"
        "  'tests.e2e.test_tenant_isolation_e2e',\n"
        "  'tests.e2e.test_websocket_e2e',\n"
        "]\n"
        "out = {}\n"
        "for name in mods:\n"
        "  m = importlib.import_module(name)\n"
        "  out[name] = {'BASE_URL': m.BASE_URL}\n"
        "  if hasattr(m, 'WS_BASE_URL'):\n"
        "    out[name]['WS_BASE_URL'] = m.WS_BASE_URL\n"
        "print(json.dumps(out))\n"
    )

    def _run(
        extra_env: dict[str, str], unset: tuple[str, ...] = ()
    ) -> dict[str, dict[str, str]]:
        env = os.environ.copy()
        for key in unset:
            env.pop(key, None)
        env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=_REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    http_res = _run({"BASE_URL": "http://127.0.0.1:18000"}, unset=("WS_BASE_URL",))
    for mod_data in http_res.values():
        assert mod_data["BASE_URL"] == "http://127.0.0.1:18000"
    assert (
        http_res["tests.e2e.test_websocket_e2e"]["WS_BASE_URL"]
        == "ws://127.0.0.1:18000"
    )

    https_res = _run({"BASE_URL": "https://example.test:8443"}, unset=("WS_BASE_URL",))
    assert (
        https_res["tests.e2e.test_websocket_e2e"]["WS_BASE_URL"]
        == "wss://example.test:8443"
    )

    ws_override = _run(
        {"BASE_URL": "http://127.0.0.1:18000", "WS_BASE_URL": "ws://127.0.0.1:19999"}
    )
    assert (
        ws_override["tests.e2e.test_websocket_e2e"]["WS_BASE_URL"]
        == "ws://127.0.0.1:19999"
    )

    default_res = _run({}, unset=("BASE_URL", "WS_BASE_URL"))
    for mod_data in default_res.values():
        assert mod_data["BASE_URL"] == "http://localhost:8000"
    assert (
        default_res["tests.e2e.test_websocket_e2e"]["WS_BASE_URL"]
        == "ws://localhost:8000"
    )


def test_collecting_the_journeys_needs_no_control_credential(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("E2E_CONTROL_TOKEN", None)
    env["E2E_CONTROL_TOKEN_FILE"] = str(tmp_path / "does-not-exist")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "--no-cov",
            "tests/e2e/journeys",
        ],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "tests/e2e/journeys/" in proc.stdout


def test_importing_the_harness_reads_no_credential(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("E2E_CONTROL_TOKEN", None)
    env["E2E_CONTROL_TOKEN_FILE"] = str(tmp_path / "missing-token")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import tests.e2e.journeys.harness as h\n"
                "assert not hasattr(h, 'CONTROL_TOKEN'), 'CONTROL_TOKEN must not exist'\n"
            ),
        ],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_a_control_request_without_a_credential_fails_naming_both_sources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.e2e.journeys import harness

    missing = tmp_path / "absent-token"
    monkeypatch.delenv("E2E_CONTROL_TOKEN", raising=False)
    monkeypatch.setenv("E2E_CONTROL_TOKEN_FILE", str(missing))

    with pytest.raises(harness.ControlTokenUnavailable) as exc_info:
        harness.control_headers()

    message = str(exc_info.value)
    assert "E2E_CONTROL_TOKEN" in message
    assert str(missing) in message


def test_the_environment_token_wins_over_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.e2e.journeys import harness

    token_file = tmp_path / "token"
    token_file.write_text("file-token-" + "b" * 32, encoding="utf-8")
    env_token = "env-token-" + "a" * 32
    monkeypatch.setenv("E2E_CONTROL_TOKEN", env_token)
    monkeypatch.setenv("E2E_CONTROL_TOKEN_FILE", str(token_file))

    assert harness.control_token() == env_token
    assert harness.control_headers() == {"X-E2E-Control-Token": env_token}


def test_the_file_is_used_when_the_variable_is_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.e2e.journeys import harness

    file_token = "file-token-" + "c" * 32
    token_file = tmp_path / "token"
    token_file.write_text(file_token + "\n", encoding="utf-8")
    monkeypatch.delenv("E2E_CONTROL_TOKEN", raising=False)
    monkeypatch.setenv("E2E_CONTROL_TOKEN_FILE", str(token_file))

    assert harness.control_token() == file_token
    assert harness.control_headers() == {"X-E2E-Control-Token": file_token}


def test_the_generated_token_file_is_private(tmp_path: Path) -> None:
    from tests.e2e.stack_fixtures.control import write_private_token_file

    target = tmp_path / "nested" / "token"
    uid = os.getuid()
    gid = os.getgid()
    token = "d" * 48

    write_private_token_file(target, token, owner_uid=uid, owner_gid=gid)

    st = target.stat()
    assert stat.S_IMODE(st.st_mode) == 0o600
    assert st.st_uid == uid
    assert st.st_gid == gid
    assert target.read_text(encoding="utf-8").strip() == token


def test_credential_and_staging_paths_are_excluded_from_both_build_contexts() -> None:
    root_lines = {
        line.strip()
        for line in (_REPO_ROOT / ".dockerignore")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for entry in (".e2e-run/", "proof-artifacts/", "test-results/"):
        assert entry in root_lines, f"missing {entry!r} in root .dockerignore"

    web_ignore = _REPO_ROOT / "cerebro" / "web" / ".dockerignore"
    assert web_ignore.is_file(), "cerebro/web/.dockerignore is missing"
    web_lines = {
        line.strip()
        for line in web_ignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for entry in ("test-results", "playwright-report", "blob-report"):
        assert entry in web_lines, f"missing {entry!r} in cerebro/web/.dockerignore"


async def test_isolation_assertions_require_all_five_egress_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e import test_stack_isolation

    partial = [
        {
            "name": "example",
            "host": "example.com",
            "port": 443,
            "reachable": False,
            "error": "unreachable",
        },
        {
            "name": "otlp-sink",
            "host": "otlp-sink",
            "port": 4318,
            "reachable": True,
            "error": None,
        },
    ]

    async def _fake_targets() -> list[dict[str, object]]:
        return partial

    monkeypatch.setattr(test_stack_isolation, "_egress_targets", _fake_targets)

    with pytest.raises(AssertionError):
        await test_stack_isolation.test_the_api_cannot_reach_an_external_host()
    with pytest.raises(AssertionError):
        await test_stack_isolation.test_the_probe_can_succeed()


async def test_control_app_enforces_token_via_single_app_wide_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from fastapi import FastAPI

    from tests.e2e.stack_fixtures.control import (
        build_dispatcher,
        control_router,
        maybe_build_control_app,
    )

    token = "a" * 48
    monkeypatch.setenv("E2E_CONTROL", "1")
    monkeypatch.setenv("E2E_CONTROL_TOKEN", token)
    monkeypatch.setenv("E2E_STACK_ID", "unit-stack")

    product = FastAPI()
    control = maybe_build_control_app(product)
    assert control is not None
    assert not control_router().dependencies
    dispatcher = build_dispatcher(product, control)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=dispatcher), base_url="http://test"
    ) as client:
        assert (await client.get("/__e2e__/stack-id")).status_code == 404
        assert (
            await client.get(
                "/__e2e__/stack-id", headers={"X-E2E-Control-Token": "0" * 48}
            )
        ).status_code == 404
        ok = await client.get(
            "/__e2e__/stack-id", headers={"X-E2E-Control-Token": token}
        )
        assert ok.status_code == 200
        assert ok.json() == {"stack_id": "unit-stack"}

        # Dropping the single app-wide middleware must immediately expose the route
        # (proving no redundant route-level token dependency masks M5).
        control.user_middleware.clear()
        control.middleware_stack = None
        assert (await client.get("/__e2e__/stack-id")).status_code == 200
        assert (
            await client.get(
                "/__e2e__/stack-id", headers={"X-E2E-Control-Token": "0" * 48}
            )
        ).status_code == 200
