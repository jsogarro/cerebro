"""Entry guards of the budget-capped live Gemini smoke.

None of these tests makes a network call or starts a container: the script runs
against stub ``docker`` and ``curl`` binaries, and the live app is imported in a
subprocess so each refusal is observed at import, as the stack would see it.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from scripts import proof_bundle
from tests.e2e.live import test_live_smoke as live

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "run_live_smoke.sh"
LIVE_COMPOSE = REPO_ROOT / "docker-compose.live.yml"
SYNTHETIC_KEY = "synthetic-key-for-live-smoke-tests"
CONTROL_TOKEN = "c" * 48

_DOCKER_STUB = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
record = {"tool": "docker", "args": args, "project": os.environ["COMPOSE_PROJECT_NAME"]}
if "up" in args:
    root = Path(os.environ["E2E_PROOF_ROOT"])
    record["needles"] = {
        p.name: p.read_text().strip() for p in root.glob("*/staging/needles/*.txt")
    }
    record["control_token_env"] = os.environ.get("LIVE_CONTROL_TOKEN", "")
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps(record) + "\\n")
if os.environ.get("STUB_FORBID") == "1":
    sys.exit(99)
if "down" in args and os.environ.get("STUB_FAIL_PAID_DOWN"):
    with open(os.environ["STUB_LOG"]) as log:
        if sum("up" in json.loads(line)["args"] for line in log) == 2:
            sys.exit(1)
if "config" in args and "--quiet" not in args:
    print("GEMINI_API_KEY=" + os.environ.get("GEMINI_API_KEY", ""))
"""

_CURL_STUB = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps({"tool": "curl", "args": args}) + "\\n")
if os.environ.get("STUB_FORBID") == "1":
    sys.exit(99)
if "-" in args:
    config = sys.stdin.read()
    curlrc = Path.home() / ".curlrc"
    if args[0] != "-q" and curlrc.exists() and "verbose" in curlrc.read_text():
        print(config, file=sys.stderr)
url = next((a for a in args if a.startswith("http")), "")
if url.endswith("/ready"):
    body = {"status": "ok", "checks": {"grammar": "disabled"}}
elif url.endswith("/__live__/limits"):
    body = {"live": True, "interactions_api": False, "daily_cap_usd": "0"}
elif url.endswith("/api/v1/auth/register"):
    body = {"tokens": {"access_token": "dry-account-token"}}
elif url.endswith("/api/v1/critique-config"):
    body = {"enabled": os.environ.get("STUB_CRITIQUE_DISABLED") != "1"}
elif url.endswith("/api/v1/costs"):
    body = {"daily_budget_limit_usd": "0", "runs": [], "known_calls": 0, "open_calls": 0, "unknown_calls": 0}
elif "generativelanguage.googleapis.com" in url:
    body = {"models": [{"name": "models/gemini-2.5-flash"}]}
else:
    body = {}
print(json.dumps(body))
"""

_PYTEST_STUB = """#!/usr/bin/env python3
import json, os, sys

with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps({"tool": "pytest", "args": sys.argv[1:]}) + "\\n")
"""

_TOOLS = (
    "awk",
    "basename",
    "bash",
    "cat",
    "chmod",
    "cp",
    "cut",
    "date",
    "dirname",
    "env",
    "grep",
    "head",
    "ls",
    "mkdir",
    "mv",
    "openssl",
    "python3",
    "rm",
    "sed",
    "sh",
    "sleep",
    "tail",
    "tee",
    "tr",
    "git",
)


def _executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class Sandbox:
    """A repository stand-in whose ``scripts`` are the real ones, with stubbed tools."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.home = root / "home"
        self.home.mkdir()
        (root / "scripts").symlink_to(REPO_ROOT / "scripts")
        stubs, safe = root / "stubs", root / "safe_bin"
        stubs.mkdir()
        safe.mkdir()
        for tool in _TOOLS:
            found = shutil.which(tool)
            if found:
                (safe / tool).symlink_to(found)
        _executable(stubs / "docker-gate", '#!/bin/sh\nexec "$@"\n'.replace("\n", "\n"))
        _executable(stubs / "docker", _DOCKER_STUB)
        _executable(stubs / "curl", _CURL_STUB)
        _executable(stubs / "pytest-stub", _PYTEST_STUB)
        _executable(
            stubs / "date",
            '#!/bin/sh\nif [ "$2" = "+%s" ]; then echo "${STUB_EPOCH:-43200}"; else exec "'
            + str(safe / "date")
            + '" "$@"; fi\n',
        )
        self.log = root / "calls.jsonl"
        self.proof_root = root / "proof"
        self.path = f"{stubs}:{safe}"
        self.stubs = stubs

    def run(
        self,
        *args: str,
        env: dict[str, str] | None = None,
        key: str | None = SYNTHETIC_KEY,
        forbid_tools: bool = False,
        xtrace: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        environment = {
            "PATH": self.path,
            "HOME": str(self.home),
            "STUB_LOG": str(self.log),
            "E2E_PROOF_ROOT": str(self.proof_root),
            "E2E_PYTEST_CMD": str(self.stubs / "pytest-stub"),
            "E2E_PYTHON_CMD": sys.executable,
            "STUB_FORBID": "1" if forbid_tools else "0",
        }
        if key is not None:
            environment["GEMINI_API_KEY"] = key
        environment.update(env or {})
        return subprocess.run(
            [
                "bash",
                *(["-x"] if xtrace else []),
                str(self.root / "scripts" / "run_live_smoke.sh"),
                *args,
            ],
            cwd=self.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def calls(self) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]


@pytest.fixture(name="sandbox")
def sandbox_fixture(tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path)


@pytest.mark.parametrize("variable", ["CI", "GITHUB_ACTIONS"])
@pytest.mark.parametrize("value", ["true", ""])
def test_refuses_under_ci(sandbox: Sandbox, variable: str, value: str) -> None:
    result = sandbox.run("--yes-spend", env={variable: value}, forbid_tools=True)

    assert result.returncode == 2
    assert sandbox.calls() == []


def test_refuses_without_explicit_spend_flag(sandbox: Sandbox) -> None:
    result = sandbox.run(forbid_tools=True)

    assert result.returncode == 2
    assert sandbox.calls() == []


@pytest.mark.parametrize("cap", ["0.26", "0.25000000000000001", "5", "abc", "0"])
def test_refuses_a_cap_above_the_hard_maximum(sandbox: Sandbox, cap: str) -> None:
    result = sandbox.run("--yes-spend", "--max-usd", cap, forbid_tools=True)

    assert result.returncode == 2
    assert sandbox.calls() == []


def test_refuses_without_a_key(sandbox: Sandbox) -> None:
    result = sandbox.run("--yes-spend", key=None, forbid_tools=True)

    assert result.returncode == 2
    assert sandbox.calls() == []


def test_reads_the_key_from_the_home_env_file_by_name(sandbox: Sandbox) -> None:
    (sandbox.home / ".env").write_text(
        f"OTHER=1\nGEMINI_API_KEY={SYNTHETIC_KEY}\nGEMINI_API_KEY_BACKUP=wrong\n"
    )

    result = sandbox.run("--yes-spend", key=None)

    needles = {
        p.name: p.read_text().strip()
        for p in sandbox.proof_root.glob("*/staging/needles/*.txt")
    }
    assert SYNTHETIC_KEY in needles.values(), result.stderr
    assert "wrong" not in needles.values()


def test_the_key_never_appears_in_output_or_arguments(sandbox: Sandbox) -> None:
    result = sandbox.run("--yes-spend")

    assert sandbox.calls(), "the script never reached its tools"
    assert SYNTHETIC_KEY not in result.stdout + result.stderr
    for call in sandbox.calls():
        assert not any(SYNTHETIC_KEY in arg for arg in call["args"]), call


@pytest.mark.parametrize("xtrace", [True, False], ids=["bash-x", "verbose-curlrc"])
def test_model_lookup_keeps_key_out_of_diagnostics(
    sandbox: Sandbox, xtrace: bool
) -> None:
    if not xtrace:
        (sandbox.home / ".curlrc").write_text("verbose\n")
    result = sandbox.run("--yes-spend", xtrace=xtrace)
    assert any(
        "generativelanguage.googleapis.com" in str(c["args"]) for c in sandbox.calls()
    )
    assert SYNTHETIC_KEY not in result.stdout + result.stderr


def test_paid_teardown_failure_reports_project_and_fails(sandbox: Sandbox) -> None:
    python = sandbox.stubs / "python-with-passing-finalizer"
    _executable(
        python,
        '#!/bin/sh\nif [ "$2" = finalize ]; then exit 0; fi\nexec "'
        + sys.executable
        + '" "$@"\n',
    )
    result = sandbox.run(
        "--yes-spend", env={"E2E_PYTHON_CMD": str(python), "STUB_FAIL_PAID_DOWN": "1"}
    )
    assert result.returncode != 0
    assert any(c["tool"] == "pytest" for c in sandbox.calls())
    down = [c for c in sandbox.calls() if "down" in c["args"]]
    assert len(down) == 2
    assert down[-1]["project"] in result.stderr


@pytest.mark.parametrize(
    ("second", "refused"), [(85499, False), (85500, True), (86399, True)]
)
def test_runner_checks_time_to_utc_midnight(
    sandbox: Sandbox, second: int, refused: bool
) -> None:
    result = sandbox.run("--yes-spend", env={"STUB_EPOCH": str(second)})
    if refused:
        assert result.returncode == 2
        assert "UTC midnight" in result.stderr
        assert sandbox.calls() == []
    else:
        assert any(c["tool"] == "pytest" for c in sandbox.calls())


def test_compose_validation_is_quiet(sandbox: Sandbox) -> None:
    result = sandbox.run("--yes-spend")

    (config_call, *_) = [
        c for c in sandbox.calls() if c["tool"] == "docker" and "config" in c["args"]
    ]
    assert "--quiet" in config_call["args"]
    assert SYNTHETIC_KEY not in result.stdout + result.stderr


def test_the_control_token_and_key_are_needles_before_the_stack_starts(
    sandbox: Sandbox,
) -> None:
    sandbox.run("--yes-spend")

    first_up = next(
        c for c in sandbox.calls() if c["tool"] == "docker" and "up" in c["args"]
    )
    needles = set(first_up["needles"].values())
    assert SYNTHETIC_KEY in needles
    assert len(first_up["control_token_env"]) >= 32
    assert first_up["control_token_env"] in needles


def test_dry_boot_stops_before_model_listing_or_paid_stack(sandbox: Sandbox) -> None:
    result = sandbox.run("--yes-spend", env={"LIVE_SMOKE_DRY_BOOT": "1"})
    calls = sandbox.calls()
    assert len([call for call in calls if "up" in call["args"]]) == 1
    assert all(
        "generativelanguage.googleapis.com" not in str(call["args"]) for call in calls
    )
    assert all(call["tool"] != "pytest" for call in calls)
    assert any(arg.endswith("/api/v1/costs") for call in calls for arg in call["args"])
    assert result.returncode == 0, result.stderr


def test_dry_boot_runs_just_before_utc_midnight(sandbox: Sandbox) -> None:
    result = sandbox.run(
        "--yes-spend", env={"LIVE_SMOKE_DRY_BOOT": "1", "STUB_EPOCH": "86399"}
    )
    assert result.returncode == 0, result.stderr
    assert all(call["tool"] != "pytest" for call in sandbox.calls())


def test_disabled_critique_refuses_before_the_paid_stack(sandbox: Sandbox) -> None:
    result = sandbox.run("--yes-spend", env={"STUB_CRITIQUE_DISABLED": "1"})
    assert result.returncode == 2
    assert len([call for call in sandbox.calls() if "up" in call["args"]]) == 1
    assert any(
        arg.endswith("/api/v1/critique-config")
        for call in sandbox.calls()
        for arg in call["args"]
    )


def _app_env(**overrides: str) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "CI",
            "GITHUB_ACTIONS",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "DEEPSEEK_API_KEY",
            "OPENROUTER_API_KEY",
            "LANGCHAIN_GOOGLE_USE_INTERACTIONS_API",
        }
    }
    env.update(
        {
            "LIVE_SMOKE_ACK_SPEND": "1",
            "LIVE_SMOKE_MAX_USD": "0.05",
            "LIVE_CONTROL_TOKEN": CONTROL_TOKEN,
            "GEMINI_API_KEY": SYNTHETIC_KEY,
            "GEMINI_MODEL": "gemini-2.5-flash",
            "NO_PROXY": "127.0.0.1",
        }
    )
    compose_env = _live_environment()
    env["RESEARCH_WORKFLOW_PROVIDER"] = compose_env["RESEARCH_WORKFLOW_PROVIDER"]
    cap = compose_env.get("COST_DAILY_BUDGET_LIMIT")
    if cap is None:
        env.pop("COST_DAILY_BUDGET_LIMIT", None)
    else:
        env["COST_DAILY_BUDGET_LIMIT"] = cap.replace(
            "${LIVE_SMOKE_MAX_USD:?}", env["LIVE_SMOKE_MAX_USD"]
        )
    env.update(overrides)
    return env


def _import_live_app(
    env: dict[str, str], *, before: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", f"{before}\nimport tests.e2e.live_stack_app"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def test_the_live_app_imports_with_a_valid_environment_and_serves_its_limits() -> None:
    probe = (
        "import asyncio, json, httpx\n"
        "from tests.e2e import live_stack_app as m\n"
        "async def main():\n"
        "    transport = httpx.ASGITransport(app=m.app)\n"
        "    async with httpx.AsyncClient(transport=transport, base_url='http://t') as c:\n"
        "        anon = await c.get('/__live__/limits')\n"
        "        authed = await c.get('/__live__/limits', "
        f"headers={{'X-Live-Control-Token': '{CONTROL_TOKEN}'}})\n"
        "        print(json.dumps([anon.status_code, authed.status_code, authed.json()]))\n"
        "asyncio.run(main())\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=_app_env(),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    anon, authed, limits = json.loads(result.stdout.strip().splitlines()[-1])
    assert (anon, authed) == (404, 200)
    assert limits == {
        "live": True,
        "research_provider": "gemini",
        "model": "gemini-2.5-flash",
        "serving_model": "gemini-3.5-flash-lite",
        "interactions_api": False,
        "daily_cap_usd": "0.05",
    }


@pytest.mark.parametrize("token", ["", "short"])
def test_importing_the_live_app_refuses_without_a_control_token(token: str) -> None:
    result = _import_live_app(_app_env(LIVE_CONTROL_TOKEN=token))

    assert result.returncode != 0
    assert "LIVE_CONTROL_TOKEN must be at least 32 characters" in result.stderr


@pytest.mark.parametrize("variable", ["CI", "GITHUB_ACTIONS"])
@pytest.mark.parametrize("value", ["true", ""])
def test_importing_the_live_app_refuses_under_ci(variable: str, value: str) -> None:
    result = _import_live_app(_app_env(**{variable: value}))

    assert result.returncode != 0
    assert f"{variable} is set" in result.stderr


def test_importing_the_live_app_refuses_without_the_acknowledgement() -> None:
    result = _import_live_app(_app_env(LIVE_SMOKE_ACK_SPEND=""))

    assert result.returncode != 0
    assert "LIVE_SMOKE_ACK_SPEND must be 1" in result.stderr


@pytest.mark.parametrize("cap", ["0.26", "abc", ""])
def test_importing_the_live_app_refuses_a_cap_above_the_maximum(cap: str) -> None:
    result = _import_live_app(_app_env(LIVE_SMOKE_MAX_USD=cap))

    assert result.returncode != 0
    assert "LIVE_SMOKE_MAX_USD must be a number" in result.stderr


@pytest.mark.parametrize("value", ["true", "false"])
def test_importing_the_live_app_refuses_the_interactions_api_variable(
    value: str,
) -> None:
    result = _import_live_app(_app_env(LANGCHAIN_GOOGLE_USE_INTERACTIONS_API=value))

    assert result.returncode != 0
    assert "LANGCHAIN_GOOGLE_USE_INTERACTIONS_API must not be set" in result.stderr


def test_importing_the_live_app_refuses_a_chat_that_routes_to_interactions() -> None:
    result = _import_live_app(
        _app_env(),
        before=(
            "from langchain_google_genai import ChatGoogleGenerativeAI\n"
            "ChatGoogleGenerativeAI._use_interactions_api = "
            "lambda self, kwargs: True\n"
        ),
    )

    assert result.returncode != 0
    assert "a product chat routes to the Interactions API" in result.stderr
    assert "LANGCHAIN_GOOGLE_USE_INTERACTIONS_API" not in result.stderr


def test_importing_the_live_app_refuses_a_daily_cap_that_is_not_the_smoke_cap() -> None:
    result = _import_live_app(_app_env(COST_DAILY_BUDGET_LIMIT="100"))

    assert result.returncode != 0
    assert "COST_DAILY_BUDGET_LIMIT must equal LIVE_SMOKE_MAX_USD" in result.stderr


def test_importing_the_live_app_refuses_a_research_provider_other_than_gemini() -> None:
    result = _import_live_app(
        _app_env(RESEARCH_WORKFLOW_PROVIDER="deepseek", DEEPSEEK_API_KEY=SYNTHETIC_KEY)
    )

    assert result.returncode != 0
    assert "RESEARCH_WORKFLOW_PROVIDER must be gemini" in result.stderr


class _LimitsServer:
    """A stack stand-in whose only route is ``/__live__/limits``."""

    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.requests: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                outer.requests.append(self.path)
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, fmt: str, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}"

    def __enter__(self) -> _LimitsServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (404, {"detail": "Not Found"}),
        (
            200,
            {
                "live": True,
                "interactions_api": False,
                "daily_cap_usd": "100",
            },
        ),
    ],
    ids=["no-live-limits", "cap-above-maximum"],
)
def test_the_live_test_refuses_a_stack_without_the_live_limits(
    status: int, body: dict[str, Any]
) -> None:
    with _LimitsServer(status, body) as stack:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--no-cov",
                "-p",
                "no:cacheprovider",
                "-m",
                "live_eval",
                "tests/e2e/live/test_live_smoke.py",
            ],
            cwd=REPO_ROOT,
            env={**_app_env(), "BASE_URL": stack.url},
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )

    assert result.returncode != 0
    assert "live limits" in result.stdout + result.stderr
    assert stack.requests == ["/__live__/limits"]


def _live_environment() -> dict[str, str]:
    document = yaml.safe_load(LIVE_COMPOSE.read_text(encoding="utf-8"))
    environment = document["services"]["api"]["environment"]
    return dict(item.split("=", 1) for item in environment if "=" in item)


@pytest.mark.parametrize("marker", ["CI", "GITHUB_ACTIONS"])
@pytest.mark.parametrize("value", ["true", ""])
def test_merged_live_compose_forwards_ci_marker(marker: str, value: str) -> None:
    result = subprocess.run(
        [
            "docker",
            "compose",
            "--env-file",
            os.devnull,
            "-f",
            "docker-compose.yml",
            "-f",
            str(LIVE_COMPOSE),
            "config",
            "--format",
            "json",
        ],
        cwd=REPO_ROOT,
        env={
            "HOME": str(Path.home()),
            "PATH": os.environ["PATH"],
            "GEMINI_API_KEY": SYNTHETIC_KEY,
            "LIVE_CONTROL_TOKEN": CONTROL_TOKEN,
            "LIVE_SMOKE_MAX_USD": "0.05",
            "LIVE_ENCRYPTION_KEY": "synthetic",
            marker: value,
        },
        capture_output=True,
        text=True,
        check=True,
    )
    environment = json.loads(result.stdout)["services"]["api"]["environment"]
    assert environment[marker] == value
    other = "GITHUB_ACTIONS" if marker == "CI" else "CI"
    assert environment.get(other) is None


def test_the_live_compose_passes_only_the_gemini_key_and_disables_revision() -> None:
    environment = _live_environment()

    assert environment["GEMINI_API_KEY"] == "${GEMINI_API_KEY:?}"
    assert environment["DEEPSEEK_API_KEY"] == ""
    assert environment["OPENROUTER_API_KEY"] == ""
    assert environment["DOCUMENT_REVISION_ENABLED"] == "false"
    assert environment["DOCUMENT_ENCRYPTION_KEY"] == "${LIVE_ENCRYPTION_KEY:?}"
    assert environment["MEMORY_ENCRYPTION_KEY"] == "${LIVE_ENCRYPTION_KEY:?}"
    assert (
        environment["PROVIDER_TERMS_VERIFIED_ON"] == "${PROVIDER_TERMS_VERIFIED_ON:-}"
    )


def test_the_live_compose_selects_gemini_and_caps_the_day() -> None:
    environment = _live_environment()
    text = LIVE_COMPOSE.read_text(encoding="utf-8")

    assert environment["RESEARCH_WORKFLOW_PROVIDER"] == "gemini"
    assert environment["COST_DAILY_BUDGET_LIMIT"] == "${LIVE_SMOKE_MAX_USD:?}"
    assert environment["GEMINI_MODEL"] == "gemini-2.5-flash"
    assert environment["GEMINI_MAX_TOKENS"] == "2048"
    assert environment["RUN_MAX_DAILY_PER_ORG"] == "2"
    assert environment["RUN_MAX_CONCURRENT_PER_ORG"] == "1"
    assert "LANGCHAIN_GOOGLE_USE_INTERACTIONS_API" not in text
    assert "CLAIM_SUPPORT_FIXTURE" not in text
    assert "tests.e2e.live_stack_app:app" in text


LIMITS = {
    "daily_cap_usd": "0.25",
    "model": "gemini-2.5-flash",
    "serving_model": "gemini-3.5-flash-lite",
}


@pytest.fixture
def authorized_limits(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    for marker in ("CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(marker, raising=False)
    monkeypatch.setenv("LIVE_SMOKE_ACK_SPEND", "1")
    monkeypatch.setenv("LIVE_SMOKE_MAX_USD", "0.05")
    monkeypatch.setattr(live.time, "time", lambda: 43200)
    return {
        **LIMITS,
        "daily_cap_usd": "0.0500",
        "research_provider": "gemini",
        "live": True,
        "interactions_api": False,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("daily_cap_usd", "0.06"),
        ("daily_cap_usd", "0.04"),
        ("research_provider", "deepseek"),
        ("model", "other"),
        ("serving_model", "other"),
    ],
)
def test_fixture_refuses_unauthorized_limits(
    authorized_limits: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    with _LimitsServer(200, {**authorized_limits, field: value}) as stack:
        monkeypatch.setattr(live, "BASE_URL", stack.url)
        with pytest.raises(pytest.fail.Exception, match="live limits"):
            live.live_limits.__wrapped__()
    assert stack.requests == ["/__live__/limits"]


@pytest.mark.parametrize(
    ("second", "refused"), [(85499, False), (85500, True), (86399, True)]
)
def test_fixture_checks_time_to_utc_midnight(
    authorized_limits: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    second: int,
    refused: bool,
) -> None:
    monkeypatch.setattr(live.time, "time", lambda: second)
    with _LimitsServer(200, authorized_limits) as stack:
        monkeypatch.setattr(live, "BASE_URL", stack.url)
        if refused:
            with pytest.raises(pytest.fail.Exception, match="UTC midnight"):
                live.live_limits.__wrapped__()
        else:
            assert live.live_limits.__wrapped__() == authorized_limits


OUTCOME = {
    "research": {
        "run_id": "run-1",
        "run_status": "succeeded",
        "citation_verified": "none_minted",
    },
    "critique": {"critique_id": "c-1", "status": "succeeded", "findings": 2},
}


def _entry(kind: str, owner_id: str, calls: int, **overrides: Any) -> dict[str, Any]:
    entry = {
        "owner_kind": kind,
        "owner_id": owner_id,
        "call_count": calls,
        "unknown_call_count": 0,
        "open_call_count": 0,
        "total_counted_tokens": 100,
        "total_counted_cost_usd": "0.01000000",
    }
    return {**entry, **overrides}


def _costs(*runs: dict[str, Any]) -> dict[str, Any]:
    return {
        "daily_budget_limit_usd": "0.25000000",
        "total_counted_cost_usd": "0.02000000",
        "total_counted_tokens": 200,
        "known_calls": sum(r["call_count"] for r in runs),
        "unknown_calls": 0,
        "open_calls": 0,
        "cap_exceeded": False,
        "runs": list(runs),
    }


def proofs(
    receipts: dict[str, dict[str, Any]], spend: dict[str, Any]
) -> dict[str, str]:
    return {
        "live_spend": proof_bundle.live_spend_receipt(spend).status,
        "live_research": proof_bundle.live_research_receipt(
            receipts.get("live_research"), spend
        ).status,
        "live_critique": proof_bundle.live_critique_receipt(
            receipts.get("live_critique"), spend
        ).status,
    }


async def test_refused_critique_preserves_output_and_records_budget_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_STAGING", str(tmp_path))
    critique = {
        "status": "failed",
        "findings": [],
        "role_outcomes": {"methods": {"error_type": "DailySpendCapExceededError"}},
    }
    responses = {
        "/api/v1/documents": (201, {"id": "doc"}),
        "/api/v1/critique-config": (
            200,
            {"model_id": "test", "hosts": [], "consents": [{"version": "v1"}]},
        ),
        "/api/v1/documents/doc/critiques": (202, {"id": "job"}),
        "/api/v1/critiques/job": (200, critique),
    }

    def respond(request: httpx.Request) -> httpx.Response:
        status, body = responses[request.url.path]
        return httpx.Response(status, json=body)

    account = live.Account("test@example.com", "user", "org", {}, "token")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://stack"
    ) as client:
        with pytest.raises(AssertionError):
            await live._critique(client, account, {})
    assert json.loads((tmp_path / "live/critique-output.json").read_text()) == critique
    assert (tmp_path / "live/budget_refusal.json").is_file()


def test_the_live_receipts_pass_the_bundle_checks_for_a_clean_run() -> None:
    costs = _costs(
        _entry("research_run", "run-1", 1), _entry("document_job", "critique:c-1", 5)
    )

    receipts = live.build_receipts(costs, LIMITS, OUTCOME)

    assert proofs(receipts, receipts["live_spend"]) == {
        "live_spend": "pass",
        "live_research": "pass",
        "live_critique": "pass",
    }


def test_a_critique_with_too_few_journaled_calls_fails_its_receipt() -> None:
    costs = _costs(
        _entry("research_run", "run-1", 1), _entry("document_job", "critique:c-1", 4)
    )

    receipts = live.build_receipts(costs, LIMITS, OUTCOME)

    assert proofs(receipts, receipts["live_spend"])["live_critique"] == "fail"


def test_an_unknown_call_fails_the_spend_receipt() -> None:
    costs = _costs(
        _entry("research_run", "run-1", 1, unknown_call_count=1),
        _entry("document_job", "critique:c-1", 5),
    )
    costs["unknown_calls"] = 1

    receipts = live.build_receipts(costs, LIMITS, OUTCOME)

    assert proofs(receipts, receipts["live_spend"])["live_spend"] == "fail"


def test_a_path_that_never_reached_the_journal_has_no_receipt() -> None:
    costs = _costs(_entry("research_run", "run-1", 1))

    receipts = live.build_receipts(costs, LIMITS, OUTCOME)

    assert "live_critique" not in receipts
    assert proofs(receipts, receipts["live_spend"])["live_critique"] == "missing"
