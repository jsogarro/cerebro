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
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from scripts import proof_bundle
from src.auth.models import RegisterRequest
from src.auth.password_service import PasswordService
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
    record["openrouter_key_env"] = os.environ.get("OPENROUTER_API_KEY", "")
    record["live_judge_key_env"] = os.environ.get("LIVE_JUDGE_API_KEY", "")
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
record = {"tool": "curl", "args": args}
if "@-" in args:
    record["body"] = sys.stdin.read()
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps(record) + "\\n")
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
    log.write(
        json.dumps(
            {
                "tool": "pytest",
                "args": sys.argv[1:],
                "research_only": os.environ.get("LIVE_SMOKE_RESEARCH_ONLY", ""),
                "judge_max_usd": os.environ.get("LIVE_SMOKE_JUDGE_MAX_USD", ""),
                "has_judge_key": bool(os.environ.get("LIVE_JUDGE_API_KEY", "")),
                "has_gemini_key": bool(os.environ.get("GEMINI_API_KEY", "")),
            }
        )
        + "\\n"
    )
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


@pytest.mark.parametrize(
    "hex_output",
    [
        None,
        "0123456789abcdef00001111",
        "abcdefabcdefabcdefabcdef",
    ],
    ids=["real-openssl", "sequential-and-repeating-hex", "hex-without-digits"],
)
def test_dry_boot_registration_passes_password_strength_validation(
    sandbox: Sandbox, hex_output: str | None
) -> None:
    if hex_output is not None:
        _executable(
            sandbox.stubs / "openssl",
            '#!/bin/sh\nif [ "$1" = rand ] && [ "$2" = -hex ]; then '
            f'printf "%s\\n" "{hex_output}"; '
            f'else exec "{sandbox.root / "safe_bin" / "openssl"}" "$@"; fi\n',
        )

    result = sandbox.run("--yes-spend", env={"LIVE_SMOKE_DRY_BOOT": "1"})

    assert result.returncode == 0, result.stderr
    register_call = next(
        call
        for call in sandbox.calls()
        if call["tool"] == "curl"
        and any(arg.endswith("/api/v1/auth/register") for arg in call["args"])
    )
    request = RegisterRequest.model_validate(json.loads(register_call["body"]))
    validation = PasswordService(check_breaches=False).validate_password_strength(
        request.password, username=request.username, email=request.email
    )
    assert validation["valid"] is True, validation["issues"]
    assert len(request.password.encode("utf-8")) <= 72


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
    assert environment["LIVE_SMOKE_RESEARCH_ONLY"] == "${LIVE_SMOKE_RESEARCH_ONLY:-0}"
    assert environment["LIVE_SMOKE_JUDGE_MAX_USD"] == "${LIVE_SMOKE_JUDGE_MAX_USD:-}"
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


def _write_live_research_staging(
    staging: Path,
    *,
    exit_code: int = 0,
    junit_xml: str | None = None,
    citation_verified: Any = True,
    db_status: str = "ok",
    otel_spans: list[dict[str, Any]] | None = None,
    unknown_calls: int = 0,
    extra_live_file: tuple[str, str] | None = None,
) -> None:
    for subdir in ("exit", "needles", "junit", "report", "snapshots", "otel", "live"):
        (staging / subdir).mkdir(parents=True, exist_ok=True)
    (staging / "needles" / "control.txt").write_text(f"{CONTROL_TOKEN}\n")
    (staging / "exit" / "live_smoke.code").write_text(f"{exit_code}\n")
    xml = junit_xml or (
        '<testsuite tests="1"><testcase classname="tests.e2e.live.test_live_smoke" '
        'name="test_one_capped_paid_run_of_research_and_critique"/></testsuite>'
    )
    (staging / "junit" / "python-e2e.xml").write_text(xml)
    checks = {
        "database": db_status,
        "redis": "ok",
        "audit_logger": "ok",
        "jwt_keys": "ok",
        "snapshot_store": "ok",
        "qdrant": "ok",
        "grammar": "disabled",
    }
    (staging / "snapshots" / "ready.json").write_text(
        json.dumps({"http_status": 200, "checks": checks})
    )
    (staging / "otel" / "summary.json").write_text(json.dumps({"run_id": "run-1"}))
    spans = (
        [
            {"name": "invoke_workflow.r", "attributes": {"cerebro.run_id": "run-1"}},
            {"name": "invoke_agent.r", "attributes": {"cerebro.run_id": "run-1"}},
        ]
        if otel_spans is None
        else otel_spans
    )
    (staging / "otel" / "spans.jsonl").write_text(
        "".join(f"{json.dumps(s)}\n" for s in spans)
    )
    costs = _costs(_entry("research_run", "run-1", 1))
    costs["unknown_calls"] = unknown_calls
    outcome = {
        "research": {
            "run_id": "run-1",
            "run_status": "succeeded",
            "citation_verified": citation_verified,
        }
    }
    for name, receipt in live.build_receipts(costs, LIMITS, outcome).items():
        (staging / "live" / f"{name}.json").write_text(json.dumps(receipt))
    if extra_live_file is not None:
        (staging / "live" / extra_live_file[0]).write_text(extra_live_file[1])


def test_research_only_skips_critique_preflight_and_uses_live_research_tier(
    sandbox: Sandbox,
) -> None:
    sandbox.run("--yes-spend", "--research-only", env={"STUB_CRITIQUE_DISABLED": "1"})
    calls = sandbox.calls()
    assert len([c for c in calls if c["tool"] == "docker" and "up" in c["args"]]) == 2
    assert all(
        not arg.endswith("/api/v1/critique-config") for c in calls for arg in c["args"]
    )
    assert next(c for c in calls if c["tool"] == "pytest")["research_only"] == "1"
    (manifest_path,) = sandbox.proof_root.glob(
        "*/publish/bundle/verification-manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["tier"] == "live_research"
    assert "live_critique" not in manifest["receipts"]


def test_default_combined_mode_preserves_live_tier_and_clears_research_only(
    sandbox: Sandbox,
) -> None:
    sandbox.run("--yes-spend", env={"LIVE_SMOKE_RESEARCH_ONLY": "1"})
    assert (
        next(c for c in sandbox.calls() if c["tool"] == "pytest")["research_only"]
        == "0"
    )
    (manifest_path,) = sandbox.proof_root.glob(
        "*/publish/bundle/verification-manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["tier"] == "live"
    assert "live_critique" in manifest["receipts"]


@pytest.mark.parametrize(
    ("args", "env", "key"),
    [
        (("--research-only",), {}, SYNTHETIC_KEY),
        (("--yes-spend", "--research-only"), {"CI": "true"}, SYNTHETIC_KEY),
        (("--yes-spend", "--research-only", "--max-usd", "0.26"), {}, SYNTHETIC_KEY),
        (("--yes-spend", "--research-only"), {}, None),
        (("--yes-spend", "--research-only"), {"STUB_EPOCH": "85500"}, SYNTHETIC_KEY),
    ],
)
def test_research_only_keeps_entry_guards(
    sandbox: Sandbox, args: tuple[str, ...], env: dict[str, str], key: str | None
) -> None:
    assert sandbox.run(*args, env=env, key=key, forbid_tools=True).returncode == 2
    assert sandbox.calls() == []


@pytest.mark.parametrize(("pytest_rc", "expected_verdict"), [(0, "pass"), (1, "fail")])
def test_research_only_runner_verdict_matches_pytest_outcome(
    sandbox: Sandbox, tmp_path: Path, pytest_rc: int, expected_verdict: str
) -> None:
    template = tmp_path / "template"
    _write_live_research_staging(template)
    _executable(
        sandbox.stubs / "pytest-stub",
        f"#!{sys.executable}\nimport os, shutil, sys\nfrom pathlib import Path\n"
        f"src, dst = Path({str(template)!r}), Path(os.environ['LIVE_STAGING'])\n"
        "for d in ('junit', 'snapshots', 'otel', 'live'):\n"
        "    shutil.copytree(src / d, dst / d, dirs_exist_ok=True)\n"
        f"sys.exit({pytest_rc})\n",
    )
    result = sandbox.run("--yes-spend", "--research-only", "--max-usd", "0.25")
    assert result.returncode == pytest_rc, result.stderr
    (manifest_path,) = sandbox.proof_root.glob(
        "*/publish/bundle/verification-manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    assert (manifest["tier"], manifest["verdict"]) == (
        "live_research",
        expected_verdict,
    )
    assert "live_critique" not in manifest["receipts"]


def test_live_research_tier_finalize_passes_without_critique(tmp_path: Path) -> None:
    staging, publish = tmp_path / "staging", tmp_path / "publish"
    publish.mkdir()
    _write_live_research_staging(staging)
    assert proof_bundle.finalize(staging, publish, tier="live_research") == 0
    manifest = json.loads((publish / "bundle/verification-manifest.json").read_text())
    assert manifest["verdict"] == "pass"
    assert set(manifest["receipts"]) == {
        "live_research",
        "live_spend",
        "ready",
        "otel",
        "secret_scan",
    }
    assert "live_critique" not in (publish / "bundle/SUMMARY.md").read_text()
    assert (publish / "bundle/live/live_research.json").is_file()


@pytest.mark.parametrize(
    ("overrides", "expected_rc", "needle"),
    [
        ({"citation_verified": "none_minted"}, 1, "live_research"),
        ({"exit_code": 1}, 1, "live_smoke"),
        (
            {
                "junit_xml": (
                    '<testsuite tests="1" failures="1">'
                    '<testcase classname="t" name="t"><failure/></testcase></testsuite>'
                )
            },
            1,
            "python tests failed",
        ),
        (
            {
                "junit_xml": (
                    '<testsuite tests="1" skipped="1">'
                    '<testcase classname="t" name="t"><skipped/></testcase></testsuite>'
                )
            },
            1,
            "python tests passed: 0",
        ),
        ({"db_status": "error"}, 1, "ready"),
        ({"otel_spans": []}, 1, "otel"),
        ({"unknown_calls": 1}, 1, "live_spend"),
        (
            {"extra_live_file": ("research-output.json", '{"k":"crb_pat_leak"}')},
            4,
            None,
        ),
    ],
)
def test_live_research_tier_finalize_enforces_gates(
    tmp_path: Path, overrides: dict[str, Any], expected_rc: int, needle: str | None
) -> None:
    staging, publish = tmp_path / "staging", tmp_path / "publish"
    publish.mkdir()
    _write_live_research_staging(staging, **overrides)
    assert proof_bundle.finalize(staging, publish, tier="live_research") == expected_rc
    if needle is not None:
        manifest = json.loads(
            (publish / "bundle/verification-manifest.json").read_text()
        )
        assert manifest["verdict"] == "fail"
        assert any(needle in f for f in manifest["failures"]), manifest["failures"]
    else:
        diag = json.loads((publish / "diagnostic/finalize-failure.json").read_text())
        assert diag["reason"] == "secret_scan_failed"


_CIT = {
    "evidence_id": "ev-1",
    "evidence_sha256": "a" * 64,
    "locator": "p.1",
    "in_text": "[1]",
}


@pytest.mark.parametrize(
    "case",
    [
        ([_CIT], 1, 0, True),
        ([], 1, 0, False),
        ([_CIT], 0, 0, False),
        ([_CIT], 1, 1, False),
    ],
    ids=["verified", "zero-citations", "zero-calls", "unknown-calls"],
)
async def test_research_only_live_test_enforces_citations_and_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[list[dict[str, Any]], int, int, bool],
) -> None:
    citations, call_count, unknown_calls, should_pass = case
    monkeypatch.setenv("LIVE_STAGING", str(tmp_path))
    monkeypatch.setenv("LIVE_OTLP_SINK_URL", "http://sink")
    monkeypatch.setenv("LIVE_SMOKE_RESEARCH_ONLY", "1")
    costs = _costs(
        _entry("research_run", "run-1", call_count, unknown_call_count=unknown_calls)
    )
    costs["unknown_calls"] = unknown_calls
    responses: dict[str, httpx.Response] = {
        "/api/v1/runs/run-1/evidence": httpx.Response(
            200, json={"items": [{"evidence_id": "ev-1"}]}
        ),
        "/api/v1/runs/run-1/evidence/ev-1/excerpt": httpx.Response(
            200,
            json={
                "availability": "available",
                "content_sha256": "a" * 64,
                "locator": "p.1",
            },
        ),
        "/api/v1/runs/run-1/artifacts": httpx.Response(
            200, json={"items": [{"type": "research_report", "content": "Report"}]}
        ),
        "/api/v1/reports/generate": httpx.Response(202, json={"id": "rep-1"}),
        "/api/v1/reports/rep-1": httpx.Response(
            200,
            json={
                "generation_status": "completed",
                "citation_binding": "run_bound",
                "citations": citations,
            },
        ),
        "/api/v1/reports/rep-1/download/html": httpx.Response(
            200, text="<html>Claim [1].</html>"
        ),
        "/api/v1/costs": httpx.Response(200, json=costs),
        "/ready": httpx.Response(200, json={"status": "ok", "checks": {}}),
    }
    seen: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return responses[request.url.path]

    async def _noop(*_: Any, **__: Any) -> Any:
        return None

    async def _acct(*_: Any, **__: Any) -> live.Account:
        return live.Account("live@example.com", "u", "o", {}, "tok")

    async def _run_id(*_: Any, **__: Any) -> str:
        return "run-1"

    async def _done(*_: Any, **__: Any) -> dict[str, str]:
        return {"status": "succeeded"}

    async def _true(*_: Any, **__: Any) -> bool:
        return True

    real_client = httpx.AsyncClient
    monkeypatch.setattr(live, "register", _acct)
    monkeypatch.setattr(live, "launch_run", _run_id)
    monkeypatch.setattr(live, "wait_for_run", _done)
    monkeypatch.setattr(live, "_stored_digest_matches", _true)
    monkeypatch.setattr(proof_bundle, "_collect_otel_spans", _noop)
    monkeypatch.setattr(
        live.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw),
    )

    if should_pass:
        await live.test_one_capped_paid_run_of_research_and_critique(LIMITS)
    else:
        with pytest.raises(AssertionError):
            await live.test_one_capped_paid_run_of_research_and_critique(LIMITS)

    assert all("critique" not in p and "/documents" not in p for p in seen)
    assert not (tmp_path / "live/live_critique.json").exists()
    recorded = json.loads((tmp_path / "live/live_research.json").read_text())
    assert recorded["citation_verified"] is bool(citations)


SYNTHETIC_OR_KEY = "synthetic-judge-key-for-live-smoke-tests"


@pytest.mark.parametrize(
    ("args", "env", "reason"),
    [
        (
            ("--yes-spend", "--judge-max-usd", "0.05"),
            {"OPENROUTER_API_KEY": SYNTHETIC_OR_KEY},
            "--judge-max-usd requires --research-only",
        ),
        (
            ("--yes-spend", "--research-only", "--judge-max-usd", "0"),
            {"OPENROUTER_API_KEY": SYNTHETIC_OR_KEY},
            "--judge-max-usd must be above 0",
        ),
        (
            ("--yes-spend", "--research-only", "--judge-max-usd", "abc"),
            {"OPENROUTER_API_KEY": SYNTHETIC_OR_KEY},
            "--judge-max-usd must be above 0",
        ),
        (
            (
                "--yes-spend",
                "--research-only",
                "--max-usd",
                "0.20",
                "--judge-max-usd",
                "0.06",
            ),
            {"OPENROUTER_API_KEY": SYNTHETIC_OR_KEY},
            "at most 0.25",
        ),
        (
            ("--yes-spend", "--research-only", "--judge-max-usd", "0.05"),
            {},
            "no OPENROUTER_API_KEY",
        ),
    ],
    ids=[
        "requires-research-only",
        "zero-judge-cap",
        "non-numeric-judge-cap",
        "combined-cap-above-0.25",
        "missing-openrouter-key",
    ],
)
def test_judge_max_usd_entry_guards_refuse_before_tools(
    sandbox: Sandbox, args: tuple[str, ...], env: dict[str, str], reason: str
) -> None:
    result = sandbox.run(*args, env=env, forbid_tools=True)
    assert result.returncode == 2
    assert reason in result.stderr
    assert sandbox.calls() == []


def test_judge_key_is_needled_kept_off_stack_env_and_passed_only_to_pytest(
    sandbox: Sandbox,
) -> None:
    (sandbox.home / ".env").write_text(f"OPENROUTER_API_KEY={SYNTHETIC_OR_KEY}\n")
    result = sandbox.run(
        "--yes-spend",
        "--research-only",
        "--max-usd",
        "0.20",
        "--judge-max-usd",
        "0.05",
    )
    calls = sandbox.calls()
    assert calls
    assert SYNTHETIC_OR_KEY not in result.stdout + result.stderr
    for call in calls:
        assert not any(SYNTHETIC_OR_KEY in str(arg) for arg in call["args"]), call
    up_calls = [c for c in calls if c["tool"] == "docker" and "up" in c["args"]]
    assert len(up_calls) == 2
    assert SYNTHETIC_OR_KEY in up_calls[0]["needles"].values()
    assert all(
        c["openrouter_key_env"] == "" and c["live_judge_key_env"] == ""
        for c in up_calls
    )
    pytest_call = next(c for c in calls if c["tool"] == "pytest")
    assert pytest_call["judge_max_usd"] == "0.05"
    assert pytest_call["has_judge_key"] is True
    assert pytest_call["has_gemini_key"] is False


@pytest.mark.parametrize("var", ["OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"])
def test_importing_the_live_app_refuses_other_provider_keys_in_stack_env(
    var: str,
) -> None:
    result = _import_live_app(_app_env(**{var: SYNTHETIC_OR_KEY}))
    assert result.returncode != 0
    assert var in result.stderr


def test_live_app_judge_control_route_enforces_auth_ownership_budget_and_single_run(
    tmp_path: Path,
) -> None:
    probe = f"""
    import asyncio, hashlib, json, os
    from datetime import UTC, datetime
    from pathlib import Path
    from uuid import uuid4
    import httpx
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import sessionmaker

    from tests.e2e import live_stack_app as m
    from src.auth.jwt_service import JWTService
    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.contracts import Artifact, ArtifactStatus, Evidence, ProducerKind, TrustClassification
    from src.models.db.artifact import AgentArtifact
    from src.models.db.base import Base
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.evidence import AgentEvidence
    from src.models.db.run_lifecycle import AgentRun
    from src.repositories.artifact_repository import ArtifactRepository
    from src.repositories.evidence_repository import EvidenceRepository

    NOW = datetime(2026, 12, 29, 22, 30, tzinfo=UTC)
    ORG_A, ORG_B = uuid4(), uuid4()
    OR_KEY = {SYNTHETIC_OR_KEY!r}
    SNAP_DIR = Path({str(tmp_path / "snaps")!r})

    async def main():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with engine.begin() as conn:
            await conn.run_sync(
                Base.metadata.create_all,
                tables=[AgentRun.__table__, AgentArtifact.__table__, AgentEvidence.__table__, AgentClaimSupport.__table__],
            )
        store = FilesystemSnapshotStore(root=SNAP_DIR)
        body = b"Slow-wave sleep stabilizes hippocampal memory traces."
        digest = hashlib.sha256(body).hexdigest()
        uri = store.put(body)
        claim1 = "Slow-wave sleep stabilizes hippocampal memory traces."
        claim2 = "REM sleep eliminates all memory consolidation."
        report = json.dumps({{"worker-1": {{
            "analysis_status": "grounded",
            "evidence_status": "recorded",
            "key_findings": [claim1, claim2],
            "finding_sources": [
                {{"finding": claim1, "refs": ["ev-1"], "evidence_ids": ["ev-1"]}},
                {{"finding": claim2, "refs": ["ev-1"], "evidence_ids": ["ev-1"]}},
            ],
            "source_evidence": {{"recorded": ["ev-1"]}},
        }}}}, separators=(",", ":"), sort_keys=True)
        async with factory() as s:
            s.add(AgentRun(
                run_id="run-1", tenant_id=str(ORG_A), organization_id=ORG_A,
                workflow_definition_id="research.single-worker", workflow_definition_version="1.0.0",
                routing_policy_id="default", routing_policy_version="1.0.0",
                idempotency_key="idem-1", requested_by="tester", status="succeeded",
            ))
            await s.flush()
            await ArtifactRepository(s).create_artifact(Artifact(
                artifact_id="snap-1", run_id="run-1", task_id="t1", attempt_id="a1",
                kind="source_snapshot", media_type="text/plain", storage_uri=uri,
                content_sha256=digest, status=ArtifactStatus.FINAL,
                trust=TrustClassification.EXTERNAL_UNTRUSTED, producer="acq",
                producer_kind=ProducerKind.SYSTEM, created_at=NOW, metadata={{}},
            ), organization_id=ORG_A)
            await EvidenceRepository(s).record_evidence(Evidence(
                evidence_id="ev-1", run_id="run-1", task_id="t1", source_type="search_result",
                source_uri="https://example.org/1", snapshot_artifact_id="snap-1",
                content_sha256=digest, locator=f"bytes:0-{{len(body)}}",
                trust=TrustClassification.EXTERNAL_UNTRUSTED, producer_kind=ProducerKind.SYSTEM,
                acquired_at=NOW,
            ), organization_id=ORG_A)
            await ArtifactRepository(s).create_artifact(Artifact(
                artifact_id="rep-1", run_id="run-1", task_id="t1", attempt_id="a1",
                kind="research_report", media_type="application/json",
                storage_uri="memory://rep-1",
                content_sha256=hashlib.sha256(report.encode()).hexdigest(),
                status=ArtifactStatus.FINAL, trust=TrustClassification.DERIVED_UNTRUSTED,
                producer="exec", producer_kind=ProducerKind.SYSTEM, created_at=NOW,
                metadata={{"content": report}},
            ), organization_id=ORG_A)
            await s.commit()

        calls = []
        def mock_openrouter(req: httpx.Request) -> httpx.Response:
            calls.append({{"path": req.url.path, "auth": req.headers.get("Authorization")}})
            if req.url.path.endswith("/generation"):
                return httpx.Response(200, json={{"data": {{"provider_name": "OpenAI", "response_cache_source_id": None}}}})
            # First claim returns valid supported JSON; second returns unparseable JSON to verify 1 attempt/claim.
            if len([c for c in calls if c["path"].endswith("/chat/completions")]) == 1:
                content = json.dumps({{
                    "rationale": "Supported by E1.",
                    "atoms": [{{"atom": "a1", "verdict": "supported", "evidence_labels": ["E1"], "rationale": "Matches."}}],
                    "verdict": "pass",
                }})
            else:
                content = "not-json"
            return httpx.Response(200, json={{
                "id": "gen-1", "model": "openai/gpt-5.4-mini",
                "choices": [{{"message": {{"content": content}}, "finish_reason": "stop"}}],
                "usage": {{"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250, "cost": 0.001}},
            }})

        orig_provider = m.OpenRouterProvider
        class _InjectedProvider(orig_provider):
            async def load_configuration(self) -> None:
                await super().load_configuration()
                assert os.environ.get("OPENROUTER_API_KEY", "") == ""
                assert self.api_key == OR_KEY
                if self.client is not None:
                    await self.client.aclose()
                self.client = httpx.AsyncClient(transport=httpx.MockTransport(mock_openrouter))

        m.get_session_factory = lambda: factory
        m.OpenRouterProvider = _InjectedProvider
        m.settings.SOURCE_SNAPSHOT_DIR = str(SNAP_DIR)

        class _FakeRedis:
            async def exists(self, *_args: object) -> int:
                return 0
            async def get(self, *_args: object) -> None:
                return None
            async def setex(self, *_args: object) -> bool:
                return True

        real_jwt = JWTService(redis_client=_FakeRedis())
        pair_a = await real_jwt.generate_token_pair(
            user_id=str(uuid4()), email="a@example.com", organization_id=str(ORG_A)
        )
        pair_b = await real_jwt.generate_token_pair(
            user_id=str(uuid4()), email="b@example.com", organization_id=str(ORG_B)
        )
        async def _get_real_jwt() -> JWTService:
            return real_jwt
        m.get_jwt_service = _get_real_jwt

        transport = httpx.ASGITransport(app=m.app)
        hdr_ctl = {{"X-Live-Control-Token": {CONTROL_TOKEN!r}}}
        hdr_a = {{**hdr_ctl, "Authorization": f"Bearer {{pair_a.access_token}}"}}
        hdr_b = {{**hdr_ctl, "Authorization": f"Bearer {{pair_b.access_token}}"}}
        hdr_bad = {{**hdr_ctl, "Authorization": "Bearer not-a-jwt"}}
        payload = {{"openrouter_api_key": OR_KEY, "max_usd": "0.05"}}
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            limits_resp = await c.get("/__live__/limits", headers=hdr_ctl)
            no_ctl = await c.post("/__live__/runs/run-1/judge-claims", json=payload)
            no_jwt = await c.post("/__live__/runs/run-1/judge-claims", headers=hdr_ctl, json=payload)
            bad_jwt = await c.post("/__live__/runs/run-1/judge-claims", headers=hdr_bad, json=payload)
            over_cap = await c.post("/__live__/runs/run-1/judge-claims", headers=hdr_a, json={{"openrouter_api_key": OR_KEY, "max_usd": "0.06"}})
            wrong_org = await c.post("/__live__/runs/run-1/judge-claims", headers=hdr_b, json=payload)
            ok = await c.post("/__live__/runs/run-1/judge-claims", headers=hdr_a, json=payload)
            second = await c.post("/__live__/runs/run-1/judge-claims", headers=hdr_a, json=payload)
        await engine.dispose()
        print(json.dumps({{
            "limits": limits_resp.json(),
            "statuses": [no_ctl.status_code, no_jwt.status_code, bad_jwt.status_code, over_cap.status_code, wrong_org.status_code, ok.status_code, second.status_code],
            "ok_body": ok.json() if ok.status_code == 200 else ok.text,
            "key_in_response": OR_KEY in ok.text,
            "chat_calls": len([c for c in calls if c["path"].endswith("/chat/completions")]),
            "auth_ok": all(c["auth"] == f"Bearer {{OR_KEY}}" for c in calls),
        }}))

    asyncio.run(main())
"""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(probe)],
        cwd=REPO_ROOT,
        env=_app_env(
            LIVE_SMOKE_MAX_USD="0.05",
            LIVE_SMOKE_RESEARCH_ONLY="1",
            LIVE_SMOKE_JUDGE_MAX_USD="0.05",
        ),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert SYNTHETIC_OR_KEY not in result.stdout + result.stderr
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["limits"]["judge_cap_usd"] == "0.05"
    assert data["statuses"] == [404, 401, 401, 400, 404, 200, 409]
    assert data["key_in_response"] is False
    assert (
        data["chat_calls"] == 2
    )  # 2 claims, strictly 1 attempt each (no retry on unparseable)
    assert data["auth_ok"] is True
    body = data["ok_body"]
    assert body["judged_count"] == 1
    assert body["recorded_count"] == 2
    assert len(body["abstentions"]) == 1
    assert body["abstentions"][0]["error_code"] == "judge_output_unparseable"
    assert body["known_calls"] == 2
    assert body["unknown_calls"] == 0
    assert body["open_calls"] == 0
    assert body["total_tokens"] == 500
    assert body["cost_usd"] == "0.002"
    assert body["unknown_cost_usd"] == "0"
    assert body["budget_exceeded"] is False
    assert body["generator_pin"] == "gemini/gemini-2.5-flash"


@pytest.mark.parametrize(
    ("env_extra", "expected_msg"),
    [
        (
            {
                "LIVE_SMOKE_RESEARCH_ONLY": "0",
                "LIVE_SMOKE_JUDGE_MAX_USD": "0.05",
                "LIVE_JUDGE_API_KEY": SYNTHETIC_OR_KEY,
            },
            "LIVE_SMOKE_RESEARCH_ONLY",
        ),
        (
            {
                "LIVE_SMOKE_RESEARCH_ONLY": "1",
                "LIVE_SMOKE_JUDGE_MAX_USD": "0.21",
                "LIVE_JUDGE_API_KEY": SYNTHETIC_OR_KEY,
            },
            "judge budget",
        ),
        (
            {
                "LIVE_SMOKE_RESEARCH_ONLY": "1",
                "LIVE_SMOKE_JUDGE_MAX_USD": "0.05",
            },
            "LIVE_JUDGE_API_KEY",
        ),
        (
            {
                "LIVE_SMOKE_RESEARCH_ONLY": "1",
                "LIVE_SMOKE_JUDGE_MAX_USD": "0.05",
                "LIVE_JUDGE_API_KEY": SYNTHETIC_OR_KEY,
            },
            "judge_cap_usd",
        ),
    ],
)
def test_live_limits_refuses_invalid_judge_configuration(
    authorized_limits: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    env_extra: dict[str, str],
    expected_msg: str,
) -> None:
    monkeypatch.delenv("LIVE_JUDGE_API_KEY", raising=False)
    for key, value in env_extra.items():
        monkeypatch.setenv(key, value)
    with _LimitsServer(200, authorized_limits) as stack:
        monkeypatch.setattr(live, "BASE_URL", stack.url)
        with pytest.raises(pytest.fail.Exception, match=expected_msg):
            live.live_limits.__wrapped__()


def test_live_app_rejects_judge_route_when_judge_cap_absent() -> None:
    probe = f"""
    import asyncio, json
    from uuid import uuid4
    import httpx
    from tests.e2e import live_stack_app as m
    from src.auth.jwt_service import JWTService

    class _FakeRedis:
        async def exists(self, *_a): return 0
        async def get(self, *_a): return None
        async def setex(self, *_a): return True

    async def main():
        jwt_svc = JWTService(redis_client=_FakeRedis())
        pair = await jwt_svc.generate_token_pair(
            user_id=str(uuid4()), email="a@example.com", organization_id=str(uuid4())
        )
        async def _get_jwt():
            return jwt_svc
        m.get_jwt_service = _get_jwt
        headers = {{
            "X-Live-Control-Token": {CONTROL_TOKEN!r},
            "Authorization": f"Bearer {{pair.access_token}}",
        }}
        transport = httpx.ASGITransport(app=m.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            limits = await c.get("/__live__/limits", headers={{"X-Live-Control-Token": {CONTROL_TOKEN!r}}})
            resp = await c.post(
                "/__live__/runs/run-1/judge-claims",
                headers=headers,
                json={{"openrouter_api_key": {SYNTHETIC_OR_KEY!r}, "max_usd": "0.05"}},
            )
        print(json.dumps({{"has_judge_cap": "judge_cap_usd" in limits.json(), "status": resp.status_code, "detail": resp.json().get("detail")}}))

    asyncio.run(main())
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(probe)],
        cwd=REPO_ROOT,
        env=_app_env(LIVE_SMOKE_MAX_USD="0.05"),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["has_judge_cap"] is False
    assert data["status"] == 400
    assert "judge cap" in data["detail"]


@pytest.mark.parametrize(
    ("judge_payload", "should_pass"),
    [
        (
            {
                "run_id": "run-1",
                "artifact_id": "rep-1",
                "model": "openai/gpt-5.4-mini",
                "generator_pin": "gemini/gemini-2.5-flash",
                "judged_count": 2,
                "recorded_count": 2,
                "abstentions": [],
                "skipped_reason": None,
                "max_usd": "0.05",
                "known_calls": 2,
                "unknown_calls": 0,
                "open_calls": 0,
                "total_tokens": 500,
                "cost_usd": "0.002",
                "unknown_cost_usd": "0",
                "budget_exceeded": False,
            },
            True,
        ),
        (
            {
                "run_id": "run-1",
                "artifact_id": "rep-1",
                "model": "openai/gpt-5.4-mini",
                "generator_pin": "gemini/gemini-2.5-flash",
                "judged_count": 1,
                "recorded_count": 1,
                "abstentions": [],
                "skipped_reason": None,
                "max_usd": "0.05",
                "known_calls": 1,
                "unknown_calls": 1,
                "open_calls": 0,
                "total_tokens": 250,
                "cost_usd": "0.001",
                "unknown_cost_usd": "0.01",
                "budget_exceeded": False,
            },
            False,
        ),
        (
            {
                "run_id": "run-1",
                "artifact_id": "rep-1",
                "model": "openai/gpt-5.4-mini",
                "generator_pin": "gemini/gemini-2.5-flash",
                "judged_count": 1,
                "recorded_count": 1,
                "abstentions": [],
                "skipped_reason": None,
                "max_usd": "0.05",
                "known_calls": 1,
                "unknown_calls": 0,
                "open_calls": 0,
                "total_tokens": 250,
                "cost_usd": "0.06",
                "unknown_cost_usd": "0",
                "budget_exceeded": False,
            },
            False,
        ),
    ],
    ids=["clean-judge", "unknown-judge-call", "judge-over-cap"],
)
async def test_research_only_live_judge_runs_before_report_and_enforces_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    judge_payload: dict[str, Any],
    should_pass: bool,
) -> None:
    monkeypatch.setenv("LIVE_STAGING", str(tmp_path))
    monkeypatch.setenv("LIVE_OTLP_SINK_URL", "http://sink")
    monkeypatch.setenv("LIVE_SMOKE_RESEARCH_ONLY", "1")
    monkeypatch.setenv("LIVE_SMOKE_JUDGE_MAX_USD", "0.05")
    monkeypatch.setenv("LIVE_JUDGE_API_KEY", SYNTHETIC_OR_KEY)
    monkeypatch.setenv("LIVE_CONTROL_TOKEN", CONTROL_TOKEN)
    costs = _costs(_entry("research_run", "run-1", 1))
    costs["daily_budget_limit_usd"] = "0.20000000"
    limits = {**LIMITS, "daily_cap_usd": "0.20", "judge_cap_usd": "0.05"}
    seen: list[str] = []
    judge_req_capture: dict[str, Any] = {}

    responses: dict[str, httpx.Response] = {
        "/api/v1/runs/run-1/evidence": httpx.Response(
            200, json={"items": [{"evidence_id": "ev-1"}]}
        ),
        "/api/v1/runs/run-1/evidence/ev-1/excerpt": httpx.Response(
            200,
            json={
                "availability": "available",
                "content_sha256": "a" * 64,
                "locator": "p.1",
            },
        ),
        "/api/v1/runs/run-1/artifacts": httpx.Response(
            200, json={"items": [{"type": "research_report", "content": "Report"}]}
        ),
        "/__live__/runs/run-1/judge-claims": httpx.Response(200, json=judge_payload),
        "/api/v1/reports/generate": httpx.Response(202, json={"id": "rep-1"}),
        "/api/v1/reports/rep-1": httpx.Response(
            200,
            json={
                "generation_status": "completed",
                "citation_binding": "run_bound",
                "citations": [_CIT],
            },
        ),
        "/api/v1/reports/rep-1/download/html": httpx.Response(
            200, text="<html>Claim [1].</html>"
        ),
        "/api/v1/costs": httpx.Response(200, json=costs),
        "/ready": httpx.Response(200, json={"status": "ok", "checks": {}}),
    }

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/__live__/runs/run-1/judge-claims":
            judge_req_capture["headers"] = dict(request.headers)
            judge_req_capture["body"] = json.loads(request.content.decode())
        return responses[request.url.path]

    async def _noop(*_: Any, **__: Any) -> Any:
        return None

    async def _acct(*_: Any, **__: Any) -> live.Account:
        return live.Account(
            "live@example.com", "u", "o", {"Authorization": "Bearer jwt-tok"}, "jwt-tok"
        )

    async def _run_id(*_: Any, **__: Any) -> str:
        return "run-1"

    async def _done(*_: Any, **__: Any) -> dict[str, str]:
        return {"status": "succeeded"}

    async def _true(*_: Any, **__: Any) -> bool:
        return True

    real_client = httpx.AsyncClient
    monkeypatch.setattr(live, "register", _acct)
    monkeypatch.setattr(live, "launch_run", _run_id)
    monkeypatch.setattr(live, "wait_for_run", _done)
    monkeypatch.setattr(live, "_stored_digest_matches", _true)
    monkeypatch.setattr(proof_bundle, "_collect_otel_spans", _noop)
    monkeypatch.setattr(
        live.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw),
    )

    if should_pass:
        await live.test_one_capped_paid_run_of_research_and_critique(limits)
        assert seen.index("/__live__/runs/run-1/judge-claims") < seen.index(
            "/api/v1/reports/generate"
        )
    else:
        with pytest.raises(AssertionError):
            await live.test_one_capped_paid_run_of_research_and_critique(limits)

    assert judge_req_capture["headers"]["x-live-control-token"] == CONTROL_TOKEN
    assert judge_req_capture["headers"]["authorization"] == "Bearer jwt-tok"
    assert judge_req_capture["body"]["openrouter_api_key"] == SYNTHETIC_OR_KEY
    assert judge_req_capture["body"]["max_usd"] == "0.05"
    receipt_text = (tmp_path / "live/live_judge.json").read_text()
    assert SYNTHETIC_OR_KEY not in receipt_text


@pytest.mark.parametrize(
    ("rendered_html", "should_pass"),
    [
        (
            "<html><body><h1>Live smoke research brief</h1>"
            "<article><small>Finding 1 · Supported</small>"
            "<p>Slow-wave sleep stabilizes hippocampal memory.</p>"
            "<p><a href='https://doi.org/10.1000/s1'>Sleep Study</a> "
            "(Diekelmann, 2010) https://doi.org/10.1000/s1</p>"
            "</article></body></html>",
            True,
        ),
        (
            "<html><body><h1>Live smoke research brief</h1>"
            "<p>(Diekelmann, 2010) https://doi.org/10.1000/s1</p></body></html>",
            False,
        ),
        (
            "<html><body><h1>Live smoke research brief</h1>"
            "<h3>Research Quality Metrics</h3>"
            "<article><small>Finding 1 · Supported</small>"
            "<p>Slow-wave sleep stabilizes hippocampal memory.</p>"
            "<p>(Diekelmann, 2010) https://doi.org/10.1000/s1</p></article>"
            "</body></html>",
            False,
        ),
    ],
    ids=[
        "editorial-findings-html",
        "missing-findings-and-labels",
        "legacy-metrics-panel",
    ],
)
async def test_live_smoke_html_assertions_require_structured_findings_and_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rendered_html: str,
    should_pass: bool,
) -> None:
    monkeypatch.setenv("LIVE_STAGING", str(tmp_path))
    monkeypatch.setenv("LIVE_OTLP_SINK_URL", "http://sink")
    monkeypatch.setenv("LIVE_SMOKE_RESEARCH_ONLY", "1")
    monkeypatch.delenv("LIVE_SMOKE_JUDGE_MAX_USD", raising=False)
    costs = _costs(_entry("research_run", "run-1", 1))
    cit = {**_CIT, "in_text": "(Diekelmann, 2010) https://doi.org/10.1000/s1"}
    structured_report = json.dumps(
        {
            "worker-1": {
                "analysis_status": "grounded",
                "evidence_status": "recorded",
                "key_findings": ["Slow-wave sleep stabilizes hippocampal memory."],
                "finding_sources": [
                    {
                        "finding": "Slow-wave sleep stabilizes hippocampal memory.",
                        "refs": ["ev-1"],
                        "evidence_ids": ["ev-1"],
                    }
                ],
                "source_evidence": {"recorded": ["ev-1"]},
            }
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    responses: dict[str, httpx.Response] = {
        "/api/v1/runs/run-1/evidence": httpx.Response(
            200, json={"items": [{"evidence_id": "ev-1"}]}
        ),
        "/api/v1/runs/run-1/evidence/ev-1/excerpt": httpx.Response(
            200,
            json={
                "availability": "available",
                "content_sha256": "a" * 64,
                "locator": "p.1",
            },
        ),
        "/api/v1/runs/run-1/artifacts": httpx.Response(
            200,
            json={"items": [{"type": "research_report", "content": structured_report}]},
        ),
        "/api/v1/reports/generate": httpx.Response(202, json={"id": "rep-1"}),
        "/api/v1/reports/rep-1": httpx.Response(
            200,
            json={
                "generation_status": "completed",
                "citation_binding": "run_bound",
                "citations": [cit],
            },
        ),
        "/api/v1/reports/rep-1/download/html": httpx.Response(200, text=rendered_html),
        "/api/v1/costs": httpx.Response(200, json=costs),
        "/ready": httpx.Response(200, json={"status": "ok", "checks": {}}),
    }

    async def _noop(*_: Any, **__: Any) -> Any:
        return None

    async def _acct(*_: Any, **__: Any) -> live.Account:
        return live.Account("live@example.com", "u", "o", {}, "tok")

    async def _run_id(*_: Any, **__: Any) -> str:
        return "run-1"

    async def _done(*_: Any, **__: Any) -> dict[str, str]:
        return {"status": "succeeded"}

    async def _true(*_: Any, **__: Any) -> bool:
        return True

    real_client = httpx.AsyncClient
    generated_bodies: list[dict[str, Any]] = []

    def respond(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/reports/generate":
            generated_bodies.append(json.loads(req.content.decode()))
        return responses[req.url.path]

    monkeypatch.setattr(live, "register", _acct)
    monkeypatch.setattr(live, "launch_run", _run_id)
    monkeypatch.setattr(live, "wait_for_run", _done)
    monkeypatch.setattr(live, "_stored_digest_matches", _true)
    monkeypatch.setattr(proof_bundle, "_collect_otel_spans", _noop)
    monkeypatch.setattr(
        live.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw),
    )

    if should_pass:
        await live.test_one_capped_paid_run_of_research_and_critique(LIMITS)
        assert generated_bodies[0]["title"] == "Sleep and memory"
    else:
        with pytest.raises(AssertionError):
            await live.test_one_capped_paid_run_of_research_and_critique(LIMITS)


def test_live_app_judge_control_route_consumes_slot_before_paid_work_on_persist_error(
    tmp_path: Path,
) -> None:
    probe = f"""
    import asyncio, hashlib, json
    from datetime import UTC, datetime
    from pathlib import Path
    from uuid import uuid4
    import httpx
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import sessionmaker

    from tests.e2e import live_stack_app as m
    from src.auth.jwt_service import JWTService
    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.contracts import Artifact, ArtifactStatus, Evidence, ProducerKind, TrustClassification
    from src.models.db.artifact import AgentArtifact
    from src.models.db.base import Base
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.evidence import AgentEvidence
    from src.models.db.run_lifecycle import AgentRun
    from src.repositories.artifact_repository import ArtifactRepository
    from src.repositories.evidence_repository import EvidenceRepository

    NOW = datetime(2026, 12, 29, 22, 30, tzinfo=UTC)
    ORG_A = uuid4()
    OR_KEY = {SYNTHETIC_OR_KEY!r}
    SNAP_DIR = Path({str(tmp_path / "snaps")!r})

    async def main():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with engine.begin() as conn:
            await conn.run_sync(
                Base.metadata.create_all,
                tables=[AgentRun.__table__, AgentArtifact.__table__, AgentEvidence.__table__, AgentClaimSupport.__table__],
            )
        store = FilesystemSnapshotStore(root=SNAP_DIR)
        body = b"Slow-wave sleep stabilizes hippocampal memory traces."
        digest = hashlib.sha256(body).hexdigest()
        uri = store.put(body)
        claim = "Slow-wave sleep stabilizes hippocampal memory traces."
        report = json.dumps({{"worker-1": {{
            "analysis_status": "grounded",
            "evidence_status": "recorded",
            "key_findings": [claim],
            "finding_sources": [{{"finding": claim, "refs": ["ev-1"], "evidence_ids": ["ev-1"]}}],
            "source_evidence": {{"recorded": ["ev-1"]}},
        }}}}, separators=(",", ":"), sort_keys=True)
        async with factory() as s:
            s.add(AgentRun(
                run_id="run-1", tenant_id=str(ORG_A), organization_id=ORG_A,
                workflow_definition_id="research.single-worker", workflow_definition_version="1.0.0",
                routing_policy_id="default", routing_policy_version="1.0.0",
                idempotency_key="idem-1", requested_by="tester", status="succeeded",
            ))
            await s.flush()
            await ArtifactRepository(s).create_artifact(Artifact(
                artifact_id="snap-1", run_id="run-1", task_id="t1", attempt_id="a1",
                kind="source_snapshot", media_type="text/plain", storage_uri=uri,
                content_sha256=digest, status=ArtifactStatus.FINAL,
                trust=TrustClassification.EXTERNAL_UNTRUSTED, producer="acq",
                producer_kind=ProducerKind.SYSTEM, created_at=NOW, metadata={{}},
            ), organization_id=ORG_A)
            await EvidenceRepository(s).record_evidence(Evidence(
                evidence_id="ev-1", run_id="run-1", task_id="t1", source_type="search_result",
                source_uri="https://example.org/1", snapshot_artifact_id="snap-1",
                content_sha256=digest, locator=f"bytes:0-{{len(body)}}",
                trust=TrustClassification.EXTERNAL_UNTRUSTED, producer_kind=ProducerKind.SYSTEM,
                acquired_at=NOW,
            ), organization_id=ORG_A)
            await ArtifactRepository(s).create_artifact(Artifact(
                artifact_id="rep-1", run_id="run-1", task_id="t1", attempt_id="a1",
                kind="research_report", media_type="application/json",
                storage_uri="memory://rep-1",
                content_sha256=hashlib.sha256(report.encode()).hexdigest(),
                status=ArtifactStatus.FINAL, trust=TrustClassification.DERIVED_UNTRUSTED,
                producer="exec", producer_kind=ProducerKind.SYSTEM, created_at=NOW,
                metadata={{"content": report}},
            ), organization_id=ORG_A)
            await s.commit()

        chat_calls = 0
        def mock_openrouter(req: httpx.Request) -> httpx.Response:
            nonlocal chat_calls
            if req.url.path.endswith("/generation"):
                return httpx.Response(200, json={{"data": {{"provider_name": "OpenAI", "response_cache_source_id": None}}}})
            chat_calls += 1
            content = json.dumps({{
                "rationale": "Supported by E1.",
                "atoms": [{{"atom": "a1", "verdict": "supported", "evidence_labels": ["E1"], "rationale": "Matches."}}],
                "verdict": "pass",
            }})
            return httpx.Response(200, json={{
                "id": "gen-1", "model": "openai/gpt-5.4-mini",
                "choices": [{{"message": {{"content": content}}, "finish_reason": "stop"}}],
                "usage": {{"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250, "cost": 0.001}},
            }})

        orig_provider = m.OpenRouterProvider
        class _InjectedProvider(orig_provider):
            async def load_configuration(self) -> None:
                await super().load_configuration()
                if self.client is not None:
                    await self.client.aclose()
                self.client = httpx.AsyncClient(transport=httpx.MockTransport(mock_openrouter))

        async def _boom(*_a, **_kw):
            raise RuntimeError("simulated persistence failure")

        m.get_session_factory = lambda: factory
        m.OpenRouterProvider = _InjectedProvider
        m.settings.SOURCE_SNAPSHOT_DIR = str(SNAP_DIR)
        m.StructuredClaimSupportService._phase3_persist = _boom

        class _FakeRedis:
            async def exists(self, *_a): return 0
            async def get(self, *_a): return None
            async def setex(self, *_a): return True

        jwt_svc = JWTService(redis_client=_FakeRedis())
        pair = await jwt_svc.generate_token_pair(
            user_id=str(uuid4()), email="a@example.com", organization_id=str(ORG_A)
        )
        async def _get_jwt():
            return jwt_svc
        m.get_jwt_service = _get_jwt

        headers = {{
            "X-Live-Control-Token": {CONTROL_TOKEN!r},
            "Authorization": f"Bearer {{pair.access_token}}",
        }}
        payload = {{"openrouter_api_key": OR_KEY, "max_usd": "0.05"}}
        transport = httpx.ASGITransport(app=m.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            first = await c.post("/__live__/runs/run-1/judge-claims", headers=headers, json=payload)
            second = await c.post("/__live__/runs/run-1/judge-claims", headers=headers, json=payload)
        await engine.dispose()
        print(json.dumps({{"statuses": [first.status_code, second.status_code], "chat_calls": chat_calls}}))

    asyncio.run(main())
"""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(probe)],
        cwd=REPO_ROOT,
        env=_app_env(
            LIVE_SMOKE_MAX_USD="0.05",
            LIVE_SMOKE_RESEARCH_ONLY="1",
            LIVE_SMOKE_JUDGE_MAX_USD="0.05",
        ),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["statuses"] == [500, 409]
    assert data["chat_calls"] == 1


_VALID_JUDGE_RECEIPT: dict[str, Any] = {
    "run_id": "run-1",
    "artifact_id": "rep-1",
    "model": "openai/gpt-5.4-mini",
    "generator_pin": "gemini/gemini-2.5-flash",
    "judged_count": 2,
    "recorded_count": 2,
    "abstentions": [],
    "skipped_reason": None,
    "max_usd": "0.05",
    "known_calls": 2,
    "unknown_calls": 0,
    "open_calls": 0,
    "total_tokens": 500,
    "cost_usd": "0.002",
    "unknown_cost_usd": "0",
    "budget_exceeded": False,
}


def test_build_receipts_records_judge_cap_and_live_judge_receipt() -> None:
    costs = _costs(_entry("research_run", "run-1", 1))
    costs["daily_budget_limit_usd"] = "0.20000000"
    limits = {**LIMITS, "daily_cap_usd": "0.20", "judge_cap_usd": "0.05"}
    outcome = {
        "research": {
            "run_id": "run-1",
            "run_status": "succeeded",
            "citation_verified": True,
        },
        "judge": _VALID_JUDGE_RECEIPT,
    }

    receipts = live.build_receipts(costs, limits, outcome)

    assert receipts["live_spend"]["judge_cap_usd"] == "0.05"
    assert receipts["live_judge"] == _VALID_JUDGE_RECEIPT


@pytest.mark.parametrize(
    "case",
    [
        ({}, {}, True, 0, None),
        ({}, {}, False, 1, "live_judge"),
        ({"run_id": "run-other"}, {}, True, 1, "live_judge"),
        ({"artifact_id": ""}, {}, True, 1, "live_judge"),
        ({"open_calls": 1}, {}, True, 1, "live_judge"),
        ({"unknown_calls": 1}, {}, True, 1, "live_judge"),
        ({"max_usd": "0.04"}, {}, True, 1, "live_judge"),
        ({"cost_usd": "0.06"}, {}, True, 1, "live_judge"),
        (
            {"cost_usd": "0.05"},
            {"total_counted_cost_usd": "0.21000000"},
            True,
            1,
            "live_judge",
        ),
        (
            {"max_usd": "0.06"},
            {
                "cap_usd": "0.20",
                "daily_budget_limit_usd": "0.20",
                "judge_cap_usd": "0.06",
            },
            True,
            1,
            "live_judge",
        ),
        ({"judged_count": 2, "known_calls": 1}, {}, True, 1, "live_judge"),
        (
            {"judged_count": 3, "recorded_count": 2, "known_calls": 3},
            {},
            True,
            1,
            "live_judge",
        ),
        ({"model": "openai/gpt-4o-mini"}, {}, True, 1, "live_judge"),
        ({"generator_pin": "anthropic/claude"}, {}, True, 1, "live_judge"),
        ({"artifact_id": "rep-wrong"}, {}, True, 1, "live_judge"),
    ],
    ids=[
        "valid-opted-in",
        "missing-when-opted-in",
        "run-id-mismatch",
        "empty-artifact-id",
        "open-calls",
        "unknown-calls",
        "cap-mismatch",
        "judge-cost-over-judge-cap",
        "combined-spend-over-0.25",
        "combined-caps-over-0.25",
        "judged-exceeds-known-calls",
        "judged-exceeds-recorded",
        "unexpected-judge-model",
        "unexpected-generator-pin",
        "artifact-id-mismatch",
    ],
)
def test_live_research_tier_validates_mandatory_judge_receipt_and_cross_checks(
    tmp_path: Path,
    case: tuple[dict[str, Any], dict[str, Any], bool, int, str | None],
) -> None:
    judge_patch, spend_patch, write_judge, expected_rc, needle = case
    staging, publish = tmp_path / "staging", tmp_path / "publish"
    publish.mkdir()
    _write_live_research_staging(staging)
    (staging / "live" / "research-output.json").write_text(
        json.dumps({"artifact_id": "rep-1", "type": "research_report"})
    )
    spend_path = staging / "live" / "live_spend.json"
    spend = json.loads(spend_path.read_text())
    spend.update(
        {
            "cap_usd": "0.20",
            "daily_budget_limit_usd": "0.20",
            "judge_cap_usd": "0.05",
            **spend_patch,
        }
    )
    spend_path.write_text(json.dumps(spend))
    if write_judge:
        (staging / "live" / "live_judge.json").write_text(
            json.dumps({**_VALID_JUDGE_RECEIPT, **judge_patch})
        )

    rc = proof_bundle.finalize(staging, publish, tier="live_research")
    assert rc == expected_rc
    manifest = json.loads((publish / "bundle/verification-manifest.json").read_text())
    assert "live_judge" in manifest["receipts"]
    if expected_rc == 0:
        assert manifest["verdict"] == "pass"
        assert manifest["receipts"]["live_judge"]["status"] == "pass"
        assert "diagnostic only" not in (publish / "bundle/SUMMARY.md").read_text()
    else:
        assert manifest["verdict"] == "fail"
        assert needle is not None
        assert any(needle in f for f in manifest["failures"]), manifest["failures"]


def test_unjudged_live_research_summary_clarifies_diagnostic_scope(
    tmp_path: Path,
) -> None:
    staging, publish = tmp_path / "staging", tmp_path / "publish"
    publish.mkdir()
    _write_live_research_staging(staging)

    assert proof_bundle.finalize(staging, publish, tier="live_research") == 0
    summary = (publish / "bundle/SUMMARY.md").read_text()
    assert "diagnostic only" in summary.lower()
    assert "--judge-max-usd" in summary


def test_live_judge_receipt_rejects_malformed_json_and_wrong_tier(
    tmp_path: Path,
) -> None:
    # 1. Malformed live_judge.json on live_research fails rather than silently passing.
    staging_bad, publish_bad = tmp_path / "bad_staging", tmp_path / "bad_publish"
    publish_bad.mkdir()
    _write_live_research_staging(staging_bad)
    (staging_bad / "live" / "live_judge.json").write_text("{not-json")

    assert proof_bundle.finalize(staging_bad, publish_bad, tier="live_research") == 1
    bad_manifest = json.loads(
        (publish_bad / "bundle/verification-manifest.json").read_text()
    )
    assert bad_manifest["verdict"] == "fail"
    assert bad_manifest["receipts"]["live_judge"]["status"] == "fail"
    assert "malformed" in bad_manifest["receipts"]["live_judge"]["detail"]

    # 2. live_judge.json on tier="live" is rejected.
    staging_tier, publish_tier = tmp_path / "tier_staging", tmp_path / "tier_publish"
    publish_tier.mkdir()
    _write_live_research_staging(staging_tier)
    (staging_tier / "live" / "live_judge.json").write_text(
        json.dumps(_VALID_JUDGE_RECEIPT)
    )

    assert proof_bundle.finalize(staging_tier, publish_tier, tier="live") == 1
    tier_manifest = json.loads(
        (publish_tier / "bundle/verification-manifest.json").read_text()
    )
    assert tier_manifest["verdict"] == "fail"
    assert tier_manifest["receipts"]["live_judge"]["status"] == "fail"
    assert "not permitted" in tier_manifest["receipts"]["live_judge"]["detail"]


def test_incomplete_judge_accounting_exits_3_from_runner(
    sandbox: Sandbox, tmp_path: Path
) -> None:
    template = tmp_path / "template"
    _write_live_research_staging(template)
    spend_path = template / "live" / "live_spend.json"
    spend = json.loads(spend_path.read_text())
    spend.update(
        {
            "cap_usd": "0.20",
            "daily_budget_limit_usd": "0.20",
            "judge_cap_usd": "0.05",
        }
    )
    spend_path.write_text(json.dumps(spend))
    (template / "live" / "research-output.json").write_text(
        json.dumps({"artifact_id": "rep-1", "type": "research_report"})
    )
    (template / "live" / "live_judge.json").write_text(
        json.dumps(
            {
                **_VALID_JUDGE_RECEIPT,
                "unknown_calls": 1,
                "unknown_cost_usd": "0.01",
            }
        )
    )
    _executable(
        sandbox.stubs / "pytest-stub",
        f"#!{sys.executable}\nimport os, shutil, sys\nfrom pathlib import Path\n"
        f"src, dst = Path({str(template)!r}), Path(os.environ['LIVE_STAGING'])\n"
        "for d in ('junit', 'snapshots', 'otel', 'live'):\n"
        "    shutil.copytree(src / d, dst / d, dirs_exist_ok=True)\n"
        "sys.exit(1)\n",
    )
    result = sandbox.run(
        "--yes-spend",
        "--research-only",
        "--max-usd",
        "0.20",
        "--judge-max-usd",
        "0.05",
        env={"OPENROUTER_API_KEY": SYNTHETIC_OR_KEY},
    )
    assert result.returncode == 3, result.stderr


def test_verify_run_bound_html_checks_material_findings_only() -> None:
    material = "Slow-wave sleep stabilizes hippocampal memory traces."
    question = "Does REM sleep also consolidate procedural motor skills?"
    report = json.dumps(
        {
            "worker-1": {
                "analysis_status": "grounded",
                "evidence_status": "recorded",
                "key_findings": [material, question],
                "finding_sources": [
                    {
                        "finding": material,
                        "refs": ["ev-1"],
                        "evidence_ids": ["ev-1"],
                    },
                    {
                        "finding": question,
                        "refs": ["ev-1"],
                        "evidence_ids": ["ev-1"],
                    },
                ],
                "source_evidence": {"recorded": ["ev-1"]},
            }
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    html_with_material_only = (
        "<html><body><article><small>Finding 1 · Supported</small>"
        f"<p>{material}</p></article></body></html>"
    )
    live._verify_run_bound_html(html_with_material_only, report)

    html_missing_material = (
        "<html><body><article><small>Finding 1 · Supported</small>"
        "<p>Unrelated text.</p></article></body></html>"
    )
    with pytest.raises(AssertionError, match="finding missing from HTML"):
        live._verify_run_bound_html(html_missing_material, report)
