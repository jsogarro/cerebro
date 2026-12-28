"""Unit tests for scripts/e2e_stack.sh, scripts/e2e_deadline.py, and E2E_CONTROL dispatch."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "e2e_stack.sh"
_DEADLINE = _REPO_ROOT / "scripts" / "e2e_deadline.py"

_GOOD_CONFIG = {
    "services": {
        "api": {
            "networks": {"e2e-internal": {"aliases": ["api-internal"]}},
            "ports": [],
            "environment": {
                "DEEPSEEK_API_KEY": "",
                "OPENROUTER_API_KEY": "",
                "GEMINI_API_KEY": "e2e-fixture-key-never-sent",
                "RESEARCH_WORKFLOW_PROVIDER": "deepseek",
            },
        }
    },
    "networks": {
        "e2e-internal": {"internal": True},
    },
}

_DOCKER_STUB_BODY = r"""#!__PYTHON__
import fcntl, json, os, signal, sys, time
from pathlib import Path

state_dir = Path(os.environ["STUB_STATE_DIR"])
binary_name = os.environ.get("STUB_BINARY_NAME", Path(sys.argv[0]).name)
state_file = state_dir / "state.json"
calls_file = state_dir / "calls.jsonl"
lock_file = state_dir / "stub.lock"
mutex_path = os.environ.get("E2E_STACK_MUTEX")

def check_mutex_free() -> bool | None:
    if not mutex_path or not Path(mutex_path).exists():
        return None
    fd = os.open(mutex_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return True
        except BlockingIOError:
            return False
    finally:
        os.close(fd)

def with_state(fn):
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        data = json.loads(state_file.read_text()) if state_file.exists() else {"containers": {}}
        res = fn(data)
        state_file.write_text(json.dumps(data))
        return res
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

def record(argv, mutex_free=None):
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with calls_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"binary": binary_name, "argv": argv, "mutex_free": mutex_free}) + "\n")
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

argv = sys.argv[1:]
is_compose_bin = os.environ.get("STUB_IS_COMPOSE_BIN") == "1"

if not is_compose_bin and argv and argv[0] == "ps":
    record(argv)
    if (state_dir / "ps_ignore_sigterm").exists():
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(120)
        sys.exit(0)
    ps_sleep = state_dir / "ps_sleep"
    if ps_sleep.exists():
        time.sleep(float(ps_sleep.read_text().strip()))
    include_all = any(
        a == "--all" or (a.startswith("-") and not a.startswith("--") and "a" in a)
        for a in argv[1:]
    )
    project = None
    for i, a in enumerate(argv):
        if a == "--filter" and i + 1 < len(argv):
            val = argv[i + 1]
            if val.startswith("label=com.docker.compose.project="):
                project = val.split("=", 2)[2]
        elif a.startswith("--filter=label=com.docker.compose.project="):
            project = a.split("=", 3)[3]
    def query(data):
        if project is None:
            return []
        st = data["containers"].get(project)
        if st is None:
            return []
        if include_all or st == "running":
            return [f"{project}-c1"]
        return []
    ids = with_state(query)
    if ids:
        print("\n".join(ids))
    sys.exit(0)

if is_compose_bin or (argv and argv[0] == "compose"):
    cargs = argv if is_compose_bin else argv[1:]
    # Parse -p <project> and subcommand
    project = None
    subcmd = None
    i = 0
    while i < len(cargs):
        tok = cargs[i]
        if tok in ("-p", "--project-name") and i + 1 < len(cargs):
            project = cargs[i + 1]
            i += 2
        elif tok in ("-f", "--file") and i + 1 < len(cargs):
            i += 2
        elif tok.startswith("-"):
            i += 1
        else:
            subcmd = tok
            break
    mfree = check_mutex_free() if subcmd in ("up", "down") else None
    record(argv, mutex_free=mfree)
    if subcmd == "config":
        cfg_file = state_dir / "config.json"
        if cfg_file.exists():
            print(cfg_file.read_text())
        else:
            print(__GOOD_CONFIG__)
        sys.exit(0)
    if subcmd == "up":
        if (state_dir / "up_block").exists():
            up_state = (state_dir / "up_block").read_text().strip() or "created"
            if project:
                with_state(lambda d: d["containers"].__setitem__(project, up_state))
            (state_dir / "up_entered").write_text(project or "")
            while not (state_dir / "up_release").exists():
                time.sleep(0.05)
        if project:
            with_state(lambda d: d["containers"].__setitem__(project, "running"))
        sys.exit(0)
    if subcmd == "down":
        if (state_dir / "down_block").exists():
            try:
                (state_dir / "down_block").unlink()
                should_block = True
            except FileNotFoundError:
                should_block = False
            if should_block:
                (state_dir / "down_entered").write_text(project or "")
                while not (state_dir / "down_release").exists():
                    time.sleep(0.05)
        if (state_dir / "fail_down").exists():
            sys.exit(1)
        if project:
            with_state(lambda d: d["containers"].pop(project, None))
        sys.exit(0)
    sys.exit(0)

record(argv)
sys.exit(0)
"""

_CURL_STUB_BODY = r"""#!__PYTHON__
import fcntl, json, os, sys, time
from pathlib import Path

state_dir = Path(os.environ["STUB_STATE_DIR"])
calls_file = state_dir / "calls.jsonl"
lock_file = state_dir / "stub.lock"
mutex_path = os.environ.get("E2E_STACK_MUTEX")

def check_mutex_free() -> bool | None:
    if not mutex_path or not Path(mutex_path).exists():
        return None
    fd = os.open(mutex_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return True
        except BlockingIOError:
            return False
    finally:
        os.close(fd)

argv = sys.argv[1:]
url = next((a for a in argv if a.startswith("http://") or a.startswith("https://")), "")
fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o600)
try:
    fcntl.flock(fd, fcntl.LOCK_EX)
    with calls_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"binary": "curl", "argv": argv, "mutex_free": check_mutex_free()}) + "\n")
finally:
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)

if url.endswith("/ready"):
    if (state_dir / "curl_block").exists():
        (state_dir / "curl_entered").write_text(str(os.getpid()))
        while not (state_dir / "curl_release").exists():
            time.sleep(0.05)
    if (state_dir / "fail_ready").exists():
        sys.exit(22)
    print(json.dumps({"status": "ready", "checks": {"grammar": "ok"}}))
    sys.exit(0)

if url.endswith("/__e2e__/stack-id"):
    print(json.dumps({"stack_id": os.environ.get("E2E_STACK_ID", "unknown")}))
    sys.exit(0)

if url.endswith("/__e2e__/egress-probe"):
    if (state_dir / "partial_egress").exists():
        print(json.dumps({
            "targets": [
                {"name": "example", "host": "example.com", "port": 443, "reachable": False, "error": "unreachable"},
                {"name": "otlp-sink", "host": "otlp-sink", "port": 4318, "reachable": True, "error": None},
            ]
        }))
        sys.exit(0)
    if (state_dir / "fail_egress").exists():
        print(json.dumps({
            "targets": [
                {"name": "cloudflare", "host": "1.1.1.1", "port": 443, "reachable": True, "error": None},
                {"name": "languagetool", "host": "languagetool-e2e", "port": 8010, "reachable": True, "error": None},
                {"name": "otlp-sink", "host": "otlp-sink", "port": 4318, "reachable": True, "error": None},
            ]
        }))
        sys.exit(0)
    print(json.dumps({
        "targets": [
            {"name": "cloudflare", "host": "1.1.1.1", "port": 443, "reachable": False, "error": "unreachable"},
            {"name": "example", "host": "example.com", "port": 443, "reachable": False, "error": "unreachable"},
            {"name": "gemini", "host": "generativelanguage.googleapis.com", "port": 443, "reachable": False, "error": "unreachable"},
            {"name": "languagetool", "host": "languagetool-e2e", "port": 8010, "reachable": True, "error": None},
            {"name": "otlp-sink", "host": "otlp-sink", "port": 4318, "reachable": True, "error": None},
        ]
    }))
    sys.exit(0)

print("{}")
sys.exit(0)
"""


def _build_timeout_free_bin(bin_dir: Path, state_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    needed = (
        "bash",
        "sh",
        "cat",
        "rm",
        "mv",
        "mkdir",
        "rmdir",
        "chmod",
        "sleep",
        "kill",
        "dirname",
        "basename",
        "pwd",
        "env",
        "openssl",
        "date",
        "mktemp",
        "grep",
        "sed",
        "awk",
        "tr",
        "head",
        "tail",
        "wc",
        "cut",
        "ls",
        "id",
        "stat",
        "touch",
        "printf",
    )
    for cmd in needed:
        found = shutil.which(cmd)
        if found:
            target = bin_dir / cmd
            if not target.exists():
                target.symlink_to(found)
    # Symlink the test interpreter as python3
    py_link = bin_dir / "python3"
    if not py_link.exists():
        py_link.symlink_to(sys.executable)

    docker_stub = bin_dir / "docker"
    docker_stub.write_text(
        _DOCKER_STUB_BODY.replace("__PYTHON__", sys.executable).replace(
            "__GOOD_CONFIG__", repr(json.dumps(_GOOD_CONFIG))
        ),
        encoding="utf-8",
    )
    docker_stub.chmod(0o755)

    curl_stub = bin_dir / "curl"
    curl_stub.write_text(
        _CURL_STUB_BODY.replace("__PYTHON__", sys.executable), encoding="utf-8"
    )
    curl_stub.chmod(0o755)


def _make_compose_stub(path: Path, binary_name: str) -> Path:
    body = _DOCKER_STUB_BODY.replace("__PYTHON__", sys.executable).replace(
        "__GOOD_CONFIG__", repr(json.dumps(_GOOD_CONFIG))
    )
    wrapper = (
        f"#!{sys.executable}\n"
        f"import os\n"
        f"os.environ['STUB_IS_COMPOSE_BIN'] = '1'\n"
        f"os.environ['STUB_BINARY_NAME'] = {binary_name!r}\n" + body.split("\n", 1)[1]
    )
    path.write_text(wrapper, encoding="utf-8")
    path.chmod(0o755)
    return path


class _Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.bin_dir = tmp_path / "bin"
        self.state_dir = tmp_path / "state"
        self.state_dir.mkdir()
        self.lock_dir = tmp_path / "cerebro-e2e-stack.lock"
        self.mutex = tmp_path / "cerebro-e2e-stack.mutex"
        self.worktree = self.make_worktree("wt-a")
        _build_timeout_free_bin(self.bin_dir, self.state_dir)
        assert shutil.which("timeout", path=str(self.bin_dir)) is None
        assert shutil.which("gtimeout", path=str(self.bin_dir)) is None

    def make_worktree(self, name: str) -> Path:
        wt = self.root / name
        wt.mkdir(exist_ok=True)
        (wt / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
        (wt / "docker-compose.e2e.yml").write_text("services: {}\n", encoding="utf-8")
        return wt

    def env(
        self,
        *,
        worktree: Path | None = None,
        compose: str | None = None,
        extra: dict[str, str] | None = None,
    ) -> dict[str, str]:
        e = {
            "PATH": str(self.bin_dir),
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "STUB_STATE_DIR": str(self.state_dir),
            "E2E_STACK_LOCK_DIR": str(self.lock_dir),
            "E2E_STACK_MUTEX": str(self.mutex),
            "E2E_WORKTREE": str(worktree or self.worktree),
            "E2E_WAIT_POLL_SECONDS": "0.2",
        }
        if compose is not None:
            e["E2E_COMPOSE"] = compose
        if extra:
            e.update(extra)
        return e

    def run(
        self,
        *args: str,
        worktree: Path | None = None,
        compose: str | None = None,
        extra: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        wt = worktree or self.worktree
        return subprocess.run(
            ["bash", str(_SCRIPT), *args],
            cwd=wt,
            env=self.env(worktree=wt, compose=compose, extra=extra),
            capture_output=True,
            text=True,
            check=False,
        )

    def popen(
        self,
        *args: str,
        worktree: Path | None = None,
        compose: str | None = None,
        extra: dict[str, str] | None = None,
    ) -> subprocess.Popen[str]:
        wt = worktree or self.worktree
        return subprocess.Popen(
            ["bash", str(_SCRIPT), *args],
            cwd=wt,
            env=self.env(worktree=wt, compose=compose, extra=extra),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def calls(self) -> list[dict[str, Any]]:
        cf = self.state_dir / "calls.jsonl"
        if not cf.exists():
            return []
        return [
            json.loads(line) for line in cf.read_text().splitlines() if line.strip()
        ]

    def compose_calls(self) -> list[dict[str, Any]]:
        return [
            c
            for c in self.calls()
            if c["binary"] != "curl"
            and (c["binary"] != "docker" or (c["argv"] and c["argv"][0] == "compose"))
        ]

    def set_container(self, project: str, state: str | None) -> None:
        sf = self.state_dir / "state.json"
        data = json.loads(sf.read_text()) if sf.exists() else {"containers": {}}
        if state is None:
            data["containers"].pop(project, None)
        else:
            data["containers"][project] = state
        sf.write_text(json.dumps(data))

    def containers(self) -> dict[str, str]:
        sf = self.state_dir / "state.json"
        if not sf.exists():
            return {}
        return json.loads(sf.read_text()).get("containers", {})

    def read_owner(self) -> dict[str, str]:
        owner = self.lock_dir / "owner"
        out: dict[str, str] = {}
        for line in owner.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
        return out

    def parse_env_file(self, path: Path) -> dict[str, str]:
        out: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                parts = shlex.split(v)
                out[k] = parts[0] if len(parts) == 1 else v
        return out


@pytest.fixture
def h(tmp_path: Path) -> _Harness:
    return _Harness(tmp_path)


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    else:
        return True


def _wait_for_file(path: Path, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {path}")


# --- Step 4 control dispatcher test ---


async def test_without_e2e_control_the_prefix_reaches_the_product_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e.stack_fixtures.control import (
        build_dispatcher,
        maybe_build_control_app,
    )

    monkeypatch.delenv("E2E_CONTROL", raising=False)
    product = FastAPI()

    @product.get("/__e2e__/stack-id")
    async def product_handler() -> dict[str, str]:
        return {"reached": "product"}

    control = maybe_build_control_app(product)
    assert control is None
    dispatcher = build_dispatcher(product, control)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=dispatcher), base_url="http://test"
    ) as client:
        resp = await client.get("/__e2e__/stack-id")
    assert resp.status_code == 200
    assert resp.json() == {"reached": "product"}


# --- Step 5 stack script tests ---


def test_every_compose_call_names_the_project(h: _Harness) -> None:
    up = h.run("up")
    assert up.returncode == 0, up.stderr
    owner_file = Path(up.stdout.strip())
    down = h.run("down", "--owner-file", str(owner_file))
    assert down.returncode == 0, down.stderr

    for call in h.compose_calls():
        argv = call["argv"]
        if "config" in argv:
            continue
        assert "-p" in argv, call
        proj = argv[argv.index("-p") + 1]
        assert re.fullmatch(r"cerebro-e2e-\d+", proj), proj


def test_every_compose_call_goes_to_the_selected_binary(h: _Harness) -> None:
    custom = _make_compose_stub(h.bin_dir / "compose-pinned", "compose-pinned")

    # 1. Successful up + down
    up = h.run("up", compose=str(custom))
    assert up.returncode == 0, up.stderr
    owner_file = Path(up.stdout.strip())
    assert (
        h.run("down", "--owner-file", str(owner_file), compose=str(custom)).returncode
        == 0
    )

    # 2. Rollback down -v
    (h.state_dir / "fail_egress").write_text("1")
    failed = h.run("up", compose=str(custom))
    assert failed.returncode != 0
    (h.state_dir / "fail_egress").unlink()

    # 3. Interrupted start + recover
    (h.state_dir / "curl_block").write_text("1")
    proc = h.popen("up", compose=str(custom))
    _wait_for_file(h.state_dir / "curl_entered")
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=5)
    (h.state_dir / "curl_block").unlink()
    nonce = h.read_owner()["nonce"]
    rec = h.run("recover", "--nonce", nonce, compose=str(custom))
    assert rec.returncode == 0, rec.stderr

    calls = h.calls()
    pinned_subcmds = [c["argv"] for c in calls if c["binary"] == "compose-pinned"]
    assert any("config" in a for a in pinned_subcmds)
    assert any("up" in a for a in pinned_subcmds)
    assert sum(1 for a in pinned_subcmds if "down" in a and "-v" in a) >= 3
    assert not any(
        c["binary"] == "docker" and c["argv"] and c["argv"][0] == "compose"
        for c in calls
    )
    assert any(
        c["binary"] == "docker" and c["argv"] and c["argv"][0] == "ps" for c in calls
    )

    # 4. With E2E_COMPOSE unset, calls arrive at docker compose
    (h.state_dir / "calls.jsonl").unlink()
    up2 = h.run("up")
    assert up2.returncode == 0, up2.stderr
    assert h.run("down", "--owner-file", up2.stdout.strip()).returncode == 0
    docker_compose_calls = [
        c for c in h.calls() if c["binary"] == "docker" and c["argv"][:1] == ["compose"]
    ]
    assert any("config" in c["argv"] for c in docker_compose_calls)
    assert any("up" in c["argv"] for c in docker_compose_calls)
    assert any("down" in c["argv"] for c in docker_compose_calls)


def test_down_and_recover_use_the_recorded_compose_command(h: _Harness) -> None:
    stub_a = _make_compose_stub(h.bin_dir / "compose-a", "compose-a")
    stub_b = _make_compose_stub(h.bin_dir / "compose-b", "compose-b")

    up = h.run("up", compose=str(stub_a))
    assert up.returncode == 0, up.stderr
    owner_file = up.stdout.strip()
    (h.state_dir / "calls.jsonl").unlink()

    down = h.run("down", "--owner-file", owner_file, compose=str(stub_b))
    assert down.returncode == 0, down.stderr
    down_calls = [c for c in h.compose_calls() if "down" in c["argv"]]
    assert len(down_calls) == 1
    assert down_calls[0]["binary"] == "compose-a"

    # Interrupted start under stub A, recover invoked under stub B
    (h.state_dir / "curl_block").write_text("1")
    proc = h.popen("up", compose=str(stub_a))
    _wait_for_file(h.state_dir / "curl_entered")
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=5)
    (h.state_dir / "curl_block").unlink()
    nonce = h.read_owner()["nonce"]
    (h.state_dir / "calls.jsonl").unlink()

    rec = h.run("recover", "--nonce", nonce, compose=str(stub_b))
    assert rec.returncode == 0, rec.stderr
    rec_calls = [c for c in h.compose_calls() if "down" in c["argv"]]
    assert len(rec_calls) == 1
    assert rec_calls[0]["binary"] == "compose-a"


def test_the_behaviour_gate_refuses_a_compose_that_ignores_override(
    h: _Harness,
) -> None:
    marker = "SECRET-MARKER-DO-NOT-PRINT-9911"
    bad_configs = [
        # Both broken (v2.23.3 output)
        {
            "services": {
                "api": {
                    "networks": {"e2e-internal": {}, "research-network": {}},
                    "ports": [{"published": "8000", "target": 8000}],
                    "environment": {"E2E_CONTROL_TOKEN": marker},
                }
            }
        },
        # Extra network only
        {
            "services": {
                "api": {
                    "networks": {"e2e-internal": {}, "research-network": {}},
                    "ports": [],
                    "environment": {"E2E_CONTROL_TOKEN": marker},
                }
            }
        },
        # Published port only
        {
            "services": {
                "api": {
                    "networks": {"e2e-internal": {}},
                    "ports": [{"published": "8000", "target": 8000}],
                    "environment": {"E2E_CONTROL_TOKEN": marker},
                }
            }
        },
    ]

    for cfg in bad_configs:
        (h.state_dir / "config.json").write_text(json.dumps(cfg))
        if (h.state_dir / "calls.jsonl").exists():
            (h.state_dir / "calls.jsonl").unlink()
        res = h.run("up")
        assert res.returncode == 78, (res.returncode, res.stdout, res.stderr)
        assert not h.lock_dir.exists()
        assert not (h.worktree / "test-results").exists()
        assert not any("up" in c["argv"] for c in h.compose_calls())
        assert marker not in res.stdout
        assert marker not in res.stderr

    # Expected render proceeds to the lock
    (h.state_dir / "config.json").write_text(json.dumps(_GOOD_CONFIG))
    ok = h.run("up")
    assert ok.returncode == 0, ok.stderr
    assert h.lock_dir.exists()
    assert h.run("down", "--owner-file", ok.stdout.strip()).returncode == 0


def test_the_deadline_helper_ends_a_hung_command_with_124() -> None:
    # 1. Plain expiry -> 124 within 3s
    t0 = time.monotonic()
    r1 = subprocess.run(
        [
            sys.executable,
            str(_DEADLINE),
            "1",
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ],
        check=False,
    )
    assert r1.returncode == 124
    assert time.monotonic() - t0 < 3.0

    # 2. With -k 1, child ignoring SIGTERM is SIGKILLed within 4s
    ignore_term = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
    t1 = time.monotonic()
    r2 = subprocess.run(
        [
            sys.executable,
            str(_DEADLINE),
            "-k",
            "1",
            "1",
            sys.executable,
            "-c",
            ignore_term,
        ],
        check=False,
    )
    assert r2.returncode == 124
    assert time.monotonic() - t1 < 4.0

    # 3. Without -k, child ignoring SIGTERM is killed at the deadline
    t2 = time.monotonic()
    r3 = subprocess.run(
        [sys.executable, str(_DEADLINE), "1", sys.executable, "-c", ignore_term],
        check=False,
    )
    assert r3.returncode == 124
    assert time.monotonic() - t2 < 3.0

    # 4. Command finishing in time keeps its exit code
    r4 = subprocess.run(
        [
            sys.executable,
            str(_DEADLINE),
            "5",
            sys.executable,
            "-c",
            "import sys; sys.exit(42)",
        ],
        check=False,
    )
    assert r4.returncode == 42

    # 5. Static check: every docker ps in scripts/e2e_stack.sh runs through e2e_deadline.py with -k
    script_text = _SCRIPT.read_text(encoding="utf-8")
    ps_lines = [
        line.strip()
        for line in script_text.splitlines()
        if "docker ps" in line and not line.strip().startswith("#")
    ]
    assert ps_lines, "expected docker ps invocation in scripts/e2e_stack.sh"
    for line in ps_lines:
        assert "e2e_deadline.py" in line and "-k" in line, line


def test_proof_workflow_runs_each_phase_under_the_deadline_helper() -> None:
    workflow = (_REPO_ROOT / ".github/workflows/e2e-tests.yml").read_text()
    for command in (
        "pytest tests/e2e/",
        "bash scripts/run_e2e_proof.sh",
        "python scripts/proof_bundle.py collect",
        "docker compose -f docker-compose.yml -f docker-compose.e2e.yml logs",
        "scripts/verify_restore.sh",
        "python scripts/proof_bundle.py finalize",
    ):
        assert re.search(
            rf"^ +python scripts/e2e_deadline\.py -k \d+ \d+ {re.escape(command)} ",
            workflow,
            re.MULTILINE,
        ), command


def test_a_hung_container_probe_releases_the_mutex(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr

    (h.state_dir / "ps_ignore_sigterm").write_text("1")
    t0 = time.monotonic()
    contender = h.run("up", "--no-wait")
    elapsed = time.monotonic() - t0
    assert elapsed < 30.0
    assert contender.returncode == 75, (contender.returncode, contender.stderr)

    # Non-blocking flock on the mutex succeeds afterwards
    fd = os.open(h.mutex, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def test_a_contender_waits_for_a_ready_stack_and_acquires_after_down(
    h: _Harness,
) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    owner_a = Path(up_a.stdout.strip())
    lock_a = h.read_owner()
    assert lock_a["state"] == "ready"
    assert not _is_pid_alive(int(lock_a["pid"]))

    (h.state_dir / "calls.jsonl").unlink()
    proc_b = h.popen("up", "--wait-seconds", "30")
    time.sleep(4.0)
    assert proc_b.poll() is None, "B should still be waiting after 4s"
    b_compose = h.compose_calls()
    assert all("config" in c["argv"] for c in b_compose), b_compose
    assert len(b_compose) <= 1

    down_a = h.run("down", "--owner-file", str(owner_a))
    assert down_a.returncode == 0, down_a.stderr

    stdout_b, stderr_b = proc_b.communicate(timeout=10)
    assert proc_b.returncode == 0, stderr_b
    assert "stale" not in stderr_b.lower()
    assert "interrupted" not in stderr_b.lower()
    owner_b = Path(stdout_b.strip())
    assert owner_b.is_file()
    env_b = h.parse_env_file(owner_b)
    assert h.read_owner()["nonce"] == env_b["E2E_STACK_NONCE"]


def test_no_wait_against_a_ready_stack_exits_75(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    lock_a = h.read_owner()
    assert not _is_pid_alive(int(lock_a["pid"]))

    (h.state_dir / "calls.jsonl").unlink()
    b = h.run("up", "--no-wait")
    assert b.returncode == 75
    assert b.stdout == ""
    assert lock_a["project"] in b.stderr
    assert lock_a["worktree"] in b.stderr
    b_compose = h.compose_calls()
    assert all("config" in c["argv"] for c in b_compose), b_compose


def test_the_handoff_is_recorded_before_up_exits(h: _Harness) -> None:
    (h.state_dir / "curl_block").write_text("1")
    proc = h.popen("up")
    _wait_for_file(h.state_dir / "curl_entered")
    during = h.read_owner()
    assert during["state"] == "starting"

    (h.state_dir / "curl_release").write_text("1")
    stdout, stderr = proc.communicate(timeout=10)
    assert proc.returncode == 0, stderr
    after = h.read_owner()
    assert after["state"] == "ready"
    assert after["nonce"] == during["nonce"]
    assert after["nonce"] == h.parse_env_file(Path(stdout.strip()))["E2E_STACK_NONCE"]


def test_up_prints_one_owner_record_path_and_the_record_is_private(h: _Harness) -> None:
    res = h.run("up")
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert len(lines) == 1
    record = Path(lines[0])
    assert record.is_file()
    assert stat.S_IMODE(record.stat().st_mode) == 0o600


def test_the_default_owner_record_survives_playwright_clearing_test_results(
    h: _Harness,
) -> None:
    # pytest-playwright empties `test-results/` at session start; a record
    # there would be gone before `down` or `recover` needs it.
    res = h.run("up")
    assert res.returncode == 0, res.stderr
    record = Path(res.stdout.strip())
    shutil.rmtree(h.worktree / "test-results", ignore_errors=True)
    assert record.is_file()


def test_down_removes_only_its_own_project_and_releases_the_lock(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    owner_a = Path(up_a.stdout.strip())
    proj_a = h.parse_env_file(owner_a)["COMPOSE_PROJECT_NAME"]
    h.set_container("cerebro-other-project", "running")
    (h.state_dir / "calls.jsonl").unlink()

    down = h.run("down", "--owner-file", str(owner_a))
    assert down.returncode == 0, down.stderr
    down_calls = [c for c in h.compose_calls() if "down" in c["argv"]]
    assert len(down_calls) == 1
    assert "-v" in down_calls[0]["argv"]
    assert proj_a in down_calls[0]["argv"]
    assert not owner_a.exists()
    assert not h.lock_dir.exists()
    assert "cerebro-other-project" in h.containers()


def test_down_without_an_owner_file_does_nothing(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    owner_bytes = (h.lock_dir / "owner").read_bytes()
    (h.state_dir / "calls.jsonl").unlink()

    res = h.run("down")
    assert res.returncode == 64
    assert h.calls() == []
    assert (h.lock_dir / "owner").read_bytes() == owner_bytes


def test_a_runner_that_lost_the_lock_cannot_tear_down_the_winner(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    owner_bytes = (h.lock_dir / "owner").read_bytes()
    wt_b = h.make_worktree("wt-b")
    (h.state_dir / "calls.jsonl").unlink()

    b_up = h.run("up", "--no-wait", worktree=wt_b)
    assert b_up.returncode == 75
    assert b_up.stdout == ""
    assert all("config" in c["argv"] for c in h.compose_calls())

    b_down = h.run("down", "--owner-file", "", worktree=wt_b)
    assert b_down.returncode == 0
    assert not any("down" in c["argv"] for c in h.compose_calls())
    assert h.lock_dir.exists()
    assert (h.lock_dir / "owner").read_bytes() == owner_bytes


def test_a_same_worktree_losing_contender_leaves_the_holders_record_untouched(
    h: _Harness,
) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    record_a = Path(up_a.stdout.strip())
    bytes_before = record_a.read_bytes()
    mtime_before = record_a.stat().st_mtime_ns
    owner_before = (h.lock_dir / "owner").read_bytes()
    tr_listing = sorted(
        p.relative_to(h.worktree) for p in (h.worktree / "test-results").rglob("*")
    )
    run_dir = h.worktree / ".e2e-run"
    run_listing = (
        sorted(p.relative_to(h.worktree) for p in run_dir.rglob("*"))
        if run_dir.exists()
        else []
    )

    b_up = h.run("up", "--no-wait")
    assert b_up.returncode == 75
    assert b_up.stdout == ""

    assert record_a.read_bytes() == bytes_before
    assert record_a.stat().st_mtime_ns == mtime_before
    assert (
        sorted(
            p.relative_to(h.worktree) for p in (h.worktree / "test-results").rglob("*")
        )
        == tr_listing
    )
    after_run_listing = (
        sorted(p.relative_to(h.worktree) for p in run_dir.rglob("*"))
        if run_dir.exists()
        else []
    )
    assert after_run_listing == run_listing
    assert (h.lock_dir / "owner").read_bytes() == owner_before

    (h.state_dir / "calls.jsonl").unlink()
    proj_a = h.parse_env_file(record_a)["COMPOSE_PROJECT_NAME"]
    down_a = h.run("down", "--owner-file", str(record_a))
    assert down_a.returncode == 0, down_a.stderr
    down_calls = [c for c in h.compose_calls() if "down" in c["argv"]]
    assert len(down_calls) == 1
    assert proj_a in down_calls[0]["argv"] and "-v" in down_calls[0]["argv"]
    assert not h.lock_dir.exists()


def test_up_refuses_an_owner_file_that_already_exists(h: _Harness) -> None:
    existing = h.root / "existing.env"
    existing.write_bytes(b"KEEP_ME=1\n")
    res = h.run("up", "--owner-file", str(existing))
    assert res.returncode == 64
    assert existing.read_bytes() == b"KEEP_ME=1\n"
    assert not h.lock_dir.exists()


def test_down_refuses_a_matching_project_with_a_different_nonce(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    owner_a = Path(up_a.stdout.strip())
    env_a = h.parse_env_file(owner_a)
    forged = h.root / "forged.env"
    forged.write_text(
        f"COMPOSE_PROJECT_NAME={shlex.quote(env_a['COMPOSE_PROJECT_NAME'])}\n"
        f"E2E_COMPOSE={shlex.quote(env_a['E2E_COMPOSE'])}\n"
        f"E2E_COMPOSE_FILES={shlex.quote(env_a['E2E_COMPOSE_FILES'])}\n"
        f"E2E_STACK_NONCE='wrongnonce0000000000000000000000'\n",
        encoding="utf-8",
    )
    owner_before = (h.lock_dir / "owner").read_bytes()
    (h.state_dir / "calls.jsonl").unlink()

    res = h.run("down", "--owner-file", str(forged))
    assert res.returncode == 0
    assert not any("down" in c["argv"] for c in h.compose_calls())
    assert (h.lock_dir / "owner").read_bytes() == owner_before


def test_a_failed_gate_after_containers_start_rolls_back(h: _Harness) -> None:
    (h.state_dir / "fail_egress").write_text("1")
    res = h.run("up")
    assert res.returncode != 0
    assert res.stdout.strip() == ""

    comp = [c["argv"] for c in h.compose_calls() if "config" not in c["argv"]]
    up_idx = next(i for i, a in enumerate(comp) if "up" in a)
    proj = comp[up_idx][comp[up_idx].index("-p") + 1]
    downs = [i for i, a in enumerate(comp) if "down" in a and "-v" in a and proj in a]
    assert len(downs) == 1 and downs[0] > up_idx
    assert not h.lock_dir.exists()
    tr = h.worktree / "test-results"
    assert not (tr.exists() and list(tr.rglob("*.env")))

    (h.state_dir / "fail_egress").unlink()
    ok = h.run("up")
    assert ok.returncode == 0, ok.stderr
    assert "stale lock" not in ok.stderr.lower()


def test_a_readiness_timeout_rolls_back(h: _Harness) -> None:
    (h.state_dir / "fail_ready").write_text("1")
    res = h.run("up", extra={"E2E_READY_TIMEOUT_SECONDS": "1"})
    assert res.returncode != 0
    assert res.stdout.strip() == ""

    comp = [c["argv"] for c in h.compose_calls() if "config" not in c["argv"]]
    up_idx = next(i for i, a in enumerate(comp) if "up" in a)
    proj = comp[up_idx][comp[up_idx].index("-p") + 1]
    downs = [i for i, a in enumerate(comp) if "down" in a and "-v" in a and proj in a]
    assert len(downs) == 1 and downs[0] > up_idx
    assert not h.lock_dir.exists()

    (h.state_dir / "fail_ready").unlink()
    ok = h.run("up")
    assert ok.returncode == 0, ok.stderr
    assert "stale lock" not in ok.stderr.lower()


def test_a_failed_rollback_leaves_a_recoverable_lock(h: _Harness) -> None:
    stub = _make_compose_stub(h.bin_dir / "compose-rb", "compose-rb")
    (h.state_dir / "fail_egress").write_text("1")
    (h.state_dir / "fail_down").write_text("1")

    res = h.run("up", compose=str(stub))
    assert res.returncode != 0
    rollback_downs = [
        c for c in h.compose_calls() if "down" in c["argv"] and "-v" in c["argv"]
    ]
    assert len(rollback_downs) == 1, (rollback_downs, res.stderr)
    assert rollback_downs[0]["binary"] == "compose-rb"
    assert h.lock_dir.exists()
    owner = h.read_owner()
    assert owner["state"] == "starting"
    assert owner["nonce"]
    assert owner["compose"] == str(stub)
    assert "docker-compose.e2e.yml" in owner["compose_files"]

    (h.state_dir / "fail_egress").unlink()
    contender = h.run("up", "--no-wait", compose=str(stub))
    assert contender.returncode == 76, (contender.returncode, contender.stderr)
    rec_lines = [
        line.strip()
        for line in contender.stderr.splitlines()
        if line.strip().startswith("scripts/e2e_stack.sh recover --nonce ")
    ]
    assert len(rec_lines) == 1

    (h.state_dir / "fail_down").unlink()
    (h.state_dir / "calls.jsonl").unlink()
    rec = h.run("recover", "--nonce", owner["nonce"])
    assert rec.returncode == 0, rec.stderr
    downs = [c for c in h.compose_calls() if "down" in c["argv"] and "-v" in c["argv"]]
    assert len(downs) == 1
    assert downs[0]["binary"] == "compose-rb"
    assert str(h.worktree / "docker-compose.e2e.yml") in downs[0]["argv"]
    assert not h.lock_dir.exists()


def test_a_signal_during_up_rolls_back(h: _Harness) -> None:
    (h.state_dir / "curl_block").write_text("1")
    proc = h.popen("up")
    _wait_for_file(h.state_dir / "curl_entered")
    proc.send_signal(signal.SIGTERM)
    stdout, _ = proc.communicate(timeout=10)
    assert proc.returncode != 0
    assert stdout.strip() == ""
    assert not h.lock_dir.exists()
    assert h.containers() == {}


def test_a_start_that_died_before_any_container_is_recovered(h: _Harness) -> None:
    h.lock_dir.mkdir(parents=True)
    (h.lock_dir / "owner").write_text(
        "state=starting\n"
        "pid=999999\n"
        "project=cerebro-e2e-dead\n"
        f"worktree={h.worktree}\n"
        "nonce=deadnonce00000000000000000000000\n"
        "compose=docker compose\n"
        f"compose_files=-f {h.worktree}/docker-compose.yml -f {h.worktree}/docker-compose.e2e.yml\n",
        encoding="utf-8",
    )
    res = h.run("up")
    assert res.returncode == 0, res.stderr
    assert h.read_owner()["nonce"] != "deadnonce00000000000000000000000"


def test_a_ready_lock_whose_stack_is_gone_is_recovered(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    proj_a = h.parse_env_file(Path(up_a.stdout.strip()))["COMPOSE_PROJECT_NAME"]
    # Simulate external removal of the stack
    subprocess.run(
        [str(h.bin_dir / "docker"), "compose", "-p", proj_a, "down"],
        env=h.env(),
        check=True,
    )
    up_b = h.run("up", "--no-wait")
    assert up_b.returncode == 0, up_b.stderr


def test_a_starting_project_with_only_a_created_container_is_an_interrupted_start(
    h: _Harness,
) -> None:
    (h.state_dir / "up_block").write_text("created")
    proc = h.popen("up")
    _wait_for_file(h.state_dir / "up_entered")
    killed_proj = (h.state_dir / "up_entered").read_text().strip()
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=5)
    (h.state_dir / "up_block").unlink()
    assert h.containers().get(killed_proj) == "created"

    (h.state_dir / "calls.jsonl").unlink()
    b = h.run("up", "--no-wait")
    assert b.returncode == 76, (b.returncode, b.stderr)
    assert all("config" in c["argv"] for c in h.compose_calls())
    rec_lines = [
        line.strip()
        for line in b.stderr.splitlines()
        if line.strip().startswith("scripts/e2e_stack.sh recover --nonce ")
    ]
    assert len(rec_lines) == 1

    # Execute the printed line verbatim (resolved via scripts/e2e_stack.sh in repo root)
    (h.state_dir / "calls.jsonl").unlink()
    cmd = rec_lines[0].replace(
        "scripts/e2e_stack.sh", f"bash {shlex.quote(str(_SCRIPT))}", 1
    )
    rec = subprocess.run(
        ["sh", "-c", cmd],
        cwd=h.worktree,
        env=h.env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert rec.returncode == 0, rec.stderr
    downs = [
        c
        for c in h.compose_calls()
        if "down" in c["argv"] and "-v" in c["argv"] and killed_proj in c["argv"]
    ]
    assert len(downs) == 1
    assert killed_proj not in h.containers()
    assert not h.lock_dir.exists()

    ok = h.run("up")
    assert ok.returncode == 0, ok.stderr


def test_a_ready_project_with_stopped_containers_is_held_and_its_owner_down_removes_it(
    h: _Harness,
) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    owner_a = Path(up_a.stdout.strip())
    proj_a = h.parse_env_file(owner_a)["COMPOSE_PROJECT_NAME"]
    h.set_container(proj_a, "exited")
    owner_bytes = (h.lock_dir / "owner").read_bytes()
    (h.state_dir / "calls.jsonl").unlink()

    b = h.run("up", "--no-wait")
    assert b.returncode == 75
    assert all("config" in c["argv"] for c in h.compose_calls())
    assert (h.lock_dir / "owner").read_bytes() == owner_bytes

    (h.state_dir / "calls.jsonl").unlink()
    down_a = h.run("down", "--owner-file", str(owner_a))
    assert down_a.returncode == 0, down_a.stderr
    downs = [
        c
        for c in h.compose_calls()
        if "down" in c["argv"] and "-v" in c["argv"] and proj_a in c["argv"]
    ]
    assert len(downs) == 1
    assert proj_a not in h.containers()
    assert not h.lock_dir.exists()

    up_b = h.run("up")
    assert up_b.returncode == 0, up_b.stderr


def test_the_container_query_lists_all_states(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    h.run("up", "--no-wait")
    h.run("down", "--owner-file", up_a.stdout.strip())

    ps_calls = [
        c["argv"]
        for c in h.calls()
        if c["binary"] == "docker" and c["argv"][:1] == ["ps"]
    ]
    assert ps_calls, "expected at least one docker ps call"
    for argv in ps_calls:
        has_all = any(
            a == "--all" or (a.startswith("-") and not a.startswith("--") and "a" in a)
            for a in argv[1:]
        )
        assert has_all, argv
        assert any("label=com.docker.compose.project=" in a for a in argv), argv


def test_concurrent_contenders_recover_a_stale_lock_exactly_once(h: _Harness) -> None:
    h.lock_dir.mkdir(parents=True)
    (h.lock_dir / "owner").write_text(
        "state=starting\n"
        "pid=999999\n"
        "project=cerebro-e2e-stale\n"
        f"worktree={h.worktree}\n"
        "nonce=stalenonce0000000000000000000000\n"
        "compose=docker compose\n"
        f"compose_files=-f {h.worktree}/docker-compose.yml -f {h.worktree}/docker-compose.e2e.yml\n",
        encoding="utf-8",
    )
    (h.state_dir / "ps_sleep").write_text("1.0")
    procs = [h.popen("up", "--no-wait") for _ in range(5)]
    results = [(p.communicate(timeout=30), p.returncode) for p in procs]

    codes = [code for _, code in results]
    assert codes.count(0) == 1, codes
    assert codes.count(75) == 4, codes
    winner_stdout = next(out for (out, _), code in results if code == 0).strip()
    winner_nonce = h.parse_env_file(Path(winner_stdout))["E2E_STACK_NONCE"]
    assert h.read_owner()["nonce"] == winner_nonce
    up_calls = [c for c in h.compose_calls() if "up" in c["argv"]]
    assert len(up_calls) == 1


def test_an_interrupted_start_is_refused_and_the_printed_command_recovers(
    h: _Harness,
) -> None:
    (h.state_dir / "curl_block").write_text("1")
    proc = h.popen("up")
    _wait_for_file(h.state_dir / "curl_entered")
    killed_proj = h.read_owner()["project"]
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=5)
    (h.state_dir / "curl_block").unlink()

    (h.state_dir / "calls.jsonl").unlink()
    contender = h.run("up", "--no-wait")
    assert contender.returncode == 76, (contender.returncode, contender.stderr)
    assert all("config" in c["argv"] for c in h.compose_calls())
    rec_lines = [
        line.strip()
        for line in contender.stderr.splitlines()
        if line.strip().startswith("scripts/e2e_stack.sh recover --nonce ")
    ]
    assert len(rec_lines) == 1

    # Run the printed line verbatim from the real repo root with E2E_WORKTREE pointing to test worktree
    (h.state_dir / "calls.jsonl").unlink()
    rec = subprocess.run(
        ["sh", "-c", rec_lines[0]],
        cwd=_REPO_ROOT,
        env=h.env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert rec.returncode == 0, rec.stderr
    downs = [
        c
        for c in h.compose_calls()
        if "down" in c["argv"] and "-v" in c["argv"] and killed_proj in c["argv"]
    ]
    assert len(downs) == 1
    assert not h.lock_dir.exists()

    ok = h.run("up")
    assert ok.returncode == 0, ok.stderr
    assert "stale lock" not in ok.stderr.lower()


def test_recover_with_a_stale_nonce_does_nothing(h: _Harness) -> None:
    (h.state_dir / "curl_block").write_text("1")
    proc = h.popen("up")
    _wait_for_file(h.state_dir / "curl_entered")
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=5)
    (h.state_dir / "curl_block").unlink()

    contender = h.run("up", "--no-wait")
    assert contender.returncode == 76
    rec_line = next(
        line.strip()
        for line in contender.stderr.splitlines()
        if line.strip().startswith("scripts/e2e_stack.sh recover --nonce ")
    )
    assert (
        subprocess.run(
            ["sh", "-c", rec_line], cwd=_REPO_ROOT, env=h.env(), check=False
        ).returncode
        == 0
    )

    new_up = h.run("up")
    assert new_up.returncode == 0, new_up.stderr
    owner_before = (h.lock_dir / "owner").read_bytes()
    containers_before = h.containers()
    (h.state_dir / "calls.jsonl").unlink()

    replay = subprocess.run(
        ["sh", "-c", rec_line],
        cwd=_REPO_ROOT,
        env=h.env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert replay.returncode == 0
    assert h.compose_calls() == []
    assert (h.lock_dir / "owner").read_bytes() == owner_before
    assert h.containers() == containers_before


def test_recover_refuses_a_ready_lock(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    nonce_a = h.read_owner()["nonce"]
    owner_before = (h.lock_dir / "owner").read_bytes()
    (h.state_dir / "calls.jsonl").unlink()

    rec = h.run("recover", "--nonce", nonce_a)
    assert rec.returncode == 0
    assert h.compose_calls() == []
    assert (h.lock_dir / "owner").read_bytes() == owner_before


def test_the_mutex_is_never_held_across_compose_or_a_wait(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    assert h.run("down", "--owner-file", up_a.stdout.strip()).returncode == 0

    checked = [c for c in h.calls() if c.get("mutex_free") is not None]
    assert checked, "expected compose up/down and curl calls to probe the mutex"
    assert all(c["mutex_free"] is True for c in checked), checked


def test_ports_differ_from_the_compose_defaults(h: _Harness) -> None:
    up = h.run("up")
    assert up.returncode == 0, up.stderr
    content = Path(up.stdout.strip()).read_text(encoding="utf-8")
    for default_port in (
        ":8000",
        ":5432",
        ":6379",
        ":6333",
        "PLAYWRIGHT_PORT=5173",
        "PLAYWRIGHT_PORT='5173'",
    ):
        assert default_port not in content, (default_port, content)
    assert h.run("down", "--owner-file", up.stdout.strip()).returncode == 0


def test_the_script_never_kills_or_prunes() -> None:
    text = _SCRIPT.read_text(encoding="utf-8")
    for forbidden in (
        "docker kill",
        "docker rm",
        "docker system",
        "docker volume prune",
    ):
        assert forbidden not in text, f"forbidden command {forbidden!r} in {_SCRIPT}"


def test_gate_subcommand_checks_isolation_without_touching_state(h: _Harness) -> None:
    marker = "SECRET-GATE-MARKER-7744"
    bad_cfg = {
        "services": {
            "api": {
                "networks": {"e2e-internal": {}, "research-network": {}},
                "ports": [{"published": "8000", "target": 8000}],
                "environment": {"E2E_CONTROL_TOKEN": marker},
            }
        }
    }
    (h.state_dir / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
    bad = h.run("gate")
    assert bad.returncode == 78, (bad.returncode, bad.stdout, bad.stderr)
    assert not h.lock_dir.exists()
    assert not h.mutex.exists()
    assert not (h.worktree / "test-results").exists()
    assert marker not in bad.stdout
    assert marker not in bad.stderr
    assert all("config" in c["argv"] for c in h.compose_calls())

    (h.state_dir / "config.json").write_text(json.dumps(_GOOD_CONFIG), encoding="utf-8")
    (h.state_dir / "calls.jsonl").unlink()
    good = h.run("gate")
    assert good.returncode == 0, (good.returncode, good.stdout, good.stderr)
    assert good.stdout == ""
    assert not h.lock_dir.exists()
    assert not h.mutex.exists()
    assert not (h.worktree / "test-results").exists()
    assert len(h.compose_calls()) == 1
    assert "config" in h.compose_calls()[0]["argv"]


def test_the_behaviour_gate_refuses_non_internal_e2e_network(h: _Harness) -> None:
    bad_configs = [
        {
            "services": {
                "api": {
                    "networks": {"e2e-internal": {"aliases": ["api-internal"]}},
                    "ports": [],
                }
            },
            "networks": {"e2e-internal": {"internal": False}},
        },
        {
            "services": {
                "api": {
                    "networks": {"e2e-internal": {"aliases": ["api-internal"]}},
                    "ports": [],
                }
            },
            "networks": {"e2e-internal": {}},
        },
        {
            "services": {
                "api": {
                    "networks": {"e2e-internal": {"aliases": ["api-internal"]}},
                    "ports": [],
                }
            },
        },
    ]
    for cfg in bad_configs:
        (h.state_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        if (h.state_dir / "calls.jsonl").exists():
            (h.state_dir / "calls.jsonl").unlink()
        gate = h.run("gate")
        assert gate.returncode == 78, (cfg, gate.returncode, gate.stderr)
        up = h.run("up")
        assert up.returncode == 78, (cfg, up.returncode, up.stderr)
        assert not h.lock_dir.exists()
        assert not any("up" in c["argv"] for c in h.compose_calls())


def test_concurrent_down_calls_run_teardown_once(h: _Harness) -> None:
    up_a = h.run("up")
    assert up_a.returncode == 0, up_a.stderr
    owner_a = Path(up_a.stdout.strip())
    (h.state_dir / "calls.jsonl").unlink()
    (h.state_dir / "down_block").write_text("1", encoding="utf-8")

    down_1 = h.popen("down", "--owner-file", str(owner_a))
    _wait_for_file(h.state_dir / "down_entered")

    down_2 = h.run("down", "--owner-file", str(owner_a))
    assert down_2.returncode == 0, down_2.stderr
    assert h.lock_dir.exists(), (
        "second down removed the lock while first down was running"
    )
    assert len([c for c in h.compose_calls() if "down" in c["argv"]]) == 1, (
        f"expected only first down to invoke compose down: {h.compose_calls()}"
    )

    (h.state_dir / "down_release").write_text("1", encoding="utf-8")
    _, stderr_1 = down_1.communicate(timeout=10)
    assert down_1.returncode == 0, stderr_1
    assert not h.lock_dir.exists()
    assert len([c for c in h.compose_calls() if "down" in c["argv"]]) == 1


class _StallServer:
    def __init__(self, *, respond_to_ready: bool) -> None:
        self._respond_to_ready = respond_to_ready
        self.accepted: list[socket.socket] = []
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(5)
        self._srv.settimeout(0.2)
        self.port = self._srv.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            self.accepted.append(conn)
            if self._respond_to_ready:
                self._maybe_reply_ready(conn)

    def _maybe_reply_ready(self, conn: socket.socket) -> None:
        conn.settimeout(1.0)
        try:
            req = conn.recv(4096)
        except OSError:
            return
        if b"GET /ready " in req:
            body = b'{"status":"ready"}'
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            conn.close()

    def __enter__(self) -> _StallServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        for conn in self.accepted:
            conn.close()
        self._srv.close()


def _install_curl_port_forward(bin_dir: Path, real_curl: str, port: int) -> None:
    wrapper = bin_dir / "curl"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        f"import os, sys\n"
        f"args = [a.replace('127.0.0.1:18000', '127.0.0.1:{port}') for a in sys.argv[1:]]\n"
        f"os.execv({real_curl!r}, [{real_curl!r}, *args])\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)


def test_stalled_http_response_times_out_and_rolls_back(h: _Harness) -> None:
    real_curl = shutil.which("curl")
    assert real_curl is not None

    cases = [
        (False, {"E2E_READY_TIMEOUT_SECONDS": "2"}, "stalled /ready"),
        (True, {"E2E_GATE_TIMEOUT_SECONDS": "2"}, "stalled gate request"),
    ]
    for respond_to_ready, extra, label in cases:
        with _StallServer(respond_to_ready=respond_to_ready) as srv:
            _install_curl_port_forward(h.bin_dir, real_curl, srv.port)
            proc = h.popen("up", extra=extra)
            try:
                stdout, stderr = proc.communicate(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                pytest.fail(f"up hung indefinitely on {label}")
            assert proc.returncode != 0, (label, stdout, stderr)
            assert stdout.strip() == ""
            assert srv.accepted, f"expected real curl to connect for {label}"
            assert not h.lock_dir.exists()
            assert h.containers() == {}


def test_incomplete_egress_probe_is_refused_and_rolls_back(h: _Harness) -> None:
    (h.state_dir / "partial_egress").write_text("1", encoding="utf-8")
    res = h.run("up")
    assert res.returncode != 0, (res.stdout, res.stderr)
    assert res.stdout.strip() == ""
    assert not h.lock_dir.exists()
    assert h.containers() == {}


def test_down_and_recover_preserve_spaces_in_worktree_path(h: _Harness) -> None:
    wt_spaces = h.make_worktree("wt with spaces")
    other_dir = h.root / "other-dir"
    other_dir.mkdir()
    base_path = str(wt_spaces / "docker-compose.yml")
    e2e_path = str(wt_spaces / "docker-compose.e2e.yml")

    up = h.run("up", worktree=wt_spaces)
    assert up.returncode == 0, up.stderr
    owner_file = up.stdout.strip()
    (h.state_dir / "calls.jsonl").unlink()

    down = subprocess.run(
        ["bash", str(_SCRIPT), "down", "--owner-file", owner_file],
        cwd=other_dir,
        env=h.env(worktree=other_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, down.stderr
    down_calls = [c["argv"] for c in h.compose_calls() if "down" in c["argv"]]
    assert len(down_calls) == 1
    assert base_path in down_calls[0], down_calls[0]
    assert e2e_path in down_calls[0], down_calls[0]
    assert not h.lock_dir.exists()

    # Interrupted start in worktree with spaces, recovered from other_dir
    (h.state_dir / "curl_block").write_text("1", encoding="utf-8")
    proc = h.popen("up", worktree=wt_spaces)
    _wait_for_file(h.state_dir / "curl_entered")
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=5)
    (h.state_dir / "curl_block").unlink()
    nonce = h.read_owner()["nonce"]
    (h.state_dir / "calls.jsonl").unlink()

    rec = subprocess.run(
        ["bash", str(_SCRIPT), "recover", "--nonce", nonce],
        cwd=other_dir,
        env=h.env(worktree=other_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert rec.returncode == 0, rec.stderr
    rec_calls = [c["argv"] for c in h.compose_calls() if "down" in c["argv"]]
    assert len(rec_calls) == 1
    assert base_path in rec_calls[0], rec_calls[0]
    assert e2e_path in rec_calls[0], rec_calls[0]
    assert not h.lock_dir.exists()
