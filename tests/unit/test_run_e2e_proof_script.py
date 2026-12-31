"""Unit tests for scripts/run_e2e_proof.sh using stubbed commands on PATH."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from scripts import proof_bundle as pb

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_SCRIPT = REPO_ROOT / "scripts" / "run_e2e_proof.sh"
STUB_CONTROL_TOKEN = "e" * 48


def _make_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _path_without_timeout(stub_dir: Path) -> str:
    """Build a PATH containing stub_dir and standard binaries, with no timeout/gtimeout."""
    safe_bin = stub_dir.parent / "safe_bin"
    safe_bin.mkdir(parents=True, exist_ok=True)
    for tool in (
        "bash",
        "sh",
        "env",
        "mkdir",
        "rm",
        "cp",
        "mv",
        "cat",
        "date",
        "dirname",
        "basename",
        "git",
        "chmod",
        "sleep",
        "python3",
        "tee",
        "tr",
        "head",
        "tail",
    ):
        found = shutil.which(tool)
        if found:
            link = safe_bin / tool
            if not link.exists():
                link.symlink_to(found)
    return f"{stub_dir}:{safe_bin}"


def _setup_stubs(
    tmp_path: Path,
    *,
    up_exit: int = 0,
    hang_pytest: bool = False,
    write_traces_for_opener: bool = False,
) -> tuple[Path, Path, Path, dict[str, str]]:
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir(parents=True, exist_ok=True)
    log_file = tmp_path / "calls.jsonl"
    proof_root = tmp_path / "proof-artifacts"

    # Stub compose command referenced in owner file
    stub_compose = _make_executable(
        stub_dir / "stub-compose",
        f"""#!/usr/bin/env bash
echo '{{"tool": "compose", "args": "'"$*"'"}}' >> "{log_file}"
echo "compose log line"
""",
    )

    # Stub e2e_stack.sh
    _make_executable(
        stub_dir / "e2e_stack.sh",
        f"""#!/usr/bin/env python3
import json, os, shlex, sys
from pathlib import Path

log_path = Path({str(log_file)!r})
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "e2e_stack", "args": args}}) + "\\n")

sub = args[0] if args else ""
if sub == "up":
    if {up_exit} != 0:
        sys.exit({up_exit})
    owner_file = None
    for i, a in enumerate(args):
        if a == "--owner-file" and i + 1 < len(args):
            owner_file = Path(args[i + 1])
    assert owner_file is not None
    owner_file.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        ("COMPOSE_PROJECT_NAME", "cerebro-e2e-stub"),
        ("E2E_COMPOSE", {str(stub_compose)!r}),
        ("E2E_COMPOSE_FILES", "-f /tmp/a.yml -f /tmp/b.yml"),
        ("E2E_COMPOSE_FILE_BASE", "/tmp/a.yml"),
        ("E2E_COMPOSE_FILE_E2E", "/tmp/b.yml"),
        ("E2E_STACK_NONCE", "stubnonce123"),
        ("BASE_URL", "http://127.0.0.1:18000"),
        ("E2E_DATABASE_URL", "postgresql://research:research123@127.0.0.1:15432/research_db"),
        ("E2E_APP_DATABASE_URL", "postgresql://cerebro_app:app-dev-only@127.0.0.1:15432/research_db"),
        ("E2E_REDIS_URL", "redis://127.0.0.1:16379/0"),
        ("E2E_QDRANT_URL", "http://127.0.0.1:16333"),
        ("E2E_OTLP_SINK_URL", "http://127.0.0.1:14319"),
        ("E2E_CONTROL_TOKEN", {STUB_CONTROL_TOKEN!r}),
        ("E2E_STACK_ID", "cerebro-e2e-stub"),
        ("PLAYWRIGHT_BACKEND_URL", "http://127.0.0.1:18000"),
        ("VITE_API_URL", "http://127.0.0.1:18000"),
        ("PLAYWRIGHT_PORT", "15173"),
        ("PLAYWRIGHT_ISOLATED", "1"),
    ]
    owner_file.write_text("".join(f"{{k}}={{shlex.quote(v)}}\\n" for k, v in entries), encoding="utf-8")
    print(str(owner_file))
    sys.exit(0)
elif sub == "down":
    sys.exit(0)
sys.exit(0)
""",
    )

    # Stub pytest
    _make_executable(
        stub_dir / "pytest",
        f"""#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path

log_path = Path({str(log_file)!r})
needles_dir = os.environ.get("E2E_NEEDLES_DIR", "")
control_file = Path(needles_dir) / "control.txt" if needles_dir else None
control_ready = bool(control_file and control_file.is_file() and control_file.read_text(encoding="utf-8").strip())
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{
        "tool": "pytest",
        "args": sys.argv[1:],
        "control_needle_ready": control_ready,
    }}) + "\\n")

if {hang_pytest}:
    time.sleep(30)
sys.exit(0)
""",
    )

    # Stub npx
    _make_executable(
        stub_dir / "npx",
        f"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

log_path = Path({str(log_file)!r})
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "npx", "cwd": os.getcwd(), "args": sys.argv[1:]}}) + "\\n")
sys.exit(0)
""",
    )

    # Stub node (records cwd + args for trace_opens.mjs)
    _make_executable(
        stub_dir / "node",
        f"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

log_path = Path({str(log_file)!r})
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "node", "cwd": os.getcwd(), "args": sys.argv[1:]}}) + "\\n")
sys.exit(0)
""",
    )

    # Stub docker-gate (passes through to verify_restore.sh stub or skips)
    _make_executable(
        stub_dir / "docker-gate",
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path

log_path = Path({str(log_file)!r})
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "docker-gate", "args": sys.argv[1:]}}) + "\\n")
print("Disposable restore verification PASSED (stub).")
sys.exit(0)
""",
    )

    # Stub python (either delegates to real proof_bundle.py or records & runs real proof_bundle for prepare/select/finalize)
    real_py = sys.executable
    _make_executable(
        stub_dir / "python",
        f"""#!/usr/bin/env python3
import json, os, subprocess, sys, zipfile
from pathlib import Path

log_path = Path({str(log_file)!r})
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "python", "args": args}}) + "\\n")

# Delegate proof_bundle.py calls except 'collect' (which needs a live DB/API)
if args and args[0].endswith("proof_bundle.py"):
    sub = args[1] if len(args) > 1 else ""
    if sub == "collect":
        if {write_traces_for_opener}:
            staging = Path(args[args.index("--staging") + 1])
            traces = staging / "playwright" / "traces"
            traces.mkdir(parents=True, exist_ok=True)
            for slug in (
                "workflows-runs-launched.zip",
                "workflows-runs-other-tenant.zip",
                "costs-seeded-row.zip",
                "memory-listed-filtered.zip",
                "memory-other-tenant.zip",
            ):
                with zipfile.ZipFile(traces / slug, "w") as zf:
                    zf.writestr("trace.trace", '{{"type":"before"}}\\n')
                    zf.writestr("trace.network", '{{"type":"resource-snapshot"}}\\n')
            shots = staging / "playwright" / "screenshots"
            shots.mkdir(parents=True, exist_ok=True)
            valid_png = (
                b"\\x89PNG\\r\\n\\x1a\\n\\x00\\x00\\x00\\rIHDR\\x00\\x00\\x00\\x01"
                b"\\x00\\x00\\x00\\x01\\x08\\x02\\x00\\x00\\x00\\x90wS\\xde\\x00"
                b"\\x00\\x00\\x0cIDATx\\x9cc``\\x00\\x00\\x00\\x04\\x00\\x01\\xf6"
                b"\\x178U\\x00\\x00\\x00\\x00IEND\\xaeB`\\x82"
            )
            for name in {list(pb.EXPECTED_SCREENSHOTS)!r}:
                (shots / name).write_bytes(valid_png)
        sys.exit(0)
    proc = subprocess.run([{real_py!r}, *args], check=False)
    sys.exit(proc.returncode)

proc = subprocess.run([{real_py!r}, *args], check=False)
sys.exit(proc.returncode)
""",
    )

    env = {
        "PATH": _path_without_timeout(stub_dir),
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "TMPDIR": str(tmp_path),
        "E2E_PYTHON_CMD": str(stub_dir / "python"),
        "E2E_PYTEST_CMD": str(stub_dir / "pytest"),
        "E2E_PROOF_ROOT": str(proof_root),
        "E2E_PHASE_TIMEOUT_PYTHON": "2" if hang_pytest else "30",
        "E2E_PHASE_TIMEOUT_PLAYWRIGHT": "30",
        "E2E_PHASE_TIMEOUT_COLLECT": "30",
        "E2E_PHASE_TIMEOUT_RESTORE": "30",
        "E2E_PHASE_TIMEOUT_LOGS": "30",
    }
    return stub_dir, log_file, proof_root, env


def _read_calls(log_file: Path) -> list[dict[str, Any]]:
    if not log_file.is_file():
        return []
    return [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_a_runner_that_fails_to_get_the_stack_never_calls_down(tmp_path: Path) -> None:
    _, log_file, _proof_root, env = _setup_stubs(tmp_path, up_exit=75)
    proc = subprocess.run(
        ["bash", str(RUNNER_SCRIPT)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 75, proc.stderr
    calls = _read_calls(log_file)
    stack_calls = [c["args"] for c in calls if c["tool"] == "e2e_stack"]
    assert any(a and a[0] == "up" for a in stack_calls)
    assert not any(a and a[0] == "down" for a in stack_calls)

    last_line = proc.stdout.strip().splitlines()[-1]
    diag_dir = Path(last_line)
    assert diag_dir.name == "diagnostic"
    assert (diag_dir / "diagnostic-manifest.json").is_file()
    assert not (diag_dir.parent / "bundle").exists()


def test_up_and_down_use_the_same_per_run_owner_file(tmp_path: Path) -> None:
    _, log_file, _, env = _setup_stubs(tmp_path)
    subprocess.run(
        ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = _read_calls(log_file)
    stack_calls = [c["args"] for c in calls if c["tool"] == "e2e_stack"]
    up_args = next(a for a in stack_calls if a[0] == "up")
    down_args = next(a for a in stack_calls if a[0] == "down")

    up_owner = up_args[up_args.index("--owner-file") + 1]
    down_owner = down_args[down_args.index("--owner-file") + 1]
    assert up_owner == down_owner
    assert up_owner.endswith("/staging/stack-owner.env")


def test_the_opener_runs_in_the_web_package(tmp_path: Path) -> None:
    _, log_file, _, env = _setup_stubs(tmp_path, write_traces_for_opener=True)
    subprocess.run(
        ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = _read_calls(log_file)
    node_calls = [c for c in calls if c["tool"] == "node"]
    assert node_calls, f"expected node trace opener call, saw calls={calls}"
    assert (
        Path(node_calls[0]["cwd"]).resolve()
        == (REPO_ROOT / "cerebro" / "web").resolve()
    )
    assert node_calls[0]["args"][0] == "scripts/trace_opens.mjs"


def test_the_control_token_is_registered_before_the_first_producer(
    tmp_path: Path,
) -> None:
    _, log_file, _, env = _setup_stubs(tmp_path)
    subprocess.run(
        ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = _read_calls(log_file)
    pytest_calls = [c for c in calls if c["tool"] == "pytest"]
    assert pytest_calls
    assert pytest_calls[0]["control_needle_ready"] is True


def test_a_hung_producer_records_124_and_finalization_still_runs(
    tmp_path: Path,
) -> None:
    _, _log_file, proof_root, env = _setup_stubs(tmp_path, hang_pytest=True)
    # Confirm timeout/gtimeout are absent from PATH
    assert shutil.which("timeout", path=env["PATH"]) is None
    assert shutil.which("gtimeout", path=env["PATH"]) is None

    proc = subprocess.run(
        ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    run_dirs = sorted(proof_root.iterdir())
    assert len(run_dirs) == 1
    exit_code_file = run_dirs[0] / "staging" / "exit" / "python_e2e.code"
    assert exit_code_file.read_text(encoding="utf-8").strip() == "124"

    bundle_manifest = run_dirs[0] / "publish" / "bundle" / "verification-manifest.json"
    assert bundle_manifest.is_file()
    data = json.loads(bundle_manifest.read_text(encoding="utf-8"))
    assert data["phases"]["python_e2e"]["exit_code"] == 124
    assert data["phases"]["python_e2e"]["timed_out"] is True
    assert data["verdict"] == "fail"


def test_down_runs_exactly_once_after_a_successful_up(tmp_path: Path) -> None:
    _, log_file, _, env = _setup_stubs(tmp_path)
    subprocess.run(
        ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = _read_calls(log_file)
    down_calls = [
        c
        for c in calls
        if c["tool"] == "e2e_stack" and c["args"] and c["args"][0] == "down"
    ]
    assert len(down_calls) == 1


def test_prepare_failure_prevents_stack_up(tmp_path: Path) -> None:
    stub_dir, log_file, _, env = _setup_stubs(tmp_path)
    real_py = sys.executable
    _make_executable(
        stub_dir / "python",
        f"""#!/usr/bin/env python3
import json, subprocess, sys
from pathlib import Path

log_path = Path({str(log_file)!r})
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "python", "args": args}}) + "\\n")

if len(args) >= 2 and args[0].endswith("proof_bundle.py") and args[1] == "prepare":
    sys.exit(17)

proc = subprocess.run([{real_py!r}, *args], check=False)
sys.exit(proc.returncode)
""",
    )

    proc = subprocess.run(
        ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 17
    calls = _read_calls(log_file)
    assert not any(c["tool"] == "e2e_stack" for c in calls)


def test_termination_between_up_and_token_registration_still_calls_down(
    tmp_path: Path,
) -> None:
    stub_dir, log_file, _, env = _setup_stubs(tmp_path)
    _make_executable(
        stub_dir / "e2e_stack.sh",
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path

log_path = Path({str(log_file)!r})
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "e2e_stack", "args": args}}) + "\\n")

if args and args[0] == "up":
    owner_file = Path(args[args.index("--owner-file") + 1])
    owner_file.parent.mkdir(parents=True, exist_ok=True)
    # Trigger termination during the interval while sourcing OWNER_FILE
    owner_file.write_text("exit 99\\n", encoding="utf-8")
    sys.exit(0)
sys.exit(0)
""",
    )

    subprocess.run(
        ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = _read_calls(log_file)
    stack_calls = [c["args"] for c in calls if c["tool"] == "e2e_stack"]
    assert any(a and a[0] == "up" for a in stack_calls)
    assert any(a and a[0] == "down" for a in stack_calls)


def test_trace_opens_stops_child_when_context_page_or_close_throws(
    tmp_path: Path,
) -> None:
    dummy_trace = tmp_path / "dummy.zip"
    dummy_trace.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    opener_path = REPO_ROOT / "cerebro" / "web" / "scripts" / "trace_opens.mjs"

    node_script = f"""
import {{ spawn }} from 'node:child_process';
import {{ pathToFileURL }} from 'node:url';

const mod = await import(pathToFileURL({str(opener_path)!r}).href);
if (typeof mod.verifyTrace !== 'function') {{
  console.error('verifyTrace is not exported');
  process.exit(2);
}}

const cases = ['newContext', 'newPage', 'close'];
for (const mode of cases) {{
  const child = spawn(process.execPath, ['-e', 'setTimeout(() => {{}}, 30000)'], {{
    stdio: 'ignore',
  }});
  const fakeStart = async () => ({{ child, url: 'http://127.0.0.1:1/' }});
  const fakeBrowser = {{
    async newContext() {{
      if (mode === 'newContext') throw new Error('newContext boom');
      return {{
        async newPage() {{
          if (mode === 'newPage') throw new Error('newPage boom');
          return {{
            on() {{}},
            async goto() {{ throw new Error('goto boom'); }},
          }};
        }},
        async close() {{
          if (mode === 'close') throw new Error('close boom');
        }},
      }};
    }},
  }};

  let threw = false;
  try {{
    await mod.verifyTrace(fakeBrowser, {str(dummy_trace)!r}, fakeStart);
  }} catch {{
    threw = true;
  }}
  if (!threw) {{
    console.error(`case ${{mode}} did not throw`);
    child.kill('SIGKILL');
    process.exit(3);
  }}
  if (child.exitCode === null && child.signalCode === null) {{
    console.error(`case ${{mode}} leaked trace server child pid=${{child.pid}}`);
    child.kill('SIGKILL');
    process.exit(4);
  }}
}}
console.log('ALL_CLEANUP_CASES_PASSED');
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ALL_CLEANUP_CASES_PASSED" in proc.stdout


def test_sigterm_during_up_after_owner_file_creation_still_calls_down(
    tmp_path: Path,
) -> None:
    stub_dir, log_file, _, env = _setup_stubs(tmp_path)
    _make_executable(
        stub_dir / "e2e_stack.sh",
        f"""#!/usr/bin/env python3
import json, os, signal, sys
from pathlib import Path

log_path = Path({str(log_file)!r})
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "e2e_stack", "args": args}}) + "\\n")

if args and args[0] == "up":
    owner_file = Path(args[args.index("--owner-file") + 1])
    owner_file.parent.mkdir(parents=True, exist_ok=True)
    owner_file.write_text("E2E_CONTROL_TOKEN='{"e" * 48}'\\n", encoding="utf-8")
    # Signal the runner right as up finishes, before post-up statements run.
    os.kill(os.getppid(), signal.SIGTERM)
    sys.exit(0)
sys.exit(0)
""",
    )

    subprocess.run(
        ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = _read_calls(log_file)
    stack_calls = [c["args"] for c in calls if c["tool"] == "e2e_stack"]
    assert any(a and a[0] == "up" for a in stack_calls)
    assert any(a and a[0] == "down" for a in stack_calls), stack_calls


def test_sigterm_during_finish_finalization_does_not_strand_stack(
    tmp_path: Path,
) -> None:
    stub_dir, log_file, _, env = _setup_stubs(tmp_path)
    real_py = sys.executable

    # Trigger early exit while sourcing OWNER_FILE so finish() invokes run_finalize() then down.
    _make_executable(
        stub_dir / "e2e_stack.sh",
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path

log_path = Path({str(log_file)!r})
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "e2e_stack", "args": args}}) + "\\n")

if args and args[0] == "up":
    owner_file = Path(args[args.index("--owner-file") + 1])
    owner_file.parent.mkdir(parents=True, exist_ok=True)
    owner_file.write_text("exit 99\\n", encoding="utf-8")
    sys.exit(0)
sys.exit(0)
""",
    )

    # During finalize inside finish(), send SIGTERM directly to the runner shell (os.getppid()).
    _make_executable(
        stub_dir / "python",
        f"""#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path

log_path = Path({str(log_file)!r})
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "python", "args": args}}) + "\\n")

if len(args) >= 2 and args[0].endswith("proof_bundle.py") and args[1] == "finalize":
    os.kill(os.getppid(), signal.SIGTERM)
    time.sleep(0.2)
    sys.exit(1)

proc = subprocess.run([{real_py!r}, *args], check=False)
sys.exit(proc.returncode)
""",
    )

    subprocess.run(
        ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = _read_calls(log_file)
    stack_calls = [c["args"] for c in calls if c["tool"] == "e2e_stack"]
    assert any(a and a[0] == "up" for a in stack_calls)
    assert any(a and a[0] == "down" for a in stack_calls), stack_calls


def test_runner_selects_project_venv_or_uv_over_system_python(tmp_path: Path) -> None:
    real_py = sys.executable

    # Case 1: fake repo with .venv/bin/python and a poison 'python' on PATH
    repo1 = tmp_path / "repo_venv"
    (repo1 / "scripts").mkdir(parents=True)
    (repo1 / ".venv" / "bin").mkdir(parents=True)
    shutil.copy2(RUNNER_SCRIPT, repo1 / "scripts" / "run_e2e_proof.sh")
    shutil.copy2(
        REPO_ROOT / "scripts" / "proof_bundle.py",
        repo1 / "scripts" / "proof_bundle.py",
    )
    log1 = tmp_path / "venv_calls.jsonl"
    _make_executable(
        repo1 / ".venv" / "bin" / "python",
        f"""#!/usr/bin/env python3
import json, subprocess, sys
from pathlib import Path
with Path({str(log1)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"selected": "venv_python", "args": sys.argv[1:]}}) + "\\n")
sys.exit(subprocess.run([{real_py!r}, *sys.argv[1:]], check=False).returncode)
""",
    )
    stub1 = tmp_path / "stubs1"
    stub1.mkdir()
    _make_executable(
        stub1 / "python",
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with Path({str(log1)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"selected": "path_python", "args": sys.argv[1:]}}) + "\\n")
sys.exit(99)
""",
    )
    _make_executable(stub1 / "e2e_stack.sh", "#!/usr/bin/env bash\nexit 75\n")
    env1 = {
        "PATH": _path_without_timeout(stub1),
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "TMPDIR": str(tmp_path),
        "E2E_PROOF_ROOT": str(tmp_path / "proof1"),
    }
    proc1 = subprocess.run(
        ["bash", str(repo1 / "scripts" / "run_e2e_proof.sh")],
        cwd=str(repo1),
        env=env1,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 75, proc1.stderr
    calls1 = _read_calls(log1)
    assert calls1 and all(c["selected"] == "venv_python" for c in calls1), calls1

    # Case 2: fake repo WITHOUT .venv/bin/python, with 'uv' on PATH and poison 'python' on PATH
    repo2 = tmp_path / "repo_uv"
    (repo2 / "scripts").mkdir(parents=True)
    shutil.copy2(RUNNER_SCRIPT, repo2 / "scripts" / "run_e2e_proof.sh")
    shutil.copy2(
        REPO_ROOT / "scripts" / "proof_bundle.py",
        repo2 / "scripts" / "proof_bundle.py",
    )
    log2 = tmp_path / "uv_calls.jsonl"
    stub2 = tmp_path / "stubs2"
    stub2.mkdir()
    _make_executable(
        stub2 / "uv",
        f"""#!/usr/bin/env python3
import json, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
with Path({str(log2)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"selected": "uv", "args": args}}) + "\\n")
# Expected: uv run --project <repo2> python ...
assert args[:4] == ["run", "--project", {str(repo2.resolve())!r}, "python"], args
sys.exit(subprocess.run([{real_py!r}, *args[4:]], check=False).returncode)
""",
    )
    _make_executable(
        stub2 / "python",
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with Path({str(log2)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"selected": "path_python", "args": sys.argv[1:]}}) + "\\n")
sys.exit(99)
""",
    )
    _make_executable(stub2 / "e2e_stack.sh", "#!/usr/bin/env bash\nexit 75\n")
    env2 = {
        "PATH": _path_without_timeout(stub2),
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "TMPDIR": str(tmp_path),
        "E2E_PROOF_ROOT": str(tmp_path / "proof2"),
    }
    proc2 = subprocess.run(
        ["bash", str(repo2 / "scripts" / "run_e2e_proof.sh")],
        cwd=str(repo2),
        env=env2,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 75, proc2.stderr
    calls2 = _read_calls(log2)
    assert calls2 and all(c["selected"] == "uv" for c in calls2), calls2


def test_uv_fallback_targets_repo_project_with_dev_extra_from_another_cwd(
    tmp_path: Path,
) -> None:
    real_py = sys.executable

    repo = tmp_path / "target_repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "cerebro" / "web").mkdir(parents=True)
    (repo / "tests" / "e2e").mkdir(parents=True)
    for name in ("run_e2e_proof.sh", "proof_bundle.py", "e2e_deadline.py"):
        shutil.copy2(REPO_ROOT / "scripts" / name, repo / "scripts" / name)

    caller_dir = tmp_path / "caller_project"
    caller_dir.mkdir()
    (caller_dir / "pyproject.toml").write_text(
        '[project]\nname = "unrelated-caller"\nversion = "0.0.1"\n', encoding="utf-8"
    )

    log_file = tmp_path / "uv_phase_calls.jsonl"
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()

    stub_compose = _make_executable(
        stub_dir / "stub-compose", "#!/usr/bin/env bash\necho compose-ok\n"
    )
    _make_executable(
        stub_dir / "e2e_stack.sh",
        f"""#!/usr/bin/env python3
import shlex, sys
from pathlib import Path
args = sys.argv[1:]
if args and args[0] == "up":
    owner_file = Path(args[args.index("--owner-file") + 1])
    owner_file.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        ("COMPOSE_PROJECT_NAME", "cerebro-e2e-uv"),
        ("E2E_COMPOSE", {str(stub_compose)!r}),
        ("E2E_COMPOSE_FILE_BASE", "/tmp/a.yml"),
        ("E2E_COMPOSE_FILE_E2E", "/tmp/b.yml"),
        ("BASE_URL", "http://127.0.0.1:18000"),
        ("E2E_DATABASE_URL", "postgresql://u:p@127.0.0.1:15432/db"),
        ("E2E_APP_DATABASE_URL", "postgresql://a:p@127.0.0.1:15432/db"),
        ("E2E_OTLP_SINK_URL", "http://127.0.0.1:14319"),
        ("E2E_CONTROL_TOKEN", {STUB_CONTROL_TOKEN!r}),
    ]
    owner_file.write_text("".join(f"{{k}}={{shlex.quote(v)}}\\n" for k, v in entries), encoding="utf-8")
sys.exit(0)
""",
    )
    _make_executable(
        stub_dir / "uv",
        f"""#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
with Path({str(log_file)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "uv", "cwd": os.getcwd(), "args": args}}) + "\\n")
if "pytest" in args:
    sys.exit(0)
if "python" in args:
    py_idx = args.index("python")
    py_args = args[py_idx + 1:]
    if len(py_args) >= 2 and py_args[0].endswith("proof_bundle.py") and py_args[1] == "collect":
        sys.exit(0)
    sys.exit(subprocess.run([{real_py!r}, *py_args], check=False).returncode)
sys.exit(98)
""",
    )
    _make_executable(stub_dir / "npx", "#!/usr/bin/env bash\nexit 0\n")
    _make_executable(
        stub_dir / "python",
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with Path({str(log_file)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "poison_python", "args": sys.argv[1:]}}) + "\\n")
sys.exit(99)
""",
    )
    _make_executable(
        stub_dir / "pytest",
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with Path({str(log_file)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "poison_pytest", "args": sys.argv[1:]}}) + "\\n")
sys.exit(99)
""",
    )

    env = {
        "PATH": _path_without_timeout(stub_dir),
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "TMPDIR": str(tmp_path),
        "E2E_PROOF_ROOT": str(tmp_path / "proof"),
    }
    subprocess.run(
        ["bash", str(repo / "scripts" / "run_e2e_proof.sh"), "--skip-restore-drill"],
        cwd=str(caller_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    calls = _read_calls(log_file)
    assert not any(c["tool"].startswith("poison_") for c in calls), calls
    uv_calls = [c for c in calls if c["tool"] == "uv"]
    assert uv_calls, "expected uv invocations"

    expected_repo = str(repo.resolve())
    python_uv_calls = [c for c in uv_calls if "python" in c["args"]]
    pytest_uv_calls = [c for c in uv_calls if "pytest" in c["args"]]
    assert python_uv_calls, uv_calls
    assert pytest_uv_calls, uv_calls

    for call in python_uv_calls:
        assert call["args"][:4] == ["run", "--project", expected_repo, "python"], call
    for call in pytest_uv_calls:
        assert call["args"][:6] == [
            "run",
            "--project",
            expected_repo,
            "--extra",
            "dev",
            "pytest",
        ], call


def test_signal_at_finish_entry_before_trap_clear_still_calls_down(
    tmp_path: Path,
) -> None:
    for sig_name in ("TERM", "INT"):
        case_dir = tmp_path / f"sig_{sig_name.lower()}"
        case_dir.mkdir()
        _stub_dir, log_file, _, env = _setup_stubs(case_dir)

        # Deliver the signal via DEBUG trap right before `trap - EXIT` inside finish().
        # Before the fix, FINISH_RAN is already 1 and INT/TERM are not ignored yet,
        # so the signal handler exits before down runs.
        hook = case_dir / "bash_env.sh"
        hook.write_text(
            f"""set -o functrace
__inject_finish_entry_signal() {{
    if [[ "${{FUNCNAME[1]:-}}" == "finish" && "${{BASH_COMMAND}}" == "trap - EXIT" && "${{__SIGNAL_SENT:-0}}" -eq 0 ]]; then
        __SIGNAL_SENT=1
        kill -{sig_name} "$$"
    fi
}}
trap '__inject_finish_entry_signal' DEBUG
""",
            encoding="utf-8",
        )
        env["BASH_ENV"] = str(hook)

        subprocess.run(
            ["bash", str(RUNNER_SCRIPT), "--skip-restore-drill"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        calls = _read_calls(log_file)
        stack_calls = [c["args"] for c in calls if c["tool"] == "e2e_stack"]
        assert any(a and a[0] == "up" for a in stack_calls), (sig_name, stack_calls)
        assert any(a and a[0] == "down" for a in stack_calls), (
            f"SIG{sig_name} at finish entry skipped down: {stack_calls}"
        )


def test_deadline_kills_descendants_that_outlive_the_command(tmp_path: Path) -> None:
    # The command exits on SIGTERM; a child that ignores it must still be
    # stopped before the deadline helper reports 124.
    late = tmp_path / "late"
    script = f'(trap "" TERM; sleep 2; echo late > "{late}") & wait'
    deadline = Path(__file__).resolve().parents[2] / "scripts" / "e2e_deadline.py"

    result = subprocess.run(
        [sys.executable, str(deadline), "-k", "0.5", "0.3", "sh", "-c", script],
        capture_output=True,
        timeout=30,
        check=False,
    )
    __import__("time").sleep(2.5)

    assert result.returncode == 124
    assert not late.exists()


def test_playwright_phase_excludes_only_n6_reopen_and_propagates_failure(
    tmp_path: Path,
) -> None:
    stub_dir, log_file, _, env = _setup_stubs(tmp_path)
    staging = tmp_path / "staging"
    (staging / "playwright" / "screenshots").mkdir(parents=True)
    (staging / "junit").mkdir(parents=True)
    cmd = [
        "bash",
        str(RUNNER_SCRIPT),
        "--internal-phase",
        "playwright",
        str(REPO_ROOT / "cerebro" / "web"),
        str(staging),
    ]

    ok = subprocess.run(
        cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert ok.returncode == 0, ok.stderr
    npx_calls = [c for c in _read_calls(log_file) if c["tool"] == "npx"]
    assert len(npx_calls) == 1
    args = npx_calls[0]["args"]
    assert "golden-run.spec.ts" in args
    assert "tests/e2e/real" in args
    assert "--retries=0" in args
    assert "--grep-invert" in args, args
    assert args[args.index("--grep-invert") + 1] == "@n6-reopen", args
    assert "@n6-legacy-late" not in args

    _make_executable(stub_dir / "npx", "#!/usr/bin/env bash\nexit 3\n")
    failed = subprocess.run(
        cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert failed.returncode == 3


def test_e2e_workflow_routes_n6_reopen_to_mandatory_step_after_compose_teardown() -> (
    None
):
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "e2e-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = workflow["jobs"]["e2e-python"]["steps"]

    stop_idx = next(
        i
        for i, step in enumerate(steps)
        if "docker compose" in (step.get("run") or "")
        and "down -v" in (step.get("run") or "")
    )
    reopen_matches = [
        (i, step)
        for i, step in enumerate(steps)
        if "FIXTURE_PROFILE=no-manifest bash scripts/run_fixture_workbench.sh"
        in (step.get("run") or "")
    ]
    assert len(reopen_matches) == 1, reopen_matches
    reopen_idx, reopen_step = reopen_matches[0]
    assert reopen_idx > stop_idx
    assert not reopen_step.get("continue-on-error", False)
    assert "if" not in reopen_step
    reopen_env = reopen_step.get("env") or {}
    artifact_dir = reopen_env.get("FIXTURE_ARTIFACT_DIR", "")
    assert artifact_dir.startswith("${{ runner.temp }}/"), reopen_env
    run_cmd = reopen_step["run"]
    assert "set +e" not in run_cmd
    assert "|| true" not in run_cmd
    assert "exit 0" not in run_cmd
    for leaked_var in (
        "BASE_URL",
        "PROOF_STAGING",
        "PROOF_PUBLISH",
        "PROOF_UPLOAD",
        "E2E_DATABASE_URL",
        "E2E_APP_DATABASE_URL",
        "E2E_REDIS_URL",
        "E2E_QDRANT_URL",
        "E2E_OTLP_SINK_URL",
        "E2E_STACK_ID",
        "E2E_NEEDLES_DIR",
        "E2E_CONTROL_TOKEN",
    ):
        assert leaked_var in run_cmd, f"expected step to unset inherited {leaked_var}"
    assert "unset " in run_cmd


FIXTURE_WORKBENCH_SCRIPT = REPO_ROOT / "scripts" / "run_fixture_workbench.sh"

GOLDEN_TITLES = [
    "backend is reachable",
    "starts and inspects the fixture-backed Golden Run without intercepted workbench APIs",
    "submits the browser form default fractional-cent ceiling to a positive-priced recording provider",
]
LEGACY_LATE_TITLES = [
    "@n6-legacy-late manifest-backed late assessment updates after deferred evaluation",
]
NO_MANIFEST_TITLES = [
    "@n6-reopen cold browser reopen, keyboard walkthrough, multi-passage and unresolved citations",
    "@n6-reopen open source purge, expiry, and delayed response after invalidation",
    "@n6-reopen contradictory, insufficient evidence, and provider failure cases",
]


def _playwright_report_payload(
    titles: list[str],
    *,
    expected: int | None = None,
    unexpected: int = 0,
    flaky: int = 0,
    skipped: int = 0,
    spec_status: str = "expected",
) -> dict[str, Any]:
    return {
        "suites": [
            {
                "title": "stub.spec.ts",
                "specs": [
                    {
                        "title": title,
                        "tests": [{"status": spec_status}],
                    }
                    for title in titles
                ],
            }
        ],
        "stats": {
            "expected": len(titles) if expected is None else expected,
            "unexpected": unexpected,
            "flaky": flaky,
            "skipped": skipped,
        },
    }


def _setup_fixture_workbench_stubs(
    tmp_path: Path,
    *,
    reports_by_call: list[dict[str, Any]],
    kill_restarted_api_after_first_npx: bool = False,
) -> tuple[Path, Path, dict[str, str]]:
    stub_dir = tmp_path / "fw_stubs"
    stub_dir.mkdir(parents=True, exist_ok=True)
    log_file = tmp_path / "fw_events.jsonl"
    state_dir = tmp_path / "fw_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_file = tmp_path / "reports.json"
    reports_file.write_text(json.dumps(reports_by_call), encoding="utf-8")
    real_py = sys.executable

    _make_executable(
        stub_dir / "docker",
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with Path({str(log_file)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "docker", "args": sys.argv[1:]}}) + "\\n")
sys.exit(0)
""",
    )

    _make_executable(
        stub_dir / "npm",
        "#!/usr/bin/env bash\nexit 0\n",
    )

    _make_executable(
        stub_dir / "curl",
        f"""#!/usr/bin/env python3
import json, os, re, sys
from pathlib import Path

args = sys.argv[1:]
url = next((a for a in args if a.startswith("http")), "")
m = re.search(r":(\\d+)/ready$", url)
alive = False
pid = None
if m:
    pid_file = Path({str(state_dir)!r}) / f"api_{{m.group(1)}}.pid"
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
            alive = True
        except (ValueError, ProcessLookupError, PermissionError):
            alive = False
with Path({str(log_file)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "curl", "url": url, "alive": alive, "pid": pid}}) + "\\n")
sys.exit(0 if alive else 7)
""",
    )

    _make_executable(
        stub_dir / "python_stub",
        f"""#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
log_path = Path({str(log_file)!r})
state_dir = Path({str(state_dir)!r})

if len(args) >= 2 and args[0] == "-m" and args[1] == "uvicorn":
    port = args[args.index("--port") + 1]
    pid = os.getpid()
    (state_dir / f"api_{{port}}.pid").write_text(str(pid), encoding="utf-8")
    env_snapshot = {{
        "port": port,
        "pid": pid,
        "SOURCE_SNAPSHOT_DIR": os.environ.get("SOURCE_SNAPSHOT_DIR"),
        "DATABASE_URL": os.environ.get("DATABASE_URL"),
        "REDIS_URL": os.environ.get("REDIS_URL"),
        "JWT_PRIVATE_KEY_PATH": os.environ.get("JWT_PRIVATE_KEY_PATH"),
        "RESEARCH_REPORT_V2_ENABLED": os.environ.get("RESEARCH_REPORT_V2_ENABLED"),
        "CLAIM_SUPPORT_FIXTURE_MANIFEST": os.environ.get("CLAIM_SUPPORT_FIXTURE_MANIFEST"),
    }}
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"tool": "uvicorn_start", **env_snapshot}}) + "\\n")
    running = True
    def _stop(_signum, _frame):
        global running
        running = False
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    while running:
        time.sleep(0.05)
    sys.exit(0)

if (args and args[0].endswith("apply_roles.py")) or (len(args) >= 2 and args[0] == "-m" and args[1] == "alembic"):
    sys.exit(0)

proc = subprocess.run([{real_py!r}, *args], check=False)
sys.exit(proc.returncode)
""",
    )

    _make_executable(
        stub_dir / "npx",
        f"""#!/usr/bin/env python3
import json, os, re, signal, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
log_path = Path({str(log_file)!r})
state_dir = Path({str(state_dir)!r})
counter_file = state_dir / "npx_count"
idx = int(counter_file.read_text(encoding="utf-8")) if counter_file.is_file() else 0
counter_file.write_text(str(idx + 1), encoding="utf-8")

backend_url = os.environ.get("PLAYWRIGHT_BACKEND_URL", "")
m = re.search(r":(\\d+)$", backend_url)
port = m.group(1) if m else ""
pid_file = state_dir / f"api_{{port}}.pid"

def _api_alive() -> tuple[bool, int | None]:
    if not pid_file.is_file():
        return False, None
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return True, pid
    except (ValueError, ProcessLookupError, PermissionError):
        return False, None

alive_at_start, pid_at_start = _api_alive()
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{
        "tool": "npx",
        "call_index": idx,
        "args": args,
        "backend_url": backend_url,
        "api_alive_at_start": alive_at_start,
        "api_pid_at_start": pid_at_start,
    }}) + "\\n")

if not alive_at_start:
    print(f"connect ECONNREFUSED {{backend_url}}", file=sys.stderr)
    sys.exit(1)

if {kill_restarted_api_after_first_npx} and idx == 0:
    restart_cmd = os.environ["PLAYWRIGHT_RESTART_CMD"]
    res = subprocess.run(["bash", "-c", restart_cmd], check=False)
    if res.returncode != 0:
        sys.exit(res.returncode)
    alive_after_restart, restarted_pid = _api_alive()
    if not alive_after_restart or restarted_pid is None:
        sys.exit(2)
    # Simulate playwright-gate cleaning up the restarted child server when the first npx exits.
    os.kill(restarted_pid, signal.SIGTERM)
    for _ in range(50):
        try:
            os.kill(restarted_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            break

reports = json.loads(Path({str(reports_file)!r}).read_text(encoding="utf-8"))
report_out = os.environ.get("PLAYWRIGHT_JSON_OUTPUT_NAME")
if report_out and idx < len(reports):
    Path(report_out).write_text(json.dumps(reports[idx]), encoding="utf-8")
sys.exit(0)
""",
    )

    env = {
        "PATH": f"{_path_without_timeout(stub_dir)}:{Path(shutil.which('seq') or '/usr/bin/seq').parent}",
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "TMPDIR": str(tmp_path),
        "PYTHON_BIN": str(stub_dir / "python_stub"),
        "FIXTURE_ARTIFACT_DIR": str(tmp_path / "artifacts"),
    }
    return stub_dir, log_file, env


def _run_fixture_workbench(
    tmp_path: Path,
    *,
    profile: str,
    reports: list[dict[str, Any]],
    extra_env: dict[str, str] | None = None,
    kill_restarted_api: bool = False,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    _, log_file, env = _setup_fixture_workbench_stubs(
        tmp_path,
        reports_by_call=reports,
        kill_restarted_api_after_first_npx=kill_restarted_api,
    )
    env["FIXTURE_PROFILE"] = profile
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        ["bash", str(FIXTURE_WORKBENCH_SCRIPT)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc, log_file


def test_fixture_workbench_restarts_api_between_primary_and_extra_suite_preserving_storage(
    tmp_path: Path,
) -> None:
    proc, log_file = _run_fixture_workbench(
        tmp_path,
        profile="legacy",
        reports=[
            _playwright_report_payload(GOLDEN_TITLES),
            _playwright_report_payload(LEGACY_LATE_TITLES),
        ],
        kill_restarted_api=True,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    events = _read_calls(log_file)
    npx_calls = [e for e in events if e["tool"] == "npx"]
    assert len(npx_calls) == 2, events
    assert npx_calls[0]["api_alive_at_start"] is True
    assert npx_calls[1]["api_alive_at_start"] is True
    assert "--retries=0" in npx_calls[0]["args"]
    assert "--retries=0" in npx_calls[1]["args"]

    # Initial start + in-test restart + outer recovery restart before extra suite.
    uvicorn_starts = [e for e in events if e["tool"] == "uvicorn_start"]
    assert len(uvicorn_starts) == 3, uvicorn_starts
    for key in (
        "port",
        "SOURCE_SNAPSHOT_DIR",
        "DATABASE_URL",
        "REDIS_URL",
        "JWT_PRIVATE_KEY_PATH",
        "RESEARCH_REPORT_V2_ENABLED",
        "CLAIM_SUPPORT_FIXTURE_MANIFEST",
    ):
        assert uvicorn_starts[2][key] == uvicorn_starts[0][key], (key, uvicorn_starts)
    assert uvicorn_starts[2]["pid"] == npx_calls[1]["api_pid_at_start"]

    # Confirm a /ready health check ran for the outer-restarted PID before the second npx.
    idx_first_npx = next(
        i for i, e in enumerate(events) if e["tool"] == "npx" and e["call_index"] == 0
    )
    idx_second_npx = next(
        i for i, e in enumerate(events) if e["tool"] == "npx" and e["call_index"] == 1
    )
    between = events[idx_first_npx + 1 : idx_second_npx]
    ready_checks = [e for e in between if e["tool"] == "curl" and e["alive"] is True]
    assert any(c["pid"] == uvicorn_starts[2]["pid"] for c in ready_checks), between


def test_fixture_workbench_default_profiles_require_exact_titles_and_reject_mismatches(
    tmp_path: Path,
) -> None:
    ok_proc, _ = _run_fixture_workbench(
        tmp_path / "ok",
        profile="all",
        reports=[
            _playwright_report_payload(GOLDEN_TITLES),
            _playwright_report_payload(LEGACY_LATE_TITLES),
            _playwright_report_payload(NO_MANIFEST_TITLES),
        ],
    )
    assert ok_proc.returncode == 0, f"stdout={ok_proc.stdout}\nstderr={ok_proc.stderr}"

    mismatch_cases = [
        (
            "bad_golden",
            "legacy",
            [
                _playwright_report_payload(GOLDEN_TITLES[:2]),
                _playwright_report_payload(LEGACY_LATE_TITLES),
            ],
        ),
        (
            "bad_late",
            "legacy",
            [
                _playwright_report_payload(GOLDEN_TITLES),
                _playwright_report_payload(["@n6-legacy-late wrong title"]),
            ],
        ),
        (
            "bad_no_manifest",
            "no-manifest",
            [_playwright_report_payload(NO_MANIFEST_TITLES[:2])],
        ),
    ]
    for name, profile, reports in mismatch_cases:
        proc, _ = _run_fixture_workbench(
            tmp_path / name, profile=profile, reports=reports
        )
        assert proc.returncode != 0, (name, proc.stdout)


def test_fixture_workbench_preserves_custom_tag_subset_and_rejects_bad_outcomes(
    tmp_path: Path,
) -> None:
    custom_nm, _ = _run_fixture_workbench(
        tmp_path / "custom_nm",
        profile="no-manifest",
        reports=[_playwright_report_payload([NO_MANIFEST_TITLES[1]])],
        extra_env={"FIXTURE_NO_MANIFEST_TAG": "@n6-reopen.*purge"},
    )
    assert custom_nm.returncode == 0, (
        f"stdout={custom_nm.stdout}\nstderr={custom_nm.stderr}"
    )

    custom_late, _ = _run_fixture_workbench(
        tmp_path / "custom_late",
        profile="legacy",
        reports=[
            _playwright_report_payload(GOLDEN_TITLES),
            _playwright_report_payload(["@custom-late subset case"]),
        ],
        extra_env={"FIXTURE_LEGACY_LATE_TAG": "@custom-late"},
    )
    assert custom_late.returncode == 0, (
        f"stdout={custom_late.stdout}\nstderr={custom_late.stderr}"
    )

    bad_outcomes = [
        (
            "flaky",
            _playwright_report_payload(
                [NO_MANIFEST_TITLES[0]], expected=0, flaky=1, spec_status="flaky"
            ),
            "flaky",
        ),
        (
            "skipped",
            _playwright_report_payload([NO_MANIFEST_TITLES[0]], expected=1, skipped=1),
            "skipped",
        ),
        (
            "unexpected_exit0",
            _playwright_report_payload(
                [NO_MANIFEST_TITLES[0]],
                expected=0,
                unexpected=1,
                spec_status="unexpected",
            ),
            "unexpected",
        ),
    ]
    for name, report, expected_err in bad_outcomes:
        proc, _ = _run_fixture_workbench(
            tmp_path / name,
            profile="no-manifest",
            reports=[report],
            extra_env={"FIXTURE_NO_MANIFEST_TAG": "@n6-reopen.*cold"},
        )
        assert proc.returncode != 0, (name, proc.stdout)
        assert expected_err in proc.stderr.lower(), (name, proc.stderr)
