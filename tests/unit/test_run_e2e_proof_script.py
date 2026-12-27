"""Unit tests for scripts/run_e2e_proof.sh using stubbed commands on PATH."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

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


def _read_calls(log_file: Path) -> list[dict]:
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
# Expected: uv run python ...
assert args[:2] == ["run", "python"], args
sys.exit(subprocess.run([{real_py!r}, *args[2:]], check=False).returncode)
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
