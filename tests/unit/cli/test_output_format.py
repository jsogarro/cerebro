"""Subprocess tests for CLI --format, RESEARCH_OUTPUT_FORMAT, and ~/.research-cli.env precedence."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.cli.config import CLIConfig

REPO_ROOT = Path(__file__).resolve().parents[3]

SAMPLE_RUN: dict[str, Any] = {
    "run_id": "run-001",
    "workflow_id": "research.single-worker",
    "workflow_version": "1",
    "routing_policy_id": "research.single-worker.policy",
    "routing_policy_version": "1",
    "status": "succeeded",
    "status_reason": None,
    "objective": "Verify CLI output format precedence",
    "dry_run": True,
    "parent_run_id": None,
    "created_at": "2026-12-03T12:00:00+00:00",
    "updated_at": "2026-12-03T12:01:00+00:00",
    "started_at": "2026-12-03T12:00:01+00:00",
    "completed_at": "2026-12-03T12:01:00+00:00",
    "cancellation_requested_at": None,
}


class _RunStubHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/api/v1/runs/run-001":
            body = json.dumps(SAMPLE_RUN).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, *args: object) -> None:
        return


@pytest.fixture
def stub_api_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RunStubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _run_cli(
    args: list[str],
    *,
    home_dir: Path,
    work_dir: Path,
    api_url: str,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RESEARCH_")}
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(REPO_ROOT)
    )
    env["HOME"] = str(home_dir)
    env["CEREBRO_DISABLE_DOTENV"] = "1"
    env["RESEARCH_API_URL"] = api_url
    env["RESEARCH_AUTH_TOKEN"] = "test-bearer-token"
    if extra_env:
        env.update(extra_env)

    return subprocess.run(
        [sys.executable, "-m", "src.cli.main", *args],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _isolated_dirs(tmp_path: Path) -> tuple[Path, Path]:
    home_dir = tmp_path / "home"
    work_dir = tmp_path / "cwd"
    home_dir.mkdir(exist_ok=True)
    work_dir.mkdir(exist_ok=True)
    return home_dir, work_dir


def test_env_var_sets_output_format_without_flag(
    tmp_path: Path, stub_api_url: str
) -> None:
    home_dir, work_dir = _isolated_dirs(tmp_path)

    proc = _run_cli(
        ["--no-color", "runs", "get", "run-001"],
        home_dir=home_dir,
        work_dir=work_dir,
        api_url=stub_api_url,
        extra_env={"RESEARCH_OUTPUT_FORMAT": "json"},
    )

    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["run_id"] == "run-001"
    assert parsed["status"] == "succeeded"


def test_saved_config_file_sets_output_format_without_env_or_flag(
    tmp_path: Path, stub_api_url: str
) -> None:
    home_dir, work_dir = _isolated_dirs(tmp_path)
    (home_dir / ".research-cli.env").write_text(
        "RESEARCH_OUTPUT_FORMAT=yaml\n", encoding="utf-8"
    )

    proc = _run_cli(
        ["--no-color", "runs", "get", "run-001"],
        home_dir=home_dir,
        work_dir=work_dir,
        api_url=stub_api_url,
    )

    assert proc.returncode == 0, proc.stderr
    with pytest.raises(json.JSONDecodeError):
        json.loads(proc.stdout)
    parsed = yaml.safe_load(proc.stdout)
    assert isinstance(parsed, dict)
    assert parsed["run_id"] == "run-001"
    assert parsed["status"] == "succeeded"


def test_precedence_flag_beats_env_beats_saved_file(
    tmp_path: Path, stub_api_url: str
) -> None:
    home_dir, work_dir = _isolated_dirs(tmp_path)
    (home_dir / ".research-cli.env").write_text(
        "RESEARCH_OUTPUT_FORMAT=yaml\n", encoding="utf-8"
    )

    flag_proc = _run_cli(
        ["--no-color", "--format", "csv", "runs", "get", "run-001"],
        home_dir=home_dir,
        work_dir=work_dir,
        api_url=stub_api_url,
        extra_env={"RESEARCH_OUTPUT_FORMAT": "json"},
    )
    assert flag_proc.returncode == 0, flag_proc.stderr
    csv_rows = list(csv.DictReader(io.StringIO(flag_proc.stdout.strip())))
    assert len(csv_rows) == 1
    assert csv_rows[0]["run_id"] == "run-001"
    assert csv_rows[0]["status"] == "succeeded"

    env_proc = _run_cli(
        ["--no-color", "runs", "get", "run-001"],
        home_dir=home_dir,
        work_dir=work_dir,
        api_url=stub_api_url,
        extra_env={"RESEARCH_OUTPUT_FORMAT": "json"},
    )
    assert env_proc.returncode == 0, env_proc.stderr
    assert json.loads(env_proc.stdout)["run_id"] == "run-001"

    saved_proc = _run_cli(
        ["--no-color", "runs", "get", "run-001"],
        home_dir=home_dir,
        work_dir=work_dir,
        api_url=stub_api_url,
    )
    assert saved_proc.returncode == 0, saved_proc.stderr
    with pytest.raises(json.JSONDecodeError):
        json.loads(saved_proc.stdout)
    parsed = yaml.safe_load(saved_proc.stdout)
    assert isinstance(parsed, dict)
    assert parsed["run_id"] == "run-001"


def test_default_output_format_is_table_without_flag_env_or_file(
    tmp_path: Path, stub_api_url: str
) -> None:
    assert CLIConfig().output_format == "table"

    home_dir, work_dir = _isolated_dirs(tmp_path)
    proc = _run_cli(
        ["--no-color", "runs", "get", "run-001"],
        home_dir=home_dir,
        work_dir=work_dir,
        api_url=stub_api_url,
    )

    assert proc.returncode == 0, proc.stderr
    assert "Run ID" in proc.stdout
    assert "run-001" in proc.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(proc.stdout)
    assert not proc.stdout.lstrip().startswith("run_id,")


def test_config_save_persists_output_format_for_later_runs(
    tmp_path: Path, stub_api_url: str
) -> None:
    home_dir, work_dir = _isolated_dirs(tmp_path)

    save_proc = _run_cli(
        ["config", "save"],
        home_dir=home_dir,
        work_dir=work_dir,
        api_url=stub_api_url,
        extra_env={"RESEARCH_OUTPUT_FORMAT": "yaml"},
    )
    assert save_proc.returncode == 0, save_proc.stderr
    saved_text = (home_dir / ".research-cli.env").read_text(encoding="utf-8")
    assert "RESEARCH_OUTPUT_FORMAT=yaml" in saved_text

    run_proc = _run_cli(
        ["--no-color", "runs", "get", "run-001"],
        home_dir=home_dir,
        work_dir=work_dir,
        api_url=stub_api_url,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    with pytest.raises(json.JSONDecodeError):
        json.loads(run_proc.stdout)
    parsed = yaml.safe_load(run_proc.stdout)
    assert isinstance(parsed, dict)
    assert parsed["run_id"] == "run-001"
