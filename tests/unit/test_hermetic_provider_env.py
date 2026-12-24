"""Unit tests must not see provider credentials exported in the developer's shell."""

import os
import subprocess
import sys
from pathlib import Path

PROVIDER_ENV = {
    "OPENROUTER_API_KEY": "sk-or-shell-exported",
    "OPENROUTER_ENABLED": "true",
    "OPEN_ROUTER_API_BASE": "https://openrouter.ai/api/v1",
    "GEMINI_API_KEY": "shell-exported-gemini",
    "GOOGLE_API_KEY": "shell-exported-google",
}

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_probe_sees_no_provider_credentials() -> None:
    if os.environ.get("CEREBRO_HERMETIC_PROBE") != "1":
        return
    from src.core.config import settings

    assert not any(name in os.environ for name in PROVIDER_ENV)
    assert settings.OPENROUTER_API_KEY is None
    assert settings.OPENROUTER_ENABLED is False
    assert settings.GEMINI_API_KEY is None


def _run_probe(extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **PROVIDER_ENV, **extra_env, "CEREBRO_HERMETIC_PROBE": "1"}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--no-cov",
            "-q",
            "-p",
            "no:cacheprovider",
            f"{Path(__file__).relative_to(REPO_ROOT)}::test_probe_sees_no_provider_credentials",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_shell_exported_provider_keys_are_dropped_for_unit_runs() -> None:
    result = _run_probe({"ENABLE_LIVE_EVAL": "0"})
    assert result.returncode == 0, result.stdout + result.stderr


def test_live_eval_runs_keep_provider_keys() -> None:
    result = _run_probe({"ENABLE_LIVE_EVAL": "1"})
    # The probe asserts the keys are gone, so it must fail when live evals keep them.
    assert result.returncode == 1, result.stdout + result.stderr
    assert (
        "FAILED" in result.stdout
        and "test_probe_sees_no_provider_credentials" in result.stdout
    )
