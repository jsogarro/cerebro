import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LEDGERS = "datasets/*/holdout_access.log"


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=check
    )


def test_holdout_ledger_is_append_only() -> None:
    if git("rev-parse", "--verify", "origin/main^{commit}", check=False).returncode:
        pytest.skip("origin/main does not resolve in this checkout")
    base = git("merge-base", "HEAD", "origin/main").stdout.strip()
    historical = {
        path
        for path in git(
            "ls-tree", "-r", "--name-only", base, "datasets"
        ).stdout.splitlines()
        if Path(path).match(LEDGERS)
    }
    current = {path.relative_to(ROOT).as_posix() for path in ROOT.glob(LEDGERS)}
    assert historical <= current, f"Removed ledgers: {historical - current}"
    from src.evals.datasets import verify_ledger_append_only

    for path in current:
        previous = git("show", f"{base}:{path}").stdout if path in historical else ""
        verify_ledger_append_only((ROOT / path).read_text(), previous)


def test_gitattributes_marks_ledgers_merge_union() -> None:
    result = git("check-attr", "merge", "--", "datasets/golden/holdout_access.log")
    assert result.stdout.strip().endswith(": merge: union")
