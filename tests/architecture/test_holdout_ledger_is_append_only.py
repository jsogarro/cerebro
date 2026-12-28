import os
import subprocess
from pathlib import Path

import pytest

from src.evals.datasets import (
    ManifestError,
    checkout_git_env,
    verify_ledger_append_only,
)

ROOT = Path(__file__).resolve().parents[2]
LEDGERS = "datasets/*/holdout_access.log"


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", ROOT, *args],
        env=checkout_git_env(ROOT),
        capture_output=True,
        check=check,
    )


def _ledger_modes(revision: str) -> dict[str, bytes]:
    records = git("ls-tree", "-r", "-z", revision, "datasets").stdout
    modes = {}
    for record in records.split(b"\0")[:-1]:
        metadata, filename = record.split(b"\t", 1)
        path = os.fsdecode(filename)
        if Path(path).match(LEDGERS):
            modes[path] = metadata.split()[0]
    return modes


def _check_ledger_history(base: str) -> None:
    historical = _ledger_modes(base)
    current = _ledger_modes("HEAD")
    assert historical.keys() <= current.keys(), (
        f"Removed ledgers: {historical.keys() - current.keys()}"
    )
    for path, mode in current.items():
        assert mode in (b"100644", b"100755"), f"Non-regular ledger: {path}"
        assert historical.get(path, mode) == mode, f"Changed ledger mode: {path}"
        previous = git("show", f"{base}:{path}").stdout if path in historical else b""
        verify_ledger_append_only(git("show", f"HEAD:{path}").stdout, previous)


def test_holdout_ledger_is_append_only() -> None:
    if git("rev-parse", "--verify", "origin/main^{commit}", check=False).returncode:
        pytest.skip("origin/main does not resolve in this checkout")
    base = git("merge-base", "HEAD", "origin/main").stdout.decode().strip()
    _check_ledger_history(base)


def test_gitattributes_marks_ledgers_merge_union() -> None:
    result = git("check-attr", "merge", "--", "datasets/golden/holdout_access.log")
    assert result.stdout.strip().endswith(b": merge: union")


@pytest.fixture
def gate_checkout(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    return tmp_path


@pytest.mark.parametrize("variable", ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"])
def test_gate_git_ignores_caller_paths(gate_checkout, monkeypatch, variable):
    caller = gate_checkout / "caller"
    monkeypatch.setenv(variable, str(caller))
    git("init", "-q")
    (gate_checkout / "entry").touch()
    git("add", "entry")
    assert (gate_checkout / ".git/index").is_file()
    assert not caller.exists()


def test_gate_resolves_remote_ref_in_fixture_checkout(gate_checkout, monkeypatch):
    git("init", "-q")
    caller = gate_checkout / "caller.git"
    git("init", "--bare", "-q", str(caller))
    monkeypatch.setenv("GIT_COMMON_DIR", str(caller))

    ref = "refs/remotes/origin/main"
    ref_path = git("rev-parse", "--path-format=absolute", "--git-path", ref).stdout
    assert Path(os.fsdecode(ref_path.strip())) == gate_checkout / ".git" / ref


@pytest.mark.parametrize(
    "change", ["rewrite", "line_endings", "removed", "symlink", "executable", "append"]
)
def test_gate_checks_committed_ledger_history(gate_checkout, change):
    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    git("config", "commit.gpgsign", "false")
    git("config", "core.autocrlf", "false")
    git("config", "core.filemode", "true")
    ledger = gate_checkout / "datasets/example/holdout_access.log"
    ledger.parent.mkdir(parents=True)
    base = b"first\r\n"
    ledger.write_bytes(base)
    git("add", ".")
    git("commit", "-qm", "base")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    if change == "symlink":
        ledger.unlink()
        # The blob bytes stay identical, so only the mode detects this change.
        ledger.symlink_to(os.fsdecode(base))
    elif change == "removed":
        ledger.unlink()
    elif change == "executable":
        ledger.chmod(0o755)
    else:
        ledger.write_bytes(
            {
                "rewrite": b"edited\r\n",
                "line_endings": b"first\n",
                "append": base + b"second\n",
            }[change]
        )
    git("add", "-A")
    git("commit", "-qm", "head")
    ledger.unlink(missing_ok=True)
    ledger.write_bytes(b"dirty" if change == "append" else base)
    if change == "append":
        test_holdout_ledger_is_append_only()
    elif change in {"rewrite", "line_endings"}:
        with pytest.raises(ManifestError, match="ledger_rewritten"):
            test_holdout_ledger_is_append_only()
    else:
        reason = {
            "removed": "Removed ledgers",
            "symlink": "Non-regular ledger",
            "executable": "Changed ledger mode",
        }
        with pytest.raises(AssertionError, match=reason[change]):
            test_holdout_ledger_is_append_only()
