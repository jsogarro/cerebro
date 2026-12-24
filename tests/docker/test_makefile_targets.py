"""Contract tests for Makefile targets and integration fixture cleanup."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAKEFILE_PATH = REPO_ROOT / "Makefile"
BACKUP_RECOVERY_DOC_PATH = REPO_ROOT / "docs" / "backup-recovery.md"
DEV_SETUP_DOC_PATH = REPO_ROOT / "docs" / "development-setup-guide.md"
INTEGRATION_DIR = REPO_ROOT / "tests" / "integration"
INTEGRATION_CONFTEST_PATH = INTEGRATION_DIR / "conftest.py"
INTEGRATION_COMPOSE_PATH = INTEGRATION_DIR / "docker-compose.test.yml"
INTEGRATION_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_integration_tests.sh"


def _makefile_text() -> str:
    return MAKEFILE_PATH.read_text(encoding="utf-8")


def _target_block(makefile: str, target: str) -> tuple[str, list[str]]:
    match = re.search(
        rf"^({re.escape(target)}:[^\n]*)\n((?:\t[^\n]*(?:\n|$))+)",
        makefile,
        re.MULTILINE,
    )
    assert match is not None, f"Target {target!r} not found in Makefile"
    header = match.group(1)
    recipe_lines = [line.lstrip("\t") for line in match.group(2).splitlines()]
    return header, recipe_lines


def _documented_backup_all_block() -> str:
    doc_text = BACKUP_RECOVERY_DOC_PATH.read_text(encoding="utf-8")
    doc_match = re.search(
        r"^```make\n(backup-all:\n[\s\S]*?)\n```$",
        doc_text,
        re.MULTILINE,
    )
    assert doc_match is not None, "backup-all make block missing"
    return f"{doc_match.group(1)}\n"


def test_makefile_has_no_test_docker_target_or_reference() -> None:
    makefile = _makefile_text()
    assert "test-docker" not in makefile


def test_ci_workflow_runs_check_only_commands_matching_ci() -> None:
    _, recipe_lines = _target_block(_makefile_text(), "ci-workflow")
    assert recipe_lines == [
        "ruff check --no-fix src tests",
        "ruff format --check src tests",
        "mypy src",
        "make test",
    ]


def _run_ci_workflow_in_sandbox(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    (tmp_path / "Makefile").write_text(_makefile_text(), encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    env = os.environ.copy()
    venv_bin = str(Path(sys.executable).parent)
    env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(tmp_path)
    return subprocess.run(
        ["make", "ci-workflow"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ci_workflow_exits_nonzero_and_leaves_badly_formatted_file_unchanged(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "src"
    tests_dir = tmp_path / "tests"
    src_dir.mkdir()
    tests_dir.mkdir()
    (src_dir / "__init__.py").write_text("", encoding="utf-8")
    bad_file = src_dir / "bad_fmt.py"
    original = "def add(a: int, b: int) -> int:\n    return a+b\n"
    bad_file.write_text(original, encoding="utf-8")
    (tests_dir / "test_bad_fmt.py").write_text(
        "from src.bad_fmt import add\n\n\ndef test_add() -> None:\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    result = _run_ci_workflow_in_sandbox(tmp_path)
    combined_output = f"{result.stdout}\n{result.stderr}"

    assert result.returncode != 0
    assert "would be reformatted" in combined_output
    assert "bad_fmt.py" in combined_output
    assert bad_file.read_text(encoding="utf-8") == original


def test_ci_workflow_exits_nonzero_and_does_not_autofix_lint_errors(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "src"
    tests_dir = tmp_path / "tests"
    src_dir.mkdir()
    tests_dir.mkdir()
    (src_dir / "__init__.py").write_text("", encoding="utf-8")
    bad_file = src_dir / "bad_lint.py"
    original = "import os\n\nx = 1\n"
    bad_file.write_text(original, encoding="utf-8")
    (tests_dir / "test_bad_lint.py").write_text(
        "from src.bad_lint import x\n\n\ndef test_x() -> None:\n    assert x == 1\n",
        encoding="utf-8",
    )

    result = _run_ci_workflow_in_sandbox(tmp_path)
    combined_output = f"{result.stdout}\n{result.stderr}"

    assert result.returncode != 0
    assert "F401" in combined_output
    assert "bad_lint.py" in combined_output
    assert bad_file.read_text(encoding="utf-8") == original


def test_ci_workflow_passes_on_clean_sandbox_with_executable_test(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "src"
    tests_dir = tmp_path / "tests"
    src_dir.mkdir()
    tests_dir.mkdir()
    (src_dir / "__init__.py").write_text("", encoding="utf-8")
    (src_dir / "clean_mod.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (tests_dir / "test_clean_mod.py").write_text(
        "from src.clean_mod import add\n\n\ndef test_add() -> None:\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    result = _run_ci_workflow_in_sandbox(tmp_path)
    combined_output = f"{result.stdout}\n{result.stderr}"

    assert result.returncode == 0, combined_output
    assert "1 passed" in combined_output


def test_makefile_has_no_temporal_reference() -> None:
    makefile = _makefile_text()
    temporal_lines = [line for line in makefile.splitlines() if "Temporal" in line]
    assert not temporal_lines


def _operational_recipe_lines(recipe_lines: list[str]) -> list[str]:
    return [
        line
        for line in recipe_lines
        if line.strip()
        and not line.startswith("@echo")
        and not line.lstrip("@-+ \t").startswith("#")
    ]


def test_backup_all_runs_db_and_redis_host_copy_commands_in_order() -> None:
    _, db_recipe_lines = _target_block(_makefile_text(), "db-backup")
    db_operational = _operational_recipe_lines(db_recipe_lines)
    assert db_operational == [
        "@mkdir -p backups",
        "./scripts/compose.sh exec postgres pg_dump -U research research_db > backups/backup_$$(date +%Y%m%d_%H%M%S).sql",
    ]

    _, recipe_lines = _target_block(_makefile_text(), "backup-all")
    operational_lines = _operational_recipe_lines(recipe_lines)
    assert operational_lines == [
        "@mkdir -p backups/$$(date +%Y%m%d)",
        "make db-backup",
        "./scripts/compose.sh exec redis redis-cli --rdb /tmp/redis_backup.rdb",
        "./scripts/compose.sh cp redis:/tmp/redis_backup.rdb backups/$$(date +%Y%m%d)/redis_backup.rdb",
    ]


def test_db_backup_passes_make_dry_run() -> None:
    result = subprocess.run(
        ["make", "-n", "-f", str(MAKEFILE_PATH), "db-backup"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "mkdir -p backups",
        "./scripts/compose.sh exec postgres pg_dump -U research research_db > backups/backup_$(date +%Y%m%d_%H%M%S).sql",
        'echo "Database backup created in backups/ directory"',
    ]


def test_backup_all_names_database_redis_and_backup_restore() -> None:
    header, recipe_lines = _target_block(_makefile_text(), "backup-all")
    echo_lines = [line for line in recipe_lines if line.startswith("@echo")]
    assert len(echo_lines) == 1
    message = echo_lines[0]

    assert "full system backup" not in header.lower()
    assert "scripts/backup_restore.py" in header
    assert "database" in header.lower() and "redis" in header.lower()
    assert message == (
        '@echo "Database backup created in backups/ and '
        "Redis backup created in backups/$$(date +%Y%m%d)/redis_backup.rdb "
        '(database and Redis only; use scripts/backup_restore.py for snapshots and report exports)"'
    )


def test_backup_all_docs_match_makefile_destinations() -> None:
    _, makefile_recipe = _target_block(_makefile_text(), "backup-all")
    block_lines = _documented_backup_all_block().splitlines()
    raw_recipe_lines = block_lines[1:]
    assert raw_recipe_lines
    for line in raw_recipe_lines:
        assert line.startswith("\t"), f"expected tab-indented recipe line: {line!r}"
    doc_recipe = [line.removeprefix("\t") for line in raw_recipe_lines]
    assert doc_recipe == makefile_recipe

    setup_lines = [
        line
        for line in DEV_SETUP_DOC_PATH.read_text(encoding="utf-8").splitlines()
        if line.startswith("| `backup-all` |")
    ]
    assert len(setup_lines) == 1
    setup_row = setup_lines[0]
    assert "`make db-backup` (to `backups/`)" in setup_row
    assert "`backups/<date>/redis_backup.rdb`" in setup_row
    assert "`scripts/backup_restore.py`" in setup_row


def test_backup_all_doc_recipe_passes_make_dry_run(tmp_path: Path) -> None:
    _, makefile_recipe = _target_block(_makefile_text(), "backup-all")
    doc_makefile = tmp_path / "Makefile"
    doc_makefile.write_text(_documented_backup_all_block(), encoding="utf-8")

    result = subprocess.run(
        ["make", "-n", "-f", str(doc_makefile), "backup-all"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    expected_lines = [line.lstrip("@").replace("$$", "$") for line in makefile_recipe]
    assert result.stdout.splitlines() == expected_lines


def test_integration_conftest_removes_unused_docker_compose_fixtures() -> None:
    tree = ast.parse(INTEGRATION_CONFTEST_PATH.read_text(encoding="utf-8"))
    defined_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "docker_compose" not in defined_names
    assert "docker_compose_file" not in defined_names


def test_integration_script_keeps_docker_compose_test_file() -> None:
    assert INTEGRATION_COMPOSE_PATH.is_file()
    script_text = INTEGRATION_SCRIPT_PATH.read_text(encoding="utf-8")
    assert "tests/integration/docker-compose.test.yml" in script_text


def test_k8s_deploy_target_uses_ordered_deploy_script() -> None:
    """make k8s-deploy must run ordered Namespace -> ExternalSecret -> Job -> API/HPA deploy, never raw kubectl apply -k."""
    _, recipe_lines = _target_block(_makefile_text(), "k8s-deploy")
    operational = _operational_recipe_lines(recipe_lines)
    assert not any("kubectl apply -k" in line for line in operational), (
        f"k8s-deploy must not apply Job, API, and HPA together via kubectl apply -k: {operational}"
    )
    assert any("scripts/k8s_deploy.py" in line for line in operational), (
        f"k8s-deploy must invoke scripts/k8s_deploy.py: {operational}"
    )

    result = subprocess.run(
        ["make", "-n", "-f", str(MAKEFILE_PATH), "k8s-deploy"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "scripts/k8s_deploy.py" in result.stdout

    deploy_guide = (REPO_ROOT / "docs" / "deployment-monitoring-guide.md").read_text(
        encoding="utf-8"
    )
    assert "`make k8s-deploy` runs `kubectl apply -k k8s/`" not in deploy_guide
    assert "scripts/k8s_deploy.py" in deploy_guide
