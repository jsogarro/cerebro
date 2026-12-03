"""Contract tests for Makefile targets and integration fixture cleanup."""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAKEFILE_PATH = REPO_ROOT / "Makefile"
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


def test_makefile_has_no_test_docker_target_or_reference() -> None:
    makefile = _makefile_text()
    assert "test-docker" not in makefile


def test_ci_workflow_runs_exactly_quality_and_test() -> None:
    _, recipe_lines = _target_block(_makefile_text(), "ci-workflow")
    assert recipe_lines == ["make quality test"]


def test_makefile_has_no_temporal_reference() -> None:
    makefile = _makefile_text()
    temporal_lines = [line for line in makefile.splitlines() if "Temporal" in line]
    assert not temporal_lines


def test_backup_all_names_database_redis_and_backup_restore() -> None:
    header, recipe_lines = _target_block(_makefile_text(), "backup-all")
    recipe = "\n".join(recipe_lines)
    assert "full system backup" not in header.lower()
    assert "Full system backup" not in recipe
    assert "full system backup" not in recipe.lower()
    assert "scripts/backup_restore.py" in header
    assert "scripts/backup_restore.py" in recipe
    assert "database" in header.lower() and "redis" in header.lower()
    assert "database" in recipe.lower() and "redis" in recipe.lower()
    assert "make db-backup" in recipe_lines
    redis_dump = "./scripts/compose.sh exec redis redis-cli --rdb /tmp/redis_backup.rdb"
    assert redis_dump in recipe_lines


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
