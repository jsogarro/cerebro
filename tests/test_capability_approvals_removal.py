"""Capability approval persistence is removed while fail-closed contracts remain.

No production path ever wrote ``agent_capability_approvals``. The ORM model,
repository methods, ``agent_tool_invocations.capability_approval_id`` column
and its constraints are deleted, and the migration that drops them is
reversible. Contract-level approval enforcement (``CapabilityGrant`` validation
and ``decide_without_approver``) remains intact.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy.ext.asyncio import AsyncConnection

import src.models.db as db_models
import src.models.db.capability as capability_model_module
from src.models.db import AgentToolInvocation, Base
from src.repositories.capability_repository import CapabilityRepository
from tests.integration.test_capability_approvals_drop_migration import (
    _snapshot_approval_schema,
)
from tests.unit import test_oauth_accounts_drop_migration_harness as oauth_harness

REPO_ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS_DIR = REPO_ROOT / "alembic" / "versions"
DROP_REVISION = "f4c8a2e6b9d1"
PARENT_REVISION = "e2b4d6f8a1c3"


def _drop_migration() -> Path:
    matches = list(MIGRATIONS_DIR.glob(f"{DROP_REVISION}_*.py"))
    assert len(matches) == 1, matches
    return matches[0]


def _alembic_sql(*arguments: str) -> str:
    environment = os.environ.copy()
    environment.pop("ALEMBIC_CONFIG", None)
    offline_url = "postgresql://user:pass@localhost/db"
    environment["DATABASE_URL"] = offline_url
    environment["MIGRATION_DATABASE_URL"] = offline_url
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "-c",
            str(REPO_ROOT / "alembic.ini"),
            *arguments,
            "--sql",
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    return result.stdout


def test_capability_approvals_table_and_model_exports_are_removed() -> None:
    assert "agent_capability_approvals" not in Base.metadata.tables
    assert not hasattr(capability_model_module, "AgentCapabilityApproval")
    assert "AgentCapabilityApproval" not in capability_model_module.__all__
    assert not hasattr(db_models, "AgentCapabilityApproval")
    assert "AgentCapabilityApproval" not in db_models.__all__


def test_tool_invocation_drops_capability_approval_column_and_constraint() -> None:
    assert "capability_approval_id" not in AgentToolInvocation.__table__.columns
    constraint_names = {c.name for c in AgentToolInvocation.__table__.constraints}
    assert "ck_agent_tool_invocation_deny_forbids_approval" not in constraint_names
    fk_targets = {
        f"{fk.column.table.name}.{fk.column.name}"
        for fk in AgentToolInvocation.__table__.foreign_keys
    }
    assert "agent_capability_approvals.approval_id" not in fk_targets


def test_capability_repository_has_no_approval_methods() -> None:
    assert not hasattr(CapabilityRepository, "create_approval")
    assert not hasattr(CapabilityRepository, "list_approvals_for_grant")
    assert hasattr(CapabilityRepository, "create_grant")
    assert hasattr(CapabilityRepository, "get_grant")
    assert hasattr(CapabilityRepository, "list_grants_for_task")


def test_removed_approval_model_has_no_importers_in_src_or_tests() -> None:
    for root in (REPO_ROOT / "src", REPO_ROOT / "tests"):
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in {
                    "src.models.db",
                    "src.models.db.capability",
                }:
                    imported = {alias.name for alias in node.names}
                    assert "AgentCapabilityApproval" not in imported, path


def test_drop_migration_chains_after_parent_with_single_head() -> None:
    source = _drop_migration().read_text(encoding="utf-8")
    assert f'revision: str = "{DROP_REVISION}"' in source
    assert f'down_revision: str | Sequence[str] | None = "{PARENT_REVISION}"' in source
    script = ScriptDirectory.from_config(Config(str(REPO_ROOT / "alembic.ini")))
    heads = script.get_heads()
    assert len(heads) == 1, heads
    ancestry = [
        rev.revision for rev in script.walk_revisions(base="base", head=heads[0])
    ]
    assert DROP_REVISION in ancestry
    drop_idx = ancestry.index(DROP_REVISION)
    assert ancestry[drop_idx + 1] == PARENT_REVISION


def test_offline_upgrade_drops_approval_column_constraints_policy_and_table() -> None:
    sql = _alembic_sql("upgrade", f"{PARENT_REVISION}:{DROP_REVISION}")

    assert "DROP CONSTRAINT ck_agent_tool_invocation_deny_forbids_approval" in sql
    assert "DROP CONSTRAINT agent_tool_invocations_capability_approval_id_fkey" in sql
    assert "DROP COLUMN capability_approval_id" in sql
    assert (
        "DROP POLICY IF EXISTS tenant_isolation_agent_capability_approvals "
        "ON agent_capability_approvals" in sql
    )
    assert "DROP INDEX ix_agent_capability_approvals_deleted_at" in sql
    assert "DROP INDEX idx_agent_capability_approval_org" in sql
    assert "DROP TABLE agent_capability_approvals" in sql
    assert "DROP TABLE agent_capability_grants" not in sql
    assert "DROP TABLE agent_tool_invocations" not in sql


def test_offline_downgrade_restores_approval_table_rls_and_invocation_column() -> None:
    sql = _alembic_sql("downgrade", f"{DROP_REVISION}:{PARENT_REVISION}")

    assert "CREATE TABLE agent_capability_approvals" in sql
    assert "uq_agent_capability_approval_grant_fingerprint" in sql
    assert "ck_agent_capability_approval_fingerprint_digest" in sql
    assert "ck_agent_capability_approval_window" in sql
    assert "CREATE INDEX idx_agent_capability_approval_org" in sql
    assert "CREATE INDEX ix_agent_capability_approvals_deleted_at" in sql
    assert "ALTER TABLE agent_capability_approvals ENABLE ROW LEVEL SECURITY" in sql
    assert "CREATE POLICY tenant_isolation_agent_capability_approvals" in sql
    assert "NULLIF(current_setting('app.current_org_id', true), '')::uuid" in sql
    assert "ALTER TABLE agent_capability_approvals FORCE ROW LEVEL SECURITY" in sql
    assert "ADD COLUMN capability_approval_id VARCHAR(255)" in sql
    assert "agent_tool_invocations_capability_approval_id_fkey" in sql
    assert "ck_agent_tool_invocation_deny_forbids_approval" in sql


class _FakeResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)

    def one(self) -> tuple[Any, ...]:
        assert len(self._rows) == 1
        return self._rows[0]

    def one_or_none(self) -> tuple[Any, ...] | None:
        assert len(self._rows) <= 1
        return self._rows[0] if self._rows else None


class _FakePolicySnapshotConn:
    _STATIC_RESPONSES: tuple[tuple[tuple[str, ...], list[tuple[Any, ...]]], ...] = (
        (
            ("FROM information_schema.columns c",),
            [("id", "uuid", None, "NO", None, None)],
        ),
        (
            ("FROM pg_constraint", "agent_capability_approvals"),
            [("agent_capability_approvals_pkey", "p", "PRIMARY KEY (id)")],
        ),
        (
            ("FROM pg_indexes",),
            [("agent_capability_approvals_pkey", "CREATE UNIQUE INDEX ...")],
        ),
        (
            ("SELECT relrowsecurity, relforcerowsecurity FROM pg_class",),
            [(True, True)],
        ),
        (
            ("FROM information_schema.columns", "agent_tool_invocations"),
            [("capability_approval_id", "varchar", 255, "YES")],
        ),
        (
            ("FROM pg_constraint", "agent_tool_invocations"),
            [
                (
                    "ck_agent_tool_invocation_deny_forbids_approval",
                    "c",
                    "CHECK (capability_decision_effect = 'allow' OR capability_approval_id IS NULL)",
                )
            ],
        ),
    )

    def __init__(self, policy: dict[str, Any]) -> None:
        self._policy = policy

    async def execute(self, statement: Any) -> _FakeResult:
        sql = " ".join(str(statement).split())
        if "FROM pg_policies" in sql:
            match = re.match(r"SELECT (.+?) FROM pg_policies\b", sql)
            assert match is not None, sql
            columns = [col.strip().split()[-1] for col in match.group(1).split(",")]
            return _FakeResult([tuple(self._policy[col] for col in columns)])
        for markers, rows in self._STATIC_RESPONSES:
            if all(marker in sql for marker in markers):
                return _FakeResult(rows)
        raise AssertionError(f"Unexpected SQL: {sql}")


@pytest.mark.asyncio
async def test_policy_snapshot_distinguishes_with_check_roles_and_permissive() -> None:
    baseline = {
        "policyname": "tenant_isolation_agent_capability_approvals",
        "permissive": "PERMISSIVE",
        "roles": ["public"],
        "cmd": "ALL",
        "qual": "(organization_id = (NULLIF(current_setting('app.current_org_id'::text, true), ''::text))::uuid)",
        "with_check": None,
    }
    baseline_snapshot = await _snapshot_approval_schema(
        cast(AsyncConnection, _FakePolicySnapshotConn(baseline))
    )

    for field, mutated_value in (
        ("with_check", "false"),
        ("roles", ["cerebro_maint"]),
        ("permissive", "RESTRICTIVE"),
    ):
        mutated_policy = {**baseline, field: mutated_value}
        mutated_snapshot = await _snapshot_approval_schema(
            cast(AsyncConnection, _FakePolicySnapshotConn(mutated_policy))
        )
        assert mutated_snapshot != baseline_snapshot, (
            f"Policy snapshot ignored {field}={mutated_value!r}"
        )


def test_migration_and_doc_checks_accept_valid_successor_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    successor = "9f8e7d6c5b4a"
    extra_versions = tmp_path / "versions"
    extra_versions.mkdir()
    (extra_versions / f"{successor}_future_successor.py").write_text(
        f'revision = "{successor}"\n'
        f'down_revision = "{DROP_REVISION}"\n'
        "branch_labels = None\n"
        "depends_on = None\n"
        "def upgrade() -> None:\n    pass\n"
        "def downgrade() -> None:\n    pass\n",
        encoding="utf-8",
    )

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option(
        "version_locations", f"{MIGRATIONS_DIR}{os.pathsep}{extra_versions}"
    )
    successor_script = ScriptDirectory.from_config(cfg)
    assert successor_script.get_heads() == [successor]

    monkeypatch.setattr(
        ScriptDirectory, "from_config", classmethod(lambda _cls, _cfg: successor_script)
    )

    doc_copy = tmp_path / "14-data-model-and-persistence.md"
    original_doc = oauth_harness.PERSISTENCE_DOC.read_text(encoding="utf-8")
    updated_doc = original_doc.replace(
        f"has a single head, `{DROP_REVISION}`:",
        f"has a single head, `{successor}`:",
        1,
    )
    drop_row_marker = f"| `{DROP_REVISION}` |"
    lines = updated_doc.splitlines()
    drop_line_idx = next(
        idx for idx, line in enumerate(lines) if line.startswith(drop_row_marker)
    )
    lines.insert(drop_line_idx + 1, f"| `{successor}` | future successor migration |")
    doc_copy.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(oauth_harness, "PERSISTENCE_DOC", doc_copy)

    test_drop_migration_chains_after_parent_with_single_head()
    oauth_harness.test_persistence_doc_migration_inventory_chains_oauth_drop_after_parent()
