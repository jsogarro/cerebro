"""Tests for the C1 Crossref citation evaluation and owner-check script."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.research_project import ProjectStatus, ResearchProject
from src.models.db.research_result import ResearchResult
from src.models.db.run_lifecycle import AgentRun
from src.models.db.tool_invocation import AgentToolInvocation
from src.models.db.workflow_checkpoint import WorkflowCheckpoint

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "eval_c1_crossref_citations.py"


def _load_script_module() -> Any:
    spec = importlib.util.spec_from_file_location("eval_c1_crossref_citations", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "", "CEREBRO_DISABLE_DOTENV": "1"},
    )


def test_offline_dry_check_prints_before_after_tables_and_json(tmp_path: Path) -> None:
    out_json = tmp_path / "c1_dry.json"
    proc = _run_script("--json-out", str(out_json))
    assert proc.returncode == 0, proc.stderr
    assert "Deterministic Route Check (Test 0: Before vs After)" in proc.stdout
    assert "Minted Citations for Publisher Page Comparison" in proc.stdout
    assert "Coverage & Lookup Summary" in proc.stdout
    assert "Reports With No Run ID (Before vs After)" in proc.stdout
    assert "10.1000/surface.2024" in proc.stdout

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "offline"
    assert payload["deterministic_route_check"]["before"]["minted"] == 0
    assert payload["deterministic_route_check"]["before"]["metadata_missing"] >= 1
    assert payload["deterministic_route_check"]["after"]["minted"] == 1
    assert payload["deterministic_route_check"]["after"]["metadata_missing"] == 0
    assert len(payload["minted_citations"]) >= 1
    assert payload["minted_citations"][0]["publisher_url"].startswith(
        "https://doi.org/"
    )
    assert payload["no_run_projects"][0]["references_before"] == 4
    assert payload["no_run_projects"][0]["references_after"] == 1
    assert payload["no_run_projects"][0]["gap_reasons"] == {
        "no_doi": 1,
        "title_mismatch": 1,
        "doi_mismatch": 1,
    }


def test_live_mode_requires_database_url() -> None:
    proc = _run_script("--live")
    assert proc.returncode == 2
    assert (
        "database-url" in proc.stderr.lower() or "database_url" in proc.stderr.lower()
    )


def test_live_mode_requires_organization_id(tmp_path: Path) -> None:
    db_file = tmp_path / "empty.db"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--live",
            "--database-url",
            f"sqlite+aiosqlite:///{db_file}",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "", "CEREBRO_DISABLE_DOTENV": "1", "SECRET_KEY": "x" * 32},
    )
    assert proc.returncode == 2
    assert "organization-id" in proc.stderr.lower()


@pytest.mark.asyncio
async def test_live_owner_check_scopes_session_for_rls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live check must open its session through tenant_session so RLS sets app.current_org_id."""
    mod = _load_script_module()
    db_file = tmp_path / "live_rls.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"
    org_id = uuid4()
    user_id = uuid4()
    project_id = uuid4()

    engine = create_async_engine(db_url)
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all,
            tables=[
                AgentRun.__table__,
                AgentArtifact.__table__,
                AgentToolInvocation.__table__,
                AgentEvidence.__table__,
                AgentClaimSupport.__table__,
                ResearchProject.__table__,
                ResearchResult.__table__,
                WorkflowCheckpoint.__table__,
            ],
        )
    async with factory() as session:
        session.add(
            ResearchProject(
                id=project_id,
                title="Completed RLS Project",
                query="rls check",
                user_id=user_id,
                organization_id=org_id,
                status=ProjectStatus.COMPLETED,
                domains=["CS"],
            )
        )
        session.add(
            ResearchResult(
                project_id=project_id,
                result_type="citation",
                content={"title": "Book Without DOI", "authors": ["Author"]},
            )
        )
        await session.commit()
    await engine.dispose()

    observed_after_begin_counts: list[int] = []
    real_screen_projects = mod._screen_live_projects

    async def spy_screen_projects(session: AsyncSession, cfg: Any) -> Any:
        observed_after_begin_counts.append(
            len(list(session.sync_session.dispatch.after_begin))
        )
        return await real_screen_projects(session, cfg)

    monkeypatch.setattr(mod, "_screen_live_projects", spy_screen_projects)

    cfg = mod._LiveCheckConfig(
        database_url=db_url,
        snapshot_dir=tmp_path / "snapshots",
        organization_id=org_id,
        max_citations=30,
        max_runs=10,
        max_projects=20,
    )
    payload = await mod._run_live_owner_check(cfg)

    assert observed_after_begin_counts == [1]
    assert len(payload["no_run_projects"]) == 1
    assert payload["no_run_projects"][0]["project_id"] == str(project_id)


def test_json_out_refuses_path_inside_repo() -> None:
    rel_name = "c1-check-should-not-be-written.json"
    in_repo_path = REPO_ROOT / rel_name
    assert not in_repo_path.exists()
    try:
        proc = _run_script("--json-out", rel_name)
        assert proc.returncode == 2
        assert not in_repo_path.exists()
        assert "repository" in proc.stderr.lower()
    finally:
        in_repo_path.unlink(missing_ok=True)


def test_json_out_refuses_existing_destination(tmp_path: Path) -> None:
    existing = tmp_path / "existing.json"
    existing.write_text("SENTINEL-DO-NOT-OVERWRITE", encoding="utf-8")
    proc = _run_script("--json-out", str(existing))
    assert proc.returncode == 2
    assert existing.read_text(encoding="utf-8") == "SENTINEL-DO-NOT-OVERWRITE"
    assert "exist" in proc.stderr.lower()
