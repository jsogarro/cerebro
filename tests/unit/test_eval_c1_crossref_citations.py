"""Tests for the C1 Crossref citation evaluation and owner-check script."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from src.agents.integrations.mcp_tool_specs import TOOL_RESOLVE_DOI
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.acquisition.sources import SourceType
from src.core.claims.materiality import build_inventory
from src.core.claims.run_citations import REPORT_KIND
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    CapabilityDecision,
    CapabilityDecisionEffect,
    ClaimSupport,
    ClaimSupportStatus,
    Evidence,
    ProducerKind,
    ToolInvocation,
    ToolInvocationStatus,
    TrustClassification,
)
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.research_project import ProjectStatus, ResearchProject
from src.models.db.research_result import ResearchResult
from src.models.db.run_lifecycle import AgentRun
from src.models.db.tool_invocation import AgentToolInvocation
from src.models.db.workflow_checkpoint import WorkflowCheckpoint
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.tool_invocation_repository import ToolInvocationRepository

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


async def _seed_minted_source(
    session: AsyncSession,
    store: FilesystemSnapshotStore,
    *,
    run_id: str,
    org_id: Any,
    idx: int,
    doi: str,
    title: str,
    author_family: str,
    now: datetime,
) -> str:
    search_body = f"Evidence body for {title} ({idx}).".encode()
    search_uri = store.put(search_body)
    search_sha = hashlib.sha256(search_body).hexdigest()
    search_ev_id = f"ev-search-{idx}"
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=f"snap-search-{idx}",
            run_id=run_id,
            task_id="task-1",
            attempt_id="attempt-1",
            kind="source_snapshot",
            media_type="text/plain",
            storage_uri=search_uri,
            content_sha256=search_sha,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer="mcp.academic_search",
            producer_kind=ProducerKind.SYSTEM,
            created_at=now,
            metadata={"bibliography": {"title": title, "doi": doi}},
        ),
        organization_id=org_id,
    )
    await EvidenceRepository(session).record_evidence(
        Evidence(
            evidence_id=search_ev_id,
            run_id=run_id,
            task_id="task-1",
            source_type=SourceType.SEARCH_RESULT.value,
            source_uri=f"https://example.org/paper-{idx}",
            snapshot_artifact_id=f"snap-search-{idx}",
            content_sha256=search_sha,
            locator=f"bytes:0-{len(search_body)}",
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            acquired_at=now,
        ),
        organization_id=org_id,
    )
    cr_record = {
        "crossref_doi": doi,
        "requested_doi": doi,
        "title": title,
        "author_families": [author_family],
        "authors": [f"{author_family}, A."],
        "year": 2024,
        "journal": "Journal of Tests",
    }
    cr_bytes = json.dumps(
        cr_record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    cr_uri = store.put(cr_bytes)
    cr_sha = hashlib.sha256(cr_bytes).hexdigest()
    inv_id = f"inv-cr-{idx}"
    await ToolInvocationRepository(session).create_tool_invocation(
        ToolInvocation(
            tool_invocation_id=inv_id,
            run_id=run_id,
            task_id="task-1",
            attempt_id="attempt-1",
            tool_name=TOOL_RESOLVE_DOI,
            tool_version="1.0.0",
            status=ToolInvocationStatus.SUCCEEDED,
            capability_scope=TOOL_RESOLVE_DOI,
            idempotency_key=f"idem-{inv_id}",
            input={"doi": doi},
            input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
            output={"resolved": True, "record": cr_record},
            output_trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            requested_at=now,
            completed_at=now,
        ),
        organization_id=org_id,
        capability_decision=CapabilityDecision(
            effect=CapabilityDecisionEffect.ALLOW,
            grant_id=f"grant-{inv_id}",
            request_fingerprint=hashlib.sha256(inv_id.encode()).hexdigest(),
            decided_at=now,
        ),
    )
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=f"snap-cr-{idx}",
            run_id=run_id,
            task_id="task-1",
            attempt_id="attempt-1",
            kind="source_snapshot",
            media_type="application/json",
            storage_uri=cr_uri,
            content_sha256=cr_sha,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer=TOOL_RESOLVE_DOI,
            producer_kind=ProducerKind.SYSTEM,
            created_at=now,
            metadata={"source_type": SourceType.API_RESPONSE.value},
        ),
        organization_id=org_id,
    )
    await EvidenceRepository(session).record_evidence(
        Evidence(
            evidence_id=f"ev-cr-{idx}",
            run_id=run_id,
            task_id="task-1",
            source_type=SourceType.API_RESPONSE.value,
            source_uri=f"https://doi.org/{doi}",
            snapshot_artifact_id=f"snap-cr-{idx}",
            content_sha256=cr_sha,
            locator=f"bytes:0-{len(cr_bytes)}",
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            producer_tool_invocation_id=inv_id,
            acquired_at=now,
        ),
        organization_id=org_id,
    )
    return search_ev_id


@pytest.mark.asyncio
async def test_coverage_minted_counts_total_not_truncated_sample(
    tmp_path: Path,
) -> None:
    """With two minted sources and --max-citations 1, sample has 1 but coverage.minted is 2."""
    mod = _load_script_module()
    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    db_file = tmp_path / "live_coverage.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"
    snapshot_dir = tmp_path / "snapshots"
    store = FilesystemSnapshotStore(root=snapshot_dir)
    org_id = uuid4()
    run_id = "run-two-minted"
    report_text = (
        "Surface codes suppress logical errors exponentially.\n\n"
        "Color codes enable transversal Clifford gates directly."
    )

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
            AgentRun(
                run_id=run_id,
                tenant_id=str(org_id),
                organization_id=org_id,
                workflow_definition_id="research.single-worker",
                workflow_definition_version="1.0.0",
                routing_policy_id="default",
                routing_policy_version="1.0.0",
                idempotency_key="idem-two-minted",
                requested_by="eval-c1-test",
                status="succeeded",
            )
        )
        await session.flush()
        report_id = "report-two-minted"
        await ArtifactRepository(session).create_artifact(
            Artifact(
                artifact_id=report_id,
                run_id=run_id,
                task_id="task-1",
                attempt_id="attempt-1",
                kind=REPORT_KIND,
                media_type="text/plain",
                storage_uri=f"memory://artifacts/{report_id}",
                content_sha256=hashlib.sha256(report_text.encode()).hexdigest(),
                status=ArtifactStatus.FINAL,
                trust=TrustClassification.DERIVED_UNTRUSTED,
                producer="report-builder",
                producer_kind=ProducerKind.SYSTEM,
                created_at=now,
                metadata={"content": report_text},
            ),
            organization_id=org_id,
        )
        claims = build_inventory(
            artifact_id=report_id, artifact_kind=REPORT_KIND, source=report_text
        ).claims
        assert len(claims) == 2

        ev1 = await _seed_minted_source(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            idx=1,
            doi="10.1000/paper.one",
            title="Surface Codes for Quantum Memory",
            author_family="Fowler",
            now=now,
        )
        ev2 = await _seed_minted_source(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            idx=2,
            doi="10.1000/paper.two",
            title="Color Codes for Transversal Gates",
            author_family="Bombin",
            now=now,
        )
        for idx, (claim, ev_id) in enumerate(zip(claims, (ev1, ev2), strict=True), 1):
            await ClaimSupportRepository(session).record_claim_support(
                ClaimSupport(
                    claim_support_id=f"cs-two-{idx}",
                    run_id=run_id,
                    artifact_id=report_id,
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    status=ClaimSupportStatus.SUPPORTED,
                    evidence_ids=(ev_id,),
                    evaluator_id="test.eval",
                    evaluator_version="1",
                    producer_kind=ProducerKind.SYSTEM,
                    explanation="seeded",
                    evaluated_at=now,
                ),
                organization_id=org_id,
            )
        await session.commit()
    await engine.dispose()

    cfg = mod._LiveCheckConfig(
        database_url=db_url,
        snapshot_dir=snapshot_dir,
        organization_id=org_id,
        max_citations=1,
        max_runs=10,
        max_projects=20,
    )
    payload = await mod._run_live_owner_check(cfg)

    assert len(payload["minted_citations"]) == 1
    assert payload["coverage"]["minted"] == 2

    offline_payload = await mod._run_offline_dry_check(max_citations=0)
    assert offline_payload["minted_citations"] == []
    assert offline_payload["coverage"]["minted"] == 1


@pytest.mark.asyncio
async def test_live_owner_check_excludes_separate_budget_classes_from_agent_tool_count(
    tmp_path: Path,
) -> None:
    """source.fetch and citation.resolve_doi have separate budgets and do not count as agent calls."""
    mod = _load_script_module()
    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    db_file = tmp_path / "live_tools.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"
    org_id = uuid4()
    run_id = "run-tool-counts"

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
            AgentRun(
                run_id=run_id,
                tenant_id=str(org_id),
                organization_id=org_id,
                workflow_definition_id="research.single-worker",
                workflow_definition_version="1.0.0",
                routing_policy_id="default",
                routing_policy_version="1.0.0",
                idempotency_key="idem-tool-counts",
                requested_by="eval-c1-test",
                status="succeeded",
            )
        )
        await session.flush()
        repo = ToolInvocationRepository(session)
        for idx, tool_name in enumerate(
            ("academic_search.search", "source.fetch", TOOL_RESOLVE_DOI), 1
        ):
            inv_id = f"inv-tool-{idx}"
            await repo.create_tool_invocation(
                ToolInvocation(
                    tool_invocation_id=inv_id,
                    run_id=run_id,
                    task_id="task-1",
                    attempt_id="attempt-1",
                    tool_name=tool_name,
                    tool_version="1.0.0",
                    status=ToolInvocationStatus.SUCCEEDED,
                    capability_scope=tool_name,
                    idempotency_key=f"idem-{inv_id}",
                    input={},
                    input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    output={},
                    output_trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer_kind=ProducerKind.SYSTEM,
                    requested_at=now,
                    completed_at=now,
                ),
                organization_id=org_id,
                capability_decision=CapabilityDecision(
                    effect=CapabilityDecisionEffect.ALLOW,
                    grant_id=f"grant-{inv_id}",
                    request_fingerprint=hashlib.sha256(inv_id.encode()).hexdigest(),
                    decided_at=now,
                ),
            )
        await session.commit()
    await engine.dispose()

    cfg = mod._LiveCheckConfig(
        database_url=db_url,
        snapshot_dir=tmp_path / "snapshots",
        organization_id=org_id,
        max_citations=30,
        max_runs=10,
        max_projects=20,
    )
    payload = await mod._run_live_owner_check(cfg)

    assert payload["coverage"]["doi_lookups_total"] == 1
    assert payload["coverage"]["agent_tool_invocations_total"] == 1
    assert payload["coverage"]["per_run"] == [
        {
            "run_id": run_id,
            "doi_lookups": 1,
            "agent_tool_invocations": 1,
        }
    ]


@pytest.mark.asyncio
async def test_offline_deterministic_route_check_exercises_report_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Breaking the report route's metadata resolution must drop the offline after-check to 0 minted."""
    from src.api.routes import reports as report_routes

    mod = _load_script_module()

    async def broken_metadata_source(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        report_routes, "_resolve_citation_metadata_source", broken_metadata_source
    )

    payload = await mod._run_offline_dry_check(max_citations=30)

    assert payload["deterministic_route_check"]["after"]["minted"] == 0
    assert (
        payload["deterministic_route_check"]["after"]["metadata_missing"]
        == payload["deterministic_route_check"]["before"]["metadata_missing"]
        >= 1
    )
