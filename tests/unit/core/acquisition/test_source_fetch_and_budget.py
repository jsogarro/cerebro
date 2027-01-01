"""Tests for literature full-text fetching, eligibility, redirects, and tool-class budgets."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fpdf import FPDF

import src.core.budget as budget_module
import src.services.document_ingestion as document_ingestion_module
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    TOOL_SOURCE_FETCH,
)
from src.agents.literature_review_agent import (
    LiteratureAnalysisError,
    LiteratureReviewAgent,
)
from src.agents.models import AgentTask
from src.agents.tools.mediation import (
    ToolCallIdentity,
)
from src.api.services.workflow_catalog import default_workflow_entries
from src.core.acquisition.fetch_tool import (
    FetchedSource,
    HardenedHttpFetcher,
    SourceFetchInput,
)
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.budget import (
    TOOL_BUDGET_CLASSES,
    TOOL_CLASS_LIMIT_SETTINGS,
    BudgetExceededError,
    BudgetLedger,
)
from src.core.capabilities.issuer import PlanCapabilityIssuer
from src.core.config import settings
from src.core.contracts import ExecutionBudget, WorkerAssignment
from src.core.contracts.capabilities import CapabilityGrant
from src.core.tools.outbound import ARXIV_PDF_HOST, SOURCE_FETCH_OUTBOUND_HOSTS
from src.core.tools.spec import ToolCallContext

PUBLIC_IP = "93.184.216.34"


@pytest.fixture(autouse=True)
def _fresh_extraction_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """A contended semaphore binds to one event loop; each test has its own."""
    monkeypatch.setattr(
        document_ingestion_module,
        "_EXTRACT_SLOTS",
        asyncio.Semaphore(document_ingestion_module._EXTRACT_SLOTS._value),
    )


def _make_pdf(pages: list[str]) -> bytes:
    doc = FPDF()
    doc.set_creation_date(datetime(2026, 1, 1, tzinfo=UTC))
    for text in pages:
        doc.add_page()
        doc.set_font("Helvetica", size=12)
        if text:
            doc.cell(text=text)
    return bytes(doc.output())


def _static_dns(mapping: dict[str, list[str]]):  # type: ignore[no-untyped-def]
    async def _resolve(host: str, _port: int) -> list[str]:
        return list(mapping.get(host.lower(), [PUBLIC_IP]))

    return _resolve


def _make_source(
    idx: int,
    *,
    url: str,
    title: str | None = None,
    abstract: str | None = None,
    doi: str | None = None,
    source: str = "arxiv",
    provider_id: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": provider_id or f"2401.{idx:05d}",
        "title": title or f"Quantum Optimization Study {idx}",
        "abstract": abstract
        or f"This paper studies quantum optimization method {idx} with strong empirical gains.",
        "authors": [f"Author {idx}"],
        "year": 2024,
        "url": url,
        "source": source,
    }
    if doi is not None:
        rec["doi"] = doi
    return rec


def _fake_search_client(sources: list[dict[str, Any]]) -> AsyncMock:
    client = AsyncMock()
    client.health_check.return_value = {"client": "healthy"}
    client.search_academic.return_value = {"success": True, "results": sources}
    client.format_citations.return_value = {
        "success": True,
        "citations": [f"Citation for {s['title']}" for s in sources],
    }
    return client


def _issued_research_grants(
    *,
    include_fetch: bool = True,
    hosts: tuple[str, ...] | None = None,
    run_id: str = "run-lit-1",
    task_id: str = "task-lit-1",
) -> tuple[CapabilityGrant, ...]:
    now = datetime.now(UTC)
    (entry,) = default_workflow_entries()
    tools = (
        entry.tool_allowlist
        if include_fetch
        else tuple(t for t in entry.tool_allowlist if t != TOOL_SOURCE_FETCH)
    )
    allowed_hosts = entry.allowed_outbound_hosts if hosts is None else hosts
    worker = WorkerAssignment(
        worker_id="lit-worker",
        worker_type="literature_review",
        objective="Review literature",
        output_schema={"type": "object"},
        permission_scopes=("research:read",),
        tool_allowlist=tools,
        allowed_outbound_hosts=allowed_hosts,
    )
    authority = type(
        "_Authority",
        (),
        {
            "workers": (worker,),
            "budget": entry.budget_ceiling,
            "deadline": now + timedelta(minutes=10),
        },
    )()
    return PlanCapabilityIssuer.issue(
        authority, run_id=run_id, task_id=task_id, issued_at=now
    )


def _make_lit_agent(
    integration: MCPIntegration,
    *,
    captured_prompts: list[str] | None = None,
    fail_analysis: bool = False,
    analysis_delay: float = 0.0,
) -> LiteratureReviewAgent:
    agent = LiteratureReviewAgent(config={"mcp_integration": integration})

    async def _fake_analysis(
        input_data: dict[str, Any],
        academic_sources: dict[str, Any],
        task: AgentTask,
        *,
        selection: Any = None,
    ) -> tuple[dict[str, Any], Any]:
        if captured_prompts is not None and selection is not None:
            captured_prompts.append(selection.rendered_sources)
        if analysis_delay > 0:
            await asyncio.sleep(analysis_delay)
        if fail_analysis:
            raise LiteratureAnalysisError("model_unavailable")
        refs = (
            [selection.prompt_entries[0].ref]
            if selection is not None and selection.prompt_entries
            else []
        )
        return (
            {
                "key_findings": [{"finding": "Finding 1", "refs": refs}],
                "research_gaps": ["Gap 1"],
                "methodologies_used": ["Method 1"],
                "quality_assessment": "Solid",
            },
            None,
        )

    agent._analyze_literature_with_prompt = _fake_analysis  # type: ignore[method-assign]
    return agent


def _measure_fetch_phase(agent: LiteratureReviewAgent) -> list[float]:
    """Wrap ``_fetch_full_text_sources`` to record fetch-phase elapsed durations only."""
    durations: list[float] = []
    original = agent._fetch_full_text_sources

    async def _timed_fetch(
        selection: Any,
        task: AgentTask,
        *,
        snapshots_out: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        t0 = time.monotonic()
        try:
            return await original(selection, task, snapshots_out=snapshots_out)
        finally:
            durations.append(time.monotonic() - t0)

    agent._fetch_full_text_sources = _timed_fetch  # type: ignore[method-assign]
    return durations


def _wait_before_fetch_deadline(
    agent: LiteratureReviewAgent,
    monkeypatch: pytest.MonkeyPatch,
    started: asyncio.Event,
    *,
    timeout: float = 5.0,
) -> list[float]:
    """Hold ``_await_fetch_tasks`` until ``started`` fires and record startup wait durations."""
    loop = asyncio.get_running_loop()
    await_fetch_tasks = agent._await_fetch_tasks
    startup_durations: list[float] = []

    async def _synchronized_await(
        tasks: set[asyncio.Task[dict[str, Any]]],
    ) -> tuple[set[asyncio.Task[dict[str, Any]]], set[asyncio.Task[dict[str, Any]]]]:
        # Worker startup and preceding I/O can outlast the test deadline.
        start = loop.time()
        try:
            await asyncio.wait_for(started.wait(), timeout=timeout)
        except (TimeoutError, asyncio.CancelledError):
            await agent._cancel_and_join_tasks(tasks)
            raise
        startup_durations.append(loop.time() - start)
        return await await_fetch_tasks(tasks)

    monkeypatch.setattr(agent, "_await_fetch_tasks", _synchronized_await)
    return startup_durations


class _StubSourceRecorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def record_api_response(
        self, invocation: Any, organization_id: Any, *, source_uri: str
    ) -> str:
        return "evidence-api-stub"

    async def record_fetched(
        self,
        invocation: Any,
        organization_id: Any,
        *,
        bibliography: Any = None,
        search_evidence_id: Any = None,
    ) -> dict[str, Any]:
        output = invocation.output or {}
        if not output.get("extracted_text_sha256"):
            return {"status": "no_text", "evidence_id": None}
        eid = f"evidence-ft-{len(self.calls) + 1}"
        self.calls.append(
            {
                "invocation": invocation,
                "bibliography": bibliography,
                "search_evidence_id": search_evidence_id,
                "evidence_id": eid,
            }
        )
        return {"status": "recorded", "evidence_id": eid}


class TestToolClassBudgets:
    def test_config_setting_default_and_catalog_entries(self) -> None:
        assert settings.SOURCE_FETCH_MAX_PER_RUN == 3
        assert TOOL_BUDGET_CLASSES["source.fetch"] == "source_fetch"
        assert TOOL_CLASS_LIMIT_SETTINGS["source_fetch"] == "SOURCE_FETCH_MAX_PER_RUN"

        (entry,) = default_workflow_entries()
        assert TOOL_SOURCE_FETCH in entry.tool_allowlist
        assert ARXIV_PDF_HOST in entry.allowed_outbound_hosts
        assert "doi.org" not in entry.allowed_outbound_hosts

    def test_classes_are_independent_unknown_raises_and_exceeded_stops(self) -> None:
        """Test 20c: independent classes, unknown raises KeyError, exceeded raises BudgetExceededError."""
        budget = ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=10_000,
            max_tool_invocations=5,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=120,
        )
        ledger = BudgetLedger(budget, tool_class_limits={"source_fetch": 1, "other": 2})
        assert ledger.tool_class_counts == {"source_fetch": 0, "other": 0}
        assert ledger.try_charge_tool_class("source_fetch") is True
        assert ledger.try_charge_tool_class("source_fetch") is False
        assert ledger.exceeded is None
        assert ledger.try_charge_tool_class("other") is True
        assert ledger.try_charge_tool_class("other") is True
        assert ledger.try_charge_tool_class("other") is False
        assert ledger.tool_invocations == 0
        assert ledger.tool_class_counts == {"source_fetch": 1, "other": 2}

        with pytest.raises(KeyError):
            ledger.try_charge_tool_class("unknown")

        # Mark ledger exceeded via tool invocations
        for _ in range(5):
            ledger.charge_tool_invocation()
        with pytest.raises(BudgetExceededError):
            ledger.charge_tool_invocation()
        with pytest.raises(BudgetExceededError):
            ledger.try_charge_tool_class("other")

    def test_usage_payload_includes_tool_classes(self) -> None:
        """Test 20e: usage_payload exposes tool_classes from zero and updates with counts."""
        budget = ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=10_000,
            max_tool_invocations=10,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=120,
        )
        ledger = BudgetLedger(budget)
        assert ledger.usage_payload()["tool_classes"] == {
            "source_fetch": 0,
            "doi_lookup": 0,
        }
        assert ledger.try_charge_tool_class("source_fetch") is True
        assert ledger.usage_payload()["tool_classes"] == {
            "source_fetch": 1,
            "doi_lookup": 0,
        }

    @pytest.mark.asyncio
    async def test_tool_name_decides_budget_class_and_invoke_has_no_budget_param(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test 20d: _invoke takes no budget param; TOOL_BUDGET_CLASSES routes tool charges."""
        sig = inspect.signature(MCPIntegration._invoke)
        assert "budget" not in sig.parameters
        assert "budget_class" not in sig.parameters
        assert "tool_class" not in sig.parameters

        pdf_bytes = _make_pdf(["Tool budget class test"])

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        budget = ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=10_000,
            max_tool_invocations=10,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=120,
        )
        ledger = BudgetLedger(
            budget, tool_class_limits={"source_fetch": 2, "custom_class": 1}
        )
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        integration = MCPIntegration(
            mcp_client=_fake_search_client([]),
            enable_fallback=False,
            budget=ledger,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
        )

        # source.fetch charges source_fetch, not tool_invocations
        await integration.fetch_source("https://arxiv.org/pdf/2401.00001")
        assert ledger.tool_class_counts["source_fetch"] == 1
        assert ledger.tool_invocations == 0

        # mcp.academic_search charges tool_invocations
        await integration.search_academic_sources("q")
        assert ledger.tool_invocations == 1
        assert ledger.tool_class_counts["source_fetch"] == 1

        # Patch TOOL_BUDGET_CLASSES to route datetime_info into custom_class
        monkeypatch.setattr(
            budget_module,
            "TOOL_BUDGET_CLASSES",
            {**budget_module.TOOL_BUDGET_CLASSES, "datetime_info": "custom_class"},
        )
        r1 = await integration.get_datetime_info("current")
        assert r1["success"] is True
        assert ledger.tool_class_counts["custom_class"] == 1
        assert ledger.tool_invocations == 1

        # Second call exceeds custom_class limit (1) and is refused before boundary
        r2 = await integration.get_datetime_info("current")
        assert r2["success"] is False
        assert r2["tool_outcome"] == "skipped_cap"
        assert ledger.tool_class_counts["custom_class"] == 1


class TestLiteratureWorkerFullTextFetch:
    @pytest.mark.asyncio
    async def test_cap_order_dedup_and_zero_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test 13: cap=3 fetches first 3 distinct arXiv IDs; /abs and /pdf dedup; cap=0 skips all."""
        pdf_bytes = _make_pdf(["Paper full text content"])
        fetched_urls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            fetched_urls.append(req.source_uri)
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        sources = [
            _make_source(1, url="https://arxiv.org/abs/2401.00001", provider_id="a1"),
            _make_source(
                2, url="https://arxiv.org/pdf/2401.00001.pdf", provider_id="a2"
            ),
            _make_source(
                3, url="https://export.arxiv.org/abs/2401.00002", provider_id="a3"
            ),
            _make_source(4, url="https://arxiv.org/abs/2401.00003", provider_id="a4"),
            _make_source(5, url="https://arxiv.org/abs/2401.00004", provider_id="a5"),
            _make_source(6, url="https://arxiv.org/abs/2401.00005", provider_id="a6"),
        ]
        recorder = _StubSourceRecorder()
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=recorder,
        )
        agent = _make_lit_agent(integration)
        task = AgentTask(
            id="lit-cap",
            agent_type="literature_review",
            input_data={"query": "quantum optimization"},
        )
        result = await agent.execute(task)
        assert result.status == "success"
        full_text = result.output["full_text"]
        assert len(full_text) == 6
        assert len(fetched_urls) == 3
        # Entries 0 and 1 share arXiv id 2401.00001 -> same evidence_id from 1 fetch!
        assert full_text[0]["status"] == "acquired"
        assert full_text[1]["status"] == "acquired"
        assert full_text[0]["evidence_id"] == full_text[1]["evidence_id"]
        assert full_text[2]["status"] == "acquired"
        assert full_text[3]["status"] == "acquired"
        assert full_text[4]["status"] == "skipped_cap"
        assert "evidence_id" not in full_text[4]
        assert full_text[5]["status"] == "skipped_cap"

        # Setting at 0 -> zero fetcher calls, all skipped_cap
        fetched_urls.clear()
        monkeypatch.setattr(settings, "SOURCE_FETCH_MAX_PER_RUN", 0)
        integration2 = MCPIntegration(
            mcp_client=_fake_search_client(sources[:3]),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=recorder,
        )
        agent2 = _make_lit_agent(integration2)
        result2 = await agent2.execute(
            AgentTask(
                id="lit-cap-zero",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result2.status == "success"
        assert fetched_urls == []
        assert all(e["status"] == "skipped_cap" for e in result2.output["full_text"])

    @pytest.mark.asyncio
    async def test_prompt_entries_join_sources_by_ref_after_reordering(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test 13a: each prompt entry fetches the URL of the source matching its ref, not by index."""
        monkeypatch.setattr(settings, "SOURCE_FETCH_MAX_PER_RUN", 1)
        pdf_bytes = _make_pdf(["Joined paper text"])
        fetched_urls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            fetched_urls.append(req.source_uri)
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        # Source 0 has low query relevance; Source 1 matches the exact query terms so the real selector ranks it first!
        sources = [
            _make_source(
                1,
                url="https://arxiv.org/abs/2401.11111",
                title="Unrelated Cooking Recipes",
                abstract="Boiling pasta and baking sourdough bread.",
                provider_id="low-rank",
            ),
            _make_source(
                2,
                url="https://arxiv.org/abs/2401.99999",
                title="Quantum Entanglement Spectroscopy",
                abstract="Quantum entanglement spectroscopy measures phase coherence directly.",
                provider_id="high-rank",
            ),
        ]
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        agent = _make_lit_agent(integration)

        # Also prove the selector itself builds prompt_entries whose refs match eligible_sources
        orig_select = agent._select_bounded_sources
        captured_selection: list[Any] = []

        def _capture_select(*args: Any, **kwargs: Any) -> Any:
            sel = orig_select(*args, **kwargs)
            # Reorder eligible_sources differently from prompt_entries to prove join-by-ref
            from dataclasses import replace

            reordered = replace(
                sel, eligible_sources=list(reversed(sel.eligible_sources))
            )
            captured_selection.append(reordered)
            return reordered

        agent._select_bounded_sources = _capture_select  # type: ignore[method-assign]

        result = await agent.execute(
            AgentTask(
                id="lit-join",
                agent_type="literature_review",
                input_data={"query": "quantum entanglement spectroscopy"},
            )
        )
        assert result.status == "success"
        sel = captured_selection[0]
        # Item 11 (13a): every prompt entry's ref matches exactly one eligible source
        for entry in sel.prompt_entries:
            matches = [s for s in sel.eligible_sources if s["ref"] == entry.ref]
            assert len(matches) == 1
        assert sel.prompt_entries[0].ref != sel.eligible_sources[0]["ref"]
        # The first prompt entry is the high-ranked 2401.99999 paper!
        assert fetched_urls == ["https://arxiv.org/pdf/2401.99999"]

        # Item 11 (13a): missing ref and duplicated ref read failed with zero fetcher calls
        fetched_urls.clear()
        from dataclasses import replace

        from src.core.acquisition.search_result import BoundedSelectionResult

        dup_source = sel.eligible_sources[0]
        bad_selection = BoundedSelectionResult(
            eligible_sources=[dup_source, dict(dup_source)],
            prompt_entries=[
                replace(sel.prompt_entries[0], ref="ref-does-not-exist"),
                replace(sel.prompt_entries[1], ref=dup_source["ref"]),
            ],
            rendered_sources=sel.rendered_sources,
            diagnostics=sel.diagnostics,
        )
        bad_full_text = await agent._fetch_full_text_sources(
            bad_selection,
            AgentTask(
                id="lit-join-bad",
                agent_type="literature_review",
                input_data={"query": "quantum entanglement spectroscopy"},
            ),
        )
        assert fetched_urls == []
        assert [e["status"] for e in bad_full_text] == ["failed", "failed"]

    @pytest.mark.asyncio
    async def test_committed_ids_survive_failed_analysis(self, tmp_path: Path) -> None:
        """Test 13b / Sol #4: when analysis fails after fetching, failed result keeps acquired full_text entries whose IDs resolve to committed evidence rows."""
        import uuid

        from sqlalchemy import select
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.agents.tools.mediation import build_tool_boundary
        from src.core.acquisition.resolution import resolve
        from src.core.acquisition.search_evidence import SearchEvidenceRecorder
        from src.core.acquisition.sources import SourceType
        from src.models.db.artifact import AgentArtifact
        from src.models.db.base import Base
        from src.models.db.evidence import AgentEvidence
        from src.repositories.capability_repository import CapabilityRepository
        from src.repositories.evidence_repository import EvidenceRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        pdf_bytes = _make_pdf(["Committed full text"])

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        org_id = uuid.UUID("00000000-0000-0000-0000-00000000013b")
        run_id = "run-lit-fail-analysis"
        task_id = "lit-fail-analysis"
        attempt_id = "attempt-lit-fail-analysis"
        grants = _issued_research_grants(run_id=run_id, task_id=task_id)

        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'failed_analysis.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=run_id,
                    task_id=task_id,
                    attempt_id=attempt_id,
                )
                cap_repo = CapabilityRepository(session)
                for grant in grants:
                    await cap_repo.create_grant(grant, organization_id=org_id)
                await session.commit()

            store = FilesystemSnapshotStore(root=tmp_path / "snaps")
            audit_store = SessionToolAuditStore(session_factory)
            recorder = SearchEvidenceRecorder(
                session_factory=session_factory, store=store
            )
            sources = [_make_source(1, url="https://arxiv.org/abs/2401.00011")]
            integration = MCPIntegration(
                mcp_client=_fake_search_client(sources),
                enable_fallback=False,
                identity=ToolCallIdentity(
                    run_id=run_id,
                    task_id=task_id,
                    attempt_id=attempt_id,
                    organization_id=str(org_id),
                ),
                boundary=build_tool_boundary(audit_store=audit_store),
                grants=grants,
                evidence_recorder=recorder,
                source_recorder=recorder,
                snapshot_store=store,
                source_fetcher=stub_fetcher,
            )
            agent = _make_lit_agent(integration, fail_analysis=True)
            result = await agent.execute(
                AgentTask(
                    id=task_id,
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                )
            )
            assert result.status == "failed"
            assert result.output["error_code"] == "ANALYSIS_FAILED"
            assert len(result.output["full_text"]) == 1
            ft_entry = result.output["full_text"][0]
            assert ft_entry["status"] == "acquired"
            evidence_id = ft_entry["evidence_id"]
            search_evidence_id = ft_entry["search_evidence_id"]
            assert isinstance(evidence_id, str) and evidence_id.startswith("evidence-")
            assert isinstance(
                search_evidence_id, str
            ) and search_evidence_id.startswith("evidence-")

            # Resolve both returned IDs against committed rows in a fresh session.
            async with session_factory() as session:
                ev_repo = EvidenceRepository(session)
                committed_ft = await ev_repo.get_evidence(
                    evidence_id, organization_id=str(org_id)
                )
                assert committed_ft is not None
                assert committed_ft.evidence_id == evidence_id
                assert committed_ft.run_id == run_id
                assert committed_ft.task_id == task_id
                assert committed_ft.source_type == SourceType.ACADEMIC_PAPER.value
                assert committed_ft.producer_kind == "system"

                committed_search = await ev_repo.get_evidence(
                    search_evidence_id, organization_id=str(org_id)
                )
                assert committed_search is not None
                assert committed_search.evidence_id == search_evidence_id

                text_artifact = (
                    await session.execute(
                        select(AgentArtifact).where(
                            AgentArtifact.artifact_id
                            == committed_ft.snapshot_artifact_id
                        )
                    )
                ).scalar_one()
                assert text_artifact.kind == "extracted_text"
                assert (
                    text_artifact.metadata_["search_evidence_id"] == search_evidence_id
                )
                stored_bytes = store.get(text_artifact.storage_uri)
                assert b"Committed full text" in resolve(
                    committed_ft.locator, stored_bytes
                )

                ev_row = (
                    await session.execute(
                        select(AgentEvidence).where(
                            AgentEvidence.evidence_id == evidence_id
                        )
                    )
                ).scalar_one()
                assert ev_row.evidence_id == evidence_id
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_eligibility_skips_non_arxiv_and_malformed_urls(
        self, tmp_path: Path
    ) -> None:
        """Test 14: PubMed, DOI, publisher, and malformed arXiv URLs are skipped with zero fetcher calls."""
        calls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            calls.append(req.source_uri)
            return FetchedSource(
                content=b"%PDF-1.4",
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        sources = [
            _make_source(
                1, url="https://pubmed.ncbi.nlm.nih.gov/38123456/", source="pubmed"
            ),
            _make_source(
                2, url="https://doi.org/10.1038/s41586-024-00001-x", source="crossref"
            ),
            _make_source(
                3,
                url="https://www.nature.com/articles/s41586-024-00001-x",
                source="web",
            ),
            _make_source(
                4, url="https://arxiv.org/abs/not-an-arxiv-id", source="arxiv"
            ),
            _make_source(
                5,
                url="https://arxiv.org/abs/2401.00001/../../etc/passwd",
                source="arxiv",
            ),
        ]
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=FilesystemSnapshotStore(root=tmp_path / "snaps"),
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        agent = _make_lit_agent(integration)
        result = await agent.execute(
            AgentTask(
                id="lit-elig",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result.status == "success"
        assert calls == []
        assert [e["status"] for e in result.output["full_text"]] == [
            "skipped_not_open_access"
        ] * 5

    @pytest.mark.asyncio
    async def test_malformed_url_port_brackets_and_non_ascii_digits_do_not_fail_task(
        self, tmp_path: Path
    ) -> None:
        """Item 2: malformed port, bad IPv6 bracket, and non-ASCII digits skip cleanly while valid arXiv fetches."""
        pdf_bytes = _make_pdf(["Valid arXiv paper text"])
        fetched_urls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            fetched_urls.append(req.source_uri)
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        sources = [
            _make_source(
                1, url="https://arxiv.org:99999/abs/2401.00055", provider_id="bad-port"
            ),
            _make_source(2, url="https://[arxiv.org/abs/x", provider_id="bad-bracket"),
            _make_source(
                3,
                url="https://arxiv.org/abs/\u0662\u0664\u0660\u0661.00055",
                provider_id="arabic-digits",
            ),
            _make_source(
                4, url="https://arxiv.org/abs/2401.00055", provider_id="valid-arxiv"
            ),
        ]
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=FilesystemSnapshotStore(root=tmp_path / "snaps"),
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        agent = _make_lit_agent(integration)
        result = await agent.execute(
            AgentTask(
                id="lit-bad-urls",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result.status == "success"
        assert fetched_urls == ["https://arxiv.org/pdf/2401.00055"]
        assert [e["status"] for e in result.output["full_text"]] == [
            "skipped_not_open_access",
            "skipped_not_open_access",
            "skipped_not_open_access",
            "acquired",
        ]

    @pytest.mark.asyncio
    async def test_malformed_arxiv_components_do_not_consume_capped_fetch_slot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Astra review: invalid arXiv month/sequence/version components skip before planning under cap=1."""
        monkeypatch.setattr(settings, "SOURCE_FETCH_MAX_PER_RUN", 1)
        pdf_bytes = _make_pdf(["Valid arXiv component paper"])
        fetched_urls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            fetched_urls.append(req.source_uri)
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        invalid_then_valid = [
            _make_source(
                1, url="https://arxiv.org/abs/2499.00001", provider_id="bad-month-99"
            ),
            _make_source(
                2, url="https://arxiv.org/abs/2400.00001", provider_id="bad-month-00"
            ),
            _make_source(
                3, url="https://arxiv.org/abs/2413.00001", provider_id="bad-month-13"
            ),
            _make_source(
                4, url="https://arxiv.org/abs/2401.00001v0", provider_id="bad-ver-0"
            ),
            _make_source(
                5, url="https://arxiv.org/abs/2401.00001v01", provider_id="bad-ver-01"
            ),
            _make_source(
                6, url="https://arxiv.org/abs/2401.00000", provider_id="bad-seq-0"
            ),
            _make_source(
                7,
                url="https://arxiv.org/abs/hep-th/9999001",
                provider_id="old-bad-month",
            ),
            _make_source(
                8,
                url="https://arxiv.org/abs/hep-th/9901001v0",
                provider_id="old-bad-ver",
            ),
            _make_source(
                9,
                url="https://arxiv.org/abs/hep-th/9901000",
                provider_id="old-bad-seq",
            ),
            _make_source(
                10,
                url="https://arxiv.org/abs/2401.00042v1",
                provider_id="valid-new-style",
            ),
        ]
        store = FilesystemSnapshotStore(root=tmp_path / "snaps-arxiv-components")
        integration = MCPIntegration(
            mcp_client=_fake_search_client(invalid_then_valid),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        result = await _make_lit_agent(integration).execute(
            AgentTask(
                id="lit-arxiv-components-new",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result.status == "success"
        assert fetched_urls == ["https://arxiv.org/pdf/2401.00042v1"]
        assert [e["status"] for e in result.output["full_text"]] == [
            "skipped_not_open_access",
        ] * 9 + ["acquired"]

        # Valid old-style arXiv IDs still pass while malformed archive names are skipped before cap=1.
        fetched_urls.clear()
        old_style_sources = [
            _make_source(
                1, url="https://arxiv.org/abs/---/9901001", provider_id="bad-archive-1"
            ),
            _make_source(
                2, url="https://arxiv.org/abs/-cs/9901001", provider_id="bad-archive-2"
            ),
            _make_source(
                3,
                url="https://arxiv.org/abs/hep-th/9901001v2",
                provider_id="valid-old-style",
            ),
        ]
        integration_old = MCPIntegration(
            mcp_client=_fake_search_client(old_style_sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        result_old = await _make_lit_agent(integration_old).execute(
            AgentTask(
                id="lit-arxiv-components-old",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result_old.status == "success"
        assert fetched_urls == ["https://arxiv.org/pdf/hep-th/9901001v2"]
        assert [e["status"] for e in result_old.output["full_text"]] == [
            "skipped_not_open_access",
            "skipped_not_open_access",
            "acquired",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("invalid_id", "valid_id"),
        [
            ("1412.00001", "1412.0001"),
            ("1501.0001", "1501.00001"),
        ],
    )
    async def test_arxiv_sequence_width_transition_does_not_consume_capped_fetch_slot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        invalid_id: str,
        valid_id: str,
    ) -> None:
        """New-style arXiv IDs use 4 sequence digits before Jan 2015 and 5 from Jan 2015 onward."""
        monkeypatch.setattr(settings, "SOURCE_FETCH_MAX_PER_RUN", 1)
        pdf_bytes = _make_pdf([f"Valid arXiv paper {valid_id}"])
        fetched_urls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            fetched_urls.append(req.source_uri)
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        sources = [
            _make_source(
                1,
                url=f"https://arxiv.org/abs/{invalid_id}",
                provider_id=f"invalid-{invalid_id}",
            ),
            _make_source(
                2,
                url=f"https://arxiv.org/abs/{valid_id}",
                provider_id=f"valid-{valid_id}",
            ),
        ]
        store = FilesystemSnapshotStore(root=tmp_path / f"snaps-{valid_id}")
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        result = await _make_lit_agent(integration).execute(
            AgentTask(
                id=f"lit-arxiv-width-{valid_id}",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result.status == "success"
        assert fetched_urls == [f"https://arxiv.org/pdf/{valid_id}"]
        assert [e["status"] for e in result.output["full_text"]] == [
            "skipped_not_open_access",
            "acquired",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("invalid_id", "valid_id"),
        [
            ("0703.0001", "0704.0001"),
            ("0612.0001", "0704.0001"),
            ("hep-th/0704001", "0704.0001"),
            ("0703.0001", "hep-th/0703001"),
            ("hep-th/0704001", "hep-th/0703001"),
            ("hep-th/9107001", "hep-th/9108001"),
            ("hep-th/0801001", "hep-th/0001001"),
        ],
    )
    async def test_arxiv_april_2007_format_transition_does_not_consume_capped_fetch_slot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        invalid_id: str,
        valid_id: str,
    ) -> None:
        """Archive-prefixed IDs ran Aug 1991-Mar 2007; numeric IDs started Apr 2007."""
        monkeypatch.setattr(settings, "SOURCE_FETCH_MAX_PER_RUN", 1)
        pdf_bytes = _make_pdf([f"Valid arXiv paper {valid_id}"])
        fetched_urls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            fetched_urls.append(req.source_uri)
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        sources = [
            _make_source(
                1,
                url=f"https://arxiv.org/abs/{invalid_id}",
                provider_id=f"invalid-{invalid_id}",
            ),
            _make_source(
                2,
                url=f"https://arxiv.org/abs/{valid_id}",
                provider_id=f"valid-{valid_id}",
            ),
        ]
        safe_slug = f"{invalid_id}-{valid_id}".replace("/", "_")
        store = FilesystemSnapshotStore(root=tmp_path / f"snaps-{safe_slug}")
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        result = await _make_lit_agent(integration).execute(
            AgentTask(
                id=f"lit-arxiv-transition-{safe_slug}",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result.status == "success"
        assert fetched_urls == [f"https://arxiv.org/pdf/{valid_id}"]
        assert [e["status"] for e in result.output["full_text"]] == [
            "skipped_not_open_access",
            "acquired",
        ]

    @pytest.mark.asyncio
    async def test_non_analysis_failure_after_fetch_preserves_full_text_ids(
        self, tmp_path: Path
    ) -> None:
        """Item 3: schema validation failure after fetching still returns committed full_text entries."""
        pdf_bytes = _make_pdf(["Committed text before schema error"])

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        sources = [_make_source(1, url="https://arxiv.org/abs/2401.00012")]
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=FilesystemSnapshotStore(root=tmp_path / "snaps"),
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        agent = LiteratureReviewAgent(config={"mcp_integration": integration})

        async def _bad_shape_analysis(
            *_args: Any, **_kwargs: Any
        ) -> tuple[dict[str, Any], Any]:
            return {"key_findings": 5}, None

        agent._analyze_literature_with_prompt = _bad_shape_analysis  # type: ignore[method-assign]
        result = await agent.execute(
            AgentTask(
                id="lit-schema-err",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result.status == "failed"
        assert len(result.output["full_text"]) == 1
        assert result.output["full_text"][0]["status"] == "acquired"
        assert result.output["full_text"][0]["evidence_id"] == "evidence-ft-1"

    @pytest.mark.asyncio
    async def test_authority_without_source_fetch_denies_and_preserves_output(
        self, tmp_path: Path
    ) -> None:
        """Test 15 & 20b: authority without source.fetch marks entries denied, zero fetcher calls, counts source_fetch."""
        calls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            calls.append(req.source_uri)
            return FetchedSource(
                content=_make_pdf(["never"]),
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        sources = [
            _make_source(1, url="https://arxiv.org/abs/2401.00001"),
            _make_source(2, url="https://arxiv.org/abs/2401.00002"),
            _make_source(3, url="https://arxiv.org/abs/2401.00003"),
        ]
        grants = _issued_research_grants(include_fetch=False)
        (entry,) = default_workflow_entries()
        ledger = BudgetLedger(entry.budget_ceiling)

        def _deterministic_boundary() -> Any:
            import contextvars

            from src.agents.tools.mediation import (
                InMemoryToolAuditStore,
                NullEventPublisher,
                decide_without_approver,
            )
            from src.core.tools.boundary import ToolBoundary
            from src.core.tools.secrets import NullSecretProvider

            current_tool: contextvars.ContextVar[str] = contextvars.ContextVar(
                "current_tool", default="unknown"
            )
            counters: dict[str, int] = {}

            def _next_id() -> str:
                tool = current_tool.get()
                counters[tool] = counters.get(tool, 0) + 1
                return f"det-{tool}-{counters[tool]}"

            boundary = ToolBoundary(
                secret_provider=NullSecretProvider(),
                audit_store=InMemoryToolAuditStore(),
                event_publisher=NullEventPublisher(),
                clock=lambda: datetime.now(UTC),
                decide=decide_without_approver,
                id_factory=_next_id,
            )
            orig_invoke = boundary.invoke

            async def _invoke(*args: Any, **kwargs: Any) -> Any:
                tool_name = str(
                    kwargs.get("tool_name") or (args[0] if args else "unknown")
                )
                token = current_tool.set(tool_name)
                try:
                    return await orig_invoke(*args, **kwargs)
                finally:
                    current_tool.reset(token)

            boundary.invoke = _invoke  # type: ignore[method-assign]
            return boundary

        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            identity=ToolCallIdentity("run-lit-1", "task-lit-1", "att-1", None),
            boundary=_deterministic_boundary(),
            grants=grants,
            budget=ledger,
            snapshot_store=FilesystemSnapshotStore(root=tmp_path / "snaps"),
            source_fetcher=stub_fetcher,
        )
        agent = _make_lit_agent(integration)
        result = await agent.execute(
            AgentTask(
                id="task-lit-1",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
                context={
                    "run_id": "run-lit-1",
                    "task_id": "task-lit-1",
                    "attempt_id": "att-1",
                },
            )
        )
        assert result.status == "success"
        assert calls == []
        assert [e["status"] for e in result.output["full_text"]] == ["denied"] * 3
        # Test 20b: denied fetches still charge source_fetch, not tool_invocations
        assert ledger.tool_class_counts["source_fetch"] == 3
        assert ledger.tool_invocations == 2  # search + format_citations

        # Full output minus only full_text equals the cap-0 output,
        # including the deterministic tool_invocation_id on the citation call
        orig_cap = settings.SOURCE_FETCH_MAX_PER_RUN
        settings.SOURCE_FETCH_MAX_PER_RUN = 0
        try:
            integration_cap0 = MCPIntegration(
                mcp_client=_fake_search_client(sources),
                enable_fallback=False,
                identity=ToolCallIdentity("run-lit-1", "task-lit-1", "att-1", None),
                boundary=_deterministic_boundary(),
                grants=_issued_research_grants(include_fetch=True),
                budget=BudgetLedger(entry.budget_ceiling),
                snapshot_store=FilesystemSnapshotStore(root=tmp_path / "snaps-cap0"),
                source_fetcher=stub_fetcher,
            )
            result_cap0 = await _make_lit_agent(integration_cap0).execute(
                AgentTask(
                    id="task-lit-1",
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                    context={
                        "run_id": "run-lit-1",
                        "task_id": "task-lit-1",
                        "attempt_id": "att-1",
                    },
                )
            )
        finally:
            settings.SOURCE_FETCH_MAX_PER_RUN = orig_cap

        assert {k: v for k, v in result.output.items() if k != "full_text"} == {
            k: v for k, v in result_cap0.output.items() if k != "full_text"
        }
        assert (
            result.output["formatted_citations"]["tool_invocation_id"]
            == "det-mcp.format_citations-1"
        )

    @pytest.mark.asyncio
    async def test_redirects_and_non_pdf_and_empty_pdf_with_real_fetcher(
        self, tmp_path: Path
    ) -> None:
        """Test 16 & 17: real HardenedHttpFetcher over MockTransport with fake DNS."""
        valid_pdf = _make_pdf(["Redirected paper content"])
        blank_pdf = _make_pdf([""])
        requested_hosts: list[str] = []

        def handler(req: httpx.Request) -> httpx.Response:
            requested_hosts.append(req.url.host)
            if req.url.host == "arxiv.org" and req.url.path == "/pdf/2401.00001":
                return httpx.Response(
                    302, headers={"Location": "https://doi.org/10.1234/blocked"}
                )
            if req.url.host == "arxiv.org" and req.url.path == "/pdf/2401.00002":
                return httpx.Response(
                    302,
                    headers={"Location": "https://export.arxiv.org/pdf/2401.00002.pdf"},
                )
            if (
                req.url.host == "export.arxiv.org"
                and req.url.path == "/pdf/2401.00002.pdf"
            ):
                return httpx.Response(
                    200, content=valid_pdf, headers={"content-type": "application/pdf"}
                )
            if req.url.host == "arxiv.org" and req.url.path == "/pdf/2401.00003":
                return httpx.Response(
                    200,
                    content=b"<html><body>Not a PDF</body></html>",
                    headers={"content-type": "text/html"},
                )
            if req.url.host == "arxiv.org" and req.url.path == "/pdf/2401.00004":
                return httpx.Response(
                    200, content=blank_pdf, headers={"content-type": "application/pdf"}
                )
            return httpx.Response(404)

        fetcher = HardenedHttpFetcher(
            declared_hosts=SOURCE_FETCH_OUTBOUND_HOSTS,
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            dns_resolver=_static_dns(
                {
                    "arxiv.org": [PUBLIC_IP],
                    "export.arxiv.org": [PUBLIC_IP],
                    "doi.org": [PUBLIC_IP],
                }
            ),
        )
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        recorder = _StubSourceRecorder()
        grants = _issued_research_grants(include_fetch=True)
        sources = [
            _make_source(1, url="https://arxiv.org/abs/2401.00001"),
            _make_source(2, url="https://arxiv.org/abs/2401.00002"),
            _make_source(3, url="https://arxiv.org/abs/2401.00003"),
            _make_source(4, url="https://arxiv.org/abs/2401.00004"),
        ]
        # Raise cap to 4 in this test to exercise all 4 cases in one run
        budget = ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=10_000,
            max_tool_invocations=10,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=120,
        )
        ledger = BudgetLedger(budget, tool_class_limits={"source_fetch": 4})
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            identity=ToolCallIdentity("run-lit-1", "task-lit-1", "att-1", None),
            grants=grants,
            budget=ledger,
            snapshot_store=store,
            source_fetcher=fetcher,
            source_recorder=recorder,
        )
        agent = _make_lit_agent(integration)
        # Override setting for this test so worker attempts all 4
        orig_cap = settings.SOURCE_FETCH_MAX_PER_RUN
        settings.SOURCE_FETCH_MAX_PER_RUN = 4
        try:
            result = await agent.execute(
                AgentTask(
                    id="task-lit-1",
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                    context={
                        "run_id": "run-lit-1",
                        "task_id": "task-lit-1",
                        "attempt_id": "att-1",
                    },
                )
            )
        finally:
            settings.SOURCE_FETCH_MAX_PER_RUN = orig_cap

        assert result.status == "success"
        by_status = [e["status"] for e in result.output["full_text"]]
        assert by_status == ["failed", "acquired", "fetched_no_text", "failed"]
        # Item 7: doi.org was never contacted — the redirect was blocked before request
        assert "doi.org" not in requested_hosts
        assert "export.arxiv.org" in requested_hosts
        # Only the valid redirected PDF recorded an evidence row
        assert len(recorder.calls) == 1

    @pytest.mark.asyncio
    async def test_fetched_text_stays_out_of_prompt_and_not_durable_status(
        self, tmp_path: Path
    ) -> None:
        """Item 1 (Test 18 & 21): real analysis method runs; marker is in snapshot store, absent from prompt and worker output."""
        import json

        marker = "UNIQUE-FULLTEXT-MARKER-424242"
        pdf_bytes = _make_pdf([f"Full text body containing {marker} only."])

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        sources = [_make_source(1, url="https://arxiv.org/abs/2401.00055")]
        captured_prompts: list[str] = []
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            # No source_recorder -> non-durable direct call (Test 21)
        )
        # Keep the production _analyze_literature_with_prompt and tracked prompt binding; stub only _send_with_routing
        agent = LiteratureReviewAgent(config={"mcp_integration": integration})

        async def _fake_send(prompt: str, task: AgentTask) -> tuple[str | None, float]:
            captured_prompts.append(prompt)
            refs = [
                line.split("Ref:", 1)[1].strip()
                for line in prompt.splitlines()
                if line.startswith("Ref:")
            ]
            return (
                json.dumps(
                    {
                        "literature_analysis": {
                            "key_findings": [
                                {"finding": "Finding 1", "refs": refs[:1]}
                            ],
                            "research_gaps": ["Gap 1"],
                            "methodologies_used": ["Method 1"],
                            "quality_assessment": "Solid",
                        }
                    }
                ),
                0.9,
            )

        agent._send_with_routing = _fake_send  # type: ignore[method-assign]
        result = await agent.execute(
            AgentTask(
                id="lit-no-prompt-leak",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result.status == "success"
        assert result.output["full_text"][0]["status"] == "fetched_not_recorded"
        assert "evidence_id" not in result.output["full_text"][0]
        # Prove the marker IS in the snapshot store and ABSENT from every prompt and worker output
        stored_files = list((tmp_path / "snaps").rglob("*"))
        assert any(
            p.is_file() and marker.encode("utf-8") in p.read_bytes()
            for p in stored_files
        )
        assert captured_prompts
        assert all(marker not in prompt for prompt in captured_prompts)
        serialized_output = json.dumps(result.output, sort_keys=True, default=str)
        assert marker not in serialized_output

    @pytest.mark.asyncio
    async def test_failure_isolation_budget_exceeded_and_cancellation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Item 8 (Test 19): raising fetcher isolated; budget stops before analysis/tools; outer cancel cancels fetch; deadline drops slow fetch."""
        import src.agents.literature_review_agent as lit_module

        async def raising_fetcher(
            _req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            raise RuntimeError("upstream socket reset")

        sources = [_make_source(1, url="https://arxiv.org/abs/2401.00077")]
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=raising_fetcher,
        )
        agent = _make_lit_agent(integration)
        result = await agent.execute(
            AgentTask(
                id="lit-fail-iso",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert result.status == "success"
        assert result.output["full_text"][0]["status"] == "failed"

        # Exceeded ledger propagates BudgetExceededError BEFORE analysis or later tools run
        budget = ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=10_000,
            max_tool_invocations=1,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=120,
        )
        ledger = BudgetLedger(budget)
        exc_client = _fake_search_client(sources)
        integration_exc = MCPIntegration(
            mcp_client=exc_client,
            enable_fallback=False,
            budget=ledger,
            snapshot_store=store,
            source_fetcher=raising_fetcher,
        )
        orig_search = integration_exc.search_academic_sources

        async def _search_then_exceed(*args: Any, **kwargs: Any) -> dict[str, Any]:
            res = await orig_search(*args, **kwargs)
            with contextlib.suppress(BudgetExceededError):
                ledger.charge_tool_invocation()
            return res

        integration_exc.search_academic_sources = _search_then_exceed  # type: ignore[method-assign]
        cite_spy = AsyncMock(wraps=integration_exc.format_citations)
        integration_exc.format_citations = cite_spy  # type: ignore[method-assign]
        agent_exc = LiteratureReviewAgent(config={"mcp_integration": integration_exc})
        analysis_called = False

        async def _track_analysis(
            *_args: Any, **kwargs: Any
        ) -> tuple[dict[str, Any], Any]:
            nonlocal analysis_called
            analysis_called = True
            sel = kwargs.get("selection")
            refs = [sel.prompt_entries[0].ref] if sel and sel.prompt_entries else []
            return (
                {
                    "key_findings": [{"finding": "F", "refs": refs}],
                    "research_gaps": ["G"],
                    "methodologies_used": ["M"],
                    "quality_assessment": "Q",
                },
                None,
            )

        agent_exc._analyze_literature_with_prompt = _track_analysis  # type: ignore[method-assign]
        with pytest.raises(BudgetExceededError):
            await agent_exc.execute(
                AgentTask(
                    id="lit-budget-exc",
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                )
            )
        assert not analysis_called
        cite_spy.assert_not_called()
        exc_client.format_citations.assert_not_called()

        # Fetcher-raised cancellation propagates instead of degrading to failed
        async def cancelling_fetcher(
            _req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            raise asyncio.CancelledError

        integration_child_cancel = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=cancelling_fetcher,
        )
        agent_child_cancel = _make_lit_agent(integration_child_cancel)
        with pytest.raises(asyncio.CancelledError):
            await agent_child_cancel.execute(
                AgentTask(
                    id="lit-cancel-child",
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                )
            )

        # Outer cancellation cancels in-flight fetch tasks and propagates CancelledError
        started = asyncio.Event()
        never_set = asyncio.Event()
        fetch_cancelled = asyncio.Event()

        async def blocking_fetcher(
            _req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            started.set()
            try:
                await never_set.wait()
            except asyncio.CancelledError:
                fetch_cancelled.set()
                raise
            raise AssertionError("unreachable")

        integration_cancel = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=blocking_fetcher,
        )
        agent_cancel = _make_lit_agent(integration_cancel)
        exec_task = asyncio.create_task(
            agent_cancel.execute(
                AgentTask(
                    id="lit-cancel-outer",
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                )
            )
        )
        await started.wait()
        exec_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await exec_task
        assert fetch_cancelled.is_set()

        # Shared fetch deadline: blocked fetch reads failed, fast fetch reads acquired, task succeeds
        monkeypatch.setattr(lit_module, "_FULL_TEXT_FETCH_TIMEOUT_SECONDS", 2.0)
        fast_pdf = _make_pdf(["Fast paper text"])
        slow_gate = asyncio.Event()

        async def mixed_speed_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            if req.source_uri.endswith("/2401.00081"):
                await slow_gate.wait()
            return FetchedSource(
                content=fast_pdf,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        two_sources = [
            _make_source(1, url="https://arxiv.org/abs/2401.00081", provider_id="slow"),
            _make_source(2, url="https://arxiv.org/abs/2401.00082", provider_id="fast"),
        ]
        integration_deadline = MCPIntegration(
            mcp_client=_fake_search_client(two_sources),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=mixed_speed_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        res_deadline = await _make_lit_agent(integration_deadline).execute(
            AgentTask(
                id="lit-deadline",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert res_deadline.status == "success"
        assert [e["status"] for e in res_deadline.output["full_text"]] == [
            "failed",
            "acquired",
        ]
        assert "evidence_id" not in res_deadline.output["full_text"][0]
        assert res_deadline.output["full_text"][1]["evidence_id"] == "evidence-ft-1"

    @pytest.mark.asyncio
    async def test_separate_budgets_and_per_run_fetch_cap_across_tasks(
        self, tmp_path: Path
    ) -> None:
        """Test 20 & 20a: full task uses 2 tool_invocations + 3 source_fetch; cap is per run across tasks."""
        pdf_bytes = _make_pdf(["Budgeted paper"])
        fetched_urls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            fetched_urls.append(req.source_uri)
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        (entry,) = default_workflow_entries()
        ledger = BudgetLedger(entry.budget_ceiling)
        sources_3 = [
            _make_source(1, url="https://arxiv.org/abs/2401.00001"),
            _make_source(2, url="https://arxiv.org/abs/2401.00002"),
            _make_source(3, url="https://arxiv.org/abs/2401.00003"),
        ]
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources_3),
            enable_fallback=False,
            budget=ledger,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        agent = _make_lit_agent(integration)
        res = await agent.execute(
            AgentTask(
                id="lit-sep-budget",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert res.status == "success"
        assert ledger.tool_invocations == 2
        assert ledger.tool_class_counts == {"source_fetch": 3, "doi_lookup": 0}

        # Test 20a: Two tasks of one run sharing one ledger (cap=3): 2 + 2 -> 4th is skipped_cap
        fetched_urls.clear()
        shared_ledger = BudgetLedger(entry.budget_ceiling)
        task1_sources = [
            _make_source(1, url="https://arxiv.org/abs/2402.00001"),
            _make_source(2, url="https://arxiv.org/abs/2402.00002"),
        ]
        task2_sources = [
            _make_source(3, url="https://arxiv.org/abs/2402.00003"),
            _make_source(4, url="https://arxiv.org/abs/2402.00004"),
        ]
        int1 = MCPIntegration(
            mcp_client=_fake_search_client(task1_sources),
            enable_fallback=False,
            budget=shared_ledger,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        int2 = MCPIntegration(
            mcp_client=_fake_search_client(task2_sources),
            enable_fallback=False,
            budget=shared_ledger,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_StubSourceRecorder(),
        )
        r1 = await _make_lit_agent(int1).execute(
            AgentTask(
                id="run-task-1",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        r2 = await _make_lit_agent(int2).execute(
            AgentTask(
                id="run-task-2",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
            )
        )
        assert r1.status == "success"
        assert r2.status == "success"
        assert len(fetched_urls) == 3
        statuses2 = [e["status"] for e in r2.output["full_text"]]
        assert statuses2.count("acquired") == 1
        assert statuses2.count("skipped_cap") == 1
        assert shared_ledger.exceeded is None
        assert shared_ledger.tool_class_counts == {"source_fetch": 3, "doi_lookup": 0}

    @pytest.mark.asyncio
    async def test_cache_enabled_literature_worker_never_crosses_evidence_scopes(
        self, tmp_path: Path
    ) -> None:
        """Finding 2: cache-enabled literature worker never reuses Run A's result in Run B within the same tenant or bypasses grants."""
        import json

        cache_store: dict[str, str] = {}

        class _InMemoryCache:
            async def get(self, key: str) -> str | None:
                return cache_store.get(key)

            async def setex(self, key: str, _ttl: int, value: str) -> None:
                cache_store[key] = value

        shared_cache = _InMemoryCache()
        pdf_bytes = _make_pdf(["Scoped literature PDF"])
        store = FilesystemSnapshotStore(root=tmp_path / "snaps-cache")

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        class _TagRecorder:
            def __init__(self, tag: str) -> None:
                self._tag = tag

            async def record_api_response(
                self, invocation: Any, organization_id: Any, *, source_uri: str
            ) -> str:
                return f"ev-api-{self._tag}"

            async def record_fetched(
                self,
                invocation: Any,
                organization_id: Any,
                *,
                bibliography: Any = None,
                search_evidence_id: Any = None,
            ) -> dict[str, Any]:
                return {"status": "recorded", "evidence_id": f"ev-ft-{self._tag}"}

        sources = [_make_source(1, url="https://arxiv.org/abs/2401.00901")]

        def _lit_grants(run_id: str, task_id: str) -> tuple[CapabilityGrant, ...]:
            now = datetime.now(UTC)
            budget = ExecutionBudget(
                max_cost_usd=Decimal("1.00"),
                max_total_tokens=10_000,
                max_tool_invocations=10,
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=120,
            )
            worker = WorkerAssignment(
                worker_id="lit-worker",
                worker_type="literature_review",
                objective="Review literature",
                output_schema={"type": "object"},
                permission_scopes=("research:read",),
                tool_allowlist=(
                    "mcp.academic_search",
                    "mcp.format_citations",
                    TOOL_SOURCE_FETCH,
                ),
                allowed_outbound_hosts=("export.arxiv.org", ARXIV_PDF_HOST),
            )
            authority = type(
                "_Authority",
                (),
                {
                    "workers": (worker,),
                    "budget": budget,
                    "deadline": now + timedelta(minutes=10),
                },
            )()
            return PlanCapabilityIssuer.issue(
                authority,
                run_id=run_id,
                task_id=task_id,
                issued_at=now,
            )

        async def _stub_analysis(
            *_args: Any, **kwargs: Any
        ) -> tuple[dict[str, Any], Any]:
            sel = kwargs.get("selection")
            refs = [sel.prompt_entries[0].ref] if sel and sel.prompt_entries else []
            return (
                {
                    "key_findings": [{"finding": "Finding", "refs": refs}],
                    "research_gaps": ["Gap"],
                    "methodologies_used": ["Method"],
                    "quality_assessment": "Solid",
                },
                None,
            )

        task_run_a = AgentTask(
            id="task-run-a",
            agent_type="literature_review",
            input_data={"query": "quantum optimization"},
            context={
                "organization_id": "org-shared",
                "run_id": "run-a",
                "task_id": "task-run-a",
                "attempt_id": "attempt-1",
            },
        )
        task_run_b = AgentTask(
            id="task-run-b",
            agent_type="literature_review",
            input_data={"query": "quantum optimization"},
            context={
                "organization_id": "org-shared",
                "run_id": "run-b",
                "task_id": "task-run-b",
                "attempt_id": "attempt-1",
            },
        )

        # Run A in org-shared succeeds and records ev-ft-run-a.
        int_a = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            grants=_lit_grants("run-a", "task-run-a"),
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_TagRecorder("run-a"),
        )
        agent_a = LiteratureReviewAgent(
            cache_client=shared_cache, config={"mcp_integration": int_a}
        )
        agent_a._analyze_literature_with_prompt = _stub_analysis  # type: ignore[method-assign]
        res_a = await agent_a.execute(task_run_a)
        assert res_a.status == "success"
        assert res_a.task_id == "task-run-a"
        assert res_a.output["full_text"][0]["evidence_id"] == "ev-ft-run-a"

        # Run B in the SAME tenant org-shared with NO grants must NOT get Run A's cached result.
        int_b_nogrant = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            grants=None,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
        )
        agent_b_nogrant = LiteratureReviewAgent(
            cache_client=shared_cache, config={"mcp_integration": int_b_nogrant}
        )
        agent_b_nogrant._analyze_literature_with_prompt = _stub_analysis  # type: ignore[method-assign]
        res_b_nogrant = await agent_b_nogrant.execute(task_run_b)
        assert res_b_nogrant.task_id == "task-run-b"
        assert res_b_nogrant.status == "failed"
        assert "ev-ft-run-a" not in json.dumps(res_b_nogrant.output, default=str)

        # Run B with its own valid grants gets its own task_id and evidence marker, never Run A's.
        int_b_ok = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            grants=_lit_grants("run-b", "task-run-b"),
            snapshot_store=store,
            source_fetcher=stub_fetcher,
            source_recorder=_TagRecorder("run-b"),
        )
        agent_b_ok = LiteratureReviewAgent(
            cache_client=shared_cache, config={"mcp_integration": int_b_ok}
        )
        agent_b_ok._analyze_literature_with_prompt = _stub_analysis  # type: ignore[method-assign]
        res_b_ok = await agent_b_ok.execute(task_run_b)
        assert res_b_ok.status == "success"
        assert res_b_ok.task_id == "task-run-b"
        assert res_b_ok.output["full_text"][0]["evidence_id"] == "ev-ft-run-b"

        # Even re-running Run A's exact scope without grants must not hit a cached success.
        res_a_nogrant = await agent_b_nogrant.execute(task_run_a)
        assert res_a_nogrant.status == "failed"
        assert "ev-ft-run-a" not in json.dumps(res_a_nogrant.output, default=str)

        # Cache key itself varies across tenant, run, task, attempt, and worker_scope.
        key_agent = LiteratureReviewAgent()

        def _lit_key(**ctx: str) -> str:
            return key_agent._generate_cache_key(
                AgentTask(
                    id=ctx.get("task_id", "t1"),
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                    context=ctx,
                )
            )

        base_ctx = {
            "organization_id": "org-1",
            "run_id": "run-1",
            "task_id": "task-1",
            "attempt_id": "att-1",
            "worker_scope": "plan-1:w1",
        }
        variants = [
            _lit_key(**base_ctx),
            _lit_key(**{**base_ctx, "organization_id": "org-2"}),
            _lit_key(**{**base_ctx, "run_id": "run-2"}),
            _lit_key(**{**base_ctx, "task_id": "task-2"}),
            _lit_key(**{**base_ctx, "attempt_id": "att-2"}),
            _lit_key(**{**base_ctx, "worker_scope": "plan-1:w2"}),
        ]
        assert len(set(variants)) == len(variants)

    @pytest.mark.asyncio
    async def test_fatal_fetch_outcome_promptly_cancels_blocked_sibling_without_waiting_for_deadline(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Finding 3: CancelledError or BudgetExceededError in one fetch immediately cancels and joins blocked siblings without waiting for the 30s deadline."""
        import time

        import src.agents.literature_review_agent as lit_module
        from src.core.budget import BudgetDimension

        monkeypatch.setattr(lit_module, "_FULL_TEXT_FETCH_TIMEOUT_SECONDS", 5.0)
        store = FilesystemSnapshotStore(root=tmp_path / "snaps-sibling-cancel")

        # Subtest A: One sibling raises CancelledError while the other blocks indefinitely.
        sibling_started = asyncio.Event()
        sibling_cancelled = asyncio.Event()
        never_set = asyncio.Event()

        async def cancel_vs_block_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            if req.source_uri.endswith("/2401.00701"):
                await sibling_started.wait()
                raise asyncio.CancelledError
            sibling_started.set()
            try:
                await never_set.wait()
            except asyncio.CancelledError:
                sibling_cancelled.set()
                raise
            raise AssertionError("unreachable")

        sources_cancel = [
            _make_source(1, url="https://arxiv.org/abs/2401.00701", provider_id="c1"),
            _make_source(2, url="https://arxiv.org/abs/2401.00702", provider_id="c2"),
        ]
        int_cancel = MCPIntegration(
            mcp_client=_fake_search_client(sources_cancel),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=cancel_vs_block_fetcher,
        )
        t0 = time.monotonic()
        with pytest.raises(asyncio.CancelledError):
            await _make_lit_agent(int_cancel).execute(
                AgentTask(
                    id="lit-sibling-cancel",
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                )
            )
        elapsed_cancel = time.monotonic() - t0
        assert sibling_cancelled.is_set()
        assert elapsed_cancel < 1.5

        # Subtest B: One sibling raises BudgetExceededError while the other blocks indefinitely.
        sibling_started_b = asyncio.Event()
        sibling_cancelled_b = asyncio.Event()
        never_set_b = asyncio.Event()
        fast_pdf = _make_pdf(["Fast paper triggering budget exhaustion"])

        async def fast_vs_block_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            if req.source_uri.endswith("/2401.00711"):
                await sibling_started_b.wait()
                return FetchedSource(
                    content=fast_pdf,
                    media_type="application/pdf",
                    final_uri=req.source_uri,
                )
            sibling_started_b.set()
            try:
                await never_set_b.wait()
            except asyncio.CancelledError:
                sibling_cancelled_b.set()
                raise
            raise AssertionError("unreachable")

        class _BudgetExceedingRecorder:
            async def record_api_response(
                self, invocation: Any, organization_id: Any, *, source_uri: str
            ) -> str:
                raise BudgetExceededError(BudgetDimension.COST, limit=1, used=2)

            async def record_fetched(
                self,
                invocation: Any,
                organization_id: Any,
                *,
                bibliography: Any = None,
                search_evidence_id: Any = None,
            ) -> dict[str, Any]:
                raise BudgetExceededError(BudgetDimension.COST, limit=1, used=2)

        sources_budget = [
            _make_source(1, url="https://arxiv.org/abs/2401.00711", provider_id="b1"),
            _make_source(2, url="https://arxiv.org/abs/2401.00712", provider_id="b2"),
        ]
        int_budget = MCPIntegration(
            mcp_client=_fake_search_client(sources_budget),
            enable_fallback=False,
            snapshot_store=store,
            source_fetcher=fast_vs_block_fetcher,
            source_recorder=_BudgetExceedingRecorder(),
        )
        t1 = time.monotonic()
        with pytest.raises(BudgetExceededError):
            await _make_lit_agent(int_budget).execute(
                AgentTask(
                    id="lit-sibling-budget",
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                )
            )
        elapsed_budget = time.monotonic() - t1
        assert sibling_cancelled_b.is_set()
        assert elapsed_budget < 2.0

    @pytest.mark.asyncio
    async def test_literature_cache_key_and_offline_cache_distinguish_agent_task_id_under_shared_context_task_id(
        self,
    ) -> None:
        """Re-review Finding 2: literature cache key includes AgentTask.id separately under a shared context.task_id."""
        cache_store: dict[str, str] = {}

        class _InMemoryCache:
            async def get(self, key: str) -> str | None:
                return cache_store.get(key)

            async def setex(self, key: str, _ttl: int, value: str) -> None:
                cache_store[key] = value

        shared_context = {"task_id": "shared-lit-context-task"}
        task_1 = AgentTask(
            id="lit-worker-1",
            agent_type="literature_review",
            input_data={"query": "quantum optimization"},
            context=shared_context,
        )
        task_2 = AgentTask(
            id="lit-worker-2",
            agent_type="literature_review",
            input_data={"query": "quantum optimization"},
            context=shared_context,
        )

        agent = LiteratureReviewAgent(cache_client=_InMemoryCache())
        assert agent._generate_cache_key(task_1) != agent._generate_cache_key(task_2)

        search_calls = 0

        async def _stub_search(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            nonlocal search_calls
            search_calls += 1
            return {
                "success": True,
                "data_source": "mcp_tools",
                "sources": [_make_source(1, url="https://example.org/non-arxiv-paper")],
                "total_found": 1,
                "databases_searched": ["arxiv"],
                "search_strategy": "Stub",
            }

        async def _stub_analysis(
            *_args: Any, **kwargs: Any
        ) -> tuple[dict[str, Any], Any]:
            sel = kwargs.get("selection")
            refs = [sel.prompt_entries[0].ref] if sel and sel.prompt_entries else []
            return (
                {
                    "key_findings": [{"finding": "Finding", "refs": refs}],
                    "research_gaps": ["Gap"],
                    "methodologies_used": ["Method"],
                    "quality_assessment": "Solid",
                },
                None,
            )

        agent._search_academic_sources = _stub_search  # type: ignore[method-assign]
        agent._analyze_literature_with_prompt = _stub_analysis  # type: ignore[method-assign]

        res_1 = await agent.execute(task_1)
        res_2 = await agent.execute(task_2)
        assert res_1.status == "success"
        assert res_2.status == "success"
        assert res_1.task_id == "lit-worker-1"
        assert res_2.task_id == "lit-worker-2"
        assert len(cache_store) == 2
        assert search_calls == 2

        res_1_cached = await agent.execute(task_1)
        assert res_1_cached.task_id == "lit-worker-1"
        assert search_calls == 2

    @pytest.mark.asyncio
    async def test_literature_cache_key_and_offline_cache_isolate_revision_feedback_and_delegation_brief(
        self,
    ) -> None:
        """Carbon LOW: literature cache key includes revision_feedback and delegation_brief on cacheable path."""
        from src.agents.delegation_contract import (
            DELEGATION_BRIEF_CONTEXT_KEY,
            DelegationContract,
        )
        from src.agents.llm_worker_base import REVISION_FEEDBACK_CONTEXT_KEY

        cache_store: dict[str, str] = {}

        class _InMemoryCache:
            async def get(self, key: str) -> str | None:
                return cache_store.get(key)

            async def setex(self, key: str, _ttl: int, value: str) -> None:
                cache_store[key] = value

        brief_a = DelegationContract(
            objective="Focus on empirical evaluations.",
            output_format="JSON",
            tool_guidance="No external tools.",
            task_boundaries="Summarize retrieved sources only.",
        )
        brief_b = DelegationContract(
            objective="Focus on theoretical guarantees.",
            output_format="JSON",
            tool_guidance="No external tools.",
            task_boundaries="Summarize retrieved sources only.",
        )

        def _make_task(extra_ctx: dict[str, Any]) -> AgentTask:
            return AgentTask(
                id="lit-rev-1",
                agent_type="literature_review",
                input_data={"query": "distributed consensus"},
                context={"task_id": "ctx-lit-1", **extra_ctx},
            )

        task_round1 = _make_task({})
        task_rev1 = _make_task(
            {REVISION_FEEDBACK_CONTEXT_KEY: "\nAddress missing latency comparison."}
        )
        task_rev2 = _make_task(
            {REVISION_FEEDBACK_CONTEXT_KEY: "\nClarify fault-tolerance bounds."}
        )
        task_brief_a = _make_task({DELEGATION_BRIEF_CONTEXT_KEY: brief_a})
        task_brief_b = _make_task({DELEGATION_BRIEF_CONTEXT_KEY: brief_b})
        task_both = _make_task(
            {
                REVISION_FEEDBACK_CONTEXT_KEY: "\nAddress missing latency comparison.",
                DELEGATION_BRIEF_CONTEXT_KEY: brief_a,
            }
        )

        agent = LiteratureReviewAgent(cache_client=_InMemoryCache())
        keys = [
            agent._generate_cache_key(t)
            for t in (
                task_round1,
                task_rev1,
                task_rev2,
                task_brief_a,
                task_brief_b,
                task_both,
            )
        ]
        assert len(set(keys)) == len(keys)

        analysis_calls: list[str | None] = []

        async def _stub_search(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "success": True,
                "data_source": "mcp_tools",
                "sources": [_make_source(1, url="https://example.org/non-arxiv")],
                "total_found": 1,
                "databases_searched": ["arxiv"],
                "search_strategy": "Stub",
            }

        async def _stub_analysis(
            _input_data: dict[str, Any],
            _sources: dict[str, Any],
            task: AgentTask,
            **kwargs: Any,
        ) -> tuple[dict[str, Any], Any]:
            fb = task.context.get(REVISION_FEEDBACK_CONTEXT_KEY)
            analysis_calls.append(fb if isinstance(fb, str) else None)
            sel = kwargs.get("selection")
            refs = [sel.prompt_entries[0].ref] if sel and sel.prompt_entries else []
            return (
                {
                    "key_findings": [
                        {"finding": f"Finding for {fb or 'round1'}", "refs": refs}
                    ],
                    "research_gaps": ["Gap"],
                    "methodologies_used": ["Method"],
                    "quality_assessment": "Solid",
                },
                None,
            )

        agent._search_academic_sources = _stub_search  # type: ignore[method-assign]
        agent._analyze_literature_with_prompt = _stub_analysis  # type: ignore[method-assign]

        r1 = await agent.execute(task_round1)
        r2 = await agent.execute(task_rev1)
        r3 = await agent.execute(task_rev2)
        r4 = await agent.execute(task_brief_a)
        r5 = await agent.execute(task_brief_b)

        assert r1.output["key_findings"] == ["Finding for round1"]
        assert r2.output["key_findings"] == [
            "Finding for \nAddress missing latency comparison."
        ]
        assert r3.output["key_findings"] == [
            "Finding for \nClarify fault-tolerance bounds."
        ]
        assert r4.status == "success"
        assert r5.status == "success"
        assert len(analysis_calls) == 5
        assert len(cache_store) == 5

        # Identical repeat hits cache without re-running analysis.
        r2_repeat = await agent.execute(task_rev1)
        assert r2_repeat.output["key_findings"] == r2.output["key_findings"]
        assert len(analysis_calls) == 5

    @pytest.mark.asyncio
    async def test_literature_cache_key_and_offline_cache_distinguish_effective_max_sources_and_domain_order(
        self,
    ) -> None:
        """Literature cache key distinguishes omitted vs explicit max_sources and preserves prompt-significant domain order."""
        from src.agents.delegation_contract import (
            DELEGATION_BRIEF_CONTEXT_KEY,
            DelegationContract,
        )
        from src.agents.llm_worker_base import REVISION_FEEDBACK_CONTEXT_KEY

        cache_store: dict[str, str] = {}

        class _InMemoryCache:
            async def get(self, key: str) -> str | None:
                return cache_store.get(key)

            async def setex(self, key: str, _ttl: int, value: str) -> None:
                cache_store[key] = value

        agent = LiteratureReviewAgent(cache_client=_InMemoryCache())

        def _lit_task(
            input_data: dict[str, Any], *, ctx: dict[str, Any] | None = None
        ) -> AgentTask:
            return AgentTask(
                id="lit-cache-key-1",
                agent_type="literature_review",
                input_data=input_data,
                context=ctx or {"task_id": "ctx-1"},
            )

        # Omitted max_sources (effective search=20, prompt=50) must differ from explicit 50, explicit 20, and explicit None.
        t_omitted = _lit_task({"query": "consensus", "domains": ["medicine", "ai"]})
        t_explicit_50 = _lit_task(
            {"query": "consensus", "domains": ["medicine", "ai"], "max_sources": 50}
        )
        t_explicit_20 = _lit_task(
            {"query": "consensus", "domains": ["medicine", "ai"], "max_sources": 20}
        )
        t_explicit_none = _lit_task(
            {"query": "consensus", "domains": ["medicine", "ai"], "max_sources": None}
        )
        # Reversed domain order changes the rendered prompt ("Research domains: ai, medicine").
        t_reordered = _lit_task({"query": "consensus", "domains": ["ai", "medicine"]})

        keys = [
            agent._generate_cache_key(t)
            for t in (
                t_omitted,
                t_explicit_50,
                t_explicit_20,
                t_explicit_none,
                t_reordered,
            )
        ]
        assert len(set(keys)) == len(keys)

        # Identical inputs still produce identical keys.
        assert agent._generate_cache_key(t_omitted) == agent._generate_cache_key(
            _lit_task({"query": "consensus", "domains": ["medicine", "ai"]})
        )

        # Revision feedback, delegation brief, and scope isolation remain intact.
        brief = DelegationContract(
            objective="Focus on empirical evaluations.",
            output_format="JSON",
            tool_guidance="No external tools.",
            task_boundaries="Summarize retrieved sources only.",
        )
        isolated = [
            agent._generate_cache_key(t_omitted),
            agent._generate_cache_key(
                _lit_task(
                    t_omitted.input_data,
                    ctx={"task_id": "ctx-1", REVISION_FEEDBACK_CONTEXT_KEY: "rev 1"},
                )
            ),
            agent._generate_cache_key(
                _lit_task(
                    t_omitted.input_data,
                    ctx={"task_id": "ctx-1", DELEGATION_BRIEF_CONTEXT_KEY: brief},
                )
            ),
            agent._generate_cache_key(
                _lit_task(
                    t_omitted.input_data,
                    ctx={"task_id": "ctx-1", "organization_id": "org-a"},
                )
            ),
            agent._generate_cache_key(
                _lit_task(
                    t_omitted.input_data,
                    ctx={"task_id": "ctx-1", "worker_scope": "w-2"},
                )
            ),
        ]
        assert len(set(isolated)) == len(isolated)

        # End-to-end cacheable execution verifies distinct search limits and domain order do not collide.
        observed_calls: list[tuple[int, list[str]]] = []

        async def _stub_search(
            input_data: dict[str, Any], _task: AgentTask | None = None
        ) -> dict[str, Any]:
            eff_max = input_data.get("max_sources", 20)
            domains = list(input_data.get("domains", []))
            observed_calls.append((eff_max, domains))
            return {
                "success": True,
                "data_source": "mcp_tools",
                "sources": [_make_source(1, url="https://example.org/non-arxiv")],
                "total_found": 1,
                "databases_searched": ["arxiv"],
                "search_strategy": f"max={eff_max};domains={','.join(domains)}",
            }

        async def _stub_analysis(
            input_data: dict[str, Any], *_args: Any, **kwargs: Any
        ) -> tuple[dict[str, Any], Any]:
            sel = kwargs.get("selection")
            refs = [sel.prompt_entries[0].ref] if sel and sel.prompt_entries else []
            return (
                {
                    "key_findings": [
                        {
                            "finding": f"max={input_data.get('max_sources', 20)};domains={','.join(input_data.get('domains', []))}",
                            "refs": refs,
                        }
                    ],
                    "research_gaps": ["Gap"],
                    "methodologies_used": ["Method"],
                    "quality_assessment": "Solid",
                },
                None,
            )

        agent._search_academic_sources = _stub_search  # type: ignore[method-assign]
        agent._analyze_literature_with_prompt = _stub_analysis  # type: ignore[method-assign]

        r_omitted = await agent.execute(t_omitted)
        r_50 = await agent.execute(t_explicit_50)
        r_reordered = await agent.execute(t_reordered)
        r_omitted_repeat = await agent.execute(t_omitted)

        assert observed_calls == [
            (20, ["medicine", "ai"]),
            (50, ["medicine", "ai"]),
            (20, ["ai", "medicine"]),
        ]
        assert r_omitted.output["key_findings"] == ["max=20;domains=medicine,ai"]
        assert r_50.output["key_findings"] == ["max=50;domains=medicine,ai"]
        assert r_reordered.output["key_findings"] == ["max=20;domains=ai,medicine"]
        assert (
            r_omitted_repeat.output["key_findings"] == r_omitted.output["key_findings"]
        )

    @pytest.mark.asyncio
    async def test_mcp_search_distinct_redacted_queries_do_not_replay_within_attempt(
        self,
    ) -> None:
        """Distinct MCP tool inputs redacting identically never replay each other within one attempt."""
        from src.agents.integrations.mcp_tool_specs import ResearchToolSet
        from src.agents.tools.mediation import InMemoryToolAuditStore

        seen_queries: list[str] = []

        class _SearchStub:
            async def execute(self, **kwargs: Any) -> dict[str, Any]:
                query = str(kwargs["query"])
                seen_queries.append(query)
                return {
                    "success": True,
                    "results": [
                        {
                            "title": f"Result {len(seen_queries)}",
                            "abstract": "Abstract text.",
                            "authors": ["Ada"],
                            "year": 2024,
                            "url": f"https://example.org/p-{len(seen_queries)}",
                        }
                    ],
                }

        audit_store = InMemoryToolAuditStore()
        integration = MCPIntegration(
            mcp_client=ResearchToolSet(academic_search=_SearchStub()),
            enable_fallback=False,
            identity=ToolCallIdentity("run-q-1", "task-q-1", "att-q-1", None),
            audit_store=audit_store,
        )

        first = await integration.search_academic_sources("query sk-abcdefgh1")
        second = await integration.search_academic_sources("query sk-abcdefgh2")
        replay_first = await integration.search_academic_sources("query sk-abcdefgh1")

        assert seen_queries == ["query sk-abcdefgh1", "query sk-abcdefgh2"]
        assert first["sources"][0]["title"] == "Result 1"
        assert second["sources"][0]["title"] == "Result 2"
        assert replay_first["sources"][0]["title"] == "Result 1"
        assert first["tool_invocation_id"] != second["tool_invocation_id"]
        assert replay_first["tool_invocation_id"] == first["tool_invocation_id"]

    @pytest.mark.asyncio
    async def test_literature_bound_integration_preserves_scope_and_rejects_conflicts(
        self, tmp_path: Path
    ) -> None:
        """Re-review Finding 1 parity: LiteratureReviewAgent preserves bound integration scope when task context omits fields and rejects explicit conflicts."""
        from src.agents.tools.mediation import InMemoryToolAuditStore
        from src.core.contracts.provenance import ToolInvocationStatus

        fetch_calls: list[str] = []

        async def stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            fetch_calls.append(req.source_uri)
            return FetchedSource(
                content=_make_pdf(["Bound paper"]),
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        bound_identity = ToolCallIdentity(
            run_id="run-lit-bound",
            task_id="task-lit-bound",
            attempt_id="attempt-lit-bound",
            organization_id="org-lit-bound",
            worker_scope="plan-1:lit-worker",
        )
        sources = [_make_source(1, url="https://arxiv.org/abs/2401.00801")]
        store = FilesystemSnapshotStore(root=tmp_path / "snaps-lit-bound")

        # grants=None on a durable bound integration with empty task context must deny (no self-issuance) and preserve bound audit fields.
        audit_store = InMemoryToolAuditStore()
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            identity=bound_identity,
            grants=None,
            audit_store=audit_store,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
        )
        integration.boundary.invoke = AsyncMock(  # type: ignore[method-assign]
            wraps=integration.boundary.invoke
        )
        res_denied = await _make_lit_agent(integration).execute(
            AgentTask(
                id="task-lit-bound",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
                context={},
            )
        )
        assert res_denied.status == "failed"
        assert fetch_calls == []
        assert len(audit_store.invocations) == 1
        assert integration.boundary.invoke.await_count == 1
        assert integration.boundary.invoke.await_args is not None
        assert (
            integration.boundary.invoke.await_args.kwargs["worker_scope"]
            == "plan-1:lit-worker"
        )
        inv = audit_store.invocations[0]
        assert inv.status is ToolInvocationStatus.DENIED
        assert inv.run_id == "run-lit-bound"
        assert inv.task_id == "task-lit-bound"
        assert inv.attempt_id == "attempt-lit-bound"
        assert (
            audit_store._organization_by_invocation[inv.tool_invocation_id]
            == "org-lit-bound"
        )

        # Explicit conflict in task context fails before any boundary/audit call.
        conflict_audit = InMemoryToolAuditStore()
        conflict_integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            identity=bound_identity,
            grants=(),
            audit_store=conflict_audit,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
        )
        res_conflict = await _make_lit_agent(conflict_integration).execute(
            AgentTask(
                id="task-lit-bound",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
                context={"organization_id": "org-conflict"},
            )
        )
        assert res_conflict.status == "failed"
        assert res_conflict.output.get("error_type") == "ValueError"
        assert fetch_calls == []
        assert conflict_audit.invocations == []

        # Allowed grants with empty task context preserve bound audit scope across search, fetch, and citation calls.
        ok_audit = InMemoryToolAuditStore()
        ok_integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            identity=bound_identity,
            grants=_issued_research_grants(
                run_id="run-lit-bound", task_id="task-lit-bound"
            ),
            audit_store=ok_audit,
            snapshot_store=store,
            source_fetcher=stub_fetcher,
        )
        ok_integration.boundary.invoke = AsyncMock(  # type: ignore[method-assign]
            wraps=ok_integration.boundary.invoke
        )
        ok_agent = _make_lit_agent(ok_integration)
        resolve_spy = Mock(wraps=ok_agent._resolve_call_identity)
        ok_agent._resolve_call_identity = resolve_spy  # type: ignore[method-assign]
        res_ok = await ok_agent.execute(
            AgentTask(
                id="task-lit-bound",
                agent_type="literature_review",
                input_data={"query": "quantum optimization"},
                context={},
            )
        )
        assert res_ok.status == "success"
        assert resolve_spy.call_count == 1
        assert len(fetch_calls) == 1
        assert {inv.tool_name for inv in ok_audit.invocations} == {
            "mcp.academic_search",
            TOOL_SOURCE_FETCH,
            "mcp.format_citations",
        }
        for call in ok_integration.boundary.invoke.await_args_list:
            assert call.kwargs["worker_scope"] == "plan-1:lit-worker"
        for inv in ok_audit.invocations:
            assert inv.run_id == "run-lit-bound"
            assert inv.task_id == "task-lit-bound"
            assert inv.attempt_id == "attempt-lit-bound"
            assert (
                ok_audit._organization_by_invocation[inv.tool_invocation_id]
                == "org-lit-bound"
            )

    @pytest.mark.asyncio
    async def test_timed_out_fetch_bounds_slow_cleanup_without_dropping_terminal_audit_transition(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Astra #2: slow cleanup on a timed-out fetch is bounded and still finishes its durable CANCELLED audit write."""
        import src.agents.literature_review_agent as lit_module
        from src.agents.tools.mediation import InMemoryToolAuditStore
        from src.core.contracts.provenance import ToolInvocationStatus

        monkeypatch.setattr(lit_module, "_FULL_TEXT_FETCH_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(
            lit_module,
            "_FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS",
            0.12,
            raising=False,
        )

        never_set = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        cancel_count = 0

        class _SlowTerminalAuditStore(InMemoryToolAuditStore):
            async def persist(
                self,
                *,
                invocation: Any,
                events: Any,
                organization_id: str | None,
                capability_decision: Any,
            ) -> None:
                nonlocal cancel_count
                if (
                    invocation.tool_name == TOOL_SOURCE_FETCH
                    and invocation.status is ToolInvocationStatus.CANCELLED
                ):
                    cleanup_started.set()
                    try:
                        await release_cleanup.wait()
                    except asyncio.CancelledError:
                        cancel_count += 1
                        raise
                await super().persist(
                    invocation=invocation,
                    events=events,
                    organization_id=organization_id,
                    capability_decision=capability_decision,
                )

        async def hanging_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            await never_set.wait()
            raise AssertionError("unreachable")

        audit_store = _SlowTerminalAuditStore()
        sources = [_make_source(1, url="https://arxiv.org/abs/2401.00901")]
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            audit_store=audit_store,
            snapshot_store=FilesystemSnapshotStore(root=tmp_path / "snaps-slow-clean"),
            source_fetcher=hanging_fetcher,
        )

        agent = _make_lit_agent(integration, analysis_delay=0.70)
        fetch_durations = _measure_fetch_phase(agent)
        try:
            result = await asyncio.wait_for(
                agent.execute(
                    AgentTask(
                        id="lit-slow-cleanup",
                        agent_type="literature_review",
                        input_data={"query": "quantum optimization"},
                    )
                ),
                timeout=2.0,
            )
            assert len(fetch_durations) == 1
            assert result.status == "success"
            assert result.output["full_text"][0]["status"] == "failed"
            assert cleanup_started.is_set()
            assert fetch_durations[0] < 0.6
            assert cancel_count == 0
        finally:
            release_cleanup.set()
            pending_bg = list(
                getattr(lit_module, "_BACKGROUND_FETCH_CLEANUP_TASKS", ())
            )
            if pending_bg:
                await asyncio.gather(*pending_bg, return_exceptions=True)

        assert cancel_count == 0
        fetch_invs = [
            inv for inv in audit_store.invocations if inv.tool_name == TOOL_SOURCE_FETCH
        ]
        assert fetch_invs
        assert fetch_invs[-1].status is ToolInvocationStatus.CANCELLED
        assert not getattr(lit_module, "_BACKGROUND_FETCH_CLEANUP_TASKS", set())

    @pytest.mark.asyncio
    async def test_caller_cancellation_during_timed_out_fetch_join_preserves_terminal_audit_write(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Sol #3: cancelling the caller while joining a timed-out fetch preserves the terminal CANCELLED audit transition."""
        import src.agents.literature_review_agent as lit_module
        from src.agents.tools.mediation import InMemoryToolAuditStore
        from src.core.contracts.provenance import ToolInvocationStatus

        monkeypatch.setattr(lit_module, "_FULL_TEXT_FETCH_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(
            lit_module,
            "_FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS",
            1.0,
            raising=False,
        )

        terminal_write_started = asyncio.Event()
        terminal_write_finished = asyncio.Event()

        class _DelayedTerminalAuditStore(InMemoryToolAuditStore):
            async def persist(
                self,
                *,
                invocation: Any,
                events: Any,
                organization_id: str | None,
                capability_decision: Any,
            ) -> None:
                if (
                    invocation.tool_name == TOOL_SOURCE_FETCH
                    and invocation.status is ToolInvocationStatus.CANCELLED
                ):
                    terminal_write_started.set()
                    await asyncio.sleep(0.06)
                    await super().persist(
                        invocation=invocation,
                        events=events,
                        organization_id=organization_id,
                        capability_decision=capability_decision,
                    )
                    terminal_write_finished.set()
                    return
                await super().persist(
                    invocation=invocation,
                    events=events,
                    organization_id=organization_id,
                    capability_decision=capability_decision,
                )

        never_set = asyncio.Event()

        async def hanging_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            await never_set.wait()
            raise AssertionError("unreachable")

        audit_store = _DelayedTerminalAuditStore()
        sources = [_make_source(1, url="https://arxiv.org/abs/2401.00902")]
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            audit_store=audit_store,
            snapshot_store=FilesystemSnapshotStore(root=tmp_path / "snaps-cancel-join"),
            source_fetcher=hanging_fetcher,
        )

        outer = asyncio.create_task(
            _make_lit_agent(integration).execute(
                AgentTask(
                    id="lit-cancel-during-join",
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                )
            )
        )
        await asyncio.wait_for(terminal_write_started.wait(), timeout=2.0)
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer

        # Terminal CANCELLED audit transition must already be persisted when caller cancellation unwinds.
        assert terminal_write_finished.is_set()
        fetch_invs = [
            inv for inv in audit_store.invocations if inv.tool_name == TOOL_SOURCE_FETCH
        ]
        assert fetch_invs
        assert fetch_invs[-1].status is ToolInvocationStatus.CANCELLED

    @pytest.mark.asyncio
    @pytest.mark.parametrize("slow_put_call", [1, 2])
    async def test_blocking_snapshot_write_respects_fetch_deadline_and_records_cancelled_audit(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        slow_put_call: int,
    ) -> None:
        """A fetch can time out while its raw or extracted-text snapshot write is blocked."""
        import threading

        import src.agents.literature_review_agent as lit_module
        import src.core.acquisition.fetch_tool as fetch_tool_module
        from src.agents.tools.mediation import InMemoryToolAuditStore
        from src.core.acquisition.pdf_text import extract_pdf_text
        from src.core.contracts.provenance import ToolInvocationStatus

        monkeypatch.setattr(lit_module, "_FULL_TEXT_FETCH_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(
            lit_module,
            "_FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS",
            0.05,
            raising=False,
        )

        async def _fast_pdf_extractor(data: bytes) -> tuple[Any, int]:
            return extract_pdf_text(data), 0

        monkeypatch.setattr(
            fetch_tool_module, "_default_pdf_extractor", _fast_pdf_extractor
        )

        pdf_bytes = _make_pdf(["Blocking snapshot write paper text"])
        inner_store = FilesystemSnapshotStore(
            root=tmp_path / f"snaps-put-{slow_put_call}"
        )
        loop = asyncio.get_running_loop()
        write_started = asyncio.Event()
        release_write = threading.Event()
        write_finished = threading.Event()
        put_calls = 0

        class _SlowWriteStore:
            def put(self, data: bytes) -> str:
                nonlocal put_calls
                put_calls += 1
                if put_calls == slow_put_call:
                    loop.call_soon_threadsafe(write_started.set)
                    release_write.wait(timeout=5.0)
                    write_finished.set()
                return inner_store.put(data)

            def get(self, storage_uri: str) -> bytes:
                return inner_store.get(storage_uri)

        async def fast_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        audit_store = InMemoryToolAuditStore()
        sources = [_make_source(1, url="https://arxiv.org/abs/2401.00911")]
        integration = MCPIntegration(
            mcp_client=_fake_search_client(sources),
            enable_fallback=False,
            audit_store=audit_store,
            snapshot_store=_SlowWriteStore(),  # type: ignore[arg-type]
            source_fetcher=fast_fetcher,
        )
        agent = _make_lit_agent(integration, analysis_delay=0.35)
        fetch_durations = _measure_fetch_phase(agent)
        startup_durations = _wait_before_fetch_deadline(
            agent, monkeypatch, write_started
        )
        try:
            result = await agent.execute(
                AgentTask(
                    id=f"lit-slow-put-{slow_put_call}",
                    agent_type="literature_review",
                    input_data={"query": "quantum optimization"},
                )
            )
            assert len(fetch_durations) == 1
            assert len(startup_durations) == 1
            assert write_started.is_set()
            assert fetch_durations[0] - startup_durations[0] < 0.30
            assert not write_finished.is_set()
            assert result.status == "success"
            assert result.output["full_text"][0]["status"] == "failed"
        finally:
            release_write.set()
            pending_bg = list(
                getattr(lit_module, "_BACKGROUND_FETCH_CLEANUP_TASKS", ())
            )
            if pending_bg:
                await asyncio.gather(*pending_bg, return_exceptions=True)

        fetch_invs = [
            inv for inv in audit_store.invocations if inv.tool_name == TOOL_SOURCE_FETCH
        ]
        assert fetch_invs
        assert fetch_invs[-1].status is ToolInvocationStatus.CANCELLED

    @pytest.mark.asyncio
    @pytest.mark.parametrize("block_stage", ["read", "write"])
    async def test_blocking_recorder_snapshot_io_respects_fetch_deadline_without_losing_durable_audit(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        block_stage: str,
    ) -> None:
        """Blocking recorder snapshot read/write stays responsive to fetch deadline and preserves durable audit without orphan rows."""
        import threading
        import uuid

        from sqlalchemy import select
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        import src.agents.literature_review_agent as lit_module
        import src.core.acquisition.fetch_tool as fetch_tool_module
        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.agents.tools.mediation import build_tool_boundary
        from src.core.acquisition.pdf_text import extract_pdf_text
        from src.core.acquisition.search_evidence import SearchEvidenceRecorder
        from src.models.db.artifact import AgentArtifact
        from src.models.db.base import Base
        from src.models.db.evidence import AgentEvidence
        from src.models.db.tool_invocation import AgentToolInvocation
        from src.repositories.capability_repository import CapabilityRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        monkeypatch.setattr(lit_module, "_FULL_TEXT_FETCH_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(
            lit_module,
            "_FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS",
            0.05,
            raising=False,
        )

        async def _fast_pdf_extractor(data: bytes) -> tuple[Any, int]:
            return extract_pdf_text(data), 0

        monkeypatch.setattr(
            fetch_tool_module, "_default_pdf_extractor", _fast_pdf_extractor
        )

        pdf_bytes = _make_pdf(["Blocking recorder snapshot IO paper text"])
        inner_store = FilesystemSnapshotStore(
            root=tmp_path / f"snaps-rec-{block_stage}"
        )
        loop = asyncio.get_running_loop()
        io_started = asyncio.Event()
        release_io = threading.Event()
        io_finished = threading.Event()

        class _SlowRecorderStore:
            """Fast for fetch_tool writes, slow during recorder snapshot reads or extracted-text put."""

            def __init__(self) -> None:
                self._puts = 0
                self._gets = 0

            def put(self, data: bytes) -> str:
                self._puts += 1
                # Delay only the fourth put so search and fetch_tool complete before recorder write stalls.
                if block_stage == "write" and self._puts == 4:
                    loop.call_soon_threadsafe(io_started.set)
                    release_io.wait(timeout=5.0)
                    io_finished.set()
                return inner_store.put(data)

            def get(self, storage_uri: str) -> bytes:
                self._gets += 1
                if block_stage == "read" and self._gets == 1:
                    loop.call_soon_threadsafe(io_started.set)
                    release_io.wait(timeout=5.0)
                    io_finished.set()
                return inner_store.get(storage_uri)

        async def fast_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            return FetchedSource(
                content=pdf_bytes,
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000912")
        run_id = f"run-rec-block-{block_stage}"
        task_id = f"task-rec-block-{block_stage}"
        attempt_id = f"attempt-rec-block-{block_stage}"
        grants = _issued_research_grants(run_id=run_id, task_id=task_id)

        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / f'rec_block_{block_stage}.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=run_id,
                    task_id=task_id,
                    attempt_id=attempt_id,
                )
                cap_repo = CapabilityRepository(session)
                for grant in grants:
                    await cap_repo.create_grant(grant, organization_id=org_id)
                await session.commit()

            slow_store = _SlowRecorderStore()
            audit_store = SessionToolAuditStore(session_factory)
            recorder = SearchEvidenceRecorder(
                session_factory=session_factory,
                store=slow_store,  # type: ignore[arg-type]
            )
            sources = [_make_source(1, url="https://arxiv.org/abs/2401.00912")]
            integration = MCPIntegration(
                mcp_client=_fake_search_client(sources),
                enable_fallback=False,
                identity=ToolCallIdentity(
                    run_id=run_id,
                    task_id=task_id,
                    attempt_id=attempt_id,
                    organization_id=str(org_id),
                ),
                boundary=build_tool_boundary(audit_store=audit_store),
                grants=grants,
                evidence_recorder=recorder,
                source_recorder=recorder,
                snapshot_store=slow_store,  # type: ignore[arg-type]
                source_fetcher=fast_fetcher,
            )
            agent = _make_lit_agent(integration, analysis_delay=0.40)
            fetch_durations = _measure_fetch_phase(agent)
            startup_durations = _wait_before_fetch_deadline(
                agent, monkeypatch, io_started
            )
            try:
                result = await agent.execute(
                    AgentTask(
                        id=task_id,
                        agent_type="literature_review",
                        input_data={"query": "quantum optimization"},
                    )
                )
                assert len(fetch_durations) == 1
                assert len(startup_durations) == 1
                assert io_started.is_set()
                assert fetch_durations[0] - startup_durations[0] < 0.30
                assert not io_finished.is_set()
                assert result.status == "success"
                assert result.output["full_text"][0]["status"] == "failed"
            finally:
                release_io.set()
                pending_bg = list(
                    getattr(lit_module, "_BACKGROUND_FETCH_CLEANUP_TASKS", ())
                )
                if pending_bg:
                    await asyncio.gather(*pending_bg, return_exceptions=True)

            # Durable audit row for source.fetch is preserved as succeeded and no partial fetch evidence/artifact rows were committed.
            async with session_factory() as session:
                fetch_invs = (
                    (
                        await session.execute(
                            select(AgentToolInvocation).where(
                                AgentToolInvocation.run_id == run_id,
                                AgentToolInvocation.tool_name == TOOL_SOURCE_FETCH,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                assert len(fetch_invs) == 1
                assert fetch_invs[0].status == "succeeded"

                fetch_evidence = (
                    (
                        await session.execute(
                            select(AgentEvidence).where(
                                AgentEvidence.run_id == run_id,
                                AgentEvidence.source_type == "academic_paper",
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                assert fetch_evidence == []

                extracted_artifacts = (
                    (
                        await session.execute(
                            select(AgentArtifact).where(
                                AgentArtifact.run_id == run_id,
                                AgentArtifact.kind == "extracted_text",
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                assert extracted_artifacts == []
        finally:
            await engine.dispose()
