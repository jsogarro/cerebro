"""Tests for LiteratureReviewAgent DOI confirmation and the separate DOI-lookup budget."""

from __future__ import annotations

import inspect
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

import src.core.budget as budget_module
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    TOOL_RESOLVE_DOI,
    ResearchToolSet,
)
from src.agents.literature_review_agent import LiteratureReviewAgent
from src.agents.models import AgentTask
from src.agents.tools.mediation import InMemoryToolAuditStore, ToolCallIdentity
from src.api.services.workflow_catalog import default_workflow_entries
from src.core.acquisition.fetch_tool import FetchedSource, SourceFetchInput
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
from src.core.tools.spec import ToolCallContext
from src.mcp.tools.citation_tool import CitationTool


def _make_source(
    idx: int,
    *,
    doi: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": f"src-{idx}",
        "title": title or f"Quantum Error Correction Study {idx}",
        "abstract": (
            f"This paper evaluates quantum error correction method {idx} "
            "on surface codes with strong fidelity improvements."
        ),
        "authors": [f"ProviderAuthor{idx}"],
        "year": 2023,
        "url": f"https://example.org/papers/{idx}",
        "source": "semantic_scholar",
    }
    if doi is not None:
        record["doi"] = doi
    return record


def _issued_grants(
    *,
    run_id: str = "run-c1-1",
    task_id: str = "task-c1-1",
) -> tuple[CapabilityGrant, ...]:
    now = datetime.now(UTC)
    (entry,) = default_workflow_entries()
    worker = WorkerAssignment(
        worker_id="lit-worker",
        worker_type="literature_review",
        objective="Review literature",
        output_schema={"type": "object"},
        permission_scopes=("research:read",),
        tool_allowlist=entry.tool_allowlist,
        allowed_outbound_hosts=entry.allowed_outbound_hosts,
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


def _crossref_citation_tool(handler: Any) -> CitationTool:
    tool = CitationTool()
    tool.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    )
    return tool


def _stub_search_tool(sources: list[dict[str, Any]]) -> AsyncMock:
    search = AsyncMock()
    search.execute.return_value = {
        "success": True,
        "results": sources,
        "total_found": len(sources),
    }
    return search


class _StubSourceRecorder:
    def __init__(self) -> None:
        self.api_calls: list[dict[str, Any]] = []

    async def record_api_response(
        self, invocation: Any, organization_id: Any, *, source_uri: str
    ) -> str:
        eid = f"ev-crossref-{len(self.api_calls) + 1}"
        self.api_calls.append(
            {
                "invocation": invocation,
                "organization_id": organization_id,
                "source_uri": source_uri,
                "evidence_id": eid,
            }
        )
        return eid

    async def record_fetched(
        self,
        invocation: Any,
        organization_id: Any,
        *,
        bibliography: Any = None,
        search_evidence_id: Any = None,
    ) -> dict[str, Any]:
        return {"status": "no_text", "evidence_id": None}


def _build_integration(
    *,
    sources: list[dict[str, Any]],
    crossref_handler: Any,
    budget: BudgetLedger | None = None,
    source_recorder: _StubSourceRecorder | None = None,
    run_id: str = "run-c1-1",
    task_id: str = "task-c1-1",
    source_fetcher: Any = None,
) -> MCPIntegration:
    toolset = ResearchToolSet(
        academic_search=_stub_search_tool(sources),
        citation=_crossref_citation_tool(crossref_handler),
    )
    return MCPIntegration(
        mcp_client=toolset,
        enable_fallback=False,
        identity=ToolCallIdentity(
            run_id=run_id,
            task_id=task_id,
            attempt_id="attempt-1",
            organization_id="00000000-0000-0000-0000-000000000001",
            worker_scope="lit-worker",
        ),
        audit_store=InMemoryToolAuditStore(),
        grants=_issued_grants(run_id=run_id, task_id=task_id),
        budget=budget,
        source_recorder=source_recorder,
        source_fetcher=source_fetcher,
    )


def _make_agent(
    integration: MCPIntegration,
    findings_factory: Any,
) -> LiteratureReviewAgent:
    agent = LiteratureReviewAgent(config={"mcp_integration": integration})

    async def _fake_analysis(
        input_data: dict[str, Any],
        academic_sources: dict[str, Any],
        task: AgentTask,
        *,
        selection: Any = None,
    ) -> tuple[dict[str, Any], Any]:
        return (
            {
                "key_findings": findings_factory(selection),
                "research_gaps": ["Gap 1"],
                "methodologies_used": ["Method 1"],
                "quality_assessment": "Solid",
            },
            None,
        )

    agent._analyze_literature_with_prompt = _fake_analysis  # type: ignore[method-assign]
    return agent


def _task() -> AgentTask:
    return AgentTask(
        id="task-c1-1",
        agent_type="literature_review",
        input_data={"query": "quantum error correction surface codes"},
    )


def test_doi_lookup_budget_setting_and_tables() -> None:
    """Change 3: setting DOI_LOOKUPS_PER_RUN and two budget table entries, no new params."""
    assert settings.DOI_LOOKUPS_PER_RUN == 10
    assert TOOL_BUDGET_CLASSES[TOOL_RESOLVE_DOI] == "doi_lookup"
    assert TOOL_CLASS_LIMIT_SETTINGS["doi_lookup"] == "DOI_LOOKUPS_PER_RUN"
    assert "budget" not in inspect.signature(MCPIntegration.resolve_doi).parameters
    assert "budget" not in inspect.signature(MCPIntegration._invoke).parameters


@pytest.mark.asyncio
async def test_cited_sources_looked_up_most_cited_first_and_uncited_skipped() -> None:
    """Test 9: cited sources are resolved most-cited first; uncited shown sources are not."""
    sources = [
        _make_source(1, doi="10.1000/less-cited", title="Surface Code Thresholds"),
        _make_source(2, doi="10.1000/most-cited", title="Fault Tolerant Decoders"),
        _make_source(3, doi="10.1000/uncited", title="Uncited Background Study"),
        _make_source(4, doi=None, title="Paper Without DOI"),
    ]
    requested_paths: list[str] = []
    records_by_doi = {
        "10.1000/less-cited": {
            "DOI": "10.1000/less-cited",
            "title": ["Surface Code Thresholds"],
            "author": [{"family": "Alpha", "given": "A."}],
            "published-print": {"date-parts": [[2023]]},
        },
        "10.1000/most-cited": {
            "DOI": "10.1000/most-cited",
            "title": ["Fault Tolerant Decoders"],
            "author": [{"family": "Beta", "given": "B."}],
            "published-print": {"date-parts": [[2024]]},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        doi = request.url.path.removeprefix("/works/")
        if doi in records_by_doi:
            return httpx.Response(200, json={"message": records_by_doi[doi]})
        return httpx.Response(404, json={"message": "not found"})

    recorder = _StubSourceRecorder()
    integration = _build_integration(
        sources=sources, crossref_handler=handler, source_recorder=recorder
    )

    def findings(selection: Any) -> list[dict[str, Any]]:
        by_title = {
            s["title"]: s["ref"]
            for s in selection.eligible_sources
            if s["ref"] in {e.ref for e in selection.prompt_entries}
        }
        return [
            {
                "finding": "Finding A",
                "refs": [by_title["Fault Tolerant Decoders"]],
            },
            {
                "finding": "Finding B",
                "refs": [
                    by_title["Fault Tolerant Decoders"],
                    by_title["Surface Code Thresholds"],
                ],
            },
            {
                "finding": "Finding C",
                "refs": [by_title["Paper Without DOI"]],
            },
        ]

    agent = _make_agent(integration, findings)
    result = await agent.execute(_task())

    assert result.status == "success"
    assert requested_paths == [
        "/works/10.1000/most-cited",
        "/works/10.1000/less-cited",
    ]
    confirmation = result.output["doi_confirmation"]
    assert [entry["status"] for entry in confirmation] == [
        "confirmed",
        "confirmed",
        "no_doi",
    ]
    assert confirmation[0]["doi"] == "10.1000/most-cited"
    assert confirmation[0]["evidence_id"] == "ev-crossref-1"
    assert confirmation[1]["doi"] == "10.1000/less-cited"
    assert confirmation[1]["evidence_id"] == "ev-crossref-2"
    assert confirmation[2]["evidence_id"] is None


@pytest.mark.asyncio
async def test_doi_mismatch_and_title_mismatch_from_connector() -> None:
    """Tests 2 & 3: differing Crossref DOI -> doi_mismatch; differing title -> title_mismatch."""
    sources = [
        _make_source(1, doi="10.1000/requested-a", title="Original Study Alpha"),
        _make_source(2, doi="10.1000/requested-b", title="Original Study Beta"),
        _make_source(3, doi="10.1000/missing-c", title="Original Study Gamma"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        doi = request.url.path.removeprefix("/works/")
        if doi == "10.1000/requested-a":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1000/different-doi",
                        "title": ["Original Study Alpha"],
                        "author": [{"family": "Smith", "given": "J."}],
                        "published-print": {"date-parts": [[2024]]},
                    }
                },
            )
        if doi == "10.1000/requested-b":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1000/requested-b",
                        "title": ["Completely Unrelated Botanical Survey"],
                        "author": [{"family": "Jones", "given": "K."}],
                        "published-print": {"date-parts": [[2024]]},
                    }
                },
            )
        return httpx.Response(404, json={"message": "not found"})

    recorder = _StubSourceRecorder()
    integration = _build_integration(
        sources=sources, crossref_handler=handler, source_recorder=recorder
    )

    def findings(selection: Any) -> list[dict[str, Any]]:
        refs = [entry.ref for entry in selection.prompt_entries]
        return [{"finding": "Combined finding", "refs": refs}]

    agent = _make_agent(integration, findings)
    result = await agent.execute(_task())

    assert result.status == "success"
    by_doi = {e["doi"]: e for e in result.output["doi_confirmation"]}
    assert by_doi["10.1000/requested-a"]["status"] == "doi_mismatch"
    assert by_doi["10.1000/requested-b"]["status"] == "title_mismatch"
    assert by_doi["10.1000/missing-c"]["status"] == "not_found"
    # Connector stored Crossref's differing DOI in the recorded invocation output.
    stored_a = recorder.api_calls[0]["invocation"].output["record"]
    assert stored_a["crossref_doi"] == "10.1000/different-doi"


@pytest.mark.asyncio
async def test_raising_lookup_leaves_task_succeeded() -> None:
    """Test 9: a lookup that raises leaves the literature task succeeded with status failed."""
    sources = [_make_source(1, doi="10.1000/boom", title="Exploding Lookup Paper")]

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down")

    integration = _build_integration(sources=sources, crossref_handler=handler)
    integration.resolve_doi = AsyncMock(side_effect=RuntimeError("unexpected crash"))  # type: ignore[method-assign]

    def findings(selection: Any) -> list[dict[str, Any]]:
        return [{"finding": "Grounded", "refs": [selection.prompt_entries[0].ref]}]

    agent = _make_agent(integration, findings)
    result = await agent.execute(_task())

    assert result.status == "success"
    assert len(result.output["doi_confirmation"]) == 1
    assert result.output["doi_confirmation"][0]["status"] == "failed"
    assert result.output["doi_confirmation"][0]["evidence_id"] is None


@pytest.mark.asyncio
async def test_shared_ledger_doi_cap_across_two_instances_and_budget_independence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 9: production ledger built from DOI_LOOKUPS_PER_RUN shared by two instances."""
    monkeypatch.setattr(settings, "DOI_LOOKUPS_PER_RUN", 2)
    monkeypatch.setattr(settings, "SOURCE_FETCH_MAX_PER_RUN", 2)

    budget = ExecutionBudget(
        max_cost_usd=Decimal("1.00"),
        max_total_tokens=20_000,
        max_tool_invocations=10,
        max_parallel_tasks=2,
        max_attempts_per_task=1,
        task_timeout_seconds=120,
    )
    ledger = BudgetLedger(budget)

    # Use all 10 agent tool calls without breaching the ledger; lookups must still run.
    for _ in range(10):
        ledger.charge_tool_invocation()
    assert ledger.tool_invocations == 10
    assert ledger.exceeded is None

    # Fetch usage on the same ledger must be independent of DOI lookups.
    assert ledger.try_charge_tool_class("source_fetch") is True
    assert ledger.tool_class_counts["source_fetch"] == 1
    assert ledger.tool_class_counts["doi_lookup"] == 0

    transport_calls: list[str] = []

    def handler_ok(request: httpx.Request) -> httpx.Response:
        transport_calls.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "message": {
                    "DOI": "10.1000/first",
                    "title": ["First Paper"],
                    "author": [{"family": "Ada", "given": "L."}],
                    "published-print": {"date-parts": [[2024]]},
                }
            },
        )

    def handler_fail(request: httpx.Request) -> httpx.Response:
        transport_calls.append(request.url.path)
        raise httpx.ConnectError("crossref unreachable")

    async def dummy_fetcher(
        req: SourceFetchInput, _ctx: ToolCallContext
    ) -> FetchedSource:
        return FetchedSource(
            content=b"not-a-pdf",
            media_type="text/plain",
            final_uri=req.source_uri,
        )

    integration_a = _build_integration(
        sources=[],
        crossref_handler=handler_ok,
        budget=ledger,
        source_fetcher=dummy_fetcher,
    )
    integration_b = _build_integration(
        sources=[
            _make_source(1, doi="10.1000/second-fails", title="Second Paper"),
            _make_source(2, doi="10.1000/third-capped", title="Third Paper"),
        ],
        crossref_handler=handler_fail,
        budget=ledger,
        source_fetcher=dummy_fetcher,
    )

    # 1st lookup from instance A succeeds.
    first = await integration_a.resolve_doi("10.1000/first")
    assert first["resolved"] is True
    assert ledger.tool_class_counts["doi_lookup"] == 1
    assert ledger.tool_invocations == 10
    assert ledger.exceeded is None

    # 2nd lookup from instance B fails at transport (still counts!), and 3rd lookup is
    # actually made and refused before the boundary with skipped_cap and no breach.
    second = await integration_b.resolve_doi("10.1000/second-fails")
    assert second["resolved"] is False
    assert ledger.tool_class_counts["doi_lookup"] == 2
    assert ledger.exceeded is None

    third = await integration_b.resolve_doi("10.1000/third-capped")
    assert third["resolved"] is False
    assert third["reason"] == "skipped_cap"
    assert ledger.tool_class_counts["doi_lookup"] == 2
    assert ledger.exceeded is None
    assert ledger.tool_invocations == 10
    assert ledger.tool_class_counts["source_fetch"] == 1
    # Refused before the boundary: transport only saw the first two calls.
    assert transport_calls == ["/works/10.1000/first", "/works/10.1000/second-fails"]

    # Literature worker sharing the already-capped ledger records skipped_cap without
    # keeping its own counter or recording a breach.
    capped_sources = [
        _make_source(1, doi="10.1000/fourth-capped", title="Fourth Paper"),
    ]
    # Give worker a fresh tool_invocations slot via a second ledger with doi_lookup already at cap.
    worker_ledger = BudgetLedger(budget)
    assert worker_ledger.try_charge_tool_class("doi_lookup") is True
    assert worker_ledger.try_charge_tool_class("doi_lookup") is True
    worker_integration_2 = _build_integration(
        sources=capped_sources,
        crossref_handler=handler_ok,
        budget=worker_ledger,
    )
    agent = _make_agent(
        worker_integration_2,
        lambda sel: [{"finding": "Grounded", "refs": [sel.prompt_entries[0].ref]}],
    )
    worker_result = await agent.execute(_task())
    assert worker_result.status == "success"
    assert worker_result.output["doi_confirmation"][0]["status"] == "skipped_cap"
    assert worker_ledger.exceeded is None
    # Transport still never saw the capped worker lookup.
    assert len(transport_calls) == 2

    # On an already-breached ledger, a lookup is refused with BudgetExceededError.
    with pytest.raises(BudgetExceededError):
        ledger.charge_tool_invocation()
    assert ledger.exceeded is not None
    with pytest.raises(BudgetExceededError):
        await integration_a.resolve_doi("10.1000/after-breach")
    assert len(transport_calls) == 2
    assert budget_module.TOOL_BUDGET_CLASSES[TOOL_RESOLVE_DOI] == "doi_lookup"
