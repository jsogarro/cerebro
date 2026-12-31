"""Tests for tracked prompt verification before send and prompt carrying on post-model tool calls.

Covers N10 test-first requirements:
- Test 2: Changed prompt pin prevents sending (literature & comparative).
- Test 3: Digest covers exact redacted assembled text sent (including brief + feedback,
          excluding boundary-held secret).
- Test 4: Registered function in the pin table is the function that runs.
- Test 6: Exact tool-call carrying matrix (literature, comparative with/without methodology,
          document correlation).
- Test 7: Pins required on run-bound tasks; registry fallback only for tasks without run_id.
- Test 9: Unchanged callers (CitationAgent, DataAnalysisAgent) pass prompt=None.
- Test 10: Real plan-path run completes succeeded with admitted pins verified and carried.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.agents.analytics_agents import DataAnalysisAgent
from src.agents.citation_agent import CitationAgent
from src.agents.comparative_analysis_agent import ComparativeAnalysisAgent
from src.agents.delegation_contract import (
    DELEGATION_BRIEF_CONTEXT_KEY,
    DelegationContract,
)
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    MCP_TOOL_OUTBOUND_HOSTS,
    TOOL_ACADEMIC_SEARCH,
    TOOL_FORMAT_CITATIONS,
    TOOL_SOURCE_FETCH,
)
from src.agents.literature_review_agent import LiteratureReviewAgent
from src.agents.llm_worker_base import (
    REVISION_FEEDBACK_CONTEXT_KEY,
    LLMWorkerAgentBase,
    _GenerationRoute,
)
from src.agents.models import AgentTask
from src.agents.tools.mediation import (
    RUN_ID_CONTEXT_KEY,
    InMemoryToolAuditStore,
    ToolCallIdentity,
    build_tool_boundary,
)
from src.ai_brain.integration import masr_supervisor_bridge as bridge_module
from src.ai_brain.providers import ModelResponse, ModelRouter
from src.ai_brain.router.routing_types import RoutingStrategy
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    MappingExecutionAuthorityResolver,
)
from src.core.acquisition.fetch_tool import FetchedSource, SourceFetchInput
from src.core.acquisition.tabular import parse_csv_tabular
from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY, PlanCapabilityIssuer
from src.core.config import settings
from src.core.contracts import (
    ExecutionBudget,
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    RoutingEdge,
    WorkerAssignment,
)
from src.core.contracts.pinning import (
    PinnedComponentKind,
    PinnedComponentVersion,
    PinnedVersions,
)
from src.core.contracts.provenance import ProducerKind
from src.core.tools import (
    MappingSecretProvider,
    RenderedPrompt,
    ToolBoundary,
    ToolOutcome,
)
from src.core.tools.spec import ToolCallContext
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.capability import AgentCapabilityGrant
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.experiment import (
    Experiment,
    ExperimentAssignment,
    ExperimentVariant,
)
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.tool_invocation import AgentToolInvocation
from src.models.db.workflow_checkpoint import WorkflowCheckpoint
from src.models.execution_authority import (
    ExecutionAuthorityBinding,
    ExecutionAuthorityReference,
)
from src.models.research_project import (
    ResearchDepth,
    ResearchProject,
    ResearchQuery,
    ResearchScope,
)
from src.services.prompts import agent_prompts

LITERATURE_ANALYSIS_JSON = json.dumps(
    {
        "literature_analysis": {
            "key_findings": [
                {
                    "finding": "Graph models improve forecasting accuracy.",
                    "refs": ["doi:10.1000/test-comp"],
                }
            ],
            "research_gaps": ["Limited cross-market evaluation."],
            "methodologies_used": ["Time-series cross-validation"],
            "quality_assessment": "Strong empirical grounding.",
        }
    }
)

COMPARATIVE_ANALYSIS_JSON = json.dumps(
    {
        "comparative_analysis": {
            "items_compared": ["Method A", "Method B"],
            "comparison_criteria": ["accuracy", "speed"],
            "comparison_matrix": {
                "Method A": {"accuracy": 0.9, "speed": 0.7},
                "Method B": {"accuracy": 0.8, "speed": 0.9},
            },
            "strengths_weaknesses": {
                "Method A": {"strengths": ["high accuracy"], "weaknesses": ["slower"]},
                "Method B": {"strengths": ["fast"], "weaknesses": ["lower accuracy"]},
            },
            "recommendations": ["Prefer Method A when accuracy dominates."],
            "trade_offs": ["Accuracy vs latency"],
        }
    }
)


@pytest.fixture(autouse=True)
def _disable_live_multi_provider_routing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setattr(settings, "MULTI_PROVIDER_ROUTING_ENABLED", False)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path / "snapshots"))


async def _stub_source_fetcher(
    req: SourceFetchInput, _ctx: ToolCallContext
) -> FetchedSource:
    return FetchedSource(
        content=b"stub full text body",
        media_type="text/plain",
        final_uri=req.source_uri,
    )


@dataclass
class _RecordedCall:
    tool_name: str
    prompt: RenderedPrompt | None
    pinned_versions: PinnedVersions | None


def _recording_boundary(
    *,
    secret_provider: MappingSecretProvider | None = None,
) -> tuple[ToolBoundary, list[_RecordedCall], InMemoryToolAuditStore]:
    store = InMemoryToolAuditStore()
    boundary = build_tool_boundary(
        audit_store=store,
        secret_provider=secret_provider,
    )
    recorded: list[_RecordedCall] = []
    original_invoke = boundary.invoke

    async def _wrapped_invoke(*args: Any, **kwargs: Any) -> ToolOutcome:
        recorded.append(
            _RecordedCall(
                tool_name=str(kwargs["tool_name"]),
                prompt=kwargs.get("prompt"),
                pinned_versions=kwargs.get("pinned_versions"),
            )
        )
        return await original_invoke(*args, **kwargs)

    # Spy directly on the real ToolBoundary instance so isinstance(..., ToolBoundary) holds.
    object.__setattr__(boundary, "invoke", _wrapped_invoke)
    return boundary, recorded, store


def _pins(*components: PinnedComponentVersion) -> PinnedVersions:
    return PinnedVersions(
        workflow_definition_id="wf-1",
        workflow_definition_version="1.0.0",
        routing_policy_id="rp-1",
        routing_policy_version="1.0.0",
        event_envelope_version="1.0",
        components=components,
    )


def _stub_mcp_client(
    *,
    sources: list[dict[str, Any]] | None = None,
) -> AsyncMock:
    default_sources = [
        {
            "title": "Comparative Methodology for Forecasting",
            "authors": ["Ada Lovelace"],
            "year": 2025,
            "abstract": "A comparative framework evaluating forecasting methods.",
            "doi": "10.1000/test-comp",
            "url": "https://arxiv.org/abs/2501.00001",
            "journal": "Journal of Testing",
        }
    ]
    chosen_sources = default_sources if sources is None else sources
    client = AsyncMock()
    client.health_check.return_value = {"client": "healthy"}
    client.search_academic.return_value = {
        "success": True,
        "results": chosen_sources,
        "total_found": len(chosen_sources),
        "databases_searched": ["arxiv"],
        "search_strategy": "test",
    }
    client.format_citations.return_value = {
        "success": True,
        "citations": ["Lovelace, A. (2025). Comparative Methodology."],
        "style": "APA",
        "total_sources": len(chosen_sources),
    }
    client.resolve_doi.return_value = {
        "resolved": False,
        "reason": "not_found",
        "record": None,
    }
    client.analyze_statistics.return_value = {
        "success": True,
        "analysis": {"mean": 0.85, "std": 0.05},
        "operation": "descriptive",
        "data_points": 2,
    }
    return client


def _stub_gemini(reply: str) -> tuple[AsyncMock, list[str]]:
    sent_prompts: list[str] = []

    async def _generate_content(prompt: str, *_args: Any, **_kwargs: Any) -> str:
        sent_prompts.append(prompt)
        return reply

    gemini = AsyncMock()
    gemini.generate_content = AsyncMock(side_effect=_generate_content)
    return gemini, sent_prompts


def _brief() -> DelegationContract:
    return DelegationContract(
        objective="Produce a grounded synthesis for the assigned query.",
        output_format="Return valid JSON matching the worker schema.",
        tool_guidance="Use only authorized research tools.",
        task_boundaries="Stay within admitted scope.",
    )


class TestChangedPromptIsNotSent:
    @pytest.mark.asyncio
    async def test_literature_refuses_mismatched_pin_without_calling_provider(
        self,
    ) -> None:
        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        stale = _pins(
            PinnedComponentVersion(
                kind=PinnedComponentKind.PROMPT,
                component_id=pin.component_id,
                version=pin.version,
                content_sha256="a" * 64,
            )
        )
        gemini, sent = _stub_gemini(LITERATURE_ANALYSIS_JSON)
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            source_fetcher=_stub_source_fetcher,
            pinned_versions=stale,
        )
        agent = LiteratureReviewAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="lit-mismatch",
            agent_type="literature_review",
            input_data={"query": "inflation forecasting"},
            context={
                RUN_ID_CONTEXT_KEY: "run-mismatch-lit",
                PINNED_VERSIONS_CONTEXT_KEY: stale,
            },
        )

        result = await agent.execute(task)

        assert result.status == "failed"
        assert result.output.get("error_type") == "PromptBindingRefusedError"
        assert "prompt" in str(result.output.get("error", "")).lower()
        assert sent == []
        gemini.generate_content.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_comparative_refuses_mismatched_pin_without_calling_provider(
        self,
    ) -> None:
        pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
        assert pin is not None
        stale = _pins(
            PinnedComponentVersion(
                kind=PinnedComponentKind.PROMPT,
                component_id=pin.component_id,
                version=pin.version,
                content_sha256="b" * 64,
            )
        )
        gemini, sent = _stub_gemini(COMPARATIVE_ANALYSIS_JSON)
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            source_fetcher=_stub_source_fetcher,
            pinned_versions=stale,
        )
        agent = ComparativeAnalysisAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="comp-mismatch",
            agent_type="comparative_analysis",
            input_data={
                "items": ["Method A", "Method B"],
                "criteria": ["accuracy", "speed"],
            },
            context={
                RUN_ID_CONTEXT_KEY: "run-mismatch-comp",
                PINNED_VERSIONS_CONTEXT_KEY: stale,
            },
        )

        result = await agent.execute(task)

        assert result.status == "failed"
        assert result.output.get("error_type") == "PromptBindingRefusedError"
        assert "prompt" in str(result.output.get("error", "")).lower()
        assert sent == []
        gemini.generate_content.assert_not_awaited()


class TestDigestCoversExactSentText:
    @pytest.mark.asyncio
    async def test_literature_digest_matches_redacted_assembled_prompt(self) -> None:
        secret = "top-secret-credential-value-99887766"
        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        admitted_pins = _pins(pin)
        boundary, recorded, _store = _recording_boundary(
            secret_provider=MappingSecretProvider({"provider_secret": secret})
        )
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            boundary=boundary,
            source_fetcher=_stub_source_fetcher,
            pinned_versions=admitted_pins,
        )
        gemini, sent = _stub_gemini(LITERATURE_ANALYSIS_JSON)
        agent = LiteratureReviewAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        brief = _brief()
        task = AgentTask(
            id="lit-digest",
            agent_type="literature_review",
            input_data={"query": "inflation forecasting"},
            context={
                RUN_ID_CONTEXT_KEY: "run-digest-lit",
                PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
                DELEGATION_BRIEF_CONTEXT_KEY: brief,
                REVISION_FEEDBACK_CONTEXT_KEY: (
                    f"\n<REVISION_FEEDBACK>Check secret {secret}</REVISION_FEEDBACK>"
                ),
            },
        )

        result = await agent.execute(task)

        assert result.status == "success"
        assert len(sent) == 1
        sent_text = sent[0]
        assert brief.objective in sent_text
        assert secret not in sent_text

        cit_calls = [c for c in recorded if c.tool_name == "mcp.format_citations"]
        assert len(cit_calls) == 1
        carried = cit_calls[0].prompt
        assert carried is not None
        assert (
            carried.binding.prompt_id
            == "literature_review:generate_literature_agent_prompt"
        )
        assert (
            carried.binding.rendered_sha256
            == hashlib.sha256(sent_text.encode("utf-8")).hexdigest()
        )

    @pytest.mark.asyncio
    async def test_comparative_digest_matches_redacted_assembled_prompt(self) -> None:
        secret = "top-secret-comparative-token-55443322"
        pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
        assert pin is not None
        admitted_pins = _pins(pin)
        boundary, recorded, _store = _recording_boundary(
            secret_provider=MappingSecretProvider({"provider_secret": secret})
        )
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            boundary=boundary,
            source_fetcher=_stub_source_fetcher,
            pinned_versions=admitted_pins,
        )
        gemini, sent = _stub_gemini(COMPARATIVE_ANALYSIS_JSON)
        agent = ComparativeAnalysisAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        brief = _brief()
        task = AgentTask(
            id="comp-digest",
            agent_type="comparative_analysis",
            input_data={
                "items": ["Method A", "Method B"],
                "criteria": ["accuracy", "speed"],
            },
            context={
                RUN_ID_CONTEXT_KEY: "run-digest-comp",
                PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
                DELEGATION_BRIEF_CONTEXT_KEY: brief,
                REVISION_FEEDBACK_CONTEXT_KEY: (
                    f"\n<REVISION_FEEDBACK>Hide {secret}</REVISION_FEEDBACK>"
                ),
            },
        )

        result = await agent.execute(task)

        assert result.status == "success"
        assert len(sent) == 1
        sent_text = sent[0]
        assert brief.objective in sent_text
        assert secret not in sent_text

        cit_calls = [c for c in recorded if c.tool_name == "mcp.format_citations"]
        assert len(cit_calls) == 1
        carried = cit_calls[0].prompt
        assert carried is not None
        assert (
            carried.binding.prompt_id
            == "comparative_analysis:generate_comparative_agent_prompt"
        )
        assert (
            carried.binding.rendered_sha256
            == hashlib.sha256(sent_text.encode("utf-8")).hexdigest()
        )


class TestRegisteredFunctionIsTheOneThatRuns:
    @pytest.mark.asyncio
    async def test_replacing_pin_table_function_changes_sent_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        marker = "CUSTOM_PIN_TABLE_MARKER_7741"

        def _custom_literature_prompt(task: dict[str, Any]) -> str:
            return f"{marker}: {task.get('query', '')}"

        monkeypatch.setattr(
            agent_prompts,
            "generate_literature_agent_prompt",
            _custom_literature_prompt,
        )
        agent_prompts.get_agent_prompt_pin.cache_clear()
        agent_prompts.build_agent_prompt_registry.cache_clear()
        try:
            pin = agent_prompts.get_agent_prompt_pin("literature_review")
            assert pin is not None
            admitted_pins = _pins(pin)
            gemini, sent = _stub_gemini(LITERATURE_ANALYSIS_JSON)
            mcp = MCPIntegration(
                mcp_client=_stub_mcp_client(),
                enable_fallback=False,
                source_fetcher=_stub_source_fetcher,
                pinned_versions=admitted_pins,
            )
            agent = LiteratureReviewAgent(
                gemini_service=gemini,
                config={"mcp_integration": mcp},
            )
            task = AgentTask(
                id="lit-marker",
                agent_type="literature_review",
                input_data={"query": "marker check"},
                context={
                    RUN_ID_CONTEXT_KEY: "run-marker",
                    PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
                },
            )

            result = await agent.execute(task)

            assert result.status == "success"
            assert len(sent) == 1
            assert marker in sent[0]
        finally:
            monkeypatch.undo()
            agent_prompts.get_agent_prompt_pin.cache_clear()
            agent_prompts.build_agent_prompt_registry.cache_clear()

    @pytest.mark.asyncio
    async def test_replacing_template_after_admission_with_warm_cache_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Warm both pin and registry caches as happens at admission.
        agent_prompts.build_agent_prompt_registry()
        pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
        assert pin is not None
        admitted_pins = _pins(pin)

        def _changed_after_admission(_task: dict[str, Any]) -> str:
            return "CHANGED AFTER ADMISSION"

        # Mutate the live prompt function without clearing any cache.
        monkeypatch.setattr(
            agent_prompts,
            "generate_comparative_agent_prompt",
            _changed_after_admission,
        )
        gemini, sent = _stub_gemini(COMPARATIVE_ANALYSIS_JSON)
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            pinned_versions=admitted_pins,
        )
        agent = ComparativeAnalysisAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="comp-warm-cache-mutation",
            agent_type="comparative_analysis",
            input_data={
                "items": ["Method A", "Method B"],
                "criteria": ["accuracy", "speed"],
            },
            context={
                RUN_ID_CONTEXT_KEY: "run-warm-cache-mutation",
                PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
            },
        )

        result = await agent.execute(task)

        assert result.status == "failed"
        assert result.output.get("error_type") == "PromptBindingRefusedError"
        assert sent == []
        gemini.generate_content.assert_not_awaited()

        # Unpinned direct call with warm registry also refuses the mutated callable.
        direct_task = AgentTask(
            id="comp-warm-cache-direct",
            agent_type="comparative_analysis",
            input_data={
                "items": ["Method A", "Method B"],
                "criteria": ["accuracy", "speed"],
            },
            context={},
        )
        direct_result = await agent.execute(direct_task)

        assert direct_result.status == "failed"
        assert direct_result.output.get("error_type") == "PromptBindingRefusedError"
        assert sent == []
        gemini.generate_content.assert_not_awaited()


class TestWhichCallsCarryPromptBinding:
    @pytest.mark.asyncio
    async def test_literature_carries_binding_only_after_model_turn(self) -> None:
        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        admitted_pins = _pins(pin)
        boundary, recorded, _store = _recording_boundary()
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            boundary=boundary,
            source_fetcher=_stub_source_fetcher,
            pinned_versions=admitted_pins,
        )
        gemini, sent = _stub_gemini(LITERATURE_ANALYSIS_JSON)
        agent = LiteratureReviewAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="lit-carry",
            agent_type="literature_review",
            input_data={"query": "inflation"},
            context={
                RUN_ID_CONTEXT_KEY: "run-carry-lit",
                PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
            },
        )

        result = await agent.execute(task)

        assert result.status == "success"
        by_tool = {c.tool_name: c for c in recorded}
        assert set(by_tool) == {
            "mcp.academic_search",
            "source.fetch",
            "citation.resolve_doi",
            "mcp.format_citations",
        }
        assert by_tool["mcp.academic_search"].prompt is None
        assert by_tool["source.fetch"].prompt is None
        assert by_tool["citation.resolve_doi"].prompt is None
        cit_prompt = by_tool["mcp.format_citations"].prompt
        assert cit_prompt is not None
        assert (
            cit_prompt.binding.rendered_sha256
            == hashlib.sha256(sent[0].encode("utf-8")).hexdigest()
        )

    @pytest.mark.asyncio
    async def test_comparative_with_methodology_carries_only_on_format_citations(
        self,
    ) -> None:
        pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
        assert pin is not None
        admitted_pins = _pins(pin)
        boundary, recorded, _store = _recording_boundary()
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            boundary=boundary,
            source_fetcher=_stub_source_fetcher,
            pinned_versions=admitted_pins,
        )
        gemini, sent = _stub_gemini(COMPARATIVE_ANALYSIS_JSON)
        agent = ComparativeAnalysisAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="comp-carry",
            agent_type="comparative_analysis",
            input_data={
                "items": ["Method A", "Method B"],
                "criteria": ["accuracy", "speed"],
                "comparison_data": {
                    "accuracy": [0.7 + 0.02 * i for i in range(10)],
                    "speed": [0.9 - 0.01 * i for i in range(10)],
                },
            },
            context={
                RUN_ID_CONTEXT_KEY: "run-carry-comp",
                PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
            },
        )

        result = await agent.execute(task)

        assert result.status == "success"
        pre_model = [
            c
            for c in recorded
            if c.tool_name
            in {
                "mcp.academic_search",
                "mcp.analyze_statistics",
            }
        ]
        assert len(pre_model) >= 2
        assert all(c.prompt is None for c in pre_model)

        cit_calls = [c for c in recorded if c.tool_name == "mcp.format_citations"]
        assert len(cit_calls) == 1
        assert cit_calls[0].prompt is not None
        assert (
            cit_calls[0].prompt.binding.rendered_sha256
            == hashlib.sha256(sent[0].encode("utf-8")).hexdigest()
        )

    @pytest.mark.asyncio
    async def test_comparative_without_methodology_source_makes_no_formatter_call(
        self,
    ) -> None:
        pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
        assert pin is not None
        admitted_pins = _pins(pin)
        boundary, recorded, _store = _recording_boundary()
        non_methodology_sources = [
            {
                "title": "Unrelated Empirical Study",
                "authors": ["J. Doe"],
                "year": 2025,
                "abstract": "Reports raw measurements only.",
            }
        ]
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(sources=non_methodology_sources),
            enable_fallback=False,
            boundary=boundary,
            pinned_versions=admitted_pins,
        )
        gemini, _sent = _stub_gemini(COMPARATIVE_ANALYSIS_JSON)
        agent = ComparativeAnalysisAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="comp-no-meth",
            agent_type="comparative_analysis",
            input_data={
                "items": ["Method A", "Method B"],
                "criteria": ["accuracy", "speed"],
            },
            context={
                RUN_ID_CONTEXT_KEY: "run-no-meth",
                PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
            },
        )

        result = await agent.execute(task)

        assert result.status == "success"
        assert [c for c in recorded if c.tool_name == "mcp.format_citations"] == []
        assert all(c.prompt is None for c in recorded)

    @pytest.mark.asyncio
    async def test_comparative_local_fallback_without_provider_omits_prompt_binding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
        assert pin is not None
        admitted_pins = _pins(pin)
        boundary, recorded, store = _recording_boundary()
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            boundary=boundary,
            pinned_versions=admitted_pins,
        )
        monkeypatch.setattr(settings, "MULTI_PROVIDER_ROUTING_ENABLED", False)
        agent = ComparativeAnalysisAgent(
            gemini_service=None,
            config={"mcp_integration": mcp},
        )
        monkeypatch.setattr(agent, "_ensure_gemini_service", lambda: None)
        task = AgentTask(
            id="comp-no-provider",
            agent_type="comparative_analysis",
            input_data={
                "items": ["Method A", "Method B"],
                "criteria": ["accuracy", "speed"],
            },
            context={
                RUN_ID_CONTEXT_KEY: "run-no-provider",
                PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
            },
        )

        result = await agent.execute(task)

        assert result.status == "success"
        cit_calls = [c for c in recorded if c.tool_name == "mcp.format_citations"]
        assert len(cit_calls) == 1
        assert cit_calls[0].prompt is None
        cit_invs = [
            inv
            for inv in store.invocations
            if inv.tool_name == "mcp.format_citations"
            and inv.status.value == "succeeded"
        ]
        assert len(cit_invs) == 1
        assert cit_invs[0].producer_kind is ProducerKind.SYSTEM
        assert cit_invs[0].prompt_binding is None
        (
            _fallback_text,
            _conf,
            tracked_binding,
        ) = await agent._generate_tracked_with_routing(task, task.input_data)
        assert tracked_binding is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw_reply", [None, "not-valid-json"])
    async def test_comparative_mock_fallback_after_failed_or_unparseable_reply_omits_binding(
        self, raw_reply: str | None
    ) -> None:
        pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
        assert pin is not None
        admitted_pins = _pins(pin)
        boundary, recorded, store = _recording_boundary()
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            boundary=boundary,
            pinned_versions=admitted_pins,
        )
        gemini = AsyncMock()
        gemini.generate_content = AsyncMock(return_value=raw_reply)
        agent = ComparativeAnalysisAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="comp-mock-fallback",
            agent_type="comparative_analysis",
            input_data={
                "items": ["Method A", "Method B"],
                "criteria": ["accuracy", "speed"],
            },
            context={
                RUN_ID_CONTEXT_KEY: "run-mock-fallback",
                PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
            },
        )

        result = await agent.execute(task)

        assert result.status == "success"
        cit_calls = [c for c in recorded if c.tool_name == "mcp.format_citations"]
        assert len(cit_calls) == 1
        assert cit_calls[0].prompt is None
        cit_invs = [
            inv
            for inv in store.invocations
            if inv.tool_name == "mcp.format_citations"
            and inv.status.value == "succeeded"
        ]
        assert len(cit_invs) == 1
        assert cit_invs[0].producer_kind is ProducerKind.SYSTEM
        assert cit_invs[0].prompt_binding is None

    @pytest.mark.asyncio
    async def test_document_correlation_statistics_call_has_no_prompt(self) -> None:
        boundary, recorded, _store = _recording_boundary()
        mcp = MCPIntegration(enable_fallback=False, boundary=boundary)
        agent = ComparativeAnalysisAgent(config={"mcp_integration": mcp})
        csv_rows = "\n".join(["x,y", *[f"{i},{i * 2}" for i in range(1, 13)]])
        dataset = parse_csv_tabular(csv_rows)

        analysis = await agent.analyze_tabular_correlation(dataset, columns=["x", "y"])

        assert analysis["method"] == "spearman"
        stat_calls = [c for c in recorded if c.tool_name == "mcp.analyze_statistics"]
        assert len(stat_calls) == 1
        assert stat_calls[0].prompt is None


class TestPinsRequiredOnRun:
    @pytest.mark.asyncio
    async def test_correct_pins_reach_boundary(self) -> None:
        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        admitted_pins = _pins(pin)
        boundary, recorded, _store = _recording_boundary()
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            boundary=boundary,
            source_fetcher=_stub_source_fetcher,
            pinned_versions=admitted_pins,
        )
        gemini, _sent = _stub_gemini(LITERATURE_ANALYSIS_JSON)
        agent = LiteratureReviewAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="lit-pins-ok",
            agent_type="literature_review",
            input_data={"query": "inflation"},
            context={
                RUN_ID_CONTEXT_KEY: "run-pins-ok",
                PINNED_VERSIONS_CONTEXT_KEY: admitted_pins,
            },
        )

        result = await agent.execute(task)

        assert result.status == "success"
        assert recorded
        assert all(c.pinned_versions == admitted_pins for c in recorded)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "context_builder",
        [
            lambda _pin: {RUN_ID_CONTEXT_KEY: "run-missing-pins"},
            lambda _pin: {
                RUN_ID_CONTEXT_KEY: "run-empty-pins",
                PINNED_VERSIONS_CONTEXT_KEY: _pins(),
            },
            lambda pin: {
                RUN_ID_CONTEXT_KEY: "run-digestless-pin",
                PINNED_VERSIONS_CONTEXT_KEY: _pins(
                    PinnedComponentVersion(
                        kind=PinnedComponentKind.PROMPT,
                        component_id=pin.component_id,
                        version=pin.version,
                        content_sha256=None,
                    )
                ),
            },
        ],
        ids=["missing_pins_key", "missing_component", "missing_digest"],
    )
    async def test_run_bound_task_without_valid_pin_is_refused(
        self, context_builder: Any
    ) -> None:
        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        gemini, sent = _stub_gemini(LITERATURE_ANALYSIS_JSON)
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            source_fetcher=_stub_source_fetcher,
        )
        agent = LiteratureReviewAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="lit-refuse",
            agent_type="literature_review",
            input_data={"query": "inflation"},
            context=context_builder(pin),
        )

        result = await agent.execute(task)

        assert result.status == "failed"
        assert result.output.get("error_type") == "PromptBindingRefusedError"
        assert sent == []
        gemini.generate_content.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_durable_bound_mcp_identity_with_empty_context_and_no_pins_is_refused(
        self,
    ) -> None:
        now = datetime.now(UTC)
        run_id = "run-durable-bound"
        task_id = "task-durable-bound"
        outbound_hosts = tuple(
            sorted(
                set(MCP_TOOL_OUTBOUND_HOSTS[TOOL_ACADEMIC_SEARCH])
                | set(MCP_TOOL_OUTBOUND_HOSTS[TOOL_FORMAT_CITATIONS])
            )
        )
        authority = type(
            "_Authority",
            (),
            {
                "workers": (
                    WorkerAssignment(
                        worker_id="lit-worker",
                        worker_type="literature_review",
                        objective="Review literature",
                        output_schema={},
                        permission_scopes=("research:read",),
                        tool_allowlist=(
                            TOOL_ACADEMIC_SEARCH,
                            TOOL_FORMAT_CITATIONS,
                        ),
                        allowed_outbound_hosts=outbound_hosts,
                    ),
                ),
                "budget": ExecutionBudget(
                    max_cost_usd=1.0,
                    max_total_tokens=100_000,
                    max_tool_invocations=10,
                    max_parallel_tasks=1,
                    max_attempts_per_task=1,
                    task_timeout_seconds=60,
                ),
                "deadline": now + timedelta(minutes=10),
            },
        )()
        grants = PlanCapabilityIssuer.issue(
            authority, run_id=run_id, task_id=task_id, issued_at=now
        )
        bound_identity = ToolCallIdentity(
            run_id=run_id,
            task_id=task_id,
            attempt_id="attempt-durable-bound",
            organization_id="org-durable-bound",
        )
        gemini, sent = _stub_gemini(LITERATURE_ANALYSIS_JSON)
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            identity=bound_identity,
            grants=grants,
            source_fetcher=_stub_source_fetcher,
            pinned_versions=None,
        )
        agent = LiteratureReviewAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id=task_id,
            agent_type="literature_review",
            input_data={"query": "inflation"},
            context={},
        )

        result = await agent.execute(task)

        assert result.status == "failed"
        assert result.output.get("error_type") == "PromptBindingRefusedError"
        assert sent == []
        gemini.generate_content.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_durable_bound_mcp_identity_with_admitted_pins_on_integration_succeeds(
        self,
    ) -> None:
        now = datetime.now(UTC)
        run_id = "run-durable-pinned"
        task_id = "task-durable-pinned"
        outbound_hosts = tuple(
            sorted(
                set(MCP_TOOL_OUTBOUND_HOSTS[TOOL_ACADEMIC_SEARCH])
                | set(MCP_TOOL_OUTBOUND_HOSTS[TOOL_FORMAT_CITATIONS])
            )
        )
        authority = type(
            "_Authority",
            (),
            {
                "workers": (
                    WorkerAssignment(
                        worker_id="lit-worker",
                        worker_type="literature_review",
                        objective="Review literature",
                        output_schema={},
                        permission_scopes=("research:read",),
                        tool_allowlist=(
                            TOOL_ACADEMIC_SEARCH,
                            TOOL_FORMAT_CITATIONS,
                        ),
                        allowed_outbound_hosts=outbound_hosts,
                    ),
                ),
                "budget": ExecutionBudget(
                    max_cost_usd=1.0,
                    max_total_tokens=100_000,
                    max_tool_invocations=10,
                    max_parallel_tasks=1,
                    max_attempts_per_task=1,
                    task_timeout_seconds=60,
                ),
                "deadline": now + timedelta(minutes=10),
            },
        )()
        grants = PlanCapabilityIssuer.issue(
            authority, run_id=run_id, task_id=task_id, issued_at=now
        )
        bound_identity = ToolCallIdentity(
            run_id=run_id,
            task_id=task_id,
            attempt_id="attempt-durable-pinned",
            organization_id="org-durable-pinned",
        )
        lit_pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert lit_pin is not None
        admitted_pins = _pins(lit_pin)
        gemini, sent = _stub_gemini(LITERATURE_ANALYSIS_JSON)
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            identity=bound_identity,
            grants=grants,
            source_fetcher=_stub_source_fetcher,
            pinned_versions=admitted_pins,
        )
        agent = LiteratureReviewAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id=task_id,
            agent_type="literature_review",
            input_data={"query": "inflation"},
            context={},
        )

        result = await agent.execute(task)

        assert result.status == "success"
        assert len(sent) == 1

    @pytest.mark.asyncio
    async def test_task_without_run_id_uses_registry_and_sends(self) -> None:
        gemini, sent = _stub_gemini(LITERATURE_ANALYSIS_JSON)
        mcp = MCPIntegration(
            mcp_client=_stub_mcp_client(),
            enable_fallback=False,
            source_fetcher=_stub_source_fetcher,
        )
        agent = LiteratureReviewAgent(
            gemini_service=gemini,
            config={"mcp_integration": mcp},
        )
        task = AgentTask(
            id="lit-direct",
            agent_type="literature_review",
            input_data={"query": "inflation"},
            context={},
        )

        result = await agent.execute(task)

        assert result.status == "success"
        assert len(sent) == 1


class TestUnchangedCallersPassNoPrompt:
    @pytest.mark.asyncio
    async def test_citation_worker_calls_pass_no_prompt(self) -> None:
        boundary, recorded, _store = _recording_boundary()
        cit_client = _stub_mcp_client()
        cit_client.format_citations.return_value = {
            "success": True,
            "citations": [{"citation": "Lovelace, A. (2025). Test Paper."}],
            "style": "APA",
            "total_sources": 1,
        }
        mcp = MCPIntegration(
            mcp_client=cit_client,
            enable_fallback=False,
            boundary=boundary,
        )
        agent = CitationAgent(config={"mcp_integration": mcp})
        task = AgentTask(
            id="cit-unchanged",
            agent_type="citation",
            input_data={
                "sources": [
                    {
                        "title": "Test Paper",
                        "authors": ["Ada Lovelace"],
                        "year": 2025,
                    }
                ],
                "style": "APA",
            },
        )

        result = await agent.execute(task)

        assert result.status == "success"
        assert len(recorded) == 2
        assert all(c.tool_name == "mcp.format_citations" for c in recorded)
        assert all(c.prompt is None for c in recorded)

    @pytest.mark.asyncio
    async def test_data_analysis_tool_call_passes_no_prompt(self) -> None:
        boundary, recorded, _store = _recording_boundary()
        agent = DataAnalysisAgent(
            gemini_service=AsyncMock(
                generate_content=AsyncMock(
                    side_effect=[
                        '{"tool_call": {"name": "arithmetic", "arguments": {"expression": "2 + 2"}}}',
                        "The total is 4.",
                    ]
                )
            )
        )
        registry = agent._get_tool_registry()
        original_invoke = registry.boundary.invoke

        async def _spy_invoke(*args: Any, **kwargs: Any) -> ToolOutcome:
            recorded.append(
                _RecordedCall(
                    tool_name=str(kwargs["tool_name"]),
                    prompt=kwargs.get("prompt"),
                    pinned_versions=kwargs.get("pinned_versions"),
                )
            )
            return await original_invoke(*args, **kwargs)

        object.__setattr__(registry.boundary, "invoke", _spy_invoke)
        task = AgentTask(
            id="da-unchanged",
            agent_type="data_analysis",
            input_data={"query": "Compute 2 + 2"},
        )

        result = await agent.execute(task)

        assert result.status == "success"
        assert len(recorded) == 1
        assert recorded[0].tool_name == "arithmetic"
        assert recorded[0].prompt is None
        assert boundary is not None


class TestPlanPathCompletesWithAdmittedPins:
    @pytest.mark.asyncio
    async def test_plan_path_run_succeeds_and_records_prompt_bindings(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'plan_path.db'}")
        tables = [
            AgentRun.__table__,
            AgentRunTask.__table__,
            AgentTaskAttempt.__table__,
            AgentCapabilityGrant.__table__,
            AgentRunConfigSnapshot.__table__,
            AgentRunEvent.__table__,
            AgentRunEventOutbox.__table__,
            AgentToolInvocation.__table__,
            AgentArtifact.__table__,
            AgentEvidence.__table__,
            AgentClaimSupport.__table__,
            Experiment.__table__,
            ExperimentVariant.__table__,
            ExperimentAssignment.__table__,
            ModelCallReservation.__table__,
            WorkflowCheckpoint.__table__,
        ]
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=tables)

        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        org_id = str(uuid.uuid4())
        run_id = f"plan-prompt-run-{uuid.uuid4().hex[:8]}"
        authority_id = "auth-n10-plan"
        now = datetime.now(UTC)

        outbound_hosts = tuple(
            sorted(
                set(MCP_TOOL_OUTBOUND_HOSTS[TOOL_ACADEMIC_SEARCH])
                | set(MCP_TOOL_OUTBOUND_HOSTS[TOOL_SOURCE_FETCH])
                | set(MCP_TOOL_OUTBOUND_HOSTS[TOOL_FORMAT_CITATIONS])
            )
        )
        raw_binding = ExecutionAuthorityBinding.create_for_test(
            authority_id=authority_id,
            authority_version="1",
            run_id=run_id,
            workflow_definition_id="workflow-n10",
            routing_policy_id="policy-n10",
            strategy="balanced",
            collaboration_mode="hierarchical",
            domains=("research",),
            supervisor_id="supervisor-1",
            supervisor_type="research",
            workers=(
                WorkerAssignment(
                    worker_id="worker-lit",
                    worker_type="literature_review",
                    objective="Find and analyze sources",
                    output_schema={},
                    permission_scopes=("research:read",),
                    tool_allowlist=(
                        TOOL_ACADEMIC_SEARCH,
                        TOOL_SOURCE_FETCH,
                        "citation.resolve_doi",
                        TOOL_FORMAT_CITATIONS,
                    ),
                    allowed_outbound_hosts=outbound_hosts,
                ),
            ),
            edges=(
                RoutingEdge(
                    source_node_id="supervisor-1",
                    target_node_id="worker-lit",
                    relation="delegates",
                ),
            ),
            provider_model_policy=ProviderModelPolicy(
                primary=ProviderModelRoute(provider="gemini", model="gemini-2.5-pro"),
                fallback_mode=FallbackMode.FAIL_CLOSED,
                fallbacks=(),
                provider_allowlist=("gemini",),
                model_allowlist=("gemini-2.5-pro",),
            ),
            budget=ExecutionBudget(
                max_cost_usd=1.0,
                max_total_tokens=100_000,
                max_tool_invocations=10,
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=60,
            ),
            stop_conditions=("complete",),
            evaluator_requirements=(),
            deadline=now + timedelta(minutes=10),
            compiled_at=now,
        )
        binding = dataclasses.replace(
            raw_binding,
            run=raw_binding.run.model_copy(
                update={
                    "tenant_id": org_id,
                    "idempotency_key": f"idem-{run_id}",
                }
            ),
        )

        monkeypatch.setattr(
            bridge_module.settings,
            "SOURCE_SNAPSHOT_DIR",
            str(tmp_path / "snaps"),
        )
        monkeypatch.setattr(
            settings,
            "TOOL_BOUNDARY_REPLAY_HMAC_KEY",
            "test-replay-hmac-key-for-plan-path-0001",
        )
        recorded_boundary_calls: list[_RecordedCall] = []
        stub_client = _stub_mcp_client()

        def _make_plan_mcp(**kwargs: Any) -> MCPIntegration:
            integration = MCPIntegration(
                mcp_client=stub_client,
                source_fetcher=_stub_source_fetcher,
                **kwargs,
            )
            original_invoke = integration.boundary.invoke

            async def _spy_invoke(*args: Any, **call_kwargs: Any) -> ToolOutcome:
                recorded_boundary_calls.append(
                    _RecordedCall(
                        tool_name=str(call_kwargs["tool_name"]),
                        prompt=call_kwargs.get("prompt"),
                        pinned_versions=call_kwargs.get("pinned_versions"),
                    )
                )
                return await original_invoke(*args, **call_kwargs)

            object.__setattr__(integration.boundary, "invoke", _spy_invoke)
            return integration

        monkeypatch.setattr(bridge_module, "MCPIntegration", _make_plan_mcp)
        monkeypatch.setattr(
            ModelRouter,
            "route_and_generate",
            AsyncMock(side_effect=AssertionError("live provider forbidden")),
        )

        sent: list[str] = []

        class _StubProvider:
            def estimate_cost(
                self, _prompt: int, _completion: int, _model: str
            ) -> float:
                return 0.001

            def _get_model_context_window(self, _model: str) -> int:
                return 100_000

        class _StubRouter:
            registry = type("_Reg", (), {"providers": {"gemini": _StubProvider()}})()

            async def route_and_generate(
                self, request: Any, *, routing_decision: dict[str, Any]
            ) -> ModelResponse:
                sent.append(request.prompt)
                shown_refs = [
                    line.split("Ref:", 1)[1].strip()
                    for line in (request.prompt or "").splitlines()
                    if line.startswith("Ref:")
                ]
                reply = json.dumps(
                    {
                        "literature_analysis": {
                            "key_findings": [
                                {
                                    "finding": "Graph models improve forecasting accuracy.",
                                    "refs": shown_refs[:1],
                                }
                            ],
                            "research_gaps": ["Limited cross-market evaluation."],
                            "methodologies_used": ["Time-series cross-validation"],
                            "quality_assessment": "Strong empirical grounding.",
                        }
                    }
                )
                return ModelResponse(
                    request_id=request.request_id,
                    content=reply,
                    model_name="gemini-2.5-pro",
                    provider="gemini",
                    prompt_tokens=100,
                    completion_tokens=50,
                    total_tokens=150,
                    success=True,
                )

        monkeypatch.setattr(
            "src.api.services.direct_execution_service.configured_providers",
            lambda: {"gemini": True},
        )
        monkeypatch.setattr(
            LLMWorkerAgentBase,
            "_select_generation_route",
            lambda _self, _task: _GenerationRoute(
                router=_StubRouter(),
                routing_decision={
                    "primary_model": {
                        "provider": "gemini",
                        "name": "gemini-2.5-pro",
                    },
                    "fallback_models": [],
                },
                fail_closed=True,
            ),
        )

        router = AsyncMock()
        router.route.return_value = _routing_stub(binding)
        service = DirectExecutionService(
            masr_router=router,
            gemini_service=AsyncMock(),
            session_factory=session_factory,
            execution_authority_resolver=MappingExecutionAuthorityResolver(
                {(authority_id, "1"): binding}
            ),
        )
        try:
            project = ResearchProject(
                title="N10 Plan Path",
                query=ResearchQuery(
                    text="Do graph neural networks forecast inflation?",
                    domains=["research"],
                    depth_level=ResearchDepth.COMPREHENSIVE,
                ),
                user_id="user-n10",
                scope=ResearchScope(max_sources=5),
            )
            execution_id = await service.start_research_execution(
                project,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=authority_id, authority_version="1"
                ),
                organization_id=org_id,
            )
            for _ in range(200):
                if service.active_executions[execution_id].status in (
                    "completed",
                    "failed",
                ):
                    break
                await asyncio.sleep(0.02)

            status = service.active_executions[execution_id]
            assert status.status == "completed", f"run failed: {status.errors}"
            assert status.pinned_versions is not None
            assert len(sent) == 1

            expected_rendered_sha = hashlib.sha256(sent[0].encode("utf-8")).hexdigest()
            lit_pin = agent_prompts.get_agent_prompt_pin("literature_review")
            assert lit_pin is not None

            await _assert_plan_path_invocations(
                session_factory=session_factory,
                run_id=run_id,
                recorded_boundary_calls=recorded_boundary_calls,
                admitted_pins=status.pinned_versions,
                lit_pin=lit_pin,
                expected_rendered_sha=expected_rendered_sha,
            )
        finally:
            await service.close()
            await engine.dispose()


async def _assert_plan_path_invocations(
    *,
    session_factory: async_sessionmaker[Any],
    run_id: str,
    recorded_boundary_calls: list[_RecordedCall],
    admitted_pins: PinnedVersions,
    lit_pin: PinnedComponentVersion,
    expected_rendered_sha: str,
) -> None:
    expected_tools = {
        TOOL_ACADEMIC_SEARCH,
        TOOL_SOURCE_FETCH,
        "citation.resolve_doi",
        TOOL_FORMAT_CITATIONS,
    }
    by_tool = {call.tool_name: call for call in recorded_boundary_calls}
    assert set(by_tool) == expected_tools
    assert all(
        call.pinned_versions == admitted_pins for call in recorded_boundary_calls
    )
    assert by_tool[TOOL_ACADEMIC_SEARCH].prompt is None
    assert by_tool[TOOL_SOURCE_FETCH].prompt is None
    assert by_tool["citation.resolve_doi"].prompt is None
    for tool in (TOOL_FORMAT_CITATIONS,):
        carried = by_tool[tool].prompt
        assert carried is not None
        assert carried.binding.prompt_id == lit_pin.component_id
        assert carried.binding.template_sha256 == lit_pin.content_sha256
        assert carried.binding.rendered_sha256 == expected_rendered_sha

    async with session_factory() as session:
        persisted_rows = (
            (
                await session.execute(
                    select(AgentToolInvocation).where(
                        AgentToolInvocation.run_id == run_id
                    )
                )
            )
            .scalars()
            .all()
        )
    persisted = {
        row.tool_name: row for row in persisted_rows if row.status == "succeeded"
    }
    assert set(persisted) == expected_tools
    assert persisted[TOOL_ACADEMIC_SEARCH].producer_kind == ProducerKind.SYSTEM.value
    assert persisted[TOOL_ACADEMIC_SEARCH].prompt_id is None
    assert persisted[TOOL_SOURCE_FETCH].producer_kind == ProducerKind.SYSTEM.value
    assert persisted[TOOL_SOURCE_FETCH].prompt_id is None
    assert persisted["citation.resolve_doi"].producer_kind == ProducerKind.SYSTEM.value
    assert persisted["citation.resolve_doi"].prompt_id is None
    for tool in (TOOL_FORMAT_CITATIONS,):
        row = persisted[tool]
        assert row.producer_kind == ProducerKind.MODEL_TURN.value
        assert row.prompt_id == lit_pin.component_id
        assert row.prompt_version == lit_pin.version
        assert row.template_sha256 == lit_pin.content_sha256
        assert row.rendered_sha256 == expected_rendered_sha


@dataclass
class _AllocStub:
    supervisor_type: str
    worker_types: list[str]
    worker_count: int


@dataclass
class _ComplexityStub:
    domains: list[str]
    decomposition: None = None
    level: str = "moderate"
    score: float = 0.5


@dataclass
class _ModelStub:
    provider: str
    model_name: str


@dataclass
class _OptimizationStub:
    primary_model: _ModelStub
    fallback_models: list[Any]


@dataclass
class _RoutingDecisionStub:
    query_id: str
    routing_strategy: RoutingStrategy
    collaboration_mode: str
    supervisor_type: str
    agent_allocation: _AllocStub
    complexity_analysis: _ComplexityStub
    optimization_result: _OptimizationStub
    estimated_cost: float = 0.01
    estimated_latency_ms: int = 1000
    estimated_quality: float = 0.9
    confidence_score: float = 0.9
    context: dict[str, Any] = dataclasses.field(default_factory=dict)


def _routing_stub(binding: ExecutionAuthorityBinding) -> _RoutingDecisionStub:
    return _RoutingDecisionStub(
        query_id="n10-query",
        routing_strategy=RoutingStrategy(binding.routing_policy.strategy),
        collaboration_mode=binding.routing_policy.collaboration_mode,
        supervisor_type=binding.supervisor_type,
        agent_allocation=_AllocStub(
            supervisor_type=binding.supervisor_type,
            worker_types=[w.worker_type for w in binding.workers],
            worker_count=len(binding.workers),
        ),
        complexity_analysis=_ComplexityStub(
            domains=list(binding.domains),
        ),
        optimization_result=_OptimizationStub(
            primary_model=_ModelStub(
                provider=binding.provider_model_policy.primary.provider,
                model_name=binding.provider_model_policy.primary.model,
            ),
            fallback_models=[],
        ),
    )
