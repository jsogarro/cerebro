"""Deterministic test-only adapter seams for the offline fixture workbench.

Plugs into the provider component registry and academic search tool seam only
when imported by ``tests.e2e.stack_app`` (used by ``docker-compose.e2e.yml``
and ``scripts/run_fixture_workbench.sh``). Every run still traverses real HTTP
routing, ``WorkflowLaunchService`` admission, ``DirectExecutionService``
persistence, ``LiteratureReviewAgent``, ``ToolBoundary`` grant/audit checks,
``SearchEvidenceRecorder``, ``FilesystemSnapshotStore``, ``research_report``
persistence, and ``ClaimSupportEvaluationService`` containment evaluation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

from src.agents import llm_worker_base
from src.agents.integrations import mcp_tool_specs
from src.agents.verification_agent import VERIFICATION_INSTRUCTIONS
from src.ai_brain.providers.base_provider import (
    BaseProvider,
    ModelCapability,
    ModelRequest,
    ModelResponse,
)
from src.api.services import component_catalog
from src.core.acquisition.search_result import source_text
from src.mcp.tools.citation_tool import CitationTool

FIXTURE_HOLD_SENTINEL: Final[str] = "[fixture:hold-for-cancel]"
FIXTURE_REVISED_MARKER: Final[str] = "[fixture:revised]"
FIXTURE_PLANTED_ISSUE_MARKER: Final[str] = "FIXTURE-ISSUE-7f3a"
FIXTURE_SYNTHESIS_NARRATIVE: Final[str] = "FIXTURE-SYNTHESIS-NARRATIVE"
_SYNTHESIS_PROMPT_PREFIX: Final[str] = (
    "Synthesize the following outputs from multiple research agents."
)
FIXTURE_MANIFEST_PATH: Final[Path] = (
    Path(__file__).resolve().parent / "fixtures" / "claim_support_manifest.json"
)

FIXTURE_SOURCE_TITLE: Final[str] = (
    "Controlled Spatiotemporal Graph Benchmark for Quarterly Corporate Revenue"
)
FIXTURE_SOURCE_ABSTRACT: Final[str] = (
    "Across five controlled corporate filings, spatiotemporal graph neural "
    "network benchmark cohorts reduced quarterly revenue forecast error by "
    "14 percent relative to autoregressive baselines under identical feature budgets."
)
FIXTURE_SOURCE_RECORD: Final[dict[str, Any]] = {
    "id": "fixture-stgnn-2026-001",
    "source": "arxiv",
    "title": FIXTURE_SOURCE_TITLE,
    "abstract": FIXTURE_SOURCE_ABSTRACT,
    "authors": ["Fixture Researcher"],
    "year": 2026,
    "venue": "Controlled Fixture Archive",
    "url": "https://fixture.cerebro.local/papers/stgnn-revenue-2026",
    "doi": "10.5555/cerebro-fixture-001",
    "relevance_score": 0.98,
}
FIXTURE_SOURCE_TEXT: Final[str] = source_text(FIXTURE_SOURCE_RECORD)
FIXTURE_SOURCE_SHA256: Final[str] = hashlib.sha256(
    FIXTURE_SOURCE_TEXT.encode("utf-8")
).hexdigest()

FIXTURE_SUPPORTED_CLAIM: Final[str] = (
    "Synthetic ST-GNN benchmark cohorts reduced quarterly revenue forecast error "
    "by 14 percent across five controlled filings."
)
FIXTURE_EXACT_QUOTE: Final[str] = (
    "reduced quarterly revenue forecast error by 14 percent"
)


class FixtureAcademicSearchTool:
    """Deterministic zero-network search tool returning the synthetic source."""

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        query = str(kwargs.get("query") or "")
        databases = list(kwargs.get("databases") or ["arxiv"])
        if not query:
            return {"success": False, "error": "Query is required"}
        payload: dict[str, Any] = {
            "success": True,
            "results": [dict(FIXTURE_SOURCE_RECORD)],
            "query": query,
            "total": 1,
            "filters_applied": {},
            "excluded": {"out_of_range": 0, "unknown_year": 0},
        }
        if len(databases) == 1:
            payload["source"] = databases[0]
        else:
            payload["sources"] = databases
        return payload


class FixtureDeepSeekProvider(BaseProvider):
    """Deterministic zero-network provider for offline fixture runs."""

    def _get_provider_name(self) -> str:
        return "deepseek"

    def _get_supported_capabilities_legacy(self) -> list[ModelCapability]:
        return [
            ModelCapability.TEXT_GENERATION,
            ModelCapability.CHAT,
            ModelCapability.ANALYSIS,
            ModelCapability.REASONING,
        ]

    def _get_supported_models_legacy(self) -> list[str]:
        return [
            "deepseek-v3",
            "deepseek-chat",
            "deepseek-reasoner",
            "deepseek-coder",
            "deepseek-math",
        ]

    def _get_model_context_window_legacy(self, model_name: str) -> int:
        return 64_000

    def _get_model_cost_legacy(self, model_name: str) -> float:
        return 0.0

    def estimate_cost(
        self, prompt_tokens: int, completion_tokens: int, model_name: str | None
    ) -> Decimal:
        # Offline fixture provider uses explicit fixture rates rather than published pricing.
        total_tokens = prompt_tokens + completion_tokens
        cost_per_1k = self._get_model_cost(model_name or "")
        return Decimal(str((total_tokens / 1000) * cost_per_1k))

    async def generate(
        self, request: ModelRequest, model_name: str | None = None
    ) -> ModelResponse:
        prompt = request.prompt or ""
        if FIXTURE_HOLD_SENTINEL in prompt:
            await asyncio.sleep(30)

        if prompt.startswith(VERIFICATION_INSTRUCTIONS):
            reviewed = prompt[len(VERIFICATION_INSTRUCTIONS) :]
            if FIXTURE_REVISED_MARKER in reviewed:
                content = "VERDICT: PASS\nISSUES: None"
            else:
                content = (
                    "VERDICT: REVISE\n"
                    "ISSUES:\n"
                    f"1. {FIXTURE_PLANTED_ISSUE_MARKER} planted free text (high): replace it."
                )
        elif prompt.startswith("You are a writer."):
            if "<REVISION_FEEDBACK" in prompt:
                content = (
                    "Fixture draft addressing the research objective. "
                    f"{FIXTURE_REVISED_MARKER}"
                )
            else:
                content = "Fixture draft addressing the research objective."
        elif prompt.startswith(_SYNTHESIS_PROMPT_PREFIX):
            narrative = (
                f"{FIXTURE_SYNTHESIS_NARRATIVE} {FIXTURE_REVISED_MARKER}"
                if FIXTURE_REVISED_MARKER in prompt
                else FIXTURE_SYNTHESIS_NARRATIVE
            )
            synthesis_payload = {
                "integrated_findings": [
                    "Controlled fixture finding integrated from the upstream draft."
                ],
                "cross_agent_patterns": [],
                "conflict_resolutions": [],
                "meta_insights": [
                    "Controlled fixture meta-insight grounded in the verified draft."
                ],
                "comprehensive_narrative": narrative,
                "confidence_assessment": "High confidence within the controlled fixture run.",
            }
            content = json.dumps(synthesis_payload, sort_keys=True)
        else:
            shown_refs = [
                line.split("Ref:", 1)[1].strip()
                for line in prompt.splitlines()
                if line.startswith("Ref:")
            ]
            payload = {
                "literature_analysis": {
                    "key_findings": [
                        {
                            "finding": (
                                f"Fixture synthesis begins. {FIXTURE_SUPPORTED_CLAIM} "
                                "Further external validation remains outside this controlled fixture."
                            ),
                            "refs": shown_refs[:1],
                        }
                    ],
                    "research_gaps": [
                        "Live macroeconomic regime shifts are excluded from the controlled fixture corpus."
                    ],
                    "methodologies_used": ["Controlled fixture synthesis"],
                    "quality_assessment": "Grounded in the pinned synthetic fixture snapshot.",
                }
            }
            content = json.dumps(payload, sort_keys=True)

        response = ModelResponse(
            request_id=request.request_id,
            content=content,
            model_name=model_name or "deepseek-v3",
            provider=self.provider_name,
            prompt_tokens=120,
            completion_tokens=60,
            total_tokens=180,
            latency_ms=1,
            confidence_score=0.95,
            success=True,
            cost_estimate=0.0,
            finish_reason="stop",
        )
        return await self._postprocess_response(response, request)


class FixtureCitationTool(CitationTool):
    """Deterministic zero-network citation tool for offline fixture runs."""

    async def resolve_doi_record(
        self,
        doi: str,
        *,
        allowed_hosts: Any = None,
    ) -> dict[str, Any]:
        del doi, allowed_hosts
        return {"resolved": False, "reason": "not_found", "record": None}


def _fixture_academic_search(self: mcp_tool_specs.ResearchToolSet) -> Any:
    if self._academic_search is None:
        self._academic_search = FixtureAcademicSearchTool()
    return self._academic_search


def _fixture_citation_tool(self: mcp_tool_specs.ResearchToolSet) -> Any:
    if self._citation is None:
        self._citation = FixtureCitationTool()
    return self._citation


_FIXTURE_ACADEMIC_SEARCH_PROPERTY = property(_fixture_academic_search)
_FIXTURE_CITATION_PROPERTY = property(_fixture_citation_tool)


def install_fixture_workbench_adapters() -> None:
    """Register the deterministic provider and search seams for fixture runs."""
    component_catalog._PROVIDER_COMPONENTS["deepseek"] = FixtureDeepSeekProvider
    component_catalog.get_default_component_registry.cache_clear()
    llm_worker_base._PLAN_ROUTERS.clear()
    mcp_tool_specs.ResearchToolSet.academic_search = (  # type: ignore[assignment]
        _FIXTURE_ACADEMIC_SEARCH_PROPERTY
    )
    mcp_tool_specs.ResearchToolSet.citation = (  # type: ignore[assignment]
        _FIXTURE_CITATION_PROPERTY
    )


def is_fixture_workbench_installed() -> bool:
    """Return True only while all deterministic fixture adapters are active."""
    return (
        component_catalog._PROVIDER_COMPONENTS.get("deepseek")
        is FixtureDeepSeekProvider
        and mcp_tool_specs.ResearchToolSet.academic_search
        is _FIXTURE_ACADEMIC_SEARCH_PROPERTY
        and mcp_tool_specs.ResearchToolSet.citation is _FIXTURE_CITATION_PROPERTY
    )
