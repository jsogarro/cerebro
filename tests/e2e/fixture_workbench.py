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
import os
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Final
from urllib.parse import unquote, urlparse

import httpx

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
from src.core.acquisition import fetch_tool
from src.core.acquisition.search_result import source_text
from src.core.config import settings
from src.mcp.tools.citation_tool import CitationTool

FIXTURE_HOLD_SENTINEL: Final[str] = "[fixture:hold-for-cancel]"
FIXTURE_REVISED_MARKER: Final[str] = "[fixture:revised]"
FIXTURE_PLANTED_ISSUE_MARKER: Final[str] = "FIXTURE-ISSUE-7f3a"
FIXTURE_SYNTHESIS_NARRATIVE: Final[str] = "FIXTURE-SYNTHESIS-NARRATIVE"
FIXTURE_CONTRADICTORY_SENTINEL: Final[str] = "[fixture:contradictory]"
FIXTURE_INSUFFICIENT_SENTINEL: Final[str] = "[fixture:insufficient]"
FIXTURE_PROVIDER_FAILURE_SENTINEL: Final[str] = "[fixture:provider-failure]"
FIXTURE_LATE_ASSESSMENT_SENTINEL: Final[str] = "[fixture:late-assessment]"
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
FIXTURE_V2_PASSAGE_1_QUOTE: Final[str] = (
    "spatiotemporal graph cohorts reduced quarterly revenue forecast error by 14 percent"
)
FIXTURE_V2_PASSAGE_2_QUOTE: Final[str] = (
    "rolling calibration held median absolute deviation below 2.1 percent across volatile quarters"
)
FIXTURE_V2_SHARED_QUOTE: Final[str] = (
    "hierarchical cross-company pooling stabilized forecast variance during supply shocks"
)
FIXTURE_V2_CONTRADICTION_QUOTE: Final[str] = (
    "spatiotemporal graph cohorts increased quarterly revenue forecast error by 9 percent under regime breaks"
)
FIXTURE_V2_METADATA_SENTINEL: Final[str] = (
    "Metadata sentinel sentence must never appear as a material claim."
)
FIXTURE_V2_ARXIV_ABS_URL: Final[str] = "https://arxiv.org/abs/2601.00001"
FIXTURE_V2_ARXIV_PDF_URL: Final[str] = "https://arxiv.org/pdf/2601.00001.pdf"


def _build_two_page_pdf(page1: str, page2: str) -> bytes:
    """Build a minimal valid 2-page PDF so real PDF extraction yields 2 distinct passages."""

    def _esc(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    s1 = f"BT /F1 12 Tf 72 720 Td ({_esc(page1)}) Tj ET".encode("ascii")
    s2 = f"BT /F1 12 Tf 72 720 Td ({_esc(page2)}) Tj ET".encode("ascii")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >> endobj\n",
        b"4 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >> endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        b"6 0 obj << /Length "
        + str(len(s1)).encode()
        + b" >> stream\n"
        + s1
        + b"\nendstream endobj\n",
        b"7 0 obj << /Length "
        + str(len(s2)).encode()
        + b" >> stream\n"
        + s2
        + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


FIXTURE_V2_PDF_BYTES: Final[bytes] = _build_two_page_pdf(
    (
        "Section 1 sleep and memory literature benchmark: "
        f"{FIXTURE_V2_PASSAGE_1_QUOTE} relative to autoregressive baselines."
    ),
    (
        "Section 2 sleep and memory literature calibration: "
        f"{FIXTURE_V2_PASSAGE_2_QUOTE} across longitudinal releases."
    ),
)

FIXTURE_V2_SOURCE_1: Final[dict[str, Any]] = {
    **FIXTURE_SOURCE_RECORD,
    "url": FIXTURE_V2_ARXIV_ABS_URL,
    "abstract": (
        f"{FIXTURE_SOURCE_ABSTRACT} "
        "This controlled sleep and memory literature benchmark evaluates both primary "
        "forecast error reduction and secondary out-of-sample rolling calibration "
        "across longitudinal cohorts under matched feature budgets, reporting distinct "
        "passage-level findings for both error reduction and calibration stability."
    ),
}
FIXTURE_V2_SOURCE_2: Final[dict[str, Any]] = {
    "id": "fixture-stgnn-2026-002",
    "source": "arxiv",
    "title": "Hierarchical Cross-Company Pooling for Revenue Forecast Stability",
    "abstract": (
        f"Across multi-sector panels, {FIXTURE_V2_SHARED_QUOTE} "
        "without requiring proprietary macroeconomic covariates."
    ),
    "authors": ["Fixture Coauthor"],
    "year": 2026,
    "venue": "Controlled Fixture Archive",
    "url": "https://fixture.cerebro.local/papers/hierarchical-pooling-2026",
    "doi": "10.5555/cerebro-fixture-002",
    "relevance_score": 0.94,
}
FIXTURE_V2_SOURCE_3_UNCITED: Final[dict[str, Any]] = {
    "id": "fixture-stgnn-2026-003",
    "source": "arxiv",
    "title": "Auxiliary Uncited Macroeconomic Baseline Notes",
    "abstract": (
        "Auxiliary macroeconomic baseline notes retrieved for context and intentionally "
        "excluded from all cited report findings."
    ),
    "authors": ["Fixture Observer"],
    "year": 2025,
    "venue": "Controlled Fixture Archive",
    "url": "https://fixture.cerebro.local/papers/uncited-macro-notes-2025",
    "doi": "10.5555/cerebro-fixture-003",
    "relevance_score": 0.72,
}
FIXTURE_V2_CONTRADICTORY_SOURCE: Final[dict[str, Any]] = {
    "id": "fixture-stgnn-2026-contra",
    "source": "arxiv",
    "title": "Regime-Break Counterexample for Spatiotemporal Revenue Models",
    "abstract": (
        f"Contrary to benign-period benchmarks, {FIXTURE_V2_CONTRADICTION_QUOTE} "
        "relative to simple seasonal autoregressive baselines."
    ),
    "authors": ["Fixture Skeptic"],
    "year": 2026,
    "venue": "Controlled Fixture Archive",
    "url": "https://fixture.cerebro.local/papers/regime-break-contra-2026",
    "doi": "10.5555/cerebro-fixture-contra",
    "relevance_score": 0.96,
}

_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass
class _FixtureState:
    model_call_count: int = 0
    external_request_count: int = 0
    orig_async_handle_request: Any = None
    orig_sync_handle_request: Any = None
    orig_hardened_fetch: Any = None
    orig_configured_providers: Any = None


_STATE = _FixtureState()


def get_fixture_model_call_count() -> int:
    """Return the number of fixture provider generate calls since process start."""
    return _STATE.model_call_count


def get_fixture_external_request_count() -> int:
    """Return the number of blocked non-loopback HTTP requests."""
    return _STATE.external_request_count


def reset_fixture_counters() -> None:
    """Reset process-local fixture telemetry counters."""
    _STATE.model_call_count = 0
    _STATE.external_request_count = 0


def _is_loopback_host(host: str | None) -> bool:
    return (host or "").strip().lower() in _LOOPBACK_HOSTS


def install_fixture_outbound_guard() -> None:
    """Block all non-loopback httpx requests in offline fixture mode."""
    if _STATE.orig_async_handle_request is None:
        orig_async = httpx.AsyncHTTPTransport.handle_async_request
        _STATE.orig_async_handle_request = orig_async

        async def _guarded_async_handle(
            self: httpx.AsyncHTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            if not _is_loopback_host(request.url.host):
                _STATE.external_request_count += 1
                raise httpx.ConnectError(
                    f"Outbound HTTP blocked in fixture mode: {request.url}",
                    request=request,
                )
            response: httpx.Response = await orig_async(self, request)
            return response

        httpx.AsyncHTTPTransport.handle_async_request = _guarded_async_handle  # type: ignore[method-assign]

    if _STATE.orig_sync_handle_request is None:
        orig_sync = httpx.HTTPTransport.handle_request
        _STATE.orig_sync_handle_request = orig_sync

        def _guarded_sync_handle(
            self: httpx.HTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            if not _is_loopback_host(request.url.host):
                _STATE.external_request_count += 1
                raise httpx.ConnectError(
                    f"Outbound HTTP blocked in fixture mode: {request.url}",
                    request=request,
                )
            response: httpx.Response = orig_sync(self, request)
            return response

        httpx.HTTPTransport.handle_request = _guarded_sync_handle  # type: ignore[method-assign]


def uninstall_fixture_outbound_guard() -> None:
    """Restore original httpx transports when tearing down unit tests."""
    if _STATE.orig_async_handle_request is not None:
        httpx.AsyncHTTPTransport.handle_async_request = _STATE.orig_async_handle_request  # type: ignore[method-assign]
        _STATE.orig_async_handle_request = None
    if _STATE.orig_sync_handle_request is not None:
        httpx.HTTPTransport.handle_request = _STATE.orig_sync_handle_request  # type: ignore[method-assign]
        _STATE.orig_sync_handle_request = None


def is_outbound_network_blocked() -> bool:
    """Return True when the non-loopback httpx outbound guard is active."""
    return (
        _STATE.orig_async_handle_request is not None
        and _STATE.orig_sync_handle_request is not None
    )


def _parse_prompt_sources(
    prompt: str,
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Extract ordered source refs, passage tokens, and per-ref passage tokens."""
    refs: list[str] = []
    tokens: list[str] = []
    by_ref: dict[str, list[str]] = {}
    current_ref: str | None = None
    for raw_line in prompt.splitlines():
        line = raw_line.strip()
        if line.startswith("Ref:"):
            current_ref = line.split("Ref:", 1)[1].strip()
            refs.append(current_ref)
            by_ref.setdefault(current_ref, [])
        elif line.startswith("PassageRef:"):
            tok = line.split("PassageRef:", 1)[1].strip()
            tokens.append(tok)
            if current_ref is not None:
                by_ref.setdefault(current_ref, []).append(tok)
        elif line.startswith("Passage [") and "]" in line:
            tok = line.split("Passage [", 1)[1].split("]", 1)[0].strip()
            tokens.append(tok)
            if current_ref is not None:
                by_ref.setdefault(current_ref, []).append(tok)
    return refs, tokens, by_ref


def _build_v2_literature_payload(prompt: str) -> dict[str, Any]:
    refs, tokens, by_ref = _parse_prompt_sources(prompt)
    mutation = os.environ.get("FIXTURE_MUTATION", "").strip().lower()

    if FIXTURE_CONTRADICTORY_SENTINEL in prompt:
        first_ref = tokens[0] if tokens else (refs[0] if refs else "")
        return {
            "literature_analysis": {
                "key_findings": [
                    {
                        "finding": (
                            f"Fixture claim asserts {FIXTURE_V2_PASSAGE_1_QUOTE}, "
                            "which is directly contradicted by the cited regime-break passage."
                        ),
                        "refs": [first_ref] if first_ref else [],
                    }
                ],
                "research_gaps": [FIXTURE_V2_METADATA_SENTINEL],
                "methodologies_used": ["Controlled contradictory fixture synthesis"],
                "quality_assessment": "Contradictory passage fixture.",
            }
        }

    if FIXTURE_INSUFFICIENT_SENTINEL in prompt or (not refs and not tokens):
        return {
            "literature_analysis": {
                "key_findings": [],
                "research_gaps": [
                    "Insufficient retrieved evidence to support any literature finding."
                ],
                "methodologies_used": ["Controlled insufficient-evidence synthesis"],
                "quality_assessment": "Insufficient evidence.",
            }
        }

    multi_ref = next((ref for ref, toks in by_ref.items() if len(toks) >= 2), None)
    shared_ref = next(
        (
            toks[0]
            for ref, toks in by_ref.items()
            if ref != multi_ref and len(toks) >= 1
        ),
        None,
    )
    if multi_ref is not None:
        tok1, tok2 = by_ref[multi_ref][0], by_ref[multi_ref][1]
        finding1_refs = [tok1] + ([shared_ref] if shared_ref else [])
        finding2_refs = [tok2] + ([shared_ref] if shared_ref else [])
        if mutation == "drop-ref":
            finding2_refs = [shared_ref] if shared_ref else []
        elif mutation == "swap-locator":
            finding1_refs = [tok2] + ([shared_ref] if shared_ref else [])
            finding2_refs = [tok1] + ([shared_ref] if shared_ref else [])
        key_findings: list[dict[str, Any]] = [
            {
                "finding": (
                    f"Primary benchmark evidence shows {FIXTURE_V2_PASSAGE_1_QUOTE} "
                    f"while {FIXTURE_V2_SHARED_QUOTE}."
                ),
                "refs": finding1_refs,
            },
            {
                "finding": (
                    f"Secondary calibration evidence shows {FIXTURE_V2_PASSAGE_2_QUOTE} "
                    f"and confirms {FIXTURE_V2_SHARED_QUOTE}."
                ),
                "refs": finding2_refs,
            },
            {
                "finding": (
                    "Ambiguous source-level note citing the multi-passage benchmark "
                    "without selecting an individual passage."
                ),
                "refs": ([shared_ref] if shared_ref else []) + [multi_ref],
            },
        ]
    else:
        fallback_ref = tokens[0] if tokens else refs[0]
        key_findings = [
            {
                "finding": f"Fixture synthesis begins. {FIXTURE_SUPPORTED_CLAIM}",
                "refs": [] if mutation == "drop-ref" else [fallback_ref],
            }
        ]

    return {
        "literature_analysis": {
            "key_findings": key_findings,
            "research_gaps": [FIXTURE_V2_METADATA_SENTINEL],
            "methodologies_used": ["Controlled v2 fixture synthesis"],
            "quality_assessment": "Grounded in deterministic multi-passage fixture snapshots.",
        }
    }


class FixtureAcademicSearchTool:
    """Deterministic zero-network search tool returning synthetic sources."""

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        query = str(kwargs.get("query") or "")
        databases = list(kwargs.get("databases") or ["arxiv"])
        if not query:
            return {"success": False, "error": "Query is required"}

        if FIXTURE_INSUFFICIENT_SENTINEL in query:
            results: list[dict[str, Any]] = []
        elif FIXTURE_CONTRADICTORY_SENTINEL in query:
            results = [dict(FIXTURE_V2_CONTRADICTORY_SOURCE)]
        elif settings.RESEARCH_REPORT_V2_ENABLED:
            results = [
                dict(FIXTURE_V2_SOURCE_1),
                dict(FIXTURE_V2_SOURCE_2),
                dict(FIXTURE_V2_SOURCE_3_UNCITED),
            ]
        else:
            results = [dict(FIXTURE_SOURCE_RECORD)]

        payload: dict[str, Any] = {
            "success": True,
            "results": results,
            "query": query,
            "total": len(results),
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
        _STATE.model_call_count += 1
        prompt = request.prompt or ""
        if FIXTURE_HOLD_SENTINEL in prompt:
            await asyncio.sleep(30)
        if FIXTURE_PROVIDER_FAILURE_SENTINEL in prompt:
            raise RuntimeError("Fixture simulated provider outage")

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
            if (
                settings.RESEARCH_REPORT_V2_ENABLED
                or FIXTURE_CONTRADICTORY_SENTINEL in prompt
                or FIXTURE_INSUFFICIENT_SENTINEL in prompt
            ):
                payload = _build_v2_literature_payload(prompt)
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


async def _fixture_hardened_fetch(
    self: fetch_tool.HardenedHttpFetcher,
    request: Any,
    context: Any,
) -> fetch_tool.FetchedSource:
    uri = str(getattr(request, "source_uri", "") or "")
    if uri in {
        FIXTURE_V2_ARXIV_PDF_URL,
        FIXTURE_V2_ARXIV_PDF_URL.removesuffix(".pdf"),
        FIXTURE_V2_ARXIV_ABS_URL,
    }:
        return fetch_tool.FetchedSource(
            content=FIXTURE_V2_PDF_BYTES,
            media_type="application/pdf",
            final_uri=uri,
        )
    if _STATE.orig_hardened_fetch is not None:
        result: fetch_tool.FetchedSource = await _STATE.orig_hardened_fetch(
            self, request, context
        )
        return result
    raise RuntimeError(f"Fixture source fetcher has no entry for {uri}")


def _is_fixture_deepseek_provider(provider_cls: Any) -> bool:
    return isinstance(provider_cls, type) and issubclass(
        provider_cls, FixtureDeepSeekProvider
    )


def _fixture_configured_providers() -> dict[str, bool]:
    """Treat the explicitly installed offline DeepSeek adapter as configured without API keys."""
    base_fn = _STATE.orig_configured_providers
    configured = dict(base_fn()) if base_fn is not None else {}
    if _is_fixture_deepseek_provider(
        component_catalog._PROVIDER_COMPONENTS.get("deepseek")
    ) and bool(settings.DEEPSEEK_ENABLED):
        configured["deepseek"] = True
    return configured


def install_fixture_workbench_adapters() -> None:
    """Register the deterministic provider and search seams for fixture runs."""
    from src.api.routes import workflows as workflows_route
    from src.api.services import direct_execution_service
    from src.core import provider_readiness

    component_catalog._PROVIDER_COMPONENTS["deepseek"] = FixtureDeepSeekProvider
    component_catalog.get_default_component_registry.cache_clear()
    llm_worker_base._PLAN_ROUTERS.clear()
    if _STATE.orig_configured_providers is None:
        _STATE.orig_configured_providers = provider_readiness.configured_providers
    provider_readiness.configured_providers = _fixture_configured_providers
    direct_execution_service.configured_providers = _fixture_configured_providers
    workflows_route.configured_providers = _fixture_configured_providers
    mcp_tool_specs.ResearchToolSet.academic_search = (  # type: ignore[assignment]
        _FIXTURE_ACADEMIC_SEARCH_PROPERTY
    )
    mcp_tool_specs.ResearchToolSet.citation = (  # type: ignore[assignment]
        _FIXTURE_CITATION_PROPERTY
    )
    if _STATE.orig_hardened_fetch is None:
        _STATE.orig_hardened_fetch = fetch_tool.HardenedHttpFetcher.__call__
        fetch_tool.HardenedHttpFetcher.__call__ = _fixture_hardened_fetch  # type: ignore[method-assign]
    if os.environ.get("FIXTURE_BLOCK_OUTBOUND") == "1":
        install_fixture_outbound_guard()


def uninstall_fixture_provider_readiness() -> None:
    """Restore original configured_providers bindings when tearing down unit tests."""
    if _STATE.orig_configured_providers is not None:
        from src.api.routes import workflows as workflows_route
        from src.api.services import direct_execution_service
        from src.core import provider_readiness

        orig = _STATE.orig_configured_providers
        provider_readiness.configured_providers = orig
        direct_execution_service.configured_providers = orig
        workflows_route.configured_providers = orig
        _STATE.orig_configured_providers = None


def uninstall_fixture_source_fetcher() -> None:
    """Restore HardenedHttpFetcher.__call__ when tearing down unit tests."""
    if _STATE.orig_hardened_fetch is not None:
        fetch_tool.HardenedHttpFetcher.__call__ = _STATE.orig_hardened_fetch  # type: ignore[method-assign]
        _STATE.orig_hardened_fetch = None


async def should_defer_fixture_evaluation(
    dispatcher: Any,
    run_id: str,
    bypass_run_ids: set[str],
    *,
    organization_id: Any = None,
) -> bool:
    """Return True when a run's objective requests deferred late assessment."""
    if run_id in bypass_run_ids:
        return False
    from sqlalchemy import select

    from src.models.db.run_lifecycle import AgentRunTask
    from src.models.db.session import scope_to_organization
    from src.repositories.tenant_scope import normalize_organization_id

    stmt = select(AgentRunTask.objective).where(AgentRunTask.run_id == run_id)
    org_uuid = (
        normalize_organization_id(organization_id)
        if organization_id is not None
        else None
    )
    if org_uuid is not None:
        stmt = stmt.where(AgentRunTask.organization_id == org_uuid)

    async with dispatcher.session_factory() as session:
        if org_uuid is not None and hasattr(session, "sync_session"):
            scope_to_organization(session, org_uuid)
        objectives = (await session.execute(stmt)).scalars().all()
        return any(
            isinstance(obj, str) and FIXTURE_LATE_ASSESSMENT_SENTINEL in obj
            for obj in objectives
        )


def remove_snapshot_file_for_uri(
    storage_uri: str | None, snapshot_dir: str | None
) -> bool:
    """Remove a snapshot file addressed by a ``file://`` URI inside ``snapshot_dir``."""
    if not storage_uri or not snapshot_dir:
        return False
    snap_root = Path(snapshot_dir).resolve()
    parsed = urlparse(storage_uri)
    if parsed.scheme == "file":
        candidate = Path(unquote(parsed.path)).resolve()
    else:
        candidate = (snap_root / storage_uri).resolve()
    if not candidate.is_relative_to(snap_root) or not candidate.is_file():
        return False
    candidate.chmod(0o600)
    candidate.unlink()
    return True


@dataclass(frozen=True)
class PurgeEvidenceRequest:
    """Parameters for test-only fixture evidence purge."""

    run_id: str
    evidence_id: str
    organization_id: str
    mark_upload_purged: bool = False
    snapshot_dir: str | None = None


async def purge_fixture_evidence(
    session_factory: Any,
    request: PurgeEvidenceRequest,
    *,
    session_context: Any,
) -> tuple[int, dict[str, Any]]:
    """Delete a fixture snapshot file, and invalidate the snapshot row when requested."""
    from sqlalchemy import select

    from src.core.contracts import ArtifactStatus
    from src.models.db.artifact import AgentArtifact
    from src.models.db.evidence import AgentEvidence

    async with session_context(session_factory, request.organization_id) as session:
        evidence = (
            await session.execute(
                select(AgentEvidence).where(
                    AgentEvidence.run_id == request.run_id,
                    AgentEvidence.evidence_id == request.evidence_id,
                )
            )
        ).scalar_one_or_none()
        if evidence is None:
            return 404, {"detail": "evidence not found"}

        snapshot = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.artifact_id == evidence.snapshot_artifact_id
                )
            )
        ).scalar_one_or_none()
        removed_file = False
        if snapshot is not None:
            removed_file = remove_snapshot_file_for_uri(
                snapshot.storage_uri, request.snapshot_dir
            )
            if request.mark_upload_purged:
                snapshot.status = ArtifactStatus.INVALIDATED.value
                meta = dict(snapshot.metadata_ or {})
                meta["source_purged"] = True
                meta["invalidation_reason"] = "source_purged"
                snapshot.metadata_ = meta
                await session.commit()

    return 200, {
        "purged": True,
        "run_id": request.run_id,
        "evidence_id": request.evidence_id,
        "removed_file": removed_file,
    }


async def trigger_fixture_late_evaluation(
    session_factory: Any,
    *,
    run_id: str,
    organization_id: str,
    bypass_run_ids: set[str],
    session_context: Any,
    late_eval_gate: LateEvaluationGate | None = None,
    relay_wait_timeout_s: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    """Release deferred evaluation for a late-assessment fixture run and wait for completion."""
    from sqlalchemy import func, select

    from src.core.evaluation.dispatcher import EvaluationDispatcher
    from src.core.evaluation.events import EVALUATION_DESTINATION
    from src.core.evaluation.registry import build_default_registry
    from src.models.db.artifact import AgentArtifact
    from src.models.db.evaluation_result import AgentEvaluationResult
    from src.models.db.run_event import AgentRunEventOutbox, EventDeliveryStatus
    from src.models.db.run_lifecycle import AgentRun
    from src.repositories.tenant_scope import normalize_organization_id

    org_uuid = normalize_organization_id(organization_id)

    async def _latest_outbox_status() -> str | None:
        async with session_context(session_factory, organization_id) as session:
            return (
                await session.execute(
                    select(AgentRunEventOutbox.status)
                    .where(
                        AgentRunEventOutbox.organization_id == org_uuid,
                        AgentRunEventOutbox.run_id == run_id,
                        AgentRunEventOutbox.destination == EVALUATION_DESTINATION,
                    )
                    .order_by(AgentRunEventOutbox.id.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()

    async def _recorded_evaluation_count() -> int:
        async with session_context(session_factory, organization_id) as session:
            count = (
                await session.execute(
                    select(func.count(AgentEvaluationResult.id)).where(
                        AgentEvaluationResult.organization_id == org_uuid,
                        AgentEvaluationResult.run_id == run_id,
                    )
                )
            ).scalar_one()
            return int(count or 0)

    async with session_context(session_factory, organization_id) as session:
        run_row = (
            await session.execute(
                select(AgentRun).where(
                    AgentRun.run_id == run_id,
                    AgentRun.organization_id == org_uuid,
                )
            )
        ).scalar_one_or_none()
        if run_row is None or run_row.organization_id is None:
            return 404, {"detail": "run not found"}
        report = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.run_id == run_id,
                    AgentArtifact.kind == "research_report",
                )
            )
        ).scalar_one_or_none()
        org_id = str(run_row.organization_id)
        artifact_id = report.artifact_id if report is not None else None
        outbox_status = (
            await session.execute(
                select(AgentRunEventOutbox.status)
                .where(
                    AgentRunEventOutbox.organization_id == org_uuid,
                    AgentRunEventOutbox.run_id == run_id,
                    AgentRunEventOutbox.destination == EVALUATION_DESTINATION,
                )
                .order_by(AgentRunEventOutbox.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

    if late_eval_gate is not None:
        late_eval_gate.release(run_id)

    if outbox_status == EventDeliveryStatus.DELIVERED.value:
        written = await _recorded_evaluation_count()
        return 200, {"run_id": run_id, "written": written}

    if outbox_status is not None and late_eval_gate is not None:
        last_status: str | None = outbox_status
        deadline = asyncio.get_running_loop().time() + max(0.0, relay_wait_timeout_s)
        while True:
            last_status = await _latest_outbox_status()
            if last_status == EventDeliveryStatus.DELIVERED.value:
                written = await _recorded_evaluation_count()
                return 200, {"run_id": run_id, "written": written}
            if asyncio.get_running_loop().time() >= deadline:
                return 504, {
                    "detail": "timed out waiting for outbox evaluation delivery",
                    "run_id": run_id,
                    "outbox_status": last_status,
                }
            await asyncio.sleep(0.05)

    bypass_run_ids.add(run_id)
    try:
        dispatcher = EvaluationDispatcher(
            session_factory=lambda: session_context(session_factory, org_id),
            registry=build_default_registry(),
        )
        written = await dispatcher.evaluate_run(
            run_id=run_id,
            organization_id=org_id,
            trigger="run.succeeded",
            artifact_id=artifact_id,
        )
    finally:
        bypass_run_ids.discard(run_id)

    return 200, {"run_id": run_id, "written": written}


def late_eval_wait_timeout_seconds() -> float:
    """Return a bounded fixture wait strictly under OutboxRelay's handler timeout."""
    return min(15.0, max(1.0, float(settings.OUTBOX_HANDLER_TIMEOUT_SECONDS) - 5.0))


async def run_deferred_fixture_evaluation(
    dispatcher: Any,
    orig_evaluate_run: Callable[..., Awaitable[int]],
    *args: Any,
    bypass_run_ids: set[str],
    late_eval_gate: LateEvaluationGate,
    wait_timeout_s: float | None = None,
    **kwargs: Any,
) -> int:
    """Defer late-assessment evaluation via a bounded gate until triggered."""
    run_id = str(kwargs.get("run_id") or (args[0] if args else ""))
    organization_id = kwargs.get("organization_id")
    if (
        run_id
        and not late_eval_gate.is_released(run_id)
        and await should_defer_fixture_evaluation(
            dispatcher,
            run_id,
            bypass_run_ids,
            organization_id=organization_id,
        )
    ):
        timeout = (
            late_eval_wait_timeout_seconds()
            if wait_timeout_s is None
            else wait_timeout_s
        )
        released = await late_eval_gate.wait_for_release(run_id, timeout_s=timeout)
        if not released:
            return 0
    return await orig_evaluate_run(dispatcher, *args, **kwargs)


@dataclass
class _LateEvaluationWaiter:
    release: asyncio.Event
    waiters: int = 0


class LateEvaluationGate:
    """Test-only bounded wait gate for deferred late-assessment outbox delivery."""

    def __init__(self, *, max_released_history: int = 256) -> None:
        self._waiters: dict[str, _LateEvaluationWaiter] = {}
        self._released: OrderedDict[str, None] = OrderedDict()
        self._max_released_history = max_released_history

    def is_released(self, run_id: str) -> bool:
        return run_id in self._released

    def has_waiter(self, run_id: str) -> bool:
        entry = self._waiters.get(run_id)
        return entry is not None and entry.waiters > 0

    def release(self, run_id: str) -> bool:
        """Mark run_id released and wake any waiting outbox delivery.

        Returns True when at least one waiter was already waiting.
        """
        self._released[run_id] = None
        self._released.move_to_end(run_id)
        while len(self._released) > self._max_released_history:
            self._released.popitem(last=False)
        entry = self._waiters.get(run_id)
        if entry is None:
            return False
        entry.release.set()
        return entry.waiters > 0

    async def wait_for_release(self, run_id: str, *, timeout_s: float = 15.0) -> bool:
        """Wait until run_id is released or timeout_s elapses.

        Returns True if released (including prior release), False on timeout.
        Always cleans up its waiter entry so barriers cannot leak.
        """
        if run_id in self._released:
            return True
        entry = self._waiters.get(run_id)
        if entry is None:
            entry = _LateEvaluationWaiter(release=asyncio.Event())
            self._waiters[run_id] = entry
        entry.waiters += 1
        try:
            await asyncio.wait_for(entry.release.wait(), timeout=timeout_s)
        except TimeoutError:
            return False
        else:
            return True
        finally:
            entry.waiters -= 1
            if entry.waiters <= 0 and self._waiters.get(run_id) is entry:
                self._waiters.pop(run_id, None)


@dataclass
class _DelayBarrierEntry:
    arrived: asyncio.Event
    release: asyncio.Event
    consumed: bool = False


class ExcerptDelayBarrier:
    """Test-only one-shot server barrier to hold a real excerpt response until released."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _DelayBarrierEntry] = {}

    def arm(self, run_id: str, evidence_id: str) -> None:
        key = (run_id, evidence_id)
        prior = self._entries.get(key)
        if prior is not None:
            prior.release.set()
        self._entries[key] = _DelayBarrierEntry(
            arrived=asyncio.Event(),
            release=asyncio.Event(),
        )

    async def maybe_hold(
        self, run_id: str, evidence_id: str, *, timeout_s: float = 15.0
    ) -> bool:
        key = (run_id, evidence_id)
        entry = self._entries.get(key)
        if entry is None or entry.consumed:
            return False
        entry.consumed = True
        entry.arrived.set()
        try:
            await asyncio.wait_for(entry.release.wait(), timeout=timeout_s)
        except TimeoutError:
            pass
        finally:
            if self._entries.get(key) is entry:
                self._entries.pop(key, None)
        return True

    async def wait_arrived(
        self, run_id: str, evidence_id: str, *, timeout_s: float = 15.0
    ) -> bool:
        entry = self._entries.get((run_id, evidence_id))
        if entry is None:
            return False
        try:
            await asyncio.wait_for(entry.arrived.wait(), timeout=timeout_s)
        except TimeoutError:
            return False
        return True

    def release(self, run_id: str, evidence_id: str) -> bool:
        entry = self._entries.get((run_id, evidence_id))
        if entry is None:
            return False
        entry.release.set()
        return True


def is_fixture_workbench_installed() -> bool:
    """Return True only while all deterministic fixture adapters are active."""
    from src.core import provider_readiness

    return (
        _is_fixture_deepseek_provider(
            component_catalog._PROVIDER_COMPONENTS.get("deepseek")
        )
        and mcp_tool_specs.ResearchToolSet.academic_search
        is _FIXTURE_ACADEMIC_SEARCH_PROPERTY
        and mcp_tool_specs.ResearchToolSet.citation is _FIXTURE_CITATION_PROPERTY
        and provider_readiness.configured_providers is _fixture_configured_providers
    )
