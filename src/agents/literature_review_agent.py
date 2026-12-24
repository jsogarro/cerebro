"""
Literature Review Agent implementation.

This agent specializes in conducting comprehensive literature reviews,
searching academic sources, and identifying research gaps.
"""

import asyncio
import contextvars
import hashlib
import re
from collections import defaultdict
from contextlib import suppress
from typing import Any, Final
from urllib.parse import urlsplit

import orjson
from structlog import get_logger

from src.agents.delegation_contract import (
    DELEGATION_BRIEF_CONTEXT_KEY,
    DelegationContract,
)
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.llm_worker_base import (
    REVISION_FEEDBACK_CONTEXT_KEY,
    LLMWorkerAgentBase,
)
from src.agents.models import AgentResult, AgentTask
from src.agents.tools.mediation import ToolCallIdentity
from src.core.acquisition.search_result import (
    DEFAULT_MAX_PROMPT_SOURCES,
    BoundedSelectionResult,
    RetrievedSource,
    SelectionReason,
    select_bounded_sources,
    source_ref,
)
from src.core.acquisition.sources import SourceType
from src.core.budget import (
    BUDGET_LEDGER_CONTEXT_KEY,
    MIN_WORKER_CALL_TOKENS,
    BudgetExceededError,
    estimate_prompt_tokens,
)
from src.core.config import settings
from src.core.constants import LONG_TERM_CACHE_TTL
from src.core.contracts.trust import TrustClassification
from src.core.observability import record_literature_selection
from src.core.tools import RenderedPrompt, ToolOutcomeStatus
from src.models.research_project import ResearchDepth
from src.services.parsers.json_parser import parse_json_response
from src.services.prompts.agent_prompts import render_agent_prompt

logger = get_logger()

_CURRENT_CALL_IDENTITY: contextvars.ContextVar[ToolCallIdentity | None] = (
    contextvars.ContextVar("literature_call_identity", default=None)
)

DEFAULT_CONTEXT_WINDOW_TOKENS: Final[int] = 100_000
DEFAULT_OUTPUT_TOKEN_RESERVE: Final[int] = MIN_WORKER_CALL_TOKENS
_FULL_TEXT_FETCH_TIMEOUT_SECONDS: Final[float] = 30.0
_FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS: Final[float] = 2.0
_BACKGROUND_FETCH_CLEANUP_TASKS: set[asyncio.Task[Any]] = set()


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        with suppress(BaseException):
            task.exception()


def _release_background_fetch_task(task: asyncio.Task[Any]) -> None:
    """Drop reference and consume any late exception once a quarantined fetch settles."""
    _BACKGROUND_FETCH_CLEANUP_TASKS.discard(task)
    _consume_task_exception(task)


_ARXIV_ELIGIBLE_HOSTS: Final[frozenset[str]] = frozenset(
    {"arxiv.org", "export.arxiv.org"}
)
_ARXIV_NEW_ID_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<year>\d{2})(?P<month>\d{2})\.(?P<seq>\d{4,5})(?:v(?P<version>\d+))?",
    re.IGNORECASE | re.ASCII,
)
_ARXIV_OLD_ID_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[a-z]+(?:-[a-z]+)*(?:\.[a-z]+(?:-[a-z]+)*)?/"
    r"(?P<year>\d{2})(?P<month>\d{2})(?P<seq>\d{3})(?:v(?P<version>\d+))?",
    re.IGNORECASE | re.ASCII,
)


def _is_valid_arxiv_id(candidate: str) -> bool:
    """Validate arXiv identifier syntax and calendar, format-era, sequence, and version components."""
    new_match = _ARXIV_NEW_ID_PATTERN.fullmatch(candidate)
    match = new_match or _ARXIV_OLD_ID_PATTERN.fullmatch(candidate)
    if match is None:
        return False
    year = int(match.group("year"))
    month = int(match.group("month"))
    seq = match.group("seq")
    if not 1 <= month <= 12 or int(seq) < 1:
        return False
    if new_match is not None:
        era_valid = (year, month) >= (7, 4) and len(seq) == (5 if year >= 15 else 4)
    else:
        full_year = 1900 + year if year >= 91 else 2000 + year
        era_valid = (1991, 8) <= (full_year, month) <= (2007, 3)
    version = match.group("version")
    return era_valid and (version is None or not version.startswith("0"))


def _extract_arxiv_path_id(path: str) -> str | None:
    if path.startswith("/abs/"):
        candidate = path[len("/abs/") :]
    elif path.startswith("/pdf/"):
        candidate = path[len("/pdf/") :]
        if candidate.lower().endswith(".pdf"):
            candidate = candidate[:-4]
    else:
        return None
    if ".." in candidate.split("/") or not _is_valid_arxiv_id(candidate):
        return None
    return candidate


def _extract_arxiv_id(url: Any) -> str | None:
    """Return the arXiv identifier when ``url`` is an arXiv ``/abs/`` or ``/pdf/`` link."""
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme not in ("http", "https")
        or parsed.username
        or parsed.password
        or port is not None
        or (parsed.hostname or "").lower() not in _ARXIV_ELIGIBLE_HOSTS
    ):
        return None
    return _extract_arxiv_path_id(parsed.path)


def _classify_fetch_result(result: dict[str, Any]) -> tuple[str, str | None]:
    """Map an ``MCPIntegration.fetch_source`` payload to ``(status, evidence_id)``."""
    tool_outcome = result.get("tool_outcome")
    if tool_outcome == "skipped_cap" or result.get("status") == "skipped_cap":
        return "skipped_cap", None
    if tool_outcome == ToolOutcomeStatus.DENIED.value:
        return "denied", None
    if not result.get("success"):
        return "failed", None
    recording = result.get("recording")
    evidence_id = result.get("evidence_id")
    if recording == "recorded" and isinstance(evidence_id, str) and evidence_id:
        return "acquired", evidence_id
    if recording == "no_text" or not result.get("extracted_text_sha256"):
        return "fetched_no_text", None
    return (
        ("fetched_not_recorded", None)
        if recording == "not_recorded"
        else ("failed", None)
    )


def _source_ref(source: dict[str, Any]) -> str | None:
    """A stable identity for a source with no recorded evidence."""
    return source_ref(source)


class LiteratureAnalysisError(Exception):
    """The model produced nothing usable; the message is the failure reason."""


class LiteratureReviewAgent(LLMWorkerAgentBase):
    """
    Agent specialized in conducting systematic literature reviews.

    This agent searches for academic sources, extracts key findings,
    identifies research gaps, and generates comprehensive literature summaries.
    """

    def get_agent_type(self) -> str:
        """Return the agent type identifier."""
        return "literature_review"

    async def execute(self, task: AgentTask) -> AgentResult:
        """
        Execute a literature review task.

        Args:
            task: The literature review task to execute

        Returns:
            AgentResult containing sources, findings, and gaps
        """
        full_text: list[dict[str, Any]] | None = None
        try:
            query = task.input_data.get("query", "").strip()
            if not query:
                return self.handle_error(task, ValueError("Query cannot be empty"))

            call_identity = self._resolve_call_identity(task)

            cache_key: str | None = None
            if self._should_use_result_cache(task, identity=call_identity):
                cache_key = self._generate_cache_key(task, identity=call_identity)
                cached_result = await self.get_cached_result(cache_key)
                if cached_result:
                    self.log_info(f"Using cached result for task {task.id}")
                    return cached_result

            identity_token = _CURRENT_CALL_IDENTITY.set(call_identity)
            try:
                academic_sources = await self._search_academic_sources(
                    task.input_data, task
                )
                # Only sources the tool boundary retrieved count, and when
                # evidence is recorded only those that became evidence. Anything
                # less is a failed run, never model-named or canned findings.
                if not (
                    academic_sources.get("data_source") == "mcp_tools"
                    and academic_sources.get("sources")
                ):
                    return self._failed_result(
                        task,
                        academic_sources,
                        "INSUFFICIENT_EVIDENCE",
                        str(
                            academic_sources.get("error_code")
                            or academic_sources.get("tool_outcome")
                            or "no_sources_retrieved"
                        ),
                    )
                selection = self._select_bounded_sources(
                    task.input_data, academic_sources, task
                )
                diagnostics = selection.diagnostics.as_dict()
                selected = selection.eligible_sources
                if not selected:
                    reason = (
                        "no_source_in_year_range"
                        if (
                            diagnostics["reason_counts"].get(
                                SelectionReason.OUT_OF_YEAR_RANGE.value, 0
                            )
                            or diagnostics["reason_counts"].get(
                                SelectionReason.UNKNOWN_YEAR.value, 0
                            )
                        )
                        and not diagnostics["reason_counts"].get(
                            SelectionReason.NOT_RECORDED.value, 0
                        )
                        else "no_source_became_evidence"
                    )
                    return self._failed_result(
                        task,
                        academic_sources,
                        "INSUFFICIENT_EVIDENCE",
                        reason,
                        selection_diagnostics=diagnostics,
                    )
                if not selection.prompt_entries:
                    return self._failed_result(
                        task,
                        academic_sources,
                        "INSUFFICIENT_EVIDENCE",
                        "context_budget_exhausted",
                        selection_diagnostics=diagnostics,
                    )
                # Everything below sees only what the analysis was allowed to use.
                grounded = {**academic_sources, "sources": selected}
                full_text = await self._fetch_full_text_sources(selection, task)
                try:
                    (
                        literature_analysis_dict,
                        rendered_prompt,
                    ) = await self._analyze_literature_with_prompt(
                        task.input_data,
                        academic_sources,
                        task,
                        selection=selection,
                    )
                except LiteratureAnalysisError as error:
                    return self._failed_result(
                        task,
                        grounded,
                        "ANALYSIS_FAILED",
                        str(error),
                        selection_diagnostics=diagnostics,
                        full_text=full_text,
                    )
                from src.agents.schemas import LiteratureAnalysisSchema

                literature_analysis = LiteratureAnalysisSchema(
                    sources=[],
                    key_findings=literature_analysis_dict.get("key_findings", []),
                    research_gaps=literature_analysis_dict.get("research_gaps", []),
                    methodologies_used=literature_analysis_dict.get(
                        "methodologies_used", []
                    ),
                    quality_assessment=literature_analysis_dict.get(
                        "quality_assessment", ""
                    ),
                )

                # Step 3: Build knowledge graph of relationships
                knowledge_graph = await self._build_literature_knowledge_graph(
                    grounded,
                    literature_analysis.model_dump(),
                    task,
                    prompt=rendered_prompt,
                )

                # Step 4: Format citations properly
                formatted_citations = await self._format_source_citations(
                    grounded,
                    task,
                    prompt=rendered_prompt,
                )
            finally:
                _CURRENT_CALL_IDENTITY.reset(identity_token)

            ranked_sources = selected

            # Analyze research gaps with enhanced analysis
            gaps = literature_analysis.research_gaps
            gap_analysis = self._analyze_research_gaps(
                gaps, ranked_sources, knowledge_graph
            )

            confidence = self._calculate_confidence(
                sources=ranked_sources,
                quality=literature_analysis.quality_assessment,
                findings=literature_analysis.key_findings,
                mcp_data_quality=academic_sources.get("success", False),
            )

            output = {
                "sources_found": ranked_sources,
                "key_findings": literature_analysis.key_findings,
                "research_gaps": gaps,
                "gap_analysis": gap_analysis,
                "methodologies_used": literature_analysis.methodologies_used,
                "quality_assessment": literature_analysis.quality_assessment,
                "search_strategy": academic_sources.get(
                    "search_strategy", "Multi-database academic search"
                ),
                "total_sources": len(ranked_sources),
                "databases_searched": academic_sources.get("databases_searched", []),
                "formatted_citations": formatted_citations,
                "knowledge_graph": knowledge_graph,
                "analysis_status": "grounded",
                "evidence_status": "recorded"
                if "recorded" in (academic_sources.get("source_evidence") or {})
                else "not_recorded",
                "source_evidence": academic_sources.get("source_evidence", {}),
                "full_text": full_text,
                "selection_diagnostics": diagnostics,
                # Reported by the tool boundary, not inferred here. The
                # expression this replaces read `success` alone, and every
                # fallback set `success: True` -- so a fabricated stand-in was
                # labelled `mcp_tools`. The flag is now trustworthy, and taking
                # the label from its source removes the inference entirely.
                "data_source": academic_sources["data_source"],
                "mcp_integration_status": self._get_mcp_status(),
            }

            depth_level = task.input_data.get(
                "depth_level", ResearchDepth.COMPREHENSIVE.value
            )
            if depth_level == ResearchDepth.EXHAUSTIVE.value:
                output["search_strategy"] = "Exhaustive " + output.get(
                    "search_strategy", "search"
                )

            result = AgentResult(
                task_id=task.id,
                status="success",
                output=output,
                confidence=confidence,
                execution_time=0.0,  # Would be calculated in real implementation
                metadata=self.build_execution_metadata(
                    sources_count=len(ranked_sources),
                    gaps_identified=len(gaps),
                    selection_truncated=selection.diagnostics.truncated_count,
                    selection_omitted=selection.diagnostics.omitted_count,
                ),
            )

            if cache_key is not None:
                await self.cache_result(
                    cache_key, result, ttl=LONG_TERM_CACHE_TTL
                )  # 24 hours

            return result

        except (BudgetExceededError, asyncio.CancelledError):
            raise
        except Exception as e:
            self.log_error(f"Literature review failed: {e!s}")
            failed = self.handle_error(task, e)
            if full_text is not None:
                failed.output["full_text"] = full_text
            return failed

    async def validate_result(self, result: AgentResult) -> bool:
        """
        Validate the literature review result.

        Args:
            result: The result to validate

        Returns:
            True if valid, False otherwise
        """
        if result.status != "success":
            return result.status == "failed"  # Failed results are valid

        output = result.output

        # Check required fields
        required_fields = ["sources_found", "key_findings", "research_gaps"]
        for field in required_fields:
            if field not in output:
                self.log_warning(f"Missing required field: {field}")
                return False

        sources = output.get("sources_found", [])
        if not isinstance(sources, list):
            return False

        # At least some findings should be present
        findings = output.get("key_findings", [])
        if not isinstance(findings, list) or len(findings) == 0:
            return False

        # Research gaps should be identified
        gaps = output.get("research_gaps", [])
        return not (not isinstance(gaps, list) or len(gaps) == 0)

    def _rank_sources_by_relevance(
        self, sources: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Rank sources by relevance score in descending order.

        Args:
            sources: List of source dictionaries

        Returns:
            Sorted list of sources
        """
        return sorted(
            sources, key=lambda x: x.get("relevance_score", 0.0), reverse=True
        )

    def _analyze_research_gaps(
        self,
        gaps: list[str],
        sources: list[dict[str, Any]],
        knowledge_graph: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Analyze research gaps in context of found sources and knowledge graph.

        Args:
            gaps: List of identified gaps
            sources: List of sources found
            knowledge_graph: Optional knowledge graph data

        Returns:
            Gap analysis dictionary
        """
        analysis = {
            "total_gaps": len(gaps),
            "gap_categories": self._categorize_gaps(gaps),
            "coverage_assessment": self._assess_coverage(sources),
            "priority_gaps": gaps[:3] if gaps else [],  # Top 3 priority gaps
        }

        if knowledge_graph and knowledge_graph.get("success"):
            entities = knowledge_graph.get("entities", [])
            analysis["knowledge_graph_insights"] = {
                "entities_identified": len(entities),
                "entity_types": list({e.get("type", "unknown") for e in entities}),
                "research_coverage": self._assess_kg_coverage(entities, gaps),
            }

        return analysis

    def _categorize_gaps(self, gaps: list[str]) -> dict[str, list[str]]:
        """
        Categorize research gaps by type.

        Args:
            gaps: List of gap descriptions

        Returns:
            Categorized gaps
        """
        categories: dict[str, list[str]] = {
            "methodological": [],
            "geographical": [],
            "temporal": [],
            "theoretical": [],
            "other": [],
        }

        for gap in gaps:
            gap_lower = gap.lower()
            if "method" in gap_lower or "approach" in gap_lower:
                categories["methodological"].append(gap)
            elif (
                "geographic" in gap_lower
                or "region" in gap_lower
                or "country" in gap_lower
            ):
                categories["geographical"].append(gap)
            elif (
                "longitudinal" in gap_lower
                or "time" in gap_lower
                or "period" in gap_lower
            ):
                categories["temporal"].append(gap)
            elif (
                "theory" in gap_lower
                or "model" in gap_lower
                or "framework" in gap_lower
            ):
                categories["theoretical"].append(gap)
            else:
                categories["other"].append(gap)

        # Remove empty categories
        return {k: v for k, v in categories.items() if v}

    def _assess_coverage(self, sources: list[dict[str, Any]]) -> str:
        """
        Assess literature coverage based on sources.

        Args:
            sources: List of sources

        Returns:
            Coverage assessment
        """
        count = len(sources)
        if count >= 50:
            return "Comprehensive coverage"
        elif count >= 20:
            return "Good coverage"
        elif count >= 10:
            return "Moderate coverage"
        else:
            return "Limited coverage"

    def _calculate_confidence(
        self,
        sources: list[dict[str, Any]],
        quality: str,
        findings: list[str],
        mcp_data_quality: bool = False,
    ) -> float:
        """
        Calculate confidence score based on multiple factors.

        Args:
            sources: List of sources found
            quality: Quality assessment string
            findings: List of key findings

        Returns:
            Confidence score between 0.0 and 1.0
        """
        confidence = 0.5  # Base confidence

        # Factor 1: Number of sources (max +0.2)
        source_count = len(sources)
        if source_count >= 20:
            confidence += 0.2
        elif source_count >= 10:
            confidence += 0.15
        elif source_count >= 5:
            confidence += 0.1
        elif source_count >= 1:
            confidence += 0.05

        # Factor 2: Quality assessment (max +0.2)
        quality_lower = quality.lower()
        if "high" in quality_lower and "quality" in quality_lower:
            confidence += 0.2
        elif "good" in quality_lower or "peer" in quality_lower:
            confidence += 0.15
        elif "moderate" in quality_lower:
            confidence += 0.1
        elif "limited" in quality_lower:
            confidence += 0.0
        else:
            confidence += 0.05

        # Factor 3: Number of findings (max +0.1)
        finding_count = len(findings)
        if finding_count >= 3:
            confidence += 0.1
        elif finding_count >= 2:
            confidence += 0.07
        elif finding_count >= 1:
            confidence += 0.04

        # Factor 4: Average relevance score (max +0.1)
        if sources:
            avg_relevance = sum(s.get("relevance_score", 0.0) for s in sources) / len(
                sources
            )
            confidence += avg_relevance * 0.1

        # Factor 5: MCP data quality bonus (max +0.1)
        if mcp_data_quality:
            confidence += 0.1

        # Ensure confidence is within bounds
        return min(max(confidence, 0.0), 1.0)

    def _resolve_call_identity(self, task: AgentTask | None) -> ToolCallIdentity:
        """Resolve task identity once against any bound integration scope."""
        bound = (
            self.mcp_integration.identity
            if isinstance(self.mcp_integration, MCPIntegration)
            else None
        )
        return ToolCallIdentity.from_agent_task(task, bound=bound)

    def _current_or_task_identity(self, task: AgentTask | None) -> ToolCallIdentity:
        current = _CURRENT_CALL_IDENTITY.get()
        if current is not None:
            return current
        return self._resolve_call_identity(task)

    def _should_use_result_cache(
        self, task: AgentTask, *, identity: ToolCallIdentity | None = None
    ) -> bool:
        """Disable whole-result caching for mediated or durable evidence scopes."""
        if not self.cache_client:
            return False
        if isinstance(self.mcp_integration, MCPIntegration):
            return False
        resolved = (
            identity if identity is not None else self._resolve_call_identity(task)
        )
        return not resolved.durable

    def _generate_cache_key(
        self, task: AgentTask, *, identity: ToolCallIdentity | None = None
    ) -> str:
        """Generate a scope-isolated cache key for the task."""
        resolved = (
            identity if identity is not None else self._resolve_call_identity(task)
        )
        context = task.context or {}
        raw_feedback = context.get(REVISION_FEEDBACK_CONTEXT_KEY)
        revision_feedback = (
            raw_feedback
            if isinstance(raw_feedback, str) and raw_feedback.strip()
            else None
        )
        raw_brief = context.get(DELEGATION_BRIEF_CONTEXT_KEY)
        delegation_brief = (
            raw_brief.render()
            if isinstance(raw_brief, DelegationContract) and not raw_brief.validate()
            else None
        )
        raw_domains = task.input_data.get("domains", [])
        domains = (
            list(raw_domains) if isinstance(raw_domains, list | tuple) else raw_domains
        )
        payload = {
            "v": 5,
            "agent_type": self.get_agent_type(),
            "agent_task_id": task.id,
            "query": task.input_data.get("query", ""),
            "domains": domains,
            "max_sources": task.input_data.get("max_sources", 20),
            "prompt_max_sources": task.input_data.get("max_sources", 50),
            "year_start": task.input_data.get("year_start"),
            "year_end": task.input_data.get("year_end"),
            "depth_level": task.input_data.get(
                "depth_level", ResearchDepth.COMPREHENSIVE.value
            ),
            "revision_feedback": revision_feedback,
            "delegation_brief": delegation_brief,
            "organization_id": resolved.organization_id,
            "run_id": resolved.run_id,
            "task_id": resolved.task_id,
            "attempt_id": resolved.attempt_id,
            "worker_scope": resolved.worker_scope,
        }
        return hashlib.sha256(
            orjson.dumps(payload, option=orjson.OPT_SORT_KEYS, default=str)
        ).hexdigest()

    async def _search_academic_sources(
        self, input_data: dict[str, Any], task: AgentTask | None = None
    ) -> dict[str, Any]:
        """
        Search academic sources using MCP tools.

        Args:
            input_data: Task input data
            task: Optional AgentTask for routing context

        Returns:
            Academic search results
        """
        if not self.mcp_integration:
            return self._no_evidence_search("search_unavailable")

        query = input_data.get("query", "")
        domains = input_data.get("domains", [])
        max_sources = input_data.get("max_sources", 20)

        # Determine databases based on domains
        databases = self._determine_databases(domains)

        filters = {}
        if input_data.get("year_start"):
            filters["year_start"] = input_data["year_start"]
        if input_data.get("year_end"):
            filters["year_end"] = input_data["year_end"]

        try:
            result = await self.mcp_integration.search_academic_sources(
                query=query,
                databases=databases,
                max_results=max_sources,
                filters=filters,
                identity=self._current_or_task_identity(task),
            )

        except OSError as e:
            self.log_error(f"MCP academic search failed: {e}")
            return self._no_evidence_search("search_unreachable")

        if not isinstance(result, dict):
            return self._no_evidence_search("malformed_search_result")
        self.log_info(
            f"Academic search completed: {result.get('total_found', 0)} sources found"
        )
        return result

    @staticmethod
    def _no_evidence_search(reason: str) -> dict[str, Any]:
        return {
            "success": False,
            "sources": [],
            "total_found": 0,
            "databases_searched": [],
            "search_strategy": "No source search available",
            "data_source": "no_evidence",
            "error_code": reason,
        }

    def _resolve_context_window(self, task: AgentTask | None) -> int:
        configured = self.config.get("context_window")
        if isinstance(configured, int) and configured > 0:
            return configured

        route = self._select_generation_route(task)
        if route is not None:
            primary = route.routing_decision.get("primary_model") or {}
            provider_name = primary.get("provider")
            model_name = primary.get("name") or ""
            try:
                provider = route.router.registry.providers.get(provider_name)
                if provider is not None and hasattr(
                    provider, "_get_model_context_window"
                ):
                    window = int(provider._get_model_context_window(model_name))
                    if window > 0:
                        return window
            except (AttributeError, KeyError, TypeError, ValueError):
                pass

        for candidate in (
            getattr(self.gemini_service, "context_window", None),
            getattr(
                getattr(self.gemini_service, "config", None), "context_window", None
            ),
        ):
            if isinstance(candidate, int) and candidate > 0:
                return candidate

        return DEFAULT_CONTEXT_WINDOW_TOKENS

    def _resolve_output_reserve(self) -> int:
        configured = self.config.get("output_token_reserve")
        if isinstance(configured, int) and configured > 0:
            return configured
        return DEFAULT_OUTPUT_TOKEN_RESERVE

    def _resolve_evidence_budget(
        self, input_data: dict[str, Any], task: AgentTask | None
    ) -> tuple[int, int, int, int, int | None]:
        """Compute ``(context_window, output_reserve, instruction_tokens, evidence_budget, budget_cap)``."""
        context_window = self._resolve_context_window(task)
        output_reserve = self._resolve_output_reserve()
        # Render with a sentinel space so the <RETRIEVED_SOURCES> wrapper is counted too.
        wrapper_prompt = self._with_brief(
            render_agent_prompt(
                self.get_agent_type(), {**input_data, "found_sources": " "}
            ),
            task,
        )
        instruction_tokens = estimate_prompt_tokens(wrapper_prompt)

        ledger = None
        if task is not None:
            ctx = self._invocation_context(task)
            ledger = (
                ctx.ledger
                if ctx is not None
                else task.context.get(BUDGET_LEDGER_CONTEXT_KEY)
            )
        remaining = getattr(ledger, "remaining_tokens", None)
        effective_window = context_window
        budget_cap: int | None = None
        # Leave an exhausted ledger (<= fixed overhead) to BudgetExceededError
        # instead of relabelling it as INSUFFICIENT_EVIDENCE.
        if (
            isinstance(remaining, int)
            and remaining > instruction_tokens + output_reserve
            and remaining < context_window
        ):
            effective_window = remaining
            budget_cap = remaining

        evidence_budget = max(0, effective_window - output_reserve - instruction_tokens)
        return (
            context_window,
            output_reserve,
            instruction_tokens,
            evidence_budget,
            budget_cap,
        )

    def _select_bounded_sources(
        self,
        input_data: dict[str, Any],
        academic_sources: dict[str, Any],
        task: AgentTask | None,
    ) -> BoundedSelectionResult:
        (
            context_window,
            output_reserve,
            instruction_tokens,
            evidence_budget,
            budget_cap,
        ) = self._resolve_evidence_budget(input_data, task)
        max_prompt_sources = int(
            self.config.get("max_prompt_sources", DEFAULT_MAX_PROMPT_SOURCES)
        )
        result = select_bounded_sources(
            academic_sources.get("sources") or [],
            query=str(input_data.get("query") or ""),
            evidence_budget_tokens=evidence_budget,
            source_evidence=academic_sources.get("source_evidence"),
            max_prompt_sources=max_prompt_sources,
            year_start=input_data.get("year_start"),
            year_end=input_data.get("year_end"),
            context_window_tokens=context_window,
            budget_cap_tokens=budget_cap,
            output_reserve_tokens=output_reserve,
            instruction_tokens=instruction_tokens,
        )
        diag = result.diagnostics
        record_literature_selection(
            retrieved_count=diag.retrieved_count,
            eligible_count=diag.eligible_count,
            deduped_count=diag.deduped_count,
            selected_count=diag.selected_count,
            truncated_count=diag.truncated_count,
            omitted_count=diag.omitted_count,
            context_window_tokens=diag.context_window_tokens,
            budget_cap_tokens=diag.budget_cap_tokens,
            output_reserve_tokens=diag.output_reserve_tokens,
            instruction_tokens=diag.instruction_tokens,
            evidence_budget_tokens=diag.evidence_budget_tokens,
            evidence_tokens_used=diag.evidence_tokens_used,
            reason_counts=diag.reason_counts,
        )
        return result

    async def _analyze_literature_with_prompt(
        self,
        input_data: dict[str, Any],
        academic_sources: dict[str, Any],
        task: AgentTask,
        *,
        selection: BoundedSelectionResult | None = None,
    ) -> tuple[dict[str, Any], RenderedPrompt]:
        """Analyze literature using tracked prompt verification and return the binding."""
        if selection is None:
            selection = self._select_bounded_sources(input_data, academic_sources, task)
        enhanced_input = input_data.copy()
        enhanced_input["found_sources"] = selection.rendered_sources

        (
            content,
            _confidence,
            rendered_prompt,
        ) = await self._generate_tracked_with_routing(task, enhanced_input)
        if content is None or rendered_prompt is None:
            raise LiteratureAnalysisError("no_model_output")
        try:
            parsed_response = parse_json_response(content)
        except (ValueError, TypeError) as e:
            raise LiteratureAnalysisError("unparseable_model_output") from e
        result = parsed_response.get("literature_analysis")
        if not isinstance(result, dict):
            raise LiteratureAnalysisError("unparseable_model_output")
        return dict(result), rendered_prompt

    async def _analyze_literature_with_gemini(
        self,
        input_data: dict[str, Any],
        academic_sources: dict[str, Any],
        task: AgentTask,
        *,
        selection: BoundedSelectionResult | None = None,
    ) -> dict[str, Any]:
        """Analyze literature using Gemini with bounded, grounded academic sources."""
        result, _rendered_prompt = await self._analyze_literature_with_prompt(
            input_data, academic_sources, task, selection=selection
        )
        return result

    def _select_sources(self, academic_sources: dict[str, Any]) -> list[dict[str, Any]]:
        """Eligible, deduplicated sources tagged with the ref each is cited by."""
        return select_bounded_sources(
            academic_sources.get("sources") or [],
            query="",
            evidence_budget_tokens=DEFAULT_CONTEXT_WINDOW_TOKENS,
            source_evidence=academic_sources.get("source_evidence"),
        ).eligible_sources

    def _failed_result(
        self,
        task: AgentTask,
        academic_sources: dict[str, Any],
        error_code: str,
        reason: str,
        *,
        selection_diagnostics: dict[str, Any] | None = None,
        full_text: list[dict[str, Any]] | None = None,
    ) -> AgentResult:
        """A failed result that carries what was retrieved and why it stopped."""
        self.log_warning(
            "literature_review_failed", error_code=error_code, reason=reason
        )
        retrieved = (
            []
            if error_code == "INSUFFICIENT_EVIDENCE"
            else academic_sources.get("sources", [])
        )
        output: dict[str, Any] = {
            "error": f"{error_code}: {reason}",
            "error_code": error_code,
            "reason": reason,
            "analysis_status": "no_evidence"
            if error_code == "INSUFFICIENT_EVIDENCE"
            else "analysis_failed",
            "data_source": "no_evidence"
            if error_code == "INSUFFICIENT_EVIDENCE"
            else academic_sources.get("data_source"),
            "sources_found": retrieved,
            "total_sources": len(retrieved),
            "key_findings": [],
            "research_gaps": [],
            "methodologies_used": [],
            "source_evidence": academic_sources.get("source_evidence", {}),
        }
        if selection_diagnostics is not None:
            output["selection_diagnostics"] = selection_diagnostics
        if full_text is not None:
            output["full_text"] = full_text
        return AgentResult(
            task_id=task.id,
            status="failed",
            output=output,
            confidence=0.0,
            execution_time=0.0,
            metadata=self.build_execution_metadata(task_type=task.agent_type),
        )

    @staticmethod
    def _plan_arxiv_fetches(
        selection: BoundedSelectionResult, max_fetches: int
    ) -> tuple[dict[int, tuple[str, str | None]], dict[str, dict[str, Any]]]:
        sources_by_ref: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for source in selection.eligible_sources:
            ref = source.get("ref")
            if isinstance(ref, str) and ref:
                sources_by_ref[ref].append(source)

        slot_results: dict[int, tuple[str, str | None]] = {}
        planned: dict[str, dict[str, Any]] = {}
        for idx, entry in enumerate(selection.prompt_entries):
            matches = sources_by_ref.get(entry.ref, [])
            if len(matches) != 1:
                slot_results[idx] = ("failed", None)
                continue
            source = matches[0]
            arxiv_id = _extract_arxiv_id(source.get("url"))
            if arxiv_id is None:
                slot_results[idx] = ("skipped_not_open_access", None)
                continue
            canonical_id = arxiv_id.lower()
            if canonical_id in planned:
                planned[canonical_id]["indices"].append(idx)
            elif len(planned) < max_fetches:
                planned[canonical_id] = {
                    "arxiv_id": arxiv_id,
                    "bibliography": RetrievedSource.from_record(source).bibliography(),
                    "search_evidence_id": entry.evidence_id,
                    "indices": [idx],
                }
            else:
                slot_results[idx] = ("skipped_cap", None)
        return slot_results, planned

    async def _run_planned_fetches(
        self,
        planned: dict[str, dict[str, Any]],
        task: AgentTask,
        slot_results: dict[int, tuple[str, str | None]],
    ) -> None:
        mcp_integration = self.mcp_integration
        if mcp_integration is None:
            for plan in planned.values():
                for idx in plan["indices"]:
                    slot_results[idx] = ("failed", None)
            return

        call_identity = self._current_or_task_identity(task)

        async def _run_fetch(plan: dict[str, Any]) -> dict[str, Any]:
            result = await mcp_integration.fetch_source(
                f"https://arxiv.org/pdf/{plan['arxiv_id']}",
                source_type=SourceType.ACADEMIC_PAPER,
                identity=call_identity,
                input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
                bibliography=plan["bibliography"],
                search_evidence_id=plan["search_evidence_id"],
            )
            return dict(result)

        tasks = {
            cid: asyncio.create_task(_run_fetch(plan)) for cid, plan in planned.items()
        }
        task_to_id = {t: cid for cid, t in tasks.items()}
        completed, remaining = await self._await_fetch_tasks(set(tasks.values()))
        await self._cancel_pending_fetches(remaining, task_to_id, planned, slot_results)
        self._collect_completed_fetches(completed, task_to_id, planned, slot_results)

    @classmethod
    async def _await_fetch_tasks(
        cls,
        pending_tasks: set[asyncio.Task[dict[str, Any]]],
    ) -> tuple[
        set[asyncio.Task[dict[str, Any]]],
        set[asyncio.Task[dict[str, Any]]],
    ]:
        remaining = set(pending_tasks)
        completed: set[asyncio.Task[dict[str, Any]]] = set()
        fatal: BaseException | None = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _FULL_TEXT_FETCH_TIMEOUT_SECONDS
        try:
            while remaining:
                time_left = deadline - loop.time()
                if time_left <= 0:
                    break
                done, remaining = await asyncio.wait(
                    remaining,
                    timeout=time_left,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    break
                completed.update(done)
                fatal = cls._first_fatal_fetch_error(done)
                if fatal is not None:
                    break
        except asyncio.CancelledError:
            await cls._cancel_and_join_tasks(remaining)
            raise

        if fatal is not None:
            await cls._cancel_and_join_tasks(remaining)
            raise fatal
        return completed, remaining

    @staticmethod
    def _cancel_pending_fetch_tasks(
        tasks: set[asyncio.Task[dict[str, Any]]],
    ) -> set[asyncio.Task[dict[str, Any]]]:
        pending: set[asyncio.Task[dict[str, Any]]] = set()
        for task in tasks:
            if task.done():
                _consume_task_exception(task)
            else:
                task.cancel()
                pending.add(task)
        return pending

    @staticmethod
    def _quarantine_pending_fetch_tasks(
        pending: set[asyncio.Task[dict[str, Any]]],
    ) -> None:
        logger.warning(
            "full_text_fetch_cleanup_timed_out",
            pending_count=len(pending),
            cleanup_timeout_seconds=_FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS,
        )
        for task in pending:
            if task.done():
                _consume_task_exception(task)
            else:
                _BACKGROUND_FETCH_CLEANUP_TASKS.add(task)
                task.add_done_callback(_release_background_fetch_task)

    @classmethod
    async def _cancel_and_join_tasks(
        cls,
        tasks: set[asyncio.Task[dict[str, Any]]],
    ) -> None:
        pending = cls._cancel_pending_fetch_tasks(tasks)
        if not pending:
            return

        loop = asyncio.get_running_loop()
        cleanup_deadline = loop.time() + _FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS
        caught_cancel: asyncio.CancelledError | None = None
        while pending:
            time_left = cleanup_deadline - loop.time()
            if time_left <= 0:
                break
            try:
                done, pending = await asyncio.wait(pending, timeout=time_left)
            except asyncio.CancelledError as exc:
                caught_cancel = exc
                continue
            for task in done:
                _consume_task_exception(task)
            if not done:
                break

        if pending:
            cls._quarantine_pending_fetch_tasks(pending)
        if caught_cancel is not None:
            raise caught_cancel

    @staticmethod
    def _first_fatal_fetch_error(
        done: set[asyncio.Task[dict[str, Any]]],
    ) -> BaseException | None:
        fatal: BaseException | None = None
        for t in done:
            if t.cancelled():
                if fatal is None:
                    fatal = asyncio.CancelledError()
                continue
            exc = t.exception()
            if fatal is None and isinstance(
                exc, (BudgetExceededError, asyncio.CancelledError)
            ):
                fatal = exc
        return fatal

    @classmethod
    async def _cancel_pending_fetches(
        cls,
        pending: set[asyncio.Task[dict[str, Any]]],
        task_to_id: dict[asyncio.Task[dict[str, Any]], str],
        planned: dict[str, dict[str, Any]],
        slot_results: dict[int, tuple[str, str | None]],
    ) -> None:
        if not pending:
            return
        await cls._cancel_and_join_tasks(pending)
        for t in pending:
            for idx in planned[task_to_id[t]]["indices"]:
                slot_results[idx] = ("failed", None)

    @staticmethod
    def _collect_completed_fetches(
        done: set[asyncio.Task[dict[str, Any]]],
        task_to_id: dict[asyncio.Task[dict[str, Any]], str],
        planned: dict[str, dict[str, Any]],
        slot_results: dict[int, tuple[str, str | None]],
    ) -> None:
        for t in done:
            outcome_pair = (
                ("failed", None)
                if t.exception() is not None
                else _classify_fetch_result(t.result())
            )
            for idx in planned[task_to_id[t]]["indices"]:
                slot_results[idx] = outcome_pair

    async def _fetch_full_text_sources(
        self, selection: BoundedSelectionResult, task: AgentTask
    ) -> list[dict[str, Any]]:
        """Fetch arXiv PDF full text for selected prompt entries without feeding it to the model."""
        slot_results, planned = self._plan_arxiv_fetches(
            selection, settings.SOURCE_FETCH_MAX_PER_RUN
        )
        if planned:
            await self._run_planned_fetches(planned, task, slot_results)

        full_text: list[dict[str, Any]] = []
        for idx, entry in enumerate(selection.prompt_entries):
            status, evidence_id = slot_results[idx]
            record: dict[str, Any] = {
                "ref": entry.ref,
                "search_evidence_id": entry.evidence_id,
                "status": status,
            }
            if status == "acquired" and evidence_id is not None:
                record["evidence_id"] = evidence_id
            full_text.append(record)
        return full_text

    async def _build_literature_knowledge_graph(
        self,
        academic_sources: dict[str, Any],
        literature_analysis: dict[str, Any],
        task: AgentTask | None = None,
        *,
        prompt: RenderedPrompt | None = None,
    ) -> dict[str, Any]:
        """
        Build knowledge graph from literature using MCP tools.

        Args:
            academic_sources: Academic search results
            literature_analysis: Gemini analysis results

        Returns:
            Knowledge graph data
        """
        if not self.mcp_integration:
            return {"success": False, "error": "MCP integration not available"}

        # Combine abstracts and key findings for entity extraction
        text_for_analysis = ""

        sources = academic_sources.get("sources", [])
        for source in sources[:5]:  # Use top 5 sources
            abstract = source.get("abstract", "")
            if abstract:
                text_for_analysis += abstract + " "

        key_findings = literature_analysis.get("key_findings", [])
        text_for_analysis += " ".join(key_findings)

        result = await self.mcp_integration.build_knowledge_graph(
            text=text_for_analysis,
            identity=self._current_or_task_identity(task),
            prompt=prompt,
        )
        self.log_info(
            f"Knowledge graph built with {len(result.get('entities', []))} entities"
        )
        return dict(result)

    async def _format_source_citations(
        self,
        academic_sources: dict[str, Any],
        task: AgentTask | None = None,
        *,
        prompt: RenderedPrompt | None = None,
    ) -> dict[str, Any]:
        """
        Format citations using MCP citation tool.

        Args:
            academic_sources: Academic search results

        Returns:
            Formatted citations
        """
        if not self.mcp_integration:
            return {"success": False, "citations": []}

        sources = academic_sources.get("sources", [])
        if not sources:
            return {"success": True, "citations": []}

        citation_sources = []
        for source in sources:
            citation_source = {
                "title": source.get("title", "Unknown Title"),
                "authors": source.get("authors", ["Unknown Author"]),
                "year": source.get("year", "n.d."),
                "journal": source.get("journal", ""),
                "doi": source.get("doi", ""),
            }
            citation_sources.append(citation_source)

        result = await self.mcp_integration.format_citations(
            sources=citation_sources,
            style="APA",
            identity=self._current_or_task_identity(task),
            prompt=prompt,
        )
        self.log_info(f"Formatted {len(citation_sources)} citations")
        return dict(result)

    def _determine_databases(self, domains: list[str]) -> list[str]:
        """
        Determine which databases to search based on domains.

        Args:
            domains: Research domains

        Returns:
            List of database names
        """
        databases = ["arxiv"]  # Default

        domain_mapping = {
            "medicine": ["pubmed"],
            "health": ["pubmed"],
            "biology": ["pubmed"],
            "ai": ["arxiv"],
            "computer science": ["arxiv"],
            "physics": ["arxiv"],
            "engineering": ["arxiv"],
            "general": ["arxiv", "pubmed"],
        }

        for domain in domains:
            domain_lower = domain.lower()
            for key, dbs in domain_mapping.items():
                if key in domain_lower:
                    databases.extend(dbs)

        # Remove duplicates and return
        return list(set(databases))

    def _prepare_sources_for_analysis(
        self,
        sources: list[dict[str, Any]],
        *,
        query: str = "",
        evidence_budget_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS,
    ) -> str:
        """Render bounded, escaped source blocks with digests and byte locators."""
        if not sources:
            return "No sources found."
        return select_bounded_sources(
            sources,
            query=query,
            evidence_budget_tokens=evidence_budget_tokens,
        ).rendered_sources

    def _get_mcp_status(self) -> dict[str, Any]:
        """Get MCP integration status."""
        if not self.mcp_integration:
            return {"enabled": False, "status": "not_configured"}

        return {
            "enabled": True,
            "status": "configured",
            "fallback_enabled": getattr(self.mcp_integration, "enable_fallback", False),
        }

    def _assess_kg_coverage(
        self, entities: list[dict[str, Any]], gaps: list[str]
    ) -> str:
        """
        Assess how well the knowledge graph covers research gaps.

        Args:
            entities: List of extracted entities
            gaps: List of research gaps

        Returns:
            Coverage assessment string
        """
        if not entities or not gaps:
            return "insufficient_data"

        # Simple heuristic: more entities generally means better coverage
        entity_count = len(entities)
        gap_count = len(gaps)

        coverage_ratio = entity_count / max(
            gap_count * 5, 1
        )  # 5 entities per gap is good

        if coverage_ratio >= 1.0:
            return "comprehensive"
        elif coverage_ratio >= 0.5:
            return "good"
        elif coverage_ratio >= 0.2:
            return "moderate"
        else:
            return "limited"
