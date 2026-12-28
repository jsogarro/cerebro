"""
Citation & Verification Agent implementation.

This agent specializes in formatting citations and verifying sources.
"""

import asyncio
import contextvars
import csv
import dataclasses
import hashlib
import io
from datetime import UTC, datetime
from typing import Any, Final

import orjson
from structlog import get_logger

from src.agents.delegation_contract import (
    DELEGATION_BRIEF_CONTEXT_KEY,
    DelegationContract,
)
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    ascii_lower_doi as _ascii_lower,
)
from src.agents.integrations.mcp_tool_specs import (
    doi_lookup_key as _doi_lookup_key,
)
from src.agents.integrations.mcp_tool_specs import (
    match_doi_verification_digest,
    title_fingerprints_match,
)
from src.agents.llm_worker_base import (
    REVISION_FEEDBACK_CONTEXT_KEY,
    LLMWorkerAgentBase,
    PlanProviderUnavailableError,
)
from src.agents.models import AgentResult, AgentTask
from src.agents.tools.mediation import ToolCallIdentity
from src.core.acquisition.doi import is_valid_doi, titles_match
from src.core.budget import BudgetExceededError
from src.core.constants import LONG_TERM_CACHE_TTL
from src.core.contracts.generation import GenerationPolicyUnsupportedError

logger = get_logger()

MAX_DOI_LOOKUPS_PER_TASK: Final[int] = 5

_CURRENT_CALL_IDENTITY: contextvars.ContextVar[ToolCallIdentity | None] = (
    contextvars.ContextVar("citation_call_identity", default=None)
)

_DOI_STATUS_ISSUES: Final[dict[str, str]] = {
    "doi_missing": "DOI is missing",
    "doi_malformed": "DOI format is invalid",
    "doi_not_found": "DOI not found in Crossref",
    "doi_mismatch": "Crossref returned a different DOI",
    "title_mismatch": "Crossref title does not match source title",
    "doi_lookup_denied": "DOI lookup was denied",
    "doi_lookup_failed": "DOI lookup failed",
    "doi_lookup_capped": "DOI lookup skipped: per-task cap reached",
    "doi_lookup_unavailable": "DOI could not be resolved",
}


@dataclasses.dataclass
class _DoiLookupState:
    cache: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
    lookups_used: int = 0


_UNRESOLVED_DOI_STATUSES: Final[dict[str, str]] = {
    "not_found": "doi_not_found",
    "denied": "doi_lookup_denied",
    "skipped_cap": "doi_lookup_capped",
    "doi_resolution_unavailable": "doi_lookup_unavailable",
    "invalid_doi_format": "doi_malformed",
}


def _crossref_record_matches_doi(
    record: dict[str, Any], canon: str
) -> tuple[bool, bytes | None]:
    if "crossref_doi_digest" in record:
        matched_key = match_doi_verification_digest(
            record.get("crossref_doi_digest"), canon
        )
        if matched_key is None or record.get("doi_matched") is False:
            return False, None
        return True, matched_key
    doi_matched = record.get("doi_matched")
    if isinstance(doi_matched, bool):
        return doi_matched, None
    crossref_canon = _doi_lookup_key(record.get("crossref_doi"))
    return (crossref_canon is not None and crossref_canon == canon), None


def _crossref_record_matches_title(
    record: dict[str, Any],
    source: dict[str, Any],
    *,
    matched_key: bytes | None = None,
) -> bool:
    source_title = source.get("title") if isinstance(source.get("title"), str) else ""
    if "title_fingerprints" in record:
        return title_fingerprints_match(
            source_title,
            record.get("title_fingerprints"),
            hmac_key=matched_key,
        )
    crossref_title = record.get("title") if isinstance(record.get("title"), str) else ""
    return titles_match(source_title, crossref_title)


def _evaluate_crossref_lookup(
    source: dict[str, Any], canon: str, lookup: dict[str, Any]
) -> tuple[str, str | None]:
    if not lookup.get("resolved"):
        reason = lookup.get("reason")
        status = (
            _UNRESOLVED_DOI_STATUSES.get(reason, "doi_lookup_failed")
            if isinstance(reason, str)
            else "doi_lookup_failed"
        )
        return status, None

    evidence_id = lookup.get("evidence_id")
    record = lookup.get("record")
    if not isinstance(record, dict):
        return "doi_lookup_failed", evidence_id
    doi_ok, matched_key = _crossref_record_matches_doi(record, canon)
    if not doi_ok:
        return "doi_mismatch", evidence_id
    if not _crossref_record_matches_title(record, source, matched_key=matched_key):
        return "title_mismatch", evidence_id
    return "resolved", evidence_id


class CitationAgent(LLMWorkerAgentBase):
    """
    Agent specialized in citation formatting and source verification.

    This agent formats citations according to academic standards,
    verifies source information, and ensures proper attribution.
    """

    def get_agent_type(self) -> str:
        """Return the agent type identifier."""
        return "citation"

    async def execute(self, task: AgentTask) -> AgentResult:
        """
        Execute a citation formatting task.

        Args:
            task: The citation task to execute

        Returns:
            AgentResult containing formatted citations
        """
        try:
            sources = task.input_data.get("sources", [])
            if not sources:
                return self.handle_error(
                    task, ValueError("Sources required for citation formatting")
                )

            style = task.input_data.get("style", "APA")
            allow_model_fallback = bool(
                task.input_data.get("allow_model_fallback", True)
            )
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
                # Step 1: Format citations using MCP Citation Tool
                citation_result = await self._format_citations_with_mcp(
                    sources,
                    style,
                    task,
                    allow_model_fallback=allow_model_fallback,
                )
                if not allow_model_fallback and not citation_result.get("success"):
                    return AgentResult(
                        task_id=task.id,
                        status="failed",
                        output={
                            "error": "citation_formatter_unavailable",
                            "reason": "citation_formatter_unavailable",
                        },
                        confidence=0.0,
                        execution_time=0.0,
                        metadata=self.build_execution_metadata(
                            error="citation_formatter_unavailable",
                            reason="citation_formatter_unavailable",
                        ),
                    )

                # Step 2: Verify source credibility and DOIs
                verification_result = await self._verify_sources_with_mcp(sources)

                # Step 3: Generate bibliography entries
                if not allow_model_fallback:
                    formatted_entries = citation_result.get("formatted_citations", [])
                    bibliography_entries = [
                        c if isinstance(c, str) else c.get("citation", str(c))
                        for c in formatted_entries
                    ]
                    bibliography_result = {
                        "success": True,
                        "bibliography": sorted(bibliography_entries),
                        "format": style,
                        "total_entries": len(bibliography_entries),
                    }
                else:
                    bibliography_result = await self._generate_bibliography_with_mcp(
                        sources, style
                    )
            finally:
                _CURRENT_CALL_IDENTITY.reset(identity_token)

            # Step 4: Export to multiple formats if requested
            export_formats = task.input_data.get("export_formats", ["text"])
            export_result = await self._export_citations(
                citation_result, export_formats
            )

            # Calculate confidence score from actual formatting/verification counts
            confidence = self._calculate_confidence(
                citation_result,
                sources,
                verified_count=verification_result.get("verified_count", 0),
            )

            output = {
                "formatted_citations": citation_result.get("formatted_citations", []),
                "bibliography": bibliography_result.get("bibliography", []),
                "citation_style": style,
                "total_references": len(sources),
                "verified_sources": verification_result.get("verified_count", 0),
                "verification_status": verification_result.get(
                    "verification_details", []
                ),
                "export_formats": export_result,
                "doi_resolution": verification_result.get("doi_results", {}),
                "source_quality_scores": verification_result.get("quality_scores", {}),
                "data_source": "mcp_tools"
                if citation_result.get("success")
                else "fallback",
                "mcp_integration_status": self._get_mcp_status(),
            }

            result = AgentResult(
                task_id=task.id,
                status="success",
                output=output,
                confidence=confidence,
                execution_time=0.0,
                metadata=self.build_execution_metadata(
                    citation_count=len(output["formatted_citations"])
                ),
            )

            if cache_key is not None:
                await self.cache_result(cache_key, result, ttl=LONG_TERM_CACHE_TTL)

            return result

        except (BudgetExceededError, asyncio.CancelledError):
            raise
        except Exception as e:
            self.log_error(f"Citation formatting failed: {e!s}")
            return self.handle_error(task, e)

    async def validate_result(self, result: AgentResult) -> bool:
        """
        Validate the citation result.

        Args:
            result: The result to validate

        Returns:
            True if valid, False otherwise
        """
        if result.status != "success":
            return result.status == "failed"

        output = result.output

        # Check required fields
        required_fields = ["formatted_citations", "bibliography", "citation_style"]
        for field in required_fields:
            if field not in output:
                self.log_warning(f"Missing required field: {field}")
                return False

        return True

    def _calculate_confidence(
        self,
        citation_data: dict[str, Any],
        sources: list[dict[str, Any]],
        verified_count: int,
    ) -> float:
        """Calculate confidence as the average of two completeness counts.

        This reports only what was actually measured: the fraction of
        sources that were formatted, and the fraction that were verified by
        ``_verify_sources_with_mcp`` (``verified_count`` is the caller's real
        verification tally, not read from ``citation_data`` — the formatting
        result's own ``verified_sources`` field is a same-named but distinct
        value that some formatting paths set to ``len(sources)``
        unconditionally, which would silently reintroduce an inflated score
        under a different name). It no longer starts from a flat 0.5
        baseline that credited every task regardless of outcome, and no
        longer adds an MCP-availability bonus — MCP being configured is not
        evidence the output is more correct.
        """
        total = len(sources)
        if total == 0:
            return 0.0

        formatted_fraction = len(citation_data.get("formatted_citations", [])) / total
        verified_fraction = verified_count / total

        return (formatted_fraction + verified_fraction) / 2

    def _resolve_call_identity(self, task: AgentTask) -> ToolCallIdentity:
        """Resolve task identity once against any bound integration scope."""
        bound = (
            self.mcp_integration.identity
            if isinstance(self.mcp_integration, MCPIntegration)
            else None
        )
        return ToolCallIdentity.from_agent_task(task, bound=bound)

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
        payload = {
            "v": 4,
            "agent_type": self.get_agent_type(),
            "agent_task_id": task.id,
            "style": task.input_data.get("style", "APA"),
            "export_formats": task.input_data.get("export_formats", ["text"]),
            "sources": task.input_data.get("sources", []),
            "allow_model_fallback": bool(
                task.input_data.get("allow_model_fallback", True)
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

    def _build_prompt(self, sources: list[dict[str, Any]], style: str) -> str:  # type: ignore[override]
        """Build prompt for Gemini."""
        sources_text = orjson.dumps(sources, option=orjson.OPT_INDENT_2).decode()
        return f"""Format the following sources according to {style} citation style:

        {sources_text}

        Provide formatted citations and bibliography in JSON format."""

    def _format_author_list(self, source: dict[str, Any]) -> str:
        """Format author list from source data."""
        authors = source.get("authors", [])
        if not authors:
            author = source.get("author", "Unknown")
            return str(author)
        if len(authors) == 1:
            return str(authors[0])
        if len(authors) == 2:
            return f"{authors[0]} & {authors[1]}"
        return f"{authors[0]} et al."

    def _generate_mock_citations(
        self,
        sources: list[dict[str, Any]],
        style: str,
    ) -> dict[str, Any]:
        """Format citations from source data."""
        formatted_citations = []
        verification_status = []

        for i, source in enumerate(sources):
            author_str = self._format_author_list(source)
            year = source.get("year", "n.d.")
            title = source.get("title", "Untitled")
            journal = source.get("journal", "")
            doi = source.get("doi")

            if style == "APA":
                citation = f"{author_str} ({year}). {title}."
                if journal:
                    citation += f" *{journal}*."
                if doi:
                    citation += f" https://doi.org/{doi}"
            elif style == "MLA":
                citation = f'{author_str}. "{title}."'
                if journal:
                    citation += f" *{journal}*,"
                citation += f" {year}."
            else:  # Chicago
                citation = f"{author_str}. {title}."
                if journal:
                    citation += f" {journal}"
                citation += f" ({year})."

            formatted_citations.append(citation)
            verification_status.append(
                {
                    "source_id": i,
                    "title": title,
                    "verified": False,
                    "doi": doi,
                    "issues": [] if doi else ["DOI not available"],
                }
            )

        bibliography = sorted(formatted_citations)

        return {
            "formatted_citations": formatted_citations,
            "bibliography": bibliography,
            "verified_sources": sum(1 for v in verification_status if v["verified"]),
            "total_sources": len(sources),
            "citation_style": style,
            "verification_status": verification_status,
        }

    async def _format_citations_with_mcp(
        self,
        sources: list[dict[str, Any]],
        style: str,
        task: AgentTask | None = None,
        *,
        allow_model_fallback: bool = True,
    ) -> dict[str, Any]:
        """
        Format citations using MCP Citation Tool or Gemini structured output.

        Args:
            sources: List of source dictionaries
            style: Citation style (APA, MLA, Chicago)
            allow_model_fallback: Whether a missing/failing tool may fall back to a model

        Returns:
            Citation formatting results
        """
        if not self.mcp_integration:
            if not allow_model_fallback:
                return {"success": False, "reason": "citation_formatter_unavailable"}
            self.log_warning("MCP integration not available, using Gemini fallback")
            return await self._format_citations_with_gemini(sources, style, task)

        identity = _CURRENT_CALL_IDENTITY.get()
        if identity is None and task is not None:
            identity = self._resolve_call_identity(task)
        result = await self.mcp_integration.format_citations(
            sources=sources, style=style, identity=identity
        )

        if result.get("success"):
            self.log_info(
                f"MCP citation formatting successful: {len(sources)} sources in {style} style"
            )
            return dict(result)

        self.log_error(
            f"MCP citation formatting failed: {result.get('error', 'Unknown error')}"
        )
        if not allow_model_fallback:
            return {"success": False, "reason": "citation_formatter_unavailable"}
        return await self._format_citations_with_gemini(sources, style, task)

    async def _format_citations_with_gemini(
        self,
        sources: list[dict[str, Any]],
        style: str,
        task: AgentTask | None = None,
    ) -> dict[str, Any]:
        """
        Format citations using Gemini structured output when MCP unavailable.

        Args:
            sources: List of source dictionaries
            style: Citation style (APA, MLA, Chicago)

        Returns:
            Citation formatting results
        """
        from src.agents.schemas import CitationSchema

        prompt = f"""Format the following academic sources in {style} citation style:

Sources:
{orjson.dumps(sources, option=orjson.OPT_INDENT_2).decode()}

Format each source as a complete {style} citation with proper formatting.
Include all available metadata (authors, year, title, journal, DOI).

Return formatted citations as structured JSON."""

        try:
            result = await self._generate_structured_with_routing(
                prompt, CitationSchema, task=task, tier="simple"
            )

            formatted_citations = [
                {
                    "citation": citation.citation_text,
                    "source_id": citation.source_id or f"source_{i}",
                }
                for i, citation in enumerate(result.citations)
            ]

            return {
                "success": True,
                "formatted_citations": formatted_citations,
                "total_sources": result.total_sources or len(sources),
                "citation_style": result.style,
            }

        except (
            GenerationPolicyUnsupportedError,
            PlanProviderUnavailableError,
            BudgetExceededError,
            asyncio.CancelledError,
        ):
            raise
        except Exception as e:
            self.log_error(f"Citation formatting failed: {e}")
            return self._generate_mock_citations(sources, style)

    async def _verify_sources_with_mcp(
        self, sources: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """
        Verify source credibility and resolve DOIs using MCP tools.

        Args:
            sources: List of source dictionaries

        Returns:
            Source verification results
        """
        verification_details = []
        doi_results = {}
        quality_scores = {}
        verified_count = 0
        lookup_state = _DoiLookupState()
        identity = _CURRENT_CALL_IDENTITY.get()

        for i, source in enumerate(sources):
            source_id = f"source_{i}"
            verification_result = await self._verify_single_source(
                source, source_id, lookup_state=lookup_state, identity=identity
            )

            verification_details.append(verification_result)

            if verification_result.get("verified"):
                verified_count += 1

            if verification_result.get("doi_resolved"):
                doi_results[source_id] = {
                    "doi_status": verification_result["doi_status"],
                    "doi_resolved": True,
                    "evidence_id": verification_result.get("evidence_id"),
                }

            quality_scores[source_id] = verification_result.get("quality_score", 0.5)

        return {
            "verified_count": verified_count,
            "verification_details": verification_details,
            "doi_results": doi_results,
            "quality_scores": quality_scores,
            "total_processed": len(sources),
        }

    async def _verify_single_source(
        self,
        source: dict[str, Any],
        source_id: str,
        *,
        lookup_state: _DoiLookupState | None = None,
        identity: ToolCallIdentity | None = None,
    ) -> dict[str, Any]:
        """
        Verify a single source using various criteria.

        Args:
            source: Source dictionary
            source_id: Unique identifier for the source
            lookup_state: Optional per-task DOI lookup cache and counter

        Returns:
            Verification result for the source
        """
        verification_result: dict[str, Any] = {
            "source_id": source_id,
            "verified": False,
            "quality_score": 0.5,
            "issues": [],
            "doi_resolved": False,
            "doi_status": "doi_missing",
            "evidence_id": None,
            "doi_info": {},
        }
        quality_score: float = 0.5
        issues: list[str] = []

        # Check required fields
        required_fields = ["title", "authors", "year"]
        missing_fields = [field for field in required_fields if not source.get(field)]

        if missing_fields:
            issues.append(f"Missing fields: {', '.join(missing_fields)}")
            quality_score -= 0.2

        doi_status, evidence_id = await self._verify_source_doi(
            source, lookup_state=lookup_state, identity=identity
        )
        verification_result["doi_status"] = doi_status
        verification_result["evidence_id"] = evidence_id
        if doi_status == "resolved":
            verification_result["doi_resolved"] = True
            quality_score += 0.2
        else:
            issue = _DOI_STATUS_ISSUES.get(doi_status)
            if issue:
                issues.append(issue)

        year = source.get("year")
        if year:
            try:
                year_int = int(year)
                current_year = datetime.now(UTC).year
                if year_int > current_year:
                    issues.append("Future publication year")
                    quality_score -= 0.1
                elif year_int < 1800:
                    issues.append("Very old publication year")
                    quality_score -= 0.1
            except (ValueError, TypeError):
                issues.append("Invalid year format")
                quality_score -= 0.1

        # Journal-name substring matching is not a source-quality measurement
        # and has been removed (it previously granted a quality bonus for any
        # journal name containing e.g. "nature" or "science" as a substring).

        # Overall verification status
        verification_result["quality_score"] = quality_score
        verification_result["issues"] = issues
        verification_result["verified"] = verification_result["doi_resolved"]
        verification_result["status"] = (
            "verified" if verification_result["verified"] else "unverified"
        )

        return verification_result

    async def _lookup_doi_cached(
        self,
        raw_doi: str,
        canon: str,
        lookup_state: _DoiLookupState | None,
        *,
        identity: ToolCallIdentity | None = None,
    ) -> dict[str, Any] | None:
        if lookup_state is not None and canon in lookup_state.cache:
            return lookup_state.cache[canon]
        if (
            lookup_state is not None
            and lookup_state.lookups_used >= MAX_DOI_LOOKUPS_PER_TASK
        ):
            return None
        if lookup_state is not None:
            lookup_state.lookups_used += 1
        lookup = await self._resolve_doi(raw_doi, identity=identity)
        if lookup_state is not None:
            lookup_state.cache[canon] = lookup
        return lookup

    async def _verify_source_doi(
        self,
        source: dict[str, Any],
        *,
        lookup_state: _DoiLookupState | None = None,
        identity: ToolCallIdentity | None = None,
    ) -> tuple[str, str | None]:
        raw_doi = source.get("doi")
        if raw_doi is None or raw_doi == "":
            return "doi_missing", None
        if not isinstance(raw_doi, str) or not is_valid_doi(raw_doi):
            return "doi_malformed", None
        if not self.mcp_integration:
            return "doi_lookup_unavailable", None

        canon = _ascii_lower(raw_doi)

        lookup = await self._lookup_doi_cached(
            raw_doi, canon, lookup_state, identity=identity
        )
        if lookup is None:
            return "doi_lookup_capped", None
        return _evaluate_crossref_lookup(source, canon, lookup)

    async def _resolve_doi(
        self, doi: str, *, identity: ToolCallIdentity | None = None
    ) -> dict[str, Any]:
        """Resolve a DOI through ``mcp_integration`` when configured, else format-check only."""
        if not doi or not is_valid_doi(doi):
            return {
                "resolved": False,
                "checked": "format_only",
                "reason": "invalid_doi_format",
            }
        if not self.mcp_integration:
            return {
                "resolved": False,
                "checked": "format_only",
                "reason": "doi_resolution_unavailable",
            }
        effective_identity = (
            identity if identity is not None else _CURRENT_CALL_IDENTITY.get()
        )
        result = await self.mcp_integration.resolve_doi(
            doi, identity=effective_identity
        )
        return dict(result)

    async def _generate_bibliography_with_mcp(
        self,
        sources: list[dict[str, Any]],
        style: str,
        task: AgentTask | None = None,
    ) -> dict[str, Any]:
        """
        Generate bibliography using MCP Citation Tool.

        Args:
            sources: List of source dictionaries
            style: Citation style

        Returns:
            Bibliography generation results
        """
        if not self.mcp_integration:
            # Fallback bibliography generation
            citations = []
            for source in sources:
                citation = self._format_single_citation(source, style)
                citations.append(citation)

            return {
                "success": True,
                "bibliography": sorted(citations),
                "format": style,
                "fallback": True,
            }

        identity = _CURRENT_CALL_IDENTITY.get()
        if identity is None and task is not None:
            identity = self._resolve_call_identity(task)
        result = await self.mcp_integration.format_citations(
            sources=sources, style=style, identity=identity
        )

        if result.get("success"):
            citations = result.get("formatted_citations", [])
            bibliography = [
                c if isinstance(c, str) else c.get("citation", str(c))
                for c in citations
            ]

            return {
                "success": True,
                "bibliography": sorted(bibliography),
                "format": style,
                "total_entries": len(bibliography),
            }

        self.log_error("MCP bibliography generation failed")
        citations = [self._format_single_citation(source, style) for source in sources]
        return {
            "success": True,
            "bibliography": sorted(citations),
            "format": style,
            "fallback": True,
        }

    async def _export_citations(
        self, citation_result: dict[str, Any], export_formats: list[str]
    ) -> dict[str, Any]:
        """
        Export citations to multiple formats.

        Args:
            citation_result: Citation formatting results
            export_formats: List of formats to export to

        Returns:
            Export results for each format
        """
        exports = {}
        citations = citation_result.get("formatted_citations", [])

        for format_type in export_formats:
            if format_type.lower() == "text":
                exports["text"] = self._export_to_text(citations)
            elif format_type.lower() == "json":
                exports["json"] = self._export_to_json(citations)
            elif format_type.lower() == "csv":
                exports["csv"] = self._export_to_csv(citations)
            else:
                self.log_warning(f"Unsupported export format: {format_type}")

        return exports

    def _export_to_text(self, citations: list[Any]) -> str:
        """Export citations to plain text format."""
        if not citations:
            return ""

        text_lines = []
        for i, citation in enumerate(citations, 1):
            if isinstance(citation, dict):
                citation_text = citation.get("citation", str(citation))
            else:
                citation_text = str(citation)
            text_lines.append(f"{i}. {citation_text}")

        return "\n".join(text_lines)

    def _export_to_json(self, citations: list[Any]) -> str:
        """Export citations to JSON format."""
        return orjson.dumps(citations, option=orjson.OPT_INDENT_2).decode()

    def _export_to_csv(self, citations: list[Any]) -> str:
        """Export citations to CSV format."""
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["Citation"])

        for citation in citations:
            if isinstance(citation, dict):
                citation_text = citation.get("citation", str(citation))
            else:
                citation_text = str(citation)
            writer.writerow([citation_text])

        return buffer.getvalue()

    def _format_single_citation(self, source: dict[str, Any], style: str) -> str:
        """
        Format a single citation in the specified style.

        Args:
            source: Source dictionary
            style: Citation style

        Returns:
            Formatted citation string
        """
        author = (
            source.get("authors", ["Unknown"])[0]
            if source.get("authors")
            else "Unknown"
        )
        year = source.get("year", "n.d.")
        title = source.get("title", "Untitled")
        journal = source.get("journal", "")

        if style.upper() == "APA":
            citation = f"{author} ({year}). {title}."
            if journal:
                citation += f" {journal}."
        elif style.upper() == "MLA":
            citation = f'{author}. "{title}." {journal}, {year}.'
        elif style.upper() == "CHICAGO":
            citation = f'{author}. "{title}." {journal} ({year}).'
        else:
            citation = f"{author}. {title}. {year}."

        return citation

    def _get_mcp_status(self) -> dict[str, Any]:
        """Get MCP integration status for citations."""
        if not self.mcp_integration:
            return {"enabled": False, "status": "not_configured"}

        return {
            "enabled": True,
            "status": "configured",
            "tools_available": ["citation_formatter", "doi_resolver"],
            "fallback_enabled": getattr(self.mcp_integration, "enable_fallback", False),
        }
