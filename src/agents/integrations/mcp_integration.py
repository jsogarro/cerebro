"""MCP Integration for Agents.

The integration layer between agents and MCP tools. Every operation runs
through the tool boundary (:mod:`src.core.tools`); the specifications it is
registered under are in :mod:`src.agents.integrations.mcp_tool_specs`.

Packet 4-Char characterized what this replaces, and the shape of the result is
a direct answer to each finding:

- ``data_source`` was computed as ``"mcp_tools" if success else "fallback"``,
  checking only ``success`` and never ``fallback`` — and every fallback set
  ``success: True``. A fabricated stand-in therefore reached the user labelled
  as a real tool result. **A degraded result now reports ``success: False``.**
  The flag is projected from a boundary outcome, and only the boundary can mint
  a successful one, so the mislabelling is not corrected by a better
  conditional — it is unrepresentable.
- One flaky call and a sustained outage produced the identical value. They are
  now distinct ``tool_outcome`` states carried to the caller.
- Sanitization ran on academic search alone. It now runs inside every handler,
  on the whole payload.
- No public method threaded a run/task/attempt id. Every operation takes an
  optional :class:`~src.agents.tools.mediation.ToolCallIdentity`, and a call
  made without one is recorded and reported as uncorrelatable rather than
  given a plausible identifier.
- ``initialize()`` constructed ``MCPClient()`` before its own try/except, so a
  construction failure escaped the fallback, the breaker, and the sanitizer
  entirely — for every caller that does not inject a client, which is every
  caller in production. Construction now happens inside the mediated handler,
  where a failure is an ordinary recorded tool error.

**What a terminal degraded result still contains.** With ``enable_fallback`` on, the
payload carries stand-in content so a partially-working pipeline keeps moving.
Every level of it says so: ``success`` is ``False``, ``degraded`` is ``True``,
``data_source`` is ``"fallback"``, ``fallback`` is ``True``, and each
fabricated source carries ``source: "fallback"``. Deleting the fabrication
outright is a separate decision from routing, and it is not this module's to
make; what routing guarantees is that no consumer can mistake it for measured
data by reading the flag it already reads.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

from pydantic import JsonValue
from sqlalchemy.exc import SQLAlchemyError
from structlog import get_logger

import src.core.budget as budget_module
from src.agents.integrations.mcp_tool_specs import (
    DEFAULT_MCP_TIMEOUT_SECONDS,
    TOOL_ACADEMIC_SEARCH,
    TOOL_ANALYZE_STATISTICS,
    TOOL_DATETIME_INFO,
    TOOL_FORMAT_CITATIONS,
    TOOL_LIBRARY_SEARCH,
    TOOL_RESOLVE_DOI,
    TOOL_SOURCE_FETCH,
    TOOL_UNIT_CONVERSION,
    ResearchToolSet,
    build_specs,
)
from src.agents.tools.mediation import (
    DEFAULT_GRANT_TTL,
    InMemoryToolAuditStore,
    SelfIssuedPolicy,
    SelfIssueLimits,
    ToolCallIdentity,
    build_tool_boundary,
    plain,
    self_issued_grant,
)
from src.core.acquisition.doi import encode_doi_path
from src.core.acquisition.fetch_tool import SourceFetcher
from src.core.acquisition.passages import DEFAULT_WINDOW_CHARS, ReadPassage
from src.core.acquisition.snapshots import SnapshotStore
from src.core.acquisition.sources import SourceType
from src.core.budget import BudgetExceededError, BudgetLedger
from src.core.contracts.capabilities import CapabilityGrant
from src.core.contracts.pinning import PinnedVersions
from src.core.contracts.provenance import ToolInvocation
from src.core.contracts.trust import TrustClassification
from src.core.library.search import (
    DEFAULT_LIBRARY_SEARCH_K,
    LIBRARY_MIN_SPARE_INVOCATIONS,
    LibrarySearchBackend,
    LibrarySearchInput,
)
from src.core.tools import (
    RenderedPrompt,
    ToolAuditStore,
    ToolBoundary,
    ToolOutcome,
    ToolOutcomeStatus,
)
from src.core.tools.outbound import OUTBOUND_TOOL_MAX_INPUT_TRUST
from src.security.content_sanitizer import ContentSanitizer

logger = get_logger()

_SOURCE_RECORDER_ERRORS = (
    SQLAlchemyError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    LookupError,
)

EvidenceRecorder = Callable[[ToolInvocation, str | None], Awaitable[dict[str, Any]]]
"""Persists the sources a durable search invocation returned as evidence."""


class SourceRecorder(Protocol):
    """Persists durable API-response and fetched-source evidence."""

    async def record_api_response(
        self,
        invocation: ToolInvocation,
        organization_id: str | None,
        *,
        source_uri: str,
    ) -> str: ...

    async def record_fetched(
        self,
        invocation: ToolInvocation,
        organization_id: str | None,
        *,
        bibliography: Mapping[str, JsonValue] | None = None,
        search_evidence_id: str | None = None,
    ) -> dict[str, Any]: ...


DEFAULT_MCP_INPUT_TRUST = TrustClassification.USER_SUPPLIED
"""The trust label a caller that does not state one is taken to be supplying.

A *default*, not a constant. Every operation accepts `input_trust`, so an agent
forwarding text a model rewrote from a retrieved source can declare
`derived_untrusted` and be refused by the ceiling below. Without that
parameter the ceiling could never be exceeded and the check would be
decorative.
"""

MCP_MAX_INPUT_TRUST = TrustClassification.EXTERNAL_UNTRUSTED
"""Default input-trust ceiling for MCP operations without a stricter per-tool cap.

Free-text outbound tools declare a tighter ceiling in
:data:`~src.core.tools.outbound.OUTBOUND_TOOL_MAX_INPUT_TRUST` so retrieved
external text cannot steer outbound query arguments. ``derived_untrusted`` is
refused across all MCP operations.
"""

MCP_OUTPUT_TRUST = TrustClassification.EXTERNAL_UNTRUSTED
"""Everything these tools return came from outside the tenant boundary.

Declared rather than derived. The boundary would otherwise propagate the input
label forward, and ``USER_SUPPLIED`` is a materially weaker statement about a
paper abstract fetched from arxiv than ``EXTERNAL_UNTRUSTED`` is.
"""


class MCPIntegration:
    """Integration layer between agents and MCP tools.

    Provides a production-ready interface for agents to access external tools,
    with every call mediated and every degraded outcome explicit.
    """

    def __init__(
        self,
        mcp_client: Any | None = None,
        config: dict[str, Any] | None = None,
        enable_fallback: bool = True,
        *,
        identity: ToolCallIdentity | None = None,
        boundary: ToolBoundary | None = None,
        audit_store: ToolAuditStore | None = None,
        grants: Sequence[CapabilityGrant] | None = None,
        self_issue_limits: SelfIssueLimits | None = None,
        evidence_recorder: EvidenceRecorder | None = None,
        source_recorder: SourceRecorder | None = None,
        budget: BudgetLedger | None = None,
        snapshot_store: SnapshotStore | None = None,
        source_fetcher: SourceFetcher | None = None,
        library_backend: LibrarySearchBackend | None = None,
        library_recorder: Any | None = None,
        pinned_versions: PinnedVersions | None = None,
    ):
        """Initialize MCP integration.

        Args:
            mcp_client: Optional pre-configured MCP client.
            config: Configuration dictionary.
            enable_fallback: Whether a degraded result carries stand-in content.
            identity: Default run/task/attempt correlation for calls that do
                not supply their own.
            boundary: An already-configured tool boundary. Supply one to share
                breaker state and provenance with the rest of a run.
            audit_store: Where invocations are recorded. Defaults to an
                in-memory store, which is not durable — see
                ``src/agents/tools/mediation.py``.
            grants: Capability grants from a real issuer. When omitted,
                non-durable callers retain the legacy self-issued behavior;
                durable callers receive no grants and are denied by the
                boundary.
            evidence_recorder: Persists academic search results as run-owned
                evidence before they are returned. Supply only with a durable
                audit store: the evidence cites the invocation row.

        """
        self._budget = budget
        self._evidence_recorder = evidence_recorder
        self._source_recorder = source_recorder
        self._library_backend = library_backend
        self._library_recorder = library_recorder
        self.config = config or {}
        self.enable_fallback = enable_fallback
        self._client = mcp_client
        self._initialized = False
        self._identity = identity
        self._grants = list(grants) if grants is not None else None
        self._self_issue_limits = self_issue_limits
        self._pinned_versions = pinned_versions

        # S3: Content sanitizer for prompt injection defense at external boundaries
        self._content_sanitizer = ContentSanitizer(enable_logging=True)

        self._boundary = boundary or build_tool_boundary(
            audit_store=audit_store or InMemoryToolAuditStore()
        )
        for spec in build_specs(
            client=self._connected_client,
            sanitizer=self._content_sanitizer,
            timeout_seconds=float(
                self.config.get("tool_timeout_seconds", DEFAULT_MCP_TIMEOUT_SECONDS)
            ),
            snapshot_store=snapshot_store,
            source_fetcher=source_fetcher,
            library_backend=library_backend,
        ):
            self._boundary.register(spec)

        logger.info("mcp_integration_initialized", fallback_enabled=enable_fallback)

    @property
    def boundary(self) -> ToolBoundary:
        """The mediator every MCP operation in this integration runs through."""

        return self._boundary

    @property
    def identity(self) -> ToolCallIdentity | None:
        """Default bound identity configured on this integration, if any."""

        return self._identity

    @property
    def pinned_versions(self) -> PinnedVersions | None:
        """Admitted component pins configured on this integration, if any."""

        return self._pinned_versions

    @property
    def budget(self) -> BudgetLedger | None:
        """Budget ledger bound to this integration, if any."""

        return self._budget

    @property
    def has_library_support(self) -> bool:
        """Return True when both a library backend and a durable library recorder are configured."""

        return self._library_backend is not None and self._library_recorder is not None

    def has_upload_cipher(self) -> bool:
        """Return True when the configured library recorder has a document cipher."""
        checker = getattr(self._library_recorder, "has_cipher", None)
        return bool(checker()) if callable(checker) else False

    def has_grant(
        self, tool_name: str, *, identity: ToolCallIdentity | None = None
    ) -> bool:
        """Return True when this integration holds an active grant for ``tool_name``."""
        now = datetime.now(UTC)
        call_identity = self._resolve_identity(identity, tool_name=tool_name)
        if self._grants is not None:
            return any(
                grant.tool_name == tool_name and grant.expires_at > now
                for grant in self._grants
            )
        if call_identity.durable:
            return False
        if self._self_issue_limits is not None:
            return (
                tool_name in self._self_issue_limits.tools
                and self._self_issue_limits.not_after > now
            )
        return True

    async def live_document_ids(
        self,
        document_ids: Sequence[UUID],
        *,
        identity: ToolCallIdentity | None = None,
    ) -> set[UUID]:
        """Return the subset of ``document_ids`` still live and unexpired."""
        del identity
        checker = getattr(self._library_backend, "live_document_ids", None)
        if not callable(checker) or not document_ids:
            return set()
        result: set[UUID] = await checker(document_ids)
        return result

    async def initialize(self) -> None:
        """Construct and health-check the client, if that has not happened.

        Retained for callers that want to warm the client up front. It is no
        longer a precondition of any operation: each handler obtains the client
        itself, inside the boundary, so a construction failure is a mediated,
        recorded, breaker-counted outcome instead of an exception thrown past
        every protection this class offers.
        """

        try:
            await self._connected_client()
        except Exception as error:
            logger.error("mcp_client_initialization_failed", error=str(error))
            if not self.enable_fallback:
                raise

    async def _connected_client(self) -> Any:
        """Return the tool provider, building it lazily on first use."""

        if self._client is None:
            self._client = ResearchToolSet()
            self._initialized = True
            return self._client

        if isinstance(self._client, ResearchToolSet):
            self._initialized = True
            return self._client

        if not self._initialized:
            health = await self._client.health_check()
            if health.get("client") == "healthy":
                self._initialized = True
                logger.info("mcp_client_initialized")
            else:
                logger.warning("mcp_client_health_check_failed", health=health)
        return self._client

    # ------------------------------------------------------------------
    # operations
    # ------------------------------------------------------------------

    async def search_academic_sources(
        self,
        query: str,
        databases: list[str] | None = None,
        max_results: int = 20,
        filters: dict[str, Any] | None = None,
        *,
        identity: ToolCallIdentity | None = None,
        input_trust: TrustClassification = DEFAULT_MCP_INPUT_TRUST,
    ) -> dict[str, Any]:
        """Search academic databases through the boundary."""

        databases = databases or ["arxiv"]
        outcome, call_identity = await self._invoke(
            TOOL_ACADEMIC_SEARCH,
            {
                "query": query,
                "databases": databases,
                "max_results": max_results,
                "filters": filters or {},
            },
            identity=identity,
            input_trust=input_trust,
        )
        if outcome is None:
            return self._capped(
                call_identity,
                empty={
                    "sources": [],
                    "total_found": 0,
                    "databases_searched": databases,
                    "search_strategy": "Unavailable",
                },
            )
        if outcome.succeeded:
            payload = self._succeeded(outcome, call_identity)
            payload["source_evidence"] = await self._record_source_evidence(
                outcome.invocation, call_identity
            )
            return payload
        if outcome.status is ToolOutcomeStatus.IN_PROGRESS:
            return self._in_progress(
                outcome,
                call_identity,
                empty={
                    "sources": [],
                    "total_found": 0,
                    "databases_searched": [],
                    "search_strategy": "",
                },
            )
        return self._degraded(
            outcome,
            call_identity,
            fallback=lambda: self._fallback_academic_search(
                query, databases, max_results
            ),
            empty={
                "sources": [],
                "total_found": 0,
                "databases_searched": databases,
                "search_strategy": "Unavailable",
            },
        )

    async def search_library(
        self,
        query: str | LibrarySearchInput,
        k: int = DEFAULT_LIBRARY_SEARCH_K,
        *,
        include_uploads: bool = True,
        identity: ToolCallIdentity | None = None,
    ) -> dict[str, Any]:
        """Search the persistent library through the tool boundary and register hits as run evidence."""
        empty_summary = {
            "recorded": [],
            "already_recorded": 0,
            "skipped": 0,
            "failed": [],
            "sources": [],
        }
        if self._library_recorder is None:
            return {
                "success": False,
                "sources": [],
                "source_evidence": empty_summary,
                "upload_texts": {},
                "library_candidates": 0,
                "dropped_unverifiable": 0,
                "skipped_reason": "no_recorder",
                "uploads_skipped_reason": None,
                "tool_invocation_id": None,
            }

        if self._budget is not None:
            remaining_tools = getattr(self._budget, "remaining_tool_invocations", None)
            if getattr(self._budget, "exceeded", None) is not None or (
                isinstance(remaining_tools, int)
                and (remaining_tools - 1) < LIBRARY_MIN_SPARE_INVOCATIONS
            ):
                return {
                    "success": False,
                    "sources": [],
                    "source_evidence": empty_summary,
                    "upload_texts": {},
                    "library_candidates": 0,
                    "dropped_unverifiable": 0,
                    "skipped_reason": "budget",
                    "uploads_skipped_reason": None,
                    "tool_invocation_id": None,
                }

        payload = (
            query.model_dump()
            if isinstance(query, LibrarySearchInput)
            else {
                "query": query,
                "k": k,
                "year_start": None,
                "year_end": None,
                "include_uploads": include_uploads,
            }
        )
        outcome, call_identity = await self._invoke(
            TOOL_LIBRARY_SEARCH,
            payload,
            identity=identity,
            input_trust=DEFAULT_MCP_INPUT_TRUST,
        )
        if outcome is None:
            return {
                "success": False,
                "sources": [],
                "source_evidence": empty_summary,
                "upload_texts": {},
                "library_candidates": 0,
                "dropped_unverifiable": 0,
                "skipped_reason": "budget",
                "uploads_skipped_reason": None,
                "tool_invocation_id": None,
            }
        if not outcome.succeeded:
            reason = (
                "no_grant"
                if outcome.status is ToolOutcomeStatus.DENIED
                else (outcome.error_code or outcome.status.value)
            )
            return {
                "success": False,
                "sources": [],
                "source_evidence": empty_summary,
                "upload_texts": {},
                "library_candidates": 0,
                "dropped_unverifiable": 0,
                "skipped_reason": reason,
                "uploads_skipped_reason": None,
                "tool_invocation_id": outcome.invocation.tool_invocation_id,
            }

        data = plain(outcome.unwrap())
        status = str(data.get("status") or "ok")
        hits = data.get("hits") or []
        candidate_count = len(hits) if isinstance(hits, Sequence) else 0
        if status != "ok":
            return {
                "success": True,
                "sources": [],
                "source_evidence": empty_summary,
                "upload_texts": {},
                "library_candidates": 0,
                "dropped_unverifiable": 0,
                "skipped_reason": status,
                "uploads_skipped_reason": None,
                "tool_invocation_id": outcome.invocation.tool_invocation_id,
            }

        try:
            recorded = await self._library_recorder(
                outcome.invocation, call_identity.organization_id
            )
        except BudgetExceededError:
            raise
        except (
            RuntimeError,
            ValueError,
            TypeError,
            LookupError,
            OSError,
            SQLAlchemyError,
        ) as error:
            logger.warning(
                "library_evidence_recorder_failed",
                error_type=type(error).__name__,
            )
            return {
                "success": False,
                "sources": [],
                "source_evidence": empty_summary,
                "upload_texts": {},
                "library_candidates": candidate_count,
                "dropped_unverifiable": candidate_count,
                "skipped_reason": None,
                "uploads_skipped_reason": None,
                "tool_invocation_id": outcome.invocation.tool_invocation_id,
            }

        return {
            "success": True,
            "sources": list(recorded.get("sources") or ()),
            "source_evidence": dict(recorded.get("source_evidence") or empty_summary),
            "upload_texts": dict(recorded.get("upload_texts") or {}),
            "library_candidates": candidate_count,
            "dropped_unverifiable": int(recorded.get("dropped_unverifiable", 0)),
            "skipped_reason": None,
            "uploads_skipped_reason": recorded.get("uploads_skipped_reason"),
            "tool_invocation_id": outcome.invocation.tool_invocation_id,
        }

    async def format_citations(
        self,
        sources: list[dict[str, Any]],
        style: str = "APA",
        *,
        identity: ToolCallIdentity | None = None,
        input_trust: TrustClassification = DEFAULT_MCP_INPUT_TRUST,
        prompt: RenderedPrompt | None = None,
    ) -> dict[str, Any]:
        """Format citations through the boundary."""

        outcome, call_identity = await self._invoke(
            TOOL_FORMAT_CITATIONS,
            {"sources": sources, "style": style},
            identity=identity,
            input_trust=input_trust,
            prompt=prompt,
        )
        if outcome is None:
            return self._capped(
                call_identity,
                empty={
                    "formatted_citations": [],
                    "style": style,
                    "total_sources": len(sources),
                },
            )
        if outcome.succeeded:
            return self._succeeded(outcome, call_identity)
        if outcome.status is ToolOutcomeStatus.IN_PROGRESS:
            return self._in_progress(
                outcome,
                call_identity,
                empty={
                    "formatted_citations": [],
                    "style": "",
                    "total_sources": 0,
                },
            )
        return self._degraded(
            outcome,
            call_identity,
            fallback=lambda: self._fallback_citation_formatting(sources, style),
            empty={
                "formatted_citations": [],
                "style": style,
                "total_sources": len(sources),
            },
        )

    async def resolve_doi(
        self,
        doi: str,
        *,
        identity: ToolCallIdentity | None = None,
    ) -> dict[str, Any]:
        """Resolve a DOI against Crossref through the tool boundary."""

        outcome, call_identity = await self._invoke(
            TOOL_RESOLVE_DOI,
            {"doi": doi},
            identity=identity,
            input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        )
        if outcome is None:
            return {
                "resolved": False,
                "reason": "skipped_cap",
                "record": None,
                "evidence_id": None,
            }
        if outcome.succeeded:
            data = plain(outcome.unwrap())
            resolved = bool(data.get("resolved", False))
            reason = data.get("reason")
            record = data.get("record") if resolved else None
            evidence_id: str | None = None
            if resolved and self._source_recorder is not None:
                stored_doi = str((outcome.invocation.input or {}).get("doi") or "")
                try:
                    evidence_id = await self._source_recorder.record_api_response(
                        outcome.invocation,
                        call_identity.organization_id,
                        source_uri=f"https://doi.org/{encode_doi_path(stored_doi)}",
                    )
                except BudgetExceededError:
                    raise
                except _SOURCE_RECORDER_ERRORS as error:
                    logger.warning(
                        "doi_evidence_recording_failed",
                        tool_invocation_id=outcome.invocation.tool_invocation_id,
                        error=type(error).__name__,
                    )
                    evidence_id = None
            return {
                "resolved": resolved,
                "reason": reason,
                "record": record,
                "evidence_id": evidence_id,
            }
        if outcome.status is ToolOutcomeStatus.DENIED:
            return {
                "resolved": False,
                "reason": "denied",
                "record": None,
                "evidence_id": None,
            }
        if outcome.status is ToolOutcomeStatus.INVALID_INPUT:
            return {
                "resolved": False,
                "reason": "invalid_doi_format",
                "record": None,
                "evidence_id": None,
            }
        return {
            "resolved": False,
            "reason": outcome.error_code or outcome.status.value,
            "record": None,
            "evidence_id": None,
        }

    async def analyze_statistics(
        self,
        operation: str,
        data: list[Any] | None = None,
        *,
        identity: ToolCallIdentity | None = None,
        input_trust: TrustClassification = DEFAULT_MCP_INPUT_TRUST,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Perform statistical analysis through the boundary."""

        outcome, call_identity = await self._invoke(
            TOOL_ANALYZE_STATISTICS,
            {"operation": operation, "data": data, **kwargs},
            identity=identity,
            input_trust=input_trust,
        )
        if outcome is None:
            return self._capped(
                call_identity,
                empty={
                    "analysis": {},
                    "operation": operation,
                    "data_points": len(data) if data else 0,
                },
            )
        if outcome.succeeded:
            return self._succeeded(outcome, call_identity)
        if outcome.status is ToolOutcomeStatus.IN_PROGRESS:
            return self._in_progress(
                outcome,
                call_identity,
                empty={"analysis": {}, "operation": "", "data_points": 0},
            )
        return self._degraded(
            outcome,
            call_identity,
            fallback=lambda: self._fallback_statistical_analysis(
                operation, data, **kwargs
            ),
            empty={
                "analysis": {},
                "operation": operation,
                "data_points": len(data) if data else 0,
            },
        )

    async def fetch_source(
        self,
        source_uri: str,
        source_type: SourceType | str = SourceType.ACADEMIC_PAPER,
        *,
        identity: ToolCallIdentity | None = None,
        input_trust: TrustClassification = DEFAULT_MCP_INPUT_TRUST,
        bibliography: Mapping[str, JsonValue] | None = None,
        search_evidence_id: str | None = None,
    ) -> dict[str, Any]:
        """Fetch an allowlisted external source through the SSRF-hardened boundary."""

        resolved_type = (
            source_type.value if isinstance(source_type, SourceType) else source_type
        )
        outcome, call_identity = await self._invoke(
            TOOL_SOURCE_FETCH,
            {"source_uri": source_uri, "source_type": resolved_type},
            identity=identity,
            input_trust=input_trust,
        )
        if outcome is None:
            return self._capped(
                call_identity,
                empty={
                    "status": "skipped_cap",
                    "recording": "not_recorded",
                    "evidence_id": None,
                },
            )
        if outcome.succeeded:
            payload = self._succeeded(outcome, call_identity)
            if self._source_recorder is None:
                payload["recording"] = (
                    "no_text"
                    if not payload.get("extracted_text_sha256")
                    else "not_recorded"
                )
                payload["evidence_id"] = None
            else:
                try:
                    rec = await self._source_recorder.record_fetched(
                        outcome.invocation,
                        call_identity.organization_id,
                        bibliography=bibliography,
                        search_evidence_id=search_evidence_id,
                    )
                    payload["recording"] = rec.get("status", "failed")
                    payload["evidence_id"] = rec.get("evidence_id")
                except BudgetExceededError:
                    raise
                except _SOURCE_RECORDER_ERRORS as error:
                    logger.warning(
                        "fetched_source_recording_failed",
                        tool_invocation_id=outcome.invocation.tool_invocation_id,
                        error=type(error).__name__,
                    )
                    payload["recording"] = "failed"
                    payload["evidence_id"] = None
            return payload
        if outcome.status is ToolOutcomeStatus.IN_PROGRESS:
            return self._in_progress(outcome, call_identity, empty={})
        return self._degraded(
            outcome,
            call_identity,
            fallback=dict,
            empty={},
        )

    async def read_evidence_passages(
        self,
        evidence_id: str,
        *,
        identity: ToolCallIdentity | None = None,
        max_chars: int = DEFAULT_WINDOW_CHARS,
        overlap_chars: int = 0,
    ) -> list[ReadPassage]:
        """Read verified, redacted passage windows for a recorded evidence id."""
        reader = getattr(self._source_recorder, "read_evidence_passages", None)
        if not callable(reader):
            return []
        call_identity = self._resolve_identity(identity, tool_name=TOOL_SOURCE_FETCH)
        result: list[ReadPassage] = await reader(
            evidence_id,
            call_identity.organization_id,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        return result

    async def get_datetime_info(
        self,
        operation: str,
        *,
        date_iso: str | None = None,
        days: int | None = None,
        other_date_iso: str | None = None,
        identity: ToolCallIdentity | None = None,
        input_trust: TrustClassification = DEFAULT_MCP_INPUT_TRUST,
    ) -> dict[str, Any]:
        """Run UTC datetime queries and arithmetic through the tool boundary."""

        outcome, call_identity = await self._invoke(
            TOOL_DATETIME_INFO,
            {
                "operation": operation,
                "date_iso": date_iso,
                "days": days,
                "other_date_iso": other_date_iso,
            },
            identity=identity,
            input_trust=input_trust,
        )
        if outcome is None:
            return self._capped(call_identity, empty={"operation": operation})
        if outcome.succeeded:
            return self._succeeded(outcome, call_identity)
        if outcome.status is ToolOutcomeStatus.IN_PROGRESS:
            return self._in_progress(
                outcome, call_identity, empty={"operation": operation}
            )
        return self._degraded(
            outcome,
            call_identity,
            fallback=lambda: {"operation": operation},
            empty={"operation": operation},
        )

    async def convert_units(
        self,
        value: float,
        from_unit: str,
        to_unit: str,
        *,
        identity: ToolCallIdentity | None = None,
        input_trust: TrustClassification = DEFAULT_MCP_INPUT_TRUST,
    ) -> dict[str, Any]:
        """Convert between physical or data units through the tool boundary."""

        outcome, call_identity = await self._invoke(
            TOOL_UNIT_CONVERSION,
            {"value": value, "from_unit": from_unit, "to_unit": to_unit},
            identity=identity,
            input_trust=input_trust,
        )
        if outcome is None:
            return self._capped(call_identity, empty={})
        if outcome.succeeded:
            return self._succeeded(outcome, call_identity)
        if outcome.status is ToolOutcomeStatus.IN_PROGRESS:
            return self._in_progress(outcome, call_identity, empty={})
        return self._degraded(
            outcome,
            call_identity,
            fallback=dict,
            empty={},
        )

    async def get_tool_status(self) -> dict[str, Any]:
        """Report what the integration can currently reach."""

        try:
            connected = await self._connected_client()
            if isinstance(connected, ResearchToolSet):
                health: dict[str, Any] = {
                    "status": "healthy",
                    "tools_available": 3,
                }
                available_tools = [
                    TOOL_ACADEMIC_SEARCH,
                    TOOL_FORMAT_CITATIONS,
                    TOOL_ANALYZE_STATISTICS,
                ]
            else:
                health = await connected.health_check()
                available_tools = connected.get_available_tools()
        except Exception as error:
            logger.error("mcp_tool_status_get_failed", error=str(error))
            return {
                "initialized": False,
                "error": str(error),
                "fallback_enabled": self.enable_fallback,
                "mediated": True,
            }

        return {
            "initialized": self._initialized,
            "client_health": health,
            "available_tools": available_tools,
            "mediated": True,
            "registered_tools": [
                TOOL_ACADEMIC_SEARCH,
                TOOL_FORMAT_CITATIONS,
                TOOL_RESOLVE_DOI,
                TOOL_ANALYZE_STATISTICS,
                TOOL_SOURCE_FETCH,
                TOOL_LIBRARY_SEARCH,
                TOOL_DATETIME_INFO,
                TOOL_UNIT_CONVERSION,
            ],
        }

    # ------------------------------------------------------------------
    # mediation
    # ------------------------------------------------------------------

    def _resolve_identity(
        self,
        identity: ToolCallIdentity | None,
        *,
        tool_name: str,
    ) -> ToolCallIdentity:
        """Resolve call identity without letting a per-call override weaken a bound integration."""

        bound = self._identity
        if bound is None or not bound.bound:
            return (
                identity
                or bound
                or ToolCallIdentity.unbound(label=tool_name.replace(".", "-"))
            )
        if identity is None or not identity.bound:
            return bound
        return bound.reconcile(
            run_id=identity.run_id or None,
            task_id=identity.task_id or None,
            attempt_id=identity.attempt_id or None,
            organization_id=identity.organization_id,
            worker_scope=identity.worker_scope,
        )

    async def _invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        identity: ToolCallIdentity | None,
        input_trust: TrustClassification,
        prompt: RenderedPrompt | None = None,
    ) -> tuple[ToolOutcome | None, ToolCallIdentity]:
        """Run one mediated call and return its outcome with the identity used.

        The identity is returned rather than stashed on ``self``. An earlier
        version recorded it on the instance for the projection methods to read
        back, and that is correct only because no ``await`` separates the write
        from the read -- an invariant nothing holds up, in a class whose caller
        routinely runs several of these operations concurrently against one
        instance. Threading it through removes the invariant rather than
        relying on it.

        It was not a live race, and the test named for it does not catch one;
        see that test's docstring.
        """

        call_identity = self._resolve_identity(identity, tool_name=tool_name)
        if self._budget is not None:
            tool_class = budget_module.TOOL_BUDGET_CLASSES.get(tool_name)
            if tool_class is None:
                self._budget.charge_tool_invocation()
            elif not self._budget.try_charge_tool_class(tool_class):
                return None, call_identity
        now = datetime.now(UTC)
        spec = self._boundary.specification(tool_name)
        grants = self._grants
        if grants is None:
            if call_identity.durable:
                grants = []
            elif self._self_issue_limits is not None:
                limits = self._self_issue_limits
                if tool_name not in limits.tools or limits.not_after <= now:
                    grants = []
                else:
                    allowed_hosts = tuple(
                        host for host in spec.outbound_hosts if host in limits.hosts
                    )
                    effective_ttl = min(DEFAULT_GRANT_TTL, limits.not_after - now)
                    grants = [
                        self_issued_grant(
                            tool_name=spec.name,
                            policy=SelfIssuedPolicy(
                                sensitivity=spec.sensitivity,
                                max_input_trust=OUTBOUND_TOOL_MAX_INPUT_TRUST.get(
                                    spec.name, MCP_MAX_INPUT_TRUST
                                ),
                                tool_versions=(spec.version,),
                                allowed_hosts=allowed_hosts,
                            ),
                            identity=call_identity,
                            now=now,
                            ttl=effective_ttl,
                        )
                    ]
            else:
                grants = [
                    self_issued_grant(
                        tool_name=spec.name,
                        policy=SelfIssuedPolicy(
                            sensitivity=spec.sensitivity,
                            max_input_trust=OUTBOUND_TOOL_MAX_INPUT_TRUST.get(
                                spec.name, MCP_MAX_INPUT_TRUST
                            ),
                            tool_versions=(spec.version,),
                            allowed_hosts=spec.outbound_hosts,
                        ),
                        identity=call_identity,
                        now=now,
                    )
                ]
        matching_grant = next(
            (grant for grant in grants if grant.tool_name == tool_name), None
        )
        outcome = await self._boundary.invoke(
            tool_name=tool_name,
            run_id=call_identity.run_id,
            task_id=call_identity.task_id,
            attempt_id=call_identity.attempt_id,
            organization_id=call_identity.organization_id,
            worker_scope=call_identity.worker_scope,
            capability_scope=(
                matching_grant.capability_scope if matching_grant else tool_name
            ),
            arguments=arguments,
            input_trust=input_trust,
            output_trust=MCP_OUTPUT_TRUST,
            grants=grants,
            prompt=prompt,
            pinned_versions=self._pinned_versions,
        )
        return outcome, call_identity

    async def _record_source_evidence(
        self, invocation: ToolInvocation, identity: ToolCallIdentity
    ) -> dict[str, Any]:
        """Persist a succeeded search's sources, or say plainly that none were.

        The search itself already succeeded and is durable, so a recorder
        failure is reported in the summary rather than discarding the result.
        """

        if self._evidence_recorder is None:
            return {"enabled": False}
        try:
            return await self._evidence_recorder(invocation, identity.organization_id)
        except Exception as error:
            logger.error("source_evidence_recorder_failed", error=type(error).__name__)
            return {
                "enabled": True,
                "recorded": [],
                "failed": [{"source_uri": "", "reason": type(error).__name__}],
            }

    def _capped(
        self,
        identity: ToolCallIdentity,
        *,
        empty: dict[str, Any],
    ) -> dict[str, Any]:
        """Project a call refused by a per-class budget cap before the boundary."""
        payload = dict(empty)
        payload.update(
            {
                "success": False,
                "degraded": False,
                "fallback": False,
                "data_source": "budget_cap",
                "tool_outcome": "skipped_cap",
                "identity_bound": identity.bound,
            }
        )
        return payload

    def _succeeded(
        self, outcome: ToolOutcome, identity: ToolCallIdentity
    ) -> dict[str, Any]:
        payload: dict[str, Any] = dict(plain(outcome.unwrap()))
        payload.update(
            {
                "success": True,
                "degraded": False,
                "fallback": False,
                "data_source": "mcp_tools",
                "tool_outcome": outcome.status.value,
                "tool_invocation_id": outcome.invocation.tool_invocation_id,
                "identity_bound": identity.bound,
            }
        )
        return payload

    def _degraded(
        self,
        outcome: ToolOutcome,
        identity: ToolCallIdentity,
        *,
        fallback: Any,
        empty: dict[str, Any],
    ) -> dict[str, Any]:
        """Return the projection for a terminal non-success outcome.

        ``success`` is ``False`` on every branch. That is the whole fix for
        4-Char's CRITICAL: the flag every downstream consumer already reads now
        answers the question it was always assumed to answer.
        """

        logger.warning(
            "mcp_tool_call_degraded",
            tool=outcome.invocation.tool_name,
            outcome=outcome.status.value,
            error_code=outcome.error_code,
            fallback_used=self.enable_fallback,
        )
        payload = dict(fallback()) if self.enable_fallback else dict(empty)
        payload.update(
            {
                "success": False,
                "degraded": True,
                "fallback": self.enable_fallback,
                "data_source": "fallback",
                "tool_outcome": outcome.status.value,
                "error_code": outcome.error_code,
                "detail": outcome.detail,
                "retry": outcome.retry.value,
                "tool_invocation_id": outcome.invocation.tool_invocation_id,
                "identity_bound": identity.bound,
            }
        )
        return payload

    def _in_progress(
        self,
        outcome: ToolOutcome,
        identity: ToolCallIdentity,
        *,
        empty: dict[str, Any],
    ) -> dict[str, Any]:
        """Project pending work without inventing an operation result.

        ``IN_PROGRESS`` is a committed reservation, not a terminal outage.
        It must never enter the fallback branch: a retry that is still owned by
        another invocation has no operation payload to project yet.
        """

        logger.info(
            "mcp_tool_call_in_progress",
            tool=outcome.invocation.tool_name,
            retry=outcome.retry.value,
            tool_invocation_id=outcome.invocation.tool_invocation_id,
        )
        payload = dict(empty)
        payload.update(
            {
                "success": False,
                "degraded": True,
                "fallback": False,
                "data_source": "in_progress",
                "tool_outcome": outcome.status.value,
                "error_code": outcome.error_code,
                "detail": outcome.detail,
                "reason": outcome.detail,
                "retry": outcome.retry.value,
                "tool_invocation_id": outcome.invocation.tool_invocation_id,
                "identity_bound": identity.bound,
            }
        )
        return payload

    # ------------------------------------------------------------------
    # stand-in content for a degraded result
    # ------------------------------------------------------------------

    def _fallback_academic_search(
        self,
        query: str,
        databases: list[str],
        max_results: int,
    ) -> dict[str, Any]:
        """Stand-in sources for a degraded search.

        Every source carries ``source: "fallback"``, and the envelope this is
        wrapped in reports ``success: False``. It is not a search result and
        nothing downstream may treat it as one.
        """
        logger.info(
            "mcp_academic_search_fallback_used",
            database_count=len(databases),
            max_results=max_results,
        )

        mock_sources = []
        for i in range(min(max_results, 5)):
            mock_sources.append(
                {
                    "title": f"Research Paper {i + 1}: {query}",
                    "authors": [f"Author {i + 1}"],
                    "year": 2024 - i,
                    "journal": f"Journal of {query.split(maxsplit=1)[0] if query.split() else 'Research'}",
                    "abstract": f"This paper investigates {query} using systematic methodology...",
                    "source": "fallback",
                    "relevance_score": 0.8 - (i * 0.1),
                },
            )

        return {
            "sources": mock_sources,
            "total_found": len(mock_sources),
            "databases_searched": databases,
            "search_strategy": "Fallback search (MCP tools unavailable)",
        }

    def _fallback_citation_formatting(
        self,
        sources: list[dict[str, Any]],
        style: str,
    ) -> dict[str, Any]:
        """Stand-in citations for a degraded format call."""
        logger.info(
            "mcp_citation_formatting_fallback_used",
            source_count=len(sources),
            style=style,
        )

        formatted_citations = []
        for source in sources:
            if style.upper() == "APA":
                citation = f"{source.get('authors', ['Unknown'])[0]} ({source.get('year', 'n.d.')}). {source.get('title', 'Untitled')}."
            else:
                citation = f"{source.get('title', 'Untitled')} by {source.get('authors', ['Unknown'])[0]} ({source.get('year', 'n.d.')})"

            formatted_citations.append(
                {"citation": citation, "style": style, "source": source},
            )

        return {
            "formatted_citations": formatted_citations,
            "style": style,
            "total_sources": len(sources),
        }

    def _fallback_statistical_analysis(
        self,
        operation: str,
        data: list[Any] | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Locally computed statistics for a degraded analysis call.

        Unlike the other three, this one is genuinely computed rather than
        invented — but it is still not what the caller asked for, and the
        envelope still reports ``success: False``.
        """
        logger.info(
            "mcp_statistical_analysis_fallback_used",
            operation=operation,
            data_points=len(data) if data else 0,
        )

        result: dict[str, Any] = {"operation": operation, "fallback": True}

        if operation == "descriptive" and data:
            import statistics

            result.update(
                {
                    "mean": statistics.mean(data),
                    "median": statistics.median(data),
                    "std_dev": statistics.stdev(data) if len(data) > 1 else 0,
                    "count": len(data),
                },
            )
        else:
            result["message"] = f"Basic {operation} analysis completed (fallback mode)"

        return {
            "analysis": result,
            "operation": operation,
            "data_points": len(data) if data else 0,
        }


def create_mcp_integrated_agent(
    agent_class: type,
    config: dict[str, Any] | None = None,
) -> Any:
    """Factory function to create an agent with MCP integration.

    Args:
        agent_class: Agent class to instantiate
        config: Configuration including MCP settings

    Returns:
        Agent instance with MCP integration

    """
    config = config or {}

    mcp_config = config.get("mcp", {})
    mcp_integration = MCPIntegration(
        config=mcp_config,
        enable_fallback=mcp_config.get("enable_fallback", True),
    )

    agent_config = config.copy()
    agent_config["mcp_integration"] = mcp_integration

    return agent_class(config=agent_config)


__all__ = [
    "DEFAULT_MCP_INPUT_TRUST",
    "MCP_MAX_INPUT_TRUST",
    "MCP_OUTPUT_TRUST",
    "MCPIntegration",
    "create_mcp_integrated_agent",
]
