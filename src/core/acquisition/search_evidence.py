"""Recording what an academic search returned as run-owned evidence.

``mcp.academic_search`` returns bibliographic records whose abstracts are the
source text a literature review reasons over. When that call ran through the
tool boundary and its durable invocation exists, each record with text is
snapshotted and recorded as evidence of that invocation. The recorder is only
ever called for a *succeeded* outcome, so degraded or fallback output never
reaches it.

**Nothing is synthesized.** A record with no abstract, or no valid way to name
its source, is skipped and counted. A write that fails is reported against its
source URI and writes no row. The caller gets the summary either way, so a
result is never read as better evidenced than it is.

Each source commits in its own session: one failed write cannot discard the
evidence of its siblings, and nothing here is published before it is durable.
Cancelling mid-loop leaves the sources already committed and no summary;
replaying the invocation records the rest (ids are deterministic).
ponytail: one commit per source; batch per invocation if search volume grows.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from typing import Any

from pydantic import JsonValue, ValidationError
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from structlog import get_logger

from src.core.claims.run_citations import evidence_from_row
from src.core.contracts.base import _thaw_json_value
from src.core.contracts.provenance import Evidence, ToolInvocation
from src.core.contracts.redaction import redact
from src.core.observability import (
    citation_edge_ingestion_failures_total,
    work_identity_resolution_failures_total,
)
from src.core.secret_settings import configured_secret_map
from src.core.tools.secrets import (
    MappingSecretProvider,
    NullSecretProvider,
    SecretProvider,
)
from src.models.db.session import tenant_session
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.work_repository import WorkRepository

from .citation_edges import (
    CROSSREF_RESOLVE_DOI_TOOL,
    CitationIngestionOptions,
    ingest_crossref_evidence_citations,
)
from .fetch_tool import SourceFetchOutput
from .passages import DEFAULT_WINDOW_CHARS, ReadPassage
from .search_result import (
    MAX_SOURCE_URI_LENGTH,
    RetrievedSource,
    SourceDisposition,
    SourceRecordingOutcome,
    source_text,
    source_uri,
)
from .service import (
    SourceAcquisitionService,
    fetched_source_evidence_id,
    retrieved_source_evidence_id,
)
from .snapshots import SnapshotStore
from .sources import SourceType

__all__ = [
    "MAX_SOURCE_URI_LENGTH",
    "SearchEvidenceRecorder",
    "source_text",
    "source_uri",
]

logger = get_logger()


def _outcome(
    index: int,
    source: RetrievedSource,
    uri: str | None,
    disposition: SourceDisposition,
    *,
    evidence_id: str | None = None,
    reason: str | None = None,
) -> SourceRecordingOutcome:
    return SourceRecordingOutcome(
        index=index,
        disposition=disposition,
        source_uri=uri,
        provider=source.provider,
        provider_id=source.provider_id,
        doi=source.doi,
        year=source.year,
        evidence_id=evidence_id,
        reason=reason,
    )


class SearchEvidenceRecorder:
    """Persists the sources of a durable search invocation as evidence."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        store: SnapshotStore,
        secret_provider: SecretProvider | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._store = store
        self._secret_provider = secret_provider or NullSecretProvider()
        self._clock = clock or (lambda: datetime.now(UTC))

    def _service(
        self,
        session: AsyncSession,
        *,
        secret_provider: SecretProvider | None = None,
    ) -> SourceAcquisitionService:
        return SourceAcquisitionService(
            boundary=None,
            store=self._store,
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=secret_provider or self._secret_provider,
            clock=self._clock,
        )

    def _reading_secret_provider(self) -> SecretProvider:
        # Reading text for prompts must redact configured secrets even when the
        # recorder itself was constructed with NullSecretProvider.
        merged = configured_secret_map()
        for idx, value in enumerate(sorted(self._secret_provider.secret_values())):
            merged[f"configured_provider:{idx}"] = value
        return MappingSecretProvider(merged)

    async def read_evidence_passages(
        self,
        evidence_id: str,
        organization_id: str | None,
        *,
        max_chars: int = DEFAULT_WINDOW_CHARS,
        overlap_chars: int = 0,
    ) -> list[ReadPassage]:
        """Read digest-checked, redacted passage windows for one evidence row."""
        async with tenant_session(self._session_factory, organization_id) as session:
            row = await EvidenceRepository(session).get_evidence(
                evidence_id, organization_id=organization_id
            )
            if row is None:
                return []
            service = self._service(
                session, secret_provider=self._reading_secret_provider()
            )
            return await service.read_passages(
                evidence_from_row(row),
                organization_id=organization_id,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )

    async def __call__(
        self, invocation: ToolInvocation, organization_id: str | None
    ) -> dict[str, Any]:
        """Record every source ``invocation`` returned; never raises on a write."""

        output = invocation.output or {}
        raw_sources = output.get("sources") or ()
        sources = [
            item
            for item in (raw_sources if isinstance(raw_sources, Sequence) else ())
            if isinstance(item, Mapping)
        ]
        recorded: list[str] = []
        failed: list[dict[str, str]] = []
        outcomes: list[SourceRecordingOutcome] = []
        already_recorded = skipped = 0
        for index, raw in enumerate(sources):
            source = RetrievedSource.from_record(raw)
            text, uri = source.text(), source.uri()

            record_outcome = partial(_outcome, index, source, uri)

            if not text or not uri:
                skipped += 1
                outcomes.append(
                    record_outcome(
                        SourceDisposition.SKIPPED,
                        reason="no_text" if not text else "no_source_uri",
                    )
                )
                continue
            content = text.encode("utf-8")
            replay_id = retrieved_source_evidence_id(invocation, uri, content)
            try:
                evidence = await self._record(
                    invocation, organization_id, uri, content, source.bibliography()
                )
            except IntegrityError:
                # A concurrent writer committed the same source first.
                if await self._exists(invocation, organization_id, uri, content):
                    already_recorded += 1
                    outcomes.append(
                        record_outcome(
                            SourceDisposition.ALREADY_RECORDED, evidence_id=replay_id
                        )
                    )
                    continue
                failed.append({"source_uri": uri, "reason": "IntegrityError"})
                outcomes.append(
                    record_outcome(SourceDisposition.FAILED, reason="IntegrityError")
                )
                continue
            except Exception as error:
                logger.warning(
                    "search_evidence_not_recorded",
                    source_uri=uri,
                    error=type(error).__name__,
                    exc_info=True,
                )
                failed.append({"source_uri": uri, "reason": type(error).__name__})
                outcomes.append(
                    record_outcome(
                        SourceDisposition.FAILED, reason=type(error).__name__
                    )
                )
                continue
            if evidence is None:
                already_recorded += 1
                outcomes.append(
                    record_outcome(
                        SourceDisposition.ALREADY_RECORDED, evidence_id=replay_id
                    )
                )
            else:
                recorded.append(evidence)
                outcomes.append(
                    record_outcome(SourceDisposition.RECORDED, evidence_id=evidence)
                )
        return {
            "recorded": recorded,
            "already_recorded": already_recorded,
            "skipped": skipped,
            "failed": failed,
            "sources": [o.model_dump(mode="json") for o in outcomes],
        }

    async def _record(
        self,
        invocation: ToolInvocation,
        organization_id: str | None,
        uri: str,
        content: bytes,
        metadata: Mapping[str, Any],
    ) -> str | None:
        known_secrets = self._secret_provider.secret_values()
        redacted_raw = (
            redact(dict(metadata), known_secret_values=known_secrets)
            if metadata
            else {}
        )
        redacted_metadata: Mapping[str, Any] = (
            dict(redacted_raw) if isinstance(redacted_raw, Mapping) else {}
        )
        async with tenant_session(self._session_factory, organization_id) as session:
            evidence = await self._service(session).record_retrieved_source(
                invocation=invocation,
                organization_id=organization_id,
                source_uri=uri,
                source_type=SourceType.SEARCH_RESULT,
                content=content,
                metadata=redacted_metadata,
            )
            if evidence is not None:
                raw_uri = redact(evidence.source_uri, known_secret_values=known_secrets)
                redacted_uri = (
                    raw_uri if isinstance(raw_uri, str) else evidence.source_uri
                )
                await self._resolve_work_isolated(
                    session=session,
                    evidence=evidence,
                    organization_id=organization_id,
                    metadata=redacted_metadata,
                    source_uri=redacted_uri,
                )
            await session.commit()
        return None if evidence is None else evidence.evidence_id

    async def _resolve_work_isolated(
        self,
        *,
        session: AsyncSession,
        evidence: Evidence,
        organization_id: str | None,
        metadata: Mapping[str, Any],
        source_uri: str | None = None,
    ) -> None:
        try:
            async with session.begin_nested():
                await WorkRepository(session, clock=self._clock).resolve_work(
                    record=metadata,
                    organization_id=organization_id,
                    content_sha256=evidence.content_sha256,
                    source_uri=(
                        evidence.source_uri if source_uri is None else source_uri
                    ),
                    run_id=evidence.run_id,
                )
        except Exception as error:  # slop-ok: swallowed-exception identity resolution must never lose the evidence row; counted in a metric and logged
            work_identity_resolution_failures_total.inc()
            logger.warning(
                "work_identity_resolution_failed",
                run_id=evidence.run_id,
                content_sha256=evidence.content_sha256,
                error=type(error).__name__,
                exc_info=True,
            )

    async def _exists(
        self,
        invocation: ToolInvocation,
        organization_id: str | None,
        uri: str,
        content: bytes,
    ) -> bool:
        async with tenant_session(self._session_factory, organization_id) as session:
            row = await EvidenceRepository(session).get_evidence(
                retrieved_source_evidence_id(invocation, uri, content),
                organization_id=organization_id,
            )
        return row is not None

    async def record_api_response(
        self,
        invocation: ToolInvocation,
        organization_id: str | None,
        *,
        source_uri: str,
    ) -> str:
        """Persist a durable tool invocation's API ``record`` as canonical JSON evidence."""
        output = invocation.output or {}
        raw_record = output.get("record")
        if not isinstance(raw_record, Mapping):
            raise TypeError("invocation output contains no record mapping")
        plain_record = _thaw_json_value(raw_record)
        content = json.dumps(
            plain_record,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        replay_id = retrieved_source_evidence_id(invocation, source_uri, content)
        resolved_evidence_id = replay_id
        try:
            async with tenant_session(
                self._session_factory, organization_id
            ) as session:
                evidence = await self._service(session).record_retrieved_source(
                    invocation=invocation,
                    organization_id=organization_id,
                    source_uri=source_uri,
                    source_type=SourceType.API_RESPONSE,
                    content=content,
                    media_type="application/json",
                )
                await session.commit()
                if evidence is not None:
                    resolved_evidence_id = evidence.evidence_id
        except IntegrityError:
            if not await self._exists(invocation, organization_id, source_uri, content):
                raise
        if (
            invocation.tool_name == CROSSREF_RESOLVE_DOI_TOOL
            and organization_id is not None
        ):
            await self._ingest_citation_edges_isolated(
                evidence_id=resolved_evidence_id,
                organization_id=organization_id,
            )
        return resolved_evidence_id

    async def _ingest_citation_edges_isolated(
        self,
        *,
        evidence_id: str,
        organization_id: str,
    ) -> None:
        try:
            async with tenant_session(
                self._session_factory, organization_id
            ) as session:
                await ingest_crossref_evidence_citations(
                    session,
                    store=self._store,
                    evidence_id=evidence_id,
                    organization_id=organization_id,
                    options=CitationIngestionOptions(
                        secret_provider=self._secret_provider,
                        clock=self._clock,
                    ),
                )
                await session.commit()
        except Exception as error:  # slop-ok: swallowed-exception citation graph ingestion must never lose the recorded Crossref evidence row; counted and logged
            citation_edge_ingestion_failures_total.inc()
            logger.warning(
                "citation_edge_ingestion_failed",
                evidence_id=evidence_id,
                error=type(error).__name__,
                exc_info=True,
            )

    async def record_fetched(
        self,
        invocation: ToolInvocation,
        organization_id: str | None,
        *,
        bibliography: Mapping[str, JsonValue] | None = None,
        search_evidence_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist raw snapshot, extracted text, and evidence for a fetched source.

        All three rows commit in one tenant-scoped transaction. On a concurrent
        ``IntegrityError``, reads back the winning evidence row by its derived id
        in a fresh session and returns it.
        """
        raw_output = _thaw_json_value(invocation.output or {})
        try:
            handle = SourceFetchOutput.model_validate(raw_output)
        except (ValidationError, TypeError, ValueError) as error:
            logger.warning(
                "fetched_evidence_invalid_handle",
                error=type(error).__name__,
            )
            return {
                "status": "failed",
                "evidence_id": None,
                "reason": type(error).__name__,
            }
        raw_input = invocation.input or {}
        derived_uri = str(raw_input.get("source_uri") or handle.final_uri)
        replay_id = fetched_source_evidence_id(
            invocation, derived_uri, handle.content_sha256
        )

        try:
            async with tenant_session(
                self._session_factory, organization_id
            ) as session:
                evidence = await self._service(session).record_fetched_source(
                    invocation=invocation,
                    organization_id=organization_id,
                    bibliography=bibliography,
                    search_evidence_id=search_evidence_id,
                )
                if evidence is None:
                    return {"status": "no_text", "evidence_id": None}
                await session.commit()
                return {"status": "recorded", "evidence_id": evidence.evidence_id}
        except IntegrityError:
            async with tenant_session(
                self._session_factory, organization_id
            ) as session:
                row = await EvidenceRepository(session).get_evidence(
                    replay_id, organization_id=organization_id
                )
            if row is not None:
                return {"status": "recorded", "evidence_id": row.evidence_id}
            return {
                "status": "failed",
                "evidence_id": None,
                "reason": "IntegrityError",
            }
        except (
            SQLAlchemyError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            LookupError,
        ) as error:
            logger.warning(
                "fetched_evidence_not_recorded",
                tool_invocation_id=invocation.tool_invocation_id,
                error=type(error).__name__,
                exc_info=True,
            )
            return {
                "status": "failed",
                "evidence_id": None,
                "reason": type(error).__name__,
            }
