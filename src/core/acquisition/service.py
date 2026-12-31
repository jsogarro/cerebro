"""Acquiring a source and attaching it to a durable run as evidence.

This is the seam packet 4A's non-guarantee 3 names. Two properties are worth
reading the code for, because they are the ones a reviewer should attack.

**A caller cannot declare its own content trusted.** ``acquire`` has no
parameter that sets the acquired content's trust label — not an optional one,
not one with a default. The label comes from
:func:`~src.core.acquisition.sources.trust_for_source` over a closed enum whose
mapping is total and whose codomain excludes the trusted tier. The caller does
supply ``input_trust``, but that describes the *request* it is making, not the
content that comes back, and the boundary's own one-sided rule already forbids
untrusted input producing trusted-tier output. A caller declaring
``trusted_control`` on everything it controls still receives an artifact
labelled ``external_untrusted``.

**Every persisted evidence row has been resolved before it is written.** Spans
are resolved against the verbatim snapshot bytes *first*, for all of them, and
only then is anything persisted. A locator that cannot resolve therefore never
reaches a row, so "this citation does not resolve" is not a state the database
can hold.

**Failure is typed, never silent.** A denial, a timeout, an open breaker, a
tool that raised, and a snapshot the store cannot produce each map to a
specific :class:`~src.core.contracts.provenance.AbsentEvidenceReason`. Packet
4F reads that directly: a claim whose acquisition failed has a reason to cite
rather than an absence to interpret.

**Redaction happens after location, never before.** Snapshot bytes are held
verbatim and located verbatim. Everything this module composes for persistence
— artifact metadata, and any excerpt read back out through
:meth:`SourceAcquisitionService.read_excerpt` — is redacted on the way out of
the quarantine.
"""

import asyncio
import hashlib
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from typing import Final, final

from pydantic import JsonValue, ValidationError

from src.core.contracts.base import _thaw_json_value
from src.core.contracts.capabilities import ApprovalRef, CapabilityGrant
from src.core.contracts.locators import InvalidLocatorError
from src.core.contracts.pinning import PinnedVersions
from src.core.contracts.provenance import (
    AbsentEvidenceReason,
    Artifact,
    ArtifactStatus,
    Evidence,
    ProducerKind,
    PromptBinding,
    ToolInvocation,
)
from src.core.contracts.redaction import redact, snapshot_digest
from src.core.contracts.trust import TrustClassification
from src.core.memory_encryption import (
    DocumentEncryptionUnavailable,
    MemoryEncryption,
    document_cipher,
)
from src.core.tools.boundary import CancellationToken, ToolBoundary
from src.core.tools.outcome import ToolOutcome, ToolOutcomeStatus
from src.core.tools.prompts import RenderedPrompt
from src.core.tools.secrets import SecretProvider
from src.models.db.artifact import AgentArtifact
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.tenant_scope import normalize_organization_id
from src.repositories.uploaded_document_repository import UploadedDocumentRepository

from .fetch_tool import SOURCE_FETCH_TOOL, SourceFetchOutput
from .passages import (
    DEFAULT_OVERLAP_CHARS,
    DEFAULT_WINDOW_CHARS,
    ReadPassage,
    passage_windows,
)
from .pdf_text import (
    EXTRACTOR_ID,
    ExtractedText,
    PageSpan,
    build_extracted_text_artifact,
)
from .resolution import (
    UnresolvableLocatorError,
    locate,
    redact_byte_ranges,
    resolve,
    resolve_byte_bounds,
    resolve_redacted_excerpt,
)
from .snapshots import (
    UPLOADED_DOCUMENT_URI_PREFIX,
    FilesystemSnapshotStore,
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SnapshotStore,
    SourcePurgedError,
)
from .sources import SourceType, trust_for_source

__all__ = [
    "SNAPSHOT_ARTIFACT_KIND",
    "AcquisitionOutcome",
    "AcquisitionStatus",
    "ExcerptRequest",
    "PassageReadRequest",
    "PromptlessAcquisitionError",
    "ReadPassage",
    "SourceAcquisitionService",
    "UndeclaredSourceTypeError",
    "fetched_source_evidence_id",
    "retrieved_source_evidence_id",
]

SNAPSHOT_ARTIFACT_KIND: Final[str] = "source_snapshot"

_FAILURE_REASONS: Final[dict[ToolOutcomeStatus, AbsentEvidenceReason]] = {
    ToolOutcomeStatus.IN_PROGRESS: AbsentEvidenceReason.RETRIEVAL_FAILED,
    ToolOutcomeStatus.DENIED: AbsentEvidenceReason.CAPABILITY_DENIED,
    ToolOutcomeStatus.TIMED_OUT: AbsentEvidenceReason.RETRIEVAL_FAILED,
    ToolOutcomeStatus.CIRCUIT_OPEN: AbsentEvidenceReason.RETRIEVAL_FAILED,
    ToolOutcomeStatus.FAILED: AbsentEvidenceReason.RETRIEVAL_FAILED,
    ToolOutcomeStatus.CANCELLED: AbsentEvidenceReason.RETRIEVAL_FAILED,
    ToolOutcomeStatus.INVALID_INPUT: AbsentEvidenceReason.RETRIEVAL_FAILED,
    # The tool answered, but with something its own schema rejects. The source
    # was identified and could not be snapshotted, which is what this reason
    # says — distinct from "retrieval failed", where nothing came back at all.
    ToolOutcomeStatus.INVALID_OUTPUT: AbsentEvidenceReason.SOURCE_INACCESSIBLE,
}


class PromptlessAcquisitionError(RuntimeError):
    """Raised when an acquisition produced no verified prompt binding.

    ``Evidence.prompt_binding`` is required by the frozen contract, and the
    only honest source for it is the binding the boundary verified and wrote to
    the durable invocation record. If that is absent, the alternative would be
    to mint one here from the caller's own object — which is precisely the
    unverifiable, caller-supplied binding the renderer seam was built to
    eliminate. Failing is the only answer that does not reintroduce it.
    """


class UndeclaredSourceTypeError(ValueError):
    """Raised when no source type can be established without guessing one.

    Both cases it covers are refusals rather than defaults: a caller trying to
    relabel a tool whose source type is registered, and a tool nobody has
    registered invoked without a declaration. Defaulting either would mint a
    trust label that no one chose, which is the failure the whole seam exists
    to prevent.
    """


class AcquisitionStatus(StrEnum):
    """Whether a source was acquired, or why it was not."""

    ACQUIRED = "acquired"
    UNAVAILABLE = "unavailable"


@final
@dataclass(frozen=True, slots=True)
class ExcerptRequest:
    """One span of a snapshot to record as evidence.

    A span rather than a locator string, so the locator is always built by
    :func:`~src.core.acquisition.resolution.locate` and is always in the one
    canonical spelling the grammar allows. A hand-written locator is how an
    off-by-one or a padded offset reaches a row that then cannot be
    re-resolved, and the uniqueness constraint on ``(run_id,
    snapshot_artifact_id, locator)`` is only sound while one span has one
    spelling.
    """

    scheme: str
    start: int
    end: int
    annotations: tuple[str, ...] = ()

    def locator(self) -> str:
        """Return the canonical locator for this span."""

        return locate(self.scheme, self.start, self.end, annotations=self.annotations)


@final
@dataclass(frozen=True, slots=True)
class PassageReadRequest:
    """Typed parameters for reading and verifying one canonical passage."""

    locator: str
    expected_passage_sha256: str
    max_snapshot_bytes: int | None = None
    require_within_evidence_locator: bool = False


@final
@dataclass(frozen=True, slots=True)
class AcquisitionOutcome:
    """What one acquisition produced, or the typed reason it produced nothing.

    Modelled on the boundary's own rule that no failure carries a body: an
    unavailable outcome has no artifact and no evidence, so a caller cannot
    read a partial result as a successful acquisition.
    """

    status: AcquisitionStatus
    invocation: ToolInvocation
    artifact: Artifact | None = None
    extracted_text_artifact: Artifact | None = None
    evidence: tuple[Evidence, ...] = ()
    absent_evidence_reason: AbsentEvidenceReason | None = None
    detail: str | None = None
    excerpts: tuple[bytes, ...] = field(default=())
    """The verbatim located bytes, in request order. Unredacted, and therefore
    for immediate in-process use only — anything published or persisted goes
    through :meth:`SourceAcquisitionService.read_excerpt`."""

    def __post_init__(self) -> None:
        if self.status is AcquisitionStatus.ACQUIRED:
            if self.artifact is None:
                raise ValueError("an acquired outcome carries its snapshot artifact")
            if self.absent_evidence_reason is not None:
                raise ValueError("an acquired outcome cites no absent-evidence reason")
            return
        if self.absent_evidence_reason is None:
            raise ValueError(
                "an unavailable outcome names why, so a claim resting on it can "
                "cite a typed reason rather than an absence"
            )
        if (
            self.artifact is not None
            or self.extracted_text_artifact is not None
            or self.evidence
            or self.excerpts
        ):
            raise ValueError(
                "an unavailable outcome carries no artifact, evidence, or "
                "excerpt; a failure with a body is how a fabricated source "
                "reaches a caller"
            )


def _verify_snapshot_digest(data: bytes, evidence: Evidence) -> None:
    if snapshot_digest(data) != evidence.content_sha256:
        raise SnapshotIntegrityError(
            f"evidence {evidence.evidence_id!r} cites digest "
            f"{evidence.content_sha256} but its snapshot holds "
            f"{snapshot_digest(data)}"
        )


def _finalize_excerpt(
    data: bytes, evidence: Evidence, known_secret_values: frozenset[str]
) -> str:
    _verify_snapshot_digest(data, evidence)
    return resolve_redacted_excerpt(
        evidence.locator, data, known_secret_values=known_secret_values
    )


def _finalize_excerpt_with_digest(
    data: bytes, evidence: Evidence, known_secret_values: frozenset[str]
) -> tuple[str, str]:
    _verify_snapshot_digest(data, evidence)
    raw_slice = resolve(evidence.locator, data)
    passage_sha256 = snapshot_digest(raw_slice)
    redacted = resolve_redacted_excerpt(
        evidence.locator, data, known_secret_values=known_secret_values
    )
    return redacted, passage_sha256


def _finalize_canonical_passage(
    data: bytes,
    evidence: Evidence,
    request: PassageReadRequest,
    known_secret_values: frozenset[str],
) -> tuple[str, str]:
    _verify_snapshot_digest(data, evidence)
    p_start, p_end = resolve_byte_bounds(request.locator, data)
    if request.require_within_evidence_locator:
        ev_start, ev_end = resolve_byte_bounds(evidence.locator, data)
        if p_start < ev_start or p_end > ev_end:
            raise UnresolvableLocatorError(
                f"passage locator {request.locator!r} lies outside owned evidence "
                f"locator {evidence.locator!r}"
            )
    raw_passage = data[p_start:p_end]
    actual_passage_sha256 = snapshot_digest(raw_passage)
    if actual_passage_sha256 != request.expected_passage_sha256:
        raise SnapshotIntegrityError(
            "resolved passage bytes do not match expected passage digest"
        )
    redacted = resolve_redacted_excerpt(
        request.locator, data, known_secret_values=known_secret_values
    )
    return redacted, actual_passage_sha256


def _pages_from_artifact_metadata(
    metadata: object,
) -> tuple[PageSpan, ...]:
    if not isinstance(metadata, Mapping):
        return ()
    raw_pages = metadata.get("pages")
    if not isinstance(raw_pages, Sequence) or isinstance(raw_pages, (str, bytes)):
        return ()
    parsed: list[PageSpan] = []
    for entry in raw_pages:
        if not isinstance(entry, Mapping):
            return ()
        try:
            page = int(entry["page"])
            start = int(entry["start"])
            end = int(entry["end"])
        except (KeyError, TypeError, ValueError):
            return ()
        if page < 1 or start < 0 or end < start:
            return ()
        parsed.append(PageSpan(page=page, start=start, end=end))
    return tuple(parsed)


def _slice_pages_for_span(
    pages: Sequence[PageSpan],
    base_char_offset: int,
    slice_char_len: int,
) -> tuple[PageSpan, ...]:
    if not pages:
        return ()
    slice_end = base_char_offset + slice_char_len
    clipped: list[PageSpan] = []
    for span in pages:
        start = max(span.start, base_char_offset)
        end = min(span.end, slice_end)
        if end > start:
            clipped.append(
                PageSpan(
                    page=span.page,
                    start=start - base_char_offset,
                    end=end - base_char_offset,
                )
            )
    return tuple(clipped)


@dataclass(frozen=True, slots=True)
class _PassageWindowOptions:
    pages: Sequence[PageSpan]
    max_chars: int
    overlap_chars: int


def _finalize_passages(
    data: bytes,
    evidence: Evidence,
    known_secret_values: frozenset[str],
    options: _PassageWindowOptions,
) -> list[ReadPassage]:
    _verify_snapshot_digest(data, evidence)
    b_start, b_end = resolve_byte_bounds(evidence.locator, data)
    located_bytes = data[b_start:b_end]
    located_text = located_bytes.decode("utf-8", errors="surrogateescape")
    if not located_text:
        return []

    effective_pages: Sequence[PageSpan] = ()
    if options.pages:
        base_char = (
            len(data[:b_start].decode("utf-8", errors="surrogateescape"))
            if b_start > 0
            else 0
        )
        effective_pages = _slice_pages_for_span(
            options.pages, base_char, len(located_text)
        )

    windows = passage_windows(
        located_text,
        pages=effective_pages,
        max_chars=options.max_chars,
        overlap_chars=options.overlap_chars,
    )
    if not windows:
        return []

    char_to_byte = [0] * (len(located_text) + 1)
    byte_cursor = 0
    for idx, ch in enumerate(located_text):
        byte_cursor += len(ch.encode("utf-8", errors="surrogateescape"))
        char_to_byte[idx + 1] = byte_cursor

    byte_ranges: list[tuple[int, int]] = []
    locators: list[str] = []
    digests: list[str] = []
    for window in windows:
        abs_start = b_start + char_to_byte[window.start]
        abs_end = b_start + char_to_byte[window.end]
        byte_ranges.append((abs_start, abs_end))
        locators.append(locate("bytes", abs_start, abs_end))
        digests.append(snapshot_digest(data[abs_start:abs_end]))

    redacted_texts = redact_byte_ranges(
        data, byte_ranges, known_secret_values=known_secret_values
    )
    return [
        ReadPassage(
            locator=loc,
            passage_sha256=digest,
            text=redacted_text,
            page=window.page,
        )
        for loc, digest, redacted_text, window in zip(
            locators, digests, redacted_texts, windows, strict=True
        )
    ]


@final
class SourceAcquisitionService:
    """Acquires sources through the tool boundary and records them durably."""

    def __init__(
        self,
        *,
        boundary: ToolBoundary | None,
        store: SnapshotStore,
        artifacts: ArtifactRepository,
        evidence: EvidenceRepository,
        secret_provider: SecretProvider,
        clock: Callable[[], datetime],
        source_types: Mapping[str, SourceType] | None = None,
        id_factory: Callable[[], str] | None = None,
        uploaded_documents: UploadedDocumentRepository | None = None,
        document_loader: Callable[
            [uuid.UUID, uuid.UUID], Awaitable[ExtractedText | None]
        ]
        | None = None,
    ) -> None:
        """Wire the seam.

        ``source_types`` maps a registered tool name to the kind of source that
        tool acquires. It is what turns "a caller can lie about the source
        type" into "a caller must invoke a different tool", which the
        capability system already gates per task. Registering ``web_fetch`` as
        ``web_page`` and the upload handler as ``uploaded_document`` means a
        caller wanting the more trusted label has to hold a grant for the tool
        that carries it.

        ``secret_provider`` is required rather than defaulted, for the reason
        packet 4A gave about ``redact``: an omitted set of held secrets
        silently disables the exact-value layer, and a security guarantee lost
        by omission is invisible at the call site. A deployment holding no
        credentials passes ``NullSecretProvider`` and says so.

        The repositories are the Wave 3 pattern: they ``flush()``, and the
        caller owns the transaction. Nothing here commits, so an acquisition
        that fails part-way leaves the caller free to roll the whole thing
        back rather than inheriting a half-written snapshot record.

        ``boundary`` is required by :meth:`acquire` only. A service that solely
        records sources a mediated tool already retrieved
        (:meth:`record_retrieved_source`) passes ``None`` and cannot fetch.
        """

        self._boundary = boundary
        self._store = store
        self._artifacts = artifacts
        self._evidence = evidence
        self._secret_provider = secret_provider
        self._clock = clock
        self._source_types = dict(source_types or {})
        self._id_factory = id_factory if id_factory is not None else _uuid4_hex
        self._uploaded_documents = uploaded_documents
        self._document_loader = document_loader

    async def acquire(
        self,
        *,
        run_id: str,
        task_id: str,
        attempt_id: str,
        organization_id: str | None,
        source_uri: str,
        capability_scope: str,
        grants: Sequence[CapabilityGrant],
        prompt: RenderedPrompt,
        excerpts: Sequence[ExcerptRequest] = (),
        input_trust: TrustClassification = TrustClassification.DERIVED_UNTRUSTED,
        approvals: Sequence[ApprovalRef] = (),
        pinned_versions: PinnedVersions | None = None,
        tool_name: str = SOURCE_FETCH_TOOL,
        source_type: SourceType | None = None,
        cancellation: CancellationToken | None = None,
    ) -> AcquisitionOutcome:
        """Acquire one source, snapshot it, and record the spans cited from it.

        There is deliberately **no** trust parameter for the acquired content.
        ``input_trust`` describes the request being made — the label on the URI
        and any query that produced it — and is what a capability grant's
        ``max_input_trust`` is compared against.

        The label written onto the artifact and its evidence comes from the
        **tool's identity** wherever the tool is registered in ``source_types``,
        read off the boundary-verified invocation record rather than off this
        call's arguments. A caller cannot override a registered tool's source
        type; passing one that disagrees is refused rather than preferred. So
        the remaining way to obtain a different label is to invoke a different
        tool, which requires a capability grant scoped to this task.

        ``source_type`` is accepted only for tools ``source_types`` does not
        cover — a generic fetcher serving several kinds of source. For those,
        and only those, the declared type is trusted, and that is the honest
        residual: the tier is still bounded, because no source type maps into
        the trusted tier, but the rank rests on a declaration.

        Args:
            run_id: The durable run this evidence belongs to.
            task_id: The task within it.
            attempt_id: The attempt making the call.
            organization_id: The authenticated tenant boundary.
            source_uri: What to acquire.
            capability_scope: The scope whose grant must authorize the call.
            grants: The capability grants in force for this task.
            prompt: The verified prompt of the turn that decided to acquire
                this source. Required: ``Evidence.prompt_binding`` is
                non-optional in the frozen contract, and the only honest source
                for it is the binding the boundary verifies and records.
            excerpts: The spans to record as evidence. Every one is resolved
                against the snapshot before anything is persisted.
            input_trust: The label on the request. Defaults to the least
                trusted, so an unconsidered call is the most constrained one.
            approvals: Approvals available to the capability decision.
            pinned_versions: The run's pinned component versions, against which
                the prompt's identity is checked.
            tool_name: The registered acquisition tool to invoke. Its identity
                is what decides the trust label whenever it is registered in
                ``source_types``.
            source_type: Declared kind of source. Permitted only for a tool
                ``source_types`` does not cover; refused when it disagrees with
                a registered tool's own type.
            cancellation: Cooperative cancellation for the call.

        Returns:
            The outcome: either the persisted artifact and evidence, or a typed
            reason no evidence exists.

        Raises:
            TypeError: ``source_type`` is not a
                :class:`~src.core.acquisition.sources.SourceType`.
            UndeclaredSourceTypeError: The tool is not registered in
                ``source_types`` and no ``source_type`` was declared, or a
                declared one contradicts the tool's registered type.
            PromptlessAcquisitionError: The boundary recorded no prompt binding
                for a call that supplied one.
            UnresolvableLocatorError: A requested span does not resolve against
                the acquired snapshot. Raised before anything is persisted.
        """

        if self._boundary is None:
            raise RuntimeError(
                "this service was built without a tool boundary and cannot acquire"
            )
        requested_source_type = self._source_type_for(tool_name, source_type)
        trust = trust_for_source(requested_source_type)

        outcome = await self._boundary.invoke(
            tool_name=tool_name,
            run_id=run_id,
            task_id=task_id,
            attempt_id=attempt_id,
            organization_id=organization_id,
            capability_scope=capability_scope,
            arguments={
                "source_uri": source_uri,
                "source_type": requested_source_type.value,
            },
            input_trust=input_trust,
            output_trust=trust,
            grants=grants,
            approvals=approvals,
            prompt=prompt,
            pinned_versions=pinned_versions,
            cancellation=cancellation,
        )

        if not outcome.succeeded:
            return _unavailable(
                outcome,
                reason=_FAILURE_REASONS[outcome.status],
                detail=outcome.detail,
            )

        # Re-derived from the durable record rather than reused from above, so
        # the label the artifact carries is sourced from the tool the boundary
        # actually ran. They agree on every reachable path — the boundary looks
        # the spec up by the name it was given — so this is a provenance
        # choice, not a behavioral one.
        acquired_source_type = self._source_type_for(
            outcome.invocation.tool_name, source_type
        )
        trust = trust_for_source(acquired_source_type)

        try:
            handle = SourceFetchOutput.model_validate(
                dict(outcome.invocation.output or {})
            )
        except ValidationError as error:
            return _unavailable(
                outcome,
                reason=AbsentEvidenceReason.SOURCE_INACCESSIBLE,
                detail=f"acquisition handle is unreadable: {error}",
            )

        try:
            data = await self._read_verified_snapshot(
                handle.storage_uri,
                handle.content_sha256,
                description="a digest",
            )
        except (SnapshotNotFoundError, SnapshotIntegrityError) as error:
            return _unavailable(
                outcome,
                reason=AbsentEvidenceReason.SOURCE_INACCESSIBLE,
                detail=str(error),
            )

        # Resolved for every span before anything is written, so an
        # unresolvable locator cannot reach a row and leave the database
        # holding a citation that does not resolve.
        locators = tuple(request.locator() for request in excerpts)
        located = tuple((locator, resolve(locator, data)) for locator in locators)

        binding = outcome.invocation.prompt_binding
        if binding is None:
            raise PromptlessAcquisitionError(
                "the boundary recorded no prompt binding for this acquisition, "
                "so there is no verified identity to attach to its evidence"
            )

        now = self._clock()
        extracted_text_artifact: Artifact | None = None
        if (
            handle.extracted_text_storage_uri is not None
            and handle.extracted_text_sha256 is not None
        ):
            try:
                extracted_bytes = await self._read_verified_snapshot(
                    handle.extracted_text_storage_uri,
                    handle.extracted_text_sha256,
                    description="an extracted text digest",
                )
            except (SnapshotNotFoundError, SnapshotIntegrityError) as error:
                return _unavailable(
                    outcome,
                    reason=AbsentEvidenceReason.SOURCE_INACCESSIBLE,
                    detail=str(error),
                )
            try:
                extracted = _parse_extracted_text(
                    handle, extracted_bytes, handle.extracted_text_locator
                )
                extracted_artifact_id = self._id_factory()
                extracted_text_artifact = await asyncio.to_thread(
                    build_extracted_text_artifact,
                    extracted,
                    store=self._store,
                    artifact_id=extracted_artifact_id,
                    run_id=run_id,
                    task_id=task_id,
                    attempt_id=attempt_id,
                    created_at=now,
                    content_kind=handle.content_kind or "full_text",
                    source_uri=handle.final_uri,
                    locator=handle.extracted_text_locator,
                    # A replayed result was extracted when it was recorded, not now;
                    # results recorded before the identity was stored cannot claim one.
                    extractor_id=handle.extracted_text_extractor_id or EXTRACTOR_ID,
                    extractor_version=(
                        handle.extracted_text_extractor_version or "unrecorded"
                    ),
                )
            except (
                UnicodeDecodeError,
                KeyError,
                TypeError,
                ValueError,
                InvalidLocatorError,
                UnresolvableLocatorError,
            ) as error:
                return _unavailable(
                    outcome,
                    reason=AbsentEvidenceReason.SOURCE_INACCESSIBLE,
                    detail=f"extracted text metadata is invalid: {error}",
                )

        artifact = Artifact(
            artifact_id=self._id_factory(),
            run_id=run_id,
            task_id=task_id,
            attempt_id=attempt_id,
            kind=SNAPSHOT_ARTIFACT_KIND,
            media_type=handle.media_type,
            storage_uri=handle.storage_uri,
            content_sha256=handle.content_sha256,
            status=ArtifactStatus.FINAL,
            trust=trust,
            producer=tool_name,
            # The fetch is a system action; the *evidence* citing it is
            # attributed to the model turn that asked for it. The asymmetry is
            # deliberate: a snapshot is what a URL returned, and it would have
            # returned the same bytes under any prompt.
            producer_kind=ProducerKind.SYSTEM,
            created_at=now,
            metadata=self._metadata(
                source_type=acquired_source_type,
                source_uri=source_uri,
                handle=handle,
                invocation=outcome.invocation,
            ),
        )
        await self._artifacts.create_artifact(artifact, organization_id=organization_id)
        if extracted_text_artifact is not None:
            await self._artifacts.create_artifact(
                extracted_text_artifact, organization_id=organization_id
            )

        recorded: list[Evidence] = []
        for locator, _ in located:
            evidence = Evidence(
                evidence_id=self._id_factory(),
                run_id=run_id,
                task_id=task_id,
                source_type=acquired_source_type.value,
                source_uri=source_uri,
                snapshot_artifact_id=artifact.artifact_id,
                content_sha256=artifact.content_sha256,
                locator=locator,
                # An excerpt is a byte range of the snapshot, not a
                # transformation of it, so it carries the snapshot's own label.
                # `propagate_trust` governs derivations — a summary, an
                # embedding — and slicing is not one; running it here would
                # mark verbatim source text as model-shaped content.
                trust=trust,
                # Explicit, because `producer_kind` has no default: a default
                # would let a caller forget both fields and record a
                # model-directed acquisition as though it were deterministic.
                # This evidence exists because a model turn chose to cite this
                # span, so it says so and carries that turn's binding.
                producer_kind=ProducerKind.MODEL_TURN,
                prompt_binding=binding,
                # Left unset, and the reason is a stated boundary limit rather
                # than a dropped link. This column is a foreign key to
                # `agent_tool_invocations`. The audit protocol now carries the
                # `CapabilityDecision` required by
                # `ToolInvocationRepository.create_tool_invocation`, and a
                # session-backed store can write that row. This service still
                # accepts boundaries whose store is in-memory, however, so
                # populating the foreign key here would make that existing
                # path fail. The invocation id is recorded in the snapshot
                # artifact's metadata meanwhile; linking acquisition evidence
                # to a verified durable invocation belongs to the later
                # acquisition wiring that can require the same durable path.
                producer_tool_invocation_id=None,
                acquired_at=now,
            )
            await self._evidence.record_evidence(
                evidence, organization_id=organization_id
            )
            recorded.append(evidence)

        return AcquisitionOutcome(
            status=AcquisitionStatus.ACQUIRED,
            invocation=outcome.invocation,
            artifact=artifact,
            extracted_text_artifact=extracted_text_artifact,
            evidence=tuple(recorded),
            excerpts=tuple(excerpt for _, excerpt in located),
        )

    async def record_retrieved_source(
        self,
        *,
        invocation: ToolInvocation,
        organization_id: str | None,
        source_uri: str,
        source_type: SourceType,
        content: bytes,
        media_type: str = "text/plain; charset=utf-8",
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> Evidence | None:
        """Record a source a mediated tool already returned, as run-owned evidence.

        For tools whose *result is* the source text (a search provider's
        abstract), so there is nothing further to fetch. ``content`` is
        snapshotted as held; the evidence cites the whole of it and is
        attributed to the tool invocation that produced it, as a system
        record. No model turn chose this span, so no prompt is claimed.

        ``content`` is whatever the producing tool's durable record holds,
        which is redacted and sanitized output rather than the provider's raw
        bytes, so the snapshot is exactly as verbatim as that record. The
        trust label comes from ``source_type`` alone, as in :meth:`acquire`.

        Ids derive from the invocation, the source, and its digest, so
        re-recording a replayed invocation finds the row already there and
        returns ``None`` instead of writing a second one.

        ``metadata`` is the provider's bibliographic record. It is kept on the
        snapshot artifact under its own key, so it cannot shadow a system field
        and does not change the content digest the evidence id derives from.

        Raises:
            ValueError: ``content`` is empty.
            MissingOrganizationContextError: No organization context.
            ValueError: The invocation's run does not exist (repository).
        """

        # Fails closed first: a read with no organization is unscoped, so the
        # replay lookup below would otherwise see another tenant's row.
        normalize_organization_id(organization_id)
        data = bytes(content)
        digest = snapshot_digest(data)
        key = _retrieved_source_key(invocation, source_uri, digest)
        evidence_id = f"evidence-{key}"
        if (
            await self._evidence.get_evidence(
                evidence_id, organization_id=organization_id
            )
            is not None
        ):
            return None

        trust = trust_for_source(source_type)
        now = self._clock()
        artifact = Artifact(
            artifact_id=f"snapshot-{key}",
            run_id=invocation.run_id,
            task_id=invocation.task_id,
            attempt_id=invocation.attempt_id,
            kind=SNAPSHOT_ARTIFACT_KIND,
            media_type=media_type,
            # Off the event loop: the store is synchronous filesystem I/O.
            # ponytail: a DB write failing after this leaves an orphan
            # content-addressed file; sweep unreferenced snapshots if disk matters.
            storage_uri=await asyncio.to_thread(self._store.put, data),
            content_sha256=digest,
            status=ArtifactStatus.FINAL,
            trust=trust,
            producer=invocation.tool_name,
            producer_kind=ProducerKind.SYSTEM,
            created_at=now,
            metadata=_redacted_metadata(
                {
                    "source_type": source_type.value,
                    "source_uri": source_uri,
                    "byte_length": len(data),
                    "tool_invocation_id": invocation.tool_invocation_id,
                    "tool_name": invocation.tool_name,
                    "tool_version": invocation.tool_version,
                    **({"bibliography": dict(metadata)} if metadata else {}),
                },
                self._secret_provider,
            ),
        )
        await self._artifacts.create_artifact(artifact, organization_id=organization_id)
        evidence = Evidence(
            evidence_id=evidence_id,
            run_id=invocation.run_id,
            task_id=invocation.task_id,
            source_type=source_type.value,
            source_uri=source_uri,
            snapshot_artifact_id=artifact.artifact_id,
            content_sha256=digest,
            locator=locate("bytes", 0, len(data)),
            trust=trust,
            producer_kind=ProducerKind.SYSTEM,
            producer_tool_invocation_id=invocation.tool_invocation_id,
            acquired_at=now,
        )
        await self._evidence.record_evidence(evidence, organization_id=organization_id)
        return evidence

    async def record_fetched_source(
        self,
        *,
        invocation: ToolInvocation,
        organization_id: str | None,
        bibliography: Mapping[str, JsonValue] | None = None,
        search_evidence_id: str | None = None,
    ) -> Evidence | None:
        """Persist raw snapshot, extracted-text artifact, and one evidence row for a fetch.

        Returns ``None`` when the fetched response carried no extracted text
        (for example an HTML page rather than a PDF), writing no rows.
        On replay of the same invocation, returns the existing ``Evidence`` row.
        """
        normalize_organization_id(organization_id)
        raw_input = invocation.input or {}
        raw_source_type = raw_input.get("source_type")
        if raw_source_type != SourceType.ACADEMIC_PAPER.value:
            raise UndeclaredSourceTypeError(
                f"fetched source recording requires {SourceType.ACADEMIC_PAPER.value!r}, "
                f"got {raw_source_type!r}"
            )
        source_type = SourceType.ACADEMIC_PAPER

        raw_output = _thaw_json_value(invocation.output or {})
        handle = SourceFetchOutput.model_validate(raw_output)

        # Verify raw bytes exist under the digest the tool claimed.
        await self._read_verified_snapshot(
            handle.storage_uri,
            handle.content_sha256,
            description="a digest",
        )
        if (
            handle.extracted_text_storage_uri is None
            or handle.extracted_text_sha256 is None
        ):
            return None

        extracted_bytes = await self._read_verified_snapshot(
            handle.extracted_text_storage_uri,
            handle.extracted_text_sha256,
            description="an extracted text digest",
        )

        source_uri = str(raw_input.get("source_uri") or handle.final_uri)

        key = _retrieved_source_key(invocation, source_uri, handle.content_sha256)
        evidence_id = f"evidence-{key}"
        existing = await self._evidence.get_evidence(
            evidence_id, organization_id=organization_id
        )
        if existing is not None:
            return _evidence_from_row(existing)

        now = self._clock()
        raw_trust = trust_for_source(source_type)
        raw_artifact = Artifact(
            artifact_id=f"snapshot-{key}",
            run_id=invocation.run_id,
            task_id=invocation.task_id,
            attempt_id=invocation.attempt_id,
            kind=SNAPSHOT_ARTIFACT_KIND,
            media_type=handle.media_type,
            storage_uri=handle.storage_uri,
            content_sha256=handle.content_sha256,
            status=ArtifactStatus.FINAL,
            trust=raw_trust,
            producer=invocation.tool_name,
            producer_kind=ProducerKind.SYSTEM,
            created_at=now,
            metadata=self._metadata(
                source_type=source_type,
                source_uri=source_uri,
                handle=handle,
                invocation=invocation,
            ),
        )

        extra_meta: dict[str, JsonValue] = {}
        if bibliography:
            extra_meta["bibliography"] = dict(bibliography)
        if search_evidence_id is not None:
            extra_meta["search_evidence_id"] = search_evidence_id
        redacted_extra = (
            _redacted_metadata(extra_meta, self._secret_provider)
            if extra_meta
            else None
        )

        extracted_locator = locate("bytes", 0, len(extracted_bytes))
        extracted = _parse_extracted_text(handle, extracted_bytes, extracted_locator)
        extracted_text_artifact = await asyncio.to_thread(
            build_extracted_text_artifact,
            extracted,
            store=self._store,
            artifact_id=f"fulltext-{key}",
            run_id=invocation.run_id,
            task_id=invocation.task_id,
            attempt_id=invocation.attempt_id,
            created_at=now,
            content_kind=handle.content_kind or "full_text",
            source_uri=handle.final_uri,
            locator=extracted_locator,
            extra_metadata=redacted_extra,
            # A replayed result was extracted when it was recorded, not now;
            # results recorded before the identity was stored cannot claim one.
            extractor_id=handle.extracted_text_extractor_id or EXTRACTOR_ID,
            extractor_version=(handle.extracted_text_extractor_version or "unrecorded"),
        )

        await self._artifacts.create_artifact(
            raw_artifact, organization_id=organization_id
        )
        await self._artifacts.create_artifact(
            extracted_text_artifact, organization_id=organization_id
        )

        evidence = Evidence(
            evidence_id=evidence_id,
            run_id=invocation.run_id,
            task_id=invocation.task_id,
            source_type=source_type.value,
            source_uri=source_uri,
            snapshot_artifact_id=extracted_text_artifact.artifact_id,
            content_sha256=extracted_text_artifact.content_sha256,
            locator=extracted_locator,
            trust=extracted_text_artifact.trust,
            producer_kind=ProducerKind.SYSTEM,
            producer_tool_invocation_id=invocation.tool_invocation_id,
            acquired_at=now,
        )
        await self._evidence.record_evidence(evidence, organization_id=organization_id)
        return evidence

    def _read_and_verify_snapshot_sync(
        self,
        storage_uri: str,
        expected_sha256: str,
        description: str,
    ) -> bytes:
        data = self._store.get(storage_uri)
        if snapshot_digest(data) != expected_sha256:
            raise SnapshotIntegrityError(
                f"the acquisition tool reported {description} the snapshot store "
                "does not hold"
            )
        return data

    async def _read_verified_snapshot(
        self,
        storage_uri: str,
        expected_sha256: str,
        *,
        description: str,
    ) -> bytes:
        return await asyncio.to_thread(
            self._read_and_verify_snapshot_sync,
            storage_uri,
            expected_sha256,
            description,
        )

    async def _load_snapshot_for_evidence(
        self,
        evidence: Evidence,
        *,
        organization_id: str | None = None,
        max_snapshot_bytes: int | None = None,
    ) -> tuple[AgentArtifact, bytes]:
        row = await self._artifacts.get_artifact(
            evidence.snapshot_artifact_id, organization_id=organization_id
        )
        if row is None:
            raise LookupError(
                f"evidence {evidence.evidence_id!r} cites snapshot artifact "
                f"{evidence.snapshot_artifact_id!r}, which does not exist"
            )
        if row.storage_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX):
            data = await self._read_uploaded_document_bytes(
                row.storage_uri,
                artifact_status=row.status,
                evidence=evidence,
                organization_id=organization_id,
            )
            if max_snapshot_bytes is not None and len(data) > max_snapshot_bytes:
                raise SnapshotIntegrityError(
                    f"uploaded snapshot exceeds the {max_snapshot_bytes}-byte read limit"
                )
        else:
            if max_snapshot_bytes is not None and isinstance(
                self._store, FilesystemSnapshotStore
            ):
                data = await asyncio.to_thread(
                    self._store.get, row.storage_uri, max_bytes=max_snapshot_bytes
                )
            else:
                data = await asyncio.to_thread(self._store.get, row.storage_uri)
                if max_snapshot_bytes is not None and len(data) > max_snapshot_bytes:
                    raise SnapshotIntegrityError(
                        f"snapshot at {row.storage_uri!r} exceeds the "
                        f"{max_snapshot_bytes}-byte read limit"
                    )
        return row, data

    async def read_excerpt(
        self, evidence: Evidence, *, organization_id: str | None = None
    ) -> str:
        """Return one evidence span as redacted text.

        This is the quarantine's exit. The snapshot is held and located
        verbatim; redaction is applied to the *extracted* excerpt, on its way
        into a prompt, an event, or anything a person reads. Doing it in the
        other order would shift every offset in the artifact this locator was
        taken over.

        Raises:
            SnapshotIntegrityError: The stored bytes do not hash to the digest
                this evidence cites, so the excerpt would not be what the
                evidence says it is.
            LookupError: No artifact row backs this evidence.
        """
        _, data = await self._load_snapshot_for_evidence(
            evidence, organization_id=organization_id
        )
        secret_values = self._secret_provider.secret_values()
        return await asyncio.to_thread(_finalize_excerpt, data, evidence, secret_values)

    async def read_excerpt_with_digest(
        self, evidence: Evidence, *, organization_id: str | None = None
    ) -> tuple[str, str]:
        """Return ``(redacted_excerpt, raw_passage_sha256)`` in one verified read."""
        _, data = await self._load_snapshot_for_evidence(
            evidence, organization_id=organization_id
        )
        secret_values = self._secret_provider.secret_values()
        return await asyncio.to_thread(
            _finalize_excerpt_with_digest, data, evidence, secret_values
        )

    async def read_passage(
        self,
        evidence: Evidence,
        request: PassageReadRequest,
        *,
        organization_id: str | None = None,
    ) -> tuple[str, str]:
        """Verify full snapshot digest, bounded passage bytes and digest, then redact."""
        row, data = await self._load_snapshot_for_evidence(
            evidence,
            organization_id=organization_id,
            max_snapshot_bytes=request.max_snapshot_bytes,
        )
        row_run_id = getattr(row, "run_id", None)
        if row_run_id is not None and row_run_id != evidence.run_id:
            raise SnapshotIntegrityError(
                f"snapshot artifact {evidence.snapshot_artifact_id!r} does not "
                f"belong to run {evidence.run_id!r}"
            )
        if getattr(row, "status", None) == ArtifactStatus.INVALIDATED.value:
            raise SourcePurgedError(
                f"snapshot artifact {evidence.snapshot_artifact_id!r} is invalidated"
            )
        row_sha = getattr(row, "content_sha256", None)
        if row_sha is not None and row_sha != evidence.content_sha256:
            raise SnapshotIntegrityError(
                f"snapshot artifact {evidence.snapshot_artifact_id!r} digest mismatch"
            )
        is_upload = row.storage_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX)
        effective_request = (
            replace(request, require_within_evidence_locator=True)
            if is_upload and not request.require_within_evidence_locator
            else request
        )
        secret_values = self._secret_provider.secret_values()
        return await asyncio.to_thread(
            _finalize_canonical_passage,
            data,
            evidence,
            effective_request,
            secret_values,
        )

    async def read_passages(
        self,
        evidence: Evidence,
        *,
        organization_id: str | None = None,
        pages: Sequence[PageSpan] | None = None,
        max_chars: int = DEFAULT_WINDOW_CHARS,
        overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    ) -> list[ReadPassage]:
        """Verify, locate, window on original bytes, and redact each passage.

        Window boundaries and digests are computed on the original unredacted
        snapshot bytes before redaction so every returned locator resolves to
        the exact bytes hashed in ``passage_sha256``.
        """
        row, data = await self._load_snapshot_for_evidence(
            evidence, organization_id=organization_id
        )
        artifact_meta = getattr(row, "metadata_", None)
        if artifact_meta is None:
            artifact_meta = getattr(row, "artifact_metadata", None)
        effective_pages: Sequence[PageSpan] = (
            pages if pages is not None else _pages_from_artifact_metadata(artifact_meta)
        )
        secret_values = self._secret_provider.secret_values()
        return await asyncio.to_thread(
            _finalize_passages,
            data,
            evidence,
            secret_values,
            _PassageWindowOptions(
                pages=effective_pages,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            ),
        )

    async def _read_uploaded_document_bytes(
        self,
        storage_uri: str,
        *,
        artifact_status: str,
        evidence: Evidence,
        organization_id: str | None,
    ) -> bytes:
        if artifact_status == ArtifactStatus.INVALIDATED.value:
            raise SourcePurgedError(
                f"uploaded document snapshot {evidence.snapshot_artifact_id!r} "
                "has been invalidated after source purge"
            )
        raw_id = storage_uri.removeprefix(UPLOADED_DOCUMENT_URI_PREFIX)
        try:
            document_id = uuid.UUID(raw_id)
        except ValueError as error:
            raise SnapshotIntegrityError(
                f"malformed uploaded-document URI {storage_uri!r}"
            ) from error

        normalized_org = normalize_organization_id(organization_id)
        extracted: ExtractedText | None
        if self._document_loader is not None:
            extracted = await self._document_loader(document_id, normalized_org)
        elif self._uploaded_documents is not None:
            extracted = await self._uploaded_documents.get_text_for_evidence(
                document_id, organization_id=normalized_org
            )
        elif hasattr(self._artifacts, "session"):
            cipher: MemoryEncryption | None
            try:
                cipher = document_cipher()
            except DocumentEncryptionUnavailable:
                cipher = None
            repo = UploadedDocumentRepository(self._artifacts.session, cipher)
            extracted = await repo.get_text_for_evidence(
                document_id, organization_id=normalized_org
            )
        else:
            extracted = None

        if extracted is None:
            raise SourcePurgedError(
                f"uploaded document {document_id} backing evidence "
                f"{evidence.evidence_id!r} is no longer available"
            )
        return extracted.text.encode("utf-8")

    def _source_type_for(
        self, tool_name: str, declared: SourceType | None
    ) -> SourceType:
        """Return the source type for ``tool_name``, refusing a contradiction.

        Deriving from tool identity is what moves the residual lie out of a
        string a caller controls and into the capability system: obtaining a
        different label now means invoking a different tool, and a grant is
        scoped to one tool name per task.
        """

        registered = self._source_types.get(tool_name)
        if registered is not None:
            if declared is not None and declared is not registered:
                raise UndeclaredSourceTypeError(
                    f"tool {tool_name!r} acquires {registered.value!r}; a "
                    f"caller may not relabel it {declared.value!r}. Invoke the "
                    "tool that carries the label you need, which requires a "
                    "grant for it."
                )
            return registered
        if declared is None:
            raise UndeclaredSourceTypeError(
                f"tool {tool_name!r} is not registered in source_types and no "
                "source_type was declared; refusing rather than defaulting a "
                "trust label nobody chose"
            )
        return declared

    def _metadata(
        self,
        *,
        source_type: SourceType,
        source_uri: str,
        handle: SourceFetchOutput,
        invocation: ToolInvocation,
    ) -> dict[str, JsonValue]:
        """Compose the artifact's metadata, redacted.

        Redacted because this is persisted and read back — a publication
        surface by the redaction contract's own definition. ``source_uri`` in
        particular can carry credentials in its userinfo, and it arrives here
        from a caller rather than through the boundary's input redaction.
        """

        raw: dict[str, JsonValue] = {
            "source_type": source_type.value,
            "source_uri": source_uri,
            "final_uri": handle.final_uri,
            "byte_length": handle.byte_length,
            "license": handle.license().as_metadata(),
            "tool_invocation_id": invocation.tool_invocation_id,
            "tool_name": invocation.tool_name,
            "tool_version": invocation.tool_version,
        }
        if handle.content_kind is not None:
            raw["content_kind"] = handle.content_kind
        if handle.extracted_text_sha256 is not None:
            raw["extracted_text_sha256"] = handle.extracted_text_sha256
        if handle.extracted_text_locator is not None:
            raw["extracted_text_locator"] = handle.extracted_text_locator
        return _redacted_metadata(raw, self._secret_provider)


def _retrieved_source_key(
    invocation: ToolInvocation, source_uri: str, digest: str
) -> str:
    return hashlib.sha256(
        f"{invocation.tool_invocation_id}\x00{source_uri}\x00{digest}".encode()
    ).hexdigest()[:40]


def retrieved_source_evidence_id(
    invocation: ToolInvocation, source_uri: str, content: bytes
) -> str:
    """The evidence id :meth:`record_retrieved_source` assigns to this source."""

    return f"evidence-{_retrieved_source_key(invocation, source_uri, snapshot_digest(content))}"


def fetched_source_evidence_id(
    invocation: ToolInvocation, source_uri: str, raw_digest: str
) -> str:
    """The evidence id :meth:`record_fetched_source` assigns to this fetch."""

    return f"evidence-{_retrieved_source_key(invocation, source_uri, raw_digest)}"


def _evidence_from_row(row: object) -> Evidence:
    if isinstance(row, Evidence):
        return row
    prompt_binding = None
    if getattr(row, "prompt_id", None) is not None:
        prompt_binding = PromptBinding(
            prompt_id=row.prompt_id,  # type: ignore[attr-defined]
            prompt_version=row.prompt_version,  # type: ignore[attr-defined]
            template_sha256=row.template_sha256,  # type: ignore[attr-defined]
            rendered_sha256=row.rendered_sha256,  # type: ignore[attr-defined]
        )
    return Evidence(
        evidence_id=row.evidence_id,  # type: ignore[attr-defined]
        run_id=row.run_id,  # type: ignore[attr-defined]
        task_id=row.task_id,  # type: ignore[attr-defined]
        source_type=row.source_type,  # type: ignore[attr-defined]
        source_uri=row.source_uri,  # type: ignore[attr-defined]
        snapshot_artifact_id=row.snapshot_artifact_id,  # type: ignore[attr-defined]
        content_sha256=row.content_sha256,  # type: ignore[attr-defined]
        locator=row.locator,  # type: ignore[attr-defined]
        trust=TrustClassification(row.trust),  # type: ignore[attr-defined]
        producer_kind=ProducerKind(row.producer_kind),  # type: ignore[attr-defined]
        prompt_binding=prompt_binding,
        producer_tool_invocation_id=row.producer_tool_invocation_id,  # type: ignore[attr-defined]
        parent_evidence_ids=tuple(row.parent_evidence_ids or ()),  # type: ignore[attr-defined]
        acquired_at=row.acquired_at,  # type: ignore[attr-defined]
    )


def _parse_extracted_text(
    handle: SourceFetchOutput,
    extracted_bytes: bytes,
    locator: str | None,
) -> ExtractedText:
    if handle.extracted_text_sha256 is None:
        raise ValueError("handle is missing extracted_text_sha256")
    if locator is not None:
        resolve(locator, extracted_bytes)
    extracted_text = extracted_bytes.decode("utf-8")
    raw_pages = handle.extracted_pages or [
        {"page": 1, "start": 0, "end": len(extracted_text)}
    ]
    pages_list: list[PageSpan] = []
    text_len = len(extracted_text)
    for entry in raw_pages:
        page = int(entry["page"])
        start = int(entry["start"])
        end = int(entry["end"])
        if page < 1 or not (0 <= start <= end <= text_len):
            raise ValueError(f"extracted page span {entry!r} is outside 0..{text_len}")
        pages_list.append(PageSpan(page=page, start=start, end=end))
    return ExtractedText(
        text=extracted_text,
        pages=tuple(pages_list),
        text_sha256=handle.extracted_text_sha256,
        source_sha256=handle.content_sha256,
    )


def _redacted_metadata(
    raw: dict[str, JsonValue], secret_provider: SecretProvider
) -> dict[str, JsonValue]:
    redacted = redact(raw, known_secret_values=secret_provider.secret_values())
    return dict(redacted) if isinstance(redacted, dict) else raw


def _unavailable(
    outcome: ToolOutcome, *, reason: AbsentEvidenceReason, detail: str | None
) -> AcquisitionOutcome:
    return AcquisitionOutcome(
        status=AcquisitionStatus.UNAVAILABLE,
        invocation=outcome.invocation,
        absent_evidence_reason=reason,
        detail=detail,
    )


def _uuid4_hex() -> str:
    return uuid.uuid4().hex
