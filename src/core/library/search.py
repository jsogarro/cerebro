"""Typed contracts, constants, and tenant-scoped backend for ``library.search``."""

from __future__ import annotations

import asyncio
import bisect
import math
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.core.acquisition.resolution import locate
from src.core.contracts.locators import InvalidLocatorError, parse_locator
from src.core.library.embedder import (
    EmbedderUnavailableError,
    PassageEmbedder,
    default_embedder,
)
from src.models.db.passage_entity import (
    MAX_ENTITY_SPAN_CHARS,
    MIN_ENTITY_SPAN_CHARS,
)
from src.models.db.session import tenant_session
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    NearestSearchOptions,
)
from src.repositories.passage_entity_repository import PassageEntityRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.tenant_scope import normalize_organization_id
from src.repositories.uploaded_document_repository import UploadedDocumentRepository

DEFAULT_LIBRARY_SEARCH_K: Final[int] = 10
LIBRARY_SEARCH_MAX_QUERY_CHARS: Final[int] = 2000
LIBRARY_SIMILARITY_CUTOFF: Final[float] = 0.45
LIBRARY_SEMANTIC_BOOST_FLOOR: Final[float] = 0.53
LIBRARY_ENTITY_MATCH_BOOST: Final[float] = 0.15
MAX_UPLOAD_PASSAGES_PER_DOCUMENT: Final[int] = 3
# ponytail: constant 2; fetches and DOI lookups no longer draw on this ceiling,
# so revisit only if another worker shares the ledger.
LIBRARY_MIN_SPARE_INVOCATIONS: Final[int] = 2
_MAX_ENTITY_ENDS_PER_START: Final[int] = 20

_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_LIBRARY_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "backend_error",
        "embedder_unavailable",
        "invalid_backend_output",
    }
)

SessionFactory = Callable[[], Any]


class LibrarySearchError(RuntimeError):
    """Fixed-code failure raised inside the ``library.search`` tool handler."""

    def __init__(self, code: str) -> None:
        safe = code if code in _LIBRARY_ERROR_CODES else "backend_error"
        super().__init__(safe)
        self.code = safe


class LibrarySearchInput(BaseModel):
    """Closed input contract for ``library.search`` (never takes user or document ids)."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    query: str = Field(min_length=1, max_length=LIBRARY_SEARCH_MAX_QUERY_CHARS)
    k: int = Field(default=DEFAULT_LIBRARY_SEARCH_K, ge=1, le=50)
    year_start: int | None = None
    year_end: int | None = None
    include_uploads: bool = True

    @model_validator(mode="after")
    def _check_year_bounds(self) -> LibrarySearchInput:
        if (
            self.year_start is not None
            and self.year_end is not None
            and self.year_start > self.year_end
        ):
            raise ValueError("invalid_year_range")
        return self


class LibrarySearchHit(BaseModel):
    """Closed, text-free handle returned by ``library.search``."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    kind: Literal["public", "upload"]
    content_sha256: str
    passage_locator: str
    score: float
    document_id: uuid.UUID | None = None

    @field_validator("content_sha256")
    @classmethod
    def _validate_digest(cls, value: str) -> str:
        if not _HEX64_RE.match(value):
            raise ValueError("invalid_content_sha256")
        return value

    @field_validator("score")
    @classmethod
    def _validate_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("invalid_score")
        return value

    @model_validator(mode="after")
    def _validate_locator_and_document(self) -> LibrarySearchHit:
        try:
            parsed = parse_locator(self.passage_locator)
        except InvalidLocatorError:
            raise ValueError("invalid_passage_locator") from None
        if parsed.annotations:
            raise ValueError("annotated_passage_locator_forbidden")
        if self.passage_locator != locate(
            parsed.canonical.scheme, parsed.canonical.start, parsed.canonical.end
        ):
            raise ValueError("non_canonical_passage_locator")
        if self.kind == "upload":
            if parsed.canonical.scheme != "char":
                raise ValueError("upload_locator_must_be_char")
            if self.document_id is None:
                raise ValueError("upload_hit_requires_document_id")
        elif self.document_id is not None:
            raise ValueError("public_hit_forbids_document_id")
        return self


class LibrarySearchOutput(BaseModel):
    """Closed output contract for ``library.search`` with zero free-text fields."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    hits: list[LibrarySearchHit] = Field(default_factory=list)
    status: Literal["ok", "no_backend", "embedder_unavailable"] = "ok"


class LibrarySearchBackend(Protocol):
    """Tenant-bound search backend supplied to ``library.search`` by the bridge."""

    async def search(
        self,
        *,
        run_id: str,
        request: LibrarySearchInput,
    ) -> Mapping[str, Any]: ...


def _parse_requester_uuid(raw: str | None) -> uuid.UUID | None:
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return uuid.UUID(stripped)
    except ValueError:
        return None


def _utc_now() -> datetime:
    return datetime.now(UTC)


def extract_query_entity_candidates(query: str) -> frozenset[str]:
    """Return boundary-aligned, normalized query substrings eligible to match ``passage_entities.normalized``."""
    text = " ".join(query.lower().split())
    n = len(text)
    if n < MIN_ENTITY_SPAN_CHARS:
        return frozenset()

    starts = [
        i
        for i in range(n)
        if not text[i].isspace()
        and (i == 0 or text[i - 1].isspace() or not text[i - 1].isalnum())
    ]
    ends = [
        j
        for j in range(1, n + 1)
        if not text[j - 1].isspace()
        and (j == n or text[j].isspace() or not text[j].isalnum())
    ]
    candidates: set[str] = set()
    for start in starts:
        end_idx = bisect.bisect_left(ends, start + MIN_ENTITY_SPAN_CHARS)
        limit = min(len(ends), end_idx + _MAX_ENTITY_ENDS_PER_START)
        for pos in range(end_idx, limit):
            end = ends[pos]
            if end - start > MAX_ENTITY_SPAN_CHARS:
                break
            candidates.add(text[start:end])
    return frozenset(candidates)


class SessionLibrarySearchBackend:
    """Exact nearest-neighbour backend bound to one trusted organization and session factory."""

    def __init__(
        self,
        *,
        session_factory: SessionFactory,
        organization_id: uuid.UUID | str,
        embedder: PassageEmbedder | None = None,
        clock: Callable[[], datetime] = _utc_now,
        similarity_cutoff: float = LIBRARY_SIMILARITY_CUTOFF,
        entity_match_boost: float = LIBRARY_ENTITY_MATCH_BOOST,
    ) -> None:
        self._session_factory = session_factory
        self._organization_id = normalize_organization_id(organization_id)
        self._embedder = embedder
        self._clock = clock
        self._similarity_cutoff = similarity_cutoff
        self._entity_match_boost = entity_match_boost

    def _active_embedder(self) -> PassageEmbedder:
        return self._embedder if self._embedder is not None else default_embedder()

    async def search(
        self,
        *,
        run_id: str,
        request: LibrarySearchInput,
    ) -> dict[str, Any]:
        embedder = self._active_embedder()
        try:
            vectors = await asyncio.to_thread(embedder.embed, [request.query])
        except EmbedderUnavailableError:
            return {"hits": [], "status": "embedder_unavailable"}
        if not vectors:
            return {"hits": [], "status": "ok"}
        query_vector = vectors[0]

        async with tenant_session(
            self._session_factory, self._organization_id
        ) as session:
            run = await RunLifecycleRepository(session).get_run(
                run_id, organization_id=self._organization_id
            )
            if run is None:
                return {"hits": [], "status": "ok"}
            requester_uuid = (
                _parse_requester_uuid(run.requested_by)
                if request.include_uploads
                else None
            )
            matched_passage_ids: frozenset[uuid.UUID] = frozenset()
            if self._entity_match_boost > 0.0:
                entity_candidates = extract_query_entity_candidates(request.query)
                if entity_candidates:
                    matched_passage_ids = await PassageEntityRepository(
                        session
                    ).find_passage_ids_matching_entities(
                        entity_candidates,
                        organization_id=self._organization_id,
                    )
            hits = await LibraryPassageRepository(session).search_nearest(
                query_embedding=query_vector,
                organization_id=self._organization_id,
                embedding_space=embedder.embedding_space,
                options=NearestSearchOptions(
                    k=request.k,
                    similarity_cutoff=self._similarity_cutoff,
                    requester_user_id=requester_uuid,
                    include_uploads=request.include_uploads
                    and requester_uuid is not None,
                    max_upload_per_document=MAX_UPLOAD_PASSAGES_PER_DOCUMENT,
                    now=self._clock(),
                    entity_match_passage_ids=matched_passage_ids,
                    entity_match_boost=self._entity_match_boost,
                ),
            )

        return {
            "hits": [
                {
                    "kind": hit.kind,
                    "content_sha256": hit.content_sha256,
                    "passage_locator": hit.passage_locator,
                    "score": hit.score,
                    "document_id": (
                        str(hit.document_id) if hit.document_id is not None else None
                    ),
                }
                for hit in hits
            ],
            "status": "ok",
        }

    async def live_document_ids(
        self, document_ids: Sequence[uuid.UUID]
    ) -> set[uuid.UUID]:
        """Return the subset of ``document_ids`` still live and unexpired."""
        if not document_ids:
            return set()
        async with tenant_session(
            self._session_factory, self._organization_id
        ) as session:
            return await UploadedDocumentRepository(session, None).live_document_ids(
                document_ids, organization_id=self._organization_id
            )


__all__ = [
    "DEFAULT_LIBRARY_SEARCH_K",
    "LIBRARY_ENTITY_MATCH_BOOST",
    "LIBRARY_MIN_SPARE_INVOCATIONS",
    "LIBRARY_SEARCH_MAX_QUERY_CHARS",
    "LIBRARY_SEMANTIC_BOOST_FLOOR",
    "LIBRARY_SIMILARITY_CUTOFF",
    "MAX_UPLOAD_PASSAGES_PER_DOCUMENT",
    "LibrarySearchBackend",
    "LibrarySearchError",
    "LibrarySearchHit",
    "LibrarySearchInput",
    "LibrarySearchOutput",
    "SessionLibrarySearchBackend",
    "extract_query_entity_candidates",
]
