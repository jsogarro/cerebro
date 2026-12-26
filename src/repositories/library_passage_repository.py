"""Tenant-scoped persistence for ``library_passages``."""

from __future__ import annotations

import math
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, Literal, cast

from sqlalchemy import and_, bindparam, exists, func, literal, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.acquisition.sources import SourceType
from src.core.contracts.locators import InvalidLocatorError, parse_locator
from src.core.library.snowball import (
    DEFAULT_SNOWBALL_MIN_CITING_WORKS,
    SnowballPassageCandidate,
    select_snowball_candidates,
)
from src.models.db.evidence import AgentEvidence
from src.models.db.library_passage import (
    EMBEDDING_DIMENSIONS,
    LibraryPassage,
    format_vector_literal,
)
from src.models.db.run_lifecycle import AgentRun
from src.models.db.uploaded_document import UploadedDocument
from src.models.db.work import WorkCitation, WorkSnapshot
from src.repositories.tenant_scope import normalize_organization_id

OrganizationId = uuid.UUID | str | None

# asyncpg caps bind parameters at 32,767 per statement; keep each multi-row
# upsert well below that limit while bounding per-statement memory.
_MAX_UPSERT_BIND_PARAMS: Final[int] = 10_000


@dataclass(frozen=True, slots=True)
class PublicPassageRecord:
    """One public-evidence passage ready for upsert."""

    content_sha256: str
    locator: str
    passage_sha256: str
    source_type: str
    embedding: Sequence[float]
    embedding_space: str
    first_seen_run_id: str | None = None


@dataclass(frozen=True, slots=True)
class UploadPassageRecord:
    """One uploaded-document passage ready for upsert."""

    content_sha256: str
    locator: str
    passage_sha256: str
    embedding: Sequence[float]
    embedding_space: str


@dataclass(frozen=True, slots=True)
class NearestPassageHit:
    """One ranked library hit returned by exact nearest-neighbour search."""

    kind: Literal["public", "upload"]
    content_sha256: str
    passage_locator: str
    score: float
    document_id: uuid.UUID | None = None


@dataclass(frozen=True, slots=True)
class NearestSearchOptions:
    """Optional filter and cap settings for ``search_nearest``."""

    k: int = 10
    similarity_cutoff: float = 0.45
    requester_user_id: uuid.UUID | None = None
    include_uploads: bool = False
    max_upload_per_document: int = 3
    now: datetime | None = None


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


def _rank_and_cap_hits(
    scored: Sequence[NearestPassageHit],
    *,
    k: int,
    max_upload_per_document: int,
) -> list[NearestPassageHit]:
    ordered = sorted(
        scored,
        key=lambda h: (-h.score, h.content_sha256, h.passage_locator),
    )
    selected: list[NearestPassageHit] = []
    seen_public: set[str] = set()
    upload_counts: dict[uuid.UUID, int] = {}
    for hit in ordered:
        if hit.kind == "public":
            if hit.content_sha256 in seen_public:
                continue
            seen_public.add(hit.content_sha256)
            selected.append(hit)
        else:
            if hit.document_id is None:
                continue
            count = upload_counts.get(hit.document_id, 0)
            if count >= max_upload_per_document:
                continue
            upload_counts[hit.document_id] = count + 1
            selected.append(hit)
        if len(selected) >= k:
            break
    return selected


def _validate_canonical_locator(locator: str) -> None:
    parsed = parse_locator(locator)
    if parsed.annotations:
        raise InvalidLocatorError(
            f"library passage locator must carry no annotations: {locator!r}"
        )


def _dialect_insert(session: AsyncSession) -> Any:
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        return pg_insert(LibraryPassage)
    if dialect == "sqlite":
        return sqlite_insert(LibraryPassage)
    raise ValueError(f"unsupported dialect for library passage upsert: {dialect!r}")


class LibraryPassageRepository:
    """Idempotent persistence and lookup queries for ``library_passages``."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def _execute_batched_upsert(
        self,
        payloads: list[dict[str, Any]],
        *,
        index_elements: list[str],
        index_where: Any,
    ) -> int:
        params_per_row = len(payloads[0])
        batch_rows = max(1, _MAX_UPSERT_BIND_PARAMS // params_per_row)
        total = 0
        for offset in range(0, len(payloads), batch_rows):
            chunk = payloads[offset : offset + batch_rows]
            stmt = (
                _dialect_insert(self.session)
                .values(chunk)
                .on_conflict_do_nothing(
                    index_elements=index_elements,
                    index_where=index_where,
                )
            )
            result = await self.session.execute(stmt)
            total += int(cast(CursorResult[Any], result).rowcount or 0)
        await self.session.flush()
        return total

    async def upsert_public_passages(
        self,
        records: Sequence[PublicPassageRecord],
        *,
        organization_id: OrganizationId,
    ) -> int:
        """Upsert public-evidence passage rows on the public partial unique index."""
        org_id = normalize_organization_id(organization_id)
        if not records:
            return 0
        payloads: list[dict[str, Any]] = []
        for rec in records:
            if rec.source_type == SourceType.UPLOADED_DOCUMENT.value:
                raise ValueError(
                    "public passage upsert cannot write uploaded_document rows"
                )
            _validate_canonical_locator(rec.locator)
            payloads.append(
                {
                    "id": uuid.uuid4(),
                    "organization_id": org_id,
                    "first_seen_run_id": rec.first_seen_run_id,
                    "content_sha256": rec.content_sha256,
                    "locator": rec.locator,
                    "passage_sha256": rec.passage_sha256,
                    "source_type": rec.source_type,
                    "embedding": list(rec.embedding),
                    "embedding_space": rec.embedding_space,
                    "document_id": None,
                }
            )
        return await self._execute_batched_upsert(
            payloads,
            index_elements=[
                "organization_id",
                "content_sha256",
                "locator",
                "embedding_space",
            ],
            index_where=LibraryPassage.document_id.is_(None),
        )

    async def upsert_upload_passages(
        self,
        records: Sequence[UploadPassageRecord],
        *,
        organization_id: OrganizationId,
        document_id: uuid.UUID,
    ) -> int:
        """Upsert uploaded-document passage rows on the upload partial unique index."""
        org_id = normalize_organization_id(organization_id)
        if not records:
            return 0
        payloads: list[dict[str, Any]] = []
        for rec in records:
            _validate_canonical_locator(rec.locator)
            payloads.append(
                {
                    "id": uuid.uuid4(),
                    "organization_id": org_id,
                    "first_seen_run_id": None,
                    "content_sha256": rec.content_sha256,
                    "locator": rec.locator,
                    "passage_sha256": rec.passage_sha256,
                    "source_type": SourceType.UPLOADED_DOCUMENT.value,
                    "embedding": list(rec.embedding),
                    "embedding_space": rec.embedding_space,
                    "document_id": document_id,
                }
            )
        return await self._execute_batched_upsert(
            payloads,
            index_elements=[
                "document_id",
                "locator",
                "embedding_space",
            ],
            index_where=LibraryPassage.document_id.is_not(None),
        )

    async def existing_public_locators(
        self,
        *,
        organization_id: OrganizationId,
        content_sha256: str,
        embedding_space: str,
    ) -> set[str]:
        """Return locators already stored for one public snapshot in one space."""
        org_id = normalize_organization_id(organization_id)
        stmt = select(LibraryPassage.locator).where(
            LibraryPassage.organization_id == org_id,
            LibraryPassage.content_sha256 == content_sha256,
            LibraryPassage.embedding_space == embedding_space,
            LibraryPassage.document_id.is_(None),
        )
        return set((await self.session.execute(stmt)).scalars().all())

    async def existing_upload_locators(
        self,
        *,
        organization_id: OrganizationId,
        document_id: uuid.UUID,
        embedding_space: str,
    ) -> set[str]:
        """Return locators already stored for one uploaded document in one space."""
        org_id = normalize_organization_id(organization_id)
        stmt = select(LibraryPassage.locator).where(
            LibraryPassage.organization_id == org_id,
            LibraryPassage.document_id == document_id,
            LibraryPassage.embedding_space == embedding_space,
        )
        return set((await self.session.execute(stmt)).scalars().all())

    async def list_passages(
        self,
        *,
        organization_id: OrganizationId,
        embedding_space: str,
        document_id: uuid.UUID | None = None,
        content_sha256: str | None = None,
    ) -> list[LibraryPassage]:
        """List stored passages scoped to one organization and one embedding space."""
        org_id = normalize_organization_id(organization_id)
        stmt = (
            select(LibraryPassage)
            .where(
                LibraryPassage.organization_id == org_id,
                LibraryPassage.embedding_space == embedding_space,
            )
            .order_by(LibraryPassage.created_at, LibraryPassage.locator)
        )
        if document_id is not None:
            stmt = stmt.where(LibraryPassage.document_id == document_id)
        if content_sha256 is not None:
            stmt = stmt.where(LibraryPassage.content_sha256 == content_sha256)
        return list((await self.session.execute(stmt)).scalars().all())

    async def list_succeeded_run_ids_with_public_evidence(
        self,
        *,
        organization_id: OrganizationId,
    ) -> list[str]:
        """Return succeeded run ids in ``organization_id`` that carry public evidence."""
        org_id = normalize_organization_id(organization_id)
        stmt = (
            select(AgentRun.run_id)
            .join(AgentEvidence, AgentEvidence.run_id == AgentRun.run_id)
            .where(
                AgentRun.organization_id == org_id,
                AgentRun.status == "succeeded",
                AgentEvidence.organization_id == org_id,
                AgentEvidence.source_type != SourceType.UPLOADED_DOCUMENT.value,
            )
            .distinct()
            .order_by(AgentRun.run_id)
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def list_pending_upload_ids(
        self,
        *,
        organization_id: OrganizationId,
        embedding_space: str,
        now: datetime | None = None,
    ) -> list[uuid.UUID]:
        """Return unexpired upload ids in ``organization_id`` with no passages in ``embedding_space``."""
        org_id = normalize_organization_id(organization_id)
        cutoff = now if now is not None else datetime.now(UTC)
        has_passage = exists(
            select(LibraryPassage.id).where(
                LibraryPassage.organization_id == org_id,
                LibraryPassage.document_id == UploadedDocument.id,
                LibraryPassage.embedding_space == embedding_space,
            )
        )
        stmt = (
            select(UploadedDocument.id)
            .where(
                UploadedDocument.organization_id == org_id,
                UploadedDocument.expires_at > cutoff,
                ~has_passage,
            )
            .order_by(UploadedDocument.created_at, UploadedDocument.id)
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def search_nearest(
        self,
        *,
        query_embedding: Sequence[float],
        organization_id: OrganizationId,
        embedding_space: str,
        options: NearestSearchOptions | None = None,
    ) -> list[NearestPassageHit]:
        """Exact cosine nearest-neighbour search over public search results and owner uploads.

        Never selects encrypted upload text or filename columns.
        """
        opts = options if options is not None else NearestSearchOptions()
        org_id = normalize_organization_id(organization_id)
        if opts.k <= 0:
            return []
        cutoff_time = opts.now if opts.now is not None else datetime.now(UTC)
        qvec = [float(x) for x in query_embedding]
        if len(qvec) != EMBEDDING_DIMENSIONS or not all(math.isfinite(x) for x in qvec):
            raise ValueError("query_embedding must be a finite 384-d vector")

        public_cond = and_(
            LibraryPassage.source_type == SourceType.SEARCH_RESULT.value,
            LibraryPassage.document_id.is_(None),
        )
        if opts.include_uploads and opts.requester_user_id is not None:
            owned_live_upload = exists(
                select(UploadedDocument.id).where(
                    UploadedDocument.id == LibraryPassage.document_id,
                    UploadedDocument.organization_id == org_id,
                    UploadedDocument.user_id == opts.requester_user_id,
                    UploadedDocument.expires_at > cutoff_time,
                )
            )
            upload_cond = and_(
                LibraryPassage.source_type == SourceType.UPLOADED_DOCUMENT.value,
                LibraryPassage.document_id.is_not(None),
                owned_live_upload,
            )
            kind_filter = or_(public_cond, upload_cond)
        else:
            kind_filter = public_cond

        dialect = self.session.get_bind().dialect.name
        if dialect == "postgresql":
            vec_literal = format_vector_literal(qvec, dim=EMBEDDING_DIMENSIONS)
            distance_expr = LibraryPassage.embedding.op("<=>")(
                func.cast(
                    bindparam("qvec", value=vec_literal),
                    LibraryPassage.embedding.type,
                )
            )
            sim_expr = literal(1.0) - distance_expr
            pg_stmt = (
                select(
                    LibraryPassage.source_type,
                    LibraryPassage.content_sha256,
                    LibraryPassage.locator,
                    LibraryPassage.document_id,
                    sim_expr.label("score"),
                )
                .where(
                    LibraryPassage.organization_id == org_id,
                    LibraryPassage.embedding_space == embedding_space,
                    kind_filter,
                    sim_expr >= opts.similarity_cutoff,
                )
                .order_by(sim_expr.desc())
            )
            rows = (await self.session.execute(pg_stmt)).all()
            scored = [
                NearestPassageHit(
                    kind=(
                        "upload"
                        if source_type == SourceType.UPLOADED_DOCUMENT.value
                        else "public"
                    ),
                    content_sha256=str(content_sha256),
                    passage_locator=str(locator),
                    score=float(score),
                    document_id=document_id,
                )
                for source_type, content_sha256, locator, document_id, score in rows
                if score is not None and math.isfinite(float(score))
            ]
        else:
            sql_stmt = select(
                LibraryPassage.source_type,
                LibraryPassage.content_sha256,
                LibraryPassage.locator,
                LibraryPassage.document_id,
                LibraryPassage.embedding,
            ).where(
                LibraryPassage.organization_id == org_id,
                LibraryPassage.embedding_space == embedding_space,
                kind_filter,
            )
            sqlite_rows = (await self.session.execute(sql_stmt)).all()
            scored = []
            for (
                source_type,
                content_sha256,
                locator,
                document_id,
                embedding,
            ) in sqlite_rows:
                sim = _cosine_similarity(qvec, embedding)
                if math.isfinite(sim) and sim >= opts.similarity_cutoff:
                    scored.append(
                        NearestPassageHit(
                            kind=(
                                "upload"
                                if source_type == SourceType.UPLOADED_DOCUMENT.value
                                else "public"
                            ),
                            content_sha256=str(content_sha256),
                            passage_locator=str(locator),
                            score=sim,
                            document_id=document_id,
                        )
                    )

        return _rank_and_cap_hits(
            scored,
            k=opts.k,
            max_upload_per_document=opts.max_upload_per_document,
        )

    async def search_citation_snowball(
        self,
        *,
        top_hits: Sequence[NearestPassageHit],
        query_embedding: Sequence[float],
        organization_id: OrganizationId,
        embedding_space: str,
        min_citing_works: int = DEFAULT_SNOWBALL_MIN_CITING_WORKS,
        max_candidates: int = 10,
    ) -> list[NearestPassageHit]:
        """Find library works cited by >= ``min_citing_works`` distinct top-hit works.

        Each qualifying cited work already present in ``library_passages`` yields
        its single best passage for ``query_embedding``. Works not in the library
        are ignored (no fetch, no tool call).
        """
        org_id = normalize_organization_id(organization_id)
        if min_citing_works < 1 or max_candidates <= 0 or not top_hits:
            return []
        qvec = [float(x) for x in query_embedding]
        if len(qvec) != EMBEDDING_DIMENSIONS or not all(math.isfinite(x) for x in qvec):
            raise ValueError("query_embedding must be a finite 384-d vector")

        hit_score_by_digest: dict[str, float] = {}
        for hit in top_hits:
            if hit.kind != "public" or not math.isfinite(hit.score):
                continue
            prev = hit_score_by_digest.get(hit.content_sha256)
            if prev is None or hit.score > prev:
                hit_score_by_digest[hit.content_sha256] = hit.score
        if not hit_score_by_digest:
            return []

        snap_rows = (
            await self.session.execute(
                select(WorkSnapshot.work_id, WorkSnapshot.content_sha256).where(
                    WorkSnapshot.organization_id == org_id,
                    WorkSnapshot.content_sha256.in_(list(hit_score_by_digest)),
                )
            )
        ).all()
        top_hit_work_scores: list[tuple[str, float]] = [
            (str(work_id), hit_score_by_digest[str(digest)])
            for work_id, digest in snap_rows
            if str(digest) in hit_score_by_digest
        ]
        citing_work_uuids = list({work_id for work_id, _ in snap_rows})
        if len(citing_work_uuids) < min_citing_works:
            return []

        edge_rows = (
            await self.session.execute(
                select(
                    WorkCitation.citing_work_id, WorkCitation.cited_work_id
                ).where(
                    WorkCitation.organization_id == org_id,
                    WorkCitation.citing_work_id.in_(citing_work_uuids),
                    WorkCitation.cited_work_id.not_in(citing_work_uuids),
                )
            )
        ).all()
        if not edge_rows:
            return []

        citers_by_cited: dict[uuid.UUID, set[uuid.UUID]] = defaultdict(set)
        citations: list[tuple[str, str]] = []
        for citing_id, cited_id in edge_rows:
            citers_by_cited[cited_id].add(citing_id)
            citations.append((str(citing_id), str(cited_id)))
        qualifying_cited_ids = [
            cited_id
            for cited_id, citers in citers_by_cited.items()
            if len(citers) >= min_citing_works
        ]
        if not qualifying_cited_ids:
            return []

        passages_by_work: dict[str, list[SnowballPassageCandidate]] = defaultdict(list)
        dialect = self.session.get_bind().dialect.name
        if dialect == "postgresql":
            vec_literal = format_vector_literal(qvec, dim=EMBEDDING_DIMENSIONS)
            distance_expr = LibraryPassage.embedding.op("<=>")(
                func.cast(
                    bindparam("snowball_qvec", value=vec_literal),
                    LibraryPassage.embedding.type,
                )
            )
            sim_expr = literal(1.0) - distance_expr
            pg_rows = (
                await self.session.execute(
                    select(
                        WorkSnapshot.work_id,
                        LibraryPassage.content_sha256,
                        LibraryPassage.locator,
                        sim_expr.label("score"),
                    )
                    .join(
                        LibraryPassage,
                        and_(
                            LibraryPassage.organization_id == WorkSnapshot.organization_id,
                            LibraryPassage.content_sha256 == WorkSnapshot.content_sha256,
                        ),
                    )
                    .where(
                        WorkSnapshot.organization_id == org_id,
                        WorkSnapshot.work_id.in_(qualifying_cited_ids),
                        LibraryPassage.embedding_space == embedding_space,
                        LibraryPassage.source_type == SourceType.SEARCH_RESULT.value,
                        LibraryPassage.document_id.is_(None),
                        LibraryPassage.content_sha256.not_in(list(hit_score_by_digest)),
                    )
                )
            ).all()
            for work_id, digest, locator, score in pg_rows:
                if score is None or not math.isfinite(float(score)):
                    continue
                passages_by_work[str(work_id)].append(
                    SnowballPassageCandidate(
                        work_id=str(work_id),
                        content_sha256=str(digest),
                        passage_locator=str(locator),
                        passage_score=float(score),
                    )
                )
        else:
            sql_rows = (
                await self.session.execute(
                    select(
                        WorkSnapshot.work_id,
                        LibraryPassage.content_sha256,
                        LibraryPassage.locator,
                        LibraryPassage.embedding,
                    )
                    .join(
                        LibraryPassage,
                        and_(
                            LibraryPassage.organization_id == WorkSnapshot.organization_id,
                            LibraryPassage.content_sha256 == WorkSnapshot.content_sha256,
                        ),
                    )
                    .where(
                        WorkSnapshot.organization_id == org_id,
                        WorkSnapshot.work_id.in_(qualifying_cited_ids),
                        LibraryPassage.embedding_space == embedding_space,
                        LibraryPassage.source_type == SourceType.SEARCH_RESULT.value,
                        LibraryPassage.document_id.is_(None),
                        LibraryPassage.content_sha256.not_in(list(hit_score_by_digest)),
                    )
                )
            ).all()
            for work_id, digest, locator, embedding in sql_rows:
                sim = _cosine_similarity(qvec, embedding)
                if not math.isfinite(sim):
                    continue
                passages_by_work[str(work_id)].append(
                    SnowballPassageCandidate(
                        work_id=str(work_id),
                        content_sha256=str(digest),
                        passage_locator=str(locator),
                        passage_score=sim,
                    )
                )

        selected = select_snowball_candidates(
            top_hit_work_scores=top_hit_work_scores,
            citations=citations,
            library_passages_by_work=passages_by_work,
            min_citing_works=min_citing_works,
            max_candidates=max_candidates,
        )
        return [
            NearestPassageHit(
                kind="public",
                content_sha256=item.content_sha256,
                passage_locator=item.passage_locator,
                score=item.score,
                document_id=None,
            )
            for item in selected
        ]


__all__ = [
    "LibraryPassageRepository",
    "NearestPassageHit",
    "NearestSearchOptions",
    "PublicPassageRecord",
    "UploadPassageRecord",
]
