"""Tenant-scoped persistence for ``library_passages``."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, cast

from sqlalchemy import exists, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.acquisition.sources import SourceType
from src.core.contracts.locators import InvalidLocatorError, parse_locator
from src.models.db.evidence import AgentEvidence
from src.models.db.library_passage import LibraryPassage
from src.models.db.run_lifecycle import AgentRun
from src.models.db.uploaded_document import UploadedDocument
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


__all__ = [
    "LibraryPassageRepository",
    "PublicPassageRecord",
    "UploadPassageRecord",
]
