"""Owner-scoped persistence for uploaded documents.

Every method takes the caller's organization and user and filters through
``scope_to_owner``; ``purge_expired`` is the one system-wide operation.
``get_meta`` and ``get_text`` are the only places a document column is
decrypted.
"""

import asyncio
import json
import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar, cast

from sqlalchemy import Select, delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.core.memory_encryption import (
    ENCRYPTED_TEXT_PREFIX,
    DocumentEncryptionUnavailable,
    MemoryEncryption,
)
from src.models.db.similarity_check import EgressEvent
from src.models.db.uploaded_document import UploadedDocument, UsageLedger
from src.repositories.tenant_scope import (
    MissingOrganizationContextError,
    normalize_organization_id,
    scope_to_owner,
)
from src.services.document_fence import (
    AsyncHook,
    fence_and_delete_documents,
    fence_and_delete_documents_with_prefixes,
)

MAX_LIST = 50
_BODY_COLUMNS = (defer(UploadedDocument.text_enc), defer(UploadedDocument.pages))
_SelectT = TypeVar("_SelectT", bound=Select[Any])


@dataclass(frozen=True)
class DocumentMeta:
    id: uuid.UUID
    filename: str
    media_type: str
    declared_authors: list[str]
    char_count: int
    page_count: int | None
    extractor_version: str
    invisible_chars_removed: int
    source_sha256: str
    text_sha256: str
    expires_at: datetime
    created_at: datetime
    deletion_generation: int = 0


class UndecryptableDocumentError(ValueError):
    """The stored value was written under a key that is no longer configured."""


class PurgeResult(int):
    """Purged document count carrying the deleted ``(id, organization_id)`` pairs."""

    purged: tuple[tuple[uuid.UUID, uuid.UUID], ...]

    def __new__(cls, rows: Sequence[tuple[uuid.UUID, uuid.UUID]]) -> "PurgeResult":
        obj = super().__new__(cls, len(rows))
        obj.purged = tuple(rows)
        return obj


class UploadedDocumentRepository:
    def __init__(self, session: AsyncSession, cipher: MemoryEncryption | None) -> None:
        self._session = session
        self._cipher = cipher

    def _decrypt(self, value: str) -> str:
        if not value.startswith(ENCRYPTED_TEXT_PREFIX):
            raise ValueError("stored document value is not encrypted")
        if self._cipher is None:
            raise DocumentEncryptionUnavailable("no cipher was supplied")
        try:
            return cast(str, self._cipher.decrypt_text(value))
        except ValueError as error:
            raise UndecryptableDocumentError(str(error)) from None

    def _owned(self, query: _SelectT, org: uuid.UUID, user: uuid.UUID) -> _SelectT:
        return scope_to_owner(
            query,
            org_column=UploadedDocument.organization_id,
            user_column=UploadedDocument.user_id,
            organization_id=org,
            user_id=user,
        )

    def _meta(self, row: UploadedDocument) -> DocumentMeta:
        return DocumentMeta(
            id=row.id,
            filename=self._decrypt(row.filename_enc),
            media_type=row.media_type,
            declared_authors=json.loads(self._decrypt(row.declared_authors_enc)),
            char_count=row.char_count,
            page_count=row.page_count,
            extractor_version=row.extractor_version,
            invisible_chars_removed=row.invisible_chars_removed,
            source_sha256=row.source_sha256,
            text_sha256=row.text_sha256,
            expires_at=row.expires_at,
            created_at=row.created_at,
            deletion_generation=row.deletion_generation,
        )

    async def create(
        self,
        *,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        filename: str,
        media_type: str,
        extracted: ExtractedText,
        extractor_version: str,
        invisible_chars_removed: int,
        declared_authors: list[str],
        expires_at: datetime,
        page_count: int | None = None,
    ) -> UploadedDocument:
        if user_id is None:
            raise MissingOrganizationContextError(
                "an upload needs an authenticated user"
            )
        if self._cipher is None:
            raise DocumentEncryptionUnavailable("no cipher was supplied")
        encrypt = self._cipher.encrypt_text
        row = UploadedDocument(
            organization_id=normalize_organization_id(organization_id),
            user_id=user_id,
            filename_enc=encrypt(filename),
            media_type=media_type,
            source_sha256=extracted.source_sha256,
            text_sha256=extracted.text_sha256,
            char_count=len(extracted.text),
            page_count=page_count,
            pages=[[s.page, s.start, s.end] for s in extracted.pages],
            extractor_version=extractor_version,
            invisible_chars_removed=invisible_chars_removed,
            text_enc=encrypt(extracted.text),
            declared_authors_enc=encrypt(json.dumps(declared_authors)),
            expires_at=expires_at,
        )
        self._session.add(row)
        await self._session.flush()
        return row

    async def _get(
        self,
        document_id: uuid.UUID,
        org: uuid.UUID,
        user: uuid.UUID,
        *,
        body: bool = False,
    ) -> UploadedDocument | None:
        query = select(UploadedDocument).where(
            UploadedDocument.id == document_id,
            UploadedDocument.expires_at > datetime.now(UTC),
        )
        if not body:
            query = query.options(*_BODY_COLUMNS)
        query = self._owned(query, org, user)
        return (await self._session.execute(query)).scalar_one_or_none()

    async def get_meta(
        self, document_id: uuid.UUID, *, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> DocumentMeta | None:
        row = await self._get(document_id, organization_id, user_id)
        try:
            return None if row is None else self._meta(row)
        except UndecryptableDocumentError:
            return None

    async def get_text(
        self, document_id: uuid.UUID, *, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> ExtractedText | None:
        row = await self._get(document_id, organization_id, user_id, body=True)
        if row is None:
            return None
        try:
            text = self._decrypt(row.text_enc)
        except UndecryptableDocumentError:
            return None
        return ExtractedText(
            text=text,
            pages=tuple(PageSpan(*span) for span in row.pages),
            text_sha256=row.text_sha256,
            source_sha256=row.source_sha256,
        )

    async def get_owned_for_share(
        self, document_id: uuid.UUID, *, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> tuple[UploadedDocument, ExtractedText] | None:
        """Lock an owner's non-expired document ``FOR SHARE`` and decrypt its text."""
        query = select(UploadedDocument).where(
            UploadedDocument.id == document_id,
            UploadedDocument.expires_at > datetime.now(UTC),
        )
        query = self._owned(query, organization_id, user_id)
        if self._session.get_bind().dialect.name == "postgresql":
            query = query.with_for_update(read=True)
        row = (await self._session.execute(query)).scalar_one_or_none()
        if row is None:
            return None
        # Re-check expiry after acquiring FOR SHARE: the query bound its
        # timestamp before blocking, so a delayed attach could otherwise resume
        # after the retention clear committed and attach to an expired upload.
        expires_at = (
            row.expires_at
            if row.expires_at.tzinfo
            else row.expires_at.replace(tzinfo=UTC)
        )
        if expires_at <= datetime.now(UTC):
            return None
        try:
            body = self._decrypt(row.text_enc)
        except UndecryptableDocumentError:
            return None
        return row, ExtractedText(
            text=body,
            pages=tuple(PageSpan(*span) for span in row.pages),
            text_sha256=row.text_sha256,
            source_sha256=row.source_sha256,
        )

    async def get_text_for_evidence(
        self,
        document_id: uuid.UUID,
        *,
        organization_id: uuid.UUID | str,
        include_pages: bool = False,
    ) -> ExtractedText | None:
        """Read and decrypt a live document's text at organization scope for evidence."""
        normalized_org = normalize_organization_id(organization_id)
        query = select(UploadedDocument).where(
            UploadedDocument.id == document_id,
            UploadedDocument.organization_id == normalized_org,
            UploadedDocument.expires_at > datetime.now(UTC),
        )
        if not include_pages:
            query = query.options(defer(UploadedDocument.pages))
        row = (await self._session.execute(query)).scalar_one_or_none()
        if row is None:
            return None
        try:
            body = await asyncio.to_thread(self._decrypt, row.text_enc)
        except UndecryptableDocumentError:
            return None
        pages = tuple(PageSpan(*span) for span in row.pages) if include_pages else ()
        return ExtractedText(
            text=body,
            pages=pages,
            text_sha256=row.text_sha256,
            source_sha256=row.source_sha256,
        )

    async def live_document_ids(
        self, document_ids: Sequence[uuid.UUID], *, organization_id: uuid.UUID | str
    ) -> set[uuid.UUID]:
        """Return the subset of ``document_ids`` that exist and are not expired."""
        normalized_org = normalize_organization_id(organization_id)
        unique_ids = list(dict.fromkeys(document_ids))
        if not unique_ids:
            return set()
        query = select(UploadedDocument.id).where(
            UploadedDocument.organization_id == normalized_org,
            UploadedDocument.id.in_(unique_ids),
            UploadedDocument.expires_at > datetime.now(UTC),
        )
        return set((await self._session.execute(query)).scalars().all())

    async def list_recent(
        self, *, organization_id: uuid.UUID, user_id: uuid.UUID, limit: int = MAX_LIST
    ) -> list[DocumentMeta]:
        query = self._owned(
            select(UploadedDocument)
            .where(UploadedDocument.expires_at > datetime.now(UTC))
            .options(*_BODY_COLUMNS)
            .order_by(UploadedDocument.created_at.desc())
            .limit(max(1, min(limit, MAX_LIST))),
            organization_id,
            user_id,
        )
        metas: list[DocumentMeta] = []
        for row in (await self._session.execute(query)).scalars():
            try:
                metas.append(self._meta(row))
            except UndecryptableDocumentError:
                continue
        return metas

    async def delete_with_job_prefixes(
        self,
        document_id: uuid.UUID,
        *,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        on_fenced: AsyncHook | None = None,
    ) -> tuple[bool, tuple[str, ...]]:
        row_id = (
            await self._session.execute(
                self._owned(
                    select(UploadedDocument.id)
                    .where(
                        UploadedDocument.id == document_id,
                        UploadedDocument.expires_at > datetime.now(UTC),
                    )
                    .with_for_update(),
                    organization_id,
                    user_id,
                )
            )
        ).scalar_one_or_none()
        if row_id is None:
            return False, ()
        deleted, prefixes = await fence_and_delete_documents_with_prefixes(
            self._session,
            [row_id],
            cascade_only=False,
            on_fenced=on_fenced,
        )
        return deleted > 0, prefixes

    async def delete(
        self,
        document_id: uuid.UUID,
        *,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        on_fenced: AsyncHook | None = None,
    ) -> bool:
        deleted, _ = await self.delete_with_job_prefixes(
            document_id,
            organization_id=organization_id,
            user_id=user_id,
            on_fenced=on_fenced,
        )
        return deleted

    async def list_expired_documents(
        self, now: datetime
    ) -> list[tuple[uuid.UUID, uuid.UUID]]:
        """Return ``(id, organization_id)`` pairs for documents expired at ``now``."""
        return [
            (row[0], row[1])
            for row in (
                await self._session.execute(
                    select(UploadedDocument.id, UploadedDocument.organization_id)
                    .where(UploadedDocument.expires_at <= now)
                    .order_by(UploadedDocument.id)
                )
            ).all()
        ]

    async def purge_expired(
        self,
        now: datetime,
        *,
        document_ids: Collection[uuid.UUID] | None = None,
        on_fenced: AsyncHook | None = None,
    ) -> PurgeResult:
        """Delete expired documents across owners using the deletion-fence protocol.

        When ``document_ids`` is given, only documents in that set whose
        ``expires_at <= now`` are purged. On Postgres only the maintenance
        role's policies admit this, and only for expired rows.
        """
        expired_rows: list[tuple[uuid.UUID, uuid.UUID]]
        purged = 0
        if document_ids is not None and not document_ids:
            expired_rows = []
        else:
            query = select(UploadedDocument.id, UploadedDocument.organization_id).where(
                UploadedDocument.expires_at <= now
            )
            if document_ids is not None:
                query = query.where(UploadedDocument.id.in_(sorted(set(document_ids))))
            expired_rows = [
                (row[0], row[1])
                for row in (
                    await self._session.execute(
                        query.order_by(UploadedDocument.id).with_for_update()
                    )
                ).all()
            ]
            purged = await fence_and_delete_documents(
                self._session,
                [row[0] for row in expired_rows],
                cascade_only=(self._session.get_bind().dialect.name == "postgresql"),
                on_fenced=on_fenced,
            )
        # Audit rows outlive their check but not the documents' retention window.
        await self._session.execute(
            delete(EgressEvent).where(
                EgressEvent.created_at
                <= now - timedelta(days=settings.DOCUMENT_RETENTION_DAYS)
            )
        )
        return PurgeResult(expired_rows[:purged])


class UsageLedgerRepository:
    """Append-only usage rows that meter per-user quotas."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def reserve(
        self,
        *,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        kind: str,
        limit: int,
        units: int = 1,
    ) -> bool:
        """Insert one row unless the user already has ``limit`` in the last 24 h.

        The check comes before the insert, so a refusal writes nothing. On
        Postgres a transaction-scoped advisory lock serialises concurrent
        reservations for the same user and kind.
        """
        if self._session.get_bind().dialect.name == "postgresql":
            await self._session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:key))"),
                {"key": f"{kind}:{user_id}"},
            )
        now = datetime.now(UTC)
        used = await self._session.scalar(
            select(func.count())
            .select_from(UsageLedger)
            .where(
                UsageLedger.organization_id == organization_id,
                UsageLedger.user_id == user_id,
                UsageLedger.kind == kind,
                UsageLedger.created_at >= now - timedelta(hours=24),
            )
        )
        if (used or 0) >= limit:
            return False
        self._session.add(
            UsageLedger(
                organization_id=organization_id,
                user_id=user_id,
                kind=kind,
                units=units,
                created_at=now,
            )
        )
        await self._session.flush()
        return True
