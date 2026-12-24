"""Tenant-scoped read service for run evidence metadata."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import quote, quote_plus, unquote, unquote_plus, urlsplit

from pydantic import BaseModel
from sqlalchemy.engine.url import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.acquisition.resolution import resolve_redacted_excerpt
from src.core.acquisition.service import SourceAcquisitionService
from src.core.acquisition.snapshots import (
    UPLOADED_DOCUMENT_URI_PREFIX,
    FilesystemSnapshotStore,
)
from src.core.acquisition.sources import SourceType
from src.core.claims.run_citations import evidence_from_row
from src.core.config import settings
from src.core.contracts import ArtifactStatus
from src.core.contracts.redaction import (
    MIN_REDACTABLE_SECRET_LENGTH,
    snapshot_digest,
)
from src.core.memory_encryption import DocumentEncryptionUnavailable
from src.core.tools.secrets import MappingSecretProvider
from src.models.db.artifact import AgentArtifact
from src.models.db.evidence import AgentEvidence
from src.models.db.session import tenant_session
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.tenant_scope import (
    get_run_organization_id,
    normalize_organization_id,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository

DEFAULT_EVIDENCE_LIMIT: Final[int] = 100
MAX_EVIDENCE_LIMIT: Final[int] = 500
MAX_EXCERPT_CHARS: Final[int] = 4096
MAX_SNAPSHOT_BYTES: Final[int] = 10 * 1024 * 1024

logger = logging.getLogger(__name__)

_SECRET_SETTING_NAMES: Final[tuple[str, ...]] = (
    "SECRET_KEY",
    "JWT_SECRET_KEY",
    "DOCUMENT_ENCRYPTION_KEY",
    "MEMORY_ENCRYPTION_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "TAVILY_API_KEY",
    "PERPLEXITY_API_KEY",
    "OPENALEX_API_KEY",
    "LANGFUSE_SECRET_KEY",
)

_COMMA_DELIMITED_SECRET_SETTINGS: Final[frozenset[str]] = frozenset(
    {"DOCUMENT_ENCRYPTION_KEY", "MEMORY_ENCRYPTION_KEY"}
)

_URL_PASSWORD_SETTING_NAMES: Final[tuple[str, ...]] = (
    "DATABASE_URL",
    "MAINTENANCE_DATABASE_URL",
    "EVAL_RUN_DATABASE_URL",
    "REDIS_URL",
)


class RunNotFoundError(LookupError):
    """Raised when a run does not exist or belongs to another organization."""


class EvidenceNotFoundError(LookupError):
    """Raised when an evidence item does not exist in the caller's run."""


class InvalidEvidenceCursorError(ValueError):
    """Raised when a pagination cursor cannot be decoded into (acquired_at, id)."""


class RunEvidenceItem(BaseModel):
    """Metadata-only view of one persisted evidence row (no snapshot body)."""

    evidence_id: str
    source_type: str
    source_uri: str
    locator: str
    content_sha256: str
    trust: str
    acquired_at: str
    source_status: Literal["available", "source_purged"] = "available"


class RunEvidenceExcerpt(BaseModel):
    """Digest-verified excerpt resolved from the evidence row's stored snapshot."""

    evidence_id: str
    run_id: str
    locator: str
    content_sha256: str
    availability: Literal["available", "unavailable"]
    excerpt: str | None = None


class RunEvidencePage(BaseModel):
    """One keyset-paginated slice of a run's evidence metadata."""

    run_id: str
    items: list[RunEvidenceItem]
    next_cursor: str | None = None
    has_more: bool = False


def _encode_cursor(acquired_at: datetime, row_id: uuid.UUID) -> str:
    payload = json.dumps(
        {"acquired_at": acquired_at.isoformat(), "id": str(row_id)},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("cursor payload must be a JSON object")
        acquired_at = datetime.fromisoformat(str(data["acquired_at"]))
        row_id = uuid.UUID(str(data["id"]))
        return acquired_at, row_id
    except (ValueError, KeyError, TypeError) as exc:
        raise InvalidEvidenceCursorError("Invalid evidence pagination cursor") from exc


def _upload_document_id(
    row: AgentEvidence, artifact: AgentArtifact | None
) -> tuple[bool, uuid.UUID | None]:
    uri: str | None = None
    if artifact is not None and artifact.storage_uri.startswith(
        UPLOADED_DOCUMENT_URI_PREFIX
    ):
        uri = artifact.storage_uri
    elif row.source_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX):
        uri = row.source_uri
    elif row.source_type != SourceType.UPLOADED_DOCUMENT.value:
        return False, None

    if uri is None:
        return True, None
    try:
        return True, uuid.UUID(uri.removeprefix(UPLOADED_DOCUMENT_URI_PREFIX))
    except ValueError:
        return True, None


async def _source_statuses(
    session: AsyncSession,
    page_rows: list[AgentEvidence],
    *,
    organization_id: uuid.UUID,
) -> list[Literal["available", "source_purged"]]:
    if not page_rows:
        return []
    artifacts_by_id = await ArtifactRepository(session).get_artifacts_by_ids(
        [row.snapshot_artifact_id for row in page_rows],
        organization_id=organization_id,
    )
    upload_info: list[tuple[bool, AgentArtifact | None, uuid.UUID | None]] = []
    candidate_doc_ids: list[uuid.UUID] = []
    for row in page_rows:
        artifact = artifacts_by_id.get(row.snapshot_artifact_id)
        is_upload, doc_id = _upload_document_id(row, artifact)
        upload_info.append((is_upload, artifact, doc_id))
        if (
            is_upload
            and artifact is not None
            and artifact.status != ArtifactStatus.INVALIDATED.value
            and doc_id is not None
        ):
            candidate_doc_ids.append(doc_id)

    live_ids = (
        await UploadedDocumentRepository(session, None).live_document_ids(
            candidate_doc_ids, organization_id=organization_id
        )
        if candidate_doc_ids
        else set()
    )

    statuses: list[Literal["available", "source_purged"]] = []
    for is_upload, artifact, doc_id in upload_info:
        if not is_upload or (
            artifact is not None
            and artifact.status != ArtifactStatus.INVALIDATED.value
            and doc_id is not None
            and doc_id in live_ids
        ):
            statuses.append("available")
        else:
            statuses.append("source_purged")
    return statuses


async def list_run_evidence(
    session: AsyncSession,
    run_id: str,
    *,
    organization_id: str,
    cursor: str | None = None,
    limit: int = DEFAULT_EVIDENCE_LIMIT,
) -> RunEvidencePage:
    """Return metadata-only evidence rows for ``run_id`` within ``organization_id``."""
    normalized_org = normalize_organization_id(organization_id)
    if limit < 1 or limit > MAX_EVIDENCE_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_EVIDENCE_LIMIT}")

    after = _decode_cursor(cursor) if cursor is not None else None

    run_org = await get_run_organization_id(session, run_id)
    if run_org is None or run_org != normalized_org:
        raise RunNotFoundError("Run not found")

    rows = await EvidenceRepository(session).list_evidence_page_for_run(
        run_id,
        organization_id=normalized_org,
        after=after,
        limit=limit,
    )
    has_more = len(rows) > limit
    page_rows = rows[:limit]
    next_cursor = (
        _encode_cursor(page_rows[-1].acquired_at, page_rows[-1].id)
        if has_more and page_rows
        else None
    )
    statuses = await _source_statuses(
        session, page_rows, organization_id=normalized_org
    )
    items = [
        RunEvidenceItem(
            evidence_id=row.evidence_id,
            source_type=row.source_type,
            source_uri=row.source_uri,
            locator=row.locator,
            content_sha256=row.content_sha256,
            trust=row.trust,
            acquired_at=row.acquired_at.isoformat(),
            source_status=source_status,
        )
        for row, source_status in zip(page_rows, statuses, strict=True)
    ]
    return RunEvidencePage(
        run_id=run_id,
        items=items,
        next_cursor=next_cursor,
        has_more=has_more,
    )


async def list_run_evidence_with_factory(
    session_factory: Callable[[], Any],
    run_id: str,
    *,
    organization_id: str,
    cursor: str | None = None,
    limit: int = DEFAULT_EVIDENCE_LIMIT,
) -> RunEvidencePage:
    """Open a tenant-scoped session and list evidence metadata for ``run_id``."""
    normalized_org = normalize_organization_id(organization_id)
    async with tenant_session(session_factory, normalized_org) as session:
        return await list_run_evidence(
            session,
            run_id,
            organization_id=str(normalized_org),
            cursor=cursor,
            limit=limit,
        )


def _add_password_variants(
    candidates: dict[str, None], decoded: str, *, include_plus: bool = False
) -> None:
    if not decoded:
        return
    candidates[decoded] = None
    candidates[quote(decoded, safe="")] = None
    candidates[quote(decoded, safe=" +")] = None
    if include_plus:
        candidates[quote_plus(decoded, safe="")] = None


def _raw_sqlalchemy_password(raw_url: str, decoded_password: str) -> str | None:
    if "://" not in raw_url:
        return None
    after_scheme = raw_url.split("://", 1)[1]
    colon = after_scheme.find(":")
    slash = after_scheme.find("/")
    if colon == -1 or (slash != -1 and colon > slash):
        return None
    candidate, sep, _ = after_scheme[colon + 1 :].partition("@")
    if not sep:
        return None
    return candidate if unquote(candidate) == decoded_password else None


def _raw_sqlalchemy_query(
    raw_url: str, *, has_userinfo: bool, has_password: bool
) -> str:
    if "://" not in raw_url:
        return ""
    remainder = raw_url.split("://", 1)[1]
    if has_password:
        colon = remainder.find(":")
        if colon != -1:
            remainder = remainder[colon + 1 :].partition("@")[2]
    elif has_userinfo:
        delims = [i for i in (remainder.find("/"), remainder.find("?")) if i != -1]
        authority = remainder[: min(delims)] if delims else remainder
        at_index = authority.rfind("@")
        if at_index != -1:
            remainder = remainder[at_index + 1 :]
    _, sep, query = remainder.partition("?")
    return query if sep else ""


def _add_query_password_values(
    candidates: dict[str, None], query: Mapping[str, str | tuple[str, ...]]
) -> None:
    for key, value in query.items():
        if key.lower() != "password":
            continue
        items = (value,) if isinstance(value, str) else value
        for item in items:
            _add_password_variants(candidates, item, include_plus=True)


def _add_raw_query_password_candidates(
    candidates: dict[str, None], raw_query: str
) -> None:
    if not raw_query:
        return
    for pair in raw_query.split("&"):
        key, sep, raw_value = pair.partition("=")
        if not sep or not raw_value or unquote_plus(key).lower() != "password":
            continue
        candidates[raw_value] = None
        decoded = unquote(raw_value)
        decoded_plus = unquote_plus(raw_value)
        _add_password_variants(candidates, decoded, include_plus=True)
        if decoded_plus != decoded:
            _add_password_variants(candidates, decoded_plus, include_plus=True)


def _collect_sqlalchemy_url_passwords(
    candidates: dict[str, None], stripped: str
) -> None:
    try:
        sa_url = make_url(stripped)
    except (ArgumentError, ValueError):
        return
    if sa_url.password:
        _add_password_variants(candidates, sa_url.password)
        raw_pw = _raw_sqlalchemy_password(stripped, sa_url.password)
        if raw_pw:
            candidates[raw_pw] = None
    _add_query_password_values(candidates, sa_url.query)
    raw_query = _raw_sqlalchemy_query(
        stripped,
        has_userinfo=sa_url.username is not None or sa_url.password is not None,
        has_password=sa_url.password is not None,
    )
    _add_raw_query_password_candidates(candidates, raw_query)


def _url_password_candidates(raw: str) -> tuple[str, ...]:
    stripped = raw.strip()
    if not stripped:
        return ()
    candidates: dict[str, None] = {}

    _collect_sqlalchemy_url_passwords(candidates, stripped)

    try:
        split_url = urlsplit(stripped)
    except ValueError:
        split_url = None
    if split_url is not None:
        if split_url.password:
            candidates[split_url.password] = None
            _add_password_variants(candidates, unquote(split_url.password))
        _add_raw_query_password_candidates(candidates, split_url.query)

    return tuple(candidates)


def _add_setting_secrets(secrets: dict[str, str], name: str) -> None:
    comma_delimited = name in _COMMA_DELIMITED_SECRET_SETTINGS
    idx = 0
    for raw in (getattr(settings, name, None), os.getenv(name)):
        if not isinstance(raw, str):
            continue
        parts = raw.split(",") if comma_delimited else (raw,)
        for part in parts:
            candidate = part.strip()
            if len(candidate) >= MIN_REDACTABLE_SECRET_LENGTH:
                secrets[name if idx == 0 else f"{name}:{idx}"] = candidate
                idx += 1


def _add_url_password_secrets(secrets: dict[str, str], name: str) -> None:
    idx = 0
    for raw in (getattr(settings, name, None), os.getenv(name)):
        if not isinstance(raw, str):
            continue
        for candidate in _url_password_candidates(raw):
            if candidate.strip() and len(candidate) >= MIN_REDACTABLE_SECRET_LENGTH:
                key = f"{name}:password" if idx == 0 else f"{name}:password:{idx}"
                secrets[key] = candidate
                idx += 1


def _configured_secrets() -> dict[str, str]:
    secrets: dict[str, str] = {}
    for name in _SECRET_SETTING_NAMES:
        _add_setting_secrets(secrets, name)
    for name in _URL_PASSWORD_SETTING_NAMES:
        _add_url_password_secrets(secrets, name)
    return secrets


def _read_redacted_excerpt(
    store: FilesystemSnapshotStore,
    storage_uri: str,
    expected_sha256: str,
    locator: str,
    known_secret_values: frozenset[str],
) -> str | None:
    raw = store.get(storage_uri, max_bytes=MAX_SNAPSHOT_BYTES)
    if snapshot_digest(raw) != expected_sha256:
        return None
    text = resolve_redacted_excerpt(
        locator, raw, known_secret_values=known_secret_values
    )
    return text[:MAX_EXCERPT_CHARS]


async def read_run_evidence_excerpt(
    session: AsyncSession,
    run_id: str,
    evidence_id: str,
    *,
    organization_id: str,
    snapshot_root: Path | None = None,
) -> RunEvidenceExcerpt:
    """Resolve one tenant-scoped evidence excerpt through the digest-checked snapshot store."""
    normalized_org = normalize_organization_id(organization_id)
    run_org = await get_run_organization_id(session, run_id)
    if run_org is None or run_org != normalized_org:
        raise RunNotFoundError("Run not found")

    evidence_repo = EvidenceRepository(session)
    evidence = await evidence_repo.get_evidence(
        evidence_id, organization_id=normalized_org
    )
    if evidence is None or evidence.run_id != run_id:
        raise EvidenceNotFoundError("Evidence not found")

    artifact_repo = ArtifactRepository(session)
    snapshot = await artifact_repo.get_artifact(
        evidence.snapshot_artifact_id, organization_id=normalized_org
    )
    excerpt: str | None = None
    if (
        snapshot is not None
        and snapshot.run_id == run_id
        and snapshot.content_sha256 == evidence.content_sha256
        and snapshot.status != ArtifactStatus.INVALIDATED.value
        and snapshot.storage_uri
    ):
        store = FilesystemSnapshotStore(
            root=snapshot_root or Path(settings.SOURCE_SNAPSHOT_DIR)
        )
        secrets = _configured_secrets()
        try:
            if snapshot.storage_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX):
                acquisition = SourceAcquisitionService(
                    boundary=None,
                    store=store,
                    artifacts=artifact_repo,
                    evidence=evidence_repo,
                    secret_provider=MappingSecretProvider(secrets),
                    clock=lambda: datetime.now(UTC),
                )
                resolved = await acquisition.read_excerpt(
                    evidence_from_row(evidence),
                    organization_id=str(normalized_org),
                )
                excerpt = resolved[:MAX_EXCERPT_CHARS]
            else:
                excerpt = await asyncio.to_thread(
                    _read_redacted_excerpt,
                    store,
                    snapshot.storage_uri,
                    evidence.content_sha256,
                    evidence.locator,
                    frozenset(secrets.values()),
                )
        except (OSError, LookupError, ValueError, DocumentEncryptionUnavailable) as exc:
            logger.warning(
                "Evidence excerpt unavailable",
                extra={"evidence_id": evidence_id, "error_type": type(exc).__name__},
            )
            excerpt = None

    return RunEvidenceExcerpt(
        evidence_id=evidence.evidence_id,
        run_id=evidence.run_id,
        locator=evidence.locator,
        content_sha256=evidence.content_sha256,
        availability="available" if excerpt is not None else "unavailable",
        excerpt=excerpt,
    )


__all__ = [
    "DEFAULT_EVIDENCE_LIMIT",
    "MAX_EVIDENCE_LIMIT",
    "MAX_EXCERPT_CHARS",
    "MAX_SNAPSHOT_BYTES",
    "EvidenceNotFoundError",
    "InvalidEvidenceCursorError",
    "RunEvidenceExcerpt",
    "RunEvidenceItem",
    "RunEvidencePage",
    "RunNotFoundError",
    "list_run_evidence",
    "list_run_evidence_with_factory",
    "read_run_evidence_excerpt",
]
