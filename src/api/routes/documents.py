"""Upload, list, read and delete the caller's own documents.

No route returns document text. Every read is scoped to the caller's
organization and user; a miss is always 404.
"""

import asyncio
import json
import uuid
from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Message
from structlog import get_logger

from src.agents.comparative_analysis_agent import ComparativeAnalysisAgent
from src.agents.integrations.mcp_integration import MCPIntegration
from src.core.acquisition.tabular import (
    TabularExtractionError,
    extract_tabular_from_document,
)
from src.core.config import settings
from src.core.library.ingestion import ingest_document
from src.core.memory_encryption import MemoryEncryption
from src.mcp.tools.statistics_tool import (
    CORRELATION_DISCLAIMER,
    MAX_CORRELATION_COLUMNS,
    MIN_CORRELATION_N,
)
from src.middleware.tenant_context import (
    TenantContext,
    get_tenant_context,
    owner_ids,
    set_postgres_tenant_context,
)
from src.models.db.session import SessionDep, get_session_factory
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.uploaded_document_repository import (
    DocumentMeta,
    UploadedDocumentRepository,
    UsageLedgerRepository,
)
from src.services.document_evidence_service import (
    AttachedDocumentEvidence,
    DocumentEvidenceError,
    attach_document_as_evidence,
)
from src.services.document_ingestion import (
    DocumentEncryptionUnavailable,
    DocumentIngestionError,
    document_cipher,
    extract_upload,
    store_document,
)
from src.services.document_jobs import cancel_all

router = APIRouter(prefix="/documents", tags=["documents"])
logger = get_logger()

_NO_STORE = "no-store"
_BODY_SLACK = 64 * 1024
_MAX_AUTHORS_FIELD = 4 * 1024
_STATUS_BY_CODE = {
    "too_large": status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
    "unsupported_type": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    "type_mismatch": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    "extraction_busy": status.HTTP_503_SERVICE_UNAVAILABLE,
}
_EVIDENCE_STATUS_BY_CODE = {
    "run_not_accepting_evidence": status.HTTP_409_CONFLICT,
    "invalid_locator": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "unresolvable_locator": status.HTTP_422_UNPROCESSABLE_CONTENT,
}


class DocumentOut(BaseModel):
    id: uuid.UUID
    filename: str
    media_type: str
    char_count: int
    page_count: int | None
    text_sha256: str
    invisible_chars_removed: int
    expires_at: str

    @classmethod
    def of(cls, meta: DocumentMeta) -> "DocumentOut":
        return cls(
            id=meta.id,
            filename=meta.filename,
            media_type=meta.media_type,
            char_count=meta.char_count,
            page_count=meta.page_count,
            text_sha256=meta.text_sha256,
            invisible_chars_removed=meta.invisible_chars_removed,
            expires_at=meta.expires_at.isoformat(),
        )


class AttachDocumentEvidenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1, max_length=255)
    task_id: str | None = Field(default=None, min_length=1, max_length=255)
    locator: str | None = Field(default=None, min_length=1)


class AttachDocumentEvidenceOut(BaseModel):
    evidence_id: str
    run_id: str
    task_id: str
    snapshot_artifact_id: str
    document_id: uuid.UUID
    source_type: str
    source_uri: str
    content_sha256: str
    locator: str
    trust: str
    source_status: Literal["available", "source_purged"]
    acquired_at: str

    @classmethod
    def of(cls, attached: AttachedDocumentEvidence) -> "AttachDocumentEvidenceOut":
        return cls(
            evidence_id=attached.evidence_id,
            run_id=attached.run_id,
            task_id=attached.task_id,
            snapshot_artifact_id=attached.snapshot_artifact_id,
            document_id=attached.document_id,
            source_type=attached.source_type,
            source_uri=attached.source_uri,
            content_sha256=attached.content_sha256,
            locator=attached.locator,
            trust=attached.trust,
            source_status=attached.source_status,
            acquired_at=attached.acquired_at.isoformat(),
        )


def _error(code: int, name: str, *, no_store: bool = False) -> HTTPException:
    headers = {"Cache-Control": _NO_STORE} if no_store else None
    return HTTPException(status_code=code, detail={"code": name}, headers=headers)


def _require_enabled() -> None:
    if not settings.DOCUMENT_UPLOADS_ENABLED:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)


def _require_retention(request: Request) -> None:
    """Refuse to store what nothing is going to expire."""
    if not getattr(request.app.state, "document_purge_active", True):
        raise _error(status.HTTP_503_SERVICE_UNAVAILABLE, "retention_unavailable")


def _cipher() -> MemoryEncryption:
    try:
        return document_cipher()
    except DocumentEncryptionUnavailable:
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE, "document_storage_unavailable"
        ) from None


def _repository(session: AsyncSession) -> UploadedDocumentRepository:
    return UploadedDocumentRepository(session, _cipher())


def _check_content_length(request: Request) -> None:
    header = request.headers.get("content-length")
    if header is None or not header.isdigit():
        raise _error(status.HTTP_411_LENGTH_REQUIRED, "length_required")
    if int(header) > settings.DOCUMENT_MAX_BYTES + _BODY_SLACK:
        raise _error(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "too_large")


def _bounded(request: Request) -> Request:
    """A request whose body stops at the limit, whatever the headers claimed."""
    limit = settings.DOCUMENT_MAX_BYTES + _BODY_SLACK
    received = 0

    async def receive() -> Message:
        nonlocal received
        message = await request._receive()
        received += len(message.get("body", b""))
        if received > limit:
            raise _error(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "too_large")
        return message

    return Request(request.scope, receive)


def _parse_authors(raw: object) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, str) or len(raw) > _MAX_AUTHORS_FIELD:
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_authors")
    try:
        authors = json.loads(raw)
    except ValueError:
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_authors") from None
    if (
        not isinstance(authors, list)
        or len(authors) > 20
        or not all(isinstance(a, str) and len(a) <= 100 for a in authors)
    ):
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_authors")
    return authors


def get_upload_library_session_factory() -> Callable[[], AsyncSession] | None:
    """Return the durable session factory when initialized, else ``None``."""
    try:
        return get_session_factory()
    except RuntimeError:
        return None


async def _run_upload_library_ingestion(
    document_id: uuid.UUID,
    *,
    organization_id: uuid.UUID,
    session_factory: Callable[[], AsyncSession],
) -> None:
    try:
        await ingest_document(
            document_id,
            organization_id=organization_id,
            session_factory=session_factory,
        )
    except asyncio.CancelledError:
        raise
    except (SQLAlchemyError, OSError, DocumentEncryptionUnavailable) as exc:
        logger.warning(
            "library_upload_background_ingest_failed",
            document_id=str(document_id),
            error_type=type(exc).__name__,
        )


def _schedule_upload_library_ingestion(
    request: Request,
    *,
    document_id: uuid.UUID,
    organization_id: uuid.UUID,
    session_factory: Callable[[], AsyncSession] | None,
) -> None:
    if session_factory is None:
        return
    jobs = getattr(request.app.state, "document_jobs", None)
    if not isinstance(jobs, set):
        return
    task = asyncio.create_task(
        _run_upload_library_ingestion(
            document_id,
            organization_id=organization_id,
            session_factory=session_factory,
        ),
        name=f"library-ingest:{document_id}",
    )
    jobs.add(task)
    task.add_done_callback(jobs.discard)


_LibrarySessionFactoryDep = Depends(get_upload_library_session_factory)


@router.post("", status_code=status.HTTP_201_CREATED, response_model=DocumentOut)
async def upload_document(
    request: Request,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
    library_session_factory: Callable[[], AsyncSession] | None = (
        _LibrarySessionFactoryDep
    ),
) -> DocumentOut:
    _require_enabled()
    _require_retention(request)
    _check_content_length(request)
    ids = owner_ids(tenant)
    repository = _repository(session)

    reserved = await UsageLedgerRepository(session).reserve(
        organization_id=ids.organization_id,
        user_id=ids.user_id,
        kind="upload",
        limit=settings.DOCUMENT_UPLOADS_PER_DAY,
    )
    # Committed before the body is parsed, so a failed extraction still counts.
    await session.commit()
    if not reserved:
        raise _error(status.HTTP_429_TOO_MANY_REQUESTS, "upload_quota_exceeded")

    try:
        form = await _bounded(request).form(max_files=1, max_fields=3)
    except StarletteHTTPException as error:
        if isinstance(error.detail, dict):
            raise
        raise _error(error.status_code, "invalid_multipart") from None
    try:
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "file_required")
        authors = _parse_authors(form.get("declared_authors"))
        raw = await upload.read(settings.DOCUMENT_MAX_BYTES + 1)
        try:
            # No pooled connection is held while the body is parsed or the
            # extraction child runs; the session reopens only to store.
            prepared = await extract_upload(
                raw,
                upload.content_type or "",
                upload.filename or "document",
                authors,
            )
        except DocumentIngestionError as error:
            raise _error(
                _STATUS_BY_CODE.get(error.code, status.HTTP_422_UNPROCESSABLE_CONTENT),
                error.code,
            ) from None
    finally:
        await form.close()

    await set_postgres_tenant_context(session, str(ids.organization_id))
    row = await store_document(
        session,
        prepared,
        organization_id=ids.organization_id,
        user_id=ids.user_id,
    )
    meta = await repository.get_meta(
        row.id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if meta is None:
        raise _error(status.HTTP_500_INTERNAL_SERVER_ERROR, "document_missing")
    commit = asyncio.ensure_future(session.commit())
    commit.add_done_callback(
        lambda done: (
            None
            if done.cancelled() or done.exception()
            else _schedule_upload_library_ingestion(
                request,
                document_id=row.id,
                organization_id=ids.organization_id,
                session_factory=library_session_factory,
            )
        )
    )
    await asyncio.shield(commit)
    return DocumentOut.of(meta)


@router.get("", response_model=list[DocumentOut])
async def list_documents(
    limit: Annotated[int, Query(ge=1, le=50)] = 50,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> list[DocumentOut]:
    _require_enabled()
    ids = owner_ids(tenant)
    rows = await _repository(session).list_recent(
        organization_id=ids.organization_id, user_id=ids.user_id, limit=limit
    )
    return [DocumentOut.of(meta) for meta in rows]


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: uuid.UUID,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> DocumentOut:
    _require_enabled()
    ids = owner_ids(tenant)
    meta = await _repository(session).get_meta(
        document_id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if meta is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return DocumentOut.of(meta)


@router.post(
    "/{document_id}/evidence",
    status_code=status.HTTP_201_CREATED,
    response_model=AttachDocumentEvidenceOut,
)
async def attach_document_evidence(
    document_id: uuid.UUID,
    payload: AttachDocumentEvidenceRequest,
    request: Request,
    response: Response,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> AttachDocumentEvidenceOut:
    try:
        _require_enabled()
        _require_retention(request)
        cipher = _cipher()
        ids = owner_ids(tenant)
    except HTTPException as exc:
        headers = {**(exc.headers or {}), "Cache-Control": _NO_STORE}
        raise HTTPException(
            status_code=exc.status_code, detail=exc.detail, headers=headers
        ) from None
    try:
        attached = await attach_document_as_evidence(
            session,
            cipher=cipher,
            organization_id=ids.organization_id,
            user_id=ids.user_id,
            document_id=document_id,
            run_id=payload.run_id,
            task_id=payload.task_id,
            locator=payload.locator,
        )
    except DocumentEvidenceError as error:
        status_code = _EVIDENCE_STATUS_BY_CODE.get(error.code)
        if status_code is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                headers={"Cache-Control": _NO_STORE},
            ) from None
        raise _error(status_code, error.code, no_store=True) from None

    await session.commit()
    response.headers["Cache-Control"] = _NO_STORE
    response.status_code = (
        status.HTTP_201_CREATED if attached.created else status.HTTP_200_OK
    )
    return AttachDocumentEvidenceOut.of(attached)


class TabularCorrelationRequest(BaseModel):
    columns: list[str] | None = None
    method: Literal["spearman", "pearson"] = "spearman"
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    table_index: int = Field(default=0, ge=0)


class CorrelationPairOut(BaseModel):
    x_column: str
    y_column: str
    n: int
    excluded_pairs: int
    method: Literal["spearman", "pearson"]
    r: float
    p_value: float
    p_adjusted: float
    ci_low: float
    ci_high: float
    confidence_level: float
    ci_method: str
    alpha: float
    significant: bool
    disclaimer: str
    interpretation: str


class TabularCorrelationOut(BaseModel):
    document_id: uuid.UUID
    source_format: Literal["csv", "pdf_table"]
    method: Literal["spearman", "pearson"]
    correction: str
    alpha: float
    confidence_level: float
    min_n: int
    pair_count: int
    disclaimer: str
    dataset: dict[str, Any]
    pairs: list[CorrelationPairOut]
    narrative: str


@router.post("/{document_id}/correlations", response_model=TabularCorrelationOut)
async def correlate_document_table(
    document_id: uuid.UUID,
    body: TabularCorrelationRequest,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> TabularCorrelationOut:
    _require_enabled()
    ids = owner_ids(tenant)
    repository = _repository(session)
    meta = await repository.get_meta(
        document_id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if meta is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    extracted = await repository.get_text(
        document_id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if extracted is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    # Release the pooled DB connection before CPU-bound parsing and correlation.
    await session.rollback()

    if body.columns is not None:
        if len(set(body.columns)) != len(body.columns):
            raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_columns")
        if len(body.columns) > MAX_CORRELATION_COLUMNS:
            raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "too_many_columns")

    try:
        datasets = await asyncio.to_thread(
            extract_tabular_from_document, extracted.text, meta.media_type
        )
    except TabularExtractionError as error:
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, error.code) from None

    if not datasets or body.table_index >= len(datasets):
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "no_tabular_data")

    dataset = datasets[body.table_index]
    selected_cols = (
        list(body.columns)
        if body.columns is not None
        else list(dataset.numeric_series.keys())
    )
    if body.columns is not None:
        unknown = [c for c in selected_cols if c not in dataset.numeric_series]
        if unknown:
            raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_columns")
    if len(selected_cols) < 2:
        raise _error(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "insufficient_numeric_columns"
        )
    if len(selected_cols) > MAX_CORRELATION_COLUMNS:
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "too_many_columns")

    agent = ComparativeAnalysisAgent(
        config={"mcp_integration": MCPIntegration(enable_fallback=False)}
    )
    try:
        analysis = await agent.analyze_tabular_correlation(
            dataset,
            columns=selected_cols,
            method=body.method,
            alpha=body.alpha,
            confidence_level=body.confidence_level,
        )
    except ValueError as error:
        msg = str(error).lower()
        code = (
            "constant_series"
            if "constant" in msg
            else "too_many_columns"
            if "at most" in msg
            else "invalid_columns"
            if "duplicate" in msg
            else "insufficient_sample_size"
            if "paired observations" in msg
            else "correlation_failed"
        )
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, code) from None

    return TabularCorrelationOut(
        document_id=document_id,
        source_format=dataset.source_format,
        method=analysis["method"],
        correction=analysis["correction"],
        alpha=analysis["alpha"],
        confidence_level=analysis["confidence_level"],
        min_n=analysis.get("min_n", MIN_CORRELATION_N),
        pair_count=analysis["pair_count"],
        disclaimer=analysis.get("disclaimer", CORRELATION_DISCLAIMER),
        dataset=dataset.to_summary(),
        pairs=[CorrelationPairOut(**pair) for pair in analysis["pairs"]],
        narrative=analysis["narrative"],
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID,
    request: Request,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> Response:
    ids = owner_ids(tenant)
    deleted, names = await UploadedDocumentRepository(
        session, None
    ).delete_with_job_prefixes(
        document_id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    await ArtifactRepository(session).invalidate_upload_artifacts(
        ids.organization_id, [document_id], trigger="user_delete"
    )
    await session.commit()
    # Stop the model calls too; their quota stays spent. Only this worker's tasks are
    # visible here, as for the other deletes.
    running = {
        task
        for task in getattr(request.app.state, "document_jobs", ())
        if task.get_name().startswith(names)
    }
    await cancel_all(running)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
