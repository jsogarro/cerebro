"""On-demand deterministic grammar checking for uploaded documents and reports.

Computes findings on read and stores nothing. Every route is owner-scoped and
stays dark (404) when ``GRAMMAR_CHECK_URL`` is blank.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import settings
from src.core.memory_encryption import (
    DocumentEncryptionUnavailable,
    MemoryEncryption,
    document_cipher,
)
from src.middleware.tenant_context import (
    TenantContext,
    get_tenant_context,
    owner_ids,
)
from src.models.db.session import SessionDep
from src.repositories.report_repository import ReportFormatRepository, ReportRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.grammar_check import (
    ALLOWED_LANGUAGES,
    ENGINE_NAME,
    CheckResult,
    GrammarFinding,
    annotate_markdown,
    annotate_plain,
    check_text,
)

router = APIRouter(tags=["grammar"])

NO_STORE = "no-store"
GRAMMAR_PER_WORKER_CONCURRENCY = 2
_ENDPOINT_TIMEOUT_S = 30.0


class GrammarFindingOut(BaseModel):
    rule_id: str
    category: str
    issue_type: str
    severity: str
    raw_start: int
    raw_end: int
    text: str
    message: str
    replacements: list[str]
    page: int | None = None
    section: str | None = None

    @classmethod
    def of(cls, finding: GrammarFinding) -> GrammarFindingOut:
        return cls(
            rule_id=finding.rule_id,
            category=finding.category,
            issue_type=finding.issue_type,
            severity=finding.severity,
            raw_start=finding.raw_start,
            raw_end=finding.raw_end,
            text=finding.text,
            message=finding.message,
            replacements=list(finding.replacements),
            page=finding.page,
            section=finding.section,
        )


class GrammarCheckOut(BaseModel):
    engine: str
    engine_version: str | None
    language: str
    text_sha256: str
    checked_chars: int
    skipped: dict[str, int]
    dropped: dict[str, int]
    findings: list[GrammarFindingOut]

    @classmethod
    def of(
        cls,
        result: CheckResult,
        *,
        language: str,
        text_sha256: str,
    ) -> GrammarCheckOut:
        return cls(
            engine=ENGINE_NAME,
            engine_version=result.engine_version,
            language=language,
            text_sha256=text_sha256,
            checked_chars=result.checked_chars,
            skipped=dict(result.skipped),
            dropped=dict(result.dropped),
            findings=[GrammarFindingOut.of(f) for f in result.findings],
        )


def _error(code: int, name: str) -> HTTPException:
    return HTTPException(
        status_code=code,
        detail={"code": name},
        headers={"Cache-Control": NO_STORE},
    )


def _missing() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        headers={"Cache-Control": NO_STORE},
    )


def _read_file_bytes(file_path: str) -> bytes:
    with open(file_path, "rb") as handle:
        return handle.read()


def _decode_markdown(raw_bytes: bytes, encoding: str | None) -> str:
    codec = (encoding or "").strip()
    if not codec or codec.lower() == "binary":
        return raw_bytes.decode("utf-8", errors="replace")
    try:
        return raw_bytes.decode(codec, errors="replace")
    except LookupError:
        return raw_bytes.decode("utf-8", errors="replace")


def _require_enabled(
    response: Response,
    _: TenantContext = Depends(get_tenant_context),
) -> None:
    if not settings.GRAMMAR_CHECK_URL.strip():
        raise _missing()
    response.headers["Cache-Control"] = NO_STORE


def _validate_language(language: str) -> str:
    if language not in ALLOWED_LANGUAGES:
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "unsupported_language")
    return language


def _cipher() -> MemoryEncryption:
    try:
        return document_cipher()
    except DocumentEncryptionUnavailable:
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE, "document_storage_unavailable"
        ) from None


def _semaphore(request: Request) -> asyncio.Semaphore:
    sem = getattr(request.app.state, "grammar_semaphore", None)
    if not isinstance(sem, asyncio.Semaphore):
        sem = asyncio.Semaphore(GRAMMAR_PER_WORKER_CONCURRENCY)
        request.app.state.grammar_semaphore = sem
    return sem


async def _run_checked(
    request: Request,
    *,
    text: str,
    annotate: Any,
    language: str,
    text_sha256: str,
    page_of: Any = None,
) -> GrammarCheckOut:
    if len(text) > settings.GRAMMAR_MAX_CHARS:
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "too_long")

    sem = _semaphore(request)
    if sem.locked():
        raise _error(status.HTTP_429_TOO_MANY_REQUESTS, "grammar_busy")

    async with sem:
        result = await check_text(
            text,
            annotate,
            language,
            timeout_s=_ENDPOINT_TIMEOUT_S,
            page_of=page_of,
        )

    if result.status == "disabled":
        raise _missing()
    if result.status != "checked":
        if result.reason == "too_long":
            raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "too_long")
        raise _error(status.HTTP_503_SERVICE_UNAVAILABLE, "grammar_checker_unavailable")

    return GrammarCheckOut.of(result, language=language, text_sha256=text_sha256)


@router.get(
    "/documents/{document_id}/grammar",
    response_model=GrammarCheckOut,
    dependencies=[Depends(_require_enabled)],
)
async def check_document_grammar(
    document_id: uuid.UUID,
    request: Request,
    language: str = Query(default="en-US"),
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> GrammarCheckOut:
    _validate_language(language)
    ids = owner_ids(tenant)
    extracted = await UploadedDocumentRepository(session, _cipher()).get_text(
        document_id,
        organization_id=ids.organization_id,
        user_id=ids.user_id,
    )
    # Release the read-only transaction before external LanguageTool HTTP I/O
    # so no pooled DB connection stays idle-in-transaction.
    await session.rollback()
    if extracted is None:
        raise _missing()

    return await _run_checked(
        request,
        text=extracted.text,
        annotate=annotate_plain,
        language=language,
        text_sha256=extracted.text_sha256,
        page_of=extracted.page_of if extracted.pages else None,
    )


@router.get(
    "/reports/{report_id}/grammar",
    response_model=GrammarCheckOut,
    dependencies=[Depends(_require_enabled)],
)
async def check_report_grammar(
    report_id: uuid.UUID,
    request: Request,
    language: str = Query(default="en-US"),
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> GrammarCheckOut:
    _validate_language(language)
    ids = owner_ids(tenant)
    fmt = await ReportFormatRepository(session).get_by_report_and_format(
        report_id,
        "markdown",
        organization_id=ids.organization_id,
        user_id=ids.user_id,
    )
    if fmt is None:
        report_exists = await ReportRepository(session).exists(
            id=report_id,
            filters={"user_id": ids.user_id},
            organization_id=ids.organization_id,
        )
        await session.rollback()
        if not report_exists:
            raise _missing()
        raise _error(status.HTTP_409_CONFLICT, "markdown_format_missing")

    # Copy plain fields before ending the transaction so rollback expiration
    # cannot trigger lazy loads and no DB connection is held across disk/HTTP I/O.
    content_binary = fmt.content_binary
    content_text = fmt.content_text
    file_path = fmt.file_path
    encoding = fmt.encoding
    await session.rollback()

    if content_binary:
        markdown_text = _decode_markdown(content_binary, encoding)
    elif content_text:
        markdown_text = content_text
    elif file_path:
        try:
            raw_bytes = await asyncio.to_thread(_read_file_bytes, file_path)
        except OSError:
            raise _error(status.HTTP_409_CONFLICT, "markdown_format_missing") from None
        markdown_text = _decode_markdown(raw_bytes, encoding)
    else:
        raise _error(status.HTTP_409_CONFLICT, "markdown_format_missing")

    text_sha256 = hashlib.sha256(markdown_text.encode("utf-8")).hexdigest()
    return await _run_checked(
        request,
        text=markdown_text,
        annotate=annotate_markdown,
        language=language,
        text_sha256=text_sha256,
    )
