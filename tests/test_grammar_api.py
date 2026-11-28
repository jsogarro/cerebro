"""API route tests for manuscript and report grammar endpoints (T5-T6)."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.main import app
from src.auth.models import TokenPayload
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.core.memory_encryption import MemoryEncryption
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.session import get_session
from src.repositories.report_repository import ReportFormatRepository, ReportRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.grammar_check import CheckResult, GrammarFinding

TOKEN = "grammar-test-token"
KEY = Fernet.generate_key().decode()
ORG_A, USER_A = uuid.uuid4(), uuid.uuid4()
ORG_B, USER_B = uuid.uuid4(), uuid.uuid4()


class _AuditLogger:
    async def log_event(self, **event: Any) -> str:
        return "audit"

    async def flush_buffer(self) -> None:
        return None


class _JWTService:
    async def validate_token(self, token: str) -> TokenPayload:
        now = datetime.now(UTC)
        return TokenPayload(
            sub=str(Caller.user),
            email="a@example.com",
            organization_id=str(Caller.org),
            jti="jti",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


class Caller:
    user = USER_A
    org = ORG_A


@pytest_asyncio.fixture(name="factory")
async def factory_fixture(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    monkeypatch.setattr(settings, "DOCUMENT_UPLOADS_ENABLED", True)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/grammar.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest_asyncio.fixture(name="client")
async def client_fixture(
    factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[httpx.AsyncClient]:
    Caller.user, Caller.org = USER_A, ORG_A

    async def override_session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session
            await session.commit()

    async def override_tenant() -> TenantContext:
        return TenantContext(user_id=str(Caller.user), organization_id=str(Caller.org))

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_tenant_context] = override_tenant
    app.dependency_overrides[get_jwt_service] = _JWTService
    missing = object()
    prev_audit = getattr(app.state, "audit_logger", missing)
    prev_sem = getattr(app.state, "grammar_semaphore", missing)
    app.state.audit_logger = _AuditLogger()
    app.state.grammar_semaphore = asyncio.Semaphore(2)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as http:
        yield http
    for dep in (get_session, get_tenant_context, get_jwt_service):
        app.dependency_overrides.pop(dep, None)
    if prev_audit is missing:
        del app.state.audit_logger
    else:
        app.state.audit_logger = prev_audit
    if prev_sem is missing:
        del app.state.grammar_semaphore
    else:
        app.state.grammar_semaphore = prev_sem


async def _seed_document(
    factory: async_sessionmaker[AsyncSession],
    text: str,
    *,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
    expired: bool = False,
) -> uuid.UUID:
    cipher = MemoryEncryption(KEY)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    extracted = ExtractedText(
        text=text,
        pages=(PageSpan(1, 0, len(text)),),
        text_sha256=digest,
        source_sha256=digest,
    )
    expires_at = datetime.now(UTC) + (
        timedelta(hours=-1) if expired else timedelta(days=7)
    )
    async with factory() as session:
        row = await UploadedDocumentRepository(session, cipher).create(
            organization_id=org,
            user_id=user,
            filename="paper.txt",
            media_type="plain",
            extracted=extracted,
            extractor_version="test-1",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=expires_at,
            page_count=1,
        )
        await session.commit()
        return row.id


async def _seed_report(
    factory: async_sessionmaker[AsyncSession],
    markdown: str | None,
    *,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
) -> uuid.UUID:
    async with factory() as session:
        repo = ReportRepository(session)
        report = await repo.create_report(
            title="Test Report",
            report_type="comprehensive",
            query="Q",
            user_id=user,
            organization_id=org,
            formats_generated=["markdown"] if markdown is not None else ["html"],
            generation_status="completed",
        )
        if markdown is not None:
            fmt_repo = ReportFormatRepository(session)
            await fmt_repo.create_format(
                report.id,
                format_type="markdown",
                mime_type="text/markdown",
                content=markdown.encode("utf-8"),
                file_extension=".md",
                organization_id=org,
                user_id=user,
            )
        await session.commit()
        return report.id


@pytest.mark.asyncio
async def test_document_grammar_dark_returns_404_and_unauthenticated_returns_401(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_id = await _seed_document(factory, "The results was clear.")
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "")
    resp = await client.get(f"/api/v1/documents/{doc_id}/grammar")
    assert resp.status_code == 404

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as bare:
        assert (
            await bare.get(f"/api/v1/documents/{doc_id}/grammar")
        ).status_code == 401


@pytest.mark.asyncio
async def test_document_grammar_returns_findings_and_no_store_header(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "The results was clear.\n\nReferences\nSmith (2020)."
    doc_id = await _seed_document(factory, text)
    start = text.index("was")

    async def fake_check_text(*args: Any, **kwargs: Any) -> CheckResult:
        return CheckResult(
            status="checked",
            engine_version="6.8",
            findings=(
                GrammarFinding(
                    rule_id="AGREEMENT",
                    category="GRAMMAR",
                    issue_type="grammar",
                    severity="major",
                    raw_start=start,
                    raw_end=start + 3,
                    text=text[start : start + 3],
                    message="Use 'were'.",
                    replacements=("were",),
                    page=1,
                ),
            ),
            skipped={"references": 1},
            dropped={},
            checked_chars=24,
        )

    monkeypatch.setattr("src.api.routes.grammar.check_text", fake_check_text)

    resp = await client.get(f"/api/v1/documents/{doc_id}/grammar?language=en-US")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    body = resp.json()
    assert body["engine"] == "languagetool"
    assert body["engine_version"] == "6.8"
    assert body["language"] == "en-US"
    assert body["text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert body["skipped"] == {"references": 1}
    assert len(body["findings"]) == 1
    f = body["findings"][0]
    assert f["text"] == text[f["raw_start"] : f["raw_end"]] == "was"
    assert f["page"] == 1


@pytest.mark.asyncio
async def test_document_grammar_enforces_ownership_expiry_language_and_length(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other_doc = await _seed_document(factory, "Other org text.", org=ORG_B, user=USER_B)
    expired_doc = await _seed_document(factory, "Expired text.", expired=True)
    long_doc = await _seed_document(factory, "x" * 100)

    assert (
        await client.get(f"/api/v1/documents/{other_doc}/grammar")
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/documents/{expired_doc}/grammar")
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/documents/{long_doc}/grammar?language=auto")
    ).status_code == 422

    monkeypatch.setattr(settings, "GRAMMAR_MAX_CHARS", 50)
    assert (
        await client.get(f"/api/v1/documents/{long_doc}/grammar")
    ).status_code == 422


@pytest.mark.asyncio
async def test_document_grammar_returns_503_when_checker_unavailable_and_429_when_busy(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_id = await _seed_document(factory, "The results was clear.")

    async def fake_down(*args: Any, **kwargs: Any) -> CheckResult:
        return CheckResult(status="not_checked", reason="unavailable")

    monkeypatch.setattr("src.api.routes.grammar.check_text", fake_down)
    resp = await client.get(f"/api/v1/documents/{doc_id}/grammar")
    assert resp.status_code == 503
    assert "grammar_checker_unavailable" in resp.text

    # Exhaust semaphore -> 429 grammar_busy
    app.state.grammar_semaphore = asyncio.Semaphore(0)
    resp_busy = await client.get(f"/api/v1/documents/{doc_id}/grammar")
    assert resp_busy.status_code == 429
    assert "grammar_busy" in resp_busy.text


@pytest.mark.asyncio
async def test_report_grammar_returns_findings_with_section_and_handles_missing_markdown(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    md = "# Report\n\n## Findings\n\nThe results was clear.\n\n## References\n\n- Ref 1\n"
    report_id = await _seed_report(factory, md)
    html_only_id = await _seed_report(factory, None)
    other_report_id = await _seed_report(factory, md, org=ORG_B, user=USER_B)
    start = md.index("was")

    async def fake_check_text(*args: Any, **kwargs: Any) -> CheckResult:
        return CheckResult(
            status="checked",
            engine_version="6.8",
            findings=(
                GrammarFinding(
                    rule_id="AGREEMENT",
                    category="GRAMMAR",
                    issue_type="grammar",
                    severity="major",
                    raw_start=start,
                    raw_end=start + 3,
                    text="was",
                    message="Use 'were'.",
                    replacements=("were",),
                    section="Findings",
                ),
            ),
            skipped={"references": 1, "headings": 2},
            dropped={},
            checked_chars=23,
        )

    monkeypatch.setattr("src.api.routes.grammar.check_text", fake_check_text)

    resp = await client.get(f"/api/v1/reports/{report_id}/grammar?language=en-GB")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    body = resp.json()
    assert body["language"] == "en-GB"
    assert body["findings"][0]["section"] == "Findings"
    assert body["findings"][0]["text"] == "was"

    # Missing markdown format -> 409 markdown_format_missing
    resp_missing_md = await client.get(f"/api/v1/reports/{html_only_id}/grammar")
    assert resp_missing_md.status_code == 409
    assert "markdown_format_missing" in resp_missing_md.text

    # Other tenant -> 404
    assert (
        await client.get(f"/api/v1/reports/{other_report_id}/grammar")
    ).status_code == 404
