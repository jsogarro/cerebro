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
    other_org_doc = await _seed_document(
        factory, "Other org text.", org=ORG_B, user=USER_B
    )
    same_org_other_user_doc = await _seed_document(
        factory, "Same org other user text.", org=ORG_A, user=USER_B
    )
    expired_doc = await _seed_document(factory, "Expired text.", expired=True)
    long_doc = await _seed_document(factory, "x" * 100)

    for doc_id in (other_org_doc, same_org_other_user_doc, expired_doc):
        resp_404 = await client.get(f"/api/v1/documents/{doc_id}/grammar")
        assert resp_404.status_code == 404
        assert resp_404.headers.get("cache-control") == "no-store"

    for bad_lang in ("auto", "de-DE"):
        resp_lang = await client.get(
            f"/api/v1/documents/{long_doc}/grammar?language={bad_lang}"
        )
        assert resp_lang.status_code == 422
        assert resp_lang.headers.get("cache-control") == "no-store"

    monkeypatch.setattr(settings, "GRAMMAR_MAX_CHARS", 50)
    resp_long = await client.get(f"/api/v1/documents/{long_doc}/grammar")
    assert resp_long.status_code == 422
    assert resp_long.headers.get("cache-control") == "no-store"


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
    assert resp.headers.get("cache-control") == "no-store"
    assert "grammar_checker_unavailable" in resp.text

    # Exhaust semaphore -> 429 grammar_busy
    app.state.grammar_semaphore = asyncio.Semaphore(0)
    resp_busy = await client.get(f"/api/v1/documents/{doc_id}/grammar")
    assert resp_busy.status_code == 429
    assert resp_busy.headers.get("cache-control") == "no-store"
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
    assert resp_missing_md.headers.get("cache-control") == "no-store"
    assert "markdown_format_missing" in resp_missing_md.text

    # Other tenant and same-org non-owner -> 404
    same_org_other_user_report = await _seed_report(factory, md, org=ORG_A, user=USER_B)
    for forbidden_id in (other_report_id, same_org_other_user_report):
        resp_forbidden = await client.get(f"/api/v1/reports/{forbidden_id}/grammar")
        assert resp_forbidden.status_code == 404
        assert resp_forbidden.headers.get("cache-control") == "no-store"


@pytest.mark.asyncio
async def test_grammar_endpoints_release_db_session_before_external_io(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_id = await _seed_document(factory, "The results was clear.")
    md_file = tmp_path / "report.md"
    md_file.write_bytes(b"# Report\n\nThe results was clear.\n")
    async with factory() as seed_session:
        report = await ReportRepository(seed_session).create_report(
            title="File Report",
            report_type="comprehensive",
            query="Q",
            user_id=USER_A,
            organization_id=ORG_A,
            formats_generated=["markdown"],
            generation_status="completed",
        )
        await ReportFormatRepository(seed_session).create(
            report_id=report.id,
            format_type="markdown",
            mime_type="text/markdown",
            file_extension=".md",
            file_path=str(md_file),
            encoding="binary",
        )
        unknown_codec_report = await ReportRepository(seed_session).create_report(
            title="Unknown Codec Report",
            report_type="comprehensive",
            query="Q",
            user_id=USER_A,
            organization_id=ORG_A,
            formats_generated=["markdown"],
            generation_status="completed",
        )
        await ReportFormatRepository(seed_session).create(
            report_id=unknown_codec_report.id,
            format_type="markdown",
            mime_type="text/markdown",
            file_extension=".md",
            content_binary=b"# Report\n\nFallback decode works.\n",
            encoding="not-a-real-codec",
        )
        await seed_session.commit()
        report_id = report.id
        unknown_codec_report_id = unknown_codec_report.id

    observed: list[tuple[bool, int]] = []
    current_session: list[AsyncSession] = []
    rollback_count = 0

    async def tracked_session() -> AsyncIterator[AsyncSession]:
        nonlocal rollback_count
        async with factory() as session:
            real_rollback = session.rollback

            async def counting_rollback() -> None:
                nonlocal rollback_count
                rollback_count += 1
                await real_rollback()

            session.rollback = counting_rollback  # type: ignore[method-assign]
            current_session.append(session)
            yield session
            await session.commit()

    async def fake_check_text(*args: Any, **kwargs: Any) -> CheckResult:
        sess = current_session[-1]
        observed.append((sess.in_transaction(), rollback_count))
        return CheckResult(status="checked", engine_version="6.8", checked_chars=10)

    app.dependency_overrides[get_session] = tracked_session
    monkeypatch.setattr("src.api.routes.grammar.check_text", fake_check_text)

    doc_resp = await client.get(f"/api/v1/documents/{doc_id}/grammar")
    assert doc_resp.status_code == 200
    assert observed[-1][0] is False
    assert observed[-1][1] >= 1

    prev_rollbacks = rollback_count
    rep_resp = await client.get(f"/api/v1/reports/{report_id}/grammar")
    assert rep_resp.status_code == 200
    assert observed[-1][0] is False
    assert observed[-1][1] > prev_rollbacks

    codec_resp = await client.get(f"/api/v1/reports/{unknown_codec_report_id}/grammar")
    assert codec_resp.status_code == 200
    assert observed[-1][0] is False
