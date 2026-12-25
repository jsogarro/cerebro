"""Tests for N15: document-job model-call journal owner, governor, pricing and reconciliation."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest
import pytest_asyncio
import structlog
from cryptography.fernet import Fernet
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.critique.model import (
    GeminiReviewModel,
    ModelReply,
    ProviderCallError,
    UngovernedModelCall,
)
from src.api.main import app
from src.api.routes.critiques import get_job_session_factory, get_review_model
from src.api.routes.revisions import get_revision_models
from src.api.services.cost_read_service import CostReadService
from src.auth.models import TokenPayload
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.core.memory_encryption import document_cipher
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.document_critique import DOCUMENT_CRITIQUES, DocumentCritique
from src.models.db.document_revision import DocumentRevision
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.session import get_session
from src.models.db.uploaded_document import UploadedDocument
from src.repositories.critique_repository import (
    CRITIQUE_DEADLINE_S,
    REVISION_DEADLINE_S,
    CritiqueRepository,
)
from src.repositories.document_job_journal import DocumentJobJournalOwner
from src.repositories.model_call_reservation_repository import (
    ModelCallReservationRepository,
    OwnerLostError,
)
from src.repositories.revision_repository import RevisionRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services import critique_service, revision_service
from src.services.critique_service import (
    CRITIQUE_MODEL_ID,
    DOCUMENT_MODEL_PRICING,
    PROVIDER,
    adapt_review_reply,
    make_document_job_governor,
    make_document_job_owner,
)
from src.services.document_fence import is_fence_intact
from src.services.document_jobs import STALE_GRACE_S, run_job
from src.services.gemini_limiter import RateLimiter
from src.services.model_invocation import CallStatus, UsageCertainty, normalize_response
from tests.test_critique_panel import issue
from tests.test_critique_panel import reply as critique_reply

KEY = Fernet.generate_key().decode()
ORG_A, USER_A = uuid.uuid4(), uuid.uuid4()
ORG_B, USER_B = uuid.uuid4(), uuid.uuid4()
S_A = "We recruited forty participants from one university and measured reaction times twice."
S_B = "The treatment improves reaction times in every tested group."
S_C = "Limitations are discussed later in the paper."
TEXT = f"{S_A} {S_B} {S_C}"
B_SOFT = S_B.replace("improves", "may improve")


class _AuditLogger:
    async def log_event(self, **event: Any) -> str:
        return "audit"

    async def flush_buffer(self) -> None:
        return None


class _JWTService:
    async def validate_token(self, token: str) -> TokenPayload:
        now = datetime.now(UTC)
        return TokenPayload(
            sub=str(USER_A),
            email="a@example.com",
            organization_id=str(ORG_A),
            jti="jti",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


def _chat(model_id: str = CRITIQUE_MODEL_ID) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_id,
        google_api_key="test-key",
        temperature=0.2,
        max_output_tokens=critique_service.CRITIQUE_MAX_OUTPUT_TOKENS,
        max_retries=1,
    )


def _journal(
    factory: async_sessionmaker[AsyncSession],
    *,
    job_kind: str,
    job_id: uuid.UUID,
    organization_id: uuid.UUID = ORG_A,
    reserved_units: int = 100_000,
    model_id: str = CRITIQUE_MODEL_ID,
) -> ModelCallReservationRepository:
    return ModelCallReservationRepository(
        factory,
        organization_id=organization_id,
        owner=make_document_job_owner(
            job_kind,  # type: ignore[arg-type]
            job_id,
            reserved_units=reserved_units,
            model_id=model_id,
        ),
    )


def _serial_limiter() -> RateLimiter:
    return RateLimiter(rate_limit=1_000, rate_period=60, max_concurrent=1)


@pytest_asyncio.fixture(name="factory")
async def factory_fixture(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    monkeypatch.setattr(settings, "DOCUMENT_CRITIQUE_ENABLED", True)
    monkeypatch.setattr(settings, "DOCUMENT_REVISION_ENABLED", True)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    monkeypatch.setattr(settings, "PROVIDER_TERMS_VERIFIED_ON", "2026-11-26")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 100.0)
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/n15.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def _seed_document(
    factory: async_sessionmaker[AsyncSession],
    *,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
    text: str = TEXT,
) -> uuid.UUID:
    extracted = ExtractedText(text, (PageSpan(1, 0, len(text)),), "a" * 64, "b" * 64)
    async with factory() as session:
        doc = await UploadedDocumentRepository(session, document_cipher()).create(
            organization_id=org,
            user_id=user,
            filename="paper.txt",
            media_type="plain",
            extracted=extracted,
            extractor_version="t",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=datetime.now(UTC) + timedelta(days=30),
        )
        await session.commit()
        return doc.id


async def _seed_critique(
    factory: async_sessionmaker[AsyncSession],
    document_id: uuid.UUID,
    *,
    critique_id: uuid.UUID | None = None,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
    status: str = "running",
    created_at: datetime | None = None,
    reserved_units: int = 100_000,
) -> uuid.UUID:
    now = created_at or datetime.now(UTC)
    row = DocumentCritique(
        id=critique_id or uuid.uuid4(),
        document_id=document_id,
        organization_id=org,
        user_id=user,
        status=status,
        model_id=CRITIQUE_MODEL_ID,
        temperature=0.2,
        prompt_versions={},
        consent_text_version="critique-consent-v1",
        consent_text_sha256="0" * 64,
        consent_recorded_at=now,
        reserved_units=reserved_units,
        role_outcomes={},
        created_at=now,
    )
    async with factory() as session:
        session.add(row)
        await session.commit()
        return row.id


async def _seed_revision(
    factory: async_sessionmaker[AsyncSession],
    critique_id: uuid.UUID,
    *,
    revision_id: uuid.UUID | None = None,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
    status: str = "running",
    created_at: datetime | None = None,
    reserved_units: int = 60_000,
) -> uuid.UUID:
    now = created_at or datetime.now(UTC)
    row = DocumentRevision(
        id=revision_id or uuid.uuid4(),
        critique_id=critique_id,
        organization_id=org,
        user_id=user,
        status=status,
        model_id=CRITIQUE_MODEL_ID,
        temperature=0.2,
        consent_text_version="revision-consent-v1",
        consent_text_sha256="0" * 64,
        consent_recorded_at=now,
        reserved_units=reserved_units,
        counts={},
        created_at=now,
    )
    async with factory() as session:
        session.add(row)
        await session.commit()
        return row.id


async def _seed_daily_spend(
    factory: async_sessionmaker[AsyncSession],
    org: uuid.UUID,
    cost_usd: Decimal,
) -> None:
    now = datetime.now(UTC)
    async with factory() as session:
        session.add(
            ModelCallReservation(
                organization_id=org,
                call_id=f"seed-{uuid.uuid4().hex}",
                owner_kind="research_run",
                owner_id="seed-run",
                price_digest="0" * 64,
                reserved_tokens=100,
                reserved_cost_usd=cost_usd,
                dispatch_state="may_have_sent",
                settlement_state="settled_known",
                actual_tokens=100,
                actual_cost_usd=cost_usd,
                created_at=now,
                settled_at=now,
            )
        )
        await session.commit()


async def _reservations(
    factory: async_sessionmaker[AsyncSession], *, owner_id: str | None = None
) -> list[ModelCallReservation]:
    async with factory() as session:
        q = select(ModelCallReservation)
        if owner_id is not None:
            q = q.where(ModelCallReservation.owner_id == owner_id)
        return list((await session.execute(q)).scalars().all())


@asynccontextmanager
async def _api_client(
    factory: async_sessionmaker[AsyncSession],
    *,
    critique_model_factory: Callable[[], Any],
    revision_models_factory: Callable[[], tuple[Any, Any]],
) -> AsyncIterator[httpx.AsyncClient]:
    async def override_session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session
            await session.commit()

    overrides = {
        get_session: override_session,
        get_tenant_context: lambda: TenantContext(
            user_id=str(USER_A), organization_id=str(ORG_A)
        ),
        get_jwt_service: _JWTService,
        get_review_model: lambda: critique_model_factory,
        get_revision_models: lambda: revision_models_factory,
        get_job_session_factory: lambda: factory,
    }
    app.dependency_overrides.update(overrides)
    missing = object()
    prev_audit = getattr(app.state, "audit_logger", missing)
    app.state.audit_logger = _AuditLogger()
    app.state.document_jobs = set()
    app.state.critique_reserved = 0
    app.state.critique_semaphore = asyncio.Semaphore(1)
    app.state.revision_semaphore = asyncio.Semaphore(1)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer t"},
        ) as http:
            yield http
            jobs = list(app.state.document_jobs)
            if jobs:
                await asyncio.wait_for(
                    asyncio.gather(*jobs, return_exceptions=True), 10
                )
    finally:
        for dep in overrides:
            app.dependency_overrides.pop(dep, None)
        if prev_audit is missing:
            del app.state.audit_logger
        else:
            app.state.audit_logger = prev_audit
        for attr in (
            "document_jobs",
            "critique_reserved",
            "critique_semaphore",
            "revision_semaphore",
        ):
            if hasattr(app.state, attr):
                delattr(app.state, attr)


async def _drain() -> None:
    jobs = list(app.state.document_jobs)
    if jobs:
        await asyncio.wait_for(asyncio.gather(*jobs, return_exceptions=True), 10)


# ---- Test 1: Calls are journalled -----------------------------------------


async def test_critique_and_revision_calls_are_journalled(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_id = await _seed_document(factory)
    critique_chat, gen_chat, ver_chat = _chat(), _chat(), _chat()
    limiter = _serial_limiter()
    critique_sends: list[str] = []
    revision_sends: list[str] = []
    gen_attempt = 0

    async def fake_ainvoke(self: Any, prompt: str, *a: Any, **kw: Any) -> AIMessage:
        nonlocal gen_attempt
        if self is critique_chat:
            critique_sends.append(prompt)
            # Only claims_evidence emits an issue so revision gets one finding.
            issues = [issue(S_B, category="overclaim")] if "overclaim" in prompt else []
            r = critique_reply(issues)
            return AIMessage(
                content=r.text,
                response_metadata={"finish_reason": "STOP"},
                usage_metadata={
                    "input_tokens": 40,
                    "output_tokens": 10,
                    "total_tokens": 50,
                },
            )
        if self is gen_chat:
            revision_sends.append("gen")
            gen_attempt += 1
            if gen_attempt == 1:
                # First generation fails to parse -> triggers retry.
                return AIMessage(
                    content="not valid json",
                    response_metadata={"finish_reason": "STOP"},
                    usage_metadata={
                        "input_tokens": 30,
                        "output_tokens": 5,
                        "total_tokens": 35,
                    },
                )
            payload = {
                "action": "edit",
                "replacement": B_SOFT,
                "note": "softened",
                "complete": True,
            }
            return AIMessage(
                content=json.dumps(payload),
                response_metadata={"finish_reason": "STOP"},
                usage_metadata={
                    "input_tokens": 30,
                    "output_tokens": 10,
                    "total_tokens": 40,
                },
            )
        if self is ver_chat:
            revision_sends.append("ver")
            return AIMessage(
                content="VERDICT: PASS\nISSUES: None",
                response_metadata={"finish_reason": "STOP"},
                usage_metadata={
                    "input_tokens": 20,
                    "output_tokens": 5,
                    "total_tokens": 25,
                },
            )
        raise AssertionError("unexpected chat instance")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)

    async with _api_client(
        factory,
        critique_model_factory=lambda: GeminiReviewModel(critique_chat, limiter),
        revision_models_factory=lambda: (
            GeminiReviewModel(gen_chat, limiter),
            GeminiReviewModel(ver_chat, limiter),
        ),
    ) as http:
        r1 = await http.post(
            f"/api/v1/documents/{doc_id}/critiques",
            json={
                "model_id": CRITIQUE_MODEL_ID,
                "hosts": ["generativelanguage.googleapis.com"],
                "consent_text_version": "critique-consent-v1",
                "acknowledged": True,
            },
        )
        assert r1.status_code == 202, r1.text
        critique_id = r1.json()["id"]
        await _drain()

        r2 = await http.post(
            f"/api/v1/critiques/{critique_id}/revisions",
            json={
                "consent": {
                    "model_id": CRITIQUE_MODEL_ID,
                    "hosts": ["generativelanguage.googleapis.com"],
                    "consent_text_version": "revision-consent-v1",
                    "includes_similarity_check": False,
                    "acknowledged": True,
                }
            },
        )
        assert r2.status_code == 202, r2.text
        revision_id = r2.json()["id"]
        await _drain()

    critique_rows = await _reservations(factory, owner_id=f"critique:{critique_id}")
    assert len(critique_sends) == 5
    assert len(critique_rows) == len(critique_sends)
    assert all(r.owner_kind == "document_job" for r in critique_rows)
    assert all(r.settlement_state == "settled_known" for r in critique_rows)
    assert all(r.actual_tokens == 50 for r in critique_rows)
    assert all((r.actual_cost_usd or Decimal(0)) > 0 for r in critique_rows)

    revision_rows = await _reservations(factory, owner_id=f"revision:{revision_id}")
    assert revision_sends == ["gen", "gen", "ver"]
    assert len(revision_rows) == 3
    assert all(r.owner_kind == "document_job" for r in revision_rows)
    assert all(r.settlement_state == "settled_known" for r in revision_rows)
    assert sorted(r.actual_tokens or 0 for r in revision_rows) == [25, 35, 40]


# ---- Test 1a: No ungoverned send ------------------------------------------


async def test_unbound_model_raises_and_routes_bind_governors(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def fake_ainvoke(self: Any, prompt: str, *a: Any, **kw: Any) -> AIMessage:
        calls.append(prompt)
        return AIMessage(content="x")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)
    entered = 0

    class CountingLimiter:
        def acquire(self) -> Any:
            class _Ctx:
                async def __aenter__(self) -> None:
                    nonlocal entered
                    entered += 1

                async def __aexit__(self, *a: Any) -> None:
                    return None

            return _Ctx()

    unbound = GeminiReviewModel(_chat(), CountingLimiter())
    with pytest.raises(UngovernedModelCall):
        await unbound.complete("prompt")
    assert calls == []
    assert entered == 0

    # Verify both routes bind the model(s) before starting the job.
    doc_id = await _seed_document(factory)
    critique_id_existing = await _seed_critique(factory, doc_id, status="succeeded")
    async with factory() as session:
        await CritiqueRepository(session, document_cipher()).add_findings(
            critique_id=critique_id_existing,
            organization_id=ORG_A,
            user_id=USER_A,
            issues=[],
        )
        # Seed one finding so revision route accepts the request.
        from src.agents.critique.panel import KeptIssue

        await CritiqueRepository(session, document_cipher()).add_findings(
            critique_id=critique_id_existing,
            organization_id=ORG_A,
            user_id=USER_A,
            issues=[
                KeptIssue(
                    role="claims_evidence",
                    category="overclaim",
                    severity="major",
                    quote=S_B,
                    raw_start=TEXT.index(S_B),
                    raw_end=TEXT.index(S_B) + len(S_B),
                    page=1,
                    match_kind="exact",
                    problem="Too strong",
                    fix="Soften",
                )
            ],
        )
        await session.commit()

    captured_critique_models: list[Any] = []
    captured_revision_models: list[tuple[Any, Any]] = []
    orig_make_work = critique_service.make_work

    def spy_make_work(**kw: Any) -> Any:
        captured_critique_models.append(kw["model"])
        return orig_make_work(**kw)

    async def spy_run_revision(**kw: Any) -> None:
        captured_revision_models.append((kw["model"], kw["verifier"]))

    monkeypatch.setattr(critique_service, "make_work", spy_make_work)
    monkeypatch.setattr(revision_service, "run_revision", spy_run_revision)

    limiter = _serial_limiter()
    async with _api_client(
        factory,
        critique_model_factory=lambda: GeminiReviewModel(_chat(), limiter),
        revision_models_factory=lambda: (
            GeminiReviewModel(_chat(), limiter),
            GeminiReviewModel(_chat(), limiter),
        ),
    ) as http:
        r1 = await http.post(
            f"/api/v1/documents/{doc_id}/critiques",
            json={
                "model_id": CRITIQUE_MODEL_ID,
                "hosts": ["generativelanguage.googleapis.com"],
                "consent_text_version": "critique-consent-v1",
                "acknowledged": True,
            },
        )
        assert r1.status_code == 202, r1.text
        await _drain()

        r2 = await http.post(
            f"/api/v1/critiques/{critique_id_existing}/revisions",
            json={
                "consent": {
                    "model_id": CRITIQUE_MODEL_ID,
                    "hosts": ["generativelanguage.googleapis.com"],
                    "consent_text_version": "revision-consent-v1",
                    "includes_similarity_check": False,
                    "acknowledged": True,
                }
            },
        )
        assert r2.status_code == 202, r2.text
        await _drain()

    assert len(captured_critique_models) == 1
    assert isinstance(captured_critique_models[0], GeminiReviewModel)
    assert captured_critique_models[0]._govern is not None

    assert len(captured_revision_models) == 1
    gen_m, ver_m = captured_revision_models[0]
    assert isinstance(gen_m, GeminiReviewModel) and gen_m._govern is not None
    assert isinstance(ver_m, GeminiReviewModel) and ver_m._govern is not None
    assert gen_m._govern is ver_m._govern


# ---- Test 1b: Two jobs, one UUID ------------------------------------------


async def test_two_jobs_sharing_same_uuid_have_distinct_owners_and_ceilings(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    doc_id = await _seed_document(factory)
    shared_id = uuid.uuid4()
    await _seed_critique(factory, doc_id, critique_id=shared_id, status="running")
    await _seed_revision(factory, shared_id, revision_id=shared_id, status="running")

    critique_owner = DocumentJobJournalOwner(
        "critique", shared_id, max_tokens=100, max_cost_usd=Decimal("1.00")
    )
    revision_owner = DocumentJobJournalOwner(
        "revision", shared_id, max_tokens=100, max_cost_usd=Decimal("1.00")
    )
    assert critique_owner.owner_id == f"critique:{shared_id}"
    assert revision_owner.owner_id == f"revision:{shared_id}"

    critique_journal = ModelCallReservationRepository(
        factory, organization_id=ORG_A, owner=critique_owner
    )
    revision_journal = ModelCallReservationRepository(
        factory, organization_id=ORG_A, owner=revision_owner
    )

    # Exhaust critique ceiling completely; revision ceiling must stay untouched.
    await critique_journal.reserve(
        "c-1", tokens=100, cost_usd=Decimal("1.00"), price_digest="d" * 64
    )
    await revision_journal.reserve(
        "r-1", tokens=100, cost_usd=Decimal("1.00"), price_digest="d" * 64
    )

    # Failing the critique row affects only critique liveness, not revision liveness.
    async with factory() as session:
        await session.execute(
            update(DocumentCritique)
            .where(DocumentCritique.id == shared_id)
            .values(status="failed")
        )
        await session.commit()

    async with factory() as session:
        c_budget = await critique_owner.lock(session, ORG_A)
        r_budget = await revision_owner.lock(session, ORG_A)
    assert c_budget.live is False
    assert r_budget.live is True


# ---- Test 2: The day's limit stops the send -------------------------------


async def test_daily_budget_limit_stops_first_send_with_zero_calls(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 1.0)
    await _seed_daily_spend(factory, ORG_A, Decimal("1.00"))
    doc_id = await _seed_document(factory)
    sends: list[str] = []

    async def fake_ainvoke(self: Any, prompt: str, *a: Any, **kw: Any) -> AIMessage:
        sends.append(prompt)
        return AIMessage(content="should not run")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)
    limiter = _serial_limiter()

    async with _api_client(
        factory,
        critique_model_factory=lambda: GeminiReviewModel(_chat(), limiter),
        revision_models_factory=lambda: (
            GeminiReviewModel(_chat(), limiter),
            GeminiReviewModel(_chat(), limiter),
        ),
    ) as http:
        r1 = await http.post(
            f"/api/v1/documents/{doc_id}/critiques",
            json={
                "model_id": CRITIQUE_MODEL_ID,
                "hosts": ["generativelanguage.googleapis.com"],
                "consent_text_version": "critique-consent-v1",
                "acknowledged": True,
            },
        )
        assert r1.status_code == 202, r1.text
        critique_id = r1.json()["id"]
        await _drain()

    assert sends == []
    assert await _reservations(factory, owner_id=f"critique:{critique_id}") == []

    async with factory() as session:
        view = await CritiqueRepository(session, document_cipher()).get(
            uuid.UUID(critique_id), organization_id=ORG_A, user_id=USER_A
        )
    assert view is not None
    assert view.status == "failed"
    assert view.status_reason == "all_roles_failed"
    assert all(
        outcome["error_type"] == "DailySpendCapExceededError"
        for role, outcome in view.role_outcomes.items()
        if role != "red_team"
    )

    # Also verify a revision job is refused before its first send when the day's limit is exhausted.
    from src.agents.critique.panel import KeptIssue

    parent_critique = await _seed_critique(factory, doc_id, status="succeeded")
    async with factory() as session:
        await CritiqueRepository(session, document_cipher()).add_findings(
            critique_id=parent_critique,
            organization_id=ORG_A,
            user_id=USER_A,
            issues=[
                KeptIssue(
                    role="claims_evidence",
                    category="overclaim",
                    severity="major",
                    quote=S_B,
                    raw_start=TEXT.index(S_B),
                    raw_end=TEXT.index(S_B) + len(S_B),
                    page=1,
                    match_kind="exact",
                    problem="Too strong",
                    fix="Soften",
                )
            ],
        )
        await session.commit()

    async with _api_client(
        factory,
        critique_model_factory=lambda: GeminiReviewModel(_chat(), limiter),
        revision_models_factory=lambda: (
            GeminiReviewModel(_chat(), limiter),
            GeminiReviewModel(_chat(), limiter),
        ),
    ) as http:
        r2 = await http.post(
            f"/api/v1/critiques/{parent_critique}/revisions",
            json={
                "consent": {
                    "model_id": CRITIQUE_MODEL_ID,
                    "hosts": ["generativelanguage.googleapis.com"],
                    "consent_text_version": "revision-consent-v1",
                    "includes_similarity_check": False,
                    "acknowledged": True,
                }
            },
        )
        assert r2.status_code == 202, r2.text
        revision_id = r2.json()["id"]
        await _drain()

    assert sends == []
    assert await _reservations(factory, owner_id=f"revision:{revision_id}") == []
    async with factory() as session:
        rev_view = await RevisionRepository(session, document_cipher()).get(
            uuid.UUID(revision_id), organization_id=ORG_A, user_id=USER_A
        )
    assert rev_view is not None
    assert rev_view.status == "failed"
    assert rev_view.status_reason == "generation_failed_all"


# ---- Test 3: A refusal after a successful call ----------------------------


async def test_refusal_after_first_successful_call_for_critique_and_revision(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 5.0)
    doc_id = await _seed_document(factory)
    critique_chat = _chat()
    limiter = _serial_limiter()
    critique_sends = 0

    async def fake_ainvoke_critique(
        self: Any, prompt: str, *a: Any, **kw: Any
    ) -> AIMessage:
        nonlocal critique_sends
        critique_sends += 1
        # Exhaust the day's limit before returning the first call's reply.
        await _seed_daily_spend(factory, ORG_A, Decimal("5.00"))
        r = critique_reply([issue(S_B, category="other")])
        return AIMessage(
            content=r.text,
            response_metadata={"finish_reason": "STOP"},
            usage_metadata={
                "input_tokens": 40,
                "output_tokens": 10,
                "total_tokens": 50,
            },
        )

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke_critique)

    async with _api_client(
        factory,
        critique_model_factory=lambda: GeminiReviewModel(critique_chat, limiter),
        revision_models_factory=lambda: (
            GeminiReviewModel(_chat(), limiter),
            GeminiReviewModel(_chat(), limiter),
        ),
    ) as http:
        r1 = await http.post(
            f"/api/v1/documents/{doc_id}/critiques",
            json={
                "model_id": CRITIQUE_MODEL_ID,
                "hosts": ["generativelanguage.googleapis.com"],
                "consent_text_version": "critique-consent-v1",
                "acknowledged": True,
            },
        )
        assert r1.status_code == 202, r1.text
        critique_id = r1.json()["id"]
        await _drain()

    assert critique_sends == 1
    async with factory() as session:
        c_view = await CritiqueRepository(session, document_cipher()).get(
            uuid.UUID(critique_id), organization_id=ORG_A, user_id=USER_A
        )
    assert c_view is not None
    assert c_view.status == "partial"
    succeeded_roles = [
        name for name, o in c_view.role_outcomes.items() if o["status"] == "succeeded"
    ]
    failed_roles = [
        (name, o["error_type"])
        for name, o in c_view.role_outcomes.items()
        if o["status"] == "failed"
    ]
    assert len(succeeded_roles) == 1
    assert len(failed_roles) == 4
    assert all(err == "DailySpendCapExceededError" for _, err in failed_roles)

    # Now test revision with two non-overlapping findings, reset daily spend first.
    async with factory() as session:
        await session.execute(delete(ModelCallReservation))
        await session.commit()

    from src.agents.critique.panel import KeptIssue

    rev_critique_id = await _seed_critique(factory, doc_id, status="succeeded")
    async with factory() as session:
        await CritiqueRepository(session, document_cipher()).add_findings(
            critique_id=rev_critique_id,
            organization_id=ORG_A,
            user_id=USER_A,
            issues=[
                KeptIssue(
                    role="claims_evidence",
                    category="overclaim",
                    severity="critical",
                    quote=S_A,
                    raw_start=TEXT.index(S_A),
                    raw_end=TEXT.index(S_A) + len(S_A),
                    page=1,
                    match_kind="exact",
                    problem="Needs author citation",
                    fix="Add citation",
                ),
                KeptIssue(
                    role="claims_evidence",
                    category="overclaim",
                    severity="major",
                    quote=S_B,
                    raw_start=TEXT.index(S_B),
                    raw_end=TEXT.index(S_B) + len(S_B),
                    page=1,
                    match_kind="exact",
                    problem="Too strong",
                    fix="Soften",
                ),
            ],
        )
        await session.commit()

    rev_sends = 0
    gen_chat, ver_chat = _chat(), _chat()

    async def fake_ainvoke_revision(
        self: Any, prompt: str, *a: Any, **kw: Any
    ) -> AIMessage:
        nonlocal rev_sends
        rev_sends += 1
        await _seed_daily_spend(factory, ORG_A, Decimal("5.00"))
        # action="flag" finishes finding 0 in 1 call (no verifier needed).
        return AIMessage(
            content=json.dumps(
                {"action": "flag", "note": "author must cite", "complete": True}
            ),
            response_metadata={"finish_reason": "STOP"},
            usage_metadata={
                "input_tokens": 30,
                "output_tokens": 10,
                "total_tokens": 40,
            },
        )

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke_revision)

    with structlog.testing.capture_logs() as logs:
        async with _api_client(
            factory,
            critique_model_factory=lambda: GeminiReviewModel(_chat(), limiter),
            revision_models_factory=lambda: (
                GeminiReviewModel(gen_chat, limiter),
                GeminiReviewModel(ver_chat, limiter),
            ),
        ) as http:
            r2 = await http.post(
                f"/api/v1/critiques/{rev_critique_id}/revisions",
                json={
                    "consent": {
                        "model_id": CRITIQUE_MODEL_ID,
                        "hosts": ["generativelanguage.googleapis.com"],
                        "consent_text_version": "revision-consent-v1",
                        "includes_similarity_check": False,
                        "acknowledged": True,
                    }
                },
            )
            assert r2.status_code == 202, r2.text
            revision_id = r2.json()["id"]
            await _drain()

    assert rev_sends == 1
    assert any(
        entry.get("event") == "revision_call_failed"
        and entry.get("error_type") == "DailySpendCapExceededError"
        for entry in logs
    )
    async with factory() as session:
        r_view = await RevisionRepository(session, document_cipher()).get(
            uuid.UUID(revision_id), organization_id=ORG_A, user_id=USER_A
        )
    assert r_view is not None
    # The window that ran first kept its model_flag result; the other got generation_failed -> partial.
    assert r_view.status == "partial"
    assert r_view.status_reason is None
    assert sorted(i.reason or "" for i in r_view.items) == [
        "generation_failed",
        "model_flag",
    ]


# ---- Test 4: Owner liveness -----------------------------------------------


@pytest.mark.parametrize(
    ("job_kind", "deadline_s"),
    [("critique", CRITIQUE_DEADLINE_S), ("revision", REVISION_DEADLINE_S)],
)
async def test_owner_liveness_status_and_staleness(
    factory: async_sessionmaker[AsyncSession],
    job_kind: str,
    deadline_s: float,
) -> None:
    doc_id = await _seed_document(factory)
    parent_critique = await _seed_critique(factory, doc_id, status="succeeded")
    now = datetime.now(UTC)

    async def seed(status: str, age_s: float) -> uuid.UUID:
        ts = now - timedelta(seconds=age_s)
        if job_kind == "critique":
            return await _seed_critique(factory, doc_id, status=status, created_at=ts)
        return await _seed_revision(
            factory, parent_critique, status=status, created_at=ts
        )

    fresh_id = await seed("running", age_s=10)
    in_grace_id = await seed("running", age_s=deadline_s + STALE_GRACE_S / 2)
    stale_id = await seed("running", age_s=deadline_s + STALE_GRACE_S + 10)
    failed_id = await seed("failed", age_s=10)

    def make_owner(jid: uuid.UUID) -> DocumentJobJournalOwner:
        return DocumentJobJournalOwner(
            job_kind,  # type: ignore[arg-type]
            jid,
            max_tokens=1_000,
            max_cost_usd=Decimal("1.00"),
        )

    async with factory() as session:
        assert (await make_owner(fresh_id).lock(session, ORG_A)).live is True
        assert (await make_owner(in_grace_id).lock(session, ORG_A)).live is True
        assert (await make_owner(stale_id).lock(session, ORG_A)).live is False
        assert (await make_owner(failed_id).lock(session, ORG_A)).live is False
        assert (await make_owner(fresh_id).lock(session, ORG_A)).fencing_token is None

    for dead_id in (stale_id, failed_id):
        journal = ModelCallReservationRepository(
            factory, organization_id=ORG_A, owner=make_owner(dead_id)
        )
        with pytest.raises(OwnerLostError):
            await journal.reserve(
                f"call-{dead_id}",
                tokens=10,
                cost_usd=Decimal("0.01"),
                price_digest="d" * 64,
            )


# ---- Test 5: Organization scope -------------------------------------------


async def test_owner_lock_enforces_organization_scope(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    doc_a = await _seed_document(factory, org=ORG_A, user=USER_A)
    doc_b = await _seed_document(factory, org=ORG_B, user=USER_B)
    critique_a = await _seed_critique(factory, doc_a, org=ORG_A, user=USER_A)
    await _seed_critique(factory, doc_b, org=ORG_B, user=USER_B)
    revision_a = await _seed_revision(factory, critique_a, org=ORG_A, user=USER_A)

    c_owner = DocumentJobJournalOwner(
        "critique", critique_a, max_tokens=1_000, max_cost_usd=Decimal("1.00")
    )
    r_owner = DocumentJobJournalOwner(
        "revision", revision_a, max_tokens=1_000, max_cost_usd=Decimal("1.00")
    )
    async with factory() as session:
        with pytest.raises(OwnerLostError):
            await c_owner.lock(session, ORG_B)
        with pytest.raises(OwnerLostError):
            await r_owner.lock(session, ORG_B)


# ---- Test 6: No price, no call --------------------------------------------


async def test_unpriced_model_is_refused_with_zero_calls(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_id = await _seed_document(factory)
    critique_id = await _seed_critique(factory, doc_id, status="running")
    sends: list[str] = []

    async def fake_ainvoke(self: Any, prompt: str, *a: Any, **kw: Any) -> AIMessage:
        sends.append(prompt)
        return AIMessage(content="never")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)
    # Give the owner generous ceilings so only the missing price can refuse the call.
    journal = ModelCallReservationRepository(
        factory,
        organization_id=ORG_A,
        owner=DocumentJobJournalOwner(
            "critique",
            critique_id,
            max_tokens=1_000_000,
            max_cost_usd=Decimal("10.00"),
        ),
    )
    govern = make_document_job_governor(journal=journal, model_id="unpriced-model-x")
    model = GeminiReviewModel(_chat("unpriced-model-x"), _serial_limiter()).governed(
        govern
    )

    with pytest.raises(ProviderCallError) as exc_info:
        await model.complete("hello")
    assert str(exc_info.value) == "BudgetExceededError"
    assert sends == []
    assert await _reservations(factory, owner_id=f"critique:{critique_id}") == []


async def test_changing_critique_model_id_alone_does_not_inherit_flash_pricing(
    factory: async_sessionmaker[AsyncSession],
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing CRITIQUE_MODEL_ID alone must leave the new ID unpriced and produce zero sends."""
    import importlib.util
    from pathlib import Path

    source = Path(critique_service.__file__).read_text()
    target = f'CRITIQUE_MODEL_ID = "{CRITIQUE_MODEL_ID}"'
    assert target in source
    modified_path = tmp_path / "critique_service_model_id_probe.py"
    modified_path.write_text(
        source.replace(target, 'CRITIQUE_MODEL_ID = "gemini-2.5-pro"', 1)
    )

    spec = importlib.util.spec_from_file_location(
        "_critique_service_pricing_probe", modified_path
    )
    assert spec is not None and spec.loader is not None
    probe_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe_module)

    assert probe_module.CRITIQUE_MODEL_ID == "gemini-2.5-pro"
    assert "gemini-2.5-pro" not in probe_module.DOCUMENT_MODEL_PRICING
    assert "gemini-2.5-flash" in probe_module.DOCUMENT_MODEL_PRICING

    doc_id = await _seed_document(factory)
    critique_id = await _seed_critique(factory, doc_id, status="running")
    sends: list[str] = []

    async def fake_ainvoke(self: Any, prompt: str, *a: Any, **kw: Any) -> AIMessage:
        sends.append(prompt)
        return AIMessage(content="never")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)
    journal = ModelCallReservationRepository(
        factory,
        organization_id=ORG_A,
        owner=DocumentJobJournalOwner(
            "critique",
            critique_id,
            max_tokens=1_000_000,
            max_cost_usd=Decimal("10.00"),
        ),
    )
    new_model_id = probe_module.CRITIQUE_MODEL_ID
    govern = probe_module.make_document_job_governor(
        journal=journal, model_id=new_model_id
    )
    model = GeminiReviewModel(_chat(new_model_id), _serial_limiter()).governed(govern)

    with pytest.raises(ProviderCallError) as exc_info:
        await model.complete("hello")
    assert str(exc_info.value) == "BudgetExceededError"
    assert sends == []
    assert await _reservations(factory, owner_id=f"critique:{critique_id}") == []


async def test_revision_route_rejects_mismatched_gemini_verifier_before_scheduling(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A priced generator paired with an unpriced Gemini verifier must not schedule or send."""
    from src.agents.critique.panel import KeptIssue

    doc_id = await _seed_document(factory)
    critique_id = await _seed_critique(factory, doc_id, status="succeeded")
    async with factory() as session:
        await CritiqueRepository(session, document_cipher()).add_findings(
            critique_id=critique_id,
            organization_id=ORG_A,
            user_id=USER_A,
            issues=[
                KeptIssue(
                    role="claims_evidence",
                    category="overclaim",
                    severity="major",
                    quote=S_B,
                    raw_start=TEXT.index(S_B),
                    raw_end=TEXT.index(S_B) + len(S_B),
                    page=1,
                    match_kind="exact",
                    problem="Too strong",
                    fix="Soften",
                )
            ],
        )
        await session.commit()

    limiter = _serial_limiter()
    gen_chat = _chat(CRITIQUE_MODEL_ID)
    ver_chat = _chat("unpriced-verifier-model")
    gen_sends = 0
    verifier_sends = 0

    async def fake_ainvoke(self: Any, prompt: str, *a: Any, **kw: Any) -> AIMessage:
        nonlocal gen_sends, verifier_sends
        if self is gen_chat:
            gen_sends += 1
            payload = {
                "action": "edit",
                "replacement": B_SOFT,
                "note": "softened",
                "complete": True,
            }
            return AIMessage(
                content=json.dumps(payload),
                response_metadata={"finish_reason": "STOP"},
                usage_metadata={
                    "input_tokens": 30,
                    "output_tokens": 10,
                    "total_tokens": 40,
                },
            )
        if self is ver_chat:
            verifier_sends += 1
            return AIMessage(
                content="VERDICT: PASS\nISSUES: None",
                response_metadata={"finish_reason": "STOP"},
                usage_metadata={
                    "input_tokens": 20,
                    "output_tokens": 5,
                    "total_tokens": 25,
                },
            )
        raise AssertionError("unexpected chat instance")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)

    consent_payload = {
        "consent": {
            "model_id": CRITIQUE_MODEL_ID,
            "hosts": ["generativelanguage.googleapis.com"],
            "consent_text_version": "revision-consent-v1",
            "includes_similarity_check": False,
            "acknowledged": True,
        }
    }

    async with _api_client(
        factory,
        critique_model_factory=lambda: GeminiReviewModel(_chat(), limiter),
        revision_models_factory=lambda: (
            GeminiReviewModel(gen_chat, limiter),
            GeminiReviewModel(ver_chat, limiter),
        ),
    ) as http:
        resp = await http.post(
            f"/api/v1/critiques/{critique_id}/revisions", json=consent_payload
        )
        await _drain()

    assert resp.status_code == 503, resp.text
    assert resp.json()["error"]["code"] == "provider_model_mismatch"
    assert verifier_sends == 0
    assert gen_sends == 0
    assert await _reservations(factory) == []

    # Also check the inverse pair: unpriced Gemini generator + priced Gemini verifier.
    bad_gen_chat = _chat("unpriced-generator-model")
    good_ver_chat = _chat(CRITIQUE_MODEL_ID)
    async with _api_client(
        factory,
        critique_model_factory=lambda: GeminiReviewModel(_chat(), limiter),
        revision_models_factory=lambda: (
            GeminiReviewModel(bad_gen_chat, limiter),
            GeminiReviewModel(good_ver_chat, limiter),
        ),
    ) as http:
        resp2 = await http.post(
            f"/api/v1/critiques/{critique_id}/revisions", json=consent_payload
        )
        await _drain()

    assert resp2.status_code == 503, resp2.text
    assert resp2.json()["error"]["code"] == "provider_model_mismatch"
    assert verifier_sends == 0
    assert gen_sends == 0
    assert await _reservations(factory) == []


# ---- Test 7: Exact reservation and settlement -----------------------------


async def test_exact_utf8_reservation_and_settlement(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_id = await _seed_document(factory)
    critique_id = await _seed_critique(factory, doc_id, status="running")
    pricing = DOCUMENT_MODEL_PRICING[CRITIQUE_MODEL_ID]
    prompt = "€" * 100  # 100 three-byte UTF-8 characters = 300 bytes
    assert len(prompt.encode("utf-8")) == 300

    async def fake_ainvoke(self: Any, p: str, *a: Any, **kw: Any) -> AIMessage:
        return AIMessage(
            content="answer",
            response_metadata={"finish_reason": "STOP"},
            usage_metadata={
                "input_tokens": 40,
                "output_tokens": 10,
                "total_tokens": 50,
            },
        )

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)

    journal = _journal(factory, job_kind="critique", job_id=critique_id)
    govern = make_document_job_governor(journal=journal, model_id=CRITIQUE_MODEL_ID)
    model = GeminiReviewModel(_chat(), _serial_limiter()).governed(govern)

    reply = await model.complete(prompt)
    assert reply == ModelReply("answer", "STOP", 40, 10, 50)

    (row,) = await _reservations(factory, owner_id=f"critique:{critique_id}")
    expected_reserved_tokens = 300 + pricing.max_output_tokens
    expected_reserved_cost = (
        Decimal(300) * pricing.input_usd_per_token
        + Decimal(pricing.max_output_tokens) * pricing.output_usd_per_token
    )
    expected_actual_cost = (
        Decimal(40) * pricing.input_usd_per_token
        + Decimal(10) * pricing.output_usd_per_token
    )
    assert row.reserved_tokens == expected_reserved_tokens
    assert row.reserved_cost_usd == expected_reserved_cost
    assert row.settlement_state == "settled_known"
    assert row.actual_tokens == 50
    assert row.actual_cost_usd == expected_actual_cost

    adapted = adapt_review_reply(reply, model_id=CRITIQUE_MODEL_ID, pricing=pricing)
    normalized = normalize_response(adapted)
    assert normalized.prompt_tokens == 40
    assert normalized.completion_tokens == 10
    assert normalized.total_tokens == 50
    assert normalized.cost_usd == expected_actual_cost
    assert normalized.provider == PROVIDER
    assert normalized.model == CRITIQUE_MODEL_ID


# ---- Test 7a: Finish reasons ----------------------------------------------


async def test_finish_reasons_complete_empty_and_truncated(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_id = await _seed_document(factory)
    critique_id = await _seed_critique(factory, doc_id, status="running")
    pricing = DOCUMENT_MODEL_PRICING[CRITIQUE_MODEL_ID]

    for raw_reason, expected_status, expected_finish in (
        ("STOP", CallStatus.COMPLETE, "STOP"),
        ("", CallStatus.COMPLETE, None),
        ("MAX_TOKENS", CallStatus.TRUNCATED, "MAX_TOKENS"),
    ):
        adapted = adapt_review_reply(
            ModelReply("body", raw_reason, 20, 5, 25),
            model_id=CRITIQUE_MODEL_ID,
            pricing=pricing,
        )
        norm = normalize_response(adapted)
        assert norm.status is expected_status
        assert norm.finish_reason == expected_finish
        assert norm.usage_certainty is UsageCertainty.REPORTED
        assert norm.total_tokens == 25

    reasons = iter(["STOP", "", "MAX_TOKENS", "STOP"])

    async def fake_ainvoke(self: Any, p: str, *a: Any, **kw: Any) -> AIMessage:
        return AIMessage(
            content="body",
            response_metadata={"finish_reason": next(reasons)},
            usage_metadata={"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
        )

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)
    journal = _journal(factory, job_kind="critique", job_id=critique_id)
    model = GeminiReviewModel(_chat(), _serial_limiter()).governed(
        make_document_job_governor(journal=journal, model_id=CRITIQUE_MODEL_ID)
    )
    for _ in range(4):
        await model.complete("hello")

    rows = await _reservations(factory, owner_id=f"critique:{critique_id}")
    assert len(rows) == 4
    assert all(r.settlement_state == "settled_known" for r in rows)
    assert all(r.actual_tokens == 25 for r in rows)


# ---- Test 8: Unknown usage is not free ------------------------------------


async def test_missing_output_tokens_settles_unknown_and_blocks_next_call(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_id = await _seed_document(factory)
    critique_id = await _seed_critique(factory, doc_id, status="running")
    sends = 0

    async def fake_ainvoke(self: Any, p: str, *a: Any, **kw: Any) -> Any:
        nonlocal sends
        sends += 1
        from types import SimpleNamespace

        return SimpleNamespace(
            text="body",
            response_metadata={"finish_reason": "STOP"},
            usage_metadata={"input_tokens": 40, "output_tokens": None},
        )

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)
    journal = _journal(factory, job_kind="critique", job_id=critique_id)
    model = GeminiReviewModel(_chat(), _serial_limiter()).governed(
        make_document_job_governor(journal=journal, model_id=CRITIQUE_MODEL_ID)
    )

    reply = await model.complete("first")
    assert reply.output_tokens is None
    (row,) = await _reservations(factory, owner_id=f"critique:{critique_id}")
    assert row.settlement_state == "settled_unknown"
    assert row.actual_cost_usd is None

    with pytest.raises(ProviderCallError) as exc_info:
        await model.complete("second")
    assert str(exc_info.value) == "BudgetExceededError"
    assert sends == 1


async def test_partial_gemini_sdk_usage_report_settles_unknown_and_blocks_next_call(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real SDK response converter, missing candidate count with a higher total settles unknown."""
    from google.genai import types

    doc_id = await _seed_document(factory)
    critique_id = await _seed_critique(factory, doc_id, status="running")
    sends = 0

    chat = _chat()

    async def fake_generate_content(**kwargs: Any) -> types.GenerateContentResponse:
        nonlocal sends
        sends += 1
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model", parts=[types.Part(text="hello")]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=40,
                total_token_count=50,
            ),
        )

    monkeypatch.setattr(
        chat.async_client.models, "generate_content", fake_generate_content
    )
    journal = _journal(factory, job_kind="critique", job_id=critique_id)
    model = GeminiReviewModel(chat, _serial_limiter()).governed(
        make_document_job_governor(journal=journal, model_id=CRITIQUE_MODEL_ID)
    )

    reply = await model.complete("first")
    assert reply.input_tokens == 40
    assert reply.output_tokens == 0
    assert reply.total_tokens == 50

    (row,) = await _reservations(factory, owner_id=f"critique:{critique_id}")
    assert row.settlement_state == "settled_unknown"
    assert row.actual_tokens is None
    assert row.actual_cost_usd is None

    with pytest.raises(ProviderCallError) as exc_info:
        await model.complete("second")
    assert str(exc_info.value) == "BudgetExceededError"
    assert sends == 1

    # A full, consistent SDK response still settles as known with exact totals.
    critique_ok = await _seed_critique(factory, doc_id, status="running")
    chat_ok = _chat()

    async def fake_consistent(**kwargs: Any) -> types.GenerateContentResponse:
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model", parts=[types.Part(text="hello")]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=40,
                candidates_token_count=10,
                total_token_count=50,
            ),
        )

    monkeypatch.setattr(
        chat_ok.async_client.models, "generate_content", fake_consistent
    )
    journal_ok = _journal(factory, job_kind="critique", job_id=critique_ok)
    model_ok = GeminiReviewModel(chat_ok, _serial_limiter()).governed(
        make_document_job_governor(journal=journal_ok, model_id=CRITIQUE_MODEL_ID)
    )
    ok_reply = await model_ok.complete("ok")
    assert ok_reply.total_tokens == 50
    (row_ok,) = await _reservations(factory, owner_id=f"critique:{critique_ok}")
    assert row_ok.settlement_state == "settled_known"
    assert row_ok.actual_tokens == 50

    # A non-empty text reply reporting 0 output tokens even when total == input settles unknown.
    critique_zero_out = await _seed_critique(factory, doc_id, status="running")
    chat_zero_out = _chat()

    async def fake_zero_out(**kwargs: Any) -> types.GenerateContentResponse:
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model", parts=[types.Part(text="hello")]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=40,
                candidates_token_count=0,
                total_token_count=40,
            ),
        )

    monkeypatch.setattr(
        chat_zero_out.async_client.models, "generate_content", fake_zero_out
    )
    journal_zero_out = _journal(factory, job_kind="critique", job_id=critique_zero_out)
    model_zero_out = GeminiReviewModel(chat_zero_out, _serial_limiter()).governed(
        make_document_job_governor(journal=journal_zero_out, model_id=CRITIQUE_MODEL_ID)
    )
    await model_zero_out.complete("zero-out")
    (row_zero,) = await _reservations(factory, owner_id=f"critique:{critique_zero_out}")
    assert row_zero.settlement_state == "settled_unknown"


# ---- Test 9: Queue, fence and mark ----------------------------------------


async def test_queue_fence_and_mark_ordering(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_id = await _seed_document(factory)

    # 9a: Cancel while waiting on the limiter -> no reservation row exists.
    critique_a = await _seed_critique(factory, doc_id, status="running")
    limiter_a = _serial_limiter()
    sends_a = 0

    async def fake_a(self: Any, p: str, *a: Any, **kw: Any) -> AIMessage:
        nonlocal sends_a
        sends_a += 1
        return AIMessage(content="x")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_a)
    journal_a = _journal(factory, job_kind="critique", job_id=critique_a)
    model_a = GeminiReviewModel(_chat(), limiter_a).governed(
        make_document_job_governor(
            journal=journal_a,
            model_id=CRITIQUE_MODEL_ID,
            fence_check=lambda: is_fence_intact(
                factory,
                document_id=doc_id,
                organization_id=ORG_A,
                user_id=USER_A,
                table=DOCUMENT_CRITIQUES,
                job_id=critique_a,
            ),
        )
    )
    async with limiter_a.acquire():
        task = asyncio.create_task(model_a.complete("queued"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert sends_a == 0
    assert await _reservations(factory, owner_id=f"critique:{critique_a}") == []

    # 9b: Invalidate fence while waiting on limiter, then release -> no send, no mark.
    critique_b = await _seed_critique(factory, doc_id, status="running")
    limiter_b = _serial_limiter()
    journal_b = _journal(factory, job_kind="critique", job_id=critique_b)
    model_b = GeminiReviewModel(_chat(), limiter_b).governed(
        make_document_job_governor(
            journal=journal_b,
            model_id=CRITIQUE_MODEL_ID,
            fence_check=lambda: is_fence_intact(
                factory,
                document_id=doc_id,
                organization_id=ORG_A,
                user_id=USER_A,
                table=DOCUMENT_CRITIQUES,
                job_id=critique_b,
            ),
        )
    )
    async with limiter_b.acquire():
        task_b = asyncio.create_task(model_b.complete("queued-fence"))
        await asyncio.sleep(0.05)
        async with factory() as session:
            await session.execute(
                update(UploadedDocument)
                .where(UploadedDocument.id == doc_id)
                .values(deletion_generation=UploadedDocument.deletion_generation + 1)
            )
            await session.commit()
    with pytest.raises(asyncio.CancelledError):
        await task_b
    assert sends_a == 0
    assert await _reservations(factory, owner_id=f"critique:{critique_b}") == []

    # 9c: Cancel after mark_may_have_sent and before reply -> settled_unknown (not open, not released).
    doc_c = await _seed_document(factory)
    critique_c = await _seed_critique(factory, doc_c, status="running")
    in_flight = asyncio.Event()

    async def slow_send(self: Any, p: str, *a: Any, **kw: Any) -> AIMessage:
        in_flight.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", slow_send)
    journal_c = _journal(factory, job_kind="critique", job_id=critique_c)
    model_c = GeminiReviewModel(_chat(), _serial_limiter()).governed(
        make_document_job_governor(journal=journal_c, model_id=CRITIQUE_MODEL_ID)
    )
    task_c = asyncio.create_task(model_c.complete("in-flight"))
    await in_flight.wait()
    task_c.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task_c

    (row_c,) = await _reservations(factory, owner_id=f"critique:{critique_c}")
    assert row_c.dispatch_state == "may_have_sent"
    assert row_c.settlement_state == "settled_unknown"

    # 9d: Document expires while waiting in reserve() -> rechecked before mark,
    # unsent reservation is released and zero sends happen.
    doc_d = await _seed_document(factory)
    critique_d = await _seed_critique(factory, doc_d, status="running")
    sends_d = 0

    async def fake_d(self: Any, p: str, *a: Any, **kw: Any) -> AIMessage:
        nonlocal sends_d
        sends_d += 1
        return AIMessage(content="must-not-send")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_d)
    real_journal_d = _journal(factory, job_kind="critique", job_id=critique_d)

    class _ExpireDuringReserve:
        def __getattr__(self, name: str) -> Any:
            return getattr(real_journal_d, name)

        async def reserve(self, *args: Any, **kwargs: Any) -> None:
            # Simulate document expiry while reserve waited for the daily-spend lock.
            async with factory() as session:
                await session.execute(
                    update(UploadedDocument)
                    .where(UploadedDocument.id == doc_d)
                    .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
                )
                await session.commit()
            await real_journal_d.reserve(*args, **kwargs)

    model_d = GeminiReviewModel(_chat(), _serial_limiter()).governed(
        make_document_job_governor(
            journal=_ExpireDuringReserve(),  # type: ignore[arg-type]
            model_id=CRITIQUE_MODEL_ID,
            fence_check=lambda: is_fence_intact(
                factory,
                document_id=doc_d,
                organization_id=ORG_A,
                user_id=USER_A,
                table=DOCUMENT_CRITIQUES,
                job_id=critique_d,
            ),
        )
    )
    with pytest.raises(asyncio.CancelledError):
        await model_d.complete("expired-during-reserve")
    assert sends_d == 0
    (row_d,) = await _reservations(factory, owner_id=f"critique:{critique_d}")
    assert row_d.dispatch_state == "reserved"
    assert row_d.settlement_state == "released_unsent"


# ---- Test 10: Exit path reconciles its own job only -----------------------


async def test_exit_path_reconciles_own_job_only(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    doc_id = await _seed_document(factory)

    async def seed_open_row(
        owner_id: str, *, dispatch_state: str = "may_have_sent"
    ) -> str:
        call_id = f"open-{uuid.uuid4().hex}"
        async with factory() as session:
            session.add(
                ModelCallReservation(
                    organization_id=ORG_A,
                    call_id=call_id,
                    owner_kind="document_job",
                    owner_id=owner_id,
                    price_digest="d" * 64,
                    reserved_tokens=500,
                    reserved_cost_usd=Decimal("0.10"),
                    dispatch_state=dispatch_state,
                    settlement_state="open",
                )
            )
            await session.commit()
        return call_id

    async def ok_work() -> str:
        return "done"

    async def ok_persist(
        session: AsyncSession, result: str
    ) -> tuple[str, dict[str, Any]]:
        return "succeeded", {}

    # 10a: Runner that starts the queued job closes its open row on exit.
    job_a = await _seed_critique(factory, doc_id, status="queued")
    await seed_open_row(f"critique:{job_a}")
    journal_a = _journal(factory, job_kind="critique", job_id=job_a)
    await run_job(
        table=DOCUMENT_CRITIQUES,
        job_id=job_a,
        organization_id=ORG_A,
        document_id=doc_id,
        user_id=USER_A,
        created_at=datetime.now(UTC),
        deadline_s=CRITIQUE_DEADLINE_S,
        session_factory=factory,
        semaphore=asyncio.Semaphore(1),
        work=ok_work,
        persist=ok_persist,
        journal=journal_a,
    )
    (row_a,) = await _reservations(factory, owner_id=f"critique:{job_a}")
    assert row_a.settlement_state == "settled_unknown"

    # 10b: Second runner whose _start returns False (job already running) leaves open row alone.
    job_b = await _seed_critique(factory, doc_id, status="running")
    await seed_open_row(f"critique:{job_b}")
    journal_b = _journal(factory, job_kind="critique", job_id=job_b)
    await run_job(
        table=DOCUMENT_CRITIQUES,
        job_id=job_b,
        organization_id=ORG_A,
        document_id=doc_id,
        user_id=USER_A,
        created_at=datetime.now(UTC),
        deadline_s=CRITIQUE_DEADLINE_S,
        session_factory=factory,
        semaphore=asyncio.Semaphore(1),
        work=ok_work,
        persist=ok_persist,
        journal=journal_b,
    )
    (row_b,) = await _reservations(factory, owner_id=f"critique:{job_b}")
    assert row_b.settlement_state == "open"

    # 10c: Job row deleted mid-run -> deletion transaction reconciles open rows while the
    # owner exists, and the runner's exit reconcile handles OwnerLostError cleanly.
    job_c = await _seed_critique(factory, doc_id, status="queued")
    reserved_call = await seed_open_row(f"critique:{job_c}", dispatch_state="reserved")
    marked_call = await seed_open_row(
        f"critique:{job_c}", dispatch_state="may_have_sent"
    )
    child_rev = await _seed_revision(factory, job_c, status="running")
    child_reserved = await seed_open_row(
        f"revision:{child_rev}", dispatch_state="reserved"
    )
    child_marked = await seed_open_row(
        f"revision:{child_rev}", dispatch_state="may_have_sent"
    )
    journal_c = _journal(factory, job_kind="critique", job_id=job_c)

    async def delete_mid_run() -> str:
        async with factory() as session:
            deleted = await CritiqueRepository(session, document_cipher()).delete(
                job_c, organization_id=ORG_A, user_id=USER_A
            )
            assert deleted is True
            await session.commit()
        return "deleted"

    await run_job(
        table=DOCUMENT_CRITIQUES,
        job_id=job_c,
        organization_id=ORG_A,
        document_id=doc_id,
        user_id=USER_A,
        created_at=datetime.now(UTC),
        deadline_s=CRITIQUE_DEADLINE_S,
        session_factory=factory,
        semaphore=asyncio.Semaphore(1),
        work=delete_mid_run,
        persist=ok_persist,
        journal=journal_c,
    )
    c_rows = {
        r.call_id: r.settlement_state
        for r in await _reservations(factory, owner_id=f"critique:{job_c}")
    }
    assert c_rows == {
        reserved_call: "released_unsent",
        marked_call: "settled_unknown",
    }
    child_rows = {
        r.call_id: r.settlement_state
        for r in await _reservations(factory, owner_id=f"revision:{child_rev}")
    }
    assert child_rows == {
        child_reserved: "released_unsent",
        child_marked: "settled_unknown",
    }

    # 10d: Deleting a revision directly or deleting the parent document also reconciles open rows.
    job_d = await _seed_critique(factory, doc_id, status="succeeded")
    rev_d = await _seed_revision(factory, job_d, status="running")
    rev_d_reserved = await seed_open_row(f"revision:{rev_d}", dispatch_state="reserved")
    rev_d_marked = await seed_open_row(
        f"revision:{rev_d}", dispatch_state="may_have_sent"
    )
    async with factory() as session:
        assert (
            await RevisionRepository(session, document_cipher()).delete(
                rev_d, organization_id=ORG_A, user_id=USER_A
            )
            is True
        )
        await session.commit()
    rev_d_rows = {
        r.call_id: r.settlement_state
        for r in await _reservations(factory, owner_id=f"revision:{rev_d}")
    }
    assert rev_d_rows == {
        rev_d_reserved: "released_unsent",
        rev_d_marked: "settled_unknown",
    }

    doc_e = await _seed_document(factory)
    critique_e = await _seed_critique(factory, doc_e, status="running")
    rev_e = await _seed_revision(factory, critique_e, status="running")
    ce_res = await seed_open_row(f"critique:{critique_e}", dispatch_state="reserved")
    ce_mark = await seed_open_row(
        f"critique:{critique_e}", dispatch_state="may_have_sent"
    )
    re_res = await seed_open_row(f"revision:{rev_e}", dispatch_state="reserved")
    re_mark = await seed_open_row(f"revision:{rev_e}", dispatch_state="may_have_sent")
    async with factory() as session:
        assert (
            await UploadedDocumentRepository(session, document_cipher()).delete(
                doc_e, organization_id=ORG_A, user_id=USER_A
            )
            is True
        )
        await session.commit()
    assert {
        r.call_id: r.settlement_state
        for r in await _reservations(factory, owner_id=f"critique:{critique_e}")
    } == {ce_res: "released_unsent", ce_mark: "settled_unknown"}
    assert {
        r.call_id: r.settlement_state
        for r in await _reservations(factory, owner_id=f"revision:{rev_e}")
    } == {re_res: "released_unsent", re_mark: "settled_unknown"}


# ---- Test 11: Cost read model includes document job spend -----------------


async def test_cost_read_model_includes_document_job_cost(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_id = await _seed_document(factory)
    pricing = DOCUMENT_MODEL_PRICING[CRITIQUE_MODEL_ID]
    critique_chat = _chat()
    limiter = _serial_limiter()

    async def fake_ainvoke(self: Any, p: str, *a: Any, **kw: Any) -> AIMessage:
        r = critique_reply([issue(S_B, category="other")])
        return AIMessage(
            content=r.text,
            response_metadata={"finish_reason": "STOP"},
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
            },
        )

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)

    async with _api_client(
        factory,
        critique_model_factory=lambda: GeminiReviewModel(critique_chat, limiter),
        revision_models_factory=lambda: (
            GeminiReviewModel(_chat(), limiter),
            GeminiReviewModel(_chat(), limiter),
        ),
    ) as http:
        r1 = await http.post(
            f"/api/v1/documents/{doc_id}/critiques",
            json={
                "model_id": CRITIQUE_MODEL_ID,
                "hosts": ["generativelanguage.googleapis.com"],
                "consent_text_version": "critique-consent-v1",
                "acknowledged": True,
            },
        )
        assert r1.status_code == 202, r1.text
        critique_id = r1.json()["id"]
        await _drain()

    expected_per_call = (
        Decimal(100) * pricing.input_usd_per_token
        + Decimal(20) * pricing.output_usd_per_token
    )
    expected_total = expected_per_call * 5

    async with factory() as session:
        overview = await CostReadService(session, str(ORG_A)).overview()

    assert Decimal(overview.total_counted_cost_usd) == expected_total
    assert Decimal(overview.settled_cost_usd) == expected_total
    assert overview.known_calls == 5
    owners = {(r.owner_kind, r.owner_id) for r in overview.runs}
    assert ("document_job", f"critique:{critique_id}") in owners


# ---- Test 12: Reservation uses the effective request output cap ------------


async def test_critique_and_revision_admit_short_prompt_with_twelve_cent_daily_budget(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With $0.12 daily budget left, a 32,768-capped short prompt reserves <$0.083 and is admitted."""
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 1.0)
    await _seed_daily_spend(factory, ORG_A, Decimal("0.88"))
    doc_id = await _seed_document(factory)
    critique_chat, gen_chat, ver_chat = _chat(), _chat(), _chat()
    limiter = _serial_limiter()
    critique_prompts: list[str] = []
    revision_prompts: list[str] = []

    async def fake_ainvoke(self: Any, prompt: str, *a: Any, **kw: Any) -> AIMessage:
        if self is critique_chat:
            critique_prompts.append(prompt)
            issues = [issue(S_B, category="overclaim")] if "overclaim" in prompt else []
            r = critique_reply(issues)
            return AIMessage(
                content=r.text,
                response_metadata={"finish_reason": "STOP"},
                usage_metadata={
                    "input_tokens": 40,
                    "output_tokens": 10,
                    "total_tokens": 50,
                },
            )
        if self is gen_chat:
            revision_prompts.append(prompt)
            payload = {
                "action": "edit",
                "replacement": B_SOFT,
                "note": "softened",
                "complete": True,
            }
            return AIMessage(
                content=json.dumps(payload),
                response_metadata={"finish_reason": "STOP"},
                usage_metadata={
                    "input_tokens": 30,
                    "output_tokens": 10,
                    "total_tokens": 40,
                },
            )
        if self is ver_chat:
            revision_prompts.append(prompt)
            return AIMessage(
                content="VERDICT: PASS\nISSUES: None",
                response_metadata={"finish_reason": "STOP"},
                usage_metadata={
                    "input_tokens": 20,
                    "output_tokens": 5,
                    "total_tokens": 25,
                },
            )
        raise AssertionError("unexpected chat instance")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)

    async with _api_client(
        factory,
        critique_model_factory=lambda: GeminiReviewModel(critique_chat, limiter),
        revision_models_factory=lambda: (
            GeminiReviewModel(gen_chat, limiter),
            GeminiReviewModel(ver_chat, limiter),
        ),
    ) as http:
        r1 = await http.post(
            f"/api/v1/documents/{doc_id}/critiques",
            json={
                "model_id": CRITIQUE_MODEL_ID,
                "hosts": ["generativelanguage.googleapis.com"],
                "consent_text_version": "critique-consent-v1",
                "acknowledged": True,
            },
        )
        assert r1.status_code == 202, r1.text
        critique_id = r1.json()["id"]
        await _drain()

        r2 = await http.post(
            f"/api/v1/critiques/{critique_id}/revisions",
            json={
                "consent": {
                    "model_id": CRITIQUE_MODEL_ID,
                    "hosts": ["generativelanguage.googleapis.com"],
                    "consent_text_version": "revision-consent-v1",
                    "includes_similarity_check": False,
                    "acknowledged": True,
                }
            },
        )
        assert r2.status_code == 202, r2.text
        revision_id = r2.json()["id"]
        await _drain()

    pricing = DOCUMENT_MODEL_PRICING[CRITIQUE_MODEL_ID]
    critique_rows = await _reservations(factory, owner_id=f"critique:{critique_id}")
    assert len(critique_prompts) == 5
    assert len(critique_rows) == 5
    assert sorted(r.reserved_tokens for r in critique_rows) == sorted(
        len(p.encode("utf-8")) + 32_768 for p in critique_prompts
    )
    assert all(r.reserved_cost_usd < Decimal("0.083") for r in critique_rows)
    assert all(
        r.reserved_cost_usd
        == Decimal(r.reserved_tokens - 32_768) * pricing.input_usd_per_token
        + Decimal(32_768) * pricing.output_usd_per_token
        for r in critique_rows
    )

    revision_rows = await _reservations(factory, owner_id=f"revision:{revision_id}")
    assert len(revision_prompts) == 2
    assert len(revision_rows) == 2
    assert sorted(r.reserved_tokens for r in revision_rows) == sorted(
        len(p.encode("utf-8")) + 32_768 for p in revision_prompts
    )
    assert all(r.reserved_cost_usd < Decimal("0.083") for r in revision_rows)


async def test_governor_clamps_output_reservation_to_effective_cap_and_rejects_non_positive(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_id = await _seed_document(factory)
    critique_id = await _seed_critique(factory, doc_id, status="running")
    pricing = DOCUMENT_MODEL_PRICING[CRITIQUE_MODEL_ID]
    journal = _journal(factory, job_kind="critique", job_id=critique_id)

    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="max_output_tokens"):
            make_document_job_governor(
                journal=journal, model_id=CRITIQUE_MODEL_ID, max_output_tokens=bad
            )

    async def fake_ainvoke(self: Any, p: str, *a: Any, **kw: Any) -> AIMessage:
        return AIMessage(
            content="ok",
            response_metadata={"finish_reason": "STOP"},
            usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        )

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)

    # Request cap above the model's published output limit clamps to pricing.max_output_tokens.
    govern_clamped = make_document_job_governor(
        journal=journal,
        model_id=CRITIQUE_MODEL_ID,
        max_output_tokens=pricing.max_output_tokens + 10_000,
    )
    model = GeminiReviewModel(_chat(), _serial_limiter()).governed(govern_clamped)
    await model.complete("ping")
    (row,) = await _reservations(factory, owner_id=f"critique:{critique_id}")
    assert row.reserved_tokens == len(b"ping") + pricing.max_output_tokens
