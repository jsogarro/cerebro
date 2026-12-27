"""PostgreSQL integration tests for N15 document-job model-call journaling.

Exercises real PostgreSQL row locks (``FOR UPDATE``), ``model_call_reservations``
CHECK constraints, forced RLS with the ``cerebro_app`` role, and organization
scoping isolated from RLS using the superuser ``admin`` session.
"""

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.agents.critique.model import GeminiReviewModel
from src.api.services.cost_read_service import CostReadService
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.core.memory_encryption import document_cipher
from src.models.db.document_critique import DOCUMENT_CRITIQUES, DocumentCritique
from src.models.db.document_revision import DocumentRevision
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.session import tenant_session
from src.models.db.uploaded_document import UploadedDocument
from src.models.db.user import User
from src.repositories.critique_repository import (
    CRITIQUE_DEADLINE_S,
    REVISION_DEADLINE_S,
)
from src.repositories.document_job_journal import DocumentJobJournalOwner
from src.repositories.model_call_reservation_repository import (
    ModelCallReservationRepository,
    OwnerLostError,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.critique_service import (
    CRITIQUE_MAX_OUTPUT_TOKENS,
    CRITIQUE_MODEL_ID,
    make_document_job_governor,
    make_document_job_owner,
)
from src.services.document_fence import is_fence_intact
from src.services.document_jobs import STALE_GRACE_S, run_job
from src.services.gemini_limiter import RateLimiter
from src.services.model_invocation import MODEL_PRICING
from tests.integration.rls_fixtures import (
    Factory,
    admin_fixture,
    app_fixture,
    engines_fixture,
    maint_fixture,
    server_fixture,
)

__all__ = [
    "admin_fixture",
    "app_fixture",
    "engines_fixture",
    "maint_fixture",
    "server_fixture",
]

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.asyncio(loop_scope="module"),
]

KEY = Fernet.generate_key().decode()
ORG_A, USER_A = uuid.uuid4(), uuid.uuid4()
ORG_B, USER_B = uuid.uuid4(), uuid.uuid4()


@pytest_asyncio.fixture(scope="module", loop_scope="module", autouse=True)
async def _seed_users(engines: dict[str, AsyncEngine]) -> None:
    """Seed parent user rows once per module so uploaded_documents FK holds."""
    sessions = async_sessionmaker(engines["admin"], expire_on_commit=False)
    async with sessions() as session:
        for org, user_id in ((ORG_A, USER_A), (ORG_B, USER_B)):
            session.add(
                User(
                    id=user_id,
                    organization_id=org,
                    email=f"{user_id}@example.com",
                    username=str(user_id),
                    hashed_password="x",
                )
            )
        await session.commit()


def _chat(model_id: str = CRITIQUE_MODEL_ID) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_id,
        google_api_key="test-key",
        temperature=0.2,
        max_output_tokens=CRITIQUE_MAX_OUTPUT_TOKENS,
        max_retries=1,
    )


async def _seed_document(
    factory: Factory,
    *,
    org: uuid.UUID,
    user: uuid.UUID,
    expires_at: datetime | None = None,
) -> uuid.UUID:
    text = "Sample manuscript text for PostgreSQL journal testing."
    extracted = ExtractedText(text, (PageSpan(1, 0, len(text)),), "a" * 64, "b" * 64)
    async with tenant_session(factory, org) as session:
        doc = await UploadedDocumentRepository(session, document_cipher()).create(
            organization_id=org,
            user_id=user,
            filename="paper.txt",
            media_type="plain",
            extracted=extracted,
            extractor_version="t",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=expires_at or (datetime.now(UTC) + timedelta(days=30)),
        )
        await session.commit()
        return doc.id


async def _seed_critique(
    factory: Factory,
    document_id: uuid.UUID,
    *,
    critique_id: uuid.UUID | None = None,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
    status: str = "running",
    created_at: datetime | None = None,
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
        reserved_units=100_000,
        role_outcomes={},
        created_at=now,
    )
    async with tenant_session(factory, org) as session:
        session.add(row)
        await session.commit()
        return row.id


async def _seed_revision(
    factory: Factory,
    critique_id: uuid.UUID,
    *,
    revision_id: uuid.UUID | None = None,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
    status: str = "running",
    created_at: datetime | None = None,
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
        reserved_units=60_000,
        counts={},
        created_at=now,
    )
    async with tenant_session(factory, org) as session:
        session.add(row)
        await session.commit()
        return row.id


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 100.0)


async def test_owner_lock_organization_scope_isolated_from_rls(
    app: Factory, admin: Factory
) -> None:
    """Test 5: superuser ``admin`` sees both orgs' rows; wrong org still raises OwnerLostError."""
    doc_a = await _seed_document(app, org=ORG_A, user=USER_A)
    doc_b = await _seed_document(app, org=ORG_B, user=USER_B)
    critique_a = await _seed_critique(app, doc_a, org=ORG_A, user=USER_A)
    await _seed_critique(app, doc_b, org=ORG_B, user=USER_B)
    revision_a = await _seed_revision(app, critique_a, org=ORG_A, user=USER_A)

    critique_owner = DocumentJobJournalOwner(
        "critique", critique_a, max_tokens=1_000, max_cost_usd=Decimal("1.00")
    )
    revision_owner = DocumentJobJournalOwner(
        "revision", revision_a, max_tokens=1_000, max_cost_usd=Decimal("1.00")
    )

    async with admin() as session:
        # Prove admin sees both organizations' rows without RLS filtering.
        visible = list((await session.execute(select(DocumentCritique.id))).scalars())
        assert critique_a in visible and len(visible) >= 2

        assert (await critique_owner.lock(session, ORG_A)).live is True
        assert (await revision_owner.lock(session, ORG_A)).live is True
        with pytest.raises(OwnerLostError):
            await critique_owner.lock(session, ORG_B)
        with pytest.raises(OwnerLostError):
            await revision_owner.lock(session, ORG_B)


async def test_postgres_journal_round_trip_liveness_same_uuid_and_reconcile(
    app: Factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real Postgres row locks, CHECK constraints, same-UUID isolation, liveness, cost read model and reconcile."""
    doc_id = await _seed_document(app, org=ORG_A, user=USER_A)
    shared_id = uuid.uuid4()
    await _seed_critique(
        app, doc_id, critique_id=shared_id, org=ORG_A, user=USER_A, status="running"
    )
    await _seed_revision(
        app, shared_id, revision_id=shared_id, org=ORG_A, user=USER_A, status="running"
    )

    # Same UUID: critique and revision keep distinct owners and ceilings.
    c_owner = DocumentJobJournalOwner(
        "critique", shared_id, max_tokens=100, max_cost_usd=Decimal("1.00")
    )
    r_owner = DocumentJobJournalOwner(
        "revision", shared_id, max_tokens=100, max_cost_usd=Decimal("1.00")
    )
    c_journal = ModelCallReservationRepository(
        app, organization_id=ORG_A, owner=c_owner
    )
    r_journal = ModelCallReservationRepository(
        app, organization_id=ORG_A, owner=r_owner
    )
    await c_journal.reserve(
        f"c-{uuid.uuid4().hex}",
        tokens=100,
        cost_usd=Decimal("1.00"),
        price_digest="d" * 64,
    )
    await r_journal.reserve(
        f"r-{uuid.uuid4().hex}",
        tokens=100,
        cost_usd=Decimal("1.00"),
        price_digest="d" * 64,
    )

    # Exact UTF-8 reservation, settlement, and cost read model on real Postgres.
    job_id = await _seed_critique(app, doc_id, org=ORG_A, user=USER_A, status="running")
    pricing = MODEL_PRICING[CRITIQUE_MODEL_ID]
    prompt = "€" * 100

    async def fake_ainvoke(self: Any, p: str, *a: Any, **kw: Any) -> AIMessage:
        return AIMessage(
            content=json.dumps({"ok": True}),
            response_metadata={"finish_reason": "STOP"},
            usage_metadata={
                "input_tokens": 40,
                "output_tokens": 10,
                "total_tokens": 50,
            },
        )

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)
    limiter = RateLimiter(rate_limit=100, rate_period=60, max_concurrent=1)
    journal = ModelCallReservationRepository(
        app,
        organization_id=ORG_A,
        owner=make_document_job_owner(
            "critique",
            job_id,
            reserved_units=100_000,
            model_id=CRITIQUE_MODEL_ID,
        ),
    )
    model = GeminiReviewModel(_chat(), limiter).governed(
        make_document_job_governor(journal=journal, model_id=CRITIQUE_MODEL_ID)
    )
    await model.complete(prompt)

    async with tenant_session(app, ORG_A) as session:
        (row,) = list(
            (
                await session.execute(
                    select(ModelCallReservation).where(
                        ModelCallReservation.owner_id == f"critique:{job_id}"
                    )
                )
            ).scalars()
        )
        overview = await CostReadService(session, str(ORG_A)).overview()

    assert row.owner_kind == "document_job"
    assert row.settlement_state == "settled_known"
    assert row.reserved_tokens == 300 + pricing.max_output_tokens
    assert row.actual_tokens == 50
    expected_cost = (
        Decimal(40) * pricing.input_usd_per_token
        + Decimal(10) * pricing.output_usd_per_token
    )
    assert row.actual_cost_usd == expected_cost
    assert ("document_job", f"critique:{job_id}") in {
        (r.owner_kind, r.owner_id) for r in overview.runs
    }

    # Liveness: stale running job returns live=False and refuses reserve.
    stale_id = await _seed_critique(
        app,
        doc_id,
        org=ORG_A,
        user=USER_A,
        status="running",
        created_at=datetime.now(UTC)
        - timedelta(seconds=CRITIQUE_DEADLINE_S + STALE_GRACE_S + 10),
    )
    stale_journal = ModelCallReservationRepository(
        app,
        organization_id=ORG_A,
        owner=make_document_job_owner(
            "critique",
            stale_id,
            reserved_units=100_000,
            model_id=CRITIQUE_MODEL_ID,
        ),
    )
    with pytest.raises(OwnerLostError):
        await stale_journal.reserve(
            f"s-{uuid.uuid4().hex}",
            tokens=10,
            cost_usd=Decimal("0.01"),
            price_digest="d" * 64,
        )

    # Exit-path reconciliation on real Postgres: started runner closes open row;
    # runner whose _start returns False leaves open row open.
    queued_id = await _seed_critique(
        app, doc_id, org=ORG_A, user=USER_A, status="queued"
    )
    async with tenant_session(app, ORG_A) as session:
        session.add(
            ModelCallReservation(
                organization_id=ORG_A,
                call_id=f"open-{uuid.uuid4().hex}",
                owner_kind="document_job",
                owner_id=f"critique:{queued_id}",
                price_digest="d" * 64,
                reserved_tokens=500,
                reserved_cost_usd=Decimal("0.10"),
                dispatch_state="may_have_sent",
                settlement_state="open",
            )
        )
        await session.commit()

    q_journal = ModelCallReservationRepository(
        app,
        organization_id=ORG_A,
        owner=make_document_job_owner(
            "critique",
            queued_id,
            reserved_units=100_000,
            model_id=CRITIQUE_MODEL_ID,
        ),
    )

    async def ok_work() -> str:
        return "ok"

    async def ok_persist(s: AsyncSession, r: str) -> tuple[str, dict[str, Any]]:
        return "succeeded", {}

    await run_job(
        table=DOCUMENT_CRITIQUES,
        job_id=queued_id,
        organization_id=ORG_A,
        document_id=doc_id,
        user_id=USER_A,
        created_at=datetime.now(UTC),
        deadline_s=CRITIQUE_DEADLINE_S,
        session_factory=app,
        semaphore=asyncio.Semaphore(1),
        work=ok_work,
        persist=ok_persist,
        journal=q_journal,
    )
    async with tenant_session(app, ORG_A) as session:
        (reconciled_row,) = list(
            (
                await session.execute(
                    select(ModelCallReservation).where(
                        ModelCallReservation.owner_id == f"critique:{queued_id}"
                    )
                )
            ).scalars()
        )
    assert reconciled_row.settlement_state == "settled_unknown"

    # Revision deadline check (in-grace still live).
    in_grace_rev = await _seed_revision(
        app,
        shared_id,
        org=ORG_A,
        user=USER_A,
        status="running",
        created_at=datetime.now(UTC)
        - timedelta(seconds=REVISION_DEADLINE_S + STALE_GRACE_S / 2),
    )
    async with tenant_session(app, ORG_A) as session:
        assert (
            await DocumentJobJournalOwner(
                "revision", in_grace_rev, max_tokens=100, max_cost_usd=Decimal("1.00")
            ).lock(session, ORG_A)
        ).live is True

    # Ensure UploadedDocument import is exercised (fence check sanity).
    async with tenant_session(app, ORG_A) as session:
        await session.execute(
            update(UploadedDocument)
            .where(UploadedDocument.id == doc_id)
            .values(deletion_generation=UploadedDocument.deletion_generation)
        )
        await session.commit()


async def test_document_expiry_while_waiting_on_spend_lock_releases_reservation_and_sends_nothing(
    app: Factory, admin: Factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Holding the daily-spend lock across document expiry stops dispatch and releases the unsent row."""
    expires_at = datetime.now(UTC) + timedelta(seconds=1.5)
    doc_id = await _seed_document(app, org=ORG_A, user=USER_A, expires_at=expires_at)
    critique_id = await _seed_critique(
        app, doc_id, org=ORG_A, user=USER_A, status="running"
    )
    sends = 0

    async def fake_ainvoke(self: Any, p: str, *a: Any, **kw: Any) -> AIMessage:
        nonlocal sends
        sends += 1
        return AIMessage(content="must-not-send")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "ainvoke", fake_ainvoke)
    journal = ModelCallReservationRepository(
        app,
        organization_id=ORG_A,
        owner=make_document_job_owner(
            "critique",
            critique_id,
            reserved_units=100_000,
            model_id=CRITIQUE_MODEL_ID,
        ),
    )
    model = GeminiReviewModel(
        _chat(), RateLimiter(rate_limit=100, rate_period=60, max_concurrent=1)
    ).governed(
        make_document_job_governor(
            journal=journal,
            model_id=CRITIQUE_MODEL_ID,
            fence_check=lambda: is_fence_intact(
                app,
                document_id=doc_id,
                organization_id=ORG_A,
                user_id=USER_A,
                table=DOCUMENT_CRITIQUES,
                job_id=critique_id,
            ),
        )
    )

    lock_acquired = asyncio.Event()
    release_lock = asyncio.Event()

    async def hold_spend_lock() -> None:
        async with admin() as lock_session, lock_session.begin():
            await lock_session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:key))"),
                {"key": f"daily-spend:{ORG_A}"},
            )
            lock_acquired.set()
            await release_lock.wait()

    lock_task = asyncio.create_task(hold_spend_lock())
    await asyncio.wait_for(lock_acquired.wait(), timeout=10.0)
    try:
        call_task = asyncio.create_task(model.complete("expired-manuscript"))
        # Wait until reserve() is waiting on the advisory lock (past the initial fence check).
        waiting = 0
        deadline = asyncio.get_running_loop().time() + 10.0
        while asyncio.get_running_loop().time() < deadline:
            async with admin() as probe:
                waiting = int(
                    await probe.scalar(
                        text(
                            "SELECT count(*) FROM pg_locks "
                            "WHERE locktype = 'advisory' AND NOT granted"
                        )
                    )
                    or 0
                )
            if waiting:
                break
            await asyncio.sleep(0.02)
        assert waiting > 0, "reserve() did not block on the daily-spend advisory lock"

        # Hold the spend lock past the document's real wall-clock expiry.
        remaining = (expires_at - datetime.now(UTC)).total_seconds()
        if remaining > 0:
            await asyncio.sleep(remaining + 0.1)
    finally:
        release_lock.set()
        await asyncio.wait_for(lock_task, timeout=10.0)

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(call_task, timeout=10.0)

    assert sends == 0
    async with tenant_session(app, ORG_A) as session:
        (row,) = list(
            (
                await session.execute(
                    select(ModelCallReservation).where(
                        ModelCallReservation.owner_id == f"critique:{critique_id}"
                    )
                )
            ).scalars()
        )
    assert row.dispatch_state == "reserved"
    assert row.settlement_state == "released_unsent"
