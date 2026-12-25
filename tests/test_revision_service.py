"""The revision service: reservation, consent text, the soft stop, status and counts."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.critique.model import ModelReply
from src.agents.critique.panel import KeptIssue
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.core.memory_encryption import document_cipher
from src.models.db.base import Base
from src.models.db.document_revision import DocumentRevision, RevisionItem
from src.repositories.critique_repository import CritiqueRepository
from src.repositories.revision_repository import RevisionRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services import revision_service as service
from src.services.revision.core import Outcome, Reason, RevisionResult
from src.services.revision.core import RevisionItem as CoreItem

ORG, USER = uuid.uuid4(), uuid.uuid4()
SENTENCES = [
    f"Sentence number {i} says that the effect is large in this case."
    for i in range(20)
]
TEXT = " ".join(SENTENCES)
PASS = ModelReply("VERDICT: PASS", "STOP", 1, 1)


class Clocked:
    """A model that advances a fake clock by 60 s per call and softens any window."""

    model_id = "stub"
    temperature = 0.2

    def __init__(self, now: list[float], softening: bool) -> None:
        self.now, self.softening, self.prompts = now, softening, []

    async def complete(self, prompt: str) -> ModelReply:
        import json

        self.now[0] += 60
        self.prompts.append(prompt)
        if not self.softening:
            return PASS
        window = next(s for s in SENTENCES if s in prompt)
        reply = {
            "action": "edit",
            "replacement": window.replace("large", "quite large"),
            "note": "n",
            "complete": True,
        }
        return ModelReply(json.dumps(reply), "STOP", 1, 1)


@pytest_asyncio.fixture(name="factory")
async def factory_fixture(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    monkeypatch.setattr(
        settings, "DOCUMENT_ENCRYPTION_KEY", Fernet.generate_key().decode()
    )
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/s.db")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def seed(
    factory: async_sessionmaker[AsyncSession], findings: int
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, datetime]:
    extracted = ExtractedText(TEXT, (PageSpan(1, 0, len(TEXT)),), "a" * 64, "b" * 64)
    async with factory() as session:
        document = await UploadedDocumentRepository(session, document_cipher()).create(
            organization_id=ORG,
            user_id=USER,
            filename="p.txt",
            media_type="plain",
            extracted=extracted,
            extractor_version="t",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=datetime.now(UTC) + timedelta(days=30),
        )
        critiques = CritiqueRepository(session, document_cipher())
        critique = await critiques.create(
            document_id=document.id,
            organization_id=ORG,
            user_id=USER,
            model_id="m",
            temperature=0.2,
            prompt_versions={},
            consent_text_version="v",
            consent_text_sha256="0" * 64,
            reserved_units=1,
        )
        critique.status = "succeeded"
        issues = [
            KeptIssue(
                role="claims_evidence",
                category="overclaim",
                severity="major",
                quote=s[25:35],
                raw_start=TEXT.index(s) + 25,
                raw_end=TEXT.index(s) + 35,
                page=1,
                problem="p",
                fix="f",
            )
            for s in SENTENCES[:findings]
        ]
        await critiques.add_findings(
            critique_id=critique.id, organization_id=ORG, user_id=USER, issues=issues
        )
        revision = await RevisionRepository(session, document_cipher()).create(
            critique_id=critique.id,
            organization_id=ORG,
            user_id=USER,
            model_id="m",
            temperature=0.2,
            consent_text_version="revision-consent-v1",
            consent_text_sha256="0" * 64,
            reserved_units=service.reserved_units(findings),
        )
        await session.commit()
        return document.id, critique.id, revision.id, revision.created_at


def test_the_reservation_is_windows_times_calls_times_the_call_cap() -> None:
    assert service.reserved_units(3) == 3 * 6 * 10_000
    assert service.reserved_units(20) == 1_200_000
    assert service.reserved_units(500) == 1_200_000


def test_limits_match_the_critiques_budget_and_slots() -> None:
    from src.services.critique_service import CRITIQUE_LIMITS

    limits = service.REVISION_LIMITS
    assert limits.per_user_daily == 3
    assert limits.per_org_daily_units == CRITIQUE_LIMITS.per_org_daily_units
    assert limits.global_daily_units == CRITIQUE_LIMITS.global_daily_units
    assert limits.per_org_concurrent == CRITIQUE_LIMITS.per_org_concurrent
    assert (service.REVISION_DEADLINE_S, service.REVISION_SOFT_STOP_S) == (1_200, 180)


def test_the_consent_text_states_the_bounds_and_what_is_not_sent() -> None:
    text = service.REVISION_CONSENT.text
    for fragment in (
        "20 passages",
        "1,200 characters",
        "120 requests",
        "10,000 characters",
        "The whole paper is not sent",
        "no source title reaches the model",
        "generativelanguage.googleapis.com",
    ):
        assert fragment in text


def _result(*reasons: Reason | None) -> RevisionResult:
    items = tuple(
        CoreItem(
            index=i,
            finding_id=str(i),
            outcome=Outcome.ACCEPTED if r is None else Outcome.FLAGGED,
            reason=r,
            note="",
            start=0,
            end=1,
        )
        for i, r in enumerate(reasons)
    )
    return RevisionResult(items, (), False)


@pytest.mark.parametrize(
    ("reasons", "expected"),
    [
        ((None, Reason.MODEL_FLAG), ("succeeded", None)),
        ((None, Reason.GENERATION_FAILED), ("partial", None)),
        ((None, Reason.NOT_ATTEMPTED_TIME_LIMIT), ("partial", None)),
        (
            (Reason.GENERATION_FAILED, Reason.GENERATION_FAILED),
            ("failed", "generation_failed_all"),
        ),
        (
            (Reason.GENERATION_FAILED, Reason.SIMILARITY_FLAG),
            ("failed", "generation_failed_all"),
        ),
        ((Reason.SIMILARITY_FLAG,), ("succeeded", None)),
    ],
)
def test_final_status(
    reasons: tuple[Reason | None, ...], expected: tuple[str, str | None]
) -> None:
    assert service.final_status(_result(*reasons)) == expected


async def test_the_soft_stop_persists_finished_edits_and_flags_the_rest(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id, critique_id, revision_id, created_at = await seed(factory, 20)
    now = [0.0]
    model, verifier = Clocked(now, True), Clocked(now, False)
    await service.run_revision(
        session_factory=factory,
        semaphore=asyncio.Semaphore(1),
        revision_id=revision_id,
        critique_id=critique_id,
        document_id=document_id,
        organization_id=ORG,
        user_id=USER,
        created_at=created_at,
        model=model,
        verifier=verifier,
        clock=lambda: now[0],
    )
    async with factory() as session:
        row = (await session.execute(select(DocumentRevision))).scalar_one()
        items = list((await session.execute(select(RevisionItem))).scalars())
    assert row.status == "partial" and len(items) == 20
    reasons = [i.reason for i in items if i.outcome == "flagged"]
    assert reasons and set(reasons) == {"not_attempted_time_limit"}
    accepted = [i for i in items if i.outcome == "accepted"]
    assert accepted and len(accepted) + len(reasons) == 20
    assert row.counts["accepted"] == len(accepted) and row.counts["eligible"] == 20
    # No window starts after the stop: the clock never advanced far past it.
    assert now[0] <= service.REVISION_DEADLINE_S - service.REVISION_SOFT_STOP_S + 3 * 60


async def test_a_run_without_a_clock_override_uses_the_monotonic_clock(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    import inspect

    assert (
        inspect.signature(service.run_revision).parameters["clock"].default
        is __import__("time").monotonic
    )
    assert (
        inspect.signature(service.make_work).parameters["clock"].default
        is __import__("time").monotonic
    )


def test_the_soft_stop_is_measured_from_the_rows_creation_time() -> None:
    created = datetime.now(UTC) - timedelta(seconds=500)
    stop = service._stop_at(created, lambda: 1_000.0)
    expected = 1_000.0 + (
        service.REVISION_DEADLINE_S - service.REVISION_SOFT_STOP_S - 500
    )
    assert abs(stop - expected) < 5


async def test_a_vanished_document_fails_the_run_as_critique_gone(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id, critique_id, revision_id, created_at = await seed(factory, 2)
    async with factory() as session:
        from sqlalchemy import delete

        from src.models.db.uploaded_document import UploadedDocument

        await session.execute(delete(UploadedDocument))
        await session.commit()
    now = [0.0]
    await service.run_revision(
        session_factory=factory,
        semaphore=asyncio.Semaphore(1),
        revision_id=revision_id,
        critique_id=critique_id,
        document_id=document_id,
        organization_id=ORG,
        user_id=USER,
        created_at=created_at,
        model=Clocked(now, True),
        verifier=Clocked(now, False),
    )
    async with factory() as session:
        row = (await session.execute(select(DocumentRevision))).scalar_one()
    assert (row.status, row.status_reason) == ("failed", "critique_gone")
    assert now[0] == 0


async def test_counts_name_rejections_flags_and_both_call_kinds(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    document_id, critique_id, revision_id, created_at = await seed(factory, 3)
    now = [0.0]
    revise = ModelReply("VERDICT: REVISE", "STOP", 1, 1)

    class Verifier(Clocked):
        async def complete(self, prompt: str) -> ModelReply:
            await super().complete(prompt)
            return revise

    class Generator(Clocked):
        async def complete(self, prompt: str) -> ModelReply:
            reply = await super().complete(prompt)
            payload = json.loads(reply.text)
            payload["replacement"] += " indeed" * len(self.prompts)
            return ModelReply(json.dumps(payload), "STOP", 1, 1)

    await service.run_revision(
        session_factory=factory,
        semaphore=asyncio.Semaphore(1),
        revision_id=revision_id,
        critique_id=critique_id,
        document_id=document_id,
        organization_id=ORG,
        user_id=USER,
        created_at=created_at,
        model=Generator(now, True),
        verifier=Verifier(now, False),
        clock=lambda: now[0],
    )
    async with factory() as session:
        row = (await session.execute(select(DocumentRevision))).scalar_one()
    assert row.counts["rejected"] == {"verifier_revise": 3}
    assert row.counts["verify_calls"] == 6 and row.counts["generation_calls"] == 6
    assert row.counts["accepted"] == 0 and row.counts["flags"] == 0


async def test_at_most_ten_similarity_flags_highest_token_count_first(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    from tests.test_critiques_api import make_check

    document_id, critique_id, revision_id, created_at = await seed(factory, 1)
    check_id = await make_check(factory, document_id, org=ORG, user=USER, matches=12)
    now = [0.0]
    await service.run_revision(
        session_factory=factory,
        semaphore=asyncio.Semaphore(1),
        revision_id=revision_id,
        critique_id=critique_id,
        document_id=document_id,
        organization_id=ORG,
        user_id=USER,
        created_at=created_at,
        model=Clocked(now, True),
        verifier=Clocked(now, False),
        similarity_check_id=check_id,
        clock=lambda: now[0],
    )
    async with factory() as session:
        flags = list(
            (
                await session.execute(
                    select(RevisionItem).where(
                        RevisionItem.similarity_match_id.is_not(None)
                    )
                )
            ).scalars()
        )
    assert len(flags) == 10
    assert sorted(f.raw_start for f in flags) == list(range(10))


async def test_a_stalled_call_ends_the_run_partial_and_keeps_the_accepted_edits(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.revision import core

    monkeypatch.setattr(core, "REVISION_CALL_TIMEOUT_S", 0.5)
    document_id, critique_id, revision_id, created_at = await seed(factory, 3)
    now = [0.0]

    class Stalling(Clocked):
        async def complete(self, prompt: str) -> ModelReply:
            if SENTENCES[1] in prompt:
                await asyncio.sleep(30)
            return await super().complete(prompt)

    await asyncio.wait_for(
        service.run_revision(
            session_factory=factory,
            semaphore=asyncio.Semaphore(1),
            revision_id=revision_id,
            critique_id=critique_id,
            document_id=document_id,
            organization_id=ORG,
            user_id=USER,
            created_at=created_at,
            model=Stalling(now, True),
            verifier=Clocked(now, False),
            clock=lambda: now[0],
        ),
        20,
    )
    async with factory() as session:
        row = (await session.execute(select(DocumentRevision))).scalar_one()
        items = list((await session.execute(select(RevisionItem))).scalars())
    assert row.status == "partial" and row.status_reason is None
    assert sum(i.outcome == "accepted" for i in items) == 2
    assert [i.reason for i in items if i.outcome == "flagged"] == ["generation_failed"]


async def test_a_call_timeout_during_fence_check_does_not_lock_sqlite_commits(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call timeout cancelling ``is_fence_intact`` mid-query must not leave a zombie SQLite lock."""
    import contextlib
    import contextvars
    import sqlite3
    import threading

    import aiosqlite

    from src.services.document_fence import FencedReviewModel
    from src.services.revision import core

    monkeypatch.setattr(
        settings, "DOCUMENT_ENCRYPTION_KEY", Fernet.generate_key().decode()
    )
    db_path = tmp_path / "fence_timeout.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        connect_args={"timeout": 0.2},
    )
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        document_id, critique_id, revision_id, created_at = await seed(factory, 3)

        orig_execute = aiosqlite.Cursor.execute
        orig_complete = FencedReviewModel.complete
        stall_this_call: contextvars.ContextVar[bool] = contextvars.ContextVar(
            "stall_this_call", default=False
        )
        selected_once = False
        stalled_once = False
        cursor_open = asyncio.Event()
        release_worker = threading.Event()
        loop = asyncio.get_running_loop()

        async def slow_first_fence_execute(
            self: aiosqlite.Cursor, sql: str, parameters: Any = None
        ) -> aiosqlite.Cursor:
            nonlocal stalled_once
            if (
                stall_this_call.get()
                and not stalled_once
                and "expires_at" in sql
                and "captured_deletion_generation" in sql
            ):
                stalled_once = True
                future = loop.create_future()

                def execute_then_hold() -> Any:
                    res = self._cursor.execute(sql, parameters or [])
                    # Signal the loop once the SQLite cursor is open and hold it
                    # until cancellation has been delivered to the awaiting read.
                    loop.call_soon_threadsafe(cursor_open.set)
                    release_worker.wait(timeout=5.0)
                    return res

                self._conn._tx.put_nowait((future, execute_then_hold))
                await future
                return self
            return await orig_execute(self, sql, parameters)

        async def cancel_selected_call_when_cursor_opens(
            self: FencedReviewModel, prompt: str
        ) -> ModelReply:
            nonlocal selected_once
            if selected_once:
                return await orig_complete(self, prompt)
            selected_once = True
            token = stall_this_call.set(True)
            deadline = asyncio.timeout(None)

            async def _cancel_on_open() -> None:
                await cursor_open.wait()
                deadline.reschedule(loop.time())
                for _ in range(5):
                    await asyncio.sleep(0)
                release_worker.set()

            canceller = asyncio.create_task(_cancel_on_open())
            try:
                async with deadline:
                    return await orig_complete(self, prompt)
            finally:
                stall_this_call.reset(token)
                release_worker.set()
                canceller.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await canceller

        monkeypatch.setattr(aiosqlite.Cursor, "execute", slow_first_fence_execute)
        monkeypatch.setattr(
            FencedReviewModel, "complete", cancel_selected_call_when_cursor_opens
        )
        monkeypatch.setattr(core, "REVISION_CALL_TIMEOUT_S", 5.0)

        now = [0.0]
        await asyncio.wait_for(
            service.run_revision(
                session_factory=factory,
                semaphore=asyncio.Semaphore(1),
                revision_id=revision_id,
                critique_id=critique_id,
                document_id=document_id,
                organization_id=ORG,
                user_id=USER,
                created_at=created_at,
                model=Clocked(now, True),
                verifier=Clocked(now, False),
                clock=lambda: now[0],
            ),
            20,
        )
        assert stalled_once
        # Read via an independent connection so an uncommitted pooled transaction
        # cannot mask a failed commit or lingering lock.
        conn = sqlite3.connect(db_path, timeout=0.2)
        try:
            status_row = conn.execute(
                "SELECT status, status_reason FROM document_revisions"
            ).fetchone()
            item_rows = conn.execute(
                "SELECT outcome, reason FROM revision_items"
            ).fetchall()
        finally:
            conn.close()
        assert status_row == ("partial", None)
        assert sum(outcome == "accepted" for outcome, _ in item_rows) == 2
        assert [reason for outcome, reason in item_rows if outcome == "flagged"] == [
            "generation_failed"
        ]
    finally:
        await engine.dispose()


async def test_tenant_session_rolls_back_failed_commit_instead_of_leaking_write_lock(
    tmp_path: Any,
) -> None:
    """When ``session.commit()`` fails inside ``tenant_session``, rollback releases its DB lock."""
    import gc
    import sqlite3

    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError

    from src.models.db.session import tenant_session

    db_path = tmp_path / "rollback.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}", connect_args={"timeout": 0.1}
    )
    try:
        async with engine.begin() as connection:
            await connection.execute(text("CREATE TABLE lock_probe (x INTEGER)"))
            await connection.execute(text("INSERT INTO lock_probe VALUES (1)"))
        factory = async_sessionmaker(engine, expire_on_commit=False)

        # Hold an active SQLite read statement so commit() hits OperationalError.
        reader = sqlite3.connect(db_path, timeout=0.1)
        cursor = reader.cursor()
        cursor.execute("SELECT x FROM lock_probe")

        with pytest.raises(OperationalError):
            async with tenant_session(factory, ORG) as session:
                await session.execute(text("INSERT INTO lock_probe VALUES (2)"))
                await session.commit()

        cursor.close()
        reader.close()
        del cursor, reader
        gc.collect()

        # Once the external reader is gone, a new connection must read and write freely.
        check = sqlite3.connect(db_path, timeout=0.2)
        try:
            assert check.execute("SELECT x FROM lock_probe").fetchall() == [(1,)]
            check.execute("INSERT INTO lock_probe VALUES (3)")
            check.commit()
        finally:
            check.close()
    finally:
        await engine.dispose()


async def test_postgres_fence_check_cancels_while_blocked() -> None:
    """PostgreSQL fence checks must cancel promptly while checkout or query is blocked."""
    from src.services.document_fence import is_fence_intact

    async def assert_cancels_while_blocked(
        factory: Any, entered: asyncio.Event, release: asyncio.Event
    ) -> None:
        task = asyncio.create_task(
            is_fence_intact(
                factory,
                document_id=uuid.uuid4(),
                organization_id=ORG,
                user_id=USER,
                table=DocumentRevision.__table__,
                job_id=uuid.uuid4(),
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=0.5)
            assert task in done, (
                "fence check remained blocked across cancellation instead of "
                "cancelling promptly"
            )
            assert task.cancelled()
            assert not release.is_set()
        finally:
            release.set()
            if not task.done():
                await asyncio.gather(task, return_exceptions=True)

    # 1. Blocked session checkout / factory entry.
    factory_entered = asyncio.Event()
    factory_release = asyncio.Event()

    class BlockedCheckout:
        async def __aenter__(self) -> Any:
            factory_entered.set()
            await factory_release.wait()
            raise AssertionError("blocked checkout should have been cancelled")

        async def __aexit__(self, *args: Any) -> bool:
            return False

    await assert_cancels_while_blocked(
        BlockedCheckout, factory_entered, factory_release
    )

    # 2. Blocked query on a PostgreSQL AsyncSession.
    query_entered = asyncio.Event()
    query_release = asyncio.Event()

    class BlockedPgSession(AsyncSession):
        async def execute(self, *args: Any, **kwargs: Any) -> Any:
            query_entered.set()
            await query_release.wait()
            raise AssertionError("blocked query should have been cancelled")

    engine = create_async_engine("postgresql+asyncpg://user:pass@localhost:5432/db")
    try:
        pg_factory = async_sessionmaker(
            engine, class_=BlockedPgSession, expire_on_commit=False
        )
        await assert_cancels_while_blocked(pg_factory, query_entered, query_release)
    finally:
        await engine.dispose()
