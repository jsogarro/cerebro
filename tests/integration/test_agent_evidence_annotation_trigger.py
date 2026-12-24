"""Real-PostgreSQL integration tests for R5 upload locator annotation clearing.

Exercises the ``reject_agent_evidence_mutation()`` trigger function, every
refused mutation shape, Alembic upgrade/downgrade round-trip, and the
``FOR SHARE`` / ``FOR UPDATE`` in-flight attach vs retention-purge race under
``cerebro_app`` and ``cerebro_maint`` with FORCE RLS.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.core.contracts import (
    AbsentEvidenceReason,
    Artifact,
    ArtifactStatus,
    ClaimSupport,
    ClaimSupportStatus,
    Evidence,
    ProducerKind,
    TrustClassification,
)
from src.core.memory_encryption import MemoryEncryption
from src.models.db.run_lifecycle import AgentRun
from src.models.db.session import tenant_session
from src.models.db.uploaded_document import UploadedDocument
from src.models.db.user import User
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services import document_ingestion as di
from src.services.document_evidence_service import attach_document_as_evidence

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
PASSWORDS = {
    "cerebro_migrator": "migrator-pw",
    "cerebro_app": "app-pw",
    "cerebro_maint": "maint-pw",
}
KEY = Fernet.generate_key().decode()
ORG_A = uuid.uuid4()
USER_A = uuid.uuid4()
MANUSCRIPT = "PostgreSQL integration manuscript text for upload locator annotations."
MANUSCRIPT_SHA = hashlib.sha256(MANUSCRIPT.encode("utf-8")).hexdigest()


@pytest_asyncio.fixture(autouse=True)
async def cleanup_database() -> AsyncIterator[None]:
    yield


@pytest_asyncio.fixture(autouse=True)
async def cleanup_redis() -> AsyncIterator[None]:
    yield


def _run(command: list[str], url: str, **env: str) -> None:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "DATABASE_URL": url,
            "MIGRATION_DATABASE_URL": url,
            **env,
        },
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


def test_run_pins_migration_database_url_over_inherited_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_url = "postgresql://container_user:pw@127.0.0.1:55432/container_db"
    monkeypatch.setenv(
        "MIGRATION_DATABASE_URL",
        "postgresql://unrelated:pw@other-host:5432/unrelated_db",
    )
    _run(
        [
            sys.executable,
            "-c",
            (
                "import os; "
                f"assert os.environ['DATABASE_URL'] == {target_url!r}; "
                f"assert os.environ['MIGRATION_DATABASE_URL'] == {target_url!r}"
            ),
        ],
        target_url,
    )


def _apply_roles(url: str) -> None:
    _run(
        [sys.executable, "docker/apply_roles.py"],
        url,
        ROLES_ADMIN_DATABASE_URL=url,
        CEREBRO_MIGRATOR_PASSWORD=PASSWORDS["cerebro_migrator"],
        CEREBRO_APP_PASSWORD=PASSWORDS["cerebro_app"],
        CEREBRO_MAINT_PASSWORD=PASSWORDS["cerebro_maint"],
    )


def _role_url(admin_url: str, role: str) -> str:
    rest = admin_url.split("@", 1)[1]
    return f"postgresql+asyncpg://{role}:{PASSWORDS[role]}@{rest}"


@pytest.fixture(name="pg_server", scope="module")
def pg_server_fixture() -> Iterator[PostgresContainer]:
    with PostgresContainer(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest.fixture(name="admin_url", scope="module")
def admin_url_fixture(pg_server: PostgresContainer) -> str:
    host = pg_server.get_container_host_ip()
    port = pg_server.get_exposed_port(5432)
    return (
        f"postgresql://{pg_server.username}:{pg_server.password}"
        f"@{host}:{port}/{pg_server.dbname}"
    )


@pytest_asyncio.fixture(name="migrated_url", scope="module", loop_scope="module")
async def migrated_url_fixture(admin_url: str) -> str:
    _apply_roles(admin_url)
    _run([str(ALEMBIC), "upgrade", "head"], admin_url)
    _apply_roles(admin_url)

    engine = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    async with (
        engine.begin() as conn,
        AsyncSession(bind=conn, expire_on_commit=False) as session,
    ):
        session.add(
            User(
                id=USER_A,
                email="r5-pg@example.com",
                username="r5-pg-user",
                hashed_password="x",
                organization_id=ORG_A,
            )
        )
        await session.flush()
    await engine.dispose()
    return admin_url


@pytest_asyncio.fixture(name="app_engine")
async def app_engine_fixture(migrated_url: str) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(_role_url(migrated_url, "cerebro_app"))
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture(name="maint_engine")
async def maint_engine_fixture(migrated_url: str) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(_role_url(migrated_url, "cerebro_maint"))
    yield engine
    await engine.dispose()


def _extracted() -> ExtractedText:
    return ExtractedText(
        text=MANUSCRIPT,
        pages=(PageSpan(1, 0, len(MANUSCRIPT)),),
        text_sha256=MANUSCRIPT_SHA,
        source_sha256=MANUSCRIPT_SHA,
    )


async def _seed_run_and_doc(
    app_factory: async_sessionmaker[AsyncSession],
    *,
    run_id: str,
    cipher: MemoryEncryption,
    expires_at: datetime | None = None,
) -> uuid.UUID:
    async with tenant_session(app_factory, ORG_A) as session:
        session.add(
            AgentRun(
                run_id=run_id,
                tenant_id=str(ORG_A),
                organization_id=ORG_A,
                workflow_definition_id="wf-r5-pg",
                workflow_definition_version="1.0.0",
                routing_policy_id="rp-r5-pg",
                routing_policy_version="1.0.0",
                idempotency_key=f"idem-{run_id}",
                requested_by=str(USER_A),
                status="running",
            )
        )
        doc = await UploadedDocumentRepository(session, cipher).create(
            organization_id=ORG_A,
            user_id=USER_A,
            filename="manuscript.txt",
            media_type="plain",
            extracted=_extracted(),
            extractor_version="text-utf8/normalizer-1",
            invisible_chars_removed=0,
            declared_authors=["Author"],
            expires_at=expires_at or datetime.now(UTC) + timedelta(days=7),
        )
        await session.commit()
        return doc.id


async def _assert_append_only_error(
    session: AsyncSession, statement: Any, params: dict[str, Any]
) -> None:
    with pytest.raises(DBAPIError) as exc_info:
        async with session.begin_nested():
            await session.execute(statement, params)
    orig = exc_info.value.orig
    assert "append-only" in str(exc_info.value)
    assert getattr(orig, "sqlstate", None) == "23001"


async def test_trigger_allows_only_canonical_upload_locator_clear_and_rejects_rest(
    app_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    cipher = MemoryEncryption(KEY, env_fallback=False)
    app_factory = async_sessionmaker(app_engine, expire_on_commit=False)

    run_id = f"run-r5-trigger-{uuid.uuid4().hex[:8]}"
    doc_id = await _seed_run_and_doc(app_factory, run_id=run_id, cipher=cipher)

    async with tenant_session(app_factory, ORG_A) as session:
        att_ann = await attach_document_as_evidence(
            session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A,
            document_id=doc_id,
            run_id=run_id,
            locator="char:0-5|heading:Sentinel-Trigger-1a2b",
        )
        att_extra_ann = await attach_document_as_evidence(
            session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A,
            document_id=doc_id,
            run_id=run_id,
            locator="char:10-15|heading:Sentinel-Trigger-Extra",
        )
        att_canon = await attach_document_as_evidence(
            session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A,
            document_id=doc_id,
            run_id=run_id,
            locator="char:5-10",
        )

        now = datetime.now(UTC)
        public_sha = hashlib.sha256(b"public-text").hexdigest()
        pub_art_id = f"art-pub-{uuid.uuid4().hex[:8]}"
        pub_ev_id = f"ev-pub-{uuid.uuid4().hex[:8]}"
        await ArtifactRepository(session).create_artifact(
            Artifact(
                artifact_id=pub_art_id,
                run_id=run_id,
                task_id=att_ann.task_id,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri="file:///tmp/public-trigger",
                content_sha256=public_sha,
                status=ArtifactStatus.FINAL,
                trust=TrustClassification.EXTERNAL_UNTRUSTED,
                producer="search",
                producer_kind=ProducerKind.SYSTEM,
                created_at=now,
            ),
            organization_id=ORG_A,
        )
        await EvidenceRepository(session).record_evidence(
            Evidence(
                evidence_id=pub_ev_id,
                run_id=run_id,
                task_id=att_ann.task_id,
                source_type="search_result",
                source_uri="https://example.org/paper",
                snapshot_artifact_id=pub_art_id,
                content_sha256=public_sha,
                locator="bytes:0-64|page:7",
                trust=TrustClassification.EXTERNAL_UNTRUSTED,
                producer_kind=ProducerKind.SYSTEM,
                acquired_at=now,
            ),
            organization_id=ORG_A,
        )

        cs_id = f"cs-{uuid.uuid4().hex[:8]}"
        await ClaimSupportRepository(session).record_claim_support(
            ClaimSupport(
                claim_support_id=cs_id,
                run_id=run_id,
                artifact_id=pub_art_id,
                claim_id="claim-1",
                claim_text="Synthetic claim for trigger verification.",
                status=ClaimSupportStatus.UNSUPPORTED,
                absent_evidence_reason=AbsentEvidenceReason.NOT_ATTEMPTED,
                evidence_ids=(),
                explanation="initial",
                evaluator_id="test-evaluator",
                evaluator_version="1.0.0",
                producer_kind=ProducerKind.SYSTEM,
                evaluated_at=now,
            ),
            organization_id=ORG_A,
        )
        await session.commit()

    # 1. Refused shapes on agent_evidence and agent_claim_supports.
    async with tenant_session(app_factory, ORG_A) as session:
        # Non-uploaded_document source_type cannot be cleared.
        await _assert_append_only_error(
            session,
            text(
                "UPDATE agent_evidence SET locator = 'bytes:0-64' "
                "WHERE evidence_id = :eid"
            ),
            {"eid": pub_ev_id},
        )
        # Different span fails.
        await _assert_append_only_error(
            session,
            text(
                "UPDATE agent_evidence SET locator = 'char:0-6' "
                "WHERE evidence_id = :eid"
            ),
            {"eid": att_ann.evidence_id},
        )
        # Changing span columns alongside locator fails (blocked by both the
        # canonical-span check and the no-other-column JSON equality guard).
        await _assert_append_only_error(
            session,
            text(
                "UPDATE agent_evidence SET locator = 'char:0-9', locator_end = 9 "
                "WHERE evidence_id = :eid"
            ),
            {"eid": att_ann.evidence_id},
        )
        # Adding an annotation to a canonical row fails.
        await _assert_append_only_error(
            session,
            text(
                "UPDATE agent_evidence SET locator = 'char:5-10|heading:Injected' "
                "WHERE evidence_id = :eid"
            ),
            {"eid": att_canon.evidence_id},
        )
        # Clearing update with one more column changed (trust) fails.
        await _assert_append_only_error(
            session,
            text(
                "UPDATE agent_evidence "
                "SET locator = 'char:10-15', trust = 'external_untrusted' "
                "WHERE evidence_id = :eid"
            ),
            {"eid": att_extra_ann.evidence_id},
        )
        # Any DELETE on agent_evidence fails.
        await _assert_append_only_error(
            session,
            text("DELETE FROM agent_evidence WHERE evidence_id = :eid"),
            {"eid": att_ann.evidence_id},
        )
        # agent_claim_supports trigger is untouched and still rejects UPDATE.
        await _assert_append_only_error(
            session,
            text(
                "UPDATE agent_claim_supports SET status = 'disputed' "
                "WHERE claim_support_id = :csid"
            ),
            {"csid": cs_id},
        )

        # 2. The clearing statement itself succeeds.
        cleared = await EvidenceRepository(session).clear_upload_locator_annotations(
            ORG_A, [doc_id]
        )
        await session.commit()
    assert cleared == 2

    async with tenant_session(app_factory, ORG_A) as session:
        repo = EvidenceRepository(session)
        ev1 = await repo.get_evidence(att_ann.evidence_id, organization_id=ORG_A)
        ev2 = await repo.get_evidence(att_extra_ann.evidence_id, organization_id=ORG_A)
        ev_pub = await repo.get_evidence(pub_ev_id, organization_id=ORG_A)
    assert ev1 is not None and ev1.locator == "char:0-5"
    assert ev2 is not None and ev2.locator == "char:10-15"
    assert ev_pub is not None and ev_pub.locator == "bytes:0-64|page:7"

    # 3. Verify the installed trigger function compares NEW.locator against OLD
    # span columns (not NEW); because the JSON equality guard independently
    # rejects span-column edits, black-box UPDATEs alone cannot distinguish a
    # NEW-vs-OLD comparison mutation.
    async with app_engine.connect() as conn:
        fn_def = (
            await conn.execute(
                text(
                    "SELECT pg_get_functiondef(oid) FROM pg_proc "
                    "WHERE proname = 'reject_agent_evidence_mutation'"
                )
            )
        ).scalar_one()
    _assert_trigger_compares_old_span(fn_def)


def _assert_trigger_compares_old_span(function_sql: str) -> None:
    normalized = " ".join(function_sql.lower().split())
    assert "old.source_type = 'uploaded_document'" in normalized
    assert (
        "new.locator = old.locator_scheme || ':' || old.locator_start || '-' || old.locator_end"
        in normalized
    )
    for forbidden in (
        "new.source_type",
        "new.locator_scheme",
        "new.locator_start",
        "new.locator_end",
    ):
        assert forbidden not in normalized, f"trigger must compare OLD, not {forbidden}"


async def test_inflight_attach_waits_and_is_cleared_before_retention_purge(
    app_engine: AsyncEngine,
    maint_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    cipher = MemoryEncryption(KEY, env_fallback=False)
    app_factory = async_sessionmaker(app_engine, expire_on_commit=False)
    maint_factory = async_sessionmaker(maint_engine, expire_on_commit=False)

    sentinel = "Sentinel-Inflight-9c2b"
    run_id = f"run-r5-inflight-{uuid.uuid4().hex[:8]}"
    expires_at = datetime.now(UTC) + timedelta(milliseconds=600)
    doc_id = await _seed_run_and_doc(
        app_factory,
        run_id=run_id,
        cipher=cipher,
        expires_at=expires_at,
    )

    sweep_done = asyncio.Event()
    clear_started = asyncio.Event()
    clear_finished = asyncio.Event()
    purge_entered = asyncio.Event()
    pre_delete_locator: str | None = None
    pre_delete_rows_repr: str | None = None
    attached_evidence_id: str | None = None

    real_clear_step = di._clear_expired_upload_annotations
    real_purge_expired = UploadedDocumentRepository.purge_expired

    async def _observing_clear(
        app_session_factory: Any,
        expired_rows: list[tuple[uuid.UUID, uuid.UUID]],
    ) -> set[uuid.UUID]:
        clear_started.set()
        cleared_ids = await real_clear_step(app_session_factory, expired_rows)
        clear_finished.set()
        return cleared_ids

    async def _observing_purge(
        self: UploadedDocumentRepository,
        now: datetime,
        *,
        document_ids: Any = None,
        on_fenced: Any = None,
    ) -> Any:
        purge_entered.set()

        async def _check_before_delete() -> None:
            nonlocal pre_delete_locator, pre_delete_rows_repr
            if on_fenced is not None:
                await on_fenced()
            async with tenant_session(app_factory, ORG_A) as check_session:
                assert attached_evidence_id is not None
                ev_before = await EvidenceRepository(check_session).get_evidence(
                    attached_evidence_id, organization_id=ORG_A
                )
                rows_before = (
                    await check_session.execute(text("SELECT * FROM agent_evidence"))
                ).all()
            pre_delete_locator = ev_before.locator if ev_before is not None else None
            pre_delete_rows_repr = repr(rows_before)

        return await real_purge_expired(
            self,
            now,
            document_ids=document_ids,
            on_fenced=_check_before_delete,
        )

    monkeypatch.setattr(di, "_clear_expired_upload_annotations", _observing_clear)
    monkeypatch.setattr(UploadedDocumentRepository, "purge_expired", _observing_purge)

    real_sleep = asyncio.sleep

    async def _one_sweep() -> None:
        async def _stop(interval: float) -> None:
            if interval != 10.0:
                await real_sleep(interval)
                return
            sweep_done.set()
            raise asyncio.CancelledError

        di.asyncio.sleep = _stop  # type: ignore[assignment]
        try:
            with pytest.raises(asyncio.CancelledError):
                await di.run_purge_loop(
                    maint_factory,
                    10.0,
                    app_session_factory=app_factory,
                )
        finally:
            di.asyncio.sleep = real_sleep  # type: ignore[assignment]

    async with tenant_session(app_factory, ORG_A) as attach_session:
        # Attach passes expiry check and acquires FOR SHARE on uploaded_documents.
        attached = await attach_document_as_evidence(
            attach_session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A,
            document_id=doc_id,
            run_id=run_id,
            locator=f"char:0-5|heading:{sentinel}",
        )
        assert attached.created is True
        attached_evidence_id = attached.evidence_id

        # Wait until both Python clock and Postgres now() are past expires_at.
        while True:
            async with maint_factory() as check_session:
                pg_now = (
                    await check_session.execute(text("SELECT now()"))
                ).scalar_one()
            if datetime.now(UTC) > expires_at and pg_now > expires_at:
                break
            await asyncio.sleep(0.05)

        sweep_task = asyncio.create_task(_one_sweep())
        await asyncio.wait_for(clear_started.wait(), timeout=5.0)
        await real_sleep(0.2)
        # Step b's lock_documents FOR UPDATE itself must be blocked by attach's
        # FOR SHARE, so step b cannot finish and step c cannot start yet.
        assert not clear_finished.is_set()
        assert not purge_entered.is_set()
        assert not sweep_done.is_set()

        await attach_session.commit()
        await asyncio.wait_for(sweep_task, timeout=10.0)
        assert clear_finished.is_set()
        assert purge_entered.is_set()
        assert sweep_done.is_set()

    # Evidence must already be canonical before the maintenance DELETE runs,
    # independent of post-purge invalidation in step d.
    assert pre_delete_locator == "char:0-5"
    assert pre_delete_rows_repr is not None
    assert sentinel not in pre_delete_rows_repr

    async with tenant_session(app_factory, ORG_A) as session:
        remaining = (
            await session.execute(
                select(UploadedDocument.id).where(UploadedDocument.id == doc_id)
            )
        ).scalar_one_or_none()
        ev = await EvidenceRepository(session).get_evidence(
            attached.evidence_id, organization_id=ORG_A
        )
        art = await ArtifactRepository(session).get_artifact(
            attached.snapshot_artifact_id, organization_id=ORG_A
        )
        rows = (await session.execute(text("SELECT * FROM agent_evidence"))).all()

    assert remaining is None
    assert ev is not None and ev.locator == "char:0-5"
    assert sentinel not in repr(rows)
    assert art is not None and art.status == ArtifactStatus.INVALIDATED.value
    assert art.metadata_["purge_trigger"] == "retention_expired"


async def test_migration_upgrade_downgrade_restores_original_trigger(
    migrated_url: str,
    app_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    cipher = MemoryEncryption(KEY, env_fallback=False)
    app_factory = async_sessionmaker(app_engine, expire_on_commit=False)

    run_id = f"run-r5-mig-{uuid.uuid4().hex[:8]}"
    doc_id = await _seed_run_and_doc(app_factory, run_id=run_id, cipher=cipher)
    async with tenant_session(app_factory, ORG_A) as session:
        attached = await attach_document_as_evidence(
            session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A,
            document_id=doc_id,
            run_id=run_id,
            locator="char:0-5|heading:Sentinel-Mig-4d5e",
        )
        await session.commit()

    admin_engine = create_async_engine(
        migrated_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:

        async def _trigger_func(table_name: str, trigger_name: str) -> str | None:
            async with admin_engine.connect() as conn:
                return (
                    await conn.execute(
                        text(
                            "SELECT p.proname "
                            "FROM pg_trigger t "
                            "JOIN pg_class c ON c.oid = t.tgrelid "
                            "JOIN pg_proc p ON p.oid = t.tgfoid "
                            "WHERE c.relname = :tbl AND t.tgname = :trg "
                            "AND NOT t.tgisinternal"
                        ),
                        {"tbl": table_name, "trg": trigger_name},
                    )
                ).scalar_one_or_none()

        assert (
            await _trigger_func("agent_evidence", "agent_evidence_append_only")
            == "reject_agent_evidence_mutation"
        )
        assert (
            await _trigger_func(
                "agent_claim_supports", "agent_claim_supports_append_only"
            )
            == "reject_append_only_mutation"
        )

        # Downgrade to previous head restores original trigger and drops new function.
        _run([str(ALEMBIC), "downgrade", "b2c3d4e5f6a7"], migrated_url)
        assert (
            await _trigger_func("agent_evidence", "agent_evidence_append_only")
            == "reject_append_only_mutation"
        )
        async with admin_engine.connect() as conn:
            fn_exists = (
                await conn.execute(
                    text(
                        "SELECT count(*) FROM pg_proc "
                        "WHERE proname = 'reject_agent_evidence_mutation'"
                    )
                )
            ).scalar_one()
        assert fn_exists == 0

        # Clearing UPDATE is rejected again under the original trigger.
        async with tenant_session(app_factory, ORG_A) as session:
            await _assert_append_only_error(
                session,
                text(
                    "UPDATE agent_evidence SET locator = 'char:0-5' "
                    "WHERE evidence_id = :eid"
                ),
                {"eid": attached.evidence_id},
            )

        # Re-upgrade back to head restores the new trigger function.
        _run([str(ALEMBIC), "upgrade", "head"], migrated_url)
        _apply_roles(migrated_url)
        assert (
            await _trigger_func("agent_evidence", "agent_evidence_append_only")
            == "reject_agent_evidence_mutation"
        )
    finally:
        await admin_engine.dispose()


async def test_colliding_span_annotations_clear_cleanly_on_postgres(
    app_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    cipher = MemoryEncryption(KEY, env_fallback=False)
    app_factory = async_sessionmaker(app_engine, expire_on_commit=False)

    run_id = f"run-r5-dup-pg-{uuid.uuid4().hex[:8]}"
    doc_id = await _seed_run_and_doc(app_factory, run_id=run_id, cipher=cipher)

    async with tenant_session(app_factory, ORG_A) as session:
        att_canon = await attach_document_as_evidence(
            session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A,
            document_id=doc_id,
            run_id=run_id,
            locator="char:0-5",
        )
        att_ann_a = await attach_document_as_evidence(
            session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A,
            document_id=doc_id,
            run_id=run_id,
            locator="char:0-5|heading:Sentinel-PG-A",
        )
        att_ann_b = await attach_document_as_evidence(
            session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A,
            document_id=doc_id,
            run_id=run_id,
            locator="char:0-5|heading:Sentinel-PG-B",
        )
        await session.commit()

    async with tenant_session(app_factory, ORG_A) as session:
        cleared = await EvidenceRepository(session).clear_upload_locator_annotations(
            ORG_A, [doc_id]
        )
        await session.commit()
    assert cleared == 2

    async with tenant_session(app_factory, ORG_A) as session:
        repo = EvidenceRepository(session)
        ev_c = await repo.get_evidence(att_canon.evidence_id, organization_id=ORG_A)
        ev_a = await repo.get_evidence(att_ann_a.evidence_id, organization_id=ORG_A)
        ev_b = await repo.get_evidence(att_ann_b.evidence_id, organization_id=ORG_A)
    assert ev_c is not None and ev_c.locator == "char:0-5"
    assert ev_a is not None and ev_a.locator == "char:0-5"
    assert ev_b is not None and ev_b.locator == "char:0-5"
