"""Real-Postgres integration tests for upload-evidence zero-copy retention.

Exercises the Alembic partial index, FORCE RLS across ``cerebro_app`` and
``cerebro_maint``, ``SELECT ... FOR SHARE`` attach-vs-delete serialization,
and all three erasure paths (user delete, retention sweep, GDPR erasure).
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
from types import SimpleNamespace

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

from src.api.routes import users as users_routes
from src.api.services.evidence_service import list_run_evidence
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.acquisition.service import SourceAcquisitionService
from src.core.acquisition.snapshots import (
    UPLOADED_DOCUMENT_URI_PREFIX,
    FilesystemSnapshotStore,
    SourcePurgedError,
)
from src.core.config import settings
from src.core.contracts import (
    ArtifactStatus,
    Evidence,
    ProducerKind,
    TrustClassification,
)
from src.core.memory_encryption import MemoryEncryption
from src.core.tools.secrets import NullSecretProvider
from src.models.db.evidence import AgentEvidence
from src.models.db.run_lifecycle import AgentRun
from src.models.db.session import tenant_session
from src.models.db.user import User
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.document_evidence_service import (
    DocumentEvidenceError,
    attach_document_as_evidence,
)
from src.services.document_ingestion import run_purge_loop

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
ORG_B = uuid.uuid4()
USER_A1 = uuid.uuid4()
USER_A2 = uuid.uuid4()
USER_B1 = uuid.uuid4()
USER_B2 = uuid.uuid4()
MANUSCRIPT = "Postgres integration manuscript text for upload evidence retention."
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
        env={**os.environ, "DATABASE_URL": url, **env},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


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
    return f"postgresql://{pg_server.username}:{pg_server.password}@{host}:{port}/{pg_server.dbname}"


@pytest_asyncio.fixture(name="migrated_url", scope="module", loop_scope="module")
async def migrated_url_fixture(admin_url: str) -> str:
    _apply_roles(admin_url)
    _run([str(ALEMBIC), "upgrade", "head"], admin_url)
    _apply_roles(admin_url)

    engine = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    async with engine.begin() as conn:
        for uid, tag, org_id in (
            (USER_A1, "a1", ORG_A),
            (USER_A2, "a2", ORG_A),
            (USER_B1, "b1", ORG_B),
            (USER_B2, "b2", ORG_B),
        ):
            async with AsyncSession(bind=conn, expire_on_commit=False) as s:
                s.add(
                    User(
                        id=uid,
                        email=f"{tag}@example.com",
                        username=f"user-{tag}",
                        hashed_password="x",
                        organization_id=org_id,
                    )
                )
                await s.flush()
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
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    run_id: str,
    cipher: MemoryEncryption,
    expires_at: datetime | None = None,
) -> uuid.UUID:
    async with tenant_session(app_factory, org_id) as session:
        session.add(
            AgentRun(
                run_id=run_id,
                tenant_id=str(org_id),
                organization_id=org_id,
                workflow_definition_id="wf-p12e",
                workflow_definition_version="1.0.0",
                routing_policy_id="rp-p12e",
                routing_policy_version="1.0.0",
                idempotency_key=f"idem-{run_id}",
                requested_by=str(user_id),
                status="running",
            )
        )
        doc = await UploadedDocumentRepository(session, cipher).create(
            organization_id=org_id,
            user_id=user_id,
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


async def test_partial_index_exists_and_round_trips_downgrade_upgrade(
    migrated_url: str,
) -> None:
    engine = create_async_engine(
        migrated_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with engine.connect() as conn:
            indexdef = (
                await conn.execute(
                    text(
                        "SELECT indexdef FROM pg_indexes "
                        "WHERE tablename = 'agent_artifacts' "
                        "AND indexname = 'idx_agent_artifact_org_upload_uri'"
                    )
                )
            ).scalar_one_or_none()
        assert indexdef is not None
        assert "uploaded-document://%" in indexdef

        _run([str(ALEMBIC), "downgrade", "e8f2a4c6d9b1"], migrated_url)
        async with engine.connect() as conn:
            gone = (
                await conn.execute(
                    text(
                        "SELECT indexdef FROM pg_indexes "
                        "WHERE tablename = 'agent_artifacts' "
                        "AND indexname = 'idx_agent_artifact_org_upload_uri'"
                    )
                )
            ).scalar_one_or_none()
        assert gone is None

        _run([str(ALEMBIC), "upgrade", "head"], migrated_url)
        _apply_roles(migrated_url)
        async with engine.connect() as conn:
            restored = (
                await conn.execute(
                    text(
                        "SELECT indexdef FROM pg_indexes "
                        "WHERE tablename = 'agent_artifacts' "
                        "AND indexname = 'idx_agent_artifact_org_upload_uri'"
                    )
                )
            ).scalar_one_or_none()
        assert restored is not None
    finally:
        await engine.dispose()


async def test_attach_for_share_user_delete_and_append_only_under_rls(
    app_engine: AsyncEngine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    cipher = MemoryEncryption(KEY, env_fallback=False)
    app_factory = async_sessionmaker(app_engine, expire_on_commit=False)

    run_id = f"run-rls-del-{uuid.uuid4().hex[:8]}"
    doc_id = await _seed_run_and_doc(
        app_factory, org_id=ORG_A, user_id=USER_A1, run_id=run_id, cipher=cipher
    )

    # Same-org non-owner and foreign org are rejected with document_not_found.
    async with tenant_session(app_factory, ORG_A) as session:
        with pytest.raises(DocumentEvidenceError) as err_same_org:
            await attach_document_as_evidence(
                session,
                cipher=cipher,
                organization_id=ORG_A,
                user_id=USER_A2,
                document_id=doc_id,
                run_id=run_id,
            )
        assert err_same_org.value.code == "document_not_found"

    async with tenant_session(app_factory, ORG_B) as session:
        with pytest.raises(DocumentEvidenceError) as err_foreign_org:
            await attach_document_as_evidence(
                session,
                cipher=cipher,
                organization_id=ORG_B,
                user_id=USER_B1,
                document_id=doc_id,
                run_id=run_id,
            )
        assert err_foreign_org.value.code == "document_not_found"

    # FOR SHARE lock blocks a concurrent delete until the attach transaction commits.
    async with tenant_session(app_factory, ORG_A) as attach_session:
        attached = await attach_document_as_evidence(
            attach_session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A1,
            document_id=doc_id,
            run_id=run_id,
            locator="char:0-8",
        )
        assert attached.created is True

        delete_completed = asyncio.Event()

        async def _concurrent_delete() -> None:
            async with tenant_session(app_factory, ORG_A) as del_session:
                deleted = await UploadedDocumentRepository(del_session, None).delete(
                    doc_id, organization_id=ORG_A, user_id=USER_A1
                )
                assert deleted is True
                await ArtifactRepository(del_session).invalidate_upload_artifacts(
                    ORG_A, [doc_id], trigger="user_delete"
                )
                await del_session.commit()
                delete_completed.set()

        deleter = asyncio.create_task(_concurrent_delete())
        await asyncio.sleep(0.15)
        assert not delete_completed.is_set()
        await attach_session.commit()
        await asyncio.wait_for(deleter, timeout=5.0)
        assert delete_completed.is_set()

    # Post-delete state under FORCE RLS: artifact invalidated, evidence immutable & source_purged.
    async with tenant_session(app_factory, ORG_A) as session:
        art = await ArtifactRepository(session).get_artifact(
            attached.snapshot_artifact_id, organization_id=ORG_A
        )
        assert art is not None
        assert art.status == ArtifactStatus.INVALIDATED.value
        assert art.storage_uri == f"{UPLOADED_DOCUMENT_URI_PREFIX}{doc_id}"
        assert art.metadata_["source_purged"] is True
        assert art.metadata_["invalidation_reason"] == "source_purged"
        assert art.metadata_["purge_trigger"] == "user_delete"

        page = await list_run_evidence(session, run_id, organization_id=str(ORG_A))
        assert len(page.items) == 1
        assert page.items[0].source_status == "source_purged"

        ev_row = (
            await session.execute(
                select(AgentEvidence).where(
                    AgentEvidence.evidence_id == attached.evidence_id
                )
            )
        ).scalar_one()
        ev_contract = Evidence(
            evidence_id=ev_row.evidence_id,
            run_id=ev_row.run_id,
            task_id=ev_row.task_id,
            source_type=ev_row.source_type,
            source_uri=ev_row.source_uri,
            snapshot_artifact_id=ev_row.snapshot_artifact_id,
            content_sha256=ev_row.content_sha256,
            locator=ev_row.locator,
            trust=TrustClassification(ev_row.trust),
            producer_kind=ProducerKind(ev_row.producer_kind),
            acquired_at=ev_row.acquired_at,
        )
        acq = SourceAcquisitionService(
            boundary=None,
            store=FilesystemSnapshotStore(root=tmp_path / "snapshots"),
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=NullSecretProvider(),
            clock=lambda: datetime.now(UTC),
        )
        with pytest.raises(SourcePurgedError):
            await acq.read_excerpt(ev_contract, organization_id=str(ORG_A))

        # Append-only trigger on agent_evidence still rejects DELETE.
        with pytest.raises(DBAPIError):
            await session.execute(
                text("DELETE FROM agent_evidence WHERE evidence_id = :eid"),
                {"eid": attached.evidence_id},
            )
        await session.rollback()


async def test_retention_purge_loop_maint_plus_app_roles_and_gdpr_erasure_under_rls(
    migrated_url: str,
    app_engine: AsyncEngine,
    maint_engine: AsyncEngine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    cipher = MemoryEncryption(KEY, env_fallback=False)
    app_factory = async_sessionmaker(app_engine, expire_on_commit=False)
    maint_factory = async_sessionmaker(maint_engine, expire_on_commit=False)

    # 1. Retention expiry: attach live, expire in DB, verify pre-sweep instant purge,
    #    then run run_purge_loop with maint_factory + app_factory!
    exp_run = f"run-rls-exp-{uuid.uuid4().hex[:8]}"
    exp_doc = await _seed_run_and_doc(
        app_factory, org_id=ORG_A, user_id=USER_A1, run_id=exp_run, cipher=cipher
    )
    async with tenant_session(app_factory, ORG_A) as session:
        exp_att = await attach_document_as_evidence(
            session,
            cipher=cipher,
            organization_id=ORG_A,
            user_id=USER_A1,
            document_id=exp_doc,
            run_id=exp_run,
        )
        await session.commit()

    # Backdate expires_at past now() as admin.
    admin_engine = create_async_engine(
        migrated_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with admin_engine.begin() as conn:
            await conn.execute(
                text("UPDATE uploaded_documents SET expires_at = :past WHERE id = :id"),
                {"past": datetime.now(UTC) - timedelta(seconds=10), "id": exp_doc},
            )

        # Instant logical expiry before sweep.
        async with tenant_session(app_factory, ORG_A) as session:
            page_pre = await list_run_evidence(
                session, exp_run, organization_id=str(ORG_A)
            )
            assert page_pre.items[0].source_status == "source_purged"

        # Physical sweep: cerebro_maint deletes expired upload; cerebro_app invalidates artifact.
        purge_task = asyncio.create_task(
            run_purge_loop(maint_factory, 10.0, app_session_factory=app_factory)
        )
        await asyncio.sleep(0.25)
        purge_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await purge_task

        async with tenant_session(app_factory, ORG_A) as session:
            art = await ArtifactRepository(session).get_artifact(
                exp_att.snapshot_artifact_id, organization_id=ORG_A
            )
            assert art is not None
            assert art.status == ArtifactStatus.INVALIDATED.value
            assert art.metadata_["purge_trigger"] == "retention_expired"

        class _Jwt:
            async def revoke_all_user_tokens(self, user_id: str) -> None:
                return None

        # 2a. Self-erasure of USER_B2 in ORG_B on an unscoped SessionDep-like session
        #     (app.current_org_id unset) under cerebro_app with FORCE RLS.
        self_gdpr_run = f"run-rls-gdpr-self-{uuid.uuid4().hex[:8]}"
        self_gdpr_doc = await _seed_run_and_doc(
            app_factory,
            org_id=ORG_B,
            user_id=USER_B2,
            run_id=self_gdpr_run,
            cipher=cipher,
        )
        async with tenant_session(app_factory, ORG_B) as session:
            self_gdpr_att = await attach_document_as_evidence(
                session,
                cipher=cipher,
                organization_id=ORG_B,
                user_id=USER_B2,
                document_id=self_gdpr_doc,
                run_id=self_gdpr_run,
            )
            await session.commit()

        async with app_factory() as session:
            self_gdpr_resp = await users_routes.delete_user_gdpr(
                USER_B2,
                db=session,
                memory_system=None,
                audit_logger=None,
                current_user=SimpleNamespace(id=USER_B2, is_superuser=False),  # type: ignore[arg-type]
                jwt_service=_Jwt(),  # type: ignore[arg-type]
            )
        assert self_gdpr_resp["deleted"]["uploaded_documents"] == 1
        assert self_gdpr_resp["upload_evidence_artifacts_invalidated"] == 1

        async with tenant_session(app_factory, ORG_B) as session:
            self_gdpr_art = await ArtifactRepository(session).get_artifact(
                self_gdpr_att.snapshot_artifact_id, organization_id=ORG_B
            )
            assert self_gdpr_art is not None
            assert self_gdpr_art.status == ArtifactStatus.INVALIDATED.value
            assert self_gdpr_art.metadata_["purge_trigger"] == "gdpr_erasure"
            page_self_gdpr = await list_run_evidence(
                session, self_gdpr_run, organization_id=str(ORG_B)
            )
            assert page_self_gdpr.items[0].source_status == "source_purged"

        # 2b. Cross-org GDPR erasure: superuser in ORG_A erasing USER_B1 in ORG_B
        #     under cerebro_app with FORCE RLS (session starts scoped to ORG_A, not ORG_B).
        gdpr_run = f"run-rls-gdpr-{uuid.uuid4().hex[:8]}"
        gdpr_doc = await _seed_run_and_doc(
            app_factory, org_id=ORG_B, user_id=USER_B1, run_id=gdpr_run, cipher=cipher
        )
        async with tenant_session(app_factory, ORG_B) as session:
            gdpr_att = await attach_document_as_evidence(
                session,
                cipher=cipher,
                organization_id=ORG_B,
                user_id=USER_B1,
                document_id=gdpr_doc,
                run_id=gdpr_run,
            )
            await session.commit()

        async with tenant_session(app_factory, ORG_A) as session:
            gdpr_resp = await users_routes.delete_user_gdpr(
                USER_B1,
                db=session,
                memory_system=None,
                audit_logger=None,
                current_user=SimpleNamespace(id=USER_A1, is_superuser=True),  # type: ignore[arg-type]
                jwt_service=_Jwt(),  # type: ignore[arg-type]
            )
        assert gdpr_resp["deleted"]["uploaded_documents"] == 1
        assert gdpr_resp["upload_evidence_artifacts_invalidated"] == 1

        async with tenant_session(app_factory, ORG_B) as session:
            gdpr_art = await ArtifactRepository(session).get_artifact(
                gdpr_att.snapshot_artifact_id, organization_id=ORG_B
            )
            assert gdpr_art is not None
            assert gdpr_art.status == ArtifactStatus.INVALIDATED.value
            assert gdpr_art.metadata_["purge_trigger"] == "gdpr_erasure"
            page_gdpr = await list_run_evidence(
                session, gdpr_run, organization_id=str(ORG_B)
            )
            assert page_gdpr.items[0].source_status == "source_purged"
    finally:
        await admin_engine.dispose()
