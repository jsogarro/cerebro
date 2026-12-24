"""Unit tests for clearing caller-supplied locator annotations on upload deletion."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import pytest_asyncio
import structlog.testing
from cryptography.fernet import Fernet
from sqlalchemy import select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.main import app
from src.api.routes import users as users_routes
from src.auth.models import TokenPayload
from src.core.acquisition.service import SourceAcquisitionService
from src.core.acquisition.snapshots import (
    FilesystemSnapshotStore,
    SourcePurgedError,
)
from src.core.config import settings
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    Evidence,
    ProducerKind,
    TrustClassification,
)
from src.core.memory_encryption import MemoryEncryption
from src.core.tools.secrets import NullSecretProvider
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.evidence import AgentEvidence
from src.models.db.run_lifecycle import AgentRun
from src.models.db.session import get_session
from src.models.db.uploaded_document import UploadedDocument
from src.models.db.user import User
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services import document_ingestion as di
from src.services.document_evidence_service import (
    DocumentEvidenceError,
    attach_document_as_evidence,
)

TOKEN = "test-token"
KEY = Fernet.generate_key().decode()
ORG_A, USER_A = uuid.uuid4(), uuid.uuid4()
ORG_B, USER_B = uuid.uuid4(), uuid.uuid4()
MANUSCRIPT = b"Aspirin reduced the risk of stroke in the trial cohort by 18 percent."
SENTINEL = "Sentinel-Heading-7f3a"
ANNOTATED_LOCATOR = f"char:0-5|heading:{SENTINEL}"
CANONICAL_LOCATOR = "char:0-5"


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
            email="caller@example.com",
            organization_id=str(Caller.org),
            jti="jti",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


class Caller:
    user, org = USER_A, ORG_A


@pytest_asyncio.fixture(name="factory")
async def factory_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    monkeypatch.setattr(settings, "DOCUMENT_UPLOADS_ENABLED", True)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/locator_r5.db")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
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

    async def override_tenant() -> TenantContext:
        return TenantContext(user_id=str(Caller.user), organization_id=str(Caller.org))

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_tenant_context] = override_tenant
    app.dependency_overrides[get_jwt_service] = _JWTService
    missing = object()
    previous_audit = getattr(app.state, "audit_logger", missing)
    previous_purge = getattr(app.state, "document_purge_active", missing)
    app.state.audit_logger = _AuditLogger()
    app.state.document_purge_active = True
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as http:
        yield http
    for dependency in (get_session, get_tenant_context, get_jwt_service):
        app.dependency_overrides.pop(dependency, None)
    if previous_audit is missing:
        del app.state.audit_logger
    else:
        app.state.audit_logger = previous_audit
    if previous_purge is missing:
        del app.state.document_purge_active
    else:
        app.state.document_purge_active = previous_purge


async def _seed_run(
    factory: async_sessionmaker[AsyncSession],
    *,
    run_id: str,
    org_id: uuid.UUID = ORG_A,
    user_id: uuid.UUID = USER_A,
) -> None:
    async with factory() as session:
        session.add(
            AgentRun(
                run_id=run_id,
                tenant_id=str(org_id),
                organization_id=org_id,
                workflow_definition_id="wf-r5",
                workflow_definition_version="1.0.0",
                routing_policy_id="rp-r5",
                routing_policy_version="1.0.0",
                idempotency_key=f"idem-{run_id}",
                requested_by=str(user_id),
                status="running",
            )
        )
        await session.commit()


async def _upload(
    client: httpx.AsyncClient,
    *,
    content: bytes = MANUSCRIPT,
    filename: str = "manuscript.txt",
) -> uuid.UUID:
    resp = await client.post(
        "/api/v1/documents",
        files={"file": (filename, content, "text/plain")},
    )
    assert resp.status_code == 201, resp.text
    return uuid.UUID(resp.json()["id"])


async def _attach(
    client: httpx.AsyncClient,
    doc_id: uuid.UUID,
    run_id: str,
    *,
    locator: str = ANNOTATED_LOCATOR,
) -> dict[str, Any]:
    resp = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={"run_id": run_id, "locator": locator},
    )
    assert resp.status_code in (200, 201), resp.text
    return resp.json()


async def _dump_agent_evidence(factory: async_sessionmaker[AsyncSession]) -> str:
    async with factory() as session:
        rows = (await session.execute(text("SELECT * FROM agent_evidence"))).all()
    return repr(rows)


async def _run_single_sweep(
    maint_factory: Any,
    *,
    app_session_factory: Any = None,
) -> None:
    """Run exactly one purge sweep and stop cleanly when the loop sleeps."""
    sweep_done = asyncio.Event()

    async def _stop_after_one_sweep(_interval: float) -> None:
        sweep_done.set()
        raise asyncio.CancelledError

    original_sleep = di.asyncio.sleep
    di.asyncio.sleep = _stop_after_one_sweep  # type: ignore[assignment]
    try:
        with pytest.raises(asyncio.CancelledError):
            await di.run_purge_loop(
                maint_factory,
                10.0,
                app_session_factory=app_session_factory,
            )
    finally:
        di.asyncio.sleep = original_sleep  # type: ignore[assignment]
    assert sweep_done.is_set()


async def test_user_delete_clears_locator_annotations(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    run_id = "run-r5-user-delete"
    await _seed_run(factory, run_id=run_id)
    doc_id = await _upload(client)
    attached = await _attach(client, doc_id, run_id)

    delete_resp = await client.delete(f"/api/v1/documents/{doc_id}")
    assert delete_resp.status_code == 204

    async with factory() as session:
        ev = await EvidenceRepository(session).get_evidence(
            attached["evidence_id"], organization_id=ORG_A
        )
    assert ev is not None
    assert ev.locator == CANONICAL_LOCATOR
    assert SENTINEL not in await _dump_agent_evidence(factory)


async def test_account_erasure_clears_locator_annotations(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    run_id = "run-r5-erasure"
    async with factory() as session:
        session.add(
            User(
                id=USER_A,
                email="erasure@example.com",
                username="erasure-user",
                hashed_password="x",
                organization_id=ORG_A,
            )
        )
        await session.commit()
    await _seed_run(factory, run_id=run_id)
    doc_id = await _upload(client)
    attached = await _attach(client, doc_id, run_id)

    class _Jwt:
        async def revoke_all_user_tokens(self, user_id: str) -> None:
            return None

    async with factory() as session:
        resp = await users_routes.delete_user_gdpr(
            USER_A,
            db=session,
            memory_system=None,
            audit_logger=None,
            current_user=SimpleNamespace(id=USER_A, is_superuser=False),  # type: ignore[arg-type]
            jwt_service=_Jwt(),  # type: ignore[arg-type]
        )
    assert resp["deleted"]["uploaded_documents"] == 1

    async with factory() as session:
        ev = await EvidenceRepository(session).get_evidence(
            attached["evidence_id"], organization_id=ORG_A
        )
    assert ev is not None
    assert ev.locator == CANONICAL_LOCATOR
    assert SENTINEL not in await _dump_agent_evidence(factory)


@pytest.mark.parametrize("with_app_factory", [True, False])
async def test_retention_purge_clears_locator_annotations(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    with_app_factory: bool,
) -> None:
    run_id = f"run-r5-purge-{with_app_factory}"
    await _seed_run(factory, run_id=run_id)
    doc_id = await _upload(client)
    attached = await _attach(client, doc_id, run_id)

    async with factory() as session:
        await session.execute(
            update(UploadedDocument)
            .where(UploadedDocument.id == doc_id)
            .values(expires_at=datetime.now(UTC) - timedelta(seconds=10))
        )
        await session.commit()

    await _run_single_sweep(
        factory,
        app_session_factory=factory if with_app_factory else None,
    )

    async with factory() as session:
        remaining = (await session.execute(select(UploadedDocument.id))).scalars().all()
        ev = await EvidenceRepository(session).get_evidence(
            attached["evidence_id"], organization_id=ORG_A
        )
    assert remaining == []
    assert ev is not None
    assert ev.locator == CANONICAL_LOCATOR
    assert SENTINEL not in await _dump_agent_evidence(factory)


async def test_retention_purge_keeps_failing_org_and_retries_next_sweep(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_run(factory, run_id="run-r5-order-a", org_id=ORG_A, user_id=USER_A)
    await _seed_run(factory, run_id="run-r5-order-b", org_id=ORG_B, user_id=USER_B)

    Caller.user, Caller.org = USER_A, ORG_A
    doc_a = await _upload(client, filename="a.txt")
    att_a = await _attach(client, doc_a, "run-r5-order-a")

    Caller.user, Caller.org = USER_B, ORG_B
    doc_b = await _upload(client, filename="b.txt")
    att_b = await _attach(client, doc_b, "run-r5-order-b")

    async with factory() as session:
        await session.execute(
            update(UploadedDocument).values(
                expires_at=datetime.now(UTC) - timedelta(seconds=10)
            )
        )
        await session.commit()

    real_clear = EvidenceRepository.clear_upload_locator_annotations
    fail_org_a = True

    async def _flaky_clear(
        self: EvidenceRepository,
        organization_id: Any,
        document_ids: Any,
    ) -> int:
        if fail_org_a and organization_id == ORG_A:
            raise OperationalError("clear failed", {}, Exception())
        return await real_clear(self, organization_id, document_ids)

    monkeypatch.setattr(
        EvidenceRepository, "clear_upload_locator_annotations", _flaky_clear
    )

    with structlog.testing.capture_logs() as logs:
        await _run_single_sweep(factory, app_session_factory=factory)

    async with factory() as session:
        remaining = (await session.execute(select(UploadedDocument.id))).scalars().all()
        ev_a = await EvidenceRepository(session).get_evidence(
            att_a["evidence_id"], organization_id=ORG_A
        )
        ev_b = await EvidenceRepository(session).get_evidence(
            att_b["evidence_id"], organization_id=ORG_B
        )
    assert remaining == [doc_a]
    assert ev_a is not None and ev_a.locator == ANNOTATED_LOCATOR
    assert ev_b is not None and ev_b.locator == CANONICAL_LOCATOR
    assert str(ORG_A) in repr(logs) and "OperationalError" in repr(logs)

    fail_org_a = False
    await _run_single_sweep(factory, app_session_factory=factory)

    async with factory() as session:
        remaining_after = (
            (await session.execute(select(UploadedDocument.id))).scalars().all()
        )
        ev_a_after = await EvidenceRepository(session).get_evidence(
            att_a["evidence_id"], organization_id=ORG_A
        )
    assert remaining_after == []
    assert ev_a_after is not None and ev_a_after.locator == CANONICAL_LOCATOR
    assert SENTINEL not in await _dump_agent_evidence(factory)


async def test_retention_purge_commits_clear_before_purge_delete(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "run-r5-observed-order"
    await _seed_run(factory, run_id=run_id)
    doc_id = await _upload(client)
    await _attach(client, doc_id, run_id)

    async with factory() as session:
        await session.execute(
            update(UploadedDocument).values(
                expires_at=datetime.now(UTC) - timedelta(seconds=10)
            )
        )
        await session.commit()

    events: list[tuple[str, Any]] = []
    real_clear = EvidenceRepository.clear_upload_locator_annotations
    real_purge = UploadedDocumentRepository.purge_expired

    async def _recording_clear(
        self: EvidenceRepository,
        organization_id: Any,
        document_ids: Any,
    ) -> int:
        res = await real_clear(self, organization_id, document_ids)
        events.append(("clear", tuple(document_ids)))
        return res

    async def _recording_purge(
        self: UploadedDocumentRepository,
        now: datetime,
        *,
        document_ids: Any = None,
        on_fenced: Any = None,
    ) -> Any:
        events.append(("purge", tuple(sorted(document_ids or ()))))
        return await real_purge(
            self, now, document_ids=document_ids, on_fenced=on_fenced
        )

    class _TrackingSession:
        def __init__(self, inner: AsyncSession, label: str) -> None:
            self._inner = inner
            self._label = label

        async def __aenter__(self) -> _TrackingSession:
            await self._inner.__aenter__()
            return self

        async def __aexit__(self, *args: Any) -> Any:
            return await self._inner.__aexit__(*args)

        async def commit(self) -> None:
            await self._inner.commit()
            events.append((f"{self._label}_commit", None))

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(
        EvidenceRepository, "clear_upload_locator_annotations", _recording_clear
    )
    monkeypatch.setattr(UploadedDocumentRepository, "purge_expired", _recording_purge)

    await _run_single_sweep(
        lambda: _TrackingSession(factory(), "maint"),
        app_session_factory=lambda: _TrackingSession(factory(), "app"),
    )

    clear_idx = next(i for i, e in enumerate(events) if e == ("clear", (doc_id,)))
    app_commit_idx = next(
        i for i, e in enumerate(events) if i > clear_idx and e[0] == "app_commit"
    )
    purge_idx = next(i for i, e in enumerate(events) if e == ("purge", (doc_id,)))
    assert clear_idx < app_commit_idx < purge_idx


async def test_retention_purge_skips_document_expired_between_list_and_purge(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "run-r5-between-steps"
    await _seed_run(factory, run_id=run_id)
    doc_first = await _upload(client, filename="first.txt")
    doc_late = await _upload(client, filename="late.txt")
    att_first = await _attach(client, doc_first, run_id)
    att_late = await _attach(client, doc_late, run_id)

    async with factory() as session:
        await session.execute(
            update(UploadedDocument)
            .where(UploadedDocument.id == doc_first)
            .values(expires_at=datetime.now(UTC) - timedelta(seconds=10))
        )
        await session.commit()

    real_clear_step = di._clear_expired_upload_annotations

    async def _expire_late_after_clear_step(
        app_factory: Any,
        expired_rows: Any,
    ) -> set[uuid.UUID]:
        cleared = await real_clear_step(app_factory, expired_rows)
        async with factory() as side:
            await side.execute(
                update(UploadedDocument)
                .where(UploadedDocument.id == doc_late)
                .values(expires_at=datetime.now(UTC) - timedelta(seconds=10))
            )
            await side.commit()
        return cleared

    monkeypatch.setattr(
        di,
        "_clear_expired_upload_annotations",
        _expire_late_after_clear_step,
    )

    await _run_single_sweep(factory, app_session_factory=factory)

    async with factory() as session:
        remaining = (await session.execute(select(UploadedDocument.id))).scalars().all()
        ev_first = await EvidenceRepository(session).get_evidence(
            att_first["evidence_id"], organization_id=ORG_A
        )
        ev_late = await EvidenceRepository(session).get_evidence(
            att_late["evidence_id"], organization_id=ORG_A
        )
    assert remaining == [doc_late]
    assert ev_first is not None and ev_first.locator == CANONICAL_LOCATOR
    assert ev_late is not None and ev_late.locator == ANNOTATED_LOCATOR


async def test_purge_expired_with_document_ids_still_requires_expired(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    doc_id = await _upload(client)
    async with factory() as session:
        purged = await UploadedDocumentRepository(session, None).purge_expired(
            datetime.now(UTC), document_ids={doc_id}
        )
        await session.commit()
    assert int(purged) == 0
    async with factory() as session:
        remaining = (await session.execute(select(UploadedDocument.id))).scalars().all()
    assert remaining == [doc_id]


async def test_clear_scope_only_updates_annotated_rows_of_deleted_upload(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    run_id = "run-r5-scope"
    await _seed_run(factory, run_id=run_id)
    doc_deleted = await _upload(client, filename="deleted.txt")
    doc_kept = await _upload(client, filename="kept.txt")

    att_annotated = await _attach(
        client, doc_deleted, run_id, locator=ANNOTATED_LOCATOR
    )
    att_canonical = await _attach(client, doc_deleted, run_id, locator="char:5-10")
    att_other_upload = await _attach(
        client, doc_kept, run_id, locator="char:0-5|heading:Keep-Other-Upload"
    )

    # Seed a public evidence row with an annotation in the same run and org.
    now = datetime.now(UTC)
    public_sha = hashlib.sha256(b"public-body").hexdigest()
    public_locator = "bytes:0-64|page:7"
    async with factory() as session:
        task_id = att_annotated["task_id"]
        await ArtifactRepository(session).create_artifact(
            Artifact(
                artifact_id="art-public-scope",
                run_id=run_id,
                task_id=task_id,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri="file:///tmp/public",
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
                evidence_id="ev-public-scope",
                run_id=run_id,
                task_id=task_id,
                source_type="search_result",
                source_uri="https://example.org/paper",
                snapshot_artifact_id="art-public-scope",
                content_sha256=public_sha,
                locator=public_locator,
                trust=TrustClassification.EXTERNAL_UNTRUSTED,
                producer_kind=ProducerKind.SYSTEM,
                acquired_at=now,
            ),
            organization_id=ORG_A,
        )
        await session.commit()

    async with factory() as session:
        cleared = await EvidenceRepository(session).clear_upload_locator_annotations(
            ORG_A, [doc_deleted]
        )
        await session.commit()
    assert cleared == 1

    async with factory() as session:
        repo = EvidenceRepository(session)
        ev_ann = await repo.get_evidence(
            att_annotated["evidence_id"], organization_id=ORG_A
        )
        ev_can = await repo.get_evidence(
            att_canonical["evidence_id"], organization_id=ORG_A
        )
        ev_other = await repo.get_evidence(
            att_other_upload["evidence_id"], organization_id=ORG_A
        )
        ev_pub = await repo.get_evidence("ev-public-scope", organization_id=ORG_A)

    assert ev_ann is not None and ev_ann.locator == CANONICAL_LOCATOR
    assert ev_can is not None and ev_can.locator == "char:5-10"
    assert (
        ev_other is not None
        and ev_other.locator == "char:0-5|heading:Keep-Other-Upload"
    )
    assert ev_pub is not None and ev_pub.locator == public_locator


async def test_clear_leaves_every_other_column_identical_and_read_raises_purged(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    run_id = "run-r5-identical"
    await _seed_run(factory, run_id=run_id)
    doc_id = await _upload(client)
    attached = await _attach(client, doc_id, run_id)

    cols = [col.name for col in AgentEvidence.__table__.columns]

    async with factory() as session:
        before_row = await EvidenceRepository(session).get_evidence(
            attached["evidence_id"], organization_id=ORG_A
        )
        assert before_row is not None
        before = {col: getattr(before_row, col) for col in cols}

    resp = await client.delete(f"/api/v1/documents/{doc_id}")
    assert resp.status_code == 204

    async with factory() as session:
        after_row = await EvidenceRepository(session).get_evidence(
            attached["evidence_id"], organization_id=ORG_A
        )
        assert after_row is not None
        after = {col: getattr(after_row, col) for col in cols}

        assert after["locator"] == CANONICAL_LOCATOR
        for col in cols:
            if col != "locator":
                assert after[col] == before[col], f"column {col} changed"

        acquired_at = (
            after_row.acquired_at
            if after_row.acquired_at.tzinfo
            else after_row.acquired_at.replace(tzinfo=UTC)
        )
        ev_contract = Evidence(
            evidence_id=after_row.evidence_id,
            run_id=after_row.run_id,
            task_id=after_row.task_id,
            source_type=after_row.source_type,
            source_uri=after_row.source_uri,
            snapshot_artifact_id=after_row.snapshot_artifact_id,
            content_sha256=after_row.content_sha256,
            locator=after_row.locator,
            trust=TrustClassification(after_row.trust),
            producer_kind=ProducerKind(after_row.producer_kind),
            acquired_at=acquired_at,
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


async def test_user_delete_rollback_preserves_annotation(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    run_id = "run-r5-rollback"
    await _seed_run(factory, run_id=run_id)
    doc_id = await _upload(client)
    attached = await _attach(client, doc_id, run_id)

    in_tx_locator: str | None = None

    async def failing_commit_session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            real_commit = session.commit

            async def _boom() -> None:
                nonlocal in_tx_locator
                in_tx_row = await EvidenceRepository(session).get_evidence(
                    attached["evidence_id"], organization_id=ORG_A
                )
                in_tx_locator = in_tx_row.locator if in_tx_row is not None else None
                await session.rollback()
                raise OperationalError("forced rollback", {}, Exception())

            session.commit = _boom  # type: ignore[method-assign]
            try:
                yield session
            finally:
                session.commit = real_commit  # type: ignore[method-assign]

    previous = app.dependency_overrides[get_session]
    app.dependency_overrides[get_session] = failing_commit_session
    try:
        with pytest.raises(OperationalError):
            await client.delete(f"/api/v1/documents/{doc_id}")
    finally:
        app.dependency_overrides[get_session] = previous

    assert in_tx_locator == CANONICAL_LOCATOR

    async with factory() as session:
        ev = await EvidenceRepository(session).get_evidence(
            attached["evidence_id"], organization_id=ORG_A
        )
    assert ev is not None
    assert ev.locator == ANNOTATED_LOCATOR


@pytest.mark.parametrize(
    ("first_locator", "second_locator"),
    [
        (CANONICAL_LOCATOR, ANNOTATED_LOCATOR),
        (ANNOTATED_LOCATOR, "char:0-5|heading:Sentinel-Heading-9b1c"),
    ],
    ids=["canonical_and_annotated", "two_different_annotations"],
)
@pytest.mark.parametrize("path", ["user_delete", "gdpr_erasure", "retention_purge"])
async def test_duplicate_span_annotations_do_not_block_deletion(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    first_locator: str,
    second_locator: str,
    path: str,
) -> None:
    run_id = f"run-r5-dup-{path}-{uuid.uuid4().hex[:8]}"
    if path == "gdpr_erasure":
        async with factory() as session:
            session.add(
                User(
                    id=USER_A,
                    email="dup-erasure@example.com",
                    username="dup-erasure-user",
                    hashed_password="x",
                    organization_id=ORG_A,
                )
            )
            await session.commit()
    await _seed_run(factory, run_id=run_id)
    doc_id = await _upload(client)

    first = await _attach(client, doc_id, run_id, locator=first_locator)
    second = await _attach(client, doc_id, run_id, locator=second_locator)
    assert first["evidence_id"] != second["evidence_id"]

    # Attachment idempotency still returns the original row without duplicating it.
    replay = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={"run_id": run_id, "locator": first_locator},
    )
    assert replay.status_code == 200, replay.text
    assert replay.json()["evidence_id"] == first["evidence_id"]

    if path == "user_delete":
        resp = await client.delete(f"/api/v1/documents/{doc_id}")
        assert resp.status_code == 204
    elif path == "gdpr_erasure":

        class _Jwt:
            async def revoke_all_user_tokens(self, user_id: str) -> None:
                return None

        async with factory() as session:
            erasure = await users_routes.delete_user_gdpr(
                USER_A,
                db=session,
                memory_system=None,
                audit_logger=None,
                current_user=SimpleNamespace(id=USER_A, is_superuser=False),  # type: ignore[arg-type]
                jwt_service=_Jwt(),  # type: ignore[arg-type]
            )
        assert erasure["deleted"]["uploaded_documents"] == 1
    else:
        async with factory() as session:
            await session.execute(
                update(UploadedDocument)
                .where(UploadedDocument.id == doc_id)
                .values(expires_at=datetime.now(UTC) - timedelta(seconds=10))
            )
            await session.commit()
        await _run_single_sweep(factory, app_session_factory=factory)

    async with factory() as session:
        remaining = (await session.execute(select(UploadedDocument.id))).scalars().all()
        repo = EvidenceRepository(session)
        ev_first = await repo.get_evidence(
            first["evidence_id"], organization_id=ORG_A
        )
        ev_second = await repo.get_evidence(
            second["evidence_id"], organization_id=ORG_A
        )
    assert remaining == []
    assert ev_first is not None and ev_first.locator == CANONICAL_LOCATOR
    assert ev_second is not None and ev_second.locator == CANONICAL_LOCATOR
    dump = await _dump_agent_evidence(factory)
    assert SENTINEL not in dump
    assert "Sentinel-Heading-9b1c" not in dump


async def test_delayed_attach_rechecks_expiry_after_lock_and_refuses_expired_upload(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    run_id = "run-r5-delayed-attach"
    await _seed_run(factory, run_id=run_id)
    doc_id = await _upload(client)

    expires_at = datetime.now(UTC) + timedelta(milliseconds=80)
    async with factory() as session:
        await session.execute(
            update(UploadedDocument)
            .where(UploadedDocument.id == doc_id)
            .values(expires_at=expires_at)
        )
        await session.commit()

    cipher = MemoryEncryption(KEY, env_fallback=False)
    delayed = False

    async with factory() as attach_session:
        real_execute = attach_session.execute

        async def _delayed_execute(statement: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal delayed
            if not delayed and "uploaded_documents" in str(statement):
                delayed = True
                # Advance past expires_at and commit the retention clear step
                # after get_owned_for_share already bound its pre-lock timestamp.
                while datetime.now(UTC) <= expires_at:
                    await asyncio.sleep(0.02)
                cleared = await di._clear_expired_upload_annotations(
                    factory, [(doc_id, ORG_A)]
                )
                assert cleared == {doc_id}
            return await real_execute(statement, *args, **kwargs)

        attach_session.execute = _delayed_execute  # type: ignore[method-assign]
        with pytest.raises(DocumentEvidenceError) as exc_info:
            await attach_document_as_evidence(
                attach_session,
                cipher=cipher,
                organization_id=ORG_A,
                user_id=USER_A,
                document_id=doc_id,
                run_id=run_id,
                locator=ANNOTATED_LOCATOR,
            )
        assert exc_info.value.code == "document_not_found"

    assert delayed is True

    # Maintenance purge removes the cleared document; no annotated row exists.
    async with factory() as maint_session:
        purged = await UploadedDocumentRepository(maint_session, None).purge_expired(
            datetime.now(UTC), document_ids={doc_id}
        )
        await maint_session.commit()
    assert int(purged) == 1
    assert SENTINEL not in await _dump_agent_evidence(factory)


async def test_repeated_clear_in_same_session_with_loaded_row_succeeds(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    run_id = "run-r5-repeated-clear"
    await _seed_run(factory, run_id=run_id)
    doc_id = await _upload(client)
    attached = await _attach(client, doc_id, run_id)

    async with factory() as session:
        repo = EvidenceRepository(session)
        # Keep the ORM row loaded in the session's identity map across both calls.
        loaded = await repo.get_evidence(
            attached["evidence_id"], organization_id=ORG_A
        )
        assert loaded is not None and loaded.locator == ANNOTATED_LOCATOR

        first_count = await repo.clear_upload_locator_annotations(ORG_A, [doc_id])
        second_count = await repo.clear_upload_locator_annotations(ORG_A, [doc_id])
        refreshed = await repo.get_evidence(
            attached["evidence_id"], organization_id=ORG_A
        )
        await session.commit()

    assert first_count == 1
    assert second_count == 0
    assert refreshed is not None and refreshed.locator == CANONICAL_LOCATOR


def test_trigger_migration_compares_old_span_columns_not_new() -> None:
    """Directly kill mutation 8(e): comparing NEW span columns instead of OLD.

    Because the trigger's ``to_jsonb(NEW) - 'locator' = to_jsonb(OLD) - 'locator'``
    guard independently rejects any edit to ``locator_scheme``, ``locator_start``,
    or ``locator_end``, a single-row UPDATE cannot distinguish a trigger mutated
    to compare ``NEW`` span columns from one comparing ``OLD``. Inspect the
    migration's emitted trigger SQL directly so the mutation fails immediately.
    """
    migration_path = (
        Path(__file__).resolve().parents[3]
        / "alembic"
        / "versions"
        / "c7e4f1a2b9d0_allow_clearing_upload_locator_annotations.py"
    )
    source = migration_path.read_text()
    normalized = " ".join(source.lower().split())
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
