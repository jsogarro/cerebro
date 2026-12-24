"""Unit tests for zero-copy uploaded-document run evidence and retention."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.main import app
from src.api.routes import users as users_routes
from src.api.services.claim_support_evaluation_service import (
    ClaimSupportEvaluationService,
)
from src.api.services.evidence_service import list_run_evidence
from src.auth.models import TokenPayload
from src.core.acquisition.service import SourceAcquisitionService
from src.core.acquisition.snapshots import (
    UPLOADED_DOCUMENT_URI_PREFIX,
    FilesystemSnapshotStore,
    SnapshotIntegrityError,
    SourcePurgedError,
)
from src.core.config import settings
from src.core.contracts import (
    AbsentEvidenceReason,
    Artifact,
    ArtifactStatus,
    ClaimSupportStatus,
    EvaluationStatus,
    Evidence,
    ProducerKind,
    TrustClassification,
)
from src.core.evaluation.fixture_support import (
    EvidenceExcerpt,
    FixtureManifest,
    judge,
)
from src.core.evaluation.registry import EvaluationContext
from src.core.memory_encryption import DocumentEncryptionUnavailable, MemoryEncryption
from src.core.tools.secrets import NullSecretProvider
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.evidence import AgentEvidence
from src.models.db.run_lifecycle import AgentRun, AgentRunTask
from src.models.db.session import get_session
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.document_ingestion import run_purge_loop

TOKEN = "test-token"
KEY = Fernet.generate_key().decode()
ORG_A, USER_A = uuid.uuid4(), uuid.uuid4()
ORG_B, USER_B = uuid.uuid4(), uuid.uuid4()
MANUSCRIPT = b"Aspirin reduced the risk of stroke in the trial cohort by 18 percent."
MANUSCRIPT_TEXT = MANUSCRIPT.decode("utf-8")
MANUSCRIPT_SHA = hashlib.sha256(MANUSCRIPT).hexdigest()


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
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/evidence.db")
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
    previous = getattr(app.state, "audit_logger", missing)
    app.state.audit_logger = _AuditLogger()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as http:
        yield http
    for dependency in (get_session, get_tenant_context, get_jwt_service):
        app.dependency_overrides.pop(dependency, None)
    if previous is missing:
        del app.state.audit_logger
    else:
        app.state.audit_logger = previous


async def _seed_run(
    factory: async_sessionmaker[AsyncSession],
    *,
    run_id: str,
    org_id: uuid.UUID = ORG_A,
    status: str = "running",
    task_id: str | None = None,
) -> None:
    async with factory() as session:
        session.add(
            AgentRun(
                run_id=run_id,
                tenant_id=str(org_id),
                organization_id=org_id,
                workflow_definition_id="wf-1",
                workflow_definition_version="1.0.0",
                routing_policy_id="rp-1",
                routing_policy_version="1.0.0",
                idempotency_key=f"idem-{run_id}",
                requested_by=str(USER_A),
                status=status,
            )
        )
        if task_id is not None:
            session.add(
                AgentRunTask(
                    task_id=task_id,
                    run_id=run_id,
                    organization_id=org_id,
                    task_key="custom-task",
                    task_type="analysis",
                    objective="Analyze uploaded document",
                    idempotency_key=f"task-idem-{task_id}",
                    status="running",
                )
            )
        await session.commit()


async def _upload(
    client: httpx.AsyncClient,
    content: bytes = MANUSCRIPT,
    filename: str = "secret-draft.txt",
    declared_authors: str = '["Dr. Secret Author"]',
) -> str:
    response = await client.post(
        "/api/v1/documents",
        files={"file": (filename, content, "text/plain")},
        data={"declared_authors": declared_authors},
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def test_attach_zero_copy_idempotent_no_pii_and_commits_before_responding(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _seed_run(factory, run_id="run-1")
    doc_id = await _upload(client)

    first = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={"run_id": "run-1"},
    )
    assert first.status_code == 201, first.text
    assert first.headers.get("cache-control") == "no-store"
    body = first.json()
    assert body["run_id"] == "run-1"
    assert body["document_id"] == doc_id
    assert body["source_type"] == "uploaded_document"
    assert body["source_uri"] == f"{UPLOADED_DOCUMENT_URI_PREFIX}{doc_id}"
    assert body["content_sha256"] == MANUSCRIPT_SHA
    assert body["locator"] == f"char:0-{len(MANUSCRIPT_TEXT)}"
    assert body["trust"] == "user_supplied"
    assert body["source_status"] == "available"
    assert MANUSCRIPT_TEXT not in first.text
    assert "secret-draft.txt" not in first.text
    assert "Dr. Secret Author" not in first.text

    # Zero plaintext files created under SOURCE_SNAPSHOT_DIR.
    snap_dir = tmp_path / "snapshots"
    assert not snap_dir.exists() or list(snap_dir.rglob("*")) == []

    # Idempotent replay returns 200 with identical evidence_id.
    replay = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={"run_id": "run-1"},
    )
    assert replay.status_code == 200, replay.text
    assert replay.headers.get("cache-control") == "no-store"
    assert replay.json()["evidence_id"] == body["evidence_id"]

    # Artifact metadata holds only non-PII structural fields.
    async with factory() as session:
        artifact = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.artifact_id == body["snapshot_artifact_id"]
                )
            )
        ).scalar_one()
        assert artifact.storage_uri == f"{UPLOADED_DOCUMENT_URI_PREFIX}{doc_id}"
        assert artifact.trust == TrustClassification.USER_SUPPLIED.value
        assert artifact.producer == "document_upload"
        assert artifact.producer_kind == ProducerKind.SYSTEM.value
        forbidden = {"filename", "declared_authors", "user_id", "text", "excerpt"}
        assert forbidden.isdisjoint(set(artifact.metadata_))
        assert "secret-draft" not in json.dumps(artifact.metadata_)
        assert "Secret Author" not in json.dumps(artifact.metadata_)
        assert MANUSCRIPT_TEXT not in json.dumps(artifact.metadata_)

        # Explicit locator + explicit task_id on the same run reuses snapshot artifact.
        page = await list_run_evidence(session, "run-1", organization_id=str(ORG_A))
        assert len(page.items) == 1
        assert page.items[0].source_status == "available"
        assert page.items[0].content_sha256 == MANUSCRIPT_SHA


async def test_attach_supports_explicit_task_id_and_custom_locator(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed_run(factory, run_id="run-custom", task_id="task-custom-1")
    doc_id = await _upload(client)

    response = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={
            "run_id": "run-custom",
            "task_id": "task-custom-1",
            "locator": "char:0-7",
        },
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["task_id"] == "task-custom-1"
    assert body["locator"] == "char:0-7"

    # Replaying without task_id returns 200 with existing.task_id and creates zero orphan tasks.
    replay = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={"run_id": "run-custom", "locator": "char:0-7"},
    )
    assert replay.status_code == 200, replay.text
    assert replay.json()["evidence_id"] == body["evidence_id"]
    assert replay.json()["task_id"] == "task-custom-1"

    async with factory() as session:
        task_ids = (
            (
                await session.execute(
                    select(AgentRunTask.task_id).where(
                        AgentRunTask.run_id == "run-custom"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert task_ids == ["task-custom-1"]

    # Explicit unknown task_id is still rejected even when the evidence already exists.
    bad_replay = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={
            "run_id": "run-custom",
            "task_id": "no-such-task",
            "locator": "char:0-7",
        },
    )
    assert bad_replay.status_code == 404
    assert bad_replay.headers.get("cache-control") == "no-store"


async def test_attach_precondition_errors_set_cache_control_no_store(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_run(factory, run_id="run-pre")
    doc_id = await _upload(client)

    monkeypatch.setattr(settings, "DOCUMENT_UPLOADS_ENABLED", False)
    disabled = await client.post(
        f"/api/v1/documents/{doc_id}/evidence", json={"run_id": "run-pre"}
    )
    assert disabled.status_code == 404
    assert disabled.headers.get("cache-control") == "no-store"
    monkeypatch.setattr(settings, "DOCUMENT_UPLOADS_ENABLED", True)

    app.state.document_purge_active = False
    try:
        no_retention = await client.post(
            f"/api/v1/documents/{doc_id}/evidence", json={"run_id": "run-pre"}
        )
    finally:
        del app.state.document_purge_active
    assert no_retention.status_code == 503
    assert no_retention.headers.get("cache-control") == "no-store"

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", "")
    no_key = await client.post(
        f"/api/v1/documents/{doc_id}/evidence", json={"run_id": "run-pre"}
    )
    assert no_key.status_code == 503
    assert no_key.headers.get("cache-control") == "no-store"
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)

    previous_tenant = app.dependency_overrides[get_tenant_context]

    async def bad_tenant() -> TenantContext:
        return TenantContext(user_id="not-a-uuid", organization_id=str(ORG_A))

    app.dependency_overrides[get_tenant_context] = bad_tenant
    try:
        bad_claims = await client.post(
            f"/api/v1/documents/{doc_id}/evidence", json={"run_id": "run-pre"}
        )
    finally:
        app.dependency_overrides[get_tenant_context] = previous_tenant
    assert bad_claims.status_code == 403
    assert bad_claims.headers.get("cache-control") == "no-store"


async def test_attach_authorization_run_state_and_locator_validation(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed_run(factory, run_id="run-active", org_id=ORG_A, status="running")
    await _seed_run(factory, run_id="run-terminal", org_id=ORG_A, status="succeeded")
    await _seed_run(factory, run_id="run-cancelling", org_id=ORG_A, status="cancelling")
    await _seed_run(factory, run_id="run-org-b", org_id=ORG_B, status="running")
    doc_id = await _upload(client)

    # Same-org non-owner and foreign-org caller both receive 404.
    for user, org in ((USER_B, ORG_A), (USER_A, ORG_B), (USER_B, ORG_B)):
        Caller.user, Caller.org = user, org
        resp = await client.post(
            f"/api/v1/documents/{doc_id}/evidence",
            json={"run_id": "run-active"},
        )
        assert resp.status_code == 404

    Caller.user, Caller.org = USER_A, ORG_A

    # Foreign or missing run -> 404.
    assert (
        await client.post(
            f"/api/v1/documents/{doc_id}/evidence",
            json={"run_id": "run-org-b"},
        )
    ).status_code == 404
    assert (
        await client.post(
            f"/api/v1/documents/{doc_id}/evidence",
            json={"run_id": "run-missing"},
        )
    ).status_code == 404

    # Unknown task_id -> 404.
    assert (
        await client.post(
            f"/api/v1/documents/{doc_id}/evidence",
            json={"run_id": "run-active", "task_id": "no-such-task"},
        )
    ).status_code == 404

    # Terminal and cancelling runs -> 409 run_not_accepting_evidence.
    for blocked_run in ("run-terminal", "run-cancelling"):
        resp = await client.post(
            f"/api/v1/documents/{doc_id}/evidence",
            json={"run_id": blocked_run},
        )
        assert resp.status_code == 409
        assert resp.json()["error"]["code"] == "run_not_accepting_evidence"

    # Invalid locator grammar -> 422 invalid_locator.
    bad_syntax = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={"run_id": "run-active", "locator": "not-a-locator"},
    )
    assert bad_syntax.status_code == 422
    assert bad_syntax.json()["error"]["code"] == "invalid_locator"

    # Out-of-range locator -> 422 unresolvable_locator.
    out_of_range = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={"run_id": "run-active", "locator": "char:0-99999"},
    )
    assert out_of_range.status_code == 422
    assert out_of_range.json()["error"]["code"] == "unresolvable_locator"


async def test_user_delete_invalidates_artifact_flips_source_status_and_blocks_read_excerpt(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _seed_run(factory, run_id="run-del")
    doc_id = await _upload(client)
    attached = (
        await client.post(
            f"/api/v1/documents/{doc_id}/evidence",
            json={"run_id": "run-del", "locator": "char:0-7"},
        )
    ).json()

    # Before delete: read_excerpt resolves verbatim redacted span from encrypted DB.
    async with factory() as session:
        ev_row = (
            await session.execute(
                select(AgentEvidence).where(
                    AgentEvidence.evidence_id == attached["evidence_id"]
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
            acquired_at=(
                ev_row.acquired_at
                if ev_row.acquired_at.tzinfo is not None
                else ev_row.acquired_at.replace(tzinfo=UTC)
            ),
        )
        acq = SourceAcquisitionService(
            boundary=None,
            store=FilesystemSnapshotStore(root=tmp_path / "snapshots"),
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=NullSecretProvider(),
            clock=lambda: datetime.now(UTC),
        )
        assert (
            await acq.read_excerpt(ev_contract, organization_id=str(ORG_A)) == "Aspirin"
        )

    # Delete the upload -> artifact invalidated in same transaction.
    deleted = await client.delete(f"/api/v1/documents/{doc_id}")
    assert deleted.status_code == 204

    async with factory() as session:
        artifact = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.artifact_id == attached["snapshot_artifact_id"]
                )
            )
        ).scalar_one()
        assert artifact.status == ArtifactStatus.INVALIDATED.value
        assert artifact.metadata_["source_purged"] is True
        assert artifact.metadata_["invalidation_reason"] == "source_purged"
        assert artifact.metadata_["purge_trigger"] == "user_delete"
        assert "purged_at" in artifact.metadata_

        # Evidence row stays untouched (append-only); listing marks source_purged.
        page = await list_run_evidence(session, "run-del", organization_id=str(ORG_A))
        assert len(page.items) == 1
        assert page.items[0].content_sha256 == MANUSCRIPT_SHA
        assert page.items[0].source_status == "source_purged"

        # read_excerpt raises SourcePurgedError, NOT SnapshotIntegrityError.
        acq = SourceAcquisitionService(
            boundary=None,
            store=FilesystemSnapshotStore(root=tmp_path / "snapshots"),
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=NullSecretProvider(),
            clock=lambda: datetime.now(UTC),
        )
        with pytest.raises(SourcePurgedError) as exc_info:
            await acq.read_excerpt(ev_contract, organization_id=str(ORG_A))
        assert not isinstance(exc_info.value, SnapshotIntegrityError)


async def test_expiry_before_and_after_purge_loop_and_gdpr_erasure(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _seed_run(factory, run_id="run-exp")
    await _seed_run(factory, run_id="run-gdpr")
    exp_doc = await _upload(client)
    gdpr_doc = await _upload(client)

    exp_att = (
        await client.post(
            f"/api/v1/documents/{exp_doc}/evidence", json={"run_id": "run-exp"}
        )
    ).json()
    gdpr_att = (
        await client.post(
            f"/api/v1/documents/{gdpr_doc}/evidence", json={"run_id": "run-gdpr"}
        )
    ).json()

    # Logical expiry BEFORE sweep: expires_at <= now() flips source_status immediately.
    async with factory() as session:
        await session.execute(
            text("UPDATE uploaded_documents SET expires_at = :past WHERE id = :id"),
            {"past": datetime.now(UTC) - timedelta(seconds=5), "id": exp_doc},
        )
        await session.commit()

    async with factory() as session:
        page_before_sweep = await list_run_evidence(
            session, "run-exp", organization_id=str(ORG_A)
        )
        assert page_before_sweep.items[0].source_status == "source_purged"
        # Artifact is still 'final' before sweep, yet read_excerpt still raises SourcePurgedError.
        ev_row = (
            await session.execute(
                select(AgentEvidence).where(
                    AgentEvidence.evidence_id == exp_att["evidence_id"]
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
            acquired_at=(
                ev_row.acquired_at
                if ev_row.acquired_at.tzinfo is not None
                else ev_row.acquired_at.replace(tzinfo=UTC)
            ),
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

    # Physical sweep via run_purge_loop invalidates artifact with retention_expired.
    task = asyncio.create_task(
        run_purge_loop(factory, 10.0, app_session_factory=factory)
    )

    # Wait for the first sweep rather than a fixed slice: a loaded runner can
    # take longer than any short sleep to finish it.
    async def _swept() -> bool:
        async with factory() as session:
            status = await session.scalar(
                select(AgentArtifact.status).where(
                    AgentArtifact.artifact_id == exp_att["snapshot_artifact_id"]
                )
            )
            return status == ArtifactStatus.INVALIDATED.value

    async with asyncio.timeout(10):
        while not await _swept():
            await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    async with factory() as session:
        exp_artifact = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.artifact_id == exp_att["snapshot_artifact_id"]
                )
            )
        ).scalar_one()
        assert exp_artifact.status == ArtifactStatus.INVALIDATED.value
        assert exp_artifact.metadata_["purge_trigger"] == "retention_expired"

    # GDPR erasure deletes remaining upload and invalidates its artifact in same tx.
    class _Jwt:
        async def revoke_all_user_tokens(self, user_id: str) -> None:
            return None

    async with factory() as session:
        gdpr_body = await users_routes.delete_user_gdpr(
            USER_A,
            db=session,
            memory_system=None,
            current_user=SimpleNamespace(id=USER_A, is_superuser=False),  # type: ignore[arg-type]
            jwt_service=_Jwt(),  # type: ignore[arg-type]
            audit_logger=None,
        )
    assert gdpr_body["upload_evidence_artifacts_invalidated"] == 1
    assert gdpr_body["deleted"]["uploaded_documents"] == 1
    assert "agent_evidence" in gdpr_body["not_erased"]

    async with factory() as session:
        gdpr_artifact = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.artifact_id == gdpr_att["snapshot_artifact_id"]
                )
            )
        ).scalar_one()
        assert gdpr_artifact.status == ArtifactStatus.INVALIDATED.value
        assert gdpr_artifact.metadata_["purge_trigger"] == "gdpr_erasure"
        page_gdpr = await list_run_evidence(
            session, "run-gdpr", organization_id=str(ORG_A)
        )
        assert page_gdpr.items[0].source_status == "source_purged"


async def test_claim_support_evaluation_handles_purged_upload_as_source_inaccessible(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    claim_text = "Aspirin reduced stroke risk by 18 percent."
    manifest_json = json.dumps(
        {
            "manifest_id": "upload-m",
            "entries": [
                {
                    "claim_text": claim_text,
                    "status": "supported",
                    "evidence_sha256": MANUSCRIPT_SHA,
                    "quote": "reduced the risk of stroke in the trial cohort by 18 percent",
                    "explanation": "Matches manuscript.",
                }
            ],
        }
    )
    manifest = FixtureManifest.from_json(
        manifest_json, hashlib.sha256(manifest_json.encode()).hexdigest()
    )

    # Pure judge check for source_purged.
    purged_judgement = judge(
        manifest,
        [("c1", claim_text)],
        [EvidenceExcerpt("ev-1", MANUSCRIPT_SHA, None, source_purged=True)],
        evaluated_at=datetime.now(UTC),
    )
    assert purged_judgement.integrity_failures == 0
    (verdict,) = purged_judgement.verdicts
    assert verdict.status is ClaimSupportStatus.UNSUPPORTED
    assert verdict.evidence_ids == ()
    assert verdict.absent_evidence_reason is AbsentEvidenceReason.SOURCE_INACCESSIBLE
    assert "source_purged" in verdict.explanation

    # End-to-end service evaluation before and after delete.
    await _seed_run(factory, run_id="run-eval")
    doc_id = await _upload(client)
    attach_resp = await client.post(
        f"/api/v1/documents/{doc_id}/evidence", json={"run_id": "run-eval"}
    )
    assert attach_resp.status_code == 201

    report_text = claim_text
    report_sha = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
    now = datetime.now(UTC)
    async with factory() as session:
        await ArtifactRepository(session).create_artifact(
            Artifact(
                artifact_id="report-eval",
                run_id="run-eval",
                kind="research_report",
                media_type="text/plain",
                storage_uri="memory://artifacts/report-eval",
                content_sha256=report_sha,
                status=ArtifactStatus.FINAL,
                trust=TrustClassification.DERIVED_UNTRUSTED,
                producer="test",
                producer_kind=ProducerKind.SYSTEM,
                created_at=now,
                metadata={"content": report_text},
            ),
            organization_id=ORG_A,
        )
        await session.commit()

    evaluator = ClaimSupportEvaluationService(
        manifest, FilesystemSnapshotStore(root=tmp_path / "snapshots")
    )

    # Pass 1 (before delete): live encrypted upload supports the claim.
    async with factory() as session:
        ctx1 = EvaluationContext(
            session=session,
            organization_id=ORG_A,
            run_id="run-eval",
            task_id="task-eval",
            artifact_id="report-eval",
            trigger="before-delete",
            completed_at=now,
            claims=(),
        )
        (res1,) = await evaluator.evaluate(ctx1)
        await session.commit()
    assert res1.status is EvaluationStatus.PASSED

    # Delete the upload -> Pass 2 records UNSUPPORTED / SOURCE_INACCESSIBLE cleanly,
    # while historical Pass 1 row remains readable.
    assert (await client.delete(f"/api/v1/documents/{doc_id}")).status_code == 204
    async with factory() as session:
        ctx2 = EvaluationContext(
            session=session,
            organization_id=ORG_A,
            run_id="run-eval",
            task_id="task-eval",
            artifact_id="report-eval",
            trigger="after-delete",
            completed_at=now + timedelta(seconds=10),
            claims=(),
        )
        (res2,) = await evaluator.evaluate(ctx2)
        await session.commit()
        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            "run-eval", organization_id=ORG_A
        )
    assert res2.status is EvaluationStatus.PASSED
    assert len(rows) == 2
    by_eval_time = sorted(rows, key=lambda r: r.evaluated_at)
    assert by_eval_time[0].status == ClaimSupportStatus.SUPPORTED.value
    assert by_eval_time[1].status == ClaimSupportStatus.UNSUPPORTED.value
    assert by_eval_time[1].evidence_ids == []
    assert (
        by_eval_time[1].absent_evidence_reason
        == AbsentEvidenceReason.SOURCE_INACCESSIBLE.value
    )
    assert "source_purged" in by_eval_time[1].explanation


async def test_live_document_ids_and_purge_result_pairs(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    cipher = MemoryEncryption(KEY, env_fallback=False)
    now = datetime.now(UTC)
    async with factory() as session:
        repo = UploadedDocumentRepository(session, cipher)
        from src.core.acquisition.pdf_text import ExtractedText, PageSpan

        ext = ExtractedText(
            text="hello",
            pages=(PageSpan(1, 0, 5),),
            text_sha256=hashlib.sha256(b"hello").hexdigest(),
            source_sha256=hashlib.sha256(b"hello").hexdigest(),
        )
        live = await repo.create(
            organization_id=ORG_A,
            user_id=USER_A,
            filename="a.txt",
            media_type="plain",
            extracted=ext,
            extractor_version="v1",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=now + timedelta(hours=1),
        )
        expired = await repo.create(
            organization_id=ORG_A,
            user_id=USER_A,
            filename="b.txt",
            media_type="plain",
            extracted=ext,
            extractor_version="v1",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=now - timedelta(seconds=1),
        )
        other_org = await repo.create(
            organization_id=ORG_B,
            user_id=USER_B,
            filename="c.txt",
            media_type="plain",
            extracted=ext,
            extractor_version="v1",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=now + timedelta(hours=1),
        )
        await session.commit()

        assert await repo.live_document_ids(
            [live.id, expired.id, other_org.id], organization_id=ORG_A
        ) == {live.id}

        purged = await repo.purge_expired(now)
        assert purged == 1
        assert purged.purged == ((expired.id, ORG_A),)


async def test_missing_encryption_key_distinguishes_expired_from_live_upload(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim_text = "Aspirin reduced stroke risk by 18 percent."
    manifest_json = json.dumps(
        {
            "manifest_id": "upload-key-check",
            "entries": [
                {
                    "claim_text": claim_text,
                    "status": "supported",
                    "evidence_sha256": MANUSCRIPT_SHA,
                    "quote": "reduced the risk of stroke in the trial cohort by 18 percent",
                    "explanation": "Matches manuscript.",
                }
            ],
        }
    )
    manifest = FixtureManifest.from_json(
        manifest_json, hashlib.sha256(manifest_json.encode()).hexdigest()
    )
    report_sha = hashlib.sha256(claim_text.encode("utf-8")).hexdigest()
    now = datetime.now(UTC)

    await _seed_run(factory, run_id="run-key-live")
    await _seed_run(factory, run_id="run-key-expired")
    live_doc = await _upload(client)
    expired_doc = await _upload(client)

    live_att = (
        await client.post(
            f"/api/v1/documents/{live_doc}/evidence", json={"run_id": "run-key-live"}
        )
    ).json()
    expired_att = (
        await client.post(
            f"/api/v1/documents/{expired_doc}/evidence",
            json={"run_id": "run-key-expired"},
        )
    ).json()

    async with factory() as session:
        await session.execute(
            text("UPDATE uploaded_documents SET expires_at = :past WHERE id = :id"),
            {"past": now - timedelta(seconds=10), "id": expired_doc},
        )
        for run_id, report_id in (
            ("run-key-live", "report-key-live"),
            ("run-key-expired", "report-key-expired"),
        ):
            await ArtifactRepository(session).create_artifact(
                Artifact(
                    artifact_id=report_id,
                    run_id=run_id,
                    kind="research_report",
                    media_type="text/plain",
                    storage_uri=f"memory://artifacts/{report_id}",
                    content_sha256=report_sha,
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.DERIVED_UNTRUSTED,
                    producer="test",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=now,
                    metadata={"content": claim_text},
                ),
                organization_id=ORG_A,
            )
        await session.commit()

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", "")
    store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
    evaluator = ClaimSupportEvaluationService(manifest, store)

    async def _ev_contract(session: AsyncSession, evidence_id: str) -> Evidence:
        ev_row = (
            await session.execute(
                select(AgentEvidence).where(AgentEvidence.evidence_id == evidence_id)
            )
        ).scalar_one()
        return Evidence(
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
            acquired_at=(
                ev_row.acquired_at
                if ev_row.acquired_at.tzinfo is not None
                else ev_row.acquired_at.replace(tzinfo=UTC)
            ),
        )

    # Expired row + missing key -> SourcePurgedError / source_purged=True.
    async with factory() as session:
        acq = SourceAcquisitionService(
            boundary=None,
            store=store,
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=NullSecretProvider(),
            clock=lambda: datetime.now(UTC),
        )
        expired_ev = await _ev_contract(session, expired_att["evidence_id"])
        with pytest.raises(SourcePurgedError):
            await acq.read_excerpt(expired_ev, organization_id=str(ORG_A))

        (exp_eval,) = await evaluator.evaluate(
            EvaluationContext(
                session=session,
                organization_id=ORG_A,
                run_id="run-key-expired",
                task_id="task-exp",
                artifact_id="report-key-expired",
                trigger="expired-no-key",
                completed_at=now,
                claims=(),
            )
        )
        await session.commit()
        exp_rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            "run-key-expired", organization_id=ORG_A
        )
    assert exp_eval.status is EvaluationStatus.PASSED
    assert len(exp_rows) == 1
    assert exp_rows[0].status == ClaimSupportStatus.UNSUPPORTED.value
    assert (
        exp_rows[0].absent_evidence_reason
        == AbsentEvidenceReason.SOURCE_INACCESSIBLE.value
    )
    assert "source_purged" in exp_rows[0].explanation

    # Live row + missing key -> DocumentEncryptionUnavailable / NOT source_purged.
    async with factory() as session:
        acq = SourceAcquisitionService(
            boundary=None,
            store=store,
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=NullSecretProvider(),
            clock=lambda: datetime.now(UTC),
        )
        live_ev = await _ev_contract(session, live_att["evidence_id"])
        with pytest.raises(DocumentEncryptionUnavailable):
            await acq.read_excerpt(live_ev, organization_id=str(ORG_A))

        (live_eval,) = await evaluator.evaluate(
            EvaluationContext(
                session=session,
                organization_id=ORG_A,
                run_id="run-key-live",
                task_id="task-live",
                artifact_id="report-key-live",
                trigger="live-no-key",
                completed_at=now,
                claims=(),
            )
        )
        await session.commit()
        live_rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            "run-key-live", organization_id=ORG_A
        )
    assert live_eval.status is EvaluationStatus.FAILED
    assert live_eval.error_code == "fixture_evidence_integrity"
    assert len(live_rows) == 1
    assert live_rows[0].status == ClaimSupportStatus.UNSUPPORTED.value
    assert (
        live_rows[0].absent_evidence_reason
        == AbsentEvidenceReason.RETRIEVAL_FAILED.value
    )
    assert "source_purged" not in live_rows[0].explanation


async def test_excerpt_route_returns_retryable_503_when_document_key_missing_and_recovers(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing DOCUMENT_ENCRYPTION_KEY must yield 503 document_storage_unavailable, not 200 unavailable."""
    await _seed_run(factory, run_id="run-key-503")
    doc_id = await _upload(client)
    attached = await client.post(
        f"/api/v1/documents/{doc_id}/evidence",
        json={"run_id": "run-key-503"},
    )
    assert attached.status_code == 201, attached.text
    evidence_id = attached.json()["evidence_id"]

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", "")
    missing_key_resp = await client.get(
        f"/api/v1/runs/run-key-503/evidence/{evidence_id}/excerpt"
    )
    assert missing_key_resp.status_code == 503, missing_key_resp.text
    assert missing_key_resp.headers.get("cache-control") == "no-store"
    assert "document_storage_unavailable" in missing_key_resp.text

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    recovered_resp = await client.get(
        f"/api/v1/runs/run-key-503/evidence/{evidence_id}/excerpt"
    )
    assert recovered_resp.status_code == 200, recovered_resp.text
    body = recovered_resp.json()
    assert body["availability"] == "available"
    assert body["excerpt"] == MANUSCRIPT_TEXT
