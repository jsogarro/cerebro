"""Tests for library evidence re-registration, provider error stripping, tracing, and run integration."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import structlog
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.critique.model import (
    TracingEnabledRefusal,
    content_tracing_enabled,
    refuse_if_tracing,
)
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import TOOL_LIBRARY_SEARCH, TOOL_VERSION
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import ToolCallIdentity
from src.ai_brain.providers.base_provider import (
    ModelRequest,
    ProviderHttpError,
    sanitize_provider_error,
)
from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
from src.ai_brain.providers.gemini_provider import GeminiProvider
from src.ai_brain.providers.model_router import ModelRouter
from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
from src.core.acquisition.library_evidence import LibraryEvidenceRecorder
from src.core.acquisition.pdf_text import ExtractedText
from src.core.acquisition.resolution import locate, resolve
from src.core.acquisition.search_result import source_text
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.acquisition.sources import SourceType
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    Attempt,
    AttemptStatus,
    CapabilityGrant,
    Evidence,
    ProducerKind,
    Run,
    RunStatus,
    SensitivityClass,
    Task,
    TaskStatus,
    TrustClassification,
)
from src.core.contracts.redaction import snapshot_digest
from src.core.library.embedder import DEFAULT_EMBEDDING_SPACE, EMBEDDING_DIMENSIONS
from src.core.library.search import SessionLibrarySearchBackend
from src.core.memory_encryption import MemoryEncryption
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.run_lifecycle import AgentRunTask
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.capability_repository import CapabilityRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    PublicPassageRecord,
    UploadPassageRecord,
)
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.gemini_service import GeminiService

NOW = datetime.now(UTC)
SENTINEL = "amber-falcon-vault-phrase-unique-8821"


def _unit_vec(axis: int = 0) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[axis] = 1.0
    return vec


class _FixedEmbedder:
    def __init__(self, vec: list[float] | None = None) -> None:
        self._vec = vec or _unit_vec(0)
        self.embedding_space = DEFAULT_EMBEDDING_SPACE

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(self._vec) for _ in texts]


async def _make_db(
    tmp_path: Path, name: str = "l3_runs.db"
) -> tuple[async_sessionmaker[AsyncSession], Any]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/{name}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(engine, expire_on_commit=False), engine


async def _seed_run(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    org_id: uuid.UUID,
    run_id: str,
    task_id: str,
    attempt_id: str,
    requested_by: str,
    status: RunStatus = RunStatus.RUNNING,
    created_at: datetime = NOW,
) -> list[CapabilityGrant]:
    grant = CapabilityGrant(
        grant_id=f"grant-lib-{run_id}",
        run_id=run_id,
        task_id=task_id,
        tool_name=TOOL_LIBRARY_SEARCH,
        tool_versions=(TOOL_VERSION,),
        capability_scope=f"plan-issued:{TOOL_LIBRARY_SEARCH}",
        sensitivity=SensitivityClass.READ_ONLY,
        max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        allowed_hosts=(),
        requires_approval=False,
        issued_at=NOW - timedelta(minutes=1),
        expires_at=NOW + timedelta(hours=1),
    )
    completed = created_at if status in {RunStatus.SUCCEEDED, RunStatus.FAILED} else None
    async with session_factory() as session:
        repo = RunLifecycleRepository(session)
        await repo.create_run(
            Run(
                run_id=run_id,
                tenant_id=str(org_id),
                workflow_definition_id="research.single-worker",
                workflow_definition_version="1",
                routing_policy_id="research.single-worker.policy",
                routing_policy_version="1",
                idempotency_key=f"idem-{run_id}",
                requested_by=requested_by,
                status=status,
                created_at=created_at,
                updated_at=created_at,
                started_at=created_at,
                completed_at=completed,
            ),
            organization_id=org_id,
        )
        await repo.create_task(
            Task(
                task_id=task_id,
                run_id=run_id,
                task_key="lit",
                task_type="literature_review",
                objective="Objective",
                idempotency_key=f"idem-{task_id}",
                assigned_worker_type="literature_review",
                status=TaskStatus.SUCCEEDED if completed else TaskStatus.RUNNING,
                created_at=created_at,
                updated_at=created_at,
                started_at=created_at,
                completed_at=completed,
            ),
            organization_id=org_id,
        )
        await repo.create_attempt(
            Attempt(
                attempt_id=attempt_id,
                task_id=task_id,
                ordinal=1,
                idempotency_key=f"idem-{attempt_id}",
                status=AttemptStatus.SUCCEEDED if completed else AttemptStatus.RUNNING,
                created_at=created_at,
                updated_at=created_at,
                started_at=created_at,
                completed_at=completed,
            ),
            run_id=run_id,
            organization_id=org_id,
        )
        await CapabilityRepository(session).create_grant(grant, organization_id=org_id)
        await session.commit()
    return [grant]


async def _seed_prior_public_source(
    session_factory: async_sessionmaker[AsyncSession],
    store: FilesystemSnapshotStore,
    *,
    org_id: uuid.UUID,
    run_id: str,
    task_id: str,
    title: str,
    abstract: str,
    source_uri: str = "https://arxiv.org/abs/2405.00123",
    doi: str = "10.1000/prior.1",
    acquired_at: datetime = NOW - timedelta(days=5),
    trust: TrustClassification = TrustClassification.USER_SUPPLIED,
    bib_title_override: str | None = None,
) -> tuple[str, str, str]:
    full = f"{title}\n\n{abstract}".encode()
    storage_uri = store.put(full)
    digest = snapshot_digest(full)
    locator = locate("bytes", 0, len(full))
    artifact_id = f"snap-{uuid.uuid4().hex[:16]}"
    evidence_id = f"ev-{uuid.uuid4().hex[:16]}"
    async with session_factory() as session:
        await ArtifactRepository(session).create_artifact(
            Artifact(
                artifact_id=artifact_id,
                run_id=run_id,
                task_id=task_id,
                kind="source_snapshot",
                media_type="text/plain; charset=utf-8",
                storage_uri=storage_uri,
                content_sha256=digest,
                status=ArtifactStatus.FINAL,
                trust=trust,
                producer="mcp.academic_search",
                producer_kind=ProducerKind.SYSTEM,
                created_at=acquired_at,
                metadata={
                    "source_type": SourceType.SEARCH_RESULT.value,
                    "source_uri": source_uri,
                    "bibliography": {
                        "provider": "arxiv",
                        "provider_id": "2405.00123",
                        "title": bib_title_override if bib_title_override is not None else title,
                        "authors": ["Ada Lovelace"],
                        "year": 2024,
                        "venue": "Journal of Tests",
                        "url": source_uri,
                        "doi": doi,
                    },
                },
            ),
            organization_id=org_id,
        )
        await EvidenceRepository(session).record_evidence(
            Evidence(
                evidence_id=evidence_id,
                run_id=run_id,
                task_id=task_id,
                source_type=SourceType.SEARCH_RESULT.value,
                source_uri=source_uri,
                snapshot_artifact_id=artifact_id,
                content_sha256=digest,
                locator=locator,
                trust=trust,
                producer_kind=ProducerKind.SYSTEM,
                acquired_at=acquired_at,
            ),
            organization_id=org_id,
        )
        await LibraryPassageRepository(session).upsert_public_passages(
            [
                PublicPassageRecord(
                    content_sha256=digest,
                    locator=locator,
                    passage_sha256=digest,
                    source_type=SourceType.SEARCH_RESULT.value,
                    embedding=_unit_vec(0),
                    embedding_space=DEFAULT_EMBEDDING_SPACE,
                    first_seen_run_id=run_id,
                )
            ],
            organization_id=org_id,
        )
        await session.commit()
    return digest, storage_uri, locator


class TestLibraryEvidenceReRegistration:
    @pytest.mark.asyncio
    async def test_reregistration_coordinates_trust_reset_and_second_hop_date(
        self, tmp_path: Path
    ) -> None:
        """Tests 1, 2, 4: run B owns new rows; coordinates resolve; trust reset; first_acquired_at survives run C."""
        session_factory, engine = await _make_db(tmp_path)
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        try:
            org_id = uuid.uuid4()
            user_id = uuid.uuid4()
            t_run_a = NOW - timedelta(days=10)
            t_run_b = NOW - timedelta(days=2)
            t_run_c = NOW

            await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-A",
                task_id="task-A",
                attempt_id="att-A",
                requested_by=str(user_id),
                status=RunStatus.SUCCEEDED,
                created_at=t_run_a,
            )
            digest, _uri, locator = await _seed_prior_public_source(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-A",
                task_id="task-A",
                title="Prior Paper",
                abstract=f"Findings containing {SENTINEL} across trials.",
                acquired_at=t_run_a,
                # Intentionally non-external_untrusted on Run A to verify reset (Test 4)
                trust=TrustClassification.USER_SUPPLIED,
            )

            # Run B searches library
            grants_b = await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-B",
                task_id="task-B",
                attempt_id="att-B",
                requested_by=str(user_id),
                created_at=t_run_b,
            )
            backend = SessionLibrarySearchBackend(
                session_factory=session_factory,
                organization_id=org_id,
                embedder=_FixedEmbedder(),
                clock=lambda: t_run_b,
            )
            recorder_b = LibraryEvidenceRecorder(
                session_factory=session_factory,
                store=store,
                clock=lambda: t_run_b,
            )
            integ_b = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity("run-B", "task-B", "att-B", str(org_id)),
                grants=grants_b,
                library_backend=backend,
                library_recorder=recorder_b,
            )
            res_b = await integ_b.search_library("sentinel query", k=5)
            assert res_b["success"] is True
            assert len(res_b["sources"]) == 1
            src_b = res_b["sources"][0]
            assert src_b["retrieved_from"] == "library"
            assert src_b["first_acquired_at"] == t_run_a.astimezone(UTC).isoformat()
            ev_b_id = res_b["source_evidence"]["recorded"][0]

            # Test 1 & 2 & 4: check Run B's evidence and artifact rows directly
            async with session_factory() as session:
                ev_b = await EvidenceRepository(session).get_evidence(
                    ev_b_id, organization_id=org_id
                )
                assert ev_b is not None
                assert ev_b.run_id == "run-B"
                assert ev_b.producer_tool_invocation_id == res_b["tool_invocation_id"]
                assert ev_b.trust == TrustClassification.EXTERNAL_UNTRUSTED.value
                assert ev_b.acquired_at.replace(tzinfo=UTC) == t_run_b

                art_b = await ArtifactRepository(session).get_artifact(
                    ev_b.snapshot_artifact_id, organization_id=org_id
                )
                assert art_b is not None
                assert art_b.run_id == "run-B"
                assert (
                    art_b.metadata_["bibliography"]["first_acquired_at"]
                    == t_run_a.astimezone(UTC).isoformat()
                )
                raw_bytes_b = store.get(art_b.storage_uri)
                assert snapshot_digest(raw_bytes_b) == digest
                assert snapshot_digest(resolve(locator, raw_bytes_b)) == digest
                assert source_text(src_b).encode("utf-8") == raw_bytes_b

            # Test 4 second hop: delete Run A's artifact so Run C reads Run B's artifact
            async with session_factory() as session:
                rows_a = (
                    await session.execute(
                        select(AgentArtifact).where(AgentArtifact.run_id == "run-A")
                    )
                ).scalars().all()
                for row in rows_a:
                    row.status = ArtifactStatus.INVALIDATED.value
                await session.commit()

            grants_c = await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-C",
                task_id="task-C",
                attempt_id="att-C",
                requested_by=str(user_id),
                created_at=t_run_c,
            )
            recorder_c = LibraryEvidenceRecorder(
                session_factory=session_factory,
                store=store,
                clock=lambda: t_run_c,
            )
            integ_c = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity("run-C", "task-C", "att-C", str(org_id)),
                grants=grants_c,
                library_backend=backend,
                library_recorder=recorder_c,
            )
            res_c = await integ_c.search_library("sentinel query", k=5)
            assert len(res_c["sources"]) == 1
            assert res_c["sources"][0]["first_acquired_at"] == t_run_a.astimezone(UTC).isoformat()
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_corrupt_missing_or_mismatched_bibliography_dropped_and_counted(
        self, tmp_path: Path
    ) -> None:
        """Test 3: missing snapshot, corrupt snapshot, and mismatched bibliography title are dropped."""
        session_factory, engine = await _make_db(tmp_path)
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        try:
            org_id = uuid.uuid4()
            user_id = uuid.uuid4()
            await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-A",
                task_id="task-A",
                attempt_id="att-A",
                requested_by=str(user_id),
                status=RunStatus.SUCCEEDED,
            )
            # 1. Snapshot deleted from disk
            _, uri_del, _ = await _seed_prior_public_source(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-A",
                task_id="task-A",
                title="Deleted Paper",
                abstract="Body of deleted snapshot.",
                source_uri="https://arxiv.org/abs/2405.00001",
                doi="10.1000/del.1",
            )
            Path(uri_del.removeprefix("file://")).chmod(0o644)
            Path(uri_del.removeprefix("file://")).unlink()

            # 2. Snapshot corrupted on disk
            _, uri_corrupt, _ = await _seed_prior_public_source(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-A",
                task_id="task-A",
                title="Corrupt Paper",
                abstract="Body of corrupt snapshot.",
                source_uri="https://arxiv.org/abs/2405.00002",
                doi="10.1000/corrupt.1",
            )
            corrupt_path = Path(uri_corrupt.removeprefix("file://"))
            corrupt_path.chmod(0o644)
            corrupt_path.write_bytes(b"TAMPERED BYTES")

            # 3. Bibliography title does not reproduce snapshot bytes
            await _seed_prior_public_source(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-A",
                task_id="task-A",
                title="Actual Title",
                abstract="Body of mismatched title snapshot.",
                source_uri="https://arxiv.org/abs/2405.00003",
                doi="10.1000/badbib.1",
                bib_title_override="Completely Different Title",
            )

            grants_b = await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-B",
                task_id="task-B",
                attempt_id="att-B",
                requested_by=str(user_id),
            )
            backend = SessionLibrarySearchBackend(
                session_factory=session_factory,
                organization_id=org_id,
                embedder=_FixedEmbedder(),
                clock=lambda: NOW,
            )
            integ_b = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity("run-B", "task-B", "att-B", str(org_id)),
                grants=grants_b,
                library_backend=backend,
                library_recorder=LibraryEvidenceRecorder(
                    session_factory=session_factory, store=store
                ),
            )
            res = await integ_b.search_library("query", k=10)
            assert res["sources"] == []
            assert res["dropped_unverifiable"] == 3
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_unregistered_or_failing_recorder_drops_all_hits(
        self, tmp_path: Path
    ) -> None:
        """Test 7: failing recorder or absent recorder yields zero library sources."""
        session_factory, engine = await _make_db(tmp_path)
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        try:
            org_id = uuid.uuid4()
            user_id = uuid.uuid4()
            await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-A",
                task_id="task-A",
                attempt_id="att-A",
                requested_by=str(user_id),
                status=RunStatus.SUCCEEDED,
            )
            await _seed_prior_public_source(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-A",
                task_id="task-A",
                title="Valid Paper",
                abstract="Valid abstract.",
            )
            grants_b = await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-B",
                task_id="task-B",
                attempt_id="att-B",
                requested_by=str(user_id),
            )
            backend = SessionLibrarySearchBackend(
                session_factory=session_factory,
                organization_id=org_id,
                embedder=_FixedEmbedder(),
                clock=lambda: NOW,
            )

            # No recorder configured -> returns nothing
            integ_none = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity("run-B", "task-B", "att-B", str(org_id)),
                grants=grants_b,
                library_backend=backend,
                library_recorder=None,
            )
            res_none = await integ_none.search_library("query", k=5)
            assert res_none["sources"] == []

            # Recorder raises -> zero hits returned
            async def _exploding_recorder(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
                raise RuntimeError("db unavailable")

            integ_fail = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity("run-B", "task-B", "att-B", str(org_id)),
                grants=grants_b,
                library_backend=backend,
                library_recorder=_exploding_recorder,  # type: ignore[arg-type]
            )
            res_fail = await integ_fail.search_library("query", k=5)
            assert res_fail["sources"] == []
            assert res_fail["dropped_unverifiable"] == 1
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_upload_registration_reuses_task_checks_cipher_stale_and_terminal_run(
        self, tmp_path: Path
    ) -> None:
        """Tests 27 & 30: no extra task, user_supplied, no_cipher reason, stale handle and terminal run dropped."""
        session_factory, engine = await _make_db(tmp_path)
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        cipher = MemoryEncryption(key=Fernet.generate_key().decode())
        try:
            org_id = uuid.uuid4()
            user_id = uuid.uuid4()
            upload_text = f"Prefix résumé text. {SENTINEL} in upload body."
            text_sha = snapshot_digest(upload_text.encode("utf-8"))
            start_idx = upload_text.index(SENTINEL)
            end_idx = len(upload_text)
            loc = locate("char", start_idx, end_idx)

            async with session_factory() as session:
                doc = await UploadedDocumentRepository(session, cipher).create(
                    organization_id=org_id,
                    user_id=user_id,
                    filename="notes.txt",
                    media_type="plain",
                    extracted=ExtractedText(
                        text=upload_text,
                        pages=(),
                        text_sha256=text_sha,
                        source_sha256=text_sha,
                    ),
                    extractor_version="test-1",
                    invisible_chars_removed=0,
                    declared_authors=["Author"],
                    expires_at=NOW + timedelta(days=7),
                )
                await LibraryPassageRepository(session).upsert_upload_passages(
                    [
                        UploadPassageRecord(
                            content_sha256=text_sha,
                            locator=loc,
                            passage_sha256=snapshot_digest(
                                upload_text[start_idx:end_idx].encode("utf-8")
                            ),
                            embedding=_unit_vec(0),
                            embedding_space=DEFAULT_EMBEDDING_SPACE,
                        )
                    ],
                    organization_id=org_id,
                    document_id=doc.id,
                )
                await session.commit()
                doc_id = doc.id

            # 1. Valid active run -> attaches using invocation's task_id (no extra task)
            grants_live = await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-up",
                task_id="task-up",
                attempt_id="att-up",
                requested_by=str(user_id),
            )
            backend = SessionLibrarySearchBackend(
                session_factory=session_factory,
                organization_id=org_id,
                embedder=_FixedEmbedder(),
                clock=lambda: NOW,
            )
            recorder = LibraryEvidenceRecorder(
                session_factory=session_factory,
                store=store,
                cipher_provider=lambda: cipher,
                clock=lambda: NOW,
            )
            integ = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity("run-up", "task-up", "att-up", str(org_id)),
                grants=grants_live,
                library_backend=backend,
                library_recorder=recorder,
            )
            res = await integ.search_library("upload query", k=5)
            assert len(res["sources"]) == 1
            rec = res["sources"][0]
            assert rec["retrieved_from"] == "library_upload"
            assert SENTINEL not in json.dumps(rec)
            ev_id = rec["evidence_id"]
            assert SENTINEL in res["upload_texts"][ev_id]

            async with session_factory() as session:
                tasks = (
                    await session.execute(
                        select(AgentRunTask).where(AgentRunTask.run_id == "run-up")
                    )
                ).scalars().all()
                assert [t.task_id for t in tasks] == ["task-up"]
                ev_row = await EvidenceRepository(session).get_evidence(
                    ev_id, organization_id=org_id
                )
                assert ev_row is not None
                assert ev_row.trust == TrustClassification.USER_SUPPLIED.value
                assert ev_row.producer_tool_invocation_id is None

            # 2. No cipher configured -> uploads skipped with reason no_cipher
            recorder_no_cipher = LibraryEvidenceRecorder(
                session_factory=session_factory,
                store=store,
                cipher_provider=lambda: None,
                clock=lambda: NOW,
            )
            integ_nc = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity("run-up", "task-up", "att-up", str(org_id)),
                grants=grants_live,
                library_backend=backend,
                library_recorder=recorder_no_cipher,
            )
            res_nc = await integ_nc.search_library("upload query nc", k=5)
            assert res_nc["sources"] == []
            assert res_nc["uploads_skipped_reason"] == "no_cipher"

            # 3. Terminal run refused and upload hit dropped
            grants_term = await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-term",
                task_id="task-term",
                attempt_id="att-term",
                requested_by=str(user_id),
                status=RunStatus.SUCCEEDED,
            )
            integ_term = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity(
                    "run-term", "task-term", "att-term", str(org_id)
                ),
                grants=grants_term,
                library_backend=backend,
                library_recorder=recorder,
            )
            res_term = await integ_term.search_library("upload term", k=5)
            assert res_term["sources"] == []
            assert res_term["dropped_unverifiable"] == 1

            # 4. Test 27: stale handle (returned before delete, registered after delete)
            grants_stale = await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-stale",
                task_id="task-stale",
                attempt_id="att-stale",
                requested_by=str(user_id),
            )

            class _StaleBackend:
                async def search(self, **_kw: Any) -> dict[str, Any]:
                    return {
                        "hits": [
                            {
                                "kind": "upload",
                                "content_sha256": text_sha,
                                "passage_locator": loc,
                                "score": 0.95,
                                "document_id": str(doc_id),
                            }
                        ],
                        "status": "ok",
                    }

            # Delete document before registering stale handle
            async with session_factory() as session:
                deleted = await UploadedDocumentRepository(session, cipher).delete(
                    doc_id, organization_id=org_id, user_id=user_id
                )
                assert deleted is True
                await session.commit()

            integ_stale = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity(
                    "run-stale", "task-stale", "att-stale", str(org_id)
                ),
                grants=grants_stale,
                library_backend=_StaleBackend(),
                library_recorder=recorder,
            )
            res_stale = await integ_stale.search_library("stale query", k=5)
            assert res_stale["sources"] == []
            assert res_stale["dropped_unverifiable"] == 1
        finally:
            await engine.dispose()


class TestTracingAndProviderErrorSanitization:
    def test_tracing_check_covers_langchain_and_langfuse(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.core.config import settings

        for var in (
            "LANGCHAIN_TRACING_V2",
            "LANGCHAIN_TRACING",
            "LANGSMITH_TRACING",
            "LANGSMITH_TRACING_V2",
            "LANGFUSE_ENABLED",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(settings, "LANGFUSE_ENABLED", False)
        assert content_tracing_enabled() is False

        monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
        assert content_tracing_enabled() is True
        with pytest.raises(TracingEnabledRefusal):
            refuse_if_tracing()

    @pytest.mark.asyncio
    async def test_provider_http_400_and_router_errors_carry_no_response_body(
        self,
    ) -> None:
        """Test 21: HTTP 400 body with sentinel never enters response, logs, or router health."""
        error_body = json.dumps(
            {
                "error": {
                    "type": "invalid_request_error",
                    "code": "content_policy_violation",
                    "message": f"Rejected prompt containing {SENTINEL}",
                }
            }
        ).encode("utf-8")

        def _handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                400,
                headers={"content-type": "application/json"},
                content=error_body,
            )

        transport = httpx.MockTransport(_handler)

        with structlog.testing.capture_logs() as logs:
            # DeepSeek
            ds = DeepSeekProvider({"api_key": "test-key", "endpoint": "https://api.deepseek.com/v1"})
            ds.client = httpx.AsyncClient(transport=transport)
            ds._config_loaded = True
            ds.supported_models = ["deepseek-v3"]
            ds_resp = await ds.generate(ModelRequest(prompt="test"), "deepseek-v3")
            assert ds_resp.success is False
            assert SENTINEL not in (ds_resp.error_message or "")
            assert "400" in (ds_resp.error_message or "")
            assert "invalid_request_error" in (ds_resp.error_message or "")
            assert "content_policy_violation" in (ds_resp.error_message or "")

            # OpenRouter
            or_prov = OpenRouterProvider(
                {
                    "api_key": "test-key",
                    "endpoint": "https://openrouter.ai/api/v1/chat/completions",
                    "validate_slugs_on_startup": False,
                }
            )
            or_prov.client = httpx.AsyncClient(transport=transport)
            or_prov._config_loaded = True
            or_resp = await or_prov.generate(
                ModelRequest(prompt="test"), "anthropic/claude-sonnet-4.6"
            )
            assert or_resp.success is False
            assert SENTINEL not in (or_resp.error_message or "")
            assert "400" in (or_resp.error_message or "")

            # Gemini (service + provider)
            gem_svc = GeminiService(api_key="test-key", model_name="gemini-pro")
            gem_svc.model = MagicMock()
            gem_svc.model.ainvoke = AsyncMock(
                side_effect=RuntimeError(f"400 Bad Request: {SENTINEL}")
            )
            gem_prov = GeminiProvider({"api_key": "test-key"})
            gem_prov.gemini_service = gem_svc
            gem_prov._config_loaded = True
            gem_prov.supported_models = ["gemini-pro"]
            gem_resp = await gem_prov.generate(ModelRequest(prompt="test"), "gemini-pro")
            assert gem_resp.success is False
            assert SENTINEL not in (gem_resp.error_message or "")

            # ModelRouter health history
            router = ModelRouter({"providers": {}, "enable_fallback": False})
            router.registry.providers["deepseek"] = ds
            router_resp = await router.route_and_generate(
                ModelRequest(prompt="test"),
                routing_decision={
                    "primary_model": {"provider": "deepseek", "name": "deepseek-v3"},
                    "fallback_models": [],
                },
            )
            assert router_resp.success is False
            health = router.registry.health_status["deepseek"]
            assert SENTINEL not in (health.last_error or "")
            assert all(SENTINEL not in entry for entry in health.recent_errors)
            assert SENTINEL not in json.dumps(logs, default=str)

            # Direct sanitize_provider_error on arbitrary escaping exception
            sanitized = sanitize_provider_error(
                "deepseek", RuntimeError(f"Transport blew up with {SENTINEL}")
            )
            assert SENTINEL not in sanitized
            assert isinstance(
                ProviderHttpError.from_response(
                    "deepseek", httpx.Response(400, content=error_body)
                ),
                ProviderHttpError,
            )
            await ds.client.aclose()
            await or_prov.client.aclose()
