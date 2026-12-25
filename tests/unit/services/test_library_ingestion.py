"""Unit tests for embedder, run passage ingestion, outbox handler, and backfill."""

from __future__ import annotations

import subprocess
import sys
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.services.library_ingestion_outbox_handler import (
    LibraryIngestionOutboxHandler,
)
from src.api.services.outbox_relay import OutboxRelay
from src.core.acquisition.resolution import locate, resolve
from src.core.acquisition.snapshots import (
    UPLOADED_DOCUMENT_URI_PREFIX,
    FilesystemSnapshotStore,
)
from src.core.acquisition.sources import SourceType
from src.core.config import settings
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    Evidence,
    ProducerKind,
    TrustClassification,
)
from src.core.contracts.redaction import REDACTION_MARKER, snapshot_digest
from src.core.evaluation.events import (
    EVALUATION_DESTINATION,
    EVALUATION_TRIGGER_EVENT,
    LIBRARY_INGESTION_DESTINATION,
)
from src.core.library.embedder import (
    DEFAULT_EMBEDDING_SPACE,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    EMBEDDING_DIMENSIONS,
    EmbedderUnavailableError,
    LocalSentenceTransformerEmbedder,
    pull_embedding_model,
)
from src.core.library.ingestion import (
    IngestionOptions,
    ingest_pending_runs,
    ingest_run,
)
from src.models.db.base import Base
from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox
from src.models.db.run_lifecycle import AgentRun, AgentRunTask
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.library_passage_repository import LibraryPassageRepository
from src.repositories.run_event_repository import RunEventRepository

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


class _StubEmbedder:
    def __init__(
        self,
        *,
        embedding_space: str = DEFAULT_EMBEDDING_SPACE,
        on_embed: Any = None,
    ) -> None:
        self.embedding_space = embedding_space
        self.received_texts: list[str] = []
        self._on_embed = on_embed

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.received_texts.extend(texts)
        if self._on_embed is not None:
            self._on_embed(texts)
        out: list[list[float]] = []
        for idx, _ in enumerate(texts):
            vec = [0.0] * EMBEDDING_DIMENSIONS
            vec[idx % EMBEDDING_DIMENSIONS] = 1.0
            out.append(vec)
        return out


class _UnavailableEmbedder:
    embedding_space = DEFAULT_EMBEDDING_SPACE

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbedderUnavailableError("model not cached locally")


async def _make_db(
    tmp_path: Path, name: str = "library.db"
) -> tuple[async_sessionmaker[AsyncSession], Any]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/{name}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(engine, expire_on_commit=False), engine


async def _seed_run(
    session: AsyncSession,
    *,
    org_id: uuid.UUID,
    run_id: str,
    task_id: str,
    status: str = "succeeded",
) -> None:
    session.add(
        AgentRun(
            run_id=run_id,
            tenant_id=str(org_id),
            organization_id=org_id,
            workflow_definition_id="wf-1",
            workflow_definition_version="1.0",
            routing_policy_id="rp-1",
            routing_policy_version="1.0",
            idempotency_key=f"idem-{run_id}",
            requested_by="user-1",
            status=status,
        )
    )
    session.add(
        AgentRunTask(
            task_id=task_id,
            run_id=run_id,
            organization_id=org_id,
            task_key="lit",
            task_type="literature_review",
            objective="test objective",
            idempotency_key=f"idem-{task_id}",
            assigned_worker_type="literature_review",
            status=status,
        )
    )
    await session.flush()


async def _seed_public_evidence(
    session: AsyncSession,
    *,
    store: FilesystemSnapshotStore,
    org_id: uuid.UUID,
    run_id: str,
    task_id: str,
    content: bytes,
    source_type: SourceType = SourceType.ACADEMIC_PAPER,
    source_uri: str = "https://arxiv.org/abs/2401.00001",
) -> Evidence:
    storage_uri = store.put(content)
    digest = snapshot_digest(content)
    artifact_id = f"art-{uuid.uuid4().hex[:12]}"
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=artifact_id,
            run_id=run_id,
            task_id=task_id,
            kind="source_snapshot",
            media_type="text/plain",
            storage_uri=storage_uri,
            content_sha256=digest,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer="test",
            producer_kind=ProducerKind.SYSTEM,
            created_at=NOW,
        ),
        organization_id=org_id,
    )
    ev = Evidence(
        evidence_id=f"ev-{uuid.uuid4().hex[:12]}",
        run_id=run_id,
        task_id=task_id,
        source_type=source_type.value,
        source_uri=source_uri,
        snapshot_artifact_id=artifact_id,
        content_sha256=digest,
        locator=locate("bytes", 0, len(content)),
        trust=TrustClassification.EXTERNAL_UNTRUSTED,
        producer_kind=ProducerKind.SYSTEM,
        acquired_at=NOW,
    )
    await EvidenceRepository(session).record_evidence(ev, organization_id=org_id)
    return ev


async def _seed_upload_evidence(
    session: AsyncSession,
    *,
    org_id: uuid.UUID,
    run_id: str,
    task_id: str,
    document_id: uuid.UUID,
) -> Evidence:
    digest = "e" * 64
    artifact_id = f"art-up-{uuid.uuid4().hex[:10]}"
    uri = f"{UPLOADED_DOCUMENT_URI_PREFIX}{document_id}"
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=artifact_id,
            run_id=run_id,
            task_id=task_id,
            kind="source_snapshot",
            media_type="text/plain",
            storage_uri=uri,
            content_sha256=digest,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.USER_SUPPLIED,
            producer="test",
            producer_kind=ProducerKind.SYSTEM,
            created_at=NOW,
        ),
        organization_id=org_id,
    )
    ev = Evidence(
        evidence_id=f"ev-up-{uuid.uuid4().hex[:10]}",
        run_id=run_id,
        task_id=task_id,
        source_type=SourceType.UPLOADED_DOCUMENT.value,
        source_uri=uri,
        snapshot_artifact_id=artifact_id,
        content_sha256=digest,
        locator="char:0-10",
        trust=TrustClassification.USER_SUPPLIED,
        producer_kind=ProducerKind.SYSTEM,
        acquired_at=NOW,
    )
    await EvidenceRepository(session).record_evidence(ev, organization_id=org_id)
    return ev


def test_library_model_imports_without_optional_vector_packages() -> None:
    script = (
        "import sys\n"
        "sys.modules['pgvector'] = None\n"
        "sys.modules['sentence_transformers'] = None\n"
        "from src.models.db.library_passage import LibraryPassage\n"
        "from src.core.library.embedder import LocalSentenceTransformerEmbedder\n"
        "assert LibraryPassage.__tablename__ == 'library_passages'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_embedder_offline_mode_and_pull_model_disable_remote_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.library import embedder as embedder_mod

    monkeypatch.setattr(embedder_mod, "_LOADED_MODELS", {})
    calls: list[dict[str, Any]] = []

    class _FakeST:
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            calls.append({"model_name": model_name, **kwargs})

        def encode(self, texts: list[str], **_kwargs: Any) -> list[list[float]]:
            return [[3.0, 4.0] + [0.0] * (EMBEDDING_DIMENSIONS - 2) for _ in texts]

    fake_module = type("FakeModule", (), {"SentenceTransformer": _FakeST})()
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = LocalSentenceTransformerEmbedder(
        model_name=DEFAULT_MODEL_NAME,
        revision=DEFAULT_MODEL_REVISION,
    )
    vecs = embedder.embed(["hello world"])
    assert len(vecs) == 1
    assert len(vecs[0]) == EMBEDDING_DIMENSIONS
    assert pytest.approx(sum(x * x for x in vecs[0]), rel=1e-6) == 1.0
    assert calls[0]["local_files_only"] is True
    assert calls[0]["trust_remote_code"] is False
    assert calls[0]["revision"] == DEFAULT_MODEL_REVISION

    space = pull_embedding_model()
    assert space == DEFAULT_EMBEDDING_SPACE
    assert calls[1]["local_files_only"] is False
    assert calls[1]["trust_remote_code"] is False
    assert calls[1]["revision"] == DEFAULT_MODEL_REVISION


@pytest.mark.asyncio
async def test_ingest_run_stores_passages_idempotently_and_no_text(
    tmp_path: Path,
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()
    sentinel = "UNIQUE_SENTINEL_PHRASE_NEVER_IN_DB_424242"
    doc1 = f"{sentinel}. Second sentence about spectroscopy.".encode()
    doc2 = b"Another paper abstract on graph neural networks. Conclusion follows."

    try:
        async with factory() as s:
            await _seed_run(s, org_id=org_id, run_id="run-1", task_id="task-1")
            await _seed_public_evidence(
                s,
                store=store,
                org_id=org_id,
                run_id="run-1",
                task_id="task-1",
                content=doc1,
                source_uri="https://arxiv.org/abs/2401.10001",
            )
            await _seed_public_evidence(
                s,
                store=store,
                org_id=org_id,
                run_id="run-1",
                task_id="task-1",
                content=doc2,
                source_type=SourceType.SEARCH_RESULT,
                source_uri="https://arxiv.org/abs/2401.10002",
            )
            await s.commit()

        embedder = _StubEmbedder(embedding_space="test-model@rev1")
        first = await ingest_run(
            "run-1",
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=embedder, snapshot_store=store),
        )
        assert first.passages_stored == 2
        assert first.passages_skipped_existing == 0
        assert first.incomplete is False

        # Running a second time is idempotent and stores nothing new.
        calls_before = len(embedder.received_texts)
        second = await ingest_run(
            "run-1",
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=embedder, snapshot_store=store),
        )
        assert second.passages_stored == 0
        assert second.passages_skipped_existing == 2
        assert len(embedder.received_texts) == calls_before

        async with factory() as s:
            rows = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id, embedding_space="test-model@rev1"
            )
            assert len(rows) == 2
            by_digest = {r.content_sha256: r for r in rows}
            assert snapshot_digest(doc1) in by_digest
            assert snapshot_digest(doc2) in by_digest
            for raw_bytes in (doc1, doc2):
                row = by_digest[snapshot_digest(raw_bytes)]
                assert row.first_seen_run_id == "run-1"
                assert row.document_id is None
                assert (
                    snapshot_digest(resolve(row.locator, raw_bytes))
                    == row.passage_sha256
                )

            # Test 10: sentinel sentence absent from a full dump of the table.
            dump_rows = (await s.execute(text("SELECT * FROM library_passages"))).all()
            dumped = "\n".join(str(r) for r in dump_rows)
            assert sentinel not in dumped
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_ingest_run_resumes_across_deadline_without_duplicates(
    tmp_path: Path,
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()
    body = " ".join(
        f"Sentence number {i} discusses quantitative measurements in detail."
        for i in range(1, 7)
    ).encode("utf-8")

    try:
        async with factory() as s:
            await _seed_run(s, org_id=org_id, run_id="run-res", task_id="task-res")
            await _seed_public_evidence(
                s,
                store=store,
                org_id=org_id,
                run_id="run-res",
                task_id="task-res",
                content=body,
            )
            await s.commit()

        clock_val = [0.0]

        def advance_clock(_texts: Sequence[str]) -> None:
            clock_val[0] += 10.0

        embedder = _StubEmbedder(on_embed=advance_clock)
        handler = LibraryIngestionOutboxHandler(
            session_factory=factory,
            handler_timeout_seconds=18.0,
            deadline_margin_seconds=2.0,
            options=IngestionOptions(
                embedder=embedder,
                snapshot_store=store,
                monotonic=lambda: clock_val[0],
                max_chars=120,
                overlap_chars=20,
            ),
        )
        outbox_row = AgentRunEventOutbox(
            id=1,
            event_id="ev-1",
            run_id="run-res",
            organization_id=org_id,
            destination=LIBRARY_INGESTION_DESTINATION,
            idempotency_key="library_ingestion:dedup",
            payload={"event_type": EVALUATION_TRIGGER_EVENT},
        )

        # Deadline expires mid-run so the handler must return False for retry.
        done1 = await handler(outbox_row)
        assert done1 is False
        async with factory() as s:
            mid_rows = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id, embedding_space=DEFAULT_EMBEDDING_SPACE
            )
        assert 1 <= len(mid_rows) < 4

        # Second call resumes from existing locators and finishes with no duplicates.
        clock_val[0] = 0.0
        handler._handler_timeout_seconds = 100.0
        done2 = await handler(outbox_row)
        assert done2 is True
        async with factory() as s:
            final_rows = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id, embedding_space=DEFAULT_EMBEDDING_SPACE
            )
        assert len(final_rows) > len(mid_rows)
        assert len({r.locator for r in final_rows}) == len(final_rows)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_outbox_enqueues_independent_of_evaluation_and_isolates_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", False)
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()
    body = b"Independent outbox delivery text."

    try:
        async with factory() as s:
            await _seed_run(s, org_id=org_id, run_id="run-ind", task_id="task-ind")
            await _seed_public_evidence(
                s,
                store=store,
                org_id=org_id,
                run_id="run-ind",
                task_id="task-ind",
                content=body,
            )
            await RunEventRepository(s).append_event(
                run_id="run-ind",
                organization_id=org_id,
                event_id="evt-succeeded-1",
                aggregate_type="run",
                aggregate_id="run-ind",
                event_type=EVALUATION_TRIGGER_EVENT,
                event_type_version="1",
                occurred_at=NOW,
                producer="direct_execution_service",
                deduplication_key="dedup-1",
                payload={"workers_used": 1},
            )
            await s.commit()

        async with factory() as s:
            dests = set(
                (
                    await s.execute(
                        select(AgentRunEventOutbox.destination).where(
                            AgentRunEventOutbox.run_id == "run-ind"
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert LIBRARY_INGESTION_DESTINATION in dests
            assert EVALUATION_DESTINATION not in dests

        # Handler raising does not change run status or events (Test 6).
        publisher = AsyncMock()
        publisher.publish_run_event = AsyncMock(return_value=True)

        async def _exploding_handler(_row: AgentRunEventOutbox) -> bool:
            raise OSError("transient disk error")

        relay = OutboxRelay(
            session_factory=factory,
            event_publisher=publisher,
            handlers={
                LIBRARY_INGESTION_DESTINATION: _exploding_handler,
                "adaptive_outcome": AsyncMock(return_value=True),
            },
        )
        await relay.run_once()

        async with factory() as s:
            run = await s.scalar(select(AgentRun).where(AgentRun.run_id == "run-ind"))
            events = list(
                (
                    await s.execute(
                        select(AgentRunEvent).where(AgentRunEvent.run_id == "run-ind")
                    )
                )
                .scalars()
                .all()
            )
            assert run is not None and run.status == "succeeded"
            assert [e.event_type for e in events] == [EVALUATION_TRIGGER_EVENT]

        # Reset availability so the real LibraryIngestionOutboxHandler claims the row.
        async with factory() as s:
            await s.execute(
                text(
                    "UPDATE agent_run_event_outbox "
                    "SET status = 'pending', available_at = :now "
                    "WHERE destination = :dest"
                ),
                {"now": NOW, "dest": LIBRARY_INGESTION_DESTINATION},
            )
            await s.commit()

        embedder = _StubEmbedder()
        relay2 = OutboxRelay(
            session_factory=factory,
            event_publisher=publisher,
            handlers={
                LIBRARY_INGESTION_DESTINATION: LibraryIngestionOutboxHandler(
                    session_factory=factory,
                    options=IngestionOptions(embedder=embedder, snapshot_store=store),
                ),
                "adaptive_outcome": AsyncMock(return_value=True),
            },
        )
        await relay2.run_once()

        async with factory() as s:
            rows = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id, embedding_space=DEFAULT_EMBEDDING_SPACE
            )
            assert len(rows) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_ingest_run_skips_uploads_has_no_hash_fallback_and_redacts_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "CONFIGURED_SECRET_VALUE_987654321"
    monkeypatch.setattr(settings, "GEMINI_API_KEY", secret)

    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()
    pub_bytes = f"Public abstract containing {secret} for redaction check.".encode()

    try:
        async with factory() as s:
            await _seed_run(s, org_id=org_id, run_id="run-mix", task_id="task-mix")
            await _seed_public_evidence(
                s,
                store=store,
                org_id=org_id,
                run_id="run-mix",
                task_id="task-mix",
                content=pub_bytes,
            )
            await _seed_upload_evidence(
                s,
                org_id=org_id,
                run_id="run-mix",
                task_id="task-mix",
                document_id=uuid.uuid4(),
            )
            await s.commit()

        # Test 8: embedder unavailable -> zero rows, embedder_unavailable counted, no hash fallback.
        unavail = await ingest_run(
            "run-mix",
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(
                embedder=_UnavailableEmbedder(), snapshot_store=store
            ),
        )
        assert unavail.passages_stored == 0
        assert unavail.skipped_upload == 1
        assert unavail.embedder_unavailable == 1
        async with factory() as s:
            assert (
                await LibraryPassageRepository(s).list_passages(
                    organization_id=org_id, embedding_space=DEFAULT_EMBEDDING_SPACE
                )
                == []
            )

        # Tests 7 & 11: skips upload evidence and passes configured-secret-redacted text to embedder.
        embedder = _StubEmbedder()
        res = await ingest_run(
            "run-mix",
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=embedder, snapshot_store=store),
        )
        assert res.passages_stored == 1
        assert res.skipped_upload == 1
        assert res.embedder_unavailable == 0
        assert embedder.received_texts
        assert all(secret not in t for t in embedder.received_texts)
        assert any(REDACTION_MARKER in t for t in embedder.received_texts)

        # Test 9: second embedding space coexists and filters independently.
        embedder_v2 = _StubEmbedder(embedding_space="test-model@v2")
        res_v2 = await ingest_run(
            "run-mix",
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=embedder_v2, snapshot_store=store),
        )
        assert res_v2.passages_stored == 1
        async with factory() as s:
            repo = LibraryPassageRepository(s)
            rows_v1 = await repo.list_passages(
                organization_id=org_id, embedding_space=DEFAULT_EMBEDDING_SPACE
            )
            rows_v2 = await repo.list_passages(
                organization_id=org_id, embedding_space="test-model@v2"
            )
            assert len(rows_v1) == 1
            assert len(rows_v2) == 1
            assert rows_v1[0].embedding_space == DEFAULT_EMBEDDING_SPACE
            assert rows_v2[0].embedding_space == "test-model@v2"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_backfill_pending_picks_up_unindexed_and_skips_complete_runs(
    tmp_path: Path,
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()

    try:
        async with factory() as s:
            await _seed_run(s, org_id=org_id, run_id="run-done", task_id="task-done")
            await _seed_public_evidence(
                s,
                store=store,
                org_id=org_id,
                run_id="run-done",
                task_id="task-done",
                content=b"Already ingested run evidence.",
            )
            await _seed_run(s, org_id=org_id, run_id="run-todo", task_id="task-todo")
            await _seed_public_evidence(
                s,
                store=store,
                org_id=org_id,
                run_id="run-todo",
                task_id="task-todo",
                content=b"Pending run evidence awaiting backfill.",
            )
            await _seed_run(
                s,
                org_id=org_id,
                run_id="run-failed",
                task_id="task-failed",
                status="failed",
            )
            await _seed_public_evidence(
                s,
                store=store,
                org_id=org_id,
                run_id="run-failed",
                task_id="task-failed",
                content=b"Failed run evidence should not be backfilled.",
            )
            await s.commit()

        embedder = _StubEmbedder()
        await ingest_run(
            "run-done",
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=embedder, snapshot_store=store),
        )
        embedder.received_texts.clear()

        results = await ingest_pending_runs(
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=embedder, snapshot_store=store),
        )
        assert [r.run_id for r in results] == ["run-todo"]
        assert results[0].passages_stored == 1
        assert len(embedder.received_texts) == 1

        # Second pending pass finds nothing left.
        results_again = await ingest_pending_runs(
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=embedder, snapshot_store=store),
        )
        assert results_again == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_backfill_pending_recovers_partially_indexed_run_and_distinct_spans(
    tmp_path: Path,
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()
    multi_window_body = " ".join(
        f"Sentence number {i} discusses quantitative measurements in detail."
        for i in range(1, 7)
    ).encode("utf-8")
    shared_snapshot = (
        b"First span discusses optics and spectra. "
        b"Second span discusses crystallography and diffraction."
    )
    split_at = shared_snapshot.index(b"Second span")

    try:
        async with factory() as s:
            await _seed_run(
                s, org_id=org_id, run_id="run-partial", task_id="task-partial"
            )
            await _seed_public_evidence(
                s,
                store=store,
                org_id=org_id,
                run_id="run-partial",
                task_id="task-partial",
                content=multi_window_body,
            )

            # Two runs citing distinct spans of the same content_sha256 snapshot.
            storage_uri = store.put(shared_snapshot)
            shared_digest = snapshot_digest(shared_snapshot)
            await _seed_run(s, org_id=org_id, run_id="run-span1", task_id="task-span1")
            await ArtifactRepository(s).create_artifact(
                Artifact(
                    artifact_id="art-shared-1",
                    run_id="run-span1",
                    task_id="task-span1",
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri=storage_uri,
                    content_sha256=shared_digest,
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer="test",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=NOW,
                ),
                organization_id=org_id,
            )
            await EvidenceRepository(s).record_evidence(
                Evidence(
                    evidence_id="ev-shared-1",
                    run_id="run-span1",
                    task_id="task-span1",
                    source_type=SourceType.ACADEMIC_PAPER.value,
                    source_uri="https://arxiv.org/abs/2401.20001",
                    snapshot_artifact_id="art-shared-1",
                    content_sha256=shared_digest,
                    locator=locate("bytes", 0, split_at),
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer_kind=ProducerKind.SYSTEM,
                    acquired_at=NOW,
                ),
                organization_id=org_id,
            )

            await _seed_run(s, org_id=org_id, run_id="run-span2", task_id="task-span2")
            await ArtifactRepository(s).create_artifact(
                Artifact(
                    artifact_id="art-shared-2",
                    run_id="run-span2",
                    task_id="task-span2",
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri=storage_uri,
                    content_sha256=shared_digest,
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer="test",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=NOW,
                ),
                organization_id=org_id,
            )
            await EvidenceRepository(s).record_evidence(
                Evidence(
                    evidence_id="ev-shared-2",
                    run_id="run-span2",
                    task_id="task-span2",
                    source_type=SourceType.ACADEMIC_PAPER.value,
                    source_uri="https://arxiv.org/abs/2401.20001",
                    snapshot_artifact_id="art-shared-2",
                    content_sha256=shared_digest,
                    locator=locate("bytes", split_at, len(shared_snapshot)),
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer_kind=ProducerKind.SYSTEM,
                    acquired_at=NOW,
                ),
                organization_id=org_id,
            )
            await s.commit()

        # Interrupt run-partial after committing exactly one window.
        clock_val = [0.0]
        embedder_cut = _StubEmbedder(
            on_embed=lambda _texts: clock_val.__setitem__(0, clock_val[0] + 10.0)
        )
        partial_res = await ingest_run(
            "run-partial",
            organization_id=org_id,
            session_factory=factory,
            deadline=5.0,
            options=IngestionOptions(
                embedder=embedder_cut,
                snapshot_store=store,
                monotonic=lambda: clock_val[0],
                max_chars=120,
                overlap_chars=20,
            ),
        )
        assert partial_res.passages_stored == 1
        assert partial_res.incomplete is True

        # Fully index run-span1 only; run-span2 shares content_sha256 but has a missing span.
        embedder = _StubEmbedder()
        span1_res = await ingest_run(
            "run-span1",
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(
                embedder=embedder,
                snapshot_store=store,
                max_chars=120,
                overlap_chars=20,
            ),
        )
        assert span1_res.passages_stored == 1
        embedder.received_texts.clear()

        recovered = await ingest_pending_runs(
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(
                embedder=embedder,
                snapshot_store=store,
                max_chars=120,
                overlap_chars=20,
            ),
        )
        by_run = {r.run_id: r for r in recovered}
        assert set(by_run) == {"run-partial", "run-span2"}
        assert by_run["run-partial"].passages_stored >= 2
        assert by_run["run-span2"].passages_stored == 1

        # Second --pending run has nothing left to embed or report.
        embedder.received_texts.clear()
        second_pass = await ingest_pending_runs(
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(
                embedder=embedder,
                snapshot_store=store,
                max_chars=120,
                overlap_chars=20,
            ),
        )
        assert second_pass == []
        assert embedder.received_texts == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_transient_snapshot_oserror_is_not_acknowledged_and_recovers_on_retry(
    tmp_path: Path,
) -> None:
    backing_store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    factory, engine = await _make_db(tmp_path, name="flaky_store.db")
    org_id = uuid.uuid4()
    body = b"Snapshot text that fails transiently on first read."

    class _FlakyOnceStore:
        def __init__(self) -> None:
            self.reads = 0

        def put(self, data: bytes) -> str:
            return backing_store.put(data)

        def get(self, storage_uri: str) -> bytes:
            self.reads += 1
            if self.reads == 1:
                raise OSError("temporary filesystem blip")
            return backing_store.get(storage_uri)

    flaky_store = _FlakyOnceStore()

    try:
        async with factory() as s:
            await _seed_run(s, org_id=org_id, run_id="run-flaky", task_id="task-flaky")
            await _seed_public_evidence(
                s,
                store=backing_store,
                org_id=org_id,
                run_id="run-flaky",
                task_id="task-flaky",
                content=body,
            )
            await RunEventRepository(s).append_event(
                run_id="run-flaky",
                organization_id=org_id,
                event_id="evt-flaky-1",
                aggregate_type="run",
                aggregate_id="run-flaky",
                event_type=EVALUATION_TRIGGER_EVENT,
                event_type_version="1",
                occurred_at=NOW,
                producer="direct_execution_service",
                deduplication_key="dedup-flaky-1",
                payload={"workers_used": 1},
            )
            await s.commit()

        embedder = _StubEmbedder()
        publisher = AsyncMock()
        publisher.publish_run_event = AsyncMock(return_value=True)
        relay = OutboxRelay(
            session_factory=factory,
            event_publisher=publisher,
            handlers={
                LIBRARY_INGESTION_DESTINATION: LibraryIngestionOutboxHandler(
                    session_factory=factory,
                    options=IngestionOptions(
                        embedder=embedder, snapshot_store=flaky_store
                    ),
                ),
                "adaptive_outcome": AsyncMock(return_value=True),
            },
        )

        # First delivery hits transient OSError: must NOT be acknowledged.
        await relay.run_once()
        async with factory() as s:
            row = (
                await s.execute(
                    select(AgentRunEventOutbox).where(
                        AgentRunEventOutbox.run_id == "run-flaky",
                        AgentRunEventOutbox.destination
                        == LIBRARY_INGESTION_DESTINATION,
                    )
                )
            ).scalar_one()
            passages = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id, embedding_space=DEFAULT_EMBEDDING_SPACE
            )
            assert row.status != "delivered"
            assert passages == []

            # Skip the retry backoff so the next dispatch picks the row up.
            await s.execute(
                text(
                    "UPDATE agent_run_event_outbox "
                    "SET available_at = :now "
                    "WHERE id = :row_id"
                ),
                {"now": NOW, "row_id": row.id},
            )
            await s.commit()

        # Redelivery succeeds and stores the passage.
        await relay.run_once()
        async with factory() as s:
            row = (
                await s.execute(
                    select(AgentRunEventOutbox).where(
                        AgentRunEventOutbox.run_id == "run-flaky",
                        AgentRunEventOutbox.destination
                        == LIBRARY_INGESTION_DESTINATION,
                    )
                )
            ).scalar_one()
            passages = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id, embedding_space=DEFAULT_EMBEDDING_SPACE
            )
            assert row.status == "delivered"
            assert len(passages) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_lifespan_registers_library_handler_when_evaluation_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from fastapi import FastAPI

    from src.ai_brain.router.masr import MASRouter
    from src.api import main as api_main
    from src.api.services import (
        agent_execution_service,
        masr_routing_service,
        supervisor_coordination_service,
        talkhier_session_service,
    )
    from src.api.services import outbox_relay as outbox_relay_mod
    from src.core.library import ingestion as ingestion_mod
    from src.models.db import session as db_session_module

    snap_root = tmp_path / "snaps"
    store = FilesystemSnapshotStore(root=snap_root)
    sqlite_url = f"sqlite+aiosqlite:///{tmp_path / 'lifespan_lib.db'}"

    saved_db_state = (
        db_session_module._engine,
        db_session_module._async_session_factory,
        db_session_module._maintenance_engine,
        db_session_module._maintenance_session_factory,
    )
    db_session_module._engine = None
    db_session_module._async_session_factory = None
    db_session_module._maintenance_engine = None
    db_session_module._maintenance_session_factory = None

    monkeypatch.setattr(api_main.settings, "DATABASE_URL", sqlite_url)
    monkeypatch.setattr(api_main.settings, "MAINTENANCE_DATABASE_URL", "")
    monkeypatch.setattr(api_main.settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(api_main.settings, "EVALUATION_DISPATCH_ENABLED", False)
    monkeypatch.setattr(api_main.settings, "SOURCE_SNAPSHOT_DIR", str(snap_root))

    embedder = _StubEmbedder()
    monkeypatch.setattr(ingestion_mod, "default_embedder", lambda: embedder)

    router = MASRouter(config={"adaptive_routing_enabled": False})

    class _Runtime:
        def __init__(self) -> None:
            self.router = router

        async def close(self) -> None:
            return None

    class _StubService:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def close(self) -> None:
            return None

    captured_relays: list[OutboxRelay] = []

    class _CapturedRelay(OutboxRelay):
        def start(self) -> None:
            captured_relays.append(self)

        async def stop(self) -> None:
            return None

    monkeypatch.setattr(
        api_main.MASRRuntime, "create", AsyncMock(return_value=_Runtime())
    )
    monkeypatch.setattr(api_main.event_publisher, "initialize", AsyncMock())
    monkeypatch.setattr(api_main.event_publisher, "shutdown", AsyncMock())
    monkeypatch.setattr(api_main.event_publisher, "redis_subscriber", None)
    monkeypatch.setattr(
        api_main.event_publisher, "publish_run_event", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        agent_execution_service,
        "configure_agent_execution_service",
        lambda **_kwargs: AsyncMock(),
    )
    monkeypatch.setattr(masr_routing_service, "MASRRoutingService", _StubService)
    monkeypatch.setattr(
        talkhier_session_service, "TalkHierSessionService", _StubService
    )
    monkeypatch.setattr(
        supervisor_coordination_service,
        "SupervisorCoordinationService",
        _StubService,
    )
    monkeypatch.setattr(outbox_relay_mod, "OutboxRelay", _CapturedRelay)

    org_id = uuid.uuid4()
    test_app = FastAPI(lifespan=api_main.lifespan)
    test_app.state.execution_authority_resolver = SimpleNamespace()
    try:
        async with api_main.lifespan(test_app):
            assert len(captured_relays) == 1
            relay = captured_relays[0]
            assert LIBRARY_INGESTION_DESTINATION in relay.handlers
            assert EVALUATION_DESTINATION not in relay.handlers

            assert db_session_module._engine is not None
            async with db_session_module._engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)

            factory = db_session_module.get_session_factory()
            async with factory() as s:
                await _seed_run(
                    s, org_id=org_id, run_id="run-life", task_id="task-life"
                )
                await _seed_public_evidence(
                    s,
                    store=store,
                    org_id=org_id,
                    run_id="run-life",
                    task_id="task-life",
                    content=b"Production lifespan outbox registration check.",
                )
                await RunEventRepository(s).append_event(
                    run_id="run-life",
                    organization_id=org_id,
                    event_id="evt-life-1",
                    aggregate_type="run",
                    aggregate_id="run-life",
                    event_type=EVALUATION_TRIGGER_EVENT,
                    event_type_version="1",
                    occurred_at=NOW,
                    producer="direct_execution_service",
                    deduplication_key="dedup-life-1",
                    payload={"workers_used": 1},
                )
                await s.commit()

            await relay.run_once()

            async with factory() as s:
                passages = await LibraryPassageRepository(s).list_passages(
                    organization_id=org_id, embedding_space=DEFAULT_EMBEDDING_SPACE
                )
                assert len(passages) == 1
                assert passages[0].first_seen_run_id == "run-life"
    finally:
        (
            db_session_module._engine,
            db_session_module._async_session_factory,
            db_session_module._maintenance_engine,
            db_session_module._maintenance_session_factory,
        ) = saved_db_state
