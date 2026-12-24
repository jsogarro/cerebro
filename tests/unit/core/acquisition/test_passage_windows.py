"""Tests for sentence-aligned passage windowing and byte-accurate evidence reading."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.acquisition.passages import PassageWindow, passage_windows
from src.core.acquisition.pdf_text import PageSpan
from src.core.acquisition.resolution import locate, resolve
from src.core.acquisition.service import ReadPassage, SourceAcquisitionService
from src.core.acquisition.snapshots import (
    FilesystemSnapshotStore,
    SnapshotIntegrityError,
)
from src.core.acquisition.sources import SourceType
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    Evidence,
    ProducerKind,
    TrustClassification,
)
from src.core.contracts.locators import parse_locator
from src.core.contracts.redaction import REDACTION_MARKER, snapshot_digest
from src.core.tools.secrets import MappingSecretProvider
from src.models.db.base import Base
from src.models.db.run_lifecycle import AgentRun, AgentRunTask
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def test_passage_windows_sentence_aligned_overlapping_and_deterministic() -> None:
    sentences = [
        "First sentence with alpha β findings.",
        "Second sentence reports λ = 0.42 across cohorts.",
        "Third sentence examines δ-wave stability in detail.",
        "Fourth sentence summarizes ε-bound convergence.",
    ]
    text = " ".join(sentences)

    first = passage_windows(text, max_chars=95, overlap_chars=55)
    second = passage_windows(text, max_chars=95, overlap_chars=55)

    assert first == second
    assert len(first) >= 2
    assert all(isinstance(w, PassageWindow) for w in first)
    assert all(0 <= w.start < w.end <= len(text) for w in first)
    assert all(w.text == text[w.start : w.end] for w in first)
    assert all(len(w.text) <= 95 for w in first)
    # Full span coverage with overlap between adjacent windows.
    covered = [False] * len(text)
    for w in first:
        for idx in range(w.start, w.end):
            covered[idx] = True
    assert all(covered)
    assert any(first[i + 1].start < first[i].end for i in range(len(first) - 1))


def test_passage_windows_never_crosses_page_boundaries_over_multibyte_text() -> None:
    page1 = "Page one café résumé sentence one. Page one naïve sentence two."
    page2 = "Page two 日本語 sentence one. Page two λ-calculus sentence two."
    text = f"{page1}\n{page2}"
    pages = (
        PageSpan(page=1, start=0, end=len(page1)),
        PageSpan(page=2, start=len(page1) + 1, end=len(text)),
    )

    windows = passage_windows(text, pages=pages, max_chars=45, overlap_chars=15)

    assert len(windows) >= 2
    p1_windows = [w for w in windows if w.page == 1]
    p2_windows = [w for w in windows if w.page == 2]
    assert p1_windows and p2_windows
    for w in p1_windows:
        assert 0 <= w.start < w.end <= len(page1)
    for w in p2_windows:
        assert len(page1) + 1 <= w.start < w.end <= len(text)
    # Every character of each page is covered.
    for span in pages:
        page_covered = {
            idx for w in windows if w.page == span.page for idx in range(w.start, w.end)
        }
        assert page_covered == set(range(span.start, span.end))


def test_passage_windows_splits_oversized_sentence_without_splitting_chars() -> None:
    text = "🔬" * 25 + " αβγδεζηθ " + "日本語漢字" * 10
    windows = passage_windows(text, max_chars=20, overlap_chars=5)

    assert windows
    assert all(len(w.text) <= 20 for w in windows)
    assert all(w.text == text[w.start : w.end] for w in windows)
    covered = {idx for w in windows for idx in range(w.start, w.end)}
    assert covered == set(range(len(text)))


def test_passage_windows_empty_and_invalid_bounds() -> None:
    assert passage_windows("") == []
    with pytest.raises(ValueError):
        passage_windows("abc", max_chars=0)
    with pytest.raises(ValueError):
        passage_windows("abc", max_chars=10, overlap_chars=-1)
    with pytest.raises(ValueError):
        passage_windows("abc", max_chars=10, overlap_chars=10)


async def _make_session_factory(
    tmp_path: Path,
) -> tuple[async_sessionmaker[AsyncSession], object]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/passages.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(engine, expire_on_commit=False), engine


async def _seed_run_and_artifact(
    session: AsyncSession,
    *,
    store: FilesystemSnapshotStore,
    org_id: uuid.UUID,
    run_id: str,
    task_id: str,
    snapshot_bytes: bytes,
    locator: str,
    pages: list[dict[str, int]] | None = None,
) -> Evidence:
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
            status="succeeded",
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
            status="succeeded",
        )
    )
    await session.flush()

    storage_uri = store.put(snapshot_bytes)
    digest = snapshot_digest(snapshot_bytes)
    artifact_id = f"artifact-{uuid.uuid4().hex[:12]}"
    metadata: dict[str, object] = {}
    if pages is not None:
        metadata["pages"] = pages
    artifact = Artifact(
        artifact_id=artifact_id,
        run_id=run_id,
        task_id=task_id,
        kind="extracted_text" if pages is not None else "source_snapshot",
        media_type="text/plain",
        storage_uri=storage_uri,
        content_sha256=digest,
        status=ArtifactStatus.FINAL,
        trust=TrustClassification.EXTERNAL_UNTRUSTED,
        producer="test",
        producer_kind=ProducerKind.SYSTEM,
        created_at=NOW,
        metadata=metadata,
    )
    await ArtifactRepository(session).create_artifact(artifact, organization_id=org_id)
    evidence = Evidence(
        evidence_id=f"ev-{uuid.uuid4().hex[:12]}",
        run_id=run_id,
        task_id=task_id,
        source_type=SourceType.ACADEMIC_PAPER.value,
        source_uri="https://arxiv.org/abs/2401.00001",
        snapshot_artifact_id=artifact_id,
        content_sha256=digest,
        locator=locator,
        trust=TrustClassification.EXTERNAL_UNTRUSTED,
        producer_kind=ProducerKind.SYSTEM,
        acquired_at=NOW,
    )
    await EvidenceRepository(session).record_evidence(evidence, organization_id=org_id)
    await session.commit()
    return evidence


@pytest.mark.asyncio
async def test_read_passages_nonzero_locator_multibyte_secrets_and_pages(
    tmp_path: Path,
) -> None:
    secret_a = "SUPER_SECRET_TOKEN_ALPHA_9999"
    secret_b = "ANOTHER_SECRET_KEY_BETA_888888"

    prefix = "PREAMBLE_HEADER_αβδ_IGNORE\n"
    page1 = (
        f"Page one begins with café and {secret_a} inside sentence one. "
        "Page one continues with naïve β-decay measurements."
    )
    page2 = (
        f"Page two examines 日本語 data and {secret_b} in detail. "
        "Page two ends with δ-function orthogonality."
    )
    full_text = f"{prefix}{page1}\n{page2}"
    snapshot_bytes = full_text.encode("utf-8")

    # Evidence locator starts AFTER prefix (non-zero byte offset!).
    span_start_byte = len(prefix.encode("utf-8"))
    span_end_byte = len(snapshot_bytes)
    evidence_locator = locate("bytes", span_start_byte, span_end_byte)

    page1_start = len(prefix)
    page1_end = page1_start + len(page1)
    page2_start = page1_end + 1
    page2_end = len(full_text)
    pages_meta = [
        {"page": 1, "start": page1_start, "end": page1_end},
        {"page": 2, "start": page2_start, "end": page2_end},
    ]

    store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
    factory, engine = await _make_session_factory(tmp_path)
    org_id = uuid.uuid4()
    try:
        async with factory() as session:
            evidence = await _seed_run_and_artifact(
                session,
                store=store,
                org_id=org_id,
                run_id="run-1",
                task_id="task-1",
                snapshot_bytes=snapshot_bytes,
                locator=evidence_locator,
                pages=pages_meta,
            )

        async with factory() as session:
            service = SourceAcquisitionService(
                boundary=None,
                store=store,
                artifacts=ArtifactRepository(session),
                evidence=EvidenceRepository(session),
                secret_provider=MappingSecretProvider({"a": secret_a, "b": secret_b}),
                clock=lambda: NOW,
            )
            passages_first = await service.read_passages(
                evidence,
                organization_id=str(org_id),
                max_chars=75,
                overlap_chars=25,
            )
            passages_second = await service.read_passages(
                evidence,
                organization_id=str(org_id),
                max_chars=75,
                overlap_chars=25,
            )
            excerpt = await service.read_excerpt(evidence, organization_id=str(org_id))

        assert passages_first == passages_second
        assert len(passages_first) >= 3
        assert all(isinstance(p, ReadPassage) for p in passages_first)

        # Every window locator is canonical bytes with no annotations, starts >= span_start_byte,
        # and resolves on the ORIGINAL unredacted snapshot bytes to the exact returned digest.
        page1_end_byte = len(full_text[:page1_end].encode("utf-8"))
        page2_start_byte = len(full_text[:page2_start].encode("utf-8"))
        covered_bytes: set[int] = set()
        for p in passages_first:
            parsed = parse_locator(p.locator)
            assert parsed.canonical.scheme == "bytes"
            assert parsed.annotations == ()
            assert parsed.canonical.start >= span_start_byte
            assert parsed.canonical.end <= span_end_byte
            resolved_bytes = resolve(p.locator, snapshot_bytes)
            assert snapshot_digest(resolved_bytes) == p.passage_sha256
            # Secrets never appear in redacted passage text.
            assert secret_a not in p.text
            assert secret_b not in p.text
            # No window crosses the page boundary between page 1 and page 2.
            assert not (
                parsed.canonical.start < page1_end_byte
                and parsed.canonical.end > page2_start_byte
            )
            covered_bytes.update(range(parsed.canonical.start, parsed.canonical.end))

        # Secrets were actually replaced with REDACTION_MARKER.
        combined_text = " ".join(p.text for p in passages_first)
        assert REDACTION_MARKER in combined_text
        # Every byte of page 1 and page 2 inside the located span is covered.
        expected_p1 = set(range(span_start_byte, page1_end_byte))
        expected_p2 = set(range(page2_start_byte, span_end_byte))
        assert expected_p1 <= covered_bytes
        assert expected_p2 <= covered_bytes
        # read_excerpt keeps its redacted behavior.
        assert secret_a not in excerpt
        assert secret_b not in excerpt
        assert REDACTION_MARKER in excerpt
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_read_passages_rejects_digest_mismatch(tmp_path: Path) -> None:
    store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
    factory, engine = await _make_session_factory(tmp_path)
    org_id = uuid.uuid4()
    try:
        original = b"Original verified bytes."
        async with factory() as session:
            evidence = await _seed_run_and_artifact(
                session,
                store=store,
                org_id=org_id,
                run_id="run-bad",
                task_id="task-bad",
                snapshot_bytes=original,
                locator=locate("bytes", 0, len(original)),
            )

        tampered_evidence = evidence.model_copy(update={"content_sha256": "0" * 64})
        async with factory() as session:
            service = SourceAcquisitionService(
                boundary=None,
                store=store,
                artifacts=ArtifactRepository(session),
                evidence=EvidenceRepository(session),
                secret_provider=MappingSecretProvider({}),
                clock=lambda: NOW,
            )
            with pytest.raises(SnapshotIntegrityError):
                await service.read_passages(
                    tampered_evidence, organization_id=str(org_id)
                )
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_read_passages_char_and_line_locators_with_secret_before_and_inside(
    tmp_path: Path,
) -> None:
    secret_before = "SECRET_BEFORE_WINDOW_ONE_1111"
    secret_inside = "SECRET_INSIDE_WINDOW_TWO_2222"
    line1 = f"Header café {secret_before} preamble.\n"
    line2 = "First body αβδ sentence one. Second body λδ sentence two.\n"
    line3 = f"Third body with {secret_inside} and résumé. Fourth body end.\n"
    full_text = line1 + line2 + line3
    snapshot_bytes = full_text.encode("utf-8")

    # Line locator starting at line 2 (after secret_before).
    line_locator = locate("line", 2, 4)
    # Char locator starting after line1.
    char_locator = locate("char", len(line1), len(full_text))

    store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
    factory, engine = await _make_session_factory(tmp_path)
    org_id = uuid.uuid4()
    try:
        for idx, loc in enumerate((line_locator, char_locator), start=1):
            async with factory() as session:
                ev = await _seed_run_and_artifact(
                    session,
                    store=store,
                    org_id=org_id,
                    run_id=f"run-loc-{idx}",
                    task_id=f"task-loc-{idx}",
                    snapshot_bytes=snapshot_bytes,
                    locator=loc,
                )
            async with factory() as session:
                service = SourceAcquisitionService(
                    boundary=None,
                    store=store,
                    artifacts=ArtifactRepository(session),
                    evidence=EvidenceRepository(session),
                    secret_provider=MappingSecretProvider(
                        {"s1": secret_before, "s2": secret_inside}
                    ),
                    clock=lambda: NOW,
                )
                passages = await service.read_passages(
                    ev,
                    organization_id=str(org_id),
                    max_chars=65,
                    overlap_chars=20,
                )
            assert len(passages) >= 2
            for p in passages:
                assert (
                    snapshot_digest(resolve(p.locator, snapshot_bytes))
                    == p.passage_sha256
                )
                assert secret_before not in p.text
                assert secret_inside not in p.text
            assert any(REDACTION_MARKER in p.text for p in passages)
    finally:
        await engine.dispose()  # type: ignore[attr-defined]
