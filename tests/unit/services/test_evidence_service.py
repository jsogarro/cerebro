"""Unit tests for tenant-scoped evidence metadata listing and cursor pagination."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.api.services import evidence_service
from src.api.services.evidence_service import (
    MAX_EXCERPT_CHARS,
    InvalidEvidenceCursorError,
    RunNotFoundError,
    list_run_evidence,
    read_run_evidence_excerpt,
)
from src.core.acquisition.snapshots import (
    UPLOADED_DOCUMENT_URI_PREFIX,
    FilesystemSnapshotStore,
)
from src.core.claims.research_report import (
    INVENTORY_VERSION_METADATA_KEY,
    REPORT_INVENTORY_VERSION,
    REPORT_VERSION_METADATA_KEY,
    build_citation_handle,
    build_worker_report_findings,
    canonical_json,
    stamp_v2_report_payload,
)
from src.core.config import settings as app_settings
from src.core.contracts.redaction import REDACTION_MARKER, snapshot_digest
from src.core.memory_encryption import MemoryEncryption
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.evidence import AgentEvidence
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_lifecycle import AgentRun, AgentRunTask
from src.models.db.uploaded_document import UploadedDocument
from src.repositories.tenant_scope import MissingOrganizationContextError
from src.services.prompts.agent_prompts import get_report_version_pin

ORG_A = uuid.UUID("00000000-0000-0000-0000-00000000000a")
ORG_B = uuid.UUID("00000000-0000-0000-0000-00000000000b")


@pytest.fixture
async def db_session() -> AsyncSession:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    tables = [
        Base.metadata.tables[name]
        for name in (
            "agent_runs",
            "agent_run_tasks",
            "agent_run_config_snapshots",
            "agent_artifacts",
            "agent_evidence",
            "uploaded_documents",
        )
    ]
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=tables)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


def _make_succeeded_run_and_task(
    run_id: str,
    org_id: uuid.UUID,
    *,
    task_key: str,
    objective: str,
) -> tuple[AgentRun, AgentRunTask]:
    run = AgentRun(
        run_id=run_id,
        tenant_id=str(org_id),
        organization_id=org_id,
        workflow_definition_id="wf-1",
        workflow_definition_version="1.0.0",
        routing_policy_id="rp-1",
        routing_policy_version="1.0.0",
        idempotency_key=f"idem-{run_id}",
        requested_by="user-1",
        status="succeeded",
    )
    task = AgentRunTask(
        task_id=f"task-{run_id}",
        run_id=run_id,
        organization_id=org_id,
        task_key=task_key,
        task_type="literature_review",
        objective=objective,
        idempotency_key=f"task-idem-{run_id}",
        status="succeeded",
    )
    return run, task


async def _seed_run_with_evidence(
    session: AsyncSession,
    *,
    run_id: str,
    org_id: uuid.UUID,
    count: int = 3,
    same_timestamp: bool = False,
) -> list[str]:
    now = datetime(2026, 11, 27, 12, 0, 0, tzinfo=UTC)
    run, task = _make_succeeded_run_and_task(
        run_id, org_id, task_key="search", objective="Search literature"
    )
    artifact = AgentArtifact(
        artifact_id=f"art-{run_id}",
        run_id=run_id,
        organization_id=org_id,
        kind="source_snapshot",
        media_type="text/plain",
        status="final",
        storage_uri=f"/var/lib/cerebro/source_snapshots/aa/{'a' * 64}",
        content_sha256="a" * 64,
        trust="external_untrusted",
        producer="search-evidence-recorder",
        producer_kind="system",
    )
    session.add_all([run, task, artifact])
    await session.flush()

    ids: list[str] = []
    for i in range(count):
        ev_id = f"ev-{run_id}-{i}"
        ids.append(ev_id)
        session.add(
            AgentEvidence(
                id=uuid.UUID(int=100 + i),
                evidence_id=ev_id,
                run_id=run_id,
                task_id=task.task_id,
                organization_id=org_id,
                source_type="search_result",
                source_uri=f"https://arxiv.org/abs/2401.0000{i}",
                snapshot_artifact_id=artifact.artifact_id,
                content_sha256="a" * 64,
                locator=f"bytes:{i * 10}-{(i + 1) * 10}",
                locator_scheme="bytes",
                locator_start=i * 10,
                locator_end=(i + 1) * 10,
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=now if same_timestamp else now + timedelta(seconds=i),
            )
        )
    await session.commit()
    return ids


@pytest.mark.asyncio
async def test_list_run_evidence_refuses_none_organization(
    db_session: AsyncSession,
) -> None:
    await _seed_run_with_evidence(db_session, run_id="run-1", org_id=ORG_A)

    with pytest.raises(MissingOrganizationContextError):
        await list_run_evidence(db_session, "run-1", organization_id=None)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_list_run_evidence_hides_foreign_and_unknown_runs_as_not_found(
    db_session: AsyncSession,
) -> None:
    await _seed_run_with_evidence(db_session, run_id="run-a", org_id=ORG_A)

    with pytest.raises(RunNotFoundError) as foreign:
        await list_run_evidence(db_session, "run-a", organization_id=str(ORG_B))
    with pytest.raises(RunNotFoundError) as unknown:
        await list_run_evidence(db_session, "run-missing", organization_id=str(ORG_B))

    assert str(foreign.value) == str(unknown.value) == "Run not found"


@pytest.mark.asyncio
async def test_list_run_evidence_returns_metadata_only_and_paginates_on_acquired_at_and_id(
    db_session: AsyncSession,
) -> None:
    await _seed_run_with_evidence(
        db_session, run_id="run-ties", org_id=ORG_A, count=5, same_timestamp=True
    )

    page1 = await list_run_evidence(
        db_session, "run-ties", organization_id=str(ORG_A), limit=2
    )
    assert len(page1.items) == 2
    assert page1.has_more is True
    assert page1.next_cursor is not None

    first = page1.items[0].model_dump()
    assert set(first) == {
        "evidence_id",
        "source_type",
        "source_uri",
        "locator",
        "content_sha256",
        "trust",
        "acquired_at",
        "source_status",
    }
    assert "storage_uri" not in first
    assert first["trust"] == "external_untrusted"
    assert first["source_status"] == "available"

    page2 = await list_run_evidence(
        db_session,
        "run-ties",
        organization_id=str(ORG_A),
        cursor=page1.next_cursor,
        limit=2,
    )
    assert len(page2.items) == 2
    assert page2.has_more is True

    page3 = await list_run_evidence(
        db_session,
        "run-ties",
        organization_id=str(ORG_A),
        cursor=page2.next_cursor,
        limit=2,
    )
    assert len(page3.items) == 1
    assert page3.has_more is False
    assert page3.next_cursor is None

    collected = [
        item.evidence_id for page in (page1, page2, page3) for item in page.items
    ]
    assert collected == [f"ev-run-ties-{i}" for i in range(5)]


@pytest.mark.asyncio
async def test_list_run_evidence_enforces_limit_bounds_and_cursor_validation(
    db_session: AsyncSession,
) -> None:
    await _seed_run_with_evidence(db_session, run_id="run-1", org_id=ORG_A, count=1)

    with pytest.raises(ValueError, match="500"):
        await list_run_evidence(
            db_session, "run-1", organization_id=str(ORG_A), limit=501
        )
    with pytest.raises(ValueError, match="1"):
        await list_run_evidence(
            db_session, "run-1", organization_id=str(ORG_A), limit=0
        )
    with pytest.raises(InvalidEvidenceCursorError):
        await list_run_evidence(
            db_session,
            "run-1",
            organization_id=str(ORG_A),
            cursor="not-valid-base64-json",
        )


def _v2_pins(version: str = "v2") -> dict[str, Any]:
    return {"components": [get_report_version_pin(version).model_dump(mode="json")]}


async def _seed_v2_citation_run(
    session: AsyncSession,
    *,
    run_id: str,
    org_id: uuid.UUID,
    evidence_id: str,
    snapshot_artifact_id: str,
    snapshot_uri: str,
    snapshot_sha256: str,
    evidence_locator: str,
    passage_locator: str,
    passage_sha256: str,
    report_artifact_id: str | None = None,
    source_type: str = "search_result",
    source_uri: str = "https://arxiv.org/abs/2401.99999",
    is_upload: bool = False,
    document_id: str | None = None,
    pin_version: str | None = "v2",
    report_status: str = "final",
    snapshot_status: str = "final",
    tamper_report_digest: bool = False,
) -> tuple[str, str]:
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
    report_id = report_artifact_id or f"report-{run_id}"
    run, task = _make_succeeded_run_and_task(
        run_id, org_id, task_key="synthesis", objective="Synthesize cited passages"
    )
    snap_art = AgentArtifact(
        artifact_id=snapshot_artifact_id,
        run_id=run_id,
        organization_id=org_id,
        kind="source_snapshot",
        media_type="text/plain",
        status=snapshot_status,
        storage_uri=snapshot_uri,
        content_sha256=snapshot_sha256,
        trust="external_untrusted",
        producer="search-evidence-recorder",
        producer_kind="system",
    )
    ev_row = AgentEvidence(
        id=uuid.uuid4(),
        evidence_id=evidence_id,
        run_id=run_id,
        task_id=task.task_id,
        organization_id=org_id,
        source_type=source_type,
        source_uri=source_uri,
        snapshot_artifact_id=snapshot_artifact_id,
        content_sha256=snapshot_sha256,
        locator=evidence_locator,
        locator_scheme="bytes",
        locator_start=0,
        locator_end=1,
        trust="external_untrusted",
        producer_kind="system",
        parent_evidence_ids=[],
        acquired_at=now,
    )
    raw_payload = {
        "literature_review": {
            "report_version": "v2",
            "report_findings": build_worker_report_findings(
                [
                    {
                        "finding": "Later passage reports the primary effect size.",
                        "refs": [evidence_id],
                        "evidence_ids": [evidence_id],
                        "passage_tokens": ["S1:P2"],
                        "passage_bindings": [
                            {
                                "token": "S1:P2",
                                "source_index": 1,
                                "passage_index": 2,
                                "source_ref": evidence_id,
                                "evidence_id": evidence_id,
                                "snapshot_id": snapshot_artifact_id,
                                "locator": passage_locator,
                                "excerpt_sha256": passage_sha256,
                                "is_upload": is_upload,
                                "document_id": document_id,
                            }
                        ],
                        "unresolved_refs": [],
                    }
                ]
            ),
        }
    }
    stamped = stamp_v2_report_payload(raw_payload)
    raw_json = canonical_json(stamped)
    report_digest = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    stored_digest = (
        ("0" if report_digest[0] != "0" else "1") + report_digest[1:]
        if tamper_report_digest
        else report_digest
    )
    report_art = AgentArtifact(
        artifact_id=report_id,
        run_id=run_id,
        organization_id=org_id,
        kind="research_report",
        media_type="application/json",
        status=report_status,
        storage_uri=f"inline://{report_id}",
        content_sha256=stored_digest,
        trust="derived_untrusted",
        producer="literature_review_agent",
        producer_kind="system",
        metadata_={
            "content": raw_json,
            REPORT_VERSION_METADATA_KEY: "v2",
            INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
        },
    )
    rows: list[Any] = [run, task, snap_art, ev_row, report_art]
    if pin_version is not None:
        rows.append(
            AgentRunConfigSnapshot(
                config_snapshot_id=f"cfg-{run_id}",
                run_id=run_id,
                tenant_id=str(org_id),
                organization_id=org_id,
                authority_id="auth-1",
                authority_version="1.0.0",
                workflow_definition_id="wf-1",
                workflow_definition_version="1.0.0",
                routing_policy_id="rp-1",
                routing_policy_version="1.0.0",
                pinned_versions=_v2_pins(pin_version),
                configuration={},
                content_sha256="b" * 64,
                contract_schema_version="1.0.0",
            )
        )
    session.add_all(rows)
    await session.commit()
    handle = build_citation_handle(
        artifact_id=report_id,
        raw_artifact_sha256=report_digest,
        finding_ordinal=0,
        binding_index=0,
    )
    return handle, report_id


@pytest.mark.asyncio
async def test_citation_handle_resolves_later_passage_and_preserves_ordinary_read(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path)
    prefix = b"A" * (MAX_EXCERPT_CHARS + 200)
    later = b"LATER CITED PASSAGE: hazard ratio 0.68 (95% CI 0.55-0.84)."
    suffix = b"Z" * 128
    raw = prefix + later + suffix
    uri = store.put(raw)
    snap_sha = snapshot_digest(raw)
    later_start = len(prefix)
    later_end = later_start + len(later)
    later_locator = f"bytes:{later_start}-{later_end}"
    later_sha = snapshot_digest(later)

    handle, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-later",
        org_id=ORG_A,
        evidence_id="ev-later",
        snapshot_artifact_id="snap-later",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=later_locator,
        passage_sha256=later_sha,
    )

    ordinary = await read_run_evidence_excerpt(
        db_session,
        "run-later",
        "ev-later",
        organization_id=str(ORG_A),
        snapshot_root=tmp_path,
    )
    assert ordinary.availability == "available"
    assert ordinary.locator == f"bytes:0-{len(raw)}"
    assert ordinary.excerpt == "A" * MAX_EXCERPT_CHARS
    assert "LATER CITED PASSAGE" not in (ordinary.excerpt or "")
    assert ordinary.citation_handle is None
    assert ordinary.excerpt_sha256 is None

    cited = await read_run_evidence_excerpt(
        db_session,
        "run-later",
        "ev-later",
        organization_id=str(ORG_A),
        citation_handle=handle,
        snapshot_root=tmp_path,
    )
    assert cited.availability == "available"
    assert cited.locator == later_locator
    assert cited.content_sha256 == snap_sha
    assert cited.excerpt == later.decode("utf-8")
    assert cited.excerpt_sha256 == later_sha
    assert cited.citation_handle == handle


@pytest.mark.asyncio
async def test_citation_handle_rejects_swapped_run_artifact_handle_org_and_locator(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path)
    raw = b"prefix " + b"TARGET_PASSAGE_ALPHA" + b" middle " + b"TARGET_PASSAGE_BETA"
    uri = store.put(raw)
    snap_sha = snapshot_digest(raw)
    start_a = raw.index(b"TARGET_PASSAGE_ALPHA")
    end_a = start_a + len(b"TARGET_PASSAGE_ALPHA")
    loc_a = f"bytes:{start_a}-{end_a}"
    sha_a = snapshot_digest(raw[start_a:end_a])

    handle_a, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-swap-a",
        org_id=ORG_A,
        evidence_id="ev-swap-a",
        snapshot_artifact_id="snap-swap-a",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=loc_a,
        passage_sha256=sha_a,
    )
    # Second run owned by same org with its own evidence and report.
    start_b = raw.index(b"TARGET_PASSAGE_BETA")
    end_b = start_b + len(b"TARGET_PASSAGE_BETA")
    await _seed_v2_citation_run(
        db_session,
        run_id="run-swap-b",
        org_id=ORG_A,
        evidence_id="ev-swap-b",
        snapshot_artifact_id="snap-swap-b",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{start_b}-{end_b}",
        passage_sha256=snapshot_digest(raw[start_b:end_b]),
    )
    # Second evidence row in run-swap-a to test swapping evidence_id/locator.
    db_session.add(
        AgentEvidence(
            id=uuid.uuid4(),
            evidence_id="ev-swap-other",
            run_id="run-swap-a",
            task_id="task-run-swap-a",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri="https://arxiv.org/abs/2401.88888",
            snapshot_artifact_id="snap-swap-a",
            content_sha256=snap_sha,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=datetime(2026, 12, 30, 12, 1, 0, tzinfo=UTC),
        )
    )
    await db_session.commit()

    # 1. Swapped organization -> indistinguishable from missing run (RunNotFoundError).
    with pytest.raises(RunNotFoundError) as foreign_err:
        await read_run_evidence_excerpt(
            db_session,
            "run-swap-a",
            "ev-swap-a",
            organization_id=str(ORG_B),
            citation_handle=handle_a,
            snapshot_root=tmp_path,
        )
    with pytest.raises(RunNotFoundError) as missing_err:
        await read_run_evidence_excerpt(
            db_session,
            "run-missing",
            "ev-swap-a",
            organization_id=str(ORG_B),
            citation_handle=handle_a,
            snapshot_root=tmp_path,
        )
    assert str(foreign_err.value) == str(missing_err.value) == "Run not found"

    # 2. Swapped run (handle from run-swap-a requested against run-swap-b) -> unavailable, no fallback.
    swapped_run = await read_run_evidence_excerpt(
        db_session,
        "run-swap-b",
        "ev-swap-b",
        organization_id=str(ORG_A),
        citation_handle=handle_a,
        snapshot_root=tmp_path,
    )
    assert swapped_run.availability == "unavailable"
    assert swapped_run.excerpt is None
    assert swapped_run.excerpt_sha256 is None

    # 3. Swapped evidence_id in same run -> unavailable, no fallback.
    swapped_ev = await read_run_evidence_excerpt(
        db_session,
        "run-swap-a",
        "ev-swap-other",
        organization_id=str(ORG_A),
        citation_handle=handle_a,
        snapshot_root=tmp_path,
    )
    assert swapped_ev.availability == "unavailable"
    assert swapped_ev.excerpt is None
    assert swapped_ev.excerpt_sha256 is None

    # 4. Swapped/malformed/empty handle -> unavailable, never falls back to default excerpt.
    for bad_handle in ("", "not-a-handle", "ch_" + "0" * 24):
        bad = await read_run_evidence_excerpt(
            db_session,
            "run-swap-a",
            "ev-swap-a",
            organization_id=str(ORG_A),
            citation_handle=bad_handle,
            snapshot_root=tmp_path,
        )
        assert bad.availability == "unavailable"
        assert bad.excerpt is None
        assert bad.excerpt_sha256 is None

    # 5. Swapped/corrupted report artifact digest -> unavailable.
    handle_corrupt, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-corrupt-report",
        org_id=ORG_A,
        evidence_id="ev-corrupt-report",
        snapshot_artifact_id="snap-corrupt-report",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=loc_a,
        passage_sha256=sha_a,
        tamper_report_digest=True,
    )
    corrupt_report = await read_run_evidence_excerpt(
        db_session,
        "run-corrupt-report",
        "ev-corrupt-report",
        organization_id=str(ORG_A),
        citation_handle=handle_corrupt,
        snapshot_root=tmp_path,
    )
    assert corrupt_report.availability == "unavailable"
    assert corrupt_report.excerpt is None

    # 6. Wrong trusted pin (v1 pin for v2 report) -> unavailable.
    handle_bad_pin, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-wrong-pin",
        org_id=ORG_A,
        evidence_id="ev-wrong-pin",
        snapshot_artifact_id="snap-wrong-pin",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=loc_a,
        passage_sha256=sha_a,
        pin_version="v1",
    )
    wrong_pin = await read_run_evidence_excerpt(
        db_session,
        "run-wrong-pin",
        "ev-wrong-pin",
        organization_id=str(ORG_A),
        citation_handle=handle_bad_pin,
        snapshot_root=tmp_path,
    )
    assert wrong_pin.availability == "unavailable"
    assert wrong_pin.excerpt is None

    # 7. Swapped locator / mismatched passage digest -> unavailable.
    handle_bad_loc, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-wrong-loc",
        org_id=ORG_A,
        evidence_id="ev-wrong-loc",
        snapshot_artifact_id="snap-wrong-loc",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{start_b}-{end_b}",
        passage_sha256=sha_a,  # digest of A, locator of B
    )
    wrong_loc = await read_run_evidence_excerpt(
        db_session,
        "run-wrong-loc",
        "ev-wrong-loc",
        organization_id=str(ORG_A),
        citation_handle=handle_bad_loc,
        snapshot_root=tmp_path,
    )
    assert wrong_loc.availability == "unavailable"
    assert wrong_loc.excerpt is None


@pytest.mark.asyncio
async def test_citation_handle_redacts_secret_after_verifying_raw_passage_digest(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path)
    prefix = b"P" * 200
    secret = "sk-live-secret999999"
    passage_raw = f"Auth header used {secret} during audit.".encode()
    raw = prefix + passage_raw + b" trailing"
    uri = store.put(raw)
    snap_sha = snapshot_digest(raw)
    p_start = len(prefix)
    p_end = p_start + len(passage_raw)
    raw_passage_sha = snapshot_digest(passage_raw)

    handle, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-redacted-cite",
        org_id=ORG_A,
        evidence_id="ev-redacted-cite",
        snapshot_artifact_id="snap-redacted-cite",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{p_start}-{p_end}",
        passage_sha256=raw_passage_sha,
    )

    result = await read_run_evidence_excerpt(
        db_session,
        "run-redacted-cite",
        "ev-redacted-cite",
        organization_id=str(ORG_A),
        citation_handle=handle,
        snapshot_root=tmp_path,
    )
    assert result.availability == "available"
    assert result.excerpt is not None
    assert secret not in result.excerpt
    assert REDACTION_MARKER in result.excerpt
    assert result.excerpt_sha256 == raw_passage_sha
    assert snapshot_digest(result.excerpt.encode("utf-8")) != result.excerpt_sha256


@pytest.mark.asyncio
async def test_citation_handle_upload_bounds_and_deletion_rechecked_on_every_read(
    db_session: AsyncSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = Fernet.generate_key().decode("ascii")
    cipher = MemoryEncryption(key, env_fallback=False)
    monkeypatch.setattr("src.core.acquisition.service.document_cipher", lambda: cipher)

    outside_prefix = "CONFIDENTIAL_OUTSIDE_BEFORE "
    owned_body = "OWNED_START " + "CITED_UPLOAD_PASSAGE: p=0.002 " + "OWNED_END"
    outside_suffix = " CONFIDENTIAL_OUTSIDE_AFTER"
    full_text = outside_prefix + owned_body + outside_suffix
    full_bytes = full_text.encode("utf-8")
    full_sha = snapshot_digest(full_bytes)

    doc_id = uuid.uuid4()
    db_session.add(
        UploadedDocument(
            id=doc_id,
            organization_id=ORG_A,
            user_id=uuid.uuid4(),
            filename_enc=cipher.encrypt_text("manuscript.pdf"),
            media_type="pdf",
            source_sha256=full_sha,
            text_sha256=full_sha,
            char_count=len(full_text),
            page_count=1,
            pages=[[1, 0, len(full_text)]],
            extractor_version="pymupdf:1.0",
            invisible_chars_removed=0,
            text_enc=cipher.encrypt_text(full_text),
            declared_authors_enc=cipher.encrypt_text("[]"),
            expires_at=datetime.now(UTC) + timedelta(hours=2),
            deletion_generation=0,
        )
    )
    await db_session.commit()

    owned_start = len(outside_prefix.encode("utf-8"))
    owned_end = owned_start + len(owned_body.encode("utf-8"))
    owned_locator = f"bytes:{owned_start}-{owned_end}"

    cited_bytes = b"CITED_UPLOAD_PASSAGE: p=0.002"
    cited_start = full_bytes.index(cited_bytes)
    cited_end = cited_start + len(cited_bytes)
    cited_locator = f"bytes:{cited_start}-{cited_end}"
    cited_sha = snapshot_digest(cited_bytes)

    upload_uri = f"{UPLOADED_DOCUMENT_URI_PREFIX}{doc_id}"
    handle_in_bounds, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-upload-ok",
        org_id=ORG_A,
        evidence_id="ev-upload-ok",
        snapshot_artifact_id="snap-upload-ok",
        snapshot_uri=upload_uri,
        snapshot_sha256=full_sha,
        evidence_locator=owned_locator,
        passage_locator=cited_locator,
        passage_sha256=cited_sha,
        source_type="uploaded_document",
        source_uri=upload_uri,
        is_upload=True,
        document_id=str(doc_id),
    )

    # Out-of-bounds upload subrange: starts before owned_locator even though valid in full document.
    oob_bytes = full_bytes[0:20]
    handle_oob, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-upload-oob",
        org_id=ORG_A,
        evidence_id="ev-upload-oob",
        snapshot_artifact_id="snap-upload-oob",
        snapshot_uri=upload_uri,
        snapshot_sha256=full_sha,
        evidence_locator=owned_locator,
        passage_locator="bytes:0-20",
        passage_sha256=snapshot_digest(oob_bytes),
        source_type="uploaded_document",
        source_uri=upload_uri,
        is_upload=True,
        document_id=str(doc_id),
    )

    ok_res = await read_run_evidence_excerpt(
        db_session,
        "run-upload-ok",
        "ev-upload-ok",
        organization_id=str(ORG_A),
        citation_handle=handle_in_bounds,
        snapshot_root=tmp_path,
    )
    assert ok_res.availability == "available"
    assert ok_res.excerpt == cited_bytes.decode("utf-8")
    assert ok_res.locator == cited_locator
    assert ok_res.excerpt_sha256 == cited_sha

    oob_res = await read_run_evidence_excerpt(
        db_session,
        "run-upload-oob",
        "ev-upload-oob",
        organization_id=str(ORG_A),
        citation_handle=handle_oob,
        snapshot_root=tmp_path,
    )
    assert oob_res.availability == "unavailable"
    assert oob_res.excerpt is None
    assert oob_res.excerpt_sha256 is None

    # Delete the uploaded document after earlier success; re-reading MUST fail unavailable.
    await db_session.execute(
        delete(UploadedDocument).where(UploadedDocument.id == doc_id)
    )
    await db_session.commit()

    after_delete = await read_run_evidence_excerpt(
        db_session,
        "run-upload-ok",
        "ev-upload-ok",
        organization_id=str(ORG_A),
        citation_handle=handle_in_bounds,
        snapshot_root=tmp_path,
    )
    assert after_delete.availability == "unavailable"
    assert after_delete.excerpt is None
    assert after_delete.excerpt_sha256 is None


@pytest.mark.asyncio
async def test_citation_handle_fails_unavailable_on_oversized_corrupt_and_invalidated_snapshot(
    db_session: AsyncSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path)
    raw = b"0123456789" + b"VERIFIED_PASSAGE_BODY" + b"0123456789"
    uri = store.put(raw)
    snap_sha = snapshot_digest(raw)
    p_start = 10
    p_end = p_start + len(b"VERIFIED_PASSAGE_BODY")
    p_sha = snapshot_digest(raw[p_start:p_end])

    handle, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-snap-guards",
        org_id=ORG_A,
        evidence_id="ev-snap-guards",
        snapshot_artifact_id="snap-snap-guards",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{p_start}-{p_end}",
        passage_sha256=p_sha,
    )

    # Oversized snapshot -> unavailable.
    monkeypatch.setattr(evidence_service, "MAX_SNAPSHOT_BYTES", 8)
    oversized = await read_run_evidence_excerpt(
        db_session,
        "run-snap-guards",
        "ev-snap-guards",
        organization_id=str(ORG_A),
        citation_handle=handle,
        snapshot_root=tmp_path,
    )
    assert oversized.availability == "unavailable"
    assert oversized.excerpt is None
    monkeypatch.undo()

    # Corrupt snapshot on disk -> unavailable (fails full raw snapshot digest first).
    snap_path = tmp_path / snap_sha[:2] / snap_sha
    snap_path.chmod(0o644)
    snap_path.write_bytes(b"X" * len(raw))
    corrupt = await read_run_evidence_excerpt(
        db_session,
        "run-snap-guards",
        "ev-snap-guards",
        organization_id=str(ORG_A),
        citation_handle=handle,
        snapshot_root=tmp_path,
    )
    assert corrupt.availability == "unavailable"
    assert corrupt.excerpt is None

    # Invalidated snapshot artifact -> unavailable.
    handle_inv, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-snap-inv",
        org_id=ORG_A,
        evidence_id="ev-snap-inv",
        snapshot_artifact_id="snap-snap-inv",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{p_start}-{p_end}",
        passage_sha256=p_sha,
        snapshot_status="invalidated",
    )
    invalidated = await read_run_evidence_excerpt(
        db_session,
        "run-snap-inv",
        "ev-snap-inv",
        organization_id=str(ORG_A),
        citation_handle=handle_inv,
        snapshot_root=tmp_path,
    )
    assert invalidated.availability == "unavailable"
    assert invalidated.excerpt is None


@pytest.mark.asyncio
async def test_citation_handle_rejects_invalidated_report_missing_pin_and_mismatched_upload_flags(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path)
    raw = b"alpha " + b"PASSAGE_DATA" + b" omega"
    uri = store.put(raw)
    snap_sha = snapshot_digest(raw)
    p_start = raw.index(b"PASSAGE_DATA")
    p_end = p_start + len(b"PASSAGE_DATA")
    p_sha = snapshot_digest(raw[p_start:p_end])

    handle_inv_report, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-inv-report",
        org_id=ORG_A,
        evidence_id="ev-inv-report",
        snapshot_artifact_id="snap-inv-report",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{p_start}-{p_end}",
        passage_sha256=p_sha,
        report_status="invalidated",
    )
    res_inv = await read_run_evidence_excerpt(
        db_session,
        "run-inv-report",
        "ev-inv-report",
        organization_id=str(ORG_A),
        citation_handle=handle_inv_report,
        snapshot_root=tmp_path,
    )
    assert res_inv.availability == "unavailable"
    assert res_inv.excerpt is None

    handle_no_pin, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-no-pin",
        org_id=ORG_A,
        evidence_id="ev-no-pin",
        snapshot_artifact_id="snap-no-pin",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{p_start}-{p_end}",
        passage_sha256=p_sha,
        pin_version=None,
    )
    res_no_pin = await read_run_evidence_excerpt(
        db_session,
        "run-no-pin",
        "ev-no-pin",
        organization_id=str(ORG_A),
        citation_handle=handle_no_pin,
        snapshot_root=tmp_path,
    )
    assert res_no_pin.availability == "unavailable"
    assert res_no_pin.excerpt is None

    # Binding claims is_upload=True on a non-upload filesystem snapshot -> unavailable.
    handle_upload_mismatch, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-upload-flag-mismatch",
        org_id=ORG_A,
        evidence_id="ev-upload-flag-mismatch",
        snapshot_artifact_id="snap-upload-flag-mismatch",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{p_start}-{p_end}",
        passage_sha256=p_sha,
        is_upload=True,
    )
    res_mismatch = await read_run_evidence_excerpt(
        db_session,
        "run-upload-flag-mismatch",
        "ev-upload-flag-mismatch",
        organization_id=str(ORG_A),
        citation_handle=handle_upload_mismatch,
        snapshot_root=tmp_path,
    )
    assert res_mismatch.availability == "unavailable"
    assert res_mismatch.excerpt is None


@pytest.mark.asyncio
async def test_excerpt_route_no_store_headers_ignores_caller_ranges_and_report_list_has_no_snapshot_fanout(
    db_session: AsyncSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from src.api.routes.run_evidence import router as evidence_router
    from src.api.services.run_read_service import RunReadService
    from src.middleware.auth_middleware import get_current_token
    from src.middleware.tenant_context import TenantContext, get_tenant_context
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.session import get_session

    # Ensure agent_claim_supports table exists for RunReadService.artifacts().
    bind = db_session.bind
    assert isinstance(bind, AsyncEngine)
    async with bind.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all,
            tables=[Base.metadata.tables[AgentClaimSupport.__tablename__]],
        )

    store = FilesystemSnapshotStore(root=tmp_path)
    prefix = b"B" * (MAX_EXCERPT_CHARS + 50)
    later = b"ROUTE_VERIFIED_LATER_PASSAGE"
    raw = prefix + later
    uri = store.put(raw)
    snap_sha = snapshot_digest(raw)
    p_start = len(prefix)
    p_end = p_start + len(later)
    p_sha = snapshot_digest(later)

    handle, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-route",
        org_id=ORG_A,
        evidence_id="ev-route",
        snapshot_artifact_id="snap-route",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{p_start}-{p_end}",
        passage_sha256=p_sha,
    )
    monkeypatch.setattr(app_settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    # Report list read must NOT open any snapshot store files (no snapshot fan-out).
    def _forbid_snapshot_get(*_args: Any, **_kwargs: Any) -> bytes:
        raise AssertionError("report list read must not read snapshots")

    monkeypatch.setattr(FilesystemSnapshotStore, "get", _forbid_snapshot_get)
    artifacts_page = await RunReadService(db_session, str(ORG_A)).artifacts(
        "run-route", limit=50
    )
    report_items = [
        item for item in artifacts_page.items if item.type == "research_report"
    ]
    assert len(report_items) == 1
    assert report_items[0].report_view is not None
    assert report_items[0].report_view.findings[0].citations[0].handle == handle
    monkeypatch.undo()
    monkeypatch.setattr(app_settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    app = FastAPI()
    app.include_router(evidence_router, prefix="/api/v1")
    active_org = [str(ORG_A)]

    async def _fake_token() -> dict[str, str]:
        return {"sub": "user-1"}

    async def _fake_tenant() -> TenantContext:
        return TenantContext(organization_id=active_org[0], user_id="user-1")

    async def _fake_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_current_token] = _fake_token
    app.dependency_overrides[get_tenant_context] = _fake_tenant
    app.dependency_overrides[get_session] = _fake_session

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Caller-supplied range params are ignored; handle resolves canonical later passage.
        resp = await client.get(
            "/api/v1/runs/run-route/evidence/ev-route/excerpt",
            params={
                "citation_handle": handle,
                "locator": "bytes:0-10",
                "start": "0",
                "end": "10",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-store"
        body = resp.json()
        assert body["availability"] == "available"
        assert body["excerpt"] == later.decode("utf-8")
        assert body["locator"] == f"bytes:{p_start}-{p_end}"
        assert body["excerpt_sha256"] == p_sha

        # Unknown handle returns 200 unavailable with no-store and no fallback text.
        bad = await client.get(
            "/api/v1/runs/run-route/evidence/ev-route/excerpt",
            params={"citation_handle": "ch_" + "f" * 24},
        )
        assert bad.status_code == 200
        assert bad.headers.get("cache-control") == "no-store"
        assert bad.json()["availability"] == "unavailable"
        assert bad.json()["excerpt"] is None

        # Wrong organization returns 404 with no-store, identical to missing run.
        active_org[0] = str(ORG_B)
        foreign = await client.get(
            "/api/v1/runs/run-route/evidence/ev-route/excerpt",
            params={"citation_handle": handle},
        )
        missing = await client.get(
            "/api/v1/runs/run-does-not-exist/evidence/ev-route/excerpt",
            params={"citation_handle": handle},
        )
        assert foreign.status_code == 404
        assert foreign.headers.get("cache-control") == "no-store"
        assert (foreign.status_code, foreign.text) == (
            missing.status_code,
            missing.text,
        )


@pytest.mark.asyncio
async def test_oversize_cited_passage_returns_unavailable_while_ordinary_read_unchanged(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    store = FilesystemSnapshotStore(root=tmp_path)
    oversize_passage = b"X" * (MAX_EXCERPT_CHARS + 1)
    exact_passage = b"Y" * MAX_EXCERPT_CHARS
    raw = oversize_passage + b"\n" + exact_passage
    uri = store.put(raw)
    snap_sha = snapshot_digest(raw)

    over_end = len(oversize_passage)
    over_handle, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-oversize",
        org_id=ORG_A,
        evidence_id="ev-oversize",
        snapshot_artifact_id="snap-oversize",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:0-{over_end}",
        passage_sha256=snapshot_digest(oversize_passage),
    )

    exact_start = over_end + 1
    exact_end = exact_start + len(exact_passage)
    exact_sha = snapshot_digest(exact_passage)
    exact_handle, _ = await _seed_v2_citation_run(
        db_session,
        run_id="run-exact-limit",
        org_id=ORG_A,
        evidence_id="ev-exact-limit",
        snapshot_artifact_id="snap-exact-limit",
        snapshot_uri=uri,
        snapshot_sha256=snap_sha,
        evidence_locator=f"bytes:0-{len(raw)}",
        passage_locator=f"bytes:{exact_start}-{exact_end}",
        passage_sha256=exact_sha,
    )

    ordinary = await read_run_evidence_excerpt(
        db_session,
        "run-oversize",
        "ev-oversize",
        organization_id=str(ORG_A),
        snapshot_root=tmp_path,
    )
    assert ordinary.availability == "available"
    assert ordinary.excerpt == "X" * MAX_EXCERPT_CHARS

    cited_over = await read_run_evidence_excerpt(
        db_session,
        "run-oversize",
        "ev-oversize",
        organization_id=str(ORG_A),
        citation_handle=over_handle,
        snapshot_root=tmp_path,
    )
    assert cited_over.availability == "unavailable"
    assert cited_over.excerpt is None
    assert cited_over.excerpt_sha256 is None
    assert cited_over.citation_handle == over_handle

    cited_exact = await read_run_evidence_excerpt(
        db_session,
        "run-exact-limit",
        "ev-exact-limit",
        organization_id=str(ORG_A),
        citation_handle=exact_handle,
        snapshot_root=tmp_path,
    )
    assert cited_exact.availability == "available"
    assert cited_exact.excerpt == exact_passage.decode("utf-8")
    assert cited_exact.excerpt_sha256 == exact_sha
    assert cited_exact.citation_handle == exact_handle


@pytest.mark.asyncio
async def test_list_run_evidence_reports_source_purged_for_invalidated_non_upload_snapshot(
    db_session: AsyncSession,
) -> None:
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
    run, task = _make_succeeded_run_and_task(
        "run-inv-meta", ORG_A, task_key="search", objective="Search literature"
    )
    live_snap = AgentArtifact(
        artifact_id="snap-live",
        run_id="run-inv-meta",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="text/plain",
        status="final",
        storage_uri=f"file:///tmp/nonexistent-still-final/{'a' * 64}",
        content_sha256="a" * 64,
        trust="external_untrusted",
        producer="search-evidence-recorder",
        producer_kind="system",
    )
    inv_snap = AgentArtifact(
        artifact_id="snap-inv",
        run_id="run-inv-meta",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="text/plain",
        status="invalidated",
        storage_uri=f"file:///tmp/invalidated/{'b' * 64}",
        content_sha256="b" * 64,
        trust="external_untrusted",
        producer="search-evidence-recorder",
        producer_kind="system",
    )
    ev_live = AgentEvidence(
        id=uuid.uuid4(),
        evidence_id="ev-live",
        run_id="run-inv-meta",
        task_id=task.task_id,
        organization_id=ORG_A,
        source_type="search_result",
        source_uri="https://arxiv.org/abs/2601.00001",
        snapshot_artifact_id=live_snap.artifact_id,
        content_sha256="a" * 64,
        locator="bytes:0-10",
        locator_scheme="bytes",
        locator_start=0,
        locator_end=10,
        trust="external_untrusted",
        producer_kind="system",
        parent_evidence_ids=[],
        acquired_at=now,
    )
    ev_inv = AgentEvidence(
        id=uuid.uuid4(),
        evidence_id="ev-inv",
        run_id="run-inv-meta",
        task_id=task.task_id,
        organization_id=ORG_A,
        source_type="search_result",
        source_uri="https://arxiv.org/abs/2601.00002",
        snapshot_artifact_id=inv_snap.artifact_id,
        content_sha256="b" * 64,
        locator="bytes:0-10",
        locator_scheme="bytes",
        locator_start=0,
        locator_end=10,
        trust="external_untrusted",
        producer_kind="system",
        parent_evidence_ids=[],
        acquired_at=now + timedelta(seconds=1),
    )
    db_session.add_all([run, task, live_snap, inv_snap, ev_live, ev_inv])
    await db_session.commit()

    page = await list_run_evidence(
        db_session, "run-inv-meta", organization_id=str(ORG_A)
    )
    status_by_id = {item.evidence_id: item.source_status for item in page.items}
    assert status_by_id == {
        "ev-live": "available",
        "ev-inv": "source_purged",
    }
