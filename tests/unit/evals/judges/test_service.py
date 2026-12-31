"""Focused offline tests for StructuredClaimSupportService and run_citations binding."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from src.api.services.evidence_service import RunNotFoundError
from src.api.services.run_read_service import public_claim_support_rows
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.claims.materiality import (
    build_inventory,
    build_structured_finding_inventory,
)
from src.core.claims.recording import ClaimSupportRecorder
from src.core.claims.resolution import ClaimSupportResolver
from src.core.claims.run_citations import REPORT_KIND, bind_run_citations
from src.core.contracts import (
    AbsentEvidenceReason,
    Artifact,
    ArtifactStatus,
    ClaimSupport,
    ClaimSupportStatus,
    Evidence,
    ProducerKind,
    PromptBinding,
    TrustClassification,
)
from src.core.contracts.citation import (
    CitationField,
    CitationStatus,
    MetadataCandidate,
    MetadataProvenance,
)
from src.evals.judges.claim_support import (
    AtomJudgement,
    ClaimJudgeRequest,
    ClaimSupportEvaluator,
    JudgeCallResult,
    JudgeOutput,
)
from src.evals.judges.service import StructuredClaimSupportService
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_lifecycle import AgentRun
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.services.report_source_projection import run_citation_input

NOW = datetime(2026, 12, 29, 22, 30, tzinfo=UTC)
BINDING = PromptBinding.for_rendered(
    prompt_id="claim_support",
    prompt_version="1",
    template_source="Judge claim against excerpts.",
    rendered_text="Judge claim against E1.",
)
CLAIM_1 = "Slow-wave sleep stabilizes hippocampal memory traces across nights."
CLAIM_2 = "Caffeine doubles slow-wave sleep duration across all cohorts."
UNGROUNDED = "Ungrounded assertion with no source reference attached."


@pytest.fixture
async def run_db() -> Any:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all,
            tables=[
                AgentRun.__table__,
                Base.metadata.tables[AgentRunConfigSnapshot.__tablename__],
                AgentArtifact.__table__,
                AgentEvidence.__table__,
                AgentClaimSupport.__table__,
            ],
        )
    yield factory
    await engine.dispose()


async def _add_run(session: AsyncSession, run_id: str, org_id: UUID) -> None:
    session.add(
        AgentRun(
            run_id=run_id,
            tenant_id=str(org_id),
            organization_id=org_id,
            workflow_definition_id="research.single-worker",
            workflow_definition_version="1.0.0",
            routing_policy_id="default",
            routing_policy_version="1.0.0",
            idempotency_key=f"idem-{run_id}",
            requested_by="tester",
            status="succeeded",
        )
    )
    await session.flush()


async def _add_snapshot_evidence(
    session: AsyncSession,
    store: FilesystemSnapshotStore,
    *,
    run_id: str,
    org_id: UUID,
    evidence_id: str,
    body: bytes,
    source_type: str = "search_result",
    write_blob: bool = True,
) -> tuple[str, Path]:
    digest = hashlib.sha256(body).hexdigest()
    snap_id = f"snap-{evidence_id}"
    uri = (
        store.put(body) if write_blob else f"file://{store._root / digest[:2] / digest}"
    )
    blob_path = store._root / digest[:2] / digest
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=snap_id,
            run_id=run_id,
            task_id="task-1",
            attempt_id="attempt-1",
            kind="source_snapshot",
            media_type="text/plain",
            storage_uri=uri,
            content_sha256=digest,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer="source-acquisition",
            producer_kind=ProducerKind.SYSTEM,
            created_at=NOW,
            metadata={},
        ),
        organization_id=org_id,
    )
    await EvidenceRepository(session).record_evidence(
        Evidence(
            evidence_id=evidence_id,
            run_id=run_id,
            task_id="task-1",
            source_type=source_type,
            source_uri=f"https://example.org/{evidence_id}",
            snapshot_artifact_id=snap_id,
            content_sha256=digest,
            locator=f"bytes:0-{len(body)}",
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            acquired_at=NOW,
        ),
        organization_id=org_id,
    )
    return digest, blob_path


def _grounded_report(
    findings: list[tuple[str, list[str]]],
    *,
    ungrounded: list[str] | None = None,
    recorded: list[str] | None = None,
    include_verification: bool = False,
) -> str:
    worker: dict[str, Any] = {
        "analysis_status": "grounded",
        "evidence_status": "recorded",
        "key_findings": [text for text, _ in findings],
        "finding_sources": [
            {"finding": text, "refs": list(eids), "evidence_ids": list(eids)}
            for text, eids in findings
        ],
        "ungrounded_findings": [
            {"finding": text, "reason": "missing_ref"} for text in (ungrounded or [])
        ],
        "source_evidence": {
            "recorded": recorded
            if recorded is not None
            else sorted({eid for _, eids in findings for eid in eids})
        },
    }
    payload: dict[str, Any] = {"worker-1": worker}
    if include_verification:
        payload["verification"] = {
            "worker-1": {"verdict": "pass", "issues": ["internal verifier note"]}
        }
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )


async def _add_report(
    session: AsyncSession,
    *,
    run_id: str,
    org_id: UUID,
    text: str,
    media_type: str = "application/json",
    tampered_digest: bool = False,
    seed_fill_in: bool = True,
) -> str:
    artifact_id = f"report-{run_id}"
    digest = (
        ("0" * 64)
        if tampered_digest
        else hashlib.sha256(text.encode("utf-8")).hexdigest()
    )
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=artifact_id,
            run_id=run_id,
            task_id="task-1",
            attempt_id="attempt-1",
            kind=REPORT_KIND,
            media_type=media_type,
            storage_uri=f"memory://artifacts/{artifact_id}",
            content_sha256=digest,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.DERIVED_UNTRUSTED,
            producer="direct_execution_service",
            producer_kind=ProducerKind.SYSTEM,
            created_at=NOW,
            metadata={"content": text},
        ),
        organization_id=org_id,
    )
    if seed_fill_in and not tampered_digest:
        inv = build_inventory(
            artifact_id=artifact_id, artifact_kind=REPORT_KIND, source=text
        )
        seq = 0

        def next_id() -> str:
            nonlocal seq
            seq += 1
            return f"{artifact_id}:support-{seq}"

        resolution = ClaimSupportResolver(id_factory=next_id).resolve(
            inventory=inv, run_id=run_id, verdicts=(), resolved_at=NOW
        )
        await ClaimSupportRecorder(ClaimSupportRepository(session)).record(
            resolution, organization_id=org_id
        )
    return artifact_id


def _metadata_for(
    eid: str, *, crossref_eid: str = "ev-cr-1", doi: str = "10.1000/sleep.1"
) -> dict[str, tuple[MetadataCandidate, ...]]:
    return {
        eid: (
            MetadataCandidate(
                field=CitationField.AUTHOR,
                value="Diekelmann",
                provenance=MetadataProvenance.REGISTRY,
                evidence_id=crossref_eid,
                position=0,
            ),
            MetadataCandidate(
                field=CitationField.YEAR,
                value="2010",
                provenance=MetadataProvenance.REGISTRY,
                evidence_id=crossref_eid,
            ),
            MetadataCandidate(
                field=CitationField.DOI,
                value=doi,
                provenance=MetadataProvenance.REGISTRY,
                evidence_id=crossref_eid,
            ),
        )
    }


def _reply(
    verdict_kind: str, top: str, *, labels: tuple[str, ...] | None = None
) -> JudgeCallResult:
    resolved_labels = (
        (("E1",) if verdict_kind in {"supported", "contradicted"} else ())
        if labels is None
        else labels
    )
    return JudgeCallResult(
        output=JudgeOutput(
            rationale=f"Judged {verdict_kind}.",
            atoms=(
                AtomJudgement(
                    atom="a1",
                    verdict=verdict_kind,  # type: ignore[arg-type]
                    evidence_labels=resolved_labels,
                    rationale="Atom checked.",
                ),
            ),
            verdict=top,  # type: ignore[arg-type]
        ),
        prompt_binding=BINDING,
    )


class _TrackingJudge:
    def __init__(
        self,
        replies: dict[str, JudgeCallResult],
        *,
        on_call: Any = None,
    ) -> None:
        self._replies = replies
        self._on_call = on_call
        self.calls: list[ClaimJudgeRequest] = []

    async def judge(self, request: ClaimJudgeRequest) -> JudgeCallResult:
        self.calls.append(request)
        if self._on_call is not None:
            await self._on_call(request)
        return self._replies[request.claim_text]


@pytest.mark.asyncio
async def test_service_judges_outside_tx_persists_and_binds_only_supported_citations(
    run_db: Any, tmp_path: Path
) -> None:
    org_id, run_id = uuid4(), "run-live-e2e"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    report_text = _grounded_report(
        [(CLAIM_1, ["ev-1"]), (CLAIM_2, ["ev-2"])],
        ungrounded=[UNGROUNDED],
        include_verification=True,
    )
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-1",
            body=b"Slow-wave sleep stabilizes hippocampal memory traces.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-2",
            body=b"Caffeine reduces slow-wave sleep duration.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-1",
            body=b'{"crossref_doi":"10.1000/sleep.1"}',
            source_type="api_response",
        )
        artifact_id = await _add_report(
            session, run_id=run_id, org_id=org_id, text=report_text
        )
        await session.commit()

    open_sessions = 0
    sessions_during_judge: list[int] = []

    @asynccontextmanager
    async def tracked_factory() -> AsyncIterator[AsyncSession]:
        nonlocal open_sessions
        open_sessions += 1
        try:
            async with run_db() as sess:
                yield sess
        finally:
            open_sessions -= 1

    async def observe_tx(_req: ClaimJudgeRequest) -> None:
        sessions_during_judge.append(open_sessions)

    judge = _TrackingJudge(
        {
            CLAIM_1: _reply("supported", "pass"),
            CLAIM_2: _reply("contradicted", "fail"),
        },
        on_call=observe_tx,
    )
    service = StructuredClaimSupportService(
        session_factory=tracked_factory,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    outcome = await service.evaluate_run(
        run_id, organization_id=org_id, pass_key="pass-1"
    )

    assert sessions_during_judge == [0, 0]
    assert outcome.skipped_reason is None
    assert outcome.judged_count == 2
    assert outcome.recorded_count == 3

    async with run_db() as session:
        bound = await bind_run_citations(
            session,
            run_id=run_id,
            organization_id=org_id,
            metadata_source=lambda _d: {
                **_metadata_for("ev-1"),
                **_metadata_for("ev-2"),
            },
        )
        bound_no_meta = await bind_run_citations(
            session, run_id=run_id, organization_id=org_id, metadata_source=None
        )
        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_id, organization_id=org_id, latest_per_claim=True
        )
        art = await ArtifactRepository(session).get_artifact(
            artifact_id, organization_id=org_id
        )
        public_rows = public_claim_support_rows(rows, {artifact_id: art})

    assert bound is not None
    assert len(bound.minted) == 1
    assert bound.minted[0].status is CitationStatus.MINTED
    assert bound.minted[0].evidence_id == "ev-1"
    assert bound_no_meta is not None
    assert bound_no_meta.minted == ()
    public_by_text = {row.claim_text: row.status for _, row in public_rows}
    assert public_by_text[CLAIM_1] == ClaimSupportStatus.SUPPORTED.value
    assert public_by_text[CLAIM_2] == ClaimSupportStatus.UNSUPPORTED.value
    assert public_by_text[UNGROUNDED] == ClaimSupportStatus.UNSUPPORTED.value


@pytest.mark.asyncio
async def test_tenant_and_run_isolation_enforced(run_db: Any, tmp_path: Path) -> None:
    org_a, org_b = uuid4(), uuid4()
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    report_text = _grounded_report([(CLAIM_1, ["ev-other-run"])])
    async with run_db() as session:
        await _add_run(session, "run-a", org_a)
        await _add_run(session, "run-other", org_a)
        await _add_snapshot_evidence(
            session,
            store,
            run_id="run-other",
            org_id=org_a,
            evidence_id="ev-other-run",
            body=b"Cross-run evidence.",
        )
        await _add_report(session, run_id="run-a", org_id=org_a, text=report_text)
        await session.commit()

    judge = _TrackingJudge({})
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )

    with pytest.raises(RunNotFoundError):
        await service.evaluate_run("run-a", organization_id=org_b)

    outcome = await service.evaluate_run("run-a", organization_id=org_a)
    assert outcome.judged_count == 0
    assert outcome.recorded_count == 0
    assert judge.calls == []


@pytest.mark.asyncio
async def test_tamper_and_missing_evidence_refused_before_persist_and_bind(
    run_db: Any, tmp_path: Path
) -> None:
    org_id = uuid4()
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")

    # 1. Tampered report digest before Phase 1.
    async with run_db() as session:
        await _add_run(session, "run-bad-report", org_id)
        await _add_report(
            session,
            run_id="run-bad-report",
            org_id=org_id,
            text=_grounded_report([(CLAIM_1, ["ev-1"])]),
            tampered_digest=True,
        )
        await session.commit()

    judge = _TrackingJudge({})
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    bad_report_out = await service.evaluate_run(
        "run-bad-report", organization_id=org_id
    )
    assert bad_report_out.skipped_reason == "final_report_unverifiable"
    assert judge.calls == []

    # 2. Missing snapshot file on disk before Phase 1.
    async with run_db() as session:
        await _add_run(session, "run-missing-snap", org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id="run-missing-snap",
            org_id=org_id,
            evidence_id="ev-miss",
            body=b"Missing file.",
            write_blob=False,
        )
        await _add_report(
            session,
            run_id="run-missing-snap",
            org_id=org_id,
            text=_grounded_report([(CLAIM_1, ["ev-miss"])]),
        )
        await session.commit()

    missing_out = await service.evaluate_run("run-missing-snap", organization_id=org_id)
    assert missing_out.recorded_count == 0
    assert judge.calls == []

    # 3. Snapshot bytes tampered mid-flight between Phase 1 and Phase 3.
    async with run_db() as session:
        await _add_run(session, "run-mid-tamper", org_id)
        _, blob_path = await _add_snapshot_evidence(
            session,
            store,
            run_id="run-mid-tamper",
            org_id=org_id,
            evidence_id="ev-tamper",
            body=b"Original clean evidence.",
        )
        await _add_report(
            session,
            run_id="run-mid-tamper",
            org_id=org_id,
            text=_grounded_report([(CLAIM_1, ["ev-tamper"])]),
        )
        await session.commit()

    async def corrupt_snapshot(_req: ClaimJudgeRequest) -> None:
        blob_path.chmod(0o644)
        blob_path.write_bytes(b"Corrupted mid-flight bytes.")

    tamper_judge = _TrackingJudge(
        {CLAIM_1: _reply("supported", "pass")}, on_call=corrupt_snapshot
    )
    tamper_service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(tamper_judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    tamper_out = await tamper_service.evaluate_run(
        "run-mid-tamper", organization_id=org_id
    )
    assert tamper_out.skipped_reason == "evidence_revalidation_failed"
    assert tamper_out.recorded_count == 0

    # 4. Report invalidated mid-flight between Phase 1 and Phase 3.
    async with run_db() as session:
        await _add_run(session, "run-mid-report", org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id="run-mid-report",
            org_id=org_id,
            evidence_id="ev-mid-r",
            body=b"Clean evidence for mid-flight report test.",
        )
        mid_report_id = await _add_report(
            session,
            run_id="run-mid-report",
            org_id=org_id,
            text=_grounded_report([(CLAIM_1, ["ev-mid-r"])]),
        )
        await session.commit()

    async def invalidate_report(_req: ClaimJudgeRequest) -> None:
        async with run_db() as sess:
            await sess.execute(
                update(AgentArtifact)
                .where(AgentArtifact.artifact_id == mid_report_id)
                .values(status=ArtifactStatus.INVALIDATED.value)
            )
            await sess.commit()

    mid_report_service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(
            _TrackingJudge(
                {CLAIM_1: _reply("supported", "pass")}, on_call=invalidate_report
            )
        ),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    mid_report_out = await mid_report_service.evaluate_run(
        "run-mid-report", organization_id=org_id
    )
    assert mid_report_out.skipped_reason == "report_revalidation_failed"
    assert mid_report_out.recorded_count == 0

    # 5. Snapshot invalidated after judge persist -> binder refuses to mint.
    async with run_db() as session:
        await _add_run(session, "run-snap-inv", org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id="run-snap-inv",
            org_id=org_id,
            evidence_id="ev-inv",
            body=b"Clean evidence before invalidation.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id="run-snap-inv",
            org_id=org_id,
            evidence_id="ev-cr-inv",
            body=b'{"crossref_doi":"10.1000/sleep.1"}',
            source_type="api_response",
        )
        await _add_report(
            session,
            run_id="run-snap-inv",
            org_id=org_id,
            text=_grounded_report([(CLAIM_1, ["ev-inv"])]),
        )
        await session.commit()

    snap_inv_service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(
            _TrackingJudge({CLAIM_1: _reply("supported", "pass")})
        ),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    snap_inv_out = await snap_inv_service.evaluate_run(
        "run-snap-inv", organization_id=org_id
    )
    assert snap_inv_out.recorded_count == 1

    async with run_db() as session:
        await session.execute(
            update(AgentArtifact)
            .where(AgentArtifact.artifact_id == "snap-ev-inv")
            .values(status=ArtifactStatus.INVALIDATED.value)
        )
        await session.commit()
        bound_inv = await bind_run_citations(
            session,
            run_id="run-snap-inv",
            organization_id=org_id,
            metadata_source=lambda _d: _metadata_for(
                "ev-inv", crossref_eid="ev-cr-inv"
            ),
        )
    assert bound_inv is not None
    assert bound_inv.minted == ()


@pytest.mark.asyncio
async def test_explicit_negative_verdict_is_never_overridden(
    run_db: Any, tmp_path: Path
) -> None:
    org_id, run_id = uuid4(), "run-explicit-neg"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    report_text = _grounded_report([(CLAIM_1, ["ev-1"])])
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-1",
            body=b"Evidence text.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-1",
            body=b'{"crossref_doi":"10.1000/sleep.1"}',
            source_type="api_response",
        )
        artifact_id = await _add_report(
            session, run_id=run_id, org_id=org_id, text=report_text, seed_fill_in=False
        )
        inv = build_structured_finding_inventory(
            artifact_id=artifact_id, artifact_kind=REPORT_KIND, source=report_text
        )
        (claim,) = inv.claims
        await ClaimSupportRepository(session).record_claim_support(
            ClaimSupport(
                claim_support_id="cs-explicit-neg",
                run_id=run_id,
                artifact_id=artifact_id,
                claim_id=claim.claim_id,
                claim_text=claim.text,
                status=ClaimSupportStatus.UNSUPPORTED,
                evidence_ids=(),
                absent_evidence_reason=AbsentEvidenceReason.NO_SOURCE_FOUND,
                evaluator_id="manual-audit",
                evaluator_version="1.0",
                producer_kind=ProducerKind.SYSTEM,
                explanation="Explicit negative audit verdict.",
                evaluated_at=NOW,
            ),
            organization_id=org_id,
        )
        await session.commit()

    judge = _TrackingJudge({CLAIM_1: _reply("supported", "pass")})
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    outcome = await service.evaluate_run(run_id, organization_id=org_id)
    assert outcome.recorded_count == 0

    async with run_db() as session:
        bound = await bind_run_citations(
            session,
            run_id=run_id,
            organization_id=org_id,
            metadata_source=lambda _d: _metadata_for("ev-1"),
        )
    assert bound is not None
    assert bound.minted == ()


@pytest.mark.asyncio
async def test_unchecked_structured_and_historical_legacy_reports_preserve_behavior(
    run_db: Any, tmp_path: Path
) -> None:
    org_id = uuid4()
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")

    # 1. Grounded worker-1 report with ONLY resolver fill-ins -> 0 minted citations.
    async with run_db() as session:
        await _add_run(session, "run-unchecked", org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id="run-unchecked",
            org_id=org_id,
            evidence_id="ev-1",
            body=b"Evidence text.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id="run-unchecked",
            org_id=org_id,
            evidence_id="ev-cr-1",
            body=b'{"crossref_doi":"10.1000/sleep.1"}',
            source_type="api_response",
        )
        await _add_report(
            session,
            run_id="run-unchecked",
            org_id=org_id,
            text=_grounded_report([(CLAIM_1, ["ev-1"])]),
        )
        await session.commit()
        unchecked_bound = await bind_run_citations(
            session,
            run_id="run-unchecked",
            organization_id=org_id,
            metadata_source=lambda _d: _metadata_for("ev-1"),
        )
    assert unchecked_bound is not None
    assert unchecked_bound.minted == ()

    # 2. Historical legacy prose report with fixture SUPPORTED verdict -> still mints.
    async with run_db() as session:
        await _add_run(session, "run-legacy", org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id="run-legacy",
            org_id=org_id,
            evidence_id="ev-leg",
            body=b"Legacy evidence.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id="run-legacy",
            org_id=org_id,
            evidence_id="ev-cr-leg",
            body=b'{"crossref_doi":"10.1000/sleep.1"}',
            source_type="api_response",
        )
        legacy_text = CLAIM_1
        art_id = await _add_report(
            session,
            run_id="run-legacy",
            org_id=org_id,
            text=legacy_text,
            media_type="text/plain",
            seed_fill_in=False,
        )
        legacy_inv = build_inventory(
            artifact_id=art_id, artifact_kind=REPORT_KIND, source=legacy_text
        )
        (leg_claim,) = legacy_inv.claims
        await ClaimSupportRepository(session).record_claim_support(
            ClaimSupport(
                claim_support_id="cs-legacy-ok",
                run_id="run-legacy",
                artifact_id=art_id,
                claim_id=leg_claim.claim_id,
                claim_text=leg_claim.text,
                status=ClaimSupportStatus.SUPPORTED,
                evidence_ids=("ev-leg",),
                evaluator_id="fixture.claim_support",
                evaluator_version="1.0",
                producer_kind=ProducerKind.SYSTEM,
                explanation="Fixture verified.",
                evaluated_at=NOW,
            ),
            organization_id=org_id,
        )
        await session.commit()
        legacy_bound = await bind_run_citations(
            session,
            run_id="run-legacy",
            organization_id=org_id,
            metadata_source=lambda _d: _metadata_for(
                "ev-leg", crossref_eid="ev-cr-leg"
            ),
        )

    assert legacy_bound is not None
    assert len(legacy_bound.minted) == 1
    assert legacy_bound.minted[0].evidence_id == "ev-leg"

    judge = _TrackingJudge({})
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    legacy_out = await service.evaluate_run("run-legacy", organization_id=org_id)
    assert legacy_out.skipped_reason == "unsupported_report_shape"
    assert judge.calls == []


@pytest.mark.asyncio
async def test_service_persists_explicit_judge_abstained_marker_only_for_model_abstention(
    run_db: Any, tmp_path: Path
) -> None:
    org_id, run_id = uuid4(), "run-abstain-marker"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    claim_err = "Blue light before bed resets circadian melatonin phase."
    claim_missing = "Exercise boosts slow-wave delta amplitude."
    report_text = _grounded_report(
        [
            (CLAIM_1, ["ev-1"]),
            (CLAIM_2, ["ev-2"]),
            (claim_err, ["ev-3"]),
            (claim_missing, ["ev-missing"]),
        ]
    )
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        for eid, body in (
            ("ev-1", b"Slow-wave sleep stabilizes hippocampal memory traces."),
            ("ev-2", b"Caffeine affects slow-wave sleep."),
            ("ev-3", b"Blue light shifts melatonin onset."),
        ):
            await _add_snapshot_evidence(
                session,
                store,
                run_id=run_id,
                org_id=org_id,
                evidence_id=eid,
                body=body,
            )
        await _add_report(session, run_id=run_id, org_id=org_id, text=report_text)
        await session.commit()

    judge = _TrackingJudge(
        {
            CLAIM_1: _reply("supported", "pass"),
            CLAIM_2: _reply("not_found", "abstain"),
            claim_err: JudgeCallResult(
                output=None,
                prompt_binding=BINDING,
                error_code="provider_error",
            ),
        }
    )
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    outcome = await service.evaluate_run(run_id, organization_id=org_id)
    assert outcome.judged_count == 1
    assert outcome.recorded_count == 4
    assert len(outcome.abstentions) == 3

    async with run_db() as session:
        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_id, organization_id=org_id, latest_per_claim=True
        )
        bound = await bind_run_citations(
            session, run_id=run_id, organization_id=org_id, metadata_source=None
        )

    by_text = {row.claim_text: row for row in rows}
    assert by_text[CLAIM_2].explanation == "judge_abstained"
    assert not by_text[claim_err].explanation.startswith("judge_abstained")
    assert not by_text[claim_missing].explanation.startswith("judge_abstained")
    assert bound is not None
    claims_by_text = {c.text: c for c in bound.claims}
    assert claims_by_text[CLAIM_1].support_status == "supported"
    assert claims_by_text[CLAIM_2].support_status == "abstained"
    assert claims_by_text[claim_err].support_status is None
    assert claims_by_text[claim_missing].support_status is None


@pytest.mark.asyncio
async def test_all_explicit_abstain_pass_persists_without_recording_errors_as_abstentions(
    run_db: Any, tmp_path: Path
) -> None:
    org_id = uuid4()
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")

    # 1. All-abstain pass (one explicit model abstention, one provider error):
    # persists the explicit abstention without marking the provider error as abstained.
    run_abstain = "run-all-abstain"
    report_text = _grounded_report([(CLAIM_1, ["ev-1"]), (CLAIM_2, ["ev-2"])])
    async with run_db() as session:
        await _add_run(session, run_abstain, org_id)
        for eid, body in (
            ("ev-1", b"Slow-wave sleep evidence."),
            ("ev-2", b"Caffeine evidence."),
        ):
            await _add_snapshot_evidence(
                session,
                store,
                run_id=run_abstain,
                org_id=org_id,
                evidence_id=eid,
                body=body,
            )
        art_id = await _add_report(
            session, run_id=run_abstain, org_id=org_id, text=report_text
        )
        await session.commit()

    judge = _TrackingJudge(
        {
            CLAIM_1: _reply("not_found", "abstain"),
            CLAIM_2: JudgeCallResult(
                output=None, prompt_binding=BINDING, error_code="provider_error"
            ),
        }
    )
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    outcome = await service.evaluate_run(run_abstain, organization_id=org_id)
    assert outcome.judged_count == 0
    assert outcome.recorded_count == 2
    assert len(outcome.abstentions) == 2

    async with run_db() as session:
        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_abstain, organization_id=org_id, latest_per_claim=True
        )
        art = await ArtifactRepository(session).get_artifact(
            art_id, organization_id=org_id
        )
        public_rows = public_claim_support_rows(rows, {art_id: art})
        bound = await bind_run_citations(
            session, run_id=run_abstain, organization_id=org_id, metadata_source=None
        )

    assert bound is not None
    claims_by_text = {c.text: c for c in bound.claims}
    assert claims_by_text[CLAIM_1].support_status == "abstained"
    assert claims_by_text[CLAIM_2].support_status is None
    public_by_text = {row.claim_text: row for _, row in public_rows}
    assert set(public_by_text) == {CLAIM_1, CLAIM_2}
    assert public_by_text[CLAIM_1].explanation == "judge_abstained"
    assert not public_by_text[CLAIM_2].explanation.startswith("judge_abstained")

    # 2. Pure provider-error pass (zero verdicts, zero explicit abstentions): persists nothing.
    run_err = "run-all-error"
    async with run_db() as session:
        await _add_run(session, run_err, org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_err,
            org_id=org_id,
            evidence_id="ev-e1",
            body=b"Evidence.",
        )
        await _add_report(
            session,
            run_id=run_err,
            org_id=org_id,
            text=_grounded_report([(CLAIM_1, ["ev-e1"])]),
            seed_fill_in=False,
        )
        await session.commit()

    err_service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(
            _TrackingJudge(
                {
                    CLAIM_1: JudgeCallResult(
                        output=None,
                        prompt_binding=BINDING,
                        error_code="provider_error",
                    )
                }
            )
        ),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    err_outcome = await err_service.evaluate_run(run_err, organization_id=org_id)
    assert err_outcome.judged_count == 0
    assert err_outcome.recorded_count == 0


@pytest.mark.asyncio
async def test_preserved_explicit_negative_survives_mixed_pass_and_renders_unsupported(
    run_db: Any, tmp_path: Path
) -> None:
    org_id, run_id = uuid4(), "run-preserved-neg"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    report_text = _grounded_report([(CLAIM_1, ["ev-1"]), (CLAIM_2, ["ev-2"])])
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        for eid, body in (
            ("ev-1", b"Slow-wave sleep stabilizes hippocampal memory traces."),
            ("ev-2", b"Caffeine reduces slow-wave sleep depth."),
        ):
            await _add_snapshot_evidence(
                session,
                store,
                run_id=run_id,
                org_id=org_id,
                evidence_id=eid,
                body=body,
            )
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-1",
            body=b'{"crossref_doi":"10.1000/sleep.1"}',
            source_type="api_response",
        )
        art_id = await _add_report(
            session,
            run_id=run_id,
            org_id=org_id,
            text=report_text,
            seed_fill_in=False,
        )
        inv = build_structured_finding_inventory(
            artifact_id=art_id, artifact_kind=REPORT_KIND, source=report_text
        )
        neg_claim = next(c for c in inv.claims if c.text == CLAIM_1)
        await ClaimSupportRepository(session).record_claim_support(
            ClaimSupport(
                claim_support_id="cs-manual-neg",
                run_id=run_id,
                artifact_id=art_id,
                claim_id=neg_claim.claim_id,
                claim_text=neg_claim.text,
                status=ClaimSupportStatus.UNSUPPORTED,
                evidence_ids=(),
                absent_evidence_reason=AbsentEvidenceReason.NO_SOURCE_FOUND,
                evaluator_id="manual-audit",
                evaluator_version="1.0",
                producer_kind=ProducerKind.SYSTEM,
                explanation="Prior audit refuted claim.",
                evaluated_at=NOW,
            ),
            organization_id=org_id,
        )
        await session.commit()

    judge = _TrackingJudge(
        {
            CLAIM_1: _reply("supported", "pass"),
            CLAIM_2: _reply("supported", "pass"),
        }
    )
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    outcome = await service.evaluate_run(run_id, organization_id=org_id)
    assert outcome.judged_count == 1
    assert outcome.recorded_count == 2

    async with run_db() as session:
        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_id, organization_id=org_id, latest_per_claim=True
        )
        art = await ArtifactRepository(session).get_artifact(
            art_id, organization_id=org_id
        )
        public_rows = public_claim_support_rows(rows, {art_id: art})
        bound = await bind_run_citations(
            session,
            run_id=run_id,
            organization_id=org_id,
            metadata_source=lambda _d: {
                **_metadata_for("ev-1"),
                **_metadata_for("ev-2"),
            },
        )

    assert bound is not None
    assert [m.evidence_id for m in bound.minted] == ["ev-2"]
    claims_by_text = {c.text: c for c in bound.claims}
    assert claims_by_text[CLAIM_1].support_status == "unsupported"
    assert claims_by_text[CLAIM_1].explanation == "Prior audit refuted claim."
    assert claims_by_text[CLAIM_2].support_status == "supported"
    public_by_text = {row.claim_text: row for _, row in public_rows}
    assert set(public_by_text) == {CLAIM_1, CLAIM_2}
    assert public_by_text[CLAIM_1].evaluator_id == "manual-audit"
    assert public_by_text[CLAIM_1].status == ClaimSupportStatus.UNSUPPORTED.value
    assert public_by_text[CLAIM_2].status == ClaimSupportStatus.SUPPORTED.value


@pytest.mark.asyncio
async def test_full_text_evidence_is_judged_minted_and_counted_once_as_retrieved(
    run_db: Any, tmp_path: Path
) -> None:
    org_id, run_id = uuid4(), "run-fulltext"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    payload = {
        "worker-1": {
            "analysis_status": "grounded",
            "evidence_status": "recorded",
            "key_findings": [CLAIM_1],
            "finding_sources": [
                {
                    "finding": CLAIM_1,
                    "refs": ["ev-ft-1"],
                    "evidence_ids": ["ev-ft-1"],
                }
            ],
            "source_evidence": {"recorded": ["ev-1"]},
            "full_text": [
                {
                    "ref": "ev-1",
                    "search_evidence_id": "ev-1",
                    "status": "acquired",
                    "evidence_id": "ev-ft-1",
                }
            ],
        }
    }
    report_text = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-1",
            body=b"Abstract summary of slow-wave sleep.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-ft-1",
            body=b"Full text: slow-wave sleep stabilizes hippocampal memory traces.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-1",
            body=b'{"crossref_doi":"10.1000/sleep.1"}',
            source_type="api_response",
        )
        await _add_report(session, run_id=run_id, org_id=org_id, text=report_text)
        await session.commit()

    judge = _TrackingJudge({CLAIM_1: _reply("supported", "pass")})
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    outcome = await service.evaluate_run(run_id, organization_id=org_id)
    assert outcome.judged_count == 1
    assert judge.calls[0].labeled_excerpts["E1"].evidence_id == "ev-ft-1"

    async with run_db() as session:
        bound = await bind_run_citations(
            session,
            run_id=run_id,
            organization_id=org_id,
            metadata_source=lambda _d: _metadata_for("ev-ft-1"),
        )
    assert bound is not None
    assert [m.evidence_id for m in bound.minted] == ["ev-ft-1"]
    projected = run_citation_input(run_id, bound)
    assert projected["retrieved_evidence_count"] == 1


@pytest.mark.asyncio
async def test_empty_retrieved_evidence_does_not_fallback_to_unrelated_run_evidence(
    run_db: Any, tmp_path: Path
) -> None:
    org_id, run_id = uuid4(), "run-empty-retrieved"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    report_text = _grounded_report([(CLAIM_1, ["ev-1"])])
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-unrelated",
            body=b"Unrelated run evidence.",
        )
        await _add_report(session, run_id=run_id, org_id=org_id, text=report_text)
        await session.commit()
        bound = await bind_run_citations(
            session, run_id=run_id, organization_id=org_id, metadata_source=None
        )

    assert bound is not None
    assert bound.claims
    assert bound.retrieved_evidence_ids == ()
    projected = run_citation_input(run_id, bound)
    assert projected["retrieved_evidence_count"] == 0


@pytest.mark.asyncio
async def test_negative_precedence_preserved_across_verification_stripped_public_spans(
    run_db: Any, tmp_path: Path
) -> None:
    org_id, run_id = uuid4(), "run-shifted-neg"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    report_text = _grounded_report(
        [(CLAIM_1, ["ev-1"]), (CLAIM_2, ["ev-2"])],
        include_verification=True,
    )
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        for eid, body in (
            ("ev-1", b"Slow-wave sleep stabilizes hippocampal memory traces."),
            ("ev-2", b"Caffeine reduces slow-wave sleep depth."),
        ):
            await _add_snapshot_evidence(
                session,
                store,
                run_id=run_id,
                org_id=org_id,
                evidence_id=eid,
                body=body,
            )
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-1",
            body=b'{"crossref_doi":"10.1000/sleep.1"}',
            source_type="api_response",
        )
        art_id = await _add_report(
            session,
            run_id=run_id,
            org_id=org_id,
            text=report_text,
            seed_fill_in=False,
        )
        # Seed explicit negative against the ORIGINAL (unstripped) report span.
        orig_inv = build_structured_finding_inventory(
            artifact_id=art_id, artifact_kind=REPORT_KIND, source=report_text
        )
        orig_c1 = next(c for c in orig_inv.claims if c.text == CLAIM_1)
        await ClaimSupportRepository(session).record_claim_support(
            ClaimSupport(
                claim_support_id="cs-orig-span-neg",
                run_id=run_id,
                artifact_id=art_id,
                claim_id=orig_c1.claim_id,
                claim_text=orig_c1.text,
                status=ClaimSupportStatus.UNSUPPORTED,
                evidence_ids=(),
                absent_evidence_reason=AbsentEvidenceReason.NO_SOURCE_FOUND,
                evaluator_id="manual-audit",
                evaluator_version="1.0",
                producer_kind=ProducerKind.SYSTEM,
                explanation="Original-span audit refuted claim.",
                evaluated_at=NOW,
            ),
            organization_id=org_id,
        )
        await session.commit()

    judge = _TrackingJudge(
        {
            CLAIM_1: _reply("supported", "pass"),
            CLAIM_2: _reply("supported", "pass"),
        }
    )
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    outcome = await service.evaluate_run(run_id, organization_id=org_id)
    assert outcome.judged_count == 1
    assert outcome.recorded_count == 2

    async with run_db() as session:
        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_id, organization_id=org_id, latest_per_claim=True
        )
        art = await ArtifactRepository(session).get_artifact(
            art_id, organization_id=org_id
        )
        public_rows = public_claim_support_rows(rows, {art_id: art})
        bound = await bind_run_citations(
            session,
            run_id=run_id,
            organization_id=org_id,
            metadata_source=lambda _d: {
                **_metadata_for("ev-1"),
                **_metadata_for("ev-2"),
            },
        )

    assert bound is not None
    assert [m.evidence_id for m in bound.minted] == ["ev-2"]
    claims_by_text = {c.text: c for c in bound.claims}
    assert claims_by_text[CLAIM_1].support_status == "unsupported"
    assert claims_by_text[CLAIM_1].explanation == "Original-span audit refuted claim."
    assert claims_by_text[CLAIM_2].support_status == "supported"
    public_by_text = {row.claim_text: row for _, row in public_rows}
    assert public_by_text[CLAIM_1].status == ClaimSupportStatus.UNSUPPORTED.value
    assert public_by_text[CLAIM_2].status == ClaimSupportStatus.SUPPORTED.value


@pytest.mark.asyncio
async def test_evidence_revalidation_rejects_negative_verdict_when_evaluated_excerpt_tampered(
    run_db: Any, tmp_path: Path
) -> None:
    org_id, run_id = uuid4(), "run-tampered-neg"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    report_text = _grounded_report([(CLAIM_1, ["ev-1"])])
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-1",
            body=b"Slow-wave sleep stabilizes hippocampal memory traces.",
        )
        await _add_report(
            session,
            run_id=run_id,
            org_id=org_id,
            text=report_text,
            seed_fill_in=False,
        )
        await session.commit()

    async def tamper_snapshot(_req: ClaimJudgeRequest) -> None:
        async with run_db() as sess:
            await sess.execute(
                update(AgentArtifact)
                .where(AgentArtifact.artifact_id == "snap-ev-1")
                .values(status=ArtifactStatus.INVALIDATED.value)
            )
            await sess.commit()

    judge = _TrackingJudge(
        {CLAIM_1: _reply("not_found", "fail", labels=())},
        on_call=tamper_snapshot,
    )
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    outcome = await service.evaluate_run(run_id, organization_id=org_id)
    assert outcome.skipped_reason == "evidence_revalidation_failed"
    assert outcome.recorded_count == 0

    async with run_db() as session:
        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_id, organization_id=org_id, latest_per_claim=True
        )
    assert rows == []


@pytest.mark.asyncio
async def test_full_text_and_abstract_both_cited_counts_paper_once_and_keeps_both_citations(
    run_db: Any, tmp_path: Path
) -> None:
    from src.services.report_structure_builder import _run_only_stats

    org_id, run_id = uuid4(), "run-fulltext-paired"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    payload = {
        "worker-1": {
            "analysis_status": "grounded",
            "evidence_status": "recorded",
            "key_findings": [CLAIM_1],
            "finding_sources": [
                {
                    "finding": CLAIM_1,
                    "refs": ["ev-1"],
                    "evidence_ids": ["ev-1", "ev-ft-1"],
                }
            ],
            "source_evidence": {"recorded": ["ev-1"]},
            "full_text": [
                {
                    "ref": "ev-1",
                    "search_evidence_id": "ev-1",
                    "status": "acquired",
                    "evidence_id": "ev-ft-1",
                }
            ],
        }
    }
    report_text = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-1",
            body=b"Abstract: slow-wave sleep stabilizes hippocampal memory traces.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-ft-1",
            body=b"Full text: slow-wave sleep stabilizes hippocampal memory traces.",
        )
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-1",
            body=b'{"crossref_doi":"10.1000/sleep.1"}',
            source_type="api_response",
        )
        await _add_report(session, run_id=run_id, org_id=org_id, text=report_text)
        await session.commit()

    judge = _TrackingJudge({CLAIM_1: _reply("supported", "pass", labels=("E1", "E2"))})
    service = StructuredClaimSupportService(
        session_factory=run_db,
        evaluator=ClaimSupportEvaluator(judge),
        snapshot_root=tmp_path / "snaps",
        clock=lambda: NOW,
    )
    outcome = await service.evaluate_run(run_id, organization_id=org_id)
    assert outcome.judged_count == 1

    async with run_db() as session:
        bound = await bind_run_citations(
            session,
            run_id=run_id,
            organization_id=org_id,
            metadata_source=lambda _d: {
                **_metadata_for("ev-1"),
                **_metadata_for("ev-ft-1"),
            },
        )
    assert bound is not None
    assert sorted(m.evidence_id for m in bound.minted) == ["ev-1", "ev-ft-1"]
    projected = run_citation_input(run_id, bound)
    assert len(projected["bound_citations"]) == 2
    assert projected["retrieved_evidence_count"] == 1
    stats = _run_only_stats(projected)
    assert stats["minted_citations_count"] == 2
    assert stats["cited_evidence_count"] == 1
    assert stats["retrieved_evidence_count"] == 1


@pytest.mark.asyncio
async def test_standalone_explicit_negative_appears_in_bound_report_and_public_listing(
    run_db: Any, tmp_path: Path
) -> None:
    org_id, run_id = uuid4(), "run-standalone-neg"
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    report_text = _grounded_report([(CLAIM_1, ["ev-1"])])
    async with run_db() as session:
        await _add_run(session, run_id, org_id)
        await _add_snapshot_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-1",
            body=b"Evidence text.",
        )
        art_id = await _add_report(
            session,
            run_id=run_id,
            org_id=org_id,
            text=report_text,
            seed_fill_in=False,
        )
        inv = build_structured_finding_inventory(
            artifact_id=art_id, artifact_kind=REPORT_KIND, source=report_text
        )
        (c1,) = inv.claims
        await ClaimSupportRepository(session).record_claim_support(
            ClaimSupport(
                claim_support_id="cs-standalone-neg",
                run_id=run_id,
                artifact_id=art_id,
                claim_id=c1.claim_id,
                claim_text=c1.text,
                status=ClaimSupportStatus.UNSUPPORTED,
                evidence_ids=(),
                absent_evidence_reason=AbsentEvidenceReason.NO_SOURCE_FOUND,
                evaluator_id="manual-audit",
                evaluator_version="1.0",
                producer_kind=ProducerKind.SYSTEM,
                explanation="Audited unsupported.",
                evaluated_at=NOW,
            ),
            organization_id=org_id,
        )
        await session.commit()

        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_id, organization_id=org_id, latest_per_claim=True
        )
        art = await ArtifactRepository(session).get_artifact(
            art_id, organization_id=org_id
        )
        public_rows = public_claim_support_rows(rows, {art_id: art})
        bound = await bind_run_citations(
            session, run_id=run_id, organization_id=org_id, metadata_source=None
        )

    assert bound is not None
    assert bound.minted == ()
    assert len(bound.claims) == 1
    assert bound.claims[0].support_status == "unsupported"
    assert bound.claims[0].explanation == "Audited unsupported."
    assert len(public_rows) == 1
    assert public_rows[0][1].status == ClaimSupportStatus.UNSUPPORTED.value
