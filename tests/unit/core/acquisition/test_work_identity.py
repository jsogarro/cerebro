"""Cross-run paper identity resolution, recorder isolation, backfill, and undo."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from click.testing import CliRunner
from sqlalchemy import delete, event, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.cli.main import cli
from src.core.acquisition.search_evidence import SearchEvidenceRecorder
from src.core.acquisition.search_result import RetrievedSource, source_ref
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.acquisition.work_identity import (
    WorkIdentifierKey,
    WorkIdentifierScheme,
    WorkResolutionStatus,
    extract_work_identifiers,
    normalize_source_record,
)
from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
from src.core.contracts.trust import TrustClassification
from src.core.observability import (
    work_identity_conflicts_total,
    work_identity_resolution_failures_total,
)
from src.core.tools.secrets import MappingSecretProvider
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.capability import AgentCapabilityGrant
from src.models.db.evidence import AgentEvidence
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.tool_invocation import AgentToolInvocation
from src.models.db.work import Work, WorkIdentifier, WorkSnapshot
from src.repositories.work_repository import WorkRepository, backfill_works

NOW = datetime(2026, 12, 24, tzinfo=UTC)
ORG_ID = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
ORG_STR = str(ORG_ID)
FIXTURE_PATH = (
    Path(__file__).resolve().parents[3] / "fixtures" / "work_identity_pairs.json"
)

TABLES = [
    Base.metadata.tables[name]
    for name in (
        "agent_runs",
        "agent_run_tasks",
        "agent_task_attempts",
        "agent_capability_grants",
        "agent_capability_approvals",
        "agent_tool_invocations",
        "agent_artifacts",
        "agent_evidence",
        "works",
        "work_identifiers",
        "work_snapshots",
        "work_snapshot_unlinks",
    )
]


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _wilson_upper_95(successes: int, trials: int) -> float:
    """95% Wilson score upper bound for ``successes / trials``."""
    z = 1.959963984540054
    p = successes / trials
    denom = 1.0 + (z * z) / trials
    center = p + (z * z) / (2.0 * trials)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * trials)) / trials)
    return (center + margin) / denom


@pytest_asyncio.fixture(name="engine")
async def engine_fixture(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    db_file = tmp_path / "work_identity.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(dbapi_conn: Any, _record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=TABLES)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture(name="session_factory")
def session_factory_fixture(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def _seed_run_chain(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    run_id: str,
    task_id: str,
    attempt_id: str,
    invocation_id: str,
    org_id: uuid.UUID = ORG_ID,
) -> None:
    async with session_factory() as session:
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
                requested_by="user-1",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await session.flush()
        session.add(
            AgentRunTask(
                task_id=task_id,
                run_id=run_id,
                organization_id=org_id,
                task_key="root",
                task_type="research",
                objective="test objective",
                idempotency_key=f"task-idem-{task_id}",
                assigned_worker_type="literature_review",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await session.flush()
        session.add(
            AgentTaskAttempt(
                attempt_id=attempt_id,
                run_id=run_id,
                task_id=task_id,
                organization_id=org_id,
                ordinal=1,
                idempotency_key=f"att-idem-{attempt_id}",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await session.flush()
        grant_id = f"grant-{invocation_id}"
        session.add(
            AgentCapabilityGrant(
                grant_id=grant_id,
                run_id=run_id,
                task_id=task_id,
                organization_id=org_id,
                capability_scope="plan-issued:mcp.academic_search",
                tool_name="mcp.academic_search",
                tool_versions=["1.0.0"],
                sensitivity="external_read",
                max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED.value,
                requires_approval=False,
                allowed_hosts=[],
                issued_at=NOW,
                expires_at=datetime(2026, 12, 25, tzinfo=UTC),
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await session.flush()
        session.add(
            AgentToolInvocation(
                tool_invocation_id=invocation_id,
                run_id=run_id,
                task_id=task_id,
                attempt_id=attempt_id,
                organization_id=org_id,
                tool_name="mcp.academic_search",
                tool_version="1.0.0",
                capability_scope="plan-issued:mcp.academic_search",
                idempotency_key=f"inv-key-{invocation_id}",
                input={"query": "test"},
                input_sha256=_sha(f"in-{invocation_id}"),
                input_trust=TrustClassification.USER_SUPPLIED.value,
                status=ToolInvocationStatus.SUCCEEDED.value,
                output={"sources": []},
                output_sha256=_sha(f"out-{invocation_id}"),
                output_trust=TrustClassification.EXTERNAL_UNTRUSTED.value,
                capability_decision_effect="allow",
                capability_grant_id=grant_id,
                request_fingerprint=_sha(f"fp-{invocation_id}"),
                producer_kind="system",
                requested_at=NOW,
                completed_at=NOW,
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await session.commit()


def _search_invocation(
    *,
    run_id: str,
    task_id: str,
    attempt_id: str,
    invocation_id: str,
    sources: list[dict[str, Any]],
) -> ToolInvocation:
    return ToolInvocation(
        tool_invocation_id=invocation_id,
        run_id=run_id,
        task_id=task_id,
        attempt_id=attempt_id,
        tool_name="mcp.academic_search",
        tool_version="1.0.0",
        status=ToolInvocationStatus.SUCCEEDED,
        capability_scope="plan-issued:mcp.academic_search",
        idempotency_key=f"inv-key-{invocation_id}",
        input={"query": "test"},
        input_trust=TrustClassification.USER_SUPPLIED,
        output={"sources": sources},
        output_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        requested_at=NOW,
        completed_at=NOW,
    )


async def test_step0_same_doi_two_providers_resolves_to_one_work(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    """Step 0: Two runs record the same paper from arXiv and PubMed with one DOI
    in different casing and URL form -> 1 work, >=2 identifiers, 2 snapshots."""
    await _seed_run_chain(
        session_factory,
        run_id="run-a",
        task_id="task-a",
        attempt_id="att-a",
        invocation_id="inv-a",
    )
    await _seed_run_chain(
        session_factory,
        run_id="run-b",
        task_id="task-b",
        attempt_id="att-b",
        invocation_id="inv-b",
    )
    recorder = SearchEvidenceRecorder(
        session_factory=session_factory,
        store=FilesystemSnapshotStore(root=tmp_path / "snap"),
        clock=lambda: NOW,
    )

    arxiv_source = {
        "source": "arxiv",
        "id": "2401.00001v1",
        "title": "Cross-Run Identity",
        "abstract": "arXiv abstract version.",
        "url": "https://arxiv.org/abs/2401.00001v1",
        "doi": "10.1038/S41586-024-00001-X",
    }
    pubmed_source = {
        "source": "pubmed",
        "id": "38123456",
        "title": "Cross-Run Identity",
        "abstract": "PubMed abstract version with extra details.",
        "url": "https://pubmed.ncbi.nlm.nih.gov/38123456/",
        "doi": "https://doi.org/10.1038/s41586-024-00001-x/",
    }

    res_a = await recorder(
        _search_invocation(
            run_id="run-a",
            task_id="task-a",
            attempt_id="att-a",
            invocation_id="inv-a",
            sources=[arxiv_source],
        ),
        ORG_STR,
    )
    res_b = await recorder(
        _search_invocation(
            run_id="run-b",
            task_id="task-b",
            attempt_id="att-b",
            invocation_id="inv-b",
            sources=[pubmed_source],
        ),
        ORG_STR,
    )
    assert len(res_a["recorded"]) == 1
    assert len(res_b["recorded"]) == 1

    async with session_factory() as session:
        works = list((await session.execute(select(Work))).scalars().all())
        idents = list((await session.execute(select(WorkIdentifier))).scalars().all())
        snaps = list((await session.execute(select(WorkSnapshot))).scalars().all())

    assert len(works) == 1
    assert len(idents) == 3
    assert {(i.scheme, i.value) for i in idents} == {
        ("doi", "10.1038/s41586-024-00001-x"),
        ("arxiv", "2401.00001"),
        ("pmid", "38123456"),
    }
    assert all(i.work_id == works[0].id for i in idents)
    assert len(snaps) == 2
    assert {s.first_seen_run_id for s in snaps} == {"run-a", "run-b"}
    assert all(s.work_id == works[0].id for s in snaps)


async def test_step1_arxiv_versions_resolve_to_one_work(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Step 1: 2401.00001v1 and 2401.00001v3 resolve to one work."""
    async with session_factory() as session:
        repo = WorkRepository(session, clock=lambda: NOW)
        r1 = await repo.resolve_work(
            record={"source": "arxiv", "id": "2401.00001v1", "title": "Paper V1"},
            organization_id=ORG_ID,
            content_sha256=_sha("v1"),
            source_uri="https://arxiv.org/abs/2401.00001v1",
            run_id="run-1",
        )
        r2 = await repo.resolve_work(
            record={"source": "arxiv", "id": "2401.00001v3", "title": "Paper V3"},
            organization_id=ORG_ID,
            content_sha256=_sha("v3"),
            source_uri="https://arxiv.org/abs/2401.00001v3",
            run_id="run-2",
        )
        await session.commit()

    assert r1.status == WorkResolutionStatus.CREATED
    assert r2.status == WorkResolutionStatus.MATCHED
    assert r1.work_id == r2.work_id

    async with session_factory() as session:
        works = list((await session.execute(select(Work))).scalars().all())
        idents = list((await session.execute(select(WorkIdentifier))).scalars().all())
    assert len(works) == 1
    assert [(i.scheme, i.value) for i in idents] == [("arxiv", "2401.00001")]


async def test_step1_arxiv_doi_yields_arxiv_id_too(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """An arXiv DOI (10.48550/arxiv.<id>) also yields the arXiv ID."""
    async with session_factory() as session:
        repo = WorkRepository(session, clock=lambda: NOW)
        r1 = await repo.resolve_work(
            record={"source": "arxiv", "id": "2401.00009v2", "title": "ArXiv Paper"},
            organization_id=ORG_ID,
            content_sha256=_sha("ax-1"),
            run_id="run-1",
        )
        r2 = await repo.resolve_work(
            record={
                "source": "semantic_scholar",
                "id": "s2-1",
                "doi": "10.48550/arXiv.2401.00009",
                "title": "ArXiv Paper",
            },
            organization_id=ORG_ID,
            content_sha256=_sha("ax-2"),
            run_id="run-2",
        )
        await session.commit()

    assert r1.work_id == r2.work_id
    async with session_factory() as session:
        idents = list((await session.execute(select(WorkIdentifier))).scalars().all())
    assert {(i.scheme, i.value) for i in idents} == {
        ("arxiv", "2401.00009"),
        ("doi", "10.48550/arxiv.2401.00009"),
    }


async def test_step2_hard_negatives_stay_separate_works(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Step 2: Same title with different DOIs -> 2 works; same author/year with
    different PMIDs -> 2 works. Titles are never used to match."""
    async with session_factory() as session:
        repo = WorkRepository(session, clock=lambda: NOW)
        d1 = await repo.resolve_work(
            record={
                "source": "semantic_scholar",
                "id": "s2-a",
                "title": "Identical Title",
                "authors": ["A. Smith"],
                "year": 2024,
                "doi": "10.1000/first",
            },
            organization_id=ORG_ID,
            content_sha256=_sha("d1"),
        )
        d2 = await repo.resolve_work(
            record={
                "source": "semantic_scholar",
                "id": "s2-b",
                "title": "Identical Title",
                "authors": ["A. Smith"],
                "year": 2024,
                "doi": "10.1000/second",
            },
            organization_id=ORG_ID,
            content_sha256=_sha("d2"),
        )
        p1 = await repo.resolve_work(
            record={
                "source": "pubmed",
                "id": "38000001",
                "title": "Cohort Outcomes",
                "authors": ["B. Jones"],
                "year": 2023,
            },
            organization_id=ORG_ID,
            content_sha256=_sha("p1"),
        )
        p2 = await repo.resolve_work(
            record={
                "source": "pubmed",
                "id": "38000002",
                "title": "Cohort Outcomes",
                "authors": ["B. Jones"],
                "year": 2023,
            },
            organization_id=ORG_ID,
            content_sha256=_sha("p2"),
        )
        await session.commit()

    assert d1.work_id is not None and d2.work_id is not None
    assert d1.work_id != d2.work_id
    assert p1.work_id is not None and p2.work_id is not None
    assert p1.work_id != p2.work_id


async def test_step3_preprint_and_published_and_no_merge_on_conflict(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Step 3: arXiv record then journal record carrying both journal DOI and arXiv ID
    -> attached to arXiv work. A later record spanning two existing works -> no merge,
    nothing attached, identity_conflict counted."""
    async with session_factory() as session:
        repo = WorkRepository(session, clock=lambda: NOW)
        preprint = await repo.resolve_work(
            record={"source": "arxiv", "id": "2401.11111v1", "title": "Preprint"},
            organization_id=ORG_ID,
            content_sha256=_sha("preprint"),
        )
        published = await repo.resolve_work(
            record={
                "source": "semantic_scholar",
                "id": "s2-pub",
                "doi": "10.1000/journal.11111",
                "arxiv_id": "2401.11111v2",
                "title": "Published Version",
            },
            organization_id=ORG_ID,
            content_sha256=_sha("published"),
        )
        other_work = await repo.resolve_work(
            record={
                "source": "pubmed",
                "id": "38999999",
                "doi": "10.1000/other.99999",
                "title": "Separate Work",
            },
            organization_id=ORG_ID,
            content_sha256=_sha("other"),
        )

        before_conflicts = work_identity_conflicts_total._value.get()
        conflict = await repo.resolve_work(
            record={
                "source": "semantic_scholar",
                "id": "s2-bad",
                "doi": "10.1000/other.99999",
                "arxiv_id": "2401.11111",
                "pmid": "38777777",
                "title": "Conflicting Bridge Record",
            },
            organization_id=ORG_ID,
            content_sha256=_sha("conflict"),
        )
        after_conflicts = work_identity_conflicts_total._value.get()
        await session.commit()

    assert published.status == WorkResolutionStatus.MATCHED
    assert published.work_id == preprint.work_id
    assert other_work.work_id != preprint.work_id
    assert conflict.status == WorkResolutionStatus.CONFLICT
    assert conflict.work_id is None
    assert conflict.attached_identifiers == ()
    assert conflict.snapshot_linked is False
    assert set(conflict.matched_work_ids) == {preprint.work_id, other_work.work_id}
    assert after_conflicts == before_conflicts + 1

    async with session_factory() as session:
        works = list((await session.execute(select(Work))).scalars().all())
        idents = list((await session.execute(select(WorkIdentifier))).scalars().all())
        snaps = list((await session.execute(select(WorkSnapshot))).scalars().all())
    assert len(works) == 2
    assert ("pmid", "38777777") not in {(i.scheme, i.value) for i in idents}
    assert _sha("conflict") not in {s.content_sha256 for s in snaps}


async def test_step4_no_identifier_creates_no_work_but_records_evidence(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    """Step 4: A source with only a non-identifier URL gets no work row,
    while evidence is still recorded."""
    await _seed_run_chain(
        session_factory,
        run_id="run-url",
        task_id="task-url",
        attempt_id="att-url",
        invocation_id="inv-url",
    )
    recorder = SearchEvidenceRecorder(
        session_factory=session_factory,
        store=FilesystemSnapshotStore(root=tmp_path / "snap"),
        clock=lambda: NOW,
    )
    summary = await recorder(
        _search_invocation(
            run_id="run-url",
            task_id="task-url",
            attempt_id="att-url",
            invocation_id="inv-url",
            sources=[
                {
                    "source": "web",
                    "title": "Blog Post Only",
                    "abstract": "Some text with no DOI, arXiv ID, or PMID.",
                    "url": "https://example.org/posts/no-id",
                }
            ],
        ),
        ORG_STR,
    )
    assert len(summary["recorded"]) == 1

    async with session_factory() as session:
        evidence_rows = list(
            (await session.execute(select(AgentEvidence))).scalars().all()
        )
        works = list((await session.execute(select(Work))).scalars().all())
        snaps = list((await session.execute(select(WorkSnapshot))).scalars().all())
    assert len(evidence_rows) == 1
    assert works == []
    assert snaps == []


async def test_step5_recorder_isolation_on_exception_and_real_constraint_error(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step 5: resolve_work raising, and separately a real unique-constraint error
    inside it -> savepoint rolls back, failure logged & counted, evidence commits,
    and session remains usable."""
    await _seed_run_chain(
        session_factory,
        run_id="run-iso-1",
        task_id="task-iso-1",
        attempt_id="att-iso-1",
        invocation_id="inv-iso-1",
    )
    await _seed_run_chain(
        session_factory,
        run_id="run-iso-2",
        task_id="task-iso-2",
        attempt_id="att-iso-2",
        invocation_id="inv-iso-2",
    )
    recorder = SearchEvidenceRecorder(
        session_factory=session_factory,
        store=FilesystemSnapshotStore(root=tmp_path / "snap"),
        clock=lambda: NOW,
    )

    # Part A: resolve_work raises RuntimeError after writing a pending Work row.
    # Savepoint must roll back that Work row, and must run inside the same outer
    # transaction as evidence recording before commit.
    from src.repositories.evidence_repository import EvidenceRepository

    observed_nested: list[bool] = []
    evidence_txs: list[Any] = []
    resolve_txs: list[Any] = []
    events: list[str] = []
    committed_counts_during_resolve: list[int] = []

    orig_record_evidence = EvidenceRepository.record_evidence
    orig_commit = AsyncSession.commit

    async def _track_record_evidence(
        self: EvidenceRepository, *args: Any, **kwargs: Any
    ) -> Any:
        result = await orig_record_evidence(self, *args, **kwargs)
        evidence_txs.append(self.session.get_transaction())
        events.append("evidence")
        return result

    async def _track_commit(self: AsyncSession) -> None:
        events.append("commit")
        await orig_commit(self)

    monkeypatch.setattr(EvidenceRepository, "record_evidence", _track_record_evidence)
    monkeypatch.setattr(AsyncSession, "commit", _track_commit)

    async def _count_committed_evidence() -> int:
        async with session_factory() as reader:
            rows = (await reader.execute(select(AgentEvidence))).scalars().all()
            return len(rows)

    async def _raise_runtime(self: WorkRepository, **kwargs: Any) -> Any:
        observed_nested.append(self.session.in_nested_transaction())
        resolve_txs.append(self.session.get_transaction())
        events.append("resolve")
        committed_counts_during_resolve.append(await _count_committed_evidence())
        self.session.add(Work(id=uuid.uuid4(), organization_id=ORG_ID, created_at=NOW))
        await self.session.flush()
        raise RuntimeError("boom during work resolution")

    monkeypatch.setattr(WorkRepository, "resolve_work", _raise_runtime)
    before_failures = work_identity_resolution_failures_total._value.get()
    res1 = await recorder(
        _search_invocation(
            run_id="run-iso-1",
            task_id="task-iso-1",
            attempt_id="att-iso-1",
            invocation_id="inv-iso-1",
            sources=[
                {
                    "source": "arxiv",
                    "id": "2401.55551v1",
                    "title": "Isolation A",
                    "abstract": "Abstract A.",
                    "url": "https://arxiv.org/abs/2401.55551v1",
                }
            ],
        ),
        ORG_STR,
    )
    after_failures_1 = work_identity_resolution_failures_total._value.get()
    assert len(res1["recorded"]) == 1
    assert observed_nested == [True]
    assert after_failures_1 == before_failures + 1
    assert evidence_txs[0] is not None and evidence_txs[0] is resolve_txs[0]
    assert committed_counts_during_resolve == [0]
    assert events == ["evidence", "resolve", "commit"]

    # Part B: a real unique-constraint IntegrityError inside resolve_work.
    async def _real_unique_error(self: WorkRepository, **kwargs: Any) -> Any:
        observed_nested.append(self.session.in_nested_transaction())
        resolve_txs.append(self.session.get_transaction())
        events.append("resolve")
        committed_counts_during_resolve.append(await _count_committed_evidence())
        work = Work(id=uuid.uuid4(), organization_id=ORG_ID, created_at=NOW)
        self.session.add(work)
        await self.session.flush()
        self.session.add(
            WorkIdentifier(
                organization_id=ORG_ID,
                work_id=work.id,
                scheme="doi",
                value="10.1000/dup",
                asserted_by_content_sha256=_sha("dup-a"),
                first_seen_at=NOW,
            )
        )
        await self.session.flush()
        self.session.add(
            WorkIdentifier(
                organization_id=ORG_ID,
                work_id=work.id,
                scheme="doi",
                value="10.1000/dup",
                asserted_by_content_sha256=_sha("dup-b"),
                first_seen_at=NOW,
            )
        )
        await self.session.flush()

    monkeypatch.setattr(WorkRepository, "resolve_work", _real_unique_error)
    res2 = await recorder(
        _search_invocation(
            run_id="run-iso-2",
            task_id="task-iso-2",
            attempt_id="att-iso-2",
            invocation_id="inv-iso-2",
            sources=[
                {
                    "source": "arxiv",
                    "id": "2401.55552v1",
                    "title": "Isolation B",
                    "abstract": "Abstract B.",
                    "url": "https://arxiv.org/abs/2401.55552v1",
                }
            ],
        ),
        ORG_STR,
    )
    after_failures_2 = work_identity_resolution_failures_total._value.get()
    assert len(res2["recorded"]) == 1
    assert observed_nested == [True, True]
    assert after_failures_2 == after_failures_1 + 1
    assert evidence_txs[1] is not None and evidence_txs[1] is resolve_txs[1]
    assert committed_counts_during_resolve == [0, 1]
    assert events == [
        "evidence",
        "resolve",
        "commit",
        "evidence",
        "resolve",
        "commit",
    ]

    # Both evidence rows committed; neither rolled-back Work row persisted; session usable.
    async with session_factory() as session:
        evidence_rows = list(
            (await session.execute(select(AgentEvidence))).scalars().all()
        )
        works = list((await session.execute(select(Work))).scalars().all())
    assert len(evidence_rows) == 2
    assert works == []


async def test_step6_concurrent_resolution_of_same_new_doi_yields_one_work(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Step 6: Two sessions resolving the same new DOI at once -> one work
    (the unique constraint decides; the loser retries the lookup)."""
    barrier = asyncio.Event()
    entered = 0
    original_lookup = WorkRepository._lookup_identifiers

    async def _synchronized_lookup(
        self: WorkRepository,
        org_id: uuid.UUID,
        identifiers: tuple[WorkIdentifierKey, ...],
    ) -> dict[WorkIdentifierKey, uuid.UUID]:
        nonlocal entered
        result = await original_lookup(self, org_id, identifiers)
        if not result:
            entered += 1
            if entered >= 2:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=5.0)
        return result

    async def _worker(label: str) -> uuid.UUID | None:
        async with session_factory() as session:
            repo = WorkRepository(session, clock=lambda: NOW)
            res = await repo.resolve_work(
                record={
                    "source": "semantic_scholar",
                    "id": f"s2-{label}",
                    "doi": "10.1038/s41586-024-99999-0",
                    "title": "Concurrent Paper",
                },
                organization_id=ORG_ID,
                content_sha256=_sha(f"conc-{label}"),
                run_id=f"run-{label}",
            )
            await session.commit()
            return res.work_id

    # Patch only the first lookup so both sessions miss and race into INSERT.
    orig = WorkRepository._lookup_identifiers
    WorkRepository._lookup_identifiers = _synchronized_lookup  # type: ignore[method-assign]
    try:
        w1, w2 = await asyncio.gather(_worker("a"), _worker("b"))
    finally:
        WorkRepository._lookup_identifiers = orig  # type: ignore[method-assign]

    assert w1 is not None and w1 == w2
    async with session_factory() as session:
        works = list((await session.execute(select(Work))).scalars().all())
        snaps = list((await session.execute(select(WorkSnapshot))).scalars().all())
    assert len(works) == 1
    assert len(snaps) == 2


async def test_step7_backfill_idempotent_identical_bytes_and_unlink_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Step 7:
    - Backfill recovers works for arXiv-only and PMID-only stored bibliographies;
      second run changes nothing.
    - Two papers with different DOIs and identical title+abstract bytes -> 2 works,
      each with its own work_snapshots row for the same digest.
    - Wrong alias corrected via unlink-snapshot.
    """
    await _seed_run_chain(
        session_factory,
        run_id="run-bf",
        task_id="task-bf",
        attempt_id="att-bf",
        invocation_id="inv-bf",
    )

    same_bytes_sha = _sha("Erratum\n\nThe authors regret an error.")
    arxiv_only_sha = _sha("arxiv-only-abstract")
    pmid_only_sha = _sha("pmid-only-abstract")

    async with session_factory() as session:
        artifacts = [
            AgentArtifact(
                artifact_id="snap-arxiv-only",
                run_id="run-bf",
                task_id="task-bf",
                attempt_id="att-bf",
                organization_id=ORG_ID,
                kind="source_snapshot",
                media_type="text/plain; charset=utf-8",
                storage_uri=f"file:///tmp/{arxiv_only_sha}",
                content_sha256=arxiv_only_sha,
                status="final",
                trust="external_untrusted",
                producer="mcp.academic_search",
                producer_kind="system",
                metadata_={
                    "source_uri": "https://mirror.example.org/preprints/1",
                    "bibliography": {
                        "provider": "arxiv",
                        "provider_id": "2401.77771v2",
                        "title": "ArXiv Only Paper",
                    },
                },
                created_at=NOW,
                updated_at=NOW,
            ),
            AgentArtifact(
                artifact_id="snap-pmid-only",
                run_id="run-bf",
                task_id="task-bf",
                attempt_id="att-bf",
                organization_id=ORG_ID,
                kind="source_snapshot",
                media_type="text/plain; charset=utf-8",
                storage_uri=f"file:///tmp/{pmid_only_sha}",
                content_sha256=pmid_only_sha,
                status="final",
                trust="external_untrusted",
                producer="mcp.academic_search",
                producer_kind="system",
                metadata_={
                    "source_uri": "https://mirror.example.org/records/2",
                    "bibliography": {
                        "provider": "pubmed",
                        "provider_id": "38777772",
                        "title": "PMID Only Paper",
                    },
                },
                created_at=NOW,
                updated_at=NOW,
            ),
            # Identical bytes, different DOIs
            AgentArtifact(
                artifact_id="snap-same-bytes-1",
                run_id="run-bf",
                task_id="task-bf",
                attempt_id="att-bf",
                organization_id=ORG_ID,
                kind="source_snapshot",
                media_type="text/plain; charset=utf-8",
                storage_uri=f"file:///tmp/{same_bytes_sha}",
                content_sha256=same_bytes_sha,
                status="final",
                trust="external_untrusted",
                producer="mcp.academic_search",
                producer_kind="system",
                metadata_={
                    "source_uri": "https://doi.org/10.1000/erratum.1",
                    "bibliography": {
                        "provider": "semantic_scholar",
                        "provider_id": "s2-err-1",
                        "title": "Erratum",
                        "doi": "10.1000/erratum.1",
                    },
                },
                created_at=NOW,
                updated_at=NOW,
            ),
            AgentArtifact(
                artifact_id="snap-same-bytes-2",
                run_id="run-bf",
                task_id="task-bf",
                attempt_id="att-bf",
                organization_id=ORG_ID,
                kind="source_snapshot",
                media_type="text/plain; charset=utf-8",
                storage_uri=f"file:///tmp/{same_bytes_sha}",
                content_sha256=same_bytes_sha,
                status="final",
                trust="external_untrusted",
                producer="mcp.academic_search",
                producer_kind="system",
                metadata_={
                    "source_uri": "https://doi.org/10.1000/erratum.2",
                    "bibliography": {
                        "provider": "semantic_scholar",
                        "provider_id": "s2-err-2",
                        "title": "Erratum",
                        "doi": "10.1000/erratum.2",
                    },
                },
                created_at=NOW,
                updated_at=NOW,
            ),
        ]
        session.add_all(artifacts)
        await session.commit()

    async with session_factory() as session:
        first = await backfill_works(session, organization_id=ORG_ID)
        await session.commit()

    assert first.artifacts_scanned == 4
    assert first.works_created == 4
    assert first.snapshots_linked == 4
    assert first.identity_conflict == 0
    assert first.errors == 0

    # Idempotency: second run changes nothing.
    async with session_factory() as session:
        second = await backfill_works(session, organization_id=ORG_ID)
        await session.commit()

    assert second.artifacts_scanned == 4
    assert second.works_created == 0
    assert second.works_matched == 4
    assert second.snapshots_linked == 0
    assert second.identifiers_attached == 0

    # Verify identical bytes produced 2 distinct works each linked to same_bytes_sha.
    async with session_factory() as session:
        same_snaps = list(
            (
                await session.execute(
                    select(WorkSnapshot).where(
                        WorkSnapshot.content_sha256 == same_bytes_sha
                    )
                )
            )
            .scalars()
            .all()
        )
    assert len(same_snaps) == 2
    assert len({s.work_id for s in same_snaps}) == 2

    # Wrong alias corrected via unlink-snapshot:
    sha_x = _sha("paper-x")
    sha_bad = _sha("bad-bridge-x-and-p")
    sha_p = _sha("paper-p")
    async with session_factory() as session:
        repo = WorkRepository(session, clock=lambda: NOW)
        work_x = await repo.resolve_work(
            record={"source": "semantic_scholar", "id": "x1", "doi": "10.1000/paper-x"},
            organization_id=ORG_ID,
            content_sha256=sha_x,
        )
        bad = await repo.resolve_work(
            record={
                "source": "pubmed",
                "id": "38555555",
                "doi": "10.1000/paper-x",
            },
            organization_id=ORG_ID,
            content_sha256=sha_bad,
        )
        assert bad.work_id == work_x.work_id
        unlinked = await repo.unlink_snapshot(sha_bad, organization_id=ORG_ID)
        assert unlinked.snapshots_removed == 1
        assert unlinked.identifiers_removed == 1  # only pmid:38555555, NOT doi:paper-x

        work_p = await repo.resolve_work(
            record={"source": "pubmed", "id": "38555555", "title": "Paper P"},
            organization_id=ORG_ID,
            content_sha256=sha_p,
        )
        await session.commit()

    assert work_p.status == WorkResolutionStatus.CREATED
    assert work_p.work_id is not None
    assert work_p.work_id != work_x.work_id


def test_normalizer_accepts_both_record_shapes_and_rejects_untrusted_garbage() -> None:
    """Both source/id and provider/provider_id shapes work; oversized/control values rejected."""
    live = normalize_source_record({"source": "arXiv", "id": "2401.00001v2"})
    stored = normalize_source_record(
        {"provider": "arXiv", "provider_id": "2401.00001v2"}
    )
    assert live.provider == stored.provider == "arxiv"
    assert live.provider_id == stored.provider_id == "2401.00001v2"

    assert (
        extract_work_identifiers(
            {"doi": "10.1000/" + "a" * 300, "source": "pubmed", "id": "123\x00456"}
        )
        == ()
    )
    assert (
        extract_work_identifiers(
            {"doi": "10.1000/bad\nline", "arxiv_id": "2401.00001\r\n"}
        )
        == ()
    )
    assert extract_work_identifiers({"source": "arxiv", "id": "2401.00001v2"}) == (
        WorkIdentifierKey(WorkIdentifierScheme.ARXIV, "2401.00001"),
    )

    oversized_provider = normalize_source_record(
        {"source": "x" * 65, "doi": "10.1000/ok"}
    )
    assert oversized_provider.provider is None
    assert extract_work_identifiers({"source": "x" * 65, "doi": "10.1000/ok"}) == (
        WorkIdentifierKey(WorkIdentifierScheme.DOI, "10.1000/ok"),
    )


async def test_evaluation_gate_authored_pairs_against_source_ref_baseline(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Evaluation gate: >= 60 authored pairs (>= 30 negatives).
    False merges = 0 (Wilson 95% upper bound ~0.11 at n=30).
    Merge recall >= 0.90 and >= source_ref baseline."""
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    pairs: list[dict[str, Any]] = payload["pairs"]
    positives = [p for p in pairs if p["same_work"]]
    negatives = [p for p in pairs if not p["same_work"]]

    assert len(pairs) >= 60
    assert len(positives) >= 30
    assert len(negatives) >= 30

    true_merges = 0
    false_merges = 0
    baseline_true_merges = 0
    baseline_false_merges = 0

    for pair in pairs:
        org = uuid.uuid4()
        async with session_factory() as session:
            repo = WorkRepository(session, clock=lambda: NOW)
            ra = await repo.resolve_work(
                record=pair["a"],
                organization_id=org,
                content_sha256=_sha(f"{pair['id']}-a"),
            )
            rb = await repo.resolve_work(
                record=pair["b"],
                organization_id=org,
                content_sha256=_sha(f"{pair['id']}-b"),
            )
            await session.commit()

        resolved_same = (
            ra.work_id is not None
            and rb.work_id is not None
            and ra.work_id == rb.work_id
        )
        ref_a = source_ref(pair["a"])
        ref_b = source_ref(pair["b"])
        baseline_same = ref_a is not None and ref_a == ref_b

        if pair["same_work"]:
            if resolved_same:
                true_merges += 1
            if baseline_same:
                baseline_true_merges += 1
        else:
            if resolved_same:
                false_merges += 1
            if baseline_same:
                baseline_false_merges += 1

    merge_recall = true_merges / len(positives)
    baseline_recall = baseline_true_merges / len(positives)
    wilson_upper = _wilson_upper_95(false_merges, len(negatives))

    assert false_merges == 0, (
        f"unexpected false merges: {false_merges}/{len(negatives)}"
    )
    assert wilson_upper < 0.12
    assert merge_recall >= 0.90
    assert merge_recall >= baseline_recall
    assert baseline_false_merges >= 0


def test_cli_library_backfill_and_unlink_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI commands `research-cli library backfill-works` and `unlink-snapshot`."""
    db_file = tmp_path / "cli_library.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"

    async def _setup() -> str:
        engine = create_async_engine(db_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=TABLES)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        await _seed_run_chain(
            factory,
            run_id="run-cli",
            task_id="task-cli",
            attempt_id="att-cli",
            invocation_id="inv-cli",
        )
        digest = _sha("cli-snapshot")
        async with factory() as session:
            session.add(
                AgentArtifact(
                    artifact_id="snap-cli-1",
                    run_id="run-cli",
                    task_id="task-cli",
                    attempt_id="att-cli",
                    organization_id=ORG_ID,
                    kind="source_snapshot",
                    media_type="text/plain; charset=utf-8",
                    storage_uri=f"file:///tmp/{digest}",
                    content_sha256=digest,
                    status="final",
                    trust="external_untrusted",
                    producer="mcp.academic_search",
                    producer_kind="system",
                    metadata_={
                        "bibliography": {
                            "provider": "arxiv",
                            "provider_id": "2401.88881v1",
                            "title": "CLI Paper",
                        }
                    },
                    created_at=NOW,
                    updated_at=NOW,
                )
            )
            await session.commit()
        await engine.dispose()
        return digest

    digest = asyncio.run(_setup())

    from src.core.config import settings

    monkeypatch.setattr(settings, "DATABASE_URL", db_url)
    runner = CliRunner()

    bf_result = runner.invoke(
        cli, ["library", "backfill-works", "--organization-id", ORG_STR]
    )
    assert bf_result.exit_code == 0, bf_result.output
    assert "works_created=1" in bf_result.output
    assert "identity_conflict=0" in bf_result.output

    unlink_result = runner.invoke(
        cli, ["library", "unlink-snapshot", digest, "--organization-id", ORG_STR]
    )
    assert unlink_result.exit_code == 0, unlink_result.output
    assert "snapshots_removed=1" in unlink_result.output
    assert "identifiers_removed=1" in unlink_result.output

    bad_digest = runner.invoke(
        cli, ["library", "unlink-snapshot", "not-a-sha", "--organization-id", ORG_STR]
    )
    assert bad_digest.exit_code != 0


def test_cli_library_help_imports_without_server_secret_key() -> None:
    """Importing the CLI with the library command group must not require SECRET_KEY."""
    env = {key: value for key, value in os.environ.items() if key != "SECRET_KEY"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from src.cli.main import cli; cli(['library', '--help'])",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "backfill-works" in result.stdout
    assert "unlink-snapshot" in result.stdout


async def test_redacted_metadata_parity_and_redaction_marker_excluded(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    """Live resolution and backfill both read redacted bibliography and ignore
    identifiers containing the redaction marker."""
    assert extract_work_identifiers({"doi": "10.1000/[REDACTED]"}) == ()
    assert (
        extract_work_identifiers({"doi": "https://doi.org/10.1000/prefix-[REDACTED]"})
        == ()
    )

    await _seed_run_chain(
        session_factory,
        run_id="run-redact",
        task_id="task-redact",
        attempt_id="att-redact",
        invocation_id="inv-redact",
    )
    secrets = MappingSecretProvider(
        {"s1": "private-example", "s2": "other-secret-val"}
    )
    recorder = SearchEvidenceRecorder(
        session_factory=session_factory,
        store=FilesystemSnapshotStore(root=tmp_path / "snap"),
        secret_provider=secrets,
        clock=lambda: NOW,
    )
    summary = await recorder(
        _search_invocation(
            run_id="run-redact",
            task_id="task-redact",
            attempt_id="att-redact",
            invocation_id="inv-redact",
            sources=[
                {
                    "source": "semantic_scholar",
                    "id": "s2-red-1",
                    "title": "Secret Paper One",
                    "abstract": "First paper abstract.",
                    "url": "https://example.org/p1",
                    "doi": "10.1000/private-example",
                },
                {
                    "source": "semantic_scholar",
                    "id": "s2-red-2",
                    "title": "Secret Paper Two",
                    "abstract": "Second paper abstract.",
                    "url": "https://example.org/p2",
                    "doi": "10.1000/other-secret-val",
                },
            ],
        ),
        ORG_STR,
    )
    assert len(summary["recorded"]) == 2

    async with session_factory() as session:
        artifacts = list((await session.execute(select(AgentArtifact))).scalars().all())
        works = list((await session.execute(select(Work))).scalars().all())
        idents = list((await session.execute(select(WorkIdentifier))).scalars().all())
        snaps = list((await session.execute(select(WorkSnapshot))).scalars().all())

    assert len(artifacts) == 2
    assert {a.metadata_["bibliography"]["doi"] for a in artifacts} == {
        "10.1000/[REDACTED]"
    }
    assert works == []
    assert idents == []
    assert snaps == []

    async with session_factory() as session:
        bf = await backfill_works(session, organization_id=ORG_ID)
        await session.commit()
        works_after = list((await session.execute(select(Work))).scalars().all())
        idents_after = list(
            (await session.execute(select(WorkIdentifier))).scalars().all()
        )

    assert bf.artifacts_scanned == 2
    assert bf.works_created == 0
    assert bf.no_identifiers == 2
    assert works_after == []
    assert idents_after == []


async def test_preprint_to_journal_preserves_identifiers_through_recorder_and_backfill(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    """Journal records carrying doi + arxiv_id/pmid keep those identifiers in
    RetrievedSource.bibliography() so both SearchEvidenceRecorder and backfill
    attach to an existing arXiv preprint work instead of creating a second work."""
    ext_bib = RetrievedSource.from_record(
        {
            "source": "semantic_scholar",
            "id": "s2-ext",
            "title": "ExternalIds Paper",
            "abstract": "Abstract text.",
            "externalIds": {
                "DOI": "10.1000/ext",
                "ArXiv": "2401.00012v1",
                "PubMed": "38000012",
            },
        }
    ).bibliography()
    assert ext_bib["doi"] == "10.1000/ext"
    assert ext_bib["arxiv_id"] == "2401.00012v1"
    assert ext_bib["pmid"] == "38000012"

    await _seed_run_chain(
        session_factory,
        run_id="run-pre",
        task_id="task-pre",
        attempt_id="att-pre",
        invocation_id="inv-pre",
    )
    await _seed_run_chain(
        session_factory,
        run_id="run-pub",
        task_id="task-pub",
        attempt_id="att-pub",
        invocation_id="inv-pub",
    )
    recorder = SearchEvidenceRecorder(
        session_factory=session_factory,
        store=FilesystemSnapshotStore(root=tmp_path / "snap"),
        clock=lambda: NOW,
    )

    pre_res = await recorder(
        _search_invocation(
            run_id="run-pre",
            task_id="task-pre",
            attempt_id="att-pre",
            invocation_id="inv-pre",
            sources=[
                {
                    "source": "arxiv",
                    "id": "2401.00011v1",
                    "title": "Preprint Title",
                    "abstract": "Preprint abstract text.",
                    "url": "https://arxiv.org/abs/2401.00011v1",
                }
            ],
        ),
        ORG_STR,
    )
    pub_res = await recorder(
        _search_invocation(
            run_id="run-pub",
            task_id="task-pub",
            attempt_id="att-pub",
            invocation_id="inv-pub",
            sources=[
                {
                    "source": "semantic_scholar",
                    "id": "s2-journal-11",
                    "title": "Published Journal Title",
                    "abstract": "Published journal abstract text.",
                    "url": "https://www.semanticscholar.org/paper/s2-journal-11",
                    "doi": "10.1000/journal",
                    "arxiv_id": "2401.00011v2",
                    "pmid": "38000011",
                }
            ],
        ),
        ORG_STR,
    )
    assert len(pre_res["recorded"]) == 1
    assert len(pub_res["recorded"]) == 1

    async with session_factory() as session:
        artifacts = list((await session.execute(select(AgentArtifact))).scalars().all())
        works = list((await session.execute(select(Work))).scalars().all())
        idents = list((await session.execute(select(WorkIdentifier))).scalars().all())
        snaps = list((await session.execute(select(WorkSnapshot))).scalars().all())

    journal_artifacts = [
        a
        for a in artifacts
        if a.metadata_.get("bibliography", {}).get("provider_id") == "s2-journal-11"
    ]
    assert len(journal_artifacts) == 1
    stored_bib = journal_artifacts[0].metadata_["bibliography"]
    assert stored_bib["doi"] == "10.1000/journal"
    assert stored_bib["arxiv_id"] == "2401.00011v2"
    assert stored_bib["pmid"] == "38000011"

    assert len(works) == 1
    assert {(i.scheme, i.value) for i in idents} == {
        ("doi", "10.1000/journal"),
        ("arxiv", "2401.00011"),
        ("pmid", "38000011"),
    }
    assert len(snaps) == 2
    assert all(s.work_id == works[0].id for s in snaps)

    # Clear works and replay via backfill_works: must still collapse into one work.
    async with session_factory() as session:
        await session.execute(delete(Work))
        await session.commit()

    async with session_factory() as session:
        bf = await backfill_works(session, organization_id=ORG_ID)
        await session.commit()
        bf_works = list((await session.execute(select(Work))).scalars().all())
        bf_idents = list(
            (await session.execute(select(WorkIdentifier))).scalars().all()
        )
        bf_snaps = list((await session.execute(select(WorkSnapshot))).scalars().all())

    assert bf.artifacts_scanned == 2
    assert bf.works_created == 1
    assert bf.works_matched == 1
    assert bf.snapshots_linked == 2
    assert len(bf_works) == 1
    assert {(i.scheme, i.value) for i in bf_idents} == {
        ("doi", "10.1000/journal"),
        ("arxiv", "2401.00011"),
        ("pmid", "38000011"),
    }
    assert len(bf_snaps) == 2
    assert all(s.work_id == bf_works[0].id for s in bf_snaps)


async def test_unlink_snapshot_persists_decision_and_backfill_honors_it(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    """Unlinking a bad snapshot persists the decision per (organization_id, digest)
    so a subsequent backfill before another record claims the freed identifier
    does not reattach the bad alias."""
    await _seed_run_chain(
        session_factory,
        run_id="run-ul-1",
        task_id="task-ul-1",
        attempt_id="att-ul-1",
        invocation_id="inv-ul-1",
    )
    await _seed_run_chain(
        session_factory,
        run_id="run-ul-2",
        task_id="task-ul-2",
        attempt_id="att-ul-2",
        invocation_id="inv-ul-2",
    )
    recorder = SearchEvidenceRecorder(
        session_factory=session_factory,
        store=FilesystemSnapshotStore(root=tmp_path / "snap"),
        clock=lambda: NOW,
    )

    await recorder(
        _search_invocation(
            run_id="run-ul-1",
            task_id="task-ul-1",
            attempt_id="att-ul-1",
            invocation_id="inv-ul-1",
            sources=[
                {
                    "source": "semantic_scholar",
                    "id": "s2-x",
                    "title": "Paper X",
                    "abstract": "Abstract for paper X.",
                    "url": "https://www.semanticscholar.org/paper/s2-x",
                    "doi": "10.1000/paper-x",
                }
            ],
        ),
        ORG_STR,
    )
    await recorder(
        _search_invocation(
            run_id="run-ul-2",
            task_id="task-ul-2",
            attempt_id="att-ul-2",
            invocation_id="inv-ul-2",
            sources=[
                {
                    "source": "pubmed",
                    "id": "38666666",
                    "title": "Bad Bridge Record",
                    "abstract": "Wrongly carries Paper X DOI with Paper P PMID.",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/38666666/",
                    "doi": "10.1000/paper-x",
                }
            ],
        ),
        ORG_STR,
    )

    async with session_factory() as session:
        works = list((await session.execute(select(Work))).scalars().all())
        assert len(works) == 1
        work_x_id = works[0].id
        bad_artifact = (
            await session.execute(
                select(AgentArtifact).where(AgentArtifact.run_id == "run-ul-2")
            )
        ).scalar_one()
        bad_digest = bad_artifact.content_sha256

        repo = WorkRepository(session, clock=lambda: NOW)
        first_unlink = await repo.unlink_snapshot(bad_digest, organization_id=ORG_ID)
        assert first_unlink.snapshots_removed == 1
        assert first_unlink.identifiers_removed == 1

        # Second unlink of the same digest is idempotent.
        second_unlink = await repo.unlink_snapshot(bad_digest, organization_id=ORG_ID)
        assert second_unlink.snapshots_removed == 0
        assert second_unlink.identifiers_removed == 0
        await session.commit()

    # Backfill runs BEFORE any other record claims pmid 38666666.
    async with session_factory() as session:
        bf = await backfill_works(session, organization_id=ORG_ID)
        await session.commit()
        idents_after_bf = list(
            (await session.execute(select(WorkIdentifier))).scalars().all()
        )
        snaps_after_bf = list(
            (await session.execute(select(WorkSnapshot))).scalars().all()
        )

    assert bf.artifacts_scanned == 1
    assert {(i.scheme, i.value) for i in idents_after_bf} == {
        ("doi", "10.1000/paper-x")
    }
    assert bad_digest not in {s.content_sha256 for s in snaps_after_bf}

    # A later record for Paper P claims pmid 38666666 as its own work.
    async with session_factory() as session:
        paper_p = await WorkRepository(session, clock=lambda: NOW).resolve_work(
            record={"source": "pubmed", "id": "38666666", "title": "Paper P"},
            organization_id=ORG_ID,
            content_sha256=_sha("paper-p-real"),
        )
        await session.commit()
    assert paper_p.status == WorkResolutionStatus.CREATED
    assert paper_p.work_id is not None and paper_p.work_id != work_x_id

    # Tenant isolation: another org can still backfill the same digest.
    org_b = uuid.UUID("00000000-0000-0000-0000-0000000000bb")
    await _seed_run_chain(
        session_factory,
        run_id="run-ul-b",
        task_id="task-ul-b",
        attempt_id="att-ul-b",
        invocation_id="inv-ul-b",
        org_id=org_b,
    )
    async with session_factory() as session:
        session.add(
            AgentArtifact(
                artifact_id="snap-org-b-same-digest",
                run_id="run-ul-b",
                task_id="task-ul-b",
                attempt_id="att-ul-b",
                organization_id=org_b,
                kind="source_snapshot",
                media_type="text/plain; charset=utf-8",
                storage_uri=f"file:///tmp/{bad_digest}",
                content_sha256=bad_digest,
                status="final",
                trust="external_untrusted",
                producer="mcp.academic_search",
                producer_kind="system",
                metadata_={
                    "bibliography": {
                        "provider": "pubmed",
                        "provider_id": "38666666",
                        "title": "Org B Record",
                    }
                },
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await session.commit()

    async with session_factory() as session:
        bf_b = await backfill_works(session, organization_id=org_b)
        await session.commit()
    assert bf_b.artifacts_scanned == 1
    assert bf_b.works_created == 1


async def test_doi_resolver_url_query_and_fragment_normalize_to_same_work(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """DOI resolver URLs normalize from their parsed path in both url and doi fields,
    ignoring query strings and fragments."""
    expected = (WorkIdentifierKey(WorkIdentifierScheme.DOI, "10.1000/example"),)
    resolver_url = "https://doi.org/10.1000/example?utm_source=feed#abstract"

    assert extract_work_identifiers({"url": resolver_url}) == expected
    assert extract_work_identifiers({"doi": resolver_url}) == expected
    assert (
        extract_work_identifiers(
            {"doi": "http://dx.doi.org/10.1000/EXAMPLE/?ref=rss#fig1"}
        )
        == expected
    )
    assert extract_work_identifiers({"doi": "10.1000/example"}) == expected
    assert (
        extract_work_identifiers({"doi": "https://evil.example.org/10.1000/example"})
        == ()
    )
    assert (
        extract_work_identifiers({"doi": "https://user:pass@doi.org/10.1000/example"})
        == ()
    )

    async with session_factory() as session:
        repo = WorkRepository(session, clock=lambda: NOW)
        r1 = await repo.resolve_work(
            record={
                "source": "semantic_scholar",
                "id": "s2-url-qf",
                "url": resolver_url,
            },
            organization_id=ORG_ID,
            content_sha256=_sha("doi-qf-url"),
        )
        r2 = await repo.resolve_work(
            record={
                "source": "semantic_scholar",
                "id": "s2-bare-doi",
                "doi": "10.1000/example",
            },
            organization_id=ORG_ID,
            content_sha256=_sha("doi-qf-bare"),
        )
        r3 = await repo.resolve_work(
            record={
                "source": "semantic_scholar",
                "id": "s2-doi-qf",
                "doi": resolver_url,
            },
            organization_id=ORG_ID,
            content_sha256=_sha("doi-qf-doi-field"),
        )
        await session.commit()

    assert r1.status == WorkResolutionStatus.CREATED
    assert r2.status == WorkResolutionStatus.MATCHED
    assert r3.status == WorkResolutionStatus.MATCHED
    assert r1.work_id is not None
    assert r1.work_id == r2.work_id == r3.work_id


def test_cli_library_backfill_exits_nonzero_on_errors_while_preserving_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mixed backfill batch commits successful works, prints full counts,
    and exits nonzero when summary.errors > 0."""
    db_file = tmp_path / "cli_library_mixed.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"
    good_digest = _sha("cli-mixed-good")
    bad_digest = _sha("cli-mixed-bad")

    async def _setup() -> None:
        engine = create_async_engine(db_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=TABLES)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        await _seed_run_chain(
            factory,
            run_id="run-cli-mix",
            task_id="task-cli-mix",
            attempt_id="att-cli-mix",
            invocation_id="inv-cli-mix",
        )
        async with factory() as session:
            session.add_all(
                [
                    AgentArtifact(
                        artifact_id="snap-cli-ok",
                        run_id="run-cli-mix",
                        task_id="task-cli-mix",
                        attempt_id="att-cli-mix",
                        organization_id=ORG_ID,
                        kind="source_snapshot",
                        media_type="text/plain; charset=utf-8",
                        storage_uri=f"file:///tmp/{good_digest}",
                        content_sha256=good_digest,
                        status="final",
                        trust="external_untrusted",
                        producer="mcp.academic_search",
                        producer_kind="system",
                        metadata_={
                            "bibliography": {
                                "provider": "arxiv",
                                "provider_id": "2401.88882v1",
                                "title": "Good Mixed Paper",
                            }
                        },
                        created_at=NOW,
                        updated_at=NOW,
                    ),
                    AgentArtifact(
                        artifact_id="snap-cli-bad",
                        run_id="run-cli-mix",
                        task_id="task-cli-mix",
                        attempt_id="att-cli-mix",
                        organization_id=ORG_ID,
                        kind="source_snapshot",
                        media_type="text/plain; charset=utf-8",
                        storage_uri=f"file:///tmp/{bad_digest}",
                        content_sha256=bad_digest,
                        status="final",
                        trust="external_untrusted",
                        producer="mcp.academic_search",
                        producer_kind="system",
                        metadata_={
                            "bibliography": {
                                "provider": "arxiv",
                                "provider_id": "2401.88883v1",
                                "title": "Failing Mixed Paper",
                            }
                        },
                        created_at=NOW,
                        updated_at=NOW,
                    ),
                ]
            )
            await session.commit()
        await engine.dispose()

    asyncio.run(_setup())

    original_resolve = WorkRepository.resolve_work

    async def _fail_one(self: WorkRepository, **kwargs: Any) -> Any:
        if kwargs.get("content_sha256") == bad_digest:
            raise RuntimeError("simulated artifact backfill failure")
        return await original_resolve(self, **kwargs)

    from src.core.config import settings

    monkeypatch.setattr(settings, "DATABASE_URL", db_url)
    monkeypatch.setattr(WorkRepository, "resolve_work", _fail_one)
    runner = CliRunner()
    result = runner.invoke(
        cli, ["library", "backfill-works", "--organization-id", ORG_STR]
    )
    assert result.exit_code != 0, result.output
    assert "scanned=2" in result.output
    assert "works_created=1" in result.output
    assert "errors=1" in result.output

    async def _verify_persisted() -> tuple[int, set[tuple[str, str]]]:
        engine = create_async_engine(db_url)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session:
            works = list((await session.execute(select(Work))).scalars().all())
            idents = list(
                (await session.execute(select(WorkIdentifier))).scalars().all()
            )
        await engine.dispose()
        return len(works), {(i.scheme, i.value) for i in idents}

    work_count, ident_set = asyncio.run(_verify_persisted())
    assert work_count == 1
    assert ident_set == {("arxiv", "2401.88882")}
