"""Unit tests for L6 Part B entity-match boost in ``library.search`` (packet step 8, test 9, mutation d)."""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import TOOL_LIBRARY_SEARCH, TOOL_VERSION
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import ToolCallIdentity
from src.core.acquisition.library_evidence import LibraryEvidenceRecorder
from src.core.acquisition.resolution import locate
from src.core.acquisition.search_result import select_bounded_sources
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
from src.core.library.search import (
    LIBRARY_ENTITY_MATCH_BOOST,
    LIBRARY_SIMILARITY_CUTOFF,
    SessionLibrarySearchBackend,
    extract_query_entity_candidates,
)
from src.models.db.base import Base
from src.models.db.library_passage import LibraryPassage
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.capability_repository import CapabilityRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    NearestSearchOptions,
    PublicPassageRecord,
)
from src.repositories.passage_entity_repository import (
    PassageEntityRecord,
    PassageEntityRepository,
)
from src.repositories.run_lifecycle_repository import RunLifecycleRepository

pytestmark = pytest.mark.unit

NOW = datetime.now(UTC)


def _unit_vec(axis: int = 0, weight: float = 1.0, secondary: int = 1) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[axis] = weight
    if weight < 1.0:
        vec[secondary] = math.sqrt(max(0.0, 1.0 - weight * weight))
    return vec


class _FixedEmbedder:
    def __init__(self, vec: list[float] | None = None) -> None:
        self._vec = vec or _unit_vec(0)
        self.embedding_space = DEFAULT_EMBEDDING_SPACE

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(self._vec) for _ in texts]


async def _make_db(
    tmp_path: Path, name: str = "l6b_search.db"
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
    completed = NOW if status is RunStatus.SUCCEEDED else None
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
                created_at=NOW,
                updated_at=NOW,
                started_at=NOW,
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
                created_at=NOW,
                updated_at=NOW,
                started_at=NOW,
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
                created_at=NOW,
                updated_at=NOW,
                started_at=NOW,
                completed_at=completed,
            ),
            run_id=run_id,
            organization_id=org_id,
        )
        await CapabilityRepository(session).create_grant(grant, organization_id=org_id)
        await session.commit()
    return [grant]


async def _seed_public_paper(
    session_factory: async_sessionmaker[AsyncSession],
    store: FilesystemSnapshotStore,
    *,
    org_id: uuid.UUID,
    run_id: str,
    task_id: str,
    title: str,
    abstract: str,
    paper_idx: int,
    embedding: list[float] | None = None,
) -> tuple[uuid.UUID, str]:
    full = f"{title}\n\n{abstract}".encode()
    storage_uri = store.put(full)
    digest = snapshot_digest(full)
    locator = locate("bytes", 0, len(full))
    source_uri = f"https://arxiv.org/abs/2501.{paper_idx:05d}"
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
                trust=TrustClassification.EXTERNAL_UNTRUSTED,
                producer="mcp.academic_search",
                producer_kind=ProducerKind.SYSTEM,
                created_at=NOW - timedelta(days=1),
                metadata={
                    "source_type": SourceType.SEARCH_RESULT.value,
                    "source_uri": source_uri,
                    "bibliography": {
                        "provider": "arxiv",
                        "provider_id": f"2501.{paper_idx:05d}",
                        "title": title,
                        "authors": [f"Author {paper_idx}"],
                        "year": 2025,
                        "venue": "Journal of Tests",
                        "url": source_uri,
                        "doi": f"10.1000/l6b.{paper_idx:04d}",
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
                trust=TrustClassification.EXTERNAL_UNTRUSTED,
                producer_kind=ProducerKind.SYSTEM,
                acquired_at=NOW - timedelta(days=1),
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
                    embedding=embedding or _unit_vec(0),
                    embedding_space=DEFAULT_EMBEDDING_SPACE,
                    first_seen_run_id=run_id,
                )
            ],
            organization_id=org_id,
        )
        passage_id = await session.scalar(
            select(LibraryPassage.id).where(
                LibraryPassage.organization_id == org_id,
                LibraryPassage.content_sha256 == digest,
                LibraryPassage.locator == locator,
            )
        )
        await session.commit()
    assert passage_id is not None
    return passage_id, digest


class TestQueryEntityCandidateExtraction:
    def test_extracts_boundary_aligned_normalized_spans_and_avoids_subwords(
        self,
    ) -> None:
        candidates = extract_query_entity_candidates(
            "Evaluating  RoBERTa-large   on SQuAD 2.0, CIFAR-10/CIFAR-100, and C++ using F1-score and mAP@50?"
        )
        assert "roberta-large" in candidates
        assert "roberta" in candidates
        assert "squad 2.0" in candidates
        assert "cifar-10" in candidates
        assert "cifar-100" in candidates
        assert "c++" in candidates
        assert "f1-score" in candidates
        assert "f1" in candidates
        assert "map@50" in candidates

        # Subwords inside alphanumeric tokens must not match.
        assert "bert" not in candidates
        assert "a" not in candidates

        subword_check = extract_query_entity_candidates(
            "Comparing ALBERT and Bertie on F10 benchmarks in C++17 with GPT-4o"
        )
        assert "albert" in subword_check
        assert "bert" not in subword_check
        assert "f1" not in subword_check
        assert "c++" not in subword_check
        assert "gpt-4" not in subword_check

    def test_extracts_many_segment_exact_entity_within_max_span_chars(self) -> None:
        # 22 hyphen-separated tokens = 43 chars (<= 80) with >20 boundary ends.
        hyphenated_43 = "-".join(["x"] * 22)
        assert len(hyphenated_43) == 43
        assert hyphenated_43 in extract_query_entity_candidates(hyphenated_43)

        # Up to the 80-character entity span limit (40 tokens = 79 chars) is included;
        # beyond 80 characters (41 tokens = 81 chars) is excluded.
        hyphenated_79 = "-".join(["x"] * 40)
        assert len(hyphenated_79) == 79
        assert hyphenated_79 in extract_query_entity_candidates(hyphenated_79)

        hyphenated_81 = "-".join(["x"] * 41)
        assert len(hyphenated_81) == 81
        assert hyphenated_81 not in extract_query_entity_candidates(hyphenated_81)


class TestPassageEntityMatchingRepository:
    @pytest.mark.asyncio
    async def test_matches_by_org_equality_dedups_and_handles_sql_metacharacters(
        self, tmp_path: Path
    ) -> None:
        session_factory, engine = await _make_db(tmp_path)
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        try:
            org_a = uuid.uuid4()
            org_b = uuid.uuid4()
            user_id = uuid.uuid4()
            await _seed_run(
                session_factory,
                org_id=org_a,
                run_id="run-a",
                task_id="task-a",
                attempt_id="att-a",
                requested_by=str(user_id),
                status=RunStatus.SUCCEEDED,
            )
            await _seed_run(
                session_factory,
                org_id=org_b,
                run_id="run-b",
                task_id="task-b",
                attempt_id="att-b",
                requested_by=str(user_id),
                status=RunStatus.SUCCEEDED,
            )
            pid_a, _ = await _seed_public_paper(
                session_factory,
                store,
                org_id=org_a,
                run_id="run-a",
                task_id="task-a",
                title="Paper A",
                abstract="Benchmarked on ImageNet-C across two versions.",
                paper_idx=1,
            )
            pid_b, _ = await _seed_public_paper(
                session_factory,
                store,
                org_id=org_b,
                run_id="run-b",
                task_id="task-b",
                title="Paper B",
                abstract="Benchmarked on ImageNet-C in org B.",
                paper_idx=2,
            )

            async with session_factory() as session:
                repo = PassageEntityRepository(session)
                await repo.upsert_entities(
                    [
                        PassageEntityRecord(
                            passage_id=pid_a,
                            type="dataset",
                            start=15,
                            end=25,
                            surface_sha256=snapshot_digest(b"ImageNet-C"),
                            normalized="imagenet-c",
                            extractor="stub",
                            extractor_version="v1",
                        ),
                        PassageEntityRecord(
                            passage_id=pid_a,
                            type="dataset",
                            start=15,
                            end=25,
                            surface_sha256=snapshot_digest(b"ImageNet-C"),
                            normalized="imagenet-c",
                            extractor="stub",
                            extractor_version="v2",
                        ),
                    ],
                    organization_id=org_a,
                )
                await repo.upsert_entities(
                    [
                        PassageEntityRecord(
                            passage_id=pid_b,
                            type="dataset",
                            start=15,
                            end=25,
                            surface_sha256=snapshot_digest(b"ImageNet-C"),
                            normalized="imagenet-c",
                            extractor="stub",
                            extractor_version="v1",
                        )
                    ],
                    organization_id=org_b,
                )
                await session.commit()

            async with session_factory() as session:
                repo = PassageEntityRepository(session)
                # Exact match scoped to org_a (pid_b excluded, pid_a deduplicated)
                matched = await repo.find_passage_ids_matching_entities(
                    {"imagenet-c", "other-dataset"}, organization_id=org_a
                )
                assert matched == frozenset({pid_a})

                # Wildcard / SQL metacharacters are bound equality values, never LIKE/SQL
                no_wildcard = await repo.find_passage_ids_matching_entities(
                    {"%imagenet%", "'; DROP TABLE passage_entities; --"},
                    organization_id=org_a,
                )
                assert no_wildcard == frozenset()

                # >500 candidates chunk cleanly
                many = {f"entity-{i:04d}" for i in range(650)} | {"imagenet-c"}
                chunked = await repo.find_passage_ids_matching_entities(
                    many, organization_id=org_a
                )
                assert chunked == frozenset({pid_a})
        finally:
            await engine.dispose()


class TestPartBEntityBoostEndToEnd:
    @pytest.mark.asyncio
    async def test_part_b_entity_boost_promotes_dataset_into_prompt_entries_and_no_match_matches_l3(
        self, tmp_path: Path
    ) -> None:
        """Packet test step 9 + mutation (d).

        With >k candidates of equal similarity, a query naming a stored dataset
        gets the carrying source into the final prompt entries, and without the
        boost it does not. With no entity match the prompt entries are identical
        to L3's.
        """
        assert LIBRARY_ENTITY_MATCH_BOOST > 0.0
        session_factory, engine = await _make_db(tmp_path)
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        try:
            org_id = uuid.uuid4()
            user_id = uuid.uuid4()
            await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-seed",
                task_id="task-seed",
                attempt_id="att-seed",
                requested_by=str(user_id),
                status=RunStatus.SUCCEEDED,
            )

            # Seed 12 equal-similarity public papers (k = 5 -> 12 > k).
            # Choose the paper whose content_sha256 sorts LAST so without a
            # boost it is deterministically excluded by the top-k tie-break.
            candidates_meta: list[tuple[str, int, str, str]] = []
            for idx in range(12):
                title = f"Empirical Model Evaluation Study {idx:02d}"
                abstract = (
                    f"Controlled experimental evaluation report {idx:02d} measuring "
                    "generalization behavior across held-out validation splits."
                )
                digest = snapshot_digest(f"{title}\n\n{abstract}".encode())
                candidates_meta.append((digest, idx, title, abstract))

            # Pick a dataset-carrying candidate whose digest sorts lexicographically last.
            target_idx = 100
            dataset_name = "BioBench-2026"
            while True:
                target_title = f"Clinical Robustness Benchmark Study {target_idx}"
                target_abstract = (
                    f"Controlled evaluation on {dataset_name} measuring calibrated "
                    "generalization across clinical distribution shifts."
                )
                target_digest = snapshot_digest(
                    f"{target_title}\n\n{target_abstract}".encode()
                )
                if target_digest > max(item[0] for item in candidates_meta):
                    break
                target_idx += 1

            for _digest, idx, title, abstract in candidates_meta:
                await _seed_public_paper(
                    session_factory,
                    store,
                    org_id=org_id,
                    run_id="run-seed",
                    task_id="task-seed",
                    title=title,
                    abstract=abstract,
                    paper_idx=idx,
                    embedding=_unit_vec(0),
                )

            target_passage_id, seeded_digest = await _seed_public_paper(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-seed",
                task_id="task-seed",
                title=target_title,
                abstract=target_abstract,
                paper_idx=target_idx,
                embedding=_unit_vec(0),
            )
            assert seeded_digest == target_digest

            # Store verified dataset entity on the target passage.
            full_target_text = f"{target_title}\n\n{target_abstract}"
            ent_start = full_target_text.index(dataset_name)
            ent_end = ent_start + len(dataset_name)
            async with session_factory() as session:
                await PassageEntityRepository(session).upsert_entities(
                    [
                        PassageEntityRecord(
                            passage_id=target_passage_id,
                            type="dataset",
                            start=ent_start,
                            end=ent_end,
                            surface_sha256=snapshot_digest(
                                dataset_name.encode("utf-8")
                            ),
                            normalized="biobench-2026",
                            extractor="stub",
                            extractor_version="l6-v1",
                        )
                    ],
                    organization_id=org_id,
                )
                await session.commit()

            async def _run_search_and_select(
                run_suffix: str,
                query: str,
                *,
                entity_match_boost: float,
            ) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
                run_id = f"run-{run_suffix}"
                task_id = f"task-{run_suffix}"
                att_id = f"att-{run_suffix}"
                grants = await _seed_run(
                    session_factory,
                    org_id=org_id,
                    run_id=run_id,
                    task_id=task_id,
                    attempt_id=att_id,
                    requested_by=str(user_id),
                )
                backend = SessionLibrarySearchBackend(
                    session_factory=session_factory,
                    organization_id=org_id,
                    embedder=_FixedEmbedder(_unit_vec(0)),
                    clock=lambda: NOW,
                    entity_match_boost=entity_match_boost,
                )
                recorder = LibraryEvidenceRecorder(
                    session_factory=session_factory,
                    store=store,
                    clock=lambda: NOW,
                )
                integ = MCPIntegration(
                    enable_fallback=False,
                    audit_store=SessionToolAuditStore(session_factory),
                    identity=ToolCallIdentity(run_id, task_id, att_id, str(org_id)),
                    grants=grants,
                    library_backend=backend,
                    library_recorder=recorder,
                )
                raw = await integ.search_library(query, k=5)
                assert raw["success"] is True
                selection = select_bounded_sources(
                    raw["sources"],
                    query=query,
                    evidence_budget_tokens=4000,
                    source_evidence=raw["source_evidence"],
                    max_prompt_sources=5,
                )
                prompt_signature = [
                    (
                        str(
                            selection.eligible_sources[entry.relevance_rank - 1][
                                "title"
                            ]
                        ),
                        entry.locator or "",
                        entry.excerpt,
                    )
                    for entry in selection.prompt_entries
                ]
                return raw["sources"], prompt_signature

            # 1. Query naming stored dataset -> with boost target enters prompt entries;
            #    without boost (L3) it does not.
            dataset_query = f"benchmark robustness results on {dataset_name}"
            _src_with, entries_with = await _run_search_and_select(
                "match-partb",
                dataset_query,
                entity_match_boost=LIBRARY_ENTITY_MATCH_BOOST,
            )
            _src_without, entries_without = await _run_search_and_select(
                "match-l3",
                dataset_query,
                entity_match_boost=0.0,
            )
            assert any(
                title == target_title and dataset_name in excerpt
                for title, _loc, excerpt in entries_with
            ), "entity-matched dataset source must enter final prompt entries"
            assert not any(
                title == target_title for title, _loc, _excerpt in entries_without
            ), "without entity boost, tie-broken target must miss top-k cut"

            # 2. Query with NO entity match -> prompt entries are identical to L3's
            #    (catches mutation (d): applying boost with no match).
            no_match_query = "general model evaluation across validation splits"
            _src_nomatch_b, entries_nomatch_b = await _run_search_and_select(
                "nomatch-partb",
                no_match_query,
                entity_match_boost=LIBRARY_ENTITY_MATCH_BOOST,
            )
            _src_nomatch_l3, entries_nomatch_l3 = await _run_search_and_select(
                "nomatch-l3",
                no_match_query,
                entity_match_boost=0.0,
            )
            assert entries_nomatch_b == entries_nomatch_l3
            assert not any(
                title == target_title for title, _loc, _excerpt in entries_nomatch_b
            )
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_boost_respects_cutoff_preserves_raw_score_and_applies_fixed_once(
        self, tmp_path: Path
    ) -> None:
        session_factory, engine = await _make_db(tmp_path)
        store = FilesystemSnapshotStore(root=tmp_path / "snaps")
        try:
            org_id = uuid.uuid4()
            user_id = uuid.uuid4()
            await _seed_run(
                session_factory,
                org_id=org_id,
                run_id="run-seed",
                task_id="task-seed",
                attempt_id="att-seed",
                requested_by=str(user_id),
                status=RunStatus.SUCCEEDED,
            )

            # Passage 1: below cutoff (sim = 0.40 < 0.45), carries matched entity -> MUST stay excluded
            low_pid, low_digest = await _seed_public_paper(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-seed",
                task_id="task-seed",
                title="Below Cutoff Paper",
                abstract="Mentions SQuAD 2.0 on an unrelated topic.",
                paper_idx=1,
                embedding=_unit_vec(0, weight=0.40, secondary=1),
            )
            # Passage 2: above cutoff (sim = 0.72), carries matched entity -> boosted to 0.72 + boost
            mid_pid, mid_digest = await _seed_public_paper(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-seed",
                task_id="task-seed",
                title="Matched Entity Paper",
                abstract="Evaluates SQuAD 2.0 and BERT thoroughly.",
                paper_idx=2,
                embedding=_unit_vec(0, weight=0.72, secondary=2),
            )
            # Passage 3: higher raw similarity (sim = 0.80), no entity match -> beaten by 0.72 + 0.15 = 0.87
            high_pid, high_digest = await _seed_public_paper(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-seed",
                task_id="task-seed",
                title="Unmatched High Similarity Paper",
                abstract="General NLP overview.",
                paper_idx=3,
                embedding=_unit_vec(0, weight=0.80, secondary=3),
            )
            # Passage 4: much higher raw similarity (sim = 0.95), no entity match -> still beats 0.72 + 0.15 = 0.87
            top_pid, top_digest = await _seed_public_paper(
                session_factory,
                store,
                org_id=org_id,
                run_id="run-seed",
                task_id="task-seed",
                title="Unmatched Top Similarity Paper",
                abstract="Exact topic match without stored entity.",
                paper_idx=4,
                embedding=_unit_vec(0, weight=0.95, secondary=4),
            )
            del high_pid, top_pid

            # Attach TWO matching entities on mid_pid so we verify fixed single boost (not 2x boost!)
            async with session_factory() as session:
                repo = PassageEntityRepository(session)
                await repo.upsert_entities(
                    [
                        PassageEntityRecord(
                            passage_id=low_pid,
                            type="dataset",
                            start=9,
                            end=18,
                            surface_sha256=snapshot_digest(b"SQuAD 2.0"),
                            normalized="squad 2.0",
                            extractor="stub",
                            extractor_version="l6-v1",
                        ),
                        PassageEntityRecord(
                            passage_id=mid_pid,
                            type="dataset",
                            start=10,
                            end=19,
                            surface_sha256=snapshot_digest(b"SQuAD 2.0"),
                            normalized="squad 2.0",
                            extractor="stub",
                            extractor_version="l6-v1",
                        ),
                        PassageEntityRecord(
                            passage_id=mid_pid,
                            type="method",
                            start=24,
                            end=28,
                            surface_sha256=snapshot_digest(b"BERT"),
                            normalized="bert",
                            extractor="stub",
                            extractor_version="l6-v1",
                        ),
                    ],
                    organization_id=org_id,
                )
                await session.commit()

            async with session_factory() as session:
                matched_ids = await PassageEntityRepository(
                    session
                ).find_passage_ids_matching_entities(
                    extract_query_entity_candidates("BERT on SQuAD 2.0"),
                    organization_id=org_id,
                )
                assert matched_ids == frozenset({low_pid, mid_pid})

                hits = await LibraryPassageRepository(session).search_nearest(
                    query_embedding=_unit_vec(0),
                    organization_id=org_id,
                    embedding_space=DEFAULT_EMBEDDING_SPACE,
                    options=NearestSearchOptions(
                        k=2,
                        similarity_cutoff=LIBRARY_SIMILARITY_CUTOFF,
                        entity_match_passage_ids=matched_ids,
                        entity_match_boost=LIBRARY_ENTITY_MATCH_BOOST,
                    ),
                )

            # Top-2 must be: top_digest (0.95) then mid_digest (0.72 + 0.15 = 0.87 > 0.80).
            # If boost were wrongly doubled for 2 entities (0.72 + 0.30 = 1.02), mid_digest would beat top_digest.
            assert [h.content_sha256 for h in hits] == [top_digest, mid_digest]
            assert low_digest not in {h.content_sha256 for h in hits}
            assert high_digest not in {h.content_sha256 for h in hits}
            # Returned hit.score preserves raw cosine similarity so the selector decides final order.
            assert hits[0].score == pytest.approx(0.95, abs=1e-6)
            assert hits[1].score == pytest.approx(0.72, abs=1e-6)
        finally:
            await engine.dispose()
