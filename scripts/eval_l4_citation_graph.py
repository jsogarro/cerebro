#!/usr/bin/env python3
"""Evaluate L4 citation graph (Part A edge precision hand-check & Part B snowball gate).

Offline dry-run (default, no network or external database):
    CEREBRO_DISABLE_DOTENV=1 .venv/bin/python scripts/eval_l4_citation_graph.py

Live owner check (draws >=10 papers and >=200 Crossref citation edges from the
owner's library for publisher reference-list verification, reports per-paper
coverage, and writes the hand-check worksheet outside the repository):
    .venv/bin/python scripts/eval_l4_citation_graph.py \\
        --live --database-url "$DATABASE_URL" \\
        --organization-id "$ORGANIZATION_ID" \\
        --snapshot-dir data/source_snapshots \\
        --min-papers 10 --min-edges 200 \\
        --json-out /tmp/l4-edge-hand-check.json

Score completed hand-check worksheet (after marking each edge ``verified: true|false``):
    CEREBRO_DISABLE_DOTENV=1 .venv/bin/python scripts/eval_l4_citation_graph.py \\
        --score-hand-check /tmp/l4-edge-hand-check.json

Part B real-embedder check (local cached sentence-transformers model, no paid API):
    .venv/bin/python scripts/eval_l4_citation_graph.py --real-embedder

Exit codes:
  0: evaluation completed cleanly (or hand-check met >= 0.98 precision threshold)
  1: hand-check or Part B gate missed its threshold
  2: invalid CLI arguments, unsafe --json-out path, or missing --live parameters
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Allow offline dry-runs under CEREBRO_DISABLE_DOTENV=1 without loading any .env.
if "--live" not in sys.argv:
    os.environ.setdefault("SECRET_KEY", "x" * 32)
else:
    if not any(
        arg == "--database-url" or arg.startswith("--database-url=") for arg in sys.argv
    ) and not os.environ.get("DATABASE_URL"):
        sys.stderr.write(
            "Error: --live requires --database-url or DATABASE_URL in the environment.\n"
        )
        raise SystemExit(2)
    if not any(
        arg == "--organization-id" or arg.startswith("--organization-id=")
        for arg in sys.argv
    ):
        sys.stderr.write(
            "Error: --live requires --organization-id to scope PostgreSQL row-level security.\n"
        )
        raise SystemExit(2)

from src.core.acquisition.citation_edges import (  # noqa: E402
    CitationIngestionOptions,
    ingest_crossref_evidence_citations,
)
from src.core.acquisition.service import SourceAcquisitionService  # noqa: E402
from src.core.acquisition.snapshots import FilesystemSnapshotStore  # noqa: E402
from src.core.acquisition.sources import SourceType  # noqa: E402
from src.core.claims.run_citations import evidence_from_row  # noqa: E402
from src.core.config import settings  # noqa: E402
from src.core.contracts import (  # noqa: E402
    Artifact,
    ArtifactStatus,
    Attempt,
    AttemptStatus,
    Evidence,
    ProducerKind,
    Run,
    RunStatus,
    Task,
    TaskStatus,
    TrustClassification,
)
from src.core.contracts.redaction import snapshot_digest  # noqa: E402
from src.core.library.embedder import LocalSentenceTransformerEmbedder  # noqa: E402
from src.core.secret_settings import configured_secret_map  # noqa: E402
from src.core.tools.secrets import MappingSecretProvider  # noqa: E402
from src.models.db.base import Base  # noqa: E402
from src.models.db.evidence import AgentEvidence  # noqa: E402
from src.models.db.session import tenant_session  # noqa: E402
from src.models.db.work import WorkCitation, WorkIdentifier, WorkRelation  # noqa: E402
from src.repositories.artifact_repository import ArtifactRepository  # noqa: E402
from src.repositories.evidence_repository import EvidenceRepository  # noqa: E402
from src.repositories.run_lifecycle_repository import (  # noqa: E402
    RunLifecycleRepository,
)
from tests.fixtures.retrieval_harness import (  # noqa: E402
    evaluate_snowball_arms,
    format_snowball_table,
    load_fixture,
)

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)
EDGE_PRECISION_THRESHOLD = 0.98
WILSON_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class _LiveCheckConfig:
    database_url: str
    snapshot_dir: Path
    organization_id: UUID
    min_papers: int
    min_edges: int


def wilson_interval_95(successes: int, total: int) -> tuple[float, float]:
    """Return the 95% Wilson score interval for ``successes / total``."""
    if total <= 0:
        return (0.0, 0.0)
    z = WILSON_Z_95
    z2 = z * z
    p = successes / total
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _references_listed_from_record(record: dict[str, Any]) -> int:
    refs = record.get("reference_dois")
    stored_dois = len(refs) if isinstance(refs, list) else 0
    without_doi = int(record.get("references_without_doi") or 0)
    invalid_doi = int(record.get("references_invalid_doi") or 0)
    dropped = int(record.get("references_dropped_over_limit") or 0)
    return stored_dois + without_doi + invalid_doi + dropped


def _validate_json_out(path: Path) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError("--json-out path must be outside the repository")
    if resolved.exists():
        raise FileExistsError(f"--json-out destination already exists: {resolved}")
    return resolved


def _write_output_safely(path: Path, payload: dict[str, Any]) -> None:
    resolved = _validate_json_out(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(
        str(resolved),
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, default=str))


async def _seed_offline_run(
    session: AsyncSession, *, org_id: UUID, run_id: str, task_id: str, attempt_id: str
) -> None:
    run_repo = RunLifecycleRepository(session)
    await run_repo.create_run(
        Run(
            run_id=run_id,
            tenant_id=str(org_id),
            workflow_definition_id="research",
            workflow_definition_version="1",
            routing_policy_id="default",
            routing_policy_version="1",
            idempotency_key=f"dry-{run_id}",
            requested_by=str(uuid.uuid4()),
            status=RunStatus.CREATED,
            created_at=NOW,
            updated_at=NOW,
        ),
        organization_id=org_id,
    )
    await run_repo.create_task(
        Task(
            task_id=task_id,
            run_id=run_id,
            task_key="literature-review",
            task_type="research",
            objective="Offline L4 dry-run",
            idempotency_key=f"dry-{task_id}",
            status=TaskStatus.PENDING,
            created_at=NOW,
            updated_at=NOW,
        ),
        organization_id=org_id,
    )
    await run_repo.create_attempt(
        Attempt(
            attempt_id=attempt_id,
            task_id=task_id,
            ordinal=1,
            idempotency_key=f"dry-{attempt_id}",
            status=AttemptStatus.CREATED,
            created_at=NOW,
            updated_at=NOW,
        ),
        run_id=run_id,
        organization_id=org_id,
    )


async def _run_offline_part_a(*, min_papers: int, min_edges: int) -> dict[str, Any]:
    paper_count = max(10, min_papers)
    refs_per_paper = max(21, math.ceil(min_edges / paper_count))
    unstructured_per_paper = 3
    org_id = uuid.uuid4()

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        with tempfile.TemporaryDirectory(prefix="l4-dry-run-") as tmp_dir:
            store = FilesystemSnapshotStore(root=Path(tmp_dir) / "snapshots")
            evidence_ids: list[tuple[str, str, int]] = []

            async with factory() as session:
                await _seed_offline_run(
                    session,
                    org_id=org_id,
                    run_id="run-l4-dry",
                    task_id="task-l4-dry",
                    attempt_id="att-l4-dry",
                )
                art_repo = ArtifactRepository(session)
                ev_repo = EvidenceRepository(session)
                for p_idx in range(paper_count):
                    citing_doi = f"10.1000/dry-paper-{p_idx:02d}"
                    ref_dois = [
                        f"10.1000/dry-ref-{p_idx:02d}-{r_idx:03d}"
                        for r_idx in range(refs_per_paper)
                    ]
                    record = {
                        "crossref_doi": citing_doi,
                        "requested_doi": citing_doi,
                        "title": f"Dry Run Study {p_idx:02d}",
                        "reference_dois": ref_dois,
                        "references_without_doi": unstructured_per_paper,
                        "references_invalid_doi": 0,
                        "references_dropped_over_limit": 0,
                        "is_preprint_of": [f"10.1000/dry-pub-{p_idx:02d}"],
                    }
                    raw = json.dumps(
                        record, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8")
                    digest = snapshot_digest(raw)
                    storage_uri = store.put(raw)
                    art_id = f"art-dry-{p_idx:02d}"
                    ev_id = f"ev-dry-{p_idx:02d}"
                    await art_repo.create_artifact(
                        Artifact(
                            artifact_id=art_id,
                            run_id="run-l4-dry",
                            kind="source_snapshot",
                            media_type="application/json",
                            storage_uri=storage_uri,
                            content_sha256=digest,
                            status=ArtifactStatus.FINAL,
                            trust=TrustClassification.EXTERNAL_UNTRUSTED,
                            producer="citation.resolve_doi",
                            producer_kind=ProducerKind.SYSTEM,
                            created_at=NOW,
                        ),
                        organization_id=org_id,
                    )
                    await ev_repo.record_evidence(
                        Evidence(
                            evidence_id=ev_id,
                            run_id="run-l4-dry",
                            task_id="task-l4-dry",
                            source_type=SourceType.API_RESPONSE.value,
                            source_uri=f"https://doi.org/{citing_doi}",
                            snapshot_artifact_id=art_id,
                            content_sha256=digest,
                            locator=f"bytes:0-{len(raw)}",
                            trust=TrustClassification.EXTERNAL_UNTRUSTED,
                            producer_kind=ProducerKind.SYSTEM,
                            acquired_at=NOW,
                        ),
                        organization_id=org_id,
                    )
                    evidence_ids.append(
                        (ev_id, citing_doi, _references_listed_from_record(record))
                    )
                await session.commit()

            async with factory() as session:
                edges_before = len(
                    (await session.execute(select(WorkCitation.id))).scalars().all()
                )
                rels_before = len(
                    (await session.execute(select(WorkRelation.id))).scalars().all()
                )

                per_paper: list[dict[str, Any]] = []
                for ev_id, citing_doi, listed in evidence_ids:
                    summary = await ingest_crossref_evidence_citations(
                        session,
                        store=store,
                        evidence_id=ev_id,
                        organization_id=org_id,
                        options=CitationIngestionOptions(clock=lambda: NOW),
                    )
                    stored = summary.edges_inserted + summary.edges_existing
                    per_paper.append(
                        {
                            "citing_doi": citing_doi,
                            "source_evidence_id": ev_id,
                            "edges_stored": stored,
                            "references_listed": listed,
                            "coverage": round(stored / listed, 4) if listed else 0.0,
                        }
                    )
                await session.commit()

                edges_after_rows = (
                    await session.execute(
                        select(
                            WorkCitation.citing_work_id,
                            WorkCitation.cited_work_id,
                            WorkCitation.source_evidence_id,
                        ).where(WorkCitation.organization_id == org_id)
                    )
                ).all()
                rels_after = len(
                    (await session.execute(select(WorkRelation.id))).scalars().all()
                )
                doi_rows = (
                    await session.execute(
                        select(WorkIdentifier.work_id, WorkIdentifier.value).where(
                            WorkIdentifier.organization_id == org_id,
                            WorkIdentifier.scheme == "doi",
                        )
                    )
                ).all()
                doi_by_work = {wid: str(val) for wid, val in doi_rows}

            hand_check_edges = [
                {
                    "citing_doi": doi_by_work.get(citing_wid, str(citing_wid)),
                    "cited_doi": doi_by_work.get(cited_wid, str(cited_wid)),
                    "source_evidence_id": str(ev_id),
                    "publisher_url": (
                        f"https://doi.org/{doi_by_work[citing_wid]}"
                        if citing_wid in doi_by_work
                        else ""
                    ),
                    "verified": None,
                }
                for citing_wid, cited_wid, ev_id in edges_after_rows
            ]
            total_listed = sum(p["references_listed"] for p in per_paper)
            total_stored = len(hand_check_edges)
            return {
                "before": {
                    "edges_stored": edges_before,
                    "relations_stored": rels_before,
                },
                "after": {
                    "edges_stored": total_stored,
                    "relations_stored": rels_after,
                },
                "papers_sampled": len(per_paper),
                "edges_sampled": total_stored,
                "references_listed_total": total_listed,
                "overall_coverage": (
                    round(total_stored / total_listed, 4) if total_listed else 0.0
                ),
                "per_paper": per_paper,
                "hand_check_edges": hand_check_edges,
            }
    finally:
        await engine.dispose()


async def _run_live_part_a(cfg: _LiveCheckConfig) -> dict[str, Any]:
    async_url = cfg.database_url
    if async_url.startswith("postgres://"):
        async_url = async_url.replace("postgres://", "postgresql+asyncpg://", 1)
    elif async_url.startswith("postgresql://"):
        async_url = async_url.replace("postgresql://", "postgresql+asyncpg://", 1)

    engine = create_async_engine(async_url)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    store = FilesystemSnapshotStore(root=cfg.snapshot_dir)
    secret_provider = MappingSecretProvider(configured_secret_map())

    try:
        async with tenant_session(factory, cfg.organization_id) as session:
            edge_rows = (
                await session.execute(
                    select(
                        WorkCitation.citing_work_id,
                        WorkCitation.cited_work_id,
                        WorkCitation.source_evidence_id,
                    )
                    .where(WorkCitation.organization_id == cfg.organization_id)
                    .order_by(WorkCitation.recorded_at.asc(), WorkCitation.id.asc())
                )
            ).all()
            rel_count = len(
                (
                    await session.execute(
                        select(WorkRelation.id).where(
                            WorkRelation.organization_id == cfg.organization_id
                        )
                    )
                )
                .scalars()
                .all()
            )
            doi_rows = (
                await session.execute(
                    select(WorkIdentifier.work_id, WorkIdentifier.value).where(
                        WorkIdentifier.organization_id == cfg.organization_id,
                        WorkIdentifier.scheme == "doi",
                    )
                )
            ).all()
            doi_by_work = {wid: str(val) for wid, val in doi_rows}

            by_citing: dict[UUID, list[tuple[UUID, str]]] = defaultdict(list)
            for citing_wid, cited_wid, ev_id in edge_rows:
                by_citing[citing_wid].append((cited_wid, str(ev_id)))

            acquisition = SourceAcquisitionService(
                boundary=None,
                store=store,
                artifacts=ArtifactRepository(session),
                evidence=EvidenceRepository(session),
                secret_provider=secret_provider,
                clock=lambda: datetime.now(UTC),
            )

            per_paper: list[dict[str, Any]] = []
            hand_check_edges: list[dict[str, Any]] = []
            # Select papers with the most stored edges first until >= min_papers and >= min_edges.
            ordered_papers = sorted(
                by_citing.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))
            )
            for citing_wid, targets in ordered_papers:
                if (
                    len(per_paper) >= cfg.min_papers
                    and len(hand_check_edges) >= cfg.min_edges
                ):
                    break
                citing_doi = doi_by_work.get(citing_wid, str(citing_wid))
                first_ev_id = targets[0][1]
                listed = len(targets)
                ev_row = (
                    await session.execute(
                        select(AgentEvidence).where(
                            AgentEvidence.evidence_id == first_ev_id,
                            AgentEvidence.organization_id == cfg.organization_id,
                        )
                    )
                ).scalar_one_or_none()
                if ev_row is not None:
                    try:
                        raw_text = await acquisition.read_excerpt(
                            evidence_from_row(ev_row),
                            organization_id=str(cfg.organization_id),
                        )
                        parsed = json.loads(raw_text)
                        if isinstance(parsed, dict):
                            listed = max(listed, _references_listed_from_record(parsed))
                    except (OSError, ValueError, TypeError, json.JSONDecodeError):
                        pass

                stored = len(targets)
                per_paper.append(
                    {
                        "citing_doi": citing_doi,
                        "source_evidence_id": first_ev_id,
                        "edges_stored": stored,
                        "references_listed": listed,
                        "coverage": round(stored / listed, 4) if listed else 0.0,
                    }
                )
                for cited_wid, ev_id in targets:
                    hand_check_edges.append(
                        {
                            "citing_doi": citing_doi,
                            "cited_doi": doi_by_work.get(cited_wid, str(cited_wid)),
                            "source_evidence_id": ev_id,
                            "publisher_url": (
                                f"https://doi.org/{citing_doi}"
                                if citing_wid in doi_by_work
                                else ""
                            ),
                            "verified": None,
                        }
                    )

            total_listed = sum(p["references_listed"] for p in per_paper)
            total_stored = len(hand_check_edges)
            return {
                "before": {"edges_stored": 0, "relations_stored": 0},
                "after": {
                    "edges_stored": len(edge_rows),
                    "relations_stored": rel_count,
                },
                "papers_sampled": len(per_paper),
                "edges_sampled": total_stored,
                "references_listed_total": total_listed,
                "overall_coverage": (
                    round(total_stored / total_listed, 4) if total_listed else 0.0
                ),
                "per_paper": per_paper,
                "hand_check_edges": hand_check_edges,
            }
    finally:
        await engine.dispose()


def _run_part_b(*, real_embedder: bool) -> tuple[dict[str, Any], str]:
    fixture = load_fixture()
    embedder = LocalSentenceTransformerEmbedder() if real_embedder else None
    result = evaluate_snowball_arms(fixture, embedder=embedder)
    table = format_snowball_table(
        result, min_human_cases=fixture["min_human_cases_for_claims"]
    )
    gate_met = (
        result.snowball_recall_after >= result.snowball_recall_l3 + 0.20
        and result.single_citer_clean_share_after == 1.0
        and result.negative_control_zero_added_share_after
        >= result.negative_control_zero_added_share_l3 - 1e-4
        and result.cross_run_recall_after >= result.cross_run_recall_l3 - 1e-4
        and result.upload_recall_after >= result.upload_recall_l3 - 1e-4
        and all(
            (result.snowball_arm.by_slice[s].recall_at_10 or 0.0)
            >= (result.l3_arm.by_slice[s].recall_at_10 or 0.0) - 1e-4
            for s in result.l3_arm.by_slice
            if result.l3_arm.by_slice[s].recall_at_10 is not None
        )
    )
    payload = {
        "embedder": result.embedder_label,
        "default_path_enabled": False,
        "cross_run_count": result.cross_run_count,
        "cross_run_recall_l3": result.cross_run_recall_l3,
        "cross_run_recall_after": result.cross_run_recall_after,
        "upload_count": result.upload_count,
        "upload_recall_l3": result.upload_recall_l3,
        "upload_recall_after": result.upload_recall_after,
        "snowball_count": result.snowball_count,
        "snowball_recall_l3": result.snowball_recall_l3,
        "snowball_recall_after": result.snowball_recall_after,
        "single_citer_control_count": result.single_citer_control_count,
        "single_citer_clean_share_l3": result.single_citer_clean_share_l3,
        "single_citer_clean_share_after": result.single_citer_clean_share_after,
        "negative_control_zero_added_share_l3": result.negative_control_zero_added_share_l3,
        "negative_control_zero_added_share_after": result.negative_control_zero_added_share_after,
        "snowball_candidates_added_total": result.snowball_candidates_added_total,
        "gate_met": gate_met,
    }
    return payload, table


def _score_hand_check(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    edges = data.get("part_a", {}).get("hand_check_edges", [])
    if not isinstance(edges, list) or not edges:
        sys.stderr.write("Error: hand-check file contains no hand_check_edges.\n")
        return 2

    per_paper_totals: dict[str, int] = defaultdict(int)
    per_paper_ok: dict[str, int] = defaultdict(int)
    unlabelled = 0
    total = 0
    correct = 0
    for index, edge in enumerate(edges):
        if not isinstance(edge, dict):
            continue
        verdict = edge.get("verified")
        if verdict is None:
            unlabelled += 1
            continue
        if not isinstance(verdict, bool):
            sys.stderr.write(
                f"Error: hand_check_edges[{index}].verified must be a JSON boolean "
                f"(true/false) or null, got {type(verdict).__name__}: {verdict!r}.\n"
            )
            return 2
        citing = str(edge.get("citing_doi") or "unknown")
        total += 1
        per_paper_totals[citing] += 1
        if verdict:
            correct += 1
            per_paper_ok[citing] += 1

    if total == 0:
        sys.stderr.write("Error: no labelled edges (verified: true|false) found.\n")
        return 2

    precision = correct / total
    low, high = wilson_interval_95(correct, total)
    papers = len(per_paper_totals)
    passed = papers >= 10 and total >= 200 and precision >= EDGE_PRECISION_THRESHOLD
    verdict_label = "PASS" if passed else "FAIL"

    lines = [
        "=== L4 Part A Hand-Check Score ===",
        f"Papers checked: {papers} (minimum 10)",
        f"Edges checked:  {correct}/{total} = {precision:.4f} "
        f"(Wilson 95% CI: {low:.3f} to {high:.3f}; unlabelled: {unlabelled})",
        f"Threshold:      >= {EDGE_PRECISION_THRESHOLD:.2f} (196/200) -> {verdict_label}",
        "Note: edges from one paper are not independent; treat the Wilson interval as a "
        "sample description and resample by paper for library-wide claims.",
        "",
        f"{'Citing DOI':<34} {'Correct':>8} {'Checked':>8} {'Precision':>10}",
    ]
    for citing in sorted(per_paper_totals):
        c_ok = per_paper_ok[citing]
        c_tot = per_paper_totals[citing]
        lines.append(f"{citing:<34} {c_ok:>8} {c_tot:>8} {c_ok / c_tot:>10.4f}")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0 if passed else 1


def _print_report(payload: dict[str, Any], part_b_table: str) -> None:
    part_a = payload["part_a"]
    lines = [
        f"=== L4 Citation Graph Evaluation ({payload['mode']}) ===",
        "",
        "Part A — Citation Graph Ingestion (Before vs After)",
        f"{'Stage':<10} {'Edges Stored':>14} {'Relations Stored':>18}",
        f"{'before':<10} {part_a['before']['edges_stored']:>14} {part_a['before']['relations_stored']:>18}",
        f"{'after':<10} {part_a['after']['edges_stored']:>14} {part_a['after']['relations_stored']:>18}",
        "",
        f"Sampled papers: {part_a['papers_sampled']} (min 10), "
        f"sampled edges: {part_a['edges_sampled']} (min 200), "
        f"overall coverage: {part_a['overall_coverage']:.4f} "
        f"({part_a['edges_sampled']}/{part_a['references_listed_total']})",
        f"{'Citing DOI':<34} {'Edges':>8} {'Listed':>8} {'Coverage':>10}",
    ]
    lines.extend(
        f"{row['citing_doi']:<34} {row['edges_stored']:>8} "
        f"{row['references_listed']:>8} {row['coverage']:>10.4f}"
        for row in part_a["per_paper"]
    )
    lines.extend(
        [
            "",
            "Part B — Citation Snowball in library.search (Before = L3 arm vs After = L3 + snowball; gated off by default)",
            part_b_table,
        ]
    )
    sys.stdout.write("\n".join(lines) + "\n")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Sample real Crossref citation edges from PostgreSQL (default: offline dry-run).",
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL"),
        help="PostgreSQL connection URL for --live mode.",
    )
    parser.add_argument(
        "--snapshot-dir",
        default=settings.SOURCE_SNAPSHOT_DIR,
        help="Snapshot directory backing Crossref evidence rows in --live mode.",
    )
    parser.add_argument(
        "--organization-id",
        default=None,
        help="Organization UUID to scope PostgreSQL RLS in --live mode.",
    )
    parser.add_argument("--min-papers", type=int, default=10)
    parser.add_argument("--min-edges", type=int, default=200)
    parser.add_argument(
        "--real-embedder",
        action="store_true",
        help="Run Part B gold gate with LocalSentenceTransformerEmbedder instead of offline stub.",
    )
    parser.add_argument(
        "--score-hand-check",
        type=Path,
        default=None,
        help="Score a completed owner hand-check JSON file (outside the repo).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write hand-check worksheet and summary JSON to a new path outside the repo.",
    )
    return parser.parse_args(argv)


def _build_live_config(args: argparse.Namespace) -> _LiveCheckConfig | str:
    if not args.database_url:
        return "Error: --live requires --database-url or DATABASE_URL in the environment.\n"
    if not args.organization_id:
        return "Error: --live requires --organization-id to scope PostgreSQL row-level security.\n"
    try:
        org_uuid = UUID(args.organization_id)
    except ValueError:
        return f"Error: invalid --organization-id UUID: {args.organization_id!r}\n"
    return _LiveCheckConfig(
        database_url=args.database_url,
        snapshot_dir=Path(args.snapshot_dir),
        organization_id=org_uuid,
        min_papers=args.min_papers,
        min_edges=args.min_edges,
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.score_hand_check is not None:
        return _score_hand_check(args.score_hand_check)

    if args.json_out is not None:
        try:
            _validate_json_out(args.json_out)
        except (ValueError, FileExistsError) as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return 2

    if args.live:
        cfg_or_err = _build_live_config(args)
        if isinstance(cfg_or_err, str):
            sys.stderr.write(cfg_or_err)
            return 2
        part_a = asyncio.run(_run_live_part_a(cfg_or_err))
        mode = "live"
    else:
        part_a = asyncio.run(
            _run_offline_part_a(min_papers=args.min_papers, min_edges=args.min_edges)
        )
        mode = "offline_dry_run"

    part_b, part_b_table = _run_part_b(real_embedder=args.real_embedder)
    payload = {"mode": mode, "part_a": part_a, "part_b": part_b}
    _print_report(payload, part_b_table)

    if args.json_out is not None:
        try:
            _write_output_safely(args.json_out, payload)
        except (ValueError, FileExistsError) as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return 2
    return 0 if part_b["gate_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
