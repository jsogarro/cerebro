#!/usr/bin/env python3
"""Evaluate L3 library search in research runs (live_only vs live_plus_library).

Offline dry-run (default, no network or provider cost):
    CEREBRO_DISABLE_DOTENV=1 .venv/bin/python scripts/eval_l3_library_search.py

Live owner-run check (real academic search, local sentence-transformers embedder,
and catalog model, bounded by a hard USD cost cap):
    .venv/bin/python scripts/eval_l3_library_search.py \\
        --live --max-cost-usd 1.00 --queries /path/to/queries.txt

Query file formats (``--queries``):
  - Plain text: one query per line (blank lines and ``#`` comments ignored).
  - JSON (``.json``): list of query strings or objects
    ``{"query": "...", "domains": ["..."], "max_sources": 10}``.

Exit codes:
  0: evaluation completed and met the L3 merge gate
  1: evaluation completed but missed the L3 merge gate
  2: invalid CLI arguments, missing cost cap/queries, or budget exceeded
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Allow offline dry-runs under CEREBRO_DISABLE_DOTENV=1 without loading any .env.
if "--live" not in sys.argv:
    os.environ.setdefault("SECRET_KEY", "x" * 32)

from scripts.eval_r1_finding_grounding import (  # noqa: E402
    MIN_LIVE_QUERIES,
    QuerySpec,
    _catalog_default_provider_and_model,
    _extract_shown_refs,
    _fetch_live_sources,
    _load_queries,
    _write_output_safely,
)
from src.agents.integrations.mcp_integration import MCPIntegration  # noqa: E402
from src.agents.integrations.mcp_tool_specs import (  # noqa: E402
    TOOL_ACADEMIC_SEARCH,
    TOOL_FORMAT_CITATIONS,
    TOOL_LIBRARY_SEARCH,
)
from src.agents.literature_review_agent import LiteratureReviewAgent  # noqa: E402
from src.agents.models import AgentTask  # noqa: E402
from src.agents.tools.durable_audit import SessionToolAuditStore  # noqa: E402
from src.agents.tools.mediation import (  # noqa: E402
    ToolCallIdentity,
    build_tool_boundary,
)
from src.core.acquisition.library_evidence import LibraryEvidenceRecorder  # noqa: E402
from src.core.acquisition.resolution import locate  # noqa: E402
from src.core.acquisition.search_evidence import SearchEvidenceRecorder  # noqa: E402
from src.core.acquisition.search_result import source_text  # noqa: E402
from src.core.acquisition.service import SourceAcquisitionService  # noqa: E402
from src.core.acquisition.snapshots import FilesystemSnapshotStore  # noqa: E402
from src.core.acquisition.sources import SourceType  # noqa: E402
from src.core.budget import (  # noqa: E402
    BUDGET_LEDGER_CONTEXT_KEY,
    BudgetExceededError,
    BudgetLedger,
)
from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY  # noqa: E402
from src.core.contracts import (  # noqa: E402
    Attempt,
    AttemptStatus,
    ExecutionBudget,
    Run,
    RunStatus,
    Task,
    TaskStatus,
    ToolInvocation,
    ToolInvocationStatus,
)
from src.core.contracts.capabilities import (  # noqa: E402
    CapabilityDecision,
    CapabilityDecisionEffect,
    CapabilityGrant,
    SensitivityClass,
)
from src.core.contracts.pinning import PinnedVersions  # noqa: E402
from src.core.contracts.redaction import snapshot_digest  # noqa: E402
from src.core.contracts.trust import TrustClassification  # noqa: E402
from src.core.library.embedder import (  # noqa: E402
    DEFAULT_EMBEDDING_SPACE,
    EMBEDDING_DIMENSIONS,
    LocalSentenceTransformerEmbedder,
)
from src.core.library.search import SessionLibrarySearchBackend  # noqa: E402
from src.core.tools.outbound import (  # noqa: E402
    ACADEMIC_SEARCH_OUTBOUND_HOSTS,
    CITATION_OUTBOUND_HOSTS,
)
from src.core.tools.secrets import NullSecretProvider  # noqa: E402
from src.models.db.base import Base  # noqa: E402
from src.repositories.artifact_repository import ArtifactRepository  # noqa: E402
from src.repositories.capability_repository import CapabilityRepository  # noqa: E402
from src.repositories.evidence_repository import EvidenceRepository  # noqa: E402
from src.repositories.library_passage_repository import (  # noqa: E402
    LibraryPassageRepository,
    PublicPassageRecord,
)
from src.repositories.run_lifecycle_repository import (  # noqa: E402
    RunLifecycleRepository,
)
from src.services.prompts.agent_prompts import get_agent_prompt_pin  # noqa: E402

MAX_GROUNDED_RATE_DROP = 0.05


@dataclass(frozen=True, slots=True)
class ArmMetrics:
    sources_shown: int
    library_shown: int
    upload_passages_shown: int
    upload_verbatim_withheld: int
    tool_invocations: int
    findings_returned: int
    findings_grounded: int
    latency_s: float
    status: str
    reason: str | None

    @property
    def grounded_rate(self) -> float:
        if self.findings_returned == 0:
            return 0.0
        return self.findings_grounded / self.findings_returned


@dataclass(frozen=True, slots=True)
class PairedQueryResult:
    query: str
    live_only: ArmMetrics
    live_plus_library: ArmMetrics


@dataclass(frozen=True, slots=True)
class EvalConfig:
    live: bool
    provider: str
    model: str
    ledger: BudgetLedger | None


class _OfflineEvalEmbedder:
    """Deterministic unit-vector embedder used only in offline dry-run mode."""

    embedding_space = DEFAULT_EMBEDDING_SPACE

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vec = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
        return [list(vec) for _ in texts]


def _pinned_versions() -> PinnedVersions:
    pin = get_agent_prompt_pin("literature_review")
    if pin is None:
        raise RuntimeError("literature_review prompt pin is missing")
    return PinnedVersions(
        workflow_definition_id="wf-l3-eval",
        workflow_definition_version="1",
        routing_policy_id="rp-l3-eval",
        routing_policy_version="1",
        event_envelope_version="1",
        components=(pin,),
    )


def _eval_grants(
    run_id: str,
    task_id: str,
    *,
    include_library: bool,
) -> list[CapabilityGrant]:
    now = datetime.now(UTC)
    grants = [
        CapabilityGrant(
            grant_id=f"grant-search-{run_id}",
            run_id=run_id,
            task_id=task_id,
            tool_name=TOOL_ACADEMIC_SEARCH,
            tool_versions=("1.0.0",),
            capability_scope=f"plan-issued:{TOOL_ACADEMIC_SEARCH}",
            sensitivity=SensitivityClass.EXTERNAL_READ,
            max_input_trust=TrustClassification.USER_SUPPLIED,
            allowed_hosts=ACADEMIC_SEARCH_OUTBOUND_HOSTS,
            requires_approval=False,
            issued_at=now - timedelta(minutes=1),
            expires_at=now + timedelta(hours=1),
        ),
        CapabilityGrant(
            grant_id=f"grant-cite-{run_id}",
            run_id=run_id,
            task_id=task_id,
            tool_name=TOOL_FORMAT_CITATIONS,
            tool_versions=("1.0.0",),
            capability_scope=f"plan-issued:{TOOL_FORMAT_CITATIONS}",
            sensitivity=SensitivityClass.EXTERNAL_READ,
            max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
            allowed_hosts=CITATION_OUTBOUND_HOSTS,
            requires_approval=False,
            issued_at=now - timedelta(minutes=1),
            expires_at=now + timedelta(hours=1),
        ),
    ]
    if include_library:
        grants.append(
            CapabilityGrant(
                grant_id=f"grant-lib-{run_id}",
                run_id=run_id,
                task_id=task_id,
                tool_name=TOOL_LIBRARY_SEARCH,
                tool_versions=("1.0.0",),
                capability_scope=f"plan-issued:{TOOL_LIBRARY_SEARCH}",
                sensitivity=SensitivityClass.READ_ONLY,
                max_input_trust=TrustClassification.USER_SUPPLIED,
                allowed_hosts=(),
                requires_approval=False,
                issued_at=now - timedelta(minutes=1),
                expires_at=now + timedelta(hours=1),
            )
        )
    return grants


def _stub_live_sources(spec: QuerySpec, query_idx: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"24{(query_idx % 12) + 1:02d}.100{s_idx:02d}",
            "source": "arxiv",
            "title": f"{spec.query.title()} — Live Study {s_idx}",
            "abstract": (
                f"Live study {s_idx} evaluates {spec.query} across controlled "
                "experimental protocols with reproducible quantitative benchmarks."
            ),
            "authors": [f"Live Author {s_idx}"],
            "year": 2024,
            "url": f"https://arxiv.org/abs/24{(query_idx % 12) + 1:02d}.100{s_idx:02d}",
            "doi": f"10.48550/arXiv.24{(query_idx % 12) + 1:02d}.100{s_idx:02d}",
        }
        for s_idx in range(1, 3)
    ]


def _stub_library_seed_source(spec: QuerySpec, query_idx: int) -> dict[str, Any]:
    return {
        "id": f"23{(query_idx % 12) + 1:02d}.90001",
        "source": "semantic_scholar",
        "title": f"{spec.query.title()} — Prior Run Library Paper",
        "abstract": (
            f"Earlier archived research on {spec.query} established a key "
            "replication baseline across independent laboratory datasets."
        ),
        "authors": ["Prior Researcher"],
        "year": 2023,
        "url": f"https://example.org/library/q{query_idx}",
        "doi": f"10.1000/l3.prior.{query_idx}",
    }


def _make_dry_run_model(query_idx: int) -> AsyncMock:
    async def _send(prompt: str, *_args: Any, **_kwargs: Any) -> tuple[str, float]:
        refs = _extract_shown_refs(prompt)
        findings = [
            {
                "finding": f"Primary grounded finding A for query {query_idx}.",
                "refs": refs[:1],
            },
            {
                "finding": f"Secondary grounded finding B for query {query_idx}.",
                "refs": refs[1:2] or refs[:1],
            },
        ]
        return (
            json.dumps(
                {
                    "literature_analysis": {
                        "key_findings": findings,
                        "research_gaps": ["Cross-lab replication remains open."],
                        "methodologies_used": ["Controlled benchmark"],
                        "quality_assessment": "Offline dry-run fixture.",
                    }
                }
            ),
            0.9,
        )

    return AsyncMock(side_effect=_send)


async def _seed_run_rows(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    org_id: uuid.UUID,
    run_id: str,
    task_id: str,
    attempt_id: str,
    grants: Sequence[CapabilityGrant],
) -> None:
    now = datetime.now(UTC)
    async with session_factory() as session:
        run_repo = RunLifecycleRepository(session)
        await run_repo.create_run(
            Run(
                run_id=run_id,
                tenant_id=str(org_id),
                workflow_definition_id="wf-l3-eval",
                workflow_definition_version="1",
                routing_policy_id="rp-l3-eval",
                routing_policy_version="1",
                idempotency_key=f"idem-{run_id}",
                requested_by="eval-l3",
                status=RunStatus.RUNNING,
                created_at=now,
                started_at=now,
                updated_at=now,
            ),
            organization_id=org_id,
        )
        await run_repo.create_task(
            Task(
                task_id=task_id,
                run_id=run_id,
                task_key="literature_review",
                task_type="research",
                objective="L3 library search evaluation",
                idempotency_key=f"idem-{task_id}",
                status=TaskStatus.READY,
                created_at=now,
                updated_at=now,
            ),
            organization_id=org_id,
        )
        await run_repo.create_attempt(
            Attempt(
                attempt_id=attempt_id,
                task_id=task_id,
                ordinal=1,
                idempotency_key=f"idem-{attempt_id}",
                status=AttemptStatus.CREATED,
                created_at=now,
                updated_at=now,
            ),
            run_id=run_id,
            organization_id=org_id,
        )
        cap_repo = CapabilityRepository(session)
        for grant in grants:
            await cap_repo.create_grant(grant, organization_id=org_id)
        await session.commit()


async def _seed_library_from_source(
    session_factory: async_sessionmaker[AsyncSession],
    store: FilesystemSnapshotStore,
    *,
    org_id: uuid.UUID,
    seed_source: dict[str, Any],
    embedder: Any,
    seed_suffix: str,
) -> None:
    now = datetime.now(UTC)
    run_id = f"run-seed-{seed_suffix}"
    task_id = f"task-seed-{seed_suffix}"
    att_id = f"att-seed-{seed_suffix}"
    grants = _eval_grants(run_id, task_id, include_library=False)
    await _seed_run_rows(
        session_factory,
        org_id=org_id,
        run_id=run_id,
        task_id=task_id,
        attempt_id=att_id,
        grants=grants,
    )
    audit_store = SessionToolAuditStore(session_factory)
    inv = ToolInvocation(
        tool_invocation_id=f"inv-seed-{seed_suffix}",
        run_id=run_id,
        task_id=task_id,
        attempt_id=att_id,
        tool_name=TOOL_ACADEMIC_SEARCH,
        tool_version="1.0.0",
        status=ToolInvocationStatus.SUCCEEDED,
        capability_scope=f"plan-issued:{TOOL_ACADEMIC_SEARCH}",
        idempotency_key=f"idem-inv-seed-{seed_suffix}",
        input={"query": seed_source["title"]},
        input_trust=TrustClassification.USER_SUPPLIED,
        output={"sources": []},
        output_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        requested_at=now - timedelta(hours=2),
        completed_at=now - timedelta(hours=2),
    )
    await audit_store.persist(
        invocation=inv,
        events=(),
        organization_id=str(org_id),
        capability_decision=CapabilityDecision(
            effect=CapabilityDecisionEffect.ALLOW,
            request_fingerprint=snapshot_digest(f"seed:{seed_suffix}".encode()),
            grant_id=grants[0].grant_id,
            decided_at=now - timedelta(hours=2),
        ),
    )

    content_text = source_text(seed_source)
    content_bytes = content_text.encode("utf-8")
    digest = snapshot_digest(content_bytes)
    vec = embedder.embed([content_text])[0]
    bibliography = {
        "title": seed_source.get("title"),
        "authors": list(seed_source.get("authors") or ()),
        "year": seed_source.get("year"),
        "doi": seed_source.get("doi"),
        "provider": seed_source.get("source"),
        "provider_id": seed_source.get("id"),
        "url": seed_source.get("url"),
    }

    async with session_factory() as session:
        svc = SourceAcquisitionService(
            boundary=None,
            store=store,
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=NullSecretProvider(),
            clock=lambda: now - timedelta(hours=2),
        )
        await svc.record_retrieved_source(
            invocation=inv,
            organization_id=str(org_id),
            source_uri=str(seed_source["url"]),
            source_type=SourceType.SEARCH_RESULT,
            content=content_bytes,
            media_type="text/plain; charset=utf-8",
            metadata={"bibliography": bibliography},
        )
        repo = LibraryPassageRepository(session)
        await repo.upsert_public_passages(
            [
                PublicPassageRecord(
                    content_sha256=digest,
                    locator=locate("bytes", 0, len(content_bytes)),
                    passage_sha256=digest,
                    source_type="search_result",
                    embedding=vec,
                    embedding_space=embedder.embedding_space,
                    first_seen_run_id=run_id,
                )
            ],
            organization_id=org_id,
        )
        await session.commit()


async def _run_single_arm(
    *,
    spec: QuerySpec,
    query_idx: int,
    include_library: bool,
    live_sources: list[dict[str, Any]],
    session_factory: async_sessionmaker[AsyncSession],
    store: FilesystemSnapshotStore,
    org_id: uuid.UUID,
    embedder: Any,
    config: EvalConfig,
) -> ArmMetrics:
    arm_tag = "lib" if include_library else "live"
    run_id = f"l3-{arm_tag}-{query_idx}-{uuid.uuid4().hex[:8]}"
    task_id = f"task-{run_id}"
    att_id = f"att-{run_id}"
    grants = _eval_grants(run_id, task_id, include_library=include_library)
    await _seed_run_rows(
        session_factory,
        org_id=org_id,
        run_id=run_id,
        task_id=task_id,
        attempt_id=att_id,
        grants=grants,
    )

    search_client = AsyncMock()
    search_client.health_check.return_value = {"client": "healthy"}
    search_client.search_academic.return_value = {
        "success": True,
        "results": live_sources,
    }
    search_client.format_citations.return_value = {"success": True, "citations": []}

    audit_store = SessionToolAuditStore(session_factory)
    search_recorder = SearchEvidenceRecorder(
        session_factory=session_factory, store=store
    )
    library_backend = (
        SessionLibrarySearchBackend(
            session_factory=session_factory,
            organization_id=org_id,
            embedder=embedder,
        )
        if include_library
        else None
    )
    library_recorder = (
        LibraryEvidenceRecorder(session_factory=session_factory, store=store)
        if include_library
        else None
    )

    arm_ledger = BudgetLedger(
        ExecutionBudget(
            max_cost_usd=(
                config.ledger.budget.max_cost_usd
                if config.ledger is not None
                else Decimal("1.00")
            ),
            max_total_tokens=200_000,
            max_tool_invocations=10,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=120,
        )
    )
    pins = _pinned_versions()
    integration = MCPIntegration(
        mcp_client=search_client,
        enable_fallback=False,
        identity=ToolCallIdentity(
            run_id=run_id,
            task_id=task_id,
            attempt_id=att_id,
            organization_id=str(org_id),
        ),
        boundary=build_tool_boundary(audit_store=audit_store),
        grants=grants,
        evidence_recorder=search_recorder,
        source_recorder=search_recorder,
        library_backend=library_backend,
        library_recorder=library_recorder,
        budget=arm_ledger,
        pinned_versions=pins,
    )
    allowlist = [TOOL_ACADEMIC_SEARCH, TOOL_FORMAT_CITATIONS]
    if include_library:
        allowlist.append(TOOL_LIBRARY_SEARCH)

    agent = LiteratureReviewAgent(
        config={"mcp_integration": integration, "tool_allowlist": allowlist}
    )
    if not config.live:
        agent._send_with_routing = _make_dry_run_model(query_idx)

    input_data: dict[str, Any] = {
        "query": spec.query,
        "domains": list(spec.domains),
        "max_sources": spec.max_sources,
    }
    if config.live:
        input_data["provider_model_policy"] = {
            "primary": {"provider": config.provider, "model": config.model},
            "fallback_mode": "fail_closed",
            "fallbacks": [],
            "provider_allowlist": [config.provider],
            "model_allowlist": [config.model],
        }

    context: dict[str, Any] = {
        "run_id": run_id,
        "task_id": task_id,
        "attempt_id": att_id,
        "organization_id": str(org_id),
        PINNED_VERSIONS_CONTEXT_KEY: pins,
        BUDGET_LEDGER_CONTEXT_KEY: (
            config.ledger if config.ledger is not None else arm_ledger
        ),
    }
    task = AgentTask(
        id=task_id,
        agent_type="literature_review",
        input_data=input_data,
        context=context,
    )

    t0 = time.perf_counter()
    result = await agent.execute(task)
    elapsed = time.perf_counter() - t0

    out = result.output if isinstance(result.output, dict) else {}
    diag = out.get("selection_diagnostics") or {}
    return ArmMetrics(
        sources_shown=int(diag.get("selected_count") or 0),
        library_shown=int(diag.get("library_shown") or 0),
        upload_passages_shown=int(diag.get("upload_passages_shown") or 0),
        upload_verbatim_withheld=int(diag.get("upload_verbatim_withheld") or 0),
        tool_invocations=arm_ledger.tool_invocations,
        findings_returned=int(diag.get("findings_total") or 0),
        findings_grounded=int(diag.get("findings_grounded") or 0),
        latency_s=elapsed,
        status=result.status,
        reason=out.get("reason") or out.get("error_code"),
    )


async def _run_paired_query(
    spec: QuerySpec,
    query_idx: int,
    config: EvalConfig,
    tmp_dir: Path,
    embedder: Any,
) -> PairedQueryResult:
    org_id = uuid.uuid4()
    db_path = tmp_dir / f"l3-eval-{query_idx}-{uuid.uuid4().hex[:8]}.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    store = FilesystemSnapshotStore(root=tmp_dir / f"snaps-{query_idx}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        session_factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )

        if config.live:
            live_res = await _fetch_live_sources(spec)
            live_sources = list(live_res.get("sources") or ())
            # Seed the library with the top retrieved live source as prior-run evidence.
            seed_sources = live_sources[:2]
        else:
            live_sources = _stub_live_sources(spec, query_idx)
            seed_sources = [_stub_library_seed_source(spec, query_idx)]

        for s_idx, seed_src in enumerate(seed_sources):
            if seed_src.get("abstract") and (seed_src.get("url") or seed_src.get("doi")):
                await _seed_library_from_source(
                    session_factory,
                    store,
                    org_id=org_id,
                    seed_source=seed_src,
                    embedder=embedder,
                    seed_suffix=f"{query_idx}-{s_idx}",
                )

        before = await _run_single_arm(
            spec=spec,
            query_idx=query_idx,
            include_library=False,
            live_sources=live_sources,
            session_factory=session_factory,
            store=store,
            org_id=org_id,
            embedder=embedder,
            config=config,
        )
        after = await _run_single_arm(
            spec=spec,
            query_idx=query_idx,
            include_library=True,
            live_sources=live_sources,
            session_factory=session_factory,
            store=store,
            org_id=org_id,
            embedder=embedder,
            config=config,
        )
        return PairedQueryResult(
            query=spec.query,
            live_only=before,
            live_plus_library=after,
        )
    finally:
        await engine.dispose()


def _evaluate_gate(
    results: Sequence[PairedQueryResult],
    *,
    live: bool,
) -> tuple[bool, dict[str, Any]]:
    before_ret = sum(r.live_only.findings_returned for r in results)
    before_gnd = sum(r.live_only.findings_grounded for r in results)
    after_ret = sum(r.live_plus_library.findings_returned for r in results)
    after_gnd = sum(r.live_plus_library.findings_grounded for r in results)

    pooled_before = before_gnd / before_ret if before_ret else 0.0
    pooled_after = after_gnd / after_ret if after_ret else 0.0

    n = len(results) or 1
    lib_shown = sum(r.live_plus_library.library_shown for r in results)
    up_shown = sum(r.live_plus_library.upload_passages_shown for r in results)
    up_withheld = sum(r.live_plus_library.upload_verbatim_withheld for r in results)
    mean_inv_before = sum(r.live_only.tool_invocations for r in results) / n
    mean_inv_after = sum(r.live_plus_library.tool_invocations for r in results) / n
    mean_lat_delta = (
        sum(r.live_plus_library.latency_s - r.live_only.latency_s for r in results) / n
    )

    enough_queries = (len(results) >= MIN_LIVE_QUERIES) if live else True
    passed = (
        enough_queries
        and after_ret > 0
        and lib_shown > 0
        and pooled_after >= pooled_before - MAX_GROUNDED_RATE_DROP
    )
    summary = {
        "mode": "live" if live else "offline_dry_run",
        "queries": len(results),
        "library_sources_shown": lib_shown,
        "upload_passages_shown": up_shown,
        "upload_verbatim_withheld": up_withheld,
        "before_findings_total": before_ret,
        "before_findings_grounded": before_gnd,
        "pooled_grounded_rate_before": pooled_before,
        "after_findings_total": after_ret,
        "after_findings_grounded": after_gnd,
        "pooled_grounded_rate_after": pooled_after,
        "mean_tool_invocations_before": mean_inv_before,
        "mean_tool_invocations_after": mean_inv_after,
        "mean_latency_delta_s": mean_lat_delta,
        "gate_passed": passed,
    }
    return passed, summary


def _format_table(
    results: Sequence[PairedQueryResult],
    summary: dict[str, Any],
    *,
    provider: str,
    model: str,
    cost_usd: Decimal | None,
) -> str:
    mode_label = (
        f"LIVE ({provider}/{model})"
        if summary["mode"] == "live"
        else "OFFLINE DRY-RUN (deterministic stub)"
    )
    lines = [
        f"### L3 Library Search Evaluation — {mode_label}",
        "",
        "| # | Query | live_only grounded | live_plus_library grounded | Lib shown | Tool calls (live / +lib) | Latency delta (s) | Status |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for idx, res in enumerate(results, start=1):
        delta_s = res.live_plus_library.latency_s - res.live_only.latency_s
        status_cell = (
            f"{res.live_plus_library.status} ({res.live_plus_library.reason})"
            if res.live_plus_library.reason
            else res.live_plus_library.status
        )
        lines.append(
            f"| {idx} | {res.query} "
            f"| {res.live_only.grounded_rate:.2f} "
            f"| {res.live_plus_library.grounded_rate:.2f} "
            f"| {res.live_plus_library.library_shown} "
            f"| {res.live_only.tool_invocations} / {res.live_plus_library.tool_invocations} "
            f"| {delta_s:+.3f} "
            f"| {status_cell} |"
        )
    lines.extend(
        [
            f"| **Pooled** | **{summary['queries']} queries** "
            f"| **{summary['pooled_grounded_rate_before']:.3f}** "
            f"| **{summary['pooled_grounded_rate_after']:.3f}** "
            f"| **{summary['library_sources_shown']}** "
            f"| **{summary['mean_tool_invocations_before']:.1f} / {summary['mean_tool_invocations_after']:.1f}** "
            f"| **{summary['mean_latency_delta_s']:+.3f}** "
            f"| **{'PASS' if summary['gate_passed'] else 'FAIL'}** |",
            "",
            (
                f"Gate verdict: **{'PASS' if summary['gate_passed'] else 'FAIL'}** "
                f"(thresholds: grounded_rate_after >= grounded_rate_before - {MAX_GROUNDED_RATE_DROP:.2f}, "
                f"library_sources_shown > 0, upload_verbatim_withheld={summary['upload_verbatim_withheld']}"
                + (f", spent=${cost_usd:.4f}" if cost_usd is not None else "")
                + ")"
            ),
        ]
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    default_provider, default_model = _catalog_default_provider_and_model()
    parser = argparse.ArgumentParser(
        description="Run the L3 library search paired live_only vs live_plus_library evaluation."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live academic search, local embedder, and model calls (requires --max-cost-usd and --queries).",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Hard USD spend cap across both arms (required with --live).",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=None,
        help="Path to query list (.txt one per line or .json list). At least 10 required with --live.",
    )
    parser.add_argument(
        "--max-sources",
        type=int,
        default=10,
        help="Maximum sources requested per query (default: 10).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=default_provider,
        help=f"Provider name (default from workflow catalog: {default_provider}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=default_model,
        help=f"Model name (default: {default_model}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional new JSON output path outside the repository (mode 0600).",
    )
    return parser


def _validate_args(
    args: argparse.Namespace,
) -> tuple[list[QuerySpec] | None, str | None]:
    if args.live and (args.max_cost_usd is None or args.max_cost_usd <= 0):
        return None, "ERROR: --live requires a positive --max-cost-usd cap."
    if args.live and args.queries is None:
        return None, "ERROR: --live requires --queries <path> with at least 10 queries."
    try:
        queries = _load_queries(args.queries, default_max_sources=args.max_sources)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, f"ERROR: failed to load queries: {exc}"
    if args.live and len(queries) < MIN_LIVE_QUERIES:
        return (
            None,
            f"ERROR: --live requires at least {MIN_LIVE_QUERIES} queries (got {len(queries)}).",
        )
    return queries, None


async def _run_eval(args: argparse.Namespace) -> int:
    queries, err = _validate_args(args)
    if err is not None or queries is None:
        sys.stderr.write(f"{err}\n")
        return 2

    embedder: Any = (
        LocalSentenceTransformerEmbedder() if args.live else _OfflineEvalEmbedder()
    )
    ledger = (
        BudgetLedger(
            ExecutionBudget(
                max_cost_usd=Decimal(str(args.max_cost_usd)),
                max_total_tokens=1_000_000,
                max_tool_invocations=max(100, len(queries) * 8),
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=120,
            )
        )
        if args.live
        else None
    )
    config = EvalConfig(
        live=args.live,
        provider=args.provider,
        model=args.model,
        ledger=ledger,
    )

    results: list[PairedQueryResult] = []
    try:
        with tempfile.TemporaryDirectory(prefix="cerebro-l3-eval-") as tmp_root:
            tmp_path = Path(tmp_root)
            for idx, spec in enumerate(queries, start=1):
                results.append(
                    await _run_paired_query(spec, idx, config, tmp_path, embedder)
                )
    except BudgetExceededError as exc:
        sys.stderr.write(f"ERROR: spend cap reached before completion: {exc}\n")
        return 2

    passed, summary = _evaluate_gate(results, live=args.live)
    spent = ledger.cost_used if ledger is not None else None
    table = _format_table(
        results,
        summary,
        provider=args.provider,
        model=args.model,
        cost_usd=spent,
    )
    sys.stdout.write(f"{table}\n")

    if args.output is not None:
        try:
            _write_output_safely(
                args.output,
                {
                    "summary": summary,
                    "provider": args.provider,
                    "model": args.model,
                    "cost_usd": str(spent) if spent is not None else None,
                    "queries": [asdict(r) for r in results],
                },
            )
        except (OSError, ValueError) as exc:
            sys.stderr.write(f"ERROR: invalid --output path: {exc}\n")
            return 2

    return 0 if passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return asyncio.run(_run_eval(args))


if __name__ == "__main__":
    raise SystemExit(main())
