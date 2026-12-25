#!/usr/bin/env python3
"""Evaluate R4 full-text passage selection against the N13+R1 abstract-only base.

Offline dry-run (default, no network or provider cost):
    CEREBRO_DISABLE_DOTENV=1 .venv/bin/python scripts/eval_r4_passage_selection.py

Live owner-run check (real academic search, arXiv PDF fetch, and catalog model,
bounded by a hard USD cost cap):
    .venv/bin/python scripts/eval_r4_passage_selection.py \\
        --live --max-cost-usd 1.00 --queries /path/to/queries.txt

Query file formats (``--queries``):
  - Plain text: one query per line (blank lines and ``#`` comments ignored).
  - JSON (``.json``): list of query strings or objects
    ``{"query": "...", "domains": ["..."], "max_sources": 10}``.

Exit codes:
  0: evaluation completed and met the R4 merge gate
  1: evaluation completed but missed the R4 merge gate
  2: invalid CLI arguments, missing cost cap/queries, or budget exceeded
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

from fpdf import FPDF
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
    _HardCappedEvalAgent,
    _load_queries,
    _write_output_safely,
)
from src.agents.integrations.mcp_integration import MCPIntegration  # noqa: E402
from src.agents.integrations.mcp_tool_specs import (  # noqa: E402
    TOOL_ACADEMIC_SEARCH,
    TOOL_FORMAT_CITATIONS,
    TOOL_SOURCE_FETCH,
)
from src.agents.literature_review_agent import (  # noqa: E402
    LiteratureAnalysisError,
    LiteratureReviewAgent,
    validate_literature_findings,
)
from src.agents.models import AgentTask  # noqa: E402
from src.agents.tools.durable_audit import SessionToolAuditStore  # noqa: E402
from src.agents.tools.mediation import (  # noqa: E402
    ToolCallIdentity,
    build_tool_boundary,
)
from src.core.acquisition.fetch_tool import (  # noqa: E402
    FetchedSource,
    SourceFetchInput,
)
from src.core.acquisition.search_evidence import SearchEvidenceRecorder  # noqa: E402
from src.core.acquisition.snapshots import FilesystemSnapshotStore  # noqa: E402
from src.core.budget import (  # noqa: E402
    BUDGET_LEDGER_CONTEXT_KEY,
    BudgetExceededError,
    BudgetLedger,
    estimate_prompt_tokens,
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
)
from src.core.contracts.capabilities import (  # noqa: E402
    CapabilityGrant,
    SensitivityClass,
)
from src.core.contracts.pinning import PinnedVersions  # noqa: E402
from src.core.contracts.trust import TrustClassification  # noqa: E402
from src.core.tools.outbound import (  # noqa: E402
    ACADEMIC_SEARCH_OUTBOUND_HOSTS,
    CITATION_OUTBOUND_HOSTS,
    SOURCE_FETCH_OUTBOUND_HOSTS,
)
from src.core.tools.spec import ToolCallContext  # noqa: E402
from src.models.db.base import Base  # noqa: E402
from src.repositories.capability_repository import CapabilityRepository  # noqa: E402
from src.repositories.run_lifecycle_repository import (  # noqa: E402
    RunLifecycleRepository,
)
from src.services.model_invocation import UsageCertainty  # noqa: E402
from src.services.prompts.agent_prompts import get_agent_prompt_pin  # noqa: E402

MAX_GROUNDED_RATE_DROP = 0.05


class _EvalLiteratureAgent(_HardCappedEvalAgent):
    """Capture provider-reported ``prompt_tokens`` from each model call."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.last_prompt_tokens: int | None = None

    async def _route_call(
        self,
        route: Any,
        request: Any,
        task: AgentTask | None,
        routing_decision: dict[str, Any],
    ) -> Any:
        result = await super()._route_call(route, request, task, routing_decision)
        prompt_tokens = getattr(result, "prompt_tokens", None)
        if (
            getattr(result, "usage_certainty", None) is UsageCertainty.REPORTED
            and isinstance(prompt_tokens, int)
            and not isinstance(prompt_tokens, bool)
            and prompt_tokens > 0
        ):
            self.last_prompt_tokens = prompt_tokens
        else:
            self.last_prompt_tokens = None
        return result


@dataclass(frozen=True, slots=True)
class ArmMetrics:
    sources_shown: int
    fulltext_sources: int
    passages_shown: int
    findings_returned: int
    findings_grounded: int
    input_tokens: int
    status: str
    reason: str | None
    input_tokens_estimated: bool = False

    @property
    def grounded_rate(self) -> float:
        if self.findings_returned == 0:
            return 0.0
        return self.findings_grounded / self.findings_returned


@dataclass(frozen=True, slots=True)
class PairedQueryResult:
    query: str
    fulltext_acquired: int
    before: ArmMetrics
    after: ArmMetrics


@dataclass(frozen=True, slots=True)
class EvalConfig:
    live: bool
    provider: str
    model: str
    ledger: BudgetLedger | None


def _make_stub_pdf(query: str, paper_idx: int) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=False)
    pdf.set_font("Helvetica", size=11)
    pages = [
        f"Page {page_num}. Background experimental logistics for study {paper_idx} "
        "covering hardware racks, calibration checklists, and archival notes."
        for page_num in range(1, 13)
    ]
    pages[3] = (
        f"Empirical section on page 4 reports {query} achieving a 19.4 percent "
        f"improvement across controlled benchmarks in study {paper_idx}."
    )
    pages[10] = (
        f"Ablation results on page 11 confirm {query} retains stability within "
        f"0.3 percent variance under distribution shift in study {paper_idx}."
    )
    for page in pages:
        pdf.add_page()
        pdf.multi_cell(0, 8, page)
    return bytes(pdf.output())


def _stub_arxiv_sources(spec: QuerySpec, query_idx: int) -> list[dict[str, Any]]:
    abstract_pad = (
        "This paper surveys methodological conventions, experimental laboratory "
        "setups, instrumentation checklists, and routine calibration schedules "
        "across participating academic research groups over multiple years. " * 2
    )
    return [
        {
            "id": f"24{(query_idx % 12) + 1:02d}.000{s_idx:02d}",
            "source": "arxiv",
            "title": f"{spec.query.title()} — Full-Text Study {s_idx}",
            "abstract": f"Study {s_idx} investigates {spec.query}. {abstract_pad}",
            "authors": [f"Researcher {s_idx}"],
            "year": 2024 - (s_idx % 3),
            "url": f"https://arxiv.org/abs/24{(query_idx % 12) + 1:02d}.000{s_idx:02d}",
            "doi": f"10.48550/arXiv.24{(query_idx % 12) + 1:02d}.000{s_idx:02d}",
            "relevance_score": round(0.95 - s_idx * 0.05, 2),
        }
        for s_idx in range(1, 4)
    ]


def _make_dry_run_model(query_idx: int) -> AsyncMock:
    async def _send(prompt: str, *_args: Any, **_kwargs: Any) -> tuple[str, float]:
        refs = _extract_shown_refs(prompt)
        findings = [
            {
                "finding": f"Primary empirical result A for dry-run query {query_idx}.",
                "refs": refs[:1],
            },
            {
                "finding": f"Secondary ablation result B for dry-run query {query_idx}.",
                "refs": refs[1:2] or refs[:1],
            },
        ]
        return (
            json.dumps(
                {
                    "literature_analysis": {
                        "key_findings": findings,
                        "research_gaps": ["Cross-domain replication remains open."],
                        "methodologies_used": ["Controlled benchmark evaluation"],
                        "quality_assessment": "Offline dry-run fixture.",
                    }
                }
            ),
            0.9,
        )

    return AsyncMock(side_effect=_send)


def _pinned_versions() -> PinnedVersions:
    pin = get_agent_prompt_pin("literature_review")
    if pin is None:
        raise RuntimeError("literature_review prompt pin is missing")
    return PinnedVersions(
        workflow_definition_id="wf-r4-eval",
        workflow_definition_version="1",
        routing_policy_id="rp-r4-eval",
        routing_policy_version="1",
        event_envelope_version="1",
        components=(pin,),
    )


def _eval_grants(run_id: str, task_id: str) -> list[CapabilityGrant]:
    now = datetime.now(UTC)
    return [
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
            grant_id=f"grant-fetch-{run_id}",
            run_id=run_id,
            task_id=task_id,
            tool_name=TOOL_SOURCE_FETCH,
            tool_versions=("1.0.0",),
            capability_scope=f"plan-issued:{TOOL_SOURCE_FETCH}",
            sensitivity=SensitivityClass.EXTERNAL_READ,
            max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
            allowed_hosts=SOURCE_FETCH_OUTBOUND_HOSTS,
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


@dataclass(frozen=True, slots=True)
class _EvalRunIds:
    org_id: uuid.UUID
    run_id: str
    task_id: str
    attempt_id: str


@dataclass(frozen=True, slots=True)
class _EvalEnv:
    ids: _EvalRunIds
    session_factory: async_sessionmaker[AsyncSession]
    grants: Sequence[CapabilityGrant]
    pins: PinnedVersions
    tmp_dir: Path


async def _seed_eval_run(
    session: AsyncSession,
    ids: _EvalRunIds,
    grants: Sequence[CapabilityGrant],
) -> None:
    now = datetime.now(UTC)
    run_repo = RunLifecycleRepository(session)
    await run_repo.create_run(
        Run(
            run_id=ids.run_id,
            tenant_id=str(ids.org_id),
            workflow_definition_id="wf-r4-eval",
            workflow_definition_version="1",
            routing_policy_id="rp-r4-eval",
            routing_policy_version="1",
            idempotency_key=f"idem-{ids.run_id}",
            requested_by="eval-r4",
            status=RunStatus.CREATED,
            created_at=now,
            updated_at=now,
        ),
        organization_id=ids.org_id,
    )
    await run_repo.create_task(
        Task(
            task_id=ids.task_id,
            run_id=ids.run_id,
            task_key="literature_review",
            task_type="research",
            objective="R4 passage-selection evaluation",
            idempotency_key=f"idem-{ids.task_id}",
            status=TaskStatus.PENDING,
            created_at=now,
            updated_at=now,
        ),
        organization_id=ids.org_id,
    )
    await run_repo.create_attempt(
        Attempt(
            attempt_id=ids.attempt_id,
            task_id=ids.task_id,
            ordinal=1,
            idempotency_key=f"idem-{ids.attempt_id}",
            status=AttemptStatus.CREATED,
            created_at=now,
            updated_at=now,
        ),
        run_id=ids.run_id,
        organization_id=ids.org_id,
    )
    cap_repo = CapabilityRepository(session)
    for grant in grants:
        await cap_repo.create_grant(grant, organization_id=ids.org_id)
    await session.commit()


def _resolve_arm_input_tokens(
    agent: LiteratureReviewAgent, fallback_tokens: int
) -> tuple[int, bool]:
    reported = getattr(agent, "last_prompt_tokens", None)
    if isinstance(reported, int) and not isinstance(reported, bool) and reported > 0:
        return reported, False
    return fallback_tokens, True


async def _run_arm(
    agent: LiteratureReviewAgent,
    *,
    task: AgentTask,
    academic_sources: dict[str, Any],
    selection: Any,
) -> ArmMetrics:
    diag = selection.diagnostics
    if hasattr(agent, "last_prompt_tokens"):
        agent.last_prompt_tokens = None
    try:
        analysis_dict, rendered_prompt = await agent._analyze_literature_with_prompt(
            task.input_data,
            academic_sources,
            task,
            selection=selection,
        )
    except LiteratureAnalysisError as exc:
        input_tokens, tokens_estimated = _resolve_arm_input_tokens(
            agent, diag.prompt_tokens_estimated
        )
        return ArmMetrics(
            sources_shown=diag.selected_count,
            fulltext_sources=diag.fulltext_sources,
            passages_shown=diag.passages_shown,
            findings_returned=0,
            findings_grounded=0,
            input_tokens=input_tokens,
            status="failed",
            reason=str(exc),
            input_tokens_estimated=tokens_estimated,
        )
    validated = validate_literature_findings(
        analysis_dict.get("key_findings"), selection
    )
    input_tokens, tokens_estimated = _resolve_arm_input_tokens(
        agent, estimate_prompt_tokens(rendered_prompt.text)
    )
    if not validated.key_findings:
        return ArmMetrics(
            sources_shown=diag.selected_count,
            fulltext_sources=diag.fulltext_sources,
            passages_shown=diag.passages_shown,
            findings_returned=validated.findings_total,
            findings_grounded=0,
            input_tokens=input_tokens,
            status="failed",
            reason="no_grounded_finding",
            input_tokens_estimated=tokens_estimated,
        )
    return ArmMetrics(
        sources_shown=diag.selected_count,
        fulltext_sources=diag.fulltext_sources,
        passages_shown=diag.passages_shown,
        findings_returned=validated.findings_total,
        findings_grounded=validated.findings_grounded,
        input_tokens=input_tokens,
        status="success",
        reason=None,
        input_tokens_estimated=tokens_estimated,
    )


async def _build_eval_agent(
    spec: QuerySpec,
    query_idx: int,
    config: EvalConfig,
    env: _EvalEnv,
) -> LiteratureReviewAgent:
    store = FilesystemSnapshotStore(root=env.tmp_dir / f"snaps-{env.ids.run_id}")
    audit_store = SessionToolAuditStore(env.session_factory)
    recorder = SearchEvidenceRecorder(session_factory=env.session_factory, store=store)

    if config.live:
        live_res = await _fetch_live_sources(spec)
        sources = list(live_res.get("sources") or [])
        fetcher = None
    else:
        sources = _stub_arxiv_sources(spec, query_idx)
        pdf_map = {
            s["id"]: _make_stub_pdf(spec.query, idx)
            for idx, s in enumerate(sources, start=1)
        }

        async def _stub_fetcher(
            req: SourceFetchInput, _ctx: ToolCallContext
        ) -> FetchedSource:
            arxiv_id = req.source_uri.rsplit("/", 1)[-1].removesuffix(".pdf")
            return FetchedSource(
                content=pdf_map[arxiv_id],
                media_type="application/pdf",
                final_uri=req.source_uri,
            )

        fetcher = _stub_fetcher

    search_client = AsyncMock()
    search_client.health_check.return_value = {"client": "healthy"}
    search_client.search_academic.return_value = {"success": True, "results": sources}
    search_client.format_citations.return_value = {"success": True, "citations": []}

    integration = MCPIntegration(
        mcp_client=search_client,
        enable_fallback=False,
        identity=ToolCallIdentity(
            run_id=env.ids.run_id,
            task_id=env.ids.task_id,
            attempt_id=env.ids.attempt_id,
            organization_id=str(env.ids.org_id),
        ),
        boundary=build_tool_boundary(audit_store=audit_store),
        grants=env.grants,
        evidence_recorder=recorder,
        source_recorder=recorder,
        snapshot_store=store,
        source_fetcher=fetcher,
        pinned_versions=env.pins,
    )
    agent = _EvalLiteratureAgent(config={"mcp_integration": integration})
    if not config.live:
        agent._send_with_routing = _make_dry_run_model(query_idx)
    return agent


async def _run_paired_query(
    spec: QuerySpec,
    query_idx: int,
    config: EvalConfig,
    tmp_dir: Path,
) -> PairedQueryResult:
    run_id = f"r4-eval-{query_idx}-{uuid.uuid4().hex[:8]}"
    ids = _EvalRunIds(
        org_id=uuid.uuid4(),
        run_id=run_id,
        task_id=f"task-{run_id}",
        attempt_id=f"att-{run_id}",
    )
    grants = _eval_grants(ids.run_id, ids.task_id)
    pins = _pinned_versions()

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_dir / f'{run_id}.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        session_factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )
        async with session_factory() as session:
            await _seed_eval_run(session, ids, grants)

        agent = await _build_eval_agent(
            spec,
            query_idx,
            config,
            _EvalEnv(
                ids=ids,
                session_factory=session_factory,
                grants=grants,
                pins=pins,
                tmp_dir=tmp_dir,
            ),
        )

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
            "run_id": ids.run_id,
            "task_id": ids.task_id,
            "attempt_id": ids.attempt_id,
            "organization_id": str(ids.org_id),
            PINNED_VERSIONS_CONTEXT_KEY: pins,
        }
        if config.ledger is not None:
            context[BUDGET_LEDGER_CONTEXT_KEY] = config.ledger

        task = AgentTask(
            id=ids.task_id,
            agent_type="literature_review",
            input_data=input_data,
            context=context,
        )
        academic_sources = await agent._search_academic_sources(input_data, task)
        if not academic_sources.get("sources"):
            empty = ArmMetrics(0, 0, 0, 0, 0, 0, "failed", "no_sources_retrieved")
            return PairedQueryResult(spec.query, 0, empty, empty)

        base_selection = agent._select_bounded_sources(
            input_data, academic_sources, task
        )
        full_text = await agent._fetch_full_text_sources(base_selection, task)
        acquired_count = sum(1 for rec in full_text if rec.get("status") == "acquired")

        before_metrics = await _run_arm(
            agent,
            task=task,
            academic_sources=academic_sources,
            selection=base_selection,
        )
        r4_selection = await agent._apply_full_text_passages(
            base_selection, full_text, spec.query, task
        )
        after_metrics = await _run_arm(
            agent,
            task=task,
            academic_sources=academic_sources,
            selection=r4_selection,
        )
        return PairedQueryResult(
            query=spec.query,
            fulltext_acquired=acquired_count,
            before=before_metrics,
            after=after_metrics,
        )
    finally:
        await engine.dispose()


def _evaluate_gate(
    results: Sequence[PairedQueryResult],
    *,
    live: bool,
) -> tuple[bool, dict[str, Any]]:
    no_sources_pairs = sum(
        1
        for r in results
        if r.before.reason == "no_sources_retrieved"
        or r.after.reason == "no_sources_retrieved"
    )
    evaluated = [
        r
        for r in results
        if r.before.reason != "no_sources_retrieved"
        and r.after.reason != "no_sources_retrieved"
    ]
    before_returned = sum(r.before.findings_returned for r in evaluated)
    before_grounded = sum(r.before.findings_grounded for r in evaluated)
    after_returned = sum(r.after.findings_returned for r in evaluated)
    after_grounded = sum(r.after.findings_grounded for r in evaluated)

    pooled_before = before_grounded / before_returned if before_returned else 0.0
    pooled_after = after_grounded / after_returned if after_returned else 0.0

    n = len(evaluated) or 1
    mean_tokens_before = sum(r.before.input_tokens for r in evaluated) / n
    mean_tokens_after = sum(r.after.input_tokens for r in evaluated) / n
    total_ft_acquired = sum(r.fulltext_acquired for r in evaluated)
    total_ft_shown = sum(r.after.fulltext_sources for r in evaluated)
    total_passages_shown = sum(r.after.passages_shown for r in evaluated)
    fulltext_pairs_shown = sum(1 for r in evaluated if r.after.fulltext_sources > 0)
    estimated_input_token_arms = sum(
        int(r.before.input_tokens_estimated) + int(r.after.input_tokens_estimated)
        for r in evaluated
    )

    enough_fulltext_pairs = (
        fulltext_pairs_shown >= MIN_LIVE_QUERIES if live else fulltext_pairs_shown > 0
    )
    passed = (
        enough_fulltext_pairs
        and after_returned > 0
        and pooled_after >= pooled_before - MAX_GROUNDED_RATE_DROP
        and mean_tokens_after <= mean_tokens_before
    )
    summary = {
        "mode": "live" if live else "offline_dry_run",
        "queries": len(results),
        "evaluated_pairs": len(evaluated),
        "no_sources_pairs": no_sources_pairs,
        "fulltext_pairs_shown": fulltext_pairs_shown,
        "fulltext_acquired": total_ft_acquired,
        "fulltext_sources_shown": total_ft_shown,
        "passages_shown": total_passages_shown,
        "before_findings_total": before_returned,
        "before_findings_grounded": before_grounded,
        "pooled_grounded_rate_before": pooled_before,
        "after_findings_total": after_returned,
        "after_findings_grounded": after_grounded,
        "pooled_grounded_rate_after": pooled_after,
        "mean_input_tokens_before": mean_tokens_before,
        "mean_input_tokens_after": mean_tokens_after,
        "estimated_input_token_arms": estimated_input_token_arms,
        "gate_passed": passed,
    }
    return passed, summary


def _fmt_arm_tokens(metrics: ArmMetrics) -> str:
    return (
        f"{metrics.input_tokens} (est.)"
        if metrics.input_tokens_estimated
        else str(metrics.input_tokens)
    )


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
        f"### R4 Passage Selection Evaluation — {mode_label}",
        "",
        "| # | Query | Full-text shown (passages) | Grounded rate (before / after) | Input tokens (before / after) | After status |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for idx, res in enumerate(results, start=1):
        status_cell = (
            f"{res.after.status} ({res.after.reason})"
            if res.after.reason
            else res.after.status
        )
        lines.append(
            f"| {idx} | {res.query} "
            f"| {res.after.fulltext_sources} ({res.after.passages_shown}) "
            f"| {res.before.grounded_rate:.2f} / {res.after.grounded_rate:.2f} "
            f"| {_fmt_arm_tokens(res.before)} / {_fmt_arm_tokens(res.after)} "
            f"| {status_cell} |"
        )
    min_pairs_label = f">= {MIN_LIVE_QUERIES}" if summary["mode"] == "live" else "> 0"
    est_arms = int(summary.get("estimated_input_token_arms", 0))
    est_suffix = f", estimated_token_arms={est_arms}" if est_arms else ""
    mean_tok_suffix = " mean (est.)" if est_arms else " mean"
    lines.extend(
        [
            f"| **Pooled** | **{summary['queries']} queries** "
            f"| **{summary['fulltext_sources_shown']} ({summary['passages_shown']})** "
            f"| **{summary['pooled_grounded_rate_before']:.3f} / {summary['pooled_grounded_rate_after']:.3f}** "
            f"| **{summary['mean_input_tokens_before']:.1f} / {summary['mean_input_tokens_after']:.1f}{mean_tok_suffix}** "
            f"| **{'PASS' if summary['gate_passed'] else 'FAIL'}** |",
            "",
            (
                f"Gate verdict: **{'PASS' if summary['gate_passed'] else 'FAIL'}** "
                f"(fulltext_pairs_shown={summary['fulltext_pairs_shown']} ({min_pairs_label}), "
                f"no_sources_pairs={summary['no_sources_pairs']}{est_suffix}, "
                f"grounded_rate_after >= grounded_rate_before - {MAX_GROUNDED_RATE_DROP:.2f}, "
                "mean_input_tokens_after <= mean_input_tokens_before"
                + (f", spent=${cost_usd:.4f}" if cost_usd is not None else "")
                + ")"
            ),
        ]
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    default_provider, default_model = _catalog_default_provider_and_model()
    parser = argparse.ArgumentParser(
        description="Run the R4 full-text passage selection paired before/after evaluation."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live academic search, arXiv PDF fetches, and model calls (requires --max-cost-usd and --queries).",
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


def _resolve_eval_temp_parent() -> Path:
    """Resolve the eval temp parent and refuse any directory inside the repository."""
    env_dir = (
        os.environ.get("TMPDIR") or os.environ.get("TEMP") or os.environ.get("TMP")
    )
    candidate = Path(env_dir) if env_dir else Path(tempfile.gettempdir())
    resolved = candidate.resolve()
    repo_root = PROJECT_ROOT.resolve()
    if resolved.is_relative_to(repo_root):
        raise ValueError(
            f"temporary directory {resolved} must be outside the repository ({repo_root})"
        )
    return resolved


async def _run_eval(args: argparse.Namespace) -> int:
    queries, err = _validate_args(args)
    if err is not None or queries is None:
        sys.stderr.write(f"{err}\n")
        return 2

    try:
        temp_parent = _resolve_eval_temp_parent()
    except ValueError as exc:
        sys.stderr.write(f"ERROR: invalid temporary directory: {exc}\n")
        return 2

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
        with tempfile.TemporaryDirectory(
            prefix="cerebro-r4-eval-", dir=temp_parent
        ) as tmp_root:
            tmp_path = Path(tmp_root)
            for idx, spec in enumerate(queries, start=1):
                results.append(await _run_paired_query(spec, idx, config, tmp_path))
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
