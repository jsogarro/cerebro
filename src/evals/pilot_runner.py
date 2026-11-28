"""Drive the agent cost pilot: one fresh authority per trial, bounded concurrency."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Protocol

import httpx
from sqlalchemy import func, select

from src.agents.integrations.mcp_tool_specs import TOOL_ACADEMIC_SEARCH
from src.api.services.execution_authority_resolver import (
    PersistedExecutionAuthorityResolver,
)
from src.core.contracts import ProviderModelRoute
from src.evals.cost_pilot import (
    DURATION_CONFIRMED,
    DURATION_RUNNER_WAIT,
    PilotError,
    RunSample,
)
from src.evals.trial_setup import build_trial_authority, trial_wall_seconds
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.session import tenant_session
from src.models.execution_authority import ExecutionAuthorityReference
from src.models.research_project import ResearchProject, ResearchQuery
from src.repositories.run_event_repository import RunEventRepository

OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
_OUTCOMES = {
    "run.succeeded": "succeeded",
    "run.failed": "failed",
    "run.budget_exceeded": "budget_exceeded",
    "run.cancelled": "cancelled",
}


@dataclass(frozen=True)
class PilotCase:
    case_id: str
    domain: str
    query: str
    origin_id: str | None = None


class _Service(Protocol):
    async def start_research_execution(
        self, project: ResearchProject, *args: Any, **kwargs: Any
    ) -> str: ...

    async def get_execution_status(
        self, execution_id: str, *, organization_id: str | None = None
    ) -> Any: ...

    async def cancel_execution(self, execution_id: str) -> bool: ...


ReadRun = Callable[[str, str], Awaitable[RunSample]]


def sample_from_events(
    events: Sequence[Any],
    *,
    domain: str,
    claims: int,
    case_id: str | None = None,
    origin_id: str | None = None,
    run_id: str | None = None,
    trial_id: str | None = None,
    repetition: int | None = None,
    seed: int | None = None,
    requested_model: str | None = None,
    timeout_threshold_seconds: float | None = None,
) -> RunSample:
    """One run's outcome, ledger cost and wall time from its event stream."""
    terminal = events[-1]
    outcome = _OUTCOMES.get(terminal.event_type)
    if outcome is None:
        raise ValueError(f"run ended on non-terminal event {terminal.event_type!r}")
    payload = terminal.payload or {}
    usage = payload.get("usage")
    raw_cost = usage.get("cost_usd") if isinstance(usage, dict) else None
    admitted = next(e for e in events if e.event_type == "run.admitted")
    wall_seconds = (terminal.occurred_at - admitted.occurred_at).total_seconds()
    actual_model = payload.get("actual_model") or payload.get("model")

    if outcome == "cancelled":
        usage_complete = False
        incomplete_reason: str | None = "cancelled_vendor_spend_unsettled"
        duration_source = DURATION_RUNNER_WAIT
    elif not isinstance(usage, dict) or raw_cost is None:
        usage_complete = False
        incomplete_reason = "missing_terminal_usage"
        duration_source = DURATION_CONFIRMED
    else:
        unknown_calls = int(usage.get("unknown_usage_calls", 0) or 0)
        usage_complete = unknown_calls == 0
        incomplete_reason = (
            f"unknown_usage_calls={unknown_calls}" if unknown_calls > 0 else None
        )
        duration_source = DURATION_CONFIRMED

    return RunSample(
        domain=domain,
        outcome=outcome,
        ledger_cost_usd=None if raw_cost is None else Decimal(str(raw_cost)),
        wall_seconds=wall_seconds,
        claims=claims,
        case_id=case_id,
        origin_id=origin_id,
        run_id=run_id,
        trial_id=trial_id,
        repetition=repetition,
        seed=seed,
        requested_model=requested_model,
        actual_model=None if actual_model is None else str(actual_model),
        timeout_threshold_seconds=timeout_threshold_seconds,
        duration_source=duration_source,
        usage_complete=usage_complete,
        incomplete_usage_reason=incomplete_reason,
    )


def database_run_reader(session_factory: Any, *, organization_id: str) -> ReadRun:
    """Read a finished run's events and claim rows from the evaluation database."""

    async def read(run_id: str, domain: str) -> RunSample:
        async with tenant_session(session_factory, organization_id) as session:
            events = await RunEventRepository(session).read_events_after(
                run_id, after_sequence=0, organization_id=organization_id
            )
            claims = await session.scalar(
                select(func.count())
                .select_from(AgentClaimSupport)
                .where(AgentClaimSupport.run_id == run_id)
            )
        return sample_from_events(
            events, domain=domain, claims=int(claims or 0), run_id=run_id
        )

    return read


async def run_pilot(
    *,
    service: _Service,
    resolver: PersistedExecutionAuthorityResolver,
    cases: Sequence[PilotCase],
    trials: int,
    concurrency: int,
    per_run_cap: Decimal,
    task_timeout_seconds: int,
    model_route: ProviderModelRoute,
    organization_id: str,
    read_run: ReadRun,
    poll_seconds: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    seed: int | None = None,
    cancel_wait_seconds: float = 5.0,
) -> list[RunSample]:
    """Run every case ``trials`` times; a run past its wall time is cancelled."""
    semaphore = asyncio.Semaphore(concurrency)
    threshold = float(trial_wall_seconds(task_timeout_seconds))

    async def one(case: PilotCase, repetition: int) -> RunSample:
        origin_id = case.origin_id or case.case_id
        async with semaphore:
            # Minted inside the semaphore: the deadline starts at mint.
            binding = build_trial_authority(
                domain=case.domain,
                organization_id=organization_id,
                resolver=resolver,
                per_run_cap=per_run_cap,
                task_timeout_seconds=task_timeout_seconds,
                model_route=model_route,
                tool_grants=(
                    (TOOL_ACADEMIC_SEARCH,) if case.domain == "research" else ()
                ),
            )
            run_id = binding.run.run_id
            trial_id = f"{case.case_id}:t{repetition}:{run_id}"
            started_at = clock()
            execution_id = await service.start_research_execution(
                ResearchProject(
                    title=case.case_id,
                    query=ResearchQuery(text=case.query, domains=[case.domain]),
                    user_id="evaluation-harness",
                ),
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding.authority_id,
                    authority_version=binding.authority_version,
                ),
                organization_id=organization_id,
            )
            deadline = started_at + threshold
            while True:
                status = await service.get_execution_status(
                    execution_id, organization_id=organization_id
                )
                if status is not None and status.status in _TERMINAL_STATUSES:
                    observed_elapsed = max(0.0, float(clock() - started_at))
                    sample = await read_run(run_id, case.domain)
                    effective_wall = (
                        sample.wall_seconds
                        if sample.wall_seconds is not None
                        else observed_elapsed
                    )
                    effective_source = (
                        DURATION_RUNNER_WAIT
                        if sample.wall_seconds is None or sample.outcome == "cancelled"
                        else sample.duration_source
                    )
                    return replace(
                        sample,
                        wall_seconds=effective_wall,
                        case_id=case.case_id,
                        origin_id=origin_id,
                        run_id=run_id,
                        trial_id=trial_id,
                        repetition=repetition,
                        seed=seed,
                        requested_model=model_route.model,
                        timeout_threshold_seconds=threshold,
                        duration_source=effective_source,
                    )
                if clock() >= deadline:
                    try:
                        cancel_confirmed = bool(
                            await asyncio.wait_for(
                                service.cancel_execution(execution_id),
                                timeout=cancel_wait_seconds,
                            )
                        )
                    except TimeoutError:
                        cancel_confirmed = False
                    elapsed = max(0.0, float(clock() - started_at))
                    reason = (
                        "timed_out_vendor_spend_unsettled"
                        if cancel_confirmed
                        else "timed_out_cancellation_unconfirmed"
                    )
                    return RunSample(
                        domain=case.domain,
                        outcome="timed_out",
                        ledger_cost_usd=None,
                        wall_seconds=elapsed,
                        claims=0,
                        case_id=case.case_id,
                        origin_id=origin_id,
                        run_id=run_id,
                        trial_id=trial_id,
                        repetition=repetition,
                        seed=seed,
                        requested_model=model_route.model,
                        actual_model=None,
                        timeout_threshold_seconds=threshold,
                        duration_source=DURATION_RUNNER_WAIT,
                        usage_complete=False,
                        incomplete_usage_reason=reason,
                    )
                await asyncio.sleep(poll_seconds)

    return list(
        await asyncio.gather(
            *(
                one(case, repetition)
                for case in cases
                for repetition in range(1, trials + 1)
            )
        )
    )


async def openrouter_key_usage(client: httpx.AsyncClient, api_key: str) -> Decimal:
    """All-time credits (USD) the key has used: ``data.usage``."""
    response = await client.get(
        OPENROUTER_KEY_URL, headers={"Authorization": f"Bearer {api_key}"}
    )
    response.raise_for_status()
    return Decimal(str(response.json()["data"]["usage"]))


async def settled_key_usage(
    client: httpx.AsyncClient,
    api_key: str,
    *,
    interval_seconds: float = 30.0,
    max_reads: int = 20,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Decimal:
    """Key usage once two reads ``interval_seconds`` apart agree."""
    previous = await openrouter_key_usage(client, api_key)
    for _ in range(max_reads):
        await sleep(interval_seconds)
        current = await openrouter_key_usage(client, api_key)
        if current == previous:
            return current
        previous = current
    raise PilotError("OpenRouter key usage did not settle")
