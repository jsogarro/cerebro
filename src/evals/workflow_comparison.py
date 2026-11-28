"""Multi-worker workflow comparison harness with denominator and provenance honesty.

Compares the single-worker baseline (``research.single-worker``) against a trusted
test-only multi-worker catalogue variant on identical cases while holding model,
tool, source, and budget policies fixed. Every failure, timeout, and incomplete
trial remains in every denominator; unknown cost is never coerced to zero; and
``not_attempted`` evaluations are kept distinct from ``passed``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import statistics
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.workflow_catalog import DEFAULT_RESEARCH_WORKFLOW_ID
from src.api.services.workflow_launch_service import (
    BudgetHint,
    WorkflowLaunchRequest,
    WorkflowLaunchService,
)
from src.evals.cost_pilot import (
    DURATION_CONFIRMED,
    DURATION_RUNNER_WAIT,
    DURATION_UNKNOWN,
)
from src.middleware.tenant_context import TenantContext

COMPARISON_SCHEMA_VERSION = "1"
_VALID_OUTCOMES = frozenset(
    {"succeeded", "failed", "timed_out", "cancelled", "budget_exceeded"}
)
_INCOMPLETE_OUTCOMES = frozenset({"timed_out", "cancelled"})
_VALID_EVAL_STATUSES = frozenset(
    {"passed", "failed", "error", "abstained", "not_attempted"}
)
_VALID_DURATION_SOURCES = frozenset(
    {DURATION_CONFIRMED, DURATION_RUNNER_WAIT, DURATION_UNKNOWN}
)
_TIMEOUT_FAILURE_CODES = frozenset(
    {"DEADLINE_EXCEEDED", "TASK_TIMEOUT", "WORKER_TIMEOUT"}
)
_TERMINAL_EXECUTION_STATUSES = frozenset({"completed", "failed", "cancelled"})


class ComparisonError(ValueError):
    """Raised when comparison inputs or artifacts fail structural validation."""


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parse_decimal(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite decimal value")
    try:
        parsed = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a valid decimal value") from exc
    if not parsed.is_finite():
        raise ValueError(f"{name} must be finite")
    return parsed


def _parse_optional_decimal(value: Any, name: str) -> Decimal | None:
    return None if value is None else _parse_decimal(value, name)


def _parse_optional_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


@dataclass(frozen=True)
class ComparisonCase:
    """One benchmark case executed identically under both workflow arms."""

    case_id: str
    objective: str
    domain: str = "research"
    origin_id: str | None = None
    inputs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.case_id or not self.case_id.strip():
            raise ValueError("case_id must be non-empty")
        if not self.objective or not self.objective.strip():
            raise ValueError("objective must be non-empty")
        if not self.domain or not self.domain.strip():
            raise ValueError("domain must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "objective": self.objective,
            "domain": self.domain,
            "origin_id": self.origin_id,
            "inputs": dict(self.inputs),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComparisonCase:
        raw_inputs = data.get("inputs") or {}
        if not isinstance(raw_inputs, Mapping):
            raise ValueError("inputs must be a mapping")
        return cls(
            case_id=str(data["case_id"]),
            objective=str(data["objective"]),
            domain=str(data.get("domain", "research")),
            origin_id=None if data.get("origin_id") is None else str(data["origin_id"]),
            inputs=dict(raw_inputs),
        )


@dataclass(frozen=True)
class ComparisonPolicy:
    """Fixed execution policy held constant across baseline and candidate arms."""

    provider: str
    model: str
    max_cost_usd: Decimal
    max_total_tokens: int
    max_tool_invocations: int
    task_timeout_seconds: int
    tool_allowlist: tuple[str, ...] = ()
    source_digest: str | None = None
    fixture_mode: bool = True
    judge_enabled: bool = False

    def __post_init__(self) -> None:
        if not self.provider.strip() or not self.model.strip():
            raise ValueError("provider and model must be non-empty")
        if not self.max_cost_usd.is_finite() or self.max_cost_usd < 0:
            raise ValueError("max_cost_usd must be finite and non-negative")
        if self.max_total_tokens < 1:
            raise ValueError("max_total_tokens must be positive")
        if self.max_tool_invocations < 0:
            raise ValueError("max_tool_invocations must be non-negative")
        if self.task_timeout_seconds < 1:
            raise ValueError("task_timeout_seconds must be positive")
        if type(self.fixture_mode) is not bool or type(self.judge_enabled) is not bool:
            raise ValueError("fixture_mode and judge_enabled must be booleans")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "max_cost_usd": str(self.max_cost_usd),
            "max_total_tokens": self.max_total_tokens,
            "max_tool_invocations": self.max_tool_invocations,
            "task_timeout_seconds": self.task_timeout_seconds,
            "tool_allowlist": list(self.tool_allowlist),
            "source_digest": self.source_digest,
            "fixture_mode": self.fixture_mode,
            "judge_enabled": self.judge_enabled,
        }

    def policy_digest(self) -> str:
        return _canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComparisonPolicy:
        raw_tools = data.get("tool_allowlist", ())
        if not isinstance(raw_tools, (list, tuple)):
            raise ValueError("tool_allowlist must be a sequence")
        return cls(
            provider=str(data["provider"]),
            model=str(data["model"]),
            max_cost_usd=_parse_decimal(data["max_cost_usd"], "max_cost_usd"),
            max_total_tokens=int(data["max_total_tokens"]),
            max_tool_invocations=int(data["max_tool_invocations"]),
            task_timeout_seconds=int(data["task_timeout_seconds"]),
            tool_allowlist=tuple(str(item) for item in raw_tools),
            source_digest=(
                None
                if data.get("source_digest") is None
                else str(data["source_digest"])
            ),
            fixture_mode=bool(data["fixture_mode"]),
            judge_enabled=bool(data["judge_enabled"]),
        )


@dataclass(frozen=True)
class ComparisonTrial:
    """One case execution under one workflow variant with explicit provenance."""

    case_id: str
    workflow_id: str
    workflow_version: str
    outcome: str
    wall_seconds: float | None
    cost_usd: Decimal | None
    usage_complete: bool = True
    incomplete_usage_reason: str | None = None
    duration_source: str = DURATION_CONFIRMED
    evaluation_status: str = "not_attempted"
    claim_support_rate: float | None = None
    verifier_rounds: int = 0
    workers_used: int = 0
    run_id: str | None = None
    trial_id: str | None = None
    origin_id: str | None = None
    failure_code: str | None = None
    timeout_threshold_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("case_id must be non-empty")
        if not self.workflow_id.strip() or not self.workflow_version.strip():
            raise ValueError("workflow_id and workflow_version must be non-empty")
        if self.outcome not in _VALID_OUTCOMES:
            raise ValueError(f"unsupported outcome {self.outcome!r}")
        if self.evaluation_status not in _VALID_EVAL_STATUSES:
            raise ValueError(
                f"unsupported evaluation_status {self.evaluation_status!r}"
            )
        if self.duration_source not in _VALID_DURATION_SOURCES:
            raise ValueError(f"unsupported duration_source {self.duration_source!r}")
        if self.cost_usd is not None and (
            not self.cost_usd.is_finite() or self.cost_usd < 0
        ):
            raise ValueError("cost_usd must be finite and non-negative")
        if self.wall_seconds is not None and (
            not math.isfinite(self.wall_seconds) or self.wall_seconds < 0
        ):
            raise ValueError("wall_seconds must be finite and non-negative")
        if self.claim_support_rate is not None:
            if self.evaluation_status == "not_attempted":
                raise ValueError(
                    "claim_support_rate cannot be set when evaluation_status is not_attempted"
                )
            if (
                not math.isfinite(self.claim_support_rate)
                or not 0.0 <= self.claim_support_rate <= 1.0
            ):
                raise ValueError("claim_support_rate must be finite and within [0, 1]")
        if self.verifier_rounds < 0 or self.workers_used < 0:
            raise ValueError("verifier_rounds and workers_used must be non-negative")

        # Mirror RunSample honesty rules: unknown cost or unsettled outcomes
        # cannot be marked usage_complete and never pretend duration is confirmed.
        if (
            self.cost_usd is None or self.outcome in _INCOMPLETE_OUTCOMES
        ) and self.usage_complete:
            object.__setattr__(self, "usage_complete", False)
        if not self.usage_complete and self.incomplete_usage_reason is None:
            reason = (
                "cancelled_or_timed_out_unsettled"
                if self.outcome in _INCOMPLETE_OUTCOMES
                else "missing_ledger_usage"
            )
            object.__setattr__(self, "incomplete_usage_reason", reason)
        if self.wall_seconds is None and self.duration_source == DURATION_CONFIRMED:
            object.__setattr__(self, "duration_source", DURATION_UNKNOWN)
        elif (
            self.outcome in _INCOMPLETE_OUTCOMES
            and self.wall_seconds is not None
            and self.duration_source == DURATION_CONFIRMED
        ):
            object.__setattr__(self, "duration_source", DURATION_RUNNER_WAIT)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "workflow_id": self.workflow_id,
            "workflow_version": self.workflow_version,
            "outcome": self.outcome,
            "wall_seconds": self.wall_seconds,
            "cost_usd": None if self.cost_usd is None else str(self.cost_usd),
            "usage_complete": self.usage_complete,
            "incomplete_usage_reason": self.incomplete_usage_reason,
            "duration_source": self.duration_source,
            "evaluation_status": self.evaluation_status,
            "claim_support_rate": self.claim_support_rate,
            "verifier_rounds": self.verifier_rounds,
            "workers_used": self.workers_used,
            "run_id": self.run_id,
            "trial_id": self.trial_id,
            "origin_id": self.origin_id,
            "failure_code": self.failure_code,
            "timeout_threshold_seconds": self.timeout_threshold_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComparisonTrial:
        raw_cost = data.get("cost_usd")
        return cls(
            case_id=str(data["case_id"]),
            workflow_id=str(data["workflow_id"]),
            workflow_version=str(data["workflow_version"]),
            outcome=str(data["outcome"]),
            wall_seconds=_parse_optional_float(
                data.get("wall_seconds"), "wall_seconds"
            ),
            cost_usd=_parse_optional_decimal(raw_cost, "cost_usd"),
            usage_complete=bool(data.get("usage_complete", raw_cost is not None)),
            incomplete_usage_reason=(
                None
                if data.get("incomplete_usage_reason") is None
                else str(data["incomplete_usage_reason"])
            ),
            duration_source=str(data.get("duration_source", DURATION_CONFIRMED)),
            evaluation_status=str(data.get("evaluation_status", "not_attempted")),
            claim_support_rate=_parse_optional_float(
                data.get("claim_support_rate"), "claim_support_rate"
            ),
            verifier_rounds=int(data.get("verifier_rounds", 0)),
            workers_used=int(data.get("workers_used", 0)),
            run_id=None if data.get("run_id") is None else str(data["run_id"]),
            trial_id=None if data.get("trial_id") is None else str(data["trial_id"]),
            origin_id=None if data.get("origin_id") is None else str(data["origin_id"]),
            failure_code=(
                None if data.get("failure_code") is None else str(data["failure_code"])
            ),
            timeout_threshold_seconds=_parse_optional_float(
                data.get("timeout_threshold_seconds"), "timeout_threshold_seconds"
            ),
        )


@dataclass(frozen=True)
class ArmSummary:
    """Aggregate metrics for one workflow arm; every trial stays in denominators."""

    workflow_id: str
    workflow_version: str
    total_cases: int
    completed_cases: int
    failed_cases: int
    timed_out_cases: int
    cancelled_cases: int
    success_rate: float
    failure_rate: float
    timeout_rate: float
    evaluated_cases: int
    not_attempted_cases: int
    evaluation_passed_cases: int
    evaluation_pass_rate: float | None
    claim_support_rate: float | None
    complete_case_claim_support_rate: float | None
    usage_complete: bool
    usage_complete_cases: int
    missing_usage_cases: int
    mean_cost_usd: Decimal | None
    complete_case_mean_cost_usd: Decimal | None
    mean_wall_seconds: float | None
    missing_duration_cases: int
    unconfirmed_duration_cases: int
    verifier_rounds_mean: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "workflow_version": self.workflow_version,
            "total_cases": self.total_cases,
            "completed_cases": self.completed_cases,
            "failed_cases": self.failed_cases,
            "timed_out_cases": self.timed_out_cases,
            "cancelled_cases": self.cancelled_cases,
            "success_rate": self.success_rate,
            "failure_rate": self.failure_rate,
            "timeout_rate": self.timeout_rate,
            "evaluated_cases": self.evaluated_cases,
            "not_attempted_cases": self.not_attempted_cases,
            "evaluation_passed_cases": self.evaluation_passed_cases,
            "evaluation_pass_rate": self.evaluation_pass_rate,
            "claim_support_rate": self.claim_support_rate,
            "complete_case_claim_support_rate": self.complete_case_claim_support_rate,
            "usage_complete": self.usage_complete,
            "usage_complete_cases": self.usage_complete_cases,
            "missing_usage_cases": self.missing_usage_cases,
            "mean_cost_usd": (
                None if self.mean_cost_usd is None else str(self.mean_cost_usd)
            ),
            "complete_case_mean_cost_usd": (
                None
                if self.complete_case_mean_cost_usd is None
                else str(self.complete_case_mean_cost_usd)
            ),
            "mean_wall_seconds": self.mean_wall_seconds,
            "missing_duration_cases": self.missing_duration_cases,
            "unconfirmed_duration_cases": self.unconfirmed_duration_cases,
            "verifier_rounds_mean": self.verifier_rounds_mean,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArmSummary:
        return cls(
            workflow_id=str(data["workflow_id"]),
            workflow_version=str(data["workflow_version"]),
            total_cases=int(data["total_cases"]),
            completed_cases=int(data["completed_cases"]),
            failed_cases=int(data["failed_cases"]),
            timed_out_cases=int(data["timed_out_cases"]),
            cancelled_cases=int(data["cancelled_cases"]),
            success_rate=float(data["success_rate"]),
            failure_rate=float(data["failure_rate"]),
            timeout_rate=float(data["timeout_rate"]),
            evaluated_cases=int(data["evaluated_cases"]),
            not_attempted_cases=int(data["not_attempted_cases"]),
            evaluation_passed_cases=int(data["evaluation_passed_cases"]),
            evaluation_pass_rate=_parse_optional_float(
                data.get("evaluation_pass_rate"), "evaluation_pass_rate"
            ),
            claim_support_rate=_parse_optional_float(
                data.get("claim_support_rate"), "claim_support_rate"
            ),
            complete_case_claim_support_rate=_parse_optional_float(
                data.get("complete_case_claim_support_rate"),
                "complete_case_claim_support_rate",
            ),
            usage_complete=bool(data["usage_complete"]),
            usage_complete_cases=int(data["usage_complete_cases"]),
            missing_usage_cases=int(data["missing_usage_cases"]),
            mean_cost_usd=_parse_optional_decimal(
                data.get("mean_cost_usd"), "mean_cost_usd"
            ),
            complete_case_mean_cost_usd=_parse_optional_decimal(
                data.get("complete_case_mean_cost_usd"), "complete_case_mean_cost_usd"
            ),
            mean_wall_seconds=_parse_optional_float(
                data.get("mean_wall_seconds"), "mean_wall_seconds"
            ),
            missing_duration_cases=int(data["missing_duration_cases"]),
            unconfirmed_duration_cases=int(data["unconfirmed_duration_cases"]),
            verifier_rounds_mean=float(data["verifier_rounds_mean"]),
        )


@dataclass(frozen=True)
class ComparisonDeltas:
    """Candidate minus baseline deltas; None when either arm lacks data."""

    success_rate_delta: float
    failure_rate_delta: float
    timeout_rate_delta: float
    claim_support_rate_delta: float | None
    evaluation_pass_rate_delta: float | None
    mean_cost_usd_delta: Decimal | None
    mean_wall_seconds_delta: float | None
    verifier_rounds_mean_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "success_rate_delta": self.success_rate_delta,
            "failure_rate_delta": self.failure_rate_delta,
            "timeout_rate_delta": self.timeout_rate_delta,
            "claim_support_rate_delta": self.claim_support_rate_delta,
            "evaluation_pass_rate_delta": self.evaluation_pass_rate_delta,
            "mean_cost_usd_delta": (
                None
                if self.mean_cost_usd_delta is None
                else str(self.mean_cost_usd_delta)
            ),
            "mean_wall_seconds_delta": self.mean_wall_seconds_delta,
            "verifier_rounds_mean_delta": self.verifier_rounds_mean_delta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComparisonDeltas:
        return cls(
            success_rate_delta=float(data["success_rate_delta"]),
            failure_rate_delta=float(data["failure_rate_delta"]),
            timeout_rate_delta=float(data["timeout_rate_delta"]),
            claim_support_rate_delta=_parse_optional_float(
                data.get("claim_support_rate_delta"), "claim_support_rate_delta"
            ),
            evaluation_pass_rate_delta=_parse_optional_float(
                data.get("evaluation_pass_rate_delta"), "evaluation_pass_rate_delta"
            ),
            mean_cost_usd_delta=_parse_optional_decimal(
                data.get("mean_cost_usd_delta"), "mean_cost_usd_delta"
            ),
            mean_wall_seconds_delta=_parse_optional_float(
                data.get("mean_wall_seconds_delta"), "mean_wall_seconds_delta"
            ),
            verifier_rounds_mean_delta=float(data["verifier_rounds_mean_delta"]),
        )


@dataclass(frozen=True)
class WorkflowComparisonReport:
    """Deterministic paired comparison artifact between baseline and candidate."""

    schema_version: str
    baseline_workflow_id: str
    baseline_workflow_version: str
    candidate_workflow_id: str
    candidate_workflow_version: str
    policy: ComparisonPolicy
    policy_digest: str
    fixture_mode: bool
    judge_enabled: bool
    case_ids: tuple[str, ...]
    baseline: ArmSummary
    candidate: ArmSummary
    deltas: ComparisonDeltas
    provenance: Mapping[str, Any]
    baseline_trials: tuple[ComparisonTrial, ...]
    candidate_trials: tuple[ComparisonTrial, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "baseline_workflow_id": self.baseline_workflow_id,
            "baseline_workflow_version": self.baseline_workflow_version,
            "candidate_workflow_id": self.candidate_workflow_id,
            "candidate_workflow_version": self.candidate_workflow_version,
            "policy": self.policy.to_dict(),
            "policy_digest": self.policy_digest,
            "fixture_mode": self.fixture_mode,
            "judge_enabled": self.judge_enabled,
            "case_ids": list(self.case_ids),
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "deltas": self.deltas.to_dict(),
            "provenance": dict(self.provenance),
            "baseline_trials": [trial.to_dict() for trial in self.baseline_trials],
            "candidate_trials": [trial.to_dict() for trial in self.candidate_trials],
        }

    def report_digest(self) -> str:
        """Stable SHA-256 over the full canonical comparison report."""
        return _canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkflowComparisonReport:
        raw_case_ids = data.get("case_ids")
        raw_baseline_trials = data.get("baseline_trials")
        raw_candidate_trials = data.get("candidate_trials")
        raw_provenance = data.get("provenance")
        if (
            not isinstance(raw_case_ids, list)
            or not isinstance(raw_baseline_trials, list)
            or not isinstance(raw_candidate_trials, list)
            or not isinstance(raw_provenance, Mapping)
        ):
            raise ComparisonError(
                "comparison report has malformed top-level collections"
            )
        return cls(
            schema_version=str(data["schema_version"]),
            baseline_workflow_id=str(data["baseline_workflow_id"]),
            baseline_workflow_version=str(data["baseline_workflow_version"]),
            candidate_workflow_id=str(data["candidate_workflow_id"]),
            candidate_workflow_version=str(data["candidate_workflow_version"]),
            policy=ComparisonPolicy.from_dict(data["policy"]),
            policy_digest=str(data["policy_digest"]),
            fixture_mode=bool(data["fixture_mode"]),
            judge_enabled=bool(data["judge_enabled"]),
            case_ids=tuple(str(item) for item in raw_case_ids),
            baseline=ArmSummary.from_dict(data["baseline"]),
            candidate=ArmSummary.from_dict(data["candidate"]),
            deltas=ComparisonDeltas.from_dict(data["deltas"]),
            provenance=dict(raw_provenance),
            baseline_trials=tuple(
                ComparisonTrial.from_dict(item) for item in raw_baseline_trials
            ),
            candidate_trials=tuple(
                ComparisonTrial.from_dict(item) for item in raw_candidate_trials
            ),
        )


def summarize_arm(trials: Sequence[ComparisonTrial]) -> ArmSummary:
    """Aggregate one workflow arm, keeping every failure and timeout in denominators."""
    if not trials:
        raise ComparisonError("cannot summarize an empty trial list")

    workflow_ids = {t.workflow_id for t in trials}
    workflow_versions = {t.workflow_version for t in trials}
    if len(workflow_ids) != 1 or len(workflow_versions) != 1:
        raise ComparisonError("all trials in an arm must share workflow_id and version")

    total_cases = len(trials)
    completed_cases = sum(1 for t in trials if t.outcome == "succeeded")
    failed_cases = sum(1 for t in trials if t.outcome in {"failed", "budget_exceeded"})
    timed_out_cases = sum(1 for t in trials if t.outcome == "timed_out")
    cancelled_cases = sum(1 for t in trials if t.outcome == "cancelled")

    success_rate = completed_cases / total_cases
    failure_rate = (total_cases - completed_cases) / total_cases
    timeout_rate = timed_out_cases / total_cases

    evaluated_cases = sum(1 for t in trials if t.evaluation_status != "not_attempted")
    not_attempted_cases = total_cases - evaluated_cases
    evaluation_passed_cases = sum(1 for t in trials if t.evaluation_status == "passed")
    evaluation_pass_rate = (
        evaluation_passed_cases / total_cases if evaluated_cases > 0 else None
    )

    scored_support = [
        t.claim_support_rate for t in trials if t.claim_support_rate is not None
    ]
    claim_support_rate = (
        math.fsum(scored_support) / total_cases if scored_support else None
    )
    complete_case_claim_support_rate = (
        statistics.fmean(scored_support) if scored_support else None
    )

    priced_costs = [
        t.cost_usd for t in trials if t.usage_complete and t.cost_usd is not None
    ]
    usage_complete_cases = len(priced_costs)
    missing_usage_cases = total_cases - usage_complete_cases
    usage_complete = missing_usage_cases == 0
    complete_case_mean_cost_usd = (
        sum(priced_costs, Decimal(0)) / Decimal(usage_complete_cases)
        if usage_complete_cases > 0
        else None
    )
    # Never treat unknown or unsettled cost as zero; mean_cost_usd stays None
    # whenever any trial lacks complete usage.
    mean_cost_usd = complete_case_mean_cost_usd if usage_complete else None

    observed_walls = [t.wall_seconds for t in trials if t.wall_seconds is not None]
    missing_duration_cases = total_cases - len(observed_walls)
    unconfirmed_duration_cases = sum(
        1
        for t in trials
        if t.wall_seconds is None or t.duration_source != DURATION_CONFIRMED
    )
    mean_wall_seconds = statistics.fmean(observed_walls) if observed_walls else None
    verifier_rounds_mean = sum(t.verifier_rounds for t in trials) / total_cases

    return ArmSummary(
        workflow_id=trials[0].workflow_id,
        workflow_version=trials[0].workflow_version,
        total_cases=total_cases,
        completed_cases=completed_cases,
        failed_cases=failed_cases,
        timed_out_cases=timed_out_cases,
        cancelled_cases=cancelled_cases,
        success_rate=success_rate,
        failure_rate=failure_rate,
        timeout_rate=timeout_rate,
        evaluated_cases=evaluated_cases,
        not_attempted_cases=not_attempted_cases,
        evaluation_passed_cases=evaluation_passed_cases,
        evaluation_pass_rate=evaluation_pass_rate,
        claim_support_rate=claim_support_rate,
        complete_case_claim_support_rate=complete_case_claim_support_rate,
        usage_complete=usage_complete,
        usage_complete_cases=usage_complete_cases,
        missing_usage_cases=missing_usage_cases,
        mean_cost_usd=mean_cost_usd,
        complete_case_mean_cost_usd=complete_case_mean_cost_usd,
        mean_wall_seconds=mean_wall_seconds,
        missing_duration_cases=missing_duration_cases,
        unconfirmed_duration_cases=unconfirmed_duration_cases,
        verifier_rounds_mean=verifier_rounds_mean,
    )


def _subtract_optional_float(
    candidate: float | None, baseline: float | None
) -> float | None:
    if candidate is None or baseline is None:
        return None
    return candidate - baseline


def _subtract_optional_decimal(
    candidate: Decimal | None, baseline: Decimal | None
) -> Decimal | None:
    if candidate is None or baseline is None:
        return None
    return candidate - baseline


def build_comparison_report(
    *,
    baseline_trials: Sequence[ComparisonTrial],
    candidate_trials: Sequence[ComparisonTrial],
    policy: ComparisonPolicy,
    catalog_hash: str | None = None,
) -> WorkflowComparisonReport:
    """Validate paired trials and construct a deterministic comparison report."""
    if not baseline_trials or not candidate_trials:
        raise ComparisonError("baseline and candidate trials must be non-empty")

    baseline_ids = [t.case_id for t in baseline_trials]
    candidate_ids = [t.case_id for t in candidate_trials]
    if len(baseline_ids) != len(set(baseline_ids)) or len(candidate_ids) != len(
        set(candidate_ids)
    ):
        raise ComparisonError("case IDs must be unique within each arm")
    if set(baseline_ids) != set(candidate_ids):
        raise ComparisonError(
            "baseline and candidate arms must execute on identical case IDs"
        )

    ordered_case_ids = tuple(sorted(set(baseline_ids)))
    baseline_by_id = {t.case_id: t for t in baseline_trials}
    candidate_by_id = {t.case_id: t for t in candidate_trials}
    ordered_baseline = tuple(baseline_by_id[cid] for cid in ordered_case_ids)
    ordered_candidate = tuple(candidate_by_id[cid] for cid in ordered_case_ids)

    baseline_summary = summarize_arm(ordered_baseline)
    candidate_summary = summarize_arm(ordered_candidate)
    if (
        baseline_summary.workflow_id == candidate_summary.workflow_id
        and baseline_summary.workflow_version == candidate_summary.workflow_version
    ):
        raise ComparisonError(
            "baseline and candidate must name distinct workflow variants"
        )

    deltas = ComparisonDeltas(
        success_rate_delta=(
            candidate_summary.success_rate - baseline_summary.success_rate
        ),
        failure_rate_delta=(
            candidate_summary.failure_rate - baseline_summary.failure_rate
        ),
        timeout_rate_delta=(
            candidate_summary.timeout_rate - baseline_summary.timeout_rate
        ),
        claim_support_rate_delta=_subtract_optional_float(
            candidate_summary.claim_support_rate, baseline_summary.claim_support_rate
        ),
        evaluation_pass_rate_delta=_subtract_optional_float(
            candidate_summary.evaluation_pass_rate,
            baseline_summary.evaluation_pass_rate,
        ),
        mean_cost_usd_delta=_subtract_optional_decimal(
            candidate_summary.mean_cost_usd, baseline_summary.mean_cost_usd
        ),
        mean_wall_seconds_delta=_subtract_optional_float(
            candidate_summary.mean_wall_seconds, baseline_summary.mean_wall_seconds
        ),
        verifier_rounds_mean_delta=(
            candidate_summary.verifier_rounds_mean
            - baseline_summary.verifier_rounds_mean
        ),
    )
    digest = policy.policy_digest()
    provenance: dict[str, Any] = {
        "fixture_mode": policy.fixture_mode,
        "judge_enabled": policy.judge_enabled,
        "baseline_workflow_id": baseline_summary.workflow_id,
        "baseline_workflow_version": baseline_summary.workflow_version,
        "candidate_workflow_id": candidate_summary.workflow_id,
        "candidate_workflow_version": candidate_summary.workflow_version,
        "policy_digest": digest,
        "catalog_hash": catalog_hash,
    }
    return WorkflowComparisonReport(
        schema_version=COMPARISON_SCHEMA_VERSION,
        baseline_workflow_id=baseline_summary.workflow_id,
        baseline_workflow_version=baseline_summary.workflow_version,
        candidate_workflow_id=candidate_summary.workflow_id,
        candidate_workflow_version=candidate_summary.workflow_version,
        policy=policy,
        policy_digest=digest,
        fixture_mode=policy.fixture_mode,
        judge_enabled=policy.judge_enabled,
        case_ids=ordered_case_ids,
        baseline=baseline_summary,
        candidate=candidate_summary,
        deltas=deltas,
        provenance=provenance,
        baseline_trials=ordered_baseline,
        candidate_trials=ordered_candidate,
    )


TrialEvaluator = Callable[
    [ComparisonCase, Any],
    Awaitable[tuple[str, float | None]] | tuple[str, float | None],
]


def _classify_execution_outcome(status_value: str, failure_code: str | None) -> str:
    if status_value == "completed":
        return "succeeded"
    if status_value == "cancelled":
        return "cancelled"
    if failure_code == "BUDGET_EXCEEDED":
        return "budget_exceeded"
    if failure_code in _TIMEOUT_FAILURE_CODES:
        return "timed_out"
    return "failed"


def _extract_ledger_usage(
    execution_status: Any,
) -> tuple[Decimal | None, bool, str | None]:
    ledger = getattr(execution_status, "_budget_ledger", None)
    if ledger is None:
        return None, False, "missing_ledger_usage"
    payload = ledger.usage_payload()
    raw_cost = payload.get("cost_usd")
    if raw_cost is None:
        return None, False, "missing_ledger_usage"
    cost = _parse_decimal(raw_cost, "cost_usd")
    unknown_calls = int(payload.get("unknown_usage_calls", 0) or 0)
    if unknown_calls > 0:
        return cost, False, f"unknown_usage_calls={unknown_calls}"
    return cost, True, None


class WorkflowComparisonHarness:
    """Run paired baseline vs candidate workflow variants through WorkflowLaunchService."""

    def __init__(
        self,
        *,
        launch_service: WorkflowLaunchService,
        execution_service: DirectExecutionService,
        tenant_context: TenantContext,
        evaluator: TrialEvaluator | None = None,
        clock: Callable[[], float] = time.monotonic,
        poll_interval_seconds: float = 0.05,
        trial_timeout_seconds: float | None = None,
        cancel_wait_seconds: float = 2.0,
    ) -> None:
        self._launch_service = launch_service
        self._execution_service = execution_service
        self._tenant_context = tenant_context
        self._evaluator = evaluator
        self._clock = clock
        self._poll_interval_seconds = poll_interval_seconds
        self._trial_timeout_seconds = trial_timeout_seconds
        self._cancel_wait_seconds = cancel_wait_seconds

    async def _run_single_trial(
        self,
        *,
        case: ComparisonCase,
        workflow_id: str,
        workflow_version: str | None,
        policy: ComparisonPolicy,
        run_tag: str,
    ) -> ComparisonTrial:
        entry = self._launch_service.catalog.resolve(workflow_id, workflow_version)
        if entry is None:
            raise ComparisonError(
                f"workflow {workflow_id!r} (version={workflow_version!r}) is not in catalog"
            )
        resolved_version = entry.workflow.workflow_version
        timeout_threshold = (
            float(self._trial_timeout_seconds)
            if self._trial_timeout_seconds is not None
            else float(policy.task_timeout_seconds)
        )
        idempotency_key = (
            f"cmp:{run_tag}:{workflow_id}:{resolved_version}:{case.case_id}"
        )
        request = WorkflowLaunchRequest(
            workflow_id=workflow_id,
            workflow_version=resolved_version,
            objective=case.objective,
            inputs=dict(case.inputs),
            dry_run=policy.fixture_mode,
            budget=BudgetHint(
                max_cost_usd=policy.max_cost_usd,
                max_total_tokens=policy.max_total_tokens,
            ),
        )

        started_at = self._clock()
        launched = await self._launch_service.launch(
            request,
            tenant_context=self._tenant_context,
            idempotency_key=idempotency_key,
        )
        deadline = started_at + timeout_threshold
        while True:
            status = await self._execution_service.get_execution_status(
                launched.execution_id,
                organization_id=self._tenant_context.organization_id,
            )
            if status is not None and status.status in _TERMINAL_EXECUTION_STATUSES:
                wall_seconds = max(0.0, float(self._clock() - started_at))
                outcome = _classify_execution_outcome(
                    status.status, getattr(status, "failure_code", None)
                )
                cost_usd, usage_complete, incomplete_reason = _extract_ledger_usage(
                    status
                )
                if outcome in _INCOMPLETE_OUTCOMES:
                    cost_usd = None
                    usage_complete = False
                    incomplete_reason = "cancelled_or_timed_out_unsettled"
                eval_status = "not_attempted"
                claim_support: float | None = None
                if outcome == "succeeded" and self._evaluator is not None:
                    maybe_result = self._evaluator(case, status)
                    if isinstance(maybe_result, Awaitable):
                        eval_status, claim_support = await maybe_result
                    else:
                        eval_status, claim_support = maybe_result
                return ComparisonTrial(
                    case_id=case.case_id,
                    workflow_id=workflow_id,
                    workflow_version=resolved_version,
                    outcome=outcome,
                    wall_seconds=wall_seconds,
                    cost_usd=cost_usd,
                    usage_complete=usage_complete,
                    incomplete_usage_reason=incomplete_reason,
                    duration_source=(
                        DURATION_RUNNER_WAIT
                        if outcome in _INCOMPLETE_OUTCOMES
                        else DURATION_CONFIRMED
                    ),
                    evaluation_status=eval_status,
                    claim_support_rate=claim_support,
                    verifier_rounds=len(
                        getattr(status, "verification_rounds", ()) or ()
                    ),
                    workers_used=int(getattr(status, "workers_used", 0) or 0),
                    run_id=launched.run_id,
                    trial_id=f"{workflow_id}:{case.case_id}:{launched.run_id}",
                    origin_id=case.origin_id or case.case_id,
                    failure_code=getattr(status, "failure_code", None),
                    timeout_threshold_seconds=timeout_threshold,
                )
            if self._clock() >= deadline:
                cancel_confirmed = False
                try:
                    cancel_confirmed = bool(
                        await asyncio.wait_for(
                            self._execution_service.cancel_execution(
                                launched.execution_id
                            ),
                            timeout=self._cancel_wait_seconds,
                        )
                    )
                except TimeoutError:
                    cancel_confirmed = False
                # Cancel any in-process background task owned by this execution.
                bg_task = self._execution_service._workflow_tasks.get(
                    launched.execution_id
                )
                if bg_task is not None and not bg_task.done():
                    bg_task.cancel()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(
                            asyncio.gather(bg_task, return_exceptions=True),
                            timeout=self._cancel_wait_seconds,
                        )
                elapsed = max(0.0, float(self._clock() - started_at))
                reason = (
                    "timed_out_vendor_spend_unsettled"
                    if cancel_confirmed
                    else "timed_out_cancellation_unconfirmed"
                )
                return ComparisonTrial(
                    case_id=case.case_id,
                    workflow_id=workflow_id,
                    workflow_version=resolved_version,
                    outcome="timed_out",
                    wall_seconds=elapsed,
                    cost_usd=None,
                    usage_complete=False,
                    incomplete_usage_reason=reason,
                    duration_source=DURATION_RUNNER_WAIT,
                    evaluation_status="not_attempted",
                    claim_support_rate=None,
                    verifier_rounds=len(
                        getattr(status, "verification_rounds", ()) or ()
                    )
                    if status is not None
                    else 0,
                    workers_used=int(getattr(status, "workers_used", 0) or 0)
                    if status is not None
                    else 0,
                    run_id=launched.run_id,
                    trial_id=f"{workflow_id}:{case.case_id}:{launched.run_id}",
                    origin_id=case.origin_id or case.case_id,
                    failure_code="DEADLINE_EXCEEDED",
                    timeout_threshold_seconds=timeout_threshold,
                )
            await asyncio.sleep(self._poll_interval_seconds)

    async def compare(
        self,
        *,
        cases: Sequence[ComparisonCase],
        candidate_workflow_id: str,
        policy: ComparisonPolicy,
        baseline_workflow_id: str = DEFAULT_RESEARCH_WORKFLOW_ID,
        baseline_workflow_version: str | None = None,
        candidate_workflow_version: str | None = None,
    ) -> WorkflowComparisonReport:
        """Execute every case on both baseline and candidate under the same policy."""
        if not cases:
            raise ComparisonError("cases must be non-empty")
        case_ids = [case.case_id for case in cases]
        if len(case_ids) != len(set(case_ids)):
            raise ComparisonError("comparison cases must have unique case_ids")

        run_tag = policy.policy_digest()[:12]
        baseline_trials: list[ComparisonTrial] = []
        candidate_trials: list[ComparisonTrial] = []
        for case in cases:
            baseline_trials.append(
                await self._run_single_trial(
                    case=case,
                    workflow_id=baseline_workflow_id,
                    workflow_version=baseline_workflow_version,
                    policy=policy,
                    run_tag=run_tag,
                )
            )
            candidate_trials.append(
                await self._run_single_trial(
                    case=case,
                    workflow_id=candidate_workflow_id,
                    workflow_version=candidate_workflow_version,
                    policy=policy,
                    run_tag=run_tag,
                )
            )
        return build_comparison_report(
            baseline_trials=baseline_trials,
            candidate_trials=candidate_trials,
            policy=policy,
            catalog_hash=self._launch_service.catalog.catalog_hash,
        )
