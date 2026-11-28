"""Deterministic promotion gate for multi-worker workflow catalogue variants.

Evaluates a paired :class:`WorkflowComparisonReport` against explicit sample
size, provenance, reliability, quality-benefit, cost, and latency criteria.
Never mutates the default production catalogue; promotion into a new immutable
catalogue requires an approved non-fixture decision backed by a verified report
digest.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from src.api.services.workflow_catalog import (
    PromotionRejectedError,
    promote_workflow_variant,
)
from src.evals.workflow_comparison import WorkflowComparisonReport

PROMOTION_DECISION_SCHEMA_VERSION = "1"
_EVIDENCE_CHECKS = frozenset(
    {
        "non_fixture_evidence",
        "policy_provenance",
        "min_sample_size",
        "usage_completeness",
        "evaluation_provenance",
    }
)


def _optional_decimal(value: Any, name: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a decimal value")
    try:
        parsed = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a valid decimal value") from exc
    if not parsed.is_finite():
        raise ValueError(f"{name} must be finite")
    return parsed


def _optional_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


@dataclass(frozen=True)
class WorkflowPromotionPolicy:
    """Explicit thresholds a candidate workflow must satisfy to earn promotion."""

    min_cases: int = 20
    require_non_fixture: bool = True
    require_usage_complete: bool = True
    require_complete_evaluation: bool = True
    max_failure_rate_increase: float = 0.0
    max_timeout_rate_increase: float = 0.0
    min_quality_improvement: float = 0.05
    max_cost_ratio: float | None = 2.0
    max_mean_cost_usd: Decimal | None = None
    max_cost_delta_usd: Decimal | None = None
    max_wall_seconds_ratio: float | None = 3.0
    max_mean_wall_seconds: float | None = None

    def __post_init__(self) -> None:
        if type(self.min_cases) is not int or self.min_cases < 1:
            raise ValueError("min_cases must be a positive integer")
        for flag_name, flag in (
            ("require_non_fixture", self.require_non_fixture),
            ("require_usage_complete", self.require_usage_complete),
            ("require_complete_evaluation", self.require_complete_evaluation),
        ):
            if type(flag) is not bool:
                raise ValueError(f"{flag_name} must be a boolean")
        for name, val in (
            ("max_failure_rate_increase", self.max_failure_rate_increase),
            ("max_timeout_rate_increase", self.max_timeout_rate_increase),
            ("min_quality_improvement", self.min_quality_improvement),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite")
        if self.max_failure_rate_increase < 0.0 or self.max_timeout_rate_increase < 0.0:
            raise ValueError("regression tolerances must be non-negative")
        if self.max_cost_ratio is not None and (
            not math.isfinite(self.max_cost_ratio) or self.max_cost_ratio <= 0.0
        ):
            raise ValueError("max_cost_ratio must be finite and positive")
        if self.max_wall_seconds_ratio is not None and (
            not math.isfinite(self.max_wall_seconds_ratio)
            or self.max_wall_seconds_ratio <= 0.0
        ):
            raise ValueError("max_wall_seconds_ratio must be finite and positive")
        if self.max_mean_cost_usd is not None and (
            not self.max_mean_cost_usd.is_finite() or self.max_mean_cost_usd < 0
        ):
            raise ValueError("max_mean_cost_usd must be finite and non-negative")
        if (
            self.max_cost_delta_usd is not None
            and not self.max_cost_delta_usd.is_finite()
        ):
            raise ValueError("max_cost_delta_usd must be finite")
        if self.max_mean_wall_seconds is not None and (
            not math.isfinite(self.max_mean_wall_seconds)
            or self.max_mean_wall_seconds <= 0.0
        ):
            raise ValueError("max_mean_wall_seconds must be finite and positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_cases": self.min_cases,
            "require_non_fixture": self.require_non_fixture,
            "require_usage_complete": self.require_usage_complete,
            "require_complete_evaluation": self.require_complete_evaluation,
            "max_failure_rate_increase": self.max_failure_rate_increase,
            "max_timeout_rate_increase": self.max_timeout_rate_increase,
            "min_quality_improvement": self.min_quality_improvement,
            "max_cost_ratio": self.max_cost_ratio,
            "max_mean_cost_usd": (
                None if self.max_mean_cost_usd is None else str(self.max_mean_cost_usd)
            ),
            "max_cost_delta_usd": (
                None
                if self.max_cost_delta_usd is None
                else str(self.max_cost_delta_usd)
            ),
            "max_wall_seconds_ratio": self.max_wall_seconds_ratio,
            "max_mean_wall_seconds": self.max_mean_wall_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkflowPromotionPolicy:
        return cls(
            min_cases=int(data.get("min_cases", 20)),
            require_non_fixture=bool(data.get("require_non_fixture", True)),
            require_usage_complete=bool(data.get("require_usage_complete", True)),
            require_complete_evaluation=bool(
                data.get("require_complete_evaluation", True)
            ),
            max_failure_rate_increase=float(data.get("max_failure_rate_increase", 0.0)),
            max_timeout_rate_increase=float(data.get("max_timeout_rate_increase", 0.0)),
            min_quality_improvement=float(data.get("min_quality_improvement", 0.05)),
            max_cost_ratio=_optional_float(
                data.get("max_cost_ratio", 2.0), "max_cost_ratio"
            ),
            max_mean_cost_usd=_optional_decimal(
                data.get("max_mean_cost_usd"), "max_mean_cost_usd"
            ),
            max_cost_delta_usd=_optional_decimal(
                data.get("max_cost_delta_usd"), "max_cost_delta_usd"
            ),
            max_wall_seconds_ratio=_optional_float(
                data.get("max_wall_seconds_ratio", 3.0), "max_wall_seconds_ratio"
            ),
            max_mean_wall_seconds=_optional_float(
                data.get("max_mean_wall_seconds"), "max_mean_wall_seconds"
            ),
        )


@dataclass(frozen=True)
class PromotionCheck:
    """Result of one deterministic gate check."""

    name: str
    passed: bool
    observed: Any
    threshold: Any
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "observed": self.observed,
            "threshold": self.threshold,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PromotionCheck:
        return cls(
            name=str(data["name"]),
            passed=bool(data["passed"]),
            observed=data.get("observed"),
            threshold=data.get("threshold"),
            reason=str(data["reason"]),
        )


@dataclass(frozen=True)
class WorkflowPromotionDecision:
    """Auditable promotion gate decision bound to a comparison report digest."""

    schema_version: str
    approved: bool
    status: str  # approved | rejected | insufficient_evidence
    baseline_workflow_id: str
    baseline_workflow_version: str
    candidate_workflow_id: str
    candidate_workflow_version: str
    comparison_report_digest: str
    policy_digest: str
    fixture_mode: bool
    judge_enabled: bool
    sample_size: int
    checks: tuple[PromotionCheck, ...]
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "approved": self.approved,
            "status": self.status,
            "baseline_workflow_id": self.baseline_workflow_id,
            "baseline_workflow_version": self.baseline_workflow_version,
            "candidate_workflow_id": self.candidate_workflow_id,
            "candidate_workflow_version": self.candidate_workflow_version,
            "comparison_report_digest": self.comparison_report_digest,
            "policy_digest": self.policy_digest,
            "fixture_mode": self.fixture_mode,
            "judge_enabled": self.judge_enabled,
            "sample_size": self.sample_size,
            "checks": [check.to_dict() for check in self.checks],
            "rejection_reasons": list(self.rejection_reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkflowPromotionDecision:
        raw_checks = data.get("checks", [])
        raw_reasons = data.get("rejection_reasons", [])
        if not isinstance(raw_checks, list) or not isinstance(raw_reasons, list):
            raise ValueError("checks and rejection_reasons must be lists")
        return cls(
            schema_version=str(data["schema_version"]),
            approved=bool(data["approved"]),
            status=str(data["status"]),
            baseline_workflow_id=str(data["baseline_workflow_id"]),
            baseline_workflow_version=str(data["baseline_workflow_version"]),
            candidate_workflow_id=str(data["candidate_workflow_id"]),
            candidate_workflow_version=str(data["candidate_workflow_version"]),
            comparison_report_digest=str(data["comparison_report_digest"]),
            policy_digest=str(data["policy_digest"]),
            fixture_mode=bool(data["fixture_mode"]),
            judge_enabled=bool(data["judge_enabled"]),
            sample_size=int(data["sample_size"]),
            checks=tuple(PromotionCheck.from_dict(item) for item in raw_checks),
            rejection_reasons=tuple(str(item) for item in raw_reasons),
        )


def _check_policy_provenance(report: WorkflowComparisonReport) -> PromotionCheck:
    expected_digest = report.policy.policy_digest()
    baseline_ids = {t.case_id for t in report.baseline_trials}
    candidate_ids = {t.case_id for t in report.candidate_trials}
    shared_ids = set(report.case_ids)
    issues: list[str] = []
    if report.policy_digest != expected_digest:
        issues.append("policy_digest_mismatch")
    if (
        report.baseline_workflow_id == report.candidate_workflow_id
        and report.baseline_workflow_version == report.candidate_workflow_version
    ):
        issues.append("identical_baseline_and_candidate")
    if (
        baseline_ids != shared_ids
        or candidate_ids != shared_ids
        or len(shared_ids) != report.baseline.total_cases
        or len(shared_ids) != report.candidate.total_cases
    ):
        issues.append("case_id_parity_mismatch")
    return PromotionCheck(
        name="policy_provenance",
        passed=not issues,
        observed=issues or "verified",
        threshold="identical_cases_and_policy_digest",
        reason=(
            "paired cases and fixed policy digest verified"
            if not issues
            else f"provenance check failed: {', '.join(issues)}"
        ),
    )


def _check_usage_completeness(
    report: WorkflowComparisonReport, policy: WorkflowPromotionPolicy
) -> PromotionCheck:
    missing_total = (
        report.baseline.missing_usage_cases
        + report.candidate.missing_usage_cases
        + report.baseline.missing_duration_cases
        + report.candidate.missing_duration_cases
    )
    complete = (
        report.baseline.usage_complete
        and report.candidate.usage_complete
        and missing_total == 0
    )
    passed = True if not policy.require_usage_complete else complete
    return PromotionCheck(
        name="usage_completeness",
        passed=passed,
        observed={
            "baseline_missing_usage": report.baseline.missing_usage_cases,
            "candidate_missing_usage": report.candidate.missing_usage_cases,
            "baseline_missing_duration": report.baseline.missing_duration_cases,
            "candidate_missing_duration": report.candidate.missing_duration_cases,
        },
        threshold="zero_missing_usage_and_duration",
        reason=(
            "all trials have complete usage and observed durations"
            if passed
            else "missing or unsettled usage/duration provenance blocks promotion"
        ),
    )


def _check_evaluation_provenance(
    report: WorkflowComparisonReport, policy: WorkflowPromotionPolicy
) -> tuple[PromotionCheck, float | None, str]:
    unlabelled_completed = sum(
        1
        for t in (*report.baseline_trials, *report.candidate_trials)
        if t.outcome == "succeeded" and t.evaluation_status == "not_attempted"
    )
    has_support = (
        report.baseline.claim_support_rate is not None
        and report.candidate.claim_support_rate is not None
    )
    has_pass_rate = (
        report.baseline.evaluation_pass_rate is not None
        and report.candidate.evaluation_pass_rate is not None
    )
    if has_support:
        assert report.candidate.claim_support_rate is not None
        assert report.baseline.claim_support_rate is not None
        metric_name = "claim_support_rate"
        quality_delta: float | None = (
            report.candidate.claim_support_rate - report.baseline.claim_support_rate
        )
    elif has_pass_rate:
        assert report.candidate.evaluation_pass_rate is not None
        assert report.baseline.evaluation_pass_rate is not None
        metric_name = "evaluation_pass_rate"
        quality_delta = (
            report.candidate.evaluation_pass_rate - report.baseline.evaluation_pass_rate
        )
    else:
        metric_name = "none"
        quality_delta = None

    passed = quality_delta is not None and (
        not policy.require_complete_evaluation or unlabelled_completed == 0
    )
    return (
        PromotionCheck(
            name="evaluation_provenance",
            passed=passed,
            observed={
                "metric": metric_name,
                "unlabelled_completed_trials": unlabelled_completed,
                "baseline_evaluated": report.baseline.evaluated_cases,
                "candidate_evaluated": report.candidate.evaluated_cases,
            },
            threshold="evaluated_quality_metric_with_zero_unlabelled_completions",
            reason=(
                f"measured {metric_name} available across all completed trials"
                if passed
                else "missing evaluation results or unlabelled completed trials"
            ),
        ),
        quality_delta,
        metric_name,
    )


def _check_cost_ceiling(
    report: WorkflowComparisonReport, policy: WorkflowPromotionPolicy
) -> PromotionCheck:
    has_budget_rule = (
        policy.max_cost_ratio is not None
        or policy.max_mean_cost_usd is not None
        or policy.max_cost_delta_usd is not None
    )
    if not has_budget_rule:
        return PromotionCheck(
            name="cost_budget_ceiling",
            passed=True,
            observed=None,
            threshold=None,
            reason="no cost ceiling configured",
        )
    base_cost = report.baseline.mean_cost_usd
    cand_cost = report.candidate.mean_cost_usd
    if base_cost is None or cand_cost is None:
        return PromotionCheck(
            name="cost_budget_ceiling",
            passed=False,
            observed={"baseline_mean_cost_usd": None, "candidate_mean_cost_usd": None},
            threshold="complete_measured_cost",
            reason="unknown mean cost cannot satisfy cost ceiling",
        )
    violations: list[str] = []
    if policy.max_mean_cost_usd is not None and cand_cost > policy.max_mean_cost_usd:
        violations.append(
            f"mean_cost {cand_cost} > max_mean_cost_usd {policy.max_mean_cost_usd}"
        )
    delta = cand_cost - base_cost
    if policy.max_cost_delta_usd is not None and delta > policy.max_cost_delta_usd:
        violations.append(
            f"cost_delta {delta} > max_cost_delta_usd {policy.max_cost_delta_usd}"
        )
    if policy.max_cost_ratio is not None:
        if base_cost == 0:
            if cand_cost > 0:
                violations.append("candidate incurred cost over zero-cost baseline")
        elif cand_cost > base_cost * Decimal(str(policy.max_cost_ratio)):
            violations.append(
                f"cost_ratio {float(cand_cost / base_cost):.3f} > {policy.max_cost_ratio}"
            )
    return PromotionCheck(
        name="cost_budget_ceiling",
        passed=not violations,
        observed={
            "baseline_mean_cost_usd": str(base_cost),
            "candidate_mean_cost_usd": str(cand_cost),
        },
        threshold={
            "max_cost_ratio": policy.max_cost_ratio,
            "max_mean_cost_usd": (
                None
                if policy.max_mean_cost_usd is None
                else str(policy.max_mean_cost_usd)
            ),
            "max_cost_delta_usd": (
                None
                if policy.max_cost_delta_usd is None
                else str(policy.max_cost_delta_usd)
            ),
        },
        reason=(
            "candidate cost within budget ceiling"
            if not violations
            else "; ".join(violations)
        ),
    )


def _check_latency_ceiling(
    report: WorkflowComparisonReport, policy: WorkflowPromotionPolicy
) -> PromotionCheck:
    has_latency_rule = (
        policy.max_wall_seconds_ratio is not None
        or policy.max_mean_wall_seconds is not None
    )
    if not has_latency_rule:
        return PromotionCheck(
            name="latency_budget_ceiling",
            passed=True,
            observed=None,
            threshold=None,
            reason="no latency ceiling configured",
        )
    base_wall = report.baseline.mean_wall_seconds
    cand_wall = report.candidate.mean_wall_seconds
    if base_wall is None or cand_wall is None:
        return PromotionCheck(
            name="latency_budget_ceiling",
            passed=False,
            observed={
                "baseline_mean_wall_seconds": base_wall,
                "candidate_mean_wall_seconds": cand_wall,
            },
            threshold="observed_wall_seconds",
            reason="missing wall duration cannot satisfy latency ceiling",
        )
    violations: list[str] = []
    if (
        policy.max_mean_wall_seconds is not None
        and cand_wall > policy.max_mean_wall_seconds
    ):
        violations.append(
            f"mean_wall_seconds {cand_wall:.3f} > {policy.max_mean_wall_seconds:.3f}"
        )
    if policy.max_wall_seconds_ratio is not None:
        if base_wall == 0.0:
            if cand_wall > 0.0:
                violations.append("candidate latency exceeded zero-latency baseline")
        elif cand_wall > base_wall * policy.max_wall_seconds_ratio:
            violations.append(
                f"wall_ratio {cand_wall / base_wall:.3f} > {policy.max_wall_seconds_ratio}"
            )
    return PromotionCheck(
        name="latency_budget_ceiling",
        passed=not violations,
        observed={
            "baseline_mean_wall_seconds": base_wall,
            "candidate_mean_wall_seconds": cand_wall,
        },
        threshold={
            "max_wall_seconds_ratio": policy.max_wall_seconds_ratio,
            "max_mean_wall_seconds": policy.max_mean_wall_seconds,
        },
        reason=(
            "candidate latency within budget ceiling"
            if not violations
            else "; ".join(violations)
        ),
    )


class WorkflowPromotionGate:
    """Deterministic gate evaluating whether a candidate variant earns promotion."""

    def __init__(self, policy: WorkflowPromotionPolicy | None = None) -> None:
        self._policy = policy or WorkflowPromotionPolicy()

    @property
    def policy(self) -> WorkflowPromotionPolicy:
        return self._policy

    def evaluate(
        self, comparison_report: WorkflowComparisonReport
    ) -> WorkflowPromotionDecision:
        policy = self._policy
        checks: list[PromotionCheck] = []

        non_fixture_passed = (
            True
            if not policy.require_non_fixture
            else not comparison_report.fixture_mode
        )
        checks.append(
            PromotionCheck(
                name="non_fixture_evidence",
                passed=non_fixture_passed,
                observed=comparison_report.fixture_mode,
                threshold=False,
                reason=(
                    "comparison used non-fixture execution evidence"
                    if non_fixture_passed
                    else "fixture-only comparison cannot authorize production promotion"
                ),
            )
        )
        checks.append(_check_policy_provenance(comparison_report))

        sample_size = min(
            comparison_report.baseline.total_cases,
            comparison_report.candidate.total_cases,
        )
        checks.append(
            PromotionCheck(
                name="min_sample_size",
                passed=sample_size >= policy.min_cases,
                observed=sample_size,
                threshold=policy.min_cases,
                reason=(
                    f"sample size {sample_size} meets minimum {policy.min_cases}"
                    if sample_size >= policy.min_cases
                    else f"sample size {sample_size} is below minimum {policy.min_cases}"
                ),
            )
        )
        checks.append(_check_usage_completeness(comparison_report, policy))

        eval_check, quality_delta, metric_name = _check_evaluation_provenance(
            comparison_report, policy
        )
        checks.append(eval_check)

        failure_delta = (
            comparison_report.candidate.failure_rate
            - comparison_report.baseline.failure_rate
        )
        checks.append(
            PromotionCheck(
                name="failure_rate_regression",
                passed=failure_delta <= policy.max_failure_rate_increase,
                observed=failure_delta,
                threshold=policy.max_failure_rate_increase,
                reason=(
                    f"failure rate delta {failure_delta:.4f} within tolerance {policy.max_failure_rate_increase:.4f}"
                    if failure_delta <= policy.max_failure_rate_increase
                    else f"failure rate regressed by {failure_delta:.4f} (max {policy.max_failure_rate_increase:.4f})"
                ),
            )
        )

        timeout_delta = (
            comparison_report.candidate.timeout_rate
            - comparison_report.baseline.timeout_rate
        )
        checks.append(
            PromotionCheck(
                name="timeout_rate_regression",
                passed=timeout_delta <= policy.max_timeout_rate_increase,
                observed=timeout_delta,
                threshold=policy.max_timeout_rate_increase,
                reason=(
                    f"timeout rate delta {timeout_delta:.4f} within tolerance {policy.max_timeout_rate_increase:.4f}"
                    if timeout_delta <= policy.max_timeout_rate_increase
                    else f"timeout rate regressed by {timeout_delta:.4f} (max {policy.max_timeout_rate_increase:.4f})"
                ),
            )
        )

        quality_passed = (
            quality_delta is not None
            and quality_delta >= policy.min_quality_improvement
        )
        checks.append(
            PromotionCheck(
                name="measured_quality_benefit",
                passed=quality_passed,
                observed=quality_delta,
                threshold=policy.min_quality_improvement,
                reason=(
                    f"{metric_name} improved by {quality_delta:.4f} (>= {policy.min_quality_improvement:.4f})"
                    if quality_passed and quality_delta is not None
                    else (
                        f"{metric_name} delta {quality_delta:.4f} is below required {policy.min_quality_improvement:.4f}"
                        if quality_delta is not None
                        else "no evaluated quality metric available to establish benefit"
                    )
                ),
            )
        )

        checks.append(_check_cost_ceiling(comparison_report, policy))
        checks.append(_check_latency_ceiling(comparison_report, policy))

        failed_checks = [check for check in checks if not check.passed]
        approved = not failed_checks
        if approved:
            status = "approved"
        elif any(check.name in _EVIDENCE_CHECKS for check in failed_checks):
            status = "insufficient_evidence"
        else:
            status = "rejected"

        rejection_reasons = tuple(
            f"{check.name}: {check.reason}" for check in failed_checks
        )
        return WorkflowPromotionDecision(
            schema_version=PROMOTION_DECISION_SCHEMA_VERSION,
            approved=approved,
            status=status,
            baseline_workflow_id=comparison_report.baseline_workflow_id,
            baseline_workflow_version=comparison_report.baseline_workflow_version,
            candidate_workflow_id=comparison_report.candidate_workflow_id,
            candidate_workflow_version=comparison_report.candidate_workflow_version,
            comparison_report_digest=comparison_report.report_digest(),
            policy_digest=comparison_report.policy_digest,
            fixture_mode=comparison_report.fixture_mode,
            judge_enabled=comparison_report.judge_enabled,
            sample_size=sample_size,
            checks=tuple(checks),
            rejection_reasons=rejection_reasons,
        )


def evaluate_promotion(
    comparison_report: WorkflowComparisonReport,
    *,
    policy: WorkflowPromotionPolicy | None = None,
) -> WorkflowPromotionDecision:
    """Evaluate a comparison report against ``policy`` with a fresh gate."""
    return WorkflowPromotionGate(policy).evaluate(comparison_report)


__all__ = [
    "PROMOTION_DECISION_SCHEMA_VERSION",
    "PromotionCheck",
    "PromotionRejectedError",
    "WorkflowPromotionDecision",
    "WorkflowPromotionGate",
    "WorkflowPromotionPolicy",
    "evaluate_promotion",
    "promote_workflow_variant",
]
