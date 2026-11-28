"""Deterministic promotion gate for multi-worker workflow catalogue variants.

Evaluates a paired :class:`WorkflowComparisonReport` against explicit sample
size, non-fixture and calibrated-evaluation provenance, reliability, paired
quality-benefit uncertainty, cost, and latency criteria. Never mutates the
default production catalogue.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from src.evals.workflow_comparison import (
    WorkflowComparisonReport,
    summarize_arm,
)

PROMOTION_DECISION_SCHEMA_VERSION = "1"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_EVIDENCE_CHECKS = frozenset(
    {
        "non_fixture_evidence",
        "calibrated_evaluation_provenance",
        "policy_provenance",
        "min_sample_size",
        "usage_completeness",
        "evaluation_provenance",
    }
)


def _strict_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    if not all(type(key) is str for key in value):
        raise ValueError(f"{name} keys must be strings")
    return value


def _strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _strict_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _strict_float(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _strict_str(value: Any, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _strict_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError(f"{name} must be a string or null")
    return value


def _optional_decimal(value: Any, name: str) -> Decimal | None:
    if value is None:
        return None
    if type(value) is bool or type(value) not in (str, int, Decimal):
        raise ValueError(f"{name} must be a decimal string or integer")
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a valid decimal value") from exc
    if not parsed.is_finite():
        raise ValueError(f"{name} must be finite")
    return parsed


def _optional_float(value: Any, name: str) -> float | None:
    return None if value is None else _strict_float(value, name)


def paired_bootstrap_delta_ci(
    deltas: Sequence[float],
    *,
    seed: int = 42,
    resamples: int = 2000,
) -> tuple[float, float]:
    """Seeded 95% percentile bootstrap interval over paired per-case deltas."""
    if not deltas:
        raise ValueError("paired deltas must be non-empty")
    n = len(deltas)
    rng = random.Random(seed)
    means = sorted(math.fsum(rng.choices(deltas, k=n)) / n for _ in range(resamples))
    low = means[int(0.025 * (resamples - 1))]
    high = means[int(0.975 * (resamples - 1))]
    return low, high


@dataclass(frozen=True)
class WorkflowPromotionPolicy:
    """Explicit thresholds a candidate workflow must satisfy to earn promotion."""

    min_cases: int = 20
    require_non_fixture: bool = True
    require_calibrated_evaluation: bool = True
    require_usage_complete: bool = True
    require_complete_evaluation: bool = True
    max_failure_rate_increase: float = 0.0
    max_timeout_rate_increase: float = 0.0
    min_quality_improvement: float = 0.05
    min_quality_ci_lower: float = 0.0
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 42
    max_cost_ratio: float | None = 2.0
    max_mean_cost_usd: Decimal | None = None
    max_cost_delta_usd: Decimal | None = None
    max_wall_seconds_ratio: float | None = 3.0
    max_mean_wall_seconds: float | None = None

    def __post_init__(self) -> None:
        if type(self.min_cases) is not int or self.min_cases < 1:
            raise ValueError("min_cases must be a positive integer")
        if type(self.bootstrap_resamples) is not int or self.bootstrap_resamples < 100:
            raise ValueError("bootstrap_resamples must be an integer >= 100")
        if type(self.bootstrap_seed) is not int:
            raise ValueError("bootstrap_seed must be an integer")
        for flag_name, flag in (
            ("require_non_fixture", self.require_non_fixture),
            ("require_calibrated_evaluation", self.require_calibrated_evaluation),
            ("require_usage_complete", self.require_usage_complete),
            ("require_complete_evaluation", self.require_complete_evaluation),
        ):
            _strict_bool(flag, flag_name)
        for name, val in (
            ("max_failure_rate_increase", self.max_failure_rate_increase),
            ("max_timeout_rate_increase", self.max_timeout_rate_increase),
            ("min_quality_improvement", self.min_quality_improvement),
            ("min_quality_ci_lower", self.min_quality_ci_lower),
        ):
            _strict_float(val, name)
        if self.max_failure_rate_increase < 0.0 or self.max_timeout_rate_increase < 0.0:
            raise ValueError("regression tolerances must be non-negative")
        if self.max_cost_ratio is not None and (
            _strict_float(self.max_cost_ratio, "max_cost_ratio") <= 0.0
        ):
            raise ValueError("max_cost_ratio must be finite and positive")
        if self.max_wall_seconds_ratio is not None and (
            _strict_float(self.max_wall_seconds_ratio, "max_wall_seconds_ratio") <= 0.0
        ):
            raise ValueError("max_wall_seconds_ratio must be finite and positive")
        if self.max_mean_cost_usd is not None and (
            not isinstance(self.max_mean_cost_usd, Decimal)
            or not self.max_mean_cost_usd.is_finite()
            or self.max_mean_cost_usd < 0
        ):
            raise ValueError("max_mean_cost_usd must be finite and non-negative")
        if self.max_cost_delta_usd is not None and (
            not isinstance(self.max_cost_delta_usd, Decimal)
            or not self.max_cost_delta_usd.is_finite()
        ):
            raise ValueError("max_cost_delta_usd must be finite")
        if self.max_mean_wall_seconds is not None and (
            _strict_float(self.max_mean_wall_seconds, "max_mean_wall_seconds") <= 0.0
        ):
            raise ValueError("max_mean_wall_seconds must be finite and positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_cases": self.min_cases,
            "require_non_fixture": self.require_non_fixture,
            "require_calibrated_evaluation": self.require_calibrated_evaluation,
            "require_usage_complete": self.require_usage_complete,
            "require_complete_evaluation": self.require_complete_evaluation,
            "max_failure_rate_increase": self.max_failure_rate_increase,
            "max_timeout_rate_increase": self.max_timeout_rate_increase,
            "min_quality_improvement": self.min_quality_improvement,
            "min_quality_ci_lower": self.min_quality_ci_lower,
            "bootstrap_resamples": self.bootstrap_resamples,
            "bootstrap_seed": self.bootstrap_seed,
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
    def from_dict(cls, data: Any) -> WorkflowPromotionPolicy:
        obj = _strict_mapping(data, "promotion policy")
        return cls(
            min_cases=_strict_int(obj.get("min_cases", 20), "min_cases"),
            require_non_fixture=_strict_bool(
                obj.get("require_non_fixture", True), "require_non_fixture"
            ),
            require_calibrated_evaluation=_strict_bool(
                obj.get("require_calibrated_evaluation", True),
                "require_calibrated_evaluation",
            ),
            require_usage_complete=_strict_bool(
                obj.get("require_usage_complete", True), "require_usage_complete"
            ),
            require_complete_evaluation=_strict_bool(
                obj.get("require_complete_evaluation", True),
                "require_complete_evaluation",
            ),
            max_failure_rate_increase=_strict_float(
                obj.get("max_failure_rate_increase", 0.0), "max_failure_rate_increase"
            ),
            max_timeout_rate_increase=_strict_float(
                obj.get("max_timeout_rate_increase", 0.0), "max_timeout_rate_increase"
            ),
            min_quality_improvement=_strict_float(
                obj.get("min_quality_improvement", 0.05), "min_quality_improvement"
            ),
            min_quality_ci_lower=_strict_float(
                obj.get("min_quality_ci_lower", 0.0), "min_quality_ci_lower"
            ),
            bootstrap_resamples=_strict_int(
                obj.get("bootstrap_resamples", 2000), "bootstrap_resamples"
            ),
            bootstrap_seed=_strict_int(obj.get("bootstrap_seed", 42), "bootstrap_seed"),
            max_cost_ratio=_optional_float(
                obj.get("max_cost_ratio", 2.0), "max_cost_ratio"
            ),
            max_mean_cost_usd=_optional_decimal(
                obj.get("max_mean_cost_usd"), "max_mean_cost_usd"
            ),
            max_cost_delta_usd=_optional_decimal(
                obj.get("max_cost_delta_usd"), "max_cost_delta_usd"
            ),
            max_wall_seconds_ratio=_optional_float(
                obj.get("max_wall_seconds_ratio", 3.0), "max_wall_seconds_ratio"
            ),
            max_mean_wall_seconds=_optional_float(
                obj.get("max_mean_wall_seconds"), "max_mean_wall_seconds"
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
    def from_dict(cls, data: Any) -> PromotionCheck:
        obj = _strict_mapping(data, "promotion check")
        return cls(
            name=_strict_str(obj["name"], "name"),
            passed=_strict_bool(obj["passed"], "passed"),
            observed=obj.get("observed"),
            threshold=obj.get("threshold"),
            reason=_strict_str(obj["reason"], "reason"),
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
    evaluator_id: str | None
    evaluator_version: str | None
    calibration_digest: str | None
    quality_delta_ci: tuple[float, float] | None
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
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "calibration_digest": self.calibration_digest,
            "quality_delta_ci": (
                None if self.quality_delta_ci is None else list(self.quality_delta_ci)
            ),
            "sample_size": self.sample_size,
            "checks": [check.to_dict() for check in self.checks],
            "rejection_reasons": list(self.rejection_reasons),
        }

    @classmethod
    def from_dict(cls, data: Any) -> WorkflowPromotionDecision:
        obj = _strict_mapping(data, "promotion decision")
        raw_checks = obj.get("checks")
        raw_reasons = obj.get("rejection_reasons")
        if type(raw_checks) is not list or type(raw_reasons) is not list:
            raise ValueError("checks and rejection_reasons must be lists")
        if not all(type(item) is str for item in raw_reasons):
            raise ValueError("rejection_reasons must be strings")
        raw_ci = obj.get("quality_delta_ci")
        ci: tuple[float, float] | None = None
        if raw_ci is not None:
            if type(raw_ci) is not list or len(raw_ci) != 2:
                raise ValueError("quality_delta_ci must be a 2-element list or null")
            ci = (
                _strict_float(raw_ci[0], "quality_delta_ci[0]"),
                _strict_float(raw_ci[1], "quality_delta_ci[1]"),
            )
        return cls(
            schema_version=_strict_str(obj["schema_version"], "schema_version"),
            approved=_strict_bool(obj["approved"], "approved"),
            status=_strict_str(obj["status"], "status"),
            baseline_workflow_id=_strict_str(
                obj["baseline_workflow_id"], "baseline_workflow_id"
            ),
            baseline_workflow_version=_strict_str(
                obj["baseline_workflow_version"], "baseline_workflow_version"
            ),
            candidate_workflow_id=_strict_str(
                obj["candidate_workflow_id"], "candidate_workflow_id"
            ),
            candidate_workflow_version=_strict_str(
                obj["candidate_workflow_version"], "candidate_workflow_version"
            ),
            comparison_report_digest=_strict_str(
                obj["comparison_report_digest"], "comparison_report_digest"
            ),
            policy_digest=_strict_str(obj["policy_digest"], "policy_digest"),
            fixture_mode=_strict_bool(obj["fixture_mode"], "fixture_mode"),
            judge_enabled=_strict_bool(obj["judge_enabled"], "judge_enabled"),
            evaluator_id=_strict_optional_str(obj.get("evaluator_id"), "evaluator_id"),
            evaluator_version=_strict_optional_str(
                obj.get("evaluator_version"), "evaluator_version"
            ),
            calibration_digest=_strict_optional_str(
                obj.get("calibration_digest"), "calibration_digest"
            ),
            quality_delta_ci=ci,
            sample_size=_strict_int(obj["sample_size"], "sample_size"),
            checks=tuple(PromotionCheck.from_dict(item) for item in raw_checks),
            rejection_reasons=tuple(raw_reasons),
        )


def _check_policy_provenance(report: WorkflowComparisonReport) -> PromotionCheck:
    expected_digest = report.policy.policy_digest()
    baseline_ids = [t.case_id for t in report.baseline_trials]
    candidate_ids = [t.case_id for t in report.candidate_trials]
    shared_ids = set(report.case_ids)
    issues: list[str] = []
    if report.policy_digest != expected_digest:
        issues.append("policy_digest_mismatch")
    if report.fixture_mode is not report.policy.fixture_mode:
        issues.append("fixture_mode_mismatch")
    if report.judge_enabled is not report.policy.judge_enabled:
        issues.append("judge_enabled_mismatch")
    if (
        report.baseline_workflow_id == report.candidate_workflow_id
        and report.baseline_workflow_version == report.candidate_workflow_version
    ):
        issues.append("identical_baseline_and_candidate")
    if (
        len(baseline_ids) != len(shared_ids)
        or len(candidate_ids) != len(shared_ids)
        or set(baseline_ids) != shared_ids
        or set(candidate_ids) != shared_ids
        or len(shared_ids) != report.baseline.total_cases
        or len(shared_ids) != report.candidate.total_cases
    ):
        issues.append("case_id_parity_mismatch")
    if (
        summarize_arm(report.baseline_trials) != report.baseline
        or summarize_arm(report.candidate_trials) != report.candidate
    ):
        issues.append("summary_mismatch_against_trials")
    return PromotionCheck(
        name="policy_provenance",
        passed=not issues,
        observed=issues or "verified",
        threshold="identical_cases_summaries_and_policy_digest",
        reason=(
            "paired cases, recomputed summaries, and fixed policy digest verified"
            if not issues
            else f"provenance check failed: {', '.join(issues)}"
        ),
    )


def _check_calibrated_evaluation_provenance(
    report: WorkflowComparisonReport, policy: WorkflowPromotionPolicy
) -> PromotionCheck:
    issues: list[str] = []
    if policy.require_calibrated_evaluation:
        if not report.judge_enabled:
            issues.append("judge_disabled")
        if not report.policy.evaluator_id or not report.policy.evaluator_id.strip():
            issues.append("missing_evaluator_id")
        if (
            not report.policy.evaluator_version
            or not report.policy.evaluator_version.strip()
        ):
            issues.append("missing_evaluator_version")
        cal_digest = report.policy.calibration_digest
        if cal_digest is None or not _SHA256_HEX_RE.fullmatch(cal_digest):
            issues.append("missing_or_invalid_calibration_digest")
    return PromotionCheck(
        name="calibrated_evaluation_provenance",
        passed=not issues,
        observed={
            "judge_enabled": report.judge_enabled,
            "evaluator_id": report.policy.evaluator_id,
            "evaluator_version": report.policy.evaluator_version,
            "calibration_digest": report.policy.calibration_digest,
        },
        threshold="judge_enabled_with_calibrated_evaluator_and_digest",
        reason=(
            "calibrated evaluation provenance verified"
            if not issues
            else f"uncalibrated evaluation provenance: {', '.join(issues)}"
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
) -> tuple[PromotionCheck, float | None, str, tuple[float, ...]]:
    all_trials = (*report.baseline_trials, *report.candidate_trials)
    unlabelled_completed = sum(
        1
        for t in all_trials
        if t.outcome == "succeeded"
        and t.evaluation_status != "passed"
        and t.evaluation_status != "failed"
    )
    eval_errors_or_abstentions = sum(
        1 for t in all_trials if t.evaluation_status in {"error", "abstained"}
    )
    has_support = (
        report.baseline.claim_support_rate is not None
        and report.candidate.claim_support_rate is not None
    )
    has_pass_rate = (
        report.baseline.evaluation_pass_rate is not None
        and report.candidate.evaluation_pass_rate is not None
    )

    missing_support_on_completed = 0
    paired_deltas: list[float] = []
    if has_support:
        assert report.candidate.claim_support_rate is not None
        assert report.baseline.claim_support_rate is not None
        metric_name = "claim_support_rate"
        quality_delta: float | None = (
            report.candidate.claim_support_rate - report.baseline.claim_support_rate
        )
        missing_support_on_completed = sum(
            1
            for t in all_trials
            if t.outcome == "succeeded" and t.claim_support_rate is None
        )
        for base_t, cand_t in zip(
            report.baseline_trials, report.candidate_trials, strict=True
        ):
            base_score = base_t.claim_support_rate or 0.0
            cand_score = cand_t.claim_support_rate or 0.0
            paired_deltas.append(cand_score - base_score)
    elif has_pass_rate:
        assert report.candidate.evaluation_pass_rate is not None
        assert report.baseline.evaluation_pass_rate is not None
        metric_name = "evaluation_pass_rate"
        quality_delta = (
            report.candidate.evaluation_pass_rate - report.baseline.evaluation_pass_rate
        )
        for base_t, cand_t in zip(
            report.baseline_trials, report.candidate_trials, strict=True
        ):
            base_score = 1.0 if base_t.evaluation_status == "passed" else 0.0
            cand_score = 1.0 if cand_t.evaluation_status == "passed" else 0.0
            paired_deltas.append(cand_score - base_score)
    else:
        metric_name = "none"
        quality_delta = None

    complete_eval_ok = (
        unlabelled_completed == 0
        and eval_errors_or_abstentions == 0
        and missing_support_on_completed == 0
    )
    passed = (
        quality_delta is not None
        and report.baseline.evaluated_cases > 0
        and report.candidate.evaluated_cases > 0
        and (not policy.require_complete_evaluation or complete_eval_ok)
    )
    return (
        PromotionCheck(
            name="evaluation_provenance",
            passed=passed,
            observed={
                "metric": metric_name,
                "unlabelled_completed_trials": unlabelled_completed,
                "evaluation_errors_or_abstentions": eval_errors_or_abstentions,
                "missing_claim_support_on_completed": missing_support_on_completed,
                "baseline_evaluated": report.baseline.evaluated_cases,
                "candidate_evaluated": report.candidate.evaluated_cases,
            },
            threshold="complete_verdicted_evaluations_with_zero_errors_abstentions_or_missing_scores",
            reason=(
                f"measured {metric_name} complete across all trials"
                if passed
                else "missing evaluations, evaluator errors/abstentions, or missing claim_support_rate"
            ),
        ),
        quality_delta,
        metric_name,
        tuple(paired_deltas),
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
            observed={
                "baseline_mean_cost_usd": None if base_cost is None else str(base_cost),
                "candidate_mean_cost_usd": (
                    None if cand_cost is None else str(cand_cost)
                ),
            },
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
            threshold="complete_observed_wall_seconds",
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
        checks.append(
            _check_calibrated_evaluation_provenance(comparison_report, policy)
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

        eval_check, quality_delta, metric_name, paired_deltas = (
            _check_evaluation_provenance(comparison_report, policy)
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

        quality_ci: tuple[float, float] | None = None
        if paired_deltas:
            quality_ci = paired_bootstrap_delta_ci(
                paired_deltas,
                seed=policy.bootstrap_seed,
                resamples=policy.bootstrap_resamples,
            )
        ci_passed = (
            quality_ci is not None
            and quality_ci[0] > 0.0
            and quality_ci[0] >= policy.min_quality_ci_lower
        )
        checks.append(
            PromotionCheck(
                name="quality_uncertainty_bound",
                passed=ci_passed,
                observed=None if quality_ci is None else list(quality_ci),
                threshold=f"ci95_low > 0 and >= {policy.min_quality_ci_lower}",
                reason=(
                    f"paired 95% bootstrap CI [{quality_ci[0]:.4f}, {quality_ci[1]:.4f}] excludes zero"
                    if ci_passed and quality_ci is not None
                    else (
                        f"paired 95% bootstrap CI [{quality_ci[0]:.4f}, {quality_ci[1]:.4f}] does not establish positive benefit"
                        if quality_ci is not None
                        else "no paired quality observations for uncertainty analysis"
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
            evaluator_id=comparison_report.policy.evaluator_id,
            evaluator_version=comparison_report.policy.evaluator_version,
            calibration_digest=comparison_report.policy.calibration_digest,
            quality_delta_ci=quality_ci,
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
    "WorkflowPromotionDecision",
    "WorkflowPromotionGate",
    "WorkflowPromotionPolicy",
    "evaluate_promotion",
    "paired_bootstrap_delta_ci",
]
