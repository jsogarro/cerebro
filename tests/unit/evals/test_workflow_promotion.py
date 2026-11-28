"""Unit tests for deterministic workflow promotion gate (P13B) and CLI."""

from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from scripts.evaluate_workflow_comparison import main as cli_main
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
    ExecutableWorkflowCatalog,
    PromotionRejectedError,
    default_workflow_entries,
    get_test_workflow_catalog,
    get_workflow_catalog,
    promote_workflow_variant,
)
from src.evals.workflow_comparison import (
    ComparisonPolicy,
    ComparisonTrial,
    WorkflowComparisonReport,
    build_comparison_report,
)
from src.evals.workflow_promotion import (
    WorkflowPromotionDecision,
    WorkflowPromotionGate,
    WorkflowPromotionPolicy,
    evaluate_promotion,
)


def _policy(*, fixture_mode: bool = False) -> ComparisonPolicy:
    return ComparisonPolicy(
        provider="deepseek",
        model="deepseek-chat",
        max_cost_usd=Decimal("1.00"),
        max_total_tokens=40_000,
        max_tool_invocations=5,
        task_timeout_seconds=120,
        source_digest="b" * 64,
        fixture_mode=fixture_mode,
        judge_enabled=False,
    )


def _passing_report(
    *,
    n_cases: int = 20,
    fixture_mode: bool = False,
    baseline_support: float = 0.70,
    candidate_support: float = 0.85,
    baseline_cost: Decimal = Decimal("0.04"),
    candidate_cost: Decimal = Decimal("0.06"),
    baseline_wall: float = 2.0,
    candidate_wall: float = 3.5,
    candidate_fail_indices: set[int] | None = None,
    candidate_timeout_indices: set[int] | None = None,
    candidate_unpriced_indices: set[int] | None = None,
    candidate_unlabelled_indices: set[int] | None = None,
) -> WorkflowComparisonReport:
    fail_idx = candidate_fail_indices or set()
    timeout_idx = candidate_timeout_indices or set()
    unpriced_idx = candidate_unpriced_indices or set()
    unlabelled_idx = candidate_unlabelled_indices or set()

    baseline_trials: list[ComparisonTrial] = []
    candidate_trials: list[ComparisonTrial] = []
    for idx in range(n_cases):
        cid = f"case-{idx:03d}"
        baseline_trials.append(
            ComparisonTrial(
                case_id=cid,
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_version="1",
                outcome="succeeded",
                wall_seconds=baseline_wall,
                cost_usd=baseline_cost,
                usage_complete=True,
                evaluation_status="passed",
                claim_support_rate=baseline_support,
                verifier_rounds=0,
                workers_used=1,
            )
        )
        if idx in fail_idx:
            candidate_trials.append(
                ComparisonTrial(
                    case_id=cid,
                    workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
                    workflow_version="2",
                    outcome="failed",
                    wall_seconds=1.0,
                    cost_usd=Decimal("0.01"),
                    usage_complete=True,
                    evaluation_status="not_attempted",
                    claim_support_rate=None,
                    verifier_rounds=1,
                    workers_used=1,
                    failure_code="WORKER_FAILED",
                )
            )
        elif idx in timeout_idx:
            candidate_trials.append(
                ComparisonTrial(
                    case_id=cid,
                    workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
                    workflow_version="2",
                    outcome="timed_out",
                    wall_seconds=120.0,
                    cost_usd=None,
                    usage_complete=False,
                    evaluation_status="not_attempted",
                    claim_support_rate=None,
                    verifier_rounds=0,
                    workers_used=1,
                    failure_code="DEADLINE_EXCEEDED",
                    timeout_threshold_seconds=120.0,
                )
            )
        else:
            eval_status = "not_attempted" if idx in unlabelled_idx else "passed"
            support = None if idx in unlabelled_idx else candidate_support
            cost = None if idx in unpriced_idx else candidate_cost
            candidate_trials.append(
                ComparisonTrial(
                    case_id=cid,
                    workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
                    workflow_version="2",
                    outcome="succeeded",
                    wall_seconds=candidate_wall,
                    cost_usd=cost,
                    usage_complete=cost is not None,
                    evaluation_status=eval_status,
                    claim_support_rate=support,
                    verifier_rounds=2,
                    workers_used=2,
                )
            )

    return build_comparison_report(
        baseline_trials=baseline_trials,
        candidate_trials=candidate_trials,
        policy=_policy(fixture_mode=fixture_mode),
        catalog_hash=get_test_workflow_catalog().catalog_hash,
    )


def test_gate_approves_measured_non_fixture_benefit_and_promotes_immutably() -> None:
    report = _passing_report(n_cases=20, fixture_mode=False)
    gate = WorkflowPromotionGate(WorkflowPromotionPolicy(min_cases=20))

    decision = gate.evaluate(report)

    assert decision.approved is True
    assert decision.status == "approved"
    assert decision.fixture_mode is False
    assert decision.comparison_report_digest == report.report_digest()
    assert decision.rejection_reasons == ()

    # JSON round-trip preserves exact decision
    restored = WorkflowPromotionDecision.from_dict(
        json.loads(json.dumps(decision.to_dict()))
    )
    assert restored == decision

    # Default catalog stays untouched; promoted catalog is a new immutable instance
    original = get_workflow_catalog()
    original_hash = original.catalog_hash
    promoted = promote_workflow_variant(
        original,
        TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
        decision,
        expected_report_digest=report.report_digest(),
    )

    assert isinstance(promoted, ExecutableWorkflowCatalog)
    assert promoted is not original
    assert promoted.catalog_hash != original_hash
    assert [e.workflow.workflow_definition_id for e in original.enabled()] == [
        DEFAULT_RESEARCH_WORKFLOW_ID
    ]
    assert [e.workflow.workflow_definition_id for e in default_workflow_entries()] == [
        DEFAULT_RESEARCH_WORKFLOW_ID
    ]
    assert {e.workflow.workflow_definition_id for e in promoted.enabled()} == {
        DEFAULT_RESEARCH_WORKFLOW_ID,
        TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
    }
    assert promoted.resolve(TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID, "2") is not None


def test_gate_and_catalog_refuse_fixture_only_comparison_report() -> None:
    report = _passing_report(n_cases=20, fixture_mode=True)
    decision = evaluate_promotion(report, policy=WorkflowPromotionPolicy(min_cases=20))

    assert decision.approved is False
    assert decision.status == "insufficient_evidence"
    assert any("fixture" in reason for reason in decision.rejection_reasons)

    with pytest.raises(PromotionRejectedError, match="not approved"):
        promote_workflow_variant(
            get_workflow_catalog(),
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            decision,
        )

    # Even if a caller forces require_non_fixture=False for dry-run inspection,
    # promote_workflow_variant STILL refuses fixture-only evidence fail-closed.
    dry_run_decision = evaluate_promotion(
        report,
        policy=WorkflowPromotionPolicy(min_cases=20, require_non_fixture=False),
    )
    assert dry_run_decision.approved is True
    assert dry_run_decision.fixture_mode is True
    with pytest.raises(PromotionRejectedError, match="fixture"):
        promote_workflow_variant(
            get_workflow_catalog(),
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            dry_run_decision,
        )


def test_gate_refuses_insufficient_sample_size_unlabelled_and_unknown_cost() -> None:
    small = _passing_report(n_cases=5, fixture_mode=False)
    small_decision = evaluate_promotion(
        small, policy=WorkflowPromotionPolicy(min_cases=20)
    )
    assert small_decision.approved is False
    assert small_decision.status == "insufficient_evidence"
    assert any(
        "min_sample_size" in reason for reason in small_decision.rejection_reasons
    )

    unlabelled = _passing_report(
        n_cases=20,
        fixture_mode=False,
        candidate_unlabelled_indices={0, 1},
    )
    unlabelled_decision = evaluate_promotion(
        unlabelled, policy=WorkflowPromotionPolicy(min_cases=20)
    )
    assert unlabelled_decision.approved is False
    assert unlabelled_decision.status == "insufficient_evidence"
    assert any(
        "evaluation_provenance" in reason
        for reason in unlabelled_decision.rejection_reasons
    )

    unpriced = _passing_report(
        n_cases=20,
        fixture_mode=False,
        candidate_unpriced_indices={0},
    )
    unpriced_decision = evaluate_promotion(
        unpriced, policy=WorkflowPromotionPolicy(min_cases=20)
    )
    assert unpriced_decision.approved is False
    assert unpriced_decision.status == "insufficient_evidence"
    assert any(
        "usage_completeness" in reason for reason in unpriced_decision.rejection_reasons
    )


def test_failed_and_timed_out_trials_block_promotion() -> None:
    with_failure = _passing_report(
        n_cases=20,
        fixture_mode=False,
        candidate_fail_indices={19},
    )
    fail_decision = evaluate_promotion(
        with_failure, policy=WorkflowPromotionPolicy(min_cases=20)
    )
    assert fail_decision.approved is False
    assert fail_decision.status == "rejected"
    assert any(
        "failure_rate_regression" in reason
        for reason in fail_decision.rejection_reasons
    )

    with_timeout = _passing_report(
        n_cases=20,
        fixture_mode=False,
        candidate_timeout_indices={19},
    )
    timeout_decision = evaluate_promotion(
        with_timeout, policy=WorkflowPromotionPolicy(min_cases=20)
    )
    assert timeout_decision.approved is False
    assert any(
        "timeout_rate_regression" in reason
        for reason in timeout_decision.rejection_reasons
    )
    assert any(
        "usage_completeness" in reason for reason in timeout_decision.rejection_reasons
    )


def test_gate_rejects_no_quality_benefit_or_cost_and_latency_overrun() -> None:
    no_benefit = _passing_report(
        n_cases=20,
        fixture_mode=False,
        baseline_support=0.80,
        candidate_support=0.81,
    )
    d_benefit = evaluate_promotion(
        no_benefit,
        policy=WorkflowPromotionPolicy(min_cases=20, min_quality_improvement=0.05),
    )
    assert d_benefit.approved is False
    assert d_benefit.status == "rejected"
    assert any(
        "measured_quality_benefit" in reason for reason in d_benefit.rejection_reasons
    )

    expensive = _passing_report(
        n_cases=20,
        fixture_mode=False,
        baseline_cost=Decimal("0.04"),
        candidate_cost=Decimal("0.20"),
    )
    d_cost = evaluate_promotion(
        expensive,
        policy=WorkflowPromotionPolicy(min_cases=20, max_cost_ratio=2.0),
    )
    assert d_cost.approved is False
    assert d_cost.status == "rejected"
    assert any("cost_budget_ceiling" in reason for reason in d_cost.rejection_reasons)

    slow = _passing_report(
        n_cases=20,
        fixture_mode=False,
        baseline_wall=2.0,
        candidate_wall=10.0,
    )
    d_wall = evaluate_promotion(
        slow,
        policy=WorkflowPromotionPolicy(min_cases=20, max_wall_seconds_ratio=3.0),
    )
    assert d_wall.approved is False
    assert d_wall.status == "rejected"
    assert any(
        "latency_budget_ceiling" in reason for reason in d_wall.rejection_reasons
    )


def test_promote_workflow_variant_rejects_tampered_digest_and_mismatched_candidate() -> (
    None
):
    report = _passing_report(n_cases=20, fixture_mode=False)
    decision = evaluate_promotion(report, policy=WorkflowPromotionPolicy(min_cases=20))
    assert decision.approved is True

    with pytest.raises(PromotionRejectedError, match="digest"):
        promote_workflow_variant(
            get_workflow_catalog(),
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            decision,
            expected_report_digest="0" * 64,
        )

    bad_digest = replace(decision, comparison_report_digest="not-a-sha256")
    with pytest.raises(PromotionRejectedError, match="digest"):
        promote_workflow_variant(
            get_workflow_catalog(),
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            bad_digest,
        )

    with pytest.raises(PromotionRejectedError, match="candidate"):
        promote_workflow_variant(
            get_workflow_catalog(),
            "research.multi-domain",
            decision,
        )


def test_cli_evaluates_reports_and_returns_deterministic_exit_codes(
    tmp_path: Path,
) -> None:
    approved_report = _passing_report(n_cases=20, fixture_mode=False)
    approved_path = tmp_path / "approved.json"
    approved_out = tmp_path / "approved-decision.json"
    approved_path.write_text(json.dumps(approved_report.to_dict()), encoding="utf-8")

    exit_ok = cli_main(
        [
            "--report",
            str(approved_path),
            "--output",
            str(approved_out),
            "--verify-promotion",
        ]
    )
    assert exit_ok == 0
    saved = json.loads(approved_out.read_text(encoding="utf-8"))
    assert saved["approved"] is True
    assert saved["promoted_catalog_hash"] != get_workflow_catalog().catalog_hash

    fixture_report = _passing_report(n_cases=20, fixture_mode=True)
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(json.dumps(fixture_report.to_dict()), encoding="utf-8")
    assert cli_main(["--report", str(fixture_path)]) == 3

    rejected_report = _passing_report(
        n_cases=20, fixture_mode=False, baseline_support=0.80, candidate_support=0.80
    )
    rejected_path = tmp_path / "rejected.json"
    rejected_path.write_text(json.dumps(rejected_report.to_dict()), encoding="utf-8")
    assert cli_main(["--report", str(rejected_path)]) == 2

    assert cli_main(["--report", str(tmp_path / "missing.json")]) == 3
