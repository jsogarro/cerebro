"""Unit tests for deterministic workflow promotion gate and CLI."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from scripts.evaluate_workflow_comparison import PROJECT_ROOT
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
    ComparisonError,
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

CALIBRATION_SHA = "c" * 64


def _policy(
    *,
    fixture_mode: bool = False,
    judge_enabled: bool = True,
    evaluator_id: str | None = "calibrated.claim_support",
    evaluator_version: str | None = "1.0.0",
    calibration_digest: str | None = CALIBRATION_SHA,
) -> ComparisonPolicy:
    return ComparisonPolicy(
        provider="deepseek",
        model="deepseek-chat",
        max_cost_usd=Decimal("1.00"),
        max_total_tokens=40_000,
        max_tool_invocations=5,
        task_timeout_seconds=120,
        source_digest="b" * 64,
        fixture_mode=fixture_mode,
        judge_enabled=judge_enabled,
        evaluator_id=evaluator_id,
        evaluator_version=evaluator_version,
        calibration_digest=calibration_digest,
    )


def _passing_report(
    *,
    n_cases: int = 20,
    fixture_mode: bool = False,
    judge_enabled: bool = True,
    calibration_digest: str | None = CALIBRATION_SHA,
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
    baseline_eval_error_indices: set[int] | None = None,
    baseline_missing_csr_indices: set[int] | None = None,
    candidate_missing_wall_indices: set[int] | None = None,
    noisy_paired_deltas: bool = False,
) -> WorkflowComparisonReport:
    fail_idx = candidate_fail_indices or set()
    timeout_idx = candidate_timeout_indices or set()
    unpriced_idx = candidate_unpriced_indices or set()
    unlabelled_idx = candidate_unlabelled_indices or set()
    base_err_idx = baseline_eval_error_indices or set()
    base_no_csr_idx = baseline_missing_csr_indices or set()
    cand_no_wall_idx = candidate_missing_wall_indices or set()

    baseline_trials: list[ComparisonTrial] = []
    candidate_trials: list[ComparisonTrial] = []
    for idx in range(n_cases):
        cid = f"case-{idx:03d}"
        if idx in base_err_idx:
            base_eval = "error"
            base_csr: float | None = None
        elif idx in base_no_csr_idx:
            base_eval = "passed"
            base_csr = None
        else:
            base_eval = "passed"
            base_csr = baseline_support
        baseline_trials.append(
            ComparisonTrial(
                case_id=cid,
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_version="1",
                outcome="succeeded",
                wall_seconds=baseline_wall,
                cost_usd=baseline_cost,
                usage_complete=True,
                evaluation_status=base_eval,
                claim_support_rate=base_csr,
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
            if idx in unlabelled_idx:
                support: float | None = None
            elif noisy_paired_deltas:
                # Half +0.50, half -0.38 -> mean +0.06, 95% CI spans zero
                support = (
                    min(1.0, baseline_support + 0.30)
                    if idx % 2 == 0
                    else max(0.0, baseline_support - 0.18)
                )
            else:
                support = candidate_support
            cost = None if idx in unpriced_idx else candidate_cost
            wall = None if idx in cand_no_wall_idx else candidate_wall
            candidate_trials.append(
                ComparisonTrial(
                    case_id=cid,
                    workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
                    workflow_version="2",
                    outcome="succeeded",
                    wall_seconds=wall,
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
        policy=_policy(
            fixture_mode=fixture_mode,
            judge_enabled=judge_enabled,
            calibration_digest=calibration_digest,
        ),
        catalog_hash=get_test_workflow_catalog().catalog_hash,
    )


def test_gate_approves_measured_non_fixture_benefit_and_promotes_immutably() -> None:
    report = _passing_report(n_cases=20, fixture_mode=False)
    gate = WorkflowPromotionGate(WorkflowPromotionPolicy(min_cases=20))

    decision = gate.evaluate(report)

    assert decision.approved is True
    assert decision.status == "approved"
    assert decision.fixture_mode is False
    assert decision.judge_enabled is True
    assert decision.calibration_digest == CALIBRATION_SHA
    assert decision.quality_delta_ci is not None
    assert decision.quality_delta_ci[0] > 0.0
    assert decision.comparison_report_digest == report.report_digest()
    assert decision.rejection_reasons == ()

    restored = WorkflowPromotionDecision.from_dict(
        json.loads(json.dumps(decision.to_dict()))
    )
    assert restored == decision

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


def test_gate_and_catalog_refuse_fixture_and_uncalibrated_reports() -> None:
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
            expected_report_digest=report.report_digest(),
        )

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
            expected_report_digest=report.report_digest(),
        )

    no_judge = _passing_report(n_cases=20, fixture_mode=False, judge_enabled=False)
    no_judge_decision = evaluate_promotion(
        no_judge, policy=WorkflowPromotionPolicy(min_cases=20)
    )
    assert no_judge_decision.approved is False
    assert no_judge_decision.status == "insufficient_evidence"
    assert any(
        "calibrated_evaluation_provenance" in reason
        for reason in no_judge_decision.rejection_reasons
    )

    relaxed = evaluate_promotion(
        no_judge,
        policy=WorkflowPromotionPolicy(
            min_cases=20, require_calibrated_evaluation=False
        ),
    )
    assert relaxed.approved is True
    with pytest.raises(PromotionRejectedError, match="judge-off"):
        promote_workflow_variant(
            get_workflow_catalog(),
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            relaxed,
            expected_report_digest=no_judge.report_digest(),
        )


def test_forged_json_report_with_tampered_fixture_mode_and_summary_is_rejected(
    tmp_path: Path,
) -> None:
    """Reproduces forged-JSON exploit: 20 failed fixture trials forged as passing."""
    failed_fixture = _passing_report(
        n_cases=20,
        fixture_mode=True,
        candidate_fail_indices=set(range(20)),
    )
    passing_template = _passing_report(n_cases=20, fixture_mode=False).to_dict()
    forged = failed_fixture.to_dict()
    forged["fixture_mode"] = False
    forged["candidate"] = passing_template["candidate"]
    forged["deltas"] = passing_template["deltas"]
    forged["provenance"]["fixture_mode"] = False

    with pytest.raises(ComparisonError):
        WorkflowComparisonReport.from_dict(forged)

    forged_path = tmp_path / "forged.json"
    forged_path.write_text(json.dumps(forged), encoding="utf-8")
    assert cli_main(["--report", str(forged_path), "--verify-promotion"]) == 3


def test_evaluator_errors_and_missing_claim_support_cannot_fabricate_gains() -> None:
    # 5/20 baseline trials hit evaluator error while candidate is identical (0.80)
    eval_error_report = _passing_report(
        n_cases=20,
        fixture_mode=False,
        baseline_support=0.80,
        candidate_support=0.80,
        baseline_eval_error_indices={0, 1, 2, 3, 4},
    )
    d_err = evaluate_promotion(
        eval_error_report, policy=WorkflowPromotionPolicy(min_cases=20)
    )
    assert d_err.approved is False
    assert d_err.status == "insufficient_evidence"
    assert any("evaluation_provenance" in reason for reason in d_err.rejection_reasons)

    # 5/20 baseline trials succeeded/passed with missing claim_support_rate
    missing_csr_report = _passing_report(
        n_cases=20,
        fixture_mode=False,
        baseline_support=0.80,
        candidate_support=0.80,
        baseline_missing_csr_indices={0, 1, 2, 3, 4},
    )
    d_csr = evaluate_promotion(
        missing_csr_report, policy=WorkflowPromotionPolicy(min_cases=20)
    )
    assert d_csr.approved is False
    assert d_csr.status == "insufficient_evidence"
    assert any("evaluation_provenance" in reason for reason in d_csr.rejection_reasons)


def test_noisy_paired_deltas_spanning_zero_fail_uncertainty_gate() -> None:
    noisy = _passing_report(
        n_cases=20,
        fixture_mode=False,
        baseline_support=0.50,
        noisy_paired_deltas=True,
    )
    decision = evaluate_promotion(
        noisy,
        policy=WorkflowPromotionPolicy(min_cases=20, min_quality_improvement=0.05),
    )
    assert decision.approved is False
    assert decision.status == "rejected"
    assert decision.quality_delta_ci is not None
    assert decision.quality_delta_ci[0] <= 0.0
    assert any(
        "quality_uncertainty_bound" in reason for reason in decision.rejection_reasons
    )


def test_missing_duration_sets_mean_wall_seconds_none_and_blocks_latency_gate() -> None:
    missing_wall = _passing_report(
        n_cases=20,
        fixture_mode=False,
        candidate_missing_wall_indices={0},
    )
    assert missing_wall.candidate.mean_wall_seconds is None
    assert missing_wall.candidate.complete_case_mean_wall_seconds == pytest.approx(3.5)
    assert missing_wall.candidate.missing_duration_cases == 1

    decision = evaluate_promotion(
        missing_wall,
        policy=WorkflowPromotionPolicy(min_cases=20, require_usage_complete=False),
    )
    assert decision.approved is False
    assert any(
        "latency_budget_ceiling" in reason for reason in decision.rejection_reasons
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
            expected_report_digest=report.report_digest(),
        )

    with pytest.raises(PromotionRejectedError, match="candidate"):
        promote_workflow_variant(
            get_workflow_catalog(),
            "research.multi-domain",
            decision,
            expected_report_digest=report.report_digest(),
        )


def test_strict_json_deserialization_rejects_string_booleans_and_non_finite() -> None:
    report_dict = _passing_report(n_cases=2, fixture_mode=False).to_dict()
    report_dict["fixture_mode"] = "false"
    with pytest.raises(ValueError, match="boolean"):
        WorkflowComparisonReport.from_dict(report_dict)

    decision_dict = evaluate_promotion(
        _passing_report(n_cases=20, fixture_mode=False)
    ).to_dict()
    decision_dict["approved"] = "false"
    with pytest.raises(ValueError, match="boolean"):
        WorkflowPromotionDecision.from_dict(decision_dict)

    with pytest.raises(ValueError, match="boolean"):
        WorkflowPromotionPolicy.from_dict({"require_non_fixture": "false"})


def test_cli_exit_codes_output_guards_non_object_json_and_help_without_secret_key(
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
    assert stat.S_IMODE(os.stat(approved_out).st_mode) == 0o600

    # Refuses overwriting existing output file or writing inside repo
    assert (
        cli_main(["--report", str(approved_path), "--output", str(approved_out)]) == 3
    )
    in_repo_out = PROJECT_ROOT / "should-not-be-written.json"
    assert cli_main(["--report", str(approved_path), "--output", str(in_repo_out)]) == 3
    assert not in_repo_out.exists()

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

    # Non-object JSON, NaN, and missing files exit cleanly with code 3
    for name, raw in (
        ("null.json", "null"),
        ("array.json", "[]"),
        ("nan.json", '{"fixture_mode": NaN}'),
    ):
        bad_path = tmp_path / name
        bad_path.write_text(raw, encoding="utf-8")
        assert cli_main(["--report", str(bad_path)]) == 3

    assert cli_main(["--report", str(tmp_path / "missing.json")]) == 3

    # --help works even when SECRET_KEY is unset and dotenv is disabled
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "SECRET_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENROUTER_API_KEY",
        }
    }
    env["CEREBRO_DISABLE_DOTENV"] = "true"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/evaluate_workflow_comparison.py"),
            "--help",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
