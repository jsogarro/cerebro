"""Pure pilot arithmetic: unit costs, projection, cadence and preflight."""

import json
from decimal import Decimal

import pytest

from src.evals.cost_pilot import (
    PilotError,
    PreflightRefusedError,
    RunSample,
    agent_unit_cost,
    bootstrap_mean_ci,
    build_report,
    judge_unit_cost,
    nightly_estimate,
    preflight,
    recommend_cadence,
)

JUDGE_U_JT_AT_24_CLAIMS = Decimal("0.19584")


def _run(cost: str | None = "0.10", outcome: str = "succeeded", claims: int = 10):
    return RunSample(
        domain="research",
        outcome=outcome,
        ledger_cost_usd=None if cost is None else Decimal(cost),
        wall_seconds=60.0,
        claims=claims,
    )


def test_u_a_is_billed_per_run_and_flags_a_disagreeing_ledger() -> None:
    samples = [_run("0.10") for _ in range(10)]  # ledger total $1.00

    unit = agent_unit_cost(samples, billed_usd=Decimal("3.00"))

    assert unit.u_a == Decimal("0.30")
    assert unit.ledger_billed_ratio == Decimal("1.00") / Decimal("3.00")
    assert unit.ledger_untrusted


def test_ledger_within_ten_percent_is_trusted() -> None:
    unit = agent_unit_cost([_run("0.10") for _ in range(10)], Decimal("1.05"))

    assert unit.u_a == Decimal("0.105")
    assert not unit.ledger_untrusted


def test_a_run_without_usage_is_unpriced_not_free() -> None:
    samples = [_run("0.10"), _run(None, outcome="timed_out")]

    unit = agent_unit_cost(samples, billed_usd=Decimal("0.10"))

    assert unit.unpriced_runs == 1
    assert unit.ledger_untrusted
    assert unit.u_a == Decimal("0.05")


def test_no_succeeded_run_raises() -> None:
    with pytest.raises(PilotError, match="no run succeeded"):
        agent_unit_cost([_run(outcome="failed")], billed_usd=Decimal("0.10"))
    with pytest.raises(PilotError):
        agent_unit_cost([], billed_usd=Decimal("0"))


@pytest.mark.parametrize(
    ("u_a", "expected"),
    [("0.01", "69.08"), ("0.05", "119.00"), ("0.20", "306.20")],
)
def test_projection_matches_the_planning_rows(u_a: str, expected: str) -> None:
    assert nightly_estimate(Decimal(u_a), JUDGE_U_JT_AT_24_CLAIMS) == Decimal(expected)


def test_judge_cost_clamps_claims_at_24() -> None:
    assert judge_unit_cost(Decimal(24)) == JUDGE_U_JT_AT_24_CLAIMS
    assert judge_unit_cost(Decimal(10)) == Decimal(10) * Decimal("1.5") * Decimal(
        "0.00544"
    )
    assert judge_unit_cost(Decimal(30)) == JUDGE_U_JT_AT_24_CLAIMS


def test_cadence_rule() -> None:
    assert recommend_cadence(
        Decimal("0.01"), JUDGE_U_JT_AT_24_CLAIMS, ceiling=Decimal("200")
    ) == ("full_nightly")
    assert recommend_cadence(
        Decimal("0.006"), JUDGE_U_JT_AT_24_CLAIMS, ceiling=Decimal("12")
    ) == ("tier1_nightly_weekly_full")
    assert recommend_cadence(
        Decimal("0.007"), JUDGE_U_JT_AT_24_CLAIMS, ceiling=Decimal("12")
    ) == ("weekly_full_report_only")
    with pytest.raises(PilotError, match="ceiling"):
        recommend_cadence(
            Decimal("0.01"), JUDGE_U_JT_AT_24_CLAIMS, ceiling=Decimal("0")
        )


def test_bootstrap_ci_is_seeded_and_brackets_the_mean() -> None:
    values = [Decimal(v) for v in ("0.05", "0.10", "0.20", "0.08", "0.12", "0.30")]

    first = bootstrap_mean_ci(values, seed=7)
    assert first == bootstrap_mean_ci(values, seed=7)
    assert first[0] < sum(values) / len(values) < first[1]


def _preflight(**overrides: object) -> None:
    kwargs: dict[str, object] = {
        "runs": 30,
        "concurrency": 4,
        "per_run_cap": Decimal("0.25"),
        "budget": Decimal("10"),
        "eval_database_url": "postgresql+asyncpg://u@127.0.0.1:5432/cerebro_pilot",
        "app_database_url": "postgresql://u@localhost/cerebro",
        "research_runs": 12,
        "mcp_tool_path_enabled": True,
        "openrouter_enabled": True,
    }
    kwargs.update(overrides)
    preflight(**kwargs)  # type: ignore[arg-type]


def test_preflight_passes_the_stage_b_configuration() -> None:
    _preflight()


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"per_run_cap": Decimal("0.30")}, "worst case"),
        (
            {"eval_database_url": "postgresql+asyncpg://u@127.0.0.1/cerebro"},
            "application database",
        ),
        ({"eval_database_url": None}, "EVAL_RUN_DATABASE_URL"),
        ({"mcp_tool_path_enabled": False}, "MCP_TOOL_PATH_ENABLED"),
        ({"openrouter_enabled": False}, "OPENROUTER_ENABLED"),
    ],
)
def test_preflight_refuses(overrides: dict[str, object], reason: str) -> None:
    with pytest.raises(PreflightRefusedError, match=reason):
        _preflight(**overrides)


def test_report_has_every_decision_input() -> None:
    samples = [_run("0.10", claims=c) for c in (5, 10, 30)] + [
        _run("0.05", outcome="budget_exceeded", claims=0)
    ]

    report = build_report(samples, billed_usd=Decimal("0.70"), gemini_calls=0, seed=1)

    assert report["u_a"]["point"] == "0.175"
    assert report["u_a"]["basis"] == "billed"
    assert report["u_a"]["ci90"] is not None
    assert report["outcomes"] == {"succeeded": 3, "budget_exceeded": 1}
    assert report["claims"]["share_over_cap"] == 0.25
    assert report["gemini_calls"] == 0
    assert set(report["nightly_estimate_usd"]) == {"low", "mid", "high"}
    assert report["nightly_ceiling_usd"] == "12"
    assert report["cadence"] == "weekly_full_report_only"
    assert report["total_trials"] == 4
    assert report["complete_case_count"] == 4
    assert report["incomplete_count"] == 0
    assert report["missing_usage_count"] == 0
    assert report["missing_duration_count"] == 0
    assert report["nightly_agent_seconds"] is not None
    assert report["nightly_agent_seconds_suppression_reason"] is None


def test_run_sample_identities_and_timeout_metadata_survive_json_round_trip() -> None:
    sample = RunSample(
        domain="research",
        outcome="timed_out",
        ledger_cost_usd=None,
        wall_seconds=300.5,
        claims=0,
        case_id="research-golden-001",
        origin_id="golden-001",
        run_id="eval-run-123",
        trial_id="research-golden-001:t2:eval-run-123",
        repetition=2,
        seed=20261125,
        requested_model="anthropic/claude-sonnet-4.6",
        actual_model=None,
        timeout_threshold_seconds=300.0,
        duration_source="runner_observed_wait",
        usage_complete=False,
        incomplete_usage_reason="timed_out_vendor_spend_unsettled",
    )

    encoded = json.dumps(sample.to_dict())
    restored = RunSample.from_dict(json.loads(encoded))

    assert restored == sample
    assert restored.case_id == "research-golden-001"
    assert restored.origin_id == "golden-001"
    assert restored.run_id == "eval-run-123"
    assert restored.trial_id == "research-golden-001:t2:eval-run-123"
    assert restored.wall_seconds == 300.5
    assert restored.timeout_threshold_seconds == 300.0
    assert restored.duration_source == "runner_observed_wait"
    assert restored.usage_complete is False
    assert restored.incomplete_usage_reason == "timed_out_vendor_spend_unsettled"


def test_incomplete_timed_out_trials_stay_in_denominators_and_suppress_projection() -> (
    None
):
    samples = [
        RunSample(
            domain="research",
            outcome="succeeded",
            ledger_cost_usd=Decimal("0.10"),
            wall_seconds=10.0,
            claims=4,
            case_id="r1",
            origin_id="origin-r1",
            run_id="run-1",
            trial_id="r1:t1:run-1",
        ),
        RunSample(
            domain="research",
            outcome="succeeded",
            ledger_cost_usd=Decimal("0.10"),
            wall_seconds=20.0,
            claims=6,
            case_id="r2",
            origin_id="origin-r2",
            run_id="run-2",
            trial_id="r2:t1:run-2",
        ),
        RunSample(
            domain="research",
            outcome="timed_out",
            ledger_cost_usd=None,
            wall_seconds=300.0,
            claims=0,
            case_id="r3",
            origin_id="origin-r3",
            run_id="run-3",
            trial_id="r3:t1:run-3",
            timeout_threshold_seconds=300.0,
            duration_source="runner_observed_wait",
            usage_complete=False,
            incomplete_usage_reason="timed_out_vendor_spend_unsettled",
        ),
    ]

    report = build_report(samples, billed_usd=Decimal("0.30"), gemini_calls=0, seed=7)

    assert report["runs"] == 3
    assert report["total_trials"] == 3
    assert report["complete_case_count"] == 2
    assert report["incomplete_count"] == 1
    assert report["missing_usage_count"] == 1
    assert report["missing_duration_count"] == 0
    assert report["u_a"]["point"] == "0.10"
    assert report["u_a"]["ci90"] is None
    assert report["t_run_seconds"]["mean"] == pytest.approx(110.0)
    assert report["t_run_seconds"]["complete_case_mean"] == pytest.approx(15.0)
    assert report["t_run_seconds"]["complete_case_count"] == 2
    assert report["t_run_seconds"]["incomplete_count"] == 1
    assert report["nightly_agent_seconds"] is None
    assert report["nightly_agent_seconds_suppression_reason"] is not None

    round_tripped = json.loads(json.dumps(report))
    restored_samples = [RunSample.from_dict(item) for item in round_tripped["samples"]]
    assert restored_samples == samples


def test_missing_duration_suppresses_nightly_wall_time_projection() -> None:
    samples = [
        _run("0.10"),
        RunSample(
            domain="research",
            outcome="failed",
            ledger_cost_usd=Decimal("0.10"),
            wall_seconds=None,
            claims=0,
        ),
    ]

    report = build_report(samples, billed_usd=Decimal("0.20"), gemini_calls=0, seed=1)

    assert report["total_trials"] == 2
    assert report["complete_case_count"] == 1
    assert report["incomplete_count"] == 1
    assert report["missing_duration_count"] == 1
    assert report["nightly_agent_seconds"] is None
    assert "missing_duration" in report["nightly_agent_seconds_suppression_reason"]


def test_incomplete_usage_flag_marks_ledger_untrusted_and_suppresses_ci() -> None:
    samples = [
        _run("0.10"),
        RunSample(
            domain="research",
            outcome="succeeded",
            ledger_cost_usd=Decimal("0.05"),
            wall_seconds=12.0,
            claims=2,
            usage_complete=False,
            incomplete_usage_reason="unknown_usage_calls=1",
        ),
    ]

    unit = agent_unit_cost(samples, billed_usd=Decimal("0.20"))
    report = build_report(samples, billed_usd=Decimal("0.20"), gemini_calls=0, seed=3)

    assert unit.unpriced_runs == 1
    assert unit.ledger_untrusted is True
    assert report["missing_usage_count"] == 1
    assert report["u_a"]["ci90"] is None
    assert report["nightly_agent_seconds"] is None


def test_report_preserves_conditional_allocation_and_experiment_provenance_labels() -> (
    None
):
    samples = [_run("0.10"), _run("0.20")]

    report = build_report(samples, billed_usd=Decimal("0.30"), gemini_calls=0, seed=5)

    assert report["u_a"]["allocation_method"] == "conditional_ledger_proportion"
    assert (
        report["u_a"]["inference_claim"]
        == "cost_allocation_only_no_correctness_inference"
    )
    provenance = report["provenance"]
    assert provenance["router_mode"] == "pinned_plan_router"
    assert provenance["live_masr_routing_bypassed"] is True
    assert provenance["judge_enabled"] is False
    assert provenance["allocation_method"] == "conditional_ledger_proportion"
    assert (
        provenance["inference_claim"] == "cost_allocation_only_no_correctness_inference"
    )
    assert provenance["price_assumptions"]["source"]
    assert provenance["price_assumptions"]["as_of_date"]


@pytest.mark.parametrize("outcome", ["timed_out", "cancelled"])
def test_incomplete_outcome_forces_usage_incomplete_even_with_ledger_cost(
    outcome: str,
) -> None:
    sample = RunSample(
        domain="research",
        outcome=outcome,
        ledger_cost_usd=Decimal("0.04"),
        wall_seconds=45.0,
        claims=0,
    )

    assert sample.usage_complete is False
    assert sample.incomplete_usage_reason == "cancelled_or_timed_out_unsettled"
    assert sample.duration_source == "runner_observed_wait"

    unit = agent_unit_cost([_run("0.10"), sample], billed_usd=Decimal("0.20"))
    assert unit.unpriced_runs == 1
    assert unit.ledger_untrusted is True
