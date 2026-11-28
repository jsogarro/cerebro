"""Unit and SQLite DB tests for ExperimentRepository (online A/B experiments)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    DEFAULT_RESEARCH_WORKFLOW_VERSION,
    TEST_DEBATE_WORKFLOW_ID,
    TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
    get_test_workflow_catalog,
    get_workflow_catalog,
)
from src.core.contracts import EvaluationResult, EvaluationStatus, Run, RunStatus
from src.models.db.base import Base
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.experiment import (
    AllocationStrategy,
    Experiment,
    ExperimentAnalysis,
    ExperimentAssignment,
    ExperimentResult,
    ExperimentStatus,
    ExperimentType,
    ExperimentVariant,
)
from src.models.db.run_lifecycle import AgentRun
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from src.repositories.experiment_repository import (
    ExperimentRepository,
    ExperimentVariantSpec,
    UnadmittedExperimentVariantError,
    compute_assignment_bucket,
)
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.tenant_scope import (
    MissingOrganizationContextError,
    TenantMismatchError,
)

ORG_A = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
ORG_B = uuid.UUID("00000000-0000-0000-0000-0000000000bb")
NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


@asynccontextmanager
async def _sqlite_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    tables = [
        Base.metadata.tables[t.__tablename__]
        for t in (
            AgentRun,
            AgentEvaluationResult,
            Experiment,
            ExperimentVariant,
            ExperimentAssignment,
            ExperimentResult,
            ExperimentAnalysis,
        )
    ]
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=tables)
    try:
        yield async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    finally:
        await engine.dispose()


async def _seed_run(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
    status: RunStatus = RunStatus.SUCCEEDED,
) -> None:
    run = Run(
        run_id=run_id,
        tenant_id=str(organization_id),
        workflow_definition_id=DEFAULT_RESEARCH_WORKFLOW_ID,
        workflow_definition_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
        routing_policy_id="research.single-worker.policy",
        routing_policy_version="1",
        idempotency_key=f"idem-{run_id}",
        requested_by="subject-1",
        status=status,
        status_reason="worker failed" if status is RunStatus.FAILED else None,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
        completed_at=NOW,
    )
    await RunLifecycleRepository(session).create_run(
        run, organization_id=organization_id
    )


def _two_arm_specs() -> list[ExperimentVariantSpec]:
    return [
        ExperimentVariantSpec(
            name="control",
            workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
            allocation_percentage=50.0,
            is_control=True,
        ),
        ExperimentVariantSpec(
            name="treatment",
            workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            workflow_version="2",
            allocation_percentage=50.0,
            is_control=False,
        ),
    ]


@pytest.mark.asyncio
async def test_sticky_hash_assignment_is_deterministic_across_restarts() -> None:
    catalog = get_test_workflow_catalog()

    async with _sqlite_factory() as factory:
        async with factory() as session:
            repo = ExperimentRepository(session, catalog=catalog)
            experiment = await repo.create_experiment(
                organization_id=ORG_A,
                name="org-a-sticky-exp",
                experiment_type=ExperimentType.ROUTING,
                variants=_two_arm_specs(),
                target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                status=ExperimentStatus.RUNNING,
            )
            experiment_id = experiment.id
            await session.commit()

        # First process: assign 25 distinct subjects and confirm both arms get traffic.
        first_pass: dict[str, tuple[uuid.UUID, str]] = {}
        async with factory() as session:
            repo = ExperimentRepository(session, catalog=catalog)
            for idx in range(25):
                subject = f"user-{idx:03d}"
                assigned = await repo.assign_subject(
                    experiment_id=experiment_id,
                    organization_id=ORG_A,
                    subject_id=subject,
                )
                assert assigned is not None
                first_pass[subject] = (assigned.variant_id, assigned.variant_name)
            await session.commit()

        assert len({name for _, name in first_pass.values()}) == 2

        # Simulated process restart: brand-new ExperimentRepository instance & session.
        async with factory() as session:
            restarted_repo = ExperimentRepository(session, catalog=catalog)
            for subject, expected in first_pass.items():
                reassigned = await restarted_repo.assign_subject(
                    experiment_id=experiment_id,
                    organization_id=ORG_A,
                    subject_id=subject,
                )
                assert reassigned is not None
                assert (reassigned.variant_id, reassigned.variant_name) == expected

            # Idempotent persistence: exactly 25 rows, never duplicated.
            count = (
                await session.execute(
                    select(func.count()).select_from(ExperimentAssignment)
                )
            ).scalar_one()
            assert count == 25

        # Even if the persisted assignment row is cleared (cold hash recomputation
        # across restarts), the SHA-256 hash produces the exact same arm for every subject.
        async with factory() as session:
            await session.execute(ExperimentAssignment.__table__.delete())
            await session.commit()

        async with factory() as session:
            cold_repo = ExperimentRepository(session, catalog=catalog)
            for subject, expected in first_pass.items():
                recomputed = await cold_repo.assign_subject(
                    experiment_id=experiment_id,
                    organization_id=ORG_A,
                    subject_id=subject,
                )
                assert recomputed is not None
                assert (recomputed.variant_id, recomputed.variant_name) == expected
            await session.commit()


def test_assignment_bucket_is_deterministic_and_scoped() -> None:
    exp_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
    b1 = compute_assignment_bucket(
        organization_id=ORG_A, subject_id="alice", experiment_id=exp_id
    )
    b2 = compute_assignment_bucket(
        organization_id=ORG_A, subject_id="alice", experiment_id=exp_id
    )
    b_other_org = compute_assignment_bucket(
        organization_id=ORG_B, subject_id="alice", experiment_id=exp_id
    )
    assert 0.0 <= b1 < 1.0
    assert b1 == b2
    assert b1 != b_other_org


@pytest.mark.asyncio
async def test_unadmitted_catalog_workflow_or_policy_is_rejected_fail_closed() -> None:
    prod_catalog = get_workflow_catalog()
    test_catalog = get_test_workflow_catalog()

    async with _sqlite_factory() as factory, factory() as session:
        repo = ExperimentRepository(session, catalog=prod_catalog)

        # Unknown workflow id rejected at creation.
        with pytest.raises(UnadmittedExperimentVariantError):
            await repo.create_experiment(
                organization_id=ORG_A,
                name="bad-unknown-wf",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="control",
                        workflow_id="research.does-not-exist",
                        allocation_percentage=100.0,
                        is_control=True,
                    )
                ],
                status=ExperimentStatus.RUNNING,
            )

        # Test-only workflow rejected against production catalog.
        with pytest.raises(UnadmittedExperimentVariantError):
            await repo.create_experiment(
                organization_id=ORG_A,
                name="bad-test-only-in-prod",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="treatment",
                        workflow_id=TEST_DEBATE_WORKFLOW_ID,
                        workflow_version="2",
                        allocation_percentage=100.0,
                    )
                ],
                status=ExperimentStatus.RUNNING,
            )

        # Mismatched routing policy id rejected fail-closed.
        with pytest.raises(UnadmittedExperimentVariantError):
            await repo.create_experiment(
                organization_id=ORG_A,
                name="bad-policy-mismatch",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="control",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
                        routing_policy_id="forged.policy",
                        allocation_percentage=100.0,
                    )
                ],
                status=ExperimentStatus.RUNNING,
            )

        # Variant admitted under test_catalog is rejected if later assigned
        # under prod_catalog where that workflow is not admitted.
        test_repo = ExperimentRepository(session, catalog=test_catalog)
        exp = await test_repo.create_experiment(
            organization_id=ORG_A,
            name="test-only-exp",
            experiment_type=ExperimentType.ROUTING,
            variants=[
                ExperimentVariantSpec(
                    name="treatment",
                    workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
                    workflow_version="2",
                    allocation_percentage=100.0,
                )
            ],
            status=ExperimentStatus.RUNNING,
        )
        await session.commit()

        with pytest.raises(UnadmittedExperimentVariantError):
            await repo.assign_subject(
                experiment_id=exp.id,
                organization_id=ORG_A,
                subject_id="user-1",
            )


@pytest.mark.asyncio
async def test_outcome_uses_p10_evaluation_and_marks_missing_as_not_attempted() -> None:
    catalog = get_test_workflow_catalog()

    async with _sqlite_factory() as factory, factory() as session:
        repo = ExperimentRepository(session, catalog=catalog)
        exp = await repo.create_experiment(
            organization_id=ORG_A,
            name="outcome-eval-exp",
            experiment_type=ExperimentType.ROUTING,
            variants=_two_arm_specs(),
            status=ExperimentStatus.RUNNING,
        )
        assigned = await repo.assign_subject(
            experiment_id=exp.id,
            organization_id=ORG_A,
            subject_id="subject-eval",
        )
        assert assigned is not None

        await _seed_run(session, run_id="run-with-eval", organization_id=ORG_A)
        await _seed_run(session, run_id="run-no-eval", organization_id=ORG_A)
        await _seed_run(
            session,
            run_id="run-failed",
            organization_id=ORG_A,
            status=RunStatus.FAILED,
        )

        await EvaluationResultRepository(session).append_evaluation(
            EvaluationResult(
                evaluation_result_id="eval-p10-1",
                run_id="run-with-eval",
                evaluator_id="claims.coverage",
                evaluator_version="1.0.0",
                dimension="claims.coverage",
                status=EvaluationStatus.PASSED,
                deterministic=True,
                score=0.875,
                trigger="run.succeeded",
                completed_at=NOW,
            ),
            organization_id=ORG_A,
        )

        # 1. Run with P10-A evaluation row and measured cost.
        res_eval = await repo.record_outcome(
            experiment_id=exp.id,
            variant_id=assigned.variant_id,
            assignment_id=assigned.assignment_id,
            organization_id=ORG_A,
            run_id="run-with-eval",
            execution_status=RunStatus.SUCCEEDED.value,
            latency_ms=320,
            cost_usd=0.045,
            cost_availability="measured",
        )
        assert res_eval.metadata_["run_id"] == "run-with-eval"
        assert res_eval.metadata_["evaluation_status"] == "passed"
        assert res_eval.metadata_["quality_score"] == pytest.approx(0.875)
        assert res_eval.metadata_["evaluator_id"] == "claims.coverage"
        assert res_eval.metadata_["evaluation_result_id"] == "eval-p10-1"
        assert res_eval.metadata_["cost_usd"] == pytest.approx(0.045)
        assert res_eval.metadata_["cost_availability"] == "measured"
        assert res_eval.metadata_["cost_incomplete"] is False

        # Idempotent redelivery returns the same row without duplicating.
        res_eval_dup = await repo.record_outcome(
            experiment_id=exp.id,
            variant_id=assigned.variant_id,
            assignment_id=assigned.assignment_id,
            organization_id=ORG_A,
            run_id="run-with-eval",
            execution_status=RunStatus.SUCCEEDED.value,
            latency_ms=320,
            cost_usd=0.045,
            cost_availability="measured",
        )
        assert res_eval_dup.id == res_eval.id

        # 2. Succeeded run with NO evaluation row -> explicit not_attempted,
        # NEVER passed / 1.0, and unknown cost remains None (NEVER 0.0).
        res_no_eval = await repo.record_outcome(
            experiment_id=exp.id,
            variant_id=assigned.variant_id,
            assignment_id=assigned.assignment_id,
            organization_id=ORG_A,
            run_id="run-no-eval",
            execution_status=RunStatus.SUCCEEDED.value,
            latency_ms=190,
            cost_usd=None,
            cost_availability="unavailable",
        )
        assert res_no_eval.metadata_["run_id"] == "run-no-eval"
        assert res_no_eval.metadata_["evaluation_status"] == "not_attempted"
        assert res_no_eval.metadata_["evaluation_status"] != "passed"
        assert res_no_eval.metadata_["quality_score"] is None
        assert res_no_eval.metadata_["cost_usd"] is None
        assert res_no_eval.metadata_["cost_availability"] == "unavailable"
        assert res_no_eval.metadata_["cost_incomplete"] is True

        # 3. Failed run -> metric_value 0.0, evaluation_status not_attempted.
        res_failed = await repo.record_outcome(
            experiment_id=exp.id,
            variant_id=assigned.variant_id,
            assignment_id=assigned.assignment_id,
            organization_id=ORG_A,
            run_id="run-failed",
            execution_status=RunStatus.FAILED.value,
            cost_usd=None,
            cost_availability="unavailable",
        )
        assert res_failed.metric_value == 0.0
        assert res_failed.metadata_["evaluation_status"] == "not_attempted"

        # 4. Analysis records measured counts with ZERO hardcoded power/FDR/p-value.
        analysis = await repo.record_analysis(
            experiment_id=exp.id,
            organization_id=ORG_A,
            analysis_type="interim",
        )
        await session.commit()

        results = analysis.results
        variant_name = assigned.variant_name
        assert results["sample_sizes"][variant_name] == 3
        assert results["completion_rates"][variant_name] == pytest.approx(2 / 3)
        assert results["not_attempted_counts"][variant_name] == 2
        assert results["evaluation_counts"][variant_name] == {
            "passed": 1,
            "failed": 0,
            "not_attempted": 2,
        }
        assert results["evaluated_pass_rates"][variant_name] == pytest.approx(1.0)
        assert results["cost_summary"][variant_name]["measured_count"] == 1
        assert results["cost_summary"][variant_name]["unknown_count"] == 2
        assert results["cost_summary"][variant_name]["mean_cost_usd"] == pytest.approx(
            0.045
        )
        # No hardcoded statistical power, FDR, or fabricated p-values.
        for forbidden in (
            "power",
            "statistical_power",
            "fdr",
            "false_discovery_rate",
            "p_value",
        ):
            assert forbidden not in results
        assert analysis.confidence_score is None


@pytest.mark.asyncio
async def test_tenant_isolation_between_org_a_and_org_b() -> None:
    catalog = get_test_workflow_catalog()

    async with _sqlite_factory() as factory, factory() as session:
        repo = ExperimentRepository(session, catalog=catalog)

        with pytest.raises(MissingOrganizationContextError):
            await repo.list_experiments(organization_id=None)

        exp_a = await repo.create_experiment(
            organization_id=ORG_A,
            name="tenant-a-exp",
            experiment_type=ExperimentType.ROUTING,
            variants=_two_arm_specs(),
            target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            status=ExperimentStatus.RUNNING,
        )
        exp_b = await repo.create_experiment(
            organization_id=ORG_B,
            name="tenant-b-exp",
            experiment_type=ExperimentType.ROUTING,
            variants=_two_arm_specs(),
            target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            status=ExperimentStatus.RUNNING,
        )
        await _seed_run(session, run_id="run-org-a", organization_id=ORG_A)
        await _seed_run(session, run_id="run-org-b", organization_id=ORG_B)

        # Tenant B cannot see Tenant A's experiment.
        assert await repo.get_experiment(exp_a.id, organization_id=ORG_B) is None
        org_b_exps = await repo.list_experiments(organization_id=ORG_B)
        assert [e.id for e in org_b_exps] == [exp_b.id]

        # Tenant B cannot assign into Tenant A's experiment.
        with pytest.raises(TenantMismatchError):
            await repo.assign_subject(
                experiment_id=exp_a.id,
                organization_id=ORG_B,
                subject_id="user-b",
            )

        # Tenant A assignment works; Tenant A cannot attach Tenant B's run.
        assign_a = await repo.assign_subject(
            experiment_id=exp_a.id,
            organization_id=ORG_A,
            subject_id="user-a",
        )
        assert assign_a is not None
        with pytest.raises(TenantMismatchError):
            await repo.record_outcome(
                experiment_id=exp_a.id,
                variant_id=assign_a.variant_id,
                assignment_id=assign_a.assignment_id,
                organization_id=ORG_A,
                run_id="run-org-b",
                execution_status=RunStatus.SUCCEEDED.value,
            )

        # Tenant B cannot analyze Tenant A's experiment.
        with pytest.raises(TenantMismatchError):
            await repo.record_analysis(
                experiment_id=exp_a.id,
                organization_id=ORG_B,
            )

        # Active experiment resolution stays strictly within caller's org.
        found_a = await repo.find_active_experiment(
            organization_id=ORG_A,
            workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
        )
        found_b = await repo.find_active_experiment(
            organization_id=ORG_B,
            workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
        )
        assert found_a is not None and found_a.id == exp_a.id
        assert found_b is not None and found_b.id == exp_b.id
        assert exp_a.allocation_strategy is AllocationStrategy.DETERMINISTIC
        await session.commit()
