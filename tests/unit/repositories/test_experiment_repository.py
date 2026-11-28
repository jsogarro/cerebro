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


@pytest.mark.asyncio
async def test_same_experiment_name_allowed_across_orgs_and_sql_scoped() -> None:
    from sqlalchemy import event
    from sqlalchemy.exc import IntegrityError

    catalog = get_test_workflow_catalog()
    async with _sqlite_factory() as factory:
        async with factory() as session:
            repo = ExperimentRepository(session, catalog=catalog)
            exp_a = await repo.create_experiment(
                organization_id=ORG_A,
                name="shared-routing-ab",
                experiment_type=ExperimentType.ROUTING,
                variants=_two_arm_specs(),
                target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                status=ExperimentStatus.RUNNING,
            )
            exp_b = await repo.create_experiment(
                organization_id=ORG_B,
                name="shared-routing-ab",
                experiment_type=ExperimentType.ROUTING,
                variants=_two_arm_specs(),
                target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                status=ExperimentStatus.RUNNING,
            )
            assert exp_a.id != exp_b.id
            assert exp_a.organization_id == ORG_A
            assert exp_b.organization_id == ORG_B
            await session.commit()

            # Same org duplicate name still fails closed on uq_experiments_org_name.
            with pytest.raises(IntegrityError):
                async with session.begin_nested():
                    await repo.create_experiment(
                        organization_id=ORG_A,
                        name="shared-routing-ab",
                        experiment_type=ExperimentType.ROUTING,
                        variants=_two_arm_specs(),
                        status=ExperimentStatus.RUNNING,
                    )

        # Verify SQL-level organization_id predicate is emitted on list/find queries.
        executed_sql: list[str] = []
        async with factory() as session:
            sync_engine = session.get_bind()

            def _capture(conn, cursor, statement, parameters, context, executemany):
                executed_sql.append(statement)

            event.listen(sync_engine, "before_cursor_execute", _capture)
            try:
                repo = ExperimentRepository(session, catalog=catalog)
                org_b_rows = await repo.list_experiments(organization_id=ORG_B)
                assert [r.id for r in org_b_rows] == [exp_b.id]
            finally:
                event.remove(sync_engine, "before_cursor_execute", _capture)

        assert any(
            "FROM experiments" in stmt and "organization_id" in stmt
            for stmt in executed_sql
        )


@pytest.mark.asyncio
async def test_record_outcome_rejects_variant_mismatch_and_dedupes_via_db_index() -> (
    None
):
    from sqlalchemy.exc import IntegrityError

    catalog = get_test_workflow_catalog()
    async with _sqlite_factory() as factory, factory() as session:
        repo = ExperimentRepository(session, catalog=catalog)
        exp = await repo.create_experiment(
            organization_id=ORG_A,
            name="outcome-variant-check",
            experiment_type=ExperimentType.ROUTING,
            variants=_two_arm_specs(),
            status=ExperimentStatus.RUNNING,
        )
        variants = await repo.list_variants(exp.id, organization_id=ORG_A)
        assigned = await repo.assign_subject(
            experiment_id=exp.id,
            organization_id=ORG_A,
            subject_id="subject-mismatch",
        )
        assert assigned is not None
        other_variant = next(v for v in variants if v.id != assigned.variant_id)
        await _seed_run(session, run_id="run-mismatch", organization_id=ORG_A)
        await _seed_run(session, run_id="run-dedupe", organization_id=ORG_A)

        with pytest.raises(ValueError, match="belongs to variant"):
            await repo.append_outcome(
                experiment_id=exp.id,
                variant_id=other_variant.id,
                assignment_id=assigned.assignment_id,
                organization_id=ORG_A,
                run_id="run-mismatch",
                execution_status=RunStatus.SUCCEEDED.value,
            )

        row1, created1 = await repo.append_outcome(
            experiment_id=exp.id,
            variant_id=assigned.variant_id,
            assignment_id=assigned.assignment_id,
            organization_id=ORG_A,
            run_id="run-dedupe",
            execution_status=RunStatus.SUCCEEDED.value,
        )
        assert created1 is True
        assert row1.run_id == "run-dedupe"
        assert row1.organization_id == ORG_A

        row2, created2 = await repo.append_outcome(
            experiment_id=exp.id,
            variant_id=assigned.variant_id,
            assignment_id=assigned.assignment_id,
            organization_id=ORG_A,
            run_id="run-dedupe",
            execution_status=RunStatus.SUCCEEDED.value,
        )
        assert created2 is False
        assert row2.id == row1.id

        # Partial unique index enforces uniqueness directly in the database.
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(
                    ExperimentResult(
                        organization_id=ORG_A,
                        run_id="run-dedupe",
                        experiment_id=exp.id,
                        variant_id=assigned.variant_id,
                        assignment_id=assigned.assignment_id,
                        metric_name="run_outcome",
                        metric_value=1.0,
                        metadata_={"run_id": "run-dedupe"},
                        context={},
                    )
                )
                await session.flush()


@pytest.mark.asyncio
async def test_schedule_windows_and_assignment_race_edge_cases() -> None:
    from datetime import timedelta

    from sqlalchemy.exc import IntegrityError

    catalog = get_test_workflow_catalog()
    now_naive = datetime.now(UTC).replace(tzinfo=None)
    async with _sqlite_factory() as factory, factory() as session:
        repo = ExperimentRepository(session, catalog=catalog)
        future_exp = await repo.create_experiment(
            organization_id=ORG_A,
            name="future-exp",
            experiment_type=ExperimentType.ROUTING,
            variants=_two_arm_specs(),
            target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            status=ExperimentStatus.RUNNING,
            start_date=now_naive + timedelta(hours=1),
        )
        expired_exp = await repo.create_experiment(
            organization_id=ORG_A,
            name="expired-exp",
            experiment_type=ExperimentType.ROUTING,
            variants=_two_arm_specs(),
            target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            status=ExperimentStatus.RUNNING,
            start_date=now_naive - timedelta(hours=2),
            end_date=now_naive - timedelta(hours=1),
        )
        assert (
            await repo.assign_subject(
                experiment_id=future_exp.id,
                organization_id=ORG_A,
                subject_id="u-1",
            )
            is None
        )
        assert (
            await repo.assign_subject(
                experiment_id=expired_exp.id,
                organization_id=ORG_A,
                subject_id="u-1",
            )
            is None
        )
        assert (
            await repo.find_active_experiment(
                organization_id=ORG_A,
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            )
            is None
        )

        # Soft-deleted assignment collision re-raises IntegrityError cleanly (never NoResultFound).
        live_exp = await repo.create_experiment(
            organization_id=ORG_A,
            name="soft-del-race-exp",
            experiment_type=ExperimentType.ROUTING,
            variants=_two_arm_specs(),
            status=ExperimentStatus.RUNNING,
        )
        first = await repo.assign_subject(
            experiment_id=live_exp.id,
            organization_id=ORG_A,
            subject_id="soft-deleted-subject",
        )
        assert first is not None
        row = (
            await session.execute(
                select(ExperimentAssignment).where(
                    ExperimentAssignment.id == first.assignment_id
                )
            )
        ).scalar_one()
        row.soft_delete()
        await session.flush()

        with pytest.raises(IntegrityError):
            await repo.assign_subject(
                experiment_id=live_exp.id,
                organization_id=ORG_A,
                subject_id="soft-deleted-subject",
            )


@pytest.mark.asyncio
async def test_create_experiment_weight_and_target_workflow_validation() -> None:
    catalog = get_test_workflow_catalog()
    async with _sqlite_factory() as factory, factory() as session:
        repo = ExperimentRepository(session, catalog=catalog)

        # Overflowing / >100% weight sums rejected.
        with pytest.raises(ValueError, match="allocation_percentage"):
            await repo.create_experiment(
                organization_id=ORG_A,
                name="overflow-weights",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="a",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        allocation_percentage=1e308,
                    ),
                    ExperimentVariantSpec(
                        name="b",
                        workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
                        workflow_version="2",
                        allocation_percentage=1e308,
                    ),
                ],
            )
        with pytest.raises(ValueError, match="sum"):
            await repo.create_experiment(
                organization_id=ORG_A,
                name="over-100-weights",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="a",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        allocation_percentage=60.0,
                    ),
                    ExperimentVariantSpec(
                        name="b",
                        workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
                        workflow_version="2",
                        allocation_percentage=60.0,
                    ),
                ],
            )

        # Unadmitted target_workflow_id rejected fail-closed.
        with pytest.raises(UnadmittedExperimentVariantError):
            await repo.create_experiment(
                organization_id=ORG_A,
                name="bad-target-wf",
                experiment_type=ExperimentType.ROUTING,
                variants=_two_arm_specs(),
                target_workflow_id="research.unknown-target",
            )

        # Pinned target_workflow_version must NOT match workflow_version=None.
        pinned = await repo.create_experiment(
            organization_id=ORG_A,
            name="pinned-version-exp",
            experiment_type=ExperimentType.ROUTING,
            variants=_two_arm_specs(),
            target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            target_workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
            status=ExperimentStatus.RUNNING,
        )
        assert (
            await repo.find_active_experiment(
                organization_id=ORG_A,
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_version=None,
            )
            is None
        )
        matched = await repo.find_active_experiment(
            organization_id=ORG_A,
            workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
        )
        assert matched is not None and matched.id == pinned.id


def test_bucket_normalization_upper_bound_and_assignment_key_disjointness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    from src.repositories.experiment_repository import _assignment_key

    exp_uuid = uuid.UUID("11111111-2222-3333-4444-555555555555")
    b_uuid = compute_assignment_bucket(
        organization_id=ORG_A, subject_id="alice", experiment_id=exp_uuid
    )
    b_upper_hex = compute_assignment_bucket(
        organization_id=ORG_A,
        subject_id="alice",
        experiment_id="11111111222233334444555555555555".upper(),
    )
    assert b_uuid == b_upper_hex

    # Even if SHA-256 outputs all 0xFF bytes, bucket stays strictly < 1.0.
    class _MaxDigest:
        def digest(self) -> bytes:
            return b"\xff" * 32

    monkeypatch.setattr(hashlib, "sha256", lambda _data: _MaxDigest())
    max_bucket = compute_assignment_bucket(
        organization_id=ORG_A, subject_id="alice", experiment_id=exp_uuid
    )
    assert 0.0 <= max_bucket < 1.0
    monkeypatch.undo()

    # Namespace separation prevents collision between literal "sha256:..." and long subjects.
    long_subject = "x" * 300
    long_key = _assignment_key(ORG_A, long_subject)
    assert long_key.startswith(f"{ORG_A}:sha256:")
    spoof_subject = "sha256:" + hashlib.sha256(long_subject.encode()).hexdigest()
    short_key = _assignment_key(ORG_A, spoof_subject)
    assert short_key.startswith(f"{ORG_A}:raw:")
    assert short_key != long_key


def test_experiment_tenancy_migration_upgrade_and_downgrade_sqlite(
    tmp_path: pytest.TempPathFactory,
) -> None:
    import importlib.util
    from pathlib import Path

    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from sqlalchemy import create_engine, inspect

    migration_path = (
        Path(__file__).resolve().parents[3]
        / "alembic"
        / "versions"
        / "d8f2a9c4b6e1_add_experiment_tenancy_and_run_uniqueness.py"
    )
    migration_source = migration_path.read_text()
    assert "json_typeof(config) = 'object'" in migration_source
    assert "json_typeof(metadata) = 'object'" in migration_source
    assert "config ?" not in migration_source
    assert "metadata ?" not in migration_source

    spec = importlib.util.spec_from_file_location("exp_tenancy_mig", migration_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    db_path = Path(str(tmp_path)) / "mig.db"
    engine = create_engine(f"sqlite:///{db_path}")
    # Seed the pre-migration shape of the 5 experiment tables.
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE experiments (id CHAR(36) PRIMARY KEY, name VARCHAR(255) NOT NULL, status VARCHAR(50) NOT NULL)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE experiment_variants (id CHAR(36) PRIMARY KEY, experiment_id CHAR(36) NOT NULL)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE experiment_assignments (id CHAR(36) PRIMARY KEY, experiment_id CHAR(36) NOT NULL)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE experiment_results (id CHAR(36) PRIMARY KEY, experiment_id CHAR(36) NOT NULL, metric_name VARCHAR(100) NOT NULL, deleted_at DATETIME)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE experiment_analyses (id CHAR(36) PRIMARY KEY, experiment_id CHAR(36) NOT NULL)"
        )

    with engine.begin() as conn:
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            mod.upgrade()

    insp = inspect(engine)
    for table in mod.EXPERIMENT_TABLES:
        cols = {c["name"] for c in insp.get_columns(table)}
        assert "organization_id" in cols
    result_cols = {c["name"] for c in insp.get_columns("experiment_results")}
    assert "run_id" in result_cols
    result_indexes = {i["name"] for i in insp.get_indexes("experiment_results")}
    assert "uq_experiment_result_exp_metric_run" in result_indexes

    with engine.begin() as conn:
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            mod.downgrade()

    insp_after = inspect(engine)
    for table in mod.EXPERIMENT_TABLES:
        cols = {c["name"] for c in insp_after.get_columns(table)}
        assert "organization_id" not in cols
    assert "run_id" not in {
        c["name"] for c in insp_after.get_columns("experiment_results")
    }
    engine.dispose()
