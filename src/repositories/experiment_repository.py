"""Minimal, tenant-scoped repository over the five experiment tables.

Provides sticky deterministic SHA-256 variant assignment, fail-closed workflow
catalog enforcement, P10-A evaluation-backed outcome recording (never lexical
scoring, never coercing missing evaluations to passes or unknown cost to 0.0),
and honest summary analyses without hardcoded power or FDR figures.

Nothing here commits; rows land in the caller's transaction.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.services.workflow_catalog import (
    ExecutableWorkflowCatalog,
    WorkflowCatalogEntry,
    get_workflow_catalog,
)
from src.core.contracts import EvaluationStatus, RunStatus
from src.core.evaluation.events import EVALUATION_TRIGGER_EVENT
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
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from src.repositories.tenant_scope import (
    TenantMismatchError,
    get_run_organization_id,
    normalize_organization_id,
)

OrganizationId = uuid.UUID | str | None

RUN_OUTCOME_METRIC_NAME = "run_outcome"
NOT_ATTEMPTED_EVALUATION_STATUS = "not_attempted"
_VERDICT_STATUSES = frozenset(
    {EvaluationStatus.PASSED.value, EvaluationStatus.FAILED.value}
)
_MAX_TOTAL_ALLOCATION_PERCENTAGE = 100.0 + 1e-6


class UnadmittedExperimentVariantError(ValueError):
    """Raised when an experiment variant names an unadmitted workflow or policy."""


@dataclass(frozen=True)
class ExperimentVariantSpec:
    """Declarative specification for one variant arm of an experiment."""

    name: str
    workflow_id: str
    allocation_percentage: float
    workflow_version: str | None = None
    routing_policy_id: str | None = None
    routing_policy_version: str | None = None
    is_control: bool = False
    description: str | None = None
    parameters: dict[str, Any] | None = None


@dataclass(frozen=True)
class ExperimentAssignmentRecord:
    """Sticky variant assignment returned for a subject in an active experiment."""

    assignment_id: uuid.UUID
    experiment_id: uuid.UUID
    experiment_name: str
    variant_id: uuid.UUID
    variant_name: str
    is_control: bool
    workflow_id: str
    workflow_version: str
    routing_policy_id: str
    routing_policy_version: str
    subject_id: str
    organization_id: str
    reused: bool

    def to_metadata(self) -> dict[str, Any]:
        """Serialize assignment details for run snapshots and event payloads."""
        return {
            "assignment_id": str(self.assignment_id),
            "experiment_id": str(self.experiment_id),
            "experiment_name": self.experiment_name,
            "variant_id": str(self.variant_id),
            "variant_name": self.variant_name,
            "is_control": self.is_control,
            "workflow_id": self.workflow_id,
            "workflow_version": self.workflow_version,
            "routing_policy_id": self.routing_policy_id,
            "routing_policy_version": self.routing_policy_version,
            "subject_id": self.subject_id,
            "organization_id": self.organization_id,
        }


def _naive_utc_now() -> datetime:
    """Naive UTC timestamp matching the experiment tables' TIMESTAMP columns."""
    return datetime.now(UTC).replace(tzinfo=None)


def _normalize_experiment_id(experiment_id: uuid.UUID | str) -> uuid.UUID:
    if isinstance(experiment_id, uuid.UUID):
        return experiment_id
    return uuid.UUID(str(experiment_id))


def compute_assignment_bucket(
    *,
    organization_id: uuid.UUID | str,
    subject_id: str,
    experiment_id: uuid.UUID | str,
    salt: str = "",
) -> float:
    """Return a deterministic SHA-256 bucket strictly in ``[0.0, 1.0)``."""
    org_str = str(normalize_organization_id(organization_id))
    exp_str = str(_normalize_experiment_id(experiment_id))
    prefix = f"{salt}\x1f" if salt else ""
    payload = f"{prefix}{org_str}\x1f{subject_id}\x1f{exp_str}".encode()
    digest = hashlib.sha256(payload).digest()
    # Shift to 53 bits so IEEE-754 float64 division never rounds up to 1.0.
    u53 = int.from_bytes(digest[:8], byteorder="big", signed=False) >> 11
    return u53 / (1 << 53)


def _assignment_key(organization_id: uuid.UUID, subject_id: str) -> str:
    """Build a bounded, namespace-separated key for ``experiment_assignments``."""
    raw = f"{organization_id}:raw:{subject_id}"
    if len(raw) <= 255:
        return raw
    digest = hashlib.sha256(subject_id.encode()).hexdigest()
    return f"{organization_id}:sha256:{digest}"


def _is_within_schedule(experiment: Experiment, now: datetime) -> bool:
    if experiment.start_date is not None and experiment.start_date > now:
        return False
    return not (experiment.end_date is not None and experiment.end_date < now)


def _select_variant_for_bucket(
    variants: Sequence[ExperimentVariant],
    bucket: float,
) -> ExperimentVariant:
    """Map a ``[0.0, 1.0)`` bucket onto sorted variants by allocation weight."""
    ordered = sorted(variants, key=lambda v: (str(v.name), str(v.id)))
    total_weight = sum(float(v.allocation_percentage) for v in ordered)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError("experiment variants must have positive finite weights")
    target = bucket * total_weight
    cumulative = 0.0
    for variant in ordered:
        cumulative += float(variant.allocation_percentage)
        if target < cumulative:
            return variant
    return ordered[-1]


def _select_p10_evaluation(
    rows: Sequence[AgentEvaluationResult],
) -> AgentEvaluationResult | None:
    """Pick one deterministic P10-A verdict row conservatively, or ``None``."""
    candidates = [
        row
        for row in rows
        if row.status in _VERDICT_STATUSES
        and (
            row.score is None or (math.isfinite(row.score) and 0.0 <= row.score <= 1.0)
        )
    ]
    if not candidates:
        return None
    # Prefer failed verdicts first, then lowest score, with stable tie-breaking.
    candidates.sort(
        key=lambda row: (
            0 if row.status == EvaluationStatus.FAILED.value else 1,
            float(row.score) if row.score is not None else 1.0,
            row.evaluator_id,
            row.evaluator_version,
            row.evaluation_result_id,
        )
    )
    return candidates[0]


class ExperimentRepository:
    """Tenant-scoped persistence and sticky assignment over the experiment tables."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        catalog: ExecutableWorkflowCatalog | None = None,
    ) -> None:
        self.session = session
        self._explicit_catalog = catalog

    def _catalog(self) -> ExecutableWorkflowCatalog:
        return (
            self._explicit_catalog
            if self._explicit_catalog is not None
            else get_workflow_catalog()
        )

    def _validate_admitted_variant(
        self,
        *,
        workflow_id: str | None,
        workflow_version: str | None,
        routing_policy_id: str | None,
        routing_policy_version: str | None,
    ) -> WorkflowCatalogEntry:
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            raise UnadmittedExperimentVariantError(
                "experiment variant must specify an admitted catalog workflow_id"
            )
        entry = self._catalog().resolve(workflow_id.strip(), workflow_version)
        if entry is None:
            raise UnadmittedExperimentVariantError(
                f"workflow {workflow_id!r} (version={workflow_version!r}) is not "
                "admitted in the workflow catalog"
            )
        policy = entry.routing_policy
        if (
            routing_policy_id is not None
            and routing_policy_id != policy.routing_policy_id
        ):
            raise UnadmittedExperimentVariantError(
                f"routing policy {routing_policy_id!r} does not match admitted "
                f"workflow policy {policy.routing_policy_id!r}"
            )
        if (
            routing_policy_version is not None
            and routing_policy_version != policy.routing_policy_version
        ):
            raise UnadmittedExperimentVariantError(
                f"routing policy version {routing_policy_version!r} does not match "
                f"admitted policy version {policy.routing_policy_version!r}"
            )
        return entry

    def _validate_variant_row(self, variant: ExperimentVariant) -> WorkflowCatalogEntry:
        cfg: dict[str, Any] = variant.config if isinstance(variant.config, dict) else {}
        return self._validate_admitted_variant(
            workflow_id=cfg.get("workflow_id"),
            workflow_version=cfg.get("workflow_version"),
            routing_policy_id=cfg.get("routing_policy_id"),
            routing_policy_version=cfg.get("routing_policy_version"),
        )

    async def _experiments_table_available(self) -> bool:
        """Guard partial-table SQLite unit tests without hiding Postgres errors."""
        bind = self.session.get_bind()
        if bind is None or bind.dialect.name != "sqlite":
            return True
        row = (
            await self.session.execute(
                text(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type='table' AND name='experiments'"
                )
            )
        ).first()
        return row is not None

    async def _load_owned_experiment(
        self, experiment_id: uuid.UUID, *, organization_id: OrganizationId
    ) -> Experiment:
        org = normalize_organization_id(organization_id)
        experiment = (
            await self.session.execute(
                select(Experiment).where(
                    Experiment.id == experiment_id,
                    Experiment.deleted_at.is_(None),
                )
            )
        ).scalar_one_or_none()
        if experiment is None:
            raise ValueError(f"experiment {experiment_id} does not exist")
        if experiment.organization_id != org:
            raise TenantMismatchError(
                f"experiment {experiment_id} does not belong to organization {org}"
            )
        return experiment

    async def create_experiment(
        self,
        *,
        organization_id: OrganizationId,
        name: str,
        experiment_type: ExperimentType,
        variants: Sequence[ExperimentVariantSpec],
        description: str | None = None,
        status: ExperimentStatus = ExperimentStatus.DRAFT,
        traffic_percentage: float = 100.0,
        target_workflow_id: str | None = None,
        target_workflow_version: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        config: dict[str, Any] | None = None,
        metrics: Sequence[str] = (RUN_OUTCOME_METRIC_NAME,),
    ) -> Experiment:
        """Create a tenant-scoped experiment whose every arm is catalog-admitted."""
        org = normalize_organization_id(organization_id)
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("experiment name must not be blank")
        if not math.isfinite(traffic_percentage) or not (
            0.0 <= traffic_percentage <= 100.0
        ):
            raise ValueError("traffic_percentage must be finite and between 0 and 100")
        if not variants:
            raise ValueError("an experiment requires at least one variant")

        if target_workflow_id is not None:
            clean_target = target_workflow_id.strip()
            if (
                not clean_target
                or self._catalog().resolve(clean_target, target_workflow_version)
                is None
            ):
                raise UnadmittedExperimentVariantError(
                    f"target workflow {target_workflow_id!r} "
                    f"(version={target_workflow_version!r}) is not admitted in the "
                    "workflow catalog"
                )
            target_workflow_id = clean_target
        elif target_workflow_version is not None:
            raise ValueError(
                "target_workflow_version requires target_workflow_id to be set"
            )

        seen_names: set[str] = set()
        validated_variants: list[
            tuple[ExperimentVariantSpec, WorkflowCatalogEntry]
        ] = []
        total_weight = 0.0
        for spec in variants:
            v_name = spec.name.strip()
            if not v_name:
                raise ValueError("variant name must not be blank")
            if v_name in seen_names:
                raise ValueError(f"duplicate variant name {v_name!r}")
            seen_names.add(v_name)
            if (
                not math.isfinite(spec.allocation_percentage)
                or spec.allocation_percentage <= 0.0
                or spec.allocation_percentage > 100.0
            ):
                raise ValueError(
                    f"variant {v_name!r} allocation_percentage must be in (0, 100]"
                )
            total_weight += float(spec.allocation_percentage)
            entry = self._validate_admitted_variant(
                workflow_id=spec.workflow_id,
                workflow_version=spec.workflow_version,
                routing_policy_id=spec.routing_policy_id,
                routing_policy_version=spec.routing_policy_version,
            )
            validated_variants.append((spec, entry))

        if (
            not math.isfinite(total_weight)
            or total_weight <= 0.0
            or total_weight > _MAX_TOTAL_ALLOCATION_PERCENTAGE
        ):
            raise ValueError(
                "variant allocation_percentage values must sum to a finite value "
                "in (0, 100]"
            )

        org_str = str(org)
        stored_config: dict[str, Any] = dict(config or {})
        stored_config["organization_id"] = org_str
        if target_workflow_id is not None:
            stored_config["target_workflow_id"] = target_workflow_id
        if target_workflow_version is not None:
            stored_config["target_workflow_version"] = target_workflow_version

        target_segments: dict[str, Any] = {"organization_id": org_str}
        if target_workflow_id is not None:
            target_segments["workflow_id"] = target_workflow_id
        if target_workflow_version is not None:
            target_segments["workflow_version"] = target_workflow_version

        effective_start = (
            start_date
            if start_date is not None
            else (_naive_utc_now() if status is ExperimentStatus.RUNNING else None)
        )
        experiment = Experiment(
            organization_id=org,
            name=clean_name,
            description=description,
            experiment_type=experiment_type,
            status=status,
            allocation_strategy=AllocationStrategy.DETERMINISTIC,
            traffic_percentage=float(traffic_percentage),
            target_segments=target_segments,
            config=stored_config,
            metrics=list(metrics),
            start_date=effective_start,
            end_date=end_date,
        )
        self.session.add(experiment)
        await self.session.flush()

        for spec, entry in validated_variants:
            variant = ExperimentVariant(
                organization_id=org,
                experiment_id=experiment.id,
                name=spec.name.strip(),
                description=spec.description,
                is_control=spec.is_control,
                allocation_percentage=float(spec.allocation_percentage),
                config={
                    "organization_id": org_str,
                    "workflow_id": entry.workflow.workflow_definition_id,
                    "workflow_version": entry.workflow.workflow_version,
                    "routing_policy_id": entry.routing_policy.routing_policy_id,
                    "routing_policy_version": entry.routing_policy.routing_policy_version,
                },
                parameters=dict(spec.parameters or {}),
            )
            self.session.add(variant)

        await self.session.flush()
        await self.session.refresh(experiment)
        return experiment

    async def get_experiment(
        self, experiment_id: uuid.UUID, *, organization_id: OrganizationId
    ) -> Experiment | None:
        """Return one experiment only if it belongs to ``organization_id``."""
        org = normalize_organization_id(organization_id)
        return (
            await self.session.execute(
                select(Experiment).where(
                    Experiment.id == experiment_id,
                    Experiment.organization_id == org,
                    Experiment.deleted_at.is_(None),
                )
            )
        ).scalar_one_or_none()

    async def list_experiments(
        self,
        *,
        organization_id: OrganizationId,
        status: ExperimentStatus | None = None,
    ) -> list[Experiment]:
        """List non-deleted experiments owned by ``organization_id`` in SQL."""
        org = normalize_organization_id(organization_id)
        stmt = select(Experiment).where(
            Experiment.organization_id == org,
            Experiment.deleted_at.is_(None),
        )
        if status is not None:
            stmt = stmt.where(Experiment.status == status)
        stmt = stmt.order_by(Experiment.created_at, Experiment.id)
        return list((await self.session.execute(stmt)).scalars().all())

    async def list_variants(
        self, experiment_id: uuid.UUID, *, organization_id: OrganizationId
    ) -> list[ExperimentVariant]:
        """List variants for a tenant-owned experiment in deterministic order."""
        org = normalize_organization_id(organization_id)
        await self._load_owned_experiment(experiment_id, organization_id=org)
        rows = (
            (
                await self.session.execute(
                    select(ExperimentVariant)
                    .where(
                        ExperimentVariant.organization_id == org,
                        ExperimentVariant.experiment_id == experiment_id,
                        ExperimentVariant.deleted_at.is_(None),
                    )
                    .order_by(ExperimentVariant.name, ExperimentVariant.id)
                )
            )
            .scalars()
            .all()
        )
        return list(rows)

    async def find_active_experiment(
        self,
        *,
        organization_id: OrganizationId,
        workflow_id: str,
        workflow_version: str | None = None,
    ) -> Experiment | None:
        """Find the active running experiment for ``organization_id`` and workflow."""
        org = normalize_organization_id(organization_id)
        if not await self._experiments_table_available():
            return None
        running = await self.list_experiments(
            organization_id=org, status=ExperimentStatus.RUNNING
        )
        now = _naive_utc_now()
        for experiment in running:
            if not _is_within_schedule(experiment, now):
                continue
            cfg = experiment.config if isinstance(experiment.config, dict) else {}
            target_wf = cfg.get("target_workflow_id")
            if target_wf is not None and target_wf != workflow_id:
                continue
            target_ver = cfg.get("target_workflow_version")
            if target_ver is not None and workflow_version != target_ver:
                continue
            return experiment
        return None

    async def assign_subject(
        self,
        *,
        experiment_id: uuid.UUID,
        organization_id: OrganizationId,
        subject_id: str,
        run_id: str | None = None,
    ) -> ExperimentAssignmentRecord | None:
        """Assign ``subject_id`` deterministically to an admitted variant and persist."""
        org = normalize_organization_id(organization_id)
        clean_subject = subject_id.strip()
        if not clean_subject:
            raise ValueError("subject_id must not be blank")

        experiment = await self._load_owned_experiment(
            experiment_id, organization_id=org
        )
        now = _naive_utc_now()
        if experiment.status is not ExperimentStatus.RUNNING or not _is_within_schedule(
            experiment, now
        ):
            return None

        variants = await self.list_variants(experiment_id, organization_id=org)
        if not variants:
            raise ValueError(f"experiment {experiment_id} has no variants")

        # Fail closed if any variant in the experiment is no longer catalog-admitted.
        entries_by_variant: dict[uuid.UUID, WorkflowCatalogEntry] = {}
        for variant in variants:
            entries_by_variant[variant.id] = self._validate_variant_row(variant)
        variant_by_id = {v.id: v for v in variants}

        key = _assignment_key(org, clean_subject)
        existing = (
            await self.session.execute(
                select(ExperimentAssignment).where(
                    ExperimentAssignment.organization_id == org,
                    ExperimentAssignment.experiment_id == experiment_id,
                    ExperimentAssignment.assignment_key == key,
                    ExperimentAssignment.deleted_at.is_(None),
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            chosen = variant_by_id.get(existing.variant_id)
            if chosen is None:
                raise UnadmittedExperimentVariantError(
                    "existing assignment references an inactive or missing variant"
                )
            return self._build_assignment_record(
                assignment=existing,
                experiment=experiment,
                variant=chosen,
                entry=entries_by_variant[chosen.id],
                subject_id=clean_subject,
                organization_id=org,
                reused=True,
            )

        if experiment.traffic_percentage <= 0.0:
            return None
        if experiment.traffic_percentage < 100.0:
            eligibility = compute_assignment_bucket(
                organization_id=org,
                subject_id=clean_subject,
                experiment_id=experiment_id,
                salt="eligibility",
            )
            if eligibility >= (experiment.traffic_percentage / 100.0):
                return None

        bucket = compute_assignment_bucket(
            organization_id=org,
            subject_id=clean_subject,
            experiment_id=experiment_id,
        )
        chosen = _select_variant_for_bucket(variants, bucket)
        entry = entries_by_variant[chosen.id]
        assignment_context: dict[str, Any] = {
            "organization_id": str(org),
            "subject_id": clean_subject,
            "workflow_id": entry.workflow.workflow_definition_id,
            "workflow_version": entry.workflow.workflow_version,
            "routing_policy_id": entry.routing_policy.routing_policy_id,
            "routing_policy_version": entry.routing_policy.routing_policy_version,
        }
        if run_id is not None:
            assignment_context["first_run_id"] = run_id

        row = ExperimentAssignment(
            organization_id=org,
            experiment_id=experiment_id,
            variant_id=chosen.id,
            user_id=clean_subject[:255],
            assignment_key=key,
            context=assignment_context,
            assigned_at=now,
            exposed_at=now,
        )
        try:
            async with self.session.begin_nested():
                self.session.add(row)
                await self.session.flush()
        except IntegrityError:
            raced = (
                await self.session.execute(
                    select(ExperimentAssignment).where(
                        ExperimentAssignment.organization_id == org,
                        ExperimentAssignment.experiment_id == experiment_id,
                        ExperimentAssignment.assignment_key == key,
                        ExperimentAssignment.deleted_at.is_(None),
                    )
                )
            ).scalar_one_or_none()
            if raced is None:
                raise
            raced_variant = variant_by_id.get(raced.variant_id)
            if raced_variant is None:
                raise UnadmittedExperimentVariantError(
                    "existing assignment references an inactive or missing variant"
                ) from None
            return self._build_assignment_record(
                assignment=raced,
                experiment=experiment,
                variant=raced_variant,
                entry=entries_by_variant[raced_variant.id],
                subject_id=clean_subject,
                organization_id=org,
                reused=True,
            )

        await self.session.refresh(row)
        return self._build_assignment_record(
            assignment=row,
            experiment=experiment,
            variant=chosen,
            entry=entry,
            subject_id=clean_subject,
            organization_id=org,
            reused=False,
        )

    async def assign_for_run(
        self,
        *,
        organization_id: OrganizationId,
        subject_id: str,
        workflow_id: str,
        workflow_version: str | None = None,
        run_id: str | None = None,
    ) -> ExperimentAssignmentRecord | None:
        """Resolve sticky assignment for a run if an active experiment exists."""
        experiment = await self.find_active_experiment(
            organization_id=organization_id,
            workflow_id=workflow_id,
            workflow_version=workflow_version,
        )
        if experiment is None:
            return None
        return await self.assign_subject(
            experiment_id=experiment.id,
            organization_id=organization_id,
            subject_id=subject_id,
            run_id=run_id,
        )

    async def append_outcome(
        self,
        *,
        experiment_id: uuid.UUID,
        variant_id: uuid.UUID,
        organization_id: OrganizationId,
        run_id: str,
        execution_status: str,
        assignment_id: uuid.UUID | None = None,
        latency_ms: int | None = None,
        cost_usd: float | None = None,
        cost_availability: str = "unavailable",
        fixture_mode: bool = False,
        allow_evaluation: bool = True,
        evaluation_trigger: str = EVALUATION_TRIGGER_EVENT,
    ) -> tuple[ExperimentResult, bool]:
        """Persist one idempotent run outcome; returns ``(row, created)``."""
        org = normalize_organization_id(organization_id)
        await self._load_owned_experiment(experiment_id, organization_id=org)

        run_org = await get_run_organization_id(self.session, run_id)
        if run_org is None:
            raise ValueError(f"run {run_id!r} does not exist")
        if run_org != org:
            raise TenantMismatchError(
                f"run {run_id!r} does not belong to organization {org}"
            )

        variant = (
            await self.session.execute(
                select(ExperimentVariant).where(
                    ExperimentVariant.organization_id == org,
                    ExperimentVariant.id == variant_id,
                    ExperimentVariant.experiment_id == experiment_id,
                    ExperimentVariant.deleted_at.is_(None),
                )
            )
        ).scalar_one_or_none()
        if variant is None:
            raise ValueError(
                f"variant {variant_id} does not belong to experiment {experiment_id}"
            )

        if assignment_id is not None:
            assignment = (
                await self.session.execute(
                    select(ExperimentAssignment).where(
                        ExperimentAssignment.organization_id == org,
                        ExperimentAssignment.id == assignment_id,
                        ExperimentAssignment.experiment_id == experiment_id,
                        ExperimentAssignment.deleted_at.is_(None),
                    )
                )
            ).scalar_one_or_none()
            if assignment is None:
                raise ValueError(
                    f"assignment {assignment_id} does not belong to "
                    f"experiment {experiment_id}"
                )
            if assignment.variant_id != variant_id:
                raise ValueError(
                    f"assignment {assignment_id} belongs to variant "
                    f"{assignment.variant_id}, not {variant_id}"
                )

        existing = await self._find_run_outcome(
            organization_id=org,
            experiment_id=experiment_id,
            run_id=run_id,
        )
        if existing is not None:
            return existing, False

        evaluation_status = NOT_ATTEMPTED_EVALUATION_STATUS
        quality_score: float | None = None
        evaluator_id: str | None = None
        evaluator_version: str | None = None
        evaluation_result_id: str | None = None

        if (
            allow_evaluation
            and not fixture_mode
            and execution_status == RunStatus.SUCCEEDED.value
        ):
            eval_rows = await EvaluationResultRepository(
                self.session
            ).list_evaluations_for_run(
                run_id,
                organization_id=org,
                trigger=evaluation_trigger,
                limit=10_000,
                latest_only=True,
            )
            chosen_eval = _select_p10_evaluation(eval_rows)
            if chosen_eval is not None:
                evaluation_status = chosen_eval.status
                quality_score = (
                    float(chosen_eval.score) if chosen_eval.score is not None else None
                )
                evaluator_id = chosen_eval.evaluator_id
                evaluator_version = chosen_eval.evaluator_version
                evaluation_result_id = chosen_eval.evaluation_result_id

        recorded_cost_usd: float | None = None
        recorded_cost_availability = "unavailable"
        if (
            cost_availability == "measured"
            and cost_usd is not None
            and math.isfinite(cost_usd)
            and cost_usd >= 0.0
        ):
            recorded_cost_usd = float(cost_usd)
            recorded_cost_availability = "measured"

        result_row = ExperimentResult(
            organization_id=org,
            run_id=run_id,
            experiment_id=experiment_id,
            variant_id=variant_id,
            assignment_id=assignment_id,
            metric_name=RUN_OUTCOME_METRIC_NAME,
            metric_value=1.0 if execution_status == RunStatus.SUCCEEDED.value else 0.0,
            metadata_={
                "organization_id": str(org),
                "run_id": run_id,
                "execution_status": execution_status,
                "evaluation_status": evaluation_status,
                "quality_score": quality_score,
                "evaluator_id": evaluator_id,
                "evaluator_version": evaluator_version,
                "evaluation_result_id": evaluation_result_id,
                "cost_usd": recorded_cost_usd,
                "cost_availability": recorded_cost_availability,
                "cost_incomplete": recorded_cost_usd is None,
                "latency_ms": latency_ms,
                "fixture_mode": fixture_mode,
            },
            context={
                "organization_id": str(org),
                "run_id": run_id,
                "variant_name": variant.name,
            },
            recorded_at=_naive_utc_now(),
        )
        try:
            async with self.session.begin_nested():
                self.session.add(result_row)
                await self.session.flush()
        except IntegrityError:
            winner = await self._find_run_outcome(
                organization_id=org,
                experiment_id=experiment_id,
                run_id=run_id,
            )
            if winner is None:
                raise
            return winner, False

        await self.session.refresh(result_row)
        return result_row, True

    async def record_outcome(
        self,
        *,
        experiment_id: uuid.UUID,
        variant_id: uuid.UUID,
        organization_id: OrganizationId,
        run_id: str,
        execution_status: str,
        assignment_id: uuid.UUID | None = None,
        latency_ms: int | None = None,
        cost_usd: float | None = None,
        cost_availability: str = "unavailable",
        fixture_mode: bool = False,
        allow_evaluation: bool = True,
        evaluation_trigger: str = EVALUATION_TRIGGER_EVENT,
    ) -> ExperimentResult:
        """Record one idempotent run outcome backed strictly by P10-A evaluations."""
        row, _ = await self.append_outcome(
            experiment_id=experiment_id,
            variant_id=variant_id,
            organization_id=organization_id,
            run_id=run_id,
            execution_status=execution_status,
            assignment_id=assignment_id,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            cost_availability=cost_availability,
            fixture_mode=fixture_mode,
            allow_evaluation=allow_evaluation,
            evaluation_trigger=evaluation_trigger,
        )
        return row

    async def _find_run_outcome(
        self,
        *,
        organization_id: uuid.UUID,
        experiment_id: uuid.UUID,
        run_id: str,
    ) -> ExperimentResult | None:
        return (
            await self.session.execute(
                select(ExperimentResult).where(
                    ExperimentResult.organization_id == organization_id,
                    ExperimentResult.experiment_id == experiment_id,
                    ExperimentResult.metric_name == RUN_OUTCOME_METRIC_NAME,
                    ExperimentResult.run_id == run_id,
                    ExperimentResult.deleted_at.is_(None),
                )
            )
        ).scalar_one_or_none()

    async def record_analysis(
        self,
        *,
        experiment_id: uuid.UUID,
        organization_id: OrganizationId,
        analysis_type: str = "interim",
        analyst: str = "system",
    ) -> ExperimentAnalysis:
        """Persist measured summary counts with zero hardcoded power/FDR claims."""
        org = normalize_organization_id(organization_id)
        await self._load_owned_experiment(experiment_id, organization_id=org)

        variants = await self.list_variants(experiment_id, organization_id=org)
        variant_names = {v.id: str(v.name) for v in variants}

        rows = (
            (
                await self.session.execute(
                    select(ExperimentResult).where(
                        ExperimentResult.organization_id == org,
                        ExperimentResult.experiment_id == experiment_id,
                        ExperimentResult.metric_name == RUN_OUTCOME_METRIC_NAME,
                        ExperimentResult.deleted_at.is_(None),
                    )
                )
            )
            .scalars()
            .all()
        )

        sample_sizes: dict[str, int] = dict.fromkeys(variant_names.values(), 0)
        succeeded_counts: dict[str, int] = dict.fromkeys(variant_names.values(), 0)
        not_attempted_counts: dict[str, int] = dict.fromkeys(variant_names.values(), 0)
        evaluation_counts: dict[str, dict[str, int]] = {
            name: {"passed": 0, "failed": 0, "not_attempted": 0}
            for name in variant_names.values()
        }
        measured_costs: dict[str, list[float]] = {
            name: [] for name in variant_names.values()
        }
        unknown_cost_counts: dict[str, int] = dict.fromkeys(variant_names.values(), 0)

        for row in rows:
            v_name = variant_names.get(row.variant_id)
            if v_name is None:
                continue
            meta = row.metadata_ if isinstance(row.metadata_, dict) else {}
            sample_sizes[v_name] += 1
            if meta.get("execution_status") == RunStatus.SUCCEEDED.value:
                succeeded_counts[v_name] += 1
            eval_status = meta.get("evaluation_status", NOT_ATTEMPTED_EVALUATION_STATUS)
            if eval_status == EvaluationStatus.PASSED.value:
                evaluation_counts[v_name]["passed"] += 1
            elif eval_status == EvaluationStatus.FAILED.value:
                evaluation_counts[v_name]["failed"] += 1
            else:
                evaluation_counts[v_name]["not_attempted"] += 1
                not_attempted_counts[v_name] += 1

            cost_val = meta.get("cost_usd")
            if (
                meta.get("cost_availability") == "measured"
                and isinstance(cost_val, (int, float))
                and not isinstance(cost_val, bool)
                and math.isfinite(float(cost_val))
            ):
                measured_costs[v_name].append(float(cost_val))
            else:
                unknown_cost_counts[v_name] += 1

        completion_rates: dict[str, float | None] = {
            name: (succeeded_counts[name] / count if count > 0 else None)
            for name, count in sample_sizes.items()
        }
        evaluated_pass_rates: dict[str, float | None] = {}
        for name, counts in evaluation_counts.items():
            verdict_total = counts["passed"] + counts["failed"]
            evaluated_pass_rates[name] = (
                counts["passed"] / verdict_total if verdict_total > 0 else None
            )

        cost_summary: dict[str, dict[str, Any]] = {}
        for name in variant_names.values():
            costs = measured_costs[name]
            cost_summary[name] = {
                "measured_count": len(costs),
                "unknown_count": unknown_cost_counts[name],
                "mean_cost_usd": (sum(costs) / len(costs) if costs else None),
            }

        summary_payload: dict[str, Any] = {
            "organization_id": str(org),
            "total_runs": sum(sample_sizes.values()),
            "sample_sizes": sample_sizes,
            "completion_rates": completion_rates,
            "not_attempted_counts": not_attempted_counts,
            "evaluation_counts": evaluation_counts,
            "evaluated_pass_rates": evaluated_pass_rates,
            "cost_summary": cost_summary,
        }

        analysis = ExperimentAnalysis(
            organization_id=org,
            experiment_id=experiment_id,
            analysis_type=analysis_type,
            results=summary_payload,
            recommendation=None,
            confidence_score=None,
            analyzed_at=_naive_utc_now(),
            analyst=analyst,
        )
        self.session.add(analysis)
        await self.session.flush()
        await self.session.refresh(analysis)
        return analysis

    @staticmethod
    def _build_assignment_record(
        *,
        assignment: ExperimentAssignment,
        experiment: Experiment,
        variant: ExperimentVariant,
        entry: WorkflowCatalogEntry,
        subject_id: str,
        organization_id: uuid.UUID,
        reused: bool,
    ) -> ExperimentAssignmentRecord:
        return ExperimentAssignmentRecord(
            assignment_id=assignment.id,
            experiment_id=experiment.id,
            experiment_name=experiment.name,
            variant_id=variant.id,
            variant_name=str(variant.name),
            is_control=bool(variant.is_control),
            workflow_id=entry.workflow.workflow_definition_id,
            workflow_version=entry.workflow.workflow_version,
            routing_policy_id=entry.routing_policy.routing_policy_id,
            routing_policy_version=entry.routing_policy.routing_policy_version,
            subject_id=subject_id,
            organization_id=str(organization_id),
            reused=reused,
        )


__all__ = [
    "NOT_ATTEMPTED_EVALUATION_STATUS",
    "RUN_OUTCOME_METRIC_NAME",
    "ExperimentAssignmentRecord",
    "ExperimentRepository",
    "ExperimentVariantSpec",
    "UnadmittedExperimentVariantError",
    "compute_assignment_bucket",
]
