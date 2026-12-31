"""Generic, fail-closed execution of an immutable v1 execution plan."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from src.agents.delegation_contract import (
    DELEGATION_BRIEF_CONTEXT_KEY,
    brief_for_worker,
)
from src.agents.llm_worker_base import (
    RESERVED_RUNTIME_INPUT_KEYS,
    REVISION_FEEDBACK_CONTEXT_KEY,
    UPSTREAM_PAYLOAD_LIMIT_BYTES,
    UPSTREAM_RESULTS_KEY,
    PlanProviderUnavailableError,
    render_upstream_evidence,
)
from src.agents.models import AgentResult, AgentTask
from src.agents.supervisors.verification_loop import (
    MAX_VERIFICATION_REVISION_ROUNDS,
    VERIFICATION_LOOP_EVALUATOR,
    VerificationLoop,
    extract_verifiable_text,
)
from src.agents.tools.mediation import WORKER_SCOPE_CONTEXT_KEY
from src.core.budget import (
    BUDGET_LEDGER_CONTEXT_KEY,
    BudgetExceededError,
    BudgetLedger,
    check_plan_fits,
)
from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY
from src.core.contracts import (
    CollaborationMode,
    ExecutionPlan,
    FallbackMode,
    WorkerAssignment,
)
from src.core.contracts.pinning import PinnedComponentKind, PinnedVersions
from src.core.otel import trace_run_span, trace_worker_span
from src.core.tools.trajectory import dependencies_from_edges
from src.services.model_invocation import (
    MODEL_INVOCATION_CONTEXT_KEY,
    DeadlineExceededError,
    ModelInvocationContext,
)
from src.services.prompts.agent_prompts import (
    REPORT_VERSION_CONTEXT_KEY,
    REPORT_VERSION_PIN_COMPONENT_ID,
    REPORT_VERSION_V1,
    REPORT_VERSION_V2,
)

from .execution_plan_observability import (
    record_provider_unavailable,
    record_topology_admitted,
    record_topology_rejected,
)
from .multi_domain_merge import (
    bound_upstream_for_multi_domain,
    build_concat_merge_result,
    resolve_multi_domain_merge_config,
)


class ExecutionTopologyUnsupportedError(ValueError):
    """A compiled plan cannot be executed by the supported v1 topology."""

    code = "EXECUTION_TOPOLOGY_UNSUPPORTED"


WorkerExecutor = Callable[[WorkerAssignment, AgentTask], Awaitable[AgentResult]]
PlanVerifier = Callable[
    [WorkerAssignment, AgentTask, AgentResult, int], Awaitable[dict[str, Any]]
]
CapabilityChecker = Callable[[str], bool]
UpstreamChecker = Callable[[str, int], bool]
"""``(worker_type, direct_parent_count)`` -> can that consumer use the data."""

SUPPORTED_EVALUATOR_REQUIREMENTS = frozenset({VERIFICATION_LOOP_EVALUATOR})

# Workflow definitions at an earlier major version ordered workers by edges
# without delivering data; replaying them under the data contract would
# silently reinterpret them.
MIN_DATA_HANDOFF_WORKFLOW_MAJOR = 2


_DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
_REF_KEYWORDS = ("$ref", "$dynamicRef")


class WorkerOutcomeStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    INVALID_OUTPUT = "invalid_output"


# Legacy ``AgentResult.status`` spellings that mean a timeout.
_TIMEOUT_STATUSES = frozenset({"timeout", "timed_out", "timed-out"})


@dataclass(frozen=True)
class WorkerOutcome:
    """A worker's normalized result: only ``SUCCESS`` counts toward a run."""

    worker_id: str
    status: WorkerOutcomeStatus
    code: str | None = None
    reason: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status is WorkerOutcomeStatus.SUCCESS


def _plain(node: Any) -> Any:
    """Contract schemas are frozen mappings/tuples; the validator wants JSON types."""

    if isinstance(node, Mapping):
        return {key: _plain(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [_plain(item) for item in node]
    return node


def _local_refs_only(node: Any) -> bool:
    if isinstance(node, dict):
        for key, value in node.items():
            if (
                key in _REF_KEYWORDS
                and isinstance(value, str)
                and not value.startswith("#")
            ):
                return False
            if not _local_refs_only(value):
                return False
    elif isinstance(node, list):
        return all(_local_refs_only(item) for item in node)
    return True


def schema_rejection_reason(schema: dict[str, Any]) -> str | None:
    """Why a worker output schema cannot be used, or ``None`` when it can."""

    if not schema:
        return None
    if schema.get("$schema", _DRAFT_2020_12) != _DRAFT_2020_12:
        return "output schema must use JSON Schema draft 2020-12"
    if not _local_refs_only(schema):
        return "output schema may only reference local definitions"
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as error:
        return f"output schema is invalid: {error.message}"
    return None


def _supports_data_handoff(version: str) -> bool:
    # ASCII only: str.isdigit() accepts "²" (and int() rejects it) and treats
    # other-script digits as numbers.
    if not re.fullmatch(r"(\d+)(\.\d+)*", version, re.ASCII):
        return False
    return int(version.split(".", 1)[0]) >= MIN_DATA_HANDOFF_WORKFLOW_MAJOR


_FAILURE_CODE = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_SAFE_FAILURE_REASONS = frozenset({"no_grounded_finding"})


def _failure_code(result: AgentResult) -> str:
    # A worker may name why it failed; only a well-formed code is kept, since
    # the output can carry model or retrieved text.
    code = result.output.get("error_code") if isinstance(result.output, dict) else None
    if isinstance(code, str) and _FAILURE_CODE.fullmatch(code):
        return code
    return "WORKER_FAILED"


def _failure_reason(result: AgentResult) -> str | None:
    # Only allowlisted structured failure reasons leave the worker boundary;
    # arbitrary error strings can carry exception details, URLs, or model text.
    reason = result.output.get("reason") if isinstance(result.output, dict) else None
    if isinstance(reason, str):
        normalized = reason.strip().lower()
        if normalized in _SAFE_FAILURE_REASONS:
            return normalized
    return None


def classify_worker_result(
    worker: WorkerAssignment, result: AgentResult
) -> WorkerOutcome:
    """Normalize a legacy result; anything not provably successful fails."""

    worker_id = str(worker.worker_id)
    status = str(result.status).lower()
    if status in _TIMEOUT_STATUSES:
        return WorkerOutcome(worker_id, WorkerOutcomeStatus.TIMED_OUT, "WORKER_TIMEOUT")
    if status == "failed":
        return WorkerOutcome(
            worker_id,
            WorkerOutcomeStatus.FAILED,
            _failure_code(result),
            _failure_reason(result),
        )
    if status != "success":
        return WorkerOutcome(
            worker_id, WorkerOutcomeStatus.FAILED, "WORKER_STATUS_UNKNOWN"
        )
    # An agent with nothing to work on reports "success" at zero confidence;
    # that is an abstention, not a finding.
    if result.confidence <= 0:
        return WorkerOutcome(
            worker_id, WorkerOutcomeStatus.INVALID_OUTPUT, "ZERO_CONFIDENCE"
        )
    if worker.output_schema:
        # Report where the output is wrong, never its content.
        error = next(
            iter(
                Draft202012Validator(_plain(worker.output_schema)).iter_errors(
                    result.output
                )
            ),
            None,
        )
        if error is not None:
            where = "/".join(str(part) for part in error.absolute_path) or "<root>"
            return WorkerOutcome(
                worker_id,
                WorkerOutcomeStatus.INVALID_OUTPUT,
                "OUTPUT_SCHEMA_VIOLATION",
                f"{where} violates {error.validator!r}",
            )
    return WorkerOutcome(worker_id, WorkerOutcomeStatus.SUCCESS)


@dataclass(frozen=True)
class PlanExecutionResult:
    """Results keyed by stable, plan-local worker identifiers."""

    worker_results: dict[str, AgentResult]
    outcomes: dict[str, WorkerOutcome] = field(default_factory=dict)
    blocked_worker_ids: tuple[str, ...] = ()
    verification_results: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def verification_rounds(self) -> list[dict[str, Any]]:
        """Flat chronological list of per-worker verifier round records."""
        rounds: list[dict[str, Any]] = []
        for worker_id, record in self.verification_results.items():
            history = record.get("revision_history") or []
            for entry in history:
                if isinstance(entry, dict):
                    rounds.append({"worker_id": worker_id, **entry})
        return rounds

    @property
    def succeeded(self) -> bool:
        return not self.blocked_worker_ids and all(
            outcome.succeeded for outcome in self.outcomes.values()
        )

    @property
    def failures(self) -> list[dict[str, str | None]]:
        """Stable, content-free failure records for events and diagnostics."""

        failed = [
            {
                "worker_id": outcome.worker_id,
                "status": outcome.status.value,
                "code": outcome.code,
                "reason": outcome.reason,
            }
            for outcome in self.outcomes.values()
            if not outcome.succeeded
        ]
        return failed + [
            {"worker_id": worker_id, "status": "blocked", "code": "UPSTREAM_FAILED"}
            for worker_id in self.blocked_worker_ids
        ]

    @property
    def workers_used(self) -> int:
        return len(self.worker_results)

    @property
    def output(self) -> dict[str, Any]:
        return {
            worker_id: result.output
            for worker_id, result in self.worker_results.items()
        }


class ExecutionPlanTopologyExecutor:
    """Admit and run only the exact generic topology shapes supported in v1."""

    def __init__(
        self,
        *,
        worker_executor: WorkerExecutor,
        capability_checker: CapabilityChecker,
        upstream_checker: UpstreamChecker | None = None,
        verifier: PlanVerifier | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._clock = clock
        self._worker_executor = worker_executor
        self._capability_checker = capability_checker
        self._upstream_checker = upstream_checker
        self._verifier = verifier

    def admit(self, plan: ExecutionPlan, *, pins: PinnedVersions | None = None) -> None:
        """Reject unsupported authority synchronously, before any dispatch."""

        decision = plan.routing_decision
        unsupported = self._unsupported_reason(plan)
        if unsupported is None and len(decision.domains) > 1:
            try:
                resolve_multi_domain_merge_config(pins)
            except ValueError as exc:
                unsupported = str(exc)
        if unsupported is not None:
            error = ExecutionTopologyUnsupportedError(unsupported)
            record_topology_rejected(plan, error.code, unsupported)
            raise error
        dependencies = self._dependencies(plan)
        if any(dependencies.values()) and not _supports_data_handoff(
            plan.workflow_definition_version
        ):
            reason = (
                f"workflow version {plan.workflow_definition_version!r} predates "
                "dependency data handoff"
            )
            error = ExecutionTopologyUnsupportedError(reason)
            record_topology_rejected(plan, error.code, reason)
            raise error
        for worker in decision.workers:
            parents = len(dependencies[str(worker.worker_id)])
            if (
                parents
                and self._upstream_checker is not None
                and not self._upstream_checker(str(worker.worker_type), parents)
            ):
                reason = (
                    f"worker {worker.worker_id!r} ({worker.worker_type!r}) cannot "
                    f"consume {parents} upstream result(s)"
                )
                error = ExecutionTopologyUnsupportedError(reason)
                record_topology_rejected(plan, error.code, reason)
                raise error
            schema_problem = schema_rejection_reason(_plain(worker.output_schema))
            if schema_problem is not None:
                reason = f"worker {worker.worker_id!r}: {schema_problem}"
                error = ExecutionTopologyUnsupportedError(reason)
                record_topology_rejected(plan, error.code, reason)
                raise error
            if not self._capability_checker(str(worker.worker_type)):
                reason = f"worker capability {worker.worker_type!r} is unavailable"
                error = ExecutionTopologyUnsupportedError(reason)
                record_topology_rejected(plan, error.code, reason)
                raise error
        try:
            check_plan_fits(decision.budget, len(decision.workers))
        except BudgetExceededError as budget_error:
            record_topology_rejected(plan, budget_error.code, str(budget_error))
            raise
        if isinstance(pins, PinnedVersions):
            pin_rv = pins.version_of(
                PinnedComponentKind.POLICY, REPORT_VERSION_PIN_COMPONENT_ID
            )
            if pin_rv is not None and pin_rv not in (
                REPORT_VERSION_V1,
                REPORT_VERSION_V2,
            ):
                reason = f"unsupported pinned research report version {pin_rv!r}"
                error = ExecutionTopologyUnsupportedError(reason)
                record_topology_rejected(plan, error.code, reason)
                raise error
            if pin_rv == REPORT_VERSION_V2 and not (
                len(decision.workers) == 1
                and str(decision.workers[0].worker_type) == "literature_review"
                and not decision.edges
                and decision.supervisor_id is None
            ):
                reason = (
                    "research_report_version='v2' is only supported for "
                    "single-worker literature_review plans"
                )
                error = ExecutionTopologyUnsupportedError(reason)
                record_topology_rejected(plan, error.code, reason)
                raise error
        record_topology_admitted(plan)

    async def execute(
        self,
        plan: ExecutionPlan,
        task: AgentTask,
    ) -> PlanExecutionResult:
        """Execute plan-local worker instances without consulting MASR or supervisors."""

        pins = task.context.get(PINNED_VERSIONS_CONTEXT_KEY)
        ctx_rv = task.context.get(REPORT_VERSION_CONTEXT_KEY)
        pin_rv = (
            pins.version_of(PinnedComponentKind.POLICY, REPORT_VERSION_PIN_COMPONENT_ID)
            if isinstance(pins, PinnedVersions)
            else None
        )
        if ctx_rv is not None and ctx_rv not in (REPORT_VERSION_V1, REPORT_VERSION_V2):
            reason = f"unsupported task research report version {ctx_rv!r}"
            error = ExecutionTopologyUnsupportedError(reason)
            record_topology_rejected(plan, error.code, reason)
            raise error
        if ctx_rv is not None and pin_rv is not None and ctx_rv != pin_rv:
            reason = (
                f"task research_report_version {ctx_rv!r} contradicts "
                f"admitted pin {pin_rv!r}"
            )
            error = ExecutionTopologyUnsupportedError(reason)
            record_topology_rejected(plan, error.code, reason)
            raise error
        effective_rv = pin_rv or ctx_rv
        if effective_rv == REPORT_VERSION_V2 and not (
            len(plan.routing_decision.workers) == 1
            and str(plan.routing_decision.workers[0].worker_type) == "literature_review"
            and not plan.routing_decision.edges
            and plan.routing_decision.supervisor_id is None
        ):
            reason = (
                "research_report_version='v2' is only supported for "
                "single-worker literature_review plans"
            )
            error = ExecutionTopologyUnsupportedError(reason)
            record_topology_rejected(plan, error.code, reason)
            raise error
        if pin_rv == REPORT_VERSION_V2 and ctx_rv is None:
            task = replace(
                task,
                context={**task.context, REPORT_VERSION_CONTEXT_KEY: REPORT_VERSION_V2},
            )
        self.admit(plan, pins=pins)
        run_id = str(
            task.context.get("run_id") or plan.run_id or plan.execution_plan_id
        )
        with trace_run_span(
            run_id=run_id, workflow_attempt=task.context.get("workflow_attempt", 1)
        ):
            return await self._execute_admitted(plan, task, run_id)

    async def _execute_admitted(
        self,
        plan: ExecutionPlan,
        task: AgentTask,
        run_id: str,
    ) -> PlanExecutionResult:
        decision = plan.routing_decision
        # The run's own ledger when the caller supplies one, so a workflow
        # retry draws on the budget already spent instead of a fresh one.
        supplied = task.context.get(MODEL_INVOCATION_CONTEXT_KEY)
        ledger = (
            task.context.get(BUDGET_LEDGER_CONTEXT_KEY)
            or (supplied.ledger if supplied is not None else None)
            or BudgetLedger(decision.budget)
        )
        invocation = self._invocation_context(plan, task, ledger)
        workers = {str(worker.worker_id): worker for worker in decision.workers}
        dependencies = self._dependencies(plan)
        completed: dict[str, AgentResult] = {}
        outcomes: dict[str, WorkerOutcome] = {}
        verification_results: dict[str, dict[str, Any]] = {}
        verify_workers = (
            VERIFICATION_LOOP_EVALUATOR in decision.evaluator_requirements
            and self._verifier is not None
        )
        pending = set(workers)
        preflight_failures: dict[str, WorkerOutcome] = {}
        semaphore = asyncio.Semaphore(decision.budget.max_parallel_tasks)

        async def _invoke_once(
            worker: WorkerAssignment, current_task: AgentTask
        ) -> AgentResult | None:
            worker_id = str(worker.worker_id)
            remaining = (plan.deadline - self._clock()).total_seconds()
            task_limit = decision.budget.task_timeout_seconds
            code = "DEADLINE_EXCEEDED" if remaining <= task_limit else "TASK_TIMEOUT"
            if remaining > 0:
                try:
                    async with asyncio.timeout(min(remaining, task_limit)) as limit:
                        async with semaphore:
                            ledger.ensure_not_exceeded()
                            with trace_worker_span(
                                agent_name=str(worker.worker_type),
                                run_id=run_id,
                                task_id=current_task.id,
                                worker_id=worker_id,
                            ):
                                result = await self._worker_executor(
                                    worker, current_task
                                )
                except Exception:
                    if not limit.expired():  # raised by the worker, not our limit
                        raise
                else:
                    # A worker that swallows the cancellation must not turn
                    # a late result into a success.
                    if not limit.expired():
                        return result
            preflight_failures[worker_id] = WorkerOutcome(
                worker_id, WorkerOutcomeStatus.TIMED_OUT, code
            )
            return None

        async def execute_worker(worker: WorkerAssignment) -> AgentResult | None:
            worker_id = str(worker.worker_id)
            upstream = {
                parent: {
                    "worker_id": parent,
                    "task_id": completed[parent].task_id,
                    "execution_plan_id": str(plan.execution_plan_id),
                    "output": completed[parent].output,
                }
                for parent in sorted(dependencies[worker_id])
            }
            is_multi_domain_merge = (
                len(decision.domains) > 1
                and str(worker.worker_type) == "synthesis"
                and bool(upstream)
            )
            merge_strategy: str | None = None
            merge_char_limit: int | None = None
            merge_per_domain_outputs: dict[str, str] = {}
            merge_truncated_domains: list[str] = []
            if is_multi_domain_merge:
                merge_strategy, merge_char_limit = resolve_multi_domain_merge_config(
                    task.context.get(PINNED_VERSIONS_CONTEXT_KEY)
                )
                (
                    upstream,
                    merge_per_domain_outputs,
                    merge_truncated_domains,
                ) = bound_upstream_for_multi_domain(upstream, merge_char_limit)

            sent = sum(
                len(render_upstream_evidence(parent, entry).encode())
                for parent, entry in upstream.items()
            )
            if sent > UPSTREAM_PAYLOAD_LIMIT_BYTES:
                preflight_failures[worker_id] = WorkerOutcome(
                    worker_id,
                    WorkerOutcomeStatus.FAILED,
                    "UPSTREAM_PAYLOAD_TOO_LARGE",
                    f"upstream data exceeds {UPSTREAM_PAYLOAD_LIMIT_BYTES} bytes",
                )
                return None

            async def _invoke_verifier(
                v_task: AgentTask,
                v_result: AgentResult,
                round_num: int,
            ) -> dict[str, Any]:
                assert self._verifier is not None
                remaining = (plan.deadline - self._clock()).total_seconds()
                task_limit = decision.budget.task_timeout_seconds
                code = (
                    "DEADLINE_EXCEEDED" if remaining <= task_limit else "TASK_TIMEOUT"
                )
                if remaining <= 0:
                    preflight_failures[worker_id] = WorkerOutcome(
                        worker_id, WorkerOutcomeStatus.TIMED_OUT, "DEADLINE_EXCEEDED"
                    )
                    return {
                        "verdict": "failed",
                        "verifier_failed": True,
                        "verifier_timed_out": True,
                        "failure_code": "DEADLINE_EXCEEDED",
                        "report": "Verification skipped: plan deadline exceeded.",
                        "issues": [],
                    }
                try:
                    async with asyncio.timeout(min(remaining, task_limit)) as limit:
                        async with semaphore:
                            ledger.ensure_not_exceeded()
                            outcome_rec = await self._verifier(
                                worker, v_task, v_result, round_num
                            )
                except DeadlineExceededError:
                    preflight_failures[worker_id] = WorkerOutcome(
                        worker_id, WorkerOutcomeStatus.TIMED_OUT, "DEADLINE_EXCEEDED"
                    )
                    return {
                        "verdict": "failed",
                        "verifier_failed": True,
                        "verifier_timed_out": True,
                        "failure_code": "DEADLINE_EXCEEDED",
                        "report": "Verification exceeded plan deadline.",
                        "issues": [],
                    }
                except TimeoutError:
                    preflight_failures[worker_id] = WorkerOutcome(
                        worker_id, WorkerOutcomeStatus.TIMED_OUT, code
                    )
                    return {
                        "verdict": "failed",
                        "verifier_failed": True,
                        "verifier_timed_out": True,
                        "failure_code": code,
                        "report": "Verification timed out.",
                        "issues": [],
                    }
                if limit.expired():
                    preflight_failures[worker_id] = WorkerOutcome(
                        worker_id, WorkerOutcomeStatus.TIMED_OUT, code
                    )
                    return {
                        "verdict": "failed",
                        "verifier_failed": True,
                        "verifier_timed_out": True,
                        "failure_code": code,
                        "report": "Verification timed out.",
                        "issues": [],
                    }
                return outcome_rec

            if is_multi_domain_merge and merge_strategy == "concat":
                assert merge_char_limit is not None
                remaining = (plan.deadline - self._clock()).total_seconds()
                if remaining <= 0:
                    preflight_failures[worker_id] = WorkerOutcome(
                        worker_id, WorkerOutcomeStatus.TIMED_OUT, "DEADLINE_EXCEEDED"
                    )
                    return None
                ledger.ensure_not_exceeded()
                concat_result = build_concat_merge_result(
                    task_id=f"{task.id}:{worker.worker_id}",
                    domains=tuple(str(d) for d in decision.domains),
                    per_domain_outputs=merge_per_domain_outputs,
                    char_limit=merge_char_limit,
                    truncated_domains=merge_truncated_domains,
                )
                if not verify_workers:
                    return concat_result
                if not classify_worker_result(worker, concat_result).succeeded:
                    return concat_result
                concat_task = AgentTask(
                    id=f"{task.id}:{worker.worker_id}",
                    agent_type=str(worker.worker_type),
                    input_data={
                        "query": str(task.input_data.get("query") or worker.objective),
                        "execution_plan_id": str(plan.execution_plan_id),
                        "worker_id": str(worker.worker_id),
                        "objective": worker.objective,
                        "provider_model_policy": {
                            "primary": {
                                "provider": str(
                                    decision.provider_model_policy.primary.provider
                                ),
                                "model": str(
                                    decision.provider_model_policy.primary.model
                                ),
                            },
                        },
                    },
                    context={
                        **task.context,
                        BUDGET_LEDGER_CONTEXT_KEY: ledger,
                        MODEL_INVOCATION_CONTEXT_KEY: invocation,
                        WORKER_SCOPE_CONTEXT_KEY: (
                            f"{plan.execution_plan_id}:{worker.worker_id}"
                        ),
                    },
                    timeout=decision.budget.task_timeout_seconds,
                    priority=task.priority,
                )
                v_rec = await _invoke_verifier(concat_task, concat_result, 1)
                verdict_val = str(v_rec.get("verdict") or "revise").strip().lower()
                if v_rec.get("verifier_timed_out"):
                    verification_results[worker_id] = {
                        **v_rec,
                        "verdict": "failed",
                        "rounds": 1,
                        "revision_history": [
                            {
                                "round": 1,
                                "verdict": "failed",
                                "issues": list(v_rec.get("issues") or []),
                                "mast_labels": [],
                                "mast_confidence": 0.0,
                            }
                        ],
                    }
                    return None
                if v_rec.get("verifier_failed") or verdict_val == "failed":
                    verification_results[worker_id] = {
                        **v_rec,
                        "verdict": "failed",
                        "rounds": 1,
                        "revision_history": [
                            {
                                "round": 1,
                                "verdict": "failed",
                                "issues": list(v_rec.get("issues") or []),
                                "mast_labels": [],
                                "mast_confidence": 0.0,
                            }
                        ],
                    }
                    preflight_failures[worker_id] = WorkerOutcome(
                        worker_id,
                        WorkerOutcomeStatus.FAILED,
                        str(v_rec.get("failure_code") or "VERIFIER_FAILED"),
                        "verification failed",
                    )
                    return None
                verification_results[worker_id] = {
                    **v_rec,
                    "verdict": verdict_val,
                    "rounds": 1,
                    "revision_history": [
                        {
                            "round": 1,
                            "verdict": verdict_val,
                            "issues": list(v_rec.get("issues") or []),
                            "mast_labels": [],
                            "mast_confidence": 0.0,
                        }
                    ],
                }
                return concat_result
            client_input = {
                key: value
                for key, value in task.input_data.items()
                if key not in RESERVED_RUNTIME_INPUT_KEYS
            }
            if upstream:
                client_input[UPSTREAM_RESULTS_KEY] = upstream
            worker_task = AgentTask(
                id=f"{task.id}:{worker.worker_id}",
                agent_type=str(worker.worker_type),
                input_data={
                    **client_input,
                    "execution_plan_id": str(plan.execution_plan_id),
                    "worker_id": str(worker.worker_id),
                    "objective": worker.objective,
                    "output_schema": dict(worker.output_schema),
                    "permission_scopes": list(worker.permission_scopes),
                    "tool_allowlist": list(worker.tool_allowlist),
                    "provider_model_policy": {
                        "primary": {
                            "provider": str(
                                decision.provider_model_policy.primary.provider
                            ),
                            "model": str(decision.provider_model_policy.primary.model),
                        },
                    },
                },
                context={
                    **task.context,
                    BUDGET_LEDGER_CONTEXT_KEY: ledger,
                    MODEL_INVOCATION_CONTEXT_KEY: invocation,
                    DELEGATION_BRIEF_CONTEXT_KEY: brief_for_worker(worker),
                    WORKER_SCOPE_CONTEXT_KEY: (
                        f"{plan.execution_plan_id}:{worker.worker_id}"
                    ),
                },
                timeout=decision.budget.task_timeout_seconds,
                priority=task.priority,
            )

            def _annotate_llm_merge(result: AgentResult | None) -> AgentResult | None:
                if (
                    result is None
                    or not is_multi_domain_merge
                    or not isinstance(result.output, dict)
                ):
                    return result
                return replace(
                    result,
                    output={
                        **result.output,
                        "merge_strategy": merge_strategy,
                        "domains": [str(d) for d in decision.domains],
                        "per_domain_char_limit": merge_char_limit,
                        "truncated_domains": list(merge_truncated_domains),
                    },
                )

            if not verify_workers:
                return _annotate_llm_merge(await _invoke_once(worker, worker_task))

            async def _run_round(
                current_task: AgentTask, _round: int
            ) -> AgentResult | None:
                return _annotate_llm_merge(await _invoke_once(worker, current_task))

            async def _verify_round(
                worker_result: AgentResult, _content: str, round_num: int
            ) -> dict[str, Any]:
                return await _invoke_verifier(worker_task, worker_result, round_num)

            def _apply_feedback(
                current_task: AgentTask, feedback_text: str, round_num: int
            ) -> AgentTask:
                base_query = str(
                    current_task.input_data.get("query") or worker.objective
                )
                return replace(
                    current_task,
                    input_data={
                        **current_task.input_data,
                        "query": base_query + feedback_text,
                        "revision_round": round_num + 1,
                    },
                    context={
                        **current_task.context,
                        REVISION_FEEDBACK_CONTEXT_KEY: feedback_text,
                    },
                )

            def _extract_result_text(res: AgentResult) -> str:
                return extract_verifiable_text(res.output)

            def _should_verify_result(res: AgentResult) -> bool:
                return classify_worker_result(worker, res).succeeded

            final_result, verification_record = await VerificationLoop[
                AgentTask, AgentResult
            ](max_rounds=MAX_VERIFICATION_REVISION_ROUNDS).run(
                worker_label=str(worker.worker_type),
                initial_payload=worker_task,
                run_worker=_run_round,
                extract_content=_extract_result_text,
                run_verifier=_verify_round,
                apply_feedback=_apply_feedback,
                should_verify=_should_verify_result,
                no_response_verdict="failed",
            )
            verification_results[worker_id] = verification_record
            if verification_record.get("verifier_timed_out"):
                return None
            if (
                verification_record.get("verifier_failed")
                or verification_record.get("verdict") == "failed"
            ):
                if worker_id not in preflight_failures:
                    preflight_failures[worker_id] = WorkerOutcome(
                        worker_id,
                        WorkerOutcomeStatus.FAILED,
                        str(
                            verification_record.get("failure_code") or "VERIFIER_FAILED"
                        ),
                        "verification failed",
                    )
                return None
            return final_result

        while pending:
            ready = sorted(
                worker_id
                for worker_id in pending
                if dependencies[worker_id].issubset(completed)
            )
            if not ready:  # Defensive: admission has already proved acyclicity.
                raise ExecutionTopologyUnsupportedError(
                    "topology has no runnable worker"
                )
            try:
                results = await asyncio.gather(
                    *(execute_worker(workers[worker_id]) for worker_id in ready)
                )
            except PlanProviderUnavailableError as exc:
                record_provider_unavailable(
                    plan,
                    str(decision.provider_model_policy.primary.provider),
                    str(exc),
                )
                raise
            # A worker may swallow the error and return a failed result; the
            # ledger still knows a ceiling was crossed.
            ledger.ensure_not_exceeded()
            pending.difference_update(ready)
            for worker_id, result in zip(ready, results, strict=True):
                if result is None:
                    outcomes[worker_id] = preflight_failures[worker_id]
                    continue
                completed[worker_id] = result
                outcomes[worker_id] = classify_worker_result(workers[worker_id], result)
            # A failed worker leaves its dependents unscheduled, so a worker only
            # ever sees parents that succeeded.
            if not all(outcomes[worker_id].succeeded for worker_id in ready):
                break

        return PlanExecutionResult(
            worker_results=completed,
            outcomes=outcomes,
            blocked_worker_ids=tuple(sorted(pending)),
            verification_results=verification_results,
        )

    def _invocation_context(
        self, plan: ExecutionPlan, task: AgentTask, ledger: BudgetLedger
    ) -> ModelInvocationContext:
        """The owner's context with the plan deadline folded in.

        A call started after the deadline is refused before it reserves, and
        the provider request is bounded by what is left, whichever of the
        owner's and the plan's bound is tighter.
        """
        supplied = task.context.get(MODEL_INVOCATION_CONTEXT_KEY)
        base = supplied or ModelInvocationContext.for_ledger(ledger)
        owner_remaining = base.remaining_seconds

        def remaining() -> float:
            left = (plan.deadline - self._clock()).total_seconds()
            owner_left = owner_remaining()
            return left if owner_left is None else min(left, owner_left)

        return replace(base, ledger=ledger, remaining_seconds=remaining)

    def _unsupported_reason(self, plan: ExecutionPlan) -> str | None:
        decision = plan.routing_decision
        if len(decision.domains) > 1:
            if decision.collaboration_mode not in {
                CollaborationMode.HIERARCHICAL,
                CollaborationMode.PARALLEL,
            }:
                return "multi-domain plans require hierarchical or parallel mode"
            if len(decision.workers) < len(decision.domains):
                return "multi-domain plans require at least one worker per domain"
        unsupported_evaluators = (
            set(decision.evaluator_requirements) - SUPPORTED_EVALUATOR_REQUIREMENTS
        )
        if unsupported_evaluators:
            return "v1 topology does not support evaluator requirements"
        if (
            VERIFICATION_LOOP_EVALUATOR in decision.evaluator_requirements
            and self._verifier is None
        ):
            return "verification_loop requires a configured verifier"
        if decision.stop_conditions != ("complete",):
            return "v1 topology requires the complete stop condition"
        if decision.budget.max_attempts_per_task > 1:
            return "v1 topology does not support retries"
        if (
            decision.provider_model_policy.fallback_mode != FallbackMode.FAIL_CLOSED
            or decision.provider_model_policy.fallbacks
        ):
            return "v1 topology does not support provider substitution or fallback"

        mode = decision.collaboration_mode
        if mode in {CollaborationMode.DIRECT, CollaborationMode.FAST_PATH}:
            if decision.supervisor_id is not None or decision.edges:
                return "direct topology requires one worker with no supervisor or edges"
            return None
        if mode == CollaborationMode.PARALLEL:
            if decision.supervisor_id is not None or decision.edges:
                return "parallel topology requires no supervisor or edges"
            return None
        if mode == CollaborationMode.HIERARCHICAL:
            return self._validate_hierarchical(plan)
        if mode == CollaborationMode.DEBATE:
            return self._validate_debate(plan)
        return f"collaboration mode {mode.value!r} is unsupported"

    def _validate_debate(self, plan: ExecutionPlan) -> str | None:
        decision = plan.routing_decision
        if decision.supervisor_id is None:
            return "debate topology requires an explicit supervisor"
        if len(decision.workers) < 3:
            return "debate topology requires at least three workers"
        dag_error = self._validate_rooted_dag(
            plan,
            allowed_relations={"delegates", "depends_on", "critiques", "adjudicates"},
            label="debate",
        )
        if dag_error is not None:
            return dag_error
        worker_ids = {str(worker.worker_id) for worker in decision.workers}
        worker_edges = [
            edge
            for edge in decision.edges
            if str(edge.source_node_id) in worker_ids
            and str(edge.target_node_id) in worker_ids
        ]
        if not any(
            edge.relation in {"critiques", "depends_on"} for edge in worker_edges
        ):
            return "debate topology requires at least one critique edge between workers"
        parents_by_worker: dict[str, set[str]] = {w: set() for w in worker_ids}
        for edge in worker_edges:
            parents_by_worker[str(edge.target_node_id)].add(str(edge.source_node_id))
        if not any(len(parents) >= 2 for parents in parents_by_worker.values()):
            return (
                "debate topology requires an adjudication node combining at least two "
                "prior worker outputs"
            )
        return None

    def _validate_hierarchical(self, plan: ExecutionPlan) -> str | None:
        return self._validate_rooted_dag(
            plan,
            allowed_relations={"delegates", "depends_on"},
            label="hierarchical",
        )

    def _validate_rooted_dag(
        self,
        plan: ExecutionPlan,
        *,
        allowed_relations: set[str],
        label: str,
    ) -> str | None:
        decision = plan.routing_decision
        assert decision.supervisor_id is not None
        worker_ids = {str(worker.worker_id) for worker in decision.workers}
        root = str(decision.supervisor_id)
        incoming = dict.fromkeys({root, *worker_ids}, 0)
        adjacency: dict[str, set[str]] = {node: set() for node in incoming}
        for edge in decision.edges:
            if edge.relation not in allowed_relations:
                return f"edge relation {edge.relation!r} is unsupported"
            source, target = str(edge.source_node_id), str(edge.target_node_id)
            adjacency[source].add(target)
            incoming[target] += 1
        if incoming[root] != 0 or any(incoming[node] == 0 for node in worker_ids):
            return f"{label} topology must have one supervisor root"

        visited: set[str] = set()
        active: set[str] = set()

        def visit(node: str) -> bool:
            if node in active:
                return False
            if node in visited:
                return True
            active.add(node)
            if not all(visit(child) for child in adjacency[node]):
                return False
            active.remove(node)
            visited.add(node)
            return True

        if not visit(root) or visited != set(adjacency):
            return f"{label} topology must be a rooted worker DAG"
        return None

    @staticmethod
    def _dependencies(plan: ExecutionPlan) -> dict[str, set[str]]:
        decision = plan.routing_decision
        return dependencies_from_edges(
            (worker.worker_id for worker in decision.workers), decision.edges
        )
