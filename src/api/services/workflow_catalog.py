"""Trusted catalogue of the workflows a run may be launched from.

The catalogue is deployment configuration, not request input. Each entry pairs
a versioned ``WorkflowDefinition`` with the ``RoutingPolicy`` it may run under
and the budget ceiling a launch may narrow but never widen. Validation needs no
model call, so an invalid enabled entry fails startup before any run exists.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Collection, Iterable
from datetime import UTC, datetime
from decimal import Decimal
from functools import lru_cache
from typing import Any, Protocol

from src.ai_brain.integration.execution_plan_topology import schema_rejection_reason
from src.ai_brain.router.routing_types import WorkflowShape
from src.core.config import get_settings
from src.core.contracts import (
    COLLABORATION_MODE_SUPPORT,
    CollaborationMode,
    CollaborationModeSupport,
    ExecutionBudget,
    RoutingEdge,
    RoutingPolicy,
    WorkflowControlMode,
    WorkflowDefinition,
)
from src.core.contracts.base import ContractId, ContractModel
from src.core.kernel.component_keys import AGENT_KEYS
from src.core.tools.outbound import (
    ACADEMIC_SEARCH_OUTBOUND_HOSTS,
    ARXIV_PDF_HOST,
    CITATION_OUTBOUND_HOSTS,
)

DEFAULT_RESEARCH_WORKFLOW_ID = "research.single-worker"
DEFAULT_RESEARCH_WORKFLOW_VERSION = "1"
TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID = "research.verified-synthesis"
TEST_MULTI_DOMAIN_WORKFLOW_ID = "research.multi-domain"
TEST_DEBATE_WORKFLOW_ID = "research.debate"


class WorkflowCatalogError(ValueError):
    """An enabled catalogue entry is not executable; the message names ids only."""


class PromotionRejectedError(WorkflowCatalogError):
    """Raised when a workflow promotion decision fails catalog admission checks."""


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class WorkflowPromotionEvidence(Protocol):
    """Structural contract for a promotion gate decision admitted to the catalogue."""

    @property
    def approved(self) -> bool: ...

    @property
    def status(self) -> str: ...

    @property
    def baseline_workflow_id(self) -> str: ...

    @property
    def baseline_workflow_version(self) -> str: ...

    @property
    def candidate_workflow_id(self) -> str: ...

    @property
    def candidate_workflow_version(self) -> str: ...

    @property
    def fixture_mode(self) -> bool: ...

    @property
    def judge_enabled(self) -> bool: ...

    @property
    def calibration_digest(self) -> str | None: ...

    @property
    def comparison_report_digest(self) -> str: ...


class WorkflowCatalogEntry(ContractModel):
    """One launchable workflow and the only execution shape it may take."""

    workflow: WorkflowDefinition
    routing_policy: RoutingPolicy
    domains: tuple[ContractId, ...]
    budget_ceiling: ExecutionBudget
    permission_scopes: tuple[ContractId, ...] = ()
    tool_allowlist: tuple[ContractId, ...] = ()
    allowed_outbound_hosts: tuple[str, ...] = ()
    enabled: bool = True
    worker_ids: tuple[ContractId, ...] = ()
    supervisor_id: ContractId | None = None
    supervisor_type: ContractId | None = None
    edges: tuple[RoutingEdge, ...] = ()
    evaluator_requirements: tuple[ContractId, ...] = ()

    def shape(self) -> WorkflowShape:
        """The execution shape routing must produce for this entry."""

        policy = self.routing_policy
        return WorkflowShape(
            strategy=policy.strategy,
            domains=tuple(self.domains),
            collaboration_mode=CollaborationMode(policy.collaboration_mode),
            worker_types=tuple(policy.worker_types),
            provider_allowlist=tuple(policy.provider_allowlist),
            supervisor_type=self.supervisor_type,
        )

    @property
    def key(self) -> tuple[str, str]:
        return self.workflow.workflow_definition_id, self.workflow.workflow_version


def _check_executable(entry: WorkflowCatalogEntry, registered: Collection[str]) -> None:
    label = "/".join(entry.key)
    policy, workflow, budget = (
        entry.routing_policy,
        entry.workflow,
        entry.budget_ceiling,
    )
    if (
        workflow.default_routing_policy_id,
        workflow.default_routing_policy_version,
    ) != (policy.routing_policy_id, policy.routing_policy_version):
        raise WorkflowCatalogError(f"{label}: default routing policy mismatch")
    try:
        mode = CollaborationMode(policy.collaboration_mode)
    except ValueError:
        raise WorkflowCatalogError(f"{label}: unknown collaboration mode") from None
    if COLLABORATION_MODE_SUPPORT[mode] is not CollaborationModeSupport.IMPLEMENTED:
        raise WorkflowCatalogError(f"{label}: unsupported collaboration mode")
    if not entry.domains or not policy.worker_types:
        raise WorkflowCatalogError(f"{label}: needs one domain and a worker")
    if mode in {CollaborationMode.FAST_PATH, CollaborationMode.DIRECT}:
        if len(entry.domains) != 1:
            raise WorkflowCatalogError(f"{label}: {mode.value} needs one domain")
        if len(policy.worker_types) != 1:
            raise WorkflowCatalogError(
                f"{label}: {mode.value} takes exactly one worker"
            )
    elif len(entry.domains) > 1:
        if mode not in {CollaborationMode.HIERARCHICAL, CollaborationMode.PARALLEL}:
            raise WorkflowCatalogError(
                f"{label}: multi-domain requires hierarchical or parallel mode"
            )
        if len(policy.worker_types) < len(entry.domains):
            raise WorkflowCatalogError(
                f"{label}: multi-domain needs at least one worker per domain"
            )
    if mode == CollaborationMode.DEBATE and len(policy.worker_types) < 3:
        raise WorkflowCatalogError(f"{label}: debate takes at least three workers")
    if entry.worker_ids and len(entry.worker_ids) != len(policy.worker_types):
        raise WorkflowCatalogError(
            f"{label}: worker_ids length must match worker_types"
        )
    unknown = set(policy.worker_types) - set(registered)
    if unknown:
        raise WorkflowCatalogError(f"{label}: unregistered workers {sorted(unknown)}")
    if not policy.provider_allowlist:
        raise WorkflowCatalogError(f"{label}: provider allowlist is empty")
    if budget.max_attempts_per_task != 1 or policy.max_attempts_per_task != 1:
        raise WorkflowCatalogError(f"{label}: retries are not admitted")
    if (
        budget.max_parallel_tasks > len(policy.worker_types)
        or budget.max_parallel_tasks != policy.max_parallel_tasks
        or budget.task_timeout_seconds != policy.task_timeout_seconds
    ):
        raise WorkflowCatalogError(f"{label}: budget disagrees with policy")
    reason = schema_rejection_reason(workflow.model_dump(mode="json")["output_schema"])
    if reason is not None:
        raise WorkflowCatalogError(f"{label}: {reason}")


class ExecutableWorkflowCatalog:
    """Immutable, hash-pinned set of validated entries."""

    def __init__(
        self,
        entries: Iterable[WorkflowCatalogEntry],
        *,
        registered_workers: Collection[str],
    ) -> None:
        self._registered_workers: tuple[str, ...] = tuple(
            sorted(set(registered_workers))
        )
        self._entries: dict[tuple[str, str], WorkflowCatalogEntry] = {}
        for entry in entries:
            if entry.key in self._entries:
                raise WorkflowCatalogError(f"{'/'.join(entry.key)}: duplicate entry")
            if entry.enabled:
                _check_executable(entry, self._registered_workers)
            self._entries[entry.key] = entry
        digest = hashlib.sha256()
        for key in sorted(self._entries):
            digest.update(self._entries[key].canonical_json().encode())
        self.catalog_hash = digest.hexdigest()

    @property
    def registered_workers(self) -> tuple[str, ...]:
        return self._registered_workers

    def all_entries(self) -> tuple[WorkflowCatalogEntry, ...]:
        return tuple(e for _, e in sorted(self._entries.items()))

    def enabled(self) -> tuple[WorkflowCatalogEntry, ...]:
        return tuple(e for _, e in sorted(self._entries.items()) if e.enabled)

    def resolve(
        self, workflow_id: str, workflow_version: str | None
    ) -> WorkflowCatalogEntry | None:
        """Return the enabled entry; an omitted version means the newest enabled."""

        matches = [
            entry
            for entry in self.enabled()
            if entry.workflow.workflow_definition_id == workflow_id
            and workflow_version in (None, entry.workflow.workflow_version)
        ]
        return matches[-1] if matches else None


_PINNED_AT = datetime(2026, 11, 27, tzinfo=UTC)
_RESEARCH_BUDGET = ExecutionBudget(
    max_cost_usd=Decimal("1.00"),
    max_total_tokens=50_000,
    max_tool_invocations=10,
    max_parallel_tasks=1,
    max_attempts_per_task=1,
    task_timeout_seconds=120,
)


def default_workflow_entries() -> tuple[WorkflowCatalogEntry, ...]:
    """The first supported variant: one single-domain research worker."""

    workflow = WorkflowDefinition(
        workflow_definition_id=DEFAULT_RESEARCH_WORKFLOW_ID,
        workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
        name="Single-worker research",
        description="One research worker answers the objective from admitted evidence.",
        control_mode=WorkflowControlMode.PREDEFINED,
        task_types=("research",),
        input_schema={
            "type": "object",
            "properties": {"objective": {"type": "string", "minLength": 1}},
            "required": ["objective"],
        },
        output_schema={"type": "object"},
        default_routing_policy_id="research.single-worker.policy",
        default_routing_policy_version="1",
        created_at=_PINNED_AT,
    )
    policy = RoutingPolicy(
        routing_policy_id="research.single-worker.policy",
        routing_policy_version="1",
        strategy="balanced",
        collaboration_mode=CollaborationMode.FAST_PATH.value,
        worker_types=("literature_review",),
        max_parallel_tasks=1,
        max_attempts_per_task=1,
        task_timeout_seconds=_RESEARCH_BUDGET.task_timeout_seconds,
        provider_allowlist=(get_settings().RESEARCH_WORKFLOW_PROVIDER,),
    )
    return (
        WorkflowCatalogEntry(
            workflow=workflow,
            routing_policy=policy,
            domains=("research",),
            budget_ceiling=_RESEARCH_BUDGET,
            permission_scopes=("research:read",),
            tool_allowlist=(
                "mcp.academic_search",
                "mcp.format_citations",
                "citation.resolve_doi",
                "source.fetch",
            ),
            allowed_outbound_hosts=(
                *ACADEMIC_SEARCH_OUTBOUND_HOSTS,
                *CITATION_OUTBOUND_HOSTS,
                ARXIV_PDF_HOST,
            ),
        ),
    )


def test_only_workflow_entries() -> tuple[WorkflowCatalogEntry, ...]:
    """Trusted test-only variants exercising verification, synthesis, multi-domain, and debate.

    Production launches continue to expose only :func:`default_workflow_entries`
    until multi-worker comparison evidence justifies promotion.
    """
    verified_budget = ExecutionBudget(
        max_cost_usd=Decimal("1.00"),
        max_total_tokens=60_000,
        max_tool_invocations=10,
        max_parallel_tasks=2,
        max_attempts_per_task=1,
        task_timeout_seconds=120,
    )
    multi_budget = ExecutionBudget(
        max_cost_usd=Decimal("1.00"),
        max_total_tokens=80_000,
        max_tool_invocations=10,
        max_parallel_tasks=3,
        max_attempts_per_task=1,
        task_timeout_seconds=120,
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"objective": {"type": "string", "minLength": 1}},
        "required": ["objective"],
    }

    verified_entry = WorkflowCatalogEntry(
        workflow=WorkflowDefinition(
            workflow_definition_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            workflow_version="2",
            name="Verified synthesis research (test-only)",
            description=(
                "Runs a worker with the bounded verification QA loop followed by "
                "a synthesis plan node."
            ),
            control_mode=WorkflowControlMode.PREDEFINED,
            task_types=("research", "synthesis"),
            input_schema=input_schema,
            output_schema={"type": "object"},
            default_routing_policy_id="research.verified-synthesis.policy",
            default_routing_policy_version="2",
            created_at=_PINNED_AT,
        ),
        routing_policy=RoutingPolicy(
            routing_policy_id="research.verified-synthesis.policy",
            routing_policy_version="2",
            strategy="balanced",
            collaboration_mode=CollaborationMode.HIERARCHICAL.value,
            worker_types=("drafting", "synthesis"),
            max_parallel_tasks=2,
            max_attempts_per_task=1,
            task_timeout_seconds=verified_budget.task_timeout_seconds,
            provider_allowlist=("deepseek",),
        ),
        domains=("research",),
        budget_ceiling=verified_budget,
        worker_ids=("draft", "synthesis"),
        supervisor_id="supervisor-research",
        supervisor_type="research",
        edges=(
            RoutingEdge(
                source_node_id="supervisor-research",
                target_node_id="draft",
                relation="delegates",
            ),
            RoutingEdge(
                source_node_id="draft",
                target_node_id="synthesis",
                relation="depends_on",
            ),
        ),
        evaluator_requirements=("verification_loop",),
    )

    multi_domain_entry = WorkflowCatalogEntry(
        workflow=WorkflowDefinition(
            workflow_definition_id=TEST_MULTI_DOMAIN_WORKFLOW_ID,
            workflow_version="2",
            name="Multi-domain merge research (test-only)",
            description=(
                "Runs per-domain workers and merges their bounded outputs through "
                "a synthesis merge node."
            ),
            control_mode=WorkflowControlMode.PREDEFINED,
            task_types=("research", "analytics", "synthesis"),
            input_schema=input_schema,
            output_schema={"type": "object"},
            default_routing_policy_id="research.multi-domain.policy",
            default_routing_policy_version="2",
            created_at=_PINNED_AT,
        ),
        routing_policy=RoutingPolicy(
            routing_policy_id="research.multi-domain.policy",
            routing_policy_version="2",
            strategy="balanced",
            collaboration_mode=CollaborationMode.HIERARCHICAL.value,
            worker_types=("drafting", "data_analysis", "synthesis"),
            max_parallel_tasks=3,
            max_attempts_per_task=1,
            task_timeout_seconds=multi_budget.task_timeout_seconds,
            provider_allowlist=("deepseek",),
        ),
        domains=("research", "analytics"),
        budget_ceiling=multi_budget,
        worker_ids=("domain-research", "domain-analytics", "merge"),
        supervisor_id="supervisor-multi",
        supervisor_type="research",
        edges=(
            RoutingEdge(
                source_node_id="supervisor-multi",
                target_node_id="domain-research",
                relation="delegates",
            ),
            RoutingEdge(
                source_node_id="supervisor-multi",
                target_node_id="domain-analytics",
                relation="delegates",
            ),
            RoutingEdge(
                source_node_id="domain-research",
                target_node_id="merge",
                relation="depends_on",
            ),
            RoutingEdge(
                source_node_id="domain-analytics",
                target_node_id="merge",
                relation="depends_on",
            ),
        ),
    )

    debate_entry = WorkflowCatalogEntry(
        workflow=WorkflowDefinition(
            workflow_definition_id=TEST_DEBATE_WORKFLOW_ID,
            workflow_version="2",
            name="Debate adjudication research (test-only)",
            description=(
                "Runs proponent, critic, and synthesis adjudicator nodes in a "
                "bounded debate topology."
            ),
            control_mode=WorkflowControlMode.PREDEFINED,
            task_types=("research", "debate"),
            input_schema=input_schema,
            output_schema={"type": "object"},
            default_routing_policy_id="research.debate.policy",
            default_routing_policy_version="2",
            created_at=_PINNED_AT,
        ),
        routing_policy=RoutingPolicy(
            routing_policy_id="research.debate.policy",
            routing_policy_version="2",
            strategy="balanced",
            collaboration_mode=CollaborationMode.DEBATE.value,
            worker_types=("drafting", "editing", "synthesis"),
            max_parallel_tasks=3,
            max_attempts_per_task=1,
            task_timeout_seconds=multi_budget.task_timeout_seconds,
            provider_allowlist=("deepseek",),
        ),
        domains=("research",),
        budget_ceiling=multi_budget,
        worker_ids=("proponent", "critic", "adjudicator"),
        supervisor_id="supervisor-debate",
        supervisor_type="research",
        edges=(
            RoutingEdge(
                source_node_id="supervisor-debate",
                target_node_id="proponent",
                relation="delegates",
            ),
            RoutingEdge(
                source_node_id="proponent",
                target_node_id="critic",
                relation="critiques",
            ),
            RoutingEdge(
                source_node_id="proponent",
                target_node_id="adjudicator",
                relation="adjudicates",
            ),
            RoutingEdge(
                source_node_id="critic",
                target_node_id="adjudicator",
                relation="adjudicates",
            ),
        ),
    )

    return (verified_entry, multi_domain_entry, debate_entry)


@lru_cache(maxsize=1)
def get_workflow_catalog() -> ExecutableWorkflowCatalog:
    """Validate the deployment catalogue once against the registered workers."""

    from src.api.services.component_catalog import get_default_component_registry

    registry = get_default_component_registry()
    return ExecutableWorkflowCatalog(
        default_workflow_entries(),
        registered_workers=[
            name for name, key in AGENT_KEYS.items() if key in registry.keys
        ],
    )


@lru_cache(maxsize=1)
def get_test_workflow_catalog() -> ExecutableWorkflowCatalog:
    """Catalogue combining production defaults with trusted test-only variants."""

    from src.api.services.component_catalog import get_default_component_registry

    registry = get_default_component_registry()
    return ExecutableWorkflowCatalog(
        (*default_workflow_entries(), *test_only_workflow_entries()),
        registered_workers=[
            name for name, key in AGENT_KEYS.items() if key in registry.keys
        ],
    )


def promote_workflow_variant(
    catalog: ExecutableWorkflowCatalog,
    candidate_id: str,
    decision: WorkflowPromotionEvidence,
    *,
    expected_report_digest: str,
    candidate_catalog: ExecutableWorkflowCatalog | None = None,
) -> ExecutableWorkflowCatalog:
    """Return a new immutable catalogue including ``candidate_id`` iff promotion is approved.

    Fail-closed: rejects unapproved decisions, fixture-only evidence, uncalibrated
    or judge-disabled evidence, missing candidate version, baseline mismatch,
    malformed or mismatched comparison report digests, unknown candidates, and
    enabled or disabled duplicates without mutating ``catalog`` or
    ``default_workflow_entries()``.
    """
    if type(decision.approved) is not bool or not decision.approved:
        raise PromotionRejectedError(
            f"{candidate_id}: promotion decision is not approved (status={decision.status!r})"
        )
    if decision.status != "approved":
        raise PromotionRejectedError(
            f"{candidate_id}: promotion decision status must be 'approved', got {decision.status!r}"
        )
    if type(decision.fixture_mode) is not bool or decision.fixture_mode:
        raise PromotionRejectedError(
            f"{candidate_id}: fixture-only comparison evidence cannot promote a workflow"
        )
    if type(decision.judge_enabled) is not bool or not decision.judge_enabled:
        raise PromotionRejectedError(
            f"{candidate_id}: uncalibrated judge-off comparison cannot promote a workflow"
        )
    calibration_digest = decision.calibration_digest
    if type(calibration_digest) is not str or not _SHA256_HEX_RE.fullmatch(
        calibration_digest
    ):
        raise PromotionRejectedError(
            f"{candidate_id}: calibration_digest must be a 64-char hex SHA-256 digest"
        )
    digest = decision.comparison_report_digest
    if type(digest) is not str or not _SHA256_HEX_RE.fullmatch(digest):
        raise PromotionRejectedError(
            f"{candidate_id}: comparison_report_digest must be a 64-char hex SHA-256 digest"
        )
    if type(expected_report_digest) is not str or not _SHA256_HEX_RE.fullmatch(
        expected_report_digest
    ):
        raise PromotionRejectedError(
            f"{candidate_id}: expected_report_digest must be a 64-char hex SHA-256 digest"
        )
    if not hmac.compare_digest(digest, expected_report_digest):
        raise PromotionRejectedError(
            f"{candidate_id}: comparison_report_digest does not match verified comparison report"
        )
    if decision.candidate_workflow_id != candidate_id:
        raise PromotionRejectedError(
            f"{candidate_id}: decision candidate {decision.candidate_workflow_id!r} does not match requested candidate"
        )
    candidate_version = decision.candidate_workflow_version
    if type(candidate_version) is not str or not candidate_version.strip():
        raise PromotionRejectedError(
            f"{candidate_id}: candidate_workflow_version must be an explicit non-empty string"
        )
    baseline_id = decision.baseline_workflow_id
    baseline_version = decision.baseline_workflow_version
    if (
        type(baseline_id) is not str
        or not baseline_id.strip()
        or type(baseline_version) is not str
        or not baseline_version.strip()
    ):
        raise PromotionRejectedError(
            f"{candidate_id}: baseline workflow identity must be explicit"
        )
    if catalog.resolve(baseline_id, baseline_version) is None:
        raise PromotionRejectedError(
            f"{candidate_id}: baseline {baseline_id}/{baseline_version} is not enabled in target catalogue"
        )

    source_catalog = candidate_catalog or get_test_workflow_catalog()
    candidate_entry = source_catalog.resolve(candidate_id, candidate_version)
    if candidate_entry is None:
        raise PromotionRejectedError(
            f"{candidate_id}/{candidate_version}: candidate variant not found in trusted catalogue"
        )
    existing_keys = {entry.key for entry in catalog.all_entries()}
    if candidate_entry.key in existing_keys:
        raise PromotionRejectedError(
            f"{candidate_id}/{candidate_entry.workflow.workflow_version}: variant is already present in target catalogue"
        )

    try:
        return ExecutableWorkflowCatalog(
            (*catalog.all_entries(), candidate_entry),
            registered_workers=catalog.registered_workers,
        )
    except WorkflowCatalogError as exc:
        raise PromotionRejectedError(
            f"{candidate_id}/{candidate_entry.workflow.workflow_version}: {exc}"
        ) from exc
