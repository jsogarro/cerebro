"""
MASR-Supervisor Bridge

Core integration layer that translates MASR routing decisions into supervisor
execution plans and coordinates the hierarchical execution of multi-agent workflows.

This bridge enables intelligent end-to-end query processing by connecting:
1. MASR query analysis and routing decisions
2. Hierarchical supervisor/worker coordination
3. TalkHier protocol for quality assurance
4. Resource management and cost optimization
"""

import asyncio
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, cast

from structlog import get_logger

from src.agents.delegation_contract import DELEGATION_BRIEF_CONTEXT_KEY
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.llm_worker_base import (
    PlanProviderUnavailableError,
    adapt_upstream_input,
    supports_upstream,
)
from src.agents.supervisors.verification_loop import (
    extract_issues_from_report,
    extract_verifiable_text,
    parse_verdict,
)
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import WORKER_SCOPE_CONTEXT_KEY, ToolCallIdentity
from src.core.acquisition.library_evidence import LibraryEvidenceRecorder
from src.core.acquisition.search_evidence import SearchEvidenceRecorder
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.budget import BUDGET_LEDGER_CONTEXT_KEY, BudgetExceededError
from src.core.capabilities import (
    CAPABILITY_GRANTS_CONTEXT_KEY,
    PINNED_VERSIONS_CONTEXT_KEY,
)
from src.core.config import settings
from src.core.kernel import TypedRegistry
from src.core.kernel.component_keys import (
    AGENT_KEYS,
    COLLABORATION_MODE_WORKFLOW_KEY,
    DOMAIN_KEYS,
)
from src.core.library.search import SessionLibrarySearchBackend
from src.core.tools import ToolAuditStore
from src.core.types import HealthCheckDict
from src.services.model_invocation import DeadlineExceededError

from ...agents.models import AgentResult, AgentTask
from ...agents.supervisors.base_supervisor import BaseSupervisor
from ...core.contracts import ExecutionPlan, WorkerAssignment
from ..router.masr import RoutingDecision, RoutingStrategy
from ..router.query_analyzer import ComplexityLevel
from .execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    PlanExecutionResult,
)

logger = get_logger()


def _mcp_tool_path_enabled() -> bool:
    """Return whether plan workers receive the live MCP tool path.

    The setting is intentionally read with a false default so deployments
    whose settings model predates the flag keep the mediated path disabled.
    """
    return bool(getattr(settings, "MCP_TOOL_PATH_ENABLED", False))


class SupervisorExecutionStatus(Enum):
    PENDING = "pending"
    INITIALIZING = "initializing"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class SupervisorConfiguration:
    """Configuration for supervisor execution derived from MASR routing."""

    supervisor_type: str
    domain: str
    worker_allocation: list[str]
    quality_threshold: float
    max_refinement_rounds: int
    timeout_seconds: int

    # Execution mode from MASR collaboration mode
    execution_mode: str = "parallel"  # parallel, sequential, hybrid, adaptive

    # Resource constraints
    max_workers: int = 10

    # Context from MASR routing
    routing_strategy: str = "balanced"
    estimated_cost: float = 0.0
    estimated_quality: float = 0.0
    confidence_score: float = 0.0

    # Additional context
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class SupervisorExecutionResult:
    execution_id: str
    supervisor_type: str
    domain: str
    status: SupervisorExecutionStatus

    # Results
    agent_result: AgentResult | None = None
    supervision_quality: dict[str, float] = field(default_factory=dict)

    # Performance metrics
    execution_time_seconds: float = 0.0
    actual_cost: float = 0.0
    workers_used: int = 0
    completed_passes: int | None = None
    refinement_rounds: int | None = None

    # Quality assessment
    quality_score: float = 0.0
    consensus_score: float = 0.0
    confidence_score: float = 0.0

    # Error information
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    # Timestamps
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: datetime | None = None

    def mark_completed(self) -> None:
        """Mark execution as completed."""
        self.completed_at = datetime.now()
        if self.started_at:
            self.execution_time_seconds = (
                self.completed_at - self.started_at
            ).total_seconds()


class RoutingDecisionTranslator:
    """Translates MASR routing decisions into supervisor configurations."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        component_registry: TypedRegistry | None = None,
    ):
        """Initialize translator with configuration."""
        self.config = config or {}
        if component_registry is None:
            from src.api.services.component_catalog import (
                get_default_component_registry,
            )

            component_registry = get_default_component_registry()
        self.component_registry = component_registry

        # Quality threshold mapping
        self.strategy_to_quality = {
            RoutingStrategy.SPEED_FIRST: 0.75,
            RoutingStrategy.COST_EFFICIENT: 0.80,
            RoutingStrategy.QUALITY_FOCUSED: 0.95,
            RoutingStrategy.BALANCED: 0.85,
            RoutingStrategy.ADAPTIVE: 0.85,
        }

    def translate(self, routing_decision: RoutingDecision) -> SupervisorConfiguration:
        """
        Translate MASR routing decision to supervisor configuration.

        Args:
            routing_decision: MASR routing decision to translate

        Returns:
            SupervisorConfiguration for execution
        """

        # Determine supervisor type from agent allocation
        supervisor_type = routing_decision.agent_allocation.supervisor_type

        # Map to our supervisor types if needed
        if supervisor_type in [
            "general",
            "parallel_coordinator",
            "hierarchical_supervisor",
        ]:
            # Use domain mapping for generic supervisor types
            primary_domain = self._get_primary_domain(routing_decision)
            domain_key = DOMAIN_KEYS.get(primary_domain, DOMAIN_KEYS["research"])
            supervisor_type = self.component_registry.resolve(domain_key)

        routing_strategy = self._infer_routing_strategy(routing_decision)
        quality_threshold = self.strategy_to_quality.get(routing_strategy, 0.85)

        # Determine max refinement rounds based on complexity
        complexity_level = routing_decision.complexity_analysis.level
        max_refinement_rounds = self._calculate_max_refinement_rounds(
            complexity_level, routing_strategy
        )

        collaboration_resolver = self.component_registry.resolve(
            COLLABORATION_MODE_WORKFLOW_KEY
        )
        execution_mode = collaboration_resolver(routing_decision.collaboration_mode)

        return SupervisorConfiguration(
            supervisor_type=supervisor_type,
            domain=self._get_primary_domain(routing_decision),
            worker_allocation=routing_decision.agent_allocation.worker_types,
            quality_threshold=quality_threshold,
            max_refinement_rounds=max_refinement_rounds,
            timeout_seconds=routing_decision.agent_allocation.timeout_seconds,
            execution_mode=execution_mode,
            max_workers=routing_decision.agent_allocation.worker_count,
            routing_strategy=routing_strategy.value
            if hasattr(routing_strategy, "value")
            else str(routing_strategy),
            estimated_cost=routing_decision.estimated_cost,
            estimated_quality=routing_decision.estimated_quality,
            confidence_score=routing_decision.confidence_score,
            context={
                "query_id": routing_decision.query_id,
                "collaboration_mode": routing_decision.collaboration_mode.value,
                "complexity_analysis": {
                    "level": routing_decision.complexity_analysis.level.value,
                    "score": routing_decision.complexity_analysis.score,
                    "uncertainty": routing_decision.complexity_analysis.uncertainty,
                    "domains": [
                        d.value if hasattr(d, "value") else str(d)
                        for d in routing_decision.complexity_analysis.domains
                    ],
                },
                "context_requirements": routing_decision.context_requirements,
                "memory_allocation": routing_decision.memory_allocation,
            },
        )

    def _get_primary_domain(self, routing_decision: RoutingDecision) -> str:
        """Get primary domain from routing decision."""
        domains = routing_decision.complexity_analysis.domains
        if not domains:
            return "research"  # Default domain

        # Return first domain, or "research" if it's in the list
        domain_names = [d.value if hasattr(d, "value") else str(d) for d in domains]
        if "research" in domain_names:
            return "research"

        return domain_names[0] if domain_names else "research"

    def _infer_routing_strategy(
        self, routing_decision: RoutingDecision
    ) -> RoutingStrategy:
        """Infer routing strategy from routing decision context."""
        # This would normally be part of the routing decision
        # For now, use balanced as default
        return RoutingStrategy.BALANCED

    def _calculate_max_refinement_rounds(
        self, complexity_level: ComplexityLevel, routing_strategy: RoutingStrategy
    ) -> int:
        """Calculate max refinement rounds based on complexity and strategy."""

        base_rounds = {
            ComplexityLevel.SIMPLE: 1,
            ComplexityLevel.MODERATE: 2,
            ComplexityLevel.COMPLEX: 3,
        }

        rounds = base_rounds.get(complexity_level, 2)

        # Adjust for routing strategy
        if routing_strategy == RoutingStrategy.QUALITY_FOCUSED:
            rounds += 1
        elif routing_strategy == RoutingStrategy.SPEED_FIRST:
            rounds = max(1, rounds - 1)

        return min(rounds, 4)  # Cap at 4 rounds


class ResourcePool:
    """Resource pool for managing supervisor instances."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        gemini_service: Any | None = None,
        component_registry: TypedRegistry | None = None,
    ):
        """Initialize resource pool."""
        self.config = config or {}
        self.gemini_service = gemini_service
        if component_registry is None:
            from src.api.services.component_catalog import (
                get_default_component_registry,
            )

            component_registry = get_default_component_registry()
        self.component_registry = component_registry

        # Pool configuration
        self.max_pool_size = self.config.get(
            "max_pool_size", settings.AGENTS_MAX_SUPERVISORS
        )
        self.idle_timeout = self.config.get("idle_timeout_seconds", 300)  # 5 minutes

        # Supervisor pools by type
        self.supervisor_pools: dict[str, list[BaseSupervisor]] = {}
        self.active_supervisors: dict[str, BaseSupervisor] = {}

        # Pool statistics
        self.pool_stats = {
            "created": 0,
            "reused": 0,
            "evicted": 0,
            "active": 0,
        }

        # Cleanup task
        self._cleanup_task: asyncio.Task[None] | None = None

    async def get_supervisor(
        self, supervisor_class: type[BaseSupervisor], config: SupervisorConfiguration
    ) -> BaseSupervisor:
        """
        Get supervisor instance from pool or create new one.

        Args:
            supervisor_class: Supervisor class to instantiate
            config: Supervisor configuration

        Returns:
            Supervisor instance ready for execution
        """

        supervisor_type = config.supervisor_type

        if supervisor_type in self.supervisor_pools:
            pool = self.supervisor_pools[supervisor_type]
            if pool:
                supervisor = pool.pop()
                self.pool_stats["reused"] += 1
                logger.debug(f"Reused supervisor {supervisor_type} from pool")
                return supervisor

        # Create new supervisor. ``BaseSupervisor.__init__`` requires
        # ``supervisor_type`` and ``domain`` positionally; pull them off the
        # config so subclasses inheriting the base signature collect.
        supervisor = supervisor_class(
            supervisor_type=config.supervisor_type,
            domain=config.domain,
            gemini_service=self.gemini_service,
            cache_client=None,
            config=self._create_supervisor_config(config),
        )

        self.pool_stats["created"] += 1
        logger.debug(f"Created new supervisor {supervisor_type}")

        return supervisor

    async def return_supervisor(self, supervisor: BaseSupervisor) -> None:
        """Return supervisor to pool for reuse."""

        supervisor_type = supervisor.supervisor_type

        # Initialize pool if needed
        if supervisor_type not in self.supervisor_pools:
            self.supervisor_pools[supervisor_type] = []

        pool = self.supervisor_pools[supervisor_type]

        if len(pool) < self.max_pool_size:
            pool.append(supervisor)
            logger.debug(f"Returned supervisor {supervisor_type} to pool")
        else:
            # Pool full, close supervisor
            await supervisor.close()
            self.pool_stats["evicted"] += 1
            logger.debug(f"Evicted supervisor {supervisor_type} - pool full")

    def _create_supervisor_config(
        self, config: SupervisorConfiguration
    ) -> dict[str, Any]:
        """Create supervisor-specific configuration."""
        return {
            "max_workers": config.max_workers,
            "default_timeout": config.timeout_seconds,
            "quality_threshold": config.quality_threshold,
            "communication_protocol": {
                "max_refinement_rounds": config.max_refinement_rounds,
                "consensus_threshold": config.quality_threshold,
            },
            "component_registry": self.component_registry,
        }

    async def cleanup(self) -> None:
        """Cleanup idle supervisors from pools."""
        total_evicted = 0

        for _supervisor_type, pool in self.supervisor_pools.items():
            # For simplicity, clear idle supervisors
            # In production, this would check last_used timestamps
            while pool:
                supervisor = pool.pop()
                await supervisor.close()
                total_evicted += 1

        self.pool_stats["evicted"] += total_evicted
        logger.debug(f"Cleaned up {total_evicted} idle supervisors")

    async def get_stats(self) -> dict[str, Any]:
        """Get pool statistics."""
        return {
            "pool_stats": self.pool_stats.copy(),
            "active_pools": {
                supervisor_type: len(pool)
                for supervisor_type, pool in self.supervisor_pools.items()
            },
            "total_pooled": sum(len(pool) for pool in self.supervisor_pools.values()),
            "active_supervisors": len(self.active_supervisors),
        }


class SupervisorExecutor:
    """Manages supervisor execution lifecycle."""

    def __init__(
        self, resource_pool: ResourcePool, config: dict[str, Any] | None = None
    ):
        """Initialize supervisor executor."""
        self.resource_pool = resource_pool
        self.config = config or {}

        # Execution tracking
        self.active_executions: dict[str, SupervisorExecutionResult] = {}

        # Performance metrics
        self.execution_stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "average_execution_time": 0.0,
            "average_quality_score": 0.0,
        }

    async def execute(
        self,
        supervisor_class: type[BaseSupervisor],
        config: SupervisorConfiguration,
        task: AgentTask,
    ) -> SupervisorExecutionResult:
        """
        Execute task using specified supervisor.

        Args:
            supervisor_class: Supervisor class to use
            config: Supervisor configuration
            task: Task to execute

        Returns:
            Execution result with performance metrics
        """

        execution_id = str(uuid.uuid4())
        start_time = datetime.now()

        result = SupervisorExecutionResult(
            execution_id=execution_id,
            supervisor_type=config.supervisor_type,
            domain=config.domain,
            status=SupervisorExecutionStatus.INITIALIZING,
            started_at=start_time,
        )

        self.active_executions[execution_id] = result

        supervisor: BaseSupervisor | None = None
        try:
            result.status = SupervisorExecutionStatus.INITIALIZING
            supervisor = await self.resource_pool.get_supervisor(
                supervisor_class, config
            )

            # Execute task
            result.status = SupervisorExecutionStatus.EXECUTING
            logger.info(
                f"Executing task {task.id} with {config.supervisor_type} supervisor"
            )

            agent_result = await asyncio.wait_for(
                supervisor.execute(task),
                timeout=config.timeout_seconds,
            )

            # Process result
            result.agent_result = agent_result
            if agent_result.status in ("failed", "timeout"):
                result.status = SupervisorExecutionStatus.FAILED
                if isinstance(agent_result.output, dict) and agent_result.output.get(
                    "error"
                ):
                    result.errors.append(str(agent_result.output["error"]))
                await self.resource_pool.return_supervisor(supervisor)
                supervisor = None
                self.execution_stats["failed_executions"] += 1
                logger.error(
                    f"Execution {execution_id} returned status={agent_result.status}"
                )
            else:
                result.status = SupervisorExecutionStatus.COMPLETED
                result.quality_score = agent_result.confidence

                # Extract supervision quality metrics
                if hasattr(agent_result, "output") and isinstance(
                    agent_result.output, dict
                ):
                    supervision_quality = agent_result.output.get(
                        "supervision_quality", {}
                    )
                    result.supervision_quality = supervision_quality
                    result.consensus_score = supervision_quality.get(
                        "final_consensus_score", 0.0
                    )
                    raw_passes = supervision_quality.get("completed_passes")
                    completed_passes = (
                        raw_passes
                        if isinstance(raw_passes, int)
                        and not isinstance(raw_passes, bool)
                        else None
                    )
                    result.completed_passes = completed_passes
                    result.refinement_rounds = completed_passes

                    coordination_metadata = agent_result.output.get(
                        "coordination_metadata", {}
                    )
                    result.workers_used = len(
                        coordination_metadata.get("workers_used", [])
                    )

                await self.resource_pool.return_supervisor(supervisor)
                supervisor = None

                self.execution_stats["successful_executions"] += 1

                logger.info(f"Completed execution {execution_id} successfully")

        except TimeoutError:
            error_message = (
                f"Supervisor execution timed out after {config.timeout_seconds}s"
            )
            logger.error(f"Execution {execution_id} failed: {error_message}")
            result.status = SupervisorExecutionStatus.FAILED
            result.errors.append(error_message)
            self.execution_stats["failed_executions"] += 1

        except Exception as e:
            logger.error(f"Execution {execution_id} failed: {e}")
            result.status = SupervisorExecutionStatus.FAILED
            result.errors.append(str(e) or type(e).__name__)
            self.execution_stats["failed_executions"] += 1

        finally:
            if supervisor is not None and hasattr(supervisor, "close"):
                try:
                    await supervisor.close()
                except Exception as close_err:
                    logger.warning(
                        f"Failed to close supervisor after execution {execution_id}: "
                        f"{close_err}"
                    )

            # Mark as completed and update stats
            result.mark_completed()
            self.execution_stats["total_executions"] += 1

            total_time = (
                self.execution_stats["average_execution_time"]
                * (self.execution_stats["total_executions"] - 1)
                + result.execution_time_seconds
            )
            self.execution_stats["average_execution_time"] = (
                total_time / self.execution_stats["total_executions"]
            )

            # Remove from active executions
            if execution_id in self.active_executions:
                del self.active_executions[execution_id]

        return result

    async def get_execution_status(
        self, execution_id: str
    ) -> SupervisorExecutionResult | None:
        """Get status of active execution."""
        return self.active_executions.get(execution_id)

    async def cancel_execution(self, execution_id: str) -> bool:
        """Cancel active execution."""
        if execution_id in self.active_executions:
            result = self.active_executions[execution_id]
            result.status = SupervisorExecutionStatus.CANCELLED
            return True
        return False

    async def get_stats(self) -> dict[str, Any]:
        """Get execution statistics."""
        return {
            "execution_stats": self.execution_stats.copy(),
            "active_executions": len(self.active_executions),
            "resource_pool": await self.resource_pool.get_stats(),
        }


class MASRSupervisorBridge:
    """
    Main bridge class integrating MASR routing with supervisor execution.

    This is the primary interface for routing queries through the MASR system
    and executing them via hierarchical supervisors with TalkHier protocol.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        gemini_service: Any | None = None,
        component_registry: TypedRegistry | None = None,
        session_factory: Any | None = None,
        audit_store: ToolAuditStore | None = None,
    ):
        """Initialize MASR-Supervisor bridge."""
        self.config = config or {}
        self.gemini_service = gemini_service
        self.session_factory = session_factory
        self.audit_store = audit_store
        if component_registry is None:
            from src.api.services.component_catalog import (
                get_default_component_registry,
            )

            component_registry = get_default_component_registry()
        self.component_registry = component_registry

        self.translator = RoutingDecisionTranslator(
            self.config.get("translator", {}),
            component_registry=self.component_registry,
        )
        self.resource_pool = ResourcePool(
            self.config.get("resource_pool", {}),
            gemini_service=gemini_service,
            component_registry=self.component_registry,
        )
        self.executor = SupervisorExecutor(
            self.resource_pool,
            self.config.get("executor", {}),
        )
        self.plan_topology_executor = ExecutionPlanTopologyExecutor(
            worker_executor=self._execute_plan_worker,
            capability_checker=self._has_plan_worker_capability,
            upstream_checker=self._plan_worker_supports_upstream,
            verifier=self._verify_plan_worker_output,
        )

    def _has_plan_worker_capability(self, worker_type: str) -> bool:
        key = AGENT_KEYS.get(worker_type)
        return key is not None and key in self.component_registry.keys

    def _plan_worker_supports_upstream(
        self, worker_type: str, parent_count: int
    ) -> bool:
        key = AGENT_KEYS.get(worker_type)
        if key is None or key not in self.component_registry.keys:
            return False
        return supports_upstream(self.component_registry.resolve(key), parent_count)

    def _mcp_audit_store(self) -> ToolAuditStore:
        """Return the explicitly configured store for the live MCP path."""

        audit_store = cast(
            ToolAuditStore | None,
            getattr(self, "audit_store", None),
        )
        if audit_store is not None:
            return audit_store

        session_factory = getattr(self, "session_factory", None)
        if session_factory is None:
            raise RuntimeError(
                "MCP_TOOL_PATH_ENABLED requires an explicit audit store or "
                "session factory"
            )
        return SessionToolAuditStore(session_factory)

    async def _execute_plan_worker(
        self,
        worker: WorkerAssignment,
        task: AgentTask,
    ) -> AgentResult:
        worker_class = self.component_registry.resolve(
            AGENT_KEYS[str(worker.worker_type)]
        )
        worker_config: dict[str, Any] = {
            "permission_scopes": list(worker.permission_scopes),
            "tool_allowlist": list(worker.tool_allowlist),
        }
        if _mcp_tool_path_enabled():
            task_grants = task.context.get(CAPABILITY_GRANTS_CONTEXT_KEY) or ()
            worker_hosts = frozenset(worker.allowed_outbound_hosts)
            grants = tuple(
                grant
                for grant in task_grants
                if grant.tool_name in worker.tool_allowlist
                and set(grant.allowed_hosts).issubset(worker_hosts)
            )
            audit_store = self._mcp_audit_store()
            call_identity = ToolCallIdentity.from_agent_task(task)
            evidence_recorder = None
            library_backend = None
            library_recorder = None
            # Evidence cites the invocation row, so it is wired only to a
            # store that writes one.
            if isinstance(audit_store, SessionToolAuditStore):
                snapshot_store = FilesystemSnapshotStore(
                    root=Path(settings.SOURCE_SNAPSHOT_DIR)
                )
                evidence_recorder = SearchEvidenceRecorder(
                    session_factory=audit_store.session_factory,
                    store=snapshot_store,
                )
                if call_identity.organization_id:
                    try:
                        org_uuid = uuid.UUID(str(call_identity.organization_id))
                    except ValueError:
                        org_uuid = None
                    if org_uuid is not None:
                        library_backend = SessionLibrarySearchBackend(
                            session_factory=audit_store.session_factory,
                            organization_id=org_uuid,
                        )
                        library_recorder = LibraryEvidenceRecorder(
                            session_factory=audit_store.session_factory,
                            store=snapshot_store,
                        )
            else:
                logger.warning("source_evidence_disabled_non_durable_audit_store")
            mcp_kwargs: dict[str, Any] = {
                "audit_store": audit_store,
                "evidence_recorder": evidence_recorder,
                "source_recorder": evidence_recorder,
                "enable_fallback": False,
                "identity": call_identity,
                "grants": grants,
                "budget": task.context.get(BUDGET_LEDGER_CONTEXT_KEY),
                "pinned_versions": task.context.get(PINNED_VERSIONS_CONTEXT_KEY),
            }
            if library_backend is not None:
                mcp_kwargs["library_backend"] = library_backend
            if library_recorder is not None:
                mcp_kwargs["library_recorder"] = library_recorder
            worker_config["mcp_integration"] = MCPIntegration(**mcp_kwargs)
        worker_instance = worker_class(
            gemini_service=self.gemini_service,
            cache_client=None,
            config=worker_config,
        )
        task = replace(
            task, input_data=adapt_upstream_input(worker_class, task.input_data)
        )
        return await worker_instance.execute(task)

    async def _verify_plan_worker_output(
        self,
        worker: WorkerAssignment,
        worker_task: AgentTask,
        worker_result: AgentResult,
        round_num: int = 1,
    ) -> dict[str, Any]:
        """Run the registered VerificationAgent over a plan worker's output."""
        content = extract_verifiable_text(worker_result.output)
        if not content.strip():
            return {
                "verdict": "revise",
                "report": "Worker produced empty content.",
                "issues": ["1. Worker produced empty content."],
            }
        try:
            verification_cls = self.component_registry.resolve(
                AGENT_KEYS["verification"]
            )
            verification_agent = verification_cls(
                gemini_service=self.gemini_service,
                cache_client=None,
                config={
                    "component_registry": self.component_registry,
                    "permission_scopes": [],
                    "tool_allowlist": [],
                },
            )
            # Strip the target worker's delegation brief so the verifier never
            # inherits the worker's role instructions, and scope its worker key.
            verifier_context = {
                key: value
                for key, value in worker_task.context.items()
                if key != DELEGATION_BRIEF_CONTEXT_KEY
            }
            base_scope = str(
                verifier_context.get(WORKER_SCOPE_CONTEXT_KEY) or worker_task.id
            )
            verifier_context[WORKER_SCOPE_CONTEXT_KEY] = (
                f"{base_scope}:verify:{round_num}"
            )
            verification_task = AgentTask(
                id=f"{worker_task.id}:verify:{round_num}",
                agent_type="verification",
                input_data={
                    "query": str(
                        worker_task.input_data.get("query") or worker.objective
                    ),
                    "content": content,
                    "provider_model_policy": worker_task.input_data.get(
                        "provider_model_policy"
                    ),
                },
                context=verifier_context,
                timeout=worker_task.timeout,
                priority=worker_task.priority,
            )
            verification_result = await verification_agent.execute(verification_task)
            if str(verification_result.status).lower() not in {"success", "completed"}:
                return {
                    "verdict": "failed",
                    "verifier_failed": True,
                    "failure_code": "VERIFIER_FAILED",
                    "report": "Verification agent did not succeed.",
                    "issues": [],
                }
            report_text = str(verification_result.output.get("content", ""))
            return {
                "verdict": parse_verdict(report_text),
                "report": report_text,
                "issues": extract_issues_from_report(report_text),
            }
        except (
            BudgetExceededError,
            PlanProviderUnavailableError,
            DeadlineExceededError,
            asyncio.CancelledError,
            TimeoutError,
        ):
            raise
        except (
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            LookupError,
            OSError,
        ) as exc:
            logger.error(
                "plan_worker_verification_failed",
                worker_id=str(worker.worker_id),
                round=round_num,
                error=str(exc),
            )
            return {
                "verdict": "failed",
                "verifier_failed": True,
                "failure_code": "VERIFIER_FAILED",
                "report": "Verification execution failed.",
                "issues": [],
            }

    def admit_execution_plan(self, execution_plan: ExecutionPlan) -> None:
        """Synchronously validate plan-backed execution before service state exists."""

        self.plan_topology_executor.admit(execution_plan)

    async def execute_execution_plan(
        self,
        execution_plan: ExecutionPlan,
        task: AgentTask,
    ) -> PlanExecutionResult:
        """Execute a compiled plan without translating it to a supervisor graph."""

        return await self.plan_topology_executor.execute(execution_plan, task)

    async def get_bridge_stats(self) -> dict[str, Any]:
        """Get comprehensive bridge statistics."""
        return {
            "translator": {"active": True},  # Could add translator stats
            "executor": await self.executor.get_stats(),
        }

    async def health_check(self) -> HealthCheckDict:
        """Perform health check on bridge components."""
        health_dict: HealthCheckDict = {
            "status": "healthy",
            "metrics": {
                "active_executions": len(self.executor.active_executions),
            },
            "components": {
                "bridge": "active",
                "executor": "active",
            },
        }
        return health_dict

    async def cleanup(self) -> None:
        """Cleanup bridge resources."""
        await self.resource_pool.cleanup()
        logger.info("MASR-Supervisor bridge cleanup completed")


__all__ = [
    "MASRSupervisorBridge",
    "ResourcePool",
    "RoutingDecisionTranslator",
    "SupervisorConfiguration",
    "SupervisorExecutionResult",
    "SupervisorExecutionStatus",
    "SupervisorExecutor",
]
