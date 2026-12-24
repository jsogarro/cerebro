"""
Agent Execution Service

Service layer for direct agent execution following research-validated patterns:
- Chain-of-Agents (sequential execution)
- Mixture-of-Agents (parallel execution with aggregation)
- Direct agent interaction with performance tracking

Based on academic research:
- "LLMs Working in Harmony" - Chain and Mixture patterns
- "Talk Structurally, Act Hierarchically" - Quality assurance
- Anthropic Engineering approach - Built-in evaluation
"""

import asyncio
import json
import statistics
import uuid
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from fastapi import HTTPException, Request, status
from structlog import get_logger

from ...agents.base import BaseAgent
from ...agents.factory import AgentFactory
from ...agents.integrations.mcp_integration import MCPIntegration
from ...agents.integrations.mcp_tool_specs import TOOL_SOURCE_FETCH
from ...agents.llm_worker_base import (
    UPSTREAM_PAYLOAD_LIMIT_BYTES,
    UPSTREAM_RESULTS_KEY,
    UpstreamInput,
    adapt_upstream_input,
    render_upstream_evidence,
)
from ...agents.models import AgentTask
from ...agents.tools.mediation import SelfIssueLimits, ToolCallIdentity
from ...core.acquisition.search_result import RetrievedSource, canonical_doi
from ...core.config import settings
from ...core.contracts.execution_plan import WorkerAssignment
from ...core.kernel import BoundedTaskRunner, TypedRegistry
from ...core.kernel.component_keys import API_AGENT_KEYS, PUBLIC_INPUT_KEYS
from ...models.agent_api_models import (
    AgentCapability,
    AgentExecutionRequest,
    AgentExecutionResponse,
    AgentHealthStatus,
    AgentInfo,
    AgentMetricsResponse,
    AgentType,
    ChainOfAgentsRequest,
    ChainOfAgentsResponse,
    MixtureOfAgentsRequest,
    MixtureOfAgentsResponse,
)
from ...models.execution_authority import ExecutionAuthorityBinding

logger = get_logger()


_FAILED_STATUSES = {"failed", "timeout"}
_MAX_SOURCES_MIN = 1
_MAX_SOURCES_MAX = 100
# Direct executions have no durable run or evidence owner, so tools that write
# persistent snapshots to disk stay excluded from direct self-issued grants.
_DIRECT_PERSISTING_TOOLS: frozenset[str] = frozenset({TOOL_SOURCE_FETCH})


def _validate_lifted_parameters(
    agent_type: AgentType, parameters: Mapping[str, Any]
) -> None:
    """Validate direct-API parameter bounds before launching a worker."""
    allowed = PUBLIC_INPUT_KEYS.get(agent_type, frozenset())
    if "max_sources" in allowed and "max_sources" in parameters:
        max_sources = parameters["max_sources"]
        if (
            isinstance(max_sources, bool)
            or not isinstance(max_sources, int)
            or not (_MAX_SOURCES_MIN <= max_sources <= _MAX_SOURCES_MAX)
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "code": "VALIDATION_ERROR",
                    "message": (
                        f"max_sources must be an integer between "
                        f"{_MAX_SOURCES_MIN} and {_MAX_SOURCES_MAX}"
                    ),
                },
            )
    if agent_type is AgentType.SYNTHESIS and "findings" in parameters:
        findings = parameters["findings"]
        if not isinstance(findings, list) or not all(
            isinstance(item, dict) for item in findings
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "code": "VALIDATION_ERROR",
                    "message": "findings must be a list of objects",
                },
            )


def _upstream_rendered_bytes(upstream: Mapping[str, dict[str, Any]]) -> int:
    return sum(
        len(render_upstream_evidence(key, entry).encode())
        for key, entry in upstream.items()
    )


def _projected_handoff_bytes(payload: Any) -> int:
    return len(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))


def _map_literature_sources(records: Any) -> list[dict[str, Any]]:
    """Project search records to the structured citation fields the formatter reads."""
    if not isinstance(records, list):
        return []
    mapped: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        bib = RetrievedSource.from_record(record).bibliography()
        title = bib.get("title")
        if not title:
            continue
        entry: dict[str, Any] = {"title": title}
        if "doi" in bib:
            entry["doi"] = bib["doi"]
        if "authors" in bib:
            entry["authors"] = bib["authors"]
        if "year" in bib:
            entry["year"] = bib["year"]
        if "venue" in bib:
            entry["journal"] = bib["venue"]
        mapped.append(entry)
    return mapped


def _merge_citation_sources(
    caller_sources: list[dict[str, Any]],
    mapped_sources: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge caller sources first, dropping mapped records whose canonical DOI collides."""
    caller_dois: set[str] = set()
    for src in caller_sources:
        if not isinstance(src, Mapping):
            continue
        raw_doi = src.get("doi")
        canon = canonical_doi(raw_doi if isinstance(raw_doi, str) else None)
        if canon is not None:
            caller_dois.add(canon)

    deduped_mapped: list[dict[str, Any]] = []
    for src in mapped_sources:
        raw_doi = src.get("doi")
        canon = canonical_doi(raw_doi if isinstance(raw_doi, str) else None)
        if canon is not None and canon in caller_dois:
            continue
        deduped_mapped.append(src)
    return [*caller_sources, *deduped_mapped], deduped_mapped


def _select_worker_assignment(
    authority: ExecutionAuthorityBinding | None, worker_type: str
) -> WorkerAssignment | None:
    """Select the unique, permission-scoped worker assignment matching ``worker_type``."""
    if authority is None:
        return None
    matches = [w for w in authority.workers if str(w.worker_type) == worker_type]
    if len(matches) != 1:
        return None
    assignment = matches[0]
    if not assignment.permission_scopes:
        return None
    return assignment


def _new_metrics() -> dict[AgentType, dict[str, Any]]:
    return {
        agent_type: {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "total_execution_time": 0.0,
            "total_quality_score": 0.0,
            "total_cost": 0.0,
            "last_execution": None,
            "quality_history": [],  # Last 100 executions
            "performance_history": [],  # Last 100 executions
        }
        for agent_type in AgentType
    }


def _rollup_status(failed: int, total: int) -> str:
    """Roll member outcomes up into completed, partial or failed."""
    if total == 0 or failed == 0:
        return "completed"
    return "failed" if failed >= total else "partial"


class AgentExecutionService:
    """
    Service for executing agents using research-validated patterns.

    Implements Chain-of-Agents, Mixture-of-Agents, and direct execution
    with built-in performance tracking and quality assurance.
    """

    def __init__(
        self,
        agent_factory: AgentFactory | None = None,
        component_registry: TypedRegistry | None = None,
    ):
        """Initialize agent execution service."""

        # Agent management
        if component_registry is None and agent_factory is not None:
            component_registry = agent_factory.component_registry
        if component_registry is None:
            from .component_catalog import get_default_component_registry

            component_registry = get_default_component_registry()
        if (
            agent_factory is not None
            and agent_factory.component_registry is not component_registry
        ):
            raise TypeError(
                "AgentFactory and AgentExecutionService must share one "
                "component registry"
            )
        self.component_registry = component_registry
        self.agent_factory = agent_factory or AgentFactory(self.component_registry)

        # Execution tracking
        self.active_executions: dict[str, dict[str, Any]] = {}

        # Performance tracking per agent type
        self.agent_metrics: dict[AgentType, dict[str, Any]] = _new_metrics()
        # The same counters kept per organization; tenant-facing endpoints read
        # these so one tenant never sees another's activity.
        self._org_metrics: dict[str, dict[AgentType, dict[str, Any]]] = {}

        # Service configuration
        self.max_concurrent_executions = settings.AGENTS_MAX_CONCURRENT
        self.default_timeout_seconds = settings.AGENTS_DEFAULT_TIMEOUT
        self.enable_performance_tracking = True

    @property
    def agent_type_mapping(self) -> dict[AgentType, str]:
        """Expose the legacy API-enum aliases without owning implementations."""

        return {
            agent_type: key.name.replace("-", "_")
            for agent_type, key in API_AGENT_KEYS.items()
        }

    async def execute_single_agent(
        self,
        agent_type: AgentType,
        request: AgentExecutionRequest,
        *,
        timeout_seconds: float | None = None,
        authority: ExecutionAuthorityBinding | None = None,
        _upstream_results: dict[str, dict[str, Any]] | None = None,
        _runtime_inputs: dict[str, Any] | None = None,
        _handoff_payload_bytes: int = 0,
    ) -> AgentExecutionResponse:
        """
        Execute single agent following direct interaction pattern.

        Args:
            agent_type: Type of agent to execute
            request: Execution request with query and parameters
            timeout_seconds: Optional timeout override
            authority: Resolved execution authority binding, if any

        Returns:
            Agent execution response with results and metrics
        """

        _validate_lifted_parameters(agent_type, request.parameters)

        execution_id = str(uuid.uuid4())
        start_time = datetime.now()

        if len(self.active_executions) >= self.max_concurrent_executions:
            raise RuntimeError(
                f"Maximum concurrent executions ({self.max_concurrent_executions}) reached"
            )

        # Track execution
        execution_context = {
            "execution_id": execution_id,
            "agent_type": agent_type.value,
            "status": "pending",
            "started_at": start_time,
            "request": request.model_dump(),
            "organization_id": request.organization_id,
        }
        self.active_executions[execution_id] = execution_context

        try:
            execution_context["status"] = "running"

            allowed_keys = PUBLIC_INPUT_KEYS.get(agent_type, frozenset())
            input_data: dict[str, Any] = {
                key: request.parameters[key]
                for key in allowed_keys
                if key in request.parameters
            }
            input_data.update(
                {
                    "query": request.query,
                    "context": request.context,
                    "parameters": request.parameters,
                    "quality_threshold": request.quality_threshold,
                    "enable_refinement": request.enable_refinement,
                    "max_refinement_rounds": request.max_refinement_rounds,
                }
            )
            if _runtime_inputs:
                input_data.update(_runtime_inputs)

            upstream: dict[str, dict[str, Any]] = {}
            if _upstream_results:
                upstream.update(_upstream_results)
            if agent_type is AgentType.SYNTHESIS and request.parameters.get("findings"):
                for idx, item in enumerate(request.parameters["findings"]):
                    upstream[f"finding_{idx}"] = {"output": item}

            upstream_bytes = (
                _upstream_rendered_bytes(upstream) if upstream else 0
            ) + _handoff_payload_bytes
            if upstream_bytes > UPSTREAM_PAYLOAD_LIMIT_BYTES:
                detail = (
                    f"upstream data exceeds {UPSTREAM_PAYLOAD_LIMIT_BYTES} bytes"
                )
                response = AgentExecutionResponse(
                    execution_id=execution_id,
                    agent_type=agent_type,
                    status="failed",
                    output={
                        "error": detail,
                        "error_code": "UPSTREAM_PAYLOAD_TOO_LARGE",
                        "reason": "UPSTREAM_PAYLOAD_TOO_LARGE",
                    },
                    confidence=0.0,
                    quality_score=0.0,
                    execution_time_seconds=(
                        datetime.now() - start_time
                    ).total_seconds(),
                    started_at=start_time,
                    completed_at=datetime.now(),
                    errors=[f"UPSTREAM_PAYLOAD_TOO_LARGE: {detail}"],
                )
                await self._update_agent_metrics(
                    agent_type,
                    response,
                    success=False,
                    organization_id=request.organization_id,
                )
                return response

            if upstream:
                worker_class = self._resolve_worker_class(agent_type)
                input_data[UPSTREAM_RESULTS_KEY] = upstream
                input_data = adapt_upstream_input(worker_class, input_data)

            task = AgentTask(
                id=f"api_{execution_id}",
                agent_type=agent_type.value,
                input_data=input_data,
            )

            agent = (
                await self._get_agent_instance(agent_type)
                if authority is None
                else await self._get_agent_instance(
                    agent_type, task=task, authority=authority
                )
            )

            effective_timeout = (
                timeout_seconds
                if timeout_seconds is not None
                else (
                    request.timeout_seconds
                    if "timeout_seconds" in request.model_fields_set
                    else self.default_timeout_seconds
                )
            )

            # Execute with timeout
            agent_result = await asyncio.wait_for(
                agent.execute(task),
                timeout=effective_timeout,
            )

            execution_time = (datetime.now() - start_time).total_seconds()

            response = AgentExecutionResponse(
                execution_id=execution_id,
                agent_type=agent_type,
                status=agent_result.status,
                output=agent_result.output
                if isinstance(agent_result.output, dict)
                else {"result": agent_result.output},
                confidence=agent_result.confidence,
                quality_score=agent_result.confidence,  # Use confidence as quality proxy
                execution_time_seconds=execution_time,
                started_at=start_time,
                completed_at=datetime.now(),
                refinement_rounds=0,  # Would be extracted from agent metadata
                consensus_achieved=agent_result.status == "success",
            )

            await self._update_agent_metrics(
                agent_type,
                response,
                success=agent_result.status == "success",
                organization_id=request.organization_id,
            )

            logger.info(
                f"Single agent execution completed: {agent_type.value} in {execution_time:.2f}s"
            )

            return response

        except TimeoutError:
            logger.error(
                f"Agent execution timed out: {agent_type.value} after {effective_timeout}s"
            )

            response = AgentExecutionResponse(
                execution_id=execution_id,
                agent_type=agent_type,
                status="failed",
                output={"error": "Execution timed out"},
                confidence=0.0,
                quality_score=0.0,
                execution_time_seconds=(datetime.now() - start_time).total_seconds(),
                started_at=start_time,
                completed_at=datetime.now(),
                errors=[f"Execution timed out after {effective_timeout} seconds"],
            )

            await self._update_agent_metrics(
                agent_type,
                response,
                success=False,
                organization_id=request.organization_id,
            )

            return response

        except Exception as e:
            logger.error(f"Agent execution failed: {agent_type.value} - {e}")

            response = AgentExecutionResponse(
                execution_id=execution_id,
                agent_type=agent_type,
                status="failed",
                output={"error": str(e)},
                confidence=0.0,
                quality_score=0.0,
                execution_time_seconds=(datetime.now() - start_time).total_seconds(),
                started_at=start_time,
                completed_at=datetime.now(),
                errors=[str(e)],
            )

            await self._update_agent_metrics(
                agent_type,
                response,
                success=False,
                organization_id=request.organization_id,
            )

            return response

        finally:
            # Clean up tracking
            if execution_id in self.active_executions:
                del self.active_executions[execution_id]

    async def execute_chain_of_agents(
        self,
        request: ChainOfAgentsRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> ChainOfAgentsResponse:
        """
        Execute Chain-of-Agents following sequential pattern.

        Based on "LLMs Working in Harmony" research - agents execute
        sequentially with each agent building on the previous results.

        Args:
            request: Chain execution request
            authority: Resolved execution authority binding, if any

        Returns:
            Chain execution response with intermediate and final results
        """

        for agent_type in request.agent_chain:
            _validate_lifted_parameters(agent_type, request.parameters)

        execution_id = str(uuid.uuid4())
        start_time = datetime.now()

        logger.info(
            f"Starting Chain-of-Agents execution: {[a.value for a in request.agent_chain]}"
        )

        response = ChainOfAgentsResponse(
            execution_id=execution_id,
            status="running",
            agent_chain=request.agent_chain,
            intermediate_results=[],
            upstream_from=[],
            final_result={},
            overall_confidence=0.0,
            total_execution_time_seconds=0.0,
            agent_execution_times=[],
            chain_quality_score=0.0,
            quality_improvement=0.0,
            started_at=start_time,
        )

        try:
            successful_steps: list[tuple[str, AgentType, dict[str, Any]]] = []
            quality_scores = []
            confidence_scores = []
            failed_steps = 0

            # Execute agents sequentially
            for step_number, agent_type in enumerate(request.agent_chain):
                step_start = datetime.now()
                is_citation_after_lit = (
                    agent_type is AgentType.CITATION
                    and AgentType.LITERATURE_REVIEW in request.agent_chain[:step_number]
                )

                step_upstream: dict[str, dict[str, Any]] = {}
                step_runtime_inputs: dict[str, Any] = {}
                step_upstream_from: list[str] = []
                step_handoff_bytes = 0

                if is_citation_after_lit:
                    step_runtime_inputs["allow_model_fallback"] = False
                    raw_caller = request.parameters.get("sources")
                    caller_sources = (
                        list(raw_caller) if isinstance(raw_caller, list) else []
                    )
                    mapped_sources: list[dict[str, Any]] = []
                    lit_step_key: str | None = None
                    if request.pass_intermediate_results:
                        for prev_key, prev_type, prev_output in reversed(
                            successful_steps
                        ):
                            if prev_type is AgentType.LITERATURE_REVIEW:
                                mapped_sources = _map_literature_sources(
                                    prev_output.get("sources_found")
                                )
                                lit_step_key = prev_key
                                break
                    merged_sources, delivered_mapped = _merge_citation_sources(
                        caller_sources, mapped_sources
                    )
                    step_runtime_inputs["sources"] = merged_sources
                    if delivered_mapped and lit_step_key is not None:
                        step_upstream_from = [lit_step_key]
                        step_handoff_bytes = _projected_handoff_bytes(delivered_mapped)
                elif request.pass_intermediate_results and successful_steps:
                    worker_class = self._resolve_worker_class(agent_type)
                    mode = getattr(worker_class, "upstream_input", UpstreamInput.NONE)
                    if mode is UpstreamInput.KEYED:
                        selected = successful_steps
                    elif mode is UpstreamInput.SINGLE:
                        selected = successful_steps[-1:]
                    else:
                        selected = []
                    for prev_key, _prev_type, prev_output in selected:
                        step_upstream[prev_key] = {"output": prev_output}
                    step_upstream_from = [prev_key for prev_key, _, _ in selected]

                agent_request = AgentExecutionRequest(
                    query=request.query,
                    context=dict(request.context),
                    parameters=dict(request.parameters),
                    timeout_seconds=request.timeout_per_agent_seconds,
                    enable_refinement=False,
                    user_id=None,
                    session_id=None,
                    organization_id=request.organization_id,
                )

                single_kwargs: dict[str, Any] = {"authority": authority}
                if step_upstream:
                    single_kwargs["_upstream_results"] = step_upstream
                if step_runtime_inputs:
                    single_kwargs["_runtime_inputs"] = step_runtime_inputs
                if step_handoff_bytes:
                    single_kwargs["_handoff_payload_bytes"] = step_handoff_bytes

                agent_response = await self.execute_single_agent(
                    agent_type, agent_request, **single_kwargs
                )
                step_time = (datetime.now() - step_start).total_seconds()

                if agent_response.output.get("reason") == "UPSTREAM_PAYLOAD_TOO_LARGE":
                    step_upstream_from = []

                # Record step results
                response.intermediate_results.append(agent_response.output)
                response.upstream_from.append(step_upstream_from)
                response.agent_execution_times.append(step_time)
                quality_scores.append(agent_response.quality_score)
                confidence_scores.append(agent_response.confidence)

                step_failed = agent_response.status in _FAILED_STATUSES
                failed_steps += step_failed

                if not step_failed:
                    step_key = (
                        f"step_{step_number}:{agent_type.value.replace('-', '_')}"
                    )
                    successful_steps.append(
                        (step_key, agent_type, agent_response.output)
                    )

                if (
                    request.early_stopping
                    and agent_response.quality_score < request.quality_threshold
                ):
                    response.early_stopped = True
                    response.stopped_at_agent = agent_type
                    logger.info(
                        f"Chain early stopped at {agent_type.value} due to low quality"
                    )
                    break

            response.final_result = (
                response.intermediate_results[-1]
                if response.intermediate_results
                else {}
            )
            response.overall_confidence = (
                statistics.mean(confidence_scores) if confidence_scores else 0.0
            )
            response.chain_quality_score = (
                statistics.mean(quality_scores) if quality_scores else 0.0
            )

            if len(quality_scores) > 1:
                response.quality_improvement = quality_scores[-1] - quality_scores[0]

            response.status = _rollup_status(failed_steps, len(confidence_scores))
            response.completed_at = datetime.now()
            response.total_execution_time_seconds = (
                response.completed_at - response.started_at
            ).total_seconds()

            logger.info(
                f"Chain-of-Agents completed: {len(request.agent_chain)} agents in {response.total_execution_time_seconds:.2f}s"
            )

            return response

        except Exception as e:
            logger.error(f"Chain-of-Agents execution failed: {e}")

            response.status = "failed"
            response.errors = [str(e)]
            response.completed_at = datetime.now()
            response.total_execution_time_seconds = (
                response.completed_at - response.started_at
            ).total_seconds()

            return response

    async def execute_mixture_of_agents(
        self,
        request: MixtureOfAgentsRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> MixtureOfAgentsResponse:
        """
        Execute Mixture-of-Agents following parallel pattern.

        Based on "LLMs Working in Harmony" research - agents execute
        in parallel and results are intelligently aggregated.

        Args:
            request: Mixture execution request
            authority: Resolved execution authority binding, if any

        Returns:
            Mixture execution response with aggregated results
        """

        for agent_type in request.agent_types:
            _validate_lifted_parameters(agent_type, request.parameters)

        execution_id = str(uuid.uuid4())
        start_time = datetime.now()

        logger.info(
            f"Starting Mixture-of-Agents execution: {[a.value for a in request.agent_types]}"
        )

        response = MixtureOfAgentsResponse(
            execution_id=execution_id,
            status="running",
            agent_types=request.agent_types,
            agent_results={},
            aggregated_result={},
            consensus_score=0.0,
            aggregation_strategy=request.aggregation_strategy,
            agent_weights={},
            consensus_achieved=False,
            total_execution_time_seconds=0.0,
            parallel_efficiency=0.0,
            mixture_quality_score=0.0,
            inter_agent_agreement=0.0,
            started_at=start_time,
        )

        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + request.timeout_seconds
            agent_specs = []

            for agent_type in request.agent_types:
                agent_request = AgentExecutionRequest(
                    query=request.query,
                    context=request.context,
                    parameters=dict(request.parameters),
                    timeout_seconds=min(request.timeout_seconds, 600),
                    enable_refinement=False,
                    user_id=None,
                    session_id=None,
                    organization_id=request.organization_id,
                )

                agent_specs.append((agent_type, agent_request))

            async def execute_agent(
                agent_spec: tuple[AgentType, AgentExecutionRequest],
            ) -> AgentExecutionResponse:
                agent_type, agent_request = agent_spec
                remaining_seconds = deadline - loop.time()
                if remaining_seconds <= 0:
                    raise TimeoutError
                return await self.execute_single_agent(
                    agent_type,
                    agent_request,
                    timeout_seconds=remaining_seconds,
                    authority=authority,
                )

            # Wait for all agents to complete
            agent_results = {}
            execution_times = {}

            async with asyncio.timeout_at(deadline):
                mixture_results = await BoundedTaskRunner[
                    tuple[AgentType, AgentExecutionRequest], AgentExecutionResponse
                ](request.max_parallel).run(
                    agent_specs,
                    execute_agent,
                    return_exceptions=True,
                )

            for (agent_type, _), agent_result in zip(
                agent_specs,
                mixture_results,
                strict=True,
            ):
                if isinstance(agent_result, BaseException):
                    logger.error(
                        f"Mixture agent {agent_type.value} failed: {agent_result}"
                    )
                    continue

                agent_results[agent_type.value] = agent_result
                execution_times[agent_type.value] = agent_result.execution_time_seconds

            # Aggregate results using specified strategy
            aggregated_result = await self._aggregate_mixture_results(
                agent_results,
                request.aggregation_strategy,
                request.weight_by_confidence,
                request.consensus_threshold,
            )

            response.agent_results = {
                agent_type: result.output
                for agent_type, result in agent_results.items()
            }
            response.aggregated_result = aggregated_result["result"]
            response.consensus_score = aggregated_result["consensus_score"]
            response.consensus_achieved = aggregated_result["consensus_achieved"]
            response.agent_weights = aggregated_result["weights"]

            quality_scores = [result.quality_score for result in agent_results.values()]
            if quality_scores:
                response.mixture_quality_score = statistics.mean(quality_scores)
                response.inter_agent_agreement = (
                    1.0 - statistics.stdev(quality_scores)
                    if len(quality_scores) > 1
                    else 1.0
                )

            failed_agents = len(request.agent_types) - sum(
                result.status not in _FAILED_STATUSES
                for result in agent_results.values()
            )
            response.status = _rollup_status(failed_agents, len(request.agent_types))
            response.completed_at = datetime.now()
            response.total_execution_time_seconds = (
                response.completed_at - response.started_at
            ).total_seconds()

            # Preserve individual execution-time inputs for efficiency while
            # reporting the actual mixture wall-clock duration across bounded
            # waves instead of the longest individual agent response.
            if execution_times and response.total_execution_time_seconds > 0:
                theoretical_sequential_time = sum(execution_times.values())
                response.parallel_efficiency = (
                    theoretical_sequential_time / response.total_execution_time_seconds
                )

            logger.info(
                f"Mixture-of-Agents completed: {len(request.agent_types)} agents, consensus: {response.consensus_score:.3f}"
            )

            return response

        except Exception as e:
            logger.error(f"Mixture-of-Agents execution failed: {e}")

            response.status = "failed"
            response.errors = [str(e)]
            response.completed_at = datetime.now()
            response.total_execution_time_seconds = (
                response.completed_at - response.started_at
            ).total_seconds()

            return response

    async def _aggregate_mixture_results(
        self,
        agent_results: dict[str, AgentExecutionResponse],
        strategy: str,
        weight_by_confidence: bool,
        consensus_threshold: float,
    ) -> dict[str, Any]:
        """Aggregate results from mixture of agents."""

        if not agent_results:
            return {
                "result": {},
                "consensus_score": 0.0,
                "consensus_achieved": False,
                "weights": {},
            }

        if weight_by_confidence:
            total_confidence = sum(
                result.confidence for result in agent_results.values()
            )
            weights = (
                {
                    agent_type: result.confidence / total_confidence
                    for agent_type, result in agent_results.items()
                }
                if total_confidence > 0
                else {
                    agent_type: 1.0 / len(agent_results) for agent_type in agent_results
                }
            )
        else:
            weights = {
                agent_type: 1.0 / len(agent_results) for agent_type in agent_results
            }

        # Aggregate based on strategy
        if strategy == "consensus":
            aggregated = await self._consensus_aggregation(agent_results, weights)
        elif strategy == "weighted_average":
            aggregated = await self._weighted_average_aggregation(
                agent_results, weights
            )
        elif strategy == "best_quality":
            aggregated = await self._best_quality_aggregation(agent_results)
        else:
            # Default to consensus
            aggregated = await self._consensus_aggregation(agent_results, weights)

        confidence_scores = [result.confidence for result in agent_results.values()]
        consensus_score = (
            1.0 - statistics.stdev(confidence_scores)
            if len(confidence_scores) > 1
            else 1.0
        )
        consensus_achieved = consensus_score >= consensus_threshold

        return {
            "result": aggregated,
            "consensus_score": consensus_score,
            "consensus_achieved": consensus_achieved,
            "weights": weights,
        }

    async def _consensus_aggregation(
        self,
        agent_results: dict[str, AgentExecutionResponse],
        weights: dict[str, float],
    ) -> dict[str, Any]:
        """Aggregate results using consensus method."""

        # Simplified consensus: combine all outputs weighted by confidence
        aggregated: dict[str, Any] = {
            "consensus_method": "weighted_combination",
            "agent_contributions": {},
            "synthesized_findings": [],
            "confidence_weighted_summary": "",
        }

        for agent_type, result in agent_results.items():
            weight = weights.get(agent_type, 0.0)

            aggregated["agent_contributions"][agent_type] = {
                "output": result.output,
                "confidence": result.confidence,
                "weight": weight,
            }

            # Extract key findings for synthesis
            if isinstance(result.output, dict):
                findings = result.output.get(
                    "findings", result.output.get("analysis", [])
                )
                if isinstance(findings, list):
                    aggregated["synthesized_findings"].extend(findings)

        return aggregated

    async def _weighted_average_aggregation(
        self,
        agent_results: dict[str, AgentExecutionResponse],
        weights: dict[str, float],
    ) -> dict[str, Any]:
        """Aggregate results using weighted average method."""

        aggregated: dict[str, Any] = {
            "aggregation_method": "weighted_average",
            "weighted_results": {},
            "overall_confidence": 0.0,
        }

        total_weighted_confidence = 0.0

        for agent_type, result in agent_results.items():
            weight = weights.get(agent_type, 0.0)
            weighted_confidence = result.confidence * weight
            total_weighted_confidence += weighted_confidence

            aggregated["weighted_results"][agent_type] = {
                "output": result.output,
                "confidence": result.confidence,
                "weight": weight,
                "weighted_contribution": weighted_confidence,
            }

        aggregated["overall_confidence"] = total_weighted_confidence

        return aggregated

    async def _best_quality_aggregation(
        self, agent_results: dict[str, AgentExecutionResponse]
    ) -> dict[str, Any]:
        """Aggregate by selecting best quality result."""

        # Find agent with highest quality score
        best_agent = max(agent_results.items(), key=lambda x: x[1].quality_score)

        best_agent_type, best_result = best_agent

        return {
            "aggregation_method": "best_quality",
            "selected_agent": best_agent_type,
            "primary_result": best_result.output,
            "quality_score": best_result.quality_score,
            "alternative_results": {
                agent_type: result.output
                for agent_type, result in agent_results.items()
                if agent_type != best_agent_type
            },
        }

    async def get_agent_list(self) -> list[AgentInfo]:
        """Get list of available agents with capabilities."""

        agents = []

        # Define agent information (would be populated from agent registry)
        agent_info_map: dict[AgentType, dict[str, Any]] = {
            AgentType.LITERATURE_REVIEW: {
                "name": "Literature Review Agent",
                "description": "Searches and analyzes academic literature from multiple databases",
                "capabilities": [
                    AgentCapability.DATABASE_SEARCH,
                    AgentCapability.SOURCE_EVALUATION,
                ],
                "complexity_handling": ["simple", "moderate", "complex"],
                "optimal_domains": ["research", "academic", "literature"],
                "average_execution_time_ms": 45000,
                "reliability_score": 0.95,
                "quality_score": 0.90,
            },
            AgentType.CITATION: {
                "name": "Citation & Verification Agent",
                "description": "Verifies sources and formats citations in multiple styles",
                "capabilities": [
                    AgentCapability.CITATION_FORMATTING,
                    AgentCapability.SOURCE_EVALUATION,
                ],
                "complexity_handling": ["simple", "moderate"],
                "optimal_domains": ["citation", "verification", "academic"],
                "average_execution_time_ms": 20000,
                "reliability_score": 0.98,
                "quality_score": 0.85,
            },
            AgentType.METHODOLOGY: {
                "name": "Methodology Agent",
                "description": "Designs research methodology and identifies potential biases",
                "capabilities": [
                    AgentCapability.RESEARCH_DESIGN,
                    AgentCapability.BIAS_DETECTION,
                ],
                "complexity_handling": ["moderate", "complex"],
                "optimal_domains": ["methodology", "research_design", "validation"],
                "average_execution_time_ms": 30000,
                "reliability_score": 0.92,
                "quality_score": 0.88,
            },
            AgentType.COMPARATIVE_ANALYSIS: {
                "name": "Comparative Analysis Agent",
                "description": "Compares different approaches and synthesizes contrasting viewpoints",
                "capabilities": [
                    AgentCapability.FRAMEWORK_COMPARISON,
                    AgentCapability.EVIDENCE_SYNTHESIS,
                ],
                "complexity_handling": ["moderate", "complex"],
                "optimal_domains": ["comparison", "analysis", "evaluation"],
                "average_execution_time_ms": 35000,
                "reliability_score": 0.90,
                "quality_score": 0.87,
            },
            AgentType.SYNTHESIS: {
                "name": "Synthesis Agent",
                "description": "Integrates findings and creates coherent narratives",
                "capabilities": [
                    AgentCapability.INTEGRATION,
                    AgentCapability.NARRATIVE_BUILDING,
                ],
                "complexity_handling": ["moderate", "complex"],
                "optimal_domains": ["synthesis", "integration", "narrative"],
                "average_execution_time_ms": 40000,
                "reliability_score": 0.93,
                "quality_score": 0.91,
            },
            AgentType.FINANCIAL_ANALYSIS: {
                "name": "Financial Analysis Agent",
                "description": "Analyzes financial-statement figures and computes/interprets key ratios",
                "capabilities": [
                    AgentCapability.EVIDENCE_SYNTHESIS,
                    AgentCapability.FRAMEWORK_COMPARISON,
                ],
                "complexity_handling": ["moderate", "complex"],
                "optimal_domains": ["finance", "financial_analysis", "accounting"],
                "average_execution_time_ms": 30000,
                "reliability_score": 0.92,
                "quality_score": 0.88,
            },
            AgentType.VALUATION: {
                "name": "Valuation Agent",
                "description": "Produces DCF/comparables valuations from provided assumptions",
                "capabilities": [
                    AgentCapability.EVIDENCE_SYNTHESIS,
                    AgentCapability.INTEGRATION,
                ],
                "complexity_handling": ["moderate", "complex"],
                "optimal_domains": ["finance", "valuation", "investment"],
                "average_execution_time_ms": 35000,
                "reliability_score": 0.90,
                "quality_score": 0.87,
            },
            AgentType.RISK_ASSESSMENT: {
                "name": "Risk Assessment Agent",
                "description": "Qualitatively assesses risks of an investment thesis or portfolio",
                "capabilities": [
                    AgentCapability.BIAS_DETECTION,
                    AgentCapability.EVIDENCE_SYNTHESIS,
                ],
                "complexity_handling": ["moderate", "complex"],
                "optimal_domains": ["finance", "risk", "investment"],
                "average_execution_time_ms": 25000,
                "reliability_score": 0.93,
                "quality_score": 0.89,
            },
            AgentType.FINANCIAL_CALCULATOR: {
                "name": "Financial Calculator Agent",
                "description": "Deterministic financial/statistical calculations (DCF, NPV, ratios, amortization, stats)",
                "capabilities": [
                    AgentCapability.EVIDENCE_SYNTHESIS,
                ],
                "complexity_handling": ["simple", "moderate"],
                "optimal_domains": ["finance", "calculation", "analytics"],
                "average_execution_time_ms": 50,
                "reliability_score": 1.0,
                "quality_score": 1.0,
            },
            AgentType.VERIFICATION: {
                "name": "Verification Agent",
                "description": "Reviews content for errors, unsupported claims, and hallucinations",
                "capabilities": [
                    AgentCapability.BIAS_DETECTION,
                    AgentCapability.SOURCE_EVALUATION,
                ],
                "complexity_handling": ["simple", "moderate", "complex"],
                "optimal_domains": ["verification", "quality_assurance", "review"],
                "average_execution_time_ms": 20000,
                "reliability_score": 0.94,
                "quality_score": 0.9,
            },
        }

        from typing import cast

        for agent_type, info in agent_info_map.items():
            agents.append(
                AgentInfo(
                    agent_type=agent_type,
                    name=cast(str, info["name"]),
                    description=cast(str, info["description"]),
                    capabilities=cast(list[AgentCapability], info["capabilities"]),
                    average_execution_time_ms=cast(
                        int, info["average_execution_time_ms"]
                    ),
                    reliability_score=cast(float, info["reliability_score"]),
                    quality_score=cast(float, info["quality_score"]),
                    complexity_handling=cast(list[str], info["complexity_handling"]),
                    optimal_domains=cast(list[str], info["optimal_domains"]),
                    endpoints=[
                        f"/api/v1/agents/{agent_type.value}/execute",
                        f"/api/v1/agents/{agent_type.value}",
                        f"/api/v1/agents/{agent_type.value}/metrics",
                    ],
                )
            )

        return agents

    async def get_agent_metrics(
        self, agent_type: AgentType, *, organization_id: str | None = None
    ) -> AgentMetricsResponse:
        """Get performance metrics for an agent type.

        With ``organization_id`` only that organization's executions count;
        without it the process-wide aggregate is returned (internal use).
        """

        metrics_data = self._metrics_for(organization_id).get(agent_type, {})

        total_executions = metrics_data.get("total_executions", 0)
        successful_executions = metrics_data.get("successful_executions", 0)
        success_rate = successful_executions / max(total_executions, 1)

        total_time = metrics_data.get("total_execution_time", 0.0)
        avg_execution_time = (
            total_time / max(total_executions, 1)
        ) * 1000  # Convert to ms

        total_quality = metrics_data.get("total_quality_score", 0.0)
        avg_quality = total_quality / max(successful_executions, 1)

        # Calculate trends (simplified)
        quality_history = metrics_data.get("quality_history", [])
        quality_trend = 0.0
        reliability_trend = 0.0

        if len(quality_history) > 5:
            recent_quality = quality_history[-5:]
            early_quality = (
                quality_history[:5] if len(quality_history) >= 10 else quality_history
            )
            quality_trend = statistics.mean(recent_quality) - statistics.mean(
                early_quality
            )

        return AgentMetricsResponse(
            agent_type=agent_type,
            total_executions=total_executions,
            successful_executions=successful_executions,
            success_rate=success_rate,
            average_execution_time_ms=avg_execution_time,
            average_quality_score=avg_quality,
            average_cost_per_execution=0.01,  # Would be calculated from actual costs
            total_cost_last_30_days=total_executions
            * 0.01,  # Simplified cost calculation
            cost_efficiency_score=0.85,  # Would be calculated from cost vs quality
            peak_usage_hour=14,  # Would be calculated from usage patterns
            most_common_domains=["research", "academic"],  # Would be tracked
            complexity_distribution={"simple": 30, "moderate": 50, "complex": 20},
            quality_trend_7_days=quality_trend,
            reliability_trend_7_days=reliability_trend,
            recent_executions=len([h for h in quality_history if h]),  # Simplified
            recent_success_rate=success_rate,  # Would calculate from recent data
            recent_average_quality=avg_quality,  # Would calculate from recent data
            last_updated=datetime.now(),
        )

    async def get_agent_health(
        self, agent_type: AgentType, *, organization_id: str | None = None
    ) -> AgentHealthStatus:
        """Get health status for specific agent type.

        With ``organization_id`` the load and success figures cover only that
        organization's executions.
        """

        metrics = await self.get_agent_metrics(
            agent_type, organization_id=organization_id
        )
        in_scope = [
            ex
            for ex in self.active_executions.values()
            if organization_id is None or ex.get("organization_id") == organization_id
        ]

        # Determine health status
        if (
            metrics.recent_success_rate >= 0.95
            and metrics.average_execution_time_ms < 60000
        ):
            status = "healthy"
        elif (
            metrics.recent_success_rate >= 0.8
            and metrics.average_execution_time_ms < 120000
        ):
            status = "degraded"
        elif metrics.recent_success_rate >= 0.5:
            status = "unhealthy"
        else:
            status = "unavailable"

        return AgentHealthStatus(
            agent_type=agent_type,
            status=status,
            success_rate_24h=metrics.recent_success_rate,
            average_response_time_ms=metrics.average_execution_time_ms,
            error_rate=1.0 - metrics.recent_success_rate,
            resource_utilization=len(in_scope) / max(self.max_concurrent_executions, 1),
            queue_length=len([ex for ex in in_scope if ex["status"] == "pending"]),
            current_issues=[],  # Would be populated from actual health checks
            last_health_check=datetime.now(),
        )

    def _metrics_for(
        self, organization_id: str | None
    ) -> dict[AgentType, dict[str, Any]]:
        if organization_id is None:
            return self.agent_metrics
        return self._org_metrics.get(organization_id, {})

    async def _update_agent_metrics(
        self,
        agent_type: AgentType,
        response: AgentExecutionResponse,
        success: bool,
        organization_id: str | None = None,
    ) -> None:
        """Update performance metrics for agent type (global and per-org)."""

        if not self.enable_performance_tracking:
            return

        self._apply_metrics(self.agent_metrics[agent_type], response, success)
        if organization_id is not None:
            org = self._org_metrics.setdefault(organization_id, _new_metrics())
            self._apply_metrics(org[agent_type], response, success)

    @staticmethod
    def _apply_metrics(
        metrics: dict[str, Any], response: AgentExecutionResponse, success: bool
    ) -> None:

        metrics["total_executions"] += 1
        if success:
            metrics["successful_executions"] += 1
        else:
            metrics["failed_executions"] += 1

        metrics["total_execution_time"] += response.execution_time_seconds
        if success:
            metrics["total_quality_score"] += response.quality_score

            # Add to history (keep last 100)
            metrics["quality_history"].append(response.quality_score)
            if len(metrics["quality_history"]) > 100:
                metrics["quality_history"].pop(0)

            metrics["performance_history"].append(response.execution_time_seconds)
            if len(metrics["performance_history"]) > 100:
                metrics["performance_history"].pop(0)

        metrics["last_execution"] = datetime.now().isoformat()

    def _resolve_worker_class(self, agent_type: AgentType) -> type[BaseAgent]:
        key = API_AGENT_KEYS.get(agent_type)
        if key is None:
            raise ValueError(f"Unknown agent type: {agent_type.value}")
        return self.component_registry.resolve(key)

    @staticmethod
    def _build_worker_config(
        worker_type: str,
        *,
        task: AgentTask | None,
        authority: ExecutionAuthorityBinding | None,
    ) -> dict[str, Any]:
        if task is None or not bool(getattr(settings, "MCP_TOOL_PATH_ENABLED", False)):
            return {}
        assignment = _select_worker_assignment(authority, worker_type)
        if assignment is None or authority is None:
            return {}
        allowed_tools = (
            frozenset(str(tool) for tool in assignment.tool_allowlist)
            - _DIRECT_PERSISTING_TOOLS
        )
        return {
            "mcp_integration": MCPIntegration(
                identity=ToolCallIdentity.from_agent_task(task),
                enable_fallback=False,
                self_issue_limits=SelfIssueLimits(
                    tools=allowed_tools,
                    hosts=frozenset(assignment.allowed_outbound_hosts),
                    not_after=authority.deadline,
                ),
            )
        }

    async def _get_agent_instance(
        self,
        agent_type: AgentType,
        *,
        task: AgentTask | None = None,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> BaseAgent:
        """Build a worker instance from the factory for single, chain, and mixture runs."""

        key = API_AGENT_KEYS.get(agent_type)
        if key is None:
            raise ValueError(f"Unknown agent type: {agent_type.value}")

        self.component_registry.resolve(key)
        worker_type = key.name.replace("-", "_")
        config = self._build_worker_config(worker_type, task=task, authority=authority)
        return self.agent_factory.resolve_agent(worker_type, config=config)

    async def get_service_stats(
        self, *, organization_id: str | None = None
    ) -> dict[str, Any]:
        """Get service statistics, scoped to one organization when given."""

        if organization_id is None:
            active = len(self.active_executions)
            agent_metrics = self.agent_metrics
        else:
            active = sum(
                1
                for ex in self.active_executions.values()
                if ex.get("organization_id") == organization_id
            )
            agent_metrics = self._org_metrics.get(organization_id) or _new_metrics()

        return {
            "service": {
                "active_executions": active,
                "total_agents": len(AgentType),
                "max_concurrent": self.max_concurrent_executions,
            },
            "agent_metrics": {
                agent_type.value: {
                    "total_executions": metrics["total_executions"],
                    "success_rate": metrics["successful_executions"]
                    / max(metrics["total_executions"], 1),
                    "avg_execution_time": metrics["total_execution_time"]
                    / max(metrics["total_executions"], 1),
                }
                for agent_type, metrics in agent_metrics.items()
            },
            "system_health": await self._get_system_health(organization_id),
        }

    async def get_active_execution_snapshot(
        self, *, organization_id: str
    ) -> tuple[dict[str, dict[str, Any]], int]:
        """Return the organization's current executions (copies, never shared)."""

        return (
            {
                execution_id: dict(execution_data)
                for execution_id, execution_data in self.active_executions.items()
                if execution_data.get("organization_id") == organization_id
            },
            self.max_concurrent_executions,
        )

    async def _get_system_health(self, organization_id: str | None = None) -> str:
        """Calculate overall system health."""

        health_statuses = []

        for agent_type in AgentType:
            health = await self.get_agent_health(
                agent_type, organization_id=organization_id
            )
            health_statuses.append(health.status)

        if all(status == "healthy" for status in health_statuses):
            return "healthy"
        elif any(status == "unavailable" for status in health_statuses):
            return "unhealthy"
        else:
            return "degraded"


# Global service instance
_agent_execution_service: AgentExecutionService | None = None


def get_agent_execution_service() -> AgentExecutionService:
    """Get global agent execution service instance."""
    global _agent_execution_service

    if _agent_execution_service is None:
        _agent_execution_service = AgentExecutionService()

    return _agent_execution_service


def configure_agent_execution_service(
    *,
    agent_factory: AgentFactory | None = None,
    component_registry: TypedRegistry | None = None,
) -> AgentExecutionService:
    """Create an application-owned service without changing legacy globals."""

    return AgentExecutionService(
        agent_factory=agent_factory,
        component_registry=component_registry,
    )


def get_application_agent_execution_service(
    request: Request,
) -> AgentExecutionService:
    """Resolve the agent service owned by the current FastAPI application."""

    service = getattr(request.app.state, "agent_execution_service", None)
    if not isinstance(service, AgentExecutionService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent execution runtime is unavailable",
        )
    return service


__all__ = [
    "AgentExecutionService",
    "configure_agent_execution_service",
    "get_agent_execution_service",
    "get_application_agent_execution_service",
]
