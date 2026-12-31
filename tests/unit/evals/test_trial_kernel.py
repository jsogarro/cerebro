import asyncio
import json
from dataclasses import replace
from decimal import Decimal
from unittest.mock import AsyncMock

import httpx
import pytest

from src.agents.models import AgentResult
from src.ai_brain.providers import ModelRouter, OpenRouterProvider
from src.api.services import direct_execution_service
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    PersistedExecutionAuthorityResolver,
)
from src.api.services.research_kernel import compose_application_research_kernel
from src.core.config import settings
from src.core.contracts import ProviderModelRoute
from src.core.kernel.component_keys import AGENT_KEYS
from src.evals.trial_setup import PinnedPlanRouter, build_trial_authority
from src.evals.trials import (
    TrialsNotIndependentError,
    derive_trial_seed,
    independent_trial_policy,
    trial_record_from_payload,
)
from src.models.execution_authority import ExecutionAuthorityReference
from src.models.research_project import ResearchProject, ResearchQuery

ROUTE = ProviderModelRoute(provider="openrouter", model="deepseek/deepseek-chat")


async def run_trial(service, resolver, policy, index, monkeypatch):
    organization = "00000000-0000-0000-0000-0000000000e1"
    project = ResearchProject(
        title="trial",
        query=ResearchQuery(
            text="Compare two retrieval methods.", domains=["research"]
        ),
        user_id="evaluation-harness",
    )
    expected = derive_trial_seed("run", index)
    wire_seeds = []

    def respond(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "provider_name": "upstream",
                        "response_cache_source_id": None,
                    }
                },
            )
        body = json.loads(request.content)
        assert body["model"] == ROUTE.model
        wire_seeds.append(body.get("seed"))
        return httpx.Response(
            200,
            json={
                "id": "gen-test",
                "model": body["model"],
                "choices": [
                    {
                        "message": {"content": f"answer {body.get('seed')}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    provider = OpenRouterProvider(
        {"api_key": "test", "validate_slugs_on_startup": False}
    )
    router = ModelRouter({})
    router.registry.providers["openrouter"] = provider
    monkeypatch.setattr("src.agents.llm_worker_base._PLAN_ROUTERS", {})
    monkeypatch.setattr(
        "src.ai_brain.providers.ModelRouter", lambda *args, **kw: router
    )
    authority = build_trial_authority(
        domain="research",
        organization_id=organization,
        resolver=resolver,
        per_run_cap=Decimal("0.30"),
        task_timeout_seconds=240,
        model_route=ROUTE,
    )

    async def execute_worker(worker, task):
        answer, _ = await worker._generate_with_routing(task.input_data["query"], task)
        return AgentResult(task.id, "success", {"answer": answer}, 1.0, 0.0)

    for assignment in authority.workers:
        worker_class = service.component_registry.resolve(
            AGENT_KEYS[assignment.worker_type]
        )
        monkeypatch.setattr(worker_class, "execute", execute_worker)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider.client = client
        with monkeypatch.context() as readiness_patch:
            readiness_patch.setattr(
                "src.api.services.direct_execution_service.configured_providers",
                lambda: {ROUTE.provider: True},
            )
            execution = await compose_application_research_kernel(service).execute(
                project,
                execution_policy=policy,
                organization_id=organization,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=authority.authority_id,
                    authority_version=authority.authority_version,
                ),
            )
            await asyncio.gather(*service._background_tasks, return_exceptions=True)
    assert wire_seeds == [expected] * len(authority.workers)
    status = service.active_executions[execution]
    assert status.status == "completed", status.errors
    assert status.final_output == {
        worker.worker_id: {"answer": f"answer {expected}"}
        for worker in authority.workers
    }
    return authority, status


async def test_two_trials_each_reach_their_mock_transport(monkeypatch):
    monkeypatch.setattr(settings, "MCP_TOOL_PATH_ENABLED", False)
    resolver = PersistedExecutionAuthorityResolver()
    service = DirectExecutionService(
        masr_router=PinnedPlanRouter(ROUTE), execution_authority_resolver=resolver
    )
    original_configured_providers = direct_execution_service.configured_providers
    try:
        for index in range(2):
            await run_trial(
                service,
                resolver,
                independent_trial_policy("run", index),
                index,
                monkeypatch,
            )
            assert (
                direct_execution_service.configured_providers
                is original_configured_providers
            )
    finally:
        await service.close()


@pytest.mark.parametrize(
    "permissive", [None, "adaptive_routing_allowed", "memory_routing_allowed", "both"]
)
async def test_child_worker_uses_seed_and_verifier_checks_routing(
    monkeypatch, permissive
):
    monkeypatch.setattr(settings, "MCP_TOOL_PATH_ENABLED", False)
    resolver = PersistedExecutionAuthorityResolver()
    service = DirectExecutionService(
        masr_router=PinnedPlanRouter(ROUTE), execution_authority_resolver=resolver
    )
    policy = independent_trial_policy("run", 1)
    if permissive == "both":
        policy = replace(
            policy, adaptive_routing_allowed=True, memory_routing_allowed=True
        )
    elif permissive:
        policy = replace(policy, **{permissive: True})
    persist = AsyncMock(wraps=service._persist_transition)
    monkeypatch.setattr(service, "_persist_transition", persist)
    try:
        await run_trial(service, resolver, policy, 1, monkeypatch)
        terminal = persist.await_args.kwargs
        assert terminal["event_type"] == "run.succeeded"
        evidence = {
            "run_key": "run",
            "trial_index": 1,
            "pins_sha256": "a" * 64,
            "output_sha256": "b" * 64,
        }
        if permissive:
            with pytest.raises(TrialsNotIndependentError, match="routing"):
                trial_record_from_payload(terminal["payload"], **evidence)
        else:
            assert trial_record_from_payload(
                terminal["payload"], **evidence
            ).cache_bypassed
    finally:
        await service.close()
