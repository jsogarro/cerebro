import asyncio
import json
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select

from src.ai_brain.providers import ModelRouter, OpenRouterProvider
from src.api.services.research_kernel import compose_application_research_kernel
from src.core.config import settings
from src.core.contracts import ProviderModelRoute
from src.core.contracts.generation import GENERATION_OVERRIDE_CONTEXT_KEY
from src.evals.trial_setup import build_harvest_service, build_trial_authority
from src.evals.trials import derive_trial_seed, independent_trial_policy
from src.models.db.run_event import AgentRunEvent
from src.models.execution_authority import ExecutionAuthorityReference
from src.models.research_project import ResearchProject, ResearchQuery
from tests.test_budget_enforcement import _Worker

pytestmark = pytest.mark.integration


async def test_trial_seed_persists_through_the_kernel(test_engine, monkeypatch):
    route = ProviderModelRoute(provider="openrouter", model="deepseek/deepseek-chat")
    organization = "00000000-0000-0000-0000-0000000000e1"
    project = ResearchProject(
        title="trial",
        query=ResearchQuery(
            text="Compare two retrieval methods.", domains=["research"]
        ),
        user_id="evaluation-harness",
    )
    config = settings.model_copy(
        update={
            "EVAL_RUN_DATABASE_URL": test_engine.url.render_as_string(
                hide_password=False
            )
        }
    )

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
        assert body["model"] == route.model
        return httpx.Response(
            200,
            json={
                "id": "gen-test",
                "model": body["model"],
                "choices": [
                    {
                        "message": {"content": f"answer {body['seed']}"},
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
    monkeypatch.setattr(
        "src.ai_brain.providers.ModelRouter", lambda *args, **kw: router
    )
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client,
        build_harvest_service(config, model_route=route) as (service, resolver),
    ):
        provider.client = client
        kernel = compose_application_research_kernel(service)
        overrides = []

        async def execute(plan, plan_task):
            overrides.append(plan_task.context[GENERATION_OVERRIDE_CONTEXT_KEY])
            policy = plan.routing_decision.provider_model_policy.model_dump(mode="json")
            task = replace(
                plan_task,
                input_data={**plan_task.input_data, "provider_model_policy": policy},
            )
            answer, _ = await _Worker()._generate_with_routing(project.query.text, task)
            return SimpleNamespace(
                succeeded=True, workers_used=1, output={"answer": answer}
            )

        monkeypatch.setattr(
            service.supervisor_bridge, "execute_execution_plan", execute
        )
        outputs = []
        for index in range(2):
            authority = build_trial_authority(
                domain="research",
                organization_id=organization,
                resolver=resolver,
                per_run_cap=Decimal("0.30"),
                task_timeout_seconds=240,
                model_route=route,
            )
            policy = independent_trial_policy("run", index)
            execution = await kernel.execute(
                project,
                execution_policy=policy,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=authority.authority_id,
                    authority_version=authority.authority_version,
                ),
                organization_id=organization,
            )
            await asyncio.gather(*service._background_tasks, return_exceptions=True)
            status = service.active_executions[execution]
            assert status.status == "completed"
            async with service.session_factory() as session:
                payload = (
                    await session.scalars(
                        select(AgentRunEvent.payload).where(
                            AgentRunEvent.run_id == authority.run.run_id,
                            AgentRunEvent.event_type == "run.succeeded",
                        )
                    )
                ).one()
            [call] = payload["generation"]["records"]
            expected = derive_trial_seed("run", index)
            assert call["seed"] == expected
            assert call["upstream_cache_hit"] is False
            assert overrides[index] == policy.generation
            assert status.final_output["answer"] == f"answer {expected}"
            outputs.append(status.final_output["answer"])
        assert outputs[0] != outputs[1]
