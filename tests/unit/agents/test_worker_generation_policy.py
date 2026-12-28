from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from src.agents import llm_worker_base
from src.agents.citation_agent import CitationAgent
from src.agents.llm_worker_base import LLMWorkerAgentBase
from src.agents.models import AgentTask
from src.ai_brain.providers.base_provider import ModelResponse
from src.core.contracts import generation


class Answer(BaseModel):
    answer: str


@pytest.mark.parametrize("plan_route", [False, True], ids=["no-router", "plan-refusal"])
async def test_refused_citation_task_fails(monkeypatch, plan_route):
    worker = CitationAgent()
    route = SimpleNamespace(
        fail_closed=True,
        routing_decision={
            "primary_model": {"provider": "deepseek", "name": "deepseek-v3"}
        },
        router=SimpleNamespace(
            route_and_generate=AsyncMock(
                return_value=ModelResponse(
                    request_id="test",
                    success=False,
                    error_type="generation_policy_unsupported",
                    error_message="deepseek cannot enforce strict generation",
                )
            )
        ),
    )
    monkeypatch.setattr(
        worker, "_select_generation_route", lambda _: route if plan_route else None
    )
    task = AgentTask(
        id="strict-cite",
        agent_type="citation",
        input_data={"sources": [{"title": "Paper", "year": 2025}]},
        context={
            generation.GENERATION_OVERRIDE_CONTEXT_KEY: generation.GenerationOverride(
                strict=True
            )
        },
    )
    result = await worker.execute(task)
    assert result.status == "failed"
    assert result.output["error_type"] == (
        "PlanProviderUnavailableError"
        if plan_route
        else "GenerationPolicyUnsupportedError"
    )


async def test_strict_structured_retry_refusal_fails(worker_route):
    worker, task, send = worker_route
    worker.generation_policy = generation.JUDGE_POLICY
    send.side_effect = [
        ModelResponse(
            request_id="first", content='{"answer":"partial"}', finish_reason="length"
        ),
        ModelResponse(
            request_id="retry",
            success=False,
            error_type="generation_policy_unsupported",
        ),
    ]
    with pytest.raises(llm_worker_base.GenerationPolicyUnsupportedError):
        await worker._generate_structured_with_routing("p", Answer, task)


@pytest.fixture
def worker_route(monkeypatch):
    worker = LLMWorkerAgentBase()
    task = AgentTask(id="task", agent_type="llm_worker", input_data={})
    response = ModelResponse(
        request_id="test",
        content='{"answer":"ok"}',
        model_name="test-model",
        finish_reason="stop",
    )
    send = AsyncMock(return_value=response)
    route = SimpleNamespace(
        router=SimpleNamespace(route_and_generate=send),
        routing_decision={
            "primary_model": {"provider": "openrouter", "name": "test-model"}
        },
        fail_closed=False,
    )
    monkeypatch.setattr(worker, "_select_generation_route", lambda _: route)
    return worker, task, send


@pytest.mark.parametrize("override", [False, True])
async def test_worker_request_policy(worker_route, override):
    worker, task, send = worker_route
    if override:
        task.context[generation.GENERATION_OVERRIDE_CONTEXT_KEY] = (
            generation.GenerationOverride(seed=7, strict=True, bypass_cache=True)
        )
    await worker._generate_with_routing("p", task)
    request = send.await_args.args[0]
    assert (request.temperature, request.top_p) == (0.7, 0.9)
    assert request.seed == (7 if override else None)
    assert request.generation_strict is override and request.cache_bypass is override


async def test_judge_policy_on_text_structured_and_truncation_retry(worker_route):
    worker, task, send = worker_route
    worker.generation_policy = generation.JUDGE_POLICY
    truncated = ModelResponse(
        request_id="test", content='{"answer":"partial"}', finish_reason="length"
    )
    send.side_effect = [send.return_value, truncated, send.return_value]
    await worker._generate_with_routing("p", task)
    assert await worker._generate_structured_with_routing("p", Answer, task) == Answer(
        answer="ok"
    )
    assert send.await_count == 3
    for call in send.await_args_list:
        request = call.args[0]
        assert (request.temperature, request.top_p) == (None, None)
        assert request.generation_strict and request.include_usage
        assert request.max_tokens == 3200 and request.reasoning_effort == "low"


@pytest.mark.parametrize("structured", [False, True], ids=["text", "structured"])
@pytest.mark.parametrize("route_fails", [False, True], ids=["no-route", "failed-route"])
async def test_strict_fallback_refused(
    worker_route, monkeypatch, structured, route_fails
):
    worker, task, send = worker_route
    worker.generation_policy = generation.JUDGE_POLICY
    if route_fails:
        send.side_effect = RuntimeError("unavailable")
    else:
        monkeypatch.setattr(worker, "_select_generation_route", lambda _: None)
    gemini = AsyncMock()
    ensure = Mock(return_value=gemini)
    monkeypatch.setattr(worker, "_ensure_gemini_service", ensure)
    with pytest.raises(llm_worker_base.GenerationPolicyUnsupportedError):
        if structured:
            await worker._generate_structured_with_routing("p", Answer, task)
        else:
            await worker._generate_with_routing("p", task)
    ensure.assert_not_called()
    gemini.generate_content.assert_not_awaited()
    gemini.generate_structured_content.assert_not_awaited()


async def test_non_strict_fallback_still_reaches_gemini(worker_route, monkeypatch):
    worker, task, send = worker_route
    send.side_effect = RuntimeError("unavailable")
    gemini = AsyncMock()
    gemini.generate_content.return_value = "fallback"
    ensure = Mock(return_value=gemini)
    monkeypatch.setattr(worker, "_ensure_gemini_service", ensure)
    assert (await worker._generate_with_routing("p", task))[0] == "fallback"
    ensure.assert_called_once_with()
    gemini.generate_content.assert_awaited_once_with("p")
