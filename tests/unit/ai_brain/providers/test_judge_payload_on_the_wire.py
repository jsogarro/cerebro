from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from src.ai_brain.providers.base_provider import ModelRequest
from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
from src.ai_brain.providers.llama_provider import LlamaProvider
from src.core.contracts.generation import JUDGE_POLICY, WORKER_POLICY
from src.services.model_invocation import (
    MODEL_PRICING,
    CallPrice,
    ModelInvocationContext,
    invoke_model,
)


async def test_judge_payload_has_exactly_the_reasoning_keys(openrouter_wire):
    policy = JUDGE_POLICY
    request = ModelRequest(
        prompt="p",
        max_tokens=policy.max_tokens,
        temperature=policy.temperature,
        top_p=policy.top_p,
        reasoning_effort=policy.reasoning_effort,
        include_usage=policy.include_usage,
        generation_strict=policy.strict,
        metadata={"response_format": {"type": "json_object"}},
    )
    openrouter_wire.chat.pop("id")
    await openrouter_wire.provider.generate(request, "openai/gpt-5.4-mini")
    assert openrouter_wire.payloads == [
        {
            "model": "openai/gpt-5.4-mini",
            "messages": [{"role": "user", "content": "p"}],
            "max_tokens": 3200,
            "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
            "usage": {"include": True},
            "provider": {"require_parameters": True},
        }
    ]


@pytest.mark.parametrize("seeded", [False, True])
async def test_worker_payload_is_unchanged(openrouter_wire, seeded):
    request = ModelRequest(
        prompt="p", temperature=WORKER_POLICY.temperature, top_p=WORKER_POLICY.top_p
    )
    expected = {
        "messages": [{"role": "user", "content": "p"}],
        "max_tokens": 1000,
        "model": "worker",
        "temperature": 0.7,
        "top_p": 0.9,
    }
    if seeded:
        request.seed = 7
        request.generation_strict = True
        expected.update(seed=7, provider={"require_parameters": True})
    openrouter_wire.chat.pop("id")
    await openrouter_wire.provider.generate(request, "worker")
    assert openrouter_wire.payloads == [expected]


async def test_none_sampling_params_are_omitted_not_null(openrouter_wire):
    request = ModelRequest(prompt="p", temperature=None, top_p=None)
    await openrouter_wire.provider.generate(request)
    (body,) = openrouter_wire.payloads
    assert "temperature" not in body and "top_p" not in body


async def test_none_temperature_passes_request_validation(openrouter_wire):
    assert await openrouter_wire.provider.validate_request(
        ModelRequest(prompt="p", temperature=None)
    )


@pytest.mark.parametrize(
    ("provider_cls", "model"),
    [(DeepSeekProvider, "deepseek-v3"), (LlamaProvider, "llama3.3:8b")],
)
@pytest.mark.parametrize(("temperature", "top_p"), [(None, None), (0.0, 0.8)])
def test_deepseek_and_llama_payloads_omit_none_sampling_params(
    provider_cls, model, temperature, top_p
):
    request = ModelRequest(prompt="p", temperature=temperature, top_p=top_p)
    body = provider_cls({})._build_request_payload(request, model)
    params = body.get("options", body)
    if temperature is None:
        assert "temperature" not in params and "top_p" not in params
    else:
        assert params["temperature"] == temperature and params["top_p"] == top_p


async def test_null_content_is_an_empty_response_not_a_crash(openrouter_wire):
    openrouter_wire.chat["choices"] = [
        {"message": {"content": None}, "finish_reason": "length"}
    ]
    openrouter_wire.chat["usage"].update(
        completion_tokens=3200,
        total_tokens=3210,
        completion_tokens_details={"reasoning_tokens": 3200},
    )
    response = await openrouter_wire.provider.generate(ModelRequest(prompt="p"))
    assert response.content == "" and response.error_type == "empty_response"
    assert response.total_tokens == 3210 and not response.usage_estimated
    assert response.metadata["reasoning_tokens"] == 3200


async def test_response_usage_details_reach_metadata(openrouter_wire):
    request = ModelRequest(prompt="p")
    absent = await openrouter_wire.provider.generate(request)
    keys = {"reasoning_tokens", "provider_cost_usd", "cached_tokens"}
    assert keys.isdisjoint(absent.metadata)
    openrouter_wire.chat["usage"].update(
        cost=0.0031,
        completion_tokens_details={"reasoning_tokens": 412},
        prompt_tokens_details={"cached_tokens": 64},
    )
    response = await openrouter_wire.provider.generate(request)
    assert {k: response.metadata[k] for k in keys} == {
        "provider_cost_usd": 0.0031,
        "reasoning_tokens": 412,
        "cached_tokens": 64,
    }


@pytest.mark.parametrize("reported", [True, False])
async def test_provider_cost_never_settles(openrouter_wire, ledger, reported):
    model = "deepseek/deepseek-chat"
    provider = openrouter_wire.provider
    usage = openrouter_wire.chat["usage"] if reported else {}
    usage.update(
        cost=0.99,
        completion_tokens_details={"reasoning_tokens": 7},
        prompt_tokens_details={"cached_tokens": 3},
    )
    openrouter_wire.chat["usage"] = usage
    journal = AsyncMock()
    result = await invoke_model(
        ModelInvocationContext(journal=journal, ledger=ledger),
        lambda _: provider.generate(ModelRequest(prompt="p"), model),
        estimated_tokens=1000,
        price=CallPrice(Decimal("0.01"), "test-price"),
    )
    assert result.response.metadata["provider_cost_usd"] == 0.99
    if reported:
        pricing = MODEL_PRICING[model]
        cost = 10 * pricing.input_usd_per_token + 20 * pricing.output_usd_per_token
        journal.settle_known.assert_awaited_once()
        settled = journal.settle_known.await_args.kwargs
        assert (settled["tokens"], settled["cost_usd"]) == (30, cost)
        assert (ledger.tokens_used, ledger.cost_used) == (30, cost)
        journal.settle_unknown.assert_not_awaited()
    else:
        journal.settle_known.assert_not_awaited()
        journal.settle_unknown.assert_awaited_once()
        assert ledger.unknown_cost_usd == Decimal("0.01")
        assert ledger.cost_used == 0


@pytest.mark.parametrize(
    ("slug", "input_per_m", "output_per_m"),
    [
        # The highest rate OpenRouter lists across the model's providers
        # (checked 2026-12-27): a reservation must cover whichever one serves.
        ("openai/gpt-5.4-mini", "1.50", "9"),
        ("x-ai/grok-4.3", "2.50", "5"),
    ],
)
def test_judge_reservations_use_the_highest_listed_provider_rate(
    slug: str, input_per_m: str, output_per_m: str
) -> None:
    from decimal import Decimal

    from src.services.model_invocation import MODEL_PRICING

    pricing = MODEL_PRICING[slug]
    assert pricing.input_usd_per_token * 1_000_000 >= Decimal(input_per_m)
    assert pricing.output_usd_per_token * 1_000_000 >= Decimal(output_per_m)
