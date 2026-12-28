from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.ai_brain.config.model_config_manager import ModelConfigManager
from src.ai_brain.providers.base_provider import (
    ModelCapability,
    ModelRequest,
    ModelResponse,
)
from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
from src.ai_brain.providers.model_router import ModelRouter
from src.core.config import settings
from src.services.model_invocation import (
    MODEL_PRICING,
    CallPrice,
    ModelInvocationContext,
    invoke_model,
)

JUDGES = ("openai/gpt-5.4-mini", "x-ai/grok-4.3")


@pytest.mark.parametrize("unsupported_first", [False, True])
async def test_strict_refusal_preserves_the_only_billed_attempt(
    openrouter_wire, unsupported_first
):
    router = ModelRouter({})
    router.registry.providers.update(
        deepseek=DeepSeekProvider({}), openrouter=openrouter_wire.provider
    )
    openrouter_wire.chat.pop("id")
    openrouter_wire.chat["choices"][0]["message"]["content"] = None
    routes = [("openrouter", "deepseek/deepseek-chat"), ("deepseek", "deepseek-v3")]
    if unsupported_first:
        routes.reverse()
    primary, fallback = (SimpleNamespace(provider=p, name=m) for p, m in routes)
    response = await router.route_and_generate(
        ModelRequest(prompt="p", generation_strict=True),
        {"primary_model": vars(primary), "fallback_models": [fallback]},
    )
    assert response.total_tokens == 30
    assert not response.success and not response.usage_estimated


@pytest.mark.parametrize(
    ("strict", "fallback"), [(True, False), (False, False), (True, True)]
)
async def test_public_router_preserves_refusal_or_uses_supporting_fallback(
    openrouter_wire, strict, fallback
):
    router = ModelRouter({})
    primary = DeepSeekProvider({})
    primary.generate = AsyncMock(
        return_value=ModelResponse(request_id="test", content="primary")
    )
    router.registry.providers.update(
        deepseek=primary, openrouter=openrouter_wire.provider
    )
    openrouter_wire.chat.pop("id")
    route = {
        "primary_model": {"provider": "deepseek", "name": "deepseek-v3"},
        "fallback_models": [
            SimpleNamespace(provider="openrouter", name="deepseek/deepseek-chat")
        ]
        if fallback
        else [],
    }
    request = ModelRequest(prompt="p")
    request.generation_strict = strict
    response = await router.route_and_generate(request, route)
    if strict:
        primary.generate.assert_not_awaited()
        if fallback:
            assert response.success and response.provider == "openrouter"
        else:
            assert (
                not response.success
                and response.error_type == "generation_policy_unsupported"
            )
    else:
        primary.generate.assert_awaited_once()
        assert response.content == "primary"


@pytest.mark.parametrize("slug", JUDGES)
async def test_explicit_judge_route_is_priced_and_accepted(openrouter_wire, slug):
    router = ModelRouter({})
    provider = openrouter_wire.provider
    router.registry.providers["openrouter"] = provider
    assert MODEL_PRICING[slug].max_output_tokens > 3200
    reserved_cost = provider.estimate_cost(10, 3200, slug)
    assert reserved_cost > 0
    openrouter_wire.chat.pop("id")
    request = ModelRequest(prompt="p", generation_strict=True, max_tokens=3200)
    journal = AsyncMock()
    result = await invoke_model(
        ModelInvocationContext(journal=journal),
        lambda _: router.route_and_generate(
            request, {"primary_model": {"provider": "openrouter", "name": slug}}
        ),
        estimated_tokens=3210,
        price=CallPrice(reserved_cost, "judge-price"),
    )
    assert result.succeeded
    assert journal.reserve.await_args.kwargs["cost_usd"] == reserved_cost
    assert openrouter_wire.payloads[0]["model"] == slug


async def test_judge_slugs_never_enter_general_routing(openrouter_wire):
    assert set(JUDGES).isdisjoint(settings.OPENROUTER_TIER_MAPPING.values())
    for environment in ("development", "production"):
        catalog = await ModelConfigManager(
            {"environment": environment}
        ).reload_configuration()
        assert set(JUDGES).isdisjoint(catalog.config.models)
    router = ModelRouter({})
    router.registry.providers["openrouter"] = openrouter_wire.provider
    candidates = await router._select_capable_models(
        ["openrouter"], ModelCapability.TEXT_GENERATION
    )
    assert candidates
    assert set(JUDGES).isdisjoint(model for _, model in candidates)
    for tier in openrouter_wire.provider.tier_mapping:
        response = await router.route_and_generate(
            ModelRequest(prompt="p", metadata={"tier": tier})
        )
        assert response.success
        assert openrouter_wire.payloads[-1]["model"] not in JUDGES
