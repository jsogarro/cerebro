from dataclasses import asdict
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from src.ai_brain.config.model_config_manager import ModelConfigManager
from src.ai_brain.providers.base_provider import (
    ModelCapability,
    ModelRequest,
    ModelResponse,
)
from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
from src.ai_brain.providers.model_router import ModelRouter
from src.ai_brain.router.cost_optimizer import CostOptimizer
from src.core.config import settings
from src.core.contracts.generation import GenerationPolicyUnsupportedError
from src.services.model_invocation import (
    MODEL_PRICING,
    CallPrice,
    ModelInvocationContext,
    invoke_model,
)

JUDGES = ("openai/gpt-5.4-mini", "x-ai/grok-4.3")
JUDGE_ROUTES = (
    *JUDGES,
    "openai/gpt-5.4-mini:nitro",
    "x-ai/grok-4.3:nitro",
    "OPENAI/GPT-5.4-MINI",
    "OpenRouter/X-AI/Grok-4.3:floor",
    "openrouter:openai/gpt-5.4-mini:online",
)


async def test_strict_stream_refuses_before_transport(monkeypatch):
    router = ModelRouter({})
    provider = DeepSeekProvider({"api_key": "test"})
    posts = []

    def handle(request):
        posts.append(request)
        return httpx.Response(
            200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider.client = client
        await provider.ensure_configuration_loaded()
        router.registry.providers["deepseek"] = provider
        route = {"primary_model": {"provider": "deepseek", "name": "deepseek-v3"}}
        request = ModelRequest(prompt="p", seed=7, generation_strict=True)
        with pytest.raises(
            GenerationPolicyUnsupportedError, match="cannot enforce strict generation"
        ):
            async for _ in router.stream_response(request, route):
                pass
        assert posts == []
        with monkeypatch.context() as patch:
            patch.setattr(router, "_is_observed_unhealthy", lambda _: True)
            with pytest.raises(
                GenerationPolicyUnsupportedError,
                match="cannot enforce strict generation",
            ):
                async for _ in router.stream_response(request, route):
                    pass
        request.generation_strict = False
        assert [chunk async for chunk in router.stream_response(request, route)] == [
            "ok"
        ]
        assert len(posts) == 1


@pytest.mark.parametrize(
    "contact", ["none", "missing-primary", "missing-fallback", "before", "after"]
)
async def test_strict_refusal_settlement(openrouter_wire, ledger, contact):
    router = ModelRouter({})
    deepseek = DeepSeekProvider({})
    deepseek.generate = AsyncMock(side_effect=AssertionError("unsupported dispatch"))
    router.registry.providers.update(
        deepseek=deepseek, openrouter=openrouter_wire.provider
    )
    openrouter_wire.chat.pop("id")
    openrouter_wire.chat.pop("usage")
    openrouter_wire.chat["choices"][0]["message"]["content"] = None
    refused = SimpleNamespace(provider="deepseek", name="deepseek-v3")
    contacted = SimpleNamespace(provider="openrouter", name="deepseek/deepseek-chat")
    missing = SimpleNamespace(provider="absent", name=None)
    routes = {
        "none": [refused, refused],
        "missing-primary": [missing],
        "missing-fallback": [refused, missing],
        "before": [contacted, refused],
        "after": [refused, contacted],
    }[contact]
    route = {"primary_model": vars(routes[0]), "fallback_models": routes[1:]}
    journal = AsyncMock()
    result = await invoke_model(
        ModelInvocationContext(ledger=ledger, journal=journal),
        lambda _: router.route_and_generate(
            ModelRequest(prompt="p", generation_strict=True), route
        ),
        estimated_tokens=1000,
        price=CallPrice(Decimal("1"), "test"),
    )
    assert not result.succeeded
    deepseek.generate.assert_not_awaited()
    was_contacted = contact in {"before", "after"}
    assert len(openrouter_wire.payloads) == int(was_contacted)
    if not was_contacted:
        journal.settle_unknown.assert_not_awaited()
        settled = journal.settle_known.await_args.kwargs
        assert (settled["tokens"], settled["cost_usd"]) == (0, 0)
        assert (ledger.tokens_used, ledger.daily_counted_cost_usd) == (0, 0)
        ledger.release(ledger.reserve_call(1000, Decimal("1")))
    else:
        journal.settle_known.assert_not_awaited()
        journal.settle_unknown.assert_awaited_once()
        assert ledger.unknown_cost_usd == Decimal("1")


@pytest.mark.parametrize("slug", JUDGE_ROUTES)
@pytest.mark.parametrize("tier", [None, "simple"])
async def test_general_tier_cannot_select_judge(openrouter_wire, slug, tier):
    router = ModelRouter({})
    provider = openrouter_wire.provider
    provider.tier_mapping[tier or "balanced"] = slug
    router.registry.providers["openrouter"] = provider
    response = await router.route_and_generate(
        ModelRequest(prompt="p", metadata={"tier": tier})
    )
    assert response.success, response.error_message
    (body,) = openrouter_wire.payloads
    assert body["model"] == "anthropic/claude-sonnet-4.6"


@pytest.mark.parametrize("configured", [False, True])
async def test_capable_catalog_excludes_judges(
    openrouter_wire, configured, monkeypatch
):
    router = ModelRouter({})
    provider = openrouter_wire.provider
    await provider.ensure_configuration_loaded()
    worker = "deepseek/deepseek-chat"
    for slug in JUDGE_ROUTES:
        monkeypatch.setitem(MODEL_PRICING, slug, MODEL_PRICING[JUDGES[0]])
    provider.supported_models = [*JUDGE_ROUTES, worker]
    if configured:
        provider.model_config_manager = AsyncMock()
        provider._model_specs = dict.fromkeys(
            provider.supported_models,
            SimpleNamespace(
                enabled=True, capabilities=[ModelCapability.TEXT_GENERATION]
            ),
        )
    router.registry.providers["openrouter"] = provider
    candidates = await router._select_capable_models(
        ["openrouter"], ModelCapability.TEXT_GENERATION
    )
    assert candidates == [("openrouter", worker)]


async def test_cost_optimizer_excludes_judges_from_custom_catalog():
    spec = asdict(CostOptimizer().models["deepseek-v3"])
    optimizer = CostOptimizer(
        {
            "custom_models": {
                slug: {**spec, "name": slug, "provider": "openrouter"}
                for slug in JUDGE_ROUTES
            }
        }
    )
    candidates = await optimizer._filter_candidates(
        SimpleNamespace(estimated_tokens=100, domains=[]), {}
    )
    assert candidates
    assert set(JUDGE_ROUTES).isdisjoint(model.name for model in candidates)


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
