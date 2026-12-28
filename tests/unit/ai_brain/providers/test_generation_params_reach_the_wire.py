import json
from unittest.mock import AsyncMock

import httpx
import pytest

from src.ai_brain.providers.base_provider import ModelRequest
from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
from src.ai_brain.providers.model_router import ModelRouter
from src.core.generation_record import GenerationObserver
from src.services.model_invocation import (
    ModelInvocationContext,
    UsageCertainty,
    invoke_model,
)


@pytest.mark.parametrize("adapter", ["openrouter", "deepseek"])
async def test_generation_record_seed_matches_http_body(
    adapter, openrouter_wire, monkeypatch
):
    def reply(request):
        openrouter_wire.payloads.append(json.loads(request.content))
        return httpx.Response(200, json=openrouter_wire.chat)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        provider = openrouter_wire.provider
        model = "deepseek/deepseek-chat"
        if adapter == "deepseek":
            provider = DeepSeekProvider({"api_key": "test"})
            provider.client = client
            model = "deepseek-v3"
        else:
            build = provider._build_request_payload
            monkeypatch.setattr(
                provider,
                "_build_request_payload",
                lambda *args: {**build(*args), "seed": 42},
            )
        observer = GenerationObserver()
        request = ModelRequest(prompt="p", seed=41)
        result = await invoke_model(
            ModelInvocationContext(observer=observer),
            lambda _: provider.generate(request, model),
            estimated_tokens=1,
            price=None,
            request=request,
        )
    assert result.succeeded
    [body] = openrouter_wire.payloads
    [record] = observer.payload()["records"]
    assert record["seed"] == body.get("seed")


async def test_local_openrouter_validation_has_no_generation_record(openrouter_wire):
    router = ModelRouter({})
    router.registry.providers["openrouter"] = openrouter_wire.provider
    decision = {
        "primary_model": {"provider": "openrouter", "name": "deepseek/deepseek-chat"}
    }
    request = ModelRequest(prompt="p", max_tokens=8001, generation_strict=True)
    observer = GenerationObserver()
    result = await invoke_model(
        ModelInvocationContext(observer=observer),
        lambda _: router.route_and_generate(request, decision),
        estimated_tokens=1,
        price=None,
        request=request,
    )
    assert not result.succeeded and not openrouter_wire.payloads
    assert observer.payload()["records"] == []


@pytest.mark.parametrize("seed", [-1, 2**31, True])
async def test_invalid_seed_is_refused_before_dispatch(openrouter_wire, seed):
    response = await openrouter_wire.provider.generate(
        ModelRequest(prompt="p", seed=seed)
    )
    assert openrouter_wire.payloads == []
    assert not response.success and response.request_unsent


@pytest.mark.parametrize(
    "closed", [True, False], ids=["closed-client", "lost-response"]
)
async def test_dispatch_requires_transport_acceptance(openrouter_wire, closed):
    requests = []

    def lose_response(request):
        requests.append(json.loads(request.content))
        raise httpx.ReadError("response lost", request=request)

    provider = openrouter_wire.provider
    observer = GenerationObserver()
    router = ModelRouter({})
    router.registry.providers["openrouter"] = provider
    decision = {
        "primary_model": {"provider": "openrouter", "name": "deepseek/deepseek-chat"}
    }
    request = ModelRequest(prompt="p", seed=17, generation_strict=True)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lose_response)
    ) as client:
        provider.client = client
        if closed:
            await client.aclose()
        result = await invoke_model(
            ModelInvocationContext(observer=observer),
            lambda _: router.route_and_generate(request, decision),
            estimated_tokens=1,
            price=None,
            request=request,
        )
    assert not result.succeeded
    assert len(requests) == int(not closed)
    assert [r["seed"] for r in observer.payload()["records"]] == [
        r["seed"] for r in requests
    ]
    assert result.usage_certainty is (
        UsageCertainty.UNSENT if closed else UsageCertainty.UNKNOWN
    )


async def test_routing_error_before_adapter_selection_is_unsent(monkeypatch):
    router = ModelRouter({})
    monkeypatch.setattr(
        router, "_make_routing_decision", AsyncMock(side_effect=ValueError("no route"))
    )
    request = ModelRequest(prompt="p")
    observer = GenerationObserver()
    result = await invoke_model(
        ModelInvocationContext(observer=observer),
        lambda _: router.route_and_generate(request),
        estimated_tokens=1,
        price=None,
        request=request,
    )
    assert not result.succeeded
    assert observer.payload()["records"] == []


@pytest.mark.parametrize(
    "contacted", [False, True], ids=["missing-key", "empty-response"]
)
async def test_failed_route_keeps_dispatch_evidence(openrouter_wire, contacted):
    router = ModelRouter({})
    provider = openrouter_wire.provider
    router.registry.providers["openrouter"] = provider
    await provider.ensure_configuration_loaded()
    if not contacted:
        provider.api_key = None
    openrouter_wire.chat.pop("usage")
    openrouter_wire.chat["choices"][0]["message"]["content"] = None
    decision = {
        "primary_model": {"provider": "openrouter", "name": "deepseek/deepseek-chat"}
    }
    request = ModelRequest(prompt="p", seed=17)
    observer = GenerationObserver()
    result = await invoke_model(
        ModelInvocationContext(observer=observer),
        lambda _: router.route_and_generate(request, decision),
        estimated_tokens=1,
        price=None,
        request=request,
    )
    assert not result.succeeded
    assert [r["seed"] for r in observer.payload()["records"]] == [
        body["seed"] for body in openrouter_wire.payloads
    ]
    assert len(openrouter_wire.payloads) == int(contacted)


@pytest.mark.parametrize("seed", [0, None], ids=["seed-set", "seed-unset"])
async def test_payload_seed(openrouter_wire, seed):
    request = ModelRequest(prompt="p")
    if seed is not None:
        request.seed = seed
    await openrouter_wire.provider.generate(request)
    (body,) = openrouter_wire.payloads
    if seed is None:
        assert "seed" not in body
    else:
        assert body["seed"] == seed


@pytest.mark.parametrize("strict", [True, False])
async def test_strict_request_sends_require_parameters(openrouter_wire, strict):
    request = ModelRequest(prompt="p")
    request.generation_strict = strict
    openrouter_wire.chat.pop("id")
    await openrouter_wire.provider.generate(request)
    (body,) = openrouter_wire.payloads
    if strict:
        assert body["provider"] == {"require_parameters": True}
    else:
        assert "provider" not in body
    assert not openrouter_wire.lookups


async def test_response_metadata_carries_observed_model_and_generation_id(
    openrouter_wire,
):
    response = await openrouter_wire.provider.generate(
        ModelRequest(prompt="p"), "requested-model"
    )
    assert response.model_name == "requested-model"
    assert response.metadata["model_observed"] == "served-model"
    assert response.metadata["generation_id"] == "gen-42"
    assert not openrouter_wire.lookups


@pytest.mark.parametrize(
    ("replies", "body_provider", "provider", "hit"),
    [
        (
            [(200, {"provider_name": "host", "response_cache_source_id": None})],
            "body",
            "host",
            False,
        ),
        (
            [(200, {"provider_name": "host", "response_cache_source_id": "cache-id"})],
            None,
            "host",
            True,
        ),
        (
            [
                (404, {}),
                (200, {"provider_name": "host", "response_cache_source_id": None}),
            ],
            None,
            "host",
            False,
        ),
        ([(404, {}), (503, {})], None, None, None),
        ([(404, {}), (404, {})], "body", "body", None),
        ([(200, {"provider_name": "host"})], None, "host", None),
    ],
)
async def test_strict_request_reads_upstream_from_the_generation_endpoint(
    openrouter_wire, replies, body_provider, provider, hit
):
    openrouter_wire.replies.extend(replies)
    openrouter_wire.chat["provider"] = body_provider
    request = ModelRequest(prompt="p")
    request.generation_strict = True
    response = await openrouter_wire.provider.generate(request)
    assert response.success
    assert openrouter_wire.lookups == ["gen-42"] * len(replies)
    assert response.metadata["upstream_provider"] == provider
    assert response.metadata["upstream_cache_hit"] is hit
