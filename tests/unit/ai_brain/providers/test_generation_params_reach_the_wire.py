import pytest

from src.ai_brain.providers.base_provider import ModelRequest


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
