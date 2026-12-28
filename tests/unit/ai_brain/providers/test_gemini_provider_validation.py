"""Boundary tests for per-model GeminiProvider request validation."""

from __future__ import annotations

import json
from functools import partial
from typing import Any

import httpx
import pytest

from src.ai_brain.config.model_config_manager import ModelConfigManager
from src.ai_brain.providers.base_provider import ModelRequest
from src.ai_brain.providers.gemini_provider import GeminiProvider
from src.services import gemini_service as gemini_service_module
from src.services.gemini_service import GeminiResult


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-pro"])
@pytest.mark.parametrize(("temperature", "top_p"), [(None, None), (0.1, 0.4)])
async def test_gemini_sampling_on_the_wire(monkeypatch, model, temperature, top_p):
    configs = []

    def capture(request):
        configs.append(json.loads(request.content)["generationConfig"])
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "ok"}]},
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    monkeypatch.setattr(
        gemini_service_module,
        "ChatGoogleGenerativeAI",
        partial(
            gemini_service_module.ChatGoogleGenerativeAI,
            client_args={"transport": httpx.MockTransport(capture)},
        ),
    )
    provider = GeminiProvider({"api_key": "test-key"})
    response = await provider.generate(
        ModelRequest(prompt="p", temperature=temperature, top_p=top_p), model
    )
    assert response.success, response.error_message
    (config,) = configs
    if model == "gemini-2.5-flash" or temperature is None:
        assert "temperature" not in config and "topP" not in config
    else:
        assert (config["temperature"], config["topP"]) == (temperature, top_p)


def _make_provider(
    monkeypatch: pytest.MonkeyPatch,
    *,
    default_model: str = "gemini-2.5-flash",
) -> tuple[GeminiProvider, list[Any]]:
    calls: list[Any] = []

    async def fake_generate(
        _self: Any,
        _prompt: str,
        *,
        record_metrics: bool = True,
        options: Any = None,
    ) -> GeminiResult:
        calls.append((record_metrics, options))
        return GeminiResult("ok", "STOP", 10, 5, 15)

    monkeypatch.setattr(
        gemini_service_module, "ChatGoogleGenerativeAI", lambda **_k: None
    )
    monkeypatch.setattr(
        gemini_service_module.GeminiService,
        "generate_content_result",
        fake_generate,
    )
    return GeminiProvider({"api_key": "k", "default_model": default_model}), calls


@pytest.mark.asyncio
async def test_gemini_2_5_flash_output_token_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, calls = _make_provider(monkeypatch)

    assert await provider.validate_request(ModelRequest(prompt="hi", max_tokens=8001))
    assert await provider.validate_request(ModelRequest(prompt="hi", max_tokens=65536))
    assert not await provider.validate_request(
        ModelRequest(prompt="hi", max_tokens=65537)
    )

    at_limit = await provider.generate(
        ModelRequest(prompt="hi", max_tokens=65536), "gemini-2.5-flash"
    )
    assert at_limit.success, at_limit.error_message
    assert len(calls) == 1
    assert calls[0][1].max_output_tokens == 65536

    over_limit = await provider.generate(
        ModelRequest(prompt="hi", max_tokens=65537), "gemini-2.5-flash"
    )
    assert not over_limit.success
    assert over_limit.error_type == "validation_error"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_gemini_2_5_flash_context_window_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, _calls = _make_provider(monkeypatch)

    assert await provider.validate_request(
        ModelRequest(prompt="w " * 769_230, max_tokens=100)
    )
    assert not await provider.validate_request(
        ModelRequest(prompt="w " * 769_231, max_tokens=100)
    )


@pytest.mark.asyncio
async def test_gemini_pro_enforces_its_own_per_model_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, calls = _make_provider(monkeypatch, default_model="gemini-2.5-flash")

    assert await provider.validate_request(
        ModelRequest(prompt="hi", max_tokens=8000), model_name="gemini-pro"
    )
    assert not await provider.validate_request(
        ModelRequest(prompt="hi", max_tokens=8001), model_name="gemini-pro"
    )

    assert await provider.validate_request(
        ModelRequest(prompt="w " * 76_923, max_tokens=100), model_name="gemini-pro"
    )
    assert not await provider.validate_request(
        ModelRequest(prompt="w " * 76_924, max_tokens=100), model_name="gemini-pro"
    )

    over_limit = await provider.generate(
        ModelRequest(prompt="hi", max_tokens=8001), "gemini-pro"
    )
    assert not over_limit.success
    assert over_limit.error_type == "validation_error"
    assert calls == []


@pytest.mark.asyncio
async def test_gemini_model_specs_match_yaml_catalog_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, _calls = _make_provider(monkeypatch)
    manager = ModelConfigManager({"environment": "development"})
    await manager.initialize()
    try:
        snapshot = await manager.get_snapshot()
        gemini_models = {
            name: spec
            for name, spec in snapshot.config.models.items()
            if spec.provider == "gemini"
        }
        assert "gemini-2.5-flash" in gemini_models
        for name, spec in gemini_models.items():
            assert name in provider.model_specs
            assert provider.model_specs[name]["context_window"] == spec.context_window
            assert (
                provider.model_specs[name]["max_output_tokens"]
                == spec.max_output_tokens
            )
    finally:
        await manager.close()
