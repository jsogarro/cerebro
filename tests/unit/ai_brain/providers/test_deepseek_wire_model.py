import json

import httpx
import pytest

from src.ai_brain.providers.base_provider import ModelRequest
from src.ai_brain.providers.deepseek_provider import DeepSeekProvider


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["generate", "stream"])
async def test_deepseek_catalog_model_sends_served_id(stream: bool) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["model"] == "deepseek-v4-pro"
        if stream:
            return httpx.Response(
                200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n'
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    provider = DeepSeekProvider({"api_key": "test"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider.client = client
        await provider.ensure_configuration_loaded()
        request = ModelRequest(prompt="hello")
        if stream:
            chunks = [chunk async for chunk in provider.stream(request, "deepseek-v3")]
            assert chunks == ["ok"]
        else:
            response = await provider.generate(request, "deepseek-v3")
            assert response.content == "ok"
