"""
Test suite for Gemini service following TDD principles.

These tests verify the Gemini integration service functionality.
"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def isolate_dotenv_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import src.core.environment as shared_environment

    monkeypatch.setattr(
        shared_environment,
        "PROJECT_ENV_PATH",
        tmp_path / "fake-project" / ".env",
    )
    monkeypatch.setattr(
        shared_environment,
        "HOME_ENV_PATH",
        tmp_path / "fake-home" / ".env",
    )


def test_gemini_config_preserves_exported_environment_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exported key remains authoritative for Gemini configuration."""
    monkeypatch.setenv("GEMINI_API_KEY", "exported-test-key")

    from src.services.gemini_config import GeminiConfig

    assert GeminiConfig.from_env().api_key == "exported-test-key"


class TestGeminiService:
    """Test the main Gemini service."""

    @pytest.fixture
    def mock_gemini_model(self):
        """Mock Gemini model (langchain ChatGoogleGenerativeAI) for testing.

        Production calls `await self.model.ainvoke(prompt)` and reads
        `result.content`. The mock matches that contract.
        """
        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "mock response"
        mock_model.ainvoke = AsyncMock(return_value=mock_response)
        return mock_model

    async def test_service_initialization(self):
        """Test that Gemini service initializes correctly."""
        from src.services.gemini_service import GeminiService

        service = GeminiService(api_key="test-key", model_name="gemini-pro")
        assert service.api_key == "test-key"
        assert service.model_name == "gemini-pro"
        assert service.rate_limiter is not None

    async def test_service_initialization_from_env(self, monkeypatch):
        """Test that service reads API key from environment."""
        monkeypatch.setenv("GEMINI_API_KEY", "env-test-key")

        from src.services.gemini_service import GeminiService

        service = GeminiService()
        assert service.api_key == "env-test-key"

    async def test_api_failure_is_one_attempt_not_a_hidden_retry(
        self, mock_gemini_model
    ):
        """A failed call is raised after one request; retrying is the caller's call."""
        from src.services.gemini_service import GeminiService

        service = GeminiService(api_key="test-key")
        mock_gemini_model.ainvoke.side_effect = Exception("API Error")
        service.model = mock_gemini_model

        with pytest.raises(Exception, match="API Error"):
            await service.generate_content("Test query")

        assert mock_gemini_model.ainvoke.call_count == 1

    async def test_structured_generation_does_not_reask_by_default(
        self, mock_gemini_model
    ):
        from pydantic import BaseModel

        from src.services.gemini_service import GeminiService

        class Shape(BaseModel):
            value: int

        service = GeminiService(api_key="test-key")
        bad = MagicMock()
        bad.content = "not json"
        mock_gemini_model.ainvoke.return_value = bad
        service.model = mock_gemini_model

        with pytest.raises(ValueError):
            await service.generate_structured_content("p", Shape)

        assert mock_gemini_model.ainvoke.call_count == 1

    async def test_result_keeps_finish_reason_and_reported_usage(
        self, mock_gemini_model
    ):
        from src.services.gemini_service import GeminiService

        service = GeminiService(api_key="test-key")
        message = MagicMock()
        message.content = "text"
        message.response_metadata = {"finish_reason": "MAX_TOKENS"}
        message.usage_metadata = {
            "input_tokens": 7,
            "output_tokens": 3,
            "total_tokens": 10,
        }
        mock_gemini_model.ainvoke.return_value = message
        service.model = mock_gemini_model

        result = await service.generate_content_result("p")

        assert result.finish_reason == "MAX_TOKENS"
        assert (result.prompt_tokens, result.completion_tokens) == (7, 3)
        assert result.total_tokens == 10

    async def test_unreported_usage_is_none_not_zero(self, mock_gemini_model):
        from src.services.gemini_service import GeminiService

        service = GeminiService(api_key="test-key")
        service.model = mock_gemini_model  # a bare MagicMock message reports nothing

        result = await service.generate_content_result("p")

        assert result.total_tokens is None and result.finish_reason is None

    async def test_direct_call_records_llm_call_metrics_once(self, mock_gemini_model):
        from src.services.gemini_service import GeminiService

        service = GeminiService(api_key="test-key", model_name="gemini-pro")
        message = MagicMock()
        message.content = "text"
        message.usage_metadata = {
            "input_tokens": 7,
            "output_tokens": 3,
            "total_tokens": 10,
        }
        mock_gemini_model.ainvoke.return_value = message
        service.model = mock_gemini_model

        with patch("src.services.gemini_service.record_llm_call") as record:
            await service.generate_content("p")
            await service.generate_content_result("p", record_metrics=False)

        record.assert_called_once()
        metrics = record.call_args.args[0]
        assert (metrics.provider, metrics.model) == ("gemini", "gemini-pro")
        assert (metrics.prompt_tokens, metrics.completion_tokens) == (7, 3)
        assert metrics.success is True

    async def test_failed_call_is_recorded_as_unsuccessful(self, mock_gemini_model):
        from src.services.gemini_service import GeminiService

        service = GeminiService(api_key="test-key")
        mock_gemini_model.ainvoke.side_effect = Exception("down")
        service.model = mock_gemini_model

        with (
            patch("src.services.gemini_service.record_llm_call") as record,
            pytest.raises(Exception, match="down"),
        ):
            await service.generate_content("p")

        assert record.call_args.args[0].success is False

    async def test_breaker_stops_calls_to_a_provider_that_keeps_failing(
        self, mock_gemini_model
    ):
        from src.services.gemini_service import GeminiCircuitOpenError, GeminiService

        service = GeminiService(api_key="test-key")
        mock_gemini_model.ainvoke.side_effect = TimeoutError("down")
        service.model = mock_gemini_model

        for _ in range(5):
            with pytest.raises(TimeoutError):
                await service.generate_content("p")
        with pytest.raises(GeminiCircuitOpenError):
            await service.generate_content("p")

        assert mock_gemini_model.ainvoke.call_count == 5

    @pytest.mark.parametrize(
        "error",
        [
            lambda: __import__("google.genai.errors", fromlist=["x"]).ServerError(
                503, {}
            ),
            lambda: __import__("google.genai.errors", fromlist=["x"]).ClientError(
                429, {}
            ),
            lambda: ConnectionError("reset"),
        ],
    )
    async def test_provider_side_failures_open_the_breaker(
        self, mock_gemini_model, error
    ):
        from src.services.gemini_service import GeminiCircuitOpenError, GeminiService

        service = GeminiService(api_key="test-key")
        mock_gemini_model.ainvoke.side_effect = lambda *_: (_ for _ in ()).throw(
            error()
        )
        service.model = mock_gemini_model

        for _ in range(5):
            with pytest.raises(Exception):  # noqa: B017 - type varies by case
                await service.generate_content("p")
        with pytest.raises(GeminiCircuitOpenError):
            await service.generate_content("p")

    @pytest.mark.parametrize(
        "error",
        [
            lambda: __import__("google.genai.errors", fromlist=["x"]).ClientError(
                400, {}
            ),
            lambda: ValueError("prompt too long"),
        ],
    )
    async def test_caller_caused_failures_never_open_the_breaker(
        self, mock_gemini_model, error
    ):
        """One tenant's bad prompts must not take Gemini away from everyone."""
        from src.services.gemini_service import GeminiService

        service = GeminiService(api_key="test-key")
        mock_gemini_model.ainvoke.side_effect = lambda *_: (_ for _ in ()).throw(
            error()
        )
        service.model = mock_gemini_model

        for _ in range(10):
            with pytest.raises(Exception):  # noqa: B017 - type varies by case
                await service.generate_content("p")

        assert mock_gemini_model.ainvoke.call_count == 10

    async def test_a_wrapped_provider_error_still_counts(self, mock_gemini_model):
        from src.services.gemini_service import GeminiCircuitOpenError, GeminiService

        def wrapped(*_):
            try:
                raise TimeoutError("upstream")
            except TimeoutError as cause:
                raise RuntimeError("langchain wrapper") from cause

        service = GeminiService(api_key="test-key")
        mock_gemini_model.ainvoke.side_effect = wrapped
        service.model = mock_gemini_model

        for _ in range(5):
            with pytest.raises(RuntimeError):
                await service.generate_content("p")
        with pytest.raises(GeminiCircuitOpenError):
            await service.generate_content("p")

    async def test_the_sdk_client_makes_one_request_per_call(self, monkeypatch):
        from src.services import gemini_service as module

        seen: dict = {}

        def capture(**kwargs):
            seen.update(kwargs)

        monkeypatch.setattr(module, "ChatGoogleGenerativeAI", capture)
        module.GeminiService(api_key="test-key")

        # The SDK default is 6 resends, each billed, under one reservation.
        assert seen["max_retries"] == 1

    async def test_rate_limiting(self, mock_gemini_model):
        """Test that rate limiting works correctly."""
        from src.services.gemini_service import GeminiService

        service = GeminiService(
            api_key="test-key",
            rate_limit=2,
            rate_period=1,  # 2 requests per second
        )
        service.model = mock_gemini_model

        start_time = asyncio.get_event_loop().time()
        tasks = [service.generate_content(f"Test query {i}") for i in range(5)]
        await asyncio.gather(*tasks)
        end_time = asyncio.get_event_loop().time()

        # Should take at least 2 seconds for 5 requests with limit of 2/sec
        assert (end_time - start_time) >= 1.5  # Allow small tolerance

    async def test_concurrent_requests(self, mock_gemini_model):
        """Test handling of concurrent requests."""
        from src.services.gemini_service import GeminiService

        service = GeminiService(api_key="test-key", max_concurrent=3)
        service.model = mock_gemini_model

        results = await asyncio.gather(
            *[service.generate_content(f"Query {i}") for i in range(10)]
        )

        assert len(results) == 10
        assert all(r is not None for r in results)

    async def test_generate_content_result_forwards_generation_overrides(
        self, mock_gemini_model
    ):
        from src.services.gemini_service import GeminiGenerationOptions, GeminiService

        service = GeminiService(api_key="test-key", model_name="gemini-2.5-flash")
        service.model = mock_gemini_model

        await service.generate_content_result(
            "p",
            options=GeminiGenerationOptions(
                max_output_tokens=256,
                temperature=0.0,
                top_p=0.5,
                top_k=12,
            ),
        )

        mock_gemini_model.ainvoke.assert_awaited_once_with(
            "p",
            max_output_tokens=256,
            temperature=0.0,
            top_p=0.5,
            top_k=12,
        )

    async def test_generate_content_result_honors_requested_model_name_and_caches_client(
        self, monkeypatch
    ):
        from src.services import gemini_service as module

        created_models: list[str] = []
        calls: list[tuple[str, str, dict]] = []

        def fake_chat(**kwargs):
            model_id = kwargs["model"]
            created_models.append(model_id)
            stub = MagicMock()

            async def fake_ainvoke(prompt, **call_kwargs):
                calls.append((model_id, prompt, call_kwargs))
                msg = MagicMock()
                msg.content = f"from-{model_id}"
                msg.response_metadata = {"finish_reason": "STOP"}
                msg.usage_metadata = {
                    "input_tokens": 5,
                    "output_tokens": 3,
                    "total_tokens": 8,
                }
                return msg

            stub.ainvoke = AsyncMock(side_effect=fake_ainvoke)
            return stub

        monkeypatch.setattr(module, "ChatGoogleGenerativeAI", fake_chat)
        service = module.GeminiService(
            api_key="test-key", model_name="gemini-2.5-flash"
        )

        with patch("src.services.gemini_service.record_llm_call") as record:
            first = await service.generate_content_result(
                "p1",
                options=module.GeminiGenerationOptions(
                    model_name="gemini-ultra", max_output_tokens=128
                ),
            )
            second = await service.generate_content_result(
                "p2",
                options=module.GeminiGenerationOptions(
                    model_name="gemini-ultra", max_output_tokens=64
                ),
            )

        assert first.content == "from-gemini-ultra"
        assert second.content == "from-gemini-ultra"
        assert created_models == ["gemini-2.5-flash", "gemini-ultra"]
        assert calls == [
            ("gemini-ultra", "p1", {"max_output_tokens": 128}),
            ("gemini-ultra", "p2", {"max_output_tokens": 64}),
        ]
        assert record.call_count == 2
        assert record.call_args_list[0].args[0].model == "gemini-ultra"
        assert record.call_args_list[1].args[0].model == "gemini-ultra"

    async def test_model_construction_failure_releases_half_open_probe(
        self, monkeypatch
    ):
        from datetime import UTC, datetime, timedelta

        from src.core.tools.circuit import BreakerState, CircuitBreaker
        from src.services import gemini_service as module

        def fake_chat(**kwargs):
            model_id = kwargs["model"]
            if model_id == "bad-model":
                raise ValueError("invalid model")
            stub = MagicMock()
            msg = MagicMock()
            msg.content = f"from-{model_id}"
            msg.response_metadata = {"finish_reason": "STOP"}
            msg.usage_metadata = None
            stub.ainvoke = AsyncMock(return_value=msg)
            return stub

        monkeypatch.setattr(module, "ChatGoogleGenerativeAI", fake_chat)
        service = module.GeminiService(
            api_key="test-key", model_name="gemini-2.5-flash"
        )
        service.circuit = CircuitBreaker(failure_threshold=1, cooldown_seconds=30.0)
        service.circuit.record_failure(datetime.now(UTC) - timedelta(seconds=60))

        with pytest.raises(ValueError, match="invalid model"):
            await service.generate_content_result(
                "p1",
                options=module.GeminiGenerationOptions(model_name="bad-model"),
            )

        recovered = await service.generate_content_result("p2")

        assert recovered.content == "from-gemini-2.5-flash"
        assert service.circuit.state is BreakerState.CLOSED

    async def test_structured_generation_forwards_max_output_tokens_on_every_attempt(
        self, mock_gemini_model
    ):
        from pydantic import BaseModel

        from src.services.gemini_service import GeminiService

        class Shape(BaseModel):
            value: int

        service = GeminiService(api_key="test-key")
        bad = MagicMock()
        bad.content = "not json"
        good = MagicMock()
        good.content = '{"value": 7}'
        mock_gemini_model.ainvoke.side_effect = [bad, good]
        service.model = mock_gemini_model

        parsed = await service.generate_structured_content(
            "p", Shape, max_retries=1, max_output_tokens=64
        )

        assert parsed.value == 7
        assert mock_gemini_model.ainvoke.call_count == 2
        for call in mock_gemini_model.ainvoke.await_args_list:
            assert call.kwargs == {"max_output_tokens": 64}
