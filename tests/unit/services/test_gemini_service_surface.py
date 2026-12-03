"""Surface contract for GeminiService, GeminiConfig, and their prompt/parser modules."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.gemini_config import GeminiConfig
from src.services.gemini_service import GeminiService

EXPECTED_PUBLIC_METHODS = frozenset(
    {
        "generate_content",
        "generate_content_result",
        "generate_structured_content",
    }
)

DELETED_PRIVATE_HELPERS = frozenset(
    {
        "_generate_cache_key",
        "_get_cached_response",
        "_set_cached_response",
        "_parse_json_response",
    }
)

DELETED_CONFIG_FIELDS = frozenset(
    {
        "max_retries",
        "retry_delay",
        "retry_backoff",
        "cache_enabled",
        "cache_ttl",
    }
)

DELETED_MODULES = (
    "src.services.prompts.research_prompts",
    "src.services.prompts.validation_prompts",
    "src.services.parsers.citation_parser",
    "src.services.parsers.text_parser",
    "src.services.parsers.response_sanitizer",
)


def test_gemini_service_public_methods_are_pinned() -> None:
    public_methods = {
        name
        for name, member in inspect.getmembers(
            GeminiService, predicate=inspect.isfunction
        )
        if not name.startswith("_")
    }
    assert public_methods == EXPECTED_PUBLIC_METHODS

    present_deleted_privates = {
        name for name in DELETED_PRIVATE_HELPERS if hasattr(GeminiService, name)
    }
    assert present_deleted_privates == set()


def test_gemini_service_constructor_has_no_cache_client() -> None:
    params = inspect.signature(GeminiService.__init__).parameters
    assert "cache_client" not in params

    with patch("src.services.gemini_service.ChatGoogleGenerativeAI"):
        service = GeminiService(api_key="test-key")

    assert not hasattr(service, "cache_client")
    assert not hasattr(service, "_cache_enabled")


def test_gemini_config_omits_deleted_retry_and_cache_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    field_names = {f.name for f in dataclasses.fields(GeminiConfig)}
    assert field_names.isdisjoint(DELETED_CONFIG_FIELDS)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_CACHE_ENABLED", "invalid")
    monkeypatch.setenv("GEMINI_CACHE_TTL", "not-an-int")

    cfg = GeminiConfig.from_env()
    assert cfg.api_key == "test-key"


@pytest.mark.parametrize("module_name", DELETED_MODULES)
def test_deleted_prompt_and_parser_modules_are_absent(module_name: str) -> None:
    assert importlib.util.find_spec(module_name) is None


def test_parsers_package_exports_only_json_parser() -> None:
    parsers = importlib.import_module("src.services.parsers")
    assert set(parsers.__all__) == {
        "extract_nested",
        "parse_json_response",
        "validate_schema",
    }


async def test_generate_content_result_live_path_records_metrics() -> None:
    with patch("src.services.gemini_service.ChatGoogleGenerativeAI"):
        service = GeminiService(api_key="test-key", model_name="gemini-2.5-flash")

    message = MagicMock()
    message.content = "hello world"
    message.response_metadata = {"finish_reason": "STOP"}
    message.usage_metadata = {
        "input_tokens": 11,
        "output_tokens": 5,
        "total_tokens": 16,
    }
    stub_model = MagicMock()
    stub_model.ainvoke = AsyncMock(return_value=message)
    service.model = stub_model

    with patch("src.services.gemini_service.record_llm_call") as record:
        result = await service.generate_content_result("ping")

    assert result.content == "hello world"
    assert result.finish_reason == "STOP"
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (
        11,
        5,
        16,
    )
    record.assert_called_once()
    metrics = record.call_args.args[0]
    assert metrics.provider == "gemini"
    assert metrics.model == "gemini-2.5-flash"
    assert metrics.prompt_tokens == 11
    assert metrics.completion_tokens == 5
    assert metrics.success is True
