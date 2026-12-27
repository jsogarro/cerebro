"""Surface contract for GeminiService, GeminiConfig, and their prompt/parser modules."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
import os
from collections.abc import Iterator, Mapping, MutableMapping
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

DELETED_CACHE_ENV_VARS = frozenset(
    {
        "GEMINI_CACHE_ENABLED",
        "GEMINI_CACHE_TTL",
    }
)

CACHE_ENV_CASES = (
    ("false", "3600"),
    ("invalid", "not-an-int"),
)

KEY_SOURCE_CASES = (
    pytest.param(None, "env-test-key", True, id="env-key"),
    pytest.param("explicit-test-key", "explicit-test-key", False, id="explicit-key"),
)


class _TrackingEnv(MutableMapping[str, str]):
    def __init__(self, initial: Mapping[str, str]) -> None:
        self._data = dict(initial)
        self.accessed_keys: set[str] = set()

    def __getitem__(self, key: str) -> str:
        self.accessed_keys.add(key)
        return self._data[key]

    def __setitem__(self, key: str, value: str) -> None:
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _tracked_cache_env(cache_enabled: str, cache_ttl: str) -> _TrackingEnv:
    return _TrackingEnv(
        {
            "CEREBRO_DISABLE_DOTENV": "true",
            "GEMINI_API_KEY": "env-test-key",
            "GEMINI_CACHE_ENABLED": cache_enabled,
            "GEMINI_CACHE_TTL": cache_ttl,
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
    public_callables = {
        name
        for name, _ in inspect.getmembers(GeminiService, predicate=callable)
        if not name.startswith("_")
    }
    assert public_callables == EXPECTED_PUBLIC_METHODS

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


def test_gemini_config_omits_deleted_retry_and_cache_fields() -> None:
    field_names = {f.name for f in dataclasses.fields(GeminiConfig)}
    assert field_names.isdisjoint(DELETED_CONFIG_FIELDS)


@pytest.mark.parametrize(("cache_enabled", "cache_ttl"), CACHE_ENV_CASES)
@pytest.mark.parametrize(
    ("explicit_api_key", "expected_api_key", "reads_env_api_key"),
    KEY_SOURCE_CASES,
)
def test_gemini_config_from_env_does_not_read_deleted_cache_vars(
    explicit_api_key: str | None,
    expected_api_key: str,
    reads_env_api_key: bool,
    cache_enabled: str,
    cache_ttl: str,
) -> None:
    tracked_env = _tracked_cache_env(cache_enabled, cache_ttl)

    with patch.object(os, "environ", tracked_env):
        cfg = (
            GeminiConfig.from_env()
            if explicit_api_key is None
            else GeminiConfig.from_env(api_key=explicit_api_key)
        )

    assert cfg.api_key == expected_api_key
    assert ("GEMINI_API_KEY" in tracked_env.accessed_keys) is reads_env_api_key
    assert "GEMINI_MODEL" in tracked_env.accessed_keys
    assert tracked_env.accessed_keys.isdisjoint(DELETED_CACHE_ENV_VARS)


@pytest.mark.parametrize(("cache_enabled", "cache_ttl"), CACHE_ENV_CASES)
@pytest.mark.parametrize(
    ("explicit_api_key", "expected_api_key", "reads_env_api_key"),
    KEY_SOURCE_CASES,
)
def test_gemini_service_init_does_not_read_deleted_cache_vars(
    explicit_api_key: str | None,
    expected_api_key: str,
    reads_env_api_key: bool,
    cache_enabled: str,
    cache_ttl: str,
) -> None:
    tracked_env = _tracked_cache_env(cache_enabled, cache_ttl)

    with (
        patch.object(os, "environ", tracked_env),
        patch("src.services.gemini_service.ChatGoogleGenerativeAI"),
    ):
        service = (
            GeminiService()
            if explicit_api_key is None
            else GeminiService(api_key=explicit_api_key)
        )

    assert service.api_key == expected_api_key
    assert service.config.api_key == expected_api_key
    assert ("GEMINI_API_KEY" in tracked_env.accessed_keys) is reads_env_api_key
    assert "GEMINI_MODEL" in tracked_env.accessed_keys
    assert tracked_env.accessed_keys.isdisjoint(DELETED_CACHE_ENV_VARS)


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

    from langchain_core.messages import AIMessage

    message = AIMessage(
        content="hello world",
        response_metadata={"finish_reason": "STOP"},
        usage_metadata={"input_tokens": 11, "output_tokens": 5, "total_tokens": 16},
    )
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


async def test_generate_content_result_joins_content_block_text() -> None:
    # Gemini 2.5 replies arrive as a list of content blocks, not a string.
    from langchain_core.messages import AIMessage

    with patch("src.services.gemini_service.ChatGoogleGenerativeAI"):
        service = GeminiService(api_key="test-key", model_name="gemini-2.5-flash")

    message = AIMessage(
        content=[{"type": "text", "text": '{"a": 1}', "extras": {"signature": "s"}}],
        response_metadata={"finish_reason": "STOP"},
    )
    service.model = MagicMock(ainvoke=AsyncMock(return_value=message))

    with patch("src.services.gemini_service.record_llm_call"):
        result = await service.generate_content_result("ping")

    assert result.content == '{"a": 1}'
