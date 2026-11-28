"""Unit and lifespan tests for YAML model catalog loading and atomic reload."""

from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from src.ai_brain.config.integration_service import ConfigurationIntegrationService
from src.ai_brain.config.model_config_manager import (
    DEFAULT_MODEL_CONFIG_DIR,
    ConfigurationReloadError,
    ModelConfigManager,
    compute_catalog_hash,
)
from src.ai_brain.router.masr import MASRouter

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture
def forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if any code tries to open a network call during load/reload."""

    async def _blocked_async(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network call forbidden during catalog load/reload")

    def _blocked_sync(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network call forbidden during catalog load/reload")

    monkeypatch.setattr(httpx.AsyncClient, "send", _blocked_async)
    monkeypatch.setattr(httpx.Client, "send", _blocked_sync)


def _copy_catalog(tmp_path: Path) -> Path:
    dest = tmp_path / "models"
    shutil.copytree(DEFAULT_MODEL_CONFIG_DIR, dest)
    return dest


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", ["development", "production", "staging"])
async def test_real_yaml_catalog_loads_cleanly_with_deterministic_hash_and_no_network(
    environment: str,
    forbid_network: None,
) -> None:
    manager_a = ModelConfigManager({"environment": environment})
    manager_b = ModelConfigManager({"environment": environment})

    await manager_a.initialize()
    await manager_b.initialize()

    assert manager_a.catalog_hash is not None
    assert _HEX64.match(manager_a.catalog_hash)
    assert manager_a.catalog_hash == manager_b.catalog_hash
    assert manager_a.current_config is not None
    assert manager_a.catalog_hash == compute_catalog_hash(manager_a.current_config)

    enabled = await manager_a.get_enabled_models()
    assert {"deepseek-v3", "llama3.3:70b", "gemini-pro"} <= set(enabled)
    if environment == "production":
        assert "gemini-pro-vision" in enabled
        llama_provider = await manager_a.get_provider_configuration("llama")
        assert llama_provider is not None
        assert llama_provider.api_endpoint.startswith("http://")

    await manager_a.close()
    await manager_b.close()


@pytest.mark.asyncio
async def test_edit_yaml_reload_pins_new_hash_while_inflight_keeps_old_snapshot(
    tmp_path: Path,
    forbid_network: None,
) -> None:
    catalog_dir = _copy_catalog(tmp_path)
    manager = ModelConfigManager(
        {"config_dir": str(catalog_dir), "environment": "development"}
    )
    await manager.initialize()
    router = MASRouter(
        config={"enable_caching": True},
        model_config_manager=manager,
    )

    old_hash = router.get_catalog_hash()
    assert old_hash == manager.catalog_hash
    assert _HEX64.match(old_hash)

    # Capture an in-flight snapshot and also run an actively suspended route()
    # coroutine across the reload boundary.
    inflight_snapshot = router.get_catalog_snapshot()
    entered_analysis = asyncio.Event()
    release_analysis = asyncio.Event()
    original_analyze = router.complexity_analyzer.analyze

    async def gated_analyze(query: str, context: dict[str, Any] | None = None) -> Any:
        if query == "in-flight research query":
            entered_analysis.set()
            await release_analysis.wait()
        return await original_analyze(query, context)

    router.complexity_analyzer.analyze = gated_analyze  # type: ignore[method-assign]

    # Prime the routing cache under the old catalog.
    query = "Compare distributed consensus protocols for research analysis"
    pre_reload_decision = await router.route(query)
    assert pre_reload_decision.catalog_hash == old_hash
    assert pre_reload_decision.optimization_result.catalog_hash == old_hash

    inflight_task = asyncio.create_task(router.route("in-flight research query"))
    await entered_analysis.wait()

    # Edit YAML on disk (change model cost) and reload atomically while
    # inflight_task is still suspended mid-route.
    dev_yaml = catalog_dir / "development.yaml"
    updated_text = dev_yaml.read_text(encoding="utf-8").replace(
        "cost_per_1k_tokens: 0.002",
        "cost_per_1k_tokens: 0.0019",
    )
    assert "0.0019" in updated_text
    dev_yaml.write_text(updated_text, encoding="utf-8")

    new_hash = await router.reload_configuration(manager)
    assert _HEX64.match(new_hash)
    assert new_hash != old_hash
    assert router.catalog_hash == new_hash
    assert manager.catalog_hash == new_hash

    # Release the suspended in-flight route; it must finish with the OLD hash
    # and OLD model cost from its pinned snapshot.
    release_analysis.set()
    inflight_decision = await inflight_task
    assert inflight_decision.catalog_hash == old_hash
    assert inflight_decision.optimization_result.catalog_hash == old_hash
    assert inflight_snapshot.catalog_hash == old_hash
    assert inflight_snapshot.models["deepseek-v3"].cost_per_1k_tokens == 0.002

    # Next routing admission for the same previously cached query must pin the
    # NEW hash and observe the updated model spec (cache invalidated on swap).
    post_reload_decision = await router.route(query)
    assert post_reload_decision.catalog_hash == new_hash
    assert post_reload_decision.optimization_result.catalog_hash == new_hash
    assert (
        router.get_catalog_snapshot().models["deepseek-v3"].cost_per_1k_tokens == 0.0019
    )

    # Explicit routing with the old pinned snapshot still observes the old hash.
    pinned_decision = await router.route(query, catalog_snapshot=inflight_snapshot)
    assert pinned_decision.catalog_hash == old_hash

    await router.close()
    await manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_yaml_content",
    [
        "models: [unterminated",  # invalid YAML syntax
        (
            'version: "2.0.0"\n'
            "models:\n"
            "  broken-model:\n"
            '    provider: "unknown-provider"\n'
            '    tier: "standard"\n'
            "    enabled: true\n"
            "    cost_per_1k_tokens: 0.001\n"
            "    avg_latency_ms: 50\n"
            "    context_window: 10000\n"
            "    max_output_tokens: 1000\n"
            "    quality_score: 0.8\n"
        ),  # schema violation: references unknown provider
        (
            'version: "2.0.0"\nmodels:\n  gemini-pro:\n    quality_score: 5.0\n'
        ),  # schema violation: quality_score > 1.0
        (
            'version: "2.0.0"\n'
            "models:\n"
            "  deepseek-v3:\n"
            "    enabled: false\n"
            "  llama3.3:70b:\n"
            "    enabled: false\n"
            "  gemini-pro:\n"
            "    enabled: false\n"
        ),  # invalid operational catalog: zero enabled models
    ],
    ids=["invalid-syntax", "unknown-provider", "invalid-score", "all-disabled"],
)
async def test_invalid_yaml_reload_rejected_atomically_preserving_old_catalog(
    tmp_path: Path,
    bad_yaml_content: str,
    forbid_network: None,
) -> None:
    catalog_dir = _copy_catalog(tmp_path)
    manager = ModelConfigManager(
        {"config_dir": str(catalog_dir), "environment": "development"}
    )
    await manager.initialize()
    router = MASRouter(config={"enable_caching": False}, model_config_manager=manager)

    original_hash = router.catalog_hash
    original_models = dict(router.get_catalog_snapshot().models)
    assert original_hash == manager.catalog_hash

    (catalog_dir / "development.yaml").write_text(bad_yaml_content, encoding="utf-8")

    with pytest.raises((ConfigurationReloadError, ValueError)):
        await router.reload_configuration(manager)

    # Both manager and router must preserve the exact prior catalog and hash.
    assert manager.catalog_hash == original_hash
    assert router.catalog_hash == original_hash
    assert dict(router.get_catalog_snapshot().models) == original_models
    assert manager.error_count >= 1

    decision = await router.route("Summarize recent research findings")
    assert decision.catalog_hash == original_hash

    await router.close()
    await manager.close()


@pytest.mark.asyncio
async def test_integration_service_wires_reload_and_shuts_down_cleanly(
    tmp_path: Path,
    forbid_network: None,
) -> None:
    catalog_dir = _copy_catalog(tmp_path)
    router = MASRouter(config={"enable_caching": True})
    service = ConfigurationIntegrationService(
        {
            "model_config_manager": {
                "config_dir": str(catalog_dir),
                "environment": "development",
                "enable_hot_reload": False,
            },
            "create_default_components": False,
        },
        masr_router=router,
    )
    await service.initialize()

    initial_hash = service.catalog_hash
    assert initial_hash is not None
    assert _HEX64.match(initial_hash)
    assert router.catalog_hash == initial_hash

    # Validation defaults to offline (zero provider network calls).
    validation = await service.validate_system_configuration()
    assert validation["valid"] is True
    assert validation["catalog_hash"] == initial_hash

    # Edit YAML and trigger reload through the integration service.
    dev_yaml = catalog_dir / "development.yaml"
    dev_yaml.write_text(
        dev_yaml.read_text(encoding="utf-8").replace(
            "daily_budget_limit: 10.0",
            "daily_budget_limit: 25.0",
        ),
        encoding="utf-8",
    )

    new_snapshot = await service.reload_configuration()
    assert new_snapshot.catalog_hash != initial_hash
    assert router.catalog_hash == new_snapshot.catalog_hash
    assert service.update_count >= 1

    # Add a pending background task to prove shutdown cancels and drains cleanly.
    never_finishes = asyncio.Event()

    async def _hanging_bg_task() -> None:
        await never_finishes.wait()

    tracked = service._bg_tasks.create_task(_hanging_bg_task())
    await asyncio.wait_for(service.shutdown(), timeout=2.0)

    assert tracked.cancelled()
    assert service.closed is True
    assert service.initialized is False
    # Idempotent second close does not raise.
    await service.close()
    await router.close()


def test_lifespan_wires_model_config_service_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    forbid_network: None,
) -> None:
    from src.api.main import app
    from src.api.services import direct_execution_service
    from src.api.services.event_publisher import event_publisher
    from src.api.websocket.connection_manager import websocket_manager
    from src.core.config import settings
    from src.models.db import session as db_session

    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(settings, "ADAPTIVE_ROUTING_ENABLED", False)
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", False)
    monkeypatch.setattr(db_session, "init_db", AsyncMock())
    monkeypatch.setattr(event_publisher, "initialize", AsyncMock())
    monkeypatch.setattr(event_publisher, "shutdown", AsyncMock())
    monkeypatch.setattr(websocket_manager, "shutdown", AsyncMock())
    monkeypatch.setattr(direct_execution_service, "_direct_execution_service", None)

    with TestClient(app):
        service = app.state.model_config_service
        runtime = app.state.masr_runtime
        routing_service = app.state.masr_routing_service

        assert isinstance(service, ConfigurationIntegrationService)
        assert service.initialized is True
        assert service.catalog_hash is not None
        assert _HEX64.match(service.catalog_hash)
        assert runtime.router.catalog_hash == service.catalog_hash
        assert routing_service.model_config_service is service
        assert service.masr_router is runtime.router

    assert service.closed is True
    assert not hasattr(app.state, "model_config_service")
