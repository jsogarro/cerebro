"""Unit and lifespan tests for YAML model catalog loading and atomic reload."""

from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.ai_brain.config.integration_service import ConfigurationIntegrationService
from src.ai_brain.config.model_config_manager import (
    DEFAULT_MODEL_CONFIG_DIR,
    ConfigurationReloadError,
    ModelConfigManager,
    compute_catalog_hash,
)
from src.ai_brain.config.model_schemas import ModelConfiguration
from src.ai_brain.router.cost_optimizer import CostOptimizer, ModelTier
from src.ai_brain.router.factory import MASRRuntime
from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.routing_types import RoutingStrategy
from src.core.config import settings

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


@pytest.mark.usefixtures("forbid_network")
@pytest.mark.parametrize("enabled", [False, True])
async def test_nonfinite_custom_model_does_not_interrupt_routing(monkeypatch, enabled):
    monkeypatch.setattr(settings, "RUN_PINS_ENABLED", enabled)
    spec = {
        "name": "custom",
        "provider": "custom",
        "tier": ModelTier.STANDARD,
        "cost_per_1k_tokens": 0.001,
        "avg_latency_ms": 10,
        "context_window": 100000,
        "quality_score": float("nan"),
    }
    baseline = MASRouter()
    router = MASRouter({"cost_optimizer": {"custom_models": {"custom": spec}}})
    try:
        expected = await baseline.route(
            "hello", strategy=RoutingStrategy.COST_EFFICIENT
        )
        actual = await router.route("hello", strategy=RoutingStrategy.COST_EFFICIENT)
        assert (
            actual.fallback_strategy == expected.fallback_strategy != "error_recovery"
        )
        assert (
            actual.optimization_result.primary_model
            == expected.optimization_result.primary_model
        )
        assert (
            actual.optimization_result.fallback_models
            == expected.optimization_result.fallback_models
        )
        assert actual.routing_catalog_sha256 is not None
        assert _HEX64.fullmatch(actual.routing_catalog_sha256)
        digests = []
        for value in ("nan", "inf", "-inf", "nan"):
            spec["quality_score"] = float(value)
            snapshot = CostOptimizer(
                {"custom_models": {"custom": spec}}
            ).active_snapshot
            digests.append(snapshot.routing_sha256)
        assert digests[0] == digests[3] == actual.routing_catalog_sha256
        assert all(_HEX64.fullmatch(digest) for digest in digests)
        assert len(set(digests)) == 3
    finally:
        await router.close()
        await baseline.close()


@pytest.mark.usefixtures("forbid_network")
@pytest.mark.parametrize("analyzer_fails", [False, True])
async def test_fingerprint_failure_preserves_routing(monkeypatch, analyzer_fails):
    router = MASRouter({"enable_caching": False})
    baseline = MASRouter({"enable_caching": False})
    try:
        if analyzer_fails:
            for instance in (router, baseline):
                monkeypatch.setattr(
                    instance.complexity_analyzer,
                    "analyze",
                    AsyncMock(side_effect=RuntimeError("analyzer offline")),
                )
        expected = await baseline.route("hello")
        monkeypatch.setattr(
            "src.ai_brain.router.cost_optimizer.canonical_sha256",
            Mock(side_effect=RuntimeError("fingerprint unavailable")),
        )
        actual = await router.route("hello")
        assert actual.fallback_strategy == expected.fallback_strategy
        assert (
            actual.optimization_result.primary_model
            == expected.optimization_result.primary_model
        )
        assert (
            actual.optimization_result.fallback_models
            == expected.optimization_result.fallback_models
        )
        assert actual.routing_catalog_sha256 is None
    finally:
        await router.close()
        await baseline.close()


@pytest.mark.usefixtures("forbid_network")
async def test_catalog_comparison_tracks_routable_inputs_across_decisions():
    manager = ModelConfigManager({"environment": "development"})
    await manager.initialize()
    router = MASRouter(model_config_manager=manager)
    try:
        config = manager.current_config.model_dump(mode="json")
        first = await router.route(query="compare routing models")
        config["metadata"]["maintainer"] = "another maintainer"
        await router.reload_configuration(config)
        edited = await router.route(query="compare routing models")
        assert first.catalog_hash != edited.catalog_hash

        assert first.routing_catalog_sha256 == edited.routing_catalog_sha256
        strengths = config["models"]["llama3.3:70b"]["strengths"]
        strengths[strengths.index("fast")] = "quick"
        await router.reload_configuration(config)
        relabeled = await router.route(query="compare routing models")
        assert (
            relabeled.optimization_result.primary_model
            == edited.optimization_result.primary_model
        )
        assert (
            relabeled.optimization_result.fallback_models
            == edited.optimization_result.fallback_models
        )
        assert relabeled.routing_catalog_sha256 == edited.routing_catalog_sha256
        config["models"]["deepseek-v3"]["quality_score"] = 0.11
        await router.reload_configuration(config)
        changed = await router.route(query="compare routing models")
        assert changed.routing_catalog_sha256 != edited.routing_catalog_sha256
        config["models"]["deepseek-v3"]["strengths"].append("vision")
        await router.reload_configuration(config)
        multimodal = await router.route(query="compare routing models")
        assert multimodal.routing_catalog_sha256 != changed.routing_catalog_sha256
    finally:
        await router.close()
        await manager.close()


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
    assert {"deepseek-v3", "llama3.3:70b", "gemini-2.5-flash"} <= set(enabled)
    if environment == "production":
        assert "gemini-pro-vision" not in enabled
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
    # coroutine across the reload boundary that selects the edited model
    # (deepseek-v3) so candidate model pinning is directly verified.
    inflight_snapshot = router.get_catalog_snapshot()
    entered_analysis = asyncio.Event()
    release_analysis = asyncio.Event()
    original_analyze = router.complexity_analyzer.analyze
    inflight_query = (
        "Compare distributed consensus protocols for deep research analysis"
    )

    async def gated_analyze(query: str, context: dict[str, Any] | None = None) -> Any:
        if query == inflight_query and not entered_analysis.is_set():
            entered_analysis.set()
            await release_analysis.wait()
        return await original_analyze(query, context)

    router.complexity_analyzer.analyze = gated_analyze  # type: ignore[method-assign]

    # Prime the routing cache under the old catalog.
    query = "Compare distributed consensus protocols for research analysis"
    pre_reload_decision = await router.route(
        query, strategy=RoutingStrategy.QUALITY_FOCUSED
    )
    assert pre_reload_decision.catalog_hash == old_hash
    assert pre_reload_decision.optimization_result.catalog_hash == old_hash
    assert pre_reload_decision.optimization_result.primary_model.name == "deepseek-v3"
    assert (
        pre_reload_decision.optimization_result.primary_model.cost_per_1k_tokens
        == 0.002
    )

    inflight_task = asyncio.create_task(
        router.route(inflight_query, strategy=RoutingStrategy.QUALITY_FOCUSED)
    )
    await entered_analysis.wait()

    # Edit YAML on disk (change deepseek-v3 cost) and reload atomically while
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

    # A post-reload admission for inflight_query caches the NEW decision before
    # the pre-reload in-flight coroutine finishes.
    post_reload_same_query = await router.route(
        inflight_query, strategy=RoutingStrategy.QUALITY_FOCUSED
    )
    assert post_reload_same_query.catalog_hash == new_hash
    assert (
        post_reload_same_query.optimization_result.primary_model.name == "deepseek-v3"
    )
    assert (
        post_reload_same_query.optimization_result.primary_model.cost_per_1k_tokens
        == 0.0019
    )

    # Release the suspended in-flight route; it must finish with the OLD hash
    # and select deepseek-v3 with the OLD model cost from its pinned snapshot,
    # and must not overwrite the post-reload cache entry.
    release_analysis.set()
    inflight_decision = await inflight_task
    assert inflight_decision.catalog_hash == old_hash
    assert inflight_decision.optimization_result.catalog_hash == old_hash
    assert inflight_decision.optimization_result.primary_model.name == "deepseek-v3"
    assert (
        inflight_decision.optimization_result.primary_model.cost_per_1k_tokens == 0.002
    )
    assert inflight_snapshot.catalog_hash == old_hash
    cached_entry = router.cache_manager.check_cache(
        inflight_query, {}, RoutingStrategy.QUALITY_FOCUSED, None
    )
    assert cached_entry is not None
    assert cached_entry.catalog_hash == new_hash

    # Next routing admission for the previously cached query must pin the
    # NEW hash and observe the updated model spec (cache invalidated on swap).
    post_reload_decision = await router.route(
        query, strategy=RoutingStrategy.QUALITY_FOCUSED
    )
    assert post_reload_decision.catalog_hash == new_hash
    assert post_reload_decision.optimization_result.catalog_hash == new_hash
    assert post_reload_decision.optimization_result.primary_model.name == "deepseek-v3"
    assert (
        post_reload_decision.optimization_result.primary_model.cost_per_1k_tokens
        == 0.0019
    )

    # Explicit routing with the old pinned snapshot still observes the old hash
    # and old model cost.
    pinned_decision = await router.route(
        query,
        strategy=RoutingStrategy.QUALITY_FOCUSED,
        catalog_snapshot=inflight_snapshot,
    )
    assert pinned_decision.catalog_hash == old_hash
    assert pinned_decision.optimization_result.primary_model.cost_per_1k_tokens == 0.002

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
            'version: "2.0.0"\nmodels:\n  gemini-2.5-flash:\n    quality_score: 5.0\n'
        ),  # schema violation: quality_score > 1.0
        (
            'version: "2.0.0"\n'
            "models:\n"
            "  deepseek-v3:\n"
            "    enabled: false\n"
            "  llama3.3:70b:\n"
            "    enabled: false\n"
            "  gemini-2.5-flash:\n"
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
@pytest.mark.usefixtures("forbid_network")
@pytest.mark.parametrize("from_yaml", [True, False], ids=["yaml", "direct"])
async def test_judge_only_reload_preserves_active_catalog(
    tmp_path: Path, from_yaml: bool
) -> None:
    base = tmp_path / "base.yaml"
    shutil.copyfile(DEFAULT_MODEL_CONFIG_DIR / "base.yaml", base)
    manager = ModelConfigManager({"config_dir": str(tmp_path)})
    previous = await manager.reload_configuration()
    router = MASRouter(model_config_manager=manager)
    active = router.get_catalog_snapshot()
    worker = previous.config.models["deepseek-v3"]
    judges = previous.config.model_copy(
        update={
            "providers": {"openrouter": previous.config.providers["deepseek"]},
            "models": {
                slug: worker.model_copy(update={"provider": "openrouter"})
                for slug in ("openai/gpt-5.4-mini", "OpenRouter/X-AI/Grok-4.3:nitro")
            },
        }
    )
    base.write_text(judges.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="routable"):
        await router.reload_configuration(manager if from_yaml else judges)
    assert manager.current_snapshot is previous
    assert router.get_catalog_snapshot() is active
    assert router.cost_optimizer.active_snapshot is active
    assert router.catalog_hash == manager.catalog_hash == previous.catalog_hash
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
    monkeypatch.setattr(settings, "SEMANTIC_MEMORY_ENABLED", False)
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


@pytest.mark.asyncio
async def test_wired_router_reload_and_concurrent_service_reload_no_deadlock(
    tmp_path: Path,
    forbid_network: None,
) -> None:
    """Calling router.reload_configuration() directly or concurrently with service.reload_configuration() must not deadlock."""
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
    initial_hash = router.catalog_hash
    assert initial_hash == service.catalog_hash

    dev_yaml = catalog_dir / "development.yaml"
    dev_yaml.write_text(
        dev_yaml.read_text(encoding="utf-8").replace(
            "cost_per_1k_tokens: 0.002",
            "cost_per_1k_tokens: 0.0018",
        ),
        encoding="utf-8",
    )

    # Direct router.reload_configuration() on a service-wired router (lifespan topology).
    reloaded_hash = await asyncio.wait_for(router.reload_configuration(), timeout=5.0)
    assert reloaded_hash != initial_hash
    assert router.catalog_hash == reloaded_hash
    assert service.catalog_hash == reloaded_hash
    assert (
        router.get_catalog_snapshot().models["deepseek-v3"].cost_per_1k_tokens == 0.0018
    )

    # Second YAML edit + concurrent router.reload_configuration() and service.reload_configuration().
    dev_yaml.write_text(
        dev_yaml.read_text(encoding="utf-8").replace(
            "cost_per_1k_tokens: 0.0018",
            "cost_per_1k_tokens: 0.0017",
        ),
        encoding="utf-8",
    )
    router_hash, service_snapshot = await asyncio.wait_for(
        asyncio.gather(
            router.reload_configuration(),
            service.reload_configuration(),
        ),
        timeout=5.0,
    )
    assert router_hash == service_snapshot.catalog_hash
    assert router_hash != reloaded_hash
    assert router.catalog_hash == router_hash
    assert service.catalog_hash == router_hash
    assert (
        router.get_catalog_snapshot().models["deepseek-v3"].cost_per_1k_tokens == 0.0017
    )

    await service.close()
    await router.close()


@pytest.mark.asyncio
async def test_uninitialized_manager_passed_to_router_and_runtime_loads_yaml_catalog(
    tmp_path: Path,
    forbid_network: None,
) -> None:
    """Passing an uninitialized ModelConfigManager must load YAML models rather than serving legacy models."""
    from src.core.config import settings

    catalog_dir = _copy_catalog(tmp_path)
    dev_yaml = catalog_dir / "development.yaml"
    dev_yaml.write_text(
        dev_yaml.read_text(encoding="utf-8").replace(
            "cost_per_1k_tokens: 0.002",
            "cost_per_1k_tokens: 0.0019",
        ),
        encoding="utf-8",
    )

    uninitialized_manager = ModelConfigManager(
        {"config_dir": str(catalog_dir), "environment": "development"}
    )
    assert uninitialized_manager.current_snapshot is None

    router = MASRouter(
        config={"enable_caching": False},
        model_config_manager=uninitialized_manager,
    )
    decision = await router.route(
        "Compare distributed consensus protocols for research analysis",
        strategy=RoutingStrategy.QUALITY_FOCUSED,
    )

    assert router.get_catalog_snapshot().source == "yaml"
    assert uninitialized_manager.catalog_hash is not None
    assert router.catalog_hash == uninitialized_manager.catalog_hash
    assert decision.catalog_hash == uninitialized_manager.catalog_hash
    assert decision.optimization_result.primary_model.name == "deepseek-v3"
    assert decision.optimization_result.primary_model.cost_per_1k_tokens == 0.0019

    await router.close()
    await uninitialized_manager.close()

    # Verify MASRRuntime.create also initializes an uninitialized manager immediately.
    runtime_manager = ModelConfigManager(
        {"config_dir": str(catalog_dir), "environment": "development"}
    )
    assert runtime_manager.current_snapshot is None
    runtime = await MASRRuntime.create(
        settings,
        fixture_mode=True,
        model_config_manager=runtime_manager,
    )
    try:
        assert runtime_manager.catalog_hash is not None
        assert runtime.router.get_catalog_snapshot().source == "yaml"
        assert runtime.router.catalog_hash == runtime_manager.catalog_hash
        assert (
            runtime.router.get_catalog_snapshot()
            .models["deepseek-v3"]
            .cost_per_1k_tokens
            == 0.0019
        )
    finally:
        await runtime.close()
        await runtime_manager.close()


@pytest.mark.asyncio
async def test_cost_optimizer_load_models_excludes_disabled_providers_and_preserves_snapshot(
    tmp_path: Path,
    forbid_network: None,
) -> None:
    """CostOptimizer.load_models() filters disabled providers and never substitutes legacy models on error."""
    catalog_dir = _copy_catalog(tmp_path)
    dev_yaml = catalog_dir / "development.yaml"
    dev_text = dev_yaml.read_text(encoding="utf-8")
    # Disable the deepseek provider while leaving deepseek-v3 enabled.
    dev_yaml.write_text(
        dev_text.replace(
            "  deepseek:\n    enabled: true",
            "  deepseek:\n    enabled: false",
        ),
        encoding="utf-8",
    )

    manager = ModelConfigManager(
        {"config_dir": str(catalog_dir), "environment": "development"}
    )
    await manager.initialize()

    optimizer = CostOptimizer({}, model_config_manager=manager)
    assert "deepseek-v3" not in optimizer.models
    assert {"gemini-2.5-flash", "llama3.3:70b"} <= set(optimizer.models)

    assert await optimizer.load_models() is True
    assert "deepseek-v3" not in optimizer.models
    assert optimizer.catalog_hash == manager.catalog_hash
    valid_hash = optimizer.catalog_hash
    valid_models = dict(optimizer.models)

    # On load failure, preserve the existing valid YAML snapshot instead of swapping legacy models.
    failing_manager = ModelConfigManager(
        {"config_dir": str(tmp_path / "missing-dir"), "environment": "development"}
    )
    optimizer.model_config_manager = failing_manager
    assert await optimizer.load_models() is False
    assert optimizer.catalog_hash == valid_hash
    assert optimizer.models == valid_models

    # A fresh optimizer with a failing manager must not silently populate legacy models.
    fresh_optimizer = CostOptimizer({}, model_config_manager=failing_manager)
    assert await fresh_optimizer.load_models() is False
    assert fresh_optimizer.models == {}
    with pytest.raises(RuntimeError, match="Failed to load model catalog"):
        await fresh_optimizer.ensure_models_loaded()

    await manager.close()
    await failing_manager.close()


@pytest.mark.asyncio
async def test_empty_providers_with_declared_models_rejected(
    tmp_path: Path,
    forbid_network: None,
) -> None:
    """Empty providers: {} must fail schema validation whenever models are declared."""
    bogus_payload = {
        "version": "2.0.0",
        "providers": {},
        "models": {
            "bogus-model": {
                "provider": "nonexistent-provider",
                "tier": "standard",
                "enabled": True,
                "cost_per_1k_tokens": 0.001,
                "avg_latency_ms": 50,
                "context_window": 10000,
                "max_output_tokens": 1000,
                "quality_score": 0.8,
            }
        },
    }
    with pytest.raises(ValidationError, match="unknown provider"):
        ModelConfiguration.model_validate(bogus_payload)

    catalog_dir = tmp_path / "empty_providers"
    catalog_dir.mkdir()
    (catalog_dir / "base.yaml").write_text(
        (
            'version: "2.0.0"\n'
            "providers: {}\n"
            "models:\n"
            "  bogus-model:\n"
            '    provider: "nonexistent-provider"\n'
            '    tier: "standard"\n'
            "    enabled: true\n"
            "    cost_per_1k_tokens: 0.001\n"
            "    avg_latency_ms: 50\n"
            "    context_window: 10000\n"
            "    max_output_tokens: 1000\n"
            "    quality_score: 0.8\n"
        ),
        encoding="utf-8",
    )
    manager = ModelConfigManager(
        {"config_dir": str(catalog_dir), "environment": "development"}
    )
    with pytest.raises(ConfigurationReloadError, match="unknown provider"):
        await manager.initialize()
    assert manager.current_snapshot is None
    await manager.close()


@pytest.mark.asyncio
async def test_inflight_fallback_decision_uses_pinned_snapshot_hash(
    tmp_path: Path,
    forbid_network: None,
) -> None:
    """An in-flight route that fails after a concurrent reload must emit the pinned hash on fallback."""
    catalog_dir = _copy_catalog(tmp_path)
    manager = ModelConfigManager(
        {"config_dir": str(catalog_dir), "environment": "development"}
    )
    await manager.initialize()
    router = MASRouter(config={"enable_caching": False}, model_config_manager=manager)
    old_hash = router.catalog_hash
    old_routing_digest = router.get_catalog_snapshot().routing_sha256

    entered = asyncio.Event()
    release = asyncio.Event()

    async def failing_analyze(query: str, context: dict[str, Any] | None = None) -> Any:
        entered.set()
        await release.wait()
        raise RuntimeError("transient analyzer failure")

    router.complexity_analyzer.analyze = failing_analyze  # type: ignore[method-assign]
    task = asyncio.create_task(router.route("failing in-flight query"))
    await entered.wait()

    dev_yaml = catalog_dir / "development.yaml"
    dev_yaml.write_text(
        dev_yaml.read_text(encoding="utf-8").replace(
            "cost_per_1k_tokens: 0.002",
            "cost_per_1k_tokens: 0.0016",
        ),
        encoding="utf-8",
    )
    new_hash = await router.reload_configuration(manager)
    assert new_hash != old_hash

    release.set()
    fallback_decision = await task
    assert fallback_decision.fallback_strategy == "error_recovery"
    assert fallback_decision.catalog_hash == old_hash
    assert fallback_decision.routing_catalog_sha256 == old_routing_digest
    assert (
        fallback_decision.routing_catalog_sha256
        != router.get_catalog_snapshot().routing_sha256
    )
    assert fallback_decision.optimization_result.catalog_hash == old_hash

    await router.close()
    await manager.close()


@pytest.mark.asyncio
async def test_integration_service_detaches_listener_on_mid_init_failure(
    tmp_path: Path,
    forbid_network: None,
) -> None:
    """If initialize() fails after listener registration, the listener must be detached."""
    catalog_dir = _copy_catalog(tmp_path)
    manager = ModelConfigManager(
        {"config_dir": str(catalog_dir), "environment": "development"}
    )
    await manager.initialize()

    router = MASRouter(config={"enable_caching": False})
    router.reload_configuration = AsyncMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("router swap boom")
    )
    service = ConfigurationIntegrationService(
        {"create_default_components": False},
        model_config_manager=manager,
        masr_router=router,
    )

    with pytest.raises(RuntimeError, match="router swap boom"):
        await service.initialize()

    assert service._listener_registered is False
    assert service._on_configuration_change not in manager._change_listeners

    await router.close()
    await manager.close()
