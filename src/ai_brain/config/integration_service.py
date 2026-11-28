"""
Configuration Integration Service

Provides integration between the YAML model catalog (`configs/models`) and the
Cerebro AI Brain components (`ModelConfigManager`, `MASRouter`, `CostOptimizer`,
and optional `ModelRouter`). Coordinates startup loading, deterministic catalog
hashing, atomic runtime reloads, and clean resource shutdown with zero provider
network calls during load or reload.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
import yaml  # type: ignore[import-untyped]
from structlog import get_logger

from ...utils.async_helpers import BackgroundTaskTracker
from ..providers.model_router import ModelRouter
from ..router.cost_optimizer import CostOptimizer
from ..router.masr import MASRouter
from .model_config_manager import (
    ConfigurationChangeEvent,
    ModelCatalogSnapshot,
    ModelConfigManager,
)
from .model_schemas import ModelConfiguration, ModelSpecification, ProviderConfiguration

logger = get_logger()


class ConfigurationIntegrationService:
    """
    Integrates YAML model catalog management across AI Brain components.

    Responsibilities:
    - Initialize ModelConfigManager and synchronize configuration-dependent components
    - Propagate atomic catalog reloads into MASRouter.reload_configuration(...)
    - Drain background tasks and close owned components cleanly on shutdown
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        model_config_manager: ModelConfigManager | None = None,
        masr_router: MASRouter | None = None,
        cost_optimizer: CostOptimizer | None = None,
        model_router: ModelRouter | None = None,
    ):
        """Initialize configuration integration service."""
        self.config = dict(config or {})

        # Core components (caller-injected instances remain caller-owned)
        self.model_config_manager: ModelConfigManager | None = model_config_manager
        self.masr_router: MASRouter | None = masr_router
        self.cost_optimizer: CostOptimizer | None = cost_optimizer
        self.model_router: ModelRouter | None = model_router

        self._owns_model_config_manager = model_config_manager is None
        self._owns_masr_router = False
        self._owns_cost_optimizer = False
        self._owns_model_router = False
        self._create_default_components = bool(
            self.config.get("create_default_components", True)
        )

        # Background tasks (drained on close/shutdown)
        self._bg_tasks = BackgroundTaskTracker()

        # Component registry
        self._components: dict[str, Any] = {}
        self._configuration_dependent_components: set[str] = set()
        self._owned_components: set[str] = set()
        self._listener_registered = False

        # Status tracking
        self.initialized = False
        self.closed = False
        self.last_update: datetime | None = None
        self.update_count = 0

    @property
    def catalog_hash(self) -> str | None:
        """Return the active YAML catalog SHA-256 hash."""
        if self.model_config_manager is None:
            return None
        return self.model_config_manager.catalog_hash

    async def initialize(self) -> None:
        """Initialize the model catalog manager and synchronize dependent components."""

        logger.info("Initializing configuration integration service...")

        try:
            if self.model_config_manager is None:
                manager_cfg = dict(self.config.get("model_config_manager", {}))
                manager_cfg.setdefault("enable_hot_reload", False)
                self.model_config_manager = ModelConfigManager(manager_cfg)
                self._owns_model_config_manager = True

            if self.model_config_manager.current_snapshot is None:
                await self.model_config_manager.initialize()

            self._components["model_config_manager"] = self.model_config_manager
            if self._owns_model_config_manager:
                self._owned_components.add("model_config_manager")

            snapshot = await self.model_config_manager.get_snapshot()

            # Register async listener so reload_configuration() awaits updates
            # directly instead of leaking unawaited background tasks.
            self.model_config_manager.add_change_listener(self._on_configuration_change)
            self._listener_registered = True

            if self.masr_router is None and self._create_default_components:
                masr_config = dict(self.config.get("masr", {}))
                self.masr_router = MASRouter(
                    config=masr_config,
                    model_config_manager=self.model_config_manager,
                )
                self._owns_masr_router = True

            if self.masr_router is not None:
                self.masr_router.model_config_manager = self.model_config_manager
                self.masr_router.cost_optimizer.model_config_manager = (
                    self.model_config_manager
                )
                await self.masr_router.reload_configuration(snapshot)
                self._components["masr_router"] = self.masr_router
                self._configuration_dependent_components.add("masr_router")
                if self._owns_masr_router:
                    self._owned_components.add("masr_router")

            if self.cost_optimizer is None and self._create_default_components:
                if self.masr_router is not None:
                    self.cost_optimizer = self.masr_router.cost_optimizer
                    self._owns_cost_optimizer = False
                else:
                    cost_config = dict(self.config.get("cost_optimizer", {}))
                    self.cost_optimizer = CostOptimizer(
                        cost_config,
                        model_config_manager=self.model_config_manager,
                    )
                    self._owns_cost_optimizer = True

            if self.cost_optimizer is not None:
                self._components["cost_optimizer"] = self.cost_optimizer
                self._configuration_dependent_components.add("cost_optimizer")
                if self._owns_cost_optimizer:
                    self._owned_components.add("cost_optimizer")

            if self.model_router is None and self._create_default_components:
                router_config = dict(self.config.get("model_router", {}))
                self.model_router = ModelRouter(router_config)
                self._owns_model_router = True

            if self.model_router is not None:
                self._components["model_router"] = self.model_router
                self._configuration_dependent_components.add("model_router")
                if self._owns_model_router:
                    self._owned_components.add("model_router")

            self.initialized = True
            self.closed = False
            self.last_update = datetime.now(UTC)

            logger.info(
                "Configuration integration service initialized successfully",
                catalog_hash=snapshot.catalog_hash,
            )

        except BaseException as e:
            if self._listener_registered and self.model_config_manager is not None:
                self.model_config_manager.remove_change_listener(
                    self._on_configuration_change
                )
                self._listener_registered = False
            if isinstance(e, Exception):
                logger.error(
                    f"Failed to initialize configuration integration service: {e}"
                )
            raise

    async def reload_configuration(self) -> ModelCatalogSnapshot:
        """Atomically reload the YAML catalog and swap connected router snapshots."""
        if self.model_config_manager is None:
            raise RuntimeError("Configuration manager not initialized")

        snapshot = await self.model_config_manager.reload_configuration()
        # Ensure connected router reflects the active snapshot even when the
        # YAML contents hashed identically to the previous load.
        if (
            self.masr_router is not None
            and self.masr_router.catalog_hash != snapshot.catalog_hash
        ):
            await self.masr_router.reload_configuration(snapshot)
        return snapshot

    async def _on_configuration_change(self, event: ConfigurationChangeEvent) -> None:
        """Handle configuration change events."""

        logger.info(f"Configuration change detected: {event.change_type}")

        await self._update_components(event)

        self.update_count += 1
        self.last_update = datetime.now(UTC)

        logger.info("Configuration update completed successfully")

    async def _update_components(self, event: ConfigurationChangeEvent) -> None:
        """Update components after configuration change."""

        if (
            self.masr_router
            and "masr_router" in self._configuration_dependent_components
        ):
            await self._update_masr_router(event)

        if (
            self.cost_optimizer
            and "cost_optimizer" in self._configuration_dependent_components
            and (
                self.masr_router is None
                or self.cost_optimizer is not self.masr_router.cost_optimizer
            )
        ):
            await self._update_cost_optimizer(event)

        if (
            self.model_router
            and "model_router" in self._configuration_dependent_components
        ):
            await self._update_model_router(event)

    async def _update_masr_router(self, event: ConfigurationChangeEvent) -> None:
        """Update MASR router with new configuration via atomic swap."""

        try:
            if self.masr_router is not None:
                latest_snapshot = (
                    self.model_config_manager.current_snapshot
                    if self.model_config_manager is not None
                    else None
                )
                target = (
                    latest_snapshot
                    if isinstance(latest_snapshot, ModelCatalogSnapshot)
                    else event.snapshot or event.new_config or self.model_config_manager
                )
                await self.masr_router.reload_configuration(target)
        except Exception as e:
            logger.error(f"Failed to update MASR router: {e}")

    async def _update_cost_optimizer(self, event: ConfigurationChangeEvent) -> None:
        """Update standalone cost optimizer with new model specifications."""

        try:
            if self.cost_optimizer is not None:
                if event.snapshot is not None:
                    snapshot = self.cost_optimizer.build_snapshot_from_config(
                        event.snapshot.config,
                        catalog_hash=event.snapshot.catalog_hash,
                    )
                    self.cost_optimizer.apply_snapshot(snapshot)
                elif hasattr(self.cost_optimizer, "reload_models"):
                    await self.cost_optimizer.reload_models()
        except Exception as e:
            logger.error(f"Failed to update cost optimizer: {e}")

    async def _update_model_router(self, event: ConfigurationChangeEvent) -> None:
        """Update model router with new provider configurations."""

        try:
            if self.model_router and hasattr(self.model_router, "reload_providers"):
                await self.model_router.reload_providers()
            else:
                logger.debug(
                    "Model router has no reload_providers hook; skipping provider reload"
                )
        except Exception as e:
            logger.error(f"Failed to update model router: {e}")

    async def get_current_configuration(self) -> ModelConfiguration:
        """Get the current model configuration."""

        if not self.model_config_manager:
            raise RuntimeError("Configuration manager not initialized")

        return await self.model_config_manager.get_configuration()

    async def get_enabled_models(self) -> dict[str, ModelSpecification]:
        """Get all currently enabled models."""

        if not self.model_config_manager:
            raise RuntimeError("Configuration manager not initialized")

        return await self.model_config_manager.get_enabled_models()

    async def get_enabled_providers(self) -> dict[str, ProviderConfiguration]:
        """Get all currently enabled providers."""

        if not self.model_config_manager:
            raise RuntimeError("Configuration manager not initialized")

        return await self.model_config_manager.get_enabled_providers()

    async def validate_system_configuration(
        self, *, probe_providers: bool = False
    ) -> dict[str, Any]:
        """Validate the active catalog configuration without live probes by default."""

        validation_results: dict[str, Any] = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "component_status": {},
            "catalog_hash": self.catalog_hash,
        }

        try:
            config = await self.get_current_configuration()

            enabled_models = config.get_enabled_models()
            enabled_providers = config.get_enabled_providers()

            errors_list: list[str] = validation_results["errors"]
            warnings_list: list[str] = validation_results["warnings"]
            component_status_dict: dict[str, Any] = validation_results[
                "component_status"
            ]

            for model_name, model_spec in enabled_models.items():
                if model_spec.provider not in enabled_providers:
                    errors_list.append(
                        f"Model '{model_name}' references disabled provider '{model_spec.provider}'"
                    )
                    validation_results["valid"] = False

            if probe_providers:
                for provider_name, provider_config in enabled_providers.items():
                    component_status = await self._validate_provider_connectivity(
                        provider_name, provider_config
                    )
                    component_status_dict[provider_name] = component_status

                    if not component_status["reachable"]:
                        warnings_list.append(
                            f"Provider '{provider_name}' is not reachable"
                        )

            for component_name, component in self._components.items():
                if hasattr(component, "health_check"):
                    try:
                        health = await component.health_check()
                        component_status_dict[component_name] = {
                            "healthy": getattr(health, "healthy", True),
                            "status": "ok",
                        }
                    except Exception as e:
                        component_status_dict[component_name] = {
                            "healthy": False,
                            "error": str(e),
                        }
                        warnings_list.append(
                            f"Component '{component_name}' health check failed: {e}"
                        )

        except (RuntimeError, OSError, ValueError, yaml.YAMLError) as e:
            validation_results["valid"] = False
            error_list_temp: list[str] = validation_results.get("errors", [])
            error_list_temp.append(f"Configuration validation failed: {e}")

        return validation_results

    async def _validate_provider_connectivity(
        self, provider_name: str, provider_config: ProviderConfiguration
    ) -> dict[str, Any]:
        """Validate that a provider is reachable (opt-in only, never called on reload)."""

        try:
            health_endpoint = provider_config.health_check_endpoint
            if health_endpoint:
                full_url = f"{provider_config.api_endpoint.rstrip('/')}/{health_endpoint.lstrip('/')}"
            else:
                full_url = provider_config.api_endpoint

            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(full_url)

                return {
                    "reachable": response.status_code < 500,
                    "status_code": response.status_code,
                    "response_time_ms": 0,
                }

        except (httpx.HTTPError, httpx.InvalidURL) as e:
            return {"reachable": False, "error": str(e), "status_code": None}

    async def get_integration_stats(self) -> dict[str, Any]:
        """Get integration service statistics."""

        stats: dict[str, Any] = {
            "service": {
                "initialized": self.initialized,
                "catalog_hash": self.catalog_hash,
                "last_update": (
                    self.last_update.isoformat() if self.last_update else None
                ),
                "update_count": self.update_count,
                "components_count": len(self._components),
                "config_dependent_components": len(
                    self._configuration_dependent_components
                ),
            }
        }

        for component_name, component in self._components.items():
            if hasattr(component, "get_stats") or hasattr(
                component, "get_configuration_stats"
            ):
                try:
                    if hasattr(component, "get_configuration_stats"):
                        component_stats = await component.get_configuration_stats()
                    else:
                        component_stats = await component.get_stats()

                    stats[component_name] = component_stats
                except Exception as e:
                    stats[component_name] = {"error": str(e)}

        return stats

    async def shutdown(self) -> None:
        """Alias for :meth:`close`."""
        await self.close()

    async def close(self) -> None:
        """Close owned components, detach listeners, and cancel/drain background tasks."""

        if self.closed:
            return
        self.closed = True
        self.initialized = False

        logger.info("Closing configuration integration service...")

        if self.model_config_manager is not None and self._listener_registered:
            self.model_config_manager.remove_change_listener(
                self._on_configuration_change
            )
            self._listener_registered = False

        await self._bg_tasks.aclose()

        for component_name in list(self._owned_components):
            component = self._components.get(component_name)
            if component is not None and hasattr(component, "close"):
                try:
                    await component.close()
                    logger.debug(f"Closed component: {component_name}")
                except Exception as e:
                    logger.error(f"Failed to close component {component_name}: {e}")

        self._owned_components.clear()
        self._components.clear()
        self._configuration_dependent_components.clear()

        logger.info("Configuration integration service closed")


# Global integration service instance
_integration_service: ConfigurationIntegrationService | None = None


async def get_integration_service(
    config: dict[str, Any] | None = None,
) -> ConfigurationIntegrationService:
    """Get or create global configuration integration service."""

    global _integration_service

    if not _integration_service:
        if not config:
            raise ValueError("Configuration required for first initialization")

        _integration_service = ConfigurationIntegrationService(config)
        await _integration_service.initialize()

    return _integration_service


async def get_model_config_manager() -> ModelConfigManager:
    """Get the model configuration manager from integration service."""

    service = await get_integration_service()

    if not service.model_config_manager:
        raise RuntimeError("Model configuration manager not available")

    return service.model_config_manager


__all__ = [
    "ConfigurationIntegrationService",
    "get_integration_service",
    "get_model_config_manager",
]
