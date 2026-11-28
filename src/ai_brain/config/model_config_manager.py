"""
Model Configuration Manager

Central manager for loading, validating, and managing model configurations.
Supports environment-specific overrides, deterministic catalog hashing, and
atomic runtime configuration reloads without provider network calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError
from structlog import get_logger

logger = get_logger()

from .model_schemas import (  # noqa: E402
    ModelCapability,
    ModelConfiguration,
    ModelSpecification,
    ModelTier,
    ProviderConfiguration,
)

DEFAULT_MODEL_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "models"
_POSIX_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?:(:?)-([^}]*))?\}")


class ConfigurationReloadError(ValueError):
    """Raised when an atomic YAML model catalog reload is rejected."""


def compute_catalog_hash(config: ModelConfiguration) -> str:
    """Compute a deterministic 64-hex SHA-256 hash of a validated model catalog."""
    payload = config.model_dump(mode="json")
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _expand_env_vars(content: str) -> str:
    """Expand ``${VAR:-default}``, ``${VAR-default}``, and standard env vars."""

    def _replace(match: re.Match[str]) -> str:
        var_name, colon, default = match.group(1), match.group(2), match.group(3)
        value = os.environ.get(var_name)
        if default is not None:
            if colon == ":":
                return value if value else default
            return value if value is not None else default
        return value if value is not None else match.group(0)

    expanded = _POSIX_ENV_PATTERN.sub(_replace, content)
    return os.path.expandvars(expanded)


@dataclass(frozen=True)
class ModelCatalogSnapshot:
    """Immutable validated model catalog snapshot with its deterministic hash."""

    config: ModelConfiguration
    catalog_hash: str
    environment: str
    loaded_at: datetime


class ConfigurationChangeEvent:
    def __init__(
        self,
        change_type: str,
        config_path: str,
        old_config: ModelConfiguration | None = None,
        new_config: ModelConfiguration | None = None,
        old_hash: str | None = None,
        new_hash: str | None = None,
        snapshot: ModelCatalogSnapshot | None = None,
    ):
        self.change_type = change_type  # created, modified, deleted
        self.config_path = config_path
        self.old_config = old_config
        self.new_config = new_config
        self.old_hash = old_hash
        self.new_hash = new_hash
        self.snapshot = snapshot
        self.timestamp = datetime.now(UTC)


ConfigChangeListener = Callable[[ConfigurationChangeEvent], Awaitable[None] | None]


class ModelConfigManager:
    """
    Central manager for model configurations.

    Provides thread-safe access to immutable model catalog snapshots with
    deterministic SHA-256 hashing, schema validation, and atomic reload.
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize model configuration manager."""
        self.config = dict(config)

        raw_dir = self.config.get("config_dir")
        self.config_dir = (
            Path(raw_dir) if raw_dir is not None else DEFAULT_MODEL_CONFIG_DIR
        )
        self.base_config_path = self.config_dir / "base.yaml"
        self.environment = str(self.config.get("environment", "development"))
        self.env_config_path = self.config_dir / f"{self.environment}.yaml"
        self.enable_hot_reload = bool(self.config.get("enable_hot_reload", False))

        # Current configuration snapshot (swapped atomically under _lock)
        self._lock = threading.RLock()
        self._reload_lock = asyncio.Lock()
        self._current_snapshot: ModelCatalogSnapshot | None = None
        self._current_config: ModelConfiguration | None = None
        self._config_timestamp: datetime | None = None

        # Change notifications
        self._change_listeners: list[ConfigChangeListener] = []

        # Performance tracking
        self.load_count = 0
        self.error_count = 0

    @property
    def current_snapshot(self) -> ModelCatalogSnapshot | None:
        """Return the currently active immutable catalog snapshot without I/O."""
        with self._lock:
            return self._current_snapshot

    @property
    def current_config(self) -> ModelConfiguration | None:
        """Return the currently active validated configuration without I/O."""
        with self._lock:
            return self._current_config

    @property
    def catalog_hash(self) -> str | None:
        """Return the SHA-256 hash of the active catalog snapshot."""
        with self._lock:
            return (
                self._current_snapshot.catalog_hash
                if self._current_snapshot is not None
                else None
            )

    async def initialize(self) -> None:
        """Initialize the configuration manager from YAML files (no network calls)."""

        logger.info("Initializing model configuration manager...")

        await self.load_configuration()

        snapshot = self.current_snapshot
        if snapshot is not None:
            logger.info(
                "Model configuration manager initialized",
                model_count=len(snapshot.config.models),
                catalog_hash=snapshot.catalog_hash,
                environment=self.environment,
            )

    async def _build_validated_snapshot(self) -> ModelCatalogSnapshot:
        """Read, merge, validate, and hash YAML configuration without mutating state."""
        base_config = await self._load_yaml_file(self.base_config_path)

        env_config: dict[str, Any] = {}
        if self.env_config_path.exists():
            env_config = await self._load_yaml_file(self.env_config_path)

        merged_config = self._merge_configurations(base_config, env_config)
        validated_config = ModelConfiguration(**merged_config)

        enabled_models = validated_config.get_enabled_models()
        if not enabled_models:
            raise ValueError("Model catalog must enable at least one model")

        enabled_providers = validated_config.get_enabled_providers()
        routable_models = [
            name
            for name, spec in enabled_models.items()
            if spec.provider in enabled_providers
        ]
        if not routable_models:
            raise ValueError(
                "Model catalog must have at least one enabled model on an enabled provider"
            )

        catalog_hash = compute_catalog_hash(validated_config)
        return ModelCatalogSnapshot(
            config=validated_config,
            catalog_hash=catalog_hash,
            environment=self.environment,
            loaded_at=datetime.now(UTC),
        )

    async def reload_configuration(self) -> ModelCatalogSnapshot:
        """Atomically reload and validate YAML catalog; reject invalid configs cleanly.

        On any I/O, YAML syntax, or schema validation failure, the previously
        active snapshot and ``catalog_hash`` remain completely untouched and
        ``ConfigurationReloadError`` is raised.
        """
        async with self._reload_lock:
            try:
                new_snapshot = await self._build_validated_snapshot()
            except (
                OSError,
                ValueError,
                TypeError,
                ValidationError,
                yaml.YAMLError,
            ) as exc:
                self.error_count += 1
                logger.error(
                    "Model catalog reload rejected; preserving active catalog",
                    error=str(exc),
                    active_catalog_hash=self.catalog_hash,
                )
                raise ConfigurationReloadError(
                    f"Failed to reload model configuration: {exc}"
                ) from exc

            with self._lock:
                old_snapshot = self._current_snapshot
                self._current_snapshot = new_snapshot
                self._current_config = new_snapshot.config
                self._config_timestamp = new_snapshot.loaded_at
                self.load_count += 1

        # Release _reload_lock before invoking external change listeners to
        # avoid re-entrant / AB-BA lock inversion with downstream routers.
        old_hash = old_snapshot.catalog_hash if old_snapshot is not None else None
        with self._lock:
            is_latest = self._current_snapshot is new_snapshot
        if old_hash != new_snapshot.catalog_hash and is_latest:
            await self._notify_change_listeners(
                "created" if old_snapshot is None else "modified",
                old_snapshot.config if old_snapshot is not None else None,
                new_snapshot.config,
                old_hash=old_hash,
                new_hash=new_snapshot.catalog_hash,
                snapshot=new_snapshot,
            )

        logger.info(
            "Model configuration loaded successfully",
            catalog_hash=new_snapshot.catalog_hash,
        )
        return new_snapshot

    async def load_configuration(self) -> ModelConfiguration:
        """Load and validate configuration from files.

        Raises on initial load failure. If a previously valid configuration is
        already active, preserves it on failure and logs a warning. Use
        :meth:`reload_configuration` when callers require an explicit error on
        rejected reloads.
        """
        try:
            snapshot = await self.reload_configuration()
            return snapshot.config
        except ConfigurationReloadError:
            if self._current_config is not None:
                logger.warning("Using previous configuration due to load failure")
                return self._current_config
            raise

    async def get_snapshot(self) -> ModelCatalogSnapshot:
        """Return the active immutable catalog snapshot, loading if needed."""
        snapshot = self.current_snapshot
        if snapshot is None:
            snapshot = await self.reload_configuration()
        return snapshot

    async def get_configuration(self) -> ModelConfiguration:
        """Get current model configuration."""

        if self._current_config is None:
            await self.load_configuration()

        if self._current_config is None:
            raise RuntimeError("Failed to load configuration")

        return self._current_config

    async def get_model_specification(
        self, model_name: str
    ) -> ModelSpecification | None:
        """Get specification for a specific model."""

        config = await self.get_configuration()
        return config.models.get(model_name)

    async def get_provider_configuration(
        self, provider_name: str
    ) -> ProviderConfiguration | None:
        """Get configuration for a specific provider."""

        config = await self.get_configuration()
        return config.providers.get(provider_name)

    async def get_models_for_provider(
        self, provider_name: str
    ) -> dict[str, ModelSpecification]:
        """Get all models for a specific provider."""

        config = await self.get_configuration()
        return config.get_models_for_provider(provider_name)

    async def get_models_by_capability(
        self, capability: ModelCapability
    ) -> dict[str, ModelSpecification]:
        """Get all models that support a capability."""

        config = await self.get_configuration()
        return config.get_models_by_capability(capability)

    async def get_models_by_tier(
        self, tier: ModelTier
    ) -> dict[str, ModelSpecification]:
        """Get all models in a specific tier."""

        config = await self.get_configuration()
        return config.get_models_by_tier(tier)

    async def get_enabled_models(self) -> dict[str, ModelSpecification]:
        config = await self.get_configuration()
        return config.get_enabled_models()

    async def get_enabled_providers(self) -> dict[str, ProviderConfiguration]:
        config = await self.get_configuration()
        return config.get_enabled_providers()

    def add_change_listener(self, listener: ConfigChangeListener) -> None:
        """Add a listener for configuration changes."""
        if listener not in self._change_listeners:
            self._change_listeners.append(listener)

    def remove_change_listener(self, listener: ConfigChangeListener) -> None:
        """Remove a configuration change listener."""
        if listener in self._change_listeners:
            self._change_listeners.remove(listener)

    async def validate_configuration(self, config_path: Path | None = None) -> bool:
        """Validate configuration file without loading it."""

        try:
            config_path = config_path or self.base_config_path
            config_data = await self._load_yaml_file(config_path)

            ModelConfiguration(**config_data)
            return True

        except (OSError, TypeError, ValueError, ValidationError, yaml.YAMLError) as e:
            logger.error(f"Configuration validation failed: {e}")
            return False

    async def get_configuration_stats(self) -> dict[str, Any]:
        """Get configuration manager statistics."""

        snapshot = await self.get_snapshot()
        config = snapshot.config

        stats: dict[str, Any] = {
            "config_manager": {
                "load_count": self.load_count,
                "error_count": self.error_count,
                "catalog_hash": snapshot.catalog_hash,
                "last_loaded": (
                    self._config_timestamp.isoformat()
                    if self._config_timestamp
                    else None
                ),
            },
            "configuration": {
                "total_models": len(config.models),
                "enabled_models": len(config.get_enabled_models()),
                "total_providers": len(config.providers),
                "enabled_providers": len(config.get_enabled_providers()),
                "environment": self.environment,
                "version": config.version,
                "catalog_hash": snapshot.catalog_hash,
            },
            "models_by_tier": {
                tier.value: len(config.get_models_by_tier(tier)) for tier in ModelTier
            },
            "models_by_provider": {
                provider: len(models)
                for provider, models in {
                    name: config.get_models_for_provider(name)
                    for name in config.providers
                }.items()
            },
        }
        return stats

    async def _load_yaml_file(self, path: Path) -> dict[str, Any]:
        """Load YAML file asynchronously."""

        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        content = await asyncio.get_running_loop().run_in_executor(
            None, path.read_text, "utf-8"
        )

        content_with_env = _expand_env_vars(content)

        config_data = yaml.safe_load(content_with_env)

        if not config_data:
            raise ValueError(f"Empty or invalid YAML configuration: {path}")

        if not isinstance(config_data, dict):
            raise ValueError(
                f"YAML configuration must be a dictionary, got {type(config_data).__name__}: {path}"
            )

        return config_data

    def _merge_configurations(
        self, base_config: dict[str, Any], override_config: dict[str, Any]
    ) -> dict[str, Any]:
        """Merge base configuration with environment overrides."""

        def deep_merge(
            base: dict[str, Any], override: dict[str, Any]
        ) -> dict[str, Any]:
            result = base.copy()

            for key, value in override.items():
                if (
                    key in result
                    and isinstance(result[key], dict)
                    and isinstance(value, dict)
                ):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value

            return result

        if not override_config:
            return base_config

        if override_config.get("extends"):
            logger.info(f"Merging {override_config.get('extends')} with overrides")

        merged = deep_merge(base_config, override_config)

        logger.debug(f"Base providers: {list(base_config.get('providers', {}).keys())}")
        logger.debug(
            f"Override providers: {list(override_config.get('providers', {}).keys())}"
        )
        logger.debug(f"Merged providers: {list(merged.get('providers', {}).keys())}")

        return merged

    async def _notify_change_listeners(
        self,
        change_type: str,
        old_config: ModelConfiguration | None,
        new_config: ModelConfiguration | None,
        *,
        old_hash: str | None = None,
        new_hash: str | None = None,
        snapshot: ModelCatalogSnapshot | None = None,
    ) -> None:
        """Notify all change listeners of configuration updates."""

        event = ConfigurationChangeEvent(
            change_type=change_type,
            config_path=str(self.base_config_path),
            old_config=old_config,
            new_config=new_config,
            old_hash=old_hash,
            new_hash=new_hash,
            snapshot=snapshot,
        )

        for listener in list(self._change_listeners):
            try:
                result = listener(event)
                if result is not None and asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.error(f"Configuration change listener failed: {e}")

    async def close(self) -> None:
        """Close the configuration manager and cleanup resources."""
        self._change_listeners.clear()
        logger.info("Model configuration manager closed")


class ConfigurationCache:
    """Cache for frequently accessed configuration data."""

    def __init__(self, ttl_seconds: int = 300):
        self.ttl_seconds = ttl_seconds
        self._cache: dict[str, Any] = {}
        self._timestamps: dict[str, datetime] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> Any | None:
        """Get cached value if not expired."""

        with self._lock:
            if key in self._cache:
                timestamp = self._timestamps.get(key)
                if (
                    timestamp
                    and (datetime.now() - timestamp).total_seconds() < self.ttl_seconds
                ):
                    return self._cache[key]
                else:
                    del self._cache[key]
                    del self._timestamps[key]

        return None

    def set(self, key: str, value: Any) -> None:
        """Cache a value with timestamp."""

        with self._lock:
            self._cache[key] = value
            self._timestamps[key] = datetime.now()

    def invalidate(self, key: str | None = None) -> None:
        """Invalidate cache entry or entire cache."""

        with self._lock:
            if key:
                self._cache.pop(key, None)
                self._timestamps.pop(key, None)
            else:
                self._cache.clear()
                self._timestamps.clear()


# Global configuration manager instance
_config_manager: ModelConfigManager | None = None


async def get_model_config_manager(
    config: dict[str, Any] | None = None,
) -> ModelConfigManager:
    """Get or create global model configuration manager."""

    global _config_manager

    if not _config_manager:
        if not config:
            raise ValueError("Configuration required for first initialization")

        _config_manager = ModelConfigManager(config)
        await _config_manager.initialize()

    return _config_manager


async def get_model_specification(model_name: str) -> ModelSpecification | None:
    """Get model specification by name."""

    manager = await get_model_config_manager()
    return await manager.get_model_specification(model_name)


async def get_provider_configuration(
    provider_name: str,
) -> ProviderConfiguration | None:
    """Get provider configuration by name."""

    manager = await get_model_config_manager()
    return await manager.get_provider_configuration(provider_name)


async def get_enabled_models() -> dict[str, ModelSpecification]:
    manager = await get_model_config_manager()
    return await manager.get_enabled_models()


async def get_models_by_capability(
    capability: ModelCapability,
) -> dict[str, ModelSpecification]:
    """Get models supporting a specific capability."""

    manager = await get_model_config_manager()
    return await manager.get_models_by_capability(capability)


__all__ = [
    "DEFAULT_MODEL_CONFIG_DIR",
    "ConfigurationCache",
    "ConfigurationChangeEvent",
    "ConfigurationReloadError",
    "ModelCatalogSnapshot",
    "ModelConfigManager",
    "compute_catalog_hash",
    "get_enabled_models",
    "get_model_config_manager",
    "get_model_specification",
    "get_models_by_capability",
    "get_provider_configuration",
]
