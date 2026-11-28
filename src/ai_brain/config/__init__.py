"""
Model Configuration Management Package

Provides dynamic configuration management for Cerebro's foundation models,
replacing hard-coded model specifications with flexible YAML-based configuration.

Key Components:
- ModelConfigManager: Central configuration loader and manager
- Model Schemas: Pydantic validation schemas for configurations
- Hot-reload capabilities for runtime configuration updates
- Environment-specific configuration support
"""

from .model_config_manager import (
    DEFAULT_MODEL_CONFIG_DIR,
    ConfigurationReloadError,
    ModelCatalogSnapshot,
    ModelConfigManager,
    compute_catalog_hash,
)
from .model_schemas import (
    ConfigurationMetadata,
    ModelCapability,
    ModelConfiguration,
    ModelSpecification,
    ProviderConfiguration,
    RoutingConfiguration,
)

__all__ = [
    "DEFAULT_MODEL_CONFIG_DIR",
    "ConfigurationMetadata",
    "ConfigurationReloadError",
    "ModelCapability",
    "ModelCatalogSnapshot",
    "ModelConfigManager",
    "ModelConfiguration",
    "ModelSpecification",
    "ProviderConfiguration",
    "RoutingConfiguration",
    "compute_catalog_hash",
]
