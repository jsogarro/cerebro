"""Settings-backed construction for the multi-tier memory system."""

from __future__ import annotations

from typing import Any

from structlog import get_logger

from src.core.config import Settings
from src.core.memory_encryption import require_memory_key, resolve_memory_encryption_key

from .multi_tier_memory import MultiTierMemorySystem

logger = get_logger()


def build_memory_config(
    config: Settings,
    *,
    encryption_key: str | None = None,
    require_encryption: bool = False,
) -> dict[str, Any]:
    """Translate ``Settings`` directly into ``MultiTierMemorySystem`` config."""
    resolved_key = (
        encryption_key
        if encryption_key is not None
        else resolve_memory_encryption_key(config)
    )
    return {
        "enable_cross_tier": config.MEMORY_ENABLE_CROSS_TIER,
        "max_recall_items": config.MEMORY_MAX_RECALL_ITEMS,
        "consolidation_interval": config.MEMORY_CONSOLIDATION_INTERVAL,
        "working_memory": {
            "enabled": config.WORKING_MEMORY_ENABLED,
            "redis_url": config.REDIS_URL,
            "default_ttl": config.WORKING_MEMORY_DEFAULT_TTL,
            "conversation_ttl": config.WORKING_MEMORY_CONVERSATION_TTL,
            "max_messages_in_context": config.WORKING_MEMORY_MAX_MESSAGES_IN_CONTEXT,
            "max_memory_mb": config.WORKING_MEMORY_MAX_MEMORY_MB,
            "cleanup_interval": config.WORKING_MEMORY_CLEANUP_INTERVAL,
            "encryption_key": resolved_key or None,
            "require_encryption": require_encryption,
        },
        "episodic_memory": {
            "enabled": config.EPISODIC_MEMORY_ENABLED,
            "database_url": config.DATABASE_URL,
            "retention_days": config.EPISODIC_MEMORY_RETENTION_DAYS,
            "max_session_duration_hours": config.EPISODIC_MEMORY_MAX_SESSION_DURATION_HOURS,
            "encryption_key": resolved_key or None,
            "require_encryption": require_encryption,
        },
        "semantic_memory": {
            "enabled": config.SEMANTIC_MEMORY_ENABLED,
            "vector_db_url": config.SEMANTIC_MEMORY_VECTOR_DB_URL,
            "collection_name": config.SEMANTIC_MEMORY_COLLECTION_NAME,
            "embedding_model": config.SEMANTIC_MEMORY_EMBEDDING_MODEL,
            "embedding_dimension": config.SEMANTIC_MEMORY_EMBEDDING_DIMENSION,
        },
        "procedural_memory": {
            "enabled": config.PROCEDURAL_MEMORY_ENABLED,
            "storage_path": config.PROCEDURAL_MEMORY_STORAGE_PATH,
            "min_confidence": config.PROCEDURAL_MEMORY_MIN_CONFIDENCE,
            "min_usage_promotion": config.PROCEDURAL_MEMORY_MIN_USAGE_PROMOTION,
        },
    }


def create_memory_system(
    config: Settings,
    *,
    require_encryption: bool | None = None,
) -> MultiTierMemorySystem | None:
    """Build ``MultiTierMemorySystem`` from ``Settings``, failing closed on cipher."""
    any_enabled = (
        config.WORKING_MEMORY_ENABLED
        or config.EPISODIC_MEMORY_ENABLED
        or config.SEMANTIC_MEMORY_ENABLED
        or config.PROCEDURAL_MEMORY_ENABLED
    )
    if not any_enabled:
        return None

    cipher = require_memory_key(config, require_encryption=require_encryption)
    must_encrypt = (
        require_encryption
        if require_encryption is not None
        else config.ENVIRONMENT not in {"development", "test"}
    )
    if cipher is None:
        logger.warning(
            "memory_encryption_key_missing_in_development",
            environment=config.ENVIRONMENT,
        )

    memory_config = build_memory_config(
        config,
        encryption_key=resolve_memory_encryption_key(config),
        require_encryption=must_encrypt,
    )
    return MultiTierMemorySystem(memory_config)


__all__ = ["build_memory_config", "create_memory_system"]
