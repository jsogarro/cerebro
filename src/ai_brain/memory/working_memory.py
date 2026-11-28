"""
Working Memory Manager

Manages short-term memory for active conversations, current context,
and temporary state. Uses Redis for fast access with TTL-based expiration.

Working memory stores:
- Current conversation context
- Active agent states
- Temporary variables and computation results
- Session-specific information
- Real-time interaction data
"""

import asyncio
import inspect
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any

from structlog import get_logger

from src.ai_brain.memory.qdrant_http import MemoryStoreUnavailableError
from src.core.memory_encryption import MemoryEncryption, MemoryEncryptionUnavailable
from src.core.telemetry import count_tokens, telemetry_enabled
from src.utils.async_helpers import BackgroundTaskTracker
from src.utils.serialization import deserialize_from_cache, serialize_for_cache

try:
    import redis.asyncio as redis_module
    from redis.asyncio import Redis as RedisType
    from redis.asyncio import RedisError

    REDIS_AVAILABLE = True
except ImportError:
    redis_module = None  # type: ignore[assignment]
    RedisType = type(None)  # type: ignore[assignment, misc]
    RedisError = OSError  # type: ignore[assignment, misc]
    REDIS_AVAILABLE = False

logger = get_logger()


@dataclass
class WorkingMemoryItem:
    """Individual item stored in working memory."""

    key: str
    value: Any
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: datetime | None = None
    access_count: int = 0
    last_accessed: datetime = field(default_factory=datetime.now)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationContext:
    """Conversation context stored in working memory."""

    session_id: str
    organization_id: str | None = None
    user_id: str | None = None
    agent_id: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    current_task: str | None = None
    context_variables: dict[str, Any] = field(default_factory=dict)
    agent_state: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    last_updated: datetime = field(default_factory=datetime.now)


class WorkingMemoryManager:
    """
    Manages working memory using Redis for fast, temporary storage.

    Working memory is designed for:
    - Fast read/write operations (< 1ms)
    - Automatic expiration of old data
    - Session-based organization
    - Real-time access patterns
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize working memory manager."""
        self.config = config
        self.enabled = bool(config.get("enabled", True))

        # Redis configuration
        self._redis_configured = bool(config.get("redis_url"))
        self.redis_url = config.get("redis_url", "redis://localhost:6379/0")
        self.key_prefix = config.get("key_prefix", "cerebro:working:")

        # Memory configuration
        self.default_ttl = config.get("default_ttl", 3600)  # 1 hour
        self.conversation_ttl = config.get("conversation_ttl", 7200)  # 2 hours
        self.max_messages_in_context = config.get("max_messages_in_context", 50)
        self.max_size = config.get("max_size", 1000)
        self.max_memory_mb = float(config.get("max_memory_mb", 512))
        self.cleanup_interval = config.get("cleanup_interval", 300)  # 5 minutes
        self._memory_fallback: dict[str, WorkingMemoryItem] = {}
        self._fallback_sizes: dict[str, int] = {}
        self._fallback_total_bytes: int = 0
        self._encryption = MemoryEncryption(config.get("encryption_key"))
        if (
            config.get("require_encryption")
            and self.enabled
            and not self._encryption.enabled
        ):
            raise MemoryEncryptionUnavailable(
                "Working memory requires MEMORY_ENCRYPTION_KEY when encryption is enforced"
            )

        # Redis client
        self.redis_client = None
        if self.enabled and REDIS_AVAILABLE and redis_module:
            self.redis_client = redis_module.from_url(self.redis_url)
        elif self.enabled:
            logger.warning("Redis not available, using in-memory fallback")

        # Background tasks
        self._bg_tasks = BackgroundTaskTracker()

        # Performance tracking
        self.hit_count = 0
        self.miss_count = 0
        self.write_count = 0

        # Background cleanup task
        self._cleanup_task: asyncio.Task[None] | None = None

    def _measure_context_tokens(
        self, content: Any, context_label: str = "unknown"
    ) -> int:
        """Measure token count of context content using tiktoken.

        Args:
            content: Content to measure (dict, list, str, etc.)
            context_label: Label for logging (e.g., "messages", "context_variables")

        Returns:
            Token count (0 if telemetry disabled, tiktoken unavailable, or on error)
        """
        if not telemetry_enabled():
            return 0

        try:
            import json

            if isinstance(content, str):
                text = content
            elif isinstance(content, (dict, list)):
                text = json.dumps(content)
            else:
                text = str(content)

            token_count = count_tokens(text)

            logger.info(
                "context_token_measurement",
                context_label=context_label,
                token_count=token_count,
                content_length_chars=len(text),
            )

            return token_count

        except (TypeError, ValueError) as e:
            logger.debug(
                "Failed to measure context tokens",
                context_label=context_label,
                error=str(e),
            )
            return 0

    async def initialize(self) -> None:
        """Initialize the working memory system."""
        if not self.enabled:
            logger.info("Working memory is disabled by configuration")
            return
        if self.redis_client:
            try:
                if inspect.isawaitable(self.redis_client):
                    self.redis_client = await self.redis_client
                # Test Redis connection
                await self.redis_client.ping()
                logger.info("Working memory initialized with Redis")

                # Start background cleanup
                self._cleanup_task = self._bg_tasks.create_task(self._cleanup_loop())

            except (RedisError, OSError) as e:
                logger.error(f"Failed to connect to Redis: {e}")
                self.redis_client = None

        if not self.redis_client:
            logger.warning("Using in-memory fallback for working memory")

    def _max_memory_bytes(self) -> int:
        """Maximum configured working-memory budget in bytes."""
        return max(1, int(self.max_memory_mb * 1024 * 1024))

    @staticmethod
    def _scoped_key(key: str, organization_id: str | None = None) -> str:
        """Namespace keys by organization_id when a tenant scope is supplied."""
        if not organization_id:
            return key
        prefix = f"org:{organization_id}:"
        return key if key.startswith(prefix) else f"{prefix}{key}"

    @staticmethod
    def _unscope_key(storage_key: str, organization_id: str | None = None) -> str:
        """Strip tenant namespace prefix from a storage key if present."""
        if organization_id:
            prefix = f"org:{organization_id}:"
            if storage_key.startswith(prefix):
                return storage_key[len(prefix) :]
        return storage_key

    def _require_redis_if_configured(self) -> None:
        """Fail closed when Redis is configured but unreachable."""
        if self._redis_configured and self.redis_client is None:
            raise MemoryStoreUnavailableError(
                "Working memory Redis store is configured but unavailable"
            )

    async def _scan_keys(self, pattern: str) -> list[str]:
        """Iterate Redis keys with non-blocking SCAN instead of KEYS *."""
        if self.redis_client is None:
            return []
        matched: list[str] = []
        cursor = 0
        while True:
            next_cursor, batch = await self.redis_client.scan(
                cursor=cursor, match=pattern, count=100
            )
            for raw_key in batch:
                key_str = (
                    raw_key.decode() if isinstance(raw_key, bytes) else str(raw_key)
                )
                matched.append(key_str)
            cursor = int(next_cursor)
            if cursor == 0:
                break
        return matched

    async def store(
        self,
        key: str,
        value: Any,
        ttl: int | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        organization_id: str | None = None,
        user_id: str | None = None,
    ) -> bool:
        """Store an item in working memory."""
        if not self.enabled:
            return False

        if organization_id is not None:
            self._require_redis_if_configured()

        try:
            item_metadata = dict(metadata or {})
            if organization_id is not None:
                item_metadata["organization_id"] = organization_id
            if user_id is not None:
                item_metadata["user_id"] = user_id

            storage_key = self._scoped_key(key, organization_id)
            item = WorkingMemoryItem(
                key=key,
                value=value,
                expires_at=datetime.now()
                + timedelta(seconds=self.default_ttl if ttl is None else ttl),
                tags=tags or [],
                metadata=item_metadata,
            )

            encoded_bytes = len(
                serialize_for_cache(
                    {
                        "key": item.key,
                        "value": item.value,
                        "tags": item.tags,
                        "metadata": item.metadata,
                    }
                )
            )
            if encoded_bytes > self._max_memory_bytes():
                logger.warning(
                    "working_memory_item_exceeds_budget",
                    key=key,
                    item_bytes=encoded_bytes,
                    max_memory_bytes=self._max_memory_bytes(),
                )
                return False

            if self.redis_client:
                await self._store_redis(
                    storage_key,
                    item,
                    self.default_ttl if ttl is None else ttl,
                )
            else:
                self._store_fallback(storage_key, item, encoded_bytes)

            self.write_count += 1
            logger.debug(f"Stored working memory item: {key}")
            return True

        except (RedisError, OSError, TypeError, ValueError) as e:
            logger.error(f"Failed to store working memory item {key}: {e}")
            return False

    async def retrieve(
        self, key: str, *, organization_id: str | None = None
    ) -> Any | None:
        """Retrieve an item from working memory (tenant-checked when org given)."""
        if not self.enabled:
            return None

        storage_key = self._scoped_key(key, organization_id)
        try:
            if self.redis_client:
                item = await self._retrieve_redis(storage_key)
            else:
                item = self._retrieve_fallback(storage_key)

            if item and (
                organization_id is None
                or item.metadata.get("organization_id") == organization_id
            ):
                self.hit_count += 1

                item.access_count += 1
                item.last_accessed = datetime.now()

                if self.redis_client:
                    self._bg_tasks.create_task(
                        self._update_access_stats(storage_key, item)
                    )

                return item.value
            else:
                self.miss_count += 1
                return None

        except (RedisError, OSError) as e:
            logger.error(f"Failed to retrieve working memory item {key}: {e}")
            self.miss_count += 1
            return None

    async def get_item(
        self, key: str, *, organization_id: str
    ) -> WorkingMemoryItem | None:
        """Retrieve a full working-memory item only if owned by ``organization_id``."""
        if not self.enabled:
            return None
        self._require_redis_if_configured()
        storage_key = self._scoped_key(key, organization_id)
        try:
            item = (
                await self._retrieve_redis(storage_key)
                if self.redis_client
                else self._retrieve_fallback(storage_key)
            )
        except (RedisError, OSError) as e:
            logger.error(f"Failed to fetch working memory item {key}: {e}")
            raise MemoryStoreUnavailableError(
                "Working memory Redis store is unavailable"
            ) from e
        if item is None or item.metadata.get("organization_id") != organization_id:
            return None
        return item

    async def list_items(
        self,
        *,
        organization_id: str,
        user_id: str | None = None,
        limit: int = 50,
    ) -> list[WorkingMemoryItem]:
        """List working-memory items owned strictly by ``organization_id``."""
        if not self.enabled:
            return []
        self._require_redis_if_configured()
        matched: list[WorkingMemoryItem] = []
        if self.redis_client:
            pattern = f"{self.key_prefix}org:{organization_id}:*"
            try:
                all_keys = await self._scan_keys(pattern)
                for redis_key in all_keys:
                    clean_key = redis_key.replace(self.key_prefix, "", 1)
                    item = await self._retrieve_redis(clean_key)
                    if item is None:
                        continue
                    if item.metadata.get("organization_id") != organization_id:
                        continue
                    if user_id is not None and not self._item_belongs_to_user(
                        item, user_id, organization_id=organization_id
                    ):
                        continue
                    matched.append(item)
            except (RedisError, OSError) as e:
                logger.error(f"Failed to list working memory items: {e}")
                raise MemoryStoreUnavailableError(
                    "Working memory Redis store is unavailable"
                ) from e
        else:
            now = datetime.now()
            for item in list(self._memory_fallback.values()):
                if item.expires_at and now > item.expires_at:
                    continue
                if item.metadata.get("organization_id") != organization_id:
                    continue
                if user_id is not None and not self._item_belongs_to_user(
                    item, user_id, organization_id=organization_id
                ):
                    continue
                matched.append(item)
        matched.sort(key=lambda entry: entry.created_at, reverse=True)
        return matched[:limit]

    async def update_item(
        self,
        key: str,
        value: Any,
        *,
        organization_id: str,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Update an existing working-memory item only if owned by ``organization_id``."""
        existing = await self.get_item(key, organization_id=organization_id)
        if existing is None:
            return False
        merged_metadata = {**existing.metadata, **(metadata or {})}
        merged_metadata["organization_id"] = organization_id
        return await self.store(
            key,
            value,
            tags=existing.tags if tags is None else tags,
            metadata=merged_metadata,
            organization_id=organization_id,
        )

    async def delete(self, key: str, *, organization_id: str | None = None) -> bool:
        """Delete an item from working memory (tenant-checked when org given)."""
        storage_key = self._scoped_key(key, organization_id)
        if organization_id is not None:
            self._require_redis_if_configured()
            existing = await self.get_item(key, organization_id=organization_id)
            if existing is None:
                return False
        try:
            if self.redis_client:
                result = await self.redis_client.delete(self._make_key(storage_key))
                return result > 0
            else:
                removed = self._memory_fallback.pop(storage_key, None)
                if removed is not None:
                    self._fallback_total_bytes -= self._fallback_sizes.pop(
                        storage_key, 0
                    )
                    return True
                return False

        except (RedisError, OSError) as e:
            logger.error(f"Failed to delete working memory item {key}: {e}")
            if organization_id is not None:
                raise MemoryStoreUnavailableError(
                    "Working memory Redis store is unavailable"
                ) from e
            return False

    async def exists(self, key: str, *, organization_id: str | None = None) -> bool:
        """Check if a key exists in working memory."""
        storage_key = self._scoped_key(key, organization_id)
        try:
            if self.redis_client:
                return await self.redis_client.exists(self._make_key(storage_key)) > 0
            else:
                return storage_key in self._memory_fallback

        except (RedisError, OSError) as e:
            logger.error(f"Failed to check working memory existence {key}: {e}")
            return False

    async def store_conversation_context(self, context: ConversationContext) -> bool:
        """Store conversation context in working memory."""

        context.last_updated = datetime.now()
        key = f"conversation:{context.session_id}"

        return await self.store(
            key=key,
            value=asdict(context),
            ttl=self.conversation_ttl,
            tags=["conversation", "context"],
            metadata={
                "organization_id": context.organization_id,
                "user_id": context.user_id,
                "agent_id": context.agent_id,
                "message_count": len(context.messages),
            },
            organization_id=context.organization_id,
            user_id=context.user_id,
        )

    async def retrieve_conversation_context(
        self, session_id: str, *, organization_id: str | None = None
    ) -> ConversationContext | None:
        """Retrieve conversation context from working memory."""

        key = f"conversation:{session_id}"
        context_data = await self.retrieve(key, organization_id=organization_id)

        if context_data:
            try:
                return ConversationContext(**context_data)
            except TypeError as e:
                logger.error(f"Failed to deserialize conversation context: {e}")
                return None

        return None

    async def update_conversation_context(
        self,
        session_id: str,
        updates: dict[str, Any],
        *,
        organization_id: str | None = None,
    ) -> bool:
        """Update specific fields in conversation context."""

        context = await self.retrieve_conversation_context(
            session_id, organization_id=organization_id
        )
        if not context:
            return False

        for attr, value in updates.items():
            if hasattr(context, attr):
                setattr(context, attr, value)

        return await self.store_conversation_context(context)

    async def add_message_to_context(
        self,
        session_id: str,
        message: dict[str, Any],
        *,
        organization_id: str | None = None,
    ) -> bool:
        """Add a message to conversation context."""

        context = await self.retrieve_conversation_context(
            session_id, organization_id=organization_id
        )
        if not context:
            context = ConversationContext(
                session_id=session_id, organization_id=organization_id
            )

        message_with_timestamp = {**message, "timestamp": datetime.now().isoformat()}
        context.messages.append(message_with_timestamp)

        max_messages = self.config.get("max_messages_in_context", 50)
        if len(context.messages) > max_messages:
            original_count = len(context.messages)

            tokens_before = self._measure_context_tokens(
                context.messages, context_label="messages_before_truncation"
            )

            context.messages = context.messages[-max_messages:]

            tokens_after = self._measure_context_tokens(
                context.messages, context_label="messages_after_truncation"
            )

            logger.info(
                "conversation_context_truncated",
                session_id=session_id,
                messages_before=original_count,
                messages_after=len(context.messages),
                tokens_before=tokens_before,
                tokens_after=tokens_after,
                tokens_saved=tokens_before - tokens_after,
            )

        return await self.store_conversation_context(context)

    async def store_agent_state(
        self,
        agent_id: str,
        state: dict[str, Any],
        session_id: str | None = None,
        *,
        organization_id: str | None = None,
    ) -> bool:
        """Store agent state in working memory, tenant-scoped when org given."""

        key = f"agent_state:{agent_id}"
        if session_id:
            key += f":{session_id}"

        return await self.store(
            key=key,
            value=state,
            ttl=self.config.get("agent_state_ttl", 1800),  # 30 minutes
            tags=["agent", "state"],
            metadata={
                "agent_id": agent_id,
                "session_id": session_id,
                "organization_id": organization_id,
            },
            organization_id=organization_id,
        )

    async def retrieve_agent_state(
        self,
        agent_id: str,
        session_id: str | None = None,
        *,
        organization_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Retrieve agent state from working memory, tenant-scoped when org given."""

        key = f"agent_state:{agent_id}"
        if session_id:
            key += f":{session_id}"

        return await self.retrieve(key, organization_id=organization_id)

    async def get_keys_by_pattern(
        self, pattern: str, *, organization_id: str | None = None
    ) -> list[str]:
        """Get all keys matching a pattern via non-blocking Redis SCAN."""
        scoped_pattern = self._scoped_key(pattern, organization_id)
        try:
            if self.redis_client:
                full_pattern = f"{self.key_prefix}{scoped_pattern}"
                keys = await self._scan_keys(full_pattern)
                return [
                    self._unscope_key(
                        key.replace(self.key_prefix, "", 1), organization_id
                    )
                    for key in keys
                ]
            else:
                import fnmatch

                return [
                    self._unscope_key(key, organization_id)
                    for key in self._memory_fallback
                    if fnmatch.fnmatch(key, scoped_pattern)
                ]

        except (RedisError, OSError) as e:
            logger.error(f"Failed to get keys by pattern {pattern}: {e}")
            return []

    async def get_keys_by_tags(
        self, tags: list[str], *, organization_id: str | None = None
    ) -> list[str]:
        """Get all keys that have specific tags via non-blocking Redis SCAN."""

        matching_keys = []

        if self.redis_client:
            pattern = (
                f"{self.key_prefix}org:{organization_id}:*"
                if organization_id is not None
                else f"{self.key_prefix}*"
            )
            all_keys = await self._scan_keys(pattern)

            for key in all_keys:
                try:
                    data = await self.redis_client.get(key)
                    if data:
                        item_data = self._deserialize_stored_item(data)
                        item_tags = item_data.get("tags", [])

                        if any(tag in item_tags for tag in tags):
                            clean_key = self._unscope_key(
                                key.replace(self.key_prefix, "", 1), organization_id
                            )
                            matching_keys.append(clean_key)

                except (RedisError, OSError, ValueError) as e:
                    logger.debug(f"Failed to check tags for key {key}: {e}")
                    continue
        else:
            for key, item in self._memory_fallback.items():
                if (
                    organization_id is not None
                    and item.metadata.get("organization_id") != organization_id
                ):
                    continue
                item_tags = item.tags if hasattr(item, "tags") else []
                if any(tag in item_tags for tag in tags):
                    matching_keys.append(self._unscope_key(key, organization_id))

        return matching_keys

    async def delete_by_user_id(
        self, user_id: str, *, organization_id: str | None = None
    ) -> int:
        """Delete working-memory items associated with a user."""
        if not self.enabled:
            return 0

        self._require_redis_if_configured()

        deleted_count = 0

        if self.redis_client:
            pattern = (
                f"{self.key_prefix}org:{organization_id}:*"
                if organization_id is not None
                else f"{self.key_prefix}*"
            )
            all_keys = await self._scan_keys(pattern)
            for redis_key in all_keys:
                clean_key = redis_key.replace(self.key_prefix, "", 1)
                item = await self._retrieve_redis(clean_key)
                if item and self._item_belongs_to_user(
                    item, user_id, organization_id=organization_id
                ):
                    removed = await self.redis_client.delete(self._make_key(clean_key))
                    deleted_count += 1 if removed > 0 else 0
        else:
            keys_to_delete = [
                key
                for key, item in self._memory_fallback.items()
                if self._item_belongs_to_user(
                    item, user_id, organization_id=organization_id
                )
            ]
            for key in keys_to_delete:
                del self._memory_fallback[key]
                self._fallback_total_bytes -= self._fallback_sizes.pop(key, 0)
                deleted_count += 1

        return deleted_count

    async def cleanup_expired(self) -> int:
        """Clean up expired items from working memory."""

        cleaned_count = 0

        if self.redis_client:
            # Redis handles TTL automatically, but we can check for manual cleanup
            pass
        else:
            # Manual cleanup for fallback
            now = datetime.now()
            expired_keys = []

            for key, item in self._memory_fallback.items():
                if (
                    hasattr(item, "expires_at")
                    and item.expires_at
                    and now > item.expires_at
                ):
                    expired_keys.append(key)

            for key in expired_keys:
                del self._memory_fallback[key]
                cleaned_count += 1

        if cleaned_count > 0:
            logger.info(f"Cleaned up {cleaned_count} expired working memory items")

        return cleaned_count

    async def get_memory_stats(self) -> dict[str, Any]:
        """Get working memory statistics."""

        stats = {
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "write_count": self.write_count,
            "hit_rate": self.hit_count / max(self.hit_count + self.miss_count, 1),
            "total_operations": self.hit_count + self.miss_count + self.write_count,
        }

        try:
            if self.redis_client:
                info = await self.redis_client.info("memory")
                stats.update(
                    {
                        "redis_memory_used": info.get("used_memory", 0),
                        "redis_memory_human": info.get("used_memory_human", "0B"),
                        "redis_connected": True,
                    }
                )
            else:
                stats.update(
                    {
                        "fallback_item_count": len(self._memory_fallback),
                        "redis_connected": False,
                    }
                )

        except (RedisError, OSError) as e:
            logger.error(f"Failed to get memory stats: {e}")

        return stats

    def _make_key(self, key: str) -> str:
        """Make Redis key with prefix."""
        return f"{self.key_prefix}{key}"

    async def _store_redis(self, key: str, item: WorkingMemoryItem, ttl: int) -> None:
        """Store item in Redis."""
        redis_key = self._make_key(key)
        item_data = {
            "key": item.key,
            "value": item.value,
            "created_at": item.created_at.isoformat(),
            "expires_at": item.expires_at.isoformat() if item.expires_at else None,
            "access_count": item.access_count,
            "last_accessed": item.last_accessed.isoformat(),
            "tags": item.tags,
            "metadata": item.metadata,
        }

        if self.redis_client is not None:
            await self.redis_client.setex(
                redis_key,
                ttl,
                serialize_for_cache(self._encryption.encrypt_data(item_data)).decode(
                    "utf-8"
                ),
            )

    async def _retrieve_redis(self, key: str) -> WorkingMemoryItem | None:
        """Retrieve item from Redis."""
        redis_key = self._make_key(key)
        if self.redis_client is None:
            return None
        data = await self.redis_client.get(redis_key)

        if data:
            try:
                item_data = self._deserialize_stored_item(data)

                # Reconstruct datetime objects
                created_at = datetime.fromisoformat(item_data["created_at"])
                last_accessed = datetime.fromisoformat(item_data["last_accessed"])
                expires_at = None
                if item_data.get("expires_at"):
                    expires_at = datetime.fromisoformat(item_data["expires_at"])

                return WorkingMemoryItem(
                    key=item_data["key"],
                    value=item_data["value"],
                    created_at=created_at,
                    expires_at=expires_at,
                    access_count=item_data.get("access_count", 0),
                    last_accessed=last_accessed,
                    tags=item_data.get("tags", []),
                    metadata=item_data.get("metadata", {}),
                )

            except (KeyError, TypeError, ValueError) as e:
                logger.error(f"Failed to deserialize Redis item {key}: {e}")
                return None

        return None

    def _deserialize_stored_item(self, data: bytes | str) -> dict[str, Any]:
        """Deserialize and decrypt a stored working-memory payload."""

        item_data = deserialize_from_cache(data)
        decrypted = self._encryption.decrypt_data(item_data)
        if not isinstance(decrypted, dict):
            raise ValueError("Stored working memory item is not an object")
        return decrypted

    def _store_fallback(
        self, key: str, item: WorkingMemoryItem, item_bytes: int = 0
    ) -> None:
        """Store item in memory fallback, enforcing item-count and memory budgets."""
        previous_bytes = self._fallback_sizes.get(key, 0)
        self._memory_fallback[key] = item
        self._fallback_sizes[key] = item_bytes
        self._fallback_total_bytes += item_bytes - previous_bytes
        self._evict_fallback_if_needed()

    def _retrieve_fallback(self, key: str) -> WorkingMemoryItem | None:
        """Retrieve item from memory fallback."""
        item = self._memory_fallback.get(key)

        if item and item.expires_at and datetime.now() > item.expires_at:
            del self._memory_fallback[key]
            self._fallback_total_bytes -= self._fallback_sizes.pop(key, 0)
            return None

        return item

    def _evict_fallback_if_needed(self) -> None:
        """Evict least recently used fallback entries over count or byte budgets."""
        max_bytes = self._max_memory_bytes()
        while self._memory_fallback and (
            len(self._memory_fallback) > self.max_size
            or self._fallback_total_bytes > max_bytes
        ):
            lru_key = min(
                self._memory_fallback,
                key=lambda key: self._memory_fallback[key].last_accessed,
            )
            del self._memory_fallback[lru_key]
            self._fallback_total_bytes -= self._fallback_sizes.pop(lru_key, 0)

    @staticmethod
    def _item_belongs_to_user(
        item: WorkingMemoryItem,
        user_id: str,
        *,
        organization_id: str | None = None,
    ) -> bool:
        """Check common working-memory user (and optional org) ownership locations."""
        user_match = item.metadata.get("user_id") == user_id or (
            isinstance(item.value, dict) and item.value.get("user_id") == user_id
        )
        if not user_match:
            return False
        if organization_id is not None:
            org_value = item.metadata.get("organization_id") or (
                item.value.get("organization_id")
                if isinstance(item.value, dict)
                else None
            )
            if org_value != organization_id:
                return False
        return True

    async def _update_access_stats(self, key: str, item: WorkingMemoryItem) -> None:
        """Update access statistics for an item."""
        try:
            if self.redis_client:
                redis_key = self._make_key(key)
                ttl = await self.redis_client.ttl(redis_key)
                if ttl > 0:
                    # Re-store with updated stats
                    await self._store_redis(key, item, ttl)
        except (RedisError, OSError, TypeError, ValueError) as e:
            logger.debug(f"Failed to update access stats for {key}: {e}")

    async def _cleanup_loop(self) -> None:
        """Background cleanup loop."""
        while True:
            try:
                await asyncio.sleep(self.cleanup_interval)
                await self.cleanup_expired()
            except asyncio.CancelledError:
                break
            except (RedisError, OSError, RuntimeError) as e:
                logger.error(f"Cleanup loop error: {e}")

    async def close(self) -> None:
        """Close working memory manager and cleanup resources."""
        if self._cleanup_task:
            self._cleanup_task.cancel()

        if self.redis_client:
            if inspect.isawaitable(self.redis_client):
                self.redis_client = await self.redis_client
            await self.redis_client.close()


__all__ = ["ConversationContext", "WorkingMemoryItem", "WorkingMemoryManager"]
