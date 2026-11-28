"""
Episodic Memory Manager

Manages episodic memory for storing interaction history, user experiences,
and contextual episodes. Uses PostgreSQL for persistent, structured storage
with rich querying capabilities.

Episodic memory stores:
- Complete conversation histories
- User interaction patterns
- Agent decision sequences
- Contextual episodes and events
- Performance feedback and outcomes
- Temporal relationships between events
"""

import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

from structlog import get_logger

from src.ai_brain.memory.qdrant_http import MemoryStoreUnavailableError
from src.core.memory_encryption import MemoryEncryption, MemoryEncryptionUnavailable

logger = get_logger()

HAS_SQLALCHEMY = False
AsyncSession = None
AsyncEngine = None
Base = None

try:
    from sqlalchemy import (
        JSON,
        Boolean,
        DateTime,
        Float,
        Integer,
        String,
        Text,
        and_,  # noqa: F401
        asc,
        desc,
        or_,  # noqa: F401
    )
    from sqlalchemy.exc import SQLAlchemyError
    from sqlalchemy.ext.asyncio import AsyncEngine as _AsyncEngine
    from sqlalchemy.ext.asyncio import AsyncSession as _AsyncSession
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.orm import (  # noqa: F401
        Mapped,
        declarative_base,
        mapped_column,
        sessionmaker,
    )
    from sqlalchemy.sql import text

    HAS_SQLALCHEMY = True
    AsyncSession = _AsyncSession
    AsyncEngine = _AsyncEngine
    Base = declarative_base()
    _DB_ERRORS: tuple[type[Exception], ...] = (SQLAlchemyError, OSError)
except ImportError:
    _DB_ERRORS = (OSError,)
    # Fallback if SQLAlchemy not available
    logger.warning("SQLAlchemy not available - episodic memory will use fallback")

_DB_INIT_ERRORS: tuple[type[Exception], ...] = (*_DB_ERRORS, ImportError)
_DB_STORE_ERRORS: tuple[type[Exception], ...] = (
    *_DB_ERRORS,
    TypeError,
    ValueError,
)

# Database models
if HAS_SQLALCHEMY:

    class EpisodicEvent(Base):  # type: ignore
        """Database model for episodic events."""

        __tablename__ = "episodic_events"

        id: Mapped[str] = mapped_column(
            String, primary_key=True, default=lambda: str(uuid.uuid4())
        )
        session_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
        organization_id: Mapped[str | None] = mapped_column(
            String, nullable=True, index=True
        )
        user_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
        agent_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
        domain: Mapped[str | None] = mapped_column(String, nullable=True, index=True)

        # Event details
        event_type: Mapped[str] = mapped_column(String, nullable=False, index=True)
        event_data: Mapped[Any] = mapped_column(JSON, nullable=False)
        context: Mapped[Any] = mapped_column(JSON, nullable=True)

        # Temporal information
        timestamp: Mapped[datetime] = mapped_column(
            DateTime, nullable=False, default=datetime.now, index=True
        )
        duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
        sequence_number: Mapped[int | None] = mapped_column(Integer, nullable=True)

        # Outcome and feedback
        success: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
        quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
        user_feedback: Mapped[str | None] = mapped_column(Text, nullable=True)

        # Metadata
        tags: Mapped[Any] = mapped_column(JSON, nullable=True)
        event_metadata: Mapped[Any] = mapped_column(JSON, nullable=True)

        created_at: Mapped[datetime | None] = mapped_column(
            DateTime, default=datetime.now
        )

    class EpisodicSession(Base):  # type: ignore
        """Database model for episodic sessions."""

        __tablename__ = "episodic_sessions"

        session_id: Mapped[str] = mapped_column(String, primary_key=True)
        organization_id: Mapped[str | None] = mapped_column(
            String, nullable=True, index=True
        )
        user_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)

        # Session details
        session_type: Mapped[str | None] = mapped_column(String, nullable=True)
        start_time: Mapped[datetime] = mapped_column(
            DateTime, nullable=False, index=True
        )
        end_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
        duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

        # Summary statistics
        event_count: Mapped[int | None] = mapped_column(Integer, default=0)
        success_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
        avg_quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)

        # Session outcome
        session_outcome: Mapped[str | None] = mapped_column(String, nullable=True)
        user_satisfaction: Mapped[float | None] = mapped_column(Float, nullable=True)
        notes: Mapped[str | None] = mapped_column(Text, nullable=True)

        # Metadata
        session_metadata: Mapped[Any] = mapped_column(JSON, nullable=True)
        created_at: Mapped[datetime | None] = mapped_column(
            DateTime, default=datetime.now
        )

else:
    EpisodicEvent = None  # type: ignore
    EpisodicSession = None  # type: ignore


class EventType(Enum):
    """Types of episodic events."""

    CONVERSATION_START = "conversation_start"
    CONVERSATION_END = "conversation_end"
    USER_MESSAGE = "user_message"
    AGENT_RESPONSE = "agent_response"
    TASK_START = "task_start"
    TASK_COMPLETE = "task_complete"
    ERROR_OCCURRED = "error_occurred"
    FEEDBACK_RECEIVED = "feedback_received"
    DECISION_MADE = "decision_made"
    LEARNING_EVENT = "learning_event"


@dataclass
class Episode:
    """Individual episode in episodic memory."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = ""
    organization_id: str | None = None
    user_id: str | None = None
    agent_id: str | None = None
    domain: str | None = None

    # Event details
    event_type: EventType = EventType.USER_MESSAGE
    event_data: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)

    # Temporal information
    timestamp: datetime = field(default_factory=datetime.now)
    duration_ms: int | None = None
    sequence_number: int | None = None

    # Outcome and feedback
    success: bool | None = None
    quality_score: float | None = None
    user_feedback: str | None = None

    # Metadata
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeQuery:
    """Query parameters for episode retrieval."""

    session_id: str | None = None
    organization_id: str | None = None
    user_id: str | None = None
    agent_id: str | None = None
    domain: str | None = None
    event_types: list[EventType] | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    tags: list[str] | None = None
    min_quality_score: float | None = None
    limit: int = 100
    offset: int = 0
    order_by: str = "timestamp"
    order_direction: str = "desc"


class EpisodicMemoryManager:
    """
    Manages episodic memory for storing and retrieving interaction history.

    Episodic memory provides:
    - Persistent storage of user interactions
    - Temporal querying of past events
    - Pattern analysis across sessions
    - Learning from historical feedback
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize episodic memory manager."""
        self.config = config
        self.enabled: bool = bool(config.get("enabled", True))

        # Database configuration
        self.database_url: str | None = config.get("database_url")
        self.table_prefix: str = config.get("table_prefix", "cerebro_")

        # Memory configuration
        self.max_session_duration_hours: int = config.get(
            "max_session_duration_hours", 24
        )
        self.retention_days: int = config.get("retention_days", 7)
        self.max_size: int = config.get("max_size", 10000)
        self.cleanup_interval: int = config.get("cleanup_interval", 300)
        self._encryption = MemoryEncryption(config.get("encryption_key"))
        if (
            config.get("require_encryption")
            and self.enabled
            and not self._encryption.enabled
        ):
            raise MemoryEncryptionUnavailable(
                "Episodic memory requires MEMORY_ENCRYPTION_KEY when encryption is enforced"
            )

        # Database components
        self.engine: Any = None
        self.session_factory: Any = None

        # Fallback storage
        self._fallback_storage: list[Episode] = []
        self._fallback_accessed_at: dict[str, datetime] = {}

        # Performance tracking
        self.write_count = 0
        self.read_count = 0

    def _require_db_if_configured(self) -> None:
        """Fail closed when a database URL is configured but unreachable."""
        if self.database_url and (self.engine is None or self.session_factory is None):
            raise MemoryStoreUnavailableError(
                "Episodic memory database is configured but unavailable"
            )

    @staticmethod
    async def _apply_tenant_context(
        session: Any, organization_id: str | None
    ) -> None:
        """Set transaction-local PostgreSQL RLS tenant context when on Postgres."""
        if not organization_id:
            return
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            await session.execute(
                text("SELECT set_config('app.current_org_id', :organization_id, true)"),
                {"organization_id": organization_id},
            )

    async def initialize(self) -> None:
        """Initialize the episodic memory system."""
        if not self.enabled:
            logger.info("Episodic memory is disabled by configuration")
            return

        if self.database_url and HAS_SQLALCHEMY:
            try:
                self.engine = create_async_engine(
                    self.database_url, echo=self.config.get("sql_debug", False)
                )

                from sqlalchemy.ext.asyncio import async_sessionmaker

                self.session_factory = async_sessionmaker(
                    bind=self.engine, class_=AsyncSession, expire_on_commit=False
                )

                if "sqlite" in self.database_url and Base is not None:
                    # Only SQLite dev/test runs auto-create tables; PostgreSQL schema
                    # is owned by cerebro_migrator via Alembic migrations.
                    async with self.engine.begin() as conn:
                        await conn.run_sync(Base.metadata.create_all)
                else:
                    async with self.engine.connect() as conn:
                        await conn.execute(text("SELECT 1"))

                logger.info("Episodic memory initialized with database")

            except _DB_INIT_ERRORS as e:
                logger.error(
                    f"Failed to initialize database for episodic memory: {e}"
                )
                self.engine = None
                self.session_factory = None

        if not self.engine and not self.database_url:
            logger.warning("Using fallback storage for episodic memory")

    async def store_episode(self, episode: Episode) -> bool:
        """Store an episode in episodic memory."""
        if not self.enabled:
            return False

        try:
            if episode.organization_id is None and isinstance(episode.metadata, dict):
                episode.organization_id = episode.metadata.get("organization_id")
            if episode.domain is None and isinstance(episode.metadata, dict):
                episode.domain = episode.metadata.get("domain")
            if self.max_session_duration_hours > 0 and episode.duration_ms is not None:
                max_duration_ms = int(self.max_session_duration_hours * 3_600_000)
                if episode.duration_ms > max_duration_ms:
                    episode.duration_ms = max_duration_ms

            if self.engine and self.session_factory:
                await self._store_episode_db(episode)
            elif self.database_url:
                logger.error(
                    "Episodic memory database is configured but unavailable; refusing RAM fallback"
                )
                return False
            else:
                self._store_episode_fallback(episode)

            self.write_count += 1
            logger.debug(f"Stored episode: {episode.event_type.value}")
            return True

        except _DB_STORE_ERRORS as e:
            logger.error(f"Failed to store episode {episode.id}: {e}")
            return False

    async def retrieve_episodes(self, query: EpisodeQuery) -> list[Episode]:
        """Retrieve episodes based on query parameters."""
        if not self.enabled:
            return []

        self._require_db_if_configured()

        if self.engine and self.session_factory:
            episodes = await self._retrieve_episodes_db(query)
        else:
            episodes = self._retrieve_episodes_fallback(query)

        self.read_count += 1
        logger.debug(f"Retrieved {len(episodes)} episodes")
        return episodes

    async def get_episode(
        self, episode_id: str, *, organization_id: str
    ) -> Episode | None:
        """Retrieve one episode only if owned by ``organization_id``."""
        if not self.enabled:
            return None
        self._require_db_if_configured()
        if self.engine and self.session_factory:
            from sqlalchemy import select

            async with self.session_factory() as session:
                await self._apply_tenant_context(session, organization_id)
                result = await session.execute(
                    select(EpisodicEvent).where(
                        EpisodicEvent.id == episode_id,
                        EpisodicEvent.organization_id == organization_id,
                    )
                )
                db_episode = result.scalar_one_or_none()
                if db_episode is None:
                    return None
                episode = self._episode_from_db(db_episode)
                return episode if episode.organization_id == organization_id else None

        for stored in self._fallback_storage:
            if stored.id == episode_id:
                episode = self._decrypt_episode_from_storage(stored)
                return episode if episode.organization_id == organization_id else None
        return None

    async def update_episode(
        self, episode_id: str, updates: dict[str, Any], *, organization_id: str
    ) -> bool:
        """Update an existing episode only if owned by ``organization_id``."""
        self._require_db_if_configured()
        existing = await self.get_episode(episode_id, organization_id=organization_id)
        if existing is None:
            return False
        for key, value in updates.items():
            if key in {"id", "organization_id", "user_id"}:
                continue
            if hasattr(existing, key):
                setattr(existing, key, value)
        encrypted = self._encrypt_episode_for_storage(existing)
        if self.engine and self.session_factory:
            from sqlalchemy import select

            async with self.session_factory() as session:
                await self._apply_tenant_context(session, organization_id)
                result = await session.execute(
                    select(EpisodicEvent).where(
                        EpisodicEvent.id == episode_id,
                        EpisodicEvent.organization_id == organization_id,
                    )
                )
                db_episode = result.scalar_one_or_none()
                if db_episode is None:
                    return False
                db_episode.domain = encrypted.domain
                db_episode.event_data = encrypted.event_data
                db_episode.context = encrypted.context
                db_episode.user_feedback = encrypted.user_feedback
                db_episode.tags = encrypted.tags
                db_episode.event_metadata = encrypted.metadata
                db_episode.quality_score = encrypted.quality_score
                db_episode.success = encrypted.success
                await session.commit()
                return True

        for index, stored in enumerate(self._fallback_storage):
            if stored.id == episode_id:
                self._fallback_storage[index] = encrypted
                return True
        return False

    async def delete_episode(self, episode_id: str, *, organization_id: str) -> bool:
        """Delete one episode only if owned by ``organization_id``."""
        self._require_db_if_configured()
        existing = await self.get_episode(episode_id, organization_id=organization_id)
        if existing is None:
            return False
        if self.engine and self.session_factory:
            async with self.session_factory() as session:
                await self._apply_tenant_context(session, organization_id)
                result = await session.execute(
                    text(
                        "DELETE FROM episodic_events "
                        "WHERE id = :episode_id AND organization_id = :organization_id"
                    ),
                    {"episode_id": episode_id, "organization_id": organization_id},
                )
                await session.commit()
                return (result.rowcount or 0) > 0

        original = len(self._fallback_storage)
        self._fallback_storage = [
            entry for entry in self._fallback_storage if entry.id != episode_id
        ]
        self._fallback_accessed_at.pop(episode_id, None)
        return len(self._fallback_storage) < original

    async def get_session_summary(self, session_id: str) -> dict[str, Any] | None:
        """Get summary statistics for a session."""

        if self.engine and self.session_factory:
            return await self._get_session_summary_db(session_id)
        else:
            return self._get_session_summary_fallback(session_id)

    async def find_similar_episodes(
        self,
        reference_episode: Episode,
        similarity_threshold: float = 0.7,
        limit: int = 10,
    ) -> list[tuple[Episode, float]]:
        """
        Find episodes similar to a reference episode.

        Args:
            reference_episode: Episode to find similar ones to
            similarity_threshold: Minimum similarity score
            limit: Maximum number of results

        Returns:
            List of (episode, similarity_score) tuples
        """

        # Query recent episodes of similar type
        query = EpisodeQuery(
            event_types=[reference_episode.event_type],
            user_id=reference_episode.user_id,
            start_time=datetime.now() - timedelta(days=30),
            limit=limit * 2,  # Get more for filtering
        )

        recent_episodes = await self.retrieve_episodes(query)

        similar_episodes = []

        for episode in recent_episodes:
            if episode.id == reference_episode.id:
                continue  # Skip the reference episode itself

            similarity = self._calculate_episode_similarity(reference_episode, episode)

            if similarity >= similarity_threshold:
                similar_episodes.append((episode, similarity))

        # Sort by similarity and limit results
        similar_episodes.sort(key=lambda x: x[1], reverse=True)
        return similar_episodes[:limit]

    async def analyze_patterns(
        self,
        user_id: str | None = None,
        agent_id: str | None = None,
        days: int = 30,
    ) -> dict[str, Any]:
        """
        Analyze patterns in episodic memory.

        Args:
            user_id: Analyze patterns for specific user
            agent_id: Analyze patterns for specific agent
            days: Number of days to analyze

        Returns:
            Pattern analysis results
        """

        start_time = datetime.now() - timedelta(days=days)

        query = EpisodeQuery(
            user_id=user_id,
            agent_id=agent_id,
            start_time=start_time,
            limit=1000,  # Analyze recent episodes
        )

        episodes = await self.retrieve_episodes(query)

        # Analyze patterns
        patterns = {
            "total_episodes": len(episodes),
            "event_type_distribution": {},
            "success_rate": 0.0,
            "avg_quality_score": 0.0,
            "peak_activity_hours": [],
            "common_tags": {},
            "session_patterns": {},
        }

        if not episodes:
            return patterns

        # Event type distribution
        event_counts: dict[str, int] = {}
        successful_events = 0
        quality_scores: list[float] = []
        hourly_activity = [0] * 24
        tag_counts: dict[str, int] = {}

        for episode in episodes:
            # Event types
            event_type = episode.event_type.value
            event_counts[event_type] = event_counts.get(event_type, 0) + 1

            # Success rate
            if episode.success is not None and episode.success:
                successful_events += 1

            # Quality scores
            if episode.quality_score is not None:
                quality_scores.append(episode.quality_score)

            # Activity patterns
            hour = episode.timestamp.hour
            hourly_activity[hour] += 1

            # Tags
            for tag in episode.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

        patterns["event_type_distribution"] = event_counts
        patterns["success_rate"] = successful_events / len(episodes) if episodes else 0
        patterns["avg_quality_score"] = (
            sum(quality_scores) / len(quality_scores) if quality_scores else 0
        )

        # Find peak activity hours
        max_activity = max(hourly_activity)
        patterns["peak_activity_hours"] = [
            hour
            for hour, count in enumerate(hourly_activity)
            if count > max_activity * 0.8
        ]

        patterns["common_tags"] = dict(
            sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        )

        return patterns

    async def cleanup_old_episodes(self, retention_days: int | None = None) -> int:
        """
        Clean up old episodes beyond retention period.

        Args:
            retention_days: Days to retain (None = use config default)

        Returns:
            Number of episodes cleaned up
        """

        retention_days = retention_days or self.retention_days
        cutoff_date = datetime.now() - timedelta(days=retention_days)

        if self.engine and self.session_factory:
            return await self._cleanup_old_episodes_db(cutoff_date)
        else:
            return self._cleanup_old_episodes_fallback(cutoff_date)

    async def get_memory_stats(self) -> dict[str, Any]:
        """Get episodic memory statistics."""

        stats = {
            "write_count": self.write_count,
            "read_count": self.read_count,
            "total_operations": self.write_count + self.read_count,
        }

        try:
            if self.engine and self.session_factory:
                async with self.session_factory() as session:
                    result = await session.execute(
                        text("SELECT COUNT(*) FROM episodic_events")
                    )
                    stats["total_episodes"] = result.scalar() or 0

                    result = await session.execute(
                        text("SELECT COUNT(*) FROM episodic_sessions")
                    )
                    stats["total_sessions"] = result.scalar() or 0

                    recent_date = datetime.now() - timedelta(days=7)
                    result = await session.execute(
                        text(
                            "SELECT COUNT(*) FROM episodic_events WHERE timestamp > :date"
                        ),
                        {"date": recent_date},
                    )
                    stats["recent_episodes_7d"] = result.scalar() or 0

            else:
                stats.update(
                    {
                        "total_episodes": len(self._fallback_storage),
                        "database_connected": False,
                    }
                )

        except _DB_ERRORS as e:
            logger.error(f"Failed to get episodic memory stats: {e}")

        return stats

    async def _store_episode_db(self, episode: Episode) -> None:
        """Store episode in PostgreSQL database."""

        assert self.session_factory is not None
        stored_episode = self._encrypt_episode_for_storage(episode)
        async with self.session_factory() as session:
            await self._apply_tenant_context(session, stored_episode.organization_id)
            db_episode = EpisodicEvent(
                id=stored_episode.id,
                session_id=stored_episode.session_id,
                organization_id=stored_episode.organization_id,
                user_id=stored_episode.user_id,
                agent_id=stored_episode.agent_id,
                domain=stored_episode.domain,
                event_type=stored_episode.event_type.value,
                event_data=stored_episode.event_data,
                context=stored_episode.context,
                timestamp=stored_episode.timestamp,
                duration_ms=stored_episode.duration_ms,
                sequence_number=stored_episode.sequence_number,
                success=stored_episode.success,
                quality_score=stored_episode.quality_score,
                user_feedback=stored_episode.user_feedback,
                tags=stored_episode.tags,
                event_metadata=stored_episode.metadata,
            )

            session.add(db_episode)
            await session.commit()

    async def _retrieve_episodes_db(self, query: EpisodeQuery) -> list[Episode]:
        """Retrieve episodes from PostgreSQL database."""

        assert self.session_factory is not None
        from sqlalchemy import select

        async with self.session_factory() as session:
            await self._apply_tenant_context(session, query.organization_id)
            db_query = select(EpisodicEvent)

            if query.organization_id is not None:
                db_query = db_query.where(
                    EpisodicEvent.organization_id == query.organization_id
                )

            if query.session_id:
                db_query = db_query.where(EpisodicEvent.session_id == query.session_id)

            if query.user_id:
                db_query = db_query.where(EpisodicEvent.user_id == query.user_id)

            if query.agent_id:
                db_query = db_query.where(EpisodicEvent.agent_id == query.agent_id)

            if query.domain is not None:
                db_query = db_query.where(EpisodicEvent.domain == query.domain)

            if query.event_types:
                event_type_values = [et.value for et in query.event_types]
                db_query = db_query.where(
                    EpisodicEvent.event_type.in_(event_type_values)
                )

            if query.start_time:
                db_query = db_query.where(EpisodicEvent.timestamp >= query.start_time)

            if query.end_time:
                db_query = db_query.where(EpisodicEvent.timestamp <= query.end_time)

            if query.min_quality_score:
                db_query = db_query.where(
                    EpisodicEvent.quality_score >= query.min_quality_score
                )

            if query.order_direction == "desc":
                db_query = db_query.order_by(
                    desc(getattr(EpisodicEvent, query.order_by))
                )
            else:
                db_query = db_query.order_by(
                    asc(getattr(EpisodicEvent, query.order_by))
                )

            db_query = db_query.offset(query.offset).limit(query.limit)

            result = await session.execute(db_query)
            db_episodes = result.scalars().all()
            return [self._episode_from_db(db_episode) for db_episode in db_episodes]

    def _episode_from_db(self, db_episode: Any) -> Episode:
        """Build and decrypt an ``Episode`` from an ORM row."""
        raw_org = getattr(db_episode, "organization_id", None)
        raw_domain = getattr(db_episode, "domain", None)
        return self._decrypt_episode_from_storage(
            Episode(
                id=str(db_episode.id),
                session_id=str(db_episode.session_id),
                organization_id=str(raw_org) if raw_org else None,
                user_id=str(db_episode.user_id) if db_episode.user_id else None,
                agent_id=str(db_episode.agent_id) if db_episode.agent_id else None,
                domain=str(raw_domain) if raw_domain else None,
                event_type=EventType(str(db_episode.event_type)),
                event_data=dict(db_episode.event_data) if db_episode.event_data else {},
                context=dict(db_episode.context) if db_episode.context else {},
                timestamp=db_episode.timestamp,
                duration_ms=int(db_episode.duration_ms)
                if db_episode.duration_ms
                else None,
                sequence_number=int(db_episode.sequence_number)
                if db_episode.sequence_number
                else None,
                success=bool(db_episode.success)
                if db_episode.success is not None
                else None,
                quality_score=float(db_episode.quality_score)
                if db_episode.quality_score
                else None,
                user_feedback=str(db_episode.user_feedback)
                if db_episode.user_feedback
                else None,
                tags=list(db_episode.tags) if db_episode.tags else [],
                metadata=dict(db_episode.event_metadata)
                if db_episode.event_metadata
                else {},
            )
        )

    def _store_episode_fallback(self, episode: Episode) -> None:
        """Store episode in fallback storage."""
        self._fallback_storage.append(self._encrypt_episode_for_storage(episode))
        self._fallback_accessed_at[episode.id] = datetime.now()
        self._evict_fallback_if_needed()

    def _retrieve_episodes_fallback(self, query: EpisodeQuery) -> list[Episode]:
        """Retrieve episodes from fallback storage."""

        episodes = [
            self._decrypt_episode_from_storage(e) for e in self._fallback_storage
        ]

        # Apply filters
        if query.session_id:
            episodes = [e for e in episodes if e.session_id == query.session_id]

        if query.organization_id is not None:
            episodes = [
                e for e in episodes if e.organization_id == query.organization_id
            ]

        if query.user_id:
            episodes = [e for e in episodes if e.user_id == query.user_id]

        if query.agent_id:
            episodes = [e for e in episodes if e.agent_id == query.agent_id]

        if query.domain is not None:
            episodes = [
                e
                for e in episodes
                if (e.domain or e.metadata.get("domain")) == query.domain
            ]

        if query.event_types:
            episodes = [e for e in episodes if e.event_type in query.event_types]

        if query.start_time:
            episodes = [e for e in episodes if e.timestamp >= query.start_time]

        if query.end_time:
            episodes = [e for e in episodes if e.timestamp <= query.end_time]

        if query.min_quality_score:
            episodes = [
                e
                for e in episodes
                if e.quality_score and e.quality_score >= query.min_quality_score
            ]

        # Sort
        reverse = query.order_direction == "desc"
        episodes.sort(key=lambda e: getattr(e, query.order_by), reverse=reverse)

        # Apply offset and limit
        selected = episodes[query.offset : query.offset + query.limit]
        now = datetime.now()
        for episode in selected:
            self._fallback_accessed_at[episode.id] = now
        return selected

    async def delete_by_user_id(
        self, user_id: str, *, organization_id: str | None = None
    ) -> int:
        """Delete episodic memory associated with a user."""
        if not self.enabled:
            return 0

        self._require_db_if_configured()

        if self.engine and self.session_factory:
            if organization_id is None:
                return await self._delete_by_user_id_db(user_id)
            return await self._delete_by_user_id_and_org_db(user_id, organization_id)
        return self._delete_by_user_id_fallback(
            user_id, organization_id=organization_id
        )

    async def _delete_by_user_id_db(self, user_id: str) -> int:
        """Delete episodic database rows for a user."""

        assert self.session_factory is not None
        async with self.session_factory() as session:
            events = await session.execute(
                text("DELETE FROM episodic_events WHERE user_id = :user_id"),
                {"user_id": user_id},
            )
            sessions = await session.execute(
                text("DELETE FROM episodic_sessions WHERE user_id = :user_id"),
                {"user_id": user_id},
            )
            await session.commit()
            return (events.rowcount or 0) + (sessions.rowcount or 0)

    async def _delete_by_user_id_and_org_db(
        self, user_id: str, organization_id: str
    ) -> int:
        """Delete episodic database rows and sessions matching user and organization."""
        assert self.session_factory is not None
        async with self.session_factory() as session:
            await self._apply_tenant_context(session, organization_id)
            events = await session.execute(
                text(
                    "DELETE FROM episodic_events "
                    "WHERE user_id = :user_id AND organization_id = :organization_id"
                ),
                {"user_id": user_id, "organization_id": organization_id},
            )
            sessions = await session.execute(
                text(
                    "DELETE FROM episodic_sessions "
                    "WHERE user_id = :user_id AND organization_id = :organization_id"
                ),
                {"user_id": user_id, "organization_id": organization_id},
            )
            await session.commit()
            return (events.rowcount or 0) + (sessions.rowcount or 0)

    def _delete_by_user_id_fallback(
        self, user_id: str, *, organization_id: str | None = None
    ) -> int:
        """Delete fallback episodes for a user (optionally scoped to org)."""

        original_count = len(self._fallback_storage)
        kept: list[Episode] = []
        for stored in self._fallback_storage:
            if stored.user_id != user_id:
                kept.append(stored)
                continue
            if organization_id is not None:
                decrypted = self._decrypt_episode_from_storage(stored)
                if decrypted.organization_id != organization_id:
                    kept.append(stored)
                    continue
        self._fallback_storage = kept
        retained_ids = {episode.id for episode in self._fallback_storage}
        self._fallback_accessed_at = {
            episode_id: accessed_at
            for episode_id, accessed_at in self._fallback_accessed_at.items()
            if episode_id in retained_ids
        }
        return original_count - len(self._fallback_storage)

    def _encrypt_episode_for_storage(self, episode: Episode) -> Episode:
        """Return an episode copy with sensitive payload fields encrypted."""
        metadata = dict(episode.metadata or {})
        if episode.organization_id is not None:
            metadata["organization_id"] = episode.organization_id
        if episode.domain is not None:
            metadata["domain"] = episode.domain

        return replace(
            episode,
            event_data=self._encryption.encrypt_data(episode.event_data),
            context=self._encryption.encrypt_data(episode.context),
            user_feedback=self._encryption.encrypt_text(episode.user_feedback),
            metadata=self._encryption.encrypt_data(metadata),
        )

    def _decrypt_episode_from_storage(self, episode: Episode) -> Episode:
        """Return an episode copy with sensitive payload fields decrypted."""

        event_data = self._encryption.decrypt_data(episode.event_data)
        context = self._encryption.decrypt_data(episode.context)
        metadata = self._encryption.decrypt_data(episode.metadata)
        clean_metadata = metadata if isinstance(metadata, dict) else {}
        return replace(
            episode,
            organization_id=episode.organization_id
            or clean_metadata.get("organization_id"),
            domain=episode.domain or clean_metadata.get("domain"),
            event_data=event_data if isinstance(event_data, dict) else {},
            context=context if isinstance(context, dict) else {},
            user_feedback=self._encryption.decrypt_text(episode.user_feedback),
            metadata=clean_metadata,
        )

    def _evict_fallback_if_needed(self) -> None:
        """Evict least recently used fallback episodes over the configured cap."""
        while len(self._fallback_storage) > self.max_size:
            lru_episode = min(
                self._fallback_storage,
                key=lambda episode: self._fallback_accessed_at.get(
                    episode.id,
                    episode.timestamp,
                ),
            )
            self._fallback_storage = [
                episode
                for episode in self._fallback_storage
                if episode.id != lru_episode.id
            ]
            self._fallback_accessed_at.pop(lru_episode.id, None)

    def _calculate_episode_similarity(
        self, episode1: Episode, episode2: Episode
    ) -> float:
        """Calculate similarity score between two episodes."""

        similarity = 0.0

        # Event type similarity
        if episode1.event_type == episode2.event_type:
            similarity += 0.3

        # Context similarity (simple approach)
        context1_keys = set(episode1.context.keys())
        context2_keys = set(episode2.context.keys())

        if context1_keys and context2_keys:
            key_overlap = len(context1_keys & context2_keys)
            total_keys = len(context1_keys | context2_keys)
            similarity += 0.3 * (key_overlap / total_keys)

        # Tag similarity
        tags1 = set(episode1.tags)
        tags2 = set(episode2.tags)

        if tags1 and tags2:
            tag_overlap = len(tags1 & tags2)
            total_tags = len(tags1 | tags2)
            similarity += 0.2 * (tag_overlap / total_tags)

        # Temporal proximity (episodes close in time are more similar)
        time_diff = abs((episode1.timestamp - episode2.timestamp).total_seconds())
        max_time_diff = 86400  # 24 hours
        time_similarity = max(0, 1 - (time_diff / max_time_diff))
        similarity += 0.2 * time_similarity

        return min(similarity, 1.0)

    async def _get_session_summary_db(self, session_id: str) -> dict[str, Any]:
        """Get session summary from database, bounded by ``max_session_duration_hours``."""
        assert self.session_factory is not None
        async with self.session_factory() as session:
            result = await session.execute(
                text("SELECT * FROM episodic_sessions WHERE session_id = :sid"),
                {"sid": session_id},
            )
            row = result.first()
            if not row:
                return {}
            summary = dict(row._mapping)
            start_time = summary.get("start_time")
            end_time = summary.get("end_time") or datetime.now()
            if isinstance(start_time, datetime) and self.max_session_duration_hours > 0:
                max_window = timedelta(hours=self.max_session_duration_hours)
                summary["session_expired"] = (end_time - start_time) > max_window
                max_ms = int(self.max_session_duration_hours * 3_600_000)
                if summary.get("duration_ms") is not None:
                    summary["duration_ms"] = min(int(summary["duration_ms"]), max_ms)
            return summary

    def _get_session_summary_fallback(self, session_id: str) -> dict[str, Any]:
        """Get session summary from fallback storage, bounded by ``max_session_duration_hours``."""
        episodes = [e for e in self._fallback_storage if e.session_id == session_id]
        if not episodes:
            return {}
        earliest = min(e.timestamp for e in episodes)
        latest = max(e.timestamp for e in episodes)
        max_window = timedelta(hours=max(self.max_session_duration_hours, 0))
        if self.max_session_duration_hours > 0:
            window_end = earliest + max_window
            in_window = [e for e in episodes if e.timestamp <= window_end]
            session_expired = (
                latest > window_end or (datetime.now() - earliest) > max_window
            )
        else:
            in_window = episodes
            session_expired = False
        return {
            "session_id": session_id,
            "event_count": len(in_window),
            "success_rate": sum(1 for e in in_window if e.success) / len(in_window)
            if in_window
            else 0,
            "session_expired": session_expired,
            "max_session_duration_hours": self.max_session_duration_hours,
        }

    async def _cleanup_old_episodes_db(self, cutoff_date: datetime) -> int:
        """Cleanup old episodes and expired open sessions from database."""
        assert self.session_factory is not None
        async with self.session_factory() as session:
            result = await session.execute(
                text("DELETE FROM episodic_events WHERE timestamp < :cutoff"),
                {"cutoff": cutoff_date},
            )
            if self.max_session_duration_hours > 0:
                session_cutoff = datetime.now() - timedelta(
                    hours=self.max_session_duration_hours
                )
                await session.execute(
                    text(
                        "UPDATE episodic_sessions SET end_time = :now "
                        "WHERE end_time IS NULL AND start_time < :session_cutoff"
                    ),
                    {"now": datetime.now(), "session_cutoff": session_cutoff},
                )
            await session.commit()
            return (
                result.rowcount
                if hasattr(result, "rowcount") and result.rowcount
                else 0
            )

    def _cleanup_old_episodes_fallback(self, cutoff_date: datetime) -> int:
        """Cleanup old episodes from fallback storage."""
        original_count = len(self._fallback_storage)
        self._fallback_storage = [
            e for e in self._fallback_storage if e.timestamp >= cutoff_date
        ]
        retained_ids = {episode.id for episode in self._fallback_storage}
        self._fallback_accessed_at = {
            episode_id: accessed_at
            for episode_id, accessed_at in self._fallback_accessed_at.items()
            if episode_id in retained_ids
        }
        return original_count - len(self._fallback_storage)

    async def close(self) -> None:
        """Close episodic memory manager and cleanup resources."""
        if self.engine:
            await self.engine.dispose()


__all__ = ["Episode", "EpisodeQuery", "EpisodicMemoryManager", "EventType"]
