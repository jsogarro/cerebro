"""
Multi-Tier Memory System

Coordinates and orchestrates all memory tiers to provide intelligent,
context-aware memory management for the Cerebro AI Brain system.

Integrates:
- Working Memory: Short-term context and active conversation state
- Episodic Memory: Event-based memory of interactions and experiences
- Semantic Memory: Long-term knowledge storage with vector search
- Procedural Memory: Learned patterns, workflows, and optimizations

Provides unified memory interface for agents with intelligent retrieval,
cross-tier relationships, and automatic memory management.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

from structlog import get_logger

from src.core.contracts.trust import TrustClassification
from src.core.memory_encryption import MemoryEncryptionUnavailable
from src.core.telemetry import count_tokens, telemetry_enabled

from .episodic_memory import Episode, EpisodeQuery, EpisodicMemoryManager, EventType
from .procedural_memory import (
    ProceduralMemoryManager,
    Procedure,
    ProcedureQuery,
    ProcedureType,
)
from .qdrant_http import MemoryStoreUnavailableError
from .semantic_memory import SemanticMemoryManager
from .working_memory import ConversationContext, WorkingMemoryManager

try:
    from redis.exceptions import RedisError as _RedisError
except ImportError:
    _RedisError = OSError  # type: ignore[assignment, misc]

try:
    from sqlalchemy.exc import SQLAlchemyError as _SQLAlchemyError
except ImportError:
    _SQLAlchemyError = OSError  # type: ignore[assignment, misc]

_BACKEND_UNAVAILABLE_ERRORS: tuple[type[Exception], ...] = (
    MemoryStoreUnavailableError,
    _RedisError,
    _SQLAlchemyError,
    OSError,
)

_PURGE_STORE_ERRORS: tuple[type[Exception], ...] = (
    *_BACKEND_UNAVAILABLE_ERRORS,
    MemoryEncryptionUnavailable,
    ValueError,
    TypeError,
)

logger = get_logger()


class MemoryPurgeIncompleteError(RuntimeError):
    """Raised when GDPR memory erasure cannot purge every configured tier."""

    def __init__(
        self,
        *,
        deleted: dict[str, int],
        failed_stores: dict[str, str],
    ) -> None:
        self.deleted = deleted
        self.failed_stores = failed_stores
        stores = ", ".join(sorted(failed_stores))
        super().__init__(f"Memory erasure incomplete; failed stores: {stores}")


class MemoryTier(Enum):
    """Memory tier types."""

    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"


@dataclass
class MemoryContext:
    """Context for memory operations."""

    session_id: str | None = None
    organization_id: str | None = None
    user_id: str | None = None
    agent_id: str | None = None
    domain: str | None = None
    task_type: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class MemoryResult:
    """Result from memory retrieval."""

    tier: MemoryTier
    content: Any
    relevance_score: float
    timestamp: datetime
    metadata: dict[str, Any] = field(default_factory=dict)
    trust_classification: TrustClassification = TrustClassification.DERIVED_UNTRUSTED


@dataclass
class IntelligentRecall:
    """Result from intelligent memory recall."""

    primary_results: list[MemoryResult] = field(default_factory=list)
    supporting_context: dict[str, Any] = field(default_factory=dict)
    related_episodes: list[Episode] = field(default_factory=list)
    applicable_procedures: list[Procedure] = field(default_factory=list)
    confidence_score: float = 0.0
    recall_reasoning: str = ""
    trust_classification: TrustClassification = TrustClassification.DERIVED_UNTRUSTED


class MultiTierMemorySystem:
    """
    Unified multi-tier memory system for Cerebro AI Brain.

    Provides intelligent memory management across all tiers with:
    - Cross-tier memory relationships and retrieval
    - Context-aware memory operations
    - Automatic memory lifecycle management
    - Performance optimization and caching
    - Memory consolidation and cleanup
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize multi-tier memory system."""
        self.config = config

        self.working_memory = WorkingMemoryManager(config.get("working_memory", {}))
        self.episodic_memory = EpisodicMemoryManager(config.get("episodic_memory", {}))
        self.semantic_memory = SemanticMemoryManager(config.get("semantic_memory", {}))
        self.procedural_memory = ProceduralMemoryManager(
            config.get("procedural_memory", {})
        )

        # System configuration
        self.enable_cross_tier_retrieval = config.get("enable_cross_tier", True)
        self.max_recall_items = config.get("max_recall_items", 10)
        self.memory_consolidation_interval = config.get(
            "consolidation_interval", 300
        )  # 5 minutes

        # Performance tracking
        self.total_operations = 0
        self.cross_tier_retrievals = 0
        self.consolidation_count = 0

        # Background tasks
        self._consolidation_task: asyncio.Task[None] | None = None

    def _measure_recall_result_tokens(self, recall: IntelligentRecall) -> int:
        """Measure token count of recall result using tiktoken.

        Measures a metadata summary dict (not full recall content) —
        see measurement_scope field in the log event.

        Args:
            recall: IntelligentRecall result to measure

        Returns:
            Token count (0 if telemetry disabled, tiktoken unavailable, or on error)
        """
        if not telemetry_enabled():
            return 0

        try:
            import json

            recall_dict = {
                "primary_results_count": len(recall.primary_results),
                "supporting_context": recall.supporting_context,
                "related_episodes_count": len(recall.related_episodes),
                "applicable_procedures_count": len(recall.applicable_procedures),
                "confidence_score": recall.confidence_score,
                "recall_reasoning": recall.recall_reasoning,
            }
            text = json.dumps(recall_dict, default=str)
            token_count = count_tokens(text)

            logger.info(
                "memory_recall_result_token_measurement",
                token_count=token_count,
                content_length_chars=len(text),
                primary_results_count=len(recall.primary_results),
                confidence_score=recall.confidence_score,
                measurement_scope="metadata_summary",
            )

            return token_count

        except (TypeError, ValueError) as e:
            logger.debug(
                "Failed to measure recall result tokens",
                error=str(e),
            )
            return 0

    async def initialize(self) -> None:
        """Initialize all memory tiers."""

        logger.info("Initializing multi-tier memory system...")

        await self.working_memory.initialize()
        await self.episodic_memory.initialize()
        await self.semantic_memory.initialize()
        await self.procedural_memory.initialize()

        # Start background consolidation task
        if self.memory_consolidation_interval > 0:
            self._consolidation_task = asyncio.create_task(self._consolidation_loop())

        logger.info("Multi-tier memory system initialized successfully")

    async def store_interaction(
        self,
        context: MemoryContext,
        interaction_data: dict[str, Any],
        performance_score: float | None = None,
    ) -> bool:
        """
        Store an interaction across appropriate memory tiers.

        Args:
            context: Memory context
            interaction_data: Interaction data to store
            performance_score: Optional performance score

        Returns:
            True if stored successfully
        """

        self.total_operations += 1

        # Store in working memory (conversation context)
        if context.session_id:
            success_working = await self._store_in_working_memory(
                context, interaction_data
            )
        else:
            success_working = True

        # Store in episodic memory (interaction history)
        success_episodic = await self._store_in_episodic_memory(
            context, interaction_data, performance_score
        )

        # Extract and store knowledge in semantic memory
        success_semantic = await self._extract_and_store_knowledge(
            context, interaction_data
        )

        # Learn procedures if applicable
        success_procedural = await self._learn_procedures(
            context, interaction_data, performance_score
        )

        return all(
            [
                success_working,
                success_episodic,
                success_semantic,
                success_procedural,
            ]
        )

    async def intelligent_recall(
        self, query: str, context: MemoryContext, max_results: int | None = None
    ) -> IntelligentRecall:
        """
        Perform intelligent memory recall across all tiers.

        Args:
            query: Query for memory recall
            context: Memory context
            max_results: Maximum results to return

        Returns:
            Intelligent recall results
        """

        self.total_operations += 1
        max_results = max_results or self.max_recall_items

        working_results: Any = []
        episodic_results: Any = []
        semantic_results: Any = []
        procedural_results: Any = []

        if self.enable_cross_tier_retrieval:
            self.cross_tier_retrievals += 1
            recall_tasks = [
                self._recall_from_working_memory(query, context),
                self._recall_from_episodic_memory(query, context),
                self._recall_from_semantic_memory(query, context),
                self._recall_from_procedural_memory(query, context),
            ]
            (
                working_results,
                episodic_results,
                semantic_results,
                procedural_results,
            ) = await asyncio.gather(*recall_tasks, return_exceptions=True)
        elif context.session_id:
            (working_results,) = await asyncio.gather(
                self._recall_from_working_memory(query, context),
                return_exceptions=True,
            )
        else:
            (semantic_results,) = await asyncio.gather(
                self._recall_from_semantic_memory(query, context),
                return_exceptions=True,
            )

        for i, result in enumerate(
            [
                working_results,
                episodic_results,
                semantic_results,
                procedural_results,
            ]
        ):
            if isinstance(result, BaseException):
                logger.error(f"Memory tier {i} retrieval failed: {result}")
                if i == 0:
                    working_results = []
                elif i == 1:
                    episodic_results = []
                elif i == 2:
                    semantic_results = []
                elif i == 3:
                    procedural_results = []

        recall = self._combine_and_rank_results(
            working_results if isinstance(working_results, list) else [],
            episodic_results if isinstance(episodic_results, list) else [],
            semantic_results if isinstance(semantic_results, list) else [],
            procedural_results if isinstance(procedural_results, list) else [],
            query,
            max_results,
        )

        self._measure_recall_result_tokens(recall)

        return recall

    async def get_conversation_context(
        self, session_id: str, *, organization_id: str | None = None
    ) -> ConversationContext | None:
        """Get conversation context from working memory."""
        return await self.working_memory.retrieve_conversation_context(
            session_id, organization_id=organization_id
        )

    async def update_conversation_context(
        self,
        session_id: str,
        updates: dict[str, Any],
        *,
        organization_id: str | None = None,
    ) -> bool:
        """Update conversation context in working memory."""
        return await self.working_memory.update_conversation_context(
            session_id, updates, organization_id=organization_id
        )

    async def add_message_to_context(
        self,
        session_id: str,
        message: dict[str, Any],
        *,
        organization_id: str | None = None,
    ) -> bool:
        """Add message to conversation context."""
        return await self.working_memory.add_message_to_context(
            session_id, message, organization_id=organization_id
        )

    async def store_agent_state(
        self,
        agent_id: str,
        state: dict[str, Any],
        session_id: str | None = None,
        *,
        organization_id: str | None = None,
    ) -> bool:
        """Store agent state in working memory."""
        return await self.working_memory.store_agent_state(
            agent_id, state, session_id, organization_id=organization_id
        )

    async def retrieve_agent_state(
        self,
        agent_id: str,
        session_id: str | None = None,
        *,
        organization_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Retrieve agent state from working memory."""
        return await self.working_memory.retrieve_agent_state(
            agent_id, session_id, organization_id=organization_id
        )

    async def store_knowledge(
        self,
        content: str,
        domain: str | None = None,
        source: str | None = None,
        confidence: float = 1.0,
        *,
        organization_id: str | None = None,
        user_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Store knowledge in semantic memory."""
        return await self.semantic_memory.store_knowledge(
            content,
            domain=domain,
            source=source,
            confidence=confidence,
            tags=tags,
            organization_id=organization_id,
            user_id=user_id,
            metadata=metadata,
        )

    async def retrieve_knowledge(
        self,
        query: str,
        domain: str | None = None,
        limit: int = 5,
        *,
        organization_id: str | None = None,
        user_id: str | None = None,
        min_similarity: float = 0.7,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant knowledge."""
        return await self.semantic_memory.retrieve_knowledge(
            query,
            domain=domain,
            limit=limit,
            min_similarity=min_similarity,
            organization_id=organization_id,
            user_id=user_id,
        )

    async def get_best_procedure(
        self,
        task_type: str,
        domain: str | None = None,
        agent_type: str | None = None,
        *,
        organization_id: str | None = None,
    ) -> Procedure | None:
        """Get best procedure for a task."""
        return await self.procedural_memory.get_best_procedure_for_task(
            task_type,
            domain=domain,
            agent_type=agent_type,
            organization_id=organization_id,
        )

    async def learn_from_interaction(
        self,
        context: MemoryContext,
        interaction_data: dict[str, Any],
        performance_score: float,
        success: bool,
    ) -> dict[str, Any]:
        """Learn from an interaction across all memory tiers."""

        results: dict[str, Any] = {
            "episodic_stored": False,
            "knowledge_extracted": False,
            "procedure_learned": False,
            "procedure_id": None,
        }

        # Store episodic memory
        episode = Episode(
            session_id=context.session_id or "unknown",
            organization_id=context.organization_id,
            user_id=context.user_id,
            agent_id=context.agent_id,
            domain=context.domain,
            event_type=EventType.LEARNING_EVENT,
            event_data=interaction_data,
            success=success,
            quality_score=performance_score,
            tags=context.tags,
            metadata={
                "organization_id": context.organization_id,
                "domain": context.domain,
                "task_type": context.task_type,
                "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
            },
        )

        results["episodic_stored"] = await self.episodic_memory.store_episode(episode)

        # Extract knowledge if successful interaction
        if success and performance_score > 0.7:
            knowledge_content = self._extract_knowledge_from_interaction(
                interaction_data
            )
            if knowledge_content:
                await self.semantic_memory.store_knowledge(
                    knowledge_content,
                    domain=context.domain,
                    source="learned_interaction",
                    confidence=performance_score,
                    organization_id=context.organization_id,
                    user_id=context.user_id,
                )
                results["knowledge_extracted"] = True

        # Learn procedure if applicable
        if interaction_data.get("steps") and success:
            procedure_id = await self.procedural_memory.learn_from_episode(
                {
                    **interaction_data,
                    "organization_id": context.organization_id,
                    "user_id": context.user_id,
                    "domain": context.domain,
                    "agent_type": context.agent_id,
                    "task_type": context.task_type,
                    "episode_id": episode.id,
                },
                performance_score,
                success,
            )

            if procedure_id:
                results["procedure_learned"] = True
                results["procedure_id"] = procedure_id

        return results

    async def consolidate_memory(self) -> dict[str, int]:
        """Perform memory consolidation across tiers."""

        consolidation_results = {
            "working_cleaned": 0,
            "episodic_cleaned": 0,
            "semantic_optimized": 0,
            "procedures_optimized": 0,
        }

        # Clean up expired working memory
        consolidation_results[
            "working_cleaned"
        ] = await self.working_memory.cleanup_expired()

        # Clean up old episodic memories
        consolidation_results[
            "episodic_cleaned"
        ] = await self.episodic_memory.cleanup_old_episodes()

        # Clean up old procedures
        consolidation_results[
            "procedures_optimized"
        ] = await self.procedural_memory.cleanup_old_procedures()

        # TODO: Implement semantic memory optimization
        # This could include:
        # - Removing duplicate knowledge
        # - Consolidating similar items
        # - Updating relevance scores

        self.consolidation_count += 1
        logger.info(f"Memory consolidation completed: {consolidation_results}")

        return consolidation_results

    async def get_memory_stats(self) -> dict[str, Any]:
        """Get comprehensive memory statistics."""

        working_stats = await self.working_memory.get_memory_stats()
        episodic_stats = await self.episodic_memory.get_memory_stats()
        semantic_stats = await self.semantic_memory.get_memory_stats()
        procedural_stats = await self.procedural_memory.get_memory_stats()

        return {
            "system": {
                "total_operations": self.total_operations,
                "cross_tier_retrievals": self.cross_tier_retrievals,
                "consolidation_count": self.consolidation_count,
                "cross_tier_enabled": self.enable_cross_tier_retrieval,
            },
            "working_memory": working_stats,
            "episodic_memory": episodic_stats,
            "semantic_memory": semantic_stats,
            "procedural_memory": procedural_stats,
        }

    async def purge_user_data(
        self, user_id: str, *, organization_id: str | None = None
    ) -> dict[str, int]:
        """Purge user-scoped data from every enabled memory tier.

        Raises ``MemoryPurgeIncompleteError`` if any configured backend fails
        or is unreachable so callers never misreport an incomplete erasure as 0.
        """
        deleted: dict[str, int] = {}
        failed_stores: dict[str, str] = {}

        tiers: tuple[tuple[str, Any], ...] = (
            ("working_memory", self.working_memory),
            ("episodic_memory", self.episodic_memory),
            ("semantic_memory", self.semantic_memory),
            ("procedural_memory", self.procedural_memory),
        )
        for name, manager in tiers:
            try:
                deleted[name] = await manager.delete_by_user_id(
                    user_id, organization_id=organization_id
                )
            except _PURGE_STORE_ERRORS as exc:
                logger.error(
                    "gdpr_memory_tier_purge_failed",
                    tier=name,
                    user_id=user_id,
                    error_type=type(exc).__name__,
                    exc_info=True,
                )
                failed_stores[name] = (
                    "store_unavailable"
                    if isinstance(exc, _BACKEND_UNAVAILABLE_ERRORS)
                    else "erasure_failed"
                )

        if failed_stores:
            raise MemoryPurgeIncompleteError(
                deleted=deleted, failed_stores=failed_stores
            )
        return deleted

    async def create_tenant_entry(
        self,
        *,
        organization_id: str,
        user_id: str,
        tier: str,
        content: str,
        domain: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store one org-scoped entry in the requested tier."""
        import uuid as _uuid

        safe_metadata = {
            k: v
            for k, v in (metadata or {}).items()
            if k not in {"organization_id", "user_id"}
        }
        safe_metadata["organization_id"] = organization_id
        safe_metadata["user_id"] = user_id
        safe_metadata["trust_classification"] = (
            TrustClassification.DERIVED_UNTRUSTED.value
        )
        if domain is not None:
            safe_metadata["domain"] = domain
        clean_tags = list(tags or [])
        created_at = datetime.now()

        if tier == MemoryTier.SEMANTIC.value:
            item_id = await self.semantic_memory.store_knowledge(
                content,
                domain=domain,
                tags=clean_tags,
                source="api",
                organization_id=organization_id,
                user_id=user_id,
                metadata=safe_metadata,
            )
            if not item_id:
                raise MemoryStoreUnavailableError(
                    "Failed to store semantic memory entry"
                )
            return {
                "id": item_id,
                "tier": tier,
                "content": content,
                "domain": domain,
                "tags": clean_tags,
                "created_at": created_at.isoformat(),
                "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                "metadata": safe_metadata,
            }

        if tier == MemoryTier.WORKING.value:
            key = str(_uuid.uuid4())
            ok = await self.working_memory.store(
                key,
                {
                    "content": content,
                    "domain": domain,
                    "organization_id": organization_id,
                    "user_id": user_id,
                },
                tags=clean_tags,
                metadata=safe_metadata,
                organization_id=organization_id,
                user_id=user_id,
            )
            if not ok:
                raise MemoryStoreUnavailableError(
                    "Failed to store working memory entry"
                )
            return {
                "id": key,
                "tier": tier,
                "content": content,
                "domain": domain,
                "tags": clean_tags,
                "created_at": created_at.isoformat(),
                "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                "metadata": safe_metadata,
            }

        if tier == MemoryTier.EPISODIC.value:
            episode = Episode(
                session_id=f"org:{organization_id}",
                organization_id=organization_id,
                user_id=user_id,
                domain=domain,
                event_type=EventType.USER_MESSAGE,
                event_data={"content": content},
                tags=clean_tags,
                metadata=safe_metadata,
            )
            ok = await self.episodic_memory.store_episode(episode)
            if not ok:
                raise MemoryStoreUnavailableError(
                    "Failed to store episodic memory entry"
                )
            return {
                "id": episode.id,
                "tier": tier,
                "content": content,
                "domain": domain,
                "tags": clean_tags,
                "created_at": episode.timestamp.isoformat(),
                "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                "metadata": safe_metadata,
            }

        if tier == MemoryTier.PROCEDURAL.value:
            procedure = Procedure(
                name=content[:120],
                procedure_type=ProcedureType.STRATEGY,
                organization_id=organization_id,
                user_id=user_id,
                domain=domain,
                parameters={"content": content},
                tags=clean_tags,
                metadata=safe_metadata,
            )
            ok = await self.procedural_memory.store_procedure(procedure)
            if not ok:
                raise MemoryStoreUnavailableError(
                    "Failed to store procedural memory entry"
                )
            return {
                "id": procedure.id,
                "tier": tier,
                "content": content,
                "domain": domain,
                "tags": clean_tags,
                "created_at": procedure.created_at.isoformat(),
                "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                "metadata": safe_metadata,
            }

        raise ValueError(f"Unsupported memory tier: {tier}")

    async def list_tenant_entries(
        self,
        *,
        organization_id: str,
        tier: str | None = None,
        domain: str | None = None,
        query: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List or search tenant-scoped memory entries across one or all tiers."""
        selected_tiers = {tier} if tier is not None else {t.value for t in MemoryTier}
        entries: list[dict[str, Any]] = []
        needle = query.strip().lower() if query else None

        if MemoryTier.SEMANTIC.value in selected_tiers and self.semantic_memory.enabled:
            if needle:
                semantic_hits = await self.semantic_memory.retrieve_knowledge(
                    needle,
                    domain=domain,
                    limit=limit,
                    min_similarity=0.0,
                    organization_id=organization_id,
                )
                for hit in semantic_hits:
                    entries.append(
                        {
                            "id": str(hit["id"]),
                            "tier": MemoryTier.SEMANTIC.value,
                            "content": str(hit["content"]),
                            "domain": hit.get("domain"),
                            "tags": list(hit.get("tags") or []),
                            "created_at": str(hit["created_at"]),
                            "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                            "metadata": {
                                "embedding_provenance": hit.get("embedding_provenance"),
                                "similarity": hit.get("similarity"),
                                "source": hit.get("source"),
                            },
                        }
                    )
            else:
                semantic_items = await self.semantic_memory.list_items(
                    organization_id=organization_id,
                    domain=domain,
                    limit=limit,
                )
                for item in semantic_items:
                    entries.append(self._serialize_semantic_item(item))

        if MemoryTier.WORKING.value in selected_tiers and self.working_memory.enabled:
            working_items = await self.working_memory.list_items(
                organization_id=organization_id,
                limit=limit,
            )
            for working_item in working_items:
                entry = self._serialize_working_item(working_item)
                if domain is not None and entry["domain"] != domain:
                    continue
                if needle and needle not in entry["content"].lower():
                    continue
                entries.append(entry)

        if MemoryTier.EPISODIC.value in selected_tiers and self.episodic_memory.enabled:
            try:
                episodes = await self.episodic_memory.retrieve_episodes(
                    EpisodeQuery(
                        organization_id=organization_id,
                        domain=domain,
                        limit=limit,
                    )
                )
            except _BACKEND_UNAVAILABLE_ERRORS as exc:
                raise MemoryStoreUnavailableError(
                    "Episodic memory backend is unavailable"
                ) from exc
            for episode in episodes:
                entry = self._serialize_episode(episode)
                if needle and needle not in entry["content"].lower():
                    continue
                entries.append(entry)

        if (
            MemoryTier.PROCEDURAL.value in selected_tiers
            and self.procedural_memory.enabled
        ):
            procedures = await self.procedural_memory.retrieve_procedures(
                ProcedureQuery(
                    organization_id=organization_id,
                    domain=domain,
                    limit=limit,
                )
            )
            for procedure in procedures:
                entry = self._serialize_procedure(procedure)
                if needle and needle not in entry["content"].lower():
                    continue
                entries.append(entry)

        entries.sort(key=lambda item: item["created_at"], reverse=True)
        return entries[:limit]

    async def get_tenant_entry(
        self,
        entry_id: str,
        *,
        organization_id: str,
        tier: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch one memory entry only if owned by ``organization_id``."""
        selected = {tier} if tier is not None else {t.value for t in MemoryTier}

        if MemoryTier.SEMANTIC.value in selected and self.semantic_memory.enabled:
            item = await self.semantic_memory.get_item(
                entry_id, organization_id=organization_id
            )
            if item is not None:
                return self._serialize_semantic_item(item)

        if MemoryTier.WORKING.value in selected and self.working_memory.enabled:
            w_item = await self.working_memory.get_item(
                entry_id, organization_id=organization_id
            )
            if w_item is not None:
                return self._serialize_working_item(w_item)

        if MemoryTier.EPISODIC.value in selected and self.episodic_memory.enabled:
            try:
                episode = await self.episodic_memory.get_episode(
                    entry_id, organization_id=organization_id
                )
            except _BACKEND_UNAVAILABLE_ERRORS as exc:
                raise MemoryStoreUnavailableError(
                    "Episodic memory backend is unavailable"
                ) from exc
            if episode is not None:
                return self._serialize_episode(episode)

        if MemoryTier.PROCEDURAL.value in selected and self.procedural_memory.enabled:
            procedure = await self.procedural_memory.get_procedure(
                entry_id, organization_id=organization_id
            )
            if procedure is not None:
                return self._serialize_procedure(procedure)

        return None

    async def delete_tenant_entry(
        self,
        entry_id: str,
        *,
        organization_id: str,
        tier: str | None = None,
    ) -> bool:
        """Delete one memory entry only if owned by ``organization_id``."""
        selected = {tier} if tier is not None else {t.value for t in MemoryTier}

        if (
            MemoryTier.SEMANTIC.value in selected
            and self.semantic_memory.enabled
            and await self.semantic_memory.delete_item(
                entry_id, organization_id=organization_id
            )
        ):
            return True

        if (
            MemoryTier.WORKING.value in selected
            and self.working_memory.enabled
            and await self.working_memory.delete(
                entry_id, organization_id=organization_id
            )
        ):
            return True

        if MemoryTier.EPISODIC.value in selected and self.episodic_memory.enabled:
            try:
                deleted_ep = await self.episodic_memory.delete_episode(
                    entry_id, organization_id=organization_id
                )
            except _BACKEND_UNAVAILABLE_ERRORS as exc:
                raise MemoryStoreUnavailableError(
                    "Episodic memory backend is unavailable"
                ) from exc
            if deleted_ep:
                return True

        return bool(
            MemoryTier.PROCEDURAL.value in selected
            and self.procedural_memory.enabled
            and await self.procedural_memory.delete_procedure(
                entry_id, organization_id=organization_id
            )
        )

    @staticmethod
    def _serialize_semantic_item(item: Any) -> dict[str, Any]:
        return {
            "id": item.id,
            "tier": MemoryTier.SEMANTIC.value,
            "content": item.content,
            "domain": item.domain,
            "tags": list(item.tags),
            "created_at": item.created_at.isoformat(),
            "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
            "metadata": {
                **item.metadata,
                "embedding_provenance": item.embedding_provenance,
                "source": item.source,
            },
        }

    @staticmethod
    def _serialize_working_item(item: Any) -> dict[str, Any]:
        content = (
            str(item.value.get("content", item.value))
            if isinstance(item.value, dict)
            else str(item.value)
        )
        domain = item.metadata.get("domain") or (
            item.value.get("domain") if isinstance(item.value, dict) else None
        )
        return {
            "id": item.key,
            "tier": MemoryTier.WORKING.value,
            "content": content,
            "domain": domain,
            "tags": list(item.tags),
            "created_at": item.created_at.isoformat(),
            "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
            "metadata": dict(item.metadata),
        }

    @staticmethod
    def _serialize_episode(episode: Episode) -> dict[str, Any]:
        content = (
            str(episode.event_data.get("content"))
            if "content" in episode.event_data
            else str(episode.event_data)
        )
        return {
            "id": episode.id,
            "tier": MemoryTier.EPISODIC.value,
            "content": content,
            "domain": episode.domain or episode.metadata.get("domain"),
            "tags": list(episode.tags),
            "created_at": episode.timestamp.isoformat(),
            "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
            "metadata": {
                **episode.metadata,
                "event_type": episode.event_type.value,
                "quality_score": episode.quality_score,
            },
        }

    @staticmethod
    def _serialize_procedure(procedure: Procedure) -> dict[str, Any]:
        content = str(procedure.parameters.get("content") or procedure.name)
        return {
            "id": procedure.id,
            "tier": MemoryTier.PROCEDURAL.value,
            "content": content,
            "domain": procedure.domain,
            "tags": list(procedure.tags),
            "created_at": procedure.created_at.isoformat(),
            "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
            "metadata": {
                **procedure.metadata,
                "name": procedure.name,
                "procedure_type": procedure.procedure_type.value,
                "confidence": procedure.confidence,
                "usage_count": procedure.usage_count,
            },
        }

    async def _store_in_working_memory(
        self, context: MemoryContext, interaction_data: dict[str, Any]
    ) -> bool:
        """Store interaction in working memory."""

        if not context.session_id:
            return True  # No session to store

        conv_context = await self.working_memory.retrieve_conversation_context(
            context.session_id,
            organization_id=context.organization_id,
        )

        if not conv_context:
            conv_context = ConversationContext(
                session_id=context.session_id,
                organization_id=context.organization_id,
                user_id=context.user_id,
                agent_id=context.agent_id,
            )

        message = {
            "type": "interaction",
            "data": interaction_data,
            "timestamp": datetime.now().isoformat(),
        }

        conv_context.messages.append(message)

        return await self.working_memory.store_conversation_context(conv_context)

    async def _store_in_episodic_memory(
        self,
        context: MemoryContext,
        interaction_data: dict[str, Any],
        performance_score: float | None,
    ) -> bool:
        """Store interaction in episodic memory."""

        episode = Episode(
            session_id=context.session_id or "unknown",
            organization_id=context.organization_id,
            user_id=context.user_id,
            agent_id=context.agent_id,
            domain=context.domain,
            event_type=EventType.AGENT_RESPONSE,  # Default type
            event_data=interaction_data,
            quality_score=performance_score,
            tags=context.tags,
            metadata={
                "organization_id": context.organization_id,
                "domain": context.domain,
                "task_type": context.task_type,
                "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
            },
        )

        return await self.episodic_memory.store_episode(episode)

    async def _extract_and_store_knowledge(
        self, context: MemoryContext, interaction_data: dict[str, Any]
    ) -> bool:
        """Extract and store knowledge from interaction."""

        # Simple knowledge extraction (could be enhanced with NLP)
        knowledge_content = self._extract_knowledge_from_interaction(interaction_data)

        if knowledge_content:
            knowledge_id = await self.semantic_memory.store_knowledge(
                knowledge_content,
                domain=context.domain,
                source="interaction",
                confidence=0.8,
                organization_id=context.organization_id,
                user_id=context.user_id,
            )
            return bool(knowledge_id)

        return True  # No knowledge to extract is not a failure

    async def _learn_procedures(
        self,
        context: MemoryContext,
        interaction_data: dict[str, Any],
        performance_score: float | None,
    ) -> bool:
        """Learn procedures from interaction."""

        # Only learn if there are steps and good performance
        if (
            not interaction_data.get("steps")
            or not performance_score
            or performance_score < 0.7
        ):
            return True

        episode_data = {
            **interaction_data,
            "organization_id": context.organization_id,
            "user_id": context.user_id,
            "domain": context.domain,
            "agent_type": context.agent_id,
            "task_type": context.task_type,
        }

        procedure_id = await self.procedural_memory.learn_from_episode(
            episode_data, performance_score, True
        )

        return bool(procedure_id)

    def _extract_knowledge_from_interaction(
        self, interaction_data: dict[str, Any]
    ) -> str | None:
        """Extract knowledge content from interaction data."""

        # Simple extraction - look for knowledge indicators
        if "result" in interaction_data:
            result = interaction_data["result"]
            if isinstance(result, str) and len(result) > 50:
                return result

        if "summary" in interaction_data:
            summary = interaction_data["summary"]
            if isinstance(summary, str):
                return summary

        if "insights" in interaction_data:
            insights = interaction_data["insights"]
            if isinstance(insights, list):
                return ". ".join(str(i) for i in insights)
            elif isinstance(insights, str):
                return insights

        return None

    async def _recall_from_working_memory(
        self, query: str, context: MemoryContext
    ) -> list[MemoryResult]:
        results = []

        if context.session_id:
            conv_context = await self.working_memory.retrieve_conversation_context(
                context.session_id,
                organization_id=context.organization_id,
            )

            if conv_context:
                # Simple relevance check on recent messages
                query_lower = query.lower()

                for message in conv_context.messages[-10:]:  # Last 10 messages
                    message_content = str(message.get("data", message))
                    if any(
                        word in message_content.lower() for word in query_lower.split()
                    ):
                        result = MemoryResult(
                            tier=MemoryTier.WORKING,
                            content=message,
                            relevance_score=0.8,  # High relevance for working memory
                            timestamp=datetime.fromisoformat(
                                message.get("timestamp", datetime.now().isoformat())
                            ),
                            metadata={
                                "session_id": context.session_id,
                                "organization_id": context.organization_id,
                                "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                            },
                            trust_classification=TrustClassification.DERIVED_UNTRUSTED,
                        )
                        results.append(result)

        return results

    async def _recall_from_episodic_memory(
        self, query: str, context: MemoryContext
    ) -> list[MemoryResult]:
        results = []

        # Query recent episodes
        episode_query = EpisodeQuery(
            organization_id=context.organization_id,
            user_id=context.user_id,
            agent_id=context.agent_id,
            domain=context.domain,
            start_time=datetime.now() - timedelta(days=7),
            limit=5,
        )

        episodes = await self.episodic_memory.retrieve_episodes(episode_query)

        # Simple relevance matching
        query_lower = query.lower()

        for episode in episodes:
            episode_content = str(episode.event_data)
            if any(word in episode_content.lower() for word in query_lower.split()):
                result = MemoryResult(
                    tier=MemoryTier.EPISODIC,
                    content=episode,
                    relevance_score=0.6,  # Medium relevance
                    timestamp=episode.timestamp,
                    metadata={
                        "episode_id": episode.id,
                        "organization_id": episode.organization_id,
                        "domain": episode.domain,
                        "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                    },
                    trust_classification=TrustClassification.DERIVED_UNTRUSTED,
                )
                results.append(result)

        return results

    async def _recall_from_semantic_memory(
        self, query: str, context: MemoryContext
    ) -> list[MemoryResult]:
        results = []

        knowledge_items = await self.semantic_memory.retrieve_knowledge(
            query,
            domain=context.domain,
            limit=3,
            organization_id=context.organization_id,
            user_id=context.user_id,
        )

        for item in knowledge_items:
            result = MemoryResult(
                tier=MemoryTier.SEMANTIC,
                content=item,
                relevance_score=item["similarity"],
                timestamp=datetime.fromisoformat(item["created_at"]),
                metadata={
                    "domain": item["domain"],
                    "organization_id": item.get("organization_id"),
                    "embedding_provenance": item.get("embedding_provenance"),
                    "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                },
                trust_classification=TrustClassification.DERIVED_UNTRUSTED,
            )
            results.append(result)

        return results

    async def _recall_from_procedural_memory(
        self, query: str, context: MemoryContext
    ) -> list[MemoryResult]:
        results = []

        if context.task_type:
            procedure = await self.procedural_memory.get_best_procedure_for_task(
                context.task_type,
                domain=context.domain,
                agent_type=context.agent_id,
                organization_id=context.organization_id,
            )

            if procedure:
                result = MemoryResult(
                    tier=MemoryTier.PROCEDURAL,
                    content=procedure,
                    relevance_score=procedure.confidence,
                    timestamp=procedure.last_updated,
                    metadata={
                        "procedure_id": procedure.id,
                        "organization_id": procedure.organization_id,
                        "domain": procedure.domain,
                        "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                    },
                    trust_classification=TrustClassification.DERIVED_UNTRUSTED,
                )
                results.append(result)

        return results

    def _combine_and_rank_results(
        self,
        working_results: list[MemoryResult],
        episodic_results: list[MemoryResult],
        semantic_results: list[MemoryResult],
        procedural_results: list[MemoryResult],
        query: str,
        max_results: int,
    ) -> IntelligentRecall:
        """Combine and rank results from all memory tiers."""

        # Combine all results
        all_results = (
            working_results + episodic_results + semantic_results + procedural_results
        )

        # Sort by relevance score and recency
        all_results.sort(
            key=lambda r: (r.relevance_score, r.timestamp.timestamp()), reverse=True
        )

        # Take top results
        primary_results = all_results[:max_results]

        # Extract supporting context
        supporting_context = {
            "working_memory_items": len(working_results),
            "episodic_episodes": len(episodic_results),
            "semantic_knowledge": len(semantic_results),
            "applicable_procedures": len(procedural_results),
        }

        # Extract related episodes and procedures
        related_episodes = [
            r.content for r in episodic_results if isinstance(r.content, Episode)
        ]
        applicable_procedures = [
            r.content for r in procedural_results if isinstance(r.content, Procedure)
        ]

        confidence = min(
            len(primary_results) / max_results * 0.5  # Quantity factor
            + sum(r.relevance_score for r in primary_results)
            / max(len(primary_results), 1)
            * 0.5,  # Quality factor
            1.0,
        )

        # Generate reasoning
        reasoning = f"Retrieved {len(primary_results)} relevant items from "
        active_tiers = []
        if working_results:
            active_tiers.append("working memory")
        if episodic_results:
            active_tiers.append("episodic memory")
        if semantic_results:
            active_tiers.append("semantic knowledge")
        if procedural_results:
            active_tiers.append("learned procedures")
        reasoning += ", ".join(active_tiers)

        return IntelligentRecall(
            primary_results=primary_results,
            supporting_context=supporting_context,
            related_episodes=related_episodes,
            applicable_procedures=applicable_procedures,
            confidence_score=confidence,
            recall_reasoning=reasoning,
        )

    async def _consolidation_loop(self) -> None:
        """Background memory consolidation loop."""

        while True:
            try:
                await asyncio.sleep(self.memory_consolidation_interval)
                await self.consolidate_memory()
            except asyncio.CancelledError:
                break
            except _PURGE_STORE_ERRORS as e:
                logger.error(f"Memory consolidation error: {e}")

    async def close(self) -> None:
        """Close memory system and cleanup resources."""

        if self._consolidation_task:
            self._consolidation_task.cancel()

        # Close all memory managers
        await self.working_memory.close()
        await self.episodic_memory.close()
        await self.semantic_memory.close()
        # Procedural memory doesn't need explicit closing


__all__ = [
    "IntelligentRecall",
    "MemoryContext",
    "MemoryPurgeIncompleteError",
    "MemoryResult",
    "MemoryTier",
    "MultiTierMemorySystem",
]
