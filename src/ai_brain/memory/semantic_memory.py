"""
Semantic Memory Manager

Manages semantic memory for storing and retrieving knowledge using vector
similarity search (Qdrant REST or optional qdrant-client, with deterministic
offline embeddings and graceful fallback).
"""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from structlog import get_logger

from src.ai_brain.memory.qdrant_http import (
    MemoryStoreUnavailableError,
    QdrantHTTPClient,
)
from src.core.contracts.trust import TrustClassification

logger = get_logger()

# Optional vector-storage backend. Install with: pip install ".[vector]"
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None
    logger.warning("sentence-transformers not available - using fallback embeddings")

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
except ImportError:
    QdrantClient = None
    models = None

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
DETERMINISTIC_EMBEDDING_PROVENANCE = "deterministic_hash_v1"


@dataclass
class SemanticItem:
    """Individual item stored in semantic memory."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # Tenant ownership
    organization_id: str | None = None
    user_id: str | None = None

    # Knowledge organization
    domain: str | None = None
    category: str | None = None
    tags: list[str] = field(default_factory=list)

    # Temporal information
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    access_count: int = 0

    # Quality, relevance, and provenance
    confidence_score: float = 1.0
    source: str | None = None
    verified: bool = False
    embedding_provenance: str = DETERMINISTIC_EMBEDDING_PROVENANCE
    trust_classification: str = TrustClassification.DERIVED_UNTRUSTED.value


@dataclass
class SemanticQuery:
    """Query parameters for semantic search."""

    query_text: str = ""
    query_embedding: list[float] | None = None
    organization_id: str | None = None
    user_id: str | None = None
    domain: str | None = None
    categories: list[str] | None = None
    tags: list[str] | None = None
    min_confidence: float = 0.0
    limit: int = 10
    similarity_threshold: float = 0.7


@dataclass
class SemanticResult:
    """Result from semantic search."""

    item: SemanticItem
    similarity_score: float
    relevance_explanation: str = ""


class SemanticMemoryManager:
    """Manages semantic memory using Qdrant vector similarity search with fallback."""

    def __init__(self, config: dict[str, Any]):
        """Initialize semantic memory manager."""
        self.config = config
        self.enabled: bool = bool(config.get("enabled", True))

        # Vector database configuration
        self._qdrant_configured: bool = bool(config.get("vector_db_url"))
        self.vector_db_url: str = config.get("vector_db_url", "http://localhost:6333")
        self.collection_name: str = config.get("collection_name", "cerebro_semantic")
        self.embedding_dimension: int = int(config.get("embedding_dimension", 384))
        self._qdrant_timeout: float = float(config.get("timeout", 2.0))

        # Embedding model configuration
        self.embedding_model_name: str = config.get(
            "embedding_model", "all-MiniLM-L6-v2"
        )
        self.embedding_provenance: str = DETERMINISTIC_EMBEDDING_PROVENANCE

        self.embedding_model: Any = None
        self.vector_client: Any = None
        self._collection_ready: bool = False

        # Fallback storage
        self._fallback_storage: list[SemanticItem] = []

        # Performance tracking
        self.store_count = 0
        self.search_count = 0

    def _require_vector_client_if_configured(self) -> None:
        """Fail closed when Qdrant is configured but the client is absent."""
        if self._qdrant_configured and self.vector_client is None:
            raise MemoryStoreUnavailableError(
                "Qdrant vector store is configured but unavailable"
            )

    async def _ensure_http_collection_ready(self) -> None:
        """Lazily ensure the Qdrant collection exists after a startup outage."""
        if (
            isinstance(self.vector_client, QdrantHTTPClient)
            and not self._collection_ready
        ):
            await self.vector_client.ensure_collection(
                self.collection_name, self.embedding_dimension
            )
            self._collection_ready = True

    async def initialize(self) -> None:
        """Initialize the semantic memory system."""
        if not self.enabled:
            logger.info("Semantic memory is disabled by configuration")
            return

        if SentenceTransformer:
            try:
                self.embedding_model = SentenceTransformer(self.embedding_model_name)
                self.embedding_provenance = (
                    f"sentence_transformer:{self.embedding_model_name}"
                )
                logger.info(f"Initialized embedding model: {self.embedding_model_name}")
            except (OSError, RuntimeError, ValueError) as e:
                logger.error(f"Failed to load embedding model: {e}")
                self.embedding_model = None
                self.embedding_provenance = DETERMINISTIC_EMBEDDING_PROVENANCE

        if QdrantClient and models:
            try:
                self.vector_client = QdrantClient(url=self.vector_db_url)
                await self._ensure_collection_exists()
                self._collection_ready = True
                logger.info("Semantic memory initialized with Qdrant client")
            except (OSError, RuntimeError, ValueError) as e:
                logger.error(f"Failed to connect to vector database: {e}")
                self.vector_client = None
        elif self._qdrant_configured:
            # Keep the HTTP client attached even if Qdrant is down at startup so
            # API writes never silently divert into process-local RAM and can
            # reconnect automatically once Qdrant becomes reachable.
            http_client = QdrantHTTPClient(
                self.vector_db_url, timeout=self._qdrant_timeout
            )
            self.vector_client = http_client
            self._collection_ready = False
            try:
                if await http_client.ready():
                    await http_client.ensure_collection(
                        self.collection_name, self.embedding_dimension
                    )
                    self._collection_ready = True
                    logger.info(
                        "Semantic memory initialized with Qdrant HTTP",
                        url=self.vector_db_url,
                        collection=self.collection_name,
                    )
                else:
                    logger.warning(
                        "Qdrant not ready during semantic memory init; client will retry on demand",
                        url=self.vector_db_url,
                    )
            except (MemoryStoreUnavailableError, OSError) as e:
                logger.warning(
                    "Qdrant unavailable during semantic memory init; client will retry on demand",
                    error=str(e),
                )

        if not self.vector_client and not self._qdrant_configured:
            logger.warning("Using fallback storage for semantic memory")

    async def store(self, item: SemanticItem) -> bool:
        """Store an item in semantic memory."""
        if not self.enabled:
            return False

        self._require_vector_client_if_configured()

        try:
            item.trust_classification = TrustClassification.DERIVED_UNTRUSTED.value
            if item.organization_id is None and isinstance(item.metadata, dict):
                item.organization_id = item.metadata.get("organization_id")
            if item.user_id is None and isinstance(item.metadata, dict):
                item.user_id = item.metadata.get("user_id")

            if not item.embedding and item.content:
                item.embedding = await self._generate_embedding(item.content)
                item.embedding_provenance = self.embedding_provenance

            if self.vector_client and item.embedding:
                await self._ensure_http_collection_ready()
                await self._store_vector_db(item)
            else:
                self._store_fallback(item)

            self.store_count += 1
            logger.debug(f"Stored semantic item: {item.id}")
            return True

        except MemoryStoreUnavailableError:
            raise
        except (OSError, TypeError, ValueError) as e:
            logger.error(f"Failed to store semantic item {item.id}: {e}")
            return False

    async def search(self, query: SemanticQuery) -> list[SemanticResult]:
        """Search semantic memory for relevant items."""
        if not self.enabled:
            return []

        self._require_vector_client_if_configured()

        try:
            if not query.query_embedding and query.query_text:
                query.query_embedding = await self._generate_embedding(query.query_text)

            if self.vector_client and query.query_embedding:
                await self._ensure_http_collection_ready()
                results = await self._search_vector_db(query)
            else:
                results = self._search_fallback(query)

            self.search_count += 1
            logger.debug(f"Semantic search returned {len(results)} results")
            return results

        except MemoryStoreUnavailableError:
            raise
        except (OSError, TypeError, ValueError) as e:
            logger.error(f"Failed to search semantic memory: {e}")
            return []

    async def store_knowledge(
        self,
        content: str,
        domain: str | None = None,
        category: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        confidence: float = 1.0,
        *,
        organization_id: str | None = None,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Store knowledge in semantic memory."""
        item_metadata = dict(metadata or {})
        if organization_id is not None:
            item_metadata["organization_id"] = organization_id
        if user_id is not None:
            item_metadata["user_id"] = user_id
        item_metadata["trust_classification"] = (
            TrustClassification.DERIVED_UNTRUSTED.value
        )

        item = SemanticItem(
            content=content,
            organization_id=organization_id,
            user_id=user_id,
            domain=domain,
            category=category,
            tags=tags or [],
            source=source,
            confidence_score=confidence,
            verified=confidence > 0.8,
            metadata=item_metadata,
            embedding_provenance=self.embedding_provenance,
            trust_classification=TrustClassification.DERIVED_UNTRUSTED.value,
        )

        success = await self.store(item)
        return item.id if success else ""

    async def retrieve_knowledge(
        self,
        query: str,
        domain: str | None = None,
        limit: int = 5,
        min_similarity: float = 0.7,
        *,
        organization_id: str | None = None,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant knowledge for a query."""
        search_query = SemanticQuery(
            query_text=query,
            organization_id=organization_id,
            user_id=user_id,
            domain=domain,
            limit=limit,
            similarity_threshold=min_similarity,
        )

        results = await self.search(search_query)

        knowledge_items = []
        for result in results:
            knowledge_items.append(
                {
                    "id": result.item.id,
                    "content": result.item.content,
                    "similarity": result.similarity_score,
                    "domain": result.item.domain,
                    "category": result.item.category,
                    "tags": result.item.tags,
                    "source": result.item.source,
                    "confidence": result.item.confidence_score,
                    "created_at": result.item.created_at.isoformat(),
                    "organization_id": result.item.organization_id,
                    "embedding_provenance": result.item.embedding_provenance,
                    "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
                }
            )

        return knowledge_items

    async def list_items(
        self,
        *,
        organization_id: str,
        domain: str | None = None,
        limit: int = 50,
    ) -> list[SemanticItem]:
        """List semantic items scoped strictly to ``organization_id``."""
        if not self.enabled:
            return []

        self._require_vector_client_if_configured()

        if isinstance(self.vector_client, QdrantHTTPClient):
            await self._ensure_http_collection_ready()
            qdrant_filter = self._build_http_filter(
                organization_id=organization_id,
                domain=domain,
            )
            points = await self.vector_client.scroll(
                self.collection_name,
                query_filter=qdrant_filter,
                limit=limit,
            )
            items = [self._item_from_payload(p.id, p.payload) for p in points]
            return [
                item
                for item in items
                if item.organization_id == organization_id
                and (domain is None or item.domain == domain)
            ][:limit]

        items = [
            item
            for item in self._fallback_storage
            if item.organization_id == organization_id
            and (domain is None or item.domain == domain)
        ]
        items.sort(key=lambda entry: entry.created_at, reverse=True)
        return items[:limit]

    async def get_item(
        self,
        item_id: str,
        *,
        organization_id: str,
    ) -> SemanticItem | None:
        """Retrieve a single semantic item only if owned by ``organization_id``."""
        if not self.enabled:
            return None

        self._require_vector_client_if_configured()

        if isinstance(self.vector_client, QdrantHTTPClient):
            await self._ensure_http_collection_ready()
            point = await self.vector_client.get_point(self.collection_name, item_id)
            if point is None:
                return None
            item = self._item_from_payload(point.id, point.payload)
            return item if item.organization_id == organization_id else None

        for item in self._fallback_storage:
            if item.id == item_id:
                return item if item.organization_id == organization_id else None
        return None

    async def update_item(
        self,
        item_id: str,
        updates: dict[str, Any],
        *,
        organization_id: str | None = None,
    ) -> bool:
        """Update an existing semantic memory item (tenant-checked when org given)."""
        # Access .items() eagerly so invalid update payloads raise immediately.
        update_pairs = list(updates.items())
        self._require_vector_client_if_configured()

        if isinstance(self.vector_client, QdrantHTTPClient):
            await self._ensure_http_collection_ready()
            point = await self.vector_client.get_point(self.collection_name, item_id)
            if point is None:
                return False
            item = self._item_from_payload(point.id, point.payload)
            if organization_id is not None and item.organization_id != organization_id:
                return False
            for key, value in update_pairs:
                if key in {"id", "organization_id", "user_id"}:
                    continue
                if hasattr(item, key):
                    setattr(item, key, value)
            if "content" in updates or not point.vector:
                item.embedding = await self._generate_embedding(item.content)
                item.embedding_provenance = self.embedding_provenance
            else:
                item.embedding = point.vector
            await self._store_vector_db(item)
            return True

        if self.vector_client:
            return False

        for item in self._fallback_storage:
            if item.id == item_id:
                if (
                    organization_id is not None
                    and item.organization_id != organization_id
                ):
                    return False
                for key, value in update_pairs:
                    if key in {"id", "organization_id", "user_id"}:
                        continue
                    if hasattr(item, key):
                        setattr(item, key, value)
                if "content" in updates:
                    item.embedding = await self._generate_embedding(item.content)
                    item.embedding_provenance = self.embedding_provenance
                return True
        return False

    async def delete_item(
        self,
        item_id: str,
        *,
        organization_id: str | None = None,
    ) -> bool:
        """Delete an item from semantic memory (tenant-checked when org given)."""
        self._require_vector_client_if_configured()
        try:
            if isinstance(self.vector_client, QdrantHTTPClient):
                await self._ensure_http_collection_ready()
                point = await self.vector_client.get_point(
                    self.collection_name, item_id
                )
                if point is None:
                    return False
                item = self._item_from_payload(point.id, point.payload)
                if (
                    organization_id is not None
                    and item.organization_id != organization_id
                ):
                    return False
                deleted = await self.vector_client.delete_points(
                    self.collection_name, [item_id]
                )
                return deleted > 0

            if self.vector_client:
                await self.vector_client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=[item_id]),
                )
                return True

            for index, item in enumerate(self._fallback_storage):
                if item.id == item_id:
                    if (
                        organization_id is not None
                        and item.organization_id != organization_id
                    ):
                        return False
                    del self._fallback_storage[index]
                    return True
            return False

        except MemoryStoreUnavailableError:
            raise
        except (OSError, TypeError, ValueError) as e:
            logger.error(f"Failed to delete semantic item {item_id}: {e}")
            return False

    async def delete_by_user_id(
        self,
        user_id: str,
        *,
        organization_id: str | None = None,
    ) -> int:
        """Delete semantic items and Qdrant vectors associated with a user.

        Drains all pages without a hard point cap and raises
        ``MemoryStoreUnavailableError`` if Qdrant is configured and unreachable.
        """
        if not self.enabled:
            return 0

        self._require_vector_client_if_configured()

        if isinstance(self.vector_client, QdrantHTTPClient):
            await self._ensure_http_collection_ready()
            qdrant_filter = self._build_http_filter(
                organization_id=organization_id,
                user_id=user_id,
            )
            total_deleted = 0
            page_size = 1000
            while True:
                batch, _next_offset = await self.vector_client.scroll_page(
                    self.collection_name,
                    query_filter=qdrant_filter,
                    limit=page_size,
                    offset=None,
                )
                if not batch:
                    break
                ids_to_delete = [point.id for point in batch]
                deleted_now = await self.vector_client.delete_points(
                    self.collection_name, ids_to_delete
                )
                total_deleted += deleted_now
                if deleted_now == 0:
                    break
            return total_deleted

        if self.vector_client is not None:
            qdrant_filter = self._build_qdrant_filter(
                SemanticQuery(organization_id=organization_id, user_id=user_id)
            )
            total_deleted = 0
            scroll_fn = getattr(self.vector_client, "scroll", None)
            if callable(scroll_fn):
                while True:
                    scroll_result = await scroll_fn(
                        collection_name=self.collection_name,
                        scroll_filter=qdrant_filter,
                        limit=1000,
                        with_payload=False,
                        with_vectors=False,
                    )
                    points = (
                        scroll_result[0]
                        if isinstance(scroll_result, tuple)
                        else scroll_result
                    )
                    ids = [getattr(point, "id", point) for point in (points or [])]
                    if not ids:
                        break
                    selector = (
                        models.PointIdsList(points=ids)
                        if models is not None
                        else {"points": ids}
                    )
                    await self.vector_client.delete(
                        collection_name=self.collection_name,
                        points_selector=selector,
                    )
                    total_deleted += len(ids)
                return total_deleted

            count_fn = getattr(self.vector_client, "count", None)
            matched_count = 0
            if callable(count_fn):
                counted = await count_fn(
                    collection_name=self.collection_name,
                    count_filter=qdrant_filter,
                    exact=True,
                )
                matched_count = int(getattr(counted, "count", counted) or 0)
            if matched_count == 0 and callable(count_fn):
                return 0
            selector = (
                models.FilterSelector(filter=qdrant_filter)
                if models is not None
                else {"filter": qdrant_filter}
            )
            await self.vector_client.delete(
                collection_name=self.collection_name,
                points_selector=selector,
            )
            return matched_count

        original_count = len(self._fallback_storage)
        self._fallback_storage = [
            item
            for item in self._fallback_storage
            if not self._matches_user(item, user_id, organization_id=organization_id)
        ]
        return original_count - len(self._fallback_storage)

    @staticmethod
    def _matches_user(
        item: SemanticItem,
        user_id: str,
        *,
        organization_id: str | None = None,
    ) -> bool:
        item_user = item.user_id or item.metadata.get("user_id")
        if item_user != user_id:
            return False
        if organization_id is not None:
            item_org = item.organization_id or item.metadata.get("organization_id")
            if item_org != organization_id:
                return False
        return True

    async def get_memory_stats(self) -> dict[str, Any]:
        """Get semantic memory statistics."""
        stats: dict[str, Any] = {
            "enabled": self.enabled,
            "store_count": self.store_count,
            "search_count": self.search_count,
            "total_operations": self.store_count + self.search_count,
            "embedding_provenance": self.embedding_provenance,
        }

        if not self.enabled:
            stats["database_connected"] = False
            stats["total_items"] = 0
            return stats

        try:
            if isinstance(self.vector_client, QdrantHTTPClient):
                stats.update(
                    await self.vector_client.collection_stats(self.collection_name)
                )
            elif self.vector_client:
                collection_info = await self.vector_client.get_collection(
                    self.collection_name
                )
                stats.update(
                    {
                        "total_items": collection_info.points_count,
                        "vector_dimension": collection_info.config.params.vectors.size,
                        "database_connected": True,
                    }
                )
            else:
                stats.update(
                    {
                        "total_items": len(self._fallback_storage),
                        "database_connected": False,
                    }
                )

        except (MemoryStoreUnavailableError, OSError, RuntimeError, ValueError) as e:
            logger.error(f"Failed to get semantic memory stats: {e}")

        return stats

    async def _generate_embedding(self, text: str) -> list[float] | None:
        """Generate a dense embedding (offline deterministic hash when model absent)."""
        if self.embedding_model:
            try:
                embedding = self.embedding_model.encode(text)
                self.embedding_provenance = (
                    f"sentence_transformer:{self.embedding_model_name}"
                )
                return list(embedding.tolist())
            except (RuntimeError, TypeError, ValueError) as e:
                logger.error(f"Failed to generate embedding: {e}")

        self.embedding_provenance = DETERMINISTIC_EMBEDDING_PROVENANCE
        return self._deterministic_hash_embedding(text, self.embedding_dimension)

    @staticmethod
    def _deterministic_hash_embedding(text: str, dimension: int) -> list[float]:
        """Deterministic L2-normalized token-feature hash embedding (zero network)."""
        vector = [0.0] * dimension
        tokens = _TOKEN_RE.findall(text.lower()) or [text.lower().strip() or "_empty_"]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0.0:
            vector = [v / norm for v in vector]
        return vector

    async def _ensure_collection_exists(self) -> None:
        """Ensure vector collection exists (qdrant-client path)."""
        assert self.vector_client is not None
        assert models is not None

        try:
            collections = await self.vector_client.get_collections()
            collection_names = [c.name for c in collections.collections]

            if self.collection_name not in collection_names:
                await self.vector_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.embedding_dimension, distance=models.Distance.COSINE
                    ),
                )
                logger.info(f"Created vector collection: {self.collection_name}")

        except Exception as e:
            logger.error(f"Failed to ensure collection exists: {e}")
            raise

    @staticmethod
    def _item_payload(item: SemanticItem) -> dict[str, Any]:
        return {
            "content": item.content,
            "organization_id": item.organization_id,
            "user_id": item.user_id,
            "domain": item.domain,
            "category": item.category,
            "tags": item.tags,
            "created_at": item.created_at.isoformat(),
            "confidence_score": item.confidence_score,
            "source": item.source,
            "verified": item.verified,
            "embedding_provenance": item.embedding_provenance,
            "trust_classification": TrustClassification.DERIVED_UNTRUSTED.value,
            "metadata": item.metadata,
        }

    @staticmethod
    def _item_from_payload(item_id: str, payload: dict[str, Any]) -> SemanticItem:
        raw_metadata = dict(payload.get("metadata") or {})
        organization_id = payload.get("organization_id") or raw_metadata.get(
            "organization_id"
        )
        user_id = payload.get("user_id") or raw_metadata.get("user_id")
        created_raw = payload.get("created_at")
        created_at = (
            datetime.fromisoformat(created_raw)
            if isinstance(created_raw, str)
            else datetime.now()
        )
        return SemanticItem(
            id=str(item_id),
            content=str(payload.get("content", "")),
            embedding=None,
            organization_id=str(organization_id)
            if organization_id is not None
            else None,
            user_id=str(user_id) if user_id is not None else None,
            domain=payload.get("domain"),
            category=payload.get("category"),
            tags=list(payload.get("tags") or []),
            created_at=created_at,
            confidence_score=float(payload.get("confidence_score", 1.0)),
            source=payload.get("source"),
            verified=bool(payload.get("verified", False)),
            embedding_provenance=str(
                payload.get("embedding_provenance", DETERMINISTIC_EMBEDDING_PROVENANCE)
            ),
            trust_classification=TrustClassification.DERIVED_UNTRUSTED.value,
            metadata=raw_metadata,
        )

    @staticmethod
    def _build_http_filter(
        *,
        organization_id: str | None = None,
        user_id: str | None = None,
        domain: str | None = None,
        categories: list[str] | None = None,
        min_confidence: float = 0.0,
    ) -> dict[str, Any] | None:
        must: list[dict[str, Any]] = []
        if organization_id is not None:
            must.append({"key": "organization_id", "match": {"value": organization_id}})
        if user_id is not None:
            must.append({"key": "user_id", "match": {"value": user_id}})
        if domain:
            must.append({"key": "domain", "match": {"value": domain}})
        if categories:
            must.append({"key": "category", "match": {"any": list(categories)}})
        if min_confidence > 0:
            must.append({"key": "confidence_score", "range": {"gte": min_confidence}})
        return {"must": must} if must else None

    def _build_qdrant_filter(self, query: SemanticQuery) -> Any:
        """Build a tenant-scoped Qdrant filter for either HTTP or qdrant-client."""
        if isinstance(self.vector_client, QdrantHTTPClient) or models is None:
            return self._build_http_filter(
                organization_id=query.organization_id,
                user_id=query.user_id,
                domain=query.domain,
                categories=query.categories,
                min_confidence=query.min_confidence,
            )

        filter_conditions = []
        if query.organization_id is not None:
            filter_conditions.append(
                models.FieldCondition(
                    key="organization_id",
                    match=models.MatchValue(value=query.organization_id),
                )
            )
        if query.user_id is not None:
            filter_conditions.append(
                models.FieldCondition(
                    key="user_id", match=models.MatchValue(value=query.user_id)
                )
            )
        if query.domain:
            filter_conditions.append(
                models.FieldCondition(
                    key="domain", match=models.MatchValue(value=query.domain)
                )
            )
        if query.categories:
            filter_conditions.append(
                models.FieldCondition(
                    key="category", match=models.MatchAny(any=query.categories)
                )
            )
        if query.min_confidence > 0:
            filter_conditions.append(
                models.FieldCondition(
                    key="confidence_score", range=models.Range(gte=query.min_confidence)
                )
            )
        return models.Filter(must=filter_conditions) if filter_conditions else None

    async def _store_vector_db(self, item: SemanticItem) -> None:
        """Store item in Qdrant."""
        assert self.vector_client is not None
        assert item.embedding is not None
        payload = self._item_payload(item)

        if isinstance(self.vector_client, QdrantHTTPClient):
            await self.vector_client.upsert(
                self.collection_name,
                item_id=item.id,
                vector=item.embedding,
                payload=payload,
            )
            return

        assert models is not None
        point = models.PointStruct(
            id=item.id,
            vector=item.embedding,
            payload=payload,
        )
        await self.vector_client.upsert(
            collection_name=self.collection_name, points=[point]
        )

    async def _search_vector_db(self, query: SemanticQuery) -> list[SemanticResult]:
        """Search Qdrant with mandatory tenant filter when organization_id is set."""
        assert self.vector_client is not None
        assert query.query_embedding is not None

        query_filter = self._build_qdrant_filter(query)

        if isinstance(self.vector_client, QdrantHTTPClient):
            search_result = await self.vector_client.search(
                self.collection_name,
                query_vector=query.query_embedding,
                query_filter=query_filter,
                limit=query.limit,
                score_threshold=query.similarity_threshold,
            )
        else:
            search_result = await self.vector_client.search(
                collection_name=self.collection_name,
                query_vector=query.query_embedding,
                query_filter=query_filter,
                limit=query.limit,
                score_threshold=query.similarity_threshold,
            )

        results = []
        for hit in search_result:
            item = self._item_from_payload(str(hit.id), dict(hit.payload or {}))
            results.append(
                SemanticResult(
                    item=item,
                    similarity_score=float(hit.score),
                    relevance_explanation=f"Semantic similarity: {hit.score:.3f}",
                )
            )

        return results

    def _store_fallback(self, item: SemanticItem) -> None:
        """Store item in fallback storage."""
        self._fallback_storage = [
            existing for existing in self._fallback_storage if existing.id != item.id
        ]
        self._fallback_storage.append(item)

        max_fallback_size = self.config.get("max_fallback_size", 10000)
        if len(self._fallback_storage) > max_fallback_size:
            self._fallback_storage.sort(key=lambda x: x.created_at)
            self._fallback_storage = self._fallback_storage[-max_fallback_size:]

    def _search_fallback(self, query: SemanticQuery) -> list[SemanticResult]:
        """Search fallback storage using tenant-scoped text/vector similarity."""
        results = []
        query_lower = query.query_text.lower()
        query_words = set(_TOKEN_RE.findall(query_lower))

        for item in self._fallback_storage:
            if (
                query.organization_id is not None
                and item.organization_id != query.organization_id
            ):
                continue
            if query.user_id is not None and item.user_id != query.user_id:
                continue
            if query.domain and item.domain != query.domain:
                continue
            if query.categories and item.category not in query.categories:
                continue
            if (
                query.min_confidence > 0
                and item.confidence_score < query.min_confidence
            ):
                continue

            content_words = set(_TOKEN_RE.findall(item.content.lower()))
            if query_words and content_words:
                overlap = len(query_words & content_words)
                total_words = len(query_words | content_words)
                similarity = overlap / total_words if total_words > 0 else 0.0
            elif not query_words:
                similarity = 1.0
            else:
                similarity = 0.0

            if similarity >= query.similarity_threshold:
                results.append(
                    SemanticResult(
                        item=item,
                        similarity_score=similarity,
                        relevance_explanation=f"Keyword overlap: {similarity:.3f}",
                    )
                )

        results.sort(key=lambda x: x.similarity_score, reverse=True)
        return results[: query.limit]

    async def close(self) -> None:
        """Close semantic memory manager and cleanup resources."""
        if isinstance(self.vector_client, QdrantHTTPClient):
            await self.vector_client.close()
        self.vector_client = None


__all__ = [
    "DETERMINISTIC_EMBEDDING_PROVENANCE",
    "MemoryStoreUnavailableError",
    "SemanticItem",
    "SemanticMemoryManager",
    "SemanticQuery",
    "SemanticResult",
]
