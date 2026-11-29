"""Lightweight async HTTP client for Qdrant's REST API.

Uses ``httpx`` (a core dependency) so semantic memory and readiness probes talk
to Qdrant directly without requiring the optional ``qdrant-client`` extra.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import httpx


class MemoryStoreUnavailableError(RuntimeError):
    """Raised when a configured memory backend cannot be reached."""


def _qdrant_point_id(item_id: str) -> str:
    """Return a Qdrant-compatible UUID string for ``item_id``."""
    try:
        return str(uuid.UUID(item_id))
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"cerebro-semantic:{item_id}"))


@dataclass(frozen=True)
class QdrantHit:
    """Normalized search result returned by Qdrant."""

    id: str
    score: float
    payload: dict[str, Any]


@dataclass(frozen=True)
class QdrantPoint:
    """Normalized stored point returned by Qdrant scroll/get."""

    id: str
    payload: dict[str, Any]
    vector: list[float] | None = None


class QdrantHTTPClient:
    """Minimal async REST client for Qdrant collections and tenant-filtered search."""

    def __init__(self, base_url: str, *, timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
        )

    async def ready(self) -> bool:
        """Probe Qdrant's readiness endpoint."""
        try:
            response = await self._client.get("/readyz")
            if response.status_code == 404:
                response = await self._client.get("/healthz")
            return response.status_code == 200
        except httpx.HTTPError as exc:
            raise MemoryStoreUnavailableError(
                f"Qdrant readiness failed: {exc}"
            ) from exc

    async def ensure_collection(self, collection_name: str, dimension: int) -> None:
        """Create the cosine vector collection if it does not yet exist."""
        try:
            response = await self._client.get("/collections")
            response.raise_for_status()
            collections = response.json().get("result", {}).get("collections", [])
            names = {entry.get("name") for entry in collections}
            if collection_name in names:
                return
            create = await self._client.put(
                f"/collections/{collection_name}",
                json={"vectors": {"size": dimension, "distance": "Cosine"}},
            )
            create.raise_for_status()
        except httpx.HTTPError as exc:
            raise MemoryStoreUnavailableError(
                f"Qdrant collection setup failed: {exc}"
            ) from exc

    async def collection_stats(self, collection_name: str) -> dict[str, Any]:
        """Return point count and vector size for ``collection_name``."""
        try:
            response = await self._client.get(f"/collections/{collection_name}")
            response.raise_for_status()
            result = response.json().get("result", {})
            vectors = result.get("config", {}).get("params", {}).get("vectors", {})
            return {
                "total_items": int(result.get("points_count") or 0),
                "vector_dimension": int(vectors.get("size") or 0),
                "database_connected": True,
            }
        except httpx.HTTPError as exc:
            raise MemoryStoreUnavailableError(f"Qdrant stats failed: {exc}") from exc

    async def upsert(
        self,
        collection_name: str,
        *,
        item_id: str,
        vector: list[float],
        payload: dict[str, Any],
    ) -> None:
        """Upsert a single point with payload."""
        point_id = _qdrant_point_id(item_id)
        stored_payload = {**payload, "item_id": item_id}
        try:
            response = await self._client.put(
                f"/collections/{collection_name}/points",
                params={"wait": "true"},
                json={
                    "points": [
                        {
                            "id": point_id,
                            "vector": vector,
                            "payload": stored_payload,
                        }
                    ]
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise MemoryStoreUnavailableError(f"Qdrant upsert failed: {exc}") from exc

    async def search(
        self,
        collection_name: str,
        *,
        query_vector: list[float],
        query_filter: dict[str, Any] | None,
        limit: int,
        score_threshold: float | None = None,
    ) -> list[QdrantHit]:
        """Run filtered cosine similarity search."""
        body: dict[str, Any] = {
            "vector": query_vector,
            "limit": limit,
            "with_payload": True,
        }
        if query_filter:
            body["filter"] = query_filter
        if score_threshold is not None and score_threshold > 0:
            body["score_threshold"] = score_threshold
        try:
            response = await self._client.post(
                f"/collections/{collection_name}/points/search",
                json=body,
            )
            response.raise_for_status()
            hits = response.json().get("result", [])
        except httpx.HTTPError as exc:
            raise MemoryStoreUnavailableError(f"Qdrant search failed: {exc}") from exc

        results: list[QdrantHit] = []
        for hit in hits:
            payload = dict(hit.get("payload") or {})
            resolved_id = str(payload.get("item_id") or hit.get("id"))
            results.append(
                QdrantHit(
                    id=resolved_id,
                    score=float(hit.get("score") or 0.0),
                    payload=payload,
                )
            )
        return results

    async def get_point(
        self,
        collection_name: str,
        item_id: str,
    ) -> QdrantPoint | None:
        """Retrieve a single point by ID, or None if absent."""
        point_id = _qdrant_point_id(item_id)
        try:
            response = await self._client.get(
                f"/collections/{collection_name}/points/{point_id}"
            )
            if response.status_code == 404:
                return None
            response.raise_for_status()
            result = response.json().get("result")
        except httpx.HTTPError as exc:
            raise MemoryStoreUnavailableError(f"Qdrant get failed: {exc}") from exc

        if not result:
            return None
        payload = dict(result.get("payload") or {})
        vector = result.get("vector")
        return QdrantPoint(
            id=str(payload.get("item_id") or result.get("id")),
            payload=payload,
            vector=list(vector) if isinstance(vector, list) else None,
        )

    async def scroll_page(
        self,
        collection_name: str,
        *,
        query_filter: dict[str, Any] | None,
        limit: int = 100,
        offset: Any = None,
    ) -> tuple[list[QdrantPoint], Any]:
        """Fetch a single page of points matching ``query_filter``."""
        body: dict[str, Any] = {
            "limit": max(1, limit),
            "with_payload": True,
            "with_vector": False,
        }
        if query_filter:
            body["filter"] = query_filter
        if offset is not None:
            body["offset"] = offset
        try:
            response = await self._client.post(
                f"/collections/{collection_name}/points/scroll",
                json=body,
            )
            response.raise_for_status()
            result = response.json().get("result", {})
        except httpx.HTTPError as exc:
            raise MemoryStoreUnavailableError(f"Qdrant scroll failed: {exc}") from exc

        points: list[QdrantPoint] = []
        for entry in result.get("points", []):
            payload = dict(entry.get("payload") or {})
            points.append(
                QdrantPoint(
                    id=str(payload.get("item_id") or entry.get("id")),
                    payload=payload,
                )
            )
        return points, result.get("next_page_offset")

    async def scroll(
        self,
        collection_name: str,
        *,
        query_filter: dict[str, Any] | None,
        limit: int = 100,
    ) -> list[QdrantPoint]:
        """List points matching ``query_filter`` up to ``limit``."""
        points: list[QdrantPoint] = []
        offset: Any = None
        remaining = max(1, limit)
        while remaining > 0:
            batch_limit = min(remaining, 100)
            batch, offset = await self.scroll_page(
                collection_name,
                query_filter=query_filter,
                limit=batch_limit,
                offset=offset,
            )
            points.extend(batch)
            remaining -= len(batch)
            if not batch or offset is None:
                break
        return points

    async def delete_points(self, collection_name: str, item_ids: list[str]) -> int:
        """Delete explicit point IDs from ``collection_name``."""
        if not item_ids:
            return 0
        point_ids = [_qdrant_point_id(item_id) for item_id in item_ids]
        try:
            response = await self._client.post(
                f"/collections/{collection_name}/points/delete",
                params={"wait": "true"},
                json={"points": point_ids},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise MemoryStoreUnavailableError(f"Qdrant delete failed: {exc}") from exc
        return len(item_ids)

    async def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._client.aclose()


__all__ = [
    "MemoryStoreUnavailableError",
    "QdrantHTTPClient",
    "QdrantHit",
    "QdrantPoint",
]
