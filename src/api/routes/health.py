"""
Health check endpoints for Research Platform.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from urllib.parse import urlparse

import httpx
import redis.asyncio as redis
from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.core.acquisition.snapshots import verify_snapshot_storage
from src.core.config import settings
from src.core.provider_readiness import observed_provider_state
from src.middleware.auth_middleware import get_jwt_service
from src.models.db.session import get_session_factory

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_SECONDS = 2.0
# Kept <= 1.0s and awaited concurrently so a stalled LanguageTool sidecar can
# never push /ready past Kubernetes's 3s readinessProbe timeoutSeconds.
_GRAMMAR_PROBE_TIMEOUT_SECONDS = 1.0

router = APIRouter()


@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check() -> JSONResponse:
    """Basic health check endpoint."""
    return JSONResponse(
        content={"status": "healthy", "service": "research-platform-api"}
    )


async def _check_database() -> None:
    async with get_session_factory()() as session:
        await session.execute(text("SELECT 1"))


async def _check_redis() -> None:
    async with redis.from_url(settings.REDIS_URL) as client:
        await client.ping()


async def _check_audit_logger(request: Request) -> None:
    task = getattr(request.app.state.audit_logger, "flush_task", None)
    if task is None or task.done():
        raise RuntimeError("audit logger flush task is not running")


async def _check_jwt_keys() -> None:
    await get_jwt_service()


async def _check_qdrant() -> None:
    base_url = settings.SEMANTIC_MEMORY_VECTOR_DB_URL.rstrip("/")
    async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT_SECONDS) as client:
        response = await client.get(f"{base_url}/readyz")
        if response.status_code == status.HTTP_404_NOT_FOUND:
            response = await client.get(f"{base_url}/healthz")
        if response.status_code != status.HTTP_200_OK:
            raise RuntimeError(f"qdrant returned status {response.status_code}")


async def _check_snapshot_store() -> None:
    await asyncio.to_thread(
        verify_snapshot_storage,
        Path(settings.SOURCE_SNAPSHOT_DIR),
        require_existing=settings.ENVIRONMENT == "production",
        forbid_temp=settings.ENVIRONMENT == "production",
    )


def _grammar_http_client(timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=timeout, follow_redirects=False)


async def _check_grammar() -> str:
    url = settings.GRAMMAR_CHECK_URL.strip()
    if not url:
        return "disabled"
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        logger.warning("Readiness check rejected invalid grammar URL scheme")
        return "unavailable"
    probe_url = f"{url.rstrip('/')}/v2/languages"
    try:
        async with _grammar_http_client(_GRAMMAR_PROBE_TIMEOUT_SECONDS) as client:
            response = await asyncio.wait_for(
                client.get(probe_url), timeout=_GRAMMAR_PROBE_TIMEOUT_SECONDS
            )
    except (
        httpx.HTTPError,
        httpx.InvalidURL,
        TimeoutError,
        OSError,
        RuntimeError,
        ValueError,
    ):
        logger.warning("Readiness check failed: grammar", exc_info=True)
        return "unavailable"
    return "ok" if response.status_code == status.HTTP_200_OK else "unavailable"


async def _probe(name: str, check: Callable[[], Awaitable[None]]) -> str:
    try:
        await asyncio.wait_for(check(), timeout=_PROBE_TIMEOUT_SECONDS)
    except (
        SQLAlchemyError,
        RedisError,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        AttributeError,
    ):
        logger.warning("Readiness check failed: %s", name, exc_info=True)
        return "unavailable"
    return "ok"


async def _probe_qdrant() -> str:
    if not settings.SEMANTIC_MEMORY_ENABLED:
        return "disabled"
    return await _probe("qdrant", _check_qdrant)


@router.get("/ready", status_code=status.HTTP_200_OK)
async def readiness_check(request: Request) -> JSONResponse:
    """Readiness check endpoint for Kubernetes: 503 unless core dependencies answer."""
    (
        db_status,
        redis_status,
        audit_status,
        jwt_status,
        snapshot_status,
        qdrant_status,
        grammar_status,
    ) = await asyncio.gather(
        _probe("database", _check_database),
        _probe("redis", _check_redis),
        _probe("audit_logger", lambda: _check_audit_logger(request)),
        _probe("jwt_keys", _check_jwt_keys),
        _probe("snapshot_store", _check_snapshot_store),
        _probe_qdrant(),
        _check_grammar(),
    )
    checks: dict[str, str] = {
        "database": db_status,
        "redis": redis_status,
        "audit_logger": audit_status,
        "jwt_keys": jwt_status,
        "snapshot_store": snapshot_status,
    }
    ready = all(v == "ok" for v in checks.values())
    # Informational checks: neither Qdrant, LLM providers, nor the grammar
    # checker may take the pod out of rotation (core runs degrade gracefully
    # without Qdrant or grammar checks; readiness never probes a provider).
    checks["qdrant"] = qdrant_status
    checks["providers"] = observed_provider_state(
        getattr(request.app.state, "gemini_service", None)
    )
    checks["grammar"] = grammar_status
    return JSONResponse(
        status_code=status.HTTP_200_OK
        if ready
        else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "ready" if ready else "not_ready",
            "service": "research-platform-api",
            "checks": checks,
        },
    )


@router.get("/live", status_code=status.HTTP_200_OK)
async def liveness_check() -> JSONResponse:
    """Liveness check endpoint for Kubernetes."""
    return JSONResponse(content={"status": "alive"})
