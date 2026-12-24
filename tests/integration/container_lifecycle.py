"""Session-scoped lifecycle management for Docker testcontainers.

Every PostgreSQL and Redis testcontainer started by the test suite is tagged
with a unique per-process ``cerebro.test_session`` label and wrapped in
``try/finally`` teardown. At pytest session finish and interpreter exit, any
straggler container carrying *only* this process's exact session label is
stopped and removed — unrelated containers are never touched and
``docker prune`` is never run.
"""

from __future__ import annotations

import atexit
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Any

from testcontainers.postgres import PostgresContainer
from testcontainers.redis import RedisContainer

SESSION_LABEL_KEY = "cerebro.test_session"
SESSION_ID = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"

_session_used_containers = False
_atexit_registered = False


def _ensure_atexit_registered() -> None:
    global _atexit_registered
    if not _atexit_registered:
        atexit.register(sweep_session_containers)
        _atexit_registered = True


def _with_session_label(kwargs: dict[str, Any], session_id: str) -> dict[str, Any]:
    merged = dict(kwargs)
    labels = dict(merged.get("labels") or {})
    labels[SESSION_LABEL_KEY] = session_id
    merged["labels"] = labels
    return merged


@contextmanager
def managed_postgres_container(
    *,
    image: str = "pgvector/pgvector:pg16",
    session_id: str | None = None,
    **kwargs: Any,
) -> Iterator[PostgresContainer]:
    """Start a labeled ``PostgresContainer`` with guaranteed ``try/finally`` stop."""
    global _session_used_containers
    sid = session_id or SESSION_ID
    _session_used_containers = True
    _ensure_atexit_registered()
    container = PostgresContainer(image=image, **_with_session_label(kwargs, sid))
    try:
        container.start()
        yield container
    finally:
        with suppress(Exception):
            container.stop()


@contextmanager
def managed_redis_container(
    *,
    image: str = "redis:7-alpine",
    session_id: str | None = None,
    **kwargs: Any,
) -> Iterator[RedisContainer]:
    """Start a labeled ``RedisContainer`` with guaranteed ``try/finally`` stop."""
    global _session_used_containers
    sid = session_id or SESSION_ID
    _session_used_containers = True
    _ensure_atexit_registered()
    container = RedisContainer(image=image, **_with_session_label(kwargs, sid))
    try:
        container.start()
        yield container
    finally:
        with suppress(Exception):
            container.stop()


def sweep_session_containers(
    session_id: str | None = None,
    *,
    docker_client: Any | None = None,
    force: bool = False,
) -> list[str]:
    """Stop and remove only containers tagged with ``session_id``."""
    if docker_client is None and not force and not _session_used_containers:
        return []

    target_session = session_id or SESSION_ID
    owns_client = docker_client is None
    client = docker_client
    if client is None:
        try:
            import docker

            client = docker.from_env()
        except Exception:
            return []

    removed: list[str] = []
    try:
        candidates = client.containers.list(
            all=True,
            filters={"label": f"{SESSION_LABEL_KEY}={target_session}"},
        )
        for container in candidates:
            labels = getattr(container, "labels", None) or {}
            if labels.get(SESSION_LABEL_KEY) != target_session:
                continue
            try:
                container.remove(force=True, v=True)
                removed.append(str(container.id))
            except Exception:
                continue
    except Exception:
        return removed
    finally:
        if owns_client:
            with suppress(Exception):
                client.close()
    return removed


__all__ = [
    "SESSION_ID",
    "SESSION_LABEL_KEY",
    "managed_postgres_container",
    "managed_redis_container",
    "sweep_session_containers",
]
