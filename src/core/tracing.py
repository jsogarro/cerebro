"""Distributed tracing with Langfuse (v4 SDK).

This module provides opt-in distributed tracing for MASR routing decisions and
governed model calls. Traces are sent to Langfuse for debugging, cost tracking,
and performance analysis.

The implementation is no-op safe: if tracing is disabled (via ``Settings``) or
the SDK import/initialization fails, all tracing functions become no-ops that
never raise. Every individual interaction with the Langfuse SDK (client init,
observation creation, ``update``, ``end``) is guarded, so a tracing error can
never escape into — or replace — the caller's control flow.

Configuration (see ``src.core.config.Settings``):
    LANGFUSE_ENABLED: enable tracing (default: False)
    LANGFUSE_PUBLIC_KEY: Langfuse public API key (required when enabled)
    LANGFUSE_SECRET_KEY: Langfuse secret API key (required when enabled)
    LANGFUSE_HOST: Langfuse server URL (optional; defaults to Langfuse cloud)

This targets the Langfuse v4 API. Routing decisions are modelled as ``span``
observations via :func:`trace_masr_routing`; governed model-call attempts are
recorded as ``model_call`` ``generation`` observations under a run-derived
trace id via :func:`run_trace_id`, :func:`start_model_attempt`, and
:func:`end_model_attempt`.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import httpx
from structlog import get_logger

from src.core.pii_redactor import redact_pii

# NOTE: src.core.config is imported lazily inside the functions below. Importing
# it at module level would instantiate the Settings() singleton at import time
# during early startup — before the service env is available — crashing
# containers that set SECRET_KEY only at runtime.

if TYPE_CHECKING:
    from langfuse import Langfuse
    from langfuse._client.span import LangfuseGeneration, LangfuseSpan

logger = get_logger(__name__)

# Cap on the redacted query text stored as trace input. Traces are for
# debugging, not full-fidelity capture; a bounded prefix keeps payloads small.
_MAX_TRACE_INPUT_CHARS = 500
_routing_trace_id: ContextVar[str | None] = ContextVar("routing_trace_id", default=None)


@contextmanager
def run_trace_scope(run_id: str) -> Generator[None, None, None]:
    """Correlate routing observations with the governed calls of this run."""
    token = _routing_trace_id.set(run_trace_id(run_id))
    try:
        yield
    finally:
        _routing_trace_id.reset(token)


# Lazy singleton client + guard. The lock prevents a double-init race when
# concurrent tasks call get_langfuse_client() before the singleton is set.
_langfuse_client: Langfuse | None = None
_langfuse_lock = threading.Lock()
_langfuse_initialized = False


def _tracing_enabled() -> bool:
    """Return True if Langfuse tracing is enabled via Settings.

    This is the single source of truth for the enabled check; callers (and the
    verify script) MUST route through here rather than parsing env vars.
    """
    try:
        from src.core.config import get_settings

        return bool(get_settings().LANGFUSE_ENABLED)
    except (ImportError, ValueError, AttributeError):
        return False


def _initialize_langfuse() -> Langfuse | None:
    """Initialize the Langfuse v4 client if enabled and configured.

    Handles every failure mode gracefully:
    1. tracing disabled -> None
    2. SDK not installed -> logs warning, returns None
    3. keys missing / init error -> logs, returns None
    """
    from src.core.config import get_settings

    settings = get_settings()
    if not settings.LANGFUSE_ENABLED:
        logger.debug("langfuse_disabled")
        return None

    public_key = settings.LANGFUSE_PUBLIC_KEY
    secret_key = settings.LANGFUSE_SECRET_KEY
    host = settings.LANGFUSE_HOST

    if not public_key or not secret_key:
        logger.warning(
            "langfuse_keys_missing",
            message=(
                "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required "
                "when LANGFUSE_ENABLED is true"
            ),
        )
        return None

    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host,  # None -> Langfuse cloud default
        )
        logger.info("langfuse_initialized", host=host or "cloud")
        return client
    except ImportError:
        logger.warning(
            "langfuse_sdk_not_installed",
            message="Install langfuse (>=4.13,<5) to enable tracing.",
        )
        return None
    except Exception as e:
        logger.error("langfuse_init_failed", error=str(e), error_type=type(e).__name__)
        return None


def get_langfuse_client() -> Langfuse | None:
    """Get or lazily initialize the Langfuse client (thread-safe singleton).

    Returns None if tracing is disabled or initialization failed. Initialization
    is attempted at most once; the (possibly None) result is cached.
    """
    global _langfuse_client, _langfuse_initialized

    # Fast path: if disabled, never touch the SDK or the lock.
    if not _tracing_enabled():
        return None

    if _langfuse_initialized:
        return _langfuse_client

    with _langfuse_lock:
        if not _langfuse_initialized:
            _langfuse_client = _initialize_langfuse()
            _langfuse_initialized = True
    return _langfuse_client


def reset_langfuse_state() -> None:
    """Reset the cached client + init flag. Intended for tests only."""
    global _langfuse_client, _langfuse_initialized
    with _langfuse_lock:
        _langfuse_client = None
        _langfuse_initialized = False


@contextmanager
def trace_masr_routing(
    query_id: str,
    query: str,
    metadata: dict[str, Any] | None = None,
) -> Generator[LangfuseSpan | None, None, None]:
    """Trace a MASR routing decision as a root ``span`` observation.

    A run scope supplies the governed generation's trace ID. Standalone routing
    derives its trace ID from the query ID. The raw query is NEVER sent:
    a PII-redacted, length-capped prefix is used as the observation input.

    Contract:
    - Yields exactly once. Body exceptions propagate UNCHANGED to the caller;
      tracing never replaces or swallows a real error.
    - Every Langfuse interaction is individually guarded, so an SDK failure can
      never escape. On any tracing failure the block yields None and runs
      normally.
    - The observation is always ended in ``finally``.

    Args:
        query_id: Unique query identifier (UUID string).
        query: Raw query text (redacted + truncated before being sent).
        metadata: Additional observation metadata.

    Yields:
        A LangfuseSpan handle when tracing is active, else None.
    """
    client = get_langfuse_client()
    if client is None:
        yield None
        return

    observation: LangfuseSpan | None = None
    try:
        trace_id = _routing_trace_id.get() or client.create_trace_id(seed=query_id)
        redacted_input = redact_pii(query)[:_MAX_TRACE_INPUT_CHARS]
        observation = client.start_observation(  # type: ignore[assignment]
            trace_context={"trace_id": trace_id},
            name="masr_routing",
            as_type="span",
            input={"query": redacted_input},
            metadata=metadata or {},
        )
    except Exception as e:
        logger.warning(
            "langfuse_trace_create_failed",
            error=str(e),
            error_type=type(e).__name__,
            query_id=query_id,
        )
        observation = None

    try:
        # Body runs regardless of whether the observation was created. Body
        # exceptions are NOT caught here — they propagate to the caller.
        yield observation
    finally:
        if observation is not None:
            try:
                observation.end()
            except Exception as e:
                logger.warning(
                    "langfuse_trace_end_failed",
                    error=str(e),
                    error_type=type(e).__name__,
                    query_id=query_id,
                )


# What a Langfuse/OpenTelemetry span call can raise when the backend or SDK
# state is bad; a model call must not fail for these. Anything else is a bug.
_ATTEMPT_TELEMETRY_ERRORS = (
    httpx.HTTPError,
    OSError,
    ValueError,
    AttributeError,
    RuntimeError,
)


def run_trace_id(run_id: str) -> str | None:
    """Derive a deterministic 32-hex Langfuse trace id for a run, or None when off."""
    if not _tracing_enabled():
        return None
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:32]


def start_model_attempt(
    trace_parent: str | None, metadata: dict[str, Any]
) -> LangfuseGeneration | None:
    """Open one ``generation`` observation for a real provider attempt.

    ``trace_parent`` is a Langfuse trace id. Returns None when there is no
    parent, tracing is off, or the backend or SDK state fails.
    """
    if trace_parent is None:
        return None
    try:
        client = get_langfuse_client()
        if client is None:
            return None
        return client.start_observation(  # type: ignore[no-any-return]
            trace_context={"trace_id": trace_parent},
            name="model_call",
            as_type="generation",
            metadata=metadata,
        )
    except _ATTEMPT_TELEMETRY_ERRORS as e:
        logger.warning("langfuse_attempt_start_failed", error_type=type(e).__name__)
        return None


def end_model_attempt(observation: LangfuseGeneration | None, **update: Any) -> None:
    """Record an attempt's metadata/usage and end its observation.

    A backend or SDK-state failure is logged, not raised.
    """
    if observation is None:
        return
    try:
        if update:
            try:
                observation.update(**update)
            except _ATTEMPT_TELEMETRY_ERRORS as e:
                logger.warning(
                    "langfuse_attempt_update_failed", error_type=type(e).__name__
                )
    finally:
        try:
            observation.end()
        except _ATTEMPT_TELEMETRY_ERRORS as e:
            logger.warning("langfuse_attempt_end_failed", error_type=type(e).__name__)


def flush_langfuse() -> None:
    """Flush pending traces to the Langfuse server (guarded, no-op if disabled).

    Inspects the cached client directly WITHOUT calling get_langfuse_client(),
    so this function never triggers lazy initialization at shutdown time.
    """
    # Read the cached client under the lock to avoid a race with concurrent init.
    with _langfuse_lock:
        client = _langfuse_client

    if client is None:
        return

    try:
        client.flush()
        logger.debug("langfuse_flushed")
    except Exception as e:
        logger.warning(
            "langfuse_flush_failed",
            error=str(e),
            error_type=type(e).__name__,
        )


def shutdown_langfuse() -> None:
    """Shut the Langfuse client down cleanly.

    Calls ``client.shutdown()``, which flushes pending traces AND stops the
    SDK's background export threads (a bare ``flush()`` leaves them running).

    Inspects the cached client directly WITHOUT calling get_langfuse_client(),
    so this function never triggers lazy initialization at shutdown time (e.g.
    when tracing was enabled but no request was ever routed).  Guarded and a
    no-op when tracing is disabled or the client was never constructed.
    """
    # Read the cached client under the lock to avoid a race with concurrent init.
    with _langfuse_lock:
        client = _langfuse_client

    if client is None:
        return

    try:
        client.shutdown()
        logger.debug("langfuse_shutdown")
    except Exception as e:
        logger.warning(
            "langfuse_shutdown_failed",
            error=str(e),
            error_type=type(e).__name__,
        )
