"""
Shared context-compaction telemetry helpers.

Provides a single location for tiktoken availability checks, encoder caching,
and the telemetry-enabled guard so the three hotspot modules do not each
duplicate those concerns.

Usage:
    from src.core.telemetry import count_tokens, telemetry_enabled

    if telemetry_enabled():
        n = count_tokens(some_text)
        logger.info("my_event", token_count=n)
"""

from typing import Any

from structlog import get_logger

logger = get_logger()

# ---------------------------------------------------------------------------
# Tiktoken availability guard
# ---------------------------------------------------------------------------

try:
    import tiktoken as _tiktoken

    TIKTOKEN_AVAILABLE = True
except ImportError:
    _tiktoken = None  # type: ignore[assignment]
    TIKTOKEN_AVAILABLE = False
    logger.debug("tiktoken not installed; context-compaction token counts will be 0")

# Encoding name used across all hotspots (cl100k_base — GPT-3.5 / GPT-4 family)
_ENCODING_NAME = "cl100k_base"

# Module-level cache so get_encoding() is called at most once per process.
_encoder: Any | None = None


def _get_encoder() -> Any | None:
    """Return a cached tiktoken encoder, or None if tiktoken is unavailable."""
    global _encoder
    if not TIKTOKEN_AVAILABLE:
        return None
    if _encoder is None:
        _encoder = _tiktoken.get_encoding(_ENCODING_NAME)  # type: ignore[union-attr]
    return _encoder


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def telemetry_enabled() -> bool:
    """Return True when context-compaction telemetry is active.

    Reads ``ENABLE_CONTEXT_COMPACTION_TELEMETRY`` from application settings.
    Any exception during settings access (e.g. circular import at module load,
    misconfigured environment) safely returns False so callers never crash.
    """
    try:
        from src.core.config import get_settings

        return bool(get_settings().ENABLE_CONTEXT_COMPACTION_TELEMETRY)
    except (ImportError, ValueError, AttributeError):
        return False


def count_tokens(text: str) -> int:
    """Count tokens in *text* using the cl100k_base encoder.

    Returns 0 when tiktoken is unavailable.  Does NOT check
    ``telemetry_enabled()`` — callers are responsible for that guard so the
    function remains a pure utility without side-effects.

    Args:
        text: The string to encode and count.

    Returns:
        Integer token count, or 0 if tiktoken is unavailable or encoding fails.
    """
    if not TIKTOKEN_AVAILABLE:
        return 0
    try:
        enc = _get_encoder()
        if enc is None:
            return 0
        return len(enc.encode(text))
    except (ValueError, OSError) as exc:
        logger.debug("count_tokens failed", error=str(exc))
        return 0


__all__ = [
    "TIKTOKEN_AVAILABLE",
    "count_tokens",
    "telemetry_enabled",
]
