"""Outbox handler that ingests a succeeded run's public evidence into ``library_passages``.

Runs inside a tenant-scoped application session for the delivery's organization
and stays within a deadline inside the relay's handler timeout. Returns
``False`` when passages remain or the local embedder is unavailable so the
relay retries with backoff and dead-letters cleanly without affecting the run.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.core.evaluation.events import EVALUATION_TRIGGER_EVENT
from src.core.library.ingestion import IngestionOptions, ingest_run
from src.models.db.run_event import AgentRunEventOutbox

_DEFAULT_DEADLINE_MARGIN_SECONDS = 2.0


class LibraryIngestionOutboxHandler:
    """Outbox delivery handler for ``library_ingestion`` rows."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Any],
        handler_timeout_seconds: float = 20.0,
        deadline_margin_seconds: float = _DEFAULT_DEADLINE_MARGIN_SECONDS,
        options: IngestionOptions | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._handler_timeout_seconds = handler_timeout_seconds
        self._deadline_margin_seconds = deadline_margin_seconds
        self._options = options or IngestionOptions()

    async def __call__(self, row: AgentRunEventOutbox) -> bool:
        envelope = row.payload or {}
        if envelope.get("event_type") != EVALUATION_TRIGGER_EVENT:
            return True
        if row.organization_id is None:
            return False
        budget = max(0.1, self._handler_timeout_seconds - self._deadline_margin_seconds)
        deadline = self._options.monotonic() + budget
        result = await ingest_run(
            row.run_id,
            organization_id=row.organization_id,
            session_factory=self._session_factory,
            deadline=deadline,
            options=self._options,
        )
        return not result.incomplete and result.embedder_unavailable == 0


__all__ = ["LibraryIngestionOutboxHandler"]
