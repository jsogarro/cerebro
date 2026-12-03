"""Surface pin for ``EventPublisher``: only called publish methods remain."""

from __future__ import annotations

import inspect
from pathlib import Path

from src.api.services.event_publisher import EventPublisher

LIFECYCLE_METHODS = frozenset({"initialize", "shutdown"})
EXPECTED_PUBLISH_METHODS = frozenset({"publish_progress_update", "publish_run_event"})


def test_event_publisher_exposes_only_called_publish_methods() -> None:
    public_coroutines = {
        name
        for name, _member in inspect.getmembers(
            EventPublisher, predicate=inspect.iscoroutinefunction
        )
        if not name.startswith("_")
    }

    assert public_coroutines >= LIFECYCLE_METHODS
    assert public_coroutines - LIFECYCLE_METHODS == EXPECTED_PUBLISH_METHODS


def test_event_publisher_has_no_stale_dashboard_reference() -> None:
    source_path = inspect.getsourcefile(EventPublisher)
    assert source_path is not None
    source = Path(source_path).read_text(encoding="utf-8")

    assert "RealTimeDashboard" not in source
