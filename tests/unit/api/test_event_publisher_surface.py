"""Surface pins for ``EventPublisher`` and trimmed WebSocket message types."""

from __future__ import annotations

import inspect
from pathlib import Path

from src.api.services.event_publisher import EventPublisher
from src.models import websocket_messages
from src.models.websocket_messages import WSMessageType

LIFECYCLE_METHODS = frozenset({"initialize", "shutdown"})
EXPECTED_PUBLISH_METHODS = frozenset({"publish_progress_update", "publish_run_event"})
REMOVED_WS_MESSAGE_TYPE_NAMES = frozenset(
    {
        "AGENT_PROGRESS",
        "PROJECT_STARTED",
        "WORKFLOW_PHASE_STARTED",
        "WORKFLOW_PHASE_COMPLETED",
    }
)
REMOVED_WS_MESSAGE_TYPE_VALUES = frozenset(
    {
        "agent.progress",
        "project.started",
        "workflow.phase.started",
        "workflow.phase.completed",
    }
)
LIVE_WS_MESSAGE_TYPE_NAMES = frozenset(
    {
        "PROGRESS",
        "AGENT_STARTED",
        "AGENT_COMPLETED",
        "AGENT_FAILED",
        "PROJECT_COMPLETED",
        "PROJECT_FAILED",
        "PROJECT_CANCELLED",
        "ERROR",
        "WARNING",
        "INFO",
        "CONNECTED",
        "DISCONNECTED",
        "HEARTBEAT",
    }
)
REMOVED_WS_MODEL_NAMES = frozenset({"WorkflowPhaseUpdate"})


def test_event_publisher_exposes_only_called_publish_methods() -> None:
    public_methods = {
        name
        for name, _member in inspect.getmembers(EventPublisher, predicate=callable)
        if not name.startswith("_")
    }

    assert public_methods >= LIFECYCLE_METHODS
    assert public_methods - LIFECYCLE_METHODS == EXPECTED_PUBLISH_METHODS
    assert all(
        inspect.iscoroutinefunction(getattr(EventPublisher, name))
        for name in public_methods
    )


def test_event_publisher_has_no_stale_dashboard_reference() -> None:
    source_path = inspect.getsourcefile(EventPublisher)
    assert source_path is not None
    source = Path(source_path).read_text(encoding="utf-8")

    assert "RealTimeDashboard" not in source


def test_removed_websocket_message_types_and_models_stay_absent() -> None:
    member_names = set(WSMessageType.__members__)
    member_values = {member.value for member in WSMessageType}

    assert REMOVED_WS_MESSAGE_TYPE_NAMES.isdisjoint(member_names)
    assert REMOVED_WS_MESSAGE_TYPE_VALUES.isdisjoint(member_values)
    assert member_names >= LIVE_WS_MESSAGE_TYPE_NAMES

    for model_name in REMOVED_WS_MODEL_NAMES:
        assert not hasattr(websocket_messages, model_name)
    assert hasattr(websocket_messages, "AgentUpdate")
