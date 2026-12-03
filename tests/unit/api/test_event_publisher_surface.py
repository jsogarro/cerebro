"""Surface pins for ``EventPublisher`` and WebSocket message compatibility."""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes import websocket as websocket_routes
from src.api.services.event_publisher import EventPublisher
from src.api.websocket.auth import WebSocketPrincipal
from src.api.websocket.connection_manager import ConnectionManager
from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_jwt_service
from src.models import websocket_messages
from src.models.websocket_messages import WSMessageType

LIFECYCLE_METHODS = frozenset({"initialize", "shutdown"})
EXPECTED_PUBLISH_METHODS = frozenset({"publish_progress_update", "publish_run_event"})
EXPECTED_WS_MESSAGE_TYPES: dict[str, str] = {
    "PROGRESS": "progress",
    "AGENT_STARTED": "agent.started",
    "AGENT_PROGRESS": "agent.progress",
    "AGENT_COMPLETED": "agent.completed",
    "AGENT_FAILED": "agent.failed",
    "PROJECT_STARTED": "project.started",
    "PROJECT_COMPLETED": "project.completed",
    "PROJECT_FAILED": "project.failed",
    "PROJECT_CANCELLED": "project.cancelled",
    "WORKFLOW_PHASE_STARTED": "workflow.phase.started",
    "WORKFLOW_PHASE_COMPLETED": "workflow.phase.completed",
    "ERROR": "error",
    "WARNING": "warning",
    "INFO": "info",
    "CONNECTED": "connected",
    "DISCONNECTED": "disconnected",
    "HEARTBEAT": "heartbeat",
}


class _StubJWTService:
    async def validate_token(self, token: str) -> TokenPayload:
        now = datetime.now(UTC)
        return TokenPayload(
            sub="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            organization_id="11111111-1111-1111-1111-111111111111",
            jti=f"ws-{token}",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


@pytest.fixture
def ws_route_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, UUID]]:
    project_id = uuid4()
    manager = ConnectionManager()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await manager.shutdown()

    async def _allow_project(
        _principal: WebSocketPrincipal, requested_project_id: UUID
    ) -> bool:
        return requested_project_id == project_id

    app = FastAPI(lifespan=_lifespan)
    app.include_router(websocket_routes.router)
    app.dependency_overrides[get_jwt_service] = _StubJWTService
    monkeypatch.setattr(websocket_routes, "websocket_manager", manager)
    monkeypatch.setattr(
        websocket_routes, "_principal_may_subscribe_to_project", _allow_project
    )

    with TestClient(app) as client:
        yield client, project_id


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


def test_websocket_message_types_and_models_preserve_wire_contract() -> None:
    assert {member.name: member.value for member in WSMessageType} == (
        EXPECTED_WS_MESSAGE_TYPES
    )
    assert hasattr(websocket_messages, "AgentUpdate")
    assert hasattr(websocket_messages, "WorkflowPhaseUpdate")

    phase_update = websocket_messages.WorkflowPhaseUpdate(
        phase_name="synthesis",
        phase_status="started",
    )
    assert phase_update.phase_name == "synthesis"
    assert phase_update.phase_status == "started"
    assert phase_update.agents_involved == []


@pytest.mark.parametrize("route_kind", ["general", "project"])
@pytest.mark.parametrize(
    "message_types",
    [
        ["progress", "project.started"],
        [
            "progress",
            "agent.progress",
            "project.started",
            "workflow.phase.started",
            "workflow.phase.completed",
        ],
    ],
)
def test_mixed_legacy_subscriptions_are_accepted_on_both_ws_routes(
    ws_route_client: tuple[TestClient, UUID],
    route_kind: str,
    message_types: list[str],
) -> None:
    client, project_id = ws_route_client
    path = (
        "/ws?token=user-a"
        if route_kind == "general"
        else f"/ws/projects/{project_id}?token=user-a"
    )

    with client.websocket_connect(path) as websocket:
        connected = json.loads(websocket.receive_text())
        assert connected["type"] == WSMessageType.CONNECTED.value

        websocket.send_text(
            json.dumps(
                {
                    "type": "subscription",
                    "data": {
                        "action": "subscribe",
                        "project_id": str(project_id),
                        "message_types": message_types,
                    },
                }
            )
        )
        # Follow with a valid probe so a rejected SubscriptionRequest returns an
        # immediate error frame instead of blocking receive_text().
        websocket.send_text(
            json.dumps({"type": "subscription", "data": {"action": "probe"}})
        )

        reply: dict[str, object]
        while True:
            candidate = json.loads(websocket.receive_text())
            if candidate["type"] == WSMessageType.HEARTBEAT.value:
                continue
            reply = candidate
            break

        assert reply["type"] == WSMessageType.INFO.value
        data = reply["data"]
        assert isinstance(data, dict)
        assert data["success"] is True
        assert data["message"] == f"Subscribed to project {project_id}"
        assert str(project_id) in map(str, data["active_subscriptions"])
