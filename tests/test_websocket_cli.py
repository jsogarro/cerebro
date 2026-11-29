"""Tests for CLI WebSocket client integration."""

from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
from websockets.exceptions import ConnectionClosed

from src.cli.formatters import OutputFormatter
from src.cli.websocket_client import CLIWebSocketClient
from src.models.websocket_messages import WSMessage, WSMessageType
from src.utils.serialization import serialize_to_str


class TestCLIWebSocketIntegration:
    """Test CLI WebSocket client integration."""

    @pytest.mark.asyncio
    async def test_cli_websocket_client_connection(self) -> None:
        """Test CLI WebSocket client connection."""
        mock_websocket = AsyncMock()

        with patch(
            "src.cli.websocket_client.websockets.connect",
            new=AsyncMock(return_value=mock_websocket),
        ):
            client = CLIWebSocketClient(
                base_url="ws://localhost:8000",
                token="test_token",
                verbose=True,
            )

            success = await client.connect("/ws/cli/test-project")
            assert success
            assert client._connected

    @pytest.mark.asyncio
    async def test_cli_message_handling(self) -> None:
        """Test CLI WebSocket message handling."""
        project_id = uuid4()

        progress_message = WSMessage(
            type=WSMessageType.PROGRESS,
            project_id=project_id,
            data={
                "progress_percentage": 75.0,
                "completed_tasks": 3,
                "total_tasks": 4,
                "current_agent": "synthesis_agent",
            },
        )

        completion_message = WSMessage(
            type=WSMessageType.PROJECT_COMPLETED,
            project_id=project_id,
            data={"message": f"Research project {project_id} completed"},
        )

        mock_websocket = AsyncMock()
        mock_websocket.__aiter__ = AsyncMock(
            return_value=iter(
                [
                    progress_message.model_dump_json(),
                    completion_message.model_dump_json(),
                ]
            )
        )

        client = CLIWebSocketClient(verbose=True)
        client.websocket = mock_websocket
        client._connected = True

        OutputFormatter("table", color=True)

        assert client.websocket is not None
        assert client._connected


class TestCLIConnectionContract:
    """The CLI must only use what the API accepts."""

    @pytest.mark.asyncio
    async def test_connection_check_uses_http_get_on_ws_health(self) -> None:
        seen: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((request.method, request.url.path))
            return httpx.Response(200, json={"status": "healthy"})

        real_client = httpx.AsyncClient

        def fake_client(**kwargs: Any) -> httpx.AsyncClient:
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        client = CLIWebSocketClient(base_url="ws://localhost:8000")
        with patch("src.cli.websocket_client.httpx.AsyncClient", fake_client):
            assert await client.test_connection() is True
        assert seen == [("GET", "/ws/health")]

    @pytest.mark.asyncio
    async def test_connection_check_fails_on_unhealthy_status(self) -> None:
        real_client = httpx.AsyncClient

        def fake_client(**kwargs: Any) -> httpx.AsyncClient:
            return real_client(
                transport=httpx.MockTransport(lambda _r: httpx.Response(503)),
                **kwargs,
            )

        client = CLIWebSocketClient(base_url="ws://localhost:8000")
        with patch("src.cli.websocket_client.httpx.AsyncClient", fake_client):
            assert await client.test_connection() is False

    @pytest.mark.asyncio
    async def test_progress_stream_reconnects_after_connection_loss(self) -> None:
        project_id = uuid4()
        done = WSMessage(
            type=WSMessageType.PROJECT_COMPLETED,
            project_id=project_id,
            data={"message": "done"},
        )

        class DroppedSocket:
            def __aiter__(self) -> "DroppedSocket":
                return self

            async def __anext__(self) -> str:
                raise ConnectionClosed(None, None)

            async def close(self) -> None:
                return None

        class FinishingSocket:
            def __init__(self) -> None:
                self.sent = False

            def __aiter__(self) -> "FinishingSocket":
                return self

            async def __anext__(self) -> str:
                if self.sent:
                    raise StopAsyncIteration
                self.sent = True
                return serialize_to_str(done.model_dump(mode="json"))

            async def close(self) -> None:
                return None

        connect = AsyncMock(side_effect=[DroppedSocket(), FinishingSocket()])
        client = CLIWebSocketClient(base_url="ws://localhost:8000")
        with (
            patch("src.cli.websocket_client.websockets.connect", new=connect),
            patch("src.cli.websocket_client.asyncio.sleep", new=AsyncMock()),
        ):
            await client.stream_progress(project_id, OutputFormatter("table"))
        assert connect.await_count == 2

    @pytest.mark.asyncio
    async def test_progress_stream_gives_up_after_max_retries(self) -> None:
        class DroppedSocket:
            def __aiter__(self) -> "DroppedSocket":
                return self

            async def __anext__(self) -> str:
                raise ConnectionClosed(None, None)

            async def close(self) -> None:
                return None

        connect = AsyncMock(side_effect=lambda *a, **k: DroppedSocket())
        client = CLIWebSocketClient(base_url="ws://localhost:8000")
        with (
            patch("src.cli.websocket_client.websockets.connect", new=connect),
            patch("src.cli.websocket_client.asyncio.sleep", new=AsyncMock()),
            patch("src.cli.websocket_client.config.max_retries", 2),
        ):
            ok = await client.stream_progress(uuid4(), OutputFormatter("table"))
        assert connect.await_count == 3  # first connect + 2 retries
        assert ok is False

    @pytest.mark.asyncio
    async def test_progress_stream_zero_retries_stops_without_promising_reconnect(
        self,
    ) -> None:
        class DroppedSocket:
            def __aiter__(self) -> "DroppedSocket":
                return self

            async def __anext__(self) -> str:
                raise ConnectionClosed(None, None)

            async def close(self) -> None:
                return None

        connect = AsyncMock(return_value=DroppedSocket())
        warnings: list[str] = []
        errors: list[str] = []
        client = CLIWebSocketClient(base_url="ws://localhost:8000")
        with (
            patch("src.cli.websocket_client.websockets.connect", new=connect),
            patch("src.cli.websocket_client.config.max_retries", 0),
            patch(
                "src.cli.websocket_client.print_warning", side_effect=warnings.append
            ),
            patch("src.cli.websocket_client.print_error", side_effect=errors.append),
        ):
            ok = await client.stream_progress(uuid4(), OutputFormatter("table"))

        assert ok is False
        assert connect.await_count == 1
        assert not any("reconnect" in msg.lower() for msg in warnings)
        assert any("stopped" in msg.lower() for msg in errors)

    @pytest.mark.asyncio
    async def test_log_stream_stops_honestly_on_disconnect(self) -> None:
        class DroppedSocket:
            def __aiter__(self) -> "DroppedSocket":
                return self

            async def __anext__(self) -> str:
                raise ConnectionClosed(None, None)

            async def close(self) -> None:
                return None

        connect = AsyncMock(return_value=DroppedSocket())
        warnings: list[str] = []
        client = CLIWebSocketClient(base_url="ws://localhost:8000")
        with (
            patch("src.cli.websocket_client.websockets.connect", new=connect),
            patch(
                "src.cli.websocket_client.print_warning", side_effect=warnings.append
            ),
        ):
            ok = await client.stream_logs(uuid4())

        assert ok is False
        assert any("stopped" in msg.lower() for msg in warnings)
        assert not any("reconnect" in msg.lower() for msg in warnings)

    @pytest.mark.asyncio
    async def test_ws_health_endpoint_generates_dynamic_utc_timestamp(self) -> None:
        from datetime import datetime

        from src.api.routes.websocket import websocket_health

        first = await websocket_health()
        second = await websocket_health()
        t1 = datetime.fromisoformat(first["timestamp"])
        t2 = datetime.fromisoformat(second["timestamp"])
        assert first["status"] == "healthy"
        assert t1.tzinfo is not None and t2.tzinfo is not None
        assert t2 >= t1

    @pytest.mark.asyncio
    async def test_connect_rejects_api_key_only_config_locally_without_dialing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.cli.config import CLIConfig

        monkeypatch.setenv("RESEARCH_API_KEY", "legacy-key")
        monkeypatch.setenv("RESEARCH_AUTH_TOKEN", "")
        errors: list[str] = []
        connect = AsyncMock()
        with (
            patch("src.cli.websocket_client.config", CLIConfig.from_env()),
            patch("src.cli.websocket_client.websockets.connect", new=connect),
            patch("src.cli.websocket_client.print_error", side_effect=errors.append),
        ):
            client = CLIWebSocketClient(base_url="ws://localhost:8000")
            ok = await client.connect("/ws/cli/test-project")

        assert ok is False
        connect.assert_not_called()
        assert any("RESEARCH_API_KEY" in msg for msg in errors)
