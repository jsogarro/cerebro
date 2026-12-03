"""
Event publishing service for WebSocket real-time updates.

This service provides a centralized way to publish events that trigger
WebSocket notifications. It integrates with Redis pub/sub for scalability
across multiple server instances.
"""

import asyncio
import contextlib
import json
import uuid
from typing import Any
from uuid import UUID

import redis.asyncio as redis
from redis.exceptions import RedisError
from structlog import get_logger

from src.api.websocket.connection_manager import websocket_manager
from src.core.config import settings
from src.models.websocket_messages import (
    ProgressUpdate,
    WSMessage,
    WSMessageType,
)

logger = get_logger()


class EventPublisher:
    """
    Centralized event publishing service.

    Publishes events both locally (to WebSocket connections) and to Redis
    for distribution across multiple server instances.
    """

    def __init__(self) -> None:
        self.redis_client: redis.Redis[bytes] | None = None
        self.redis_subscriber: redis.Redis[bytes] | None = None
        self.subscription_task: asyncio.Task[None] | None = None
        self._shutdown = False
        # Stamps published events so this instance can ignore its own echo
        self._instance_id = uuid.uuid4().hex

    async def initialize(self) -> None:
        """Initialize Redis connections and start subscription."""
        # The module-level compatibility instance may cross sequential app
        # lifespans in tests and reloads. Reset terminal state and discard only
        # already-closed references before acquiring fresh clients.
        self._shutdown = False
        self.subscription_task = None
        self.redis_client = None
        self.redis_subscriber = None
        try:
            self.redis_client = redis.from_url(settings.REDIS_URL)
            self.redis_subscriber = redis.from_url(settings.REDIS_URL)

            # Test connections
            await self.redis_client.ping()
            await self.redis_subscriber.ping()

            # Start Redis subscription for distributed events
            self.subscription_task = asyncio.create_task(self._redis_subscriber())

            logger.info("Event publisher initialized with Redis support")

        except (RedisError, OSError) as e:
            logger.warning(
                "Failed to initialize Redis for event publishing, using local-only mode",
                error=str(e),
            )
            if self.redis_client:
                with contextlib.suppress(Exception):
                    await self.redis_client.close()
            if self.redis_subscriber:
                with contextlib.suppress(Exception):
                    await self.redis_subscriber.close()
            self.redis_client = None
            self.redis_subscriber = None
            self.subscription_task = None

    async def shutdown(self) -> None:
        """Shutdown the event publisher."""
        self._shutdown = True

        # Cancel subscription task
        subscription_task = self.subscription_task
        redis_client = self.redis_client
        redis_subscriber = self.redis_subscriber
        self.subscription_task = None
        self.redis_client = None
        self.redis_subscriber = None

        if subscription_task:
            subscription_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await subscription_task

        if redis_client:
            with contextlib.suppress(Exception):
                await redis_client.close()
        if redis_subscriber:
            with contextlib.suppress(Exception):
                await redis_subscriber.close()

        logger.info("Event publisher shutdown complete")

    async def publish_progress_update(
        self,
        project_id: UUID,
        progress: ProgressUpdate,
        include_cli_format: bool = True,
    ) -> None:
        """Publish a progress update event."""
        message = WSMessage(
            type=WSMessageType.PROGRESS,
            project_id=project_id,
            data=progress.model_dump(),
        )

        await self._publish_event(message)

        logger.debug(
            "Published progress update",
            project_id=str(project_id),
            progress_percentage=progress.progress_percentage,
        )

    async def publish_run_event(
        self,
        *,
        run_id: str,
        event_type: str,
        payload: dict[str, Any],
        event_id: str,
        sequence: int,
        idempotency_key: str,
        occurred_at: str | None = None,
    ) -> bool:
        """Deliver one durable run event's envelope to the run-events Redis channel.

        Called by the outbox relay (``src/api/services/outbox_relay.py``) for
        each claimed row. This is a delivery mechanism only — the event this
        call describes already exists durably in ``agent_run_events`` before
        this is ever invoked; a failed or skipped publish here does not lose
        the event, only delays a redelivery attempt.

        ``event_id``, ``sequence``, and ``idempotency_key`` are required,
        not optional enrichments: the outbox module's own contract is that
        "consumers must dedupe on ``idempotency_key``" (see
        ``src/api/services/outbox_relay.py``'s module docstring), and a
        consumer cannot dedupe on a key it was never sent. Making them
        required keyword arguments means a future call site that forgets to
        pass them fails loudly at the call, not silently on the wire.

        Deliberately Redis-only, not a WebSocket broadcast: there is no
        project-scoped routing available for an arbitrary persisted run
        event today (``AgentRun`` carries no project reference), so
        broadcasting one to every connected client via
        ``ConnectionManager.broadcast_to_all`` would leak run payloads across
        tenants. Deriving a properly tenant-scoped WebSocket/SSE stream from
        the persisted event log is a separate, later piece of work.

        Returns:
            ``True`` if Redis accepted the publish, ``False`` if Redis is
            unavailable (local-only mode) or the publish raised — the outbox
            relay uses this to decide whether to mark the delivery row
            delivered or retry it later.
        """
        if not self.redis_client:
            return False
        try:
            await self.redis_client.publish(
                "research_platform:run_events",
                json.dumps(
                    {
                        "run_id": run_id,
                        "event_type": event_type,
                        "payload": payload,
                        "occurred_at": occurred_at,
                        "event_id": event_id,
                        "sequence": sequence,
                        "idempotency_key": idempotency_key,
                    },
                    default=str,
                ),
            )
            return True
        except (RedisError, OSError) as e:
            logger.warning(
                "Failed to publish run event to Redis",
                error=str(e),
                run_id=run_id,
                event_type=event_type,
            )
            return False

    async def _publish_event(self, message: WSMessage) -> None:
        """
        Publish an event both locally and to Redis.

        Args:
            message: WebSocket message to publish
        """
        # Publish locally to WebSocket connections
        if message.project_id:
            await websocket_manager.broadcast_to_project(message.project_id, message)
        else:
            await websocket_manager.broadcast_to_all(message)

        # Publish to Redis for distribution across instances
        if self.redis_client:
            try:
                await self.redis_client.publish(
                    "research_platform:events",
                    json.dumps(
                        {
                            **message.model_dump(mode="json"),
                            "_origin": self._instance_id,
                        }
                    ),
                )
            except (RedisError, OSError) as e:
                logger.warning(
                    "Failed to publish event to Redis",
                    error=str(e),
                    message_type=message.type,
                )

    async def _redis_subscriber(self) -> None:
        """Background task to handle Redis pub/sub events from other instances."""
        if not self.redis_subscriber:
            return

        try:
            pubsub = self.redis_subscriber.pubsub()
            await pubsub.subscribe("research_platform:events")

            logger.info("Started Redis event subscription")

            while not self._shutdown:
                try:
                    message = await pubsub.get_message(timeout=1.0)

                    if message and message["type"] == "message":
                        event_data = json.loads(message["data"])
                        # Already delivered locally by _publish_event
                        if event_data.pop("_origin", None) == self._instance_id:
                            continue
                        ws_message = WSMessage(**event_data)

                        # Broadcast to local WebSocket connections
                        # (Skip Redis publishing to avoid loops)
                        if ws_message.project_id:
                            await websocket_manager.broadcast_to_project(
                                ws_message.project_id, ws_message
                            )
                        else:
                            await websocket_manager.broadcast_to_all(ws_message)

                        logger.debug(
                            "Received and broadcasted Redis event",
                            message_type=ws_message.type,
                            project_id=(
                                str(ws_message.project_id)
                                if ws_message.project_id
                                else None
                            ),
                        )

                except TimeoutError:
                    # Timeout is expected
                    continue

                except (RedisError, ValueError) as e:
                    logger.error(
                        "Error processing Redis event",
                        error=str(e),
                    )
                    await asyncio.sleep(1)  # Brief pause before retrying

            await pubsub.unsubscribe("research_platform:events")
            await pubsub.close()

        except (RedisError, OSError) as e:
            logger.error(
                "Redis subscription error",
                error=str(e),
            )


# Global event publisher instance
event_publisher = EventPublisher()
