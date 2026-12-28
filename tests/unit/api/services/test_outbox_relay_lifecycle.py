"""Unit coverage for ``OutboxRelay``'s background task lifecycle.

The claim/deliver/finalize SQL behavior needs a real database and is covered
in ``tests/integration/test_outbox_relay.py``; this only exercises
``start``/``stop`` idempotency and that the polling loop actually calls
``run_once`` without needing any real persistence underneath it.
"""

import asyncio

import pytest

from src.api.services.outbox_relay import OutboxRelay


class _CountingRelay(OutboxRelay):
    """Overrides ``run_once`` so the loop never touches a real session."""

    def __init__(self) -> None:
        super().__init__(
            session_factory=object(),  # never called
            event_publisher=object(),  # never called
            poll_interval_seconds=0.01,
        )
        self.calls = 0
        self.release = asyncio.Event()

    async def run_once(self) -> int:
        self.calls += 1
        if self.calls >= 3:
            self.release.set()
        return 0


@pytest.mark.asyncio
async def test_start_polls_run_once_repeatedly_until_stopped() -> None:
    relay = _CountingRelay()

    relay.start()
    await asyncio.wait_for(relay.release.wait(), timeout=2)
    await relay.stop()

    assert relay.calls >= 3


@pytest.mark.asyncio
async def test_start_is_idempotent_while_already_running() -> None:
    relay = _CountingRelay()

    relay.start()
    first_task = relay._task
    relay.start()  # must not spawn a second loop

    assert relay._task is first_task

    await relay.stop()


@pytest.mark.asyncio
async def test_stop_before_start_does_not_raise() -> None:
    relay = _CountingRelay()

    await relay.stop()

    assert relay._task is None


def test_handler_timeout_must_be_shorter_than_the_lease_when_handlers_are_registered():
    from unittest.mock import AsyncMock

    kwargs = {"session_factory": object(), "event_publisher": object()}
    handlers = {"judge": AsyncMock()}
    with pytest.raises(ValueError, match="lease"):
        OutboxRelay(
            **kwargs,
            handlers=handlers,
            claim_lease_seconds=1,
            handler_timeout_seconds=1,
        )
    OutboxRelay(
        **kwargs, handlers=handlers, claim_lease_seconds=1, handler_timeout_seconds=0.9
    )
    OutboxRelay(**kwargs, claim_lease_seconds=0)


def test_included_and_excluded_destinations_must_not_overlap():
    with pytest.raises(ValueError, match="overlap"):
        OutboxRelay(
            session_factory=object(),
            event_publisher=object(),
            destinations=frozenset({"judge"}),
            excluded_destinations=frozenset({"judge"}),
        )


def test_build_outbox_relays_shapes_the_main_and_long_relays():
    from unittest.mock import AsyncMock

    from src.api.services.outbox_relay import build_outbox_relays

    handlers = {"evaluation": AsyncMock()}
    kwargs = {
        "session_factory": object(),
        "event_publisher": object(),
        "handlers": handlers,
        "handler_timeout_seconds": 7,
        "poll_interval_seconds": 0.1,
    }
    (main,) = build_outbox_relays(**kwargs, long_handlers={})
    assert main.excluded_destinations == frozenset()
    long_handlers = {"judge": AsyncMock()}
    main, long = build_outbox_relays(**kwargs, long_handlers=long_handlers)
    assert main.handlers == handlers and main.handler_timeout_seconds == 7
    assert main.excluded_destinations == long.destinations == {"judge"}
    assert long.handlers == long_handlers and long.batch_size == 1
    assert (long.claim_lease_seconds, long.handler_timeout_seconds) == (300, 240)
    assert main.poll_interval_seconds == long.poll_interval_seconds == 0.1
    with pytest.raises(ValueError, match="overlap"):
        build_outbox_relays(**kwargs, long_handlers=handlers)
