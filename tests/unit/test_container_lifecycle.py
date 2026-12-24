"""Unit tests for session-scoped testcontainer lifecycle and cleanup."""

from __future__ import annotations

from typing import Any

import pytest

from tests.integration import container_lifecycle as cl


class _FakeContainer:
    def __init__(self, cid: str, labels: dict[str, str]) -> None:
        self.id = cid
        self.labels = labels
        self.removed = False
        self.remove_kwargs: dict[str, Any] = {}

    def remove(self, **kwargs: Any) -> None:
        self.removed = True
        self.remove_kwargs = kwargs


class _FakeContainerCollection:
    def __init__(self, containers: list[_FakeContainer]) -> None:
        self._containers = containers
        self.list_calls: list[dict[str, Any]] = []
        self.prune_called = False

    def list(
        self, *, all: bool = False, filters: dict[str, Any] | None = None
    ) -> list[_FakeContainer]:
        self.list_calls.append({"all": all, "filters": filters})
        label_filter = (filters or {}).get("label", "")
        if "=" in label_filter:
            key, value = label_filter.split("=", 1)
            return [c for c in self._containers if c.labels.get(key) == value]
        return list(self._containers)

    def prune(self, *_args: Any, **_kwargs: Any) -> None:
        self.prune_called = True
        raise AssertionError("docker prune must never be called")


class _FakeDockerClient:
    def __init__(self, containers: list[_FakeContainer]) -> None:
        self.containers = _FakeContainerCollection(containers)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_sweep_only_removes_containers_matching_its_own_session_label() -> None:
    own_a = _FakeContainer("own-1", {cl.SESSION_LABEL_KEY: "session-mine"})
    own_b = _FakeContainer(
        "own-2", {cl.SESSION_LABEL_KEY: "session-mine", "other": "x"}
    )
    other_session = _FakeContainer("other-1", {cl.SESSION_LABEL_KEY: "session-other"})
    unlabeled = _FakeContainer("prod-1", {"app": "postgres"})
    client = _FakeDockerClient([own_a, own_b, other_session, unlabeled])

    removed = cl.sweep_session_containers(
        session_id="session-mine", docker_client=client
    )

    assert removed == ["own-1", "own-2"]
    assert own_a.removed and own_a.remove_kwargs == {"force": True, "v": True}
    assert own_b.removed
    assert not other_session.removed
    assert not unlabeled.removed
    assert not client.containers.prune_called
    assert client.containers.list_calls == [
        {
            "all": True,
            "filters": {"label": f"{cl.SESSION_LABEL_KEY}=session-mine"},
        }
    ]


def test_sweep_defensively_skips_mismatched_label_even_if_filter_returns_it() -> None:
    own = _FakeContainer("own-1", {cl.SESSION_LABEL_KEY: "session-mine"})
    stranger = _FakeContainer("stranger-1", {cl.SESSION_LABEL_KEY: "session-other"})

    class _BroadListClient(_FakeDockerClient):
        def __init__(self) -> None:
            super().__init__([own, stranger])
            self.containers.list = lambda **_kw: [own, stranger]  # type: ignore[method-assign]

    client = _BroadListClient()
    removed = cl.sweep_session_containers(
        session_id="session-mine", docker_client=client
    )

    assert removed == ["own-1"]
    assert own.removed
    assert not stranger.removed


def test_managed_postgres_attaches_session_label_and_stops_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []

    class _FakePostgres:
        def __init__(self, **kwargs: Any) -> None:
            events.append(("init", kwargs))

        def start(self) -> _FakePostgres:
            events.append(("start", None))
            return self

        def stop(self) -> None:
            events.append(("stop", None))

    monkeypatch.setattr(cl, "PostgresContainer", _FakePostgres)
    monkeypatch.setattr(cl, "_session_used_containers", False)
    monkeypatch.setattr(cl, "_atexit_registered", True)

    with (
        pytest.raises(RuntimeError, match="boom"),
        cl.managed_postgres_container(
            image="pgvector/pgvector:pg16", session_id="sid-123"
        ),
    ):
        raise RuntimeError("boom")

    assert events[0][0] == "init"
    assert events[0][1]["labels"][cl.SESSION_LABEL_KEY] == "sid-123"
    assert events[1] == ("start", None)
    assert events[2] == ("stop", None)


def test_managed_redis_attaches_session_label_and_stops_on_start_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped = False
    captured_labels: dict[str, str] = {}

    class _FailingRedis:
        def __init__(self, **kwargs: Any) -> None:
            captured_labels.update(kwargs["labels"])

        def start(self) -> _FailingRedis:
            raise TimeoutError("wait timed out")

        def stop(self) -> None:
            nonlocal stopped
            stopped = True

    monkeypatch.setattr(cl, "RedisContainer", _FailingRedis)
    monkeypatch.setattr(cl, "_session_used_containers", False)
    monkeypatch.setattr(cl, "_atexit_registered", True)

    with (
        pytest.raises(TimeoutError, match="wait timed out"),
        cl.managed_redis_container(session_id="sid-redis"),
    ):
        pass

    assert captured_labels == {cl.SESSION_LABEL_KEY: "sid-redis"}
    assert stopped
