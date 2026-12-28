from dataclasses import replace

import pytest

from src.core.contracts.execution_plan import RoutingEdge
from src.core.contracts.provenance import ToolInvocation
from src.core.contracts.provenance import ToolInvocationStatus as Status
from src.core.contracts.trust import TrustClassification
from src.core.tools import EVENT_COMPLETED, EVENT_REQUESTED, ToolAuditEvent
from src.core.tools.trajectory import (
    OrderedEvent,
    TrajectoryOrderError,
    TrajectoryView,
    build_trajectory,
    dependencies_from_edges,
    order_from_events,
)

from .conftest import NOW


def call(
    key: str,
    status: Status = Status.SUCCEEDED,
    *,
    tool: str = "search",
    task: str = "task",
) -> ToolInvocation:
    succeeded = status == Status.SUCCEEDED
    pending = status in (Status.REQUESTED, Status.RUNNING)
    return ToolInvocation(
        tool_invocation_id=key,
        run_id="run",
        attempt_id="try",
        task_id=task,
        tool_name=tool,
        tool_version="1",
        capability_scope="read",
        idempotency_key=key,
        status=status,
        requested_at=NOW,
        completed_at=None if pending else NOW,
        input={"q": key},
        input_trust=TrustClassification.USER_SUPPLIED,
        output={"ok": True} if succeeded else None,
        output_trust=TrustClassification.USER_SUPPLIED if succeeded else None,
        error_code=None if succeeded or pending else "refused",
    )


def event(key: str, kind: str, scope: str | None = None) -> ToolAuditEvent:
    return ToolAuditEvent(
        event_id=f"{key}-{kind}",
        run_id="run",
        task_id="task",
        attempt_id="try",
        aggregate_id=key,
        event_type=kind,
        occurred_at=NOW,
        producer="tools",
        deduplication_key=f"{key}-{kind}",
        payload={} if scope is None else {"worker_scope": scope},
    )


def view(
    calls: list[ToolInvocation],
    order: dict[str, OrderedEvent],
    *,
    recorded: bool = False,
    deps: dict[str, set[str]] | None = None,
) -> TrajectoryView:
    return build_trajectory(
        run_id="run",
        attempt_id="try",
        recorded=recorded,
        invocations=calls,
        order=order,
        worker_dependencies=deps,
    )


def test_orders_by_event_sequence_not_timestamp():
    rows = [call("later"), call("first")]
    result = view(
        rows, {"later": OrderedEvent(7, "p:B"), "first": OrderedEvent(3, "p:A")}
    )
    assert [s.tool_invocation_id for s in result.calls] == ["first", "later"]


@pytest.mark.parametrize("memory", [False, True])
def test_ordinals_are_zero_based_ranks_within_each_attempt(memory):
    if memory:
        filler = replace(event("noise", EVENT_REQUESTED), event_type="other")
        events = (
            [filler] * 3
            + [event("first", EVENT_REQUESTED)]
            + [filler] * 3
            + [event("second", EVENT_COMPLETED)]
        )
        order = order_from_events(events)
        assert [order[key].sequence for key in ("first", "second")] == [3, 7]
    else:
        order = {"first": OrderedEvent(3, None), "second": OrderedEvent(7, None)}
    result = view([call("second"), call("first")], order)
    assert [(s.tool_invocation_id, s.sequence_ordinal) for s in result.calls] == [
        ("first", 0),
        ("second", 1),
    ]


def test_earliest_event_supplies_order_and_scope():
    events = [
        event("recover", EVENT_REQUESTED, "p:A"),
        event("legacy", EVENT_REQUESTED),
        event("denial", EVENT_COMPLETED, "p:B"),
        event("legacy", EVENT_COMPLETED),
        event("recover", EVENT_COMPLETED),
    ]
    result = view(
        [
            call("recover", Status.REQUESTED),
            call("legacy", Status.REQUESTED),
            call("denial", Status.DENIED),
            call("legacy"),
            call("recover", Status.FAILED),
        ],
        order_from_events(events),
    )
    assert [
        (s.tool_invocation_id, s.worker_scope, s.status, s.denied) for s in result.calls
    ] == [
        ("recover", "p:A", Status.FAILED, False),
        ("legacy", None, Status.SUCCEEDED, False),
        ("denial", "p:B", Status.DENIED, True),
    ]
    assert result.calls[1].worker_id is None
    assert result.calls[1].depends_on_worker_ids is None
    assert result.calls[0].error_code == "refused"
    assert result.calls[1].input == {"q": "legacy"}
    assert result.calls[1].output == {"ok": True}


def test_missing_order_is_an_error():
    with pytest.raises(TrajectoryOrderError, match="missing"):
        view([call("missing")], {})


def test_shared_memory_store_ranks_only_this_runs_attempt():
    rows = [
        call("sibling").model_copy(update={"attempt_id": "other"}),
        call("foreign").model_copy(update={"run_id": "other"}),
        call("own"),
    ]
    result = view(rows, {"own": OrderedEvent(7, "p:B")})
    assert [
        (step.tool_invocation_id, step.sequence_ordinal) for step in result.calls
    ] == [("own", 0)]


def test_independent_workers_can_commit_in_either_order():
    rows = [call("b"), call("c")]
    parents = {"A": set(), "B": {"A"}, "C": {"A"}}
    for first, second in [("b", "c"), ("c", "b")]:
        order = {
            first: OrderedEvent(3, f"p:{first.upper()}"),
            second: OrderedEvent(7, f"p:{second.upper()}"),
        }
        result = view(rows, order, deps=parents)
        assert [
            (s.tool_invocation_id, s.sequence_ordinal, s.depends_on_worker_ids)
            for s in result.calls
        ] == [(first, 0, ("A",)), (second, 1, ("A",))]


@pytest.mark.parametrize("recorded", [True, False])
def test_completeness_comes_from_the_caller(recorded):
    result = view([call("x")], {"x": OrderedEvent(1, None)}, recorded=recorded)
    assert (result.run_id, result.attempt_id, result.recorded) == (
        "run",
        "try",
        recorded,
    )


def test_interleaved_workers_preserve_retries():
    calls = [call("x", Status.FAILED), call("y"), call("z")]
    order = {
        key: OrderedEvent(n, scope, n + 1)
        for key, n, scope in [("x", 0, "p:A"), ("y", 2, "p:B"), ("z", 4, "p:A")]
    }
    a, b, retry = view(calls, order).calls
    assert [a.retry_index, b.retry_index, retry.retry_index] == [0, 0, 1]
    assert a.retry_group == retry.retry_group != b.retry_group


@pytest.mark.parametrize("scope", [None, "p:part:A", "p:", ":A"])
def test_unscoped_calls_are_independent(scope):
    x, y = view(
        [call("x", Status.FAILED), call("y")],
        {"x": OrderedEvent(0, scope, 1), "y": OrderedEvent(2, scope, 3)},
    ).calls
    assert [x.retry_index, y.retry_index] == [0, 0]
    assert x.retry_group != y.retry_group
    assert x.worker_scope == scope
    assert x.worker_id is None


@pytest.mark.parametrize("overlap", [True, False])
def test_reissue_requires_a_preceding_failure(overlap):
    request_y = event("y", EVENT_REQUESTED, "p:A")
    fail_x = event("x", EVENT_COMPLETED, "p:A")
    events = [
        event("x", EVENT_REQUESTED, "p:A"),
        *([request_y, fail_x] if overlap else [fail_x, request_y]),
        event("y", EVENT_COMPLETED, "p:A"),
    ]
    x, y = view([call("x", Status.FAILED), call("y")], order_from_events(events)).calls
    assert [x.retry_index, y.retry_index] == ([0, 0] if overlap else [0, 1])
    assert (x.retry_group == y.retry_group) is (not overlap)


@pytest.mark.parametrize(
    "middle,tool,task,expected",
    [
        (Status.SUCCEEDED, "search", "task", [0, 1, 0]),
        (Status.RUNNING, "search", "task", [0, 0, 0]),
        (Status.FAILED, "other", "task", [0, 0, 0]),
        (Status.FAILED, "search", "other", [0, 0, 1]),
    ],
)
def test_retry_chain_breaks(middle, tool, task, expected):
    rows = [
        call("x", Status.FAILED),
        call("y", middle, tool=tool, task=task),
        call("z"),
    ]
    order = {
        row.tool_invocation_id: OrderedEvent(
            2 * i, "p:A", 2 * i + 1 if row.completed_at else None
        )
        for i, row in enumerate(rows)
    }
    assert [s.retry_index for s in view(rows, order).calls] == expected


def test_dependencies_keep_only_known_worker_edges():
    edges = [
        RoutingEdge(source_node_id=a, target_node_id=b, relation="depends_on")
        for a, b in [("A", "B"), ("root", "A"), ("B", "root")]
    ]
    deps = dependencies_from_edges(["A", "B"], edges)
    assert deps == {"A": set(), "B": {"A"}}
    scopes = ["p:A", "p:B", "p:absent", "p:part:B"]
    rows = [call(str(i)) for i in range(4)]
    for positions in [(0, 1, 2, 3), (1, 0, 2, 3)]:
        order = {
            str(i): OrderedEvent(positions[i], scope) for i, scope in enumerate(scopes)
        }
        steps = view(rows, order, deps=deps).calls
        by_scope = {
            s.worker_scope: (s.worker_id, s.depends_on_worker_ids, s.sequence_ordinal)
            for s in steps
        }
        assert by_scope == {
            "p:A": ("A", (), positions[0]),
            "p:B": ("B", ("A",), positions[1]),
            "p:absent": ("absent", None, 2),
            "p:part:B": (None, None, 3),
        }
        assert all(s.depends_on_worker_ids is None for s in view(rows, order).calls)


def test_a_long_retry_chain_keeps_counting():
    rows = [call("x", Status.FAILED), call("y", Status.FAILED), call("z")]
    order = {
        row.tool_invocation_id: OrderedEvent(2 * i, "p:A", 2 * i + 1)
        for i, row in enumerate(rows)
    }
    steps = view(rows, order).calls
    assert [s.retry_index for s in steps] == [0, 1, 2]
    assert len({s.retry_group for s in steps}) == 1


@pytest.mark.parametrize("scope", ["p:" + "w" * 256, "p" * 256 + ":A"])
def test_an_invalid_scope_component_leaves_the_worker_unknown(scope):
    rows = [call("x")]
    steps = view(rows, {"x": OrderedEvent(0, scope)}, deps={"A": set()}).calls
    assert steps[0].worker_scope == scope
    assert (steps[0].worker_id, steps[0].depends_on_worker_ids) == (None, None)


def test_parents_serialize_in_a_stable_order():
    deps = {"D": {"C", "B", "A"}}
    step = view([call("x")], {"x": OrderedEvent(0, "p:D")}, deps=deps).calls[0]
    assert step.depends_on_worker_ids == ("A", "B", "C")
    assert '"depends_on_worker_ids":["A","B","C"]' in step.canonical_json()
