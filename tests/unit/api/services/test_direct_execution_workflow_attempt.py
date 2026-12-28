"""Trace the admitted topology inside the real workflow retry boundary."""

from unittest.mock import AsyncMock

import pytest
from opentelemetry.sdk.trace import Span
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from tenacity import RetryError, wait_none

from src.agents.models import AgentResult
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from src.api.services.direct_execution_service import (
    DirectExecutionService,
    ExecutionStatus,
)
from src.core import otel
from tests.test_direct_execution_no_retry_loop import _make_project, _make_service
from tests.unit.ai_brain.integration.test_execution_plan_topology import _plan


@pytest.fixture
def exporter():
    otel.reset_otel_state()
    exporter = InMemorySpanExporter()
    yield exporter
    otel.reset_otel_state()


async def _run(monkeypatch, *, retry=False, fixture=False, reject=False):
    service = _make_service()
    service.supervisor_bridge = MASRSupervisorBridge()
    executor = service.supervisor_bridge.plan_topology_executor
    project = _make_project()
    status = ExecutionStatus(
        execution_id="exec", project_id=str(project.id), status="pending"
    )
    real_body = executor._execute_admitted
    count = 0

    async def body(*args):
        nonlocal count
        count += 1
        if retry and count == 1:
            raise RuntimeError("retry admitted topology")
        return await real_body(*args)

    async def worker(assignment, task):
        return AgentResult(task.id, "success", {"worker": assignment.worker_id}, 1, 0)

    monkeypatch.setattr(executor, "_execute_admitted", body)
    monkeypatch.setattr(executor, "_worker_executor", worker)
    monkeypatch.setattr(executor, "_capability_checker", lambda _: not reject)
    persist = AsyncMock(wraps=service._persist_transition)
    monkeypatch.setattr(service, "_persist_transition", persist)
    execute = DirectExecutionService._execute_research_workflow.retry_with(
        wait=wait_none()
    )
    try:
        await execute(
            service,
            project,
            status,
            routing_decision=service.masr_router.route.return_value,
            execution_plan=_plan(),
            execution_policy=RoutingExecutionPolicy.fixture() if fixture else None,
            fixture_result={} if fixture else None,
        )
    except RetryError as exc:
        if not reject:
            raise
        assert "unavailable" in str(exc.last_attempt.exception())
    return (
        status.status,
        count,
        [c.kwargs["event_type"] for c in persist.await_args_list],
    )


def _workflow_spans(exporter):
    return [
        s
        for s in exporter.get_finished_spans()
        if s.attributes["gen_ai.operation.name"] == "invoke_workflow"
        and s.attributes["cerebro.run_id"] == "run-1"
    ]


async def test_each_admitted_retry_exports_its_attempt(monkeypatch, exporter):
    otel.init_otel(force_enable=True, span_exporter=exporter)
    status, calls, _ = await _run(monkeypatch, retry=True)
    assert (status, calls) == ("completed", 2)
    assert [
        s.attributes["cerebro.workflow_attempt"] for s in _workflow_spans(exporter)
    ] == [1, 2]


async def test_span_end_failure_does_not_retry_workflow(monkeypatch, exporter):
    control = await _run(monkeypatch)
    otel.init_otel(force_enable=True, span_exporter=exporter)
    end = Span.end
    faults = []

    def faulty_end(span, *args, **kwargs):
        if span.name.startswith("invoke_workflow "):
            faults.append(span.name)
            raise RuntimeError("workflow end failed")
        return end(span, *args, **kwargs)

    monkeypatch.setattr(Span, "end", faulty_end)
    observed = await _run(monkeypatch)
    assert len(faults) == 1
    assert observed == control == ("completed", 1, ["run.started", "run.succeeded"])


@pytest.mark.parametrize("fixture", [True, False])
async def test_fixture_and_admission_rejection_open_no_workflow_spans(
    monkeypatch, exporter, fixture
):
    otel.init_otel(force_enable=True, span_exporter=exporter)
    status, calls, _ = await _run(monkeypatch, fixture=fixture, reject=not fixture)
    assert status == ("completed" if fixture else "failed")
    assert calls == 0
    assert _workflow_spans(exporter) == []
