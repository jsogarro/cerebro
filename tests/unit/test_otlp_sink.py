"""Unit tests for the in-stack OTLP/HTTP trace sink."""

from __future__ import annotations

import gzip
import threading
from pathlib import Path

import httpx
import pytest
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from src.core.otel import init_otel, shutdown_otel, trace_run_span, trace_worker_span
from tests.e2e.otlp_sink import create_server


@pytest.fixture
def sink_url(tmp_path: Path):
    server = create_server("127.0.0.1", 0, log_path=tmp_path / "spans.jsonl")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_workflow_and_agent_spans_are_queryable_by_numeric_uuid(sink_url: str) -> None:
    run_id = "abcdefab-1234-4321-9234-123456789012"
    protected_id = "abcdefab-1234-4321-9234-987654321012"
    exporter = OTLPSpanExporter(endpoint=f"{sink_url}/v1/traces")
    assert init_otel(
        span_exporter=exporter,
        secret_values_provider=lambda: frozenset({protected_id}),
        force_enable=True,
    )
    try:
        with (
            trace_run_span(run_id=run_id) as workflow,
            trace_worker_span(run_id=run_id, agent_name="literature_review"),
        ):
            assert workflow is not None
            workflow.set_attribute("note", run_id)
        with trace_run_span(run_id=protected_id):
            pass
        with trace_run_span(run_id="reader@example.org"):
            pass
    finally:
        shutdown_otel()

    response = httpx.get(f"{sink_url}/spans", params={"run_id": run_id}, timeout=5.0)
    response.raise_for_status()
    spans = response.json()
    assert {span["name"] for span in spans} == {
        "invoke_workflow research_workflow",
        "invoke_agent literature_review",
    }
    assert all(span["attributes"]["cerebro.run_id"] == run_id for span in spans)
    assert all(span["attributes"]["gen_ai.conversation.id"] == run_id for span in spans)
    assert len({span["trace_id"] for span in spans}) == 1
    all_spans = httpx.get(f"{sink_url}/spans", timeout=5.0)
    all_spans.raise_for_status()
    assert len(all_spans.json()) == 4
    assert protected_id not in all_spans.text
    assert "reader@example.org" not in all_spans.text
    assert any(
        span["attributes"]["gen_ai.conversation.id"] == "[EMAIL]"
        for span in all_spans.json()
    )
    assert "123456789012" not in next(
        span["attributes"]["note"] for span in spans if "note" in span["attributes"]
    )


def test_exported_span_is_returned_with_its_attributes(sink_url: str) -> None:
    provider = TracerProvider(resource=Resource.create({"service.name": "svc-unit"}))
    exporter = OTLPSpanExporter(endpoint=f"{sink_url}/v1/traces")
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test-tracer")

    with tracer.start_as_current_span("invoke_workflow demo") as span:
        span.set_attribute("cerebro.run_id", "r1")
        span.set_attribute("attempt", 2)
        span.set_attribute("ok", True)
        expected_trace_id = f"{span.get_span_context().trace_id:032x}"
        expected_span_id = f"{span.get_span_context().span_id:016x}"

    provider.force_flush()
    provider.shutdown()

    matching = httpx.get(f"{sink_url}/spans", params={"run_id": "r1"}, timeout=5.0)
    assert matching.status_code == 200
    spans = matching.json()
    assert len(spans) == 1
    record = spans[0]
    assert record["name"] == "invoke_workflow demo"
    assert record["trace_id"] == expected_trace_id
    assert record["span_id"] == expected_span_id
    assert record["service_name"] == "svc-unit"
    assert record["attributes"]["cerebro.run_id"] == "r1"
    assert record["attributes"]["attempt"] == 2
    assert record["attributes"]["ok"] is True

    other = httpx.get(f"{sink_url}/spans", params={"run_id": "other"}, timeout=5.0)
    assert other.status_code == 200
    assert other.json() == []

    by_trace = httpx.get(
        f"{sink_url}/spans", params={"trace_id": expected_trace_id}, timeout=5.0
    )
    assert by_trace.status_code == 200
    assert [s["span_id"] for s in by_trace.json()] == [expected_span_id]

    wrong_trace = httpx.get(
        f"{sink_url}/spans", params={"trace_id": "0" * 32}, timeout=5.0
    )
    assert wrong_trace.status_code == 200
    assert wrong_trace.json() == []


def test_gzip_encoded_export_is_accepted(sink_url: str) -> None:
    request = ExportTraceServiceRequest()
    resource_span = request.resource_spans.add()
    attr = resource_span.resource.attributes.add()
    attr.key = "service.name"
    attr.value.string_value = "gzip-svc"
    scope_span = resource_span.scope_spans.add()
    span = scope_span.spans.add()
    span.trace_id = bytes.fromhex("11" * 16)
    span.span_id = bytes.fromhex("22" * 8)
    span.name = "gzip.span"
    run_attr = span.attributes.add()
    run_attr.key = "cerebro.run_id"
    run_attr.value.string_value = "gzip-r1"

    compressed = gzip.compress(request.SerializeToString())
    resp = httpx.post(
        f"{sink_url}/v1/traces",
        content=compressed,
        headers={
            "Content-Type": "application/x-protobuf",
            "Content-Encoding": "gzip",
        },
        timeout=5.0,
    )
    assert resp.status_code == 200

    spans = httpx.get(
        f"{sink_url}/spans", params={"run_id": "gzip-r1"}, timeout=5.0
    ).json()
    assert len(spans) == 1
    assert spans[0]["name"] == "gzip.span"
    assert spans[0]["service_name"] == "gzip-svc"
    assert spans[0]["trace_id"] == "11" * 16


def test_a_malformed_body_is_400_and_stores_nothing(sink_url: str) -> None:
    resp = httpx.post(
        f"{sink_url}/v1/traces",
        content=b"\xff\xff\xffnot-valid-protobuf",
        headers={"Content-Type": "application/x-protobuf"},
        timeout=5.0,
    )
    assert resp.status_code == 400

    bad_gzip = httpx.post(
        f"{sink_url}/v1/traces",
        content=b"not-gzip-bytes",
        headers={
            "Content-Type": "application/x-protobuf",
            "Content-Encoding": "gzip",
        },
        timeout=5.0,
    )
    assert bad_gzip.status_code == 400

    all_spans = httpx.get(f"{sink_url}/spans", timeout=5.0).json()
    assert all_spans == []
