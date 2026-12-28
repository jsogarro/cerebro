"""Exercise the SDK interfaces used by routing and the native evaluation mirror."""

from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def test_langfuse_preserves_explicit_trace_id_and_accepts_query_seed() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    client = Langfuse(
        public_key="pk-lane2-characterization",
        secret_key="synthetic",
        tracer_provider=provider,
        span_exporter=exporter,
    )
    try:
        explicit = "0123456789abcdef0123456789abcdef"
        fallback = client.create_trace_id(seed="synthetic-query")
        assert len(fallback) == 32 and int(fallback, 16) > 0
        for trace_id in (explicit, fallback):
            observation = client.start_observation(
                name="routing", as_type="span", trace_context={"trace_id": trace_id}
            )
            observation.end()
            assert observation.trace_id == trace_id
        client.flush()
        assert [
            format(span.context.trace_id, "032x")
            for span in exporter.get_finished_spans()
        ] == [explicit, fallback]
    finally:
        client.shutdown()
        provider.shutdown()


def test_native_logs_round_trip_preserves_event_name() -> None:
    from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
    from opentelemetry.logs import LogRecord
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.logs.export import (
        InMemoryLogRecordExporter,
        SimpleLogRecordProcessor,
    )

    OTLPLogExporter(endpoint="http://localhost:4318/v1/logs").shutdown()
    exporter = InMemoryLogRecordExporter()
    provider = LoggerProvider(shutdown_on_exit=False)
    try:
        provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
        provider.get_logger("probe").emit(LogRecord(event_name="probe.event"))
        assert provider.force_flush()
        (record,) = exporter.get_finished_logs()
        assert record.log_record.event_name == "probe.event"
    finally:
        provider.shutdown()
