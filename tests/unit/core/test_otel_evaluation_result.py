"""Native evaluation logs (semantic-conventions-genai revision 56cac97c800e7b669d0328098cf036583083690d)."""

import os
import subprocess
import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from opentelemetry import trace
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from structlog.testing import capture_logs

from src.core import otel
from src.core.contracts.outcomes import EvaluationResult


@pytest.fixture(autouse=True)
def reset():
    otel.reset_otel_state()
    yield
    otel.reset_otel_state()


def _result(status="passed", score=None, error=None, deterministic=True):
    return EvaluationResult(
        evaluation_result_id="result",
        run_id="synthetic-run",
        evaluator_id="grader",
        evaluator_version="1",
        dimension="coverage",
        status=status,
        deterministic=deterministic,
        score=score,
        error_code=error,
        completed_at=datetime.now(UTC),
        rationale="An ordinary private sentence.",
        details={"note": "Private evaluator details."},
    )


@pytest.mark.parametrize(
    ("status", "score", "error", "deterministic", "optional"),
    [
        ("passed", 1.0, None, True, {"gen_ai.evaluation.score.value": 1.0}),
        ("failed", 0.0, "LOW_SCORE", False, {"gen_ai.evaluation.score.value": 0.0}),
        ("error", None, "BAD_INPUT", True, {"error.type": "BAD_INPUT"}),
        ("abstained", None, "NO_DATA", True, {"error.type": "NO_DATA"}),
    ],
)
def test_standalone_mirror_has_exact_attributes(
    status, score, error, deterministic, optional
):
    exporter = InMemoryLogRecordExporter()
    assert otel.init_otel(
        force_enable=True, span_exporter=InMemorySpanExporter(), log_exporter=exporter
    )
    assert not trace.get_current_span().get_span_context().is_valid
    otel.emit_evaluation_result(_result(status, score, error, deterministic))
    (entry,) = exporter.get_finished_logs()
    record = entry.log_record
    assert record.event_name == "gen_ai.evaluation.result"
    assert record.body is None
    assert record.attributes == {
        "gen_ai.evaluation.name": "coverage",
        "gen_ai.evaluation.score.label": status,
        "cerebro.run_id": "synthetic-run",
        "gen_ai.conversation.id": "synthetic-run",
        "cerebro.evaluator.id": "grader",
        "cerebro.evaluator.version": "1",
        "cerebro.evaluation.deterministic": deterministic,
        **optional,
    }
    assert entry.resource == otel.get_otel_tracer_provider().resource


def test_log_provider_lifecycle(monkeypatch):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    exporter = InMemoryLogRecordExporter()
    assert not otel.init_otel(log_exporter=exporter)
    otel.emit_evaluation_result(_result())
    assert not exporter.get_finished_logs()
    monkeypatch.delenv("OTEL_SDK_DISABLED")
    with patch.object(exporter, "shutdown", wraps=exporter.shutdown) as shutdown:
        for _ in range(2):
            assert otel.init_otel(force_enable=True, log_exporter=exporter)
        otel.emit_evaluation_result(_result())
        provider = otel._providers.logs
        otel.shutdown_otel()
        shutdown.assert_called_once()
    with patch.object(provider, "get_logger", wraps=provider.get_logger) as get_logger:
        otel.emit_evaluation_result(_result())
        get_logger.assert_not_called()
    assert len(exporter.get_finished_logs()) == 1


@pytest.mark.parametrize(
    ("setting", "value", "endpoint", "error_type"),
    [
        ("OTEL_LOGRECORD_ATTRIBUTE_COUNT_LIMIT", "invalid", None, "ValueError"),
        (
            "OTEL_PYTHON_EXPORTER_OTLP_HTTP_LOGS_CREDENTIAL_PROVIDER",
            "missing-test-provider",
            "http://collector:4318",
            "RuntimeError",
        ),
    ],
)
def test_bad_logs_configuration_preserves_traces(
    monkeypatch, setting, value, endpoint, error_type
):
    monkeypatch.setenv(setting, value)
    monkeypatch.setattr(
        otel,
        "_read_settings",
        lambda: SimpleNamespace(
            ENABLE_TRACING=True, OTEL_EXPORTER_OTLP_ENDPOINT=endpoint
        ),
    )
    spans = InMemorySpanExporter()
    with capture_logs() as messages:
        assert otel.init_otel(span_exporter=spans)
    assert {
        "event": "otel_log_exporter_init_failed",
        "log_level": "warning",
        "error_type": error_type,
    } in messages
    otel.emit_evaluation_result(_result())
    with otel.trace_plan_span("synthetic-run"):
        pass
    assert [span.name for span in spans.get_finished_spans()] == ["plan"]


def test_invalid_batch_configuration_closes_unattached_log_exporter(monkeypatch):
    monkeypatch.setenv("OTEL_BLRP_MAX_QUEUE_SIZE", "0")
    monkeypatch.setattr(
        otel,
        "_read_settings",
        lambda: SimpleNamespace(OTEL_EXPORTER_OTLP_ENDPOINT="http://collector:4318"),
    )
    with patch(
        "opentelemetry.exporter.otlp.proto.http.log_exporter.OTLPLogExporter"
    ) as exporter:
        assert otel.init_otel(force_enable=True, span_exporter=InMemorySpanExporter())
        exporter.return_value.shutdown.assert_called_once_with()


@pytest.mark.parametrize(
    ("endpoint", "base"),
    [
        ("http://collector:4318", "http://collector:4318"),
        ("http://collector:4318/otlp/", "http://collector:4318/otlp"),
        ("http://collector:4318/otlp/v1/traces", "http://collector:4318/otlp"),
    ],
)
def test_signal_endpoints(monkeypatch, endpoint, base):
    monkeypatch.setattr(
        otel,
        "_read_settings",
        lambda: SimpleNamespace(OTEL_EXPORTER_OTLP_ENDPOINT=endpoint),
    )
    with (
        patch(
            "opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter"
        ) as traces,
        patch(
            "opentelemetry.exporter.otlp.proto.http.log_exporter.OTLPLogExporter"
        ) as logs,
    ):
        assert otel.init_otel(force_enable=True)
        assert traces.call_args.kwargs["endpoint"] == base + "/v1/traces"
        assert logs.call_args.kwargs["endpoint"] == base + "/v1/logs"


def test_global_logger_provider_is_unchanged():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from opentelemetry.logs import get_logger_provider
from src.core import otel
initial = get_logger_provider()
assert otel.init_otel(force_enable=True)
try:
    assert get_logger_provider() is initial
finally:
    otel.shutdown_otel()
""",
        ],
        check=True,
        timeout=30,
    )


def test_disabled_startup_with_logs_unavailable():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import builtins
real_import = builtins.__import__
def without_logs(name, globals=None, *args, **kwargs):
    # Third-party packages can import their own logging integrations at startup.
    if (globals or {}).get("__name__") == "src.core.otel" and (
        name.startswith(("opentelemetry.logs", "opentelemetry.sdk.logs"))
        or name.endswith(".log_exporter")
    ):
        raise AssertionError(f"disabled startup imported {name}")
    return real_import(name, globals, *args, **kwargs)
builtins.__import__ = without_logs
from fastapi.testclient import TestClient
from src.api.main import app
from src.core import otel
with TestClient(app):
    assert otel.get_otel_tracer_provider() is None
""",
        ],
        env={**os.environ, "ENABLE_TRACING": "false"},
        check=True,
        timeout=45,
    )
