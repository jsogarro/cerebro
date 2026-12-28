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

from src.core import otel
from src.core.contracts.outcomes import EvaluationResult


@pytest.fixture(autouse=True)
def reset():
    otel.reset_otel_state()
    yield
    otel.reset_otel_state()


def _result(status="passed", score=None, error=None):
    return EvaluationResult(
        evaluation_result_id="result",
        run_id="synthetic-run",
        evaluator_id="grader",
        evaluator_version="1",
        dimension="coverage",
        status=status,
        deterministic=True,
        score=score,
        error_code=error,
        completed_at=datetime.now(UTC),
        rationale="An ordinary private sentence.",
        details={"note": "Private evaluator details."},
    )


@pytest.mark.parametrize(
    ("status", "score", "error", "optional"),
    [
        ("passed", 1.0, None, {"gen_ai.evaluation.score.value": 1.0}),
        ("failed", 0.0, None, {"gen_ai.evaluation.score.value": 0.0}),
        ("error", None, "BAD_INPUT", {"error.type": "BAD_INPUT"}),
        ("abstained", None, "NO_DATA", {"error.type": "NO_DATA"}),
    ],
)
def test_standalone_mirror_has_exact_attributes(status, score, error, optional):
    exporter = InMemoryLogRecordExporter()
    assert otel.init_otel(
        force_enable=True, span_exporter=InMemorySpanExporter(), log_exporter=exporter
    )
    assert not trace.get_current_span().get_span_context().is_valid
    otel.emit_evaluation_result(_result(status, score, error))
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
        "cerebro.evaluation.deterministic": True,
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
        otel.shutdown_otel()
        shutdown.assert_called_once()
    otel.emit_evaluation_result(_result())
    assert len(exporter.get_finished_logs()) == 1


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
