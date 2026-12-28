"""Local collector configuration and opt-in, receiver-side OTLP check."""

import json
import os
import re
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = "http://otel-collector:4318"


def test_collector_profile_wires_both_signals():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    collector = services["otel-collector"]
    api = services["api"]
    assert collector["profiles"] == ["observability"]
    assert re.fullmatch(
        r"otel/opentelemetry-collector:[\w.\-]+@sha256:[a-f0-9]{64}", collector["image"]
    )
    assert not collector.get("ports")
    assert (
        "research-network" in collector["networks"]
        and "research-network" in api["networks"]
    )
    assert "otel-collector" not in api["depends_on"]
    assert {k for k, v in services.items() if not v.get("profiles")} == {
        "api",
        "db-roles",
        "migrate",
        "postgres",
        "redis",
        "qdrant",
        "nginx",
        "web",
    }
    assert "ENABLE_TRACING=${ENABLE_TRACING:-false}" in api["environment"]
    assert (
        "OTEL_EXPORTER_OTLP_ENDPOINT=${OTEL_EXPORTER_OTLP_ENDPOINT:-}"
        in api["environment"]
    )
    (mount,) = collector["volumes"]
    source, target, mode = mount.split(":")
    assert mode == "ro"
    assert collector["command"] == [f"--config={target}"]
    config = yaml.safe_load((ROOT / source).read_text())
    assert (
        config["receivers"]["otlp"]["protocols"]["http"]["endpoint"] == "0.0.0.0:4318"
    )
    assert config["exporters"]["debug"]["verbosity"] == "detailed"
    for signal in ("logs", "traces"):
        pipeline = config["service"]["pipelines"][signal]
        assert pipeline["receivers"] == ["otlp"]
        assert pipeline["exporters"] == ["debug"]


def _received_signals(output, run_id):
    records = re.split(r"(?m)^(?=(?:Span|LogRecord) #\d+)", output)
    signals = set()
    for record in records:
        if f"-> cerebro.run_id: Str({run_id})" not in record:
            continue
        if record.startswith("Span #") and re.search(
            r"(?m)^\s*Name\s*:\s*plan\s*$", record
        ):
            signals.add("traces")
        if record.startswith("LogRecord #") and re.search(
            r"(?m)^EventName: gen_ai\.evaluation\.result\s*$", record
        ):
            signals.add("logs")
    return signals


def test_receipt_requires_the_same_run_in_each_decoded_signal():
    trace = (
        "Span #0\n    Name : plan\nAttributes:\n     -> cerebro.run_id: Str(run-a)\n"
    )
    log = "LogRecord #0\nEventName: gen_ai.evaluation.result\nAttributes:\n     -> cerebro.run_id: Str(run-b)\n"
    assert _received_signals(trace, "run-a") == {"traces"}
    assert _received_signals(log + trace, "run-a") == {"traces"}
    assert _received_signals(trace + log.replace("run-b", "run-a"), "run-a") == {
        "traces",
        "logs",
    }


@pytest.mark.skipif(
    os.getenv("CEREBRO_TEST_OTEL_COLLECTOR") != "1",
    reason="set CEREBRO_TEST_OTEL_COLLECTOR=1 and run under docker-gate for the Docker delivery check",
)
@pytest.mark.timeout(2400)
def test_collector_receives_both_api_signals():
    run_id = f"otel-probe-{uuid4().hex}"
    # Run the whole test under docker-gate; gating each call would let a
    # queued slot exceed the per-call timeouts below.
    command = [
        "docker",
        "compose",
        "-p",
        run_id,
        "--profile",
        "observability",
    ]
    env = {
        **os.environ,
        "ENABLE_TRACING": "true",
        "OTEL_EXPORTER_OTLP_ENDPOINT": ENDPOINT,
    }

    def compose(*args, timeout=None):
        return subprocess.run(
            [*command, *args],
            env=env,
            cwd=ROOT,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if args[0] == "logs" else None,
            timeout=timeout,
        ).stdout

    emit = """
import sys
from datetime import UTC, datetime
from src.core.contracts.outcomes import EvaluationResult
from src.core.otel import emit_evaluation_result, init_otel, shutdown_otel, trace_plan_span
run = sys.argv[1]
assert init_otel()
try:
    with trace_plan_span(run):
        pass
    emit_evaluation_result(EvaluationResult(
        evaluation_result_id=run, run_id=run, evaluator_id="probe", evaluator_version="1",
        dimension="probe", status="passed", deterministic=True, score=1, completed_at=datetime.now(UTC),
    ))
finally:
    shutdown_otel()
"""
    compose("config", "-q")
    services = json.loads(compose("config", "--format", "json"))["services"]
    assert "research-network" in services["otel-collector"]["networks"]
    api = services["api"]
    assert "research-network" in api["networks"]
    assert api["environment"]["ENABLE_TRACING"] == "true"
    assert api["environment"]["OTEL_EXPORTER_OTLP_ENDPOINT"] == ENDPOINT
    try:
        compose("up", "-d", "otel-collector")
        compose(
            "run",
            "--build",
            "--rm",
            "--no-deps",
            "-T",
            "--entrypoint",
            "python",
            "api",
            "-c",
            emit,
            run_id,
        )
        deadline = time.monotonic() + 30
        while True:
            output = compose(
                "logs",
                "--no-color",
                "--no-log-prefix",
                "otel-collector",
                timeout=max(0.1, deadline - time.monotonic()),
            )
            received = _received_signals(output, run_id)
            if received == {"traces", "logs"}:
                return
            assert time.monotonic() < deadline, (
                f"collector received {received} for {run_id}"
            )
            time.sleep(0.5)
    finally:
        compose("down", "-v", "--rmi", "local")
