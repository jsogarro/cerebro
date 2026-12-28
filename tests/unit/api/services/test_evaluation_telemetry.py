from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import uuid4

from src.core.contracts import EvaluationResult
from src.core.evaluation.dispatcher import RecordedEvaluation


def test_recorded_hook_contains_synchronous_emitter_failure(monkeypatch):
    from src.api.services import evaluation_telemetry

    now = datetime.now(UTC)
    result = EvaluationResult(
        evaluation_result_id="result-1",
        run_id="run-1",
        evaluator_id="coverage",
        evaluator_version="1",
        dimension="coverage",
        status="passed",
        deterministic=True,
        completed_at=now,
    )
    recorded = RecordedEvaluation(result, uuid4(), now)
    emit = Mock()
    monkeypatch.setattr(evaluation_telemetry, "emit_evaluation_result", emit)
    evaluation_telemetry.evaluation_result_hook(recorded)
    emit.assert_called_once_with(result)

    emit.reset_mock()
    emit.side_effect = RuntimeError("export failed")
    evaluation_telemetry.evaluation_result_hook(recorded)
    emit.assert_called_once_with(result)


def test_a_contained_emitter_failure_is_logged(monkeypatch):
    from src.api.services import evaluation_telemetry

    now = datetime.now(UTC)
    result = EvaluationResult(
        evaluation_result_id="result-1",
        run_id="run-1",
        evaluator_id="coverage",
        evaluator_version="1",
        dimension="coverage",
        status="passed",
        deterministic=True,
        completed_at=now,
    )
    monkeypatch.setattr(
        evaluation_telemetry,
        "emit_evaluation_result",
        Mock(side_effect=RuntimeError("export failed")),
    )
    log = Mock()
    monkeypatch.setattr(evaluation_telemetry, "logger", log)
    evaluation_telemetry.evaluation_result_hook(
        RecordedEvaluation(result, uuid4(), now)
    )
    log.warning.assert_called_once()
    kwargs = log.warning.call_args.kwargs
    assert kwargs["evaluation_result_id"] == "result-1"
    # The exception and its traceback can carry the rationale; log its type only.
    assert kwargs["error_type"] == "RuntimeError"
    assert "exc_info" not in kwargs
    assert "export failed" not in repr(log.warning.call_args)
