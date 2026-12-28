"""Mirror committed evaluation results to OpenTelemetry."""

from structlog import get_logger

from src.core.evaluation.dispatcher import RecordedEvaluation
from src.core.otel import emit_evaluation_result

logger = get_logger(__name__)


def evaluation_result_hook(recorded: RecordedEvaluation) -> None:
    # A telemetry failure must not affect delivery of the committed result.
    try:
        emit_evaluation_result(recorded.result)
    except Exception as exc:  # slop-ok: swallowed-exception exporter errors are open-ended; logged, never block delivery
        # The message and traceback can carry the rationale, so log the type only.
        logger.warning(
            "evaluation_telemetry_failed",
            evaluation_result_id=recorded.result.evaluation_result_id,
            error_type=type(exc).__name__,
        )
