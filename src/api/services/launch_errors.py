"""Shared HTTP error mapping for workflow launch and research execution routes.

Preserves ``HTTPException`` and typed admission/launch errors with documented
status codes and machine-readable codes, while logging unexpected exceptions
under a correlation ID and never returning raw internal exception text.
"""

from __future__ import annotations

import uuid
from typing import Any, NoReturn

from fastapi import HTTPException, status
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from structlog import get_logger

from src.agents.llm_worker_base import PlanProviderUnavailableError
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionTopologyUnsupportedError,
)
from src.api.services.direct_execution_service import (
    ExecutionCapacitySaturatedError,
    ProviderNotConfiguredError,
    RunAdmissionError,
    RunIdempotencyConflictError,
    RunParamsConflictError,
)
from src.api.services.execution_authority_resolver import (
    ExecutionAuthorityError,
    ExecutionAuthorityUnavailableError,
)
from src.api.services.workflow_launch_service import WorkflowLaunchRejectedError
from src.core.budget import BudgetExceededError, DailySpendCapExceededError
from src.repositories.run_lifecycle_repository import RunCapExceededError

logger = get_logger()


def refuse_dry_run(dry_run: bool) -> None:
    """Refuse dry_run=True until a cost-free sample path exists."""
    if dry_run:
        raise WorkflowLaunchRejectedError(
            "DRY_RUN_UNAVAILABLE",
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Dry-run execution is unavailable; submit with dry_run=false for a live run",
        )


def map_launch_error(
    exc: Exception,
    *,
    operation: str = "workflow_launch",
    log: Any | None = None,
) -> HTTPException:
    """Translate a typed launch or admission error into a sanitized HTTPException."""
    if isinstance(exc, HTTPException):
        return exc

    if isinstance(exc, WorkflowLaunchRejectedError):
        return HTTPException(
            status_code=exc.http_status,
            detail={"code": exc.code, "message": exc.message},
        )

    if isinstance(exc, ExecutionAuthorityUnavailableError):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": exc.code},
        )

    if isinstance(exc, ExecutionAuthorityError):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": exc.code},
        )

    if isinstance(exc, RunParamsConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": exc.code},
        )

    if isinstance(exc, RunIdempotencyConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": exc.code,
                "message": "Idempotency key is already bound to a different request",
            },
        )

    if isinstance(exc, RunCapExceededError):
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={"code": exc.code},
        )

    if isinstance(exc, DailySpendCapExceededError):
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "code": exc.code,
                "message": "Organization daily spend cap exceeded",
            },
        )

    if isinstance(exc, ProviderNotConfiguredError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": exc.code,
                "message": "Model provider is not configured",
            },
        )

    if isinstance(exc, PlanProviderUnavailableError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "PROVIDER_UNAVAILABLE",
                "message": "Configured model provider is unavailable",
            },
        )

    if isinstance(exc, (RunAdmissionError, SQLAlchemyError)):
        (log or logger).error(
            "launch_persistence_unavailable",
            operation=operation,
            error_type=type(exc).__name__,
        )
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "PERSISTENCE_UNAVAILABLE",
                "message": "Execution persistence is temporarily unavailable",
            },
        )

    if isinstance(
        exc,
        (BudgetExceededError, ExecutionTopologyUnsupportedError, ValidationError),
    ):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": str(getattr(exc, "code", "VALIDATION_ERROR")),
                "message": "Request does not satisfy workflow constraints",
            },
        )

    if isinstance(exc, ValueError):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "BAD_REQUEST", "message": "Invalid launch request"},
        )

    if isinstance(exc, ExecutionCapacitySaturatedError) or (
        isinstance(exc, RuntimeError) and "Maximum concurrent executions" in str(exc)
    ):
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "code": "CAPACITY_SATURATED",
                "message": "Execution capacity limit reached",
            },
        )

    correlation_id = uuid.uuid4().hex
    (log or logger).error(
        "launch_unexpected_error",
        operation=operation,
        correlation_id=correlation_id,
        error_type=type(exc).__name__,
        exc_info=exc,
    )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "code": "INTERNAL_SERVER_ERROR",
            "message": "Internal server error",
            "details": {"correlation_id": correlation_id},
        },
    )


def raise_launch_http_error(
    exc: Exception,
    *,
    operation: str = "workflow_launch",
    log: Any | None = None,
) -> NoReturn:
    """Raise the mapped HTTPException for a launch or admission error."""
    mapped = map_launch_error(exc, operation=operation, log=log)
    if mapped is exc:
        raise exc
    raise mapped from exc


def internal_error_exception(
    exc: Exception,
    *,
    operation: str,
    message: str = "Internal server error",
    code: str = "INTERNAL_SERVER_ERROR",
    log: Any | None = None,
) -> HTTPException:
    """Build a generic 500 HTTPException with correlation ID and zero raw exception text."""
    correlation_id = uuid.uuid4().hex
    (log or logger).error(
        "unexpected_api_error",
        operation=operation,
        correlation_id=correlation_id,
        error_type=type(exc).__name__,
        exc_info=exc,
    )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "code": code,
            "message": message,
            "details": {"correlation_id": correlation_id},
        },
    )


__all__ = [
    "internal_error_exception",
    "map_launch_error",
    "raise_launch_http_error",
    "refuse_dry_run",
]
