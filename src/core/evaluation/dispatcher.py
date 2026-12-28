"""Run registered evaluators against one finished run and store the outcomes.

Each evaluator's outcomes commit in their own transaction, so one evaluator's
failure never discards a sibling's row. Redelivery is cheap and idempotent: an
evaluator already recorded for a trigger is not called again, and result ids
are deterministic so a repeated write returns the stored row. An ``error`` row
does not count as done, so the next delivery retries that evaluator.

Delivery is the outbox handler's job (``EvaluationOutboxHandler``); nothing
here can authorize tools, edit the report, or change the run's state.
"""

import asyncio
import hmac
import inspect
import json
import uuid
from collections.abc import Awaitable, Callable, Collection, Iterable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession
from structlog import get_logger

from src.core.contracts import EvaluationResult, EvaluationStatus
from src.core.contracts.outcomes import TRIGGER_LIMIT
from src.core.evaluation.events import (
    _NAMESPACE,
    BUILTIN_OUTBOX_DESTINATIONS,
    EVALUATION_REQUESTED_EVENT,
    EVALUATOR_CONTRACT_VIOLATION_CODE,
    EVALUATOR_EXCEPTION_CODE,
)
from src.core.evaluation.registry import (
    ClaimView,
    EvaluationContext,
    Evaluator,
    EvaluatorRegistry,
)
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.run_event import AgentRunEvent
from src.models.db.run_lifecycle import AgentRun
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evaluation_result_repository import (
    EvaluationResultRepository,
    redacted_text,
)
from src.repositories.run_event_repository import RunEventRepository
from src.repositories.tenant_scope import (
    TenantMismatchError,
    get_run_organization_id,
    normalize_organization_id,
)

logger = get_logger()


@dataclass(frozen=True)
class RecordedEvaluation:
    result: EvaluationResult
    organization_id: uuid.UUID
    recorded_at: datetime

    @classmethod
    def from_row(
        cls, row: AgentEvaluationResult, organization_id: uuid.UUID
    ) -> "RecordedEvaluation":
        fields = {
            name: getattr(row, name)
            for name in EvaluationResult.model_fields
            if name != "schema_version"
        }
        fields.update(
            schema_version=row.contract_schema_version,
            completed_at=_utc(row.completed_at),
        )
        return cls(
            EvaluationResult.model_validate(fields),
            organization_id,
            _utc(row.recorded_at),
        )


def _utc(timestamp: datetime) -> datetime:
    return (
        timestamp.astimezone(UTC) if timestamp.tzinfo else timestamp.replace(tzinfo=UTC)
    )


RecordedHook = Callable[[RecordedEvaluation], Awaitable[None] | None]


async def _call_hook(hook: RecordedHook, item: RecordedEvaluation) -> None:
    outcome = hook(item)
    if inspect.isawaitable(outcome):
        await outcome


async def _isolate_notification(notification: Awaitable[None], name: str) -> None:
    # A hook can cancel its own task. Gather returns that cancellation
    # as a result while propagating cancellation of the caller.
    (failure,) = await asyncio.gather(notification, return_exceptions=True)
    if isinstance(failure, (Exception, asyncio.CancelledError)):
        logger.warning(
            "evaluation_hook_failed", hook=name, exception_class=type(failure).__name__
        )
    elif isinstance(failure, BaseException):
        raise failure


async def notify_recorded(
    hooks: Sequence[RecordedHook], recorded: Iterable[RecordedEvaluation]
) -> None:
    for item in recorded:
        for hook in hooks:
            await _isolate_notification(
                _call_hook(hook, item),
                getattr(hook, "__qualname__", type(hook).__qualname__),
            )


async def _notify_from_row(
    hooks: Sequence[RecordedHook], row: AgentEvaluationResult, organization: uuid.UUID
) -> None:
    await notify_recorded(hooks, (RecordedEvaluation.from_row(row, organization),))


def _request_id(event_id: str, trigger: str) -> str:
    from src.core.config import settings

    message = json.dumps(
        ("evaluation.requested", event_id, trigger), separators=(",", ":")
    )
    return hmac.digest(settings.SECRET_KEY.encode(), message.encode(), "sha256").hex()


async def request_evaluation(
    session: AsyncSession,
    *,
    destination: str,
    run_id: str,
    organization_id: uuid.UUID | str,
    trigger: str,
    dedup_key: str,
    routable_destinations: Collection[str],
    evaluator_ids: Collection[str] | None = None,
) -> bool:
    """Enqueue once in the caller's tenant-scoped transaction."""
    if (
        destination in BUILTIN_OUTBOX_DESTINATIONS
        or destination not in routable_destinations
    ):
        raise ValueError(f"unavailable evaluation destination {destination!r}")
    organization = normalize_organization_id(organization_id)
    # NO KEY UPDATE serializes enqueuers while remaining compatible with
    # foreign-key locks acquired by child evaluations in either transaction.
    lock = (
        select(AgentRun.run_id)
        .where(AgentRun.run_id == run_id, AgentRun.organization_id == organization)
        .with_for_update(key_share=True)
    )
    if await session.scalar(lock) is None:
        raise ValueError("run unavailable")
    identity = (str(organization), run_id, destination, dedup_key)
    tuple_id = str(uuid.uuid5(_NAMESPACE, json.dumps(identity, separators=(",", ":"))))
    legacy_id = str(uuid.uuid5(_NAMESPACE, "|".join(identity)))
    # Delimiters can give different runs the same legacy ID. Their individual
    # run locks cannot serialize the choice of which one gets that ID.
    if (
        any("|" in part for part in identity)
        and session.get_bind().dialect.name == "postgresql"
    ):
        await session.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": legacy_id}
        )
    # A separate READ COMMITTED statement sees the previous holder's commit.
    existing = await session.execute(
        select(
            AgentRunEvent.run_id, AgentRunEvent.payload["destination"].as_string()
        ).where(
            AgentRunEvent.organization_id == organization,
            AgentRunEvent.event_id.in_((tuple_id, legacy_id)),
        )
    )
    matches = existing.all()
    if (run_id, destination) in matches:
        return False
    # A rollback writer knows only legacy_id. Use the tuple encoding only
    # when the legacy ID is already occupied and cannot be inserted again.
    event_id = tuple_id if matches else legacy_id
    await RunEventRepository(session).append_event(
        run_id=run_id,
        organization_id=organization,
        event_id=event_id,
        aggregate_type="run",
        aggregate_id=run_id,
        event_type=EVALUATION_REQUESTED_EVENT,
        event_type_version="1",
        occurred_at=datetime.now(UTC),
        producer="evaluation",
        deduplication_key=event_id,
        destinations=(destination,),
        payload={
            "destination": destination,
            "trigger": redacted_text(trigger, TRIGGER_LIMIT),
            "request_id": _request_id(event_id, trigger),
            "evaluator_ids": sorted(evaluator_ids)
            if evaluator_ids is not None
            else None,
        },
    )
    return True


class EvaluationDispatcher:
    def __init__(
        self,
        *,
        session_factory: Callable[[], AbstractAsyncContextManager[AsyncSession]],
        registry: EvaluatorRegistry,
        recorded_hooks: Sequence[RecordedHook] = (),
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.session_factory = session_factory
        self.registry = registry
        self.recorded_hooks = recorded_hooks
        self._clock = clock

    async def evaluate_run(
        self,
        *,
        run_id: str,
        organization_id: uuid.UUID | str,
        trigger: str,
        artifact_id: str | None = None,
        evaluator_ids: Collection[str] | None = None,
        request_id: str | None = None,
    ) -> int:
        """Evaluate ``run_id`` and return how many rows this call recorded.

        ``artifact_id`` is the report whose claims are judged; without it,
        evaluators that need a report abstain rather than guess one.
        ``evaluator_ids=None`` runs every registered evaluator.

        Raises:
            TenantMismatchError: ``organization_id`` is not the run's owner.
        """
        organization = normalize_organization_id(organization_id)
        if request_id is None and redacted_text(trigger, TRIGGER_LIMIT) != trigger:
            request_id = _request_id("", trigger)
        async with self.session_factory() as session:
            owner = await get_run_organization_id(session, run_id)
            if owner is None:
                return 0
            if owner != organization:
                raise TenantMismatchError(
                    f"run {run_id!r} does not belong to organization {organization}"
                )
            ctx = EvaluationContext(
                run_id=run_id,
                organization_id=organization,
                task_id=None,
                artifact_id=artifact_id,
                claims=await self._claims(session, run_id, organization, artifact_id),
                trigger=trigger,
                completed_at=self._clock(),
                session=session,
                request_id=request_id,
            )
            repository = EvaluationResultRepository(session)
            done = await repository.completed_evaluators(
                run_id,
                organization_id=organization,
                trigger=trigger,
                request_id=request_id,
            )
            recorded = 0
            claims_stale = False
            # Evaluators that read claim support run last, on a fresh read, so a
            # pass appended earlier in this delivery is what they judge.
            for evaluator in sorted(
                self.registry.evaluators(), key=lambda e: e.reads_claim_support
            ):
                if (
                    evaluator_ids is not None
                    and evaluator.evaluator_id not in evaluator_ids
                ):
                    continue
                if (evaluator.evaluator_id, evaluator.evaluator_version) in done:
                    continue
                if evaluator.reads_claim_support and claims_stale:
                    ctx = replace(
                        ctx,
                        claims=await self._claims(
                            session, run_id, organization, artifact_id
                        ),
                    )
                    claims_stale = False
                written = await self._run_one(evaluator, ctx, repository)
                recorded += written
                claims_stale = claims_stale or bool(written)
            return recorded

    @staticmethod
    async def _claims(
        session: AsyncSession,
        run_id: str,
        organization: uuid.UUID,
        artifact_id: str | None,
    ) -> tuple[ClaimView, ...]:
        if artifact_id is None:
            return ()
        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_id, organization_id=organization, latest_per_claim=True
        )
        return tuple(
            ClaimView(row.claim_id, row.status, row.absent_evidence_reason)
            for row in rows
            if row.artifact_id == artifact_id
        )

    async def _run_one(
        self,
        evaluator: Evaluator,
        ctx: EvaluationContext,
        repository: EvaluationResultRepository,
    ) -> int:
        try:
            results = self._validated(evaluator, ctx, await _evaluate(evaluator, ctx))
        except _ContractViolationError:
            results = [self._error(evaluator, ctx, EVALUATOR_CONTRACT_VIOLATION_CODE)]
        except _EvaluatorRaisedError as failure:
            # A raised write (a lost race on a unique key) leaves the session
            # unusable, and nothing the evaluator wrote should survive it.
            await ctx.session.rollback()
            exc = failure.__cause__
            logger.warning(
                "evaluator_raised",
                evaluator_id=evaluator.evaluator_id,
                run_id=ctx.run_id,
                exception_class=type(exc).__name__,
            )
            results = [
                self._error(
                    evaluator,
                    ctx,
                    EVALUATOR_EXCEPTION_CODE,
                    details={"exception_class": type(exc).__name__},
                )
            ]
        try:
            recorded = []
            for outcome in results:
                result = outcome
                if ctx.request_id is not None:
                    suffix = uuid.uuid5(_NAMESPACE, outcome.evaluation_result_id)
                    result = outcome.model_copy(
                        update={
                            "evaluation_result_id": f"request:{ctx.request_id}:{suffix}"
                        }
                    )
                row, is_new = await repository.append_evaluation(
                    result, organization_id=ctx.organization_id
                )
                if is_new:
                    if (
                        self.recorded_hooks
                        and ctx.session.sync_session.expire_on_commit
                    ):
                        ctx.session.expunge(row)
                    recorded.append(row)
            await ctx.session.commit()
        except Exception:
            await ctx.session.rollback()
            raise
        if self.recorded_hooks:
            for row in recorded:
                await _isolate_notification(
                    _notify_from_row(self.recorded_hooks, row, ctx.organization_id),
                    "RecordedEvaluation.from_row",
                )
        return len(recorded)

    @staticmethod
    def _validated(
        evaluator: Evaluator,
        ctx: EvaluationContext,
        results: Collection[EvaluationResult],
    ) -> list[EvaluationResult]:
        stamped = [
            r.model_copy(update={"trigger": ctx.trigger}) if r.trigger is None else r
            for r in results
        ]
        ids = {r.evaluation_result_id for r in stamped}
        subjects = {(r.dimension, r.subject_id) for r in stamped}
        if (
            len(ids) != len(stamped)
            or len(subjects) != len(stamped)
            or any(
                (
                    r.run_id,
                    r.evaluator_id,
                    r.evaluator_version,
                    r.dimension,
                    r.artifact_id,
                    r.trigger,
                    r.deterministic,
                )
                != (
                    ctx.run_id,
                    evaluator.evaluator_id,
                    evaluator.evaluator_version,
                    evaluator.dimension,
                    ctx.artifact_id,
                    ctx.trigger,
                    True,  # no judge path exists yet; model-judged results are refused
                )
                for r in stamped
            )
        ):
            raise _ContractViolationError
        return stamped

    @staticmethod
    def _error(
        evaluator: Evaluator,
        ctx: EvaluationContext,
        code: str,
        *,
        details: dict[str, str] | None = None,
    ) -> EvaluationResult:
        # One fixed id per (evaluator, trigger): a repeated failure on redelivery
        # returns this row instead of writing a second error.
        return EvaluationResult(
            evaluation_result_id=ctx.result_id(evaluator, discriminator="error"),
            run_id=ctx.run_id,
            artifact_id=ctx.artifact_id,
            evaluator_id=evaluator.evaluator_id,
            evaluator_version=evaluator.evaluator_version,
            dimension=evaluator.dimension,
            status=EvaluationStatus.ERROR,
            deterministic=True,
            error_code=code,
            details=details or {},
            trigger=ctx.trigger,
            completed_at=ctx.completed_at,
        )


class _ContractViolationError(Exception):
    """An evaluator returned a batch the dispatcher refuses to store."""


class _EvaluatorRaisedError(Exception):
    """An evaluator raised; its failure is recorded as an error row."""


async def _evaluate(
    evaluator: Evaluator, ctx: EvaluationContext
) -> Collection[EvaluationResult]:
    # Evaluators are pluggable, so any failure is translated at this one
    # boundary rather than letting one evaluator abort its siblings.
    try:
        return await evaluator.evaluate(ctx)
    except Exception as exc:
        raise _EvaluatorRaisedError from exc
