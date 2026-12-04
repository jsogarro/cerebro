"""Read-only, tenant-scoped projections of durable runs.

Every read starts from the caller's organization. A run that does not exist and
a run another organization owns raise the same ``RunNotFoundError``, so run ids
cannot be probed across tenants. Projections carry what a client may see; they
never hand back ORM rows, storage locations or an unscoped id.
"""

import asyncio
import base64
import binascii
import hashlib
import json
import os
import re
import uuid
from datetime import UTC, datetime
from typing import Any, Final, Generic, TypeVar
from urllib.parse import unquote, unquote_plus, urlsplit

from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.engine.url import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession
from sqlalchemy.pool import StaticPool

from src.core.claims.run_provenance import (
    RunProvenanceRecords,
    build_run_provenance,
    load_run_provenance_records,
)
from src.core.config import settings
from src.core.contracts import ArtifactStatus, RunEventCursor
from src.core.contracts.redaction import MIN_REDACTABLE_SECRET_LENGTH
from src.core.evaluation.registry import cached_default_registry, evaluation_states
from src.middleware.tenant_context import set_postgres_tenant_context
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from src.repositories.run_event_repository import RunEventRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository

MAX_PAGE = 200
DEFAULT_PAGE = 50
# ponytail: states are computed over at most this many canonical rows; a run
# with more per-claim rows than this needs a SQL aggregate instead.
MAX_STATE_ROWS = 5000
MAX_INLINE_ARTIFACT_CONTENT_BYTES = 512 * 1024
RESEARCH_REPORT_ARTIFACT_KIND = "research_report"

_PROVENANCE_SECRET_NAMES: Final[tuple[str, ...]] = (
    "SECRET_KEY",
    "JWT_SECRET_KEY",
    "DOCUMENT_ENCRYPTION_KEY",
    "MEMORY_ENCRYPTION_KEY",
    "DB_PASSWORD",
    "REDIS_PASSWORD",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "TAVILY_API_KEY",
    "PERPLEXITY_API_KEY",
    "OPENALEX_API_KEY",
    "LANGFUSE_SECRET_KEY",
)
_PROVENANCE_SECRET_URL_NAMES: Final[tuple[str, ...]] = (
    "DATABASE_URL",
    "MAINTENANCE_DATABASE_URL",
    "EVAL_RUN_DATABASE_URL",
    "REDIS_URL",
)
_URL_PASSWORD_QUERY_KEYS: Final[frozenset[str]] = frozenset(
    {"password", "passwd", "pwd", "sslpassword", "ssl_password"}
)
_REDIS_URL_SCHEMES: Final[frozenset[str]] = frozenset({"redis", "rediss", "unix"})
_SA_AUTH_PASSWORD_RE: Final[re.Pattern[str]] = re.compile(r"^[\w+]+://[^:/]*:([^@]*)@")


def _add_secret_candidate(values: set[str], raw: str) -> None:
    cleaned = raw.strip()
    if len(cleaned) >= MIN_REDACTABLE_SECRET_LENGTH:
        values.add(cleaned)


def _add_query_password_variants(values: set[str], raw_value: str) -> None:
    _add_secret_candidate(values, raw_value)
    _add_secret_candidate(values, unquote(raw_value))
    _add_secret_candidate(values, unquote_plus(raw_value))


def _add_query_password_candidates(values: set[str], raw_query: str) -> None:
    for item in raw_query.split("&"):
        matched_full = False
        if "=" in item:
            raw_key, raw_value = item.split("=", 1)
            if (
                raw_value
                and unquote_plus(raw_key).strip().lower() in _URL_PASSWORD_QUERY_KEYS
            ):
                _add_query_password_variants(values, raw_value)
                matched_full = True
        if ";" in item:
            sub_items = item.split(";")[1:] if matched_full else item.split(";")
            for sub in sub_items:
                if "=" not in sub:
                    continue
                sub_key, sub_value = sub.split("=", 1)
                if (
                    sub_value
                    and unquote_plus(sub_key).strip().lower()
                    in _URL_PASSWORD_QUERY_KEYS
                ):
                    _add_query_password_variants(values, sub_value)


def _add_sqlalchemy_url_password_candidates(
    values: set[str], cleaned_url: str
) -> tuple[bool, str]:
    try:
        sa_url = make_url(cleaned_url)
    except (ArgumentError, ValueError):
        return False, cleaned_url.split("://", 1)[1]

    if sa_url.password:
        _add_secret_candidate(values, sa_url.password)
        _add_secret_candidate(values, unquote(sa_url.password))
    for key, value in sa_url.query.items():
        if key.strip().lower() not in _URL_PASSWORD_QUERY_KEYS:
            continue
        raw_items = (value,) if isinstance(value, str) else value
        for item in raw_items:
            if isinstance(item, str):
                _add_secret_candidate(values, item)

    auth_match = _SA_AUTH_PASSWORD_RE.match(cleaned_url)
    if auth_match is not None and sa_url.password is not None:
        raw_pw = auth_match.group(1)
        _add_secret_candidate(values, raw_pw)
        _add_secret_candidate(values, unquote(raw_pw))
        return True, cleaned_url[auth_match.end() :]
    return True, cleaned_url.split("://", 1)[1]


def _add_urlsplit_password_candidates(values: set[str], cleaned_url: str) -> None:
    try:
        parsed = urlsplit(cleaned_url)
    except ValueError:
        return
    if parsed.password:
        _add_secret_candidate(values, parsed.password)
        _add_secret_candidate(values, unquote(parsed.password))
    if parsed.query:
        _add_query_password_candidates(values, parsed.query)


def _add_url_password_candidates(values: set[str], raw_url: str) -> None:
    cleaned_url = raw_url.strip()
    if "://" not in cleaned_url:
        return
    scheme = cleaned_url.split("://", 1)[0].lower()
    if scheme in _REDIS_URL_SCHEMES:
        _add_urlsplit_password_candidates(values, cleaned_url)
        return

    parsed_ok, after_auth = _add_sqlalchemy_url_password_candidates(values, cleaned_url)
    if "?" in after_auth:
        _add_query_password_candidates(values, after_auth.split("?", 1)[1])
    if not parsed_ok:
        _add_urlsplit_password_candidates(values, cleaned_url)


def _configured_secret_values() -> frozenset[str]:
    values: set[str] = set()
    for name in _PROVENANCE_SECRET_NAMES:
        for raw in (getattr(settings, name, None), os.getenv(name)):
            if not isinstance(raw, str):
                continue
            parts = raw.split(",") if name.endswith("_ENCRYPTION_KEY") else (raw,)
            for part in parts:
                _add_secret_candidate(values, part)
    for url_name in _PROVENANCE_SECRET_URL_NAMES:
        for raw_url in (getattr(settings, url_name, None), os.getenv(url_name)):
            if isinstance(raw_url, str):
                _add_url_password_candidates(values, raw_url)
    return frozenset(values)


# The writers record fixed reasons and, on one failure path, ``str(exception)``,
# which can carry SQL, parameters and provider URLs. Only these fixed strings
# leave the service; anything else reads as the generic failure.
_PUBLIC_REASONS = frozenset(
    {
        "heartbeat crashed",
        "renewal refused",
        "lease unconfirmed",
        "PROCESS_INTERRUPTED",
        "interrupted by restart",
        "Execution cancelled by request",
        "worker outcomes did not satisfy the plan",
        "execution failed",
    }
)
_GENERIC_FAILURE = "execution failed"
_FREE_TEXT_KEYS = frozenset({"error", "errors", "details", "detail", "exception"})


def public_reason(reason: str | None) -> str | None:
    if reason is None or reason in _PUBLIC_REASONS:
        return reason
    return _GENERIC_FAILURE


def _public_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: (
            public_reason(value)
            if key == "reason"
            else _GENERIC_FAILURE
            if key in _FREE_TEXT_KEYS
            else value
        )
        for key, value in payload.items()
    }


class RunNotFoundError(LookupError):
    """No run with this id is visible to the caller."""


class InvalidCursorError(ValueError):
    """The cursor is malformed or was issued for a different request."""


class RunSummary(BaseModel):
    run_id: str
    workflow_id: str
    workflow_version: str
    routing_policy_id: str
    routing_policy_version: str
    status: str
    status_reason: str | None
    objective: str | None
    dry_run: bool = False
    parent_run_id: str | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    cancellation_requested_at: datetime | None


class RunPage(BaseModel):
    items: list[RunSummary]
    next_cursor: str | None


class AttemptView(BaseModel):
    attempt_id: str
    ordinal: int
    status: str
    status_reason: str | None
    started_at: datetime | None
    completed_at: datetime | None


class TaskView(BaseModel):
    task_id: str
    run_id: str
    task_key: str
    task_type: str
    phase: str
    objective: str
    dependency_ids: list[str]
    status: str
    status_reason: str | None
    started_at: datetime | None
    completed_at: datetime | None
    attempts: list[AttemptView]


class ClaimSupportView(BaseModel):
    """Latest stored claim-support verdict bound to a run artifact and evidence."""

    claim_support_id: str
    run_id: str
    artifact_id: str
    claim_id: str
    claim_text: str
    status: str
    evidence_ids: list[str]
    absent_evidence_reason: str | None = None
    evaluator_id: str
    evaluator_version: str
    producer_kind: str
    explanation: str
    evaluated_at: datetime


class ArtifactView(BaseModel):
    artifact_id: str
    run_id: str
    task_id: str | None
    type: str
    schema_version: str
    workflow_id: str
    workflow_version: str
    media_type: str
    content_sha256: str
    status: str
    trust: str
    producer: str
    created_at: datetime
    content: Any | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    claims: list[ClaimSupportView] = Field(default_factory=list)


class EvaluationView(BaseModel):
    evaluation_id: str
    run_id: str
    task_id: str | None
    artifact_id: str | None
    evaluator_id: str
    evaluator_version: str
    dimension: str
    status: str
    method: str
    score: float | None
    error_code: str | None
    rationale: str | None
    trigger: str
    completed_at: datetime


class EvaluatorState(BaseModel):
    evaluator_id: str
    evaluator_version: str
    dimension: str
    status: str


class RunEventView(BaseModel):
    event_id: str
    run_id: str
    sequence: int
    event_type: str
    version: str
    occurred_at: datetime
    payload: dict[str, Any]


EventView = RunEventView


_T = TypeVar("_T")


class Collection(BaseModel, Generic[_T]):
    """A bounded child collection; ``truncated`` says rows were left out."""

    items: list[_T]
    truncated: bool


class EvaluationCollection(Collection[EvaluationView]):
    """Stored results plus one state per registered evaluator, so a dimension
    that never ran reads ``not_attempted`` instead of being absent."""

    evaluator_states: list[EvaluatorState]
    claim_supports: list[ClaimSupportView] = Field(default_factory=list)


class EventPage(BaseModel):
    """``next_cursor`` is always the position after ``items``, so a client that
    has read everything can resume from it; ``has_more`` says a further page
    exists now."""

    items: list[RunEventView]
    next_cursor: str
    has_more: bool


def _filter_binding(organization_id: uuid.UUID, **filters: str | None) -> str:
    material = json.dumps([str(organization_id), sorted(filters.items())])
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def _encode_run_cursor(created_at: datetime, run_id: str, binding: str) -> str:
    # SQLite returns naive datetimes even for timezone-aware columns; stamp UTC
    # so every issued cursor carries an offset and passes _decode_run_cursor.
    timestamp = (
        created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=UTC)
    )
    raw = json.dumps({"t": timestamp.isoformat(), "r": run_id, "f": binding})
    return base64.urlsafe_b64encode(raw.encode()).decode("ascii")


def _decode_run_cursor(token: str, binding: str) -> tuple[datetime, str]:
    try:
        raw = json.loads(base64.urlsafe_b64decode(token.encode("ascii")))
        if not isinstance(raw, dict) or not isinstance(raw.get("t"), str):
            raise ValueError("cursor payload is malformed")
        created_at = datetime.fromisoformat(raw["t"])
        run_id = raw["r"]
        issued_for = raw["f"]
    except (binascii.Error, ValueError, KeyError, TypeError) as error:
        raise InvalidCursorError("cursor is not valid") from error
    if created_at.tzinfo is None or not isinstance(run_id, str):
        raise InvalidCursorError("cursor is not valid")
    if issued_for != binding:
        raise InvalidCursorError("cursor does not belong to this request")
    return (created_at, run_id)


def _limit(limit: int | None) -> int:
    return min(max(limit or DEFAULT_PAGE, 1), MAX_PAGE)


def _claim_support_view(row: Any) -> ClaimSupportView:
    return ClaimSupportView(
        claim_support_id=row.claim_support_id,
        run_id=row.run_id,
        artifact_id=row.artifact_id,
        claim_id=row.claim_id,
        claim_text=row.claim_text,
        status=row.status,
        evidence_ids=list(row.evidence_ids or ()),
        absent_evidence_reason=row.absent_evidence_reason,
        evaluator_id=row.evaluator_id,
        evaluator_version=row.evaluator_version,
        producer_kind=row.producer_kind,
        explanation=row.explanation,
        evaluated_at=row.evaluated_at,
    )


def _verified_report_content(artifact: Any) -> Any | None:
    if (
        artifact.kind != RESEARCH_REPORT_ARTIFACT_KIND
        or artifact.status == ArtifactStatus.INVALIDATED.value
    ):
        return None
    metadata = artifact.metadata_ if isinstance(artifact.metadata_, dict) else {}
    raw_content = metadata.get("content")
    if not isinstance(raw_content, str):
        return None
    raw_bytes = raw_content.encode("utf-8")
    if len(raw_bytes) > MAX_INLINE_ARTIFACT_CONTENT_BYTES:
        return None
    if hashlib.sha256(raw_bytes).hexdigest() != artifact.content_sha256:
        return None
    try:
        return json.loads(raw_content)
    except ValueError:
        return None


_SNAPSHOT_ISOLATION_LEVELS: Final[frozenset[str]] = frozenset(
    {"repeatable read", "serializable"}
)


def _bind_in_transaction(bind: Any) -> bool:
    in_tx = getattr(bind, "in_transaction", None)
    return bool(in_tx()) if callable(in_tx) else False


def _async_engine_for_session(session: AsyncSession) -> AsyncEngine | None:
    session_bind = getattr(session, "bind", None)
    if isinstance(session_bind, AsyncEngine):
        return session_bind
    if isinstance(session_bind, AsyncConnection):
        return session_bind.engine
    return None


def _can_open_snapshot_connection(engine: AsyncEngine) -> bool:
    pool = getattr(getattr(engine, "sync_engine", None), "pool", None)
    if pool is None:
        return True
    if isinstance(pool, StaticPool):
        return False
    size_fn = getattr(pool, "size", None)
    max_overflow = getattr(pool, "_max_overflow", None)
    if callable(size_fn) and isinstance(max_overflow, int) and max_overflow >= 0:
        return int(size_fn()) + max_overflow > 1
    return True


async def _postgres_transaction_isolation(session: AsyncSession) -> str | None:
    session_bind = getattr(session, "bind", None)
    if not session.in_transaction() and isinstance(session_bind, AsyncConnection):
        raw = (
            await session_bind.execute(text("SHOW transaction_isolation"))
        ).scalar_one_or_none()
    else:
        with session.no_autoflush:
            raw = (
                await session.execute(text("SHOW transaction_isolation"))
            ).scalar_one_or_none()
    return str(raw).strip().lower() if raw is not None else None


class RunReadService:
    def __init__(self, session: AsyncSession, organization_id: str) -> None:
        self._session = session
        self._org = uuid.UUID(organization_id)
        self._runs = RunLifecycleRepository(session)
        self._snapshots = RunConfigSnapshotRepository(session)
        self._artifacts = ArtifactRepository(session)
        self._claim_supports = ClaimSupportRepository(session)
        self._evaluations = EvaluationResultRepository(session)
        self._events = RunEventRepository(session)

    async def _require_run(self, run_id: str) -> Any:
        run = await self._runs.get_run(run_id, organization_id=self._org)
        if run is None:
            raise RunNotFoundError(run_id)
        return run

    async def _summaries(self, rows: list[Any]) -> list[RunSummary]:
        if not rows:
            return []
        run_ids = [row.run_id for row in rows]
        objectives = await self._runs.first_task_objectives(
            run_ids, organization_id=self._org
        )
        snapshots = await self._snapshots.get_by_runs(
            run_ids, organization_id=self._org
        )
        summaries: list[RunSummary] = []
        for row in rows:
            snap = snapshots.get(row.run_id)
            config = (
                snap.configuration
                if snap is not None and isinstance(snap.configuration, dict)
                else {}
            )
            launch_meta = config.get("launch")
            launch_dict = launch_meta if isinstance(launch_meta, dict) else {}
            raw_parent = launch_dict.get("parent_run_id")
            summaries.append(
                RunSummary(
                    run_id=row.run_id,
                    workflow_id=row.workflow_definition_id,
                    workflow_version=row.workflow_definition_version,
                    routing_policy_id=row.routing_policy_id,
                    routing_policy_version=row.routing_policy_version,
                    status=row.status,
                    status_reason=public_reason(row.status_reason),
                    objective=objectives.get(row.run_id),
                    dry_run=bool(launch_dict.get("dry_run", False)),
                    parent_run_id=raw_parent if isinstance(raw_parent, str) else None,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                    started_at=row.started_at,
                    completed_at=row.completed_at,
                    cancellation_requested_at=row.cancellation_requested_at,
                )
            )
        return summaries

    async def list_runs(
        self,
        *,
        limit: int | None,
        cursor: str | None,
        workflow_id: str | None,
        status: str | None,
    ) -> RunPage:
        size = _limit(limit)
        binding = _filter_binding(self._org, workflow_id=workflow_id, status=status)
        after = _decode_run_cursor(cursor, binding) if cursor else None
        rows = await self._runs.list_runs_page(
            organization_id=self._org,
            limit=size + 1,
            workflow_id=workflow_id,
            status=status,
            after=after,
        )
        page, more = rows[:size], len(rows) > size
        next_cursor = (
            _encode_run_cursor(page[-1].created_at, page[-1].run_id, binding)
            if more
            else None
        )
        return RunPage(items=await self._summaries(page), next_cursor=next_cursor)

    async def get_run(self, run_id: str) -> RunSummary:
        return (await self._summaries([await self._require_run(run_id)]))[0]

    async def tasks(self, run_id: str, *, limit: int | None) -> Collection[TaskView]:
        await self._require_run(run_id)
        size = _limit(limit)
        fetched = await self._runs.get_tasks_for_run(
            run_id, organization_id=self._org, limit=size + 1
        )
        rows, more = fetched[:size], len(fetched) > size
        attempts: dict[str, list[AttemptView]] = {}
        for attempt in await self._runs.get_attempts_for_run(
            run_id, organization_id=self._org, task_ids=[t.task_id for t in rows]
        ):
            attempts.setdefault(attempt.task_id, []).append(
                AttemptView(
                    attempt_id=attempt.attempt_id,
                    ordinal=attempt.ordinal,
                    status=attempt.status,
                    status_reason=public_reason(attempt.status_reason),
                    started_at=attempt.started_at,
                    completed_at=attempt.completed_at,
                )
            )
        return Collection(
            items=[
                TaskView(
                    task_id=task.task_id,
                    run_id=task.run_id,
                    task_key=task.task_key,
                    task_type=task.task_type,
                    phase=task.task_type,
                    objective=task.objective,
                    dependency_ids=list(task.dependency_ids),
                    status=task.status,
                    status_reason=public_reason(task.status_reason),
                    started_at=task.started_at,
                    completed_at=task.completed_at,
                    attempts=attempts.get(task.task_id, []),
                )
                for task in rows
            ],
            truncated=more,
        )

    async def artifacts(
        self, run_id: str, *, limit: int | None
    ) -> Collection[ArtifactView]:
        run = await self._require_run(run_id)
        size = _limit(limit)
        rows = await self._artifacts.list_artifacts_for_run(
            run_id, organization_id=self._org, limit=size + 1
        )
        claim_rows = await self._claim_supports.list_claim_supports_for_run(
            run_id,
            organization_id=self._org,
            latest_per_claim=True,
            limit=MAX_STATE_ROWS,
        )
        claims_by_artifact: dict[str, list[ClaimSupportView]] = {}
        for claim_row in claim_rows:
            claims_by_artifact.setdefault(claim_row.artifact_id, []).append(
                _claim_support_view(claim_row)
            )
        items: list[ArtifactView] = []
        for row in rows[:size]:
            claims = claims_by_artifact.get(row.artifact_id, [])
            evidence_ids = sorted(
                {ev_id for claim in claims for ev_id in claim.evidence_ids}
            )
            items.append(
                ArtifactView(
                    artifact_id=row.artifact_id,
                    run_id=row.run_id,
                    task_id=row.task_id,
                    type=row.kind,
                    schema_version=row.contract_schema_version,
                    workflow_id=run.workflow_definition_id,
                    workflow_version=run.workflow_definition_version,
                    media_type=row.media_type,
                    content_sha256=row.content_sha256,
                    status=row.status,
                    trust=row.trust,
                    producer=row.producer,
                    created_at=row.created_at,
                    content=_verified_report_content(row),
                    evidence_ids=evidence_ids,
                    claims=claims,
                )
            )
        return Collection(items=items, truncated=len(rows) > size)

    async def evaluations(
        self, run_id: str, *, limit: int | None
    ) -> EvaluationCollection:
        await self._require_run(run_id)
        size = _limit(limit)
        # States come from every canonical row, not the page: a later failure
        # beyond ``limit`` must still read as failed.
        canonical = await self._evaluations.list_evaluations_for_run(
            run_id,
            organization_id=self._org,
            latest_only=True,
            limit=MAX_STATE_ROWS,
        )
        claim_rows = await self._claim_supports.list_claim_supports_for_run(
            run_id,
            organization_id=self._org,
            latest_per_claim=True,
            limit=MAX_STATE_ROWS,
        )
        rows = canonical[:size]
        registry = await asyncio.to_thread(cached_default_registry)
        states = evaluation_states(registry, canonical)
        return EvaluationCollection(
            items=[
                EvaluationView(
                    evaluation_id=row.evaluation_result_id,
                    run_id=row.run_id,
                    task_id=row.task_id,
                    artifact_id=row.artifact_id,
                    evaluator_id=row.evaluator_id,
                    evaluator_version=row.evaluator_version,
                    dimension=row.dimension,
                    status=row.status,
                    method="deterministic" if row.deterministic else "model-assisted",
                    score=row.score,
                    error_code=row.error_code,
                    rationale=row.rationale,
                    trigger=row.trigger,
                    completed_at=row.completed_at,
                )
                for row in rows
            ],
            truncated=len(canonical) > size,
            evaluator_states=[
                EvaluatorState(
                    evaluator_id=evaluator,
                    evaluator_version=version,
                    dimension=dimension,
                    status=status,
                )
                for (evaluator, version, dimension), status in states.items()
            ],
            claim_supports=[_claim_support_view(row) for row in claim_rows],
        )

    async def event_history(
        self, run_id: str, *, limit: int | None, cursor: str | None
    ) -> EventPage:
        await self._require_run(run_id)
        after = 0
        if cursor:
            try:
                position = RunEventCursor.decode(cursor)
            except ValueError as error:
                raise InvalidCursorError("cursor is not valid") from error
            if position.run_id != run_id:
                raise InvalidCursorError("cursor does not belong to this run")
            after = position.last_sequence
        size = _limit(limit)
        rows = await self._events.read_events_after(
            run_id, after_sequence=after, limit=size + 1, organization_id=self._org
        )
        page = rows[:size]
        last = page[-1].sequence if page else after
        return EventPage(
            items=[
                RunEventView(
                    event_id=row.event_id,
                    run_id=row.run_id,
                    sequence=row.sequence,
                    event_type=row.event_type,
                    version=row.event_type_version,
                    occurred_at=row.occurred_at,
                    payload=_public_payload(row.payload),
                )
                for row in page
            ],
            next_cursor=RunEventCursor(run_id=run_id, last_sequence=last).encode(),
            has_more=len(rows) > size,
        )

    async def latest_research_report(self, run_id: str) -> dict[str, Any] | None:
        """Read and digest-verify the latest persisted ``research_report`` artifact for a run."""
        run = await self._runs.get_run(run_id, organization_id=self._org)
        if run is None:
            return None
        artifacts = await self._artifacts.list_artifacts_for_run(
            run_id, organization_id=self._org
        )
        for artifact in reversed(artifacts):
            parsed = _verified_report_content(artifact)
            if parsed is None:
                continue
            return {
                "run_id": artifact.run_id,
                "artifact_id": artifact.artifact_id,
                "content_sha256": artifact.content_sha256,
                "results": parsed,
            }
        return None

    async def latest_research_report_for_project(
        self,
        project_id: str,
        *,
        run_id: str | None = None,
        execution_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Read the latest persisted ``research_report`` artifact linked to a project."""
        candidates = list(
            await self._runs.find_latest_run_ids_for_project(
                project_id,
                organization_id=self._org,
                execution_id=execution_id,
            )
        )
        if run_id and run_id not in candidates:
            candidates.append(run_id)
        for candidate_run_id in candidates:
            report = await self.latest_research_report(candidate_run_id)
            if report is not None:
                return report
        return None

    async def _load_postgres_repeatable_read_records(
        self, engine: AsyncEngine, *, run_id: str
    ) -> RunProvenanceRecords | None:
        async with AsyncSession(
            bind=engine,
            expire_on_commit=False,
            autoflush=False,
        ) as snapshot_session:
            await snapshot_session.connection(
                execution_options={"isolation_level": "REPEATABLE READ"}
            )
            await set_postgres_tenant_context(snapshot_session, str(self._org))
            return await load_run_provenance_records(
                snapshot_session,
                run_id=run_id,
                organization_id=self._org,
            )

    async def provenance(self, run_id: str) -> dict[str, Any]:
        """Project a tenant-scoped run into a W3C PROV-JSON document."""
        bind = self._session.get_bind()
        records: RunProvenanceRecords | None = None
        loaded_isolated = False
        if bind is not None and bind.dialect.name == "postgresql":
            caller_owns_tx = self._session.in_transaction() or _bind_in_transaction(
                bind
            )
            if not caller_owns_tx:
                await self._session.connection(
                    execution_options={"isolation_level": "REPEATABLE READ"}
                )
                await set_postgres_tenant_context(self._session, str(self._org))
            else:
                engine = _async_engine_for_session(self._session)
                if engine is not None and _can_open_snapshot_connection(engine):
                    isolation = await _postgres_transaction_isolation(self._session)
                    if isolation not in _SNAPSHOT_ISOLATION_LEVELS:
                        records = await self._load_postgres_repeatable_read_records(
                            engine, run_id=run_id
                        )
                        loaded_isolated = True
        if not loaded_isolated:
            records = await load_run_provenance_records(
                self._session,
                run_id=run_id,
                organization_id=self._org,
            )
        if records is None:
            raise RunNotFoundError(run_id)
        return build_run_provenance(
            records,
            known_secret_values=_configured_secret_values(),
        )
