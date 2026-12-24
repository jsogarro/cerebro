"""Bounded, tenant-scoped SQL loader for run provenance records."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final
from weakref import WeakKeyDictionary

from sqlalchemy import (
    JSON,
    Text,
    and_,
    case,
    cast,
    exists,
    func,
    literal,
    not_,
    or_,
    select,
    text,
    true,
)
from sqlalchemy import (
    inspect as sa_inspect,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession
from sqlalchemy.orm import aliased, defer, load_only
from sqlalchemy.orm.attributes import set_committed_value
from sqlalchemy.pool import StaticPool
from sqlalchemy.util import immutabledict

from src.core.acquisition.service import SNAPSHOT_ARTIFACT_KIND
from src.core.claims.materiality import DELIVERABLE_ARTIFACT_KINDS
from src.models.db.artifact import AgentArtifact
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.session import (
    sqlite_static_pool_active_checkouts,
    sqlite_static_pool_lock,
    sqlite_static_pool_session_checkouts,
)
from src.models.db.tool_invocation import AgentToolInvocation
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.tenant_scope import normalize_organization_id

_ASCII_WHITESPACE: Final[str] = " \t\n\r"
_SNAPSHOT_ISOLATION_LEVELS: Final[frozenset[str]] = frozenset(
    {"repeatable read", "serializable"}
)
_SQLITE_CONNECTION_LOCKS: WeakKeyDictionary[Any, asyncio.Lock] = WeakKeyDictionary()
_CANCEL_REQUESTED: ContextVar[list[bool] | None] = ContextVar(
    "_provenance_cancel_requested", default=None
)


class ProvenanceSnapshotIsolationError(RuntimeError):
    """Caller's active PostgreSQL transaction does not provide snapshot isolation."""


class ProvenanceTooLargeError(ValueError):
    """Raised when a run's provenance graph exceeds node or edge limits."""

    def __init__(
        self,
        *,
        limit: int,
        total_nodes: int,
        counts: Mapping[str, int],
        message: str | None = None,
    ) -> None:
        self.limit = limit
        self.total_nodes = total_nodes
        self.counts = dict(counts)
        super().__init__(
            message
            or f"Run provenance exceeds maximum of {limit} nodes ({total_nodes})"
        )


@dataclass(frozen=True, slots=True)
class RunProvenanceRecords:
    """Loaded, run-scoped durable rows shared across provenance and trace views."""

    run: AgentRun
    config_snapshot: AgentRunConfigSnapshot | None = None
    tasks: tuple[AgentRunTask, ...] = ()
    attempts: tuple[AgentTaskAttempt, ...] = ()
    tool_invocations: tuple[AgentToolInvocation, ...] = ()
    artifacts: tuple[AgentArtifact, ...] = ()
    evidence: tuple[AgentEvidence, ...] = ()
    claim_supports: tuple[AgentClaimSupport, ...] = ()


def _check_cancelled() -> None:
    flag = _CANCEL_REQUESTED.get()
    if flag is not None and flag[0]:
        raise asyncio.CancelledError()


async def _execute_query(session: AsyncSession, stmt: Any) -> Any:
    _check_cancelled()
    result = await session.execute(stmt)
    _check_cancelled()
    return result


async def _scalar_count(session: AsyncSession, stmt: Any) -> int:
    result = await _execute_query(session, stmt)
    return int(result.scalar_one() or 0)


def _lock_for_sqlite_target(target: Any) -> asyncio.Lock:
    lock = _SQLITE_CONNECTION_LOCKS.get(target)
    if lock is None:
        lock = asyncio.Lock()
        _SQLITE_CONNECTION_LOCKS[target] = lock
    return lock


def _static_pool_in_transaction(pool: StaticPool) -> bool:
    conn_rec = pool.__dict__.get("connection")
    if conn_rec is None:
        return False
    driver_conn = getattr(conn_rec, "driver_connection", None)
    return bool(getattr(driver_conn, "in_transaction", False))


def _bind_in_transaction(bind: Any) -> bool:
    in_tx = getattr(bind, "in_transaction", None)
    return bool(in_tx()) if callable(in_tx) else False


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


def _connection_explicit_isolation_option(conn: Any) -> str | None:
    sync_conn = getattr(conn, "sync_connection", None)
    for target in (sync_conn, conn):
        get_opts = getattr(target, "get_execution_options", None)
        if callable(get_opts):
            opts = get_opts()
            if isinstance(opts, Mapping):
                opt_iso = opts.get("isolation_level")
                if isinstance(opt_iso, str) and opt_iso.strip():
                    return opt_iso.strip()
    return None


def _connection_dbapi_is_autocommit(
    conn: Any, *, require_active_dbapi_tx: bool = False
) -> bool:
    sync_conn = getattr(conn, "sync_connection", None)
    fairy = getattr(sync_conn, "_dbapi_connection", None)
    if fairy is None:
        fairy = getattr(conn, "_dbapi_connection", None)
    dbapi_conn = getattr(fairy, "dbapi_connection", None)
    driver_conn = getattr(fairy, "driver_connection", None)
    for candidate in (dbapi_conn, driver_conn):
        if candidate is None:
            continue
        if getattr(candidate, "autocommit", None) is True:
            return True
        iso = getattr(candidate, "isolation_level", None)
        if isinstance(iso, str) and iso.strip().upper() == "AUTOCOMMIT":
            return True
    if require_active_dbapi_tx and driver_conn is not None:
        is_in_tx = getattr(driver_conn, "is_in_transaction", None)
        if callable(is_in_tx) and is_in_tx() is False:
            return True
    return False


def _postgres_connection_is_autocommit(
    conn: Any,
    *,
    session: AsyncSession | None = None,
    require_active_dbapi_tx: bool = False,
) -> bool:
    if _connection_dbapi_is_autocommit(
        conn, require_active_dbapi_tx=require_active_dbapi_tx
    ):
        return True
    opt_iso = _connection_explicit_isolation_option(conn)
    if opt_iso is not None:
        return opt_iso.upper() == "AUTOCOMMIT"
    sync_conn = getattr(conn, "sync_connection", None)
    engine = getattr(sync_conn, "engine", None)
    if engine is None and session is not None:
        bind = session.get_bind()
        engine = getattr(bind, "engine", bind)
    get_engine_opts = getattr(engine, "get_execution_options", None)
    if callable(get_engine_opts):
        eng_opts = get_engine_opts()
        if isinstance(eng_opts, Mapping):
            eng_iso = eng_opts.get("isolation_level")
            if isinstance(eng_iso, str) and eng_iso.strip():
                return eng_iso.strip().upper() == "AUTOCOMMIT"
    dialect = getattr(engine, "dialect", None)
    on_connect_iso = getattr(dialect, "_on_connect_isolation_level", None)
    return (
        isinstance(on_connect_iso, str)
        and on_connect_iso.strip().upper() == "AUTOCOMMIT"
    )


def _transactional_characteristic_names(conn: Any) -> frozenset[str]:
    sync_conn = getattr(conn, "sync_connection", None)
    dialect = getattr(sync_conn, "dialect", None)
    characteristics = getattr(dialect, "connection_characteristics", None)
    if isinstance(characteristics, Mapping):
        names = frozenset(
            name
            for name, char in characteristics.items()
            if getattr(char, "transactional", False)
        )
        if names:
            return names
    return frozenset({"isolation_level"})


async def _begin_postgres_repeatable_read_on_connection(
    session: AsyncSession,
    caller_conn: AsyncConnection | None = None,
) -> Any:
    """Set REPEATABLE READ on the caller-bound connection before ORM listeners run."""
    bound_conn = (
        caller_conn if caller_conn is not None else getattr(session, "bind", None)
    )
    if isinstance(bound_conn, AsyncConnection):
        sync_session: Any = getattr(session, "sync_session", None)
        orig_exec_opts: Any = getattr(sync_session, "execution_options", None)
        transactional_keys = _transactional_characteristic_names(bound_conn)
        mask_session_opts = (
            sync_session is not None
            and isinstance(orig_exec_opts, Mapping)
            and any(key in transactional_keys for key in orig_exec_opts)
        )
        instance_dict = getattr(sync_session, "__dict__", None)
        had_instance_opts = (
            isinstance(instance_dict, dict) and "execution_options" in instance_dict
        )
        began = False
        try:
            await bound_conn.begin()
            began = True
            await bound_conn.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            )
            if mask_session_opts:
                sync_session.execution_options = immutabledict(
                    {
                        key: val
                        for key, val in orig_exec_opts.items()
                        if key not in transactional_keys
                    }
                )
            return await session.connection()
        except BaseException:
            if (
                began
                and not session.in_transaction()
                and _bind_in_transaction(bound_conn)
            ):
                await _await_uninterruptible(bound_conn.rollback())
            raise
        finally:
            if mask_session_opts:
                if had_instance_opts or not isinstance(instance_dict, dict):
                    sync_session.execution_options = orig_exec_opts
                else:
                    instance_dict.pop("execution_options", None)
    pg_conn = await session.connection()
    await pg_conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
    return pg_conn


async def _restore_postgres_connection_isolation(
    conn: AsyncConnection,
    prior_isolation: str,
) -> None:
    if getattr(conn, "closed", False) or getattr(conn, "invalidated", False):
        return
    if _bind_in_transaction(conn):
        await _await_uninterruptible(conn.rollback())
    if _bind_in_transaction(conn):
        return
    exec_opts = getattr(conn, "execution_options", None)
    if callable(exec_opts):
        await _await_uninterruptible(exec_opts(isolation_level=prior_isolation))


async def _await_uninterruptible(coro: Any) -> Any:
    """Shield and join an in-flight async driver call across cancellation.

    Cancelling an awaited SQLAlchemy/aiosqlite cursor call unwinds
    ``CancelledError`` through SQLAlchemy's DBAPI exception handler, which
    invalidates and closes the underlying connection (destroying ``:memory:``
    SQLite ``StaticPool`` databases). Running the driver call in a child task and
    joining it before propagating ``CancelledError`` keeps the physical checkout
    held until driver work completes and avoids connection invalidation.
    """
    task: asyncio.Task[Any] = asyncio.create_task(coro)
    cancelled: asyncio.CancelledError | None = None
    while True:
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if task.done():
                if not task.cancelled():
                    task.exception()
                raise
            cancelled = exc
        except BaseException:
            if cancelled is not None:
                raise cancelled from None
            raise
        else:
            if cancelled is not None:
                raise cancelled
            return result


async def _begin_sqlite_deferred_snapshot(conn: Any, driver_conn: Any) -> bool:
    if getattr(driver_conn, "in_transaction", False):
        return False
    if _CANCEL_REQUESTED.get() is not None:
        await conn.exec_driver_sql("BEGIN DEFERRED")
        _check_cancelled()
        (await conn.exec_driver_sql("SELECT 1 FROM sqlite_master LIMIT 1")).first()
        _check_cancelled()
        return True
    await _await_uninterruptible(conn.exec_driver_sql("BEGIN DEFERRED"))

    async def _pin_snapshot() -> None:
        (await conn.exec_driver_sql("SELECT 1 FROM sqlite_master LIMIT 1")).first()

    await _await_uninterruptible(_pin_snapshot())
    return True


def _identity_map_keys(session: AsyncSession) -> frozenset[Any]:
    sync_session = getattr(session, "sync_session", None)
    identity_map = getattr(sync_session, "identity_map", None)
    if identity_map is None:
        return frozenset()
    return frozenset(identity_map.keys())


def _expunge_loader_objects(
    session: AsyncSession, preexisting_keys: frozenset[Any]
) -> list[tuple[Any, Any, dict[str, Any], set[str]]]:
    sync_session = getattr(session, "sync_session", None)
    identity_map = getattr(sync_session, "identity_map", None)
    if identity_map is None:
        expunge_all = getattr(session, "expunge_all", None)
        if callable(expunge_all):
            expunge_all()
        return []
    saved_states: list[tuple[Any, Any, dict[str, Any], set[str]]] = []
    for key, obj in list(identity_map.items()):
        if key not in preexisting_keys:
            session.expunge(obj)
            continue
        state = sa_inspect(obj)
        if not state.expired:
            attrs = {
                attr_name: attr_val
                for attr_name, attr_val in state.dict.items()
                if attr_name in state.manager
            }
            saved_states.append((key, obj, attrs, set(state.expired_attributes)))
    return saved_states


def _restore_identity_map_states(
    session: AsyncSession,
    saved_states: list[tuple[Any, Any, dict[str, Any], set[str]]],
) -> None:
    if not saved_states:
        return
    sync_session = getattr(session, "sync_session", None)
    identity_map = getattr(sync_session, "identity_map", None)
    if identity_map is None:
        return
    for key, obj, attrs, expired_attrs in saved_states:
        if identity_map.get(key) is not obj:
            continue
        state = sa_inspect(obj)
        state.expired = False
        state.expired_attributes.clear()
        state.expired_attributes.update(expired_attrs)
        for attr_name, attr_val in attrs.items():
            set_committed_value(obj, attr_name, attr_val)


def _driver_needs_rollback(driver_conn: Any) -> bool:
    return (
        driver_conn is not None
        and getattr(driver_conn, "_connection", None) is not None
        and getattr(driver_conn, "in_transaction", False)
    )


async def _cleanup_loader_snapshot(
    session: AsyncSession,
    *,
    caller_owns_tx: bool,
    driver_conn: Any,
    preexisting_keys: frozenset[Any] = frozenset(),
) -> None:
    if caller_owns_tx:
        return
    if not session.in_transaction() and not _driver_needs_rollback(driver_conn):
        return

    async def _rollback() -> None:
        if session.in_transaction():
            saved_states = _expunge_loader_objects(session, preexisting_keys)
            await session.rollback()
            _restore_identity_map_states(session, saved_states)
        if _driver_needs_rollback(driver_conn):
            await driver_conn.rollback()

    if _CANCEL_REQUESTED.get() is not None:
        await _rollback()
        return
    await _await_uninterruptible(_rollback())


@dataclass(frozen=True, slots=True)
class _ProvenanceLoadSpec:
    run_id: str
    organization_id: uuid.UUID
    limit: int
    edge_limit: int


async def _await_shielded_worker(
    worker_task: asyncio.Task[RunProvenanceRecords | None],
    cancel_requested: list[bool],
) -> RunProvenanceRecords | None:
    cancelled: asyncio.CancelledError | None = None
    while True:
        try:
            result = await asyncio.shield(worker_task)
        except asyncio.CancelledError as exc:
            cancel_requested[0] = True
            if worker_task.done():
                if not worker_task.cancelled():
                    worker_task.exception()
                raise
            cancelled = exc
        except BaseException:
            if cancelled is not None:
                raise cancelled from None
            raise
        else:
            if cancelled is not None:
                raise cancelled
            return result


async def _run_static_pool_load(
    session: AsyncSession,
    pool: StaticPool,
    spec: _ProvenanceLoadSpec,
    *,
    caller_owns_tx: bool,
    preexisting_keys: frozenset[Any],
) -> RunProvenanceRecords | None:
    """Run one StaticPool snapshot load inside a single shielded worker task.

    Keeping connection acquisition (including checkout pre-ping), snapshot
    setup, queries, and cleanup in one uninterruptible child task preserves
    O(1) checkout-task ownership across the entire checkout lifetime while
    cooperatively stopping between phases if the caller is cancelled.
    """
    async with sqlite_static_pool_lock(session):
        active_checkouts = sqlite_static_pool_active_checkouts(pool)
        session_checkouts = sqlite_static_pool_session_checkouts(session)
        if active_checkouts > session_checkouts or (
            session_checkouts == 0 and _static_pool_in_transaction(pool)
        ):
            raise RuntimeError(
                "Cannot start an isolated SQLite provenance read snapshot while "
                "another session holds an open checkout on the shared StaticPool connection"
            )

        cancel_requested = [False]

        async def _worker() -> RunProvenanceRecords | None:
            nonlocal caller_owns_tx
            driver_conn: Any = None
            token = _CANCEL_REQUESTED.set(cancel_requested)
            try:
                conn = await session.connection()
                raw = await conn.get_raw_connection()
                driver_conn = getattr(raw, "driver_connection", None)
                if not caller_owns_tx and getattr(driver_conn, "in_transaction", False):
                    caller_owns_tx = True
                _check_cancelled()
                await _begin_sqlite_deferred_snapshot(conn, driver_conn)
                return await _load_records_on_connection(conn, spec)
            finally:
                await _cleanup_loader_snapshot(
                    session,
                    caller_owns_tx=caller_owns_tx,
                    driver_conn=driver_conn,
                    preexisting_keys=preexisting_keys,
                )
                _CANCEL_REQUESTED.reset(token)

        worker_task = asyncio.create_task(_worker())
        return await _await_shielded_worker(worker_task, cancel_requested)


@asynccontextmanager
async def _sqlite_read_snapshot(session: AsyncSession) -> AsyncIterator[Any]:
    """Pin one non-StaticPool SQLite read snapshot across the load scope."""
    bind = session.get_bind()
    if bind is None or bind.dialect.name != "sqlite":
        yield None
        return

    caller_owns_tx = session.in_transaction() or _bind_in_transaction(bind)
    preexisting_keys = frozenset() if caller_owns_tx else _identity_map_keys(session)
    driver_conn = None
    try:
        conn = await session.connection()
        raw = await conn.get_raw_connection()
        driver_conn = getattr(raw, "driver_connection", None)
        if not caller_owns_tx and getattr(driver_conn, "in_transaction", False):
            caller_owns_tx = True
        if driver_conn is None:
            try:
                await _begin_sqlite_deferred_snapshot(conn, driver_conn)
                yield conn
            finally:
                await _cleanup_loader_snapshot(
                    session,
                    caller_owns_tx=caller_owns_tx,
                    driver_conn=driver_conn,
                    preexisting_keys=preexisting_keys,
                )
            return

        async with _lock_for_sqlite_target(driver_conn):
            try:
                await _begin_sqlite_deferred_snapshot(conn, driver_conn)
                yield conn
            finally:
                await _cleanup_loader_snapshot(
                    session,
                    caller_owns_tx=caller_owns_tx,
                    driver_conn=driver_conn,
                    preexisting_keys=preexisting_keys,
                )
    except BaseException:
        await _cleanup_loader_snapshot(
            session,
            caller_owns_tx=caller_owns_tx,
            driver_conn=driver_conn,
            preexisting_keys=preexisting_keys,
        )
        raise


def _is_postgres(session: AsyncSession) -> bool:
    bind = session.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def _trimmed_worker_expr(session: AsyncSession) -> Any:
    trim_fn = func.btrim if _is_postgres(session) else func.trim
    return trim_fn(AgentRunTask.assigned_worker_type, _ASCII_WHITESPACE)


def _json_string_array_elements(
    col: Any, *, is_pg: bool, alias_name: str
) -> tuple[Any, Any, Any]:
    if is_pg:
        safe_array = case(
            (func.json_typeof(col) == "array", col),
            else_=cast(literal("[]"), JSON),
        )
        elem = (
            func.json_array_elements(safe_array)
            .table_valued("value")
            .lateral(alias_name)
        )
        elem_text = elem.c.value.op("#>>")(postgresql.array([], type_=Text))
        return elem, elem_text, func.json_typeof(elem.c.value) == "string"
    safe_array = case(
        (func.json_type(col) == "array", col),
        else_=literal("[]"),
    )
    elem = func.json_each(safe_array).table_valued("value", "type").alias(alias_name)
    return elem, elem.c.value, elem.c.type == "text"


def _artifact_filters(
    *, run_id: str, organization_id: uuid.UUID
) -> tuple[Any, Any, Any]:
    scoped_report_candidates = select(AgentArtifact.artifact_id).where(
        AgentArtifact.run_id == run_id,
        AgentArtifact.organization_id == organization_id,
        AgentArtifact.kind != SNAPSHOT_ARTIFACT_KIND,
    )
    claim_artifact_subq = select(AgentClaimSupport.artifact_id).where(
        AgentClaimSupport.run_id == run_id,
        AgentClaimSupport.organization_id == organization_id,
        AgentClaimSupport.artifact_id.in_(scoped_report_candidates),
    )
    ev_snapshot_subq = select(AgentEvidence.snapshot_artifact_id).where(
        AgentEvidence.run_id == run_id,
        AgentEvidence.organization_id == organization_id,
    )
    report_cond = or_(
        AgentArtifact.kind.in_(DELIVERABLE_ARTIFACT_KINDS),
        and_(
            AgentArtifact.kind != SNAPSHOT_ARTIFACT_KIND,
            AgentArtifact.artifact_id.in_(claim_artifact_subq),
        ),
    )
    snapshot_cond = and_(
        not_(report_cond),
        or_(
            AgentArtifact.kind == SNAPSHOT_ARTIFACT_KIND,
            AgentArtifact.artifact_id.in_(ev_snapshot_subq),
        ),
    )
    return scoped_report_candidates, report_cond, snapshot_cond


def _latest_claims_ranked_subq(
    *,
    run_id: str,
    organization_id: uuid.UUID,
    scoped_report_candidates: Any,
) -> Any:
    return (
        select(
            AgentClaimSupport.id.label("pk"),
            AgentClaimSupport.evidence_ids.label("evidence_ids"),
            func.row_number()
            .over(
                partition_by=(
                    AgentClaimSupport.artifact_id,
                    AgentClaimSupport.claim_id,
                ),
                order_by=(
                    AgentClaimSupport.recorded_at.desc(),
                    AgentClaimSupport.evaluated_at.desc(),
                    AgentClaimSupport.id.desc(),
                ),
            )
            .label("rn"),
        )
        .where(
            AgentClaimSupport.run_id == run_id,
            AgentClaimSupport.organization_id == organization_id,
            AgentClaimSupport.artifact_id.in_(scoped_report_candidates),
        )
        .subquery()
    )


async def _count_run_provenance_nodes(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
) -> dict[str, int]:
    attempts = await _scalar_count(
        session,
        select(func.count(AgentTaskAttempt.id)).where(
            AgentTaskAttempt.run_id == run_id,
            AgentTaskAttempt.organization_id == organization_id,
        ),
    )
    tool_invocations = await _scalar_count(
        session,
        select(func.count(AgentToolInvocation.id)).where(
            AgentToolInvocation.run_id == run_id,
            AgentToolInvocation.organization_id == organization_id,
        ),
    )
    evidence = await _scalar_count(
        session,
        select(func.count(AgentEvidence.id)).where(
            AgentEvidence.run_id == run_id,
            AgentEvidence.organization_id == organization_id,
        ),
    )
    scoped_report_candidates, report_cond, snapshot_cond = _artifact_filters(
        run_id=run_id, organization_id=organization_id
    )
    distinct_claims = (
        select(AgentClaimSupport.artifact_id, AgentClaimSupport.claim_id)
        .where(
            AgentClaimSupport.run_id == run_id,
            AgentClaimSupport.organization_id == organization_id,
            AgentClaimSupport.artifact_id.in_(scoped_report_candidates),
        )
        .distinct()
        .subquery()
    )
    claims = await _scalar_count(
        session, select(func.count()).select_from(distinct_claims)
    )
    reports = await _scalar_count(
        session,
        select(func.count(AgentArtifact.id)).where(
            AgentArtifact.run_id == run_id,
            AgentArtifact.organization_id == organization_id,
            report_cond,
        ),
    )
    snapshots = await _scalar_count(
        session,
        select(func.count(AgentArtifact.id)).where(
            AgentArtifact.run_id == run_id,
            AgentArtifact.organization_id == organization_id,
            snapshot_cond,
        ),
    )
    trimmed_worker = _trimmed_worker_expr(session)
    agents = await _scalar_count(
        session,
        select(func.count(func.distinct(trimmed_worker))).where(
            AgentRunTask.run_id == run_id,
            AgentRunTask.organization_id == organization_id,
            AgentRunTask.assigned_worker_type.is_not(None),
            trimmed_worker != "",
        ),
    )
    counts = {
        "runs": 1,
        "attempts": attempts,
        "tool_invocations": tool_invocations,
        "snapshots": snapshots,
        "reports": reports,
        "evidence": evidence,
        "claims": claims,
        "agents": agents,
    }
    counts["total"] = sum(counts.values())
    return counts


async def _count_run_provenance_edges_sql(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
    counts: Mapping[str, int],
) -> int:
    is_pg = _is_postgres(session)
    scoped_report_candidates, _, _ = _artifact_filters(
        run_id=run_id, organization_id=organization_id
    )
    ranked = _latest_claims_ranked_subq(
        run_id=run_id,
        organization_id=organization_id,
        scoped_report_candidates=scoped_report_candidates,
    )
    claim_elem, claim_ev_id, claim_is_str = _json_string_array_elements(
        ranked.c.evidence_ids, is_pg=is_pg, alias_name="claim_ev_elem"
    )
    claim_ev_target = aliased(AgentEvidence)
    resolved_claim_edges = (
        select(ranked.c.pk, claim_ev_id.label("ev_id"))
        .select_from(ranked)
        .join(claim_elem, true())
        .join(
            claim_ev_target,
            and_(
                claim_ev_target.evidence_id == claim_ev_id,
                claim_ev_target.run_id == run_id,
                claim_ev_target.organization_id == organization_id,
            ),
        )
        .where(
            ranked.c.rn == 1,
            ranked.c.evidence_ids.is_not(None),
            claim_is_str,
        )
        .distinct()
        .subquery()
    )
    claim_evidence_edges = await _scalar_count(
        session, select(func.count()).select_from(resolved_claim_edges)
    )

    child_ev = aliased(AgentEvidence)
    parent_ev = aliased(AgentEvidence)
    parent_elem, parent_id, parent_is_str = _json_string_array_elements(
        child_ev.parent_evidence_ids, is_pg=is_pg, alias_name="parent_ev_elem"
    )
    resolved_parent_edges = (
        select(child_ev.evidence_id, parent_id.label("parent_id"))
        .select_from(child_ev)
        .join(parent_elem, true())
        .where(
            child_ev.run_id == run_id,
            child_ev.organization_id == organization_id,
            child_ev.parent_evidence_ids.is_not(None),
            parent_is_str,
            parent_id != child_ev.evidence_id,
            exists(
                select(literal(1)).where(
                    parent_ev.evidence_id == parent_id,
                    parent_ev.run_id == run_id,
                    parent_ev.organization_id == organization_id,
                )
            ),
        )
        .distinct()
        .subquery()
    )
    parent_evidence_edges = await _scalar_count(
        session, select(func.count()).select_from(resolved_parent_edges)
    )

    ev_producer_edges = await _scalar_count(
        session,
        select(func.count(AgentEvidence.id))
        .join(
            AgentToolInvocation,
            and_(
                AgentToolInvocation.tool_invocation_id
                == AgentEvidence.producer_tool_invocation_id,
                AgentToolInvocation.run_id == run_id,
                AgentToolInvocation.organization_id == organization_id,
            ),
        )
        .where(
            AgentEvidence.run_id == run_id,
            AgentEvidence.organization_id == organization_id,
            AgentEvidence.producer_tool_invocation_id.is_not(None),
        ),
    )
    ev_snapshot_edges = await _scalar_count(
        session,
        select(func.count(AgentEvidence.id))
        .join(
            AgentArtifact,
            and_(
                AgentArtifact.artifact_id == AgentEvidence.snapshot_artifact_id,
                AgentArtifact.run_id == run_id,
                AgentArtifact.organization_id == organization_id,
            ),
        )
        .where(
            AgentEvidence.run_id == run_id,
            AgentEvidence.organization_id == organization_id,
        ),
    )
    trimmed_worker = _trimmed_worker_expr(session)
    attempt_agent_edges = await _scalar_count(
        session,
        select(func.count(AgentTaskAttempt.id))
        .join(
            AgentRunTask,
            and_(
                AgentRunTask.task_id == AgentTaskAttempt.task_id,
                AgentRunTask.run_id == run_id,
                AgentRunTask.organization_id == organization_id,
            ),
        )
        .where(
            AgentTaskAttempt.run_id == run_id,
            AgentTaskAttempt.organization_id == organization_id,
            AgentRunTask.assigned_worker_type.is_not(None),
            trimmed_worker != "",
        ),
    )
    return (
        claim_evidence_edges
        + parent_evidence_edges
        + ev_producer_edges
        + ev_snapshot_edges
        + counts["reports"]
        + counts["claims"]
        + attempt_agent_edges
    )


async def _load_latest_claims_sql(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
    scoped_report_candidates: Any,
) -> list[AgentClaimSupport]:
    ranked = _latest_claims_ranked_subq(
        run_id=run_id,
        organization_id=organization_id,
        scoped_report_candidates=scoped_report_candidates,
    )
    stmt = (
        select(AgentClaimSupport)
        .join(ranked, AgentClaimSupport.id == ranked.c.pk)
        .where(ranked.c.rn == 1)
        .options(
            load_only(
                AgentClaimSupport.id,
                AgentClaimSupport.claim_support_id,
                AgentClaimSupport.run_id,
                AgentClaimSupport.artifact_id,
                AgentClaimSupport.claim_id,
                AgentClaimSupport.organization_id,
                AgentClaimSupport.status,
                AgentClaimSupport.evidence_ids,
                AgentClaimSupport.absent_evidence_reason,
                AgentClaimSupport.evaluator_id,
                AgentClaimSupport.evaluator_version,
                AgentClaimSupport.producer_kind,
                AgentClaimSupport.evaluated_at,
                AgentClaimSupport.recorded_at,
            )
        )
        .order_by(AgentClaimSupport.artifact_id, AgentClaimSupport.claim_id)
    )
    return list((await _execute_query(session, stmt)).scalars().all())


async def _load_participating_artifacts(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
    report_cond: Any,
    snapshot_cond: Any,
) -> list[AgentArtifact]:
    base_cols = (
        AgentArtifact.id,
        AgentArtifact.artifact_id,
        AgentArtifact.run_id,
        AgentArtifact.organization_id,
        AgentArtifact.kind,
        AgentArtifact.media_type,
        AgentArtifact.storage_uri,
        AgentArtifact.content_sha256,
        AgentArtifact.status,
        AgentArtifact.trust,
        AgentArtifact.producer,
    )
    reports = list(
        (
            await _execute_query(
                session,
                select(AgentArtifact)
                .where(
                    AgentArtifact.run_id == run_id,
                    AgentArtifact.organization_id == organization_id,
                    report_cond,
                )
                .options(load_only(*base_cols), defer(AgentArtifact.metadata_))
                .order_by(AgentArtifact.artifact_id),
            )
        )
        .scalars()
        .all()
    )
    snapshots = list(
        (
            await _execute_query(
                session,
                select(AgentArtifact)
                .where(
                    AgentArtifact.run_id == run_id,
                    AgentArtifact.organization_id == organization_id,
                    snapshot_cond,
                )
                .options(load_only(*base_cols, AgentArtifact.metadata_))
                .order_by(AgentArtifact.artifact_id),
            )
        )
        .scalars()
        .all()
    )
    return [*snapshots, *reports]


async def _load_participating_tasks(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
) -> list[AgentRunTask]:
    """Load only tasks referenced by attempts, tool invocations, or one representative per worker type."""
    attempt_task_ids = select(AgentTaskAttempt.task_id).where(
        AgentTaskAttempt.run_id == run_id,
        AgentTaskAttempt.organization_id == organization_id,
    )
    invocation_task_ids = select(AgentToolInvocation.task_id).where(
        AgentToolInvocation.run_id == run_id,
        AgentToolInvocation.organization_id == organization_id,
    )
    trimmed_worker = _trimmed_worker_expr(session)
    worker_ranked = (
        select(
            AgentRunTask.id.label("pk"),
            func.row_number()
            .over(partition_by=trimmed_worker, order_by=AgentRunTask.id)
            .label("rn"),
        )
        .where(
            AgentRunTask.run_id == run_id,
            AgentRunTask.organization_id == organization_id,
            AgentRunTask.assigned_worker_type.is_not(None),
            trimmed_worker != "",
        )
        .subquery()
    )
    rep_task_pks = select(worker_ranked.c.pk).where(worker_ranked.c.rn == 1)
    stmt = (
        select(AgentRunTask)
        .where(
            AgentRunTask.run_id == run_id,
            AgentRunTask.organization_id == organization_id,
            or_(
                AgentRunTask.task_id.in_(attempt_task_ids),
                AgentRunTask.task_id.in_(invocation_task_ids),
                AgentRunTask.id.in_(rep_task_pks),
            ),
        )
        .options(
            load_only(
                AgentRunTask.id,
                AgentRunTask.task_id,
                AgentRunTask.run_id,
                AgentRunTask.organization_id,
                AgentRunTask.assigned_worker_type,
            )
        )
        .order_by(AgentRunTask.created_at, AgentRunTask.id)
    )
    return list((await _execute_query(session, stmt)).scalars().all())


async def _load_evidence_and_execution_rows(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
) -> tuple[
    list[AgentEvidence],
    list[AgentToolInvocation],
    list[AgentTaskAttempt],
    list[AgentRunTask],
    AgentRunConfigSnapshot | None,
]:
    evidence = list(
        (
            await _execute_query(
                session,
                select(AgentEvidence)
                .where(
                    AgentEvidence.run_id == run_id,
                    AgentEvidence.organization_id == organization_id,
                )
                .options(
                    load_only(
                        AgentEvidence.id,
                        AgentEvidence.evidence_id,
                        AgentEvidence.run_id,
                        AgentEvidence.organization_id,
                        AgentEvidence.source_type,
                        AgentEvidence.source_uri,
                        AgentEvidence.snapshot_artifact_id,
                        AgentEvidence.content_sha256,
                        AgentEvidence.locator,
                        AgentEvidence.trust,
                        AgentEvidence.producer_kind,
                        AgentEvidence.producer_tool_invocation_id,
                        AgentEvidence.parent_evidence_ids,
                        AgentEvidence.acquired_at,
                    )
                )
                .order_by(AgentEvidence.acquired_at, AgentEvidence.evidence_id),
            )
        )
        .scalars()
        .all()
    )
    tool_invocations = list(
        (
            await _execute_query(
                session,
                select(AgentToolInvocation)
                .where(
                    AgentToolInvocation.run_id == run_id,
                    AgentToolInvocation.organization_id == organization_id,
                )
                .options(
                    load_only(
                        AgentToolInvocation.id,
                        AgentToolInvocation.tool_invocation_id,
                        AgentToolInvocation.run_id,
                        AgentToolInvocation.task_id,
                        AgentToolInvocation.attempt_id,
                        AgentToolInvocation.organization_id,
                        AgentToolInvocation.tool_name,
                        AgentToolInvocation.tool_version,
                        AgentToolInvocation.status,
                        AgentToolInvocation.input_sha256,
                        AgentToolInvocation.input_trust,
                        AgentToolInvocation.output_sha256,
                        AgentToolInvocation.output_trust,
                        AgentToolInvocation.producer_kind,
                        AgentToolInvocation.requested_at,
                        AgentToolInvocation.completed_at,
                    )
                )
                .order_by(
                    AgentToolInvocation.requested_at,
                    AgentToolInvocation.tool_invocation_id,
                ),
            )
        )
        .scalars()
        .all()
    )
    attempts = list(
        (
            await _execute_query(
                session,
                select(AgentTaskAttempt)
                .where(
                    AgentTaskAttempt.run_id == run_id,
                    AgentTaskAttempt.organization_id == organization_id,
                )
                .options(
                    load_only(
                        AgentTaskAttempt.id,
                        AgentTaskAttempt.attempt_id,
                        AgentTaskAttempt.task_id,
                        AgentTaskAttempt.run_id,
                        AgentTaskAttempt.organization_id,
                        AgentTaskAttempt.ordinal,
                        AgentTaskAttempt.status,
                        AgentTaskAttempt.started_at,
                        AgentTaskAttempt.completed_at,
                    )
                )
                .order_by(
                    AgentTaskAttempt.task_id,
                    AgentTaskAttempt.ordinal,
                    AgentTaskAttempt.attempt_id,
                ),
            )
        )
        .scalars()
        .all()
    )
    tasks = await _load_participating_tasks(
        session, run_id=run_id, organization_id=organization_id
    )
    config_snapshot = (
        await _execute_query(
            session,
            select(AgentRunConfigSnapshot)
            .where(
                AgentRunConfigSnapshot.run_id == run_id,
                AgentRunConfigSnapshot.organization_id == organization_id,
            )
            .options(
                load_only(
                    AgentRunConfigSnapshot.id,
                    AgentRunConfigSnapshot.run_id,
                    AgentRunConfigSnapshot.organization_id,
                    AgentRunConfigSnapshot.workflow_definition_id,
                    AgentRunConfigSnapshot.workflow_definition_version,
                )
            ),
        )
    ).scalar_one_or_none()
    return evidence, tool_invocations, attempts, tasks, config_snapshot


async def _load_records_on_connection(
    conn: Any,
    spec: _ProvenanceLoadSpec,
) -> RunProvenanceRecords | None:
    # Hydrate through an ephemeral session bound to the active snapshot
    # connection so cached caller ORM objects are neither reused nor clobbered.
    read_session = AsyncSession(
        bind=conn,
        expire_on_commit=False,
        autoflush=False,
        join_transaction_mode="rollback_only",
    )
    try:
        _check_cancelled()
        run = await RunLifecycleRepository(read_session).get_run(
            spec.run_id, organization_id=spec.organization_id
        )
        _check_cancelled()
        if run is None:
            return None

        counts = await _count_run_provenance_nodes(
            read_session, run_id=spec.run_id, organization_id=spec.organization_id
        )
        if counts["total"] > spec.limit:
            raise ProvenanceTooLargeError(
                limit=spec.limit, total_nodes=counts["total"], counts=counts
            )
        estimated_edges = await _count_run_provenance_edges_sql(
            read_session,
            run_id=spec.run_id,
            organization_id=spec.organization_id,
            counts=counts,
        )
        if estimated_edges > spec.edge_limit:
            raise ProvenanceTooLargeError(
                limit=spec.edge_limit,
                total_nodes=counts["total"],
                counts={**counts, "edges": estimated_edges},
                message=(
                    f"Run provenance exceeds maximum of {spec.edge_limit} edges "
                    f"({estimated_edges})"
                ),
            )

        scoped_report_candidates, report_cond, snapshot_cond = _artifact_filters(
            run_id=spec.run_id, organization_id=spec.organization_id
        )
        # Child-before-parent order preserves FK consistency even on READ COMMITTED.
        claim_supports = await _load_latest_claims_sql(
            read_session,
            run_id=spec.run_id,
            organization_id=spec.organization_id,
            scoped_report_candidates=scoped_report_candidates,
        )
        (
            evidence,
            tool_invocations,
            attempts,
            tasks,
            config_snapshot,
        ) = await _load_evidence_and_execution_rows(
            read_session, run_id=spec.run_id, organization_id=spec.organization_id
        )
        artifacts = await _load_participating_artifacts(
            read_session,
            run_id=spec.run_id,
            organization_id=spec.organization_id,
            report_cond=report_cond,
            snapshot_cond=snapshot_cond,
        )
        records = RunProvenanceRecords(
            run=run,
            config_snapshot=config_snapshot,
            tasks=tuple(tasks),
            attempts=tuple(attempts),
            tool_invocations=tuple(tool_invocations),
            artifacts=tuple(artifacts),
            evidence=tuple(evidence),
            claim_supports=tuple(claim_supports),
        )
        read_session.expunge_all()
        return records
    finally:
        read_session.expunge_all()
        await read_session.close()


async def load_run_provenance_records_with_limit(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID | str,
    limit: int,
    edge_limit: int,
) -> RunProvenanceRecords | None:
    """Load one tenant-scoped run's rows, enforcing node and edge caps before hydrating."""
    spec = _ProvenanceLoadSpec(
        run_id=run_id,
        organization_id=normalize_organization_id(organization_id),
        limit=limit,
        edge_limit=edge_limit,
    )
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "sqlite":
        pool = getattr(getattr(bind, "engine", None), "pool", None)
        if isinstance(pool, StaticPool):
            caller_owns_tx = session.in_transaction() or _bind_in_transaction(bind)
            preexisting_keys = (
                frozenset() if caller_owns_tx else _identity_map_keys(session)
            )
            return await _run_static_pool_load(
                session,
                pool,
                spec,
                caller_owns_tx=caller_owns_tx,
                preexisting_keys=preexisting_keys,
            )

    if bind is not None and bind.dialect.name == "postgresql":
        caller_owns_tx = session.in_transaction() or _bind_in_transaction(bind)
        if caller_owns_tx:
            isolation = await _postgres_transaction_isolation(session)
            if isolation not in _SNAPSHOT_ISOLATION_LEVELS:
                raise ProvenanceSnapshotIsolationError(
                    "Run provenance export on PostgreSQL requires a REPEATABLE READ "
                    "or SERIALIZABLE transaction (or a clean session with no active "
                    f"transaction); active transaction isolation is {isolation or 'unknown'!r}"
                )
            session_bind = getattr(session, "bind", None)
            outer_conn = (
                session_bind
                if not session.in_transaction()
                and isinstance(session_bind, AsyncConnection)
                else None
            )
            checked_conn = (
                outer_conn if outer_conn is not None else await session.connection()
            )
            if _postgres_connection_is_autocommit(
                checked_conn, session=session, require_active_dbapi_tx=True
            ):
                raise ProvenanceSnapshotIsolationError(
                    "Run provenance export on PostgreSQL requires a REPEATABLE READ "
                    "or SERIALIZABLE transaction (or a clean session with no active "
                    "transaction); active connection is in AUTOCOMMIT mode"
                )
            pg_conn = (
                await session.connection() if outer_conn is not None else checked_conn
            )
            return await _load_records_on_connection(pg_conn, spec)

        preexisting_keys = _identity_map_keys(session)
        session_bind = getattr(session, "bind", None)
        caller_conn = (
            session_bind if isinstance(session_bind, AsyncConnection) else None
        )
        restore_autocommit = (
            caller_conn is not None
            and _postgres_connection_is_autocommit(caller_conn, session=session)
        )
        try:
            if caller_conn is not None and not restore_autocommit:
                pg_conn = await _begin_postgres_repeatable_read_on_connection(
                    session, caller_conn
                )
            else:
                pg_conn = await session.connection(
                    execution_options={"isolation_level": "REPEATABLE READ"}
                )
            return await _load_records_on_connection(pg_conn, spec)
        finally:
            try:
                await _cleanup_loader_snapshot(
                    session,
                    caller_owns_tx=False,
                    driver_conn=None,
                    preexisting_keys=preexisting_keys,
                )
            finally:
                if caller_conn is not None:
                    if restore_autocommit:
                        await _restore_postgres_connection_isolation(
                            caller_conn, "AUTOCOMMIT"
                        )
                    elif _bind_in_transaction(caller_conn):
                        await _await_uninterruptible(caller_conn.rollback())

    async with _sqlite_read_snapshot(session) as snapshot_conn:
        conn = (
            snapshot_conn if snapshot_conn is not None else await session.connection()
        )
        return await _load_records_on_connection(conn, spec)
