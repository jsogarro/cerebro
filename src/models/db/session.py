"""
Database session management.

Provides utilities for managing database connections and sessions.
"""

import asyncio
import gc
import traceback
import types
import uuid
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, TypeGuard
from weakref import WeakKeyDictionary

from fastapi import Depends
from sqlalchemy import event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Session, SessionTransaction
from sqlalchemy.pool import AsyncAdaptedQueuePool, NullPool, StaticPool
from sqlalchemy.util import await_only
from structlog import get_logger

from src.core.config import settings

logger = get_logger(__name__)

_engine: AsyncEngine | None = None
_async_session_factory: async_sessionmaker[AsyncSession] | None = None
_maintenance_engine: AsyncEngine | None = None
_maintenance_session_factory: async_sessionmaker[AsyncSession] | None = None


def _current_task() -> asyncio.Task[Any] | None:
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


_ACTIVE_STATIC_POOL_SCOPES: ContextVar[frozenset[object]] = ContextVar(
    "_active_static_pool_scopes", default=frozenset()
)
_ACTIVE_CHECKOUT_SESSION: ContextVar[weakref.ref[Any] | None] = ContextVar(
    "_active_checkout_session", default=None
)
_SESSION_CREATOR_TASKS: WeakKeyDictionary[Any, weakref.ref[asyncio.Task[Any]]] = (
    WeakKeyDictionary()
)


def _noop_weakref_callback(_ref: Any) -> None:
    return None


def _is_live_fairy(fairy: Any) -> bool:
    return (
        fairy is not None
        and getattr(fairy, "_counter", 0) > 0
        and getattr(fairy, "_connection_record", None) is not None
    )


def _extract_sync_session(target: Any) -> Any | None:
    sync_session = getattr(target, "sync_session", None)
    if sync_session is not None:
        return sync_session
    if isinstance(target, Session):
        return target
    return None


def _clear_exception_frames(exc: BaseException | None) -> None:
    if exc is None:
        return
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
        sub_excs = getattr(current, "exceptions", None)
        if sub_excs:
            stack.extend(sub_excs)


def _coro_frame(coro: Any) -> types.FrameType | None:
    frame = (
        getattr(coro, "cr_frame", None)
        or getattr(coro, "gi_frame", None)
        or getattr(coro, "ag_frame", None)
    )
    return frame if isinstance(frame, types.FrameType) else None


def _task_frames(task: asyncio.Task[Any]) -> set[types.FrameType]:
    frames: set[types.FrameType] = set()
    coro: Any = task.get_coro()
    seen: set[int] = set()
    while coro is not None and id(coro) not in seen:
        seen.add(id(coro))
        frame = _coro_frame(coro)
        if frame is not None:
            frames.add(frame)
        coro = (
            getattr(coro, "cr_await", None)
            or getattr(coro, "gi_yieldfrom", None)
            or getattr(coro, "ag_await", None)
        )
    return frames


def _task_holds_any_target(
    task: asyncio.Task[Any],
    targets: set[Any],
    *,
    ignore_ids: set[int] | None = None,
) -> bool:
    task_frames = _task_frames(task)
    if not task_frames or not targets:
        return False
    queue: list[Any] = list(targets)
    skip_ids: set[int] = {id(targets), id(task_frames), id(queue)} | (
        ignore_ids or set()
    )
    visited: set[int] = {id(obj) for obj in targets}
    steps = 0
    while queue and steps < 4096:
        obj = queue.pop()
        steps += 1
        for ref in gc.get_referrers(obj):
            ref_id = id(ref)
            if ref_id in visited or ref_id in skip_ids:
                continue
            visited.add(ref_id)
            if isinstance(ref, types.FrameType):
                if ref in task_frames:
                    return True
                continue
            if isinstance(
                ref,
                (types.CoroutineType, types.GeneratorType, types.AsyncGeneratorType),
            ):
                if _coro_frame(ref) in task_frames:
                    return True
                continue
            if not isinstance(
                ref,
                (weakref.ReferenceType, weakref.ProxyType, types.ModuleType, type),
            ):
                queue.append(ref)
    return False


@dataclass
class _ScopeEntry:
    task_ref: weakref.ref[asyncio.Task[Any]]


@dataclass
class _StaticPoolOwner:
    task_ref: weakref.ref[asyncio.Task[Any]]
    scopes: dict[object, _ScopeEntry] = field(default_factory=dict)
    gc_reclaimed: bool = False

    @property
    def task(self) -> asyncio.Task[Any] | None:
        return self.task_ref()

    def is_task_done(self) -> bool:
        task = self.task_ref()
        return task is None or task.done()


class _StaticPoolOwnership:
    """Exclusive logical ownership over a shared async SQLite StaticPool connection.

    Serializes explicit session scopes (``sqlite_static_pool_lock``) and raw
    pool checkouts (``StaticPool._do_get`` / ``_do_return_conn``) through one
    lock so concurrent callers never interleave transactions on the single
    physical SQLite connection. Child and shielded tasks inherit scope tokens
    via ``ContextVar`` so they can acquire the unused connection while an
    enclosing scope is idle, while physical connection creation and active
    checkouts stay exclusive across tasks.
    """

    def __init__(self, pool: StaticPool) -> None:
        self._pool_ref: weakref.ref[StaticPool] = weakref.ref(pool)
        self._owner: _StaticPoolOwner | None = None
        self._checkout_count = 0
        self._pending_checkouts = 0
        self._needs_driver_rollback = False
        self._checkout_task_ref: weakref.ref[asyncio.Task[Any]] | None = None
        self._pending_session_ref: weakref.ref[Any] | None = None
        self._live_checkouts: list[
            tuple[weakref.ref[Any], weakref.ref[Any] | None]
        ] = []
        self._waiters: list[asyncio.Future[None]] = []

    def mark_needs_driver_rollback(self) -> None:
        self._needs_driver_rollback = True

    async def _rollback_abandoned_driver_tx(self) -> None:
        if not self._needs_driver_rollback:
            return
        pool = self._pool_ref()
        if pool is None:
            self._needs_driver_rollback = False
            return
        conn_rec = pool.__dict__.get("connection")
        driver_conn = (
            getattr(conn_rec, "driver_connection", None)
            if conn_rec is not None
            else None
        )
        if (
            driver_conn is not None
            and getattr(driver_conn, "_connection", None) is not None
            and getattr(driver_conn, "in_transaction", False)
        ):
            await driver_conn.rollback()
        self._needs_driver_rollback = False

    @property
    def active_checkouts(self) -> int:
        return self._checkout_count

    def _wake_all(self) -> None:
        waiters = self._waiters
        if not waiters:
            return
        self._waiters = []
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(None)

    def _set_owner(self, task: asyncio.Task[Any]) -> _StaticPoolOwner:
        if self._owner is not None:
            prev_task = self._owner.task
            if prev_task is not None:
                prev_task.remove_done_callback(self._on_owner_task_done)
        owner = _StaticPoolOwner(task_ref=weakref.ref(task))
        self._owner = owner
        task.add_done_callback(self._on_owner_task_done)
        return owner

    def _clear_owner(self) -> None:
        if self._owner is not None:
            prev_task = self._owner.task
            if prev_task is not None:
                prev_task.remove_done_callback(self._on_owner_task_done)
            self._owner = None

    def _set_checkout_task(self, task: asyncio.Task[Any]) -> None:
        prev = (
            self._checkout_task_ref() if self._checkout_task_ref is not None else None
        )
        if prev is task:
            return
        if prev is not None:
            prev.remove_done_callback(self._on_checkout_task_done)
        self._checkout_task_ref = weakref.ref(task)
        if self._owner is None or self._owner.task is not task:
            task.add_done_callback(self._on_checkout_task_done)

    def _clear_checkout_task(self) -> None:
        prev = (
            self._checkout_task_ref() if self._checkout_task_ref is not None else None
        )
        if prev is not None:
            prev.remove_done_callback(self._on_checkout_task_done)
        self._checkout_task_ref = None

    def _prune_live_checkouts(self) -> tuple[set[Any], set[Any]]:
        live_fairies: set[Any] = set()
        live_sessions: set[Any] = set()
        kept: list[tuple[weakref.ref[Any], weakref.ref[Any] | None]] = []
        for fairy_ref, session_ref in self._live_checkouts:
            fairy = fairy_ref()
            if _is_live_fairy(fairy):
                kept.append((fairy_ref, session_ref))
                live_fairies.add(fairy)
                if session_ref is not None:
                    sess = session_ref()
                    if sess is not None:
                        live_sessions.add(sess)
        self._live_checkouts = kept
        return live_fairies, live_sessions

    def _is_same_task_live_conflict(self, task: asyncio.Task[Any]) -> bool:
        live_fairies, live_sessions = self._prune_live_checkouts()
        if not live_fairies:
            return False
        for sess in live_sessions:
            creator_ref = _SESSION_CREATOR_TASKS.get(sess)
            if creator_ref is not None and creator_ref() is task:
                return True
        targets: set[Any] = set(live_fairies) | set(live_sessions)
        return _task_holds_any_target(
            task,
            targets,
            ignore_ids={id(live_fairies), id(live_sessions)},
        )

    def _has_matching_scope_token(self, owner: _StaticPoolOwner) -> bool:
        return bool(owner.scopes.keys() & _ACTIVE_STATIC_POOL_SCOPES.get())

    def _can_acquire_scope(
        self,
        task: asyncio.Task[Any],
        target_session: Any | None,
        held_fairies: set[Any] | None,
    ) -> bool:
        owner = self._owner
        if owner is None:
            return True
        live_fairies, live_sessions = self._prune_live_checkouts()
        if held_fairies and (held_fairies & live_fairies):
            return True
        checkout_task = (
            self._checkout_task_ref() if self._checkout_task_ref is not None else None
        )
        if self._checkout_count > 0 or live_fairies:
            if checkout_task is task:
                if live_fairies and (
                    target_session is None or target_session not in live_sessions
                ):
                    raise RuntimeError(
                        "Cannot start an isolated SQLite StaticPool scope while this task "
                        "holds another open checkout on the shared StaticPool connection"
                    )
                return True
            if checkout_task is not None and not checkout_task.done():
                return False
            if self._is_same_task_live_conflict(task):
                raise RuntimeError(
                    "Cannot start an isolated SQLite StaticPool scope while this task "
                    "holds another open checkout on the shared StaticPool connection"
                )
            return False
        if owner.task is task:
            return True
        return self._has_matching_scope_token(owner)

    def _can_acquire_checkout(
        self, task: asyncio.Task[Any], checkout_session: Any | None
    ) -> bool:
        owner = self._owner
        if owner is None:
            return True
        if self._checkout_count > 0:
            checkout_task = (
                self._checkout_task_ref()
                if self._checkout_task_ref is not None
                else None
            )
            if checkout_task is None or checkout_task.done():
                if self._is_same_task_live_conflict(task):
                    raise RuntimeError(
                        "Cannot check out another SQLite StaticPool connection while "
                        "this task holds an open checkout on the shared StaticPool connection"
                    )
                return False
            if checkout_task is not task:
                return False
            live_fairies, live_sessions = self._prune_live_checkouts()
            if live_fairies and (
                checkout_session is None or checkout_session not in live_sessions
            ):
                raise RuntimeError(
                    "Cannot check out another SQLite StaticPool connection while "
                    "this task holds an open checkout on the shared StaticPool connection"
                )
        if owner.task is task:
            return True
        if self._has_matching_scope_token(owner):
            return True
        if owner.is_task_done() and self._is_same_task_live_conflict(task):
            raise RuntimeError(
                "Cannot check out another SQLite StaticPool connection while "
                "this task holds an open checkout on the shared StaticPool connection"
            )
        return False

    def _clear_done_task_exception_if_holding(
        self, done_task: asyncio.Task[Any] | None
    ) -> None:
        if done_task is None or done_task.cancelled():
            return
        exc = getattr(done_task, "_exception", None)
        if exc is not None:
            _clear_exception_frames(exc)

    def _reclaim_dead_checkout_while_owner_alive(
        self, done_task: asyncio.Task[Any] | None
    ) -> None:
        if self._checkout_count == 0:
            return
        checkout_task = (
            self._checkout_task_ref() if self._checkout_task_ref is not None else None
        )
        if checkout_task is not None and not checkout_task.done():
            return
        if done_task is not None:
            self._clear_done_task_exception_if_holding(done_task)
        gc.collect()
        live_fairies, _ = self._prune_live_checkouts()
        if not live_fairies:
            self._checkout_count = 0
            self._clear_checkout_task()
            self._prune_dead_scopes()
            self._wake_all()

    def _transfer_to_live_scope(self, owner: _StaticPoolOwner) -> bool:
        live_scopes: dict[object, _ScopeEntry] = {}
        next_live_task: asyncio.Task[Any] | None = None
        for token, entry in list(owner.scopes.items()):
            scope_task = entry.task_ref()
            if scope_task is not None and not scope_task.done():
                live_scopes[token] = entry
                if next_live_task is None:
                    next_live_task = scope_task
        if next_live_task is None:
            return False
        transferred = self._set_owner(next_live_task)
        transferred.scopes.update(live_scopes)
        return True

    def _reclaim_abandoned_owner(
        self, done_task: asyncio.Task[Any] | None = None
    ) -> None:
        owner = self._owner
        if owner is None or self._pending_checkouts > 0:
            return
        if not owner.is_task_done():
            self._reclaim_dead_checkout_while_owner_alive(done_task)
            return
        if self._transfer_to_live_scope(owner):
            return
        if (self._checkout_count > 0 or owner.scopes) and not owner.gc_reclaimed:
            owner.gc_reclaimed = True
            target_task = done_task if done_task is not None else owner.task
            self._clear_done_task_exception_if_holding(target_task)
            # Break SQLAlchemy Connection/Transaction reference cycles for
            # unreachable sessions whose owning task already exited. Live
            # sessions still referenced by a parent task survive collection.
            gc.collect()
        if self._owner is not owner:
            return
        live_fairies, _ = self._prune_live_checkouts()
        if live_fairies:
            self._checkout_count = min(self._checkout_count, len(live_fairies))
            return
        self._clear_owner()
        self._clear_checkout_task()
        self._checkout_count = 0
        self._live_checkouts.clear()
        self._wake_all()

    def _on_owner_task_done(self, done_task: asyncio.Task[Any]) -> None:
        if self._owner is None or self._owner.task is not done_task:
            return
        self._reclaim_abandoned_owner(done_task=done_task)

    def _on_checkout_task_done(self, done_task: asyncio.Task[Any]) -> None:
        checkout_task = (
            self._checkout_task_ref() if self._checkout_task_ref is not None else None
        )
        if checkout_task is not done_task:
            return
        self._reclaim_abandoned_owner(done_task=done_task)

    def _prune_dead_scopes(self) -> None:
        owner = self._owner
        if owner is None or self._checkout_count > 0 or self._pending_checkouts > 0:
            return
        for token, entry in list(owner.scopes.items()):
            scope_task = entry.task_ref()
            if scope_task is None or scope_task.done():
                owner.scopes.pop(token, None)

    def _release_if_idle(self) -> None:
        self._prune_dead_scopes()
        has_scopes = self._owner is not None and bool(self._owner.scopes)
        if (
            not has_scopes
            and self._checkout_count == 0
            and self._pending_checkouts == 0
        ):
            self._clear_owner()
            self._clear_checkout_task()
            self._live_checkouts.clear()
            self._wake_all()

    def _claim_or_adopt(
        self, task: asyncio.Task[Any], held_fairies: set[Any] | None = None
    ) -> _StaticPoolOwner:
        if self._owner is None:
            return self._set_owner(task)
        if self._owner.is_task_done() and held_fairies:
            existing_scopes = dict(self._owner.scopes)
            adopted = self._set_owner(task)
            adopted.scopes.update(existing_scopes)
            return adopted
        return self._owner

    async def _wait_until(self, predicate: Callable[[], bool]) -> None:
        self._reclaim_abandoned_owner()
        while not predicate():
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._waiters.append(fut)
            try:
                await fut
            except BaseException:
                if fut in self._waiters:
                    self._waiters.remove(fut)
                elif fut.done() and not fut.cancelled():
                    self._wake_all()
                raise
            self._reclaim_abandoned_owner()

    async def enter_scope(
        self,
        *,
        target_session: Any | None = None,
        held_fairies: set[Any] | None = None,
    ) -> tuple[_StaticPoolOwner, object, Token[frozenset[object]]] | None:
        task = _current_task()
        if task is None:
            return None
        self._reclaim_abandoned_owner()
        if not self._can_acquire_scope(task, target_session, held_fairies):
            await self._wait_until(
                lambda: self._can_acquire_scope(task, target_session, held_fairies)
            )
        owner = self._claim_or_adopt(task, held_fairies)
        scope_token = object()
        owner.scopes[scope_token] = _ScopeEntry(task_ref=weakref.ref(task))
        ctx_reset = _ACTIVE_STATIC_POOL_SCOPES.set(
            _ACTIVE_STATIC_POOL_SCOPES.get() | {scope_token}
        )
        if self._needs_driver_rollback:
            try:
                await self._rollback_abandoned_driver_tx()
            except BaseException:
                self.exit_scope(owner, scope_token, ctx_reset)
                raise
        return owner, scope_token, ctx_reset

    def exit_scope(
        self,
        entered_owner: _StaticPoolOwner,
        scope_token: object,
        ctx_reset: Token[frozenset[object]],
    ) -> None:
        try:
            _ACTIVE_STATIC_POOL_SCOPES.reset(ctx_reset)
        except ValueError:
            _ACTIVE_STATIC_POOL_SCOPES.set(
                _ACTIVE_STATIC_POOL_SCOPES.get() - {scope_token}
            )
        entered_owner.scopes.pop(scope_token, None)
        if self._owner is not None:
            self._owner.scopes.pop(scope_token, None)
        self._release_if_idle()

    def acquire_checkout(self) -> bool:
        task = _current_task()
        if task is None:
            return False
        checkout_session_ref = _ACTIVE_CHECKOUT_SESSION.get()
        checkout_session = (
            checkout_session_ref() if checkout_session_ref is not None else None
        )
        self._reclaim_abandoned_owner()
        if not self._can_acquire_checkout(task, checkout_session):
            await_only(
                self._wait_until(
                    lambda: self._can_acquire_checkout(task, checkout_session)
                )
            )
        self._claim_or_adopt(task)
        self._set_checkout_task(task)
        self._checkout_count += 1
        self._pending_checkouts += 1
        self._pending_session_ref = (
            weakref.ref(checkout_session) if checkout_session is not None else None
        )
        if self._needs_driver_rollback:
            try:
                await_only(self._rollback_abandoned_driver_tx())
            except BaseException:
                self.abort_pending_checkout()
                raise
        return True

    def abort_pending_checkout(self) -> None:
        self._pending_session_ref = None
        self._pending_checkouts = max(0, self._pending_checkouts - 1)
        self._checkout_count = max(0, self._checkout_count - 1)
        if self._checkout_count == 0:
            self._clear_checkout_task()
        self._release_if_idle()
        if self._checkout_count == 0:
            self._wake_all()

    def record_fairy(self, fairy: Any) -> None:
        self._pending_checkouts = max(0, self._pending_checkouts - 1)
        session_ref = self._pending_session_ref
        self._pending_session_ref = None
        self._live_checkouts.append(
            (weakref.ref(fairy, _noop_weakref_callback), session_ref)
        )

    def release_checkout(self, record: Any | None = None) -> None:
        if self._checkout_count > 0:
            self._checkout_count -= 1
        prev_live = len(self._live_checkouts)
        live_fairies, _ = self._prune_live_checkouts()
        new_live = len(live_fairies)
        if new_live == prev_live and self._pending_checkouts > 0:
            self._pending_checkouts -= 1
            self._pending_session_ref = None
        elif self._pending_checkouts == 0:
            while len(self._live_checkouts) > self._checkout_count:
                self._live_checkouts.pop()
            self._checkout_count = min(self._checkout_count, len(self._live_checkouts))
        if self._checkout_count == 0:
            self._clear_checkout_task()
        if self._checkout_count > 0 and record is not None and self._live_checkouts:
            record.fairy_ref = self._live_checkouts[-1][0]
        self._release_if_idle()
        if self._checkout_count == 0:
            self._wake_all()


class _StaticPoolScope:
    def __init__(self, target: Any) -> None:
        self._target = target
        self._ownership: _StaticPoolOwnership | None = None
        self._entered: (
            tuple[_StaticPoolOwner, object, Token[frozenset[object]]] | None
        ) = None

    async def __aenter__(self) -> None:
        pool = _extract_sqlite_static_pool(self._target)
        if pool is None:
            return
        ownership = _get_or_create_static_pool_ownership(pool)
        self._ownership = ownership
        target_session = _extract_sync_session(self._target)
        held_fairies = _session_pool_fairies(self._target, pool)
        self._entered = await ownership.enter_scope(
            target_session=target_session,
            held_fairies=held_fairies,
        )

    async def __aexit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._ownership is not None and self._entered is not None:
            entered_owner, scope_token, ctx_reset = self._entered
            self._entered = None
            self._ownership.exit_scope(entered_owner, scope_token, ctx_reset)


_SQLITE_STATIC_POOL_OWNERSHIP: WeakKeyDictionary[StaticPool, _StaticPoolOwnership] = (
    WeakKeyDictionary()
)


def _is_async_sqlite_static_pool(pool: Any) -> TypeGuard[StaticPool]:
    if not isinstance(pool, StaticPool):
        return False
    dialect = getattr(pool, "_dialect", None)
    return getattr(dialect, "name", None) == "sqlite" and getattr(
        dialect, "is_async", False
    )


def _get_or_create_static_pool_ownership(pool: StaticPool) -> _StaticPoolOwnership:
    ownership = _SQLITE_STATIC_POOL_OWNERSHIP.get(pool)
    if ownership is None:
        ownership = _StaticPoolOwnership(pool)
        _SQLITE_STATIC_POOL_OWNERSHIP[pool] = ownership
    return ownership


def _on_static_pool_fairy_gc(
    pool_ref: weakref.ref[StaticPool],
    conn_rec_ref: weakref.ref[Any],
    ownership_ref: weakref.ref[_StaticPoolOwnership],
) -> None:
    pool = pool_ref()
    conn_rec: Any = conn_rec_ref()
    ownership = ownership_ref()
    if pool is None or ownership is None or conn_rec is None:
        return
    if pool.__dict__.get("connection") is not conn_rec:
        return
    if not getattr(conn_rec, "needs_gc", False):
        return
    # Keep the sole StaticPool DBAPI connection alive (avoiding SQLAlchemy's
    # async GC termination that wipes :memory: databases) and defer driver
    # transaction rollback to the next async acquisition before reuse.
    ownership.mark_needs_driver_rollback()
    checkin = getattr(conn_rec, "checkin", None)
    if checkin is not None:
        checkin()


def _on_sqlite_static_pool_checkout(
    _dbapi_conn: Any, conn_rec: Any, fairy: Any
) -> None:
    pool = getattr(conn_rec, "_ConnectionRecord__pool", None)
    if not _is_async_sqlite_static_pool(pool):
        return
    ownership = _SQLITE_STATIC_POOL_OWNERSHIP.get(pool)
    if ownership is not None:
        orig_finalizer = getattr(fairy, "_finalizer", None)
        if orig_finalizer is not None:
            orig_finalizer.detach()
        fairy._finalizer = weakref.finalize(
            fairy,
            _on_static_pool_fairy_gc,
            weakref.ref(pool),
            weakref.ref(conn_rec),
            weakref.ref(ownership),
        )
        ownership.record_fairy(fairy)


def _install_session_tracking_hooks() -> None:
    orig_connection_for_bind = SessionTransaction._connection_for_bind
    orig_session_init = Session.__init__

    def _tracked_connection_for_bind(
        self: SessionTransaction, bind: Any, execution_options: Any = None
    ) -> Any:
        if _extract_sqlite_static_pool(bind) is None:
            return orig_connection_for_bind(self, bind, execution_options)
        token = _ACTIVE_CHECKOUT_SESSION.set(weakref.ref(self.session))
        try:
            return orig_connection_for_bind(self, bind, execution_options)
        finally:
            _ACTIVE_CHECKOUT_SESSION.reset(token)

    def _tracked_session_init(self: Session, *args: Any, **kwargs: Any) -> None:
        orig_session_init(self, *args, **kwargs)
        if _extract_sqlite_static_pool(self.bind) is not None:
            task = _current_task()
            if task is not None:
                _SESSION_CREATOR_TASKS[self] = weakref.ref(task)

    SessionTransaction._connection_for_bind = _tracked_connection_for_bind  # type: ignore[method-assign]
    Session.__init__ = _tracked_session_init  # type: ignore[method-assign]


def _install_static_pool_class_hooks() -> None:
    if getattr(StaticPool._do_get, "_cerebro_static_pool_hook", False):
        return

    orig_do_get = StaticPool._do_get
    orig_do_return_conn = StaticPool._do_return_conn

    def _exclusive_do_get(self: StaticPool) -> Any:
        if not _is_async_sqlite_static_pool(self):
            return orig_do_get(self)
        ownership = _get_or_create_static_pool_ownership(self)
        acquired = ownership.acquire_checkout()
        try:
            return orig_do_get(self)
        except BaseException:
            if acquired:
                ownership.abort_pending_checkout()
            raise

    def _exclusive_do_return_conn(self: StaticPool, record: Any) -> None:
        if not _is_async_sqlite_static_pool(self):
            orig_do_return_conn(self, record)
            return
        ownership = _SQLITE_STATIC_POOL_OWNERSHIP.get(self)
        try:
            orig_do_return_conn(self, record)
        finally:
            if ownership is not None:
                ownership.release_checkout(record)

    _exclusive_do_get._cerebro_static_pool_hook = True  # type: ignore[attr-defined]
    StaticPool._do_get = _exclusive_do_get  # type: ignore[method-assign]
    StaticPool._do_return_conn = _exclusive_do_return_conn  # type: ignore[method-assign]
    _install_session_tracking_hooks()
    event.listen(StaticPool, "checkout", _on_sqlite_static_pool_checkout, insert=True)


_install_static_pool_class_hooks()


def _resolve_bind(target: Any) -> Any:
    if hasattr(target, "kw") and isinstance(target.kw, dict):
        return target.kw.get("bind")
    if hasattr(target, "get_bind"):
        try:
            return target.get_bind()
        except SQLAlchemyError:
            return None
    return target


def _extract_sqlite_static_pool(target: Any) -> StaticPool | None:
    if isinstance(target, StaticPool):
        dialect = getattr(target, "_dialect", None)
        if dialect is None:
            return target
        return target if _is_async_sqlite_static_pool(target) else None
    bind = _resolve_bind(target)
    sync_engine = getattr(bind, "sync_engine", None)
    if sync_engine is None and bind is not None:
        engine = getattr(bind, "engine", None)
        sync_engine = getattr(engine, "sync_engine", None) or engine
    dialect = getattr(sync_engine, "dialect", None)
    pool = getattr(sync_engine, "pool", None)
    if (
        getattr(dialect, "name", None) == "sqlite"
        and getattr(dialect, "is_async", False)
        and isinstance(pool, StaticPool)
    ):
        return pool
    return None


def _session_pool_fairies(target: Any, pool: StaticPool) -> set[Any]:
    sync_session = getattr(target, "sync_session", None)
    if sync_session is None:
        return set()
    fairies: set[Any] = set()
    tx = getattr(sync_session, "_transaction", None)
    while tx is not None:
        connections = getattr(tx, "_connections", None)
        if isinstance(connections, dict):
            for entry in connections.values():
                conn = entry[0] if isinstance(entry, tuple) and entry else None
                fairy = getattr(conn, "_dbapi_connection", None)
                if _is_live_fairy(fairy) and getattr(fairy, "_pool", None) is pool:
                    fairies.add(fairy)
        tx = getattr(tx, "_parent", None)
    bind = getattr(sync_session, "bind", None)
    if bind is not None:
        fairy = getattr(bind, "_dbapi_connection", None)
        if _is_live_fairy(fairy) and getattr(fairy, "_pool", None) is pool:
            fairies.add(fairy)
    return fairies


def sqlite_static_pool_active_checkouts(target: Any) -> int:
    """Return active physical-connection checkouts on an async SQLite StaticPool."""
    pool = _extract_sqlite_static_pool(target)
    if pool is None:
        return 0
    ownership = _SQLITE_STATIC_POOL_OWNERSHIP.get(pool)
    return ownership.active_checkouts if ownership is not None else 0


def sqlite_static_pool_session_checkouts(target: Any) -> int:
    """Return active physical-connection checkouts held by ``target`` on its async SQLite StaticPool."""
    pool = _extract_sqlite_static_pool(target)
    if pool is None:
        return 0
    return len(_session_pool_fairies(target, pool))


def sqlite_static_pool_lock(target: Any) -> _StaticPoolScope:
    """Serialize sessions sharing one SQLite StaticPool from checkout through teardown.

    SQLite StaticPool shares a single DBAPI connection across every session, so
    uncoordinated sessions can read each other's uncommitted writes or commit
    another session's transaction during teardown. No-op for PostgreSQL and
    independent-connection SQLite pools (including file-backed WAL).
    """
    return _StaticPoolScope(target)


def get_database_url() -> str:
    """
    Get database URL from settings.

    Returns:
        Database URL
    """
    return str(settings.DATABASE_URL)


def create_engine(
    database_url: str | None = None,
    pool_size: int = 20,
    max_overflow: int = 10,
    pool_timeout: int = 30,
    echo: bool = False,
    echo_pool: bool = False,
    use_null_pool: bool = False,
) -> AsyncEngine:
    """
    Create async database engine.

    Args:
        database_url: Database URL (uses settings if not provided)
        pool_size: Connection pool size
        max_overflow: Maximum overflow connections
        pool_timeout: Pool timeout in seconds
        echo: Echo SQL statements
        echo_pool: Echo pool events
        use_null_pool: Use NullPool instead of QueuePool

    Returns:
        Async engine
    """
    if not database_url:
        database_url = get_database_url()

    # Configure pool class
    # For async engines, use AsyncAdaptedQueuePool (default) or NullPool
    poolclass = NullPool if use_null_pool else AsyncAdaptedQueuePool

    engine_kwargs: dict[str, Any] = {
        "echo": echo,
        "echo_pool": echo_pool,
        "poolclass": poolclass,
    }
    if not use_null_pool:
        engine_kwargs["pool_size"] = pool_size
        engine_kwargs["max_overflow"] = max_overflow
        engine_kwargs["pool_timeout"] = pool_timeout
        engine_kwargs["pool_pre_ping"] = True
        engine_kwargs["pool_recycle"] = 3600

    engine = create_async_engine(database_url, **engine_kwargs)

    if echo_pool:

        @event.listens_for(engine.sync_engine, "connect")
        def receive_connect(dbapi_conn: Any, connection_record: Any) -> None:
            logger.debug("pool_connect", connection_record=str(connection_record))

        @event.listens_for(engine.sync_engine, "checkout")
        def receive_checkout(
            dbapi_conn: Any,
            connection_record: Any,
            connection_proxy: Any,
        ) -> None:
            logger.debug("pool_checkout", connection_record=str(connection_record))

    return engine


async def init_db(database_url: str | None = None, **engine_kwargs: Any) -> None:
    """
    Initialize database connection.

    Args:
        database_url: Database URL
        **engine_kwargs: Additional engine arguments
    """
    global _engine, _async_session_factory

    if _engine is not None:
        logger.warning("database_already_initialized")
        return

    logger.info("initializing_database_connection")

    # Use NullPool for SQLite (QueuePool is incompatible with aiosqlite)
    url = database_url or get_database_url()
    if "sqlite" in url:
        engine_kwargs.setdefault("use_null_pool", True)

    _engine = create_engine(database_url, **engine_kwargs)

    _async_session_factory = async_sessionmaker(
        _engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )

    # Test connection
    try:
        async with _engine.begin() as conn:
            await conn.execute(text("SELECT 1"))
        logger.info("database_connection_successful")
    except Exception as e:
        logger.error("database_connection_failed", error=str(e))
        await close_db()
        raise

    try:
        _init_maintenance_engine(url, engine_kwargs)
    except RuntimeError:
        await close_db()
        raise


def _init_maintenance_engine(database_url: str, engine_kwargs: dict[str, Any]) -> None:
    global _maintenance_engine, _maintenance_session_factory

    maintenance_url = settings.MAINTENANCE_DATABASE_URL
    if not maintenance_url:
        if "sqlite" in database_url:
            return
        raise RuntimeError(
            "MAINTENANCE_DATABASE_URL is required with a PostgreSQL database: "
            "the application role sees no rows without a tenant context, so the "
            "cross-tenant jobs cannot fall back to it."
        )
    _maintenance_engine = create_engine(
        maintenance_url, **{**engine_kwargs, "pool_size": 2, "max_overflow": 2}
    )
    _maintenance_session_factory = async_sessionmaker(
        _maintenance_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )


async def close_db() -> None:
    """Close database connections."""
    global _engine, _async_session_factory
    global _maintenance_engine, _maintenance_session_factory

    if _maintenance_engine is not None:
        await _maintenance_engine.dispose()
        _maintenance_engine = None
        _maintenance_session_factory = None
    if _engine is not None:
        logger.info("closing_database_connections")
        await _engine.dispose()
        _engine = None
        _async_session_factory = None


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """
    Get async session factory.

    Returns:
        Session factory

    Raises:
        RuntimeError: If database not initialized
    """
    if _async_session_factory is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return _async_session_factory


def get_maintenance_session_factory() -> async_sessionmaker[AsyncSession]:
    """Session factory for the cross-tenant jobs (outbox relay, warm-up, purge).

    Connects as the maintenance role, whose per-table policies admit exactly
    those reads. SQLite has no roles, so there the application factory serves;
    ``init_db`` refuses to start against PostgreSQL without the URL.
    """
    if _maintenance_session_factory is not None:
        return _maintenance_session_factory
    return get_session_factory()


@asynccontextmanager
async def tenant_session(
    factory: Callable[[], AsyncSession], organization_id: str | uuid.UUID | None
) -> AsyncIterator[AsyncSession]:
    """Open a session whose every transaction is scoped to one organization.

    The setting is applied after each ``BEGIN`` and is transaction-local, so a
    commit mid-session cannot drop the tenant and the pooled connection carries
    nothing into its next borrower. ``None`` sets nothing: the row policies then
    admit no rows, which is the fail-closed answer for a missing tenant.
    """
    session_cm = factory()
    lock_target = (
        session_cm if _extract_sqlite_static_pool(session_cm) is not None else factory
    )
    async with sqlite_static_pool_lock(lock_target), session_cm as session:
        if organization_id is not None:
            scope_to_organization(session, organization_id)
        yield session


def scope_to_organization(
    session: AsyncSession, organization_id: str | uuid.UUID
) -> None:
    """Apply the tenant after every later ``BEGIN`` of an existing session."""
    event.listen(session.sync_session, "after_begin", _scope_to(str(organization_id)))


def _scope_to(organization_id: str) -> Callable[[Any, Any, Any], None]:
    def apply(_session: Any, _transaction: Any, connection: Any) -> None:
        if connection.dialect.name == "postgresql":
            connection.execute(
                text("SELECT set_config('app.current_org_id', :organization_id, true)"),
                {"organization_id": organization_id},
            )

    return apply


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Get database session.

    Yields:
        Database session
    """
    session_factory = get_session_factory()
    session_cm = session_factory()
    lock_target = (
        session_cm
        if _extract_sqlite_static_pool(session_cm) is not None
        else session_factory
    )

    async with sqlite_static_pool_lock(lock_target), session_cm as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# scope="function" runs get_session's commit before the response is sent: the
# default request scope commits in teardown, after the client already has its 2xx,
# and a failed commit would have nothing left to turn into an error.
SessionDep = Depends(get_session, scope="function")


__all__ = [
    "SessionDep",
    "close_db",
    "get_maintenance_session_factory",
    "get_session",
    "get_session_factory",
    "init_db",
    "scope_to_organization",
    "sqlite_static_pool_active_checkouts",
    "sqlite_static_pool_lock",
    "sqlite_static_pool_session_checkouts",
    "tenant_session",
]
