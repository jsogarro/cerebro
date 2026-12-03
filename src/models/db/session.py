"""
Database session management.

Provides utilities for managing database connections and sessions.
"""

import asyncio
import uuid
import weakref
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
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


class _StaticPoolOwnership:
    """Exclusive per-task ownership over a shared async SQLite StaticPool connection.

    Serializes both explicit session scopes (``sqlite_static_pool_lock``) and raw
    pool checkouts (``StaticPool._do_get`` / ``_do_return_conn``) through one
    reentrant-per-task lock so concurrent tasks never interleave transactions on
    the single physical SQLite connection.
    """

    def __init__(self) -> None:
        self._owner_task: asyncio.Task[Any] | None = None
        self._scope_depth = 0
        self._checkout_count = 0
        self._live_fairies: list[weakref.ref[Any]] = []
        self._waiters: deque[asyncio.Future[None]] = deque()

    @property
    def active_checkouts(self) -> int:
        return self._checkout_count

    def _wake_next(self) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)
                return

    def _prune_dead_owner(self) -> None:
        if self._owner_task is not None and self._owner_task.done():
            self._owner_task = None
            self._scope_depth = 0
            self._checkout_count = 0
            self._live_fairies.clear()

    def _release_if_idle(self) -> None:
        if self._scope_depth == 0 and self._checkout_count == 0:
            self._owner_task = None
            self._wake_next()

    async def _wait_for_ownership(self, task: asyncio.Task[Any]) -> None:
        self._prune_dead_owner()
        while self._owner_task is not None and self._owner_task is not task:
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._waiters.append(fut)
            try:
                await fut
            except BaseException:
                if fut in self._waiters:
                    self._waiters.remove(fut)
                elif fut.done() and not fut.cancelled():
                    self._wake_next()
                raise
            self._prune_dead_owner()
        self._owner_task = task

    @asynccontextmanager
    async def acquire_scope(self) -> AsyncIterator[None]:
        task = _current_task()
        if task is None:
            yield
            return
        self._prune_dead_owner()
        if self._owner_task is not None and self._owner_task is not task:
            await self._wait_for_ownership(task)
        else:
            self._owner_task = task
        self._scope_depth += 1
        try:
            yield
        finally:
            self._scope_depth = max(0, self._scope_depth - 1)
            self._release_if_idle()

    def acquire_checkout(self) -> bool:
        task = _current_task()
        if task is None:
            return False
        self._prune_dead_owner()
        if self._owner_task is not None and self._owner_task is not task:
            await_only(self._wait_for_ownership(task))
        else:
            self._owner_task = task
        self._checkout_count += 1
        return True

    def record_initial_checkout(self) -> None:
        task = _current_task()
        if task is None:
            return
        if self._owner_task is None or self._owner_task is task:
            self._owner_task = task
            self._checkout_count += 1

    def record_fairy(self, fairy: Any) -> None:
        self._live_fairies.append(weakref.ref(fairy))

    def release_checkout(self, record: Any | None = None) -> None:
        if self._checkout_count > 0:
            self._checkout_count -= 1
        self._live_fairies = [
            ref
            for ref in self._live_fairies
            if (fairy := ref()) is not None and getattr(fairy, "_counter", 0) > 0
        ]
        if self._checkout_count > 0 and record is not None and self._live_fairies:
            record.fairy_ref = self._live_fairies[-1]
        self._release_if_idle()


_SQLITE_STATIC_POOL_OWNERSHIP: WeakKeyDictionary[StaticPool, _StaticPoolOwnership] = (
    WeakKeyDictionary()
)


def _install_sqlite_static_pool_ownership(
    pool: StaticPool, *, inside_first_connect: bool = False
) -> _StaticPoolOwnership:
    existing = _SQLITE_STATIC_POOL_OWNERSHIP.get(pool)
    if existing is not None:
        return existing
    ownership = _StaticPoolOwnership()
    _SQLITE_STATIC_POOL_OWNERSHIP[pool] = ownership

    orig_do_get = pool._do_get
    orig_do_return_conn = pool._do_return_conn

    def _exclusive_do_get() -> Any:
        acquired = ownership.acquire_checkout()
        try:
            return orig_do_get()
        except BaseException:
            if acquired:
                ownership.release_checkout()
            raise

    def _exclusive_do_return_conn(record: Any) -> None:
        try:
            orig_do_return_conn(record)
        finally:
            ownership.release_checkout(record)

    def _on_checkout(_dbapi_conn: Any, _conn_rec: Any, fairy: Any) -> None:
        ownership.record_fairy(fairy)

    pool._do_get = _exclusive_do_get  # type: ignore[method-assign]
    pool._do_return_conn = _exclusive_do_return_conn  # type: ignore[method-assign]
    event.listen(pool, "checkout", _on_checkout)
    if inside_first_connect:
        ownership.record_initial_checkout()
    return ownership


@event.listens_for(StaticPool, "first_connect")
def _on_sqlite_static_pool_first_connect(_dbapi_conn: Any, conn_rec: Any) -> None:
    pool = getattr(conn_rec, "_ConnectionRecord__pool", None)
    if not isinstance(pool, StaticPool):
        return
    dialect = getattr(pool, "_dialect", None)
    if getattr(dialect, "name", None) != "sqlite" or not getattr(
        dialect, "is_async", False
    ):
        return
    _install_sqlite_static_pool_ownership(pool, inside_first_connect=True)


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
        return (
            target
            if getattr(dialect, "name", None) == "sqlite"
            and getattr(dialect, "is_async", False)
            else None
        )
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


def sqlite_static_pool_active_checkouts(target: Any) -> int:
    """Return active physical-connection checkouts on an async SQLite StaticPool."""
    pool = _extract_sqlite_static_pool(target)
    if pool is None:
        return 0
    ownership = _SQLITE_STATIC_POOL_OWNERSHIP.get(pool)
    return ownership.active_checkouts if ownership is not None else 0


@asynccontextmanager
async def sqlite_static_pool_lock(target: Any) -> AsyncIterator[None]:
    """Serialize sessions sharing one SQLite StaticPool from checkout through teardown.

    SQLite StaticPool shares a single DBAPI connection across every session, so
    uncoordinated sessions can read each other's uncommitted writes or commit
    another session's transaction during teardown. No-op for PostgreSQL and
    independent-connection SQLite pools (including file-backed WAL).
    """
    pool = _extract_sqlite_static_pool(target)
    if pool is None:
        yield
        return
    ownership = _install_sqlite_static_pool_ownership(pool)
    async with ownership.acquire_scope():
        yield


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
    async with sqlite_static_pool_lock(factory), factory() as session:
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

    async with sqlite_static_pool_lock(session_factory), session_factory() as session:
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
    "tenant_session",
]
