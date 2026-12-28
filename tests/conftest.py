"""
Pytest configuration and fixtures for Research Platform tests.
"""

import asyncio
import ipaddress
import os
import socket
import sys
from collections.abc import AsyncGenerator, Generator
from functools import wraps
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

os.environ["CEREBRO_DISABLE_DOTENV"] = "true"
os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["REDIS_URL"] = "redis://localhost:6379/15"
os.environ["SECRET_KEY"] = "test-secret-key-that-is-at-least-32-characters-long"
os.environ["ENABLE_RATE_LIMITING"] = "false"

# CEREBRO_DISABLE_DOTENV stops .env loading, not keys a developer's shell exports;
# those would route unit tests to live providers. Live evals opt back in.
if os.environ.get("ENABLE_LIVE_EVAL") != "1":
    for _provider_env in (
        "OPENROUTER_API_KEY",
        "OPENROUTER_ENABLED",
        "OPEN_ROUTER_API_BASE",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ):
        os.environ.pop(_provider_env, None)


class _SuccessfulDurableAuditLogger:
    """In-memory durable double for clients that bypass application lifespan."""

    def __init__(self) -> None:
        self.pending_events: list[dict[str, Any]] = []
        self.persisted_events: list[dict[str, Any]] = []

    async def log_event(self, **event: Any) -> str:
        """Buffer an event and return a deterministic test identifier."""
        self.pending_events.append(event)
        return (
            f"test-audit-event-{len(self.persisted_events) + len(self.pending_events)}"
        )

    async def flush_buffer(self) -> None:
        """Model a successful durable flush for the mounted middleware."""
        self.persisted_events.extend(self.pending_events)
        self.pending_events.clear()


_SANDBOX_MARKER = "requires_linux_sandbox"
_skipped_sandbox_tests: list[str] = []


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.skipped and _SANDBOX_MARKER in report.keywords:
        _skipped_sandbox_tests.append(report.nodeid)


# A module skipped at collection (importorskip, allow_module_level) never runs,
# so its tests carry no marker for the check above. The required Linux job
# names its modules here; any listed module that is skipped or never collected
# fails the session. Unset, the guard is inert.
_REQUIRED_ENV = "CEREBRO_REQUIRED_LINUX_MODULES"
_collected_modules: set[str] = set()
_skipped_modules: list[str] = []


def _required_modules() -> set[str]:
    raw = os.environ.get(_REQUIRED_ENV, "")
    return {m.strip() for m in raw.split(",") if m.strip()}


def pytest_collectreport(report: pytest.CollectReport) -> None:
    if report.nodeid not in _required_modules():
        return
    if report.skipped:
        _skipped_modules.append(report.nodeid)
    else:
        _collected_modules.add(report.nodeid)


def _missing_modules() -> list[str]:
    return sorted(_required_modules() - _collected_modules - set(_skipped_modules))


def _guard_tripped() -> bool:
    marked = bool(os.environ.get("CI") and _skipped_sandbox_tests)
    return marked or bool(_skipped_modules) or bool(_missing_modules())


def pytest_sessionfinish(session: pytest.Session) -> None:
    """In CI a skipped Linux-only control test is a vacuous control: fail."""
    if _guard_tripped():
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if _guard_tripped():
        terminalreporter.section(
            "required Linux sandbox controls did not run", red=True
        )
        for nodeid in _skipped_sandbox_tests:
            terminalreporter.line(f"skipped test: {nodeid}")
        for nodeid in _skipped_modules:
            terminalreporter.line(f"skipped module: {nodeid}")
        for nodeid in _missing_modules():
            terminalreporter.line(f"not collected: {nodeid}")


def pytest_configure(config: pytest.Config) -> None:
    from src.evals import datasets

    original = datasets.load_split

    @wraps(original)
    def guarded(*args: Any, **kwargs: Any) -> datasets.VerifiedDataset:
        if kwargs.get("allow_sealed"):
            pytest.fail("default tests may not read a sealed split")
        return original(*args, **kwargs)

    # Install before collection so direct imports get the same custody guard.
    patch = pytest.MonkeyPatch()
    patch.setattr(datasets, "load_split", guarded)
    config.add_cleanup(patch.undo)


@pytest.fixture(autouse=True)
def clear_plan_router_cache() -> Generator[None, None, None]:
    """Plan-route routers are cached per process; tests patch ModelRouter."""
    yield
    module = sys.modules.get("src.agents.llm_worker_base")
    if module is not None:
        module._PLAN_ROUTERS.clear()


@pytest.fixture
def _isolated_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture(autouse=True)
def install_test_audit_logger() -> Generator[None, None, None]:
    """Provide audit state for raw ASGI clients without weakening production.

    FastAPI's lifespan installs the production logger, but many test clients
    intentionally bypass lifespan. Install a fresh successful double for each
    test so those clients exercise the real audit middleware. Tests covering
    missing or failing audit stores can replace or remove ``app.state`` during
    the test; the previous state is restored during fixture teardown.
    """
    from src.api.main import app

    missing = object()
    previous = getattr(app.state, "audit_logger", missing)
    app.state.audit_logger = _SuccessfulDurableAuditLogger()
    try:
        yield
    finally:
        if previous is missing:
            if hasattr(app.state, "audit_logger"):
                delattr(app.state, "audit_logger")
        else:
            app.state.audit_logger = previous


_NETWORK_ALLOWED_MARKERS = {"live_eval", "integration", "e2e"}
_NETWORK_ALLOWED_DIRS = {"integration", "e2e"}


def _is_loopback(host: Any) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def block_external_sockets(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[list[str], None, None]:
    """Fail unit tests that open a non-loopback socket.

    Integration/e2e directories and tests marked live_eval/integration/e2e use
    real services and are exempt. Unix-domain sockets are always allowed.
    Attempts are also recorded and fail the test at teardown, because code under
    test often swallows the connect error.
    """
    violations: list[str] = []
    path_parts = set(request.path.parts)
    if _NETWORK_ALLOWED_DIRS & path_parts or any(
        request.node.get_closest_marker(m) for m in _NETWORK_ALLOWED_MARKERS
    ):
        yield violations
        return
    real_connect = socket.socket.connect

    def guarded_connect(self: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and not _is_loopback(address[0]):
            violations.append(
                f"unit test opened a non-loopback socket to {address[0]!r}; "
                "mock the call or mark the test live_eval"
            )
            raise OSError(violations[-1])
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    yield violations
    assert not violations, violations


@pytest.fixture(scope="session")
def event_loop() -> Generator:
    """Create an instance of the default event loop for the test session."""
    policy = asyncio.get_event_loop_policy()
    loop = policy.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def async_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> AsyncGenerator[AsyncClient, None]:
    """Create an async HTTP client for testing FastAPI endpoints.

    ASGITransport does not fire FastAPI's lifespan startup/shutdown hooks,
    so the production init_db() that normally runs on app boot never runs
    during tests. We explicitly initialize the test DB and create the
    schema here, mirroring the pattern in test_e2e_research_flow.py's
    `client` fixture but reusable across all conftest consumers.
    """
    from httpx import ASGITransport

    from src.core import config as config_mod
    from src.models.db import session as db_session_mod
    from src.models.db.base import Base
    from src.models.db.session import close_db, init_db

    test_db_file = tmp_path / "async_client.db"
    test_db_url = URL.create(
        "sqlite+aiosqlite", database=str(test_db_file)
    ).render_as_string(hide_password=False)

    await close_db()
    monkeypatch.setenv("DATABASE_URL", test_db_url)
    monkeypatch.setattr(config_mod.settings, "DATABASE_URL", test_db_url)

    try:
        await init_db(database_url=test_db_url)

        # Register the SQLite-compatible DB models. Other tables (e.g. mfa_settings,
        # which uses a Postgres-only ARRAY column) are intentionally excluded from
        # test schema creation since SQLite cannot compile them.
        from src.models.db.research_project import ResearchProject as DBProject
        from src.models.db.research_result import ResearchResult
        from src.models.db.workflow_checkpoint import WorkflowCheckpoint

        sqlite_compatible_tables = [
            Base.metadata.tables[t.__tablename__]
            for t in [DBProject, ResearchResult, WorkflowCheckpoint]
            if t.__tablename__ in Base.metadata.tables
        ]
        if db_session_mod._engine is not None and sqlite_compatible_tables:
            async with db_session_mod._engine.begin() as conn:
                await conn.run_sync(
                    Base.metadata.create_all, tables=sqlite_compatible_tables
                )

        from src.api.main import app

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        await close_db()


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Create a test database session."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
        future=True,
    )

    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    import src.models.db.research_project
    import src.models.db.research_result
    import src.models.db.workflow_checkpoint  # noqa: F401
    from src.models.db.base import Base

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Provide session
    async with async_session() as session:
        yield session

    # Cleanup
    await engine.dispose()


@pytest.fixture
def mock_gemini_client(mocker):
    """Mock Gemini API client for testing."""
    mock_client = mocker.Mock()
    mock_client.generate_content.return_value = mocker.Mock(
        text="Mocked Gemini response"
    )
    return mock_client


@pytest.fixture
def mock_temporal_client(mocker):
    """Mock Temporal client for testing."""
    mock_client = mocker.AsyncMock()
    mock_client.start_workflow.return_value = mocker.Mock(
        id="test-workflow-id",
        run_id="test-run-id",
    )
    return mock_client


@pytest.fixture
def sample_research_query():
    """Provide a sample research query for testing."""
    return {
        "text": "What are the implications of artificial general intelligence on society?",
        "domains": ["AI", "Ethics", "Sociology"],
        "depth_level": "comprehensive",
    }


@pytest.fixture
def sample_research_project():
    """Provide a sample research project for testing."""
    return {
        "id": "550e8400-e29b-41d4-a716-446655440000",
        "title": "AGI and Society Research",
        "user_id": "test-user-123",
        "status": "pending",
        "query": {
            "text": "What are the implications of artificial general intelligence on society?",
            "domains": ["AI", "Ethics", "Sociology"],
            "depth_level": "comprehensive",
        },
    }
