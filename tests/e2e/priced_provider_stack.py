"""Minimal real-FastAPI SQLite server with a positive-priced recording provider.

Started only by Playwright's form-to-priced-provider test so browser form
initialization, validation, and JSON serialization execute directly against
``src.api.main:app``, ``WorkflowLaunchService``, ``BudgetLedger``, and a
positive-priced provider without fabricating HTTP responses.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import Mock

# Configure isolated test-only settings before importing src.api.main.
_TMP_DIR = Path(tempfile.mkdtemp(prefix="cerebro-priced-stack-"))
_SNAPSHOT_DIR = _TMP_DIR / "snapshots"
_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault(
    "SECRET_KEY", "priced-stack-secret-key-32-bytes-minimum-test-only"
)
os.environ.setdefault(
    "JWT_SECRET_KEY", "priced-stack-jwt-secret-key-32-bytes-test-only-01"
)
os.environ["CEREBRO_DISABLE_DOTENV"] = "true"
os.environ.setdefault("DEEPSEEK_ENABLED", "true")
os.environ["ENABLE_RATE_LIMITING"] = "false"
os.environ["EVALUATION_DISPATCH_ENABLED"] = "false"
os.environ["LANGFUSE_ENABLED"] = "false"
os.environ["SOURCE_SNAPSHOT_DIR"] = str(_SNAPSHOT_DIR)
os.environ["MCP_TOOL_PATH_ENABLED"] = "true"

import uvicorn  # noqa: E402
from fastapi import Request, Response  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from sqlalchemy import update  # noqa: E402
from sqlalchemy.ext.asyncio import (  # noqa: E402
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.agents import llm_worker_base  # noqa: E402
from src.ai_brain.integration.masr_supervisor_bridge import (  # noqa: E402
    MASRSupervisorBridge,
)
from src.ai_brain.providers.base_provider import ModelRequest, ModelResponse  # noqa: E402
from src.ai_brain.router.execution_plan_compiler import (  # noqa: E402
    ExecutionPlanCompiler,
)
from src.ai_brain.router.factory import settings_to_router_config  # noqa: E402
from src.ai_brain.router.masr import MASRouter  # noqa: E402
from src.api.main import app  # noqa: E402
from src.api.middleware.idempotency import (  # noqa: E402
    IdempotencyMiddleware,
    InMemoryIdempotencyStore,
)
from src.api.routes import workflows  # noqa: E402
from src.api.services import component_catalog  # noqa: E402
from src.api.services.direct_execution_service import (  # noqa: E402
    DirectExecutionService,
)
from src.api.services.execution_authority_resolver import (  # noqa: E402
    PersistedExecutionAuthorityResolver,
)
from src.api.services.workflow_catalog import (  # noqa: E402
    ExecutableWorkflowCatalog,
    default_workflow_entries,
)
from src.api.services.workflow_launch_service import (  # noqa: E402
    WorkflowLaunchService,
)
from src.auth.models import TokenPayload  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.kernel.component_keys import AGENT_KEYS  # noqa: E402
from src.middleware.auth_middleware import get_jwt_service  # noqa: E402
from src.models.db.artifact import AgentArtifact  # noqa: E402
from src.models.db.base import Base  # noqa: E402
from src.models.db.capability import AgentCapabilityGrant  # noqa: E402
from src.models.db.claim_support import AgentClaimSupport  # noqa: E402
from src.models.db.evaluation_result import AgentEvaluationResult  # noqa: E402
from src.models.db.evidence import AgentEvidence  # noqa: E402
from src.models.db.execution_authority import AgentExecutionAuthority  # noqa: E402
from src.models.db.model_call_reservation import ModelCallReservation  # noqa: E402
from src.models.db.research_project import (  # noqa: E402
    ResearchProject as DBResearchProject,
)
from src.models.db.research_result import ResearchResult  # noqa: E402
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot  # noqa: E402
from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox  # noqa: E402
from src.models.db.run_lifecycle import (  # noqa: E402
    AgentRun,
    AgentRunTask,
    AgentTaskAttempt,
)
from src.models.db.session import get_session  # noqa: E402
from src.models.db.tool_invocation import AgentToolInvocation  # noqa: E402
from src.models.db.workflow_checkpoint import WorkflowCheckpoint  # noqa: E402
from tests.e2e.fixture_workbench import (  # noqa: E402
    FixtureDeepSeekProvider,
    install_fixture_workbench_adapters,
)

_ORG_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
_USER_ID = "11111111-1111-1111-1111-111111111111"

_TABLES = [
    DBResearchProject.__table__,
    ResearchResult.__table__,
    WorkflowCheckpoint.__table__,
    AgentExecutionAuthority.__table__,
    AgentRun.__table__,
    AgentRunTask.__table__,
    AgentTaskAttempt.__table__,
    AgentRunConfigSnapshot.__table__,
    AgentRunEvent.__table__,
    AgentRunEventOutbox.__table__,
    AgentCapabilityGrant.__table__,
    AgentToolInvocation.__table__,
    AgentArtifact.__table__,
    AgentEvidence.__table__,
    AgentClaimSupport.__table__,
    AgentEvaluationResult.__table__,
    ModelCallReservation.__table__,
]

_RECORDED_CALLS: list[dict[str, Any]] = []


class _PositivePricedRecordingProvider(FixtureDeepSeekProvider):
    def _get_model_cost_legacy(self, model_name: str) -> float:
        del model_name
        return 0.005

    async def generate(
        self, request: ModelRequest, model_name: str | None = None
    ) -> ModelResponse:
        _RECORDED_CALLS.append(
            {
                "provider": self.provider_name,
                "model": model_name or "deepseek-v3",
            }
        )
        resp = await super().generate(request, model_name=model_name)
        resp.cost_estimate = 0.005
        return resp


class _SqliteJournaledExecutionService(DirectExecutionService):
    """Assign a SQLite lease on admission so ModelCallReservationRepository journals calls."""

    async def _admit_run_in_session(
        self,
        session: AsyncSession,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        (
            fencing_token,
            capability_grants,
            pinned_versions,
        ) = await super()._admit_run_in_session(session, *args, **kwargs)
        if fencing_token is None:
            queued_run = kwargs["queued_run"]
            fencing_token = 1
            await session.execute(
                update(AgentRun)
                .where(AgentRun.run_id == queued_run.run_id)
                .values(
                    owner_instance_id=self.owner_instance_id,
                    lease_expires_at=datetime.now(UTC)
                    + timedelta(seconds=self.lease_ttl_seconds),
                    fencing_token=fencing_token,
                )
            )
        return fencing_token, capability_grants, pinned_versions


class _TestAuditLogger:
    async def log_event(self, **_kwargs: Any) -> str:
        return "audit-ok"

    async def flush_buffer(self) -> None:
        return None


class _StaticTestJWT:
    async def validate_token(self, token: str) -> TokenPayload:
        del token
        now = datetime.now(UTC)
        return TokenPayload(
            sub=_USER_ID,
            email="priced-test@example.com",
            organization_id=_ORG_ID,
            jti="priced-test-jti",
            iat=now,
            exp=now + timedelta(minutes=15),
        )


@app.middleware("http")
async def _test_recorded_calls_middleware(
    request: Request, call_next: Callable[[Request], Any]
) -> Response:
    if request.method == "GET" and request.url.path == "/_test/recorded-calls":
        return JSONResponse(
            {"count": len(_RECORDED_CALLS), "calls": list(_RECORDED_CALLS)}
        )
    response: Response = await call_next(request)
    return response


async def _configure_stack() -> tuple[AsyncEngine, DirectExecutionService]:
    install_fixture_workbench_adapters()
    component_catalog._PROVIDER_COMPONENTS["deepseek"] = (
        _PositivePricedRecordingProvider
    )
    component_catalog.get_default_component_registry.cache_clear()
    llm_worker_base._PLAN_ROUTERS.clear()

    ceiling = Decimal(os.environ.get("PRICED_WORKFLOW_CEILING", "0.124999999999999999"))
    (base_entry,) = default_workflow_entries()
    fractional_entry = base_entry.model_copy(
        update={
            "budget_ceiling": base_entry.budget_ceiling.model_copy(
                update={"max_cost_usd": ceiling}
            )
        }
    )
    catalog = ExecutableWorkflowCatalog(
        [fractional_entry], registered_workers=tuple(AGENT_KEYS)
    )
    workflows.get_workflow_catalog = lambda: catalog  # type: ignore[assignment]

    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{_TMP_DIR / 'priced_stack.db'}"
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=_TABLES)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    registry = component_catalog.build_application_component_registry()
    bridge = MASRSupervisorBridge(
        component_registry=registry,
        session_factory=factory,
    )
    resolver = PersistedExecutionAuthorityResolver(session_factory=factory)
    router = MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=False)
    )
    exec_service = _SqliteJournaledExecutionService(
        masr_router=router,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=factory,
        component_registry=registry,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    launch_service = WorkflowLaunchService(
        catalog,
        execution_service=exec_service,
        session_factory=factory,
    )

    async def session_override() -> AsyncIterator[AsyncSession]:
        async with factory() as db:
            yield db

    app.state.audit_logger = _TestAuditLogger()
    app.state.direct_execution_service = exec_service
    app.state.workflow_launch_service = launch_service
    app.dependency_overrides[get_jwt_service] = _StaticTestJWT
    app.dependency_overrides[get_session] = session_override

    if app.middleware_stack is None:
        app.middleware_stack = app.build_middleware_stack()
    node: Any = app.middleware_stack
    while node is not None:
        if isinstance(node, IdempotencyMiddleware):
            node.store = InMemoryIdempotencyStore()
        node = getattr(node, "app", None)

    return engine, exec_service


async def _serve(port: int) -> None:
    engine, exec_service = await _configure_stack()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        lifespan="off",
        log_level="warning",
    )
    server = uvicorn.Server(config)
    try:
        await server.serve()
    finally:
        await exec_service.close()
        await engine.dispose()
        shutil.rmtree(_TMP_DIR, ignore_errors=True)


def main() -> None:
    port = int(os.environ.get("PRICED_STACK_PORT", "18123"))
    asyncio.run(_serve(port))


if __name__ == "__main__":
    main()
