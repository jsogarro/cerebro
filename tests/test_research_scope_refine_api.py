"""Mounted-app and CLI tests for POST /api/v1/research/projects/{project_id}/refine (G27)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import httpx
import pytest
import pytest_asyncio
from click.testing import CliRunner
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.api.services.direct_execution_service import DirectExecutionService
from src.auth.models import TokenPayload
from src.cli.client import ResearchAPIClient
from src.cli.config import CLIConfig
from src.cli.main import cli
from src.core.contracts.states import RunStatus
from src.middleware.auth_middleware import get_jwt_service
from src.models.db.base import Base
from src.models.db.research_project import ProjectStatus
from src.models.db.research_project import ResearchProject as DBResearchProject
from src.models.db.research_result import ResearchResult
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.session import get_session
from src.models.db.workflow_checkpoint import WorkflowCheckpoint

ORG_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
ORG_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
USER_A1 = "11111111-1111-1111-1111-111111111111"
USER_A2 = "11111111-1111-1111-1111-111111111112"
USER_B1 = "22222222-2222-2222-2222-222222222221"

_TABLES = [
    DBResearchProject.__table__,
    ResearchResult.__table__,
    WorkflowCheckpoint.__table__,
    AgentRun.__table__,
    AgentRunTask.__table__,
    AgentTaskAttempt.__table__,
]


class _ScopedJWT:
    """Bearer token formatted as ``<org_id>|<user_id>``."""

    async def validate_token(self, token: str) -> TokenPayload:
        org_id, user_id = token.split("|", 1)
        now = datetime.now(UTC)
        return TokenPayload(
            sub=user_id,
            email=f"{user_id}@example.com",
            organization_id=org_id,
            jti="j",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


def _auth(org_id: str, user_id: str = USER_A1) -> dict[str, str]:
    return {"Authorization": f"Bearer {org_id}|{user_id}"}


@pytest_asyncio.fixture
async def mounted_refine_app(
    tmp_path: Path,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Any]]:
    from src.api.main import app

    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'refine_api.db'}"
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=_TABLES)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    exec_service = DirectExecutionService(
        masr_router=Mock(),
        supervisor_bridge=Mock(),
        supervisor_factory=Mock(),
        session_factory=factory,
    )

    async def session_override() -> AsyncIterator[AsyncSession]:
        async with factory() as db:
            yield db

    prev_exec = getattr(app.state, "direct_execution_service", None)
    app.state.direct_execution_service = exec_service
    app.dependency_overrides[get_jwt_service] = _ScopedJWT
    app.dependency_overrides[get_session] = session_override

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client, factory, exec_service
    finally:
        app.dependency_overrides.pop(get_jwt_service, None)
        app.dependency_overrides.pop(get_session, None)
        if prev_exec is None:
            if hasattr(app.state, "direct_execution_service"):
                delattr(app.state, "direct_execution_service")
        else:
            app.state.direct_execution_service = prev_exec
        await engine.dispose()


async def _create_draft_project(
    client: httpx.AsyncClient, org_id: str = ORG_A, user_id: str = USER_A1
) -> str:
    resp = await client.post(
        "/api/v1/research/projects",
        headers=_auth(org_id, user_id),
        json={
            "title": "Scope Refine Study",
            "query": {
                "text": "How do European privacy rules affect research?",
                "domains": ["policy"],
                "depth_level": "survey",
            },
        },
    )
    assert resp.status_code == 201, resp.text
    return str(resp.json()["id"])


async def _insert_linked_run(
    factory: async_sessionmaker[AsyncSession],
    *,
    project_id: str,
    org_id: str,
    status: str,
) -> str:
    run_id = f"run-{uuid.uuid4().hex[:10]}"
    task_id = f"task-{uuid.uuid4().hex[:10]}"
    now = datetime.now(UTC)
    async with factory() as session:
        session.add(
            AgentRun(
                run_id=run_id,
                tenant_id=org_id,
                organization_id=uuid.UUID(org_id),
                workflow_definition_id="research.single-worker",
                workflow_definition_version="1",
                routing_policy_id="research.single-worker.policy",
                routing_policy_version="1",
                idempotency_key=run_id,
                requested_by=USER_A1,
                status=status,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            AgentRunTask(
                task_id=task_id,
                run_id=run_id,
                organization_id=uuid.UUID(org_id),
                task_key=task_id,
                task_type="research",
                objective="refine guard test",
                idempotency_key=task_id,
                dependency_ids=[],
                input={"project_id": project_id},
                status="running"
                if status in ("queued", "running", "cancelling")
                else "succeeded",
                created_at=now,
                updated_at=now,
            )
        )
        await session.commit()
    return run_id


@pytest.mark.asyncio
async def test_refine_persists_scope_before_responding_and_returns_on_get(
    mounted_refine_app: Any,
) -> None:
    client, factory, _exec = mounted_refine_app
    project_id = await _create_draft_project(client)

    refined = await client.post(
        f"/api/v1/research/projects/{project_id}/refine",
        headers=_auth(ORG_A, USER_A1),
        json={
            "depth_level": "exhaustive",
            "domains": ["policy", "law"],
            "languages": ["en", "de"],
            "geographic_scope": ["EU"],
            "max_sources": 25,
            "parameters": {"region": "EU"},
        },
    )
    assert refined.status_code == 200, refined.text
    body = refined.json()
    assert body["id"] == project_id
    assert body["scope"]["depth_level"] == "exhaustive"
    assert body["scope"]["domains"] == ["policy", "law"]
    assert body["scope"]["languages"] == ["en", "de"]
    assert body["scope"]["geographic_scope"] == ["EU"]
    assert body["scope"]["max_sources"] == 25
    assert body["scope"]["parameters"] == {"region": "EU"}

    # Fresh session immediately sees committed scope row.
    async with factory() as verify_session:
        row = (
            await verify_session.execute(
                select(DBResearchProject).where(
                    DBResearchProject.id == uuid.UUID(project_id)
                )
            )
        ).scalar_one()
        assert row.project_metadata["scope"]["parameters"] == {"region": "EU"}
        assert row.project_metadata["scope"]["max_sources"] == 25
        assert row.domains == ["policy", "law"]

    # Subsequent GET returns persisted scope.
    fetched = await client.get(
        f"/api/v1/research/projects/{project_id}",
        headers=_auth(ORG_A, USER_A1),
    )
    assert fetched.status_code == 200, fetched.text
    assert fetched.json()["scope"]["parameters"] == {"region": "EU"}
    assert fetched.json()["scope"]["max_sources"] == 25

    # Second partial refine merges without wiping previous fields.
    refined2 = await client.post(
        f"/api/v1/research/projects/{project_id}/refine",
        headers=_auth(ORG_A, USER_A1),
        json={"max_sources": 40, "parameters": {"timeframe": "2020-2026"}},
    )
    assert refined2.status_code == 200, refined2.text
    scope2 = refined2.json()["scope"]
    assert scope2["max_sources"] == 40
    assert scope2["geographic_scope"] == ["EU"]
    assert scope2["parameters"] == {"region": "EU", "timeframe": "2020-2026"}


@pytest.mark.asyncio
async def test_refine_enforces_tenant_and_user_isolation(
    mounted_refine_app: Any,
) -> None:
    client, _factory, _exec = mounted_refine_app
    project_id = await _create_draft_project(client, ORG_A, USER_A1)

    unknown = await client.post(
        f"/api/v1/research/projects/{uuid.uuid4()}/refine",
        headers=_auth(ORG_A, USER_A1),
        json={"max_sources": 10},
    )
    assert unknown.status_code == 404

    foreign_org = await client.post(
        f"/api/v1/research/projects/{project_id}/refine",
        headers=_auth(ORG_B, USER_B1),
        json={"max_sources": 10},
    )
    assert foreign_org.status_code == 404

    other_user = await client.post(
        f"/api/v1/research/projects/{project_id}/refine",
        headers=_auth(ORG_A, USER_A2),
        json={"max_sources": 10},
    )
    assert other_user.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "active_status",
    [
        RunStatus.CREATED.value,
        RunStatus.QUEUED.value,
        RunStatus.RUNNING.value,
        RunStatus.CANCELLING.value,
    ],
)
async def test_refine_rejects_409_when_durable_run_is_active(
    mounted_refine_app: Any,
    active_status: str,
) -> None:
    client, factory, _exec = mounted_refine_app
    project_id = await _create_draft_project(client)
    await _insert_linked_run(
        factory, project_id=project_id, org_id=ORG_A, status=active_status
    )

    resp = await client.post(
        f"/api/v1/research/projects/{project_id}/refine",
        headers=_auth(ORG_A, USER_A1),
        json={"parameters": {"region": "US"}},
    )
    assert resp.status_code == 409, resp.text

    async with factory() as verify_session:
        row = (
            await verify_session.execute(
                select(DBResearchProject).where(
                    DBResearchProject.id == uuid.UUID(project_id)
                )
            )
        ).scalar_one()
        assert "scope" not in (row.project_metadata or {})


@pytest.mark.asyncio
async def test_refine_rejects_409_when_project_in_progress_or_active_execution(
    mounted_refine_app: Any,
) -> None:
    client, factory, exec_service = mounted_refine_app
    project_id = await _create_draft_project(client)

    # Project status IN_PROGRESS -> 409
    async with factory() as session:
        row = (
            await session.execute(
                select(DBResearchProject).where(
                    DBResearchProject.id == uuid.UUID(project_id)
                )
            )
        ).scalar_one()
        row.status = ProjectStatus.IN_PROGRESS
        await session.commit()

    resp = await client.post(
        f"/api/v1/research/projects/{project_id}/refine",
        headers=_auth(ORG_A, USER_A1),
        json={"max_sources": 15},
    )
    assert resp.status_code == 409, resp.text

    # Reset DB status to DRAFT, add an in-memory running execution -> still 409
    async with factory() as session:
        row = (
            await session.execute(
                select(DBResearchProject).where(
                    DBResearchProject.id == uuid.UUID(project_id)
                )
            )
        ).scalar_one()
        row.status = ProjectStatus.DRAFT
        await session.commit()

    exec_service.active_executions["exec-active"] = SimpleNamespace(
        execution_id="exec-active",
        project_id=project_id,
        status="running",
        organization_id=ORG_A,
    )
    resp2 = await client.post(
        f"/api/v1/research/projects/{project_id}/refine",
        headers=_auth(ORG_A, USER_A1),
        json={"max_sources": 15},
    )
    assert resp2.status_code == 409, resp2.text

    # Once execution finishes and durable run is terminal -> 200 succeeds
    exec_service.active_executions.clear()
    await _insert_linked_run(
        factory, project_id=project_id, org_id=ORG_A, status=RunStatus.SUCCEEDED.value
    )
    resp3 = await client.post(
        f"/api/v1/research/projects/{project_id}/refine",
        headers=_auth(ORG_A, USER_A1),
        json={"max_sources": 15},
    )
    assert resp3.status_code == 200, resp3.text
    assert resp3.json()["scope"]["max_sources"] == 15


@pytest.mark.asyncio
async def test_cli_projects_refine_persists_region_eu_against_mounted_api(
    mounted_refine_app: Any,
) -> None:
    client, factory, _exec = mounted_refine_app
    project_id = await _create_draft_project(client)

    from src.api.main import app

    def _make_cli_client(**kwargs: Any) -> ResearchAPIClient:
        cli_client = ResearchAPIClient(**kwargs)
        cli_client.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {ORG_A}|{USER_A1}",
            },
        )
        return cli_client

    cfg = CLIConfig(
        api_url="http://test",
        auth_token=f"{ORG_A}|{USER_A1}",
        output_format="json",
        color=False,
    )
    import asyncio

    with (
        patch("src.cli.client.config", cfg),
        patch(
            "src.cli.commands.projects.ResearchAPIClient", side_effect=_make_cli_client
        ),
    ):
        result = await asyncio.to_thread(
            CliRunner().invoke,
            cli,
            [
                "-f",
                "json",
                "projects",
                "refine",
                project_id,
                "-s",
                "region=EU",
                "--max-sources",
                "25",
                "--languages",
                "en,de",
            ],
        )

    assert result.exit_code == 0, result.output
    async with factory() as verify_session:
        row = (
            await verify_session.execute(
                select(DBResearchProject).where(
                    DBResearchProject.id == uuid.UUID(project_id)
                )
            )
        ).scalar_one()
        saved_scope = row.project_metadata["scope"]
        assert saved_scope["parameters"]["region"] == "EU"
        assert saved_scope["max_sources"] == 25
        assert saved_scope["languages"] == ["en", "de"]


@pytest.mark.asyncio
async def test_refine_detects_active_run_beyond_50_newer_task_rows(
    mounted_refine_app: Any,
) -> None:
    client, factory, _exec = mounted_refine_app
    project_id = await _create_draft_project(client)

    # Older active run created earlier than 55 newer completed task rows.
    base_time = datetime.now(UTC) - timedelta(hours=2)
    old_run_id = f"old-active-{uuid.uuid4().hex[:8]}"
    done_run_id = f"newer-done-{uuid.uuid4().hex[:8]}"
    async with factory() as session:
        session.add(
            AgentRun(
                run_id=old_run_id,
                tenant_id=ORG_A,
                organization_id=uuid.UUID(ORG_A),
                workflow_definition_id="research.single-worker",
                workflow_definition_version="1",
                routing_policy_id="research.single-worker.policy",
                routing_policy_version="1",
                idempotency_key=old_run_id,
                requested_by=USER_A1,
                status=RunStatus.RUNNING.value,
                created_at=base_time,
                updated_at=base_time,
            )
        )
        session.add(
            AgentRunTask(
                task_id=f"task-old-{uuid.uuid4().hex[:8]}",
                run_id=old_run_id,
                organization_id=uuid.UUID(ORG_A),
                task_key="old-task",
                task_type="research",
                objective="older active task",
                idempotency_key=f"old-{uuid.uuid4().hex[:8]}",
                dependency_ids=[],
                input={"project_id": project_id},
                status="running",
                created_at=base_time,
                updated_at=base_time,
            )
        )
        session.add(
            AgentRun(
                run_id=done_run_id,
                tenant_id=ORG_A,
                organization_id=uuid.UUID(ORG_A),
                workflow_definition_id="research.single-worker",
                workflow_definition_version="1",
                routing_policy_id="research.single-worker.policy",
                routing_policy_version="1",
                idempotency_key=done_run_id,
                requested_by=USER_A1,
                status=RunStatus.SUCCEEDED.value,
                created_at=base_time + timedelta(minutes=1),
                updated_at=base_time + timedelta(minutes=1),
            )
        )
        for i in range(55):
            ts = base_time + timedelta(minutes=2, seconds=i)
            session.add(
                AgentRunTask(
                    task_id=f"task-done-{i}-{uuid.uuid4().hex[:6]}",
                    run_id=done_run_id,
                    organization_id=uuid.UUID(ORG_A),
                    task_key=f"done-{i}",
                    task_type="research",
                    objective="newer completed task",
                    idempotency_key=f"done-{i}-{uuid.uuid4().hex[:6]}",
                    dependency_ids=[],
                    input={"project_id": project_id},
                    status="succeeded",
                    created_at=ts,
                    updated_at=ts,
                )
            )
        await session.commit()

    resp = await client.post(
        f"/api/v1/research/projects/{project_id}/refine",
        headers=_auth(ORG_A, USER_A1),
        json={"max_sources": 12},
    )
    assert resp.status_code == 409, resp.text


@pytest.mark.asyncio
async def test_create_and_start_persists_initial_scope_for_get_and_partial_refine(
    mounted_refine_app: Any,
) -> None:
    from unittest.mock import AsyncMock

    from src.api.main import app

    client, factory, exec_service = mounted_refine_app
    initial_scope = {
        "depth_level": "exhaustive",
        "domains": ["policy"],
        "languages": ["en", "fr"],
        "geographic_scope": ["EU"],
        "max_sources": 30,
        "parameters": {"region": "EU"},
    }

    # Branch 1: authority_reference create-and-start persists scope.
    exec_service.prepare_research_execution = AsyncMock(
        return_value=SimpleNamespace(
            run_id="auth-run-1", execution_id="auth-exec-1", replayed=False
        )
    )
    exec_service.schedule_admitted_execution = Mock()
    created_auth = await client.post(
        "/api/v1/research/projects",
        headers=_auth(ORG_A, USER_A1),
        json={
            "title": "Auth Create And Start",
            "query": {"text": "Privacy rules?", "domains": ["policy"]},
            "scope": initial_scope,
            "authority_reference": {
                "authority_id": "auth-1",
                "authority_version": "1",
            },
        },
    )
    assert created_auth.status_code == 201, created_auth.text
    auth_project_id = created_auth.json()["id"]

    # Branch 2: WorkflowLaunchService create-and-start persists scope.
    from src.api.services.workflow_launch_service import (
        WorkflowLaunchService,
        get_optional_workflow_launch_service,
    )

    fake_launch = Mock(spec=WorkflowLaunchService)
    fake_launch.select = Mock()
    fake_launch.launch = AsyncMock(
        return_value=SimpleNamespace(
            run_id="wf-run-1",
            execution_id="wf-exec-1",
            workflow_id="research.single-worker",
            workflow_version="1",
            dry_run=False,
            parent_run_id=None,
            replayed=False,
            admitted=None,
        )
    )
    fake_launch.schedule_admitted = Mock()
    app.dependency_overrides[get_optional_workflow_launch_service] = lambda: fake_launch
    try:
        created_wf = await client.post(
            "/api/v1/research/projects",
            headers={
                **_auth(ORG_A, USER_A1),
                "Idempotency-Key": "create-start-scope-1",
            },
            json={
                "title": "Workflow Create And Start",
                "query": {"text": "Privacy rules?", "domains": ["policy"]},
                "scope": initial_scope,
                "auto_start": True,
                "dry_run": False,
            },
        )
    finally:
        app.dependency_overrides.pop(get_optional_workflow_launch_service, None)

    assert created_wf.status_code == 201, created_wf.text
    wf_project_id = created_wf.json()["id"]

    # Both projects hydrate their initial scope on GET and preserve it across partial refine.
    for project_id in (auth_project_id, wf_project_id):
        fetched = await client.get(
            f"/api/v1/research/projects/{project_id}",
            headers=_auth(ORG_A, USER_A1),
        )
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["scope"]["max_sources"] == 30
        assert fetched.json()["scope"]["parameters"] == {"region": "EU"}
        assert fetched.json()["scope"]["languages"] == ["en", "fr"]

        # Mark project completed so refine is permitted, then partially refine.
        async with factory() as session:
            row = (
                await session.execute(
                    select(DBResearchProject).where(
                        DBResearchProject.id == uuid.UUID(project_id)
                    )
                )
            ).scalar_one()
            row.status = ProjectStatus.COMPLETED
            await session.commit()

        refined = await client.post(
            f"/api/v1/research/projects/{project_id}/refine",
            headers=_auth(ORG_A, USER_A1),
            json={"parameters": {"focus": "gdpr"}},
        )
        assert refined.status_code == 200, refined.text
        scope_after = refined.json()["scope"]
        assert scope_after["max_sources"] == 30
        assert scope_after["languages"] == ["en", "fr"]
        assert scope_after["parameters"] == {"region": "EU", "focus": "gdpr"}
