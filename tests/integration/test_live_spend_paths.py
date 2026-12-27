"""Every Gemini call is reserved before dispatch, and the reservation covers the wire.

The product's own clients (the critique chat, the research worker through its
router and provider) run against a recording stand-in for the Gemini API and
the real model-call journal on Postgres. The recorder counts what reaches it,
so a refusal is proven by a count that did not move, not by a mock that was not
called. A failure here is a product defect, not something a harness should patch.
"""

import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from src.agents import llm_worker_base
from src.agents.content_agents import DraftingAgent
from src.agents.critique.model import ProviderCallError
from src.agents.models import AgentTask
from src.api.routes.costs import router as costs_router
from src.api.services.cost_read_service import CostsOverviewResponse
from src.api.services.direct_execution_service import (
    DirectExecutionService,
    ExecutionStatus,
)
from src.api.services.workflow_catalog import default_workflow_entries
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.budget import DailySpendCapExceededError, estimate_prompt_tokens
from src.core.config import settings
from src.core.contracts import AttemptStatus, RunStatus, TaskStatus
from src.core.memory_encryption import document_cipher
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.document_critique import DocumentCritique
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.session import get_session, tenant_session
from src.models.db.user import User
from src.repositories.model_call_reservation_repository import (
    ModelCallReservationRepository,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services import critique_service
from src.services.critique_service import (
    CRITIQUE_MAX_OUTPUT_TOKENS,
    CRITIQUE_MODEL_ID,
    build_review_model,
    make_document_job_governor,
    make_document_job_owner,
)
from src.services.gemini_limiter import RateLimiter
from src.services.gemini_service import GeminiService
from src.services.model_invocation import MODEL_PRICING
from tests.integration.crash_fixtures import make_binding, make_project
from tests.integration.rls_fixtures import (  # noqa: F401
    Factory,
    admin_fixture,
    app_fixture,
    engines_fixture,
    maint_fixture,
    server_fixture,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.asyncio(loop_scope="module"),
]

RESEARCH_MODEL_ID = "gemini-2.5-flash"
RESEARCH_MAX_TOKENS = 2048
CRITIQUE_PROMPT = "Review this manuscript."
RESEARCH_PROMPT = "Summarize the evidence."

FULL_USAGE = {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}
PROMPT_ONLY_USAGE = {"promptTokenCount": 3}

KEY = Fernet.generate_key().decode()


@dataclass(frozen=True)
class Recorded:
    method: str
    path: str
    body: dict[str, Any]


class RecordingTransport:
    """A loopback stand-in for the Gemini API that counts and records every request."""

    def __init__(self) -> None:
        self.requests: list[Recorded] = []
        self.usage: dict[str, int] | None = FULL_USAGE
        self.delay_seconds = 0.0
        self.close_connection = False
        transport = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers["content-length"])
                transport.requests.append(
                    Recorded(
                        self.command, self.path, json.loads(self.rfile.read(length))
                    )
                )
                if transport.delay_seconds:
                    time.sleep(transport.delay_seconds)
                if transport.close_connection:
                    self.close_connection = True
                    return
                reply: dict[str, Any] = {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "ok"}]},
                            "finishReason": "STOP",
                            "index": 0,
                        }
                    ],
                    "modelVersion": "gemini-3.5-flash-lite",
                }
                if transport.usage is not None:
                    reply["usageMetadata"] = transport.usage
                payload = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, fmt: str, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


@pytest.fixture(name="transport")
def transport_fixture(monkeypatch: pytest.MonkeyPatch) -> Iterator[RecordingTransport]:
    recorder = RecordingTransport()
    recorder.start()
    # Both product chats read this at construction, so nothing is built without it.
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", recorder.url)
    # An ambient proxy would otherwise answer for a loopback address.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("GEMINI_MAX_TOKENS", str(RESEARCH_MAX_TOKENS))
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 100.0)
    monkeypatch.setattr(llm_worker_base, "_PLAN_ROUTERS", {})
    monkeypatch.setattr(
        critique_service, "MODEL_RATE_LIMITER", RateLimiter(100, 60, max_concurrent=2)
    )
    yield recorder
    recorder.stop()


@pytest_asyncio.fixture(name="seeded_org", loop_scope="module")
async def seeded_org_fixture(
    engines: dict[str, AsyncEngine],
) -> tuple[uuid.UUID, uuid.UUID]:
    """A fresh organization and user, so each test has its own daily cap."""
    org, user = uuid.uuid4(), uuid.uuid4()
    sessions = async_sessionmaker(engines["admin"], expire_on_commit=False)
    async with sessions() as session:
        session.add(
            User(
                id=user,
                organization_id=org,
                email=f"{user}@example.com",
                username=str(user),
                hashed_password="x",
            )
        )
        await session.commit()
    return org, user


async def _seed_critique(app: Factory, org: uuid.UUID, user: uuid.UUID) -> uuid.UUID:
    text = "Sample manuscript text for the spend-path tests."
    extracted = ExtractedText(text, (PageSpan(1, 0, len(text)),), "a" * 64, "b" * 64)
    now = datetime.now(UTC)
    async with tenant_session(app, org) as session:
        document = await UploadedDocumentRepository(session, document_cipher()).create(
            organization_id=org,
            user_id=user,
            filename="paper.txt",
            media_type="plain",
            extracted=extracted,
            extractor_version="t",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=now + timedelta(days=30),
        )
        critique = DocumentCritique(
            id=uuid.uuid4(),
            document_id=document.id,
            organization_id=org,
            user_id=user,
            status="running",
            model_id=CRITIQUE_MODEL_ID,
            temperature=0.2,
            prompt_versions={},
            consent_text_version="critique-consent-v1",
            consent_text_sha256="0" * 64,
            consent_recorded_at=now,
            reserved_units=100_000,
            role_outcomes={},
            created_at=now,
        )
        session.add(critique)
        await session.commit()
        return critique.id


async def _governed_critique(
    app: Factory, org: uuid.UUID, user: uuid.UUID
) -> tuple[Callable[[str], Any], uuid.UUID]:
    """The critique chat as the route governs it, plus the job's journal owner id."""
    critique_id = await _seed_critique(app, org, user)
    journal = ModelCallReservationRepository(
        app,
        organization_id=org,
        owner=make_document_job_owner(
            "critique",
            critique_id,
            reserved_units=100_000,
            model_id=CRITIQUE_MODEL_ID,
        ),
    )
    model = build_review_model()
    governed = model.governed(
        make_document_job_governor(
            journal=journal,
            model_id=model.model_id,
            max_output_tokens=model.max_output_tokens,
        )
    )
    return governed.complete, critique_id


def _service(app: Factory) -> DirectExecutionService:
    bridge = AsyncMock()
    bridge.admit_execution_plan = Mock()
    return DirectExecutionService(
        masr_router=AsyncMock(),
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=app,
    )


async def _research_worker_call(app: Factory, org: uuid.UUID) -> Callable[[], Any]:
    """The research worker's Gemini call, journaled under a leased run.

    Admission itself refuses at a zero cap, so a cap lower than the call is
    applied to the journal, as the service builds it, after the run is leased.
    """
    run_id = f"research-{uuid.uuid4().hex}"
    service = _service(app)
    status = ExecutionStatus(
        execution_id=f"exec-{run_id}", project_id=str(uuid.uuid4()), status="running"
    )
    await service._admit_run(
        status, make_binding(run_id, org_id=str(org)), make_project()
    )
    service.active_executions[status.execution_id] = status
    await service._persist_transition(
        status,
        run_target=RunStatus.RUNNING,
        task_target=TaskStatus.RUNNING,
        attempt_target=AttemptStatus.RUNNING,
        event_type="run.started",
        payload={},
    )
    (entry,) = default_workflow_entries()
    status.execution_plan = Mock(routing_decision=Mock(budget=entry.budget_ceiling))
    task = AgentTask(
        id=f"task-{run_id}",
        agent_type="drafting",
        input_data={
            "provider_model_policy": {
                "primary": {"provider": "gemini", "model": RESEARCH_MODEL_ID}
            }
        },
    )
    agent = DraftingAgent()

    async def call() -> Any:
        governed = task.with_updated_context(
            **service._invocation_context_entry(status)
        )
        return await agent._send_with_routing(RESEARCH_PROMPT, governed)

    return call


async def _reservations(admin: Factory, org: uuid.UUID) -> list[ModelCallReservation]:
    async with admin() as session:
        rows = await session.execute(
            select(ModelCallReservation).where(
                ModelCallReservation.organization_id == org
            )
        )
        return list(rows.scalars())


def _critique_output_bound(row: ModelCallReservation, prompt: str) -> int:
    """The journal stores input plus output; the input bound is the prompt's UTF-8 bytes."""
    return row.reserved_tokens - len(prompt.encode("utf-8"))


def _research_completion_bound(row: ModelCallReservation, prompt: str) -> int:
    return row.reserved_tokens - estimate_prompt_tokens(prompt)


def _critique_reservation_cost(prompt: str, output_bound: int) -> Decimal:
    pricing = MODEL_PRICING[CRITIQUE_MODEL_ID]
    return (
        Decimal(len(prompt.encode("utf-8"))) * pricing.input_usd_per_token
        + Decimal(output_bound) * pricing.output_usd_per_token
    )


def _research_reservation_cost() -> Decimal:
    pricing = MODEL_PRICING[RESEARCH_MODEL_ID]
    return (
        Decimal(estimate_prompt_tokens(RESEARCH_PROMPT)) * pricing.input_usd_per_token
        + Decimal(2000) * pricing.output_usd_per_token
    )


async def _overview(
    app: Factory, org: uuid.UUID, user: uuid.UUID
) -> CostsOverviewResponse:
    api = FastAPI()
    api.include_router(costs_router, prefix="/api/v1")
    api.dependency_overrides[get_tenant_context] = lambda: TenantContext(
        str(user), str(org)
    )
    async with tenant_session(app, org) as session:
        api.dependency_overrides[get_session] = lambda: session
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://test"
        ) as client:
            response = await client.get("/api/v1/costs")
    response.raise_for_status()
    return CostsOverviewResponse.model_validate(response.json())


async def test_both_product_chats_use_the_gemini_api_generate_content_path(
    transport: RecordingTransport,
) -> None:
    critique_chat = build_review_model()._chat
    research_chat = GeminiService(api_key="test-key").model
    await critique_chat.ainvoke("hi")
    await research_chat.ainvoke("hi")

    assert [(r.method, r.path) for r in transport.requests] == [
        ("POST", f"/v1beta/models/{RESEARCH_MODEL_ID}:generateContent")
    ] * 2


async def test_the_critique_wire_cap_is_within_its_reservation(
    app: Factory,
    admin: Factory,
    transport: RecordingTransport,
    seeded_org: tuple[uuid.UUID, uuid.UUID],
) -> None:
    org, user = seeded_org
    complete, _ = await _governed_critique(app, org, user)

    await complete(CRITIQUE_PROMPT)

    (row,) = await _reservations(admin, org)
    (request,) = transport.requests
    wire_cap = request.body["generationConfig"]["maxOutputTokens"]
    assert 0 < wire_cap <= _critique_output_bound(row, CRITIQUE_PROMPT)
    assert row.reserved_cost_usd >= _critique_reservation_cost(
        CRITIQUE_PROMPT, wire_cap
    )


async def test_the_research_wire_cap_is_within_its_reservation(
    app: Factory,
    admin: Factory,
    transport: RecordingTransport,
    seeded_org: tuple[uuid.UUID, uuid.UUID],
) -> None:
    org, _ = seeded_org
    call = await _research_worker_call(app, org)

    content, _ = await call()

    assert content == "ok"
    (row,) = await _reservations(admin, org)
    (request,) = transport.requests
    wire_cap = request.body["generationConfig"]["maxOutputTokens"]
    assert 0 < wire_cap <= _research_completion_bound(row, RESEARCH_PROMPT)
    assert row.reserved_cost_usd >= _research_reservation_cost()


@pytest.mark.parametrize("path", ["research", "critique"])
async def test_partial_usage_is_not_released(
    path: str,
    app: Factory,
    admin: Factory,
    transport: RecordingTransport,
    seeded_org: tuple[uuid.UUID, uuid.UUID],
) -> None:
    org, user = seeded_org
    transport.usage = PROMPT_ONLY_USAGE
    if path == "critique":
        complete, _ = await _governed_critique(app, org, user)
        await complete(CRITIQUE_PROMPT)
    else:
        call = await _research_worker_call(app, org)
        await call()

    (row,) = await _reservations(admin, org)
    assert len(transport.requests) == 1
    assert row.settlement_state == "settled_unknown"
    assert row.actual_tokens is None
    overview = await _overview(app, org, user)
    assert overview.unknown_calls == 1
    assert Decimal(overview.total_counted_cost_usd) >= row.reserved_cost_usd
    assert overview.total_counted_tokens >= row.reserved_tokens


@pytest.mark.parametrize("cap", ["0.001", "0"])
@pytest.mark.parametrize("path", ["research", "critique"])
async def test_the_daily_cap_stops_calls_before_dispatch(
    *,
    path: str,
    cap: str,
    app: Factory,
    admin: Factory,
    transport: RecordingTransport,
    seeded_org: tuple[uuid.UUID, uuid.UUID],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    org, user = seeded_org
    assert Decimal(cap) < _research_reservation_cost()
    if path == "critique":
        monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", float(cap))
        complete, _ = await _governed_critique(app, org, user)
        with pytest.raises(ProviderCallError, match="DailySpendCapExceededError"):
            await complete(CRITIQUE_PROMPT)
    else:
        call = await _research_worker_call(app, org)
        monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", float(cap))
        with pytest.raises(DailySpendCapExceededError):
            await call()

    assert transport.requests == []
    assert await _reservations(admin, org) == []


async def test_research_and_critique_share_the_daily_cap(
    app: Factory,
    admin: Factory,
    transport: RecordingTransport,
    seeded_org: tuple[uuid.UUID, uuid.UUID],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    org, user = seeded_org
    critique_cost = _critique_reservation_cost(
        CRITIQUE_PROMPT, CRITIQUE_MAX_OUTPUT_TOKENS
    )
    # The critique fits an empty day. Known research usage consumes just
    # enough headroom to make that same critique reservation fail.
    pricing = MODEL_PRICING[RESEARCH_MODEL_ID]
    known_cost = 3 * pricing.input_usd_per_token + 2 * pricing.output_usd_per_token
    cap = critique_cost + known_cost / 2
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", float(cap))

    research = await _research_worker_call(app, org)
    await research()
    overview = await _overview(app, org, user)
    assert overview.known_calls == 1
    assert Decimal(overview.total_counted_cost_usd) == known_cost
    assert len(transport.requests) == 1

    critique, _ = await _governed_critique(app, org, user)
    with pytest.raises(ProviderCallError, match="DailySpendCapExceededError"):
        await critique(CRITIQUE_PROMPT)
    assert len(transport.requests) == 1
