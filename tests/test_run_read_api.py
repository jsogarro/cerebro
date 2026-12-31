"""The read-only run surface: tenant isolation, cursor binding, honest evaluations.

Drives the real application with two organizations over an in-memory SQLite
database holding only the run tables, so a route that is not mounted, or reads
without the caller's organization, fails here rather than in an e2e stack.
"""

import hashlib
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.api.services.claim_support_evaluation_service import (
    ClaimSupportEvaluationService,
)
from src.api.services.direct_execution_service import (
    DirectExecutionService,
    ExecutionStatus,
)
from src.api.services.run_read_service import RunReadService
from src.auth.models import TokenPayload
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.middleware.auth_middleware import get_jwt_service
from src.models.db.artifact import AgentArtifact
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.evidence import AgentEvidence
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.session import get_session
from src.models.db.tool_invocation import AgentToolInvocation
from src.models.db.uploaded_document import UploadedDocument

ORG_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
ORG_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
T0 = datetime(2026, 11, 1, tzinfo=UTC)
DIGEST = "ab" * 32

CHILD_ROUTES = (
    "tasks",
    "evidence",
    "artifacts",
    "evaluations",
    "event-history",
    "provenance",
)


class _JWT:
    """The bearer string is the organization the caller acts as."""

    async def validate_token(self, token: str) -> TokenPayload:
        now = datetime.now(UTC)
        return TokenPayload(
            sub="00000000-0000-0000-0000-000000000001",
            email="u@example.com",
            organization_id=token,
            jti="j",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


def _as(org: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {org}"}


async def _seed_run(
    session: AsyncSession,
    org: str,
    run_id: str,
    *,
    minutes: int = 0,
    workflow: str = "research.single-worker",
    status: str = "succeeded",
    events: int = 0,
    evaluate: str | None = None,
    event_payload: dict[str, Any] | None = None,
) -> None:
    org_id = uuid.UUID(org)
    created = T0 + timedelta(minutes=minutes)
    session.add(
        AgentRun(
            run_id=run_id,
            tenant_id=org,
            organization_id=org_id,
            workflow_definition_id=workflow,
            workflow_definition_version="1",
            routing_policy_id="p",
            routing_policy_version="1",
            idempotency_key=run_id,
            requested_by="u",
            status=status,
            started_at=created,
            completed_at=created,
            created_at=created,
            updated_at=created,
        )
    )
    session.add(
        AgentRunTask(
            task_id=f"{run_id}-task",
            run_id=run_id,
            organization_id=org_id,
            task_key="k",
            task_type="t",
            objective=f"objective of {run_id}",
            idempotency_key="k",
            status="succeeded",
            created_at=created,
            updated_at=created,
        )
    )
    session.add(
        AgentTaskAttempt(
            attempt_id=f"{run_id}-attempt",
            task_id=f"{run_id}-task",
            run_id=run_id,
            organization_id=org_id,
            ordinal=1,
            idempotency_key="a",
            status="succeeded",
            created_at=created,
            updated_at=created,
        )
    )
    session.add(
        AgentArtifact(
            artifact_id=f"{run_id}-artifact",
            run_id=run_id,
            task_id=f"{run_id}-task",
            organization_id=org_id,
            kind="source_snapshot",
            media_type="text/plain",
            storage_uri=f"secret-store://{run_id}",
            content_sha256=DIGEST,
            status="final",
            trust="external_untrusted",
            producer="p",
            producer_kind="system",
            created_at=created,
            updated_at=created,
        )
    )
    session.add(
        AgentEvidence(
            evidence_id=f"{run_id}-evidence",
            run_id=run_id,
            task_id=f"{run_id}-task",
            organization_id=org_id,
            source_type="web",
            source_uri="https://example.test/a",
            snapshot_artifact_id=f"{run_id}-artifact",
            content_sha256=DIGEST,
            locator="char:0-4",
            locator_scheme="char",
            locator_start=0,
            locator_end=4,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=created,
        )
    )
    for sequence in range(1, events + 1):
        session.add(
            AgentRunEvent(
                event_id=f"{run_id}-event-{sequence}",
                run_id=run_id,
                organization_id=org_id,
                aggregate_type="run",
                aggregate_id=run_id,
                sequence=sequence,
                event_type="run.progress",
                event_type_version="1",
                occurred_at=created,
                producer="p",
                deduplication_key=f"d{sequence}",
                payload=event_payload or {"n": sequence},
            )
        )
    if evaluate is not None:
        session.add(
            AgentEvaluationResult(
                evaluation_result_id=f"{run_id}-evaluation",
                run_id=run_id,
                organization_id=org_id,
                evaluator_id="claims.coverage",
                evaluator_version="1.0.0",
                dimension="claims.coverage",
                status=evaluate,
                deterministic=True,
                trigger="run.succeeded",
                completed_at=created,
                recorded_at=created,
            )
        )
    await session.commit()


@pytest_asyncio.fixture
async def seeded(
    tmp_path: Any,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[Any]]]:
    from sqlalchemy import text

    from src.api.main import app

    db_path = tmp_path / "run_read_api.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as connection:
        await connection.execute(text("PRAGMA journal_mode=WAL"))
        for model in (
            AgentRun,
            AgentRunTask,
            AgentTaskAttempt,
            AgentRunConfigSnapshot,
            AgentToolInvocation,
            AgentArtifact,
            AgentEvidence,
            AgentClaimSupport,
            AgentEvaluationResult,
            AgentRunEvent,
            AgentRunEventOutbox,
            ModelCallReservation,
            UploadedDocument,
        ):
            await connection.run_sync(model.__table__.create)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def session() -> AsyncIterator[AsyncSession]:
        async with factory() as db:
            yield db

    app.dependency_overrides[get_jwt_service] = _JWT
    app.dependency_overrides[get_session] = session
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as client:
            yield client, factory
    finally:
        app.dependency_overrides.pop(get_jwt_service, None)
        app.dependency_overrides.pop(get_session, None)
        await engine.dispose()


async def test_each_route_returns_only_the_callers_organization(seeded) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a", events=2, evaluate="passed")
        await _seed_run(db, ORG_B, "run-b", events=2, evaluate="passed")

    listing = (await client.get("/api/v1/runs", headers=_as(ORG_A))).json()
    assert [r["run_id"] for r in listing["items"]] == ["run-a"]
    detail = await client.get("/api/v1/runs/run-a", headers=_as(ORG_A))
    assert detail.status_code == 200
    assert detail.json()["objective"] == "objective of run-a"

    for route in CHILD_ROUTES:
        own = await client.get(f"/api/v1/runs/run-a/{route}", headers=_as(ORG_A))
        assert own.status_code == 200, (route, own.text)
        assert "run-b" not in own.text, route
        assert "run-a" in own.text, route


async def test_a_foreign_run_is_404_on_every_route_and_leaks_nothing(seeded) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a", events=1, evaluate="passed")

    missing = await client.get("/api/v1/runs/no-such-run", headers=_as(ORG_B))
    for route in ("", *(f"/{r}" for r in CHILD_ROUTES)):
        foreign = await client.get(f"/api/v1/runs/run-a{route}", headers=_as(ORG_B))
        assert foreign.status_code == 404, (route, foreign.text)
        assert "run-a" not in foreign.text, route
        assert foreign.json() == missing.json() or route != ""

    assert (await client.get("/api/v1/runs", headers=_as(ORG_B))).json()["items"] == []


async def test_run_list_pages_with_an_opaque_cursor(seeded) -> None:
    client, factory = seeded
    async with factory() as db:
        for minute, run_id in enumerate(("r1", "r2", "r3")):
            await _seed_run(db, ORG_A, run_id, minutes=minute)

    first = (await client.get("/api/v1/runs?limit=2", headers=_as(ORG_A))).json()
    assert [r["run_id"] for r in first["items"]] == ["r3", "r2"]
    second = (
        await client.get(
            f"/api/v1/runs?limit=2&cursor={first['next_cursor']}", headers=_as(ORG_A)
        )
    ).json()
    assert [r["run_id"] for r in second["items"]] == ["r1"]
    assert second["next_cursor"] is None


async def test_a_run_list_cursor_is_bound_to_its_filter_and_organization(
    seeded,
) -> None:
    client, factory = seeded
    async with factory() as db:
        for minute, run_id in enumerate(("r1", "r2", "r3")):
            await _seed_run(db, ORG_A, run_id, minutes=minute)
        await _seed_run(db, ORG_B, "rb")
    cursor = (await client.get("/api/v1/runs?limit=1", headers=_as(ORG_A))).json()[
        "next_cursor"
    ]

    other_filter = await client.get(
        f"/api/v1/runs?limit=1&status=failed&cursor={cursor}", headers=_as(ORG_A)
    )
    other_org = await client.get(
        f"/api/v1/runs?limit=1&cursor={cursor}", headers=_as(ORG_B)
    )
    garbage = await client.get("/api/v1/runs?cursor=not-a-cursor", headers=_as(ORG_A))
    for rejected in (other_filter, other_org, garbage):
        assert rejected.status_code == 400, rejected.text
        assert "r1" not in rejected.text and "rb" not in rejected.text


async def test_a_run_list_cursor_with_a_naive_timestamp_is_rejected(seeded) -> None:
    import base64
    import json

    client, factory = seeded
    async with factory() as db:
        for minute, run_id in enumerate(("r1", "r2")):
            await _seed_run(db, ORG_A, run_id, minutes=minute)

    cursor = (await client.get("/api/v1/runs?limit=1", headers=_as(ORG_A))).json()[
        "next_cursor"
    ]
    decoded = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")))
    naive_ts = datetime.fromisoformat(decoded["t"]).replace(tzinfo=None).isoformat()
    forged_naive = base64.urlsafe_b64encode(
        json.dumps({"t": naive_ts, "r": decoded["r"], "f": decoded["f"]}).encode()
    ).decode("ascii")
    forged_list = base64.urlsafe_b64encode(b"[]").decode("ascii")

    for bad_cursor in (forged_naive, forged_list):
        rejected = await client.get(
            f"/api/v1/runs?limit=1&cursor={bad_cursor}", headers=_as(ORG_A)
        )
        assert rejected.status_code == 400, rejected.text
        assert "r1" not in rejected.text and "r2" not in rejected.text


async def test_event_history_pages_in_sequence_and_rejects_another_runs_cursor(
    seeded,
) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-1", events=3)
        await _seed_run(db, ORG_A, "run-2", events=3)

    page = (
        await client.get("/api/v1/runs/run-1/event-history?limit=2", headers=_as(ORG_A))
    ).json()
    assert [e["sequence"] for e in page["items"]] == [1, 2]
    assert page["has_more"] is True
    rest = (
        await client.get(
            f"/api/v1/runs/run-1/event-history?cursor={page['next_cursor']}",
            headers=_as(ORG_A),
        )
    ).json()
    assert [e["sequence"] for e in rest["items"]] == [3]
    assert rest["has_more"] is False

    wrong_run = await client.get(
        f"/api/v1/runs/run-2/event-history?cursor={page['next_cursor']}",
        headers=_as(ORG_A),
    )
    assert wrong_run.status_code == 400, wrong_run.text


async def test_a_run_without_an_evaluation_reads_not_attempted(seeded) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "bare")
        await _seed_run(db, ORG_A, "judged", evaluate="failed")

    bare = (
        await client.get("/api/v1/runs/bare/evaluations", headers=_as(ORG_A))
    ).json()
    assert bare["items"] == []
    assert [s["status"] for s in bare["evaluator_states"]] == ["not_attempted"]
    assert bare["evaluator_states"][0]["evaluator_id"] == "claims.coverage"

    judged = (
        await client.get("/api/v1/runs/judged/evaluations", headers=_as(ORG_A))
    ).json()
    assert [s["status"] for s in judged["evaluator_states"]] == ["failed"]
    assert [i["status"] for i in judged["items"]] == ["failed"]


async def test_projections_do_not_expose_storage_locations(seeded) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a")

    artifacts = await client.get("/api/v1/runs/run-a/artifacts", headers=_as(ORG_A))
    assert "secret-store" not in artifacts.text
    assert artifacts.json()["items"][0]["content_sha256"] == DIGEST
    tasks = (await client.get("/api/v1/runs/run-a/tasks", headers=_as(ORG_A))).json()
    assert [a["attempt_id"] for a in tasks["items"][0]["attempts"]] == ["run-a-attempt"]


async def test_child_rows_stamped_with_another_organization_are_never_returned(
    seeded,
) -> None:
    """The run check alone is not the tenant boundary: each child query scopes too."""
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a", events=1, evaluate="passed")
        org_b = uuid.UUID(ORG_B)
        db.add(
            AgentRunTask(
                task_id="planted-task",
                run_id="run-a",
                organization_id=org_b,
                task_key="x",
                task_type="t",
                objective="planted",
                idempotency_key="x",
                status="succeeded",
            )
        )
        db.add(
            AgentTaskAttempt(
                attempt_id="planted-attempt",
                task_id="run-a-task",
                run_id="run-a",
                organization_id=org_b,
                ordinal=2,
                idempotency_key="x",
                status="succeeded",
            )
        )
        db.add(
            AgentArtifact(
                artifact_id="planted-artifact",
                run_id="run-a",
                organization_id=org_b,
                kind="k",
                media_type="text/plain",
                storage_uri="x",
                content_sha256=DIGEST,
                status="final",
                trust="external_untrusted",
                producer="p",
                producer_kind="system",
            )
        )
        db.add(
            AgentEvidence(
                evidence_id="planted-evidence",
                run_id="run-a",
                task_id="run-a-task",
                organization_id=org_b,
                source_type="web",
                source_uri="x",
                snapshot_artifact_id="run-a-artifact",
                content_sha256=DIGEST,
                locator="char:5-9",
                locator_scheme="char",
                locator_start=5,
                locator_end=9,
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0,
            )
        )
        db.add(
            AgentRunEvent(
                event_id="planted-event",
                run_id="run-a",
                organization_id=org_b,
                aggregate_type="run",
                aggregate_id="run-a",
                sequence=2,
                event_type="run.progress",
                event_type_version="1",
                occurred_at=T0,
                producer="p",
                deduplication_key="planted",
                payload={},
            )
        )
        db.add(
            AgentEvaluationResult(
                evaluation_result_id="planted-evaluation",
                run_id="run-a",
                organization_id=org_b,
                evaluator_id="claims.coverage",
                evaluator_version="1.0.0",
                dimension="claims.coverage",
                status="failed",
                deterministic=True,
                trigger="x",
                completed_at=T0,
                recorded_at=T0 + timedelta(hours=1),
            )
        )
        await db.commit()

    for route in CHILD_ROUTES:
        response = await client.get(f"/api/v1/runs/run-a/{route}", headers=_as(ORG_A))
        assert "planted" not in response.text, route


def _evaluation(run_id: str, key: str, status: str, hour: int, **fields: Any) -> Any:
    return AgentEvaluationResult(
        evaluation_result_id=f"{run_id}-{key}",
        run_id=run_id,
        organization_id=uuid.UUID(ORG_A),
        evaluator_id=fields.pop("evaluator_id", "claims.coverage"),
        evaluator_version=fields.pop("evaluator_version", "1.0.0"),
        dimension=fields.pop("dimension", "claims.coverage"),
        status=status,
        deterministic=True,
        trigger="run.succeeded",
        completed_at=T0 + timedelta(hours=hour),
        recorded_at=T0 + timedelta(hours=hour),
        **fields,
    )


async def test_evaluator_states_do_not_depend_on_the_page_size(seeded) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a", evaluate="passed")
        db.add(_evaluation("run-a", "later", "failed", 5, subject_id="claim-2"))
        await db.commit()

    full = (
        await client.get("/api/v1/runs/run-a/evaluations", headers=_as(ORG_A))
    ).json()
    one = (
        await client.get("/api/v1/runs/run-a/evaluations?limit=1", headers=_as(ORG_A))
    ).json()
    assert [s["status"] for s in full["evaluator_states"]] == ["failed"]
    assert [s["status"] for s in one["evaluator_states"]] == ["failed"]
    assert one["truncated"] is True and len(one["items"]) == 1


async def test_unregistered_rows_filling_the_page_do_not_hide_a_registered_evaluator(
    seeded,
) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a")
        db.add(_evaluation("run-a", "old", "passed", -5))
        db.add(
            _evaluation(
                "run-a",
                "other",
                "passed",
                -9,
                evaluator_id="other.eval",
                evaluator_version="1",
                dimension="other",
            )
        )
        await db.commit()

    one = (
        await client.get("/api/v1/runs/run-a/evaluations?limit=1", headers=_as(ORG_A))
    ).json()
    assert [s["status"] for s in one["evaluator_states"]] == ["passed"]


async def test_failure_text_is_never_returned_raw(seeded) -> None:
    client, factory = seeded
    leak = "OperationalError: SELECT * FROM users WHERE key='sk-123' via https://p.test"
    async with factory() as db:
        await _seed_run(
            db,
            ORG_A,
            "run-a",
            status="failed",
            events=1,
            event_payload={"error": leak, "reason": leak, "attempt": 1},
        )
        run = await db.get(AgentRun, (await _run_pk(db, "run-a")))
        run.status_reason = leak
        task = (await db.execute(_task_query("run-a"))).scalar_one()
        task.status_reason = leak
        attempt = (await db.execute(_attempt_query("run-a"))).scalar_one()
        attempt.status_reason = leak
        await db.commit()
        db.add(_cancelled_run())
        await db.commit()

    run = await client.get("/api/v1/runs/run-a", headers=_as(ORG_A))
    tasks = await client.get("/api/v1/runs/run-a/tasks", headers=_as(ORG_A))
    events = await client.get("/api/v1/runs/run-a/event-history", headers=_as(ORG_A))
    for response in (run, tasks, events):
        assert "sk-123" not in response.text and "SELECT" not in response.text
    assert run.json()["status_reason"] == "execution failed"
    assert events.json()["items"][0]["payload"]["attempt"] == 1

    cancelled = await client.get("/api/v1/runs/run-cancelled", headers=_as(ORG_A))
    assert cancelled.json()["status_reason"] == "Execution cancelled by request"


async def test_event_history_returns_a_resume_cursor_when_exhausted(seeded) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-1", events=2)

    done = (
        await client.get("/api/v1/runs/run-1/event-history", headers=_as(ORG_A))
    ).json()
    assert done["has_more"] is False and done["next_cursor"]

    async with factory() as db:
        db.add(
            AgentRunEvent(
                event_id="late",
                run_id="run-1",
                organization_id=uuid.UUID(ORG_A),
                aggregate_type="run",
                aggregate_id="run-1",
                sequence=3,
                event_type="run.succeeded",
                event_type_version="1",
                occurred_at=T0,
                producer="p",
                deduplication_key="late",
                payload={},
            )
        )
        await db.commit()
    tail = (
        await client.get(
            f"/api/v1/runs/run-1/event-history?cursor={done['next_cursor']}",
            headers=_as(ORG_A),
        )
    ).json()
    assert [e["sequence"] for e in tail["items"]] == [3]

    empty = (
        await client.get(
            f"/api/v1/runs/run-1/event-history?cursor={tail['next_cursor']}",
            headers=_as(ORG_A),
        )
    ).json()
    assert empty["items"] == [] and empty["next_cursor"] == tail["next_cursor"]


async def test_a_forged_event_cursor_is_a_400_not_a_500(seeded) -> None:
    import base64
    import json

    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a")
    token = base64.urlsafe_b64encode(
        json.dumps({"run_id": "run-a", "last_sequence": 2**70}).encode()
    ).decode()
    response = await client.get(
        f"/api/v1/runs/run-a/event-history?cursor={token}", headers=_as(ORG_A)
    )
    assert response.status_code == 400, response.text


async def test_runs_sharing_a_timestamp_page_without_loss_or_repeat(seeded) -> None:
    client, factory = seeded
    async with factory() as db:
        for run_id in ("r1", "r2", "r3", "r4", "r5"):
            await _seed_run(db, ORG_A, run_id, minutes=0)

    seen: list[str] = []
    cursor = ""
    for _ in range(6):
        page = (
            await client.get(f"/api/v1/runs?limit=2{cursor}", headers=_as(ORG_A))
        ).json()
        seen += [r["run_id"] for r in page["items"]]
        if page["next_cursor"] is None:
            break
        cursor = f"&cursor={page['next_cursor']}"
    assert sorted(seen) == ["r1", "r2", "r3", "r4", "r5"]


async def test_attempt_and_objective_reads_are_bounded_to_what_is_returned(
    seeded,
) -> None:
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    _, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a")
        for n in range(2, 5):
            db.add(
                AgentRunTask(
                    task_id=f"run-a-task-{n}",
                    run_id="run-a",
                    organization_id=uuid.UUID(ORG_A),
                    task_key=f"k{n}",
                    task_type="t",
                    objective=f"later {n}",
                    idempotency_key=f"k{n}",
                    status="succeeded",
                    created_at=T0 + timedelta(minutes=n),
                )
            )
        await db.commit()
        repo = RunLifecycleRepository(db)
        objectives = await repo.first_task_objectives(["run-a"], organization_id=ORG_A)
        attempts = await repo.get_attempts_for_run(
            "run-a", organization_id=ORG_A, task_ids=["run-a-task-2"]
        )
    assert objectives == {"run-a": "objective of run-a"}
    assert attempts == []


async def test_each_response_carries_the_fields_the_web_adapters_require(
    seeded,
) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a", events=1, evaluate="passed")
        db.add(
            AgentClaimSupport(
                claim_support_id="cs-adapter-check",
                run_id="run-a",
                artifact_id="run-a-artifact",
                claim_id="char:0-10",
                organization_id=uuid.UUID(ORG_A),
                claim_text="Adapter contract claim.",
                status="supported",
                evidence_ids=["run-a-evidence"],
                evidence_count=1,
                absent_evidence_reason=None,
                evaluator_id="fixture.claim_support",
                evaluator_version="1",
                producer_kind="system",
                explanation="Verified by fixture containment.",
                evaluated_at=T0,
                recorded_at=T0,
            )
        )
        await db.commit()

    adapters = _required_adapter_fields()
    evidence_page = (
        await client.get("/api/v1/runs/run-a/evidence", headers=_as(ORG_A))
    ).json()
    assert evidence_page["run_id"] == "run-a"
    evaluations_body = (
        await client.get("/api/v1/runs/run-a/evaluations", headers=_as(ORG_A))
    ).json()
    served = {
        "adaptRun": (await client.get("/api/v1/runs/run-a", headers=_as(ORG_A))).json(),
        "adaptTask": _first(
            await client.get("/api/v1/runs/run-a/tasks", headers=_as(ORG_A))
        ),
        "adaptEvidence": {
            "run_id": evidence_page["run_id"],
            **evidence_page["items"][0],
        },
        "adaptArtifact": _first(
            await client.get("/api/v1/runs/run-a/artifacts", headers=_as(ORG_A))
        ),
        "adaptEvaluation": evaluations_body["items"][0],
        "adaptClaimSupport": evaluations_body["claim_supports"][0],
        "adaptEvent": _first(
            await client.get("/api/v1/runs/run-a/event-history", headers=_as(ORG_A))
        ),
    }
    for adapter, item in served.items():
        assert adapters[adapter], adapter
        missing = [
            canonical
            for canonical, aliases in adapters[adapter]
            if not any(key in item for key in (canonical, *aliases))
        ]
        assert not missing, (adapter, missing)


def _first(response: httpx.Response) -> dict[str, Any]:
    return response.json()["items"][0]


def _required_adapter_fields() -> dict[str, list[tuple[str, list[str]]]]:
    """The ``requiredStrings`` fields each run adapter in runs.ts insists on."""
    import re
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "cerebro/web/src/api/runs.ts"
    ).read_text()
    fields: dict[str, list[tuple[str, list[str]]]] = {}
    for match in re.finditer(r"export function (adapt\w+)\(", source):
        body = source[match.end() :]
        end = re.search(r"\nexport function ", body)
        body = body[: end.start()] if end else body
        block = re.search(r"requiredStrings\(value, \[(.*?)\]\);", body, re.S)
        if block:
            fields[match.group(1)] = [
                (
                    entry.group(1),
                    re.findall(r"'(\w+)'", entry.group(2) or ""),
                )
                for entry in re.finditer(
                    r"canonical: '(\w+)'(?:, aliases: \[(.*?)\])?", block.group(1)
                )
            ]
    return fields


async def _run_pk(db: AsyncSession, run_id: str) -> uuid.UUID:
    from sqlalchemy import select

    return (
        await db.execute(select(AgentRun.id).where(AgentRun.run_id == run_id))
    ).scalar_one()


def _task_query(run_id: str) -> Any:
    from sqlalchemy import select

    return select(AgentRunTask).where(AgentRunTask.run_id == run_id)


def _attempt_query(run_id: str) -> Any:
    from sqlalchemy import select

    return select(AgentTaskAttempt).where(AgentTaskAttempt.run_id == run_id)


def _cancelled_run() -> AgentRun:
    return AgentRun(
        run_id="run-cancelled",
        tenant_id=ORG_A,
        organization_id=uuid.UUID(ORG_A),
        workflow_definition_id="w",
        workflow_definition_version="1",
        routing_policy_id="p",
        routing_policy_version="1",
        idempotency_key="run-cancelled",
        requested_by="u",
        status="cancelled",
        status_reason="Execution cancelled by request",
        started_at=T0,
        completed_at=T0,
        created_at=T0,
        updated_at=T0,
    )


async def test_openapi_exposes_claim_support_and_run_event_schema_families(
    seeded,
) -> None:
    from src.api.main import app

    schemas = {
        name.lower().replace("_", "") for name in app.openapi()["components"]["schemas"]
    }
    for family in (
        "workflow",
        "run",
        "task",
        "runevent",
        "evidence",
        "claimsupport",
        "artifact",
        "evaluation",
    ):
        assert any(family in name for name in schemas), (family, sorted(schemas))


async def test_claim_supports_are_exposed_latest_per_claim_and_isolated_by_tenant(
    seeded,
) -> None:
    import hashlib
    import json

    client, factory = seeded
    report_payload = {"summary": "Claim A is verified by fixture evidence."}
    report_text = json.dumps(report_payload, sort_keys=True)
    report_digest = hashlib.sha256(report_text.encode("utf-8")).hexdigest()

    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a", evaluate="passed")
        await _seed_run(db, ORG_B, "run-b", evaluate="passed")
        org_a = uuid.UUID(ORG_A)
        org_b = uuid.UUID(ORG_B)
        db.add(
            AgentArtifact(
                artifact_id="run-a-report",
                run_id="run-a",
                task_id="run-a-task",
                organization_id=org_a,
                kind="research_report",
                media_type="application/json",
                storage_uri="inline://run-a-report",
                content_sha256=report_digest,
                status="final",
                trust="derived_untrusted",
                producer="direct_execution_service",
                producer_kind="system",
                metadata_={"content": report_text},
                created_at=T0 + timedelta(seconds=5),
                updated_at=T0 + timedelta(seconds=5),
            )
        )
        db.add(
            AgentClaimSupport(
                claim_support_id="cs-initial",
                run_id="run-a",
                artifact_id="run-a-report",
                claim_id="char:0-40",
                organization_id=org_a,
                claim_text="Claim A is verified by fixture evidence.",
                status="unsupported",
                evidence_ids=[],
                evidence_count=0,
                absent_evidence_reason="not_attempted",
                evaluator_id="claim_support_resolver",
                evaluator_version="1",
                producer_kind="system",
                explanation="Initial pass before containment.",
                evaluated_at=T0,
                recorded_at=T0,
            )
        )
        db.add(
            AgentClaimSupport(
                claim_support_id="cs-containment",
                run_id="run-a",
                artifact_id="run-a-report",
                claim_id="char:0-40",
                organization_id=org_a,
                claim_text="Claim A is verified by fixture evidence.",
                status="supported",
                evidence_ids=["run-a-evidence"],
                evidence_count=1,
                absent_evidence_reason=None,
                evaluator_id="fixture.claim_support",
                evaluator_version="1",
                producer_kind="system",
                explanation="method=containment fixture=fx: labelled supported.",
                evaluated_at=T0 + timedelta(seconds=10),
                recorded_at=T0 + timedelta(seconds=10),
            )
        )
        db.add(
            AgentClaimSupport(
                claim_support_id="cs-planted",
                run_id="run-a",
                artifact_id="run-a-report",
                claim_id="char:99-120",
                organization_id=org_b,
                claim_text="Planted foreign tenant claim.",
                status="unsupported",
                evidence_ids=[],
                evidence_count=0,
                absent_evidence_reason="not_attempted",
                evaluator_id="fixture.claim_support",
                evaluator_version="1",
                producer_kind="system",
                explanation="Planted row.",
                evaluated_at=T0 + timedelta(seconds=12),
                recorded_at=T0 + timedelta(seconds=12),
            )
        )
        await db.commit()

    evals = await client.get("/api/v1/runs/run-a/evaluations", headers=_as(ORG_A))
    assert evals.status_code == 200, evals.text
    eval_body = evals.json()
    assert len(eval_body["claim_supports"]) == 1
    verdict = eval_body["claim_supports"][0]
    assert verdict["claim_support_id"] == "cs-containment"
    assert verdict["status"] == "supported"
    assert verdict["evidence_ids"] == ["run-a-evidence"]
    assert verdict["evaluator_id"] == "fixture.claim_support"
    assert verdict["producer_kind"] == "system"
    assert "cs-planted" not in evals.text

    artifacts = await client.get("/api/v1/runs/run-a/artifacts", headers=_as(ORG_A))
    assert artifacts.status_code == 200, artifacts.text
    assert "inline://" not in artifacts.text and "secret-store" not in artifacts.text
    report_artifact = next(
        a for a in artifacts.json()["items"] if a["artifact_id"] == "run-a-report"
    )
    assert report_artifact["content"] == report_payload
    assert report_artifact["evidence_ids"] == ["run-a-evidence"]
    assert [c["claim_support_id"] for c in report_artifact["claims"]] == [
        "cs-containment"
    ]

    assert (
        await client.get("/api/v1/runs/run-a/evaluations", headers=_as(ORG_B))
    ).status_code == 404
    assert (
        await client.get("/api/v1/runs/run-a/artifacts", headers=_as(ORG_B))
    ).status_code == 404


async def test_evidence_excerpt_verifies_snapshot_digest_and_isolates_tenants(
    seeded, tmp_path, monkeypatch
) -> None:
    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.config import settings
    from src.core.contracts.redaction import snapshot_digest

    client, factory = seeded
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))
    store = FilesystemSnapshotStore(root=tmp_path)
    payload_bytes = b"Synthetic benchmark reduced forecast error by 14 percent."
    uri = store.put(payload_bytes)
    digest = snapshot_digest(payload_bytes)

    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a")
        org_a = uuid.UUID(ORG_A)
        db.add(
            AgentArtifact(
                artifact_id="snap-real",
                run_id="run-a",
                task_id="run-a-task",
                organization_id=org_a,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri=uri,
                content_sha256=digest,
                status="final",
                trust="external_untrusted",
                producer="search-evidence-recorder",
                producer_kind="system",
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentEvidence(
                evidence_id="ev-real",
                run_id="run-a",
                task_id="run-a-task",
                organization_id=org_a,
                source_type="search_result",
                source_uri="https://example.test/paper",
                snapshot_artifact_id="snap-real",
                content_sha256=digest,
                locator=f"bytes:0-{len(payload_bytes)}",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=len(payload_bytes),
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0,
            )
        )
        await db.commit()

    own = await client.get(
        "/api/v1/runs/run-a/evidence/ev-real/excerpt", headers=_as(ORG_A)
    )
    assert own.status_code == 200, own.text
    body = own.json()
    assert body["evidence_id"] == "ev-real"
    assert body["run_id"] == "run-a"
    assert body["content_sha256"] == digest
    assert body["locator"] == f"bytes:0-{len(payload_bytes)}"
    assert body["availability"] == "available"
    assert body["excerpt"] == payload_bytes.decode("utf-8")
    assert str(tmp_path) not in own.text and "file://" not in own.text

    foreign = await client.get(
        "/api/v1/runs/run-a/evidence/ev-real/excerpt", headers=_as(ORG_B)
    )
    missing = await client.get(
        "/api/v1/runs/run-a/evidence/no-such-ev/excerpt", headers=_as(ORG_A)
    )
    assert foreign.status_code == 404
    assert missing.status_code == 404

    unreadable = await client.get(
        "/api/v1/runs/run-a/evidence/run-a-evidence/excerpt", headers=_as(ORG_A)
    )
    assert unreadable.status_code == 200, unreadable.text
    assert unreadable.json()["availability"] == "unavailable"
    assert unreadable.json()["excerpt"] is None

    # Corrupting the snapshot file on disk fails digest verification and returns unavailable.
    snapshot_path = tmp_path / digest[:2] / digest
    snapshot_path.chmod(0o644)
    snapshot_path.write_bytes(b"Tampered snapshot bytes that do not match digest.")
    tampered = await client.get(
        "/api/v1/runs/run-a/evidence/ev-real/excerpt", headers=_as(ORG_A)
    )
    assert tampered.status_code == 200, tampered.text
    assert tampered.json()["availability"] == "unavailable"
    assert tampered.json()["excerpt"] is None


async def test_evidence_excerpt_redacts_secrets_and_enforces_run_and_size_bounds(
    seeded, tmp_path, monkeypatch
) -> None:
    from src.api.services import evidence_service
    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER, snapshot_digest

    client, factory = seeded
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))
    store = FilesystemSnapshotStore(root=tmp_path)
    secret_payload = (
        b"Benchmark note with key sk-live-secret999999 and "
        b"Authorization: Bearer tok-abcdef1234567890 in source."
    )
    secret_uri = store.put(secret_payload)
    secret_digest = snapshot_digest(secret_payload)

    other_payload = b"Evidence from a different run in the same org."
    other_uri = store.put(other_payload)
    other_digest = snapshot_digest(other_payload)

    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a")
        await _seed_run(db, ORG_A, "run-other")
        org_a = uuid.UUID(ORG_A)
        db.add(
            AgentArtifact(
                artifact_id="snap-secret",
                run_id="run-a",
                task_id="run-a-task",
                organization_id=org_a,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri=secret_uri,
                content_sha256=secret_digest,
                status="final",
                trust="external_untrusted",
                producer="search-evidence-recorder",
                producer_kind="system",
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentEvidence(
                evidence_id="ev-secret",
                run_id="run-a",
                task_id="run-a-task",
                organization_id=org_a,
                source_type="search_result",
                source_uri="https://example.test/secret-source",
                snapshot_artifact_id="snap-secret",
                content_sha256=secret_digest,
                locator=f"bytes:0-{len(secret_payload)}",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=len(secret_payload),
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0,
            )
        )
        # Cross-run snapshot artifact within the same org must be rejected.
        db.add(
            AgentArtifact(
                artifact_id="snap-other-run",
                run_id="run-other",
                task_id="run-other-task",
                organization_id=org_a,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri=other_uri,
                content_sha256=other_digest,
                status="final",
                trust="external_untrusted",
                producer="search-evidence-recorder",
                producer_kind="system",
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentEvidence(
                evidence_id="ev-cross-run",
                run_id="run-a",
                task_id="run-a-task",
                organization_id=org_a,
                source_type="search_result",
                source_uri="https://example.test/cross-run",
                snapshot_artifact_id="snap-other-run",
                content_sha256=other_digest,
                locator=f"bytes:0-{len(other_payload)}",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=len(other_payload),
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0,
            )
        )
        await db.commit()

    redacted_resp = await client.get(
        "/api/v1/runs/run-a/evidence/ev-secret/excerpt", headers=_as(ORG_A)
    )
    assert redacted_resp.status_code == 200, redacted_resp.text
    redacted_body = redacted_resp.json()
    assert redacted_body["availability"] == "available"
    assert redacted_body["content_sha256"] == secret_digest
    assert REDACTION_MARKER in redacted_body["excerpt"]
    assert "sk-live-secret999999" not in redacted_resp.text
    assert "tok-abcdef1234567890" not in redacted_resp.text

    cross_run = await client.get(
        "/api/v1/runs/run-a/evidence/ev-cross-run/excerpt", headers=_as(ORG_A)
    )
    assert cross_run.status_code == 200, cross_run.text
    assert cross_run.json()["availability"] == "unavailable"
    assert cross_run.json()["excerpt"] is None

    monkeypatch.setattr(evidence_service, "MAX_SNAPSHOT_BYTES", 16)
    oversized = await client.get(
        "/api/v1/runs/run-a/evidence/ev-secret/excerpt", headers=_as(ORG_A)
    )
    assert oversized.status_code == 200, oversized.text
    assert oversized.json()["availability"] == "unavailable"
    assert oversized.json()["excerpt"] is None


async def test_run_read_bounds_inline_report_content_and_caches_registry(
    seeded, monkeypatch
) -> None:
    import hashlib
    import json

    from src.api.services import run_read_service
    from src.core.evaluation import registry as eval_registry
    from src.repositories.claim_support_repository import ClaimSupportRepository

    client, factory = seeded
    monkeypatch.setattr(run_read_service, "MAX_INLINE_ARTIFACT_CONTENT_BYTES", 64)
    large_report = json.dumps({"summary": "x" * 200}, sort_keys=True)
    large_digest = hashlib.sha256(large_report.encode("utf-8")).hexdigest()

    async with factory() as db:
        await _seed_run(db, ORG_A, "run-a", evaluate="passed")
        org_a = uuid.UUID(ORG_A)
        db.add(
            AgentArtifact(
                artifact_id="run-a-large-report",
                run_id="run-a",
                task_id="run-a-task",
                organization_id=org_a,
                kind="research_report",
                media_type="application/json",
                storage_uri="inline://run-a-large-report",
                content_sha256=large_digest,
                status="final",
                trust="derived_untrusted",
                producer="direct_execution_service",
                producer_kind="system",
                metadata_={"content": large_report},
                created_at=T0 + timedelta(seconds=5),
                updated_at=T0 + timedelta(seconds=5),
            )
        )
        for idx in range(3):
            db.add(
                AgentClaimSupport(
                    claim_support_id=f"cs-bound-{idx}",
                    run_id="run-a",
                    artifact_id="run-a-large-report",
                    claim_id=f"char:{idx}-{idx + 5}",
                    organization_id=org_a,
                    claim_text=f"Bounded claim {idx}.",
                    status="unsupported",
                    evidence_ids=[],
                    evidence_count=0,
                    absent_evidence_reason="not_attempted",
                    evaluator_id="claim_support_resolver",
                    evaluator_version="1",
                    producer_kind="system",
                    explanation="Initial pass.",
                    evaluated_at=T0 + timedelta(seconds=idx),
                    recorded_at=T0 + timedelta(seconds=idx),
                )
            )
        await db.commit()

        limited = await ClaimSupportRepository(db).list_claim_supports_for_run(
            "run-a", organization_id=org_a, limit=2
        )
        assert len(limited) == 2

    artifacts = await client.get("/api/v1/runs/run-a/artifacts", headers=_as(ORG_A))
    assert artifacts.status_code == 200, artifacts.text
    report_view = next(
        a for a in artifacts.json()["items"] if a["artifact_id"] == "run-a-large-report"
    )
    assert report_view["content"] is None

    eval_registry._REGISTRY_CACHE.clear()
    first = eval_registry.cached_default_registry()
    second = eval_registry.cached_default_registry()
    assert first is second


async def _seed_uploaded_evidence(
    db: AsyncSession,
    *,
    org: str,
    run_id: str,
    text: str,
    key: str,
    locator: str | None = None,
) -> tuple[UploadedDocument, Any]:
    import hashlib

    from src.core.acquisition.pdf_text import ExtractedText
    from src.core.memory_encryption import MemoryEncryption
    from src.repositories.uploaded_document_repository import UploadedDocumentRepository
    from src.services.document_evidence_service import attach_document_as_evidence

    await _seed_run(db, org, run_id, status="running")

    org_id = uuid.UUID(org)
    user_id = uuid.UUID("00000000-0000-0000-0000-000000000001")
    cipher = MemoryEncryption(key, env_fallback=False)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    extracted = ExtractedText(
        text=text,
        pages=(),
        text_sha256=digest,
        source_sha256=digest,
    )
    doc = await UploadedDocumentRepository(db, cipher).create(
        organization_id=org_id,
        user_id=user_id,
        filename="manuscript.txt",
        media_type="plain",
        extracted=extracted,
        extractor_version="test-1",
        invisible_chars_removed=0,
        declared_authors=[],
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    attached = await attach_document_as_evidence(
        db,
        cipher=cipher,
        organization_id=org_id,
        user_id=user_id,
        document_id=doc.id,
        run_id=run_id,
        locator=locator,
    )
    await db.commit()
    return doc, attached


async def test_uploaded_document_evidence_excerpt_honours_locator_and_hides_uri(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    full_text = (
        "PREFIX_OUTSIDE_SPAN|Cited clinical outcome is 18 percent.|SUFFIX_OUTSIDE_SPAN"
    )
    span_start = len("PREFIX_OUTSIDE_SPAN|")
    span_end = span_start + len("Cited clinical outcome is 18 percent.")
    locator = f"char:{span_start}-{span_end}"

    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-loc",
            text=full_text,
            key=key,
            locator=locator,
        )

    resp = await client.get(
        f"/api/v1/runs/run-upload-loc/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["evidence_id"] == attached.evidence_id
    assert body["run_id"] == "run-upload-loc"
    assert body["locator"] == locator
    assert body["content_sha256"] == attached.content_sha256
    assert body["availability"] == "available"
    assert body["excerpt"] == "Cited clinical outcome is 18 percent."
    assert "PREFIX_OUTSIDE_SPAN" not in body["excerpt"]
    assert "SUFFIX_OUTSIDE_SPAN" not in body["excerpt"]
    assert "storage_uri" not in body
    assert "source_uri" not in body
    assert "uploaded-document://" not in resp.text
    assert resp.headers.get("cache-control") == "no-store"


async def test_uploaded_document_evidence_excerpt_redacts_configured_secrets(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER

    client, factory = seeded
    key = Fernet.generate_key().decode()
    configured_secret = "configured-upload-secret-99887766"
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", configured_secret)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    text = (
        f"Uploaded note containing {configured_secret} and "
        "sk-live-secret999999 in prose."
    )
    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-secret",
            text=text,
            key=key,
        )

    resp = await client.get(
        f"/api/v1/runs/run-upload-secret/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["availability"] == "available"
    assert REDACTION_MARKER in body["excerpt"]
    assert configured_secret not in resp.text
    assert "sk-live-secret999999" not in resp.text


async def test_uploaded_document_evidence_excerpt_truncates_to_max_chars(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.api.services.evidence_service import MAX_EXCERPT_CHARS
    from src.core.config import settings

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    long_text = "x" * (MAX_EXCERPT_CHARS + 500)
    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-cap",
            text=long_text,
            key=key,
        )

    resp = await client.get(
        f"/api/v1/runs/run-upload-cap/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["availability"] == "available"
    assert len(body["excerpt"]) == MAX_EXCERPT_CHARS
    assert body["excerpt"] == long_text[:MAX_EXCERPT_CHARS]


async def test_uploaded_document_evidence_excerpt_returns_unavailable_when_invalidated(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings
    from src.repositories.artifact_repository import ArtifactRepository

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    async with factory() as db:
        doc, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-invalidate",
            text="Temporary uploaded text scheduled for invalidation.",
            key=key,
        )

    before = await client.get(
        f"/api/v1/runs/run-upload-invalidate/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert before.status_code == 200, before.text
    assert before.json()["availability"] == "available"

    async with factory() as db:
        await ArtifactRepository(db).invalidate_upload_artifacts(
            uuid.UUID(ORG_A), [doc.id], trigger="user_delete"
        )
        await db.commit()

    invalidated = await client.get(
        f"/api/v1/runs/run-upload-invalidate/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert invalidated.status_code == 200, invalidated.text
    assert invalidated.json()["availability"] == "unavailable"
    assert invalidated.json()["excerpt"] is None


async def test_uploaded_document_evidence_excerpt_returns_unavailable_when_deleted_with_final_artifact(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet
    from sqlalchemy import delete

    from src.core.config import settings

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    async with factory() as db:
        doc, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-deleted",
            text="Uploaded text removed while artifact remains final.",
            key=key,
        )

    async with factory() as db:
        await db.execute(delete(UploadedDocument).where(UploadedDocument.id == doc.id))
        await db.commit()

    purged = await client.get(
        f"/api/v1/runs/run-upload-deleted/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert purged.status_code == 200, purged.text
    assert purged.json()["availability"] == "unavailable"
    assert purged.json()["excerpt"] is None


async def test_uploaded_document_evidence_excerpt_returns_unavailable_when_expired_with_final_artifact(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet
    from sqlalchemy import update

    from src.core.config import settings

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    async with factory() as db:
        doc, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-expired",
            text="Uploaded text past retention expiry before sweep.",
            key=key,
        )

    async with factory() as db:
        await db.execute(
            update(UploadedDocument)
            .where(UploadedDocument.id == doc.id)
            .values(expires_at=datetime.now(UTC) - timedelta(minutes=5))
        )
        await db.commit()

    expired = await client.get(
        f"/api/v1/runs/run-upload-expired/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert expired.status_code == 200, expired.text
    assert expired.json()["availability"] == "unavailable"
    assert expired.json()["excerpt"] is None


async def test_uploaded_document_evidence_excerpt_returns_unavailable_on_digest_mismatch(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet
    from sqlalchemy import update

    from src.core.config import settings
    from src.core.memory_encryption import MemoryEncryption

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    async with factory() as db:
        doc, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-tamper",
            text="Original uploaded manuscript text.",
            key=key,
        )

    before = await client.get(
        f"/api/v1/runs/run-upload-tamper/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert before.status_code == 200, before.text
    assert before.json()["availability"] == "available"

    async with factory() as db:
        tampered_enc = MemoryEncryption(key, env_fallback=False).encrypt_text(
            "Tampered uploaded manuscript text."
        )
        await db.execute(
            update(UploadedDocument)
            .where(UploadedDocument.id == doc.id)
            .values(text_enc=tampered_enc)
        )
        await db.commit()

    resp = await client.get(
        f"/api/v1/runs/run-upload-tamper/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["availability"] == "unavailable"
    assert resp.json()["excerpt"] is None


async def test_uploaded_document_evidence_excerpt_returns_404_for_wrong_run_or_org(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    async with factory() as db:
        await _seed_run(db, ORG_A, "run-upload-other", status="running")
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-owner",
            text="Tenant-scoped uploaded manuscript.",
            key=key,
        )

    wrong_org = await client.get(
        f"/api/v1/runs/run-upload-owner/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_B),
    )
    wrong_run = await client.get(
        f"/api/v1/runs/run-upload-other/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert wrong_org.status_code == 404
    assert wrong_org.headers.get("cache-control") == "no-store"
    assert wrong_run.status_code == 404
    assert wrong_run.headers.get("cache-control") == "no-store"

    ev_list = await client.get(
        "/api/v1/runs/run-upload-owner/evidence",
        headers=_as(ORG_A),
    )
    assert ev_list.status_code == 200
    assert ev_list.headers.get("cache-control") == "no-store"


async def test_uploaded_document_evidence_excerpt_returns_503_when_encryption_key_missing(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-nokey",
            text="Encrypted manuscript needing key.",
            key=key,
        )

    before = await client.get(
        f"/api/v1/runs/run-upload-nokey/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert before.status_code == 200, before.text
    assert before.json()["availability"] == "available"

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", "")
    resp = await client.get(
        f"/api/v1/runs/run-upload-nokey/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 503, resp.text
    assert resp.headers.get("cache-control") == "no-store"
    assert "document_storage_unavailable" in resp.text

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    recovered = await client.get(
        f"/api/v1/runs/run-upload-nokey/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["availability"] == "available"


async def test_uploaded_document_evidence_excerpt_redacts_rotated_keys_and_configured_provider_keys(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings

    client, factory = seeded
    old_key = Fernet.generate_key().decode()
    new_key = Fernet.generate_key().decode()
    mem_old = Fernet.generate_key().decode()
    mem_new = Fernet.generate_key().decode()
    gemini_secret = "gemini-configured-secret-11223344"
    tavily_secret = "tvly-env-only-secret-55667788"

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", f" {new_key} , {old_key} ")
    monkeypatch.setattr(settings, "MEMORY_ENCRYPTION_KEY", f"{mem_new},{mem_old}")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", gemini_secret)
    monkeypatch.setenv("TAVILY_API_KEY", tavily_secret)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    text = (
        f"Keys {old_key} {new_key} {mem_old} {gemini_secret} {tavily_secret} in upload."
    )
    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-rotated",
            text=text,
            key=old_key,
        )

    resp = await client.get(
        f"/api/v1/runs/run-upload-rotated/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["availability"] == "available"
    for secret in (old_key, new_key, mem_old, gemini_secret, tavily_secret):
        assert secret not in resp.text


async def test_uploaded_document_evidence_excerpt_redacts_before_truncating_boundary_secret(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.api.services.evidence_service import MAX_EXCERPT_CHARS
    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER

    client, factory = seeded
    key = Fernet.generate_key().decode()
    boundary_secret = "opaque-boundary-secret-token-778899"
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", boundary_secret)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    prefix = "p" * (MAX_EXCERPT_CHARS - 6)
    text = f"{prefix}{boundary_secret}tail"
    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-boundary",
            text=text,
            key=key,
        )

    resp = await client.get(
        f"/api/v1/runs/run-upload-boundary/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["availability"] == "available"
    assert len(body["excerpt"]) == MAX_EXCERPT_CHARS
    assert body["excerpt"] == f"{prefix}{REDACTION_MARKER}"[:MAX_EXCERPT_CHARS]
    assert "opaque" not in body["excerpt"]


async def test_uploaded_document_evidence_excerpt_returns_503_on_malformed_key_and_unavailable_on_wrong_key(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings

    client, factory = seeded
    key = Fernet.generate_key().decode()
    unrelated_key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-badkey",
            text="Encrypted manuscript text.",
            key=key,
        )

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", "not-a-valid-fernet-key")
    malformed_resp = await client.get(
        f"/api/v1/runs/run-upload-badkey/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert malformed_resp.status_code == 503, malformed_resp.text
    assert malformed_resp.headers.get("cache-control") == "no-store"
    assert "document_storage_unavailable" in malformed_resp.text

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", unrelated_key)
    wrong_key_resp = await client.get(
        f"/api/v1/runs/run-upload-badkey/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert wrong_key_resp.status_code == 200, wrong_key_resp.text
    assert wrong_key_resp.json()["availability"] == "unavailable"
    assert wrong_key_resp.json()["excerpt"] is None


async def test_uploaded_document_evidence_excerpt_blocks_cross_org_upload_uri(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.acquisition.snapshots import UPLOADED_DOCUMENT_URI_PREFIX
    from src.core.config import settings

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    async with factory() as db:
        org_b_doc, org_b_attached = await _seed_uploaded_evidence(
            db,
            org=ORG_B,
            run_id="run-org-b-source",
            text="Private org B uploaded manuscript.",
            key=key,
        )
        await _seed_run(db, ORG_A, "run-org-a-forged", status="running")
        org_a = uuid.UUID(ORG_A)
        db.add(
            AgentArtifact(
                artifact_id="snap-cross-org-upload",
                run_id="run-org-a-forged",
                task_id="run-org-a-forged-task",
                organization_id=org_a,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri=f"{UPLOADED_DOCUMENT_URI_PREFIX}{org_b_doc.id}",
                content_sha256=org_b_attached.content_sha256,
                status="final",
                trust="user_supplied",
                producer="document-evidence-service",
                producer_kind="system",
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentEvidence(
                evidence_id="ev-cross-org-upload",
                run_id="run-org-a-forged",
                task_id="run-org-a-forged-task",
                organization_id=org_a,
                source_type="uploaded_document",
                source_uri=org_b_attached.source_uri,
                snapshot_artifact_id="snap-cross-org-upload",
                content_sha256=org_b_attached.content_sha256,
                locator=org_b_attached.locator,
                locator_scheme="char",
                locator_start=0,
                locator_end=len("Private org B uploaded manuscript."),
                trust="user_supplied",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0,
            )
        )
        await db.commit()

    resp = await client.get(
        "/api/v1/runs/run-org-a-forged/evidence/ev-cross-org-upload/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["availability"] == "unavailable"
    assert resp.json()["excerpt"] is None
    assert "Private org B" not in resp.text


async def test_uploaded_document_evidence_excerpt_redacts_password_only_redis_uri(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    text = "Broker config: redis://:example-password@redis:6379/0 in production."
    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-redis-uri",
            text=text,
            key=key,
        )

    resp = await client.get(
        f"/api/v1/runs/run-upload-redis-uri/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["availability"] == "available"
    assert (
        body["excerpt"]
        == f"Broker config: {REDACTION_MARKER}redis:6379/0 in production."
    )
    assert "example-password" not in resp.text


async def test_uploaded_document_evidence_excerpt_masks_locator_slicing_inside_configured_secret(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER

    client, factory = seeded
    key = Fernet.generate_key().decode()
    secret = "example-password"
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", secret)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    cases = (
        ("run-upload-slice-exact", secret, "char:0-9", REDACTION_MARKER, "example-p"),
        (
            "run-upload-slice-end",
            f"prefix {secret} suffix",
            "char:0-14",
            f"prefix {REDACTION_MARKER}",
            "example",
        ),
        (
            "run-upload-slice-start",
            f"prefix {secret} suffix",
            "char:15-30",
            f"{REDACTION_MARKER} suffix",
            "password",
        ),
        (
            "run-upload-slice-mid",
            f"prefix {secret} suffix",
            "char:10-18",
            REDACTION_MARKER,
            "ple-pass",
        ),
        (
            "run-upload-slice-outside",
            f"prefix {secret} suffix",
            "char:0-6",
            "prefix",
            secret,
        ),
    )

    for run_id, text, locator, expected, forbidden in cases:
        async with factory() as db:
            _, attached = await _seed_uploaded_evidence(
                db,
                org=ORG_A,
                run_id=run_id,
                text=text,
                key=key,
                locator=locator,
            )

        resp = await client.get(
            f"/api/v1/runs/{run_id}/evidence/{attached.evidence_id}/excerpt",
            headers=_as(ORG_A),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["availability"] == "available"
        assert body["excerpt"] == expected, f"locator={locator!r}"
        assert forbidden not in body["excerpt"]


async def test_file_snapshot_evidence_excerpt_masks_locator_slicing_inside_configured_secret(
    seeded, tmp_path, monkeypatch
) -> None:
    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER, snapshot_digest

    client, factory = seeded
    secret = "example-password"
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", secret)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    raw = f"prefix {secret} suffix".encode()
    store = FilesystemSnapshotStore(root=tmp_path)
    storage_uri = store.put(raw)
    digest = snapshot_digest(raw)

    async with factory() as db:
        await _seed_run(db, ORG_A, "run-file-slice-secret", status="succeeded")
        org_a = uuid.UUID(ORG_A)
        db.add(
            AgentArtifact(
                artifact_id="snap-file-slice-secret",
                run_id="run-file-slice-secret",
                task_id="run-file-slice-secret-task",
                organization_id=org_a,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri=storage_uri,
                content_sha256=digest,
                status="final",
                trust="external_untrusted",
                producer="web-fetch",
                producer_kind="system",
                created_at=T0,
                updated_at=T0,
            )
        )
        for ev_id, locator, start, end in (
            ("ev-file-end", "bytes:0-14", 0, 14),
            ("ev-file-start", "bytes:15-30", 15, 30),
        ):
            db.add(
                AgentEvidence(
                    evidence_id=ev_id,
                    run_id="run-file-slice-secret",
                    task_id="run-file-slice-secret-task",
                    organization_id=org_a,
                    source_type="search_result",
                    source_uri="https://example.test/page",
                    snapshot_artifact_id="snap-file-slice-secret",
                    content_sha256=digest,
                    locator=locator,
                    locator_scheme="bytes",
                    locator_start=start,
                    locator_end=end,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0,
                )
            )
        await db.commit()

    end_resp = await client.get(
        "/api/v1/runs/run-file-slice-secret/evidence/ev-file-end/excerpt",
        headers=_as(ORG_A),
    )
    start_resp = await client.get(
        "/api/v1/runs/run-file-slice-secret/evidence/ev-file-start/excerpt",
        headers=_as(ORG_A),
    )
    assert end_resp.status_code == 200, end_resp.text
    assert start_resp.status_code == 200, start_resp.text
    assert end_resp.json()["excerpt"] == f"prefix {REDACTION_MARKER}"
    assert start_resp.json()["excerpt"] == f"{REDACTION_MARKER} suffix"


async def test_uploaded_document_evidence_excerpt_redacts_configured_db_and_redis_url_passwords(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER

    client, factory = seeded
    key = Fernet.generate_key().decode()
    db_password = "example-db-password"
    maint_password = "example-maint-password"
    redis_password = "example-redis-password"
    encoded_redis_raw = "example-enc%40password"
    encoded_redis_decoded = "example-enc@password"

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(
        settings,
        "DATABASE_URL",
        f"postgresql+asyncpg://cerebro:{db_password}@db.internal:5432/cerebro",
    )
    monkeypatch.setattr(
        settings,
        "MAINTENANCE_DATABASE_URL",
        f"postgresql+asyncpg://maint:{maint_password}@db.internal:5432/cerebro",
    )
    monkeypatch.setattr(
        settings,
        "REDIS_URL",
        f"redis://:{redis_password}@redis.internal:6379/0",
    )
    monkeypatch.setenv(
        "REDIS_URL",
        f"rediss://default:{encoded_redis_raw}@redis.internal:6380/0",
    )
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    full_text = (
        f"Secrets {db_password} {maint_password} "
        f"{redis_password} {encoded_redis_raw} {encoded_redis_decoded} end."
    )
    slice_text = f"prefix {redis_password} suffix"
    slice_end = len("prefix ") + 10  # ends inside redis_password

    async with factory() as db:
        _, full_attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-url-pw-full",
            text=full_text,
            key=key,
        )
        _, slice_attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-url-pw-slice",
            text=slice_text,
            key=key,
            locator=f"char:0-{slice_end}",
        )

    full_resp = await client.get(
        f"/api/v1/runs/run-upload-url-pw-full/evidence/{full_attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert full_resp.status_code == 200, full_resp.text
    full_body = full_resp.json()
    assert full_body["availability"] == "available"
    assert (
        full_body["excerpt"]
        == f"Secrets {REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} end."
    )
    for secret in (
        db_password,
        maint_password,
        redis_password,
        encoded_redis_raw,
        encoded_redis_decoded,
    ):
        assert secret not in full_resp.text

    slice_resp = await client.get(
        f"/api/v1/runs/run-upload-url-pw-slice/evidence/{slice_attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert slice_resp.status_code == 200, slice_resp.text
    slice_body = slice_resp.json()
    assert slice_body["availability"] == "available"
    assert slice_body["excerpt"] == f"prefix {REDACTION_MARKER}"
    assert redis_password[:10] not in slice_resp.text


async def test_uploaded_document_evidence_excerpt_ignores_short_or_malformed_url_passwords(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "REDIS_URL", "redis://:short@redis.internal:6379/0")
    monkeypatch.setattr(settings, "MAINTENANCE_DATABASE_URL", "http://[invalid-ipv6")
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    text = "Clean clinical note with short word inside."
    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-url-pw-edge",
            text=text,
            key=key,
        )

    resp = await client.get(
        f"/api/v1/runs/run-upload-url-pw-edge/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["availability"] == "available"
    assert body["excerpt"] == text


async def test_uploaded_document_evidence_excerpt_redacts_db_url_passwords_with_hash_full_and_clipped(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER, snapshot_digest

    client, factory = seeded
    key = Fernet.generate_key().decode()
    literal_hash_pw = "example#password"
    literal_hash_encoded = "example%23password"
    encoded_maint_raw = "maint%23password"
    encoded_maint_decoded = "maint#password"
    env_hash_raw = "eval%23pass#word"
    env_hash_decoded = "eval#pass#word"
    env_hash_encoded = "eval%23pass%23word"

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(
        settings,
        "DATABASE_URL",
        f"postgresql+asyncpg://cerebro:{literal_hash_pw}@db.internal:5432/cerebro",
    )
    monkeypatch.setattr(
        settings,
        "MAINTENANCE_DATABASE_URL",
        f"postgresql+asyncpg://maint:{encoded_maint_raw}@db.internal:5432/cerebro",
    )
    monkeypatch.setenv(
        "EVAL_RUN_DATABASE_URL",
        f"postgresql+asyncpg://eval:{env_hash_raw}@db.internal:5432/cerebro",
    )
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    full_text = (
        f"Secrets {literal_hash_pw} {literal_hash_encoded} "
        f"{encoded_maint_raw} {encoded_maint_decoded} "
        f"{env_hash_raw} {env_hash_decoded} {env_hash_encoded} end."
    )
    clipped_cases = (
        (
            "run-upload-hash-pw-clip-end",
            f"prefix {literal_hash_pw} suffix",
            f"char:0-{len('prefix example#p')}",
            f"prefix {REDACTION_MARKER}",
            "example#p",
        ),
        (
            "run-upload-hash-pw-clip-start",
            f"prefix {literal_hash_pw} suffix",
            f"char:{len('prefix example#')}-{len(f'prefix {literal_hash_pw} suffix')}",
            f"{REDACTION_MARKER} suffix",
            "password",
        ),
        (
            "run-upload-hash-pw-clip-encoded",
            f"prefix {literal_hash_encoded} suffix",
            f"char:0-{len('prefix example%23p')}",
            f"prefix {REDACTION_MARKER}",
            "example%23p",
        ),
        (
            "run-upload-hash-pw-clip-decoded",
            f"prefix {encoded_maint_decoded} suffix",
            f"char:0-{len('prefix maint#p')}",
            f"prefix {REDACTION_MARKER}",
            "maint#p",
        ),
    )

    async with factory() as db:
        _, full_attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-hash-pw-full",
            text=full_text,
            key=key,
        )
        clipped_attached = []
        for run_id, text, locator, expected, forbidden in clipped_cases:
            _, attached = await _seed_uploaded_evidence(
                db,
                org=ORG_A,
                run_id=run_id,
                text=text,
                key=key,
                locator=locator,
            )
            clipped_attached.append((run_id, attached.evidence_id, expected, forbidden))

        raw_file = f"prefix {literal_hash_pw} suffix".encode()
        store = FilesystemSnapshotStore(root=tmp_path)
        file_uri = store.put(raw_file)
        file_digest = snapshot_digest(raw_file)
        await _seed_run(db, ORG_A, "run-file-hash-pw-clip", status="succeeded")
        org_a = uuid.UUID(ORG_A)
        db.add(
            AgentArtifact(
                artifact_id="snap-file-hash-pw-clip",
                run_id="run-file-hash-pw-clip",
                task_id="run-file-hash-pw-clip-task",
                organization_id=org_a,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri=file_uri,
                content_sha256=file_digest,
                status="final",
                trust="external_untrusted",
                producer="web-fetch",
                producer_kind="system",
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentEvidence(
                evidence_id="ev-file-hash-pw-clip",
                run_id="run-file-hash-pw-clip",
                task_id="run-file-hash-pw-clip-task",
                organization_id=org_a,
                source_type="search_result",
                source_uri="https://example.test/hash-pw",
                snapshot_artifact_id="snap-file-hash-pw-clip",
                content_sha256=file_digest,
                locator=f"bytes:0-{len('prefix example#p')}",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=len("prefix example#p"),
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0,
            )
        )
        await db.commit()

    full_resp = await client.get(
        f"/api/v1/runs/run-upload-hash-pw-full/evidence/{full_attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert full_resp.status_code == 200, full_resp.text
    full_body = full_resp.json()
    assert full_body["availability"] == "available"
    assert full_body["excerpt"] == (
        f"Secrets {REDACTION_MARKER} {REDACTION_MARKER} "
        f"{REDACTION_MARKER} {REDACTION_MARKER} "
        f"{REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} end."
    )
    for secret in (
        literal_hash_pw,
        literal_hash_encoded,
        encoded_maint_raw,
        encoded_maint_decoded,
        env_hash_raw,
        env_hash_decoded,
        env_hash_encoded,
    ):
        assert secret not in full_resp.text

    for run_id, evidence_id, expected, forbidden in clipped_attached:
        resp = await client.get(
            f"/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt",
            headers=_as(ORG_A),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["availability"] == "available"
        assert body["excerpt"] == expected, run_id
        assert forbidden not in resp.text

    file_resp = await client.get(
        "/api/v1/runs/run-file-hash-pw-clip/evidence/ev-file-hash-pw-clip/excerpt",
        headers=_as(ORG_A),
    )
    assert file_resp.status_code == 200, file_resp.text
    assert file_resp.json()["availability"] == "available"
    assert file_resp.json()["excerpt"] == f"prefix {REDACTION_MARKER}"
    assert "example#p" not in file_resp.text


async def test_uploaded_document_evidence_excerpt_redacts_query_password_and_at_username_raw_spelling(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER, snapshot_digest

    client, factory = seeded
    key = Fernet.generate_key().decode()
    query_encoded_raw = "example%23password"
    query_decoded = "example#password"
    query_noncanonical_raw = "maint%61%23password"
    query_noncanonical_decoded = "mainta#password"
    query_noncanonical_encoded = "mainta%23password"
    query_plus_raw = "eval+query%23pw"
    query_plus_space_decoded = "eval query#pw"
    query_plus_space_encoded = "eval%20query%23pw"
    at_user_raw_pw = "unenc%61t#pw"
    at_user_decoded_pw = "unencat#pw"
    at_user_encoded_pw = "unencat%23pw"

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(
        settings,
        "DATABASE_URL",
        f"postgresql+asyncpg://cerebro@db.internal:5432/cerebro?ssl=require&password={query_encoded_raw}",
    )
    monkeypatch.setattr(
        settings,
        "MAINTENANCE_DATABASE_URL",
        f"postgresql+asyncpg://maint@db.internal:5432/cerebro?password={query_noncanonical_raw}&timeout=5",
    )
    monkeypatch.setenv(
        "EVAL_RUN_DATABASE_URL",
        f"postgresql+asyncpg://eval@db.internal:5432/cerebro?password={query_plus_raw}",
    )
    monkeypatch.setattr(
        settings,
        "REDIS_URL",
        f"postgresql+asyncpg://alice@corp:{at_user_raw_pw}@db.internal:5432/cerebro",
    )
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    full_text = (
        f"Secrets {query_encoded_raw} {query_decoded} "
        f"{query_noncanonical_raw} {query_noncanonical_decoded} {query_noncanonical_encoded} "
        f"{query_plus_raw} {query_plus_space_decoded} {query_plus_space_encoded} "
        f"{at_user_raw_pw} {at_user_decoded_pw} {at_user_encoded_pw} end."
    )
    clipped_cases = (
        (
            "run-upload-qpw-clip-raw",
            f"prefix {query_encoded_raw} suffix",
            f"char:0-{len('prefix example%23p')}",
            f"prefix {REDACTION_MARKER}",
            "example%23p",
        ),
        (
            "run-upload-qpw-clip-decoded",
            f"prefix {query_decoded} suffix",
            f"char:{len('prefix example#')}-{len(f'prefix {query_decoded} suffix')}",
            f"{REDACTION_MARKER} suffix",
            "password",
        ),
        (
            "run-upload-qpw-clip-noncanonical",
            f"prefix {query_noncanonical_raw} suffix",
            f"char:0-{len('prefix maint%61%23p')}",
            f"prefix {REDACTION_MARKER}",
            "maint%61%23p",
        ),
        (
            "run-upload-at-user-clip-raw",
            f"prefix {at_user_raw_pw} suffix",
            f"char:0-{len('prefix unenc%61t')}",
            f"prefix {REDACTION_MARKER}",
            "unenc%61t",
        ),
    )

    async with factory() as db:
        _, full_attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-qpw-full",
            text=full_text,
            key=key,
        )
        clipped_attached = []
        for run_id, text, locator, expected, forbidden in clipped_cases:
            _, attached = await _seed_uploaded_evidence(
                db,
                org=ORG_A,
                run_id=run_id,
                text=text,
                key=key,
                locator=locator,
            )
            clipped_attached.append((run_id, attached.evidence_id, expected, forbidden))

        raw_file = f"prefix {query_decoded} suffix".encode()
        store = FilesystemSnapshotStore(root=tmp_path)
        file_uri = store.put(raw_file)
        file_digest = snapshot_digest(raw_file)
        await _seed_run(db, ORG_A, "run-file-qpw-clip", status="succeeded")
        org_a = uuid.UUID(ORG_A)
        db.add(
            AgentArtifact(
                artifact_id="snap-file-qpw-clip",
                run_id="run-file-qpw-clip",
                task_id="run-file-qpw-clip-task",
                organization_id=org_a,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri=file_uri,
                content_sha256=file_digest,
                status="final",
                trust="external_untrusted",
                producer="web-fetch",
                producer_kind="system",
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentEvidence(
                evidence_id="ev-file-qpw-clip",
                run_id="run-file-qpw-clip",
                task_id="run-file-qpw-clip-task",
                organization_id=org_a,
                source_type="search_result",
                source_uri="https://example.test/qpw",
                snapshot_artifact_id="snap-file-qpw-clip",
                content_sha256=file_digest,
                locator=f"bytes:0-{len('prefix example#p')}",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=len("prefix example#p"),
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0,
            )
        )
        await db.commit()

    full_resp = await client.get(
        f"/api/v1/runs/run-upload-qpw-full/evidence/{full_attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert full_resp.status_code == 200, full_resp.text
    full_body = full_resp.json()
    assert full_body["availability"] == "available"
    assert full_body["excerpt"] == (
        f"Secrets {REDACTION_MARKER} {REDACTION_MARKER} "
        f"{REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} "
        f"{REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} "
        f"{REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} end."
    )
    for secret in (
        query_encoded_raw,
        query_decoded,
        query_noncanonical_raw,
        query_noncanonical_decoded,
        query_noncanonical_encoded,
        query_plus_raw,
        query_plus_space_decoded,
        query_plus_space_encoded,
        at_user_raw_pw,
        at_user_decoded_pw,
        at_user_encoded_pw,
    ):
        assert secret not in full_resp.text

    for run_id, evidence_id, expected, forbidden in clipped_attached:
        resp = await client.get(
            f"/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt",
            headers=_as(ORG_A),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["availability"] == "available"
        assert body["excerpt"] == expected, run_id
        assert forbidden not in resp.text

    file_resp = await client.get(
        "/api/v1/runs/run-file-qpw-clip/evidence/ev-file-qpw-clip/excerpt",
        headers=_as(ORG_A),
    )
    assert file_resp.status_code == 200, file_resp.text
    assert file_resp.json()["availability"] == "available"
    assert file_resp.json()["excerpt"] == f"prefix {REDACTION_MARKER}"
    assert "example#p" not in file_resp.text


async def test_evidence_excerpt_redacts_locator_boundary_bearer_before_cap(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.api.services.evidence_service import MAX_EXCERPT_CHARS
    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER, snapshot_digest

    client, factory = seeded
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    # Full snapshot starts with "fooBearer ..." so full-snapshot redaction misses \bbearer;
    # slicing at offset 3 creates a word boundary, and the tail extends past MAX_EXCERPT_CHARS.
    bearer_token = "example-bearer-value-0001"
    tail_pad = "z" * (MAX_EXCERPT_CHARS + 32)
    upload_text = f"fooBearer {bearer_token} {tail_pad}"
    file_raw = f"fooBearer {bearer_token} tail".encode()

    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-bearer-boundary",
            text=upload_text,
            key=key,
            locator=f"char:3-{len(upload_text)}",
        )
        store = FilesystemSnapshotStore(root=tmp_path)
        file_uri = store.put(file_raw)
        file_digest = snapshot_digest(file_raw)
        await _seed_run(db, ORG_A, "run-file-bearer-boundary", status="succeeded")
        org_a = uuid.UUID(ORG_A)
        db.add(
            AgentArtifact(
                artifact_id="snap-file-bearer-boundary",
                run_id="run-file-bearer-boundary",
                task_id="run-file-bearer-boundary-task",
                organization_id=org_a,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri=file_uri,
                content_sha256=file_digest,
                status="final",
                trust="external_untrusted",
                producer="web-fetch",
                producer_kind="system",
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentEvidence(
                evidence_id="ev-file-bearer-boundary",
                run_id="run-file-bearer-boundary",
                task_id="run-file-bearer-boundary-task",
                organization_id=org_a,
                source_type="search_result",
                source_uri="https://example.test/bearer-boundary",
                snapshot_artifact_id="snap-file-bearer-boundary",
                content_sha256=file_digest,
                locator=f"bytes:3-{len(file_raw)}",
                locator_scheme="bytes",
                locator_start=3,
                locator_end=len(file_raw),
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0,
            )
        )
        await db.commit()

    upload_resp = await client.get(
        f"/api/v1/runs/run-upload-bearer-boundary/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert upload_resp.status_code == 200, upload_resp.text
    upload_body = upload_resp.json()
    assert upload_body["availability"] == "available"
    assert len(upload_body["excerpt"]) == MAX_EXCERPT_CHARS
    assert upload_body["excerpt"].startswith(f"{REDACTION_MARKER} z")
    assert bearer_token not in upload_resp.text

    file_resp = await client.get(
        "/api/v1/runs/run-file-bearer-boundary/evidence/ev-file-bearer-boundary/excerpt",
        headers=_as(ORG_A),
    )
    assert file_resp.status_code == 200, file_resp.text
    file_body = file_resp.json()
    assert file_body["availability"] == "available"
    assert file_body["excerpt"] == f"{REDACTION_MARKER} tail"
    assert bearer_token not in file_resp.text

    # Tight cap (< len("Bearer ") + 16) proves re-redaction runs BEFORE capping;
    # redacting after capping would see only 9 token chars and leak the prefix.
    import src.api.services.evidence_service as evidence_service_mod

    monkeypatch.setattr(evidence_service_mod, "MAX_EXCERPT_CHARS", 16)
    capped_upload = await client.get(
        f"/api/v1/runs/run-upload-bearer-boundary/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert capped_upload.status_code == 200, capped_upload.text
    assert capped_upload.json()["excerpt"] == f"{REDACTION_MARKER} zzzzz"
    assert "Bearer" not in capped_upload.text
    assert "example-b" not in capped_upload.text

    capped_file = await client.get(
        "/api/v1/runs/run-file-bearer-boundary/evidence/ev-file-bearer-boundary/excerpt",
        headers=_as(ORG_A),
    )
    assert capped_file.status_code == 200, capped_file.text
    assert capped_file.json()["excerpt"] == f"{REDACTION_MARKER} tail"
    assert "Bearer" not in capped_file.text
    assert "example-b" not in capped_file.text


async def test_uploaded_document_evidence_excerpt_redacts_repeated_and_literal_hash_query_passwords(
    seeded, tmp_path, monkeypatch
) -> None:
    from cryptography.fernet import Fernet

    from src.core.config import settings
    from src.core.contracts.redaction import REDACTION_MARKER

    client, factory = seeded
    key = Fernet.generate_key().decode()
    first_pw = "first-query-pw-11"
    second_pw = "second#querypw22"
    second_pw_encoded = "second%23querypw22"
    short_pw = "short"

    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", key)
    monkeypatch.setattr(
        settings,
        "DATABASE_URL",
        f"postgresql+asyncpg://cerebro@db.internal:5432/cerebro?password={first_pw}&password={second_pw}",
    )
    monkeypatch.setattr(
        settings,
        "MAINTENANCE_DATABASE_URL",
        f"postgresql+asyncpg://cerebro@db.internal:5432/cerebro?password={short_pw}",
    )
    no_slash_raw = "noslash%61#pw"
    no_slash_decoded = "noslasha#pw"
    monkeypatch.setenv(
        "EVAL_RUN_DATABASE_URL",
        f"postgresql+asyncpg://cerebro@db.internal:5432?password={no_slash_raw}",
    )
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    text = f"Note with short word plus {first_pw} {second_pw} {second_pw_encoded} {no_slash_raw} {no_slash_decoded} end."
    async with factory() as db:
        _, attached = await _seed_uploaded_evidence(
            db,
            org=ORG_A,
            run_id="run-upload-qpw-repeated",
            text=text,
            key=key,
        )

    resp = await client.get(
        f"/api/v1/runs/run-upload-qpw-repeated/evidence/{attached.evidence_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["availability"] == "available"
    assert (
        body["excerpt"]
        == f"Note with short word plus {REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} {REDACTION_MARKER} end."
    )
    for secret in (
        first_pw,
        second_pw,
        second_pw_encoded,
        no_slash_raw,
        no_slash_decoded,
    ):
        assert secret not in resp.text


def test_configured_secrets_collects_setting_env_and_url_password_sources(
    monkeypatch,
) -> None:
    from src.api.services.evidence_service import _configured_secrets
    from src.core.config import settings

    for name in (
        "DOCUMENT_ENCRYPTION_KEY",
        "OPENALEX_API_KEY",
        "REDIS_URL",
        "MAINTENANCE_DATABASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setattr(
        settings,
        "DOCUMENT_ENCRYPTION_KEY",
        " short , example-doc-key-one , example-doc-key-two ",
    )
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", "example-key,with-comma")
    monkeypatch.setenv("OPENALEX_API_KEY", "  example-env-openalex  ")
    monkeypatch.setattr(
        settings,
        "REDIS_URL",
        "redis://:example-settings-pw@redis.internal:6379/0",
    )
    monkeypatch.setenv(
        "REDIS_URL",
        "redis://:example-env-redis-pw@redis.internal:6380/0",
    )
    monkeypatch.setattr(
        settings,
        "MAINTENANCE_DATABASE_URL",
        "postgresql+asyncpg://user:%20%20%20%20%20%20%20%20@db.internal:5432/app",
    )

    secrets = _configured_secrets()

    assert secrets["DOCUMENT_ENCRYPTION_KEY"] == "example-doc-key-one"
    assert secrets["DOCUMENT_ENCRYPTION_KEY:1"] == "example-doc-key-two"
    assert "short" not in secrets.values()
    assert secrets["OPENALEX_API_KEY"] == "example-key,with-comma"
    assert secrets["OPENALEX_API_KEY:1"] == "example-env-openalex"
    assert secrets["REDIS_URL:password"] == "example-settings-pw"
    redis_pw_values = {
        value for key, value in secrets.items() if key.startswith("REDIS_URL:password")
    }
    assert "example-env-redis-pw" in redis_pw_values
    assert "        " not in secrets.values()


async def _seed_provenance_run(
    session: AsyncSession,
    org: str,
    run_id: str,
    *,
    external_uri: str = "https://user:USERINFO_SENTINEL@papers.example.org/p1",
    upload_uri: str = "uploaded-document://11111111-1111-1111-1111-111111111111",
    extra_report: bool = False,
) -> None:
    org_id = uuid.UUID(org)
    d1 = "11" * 32
    d2 = "22" * 32
    d3 = "33" * 32
    dr1 = "44" * 32
    dr2 = "55" * 32

    session.add(
        AgentRun(
            run_id=run_id,
            tenant_id=org,
            organization_id=org_id,
            workflow_definition_id="research.literature",
            workflow_definition_version="2.0.0",
            routing_policy_id="policy.default",
            routing_policy_version="1.0.0",
            idempotency_key=f"idem-{run_id}",
            requested_by="u",
            status="succeeded",
            started_at=T0,
            completed_at=T0 + timedelta(minutes=5),
            created_at=T0,
            updated_at=T0 + timedelta(minutes=5),
        )
    )
    session.add(
        AgentRunConfigSnapshot(
            config_snapshot_id=f"{run_id}-cfg",
            run_id=run_id,
            tenant_id=org,
            organization_id=org_id,
            authority_id="auth-1",
            authority_version="1.0.0",
            workflow_definition_id="research.literature",
            workflow_definition_version="2.0.0-pin",
            routing_policy_id="policy.default",
            routing_policy_version="1.0.0",
            pinned_versions={"prompts": {}},
            configuration={"prompt": "PROMPT_TEXT_SENTINEL"},
            content_sha256=d1,
        )
    )
    session.add(
        AgentRunTask(
            task_id=f"{run_id}-task",
            run_id=run_id,
            organization_id=org_id,
            task_key="lit",
            task_type="research",
            objective="OBJECTIVE_PROMPT_SENTINEL",
            idempotency_key=f"{run_id}-tk",
            assigned_worker_type="literature_review",
            input={"query": "TASK_INPUT_SENTINEL"},
            status="succeeded",
            started_at=T0,
            completed_at=T0 + timedelta(minutes=4),
            created_at=T0,
            updated_at=T0 + timedelta(minutes=4),
        )
    )
    session.add(
        AgentTaskAttempt(
            attempt_id=f"{run_id}-att",
            task_id=f"{run_id}-task",
            run_id=run_id,
            organization_id=org_id,
            ordinal=1,
            idempotency_key=f"{run_id}-ak",
            status="succeeded",
            started_at=T0,
            completed_at=T0 + timedelta(minutes=4),
            journaled_result={"excerpt": "EXCERPT_SENTINEL_IN_JOURNAL"},
            created_at=T0,
            updated_at=T0 + timedelta(minutes=4),
        )
    )
    session.add_all(
        [
            AgentToolInvocation(
                tool_invocation_id=f"{run_id}-inv-1",
                run_id=run_id,
                task_id=f"{run_id}-task",
                attempt_id=f"{run_id}-att",
                organization_id=org_id,
                tool_name="mcp.academic_search",
                tool_version="1.0.0",
                status="succeeded",
                capability_scope="plan-issued:mcp.academic_search",
                idempotency_key=f"{run_id}-ik-1",
                input={"q": "TOOL_INPUT_SENTINEL", "ref": f"{run_id}-ev-3"},
                input_trust="user_supplied",
                input_sha256=d1,
                output={"raw": "TOOL_OUTPUT_SENTINEL"},
                output_trust="external_untrusted",
                output_sha256=d2,
                capability_decision_effect="allow",
                capability_grant_id=f"{run_id}-grant-1",
                request_fingerprint=d3,
                producer_kind="system",
                requested_at=T0 + timedelta(seconds=10),
                completed_at=T0 + timedelta(seconds=15),
            ),
            AgentToolInvocation(
                tool_invocation_id=f"{run_id}-inv-2",
                run_id=run_id,
                task_id=f"{run_id}-task",
                attempt_id=f"{run_id}-att",
                organization_id=org_id,
                tool_name="mcp.format_citations",
                tool_version="1.0.0",
                status="succeeded",
                capability_scope="plan-issued:mcp.format_citations",
                idempotency_key=f"{run_id}-ik-2",
                input={"evidence_id": f"{run_id}-ev-1"},
                input_trust="user_supplied",
                input_sha256=d2,
                output={"citations": ["TOOL_OUTPUT_2_SENTINEL"]},
                output_trust="external_untrusted",
                output_sha256=d3,
                capability_decision_effect="allow",
                capability_grant_id=f"{run_id}-grant-2",
                request_fingerprint=d1,
                producer_kind="system",
                requested_at=T0 + timedelta(seconds=20),
                completed_at=T0 + timedelta(seconds=25),
            ),
        ]
    )
    artifacts = [
        AgentArtifact(
            artifact_id=f"{run_id}-snap-1",
            run_id=run_id,
            task_id=f"{run_id}-task",
            attempt_id=f"{run_id}-att",
            organization_id=org_id,
            kind="source_snapshot",
            media_type="text/plain; charset=utf-8",
            storage_uri=f"file:///tmp/STORAGE_SENTINEL_{run_id}_1",
            content_sha256=d1,
            status="final",
            trust="external_untrusted",
            producer="mcp.academic_search",
            producer_kind="system",
            metadata_={"bibliography": {"doi": "10.1000/prov-test"}},
            created_at=T0 + timedelta(seconds=16),
            updated_at=T0 + timedelta(seconds=16),
        ),
        AgentArtifact(
            artifact_id=f"{run_id}-snap-2",
            run_id=run_id,
            task_id=f"{run_id}-task",
            attempt_id=f"{run_id}-att",
            organization_id=org_id,
            kind="source_snapshot",
            media_type="text/plain; charset=utf-8",
            storage_uri=f"file:///tmp/STORAGE_SENTINEL_{run_id}_2",
            content_sha256=d2,
            status="final",
            trust="external_untrusted",
            producer="mcp.academic_search",
            producer_kind="system",
            metadata_={},
            created_at=T0 + timedelta(seconds=17),
            updated_at=T0 + timedelta(seconds=17),
        ),
        AgentArtifact(
            artifact_id=f"{run_id}-snap-upload",
            run_id=run_id,
            task_id=f"{run_id}-task",
            organization_id=org_id,
            kind="source_snapshot",
            media_type="text/plain; charset=utf-8",
            storage_uri=upload_uri,
            content_sha256=d3,
            status="final",
            trust="user_supplied",
            producer="document_upload",
            producer_kind="system",
            metadata_={"source_type": "uploaded_document"},
            created_at=T0 + timedelta(seconds=18),
            updated_at=T0 + timedelta(seconds=18),
        ),
        AgentArtifact(
            artifact_id=f"{run_id}-report-1",
            run_id=run_id,
            task_id=f"{run_id}-task",
            attempt_id=f"{run_id}-att",
            organization_id=org_id,
            kind="research_report",
            media_type="application/json",
            storage_uri=f"memory://artifacts/{run_id}-report-1",
            content_sha256=dr1,
            status="final",
            trust="derived_untrusted",
            producer="direct_execution_service",
            producer_kind="system",
            metadata_={"content": "REPORT_EXCERPT_SENTINEL"},
            created_at=T0 + timedelta(minutes=3),
            updated_at=T0 + timedelta(minutes=3),
        ),
    ]
    if extra_report:
        artifacts.append(
            AgentArtifact(
                artifact_id=f"{run_id}-report-2",
                run_id=run_id,
                task_id=f"{run_id}-task",
                attempt_id=f"{run_id}-att",
                organization_id=org_id,
                kind="research_report",
                media_type="application/json",
                storage_uri=f"memory://artifacts/{run_id}-report-2",
                content_sha256=dr2,
                status="final",
                trust="derived_untrusted",
                producer="direct_execution_service",
                producer_kind="system",
                metadata_={"content": "SECOND_REPORT_SENTINEL"},
                created_at=T0 + timedelta(minutes=4),
                updated_at=T0 + timedelta(minutes=4),
            )
        )
    session.add_all(artifacts)
    session.add_all(
        [
            AgentEvidence(
                evidence_id=f"{run_id}-ev-1",
                run_id=run_id,
                task_id=f"{run_id}-task",
                organization_id=org_id,
                source_type="search_result",
                source_uri=external_uri,
                snapshot_artifact_id=f"{run_id}-snap-1",
                content_sha256=d1,
                locator="bytes:0-100",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=100,
                trust="external_untrusted",
                producer_kind="system",
                producer_tool_invocation_id=f"{run_id}-inv-1",
                parent_evidence_ids=[],
                acquired_at=T0 + timedelta(seconds=16),
            ),
            AgentEvidence(
                evidence_id=f"{run_id}-ev-2",
                run_id=run_id,
                task_id=f"{run_id}-task",
                organization_id=org_id,
                source_type="search_result",
                source_uri="https://papers.example.org/p2",
                snapshot_artifact_id=f"{run_id}-snap-2",
                content_sha256=d2,
                locator="bytes:0-80",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=80,
                trust="external_untrusted",
                producer_kind="system",
                producer_tool_invocation_id=f"{run_id}-inv-1",
                parent_evidence_ids=[f"{run_id}-ev-1"],
                acquired_at=T0 + timedelta(seconds=17),
            ),
            AgentEvidence(
                evidence_id=f"{run_id}-ev-3",
                run_id=run_id,
                task_id=f"{run_id}-task",
                organization_id=org_id,
                source_type="uploaded_document",
                source_uri=upload_uri,
                snapshot_artifact_id=f"{run_id}-snap-upload",
                content_sha256=d3,
                locator="char:0-50",
                locator_scheme="char",
                locator_start=0,
                locator_end=50,
                trust="user_supplied",
                producer_kind="system",
                producer_tool_invocation_id=None,
                parent_evidence_ids=[],
                acquired_at=T0 + timedelta(seconds=18),
            ),
        ]
    )
    claims = [
        AgentClaimSupport(
            claim_support_id=f"{run_id}-cs-1",
            run_id=run_id,
            artifact_id=f"{run_id}-report-1",
            claim_id="char:0-40",
            organization_id=org_id,
            claim_text="CLAIM_TEXT_SENTINEL_1",
            status="supported",
            evidence_ids=[f"{run_id}-ev-1", f"{run_id}-ev-2"],
            evidence_count=2,
            absent_evidence_reason=None,
            evaluator_id="fixture.claim_support",
            evaluator_version="1.0.0",
            producer_kind="system",
            explanation="EXCERPT_SENTINEL_IN_EXPLANATION",
            evaluated_at=T0 + timedelta(minutes=3, seconds=1),
            recorded_at=T0 + timedelta(minutes=3, seconds=1),
        ),
        AgentClaimSupport(
            claim_support_id=f"{run_id}-cs-2",
            run_id=run_id,
            artifact_id=f"{run_id}-report-1",
            claim_id="char:45-90",
            organization_id=org_id,
            claim_text="CLAIM_TEXT_SENTINEL_2",
            status="unsupported",
            evidence_ids=[],
            evidence_count=0,
            absent_evidence_reason="not_attempted",
            evaluator_id="claim-support-resolver",
            evaluator_version="1.0.0",
            producer_kind="system",
            explanation="EXPLANATION_NOT_ATTEMPTED",
            evaluated_at=T0 + timedelta(minutes=3, seconds=2),
            recorded_at=T0 + timedelta(minutes=3, seconds=2),
        ),
    ]
    if extra_report:
        claims.append(
            AgentClaimSupport(
                claim_support_id=f"{run_id}-cs-r2",
                run_id=run_id,
                artifact_id=f"{run_id}-report-2",
                claim_id="char:0-40",
                organization_id=org_id,
                claim_text="SECOND_REPORT_CLAIM_TEXT",
                status="disputed",
                evidence_ids=[f"{run_id}-ev-1"],
                evidence_count=1,
                absent_evidence_reason=None,
                evaluator_id="fixture.claim_support",
                evaluator_version="1.0.0",
                producer_kind="system",
                explanation="Disputed.",
                evaluated_at=T0 + timedelta(minutes=4, seconds=1),
                recorded_at=T0 + timedelta(minutes=4, seconds=1),
            )
        )
    session.add_all(claims)
    await session.commit()


async def test_run_provenance_route_returns_complete_prov_json_and_isolates_runs(
    seeded,
) -> None:
    client, factory = seeded
    async with factory() as db:
        await _seed_provenance_run(db, ORG_A, "prov-run-1")
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-run-2",
            upload_uri="uploaded-document://22222222-2222-2222-2222-222222222222",
        )

    resp = await client.get("/api/v1/runs/prov-run-1/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.headers.get("cache-control") == "no-store"
    doc = resp.json()

    assert len(doc["activity"]) == 4
    assert len(doc["entity"]) == 9
    assert len(doc["agent"]) == 1
    assert len(doc["wasGeneratedBy"]) == 3
    assert len(doc["wasDerivedFrom"]) == 4
    assert len(doc["hadMember"]) == 2
    assert len(doc["wasInfluencedBy"]) == 2
    assert len(doc["wasAssociatedWith"]) == 1
    assert "prov-run-2" not in resp.text

    # Deterministic across two calls.
    resp_2 = await client.get("/api/v1/runs/prov-run-1/provenance", headers=_as(ORG_A))
    assert resp_2.status_code == 200
    assert resp_2.json() == doc


async def test_run_provenance_leaks_nothing_and_redacts_configured_secret(
    seeded, monkeypatch
) -> None:
    from src.core.config import settings

    secret_val = "CEREBRO_PROVENANCE_SECRET_VALUE_42"
    env_secret_val = "CEREBRO_ENV_ONLY_SECRET_VALUE_99"
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", secret_val)
    monkeypatch.setenv("OPENAI_API_KEY", env_secret_val)

    client, factory = seeded
    upload_sentinel = "uploaded-document://99999999-9999-9999-9999-999999999999"
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-priv",
            external_uri=(
                f"https://bob:USERINFO_SENTINEL@papers.example.org/p1"
                f"?k={secret_val}&e={env_secret_val}"
            ),
            upload_uri=upload_sentinel,
            extra_report=True,
        )

    resp = await client.get("/api/v1/runs/prov-priv/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    body = resp.text

    for sentinel in (
        "USERINFO_SENTINEL",
        "bob:",
        "99999999-9999-9999-9999-999999999999",
        "uploaded-document://",
        "STORAGE_SENTINEL_prov-priv_1",
        "TOOL_INPUT_SENTINEL",
        "TOOL_OUTPUT_SENTINEL",
        "CLAIM_TEXT_SENTINEL_1",
        "CLAIM_TEXT_SENTINEL_2",
        "EXCERPT_SENTINEL_IN_JOURNAL",
        "EXCERPT_SENTINEL_IN_EXPLANATION",
        "REPORT_EXCERPT_SENTINEL",
        "PROMPT_TEXT_SENTINEL",
        "OBJECTIVE_PROMPT_SENTINEL",
        secret_val,
        env_secret_val,
    ):
        assert sentinel not in body, f"Leaked sentinel: {sentinel}"

    doc = resp.json()
    same_span = [
        attrs
        for attrs in doc["entity"].values()
        if attrs.get("cerebro:claim_id") == "char:0-40"
    ]
    assert len(same_span) == 2


async def test_run_provenance_enforces_ownership_and_413_node_bound(
    seeded, monkeypatch
) -> None:
    from src.core.claims import run_provenance

    client, factory = seeded
    async with factory() as db:
        await _seed_provenance_run(db, ORG_A, "prov-bound")

    foreign = await client.get("/api/v1/runs/prov-bound/provenance", headers=_as(ORG_B))
    assert foreign.status_code == 404
    assert foreign.headers.get("cache-control") == "no-store"

    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 10)
    too_large = await client.get(
        "/api/v1/runs/prov-bound/provenance", headers=_as(ORG_A)
    )
    assert too_large.status_code == 413, too_large.text
    assert too_large.headers.get("cache-control") == "no-store"
    details = too_large.json()["error"]["details"]
    assert details["limit"] == 10
    assert details["total_nodes"] == 14
    assert details["counts"]["total"] == 14
    assert details["counts"]["evidence"] == 3
    assert details["counts"]["claims"] == 2


async def test_run_provenance_sql_precount_short_circuits_and_handles_whitespace_and_foreign_claims(
    seeded, monkeypatch
) -> None:
    from urllib.parse import quote

    from src.core.claims import _provenance_loader, run_provenance
    from src.core.config import settings

    fernet_a = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
    fernet_b = "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB+A/="
    db_pass = "SUPER_SECRET_DB_PASS_12345"
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", f"{fernet_a},{fernet_b}")
    monkeypatch.setenv("DB_PASSWORD", db_pass)

    client, factory = seeded
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-sql",
            external_uri=(
                f"https://papers.example.org/p1?k={quote(fernet_b, safe='')}&d={db_pass}"
            ),
        )
        await _seed_provenance_run(
            db,
            ORG_B,
            "prov-foreign",
            upload_uri="uploaded-document://33333333-3333-3333-3333-333333333333",
        )
        # Evidence citing a report artifact must load cleanly (no deferred MissingGreenlet).
        db.add(
            AgentEvidence(
                evidence_id="prov-sql-ev-from-report",
                run_id="prov-sql",
                task_id="prov-sql-task",
                organization_id=uuid.UUID(ORG_A),
                source_type="web_page",
                source_uri="https://papers.example.org/from-report",
                snapshot_artifact_id="prov-sql-report-1",
                content_sha256="44" * 32,
                locator="bytes:0-10",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=10,
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0 + timedelta(seconds=19),
            )
        )
        # Tab-only worker type must NOT inflate SQL count past exact boundary (15 nodes).
        db.add(
            AgentRunTask(
                task_id="prov-sql-tab-task",
                run_id="prov-sql",
                organization_id=uuid.UUID(ORG_A),
                task_key="tab-task",
                task_type="research",
                objective="tab task",
                idempotency_key="prov-sql-tab",
                assigned_worker_type="\t  ",
                status="succeeded",
                created_at=T0,
                updated_at=T0,
            )
        )
        # Claim referencing foreign tenant's report must be excluded from count & output.
        db.add(
            AgentClaimSupport(
                claim_support_id="prov-sql-foreign-claim",
                run_id="prov-sql",
                artifact_id="prov-foreign-report-1",
                claim_id="char:0-10",
                organization_id=uuid.UUID(ORG_A),
                claim_text="foreign ref",
                status="unsupported",
                evidence_ids=[],
                evidence_count=0,
                absent_evidence_reason="not_attempted",
                evaluator_id="eval",
                evaluator_version="1.0",
                producer_kind="system",
                explanation="foreign ref",
                evaluated_at=T0,
                recorded_at=T0,
            )
        )
        await db.commit()

    # Exact 15-node boundary succeeds despite tab-only worker type, deferred report metadata, & foreign claim row.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 15)
    ok = await client.get("/api/v1/runs/prov-sql/provenance", headers=_as(ORG_A))
    assert ok.status_code == 200, ok.text
    assert "prov-foreign-report-1" not in ok.text
    assert fernet_b not in ok.text
    assert quote(fernet_b, safe="") not in ok.text
    assert db_pass not in ok.text

    # Over bound: SQL pre-count short-circuits BEFORE loading claims/artifacts.
    called = False

    async def _fail_if_loaded(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal called
        called = True
        raise AssertionError("SQL pre-count failed to short-circuit hydration")

    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 14)
    monkeypatch.setattr(_provenance_loader, "_load_latest_claims_sql", _fail_if_loaded)
    rejected = await client.get("/api/v1/runs/prov-sql/provenance", headers=_as(ORG_A))
    assert rejected.status_code == 413, rejected.text
    assert not called

    # Edge cap also short-circuits in SQL BEFORE hydrating evidence/claims.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 5_000)
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 5)
    edge_rejected = await client.get(
        "/api/v1/runs/prov-sql/provenance", headers=_as(ORG_A)
    )
    assert edge_rejected.status_code == 413, edge_rejected.text
    assert edge_rejected.json()["error"]["details"]["counts"]["edges"] > 5
    assert not called

    # Exact edge boundary on a run whose attempt has no assigned worker succeeds.
    async with factory() as db:
        await _seed_run(db, ORG_A, "prov-exact-edge")
    monkeypatch.undo()
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 1)
    exact_edge = await client.get(
        "/api/v1/runs/prov-exact-edge/provenance", headers=_as(ORG_A)
    )
    assert exact_edge.status_code == 200, exact_edge.text
    assert len(exact_edge.json()["wasDerivedFrom"]) == 1


async def test_run_provenance_api_sanitizes_swift_semicolon_fragment_matrix_bearer_and_doi_secrets(
    seeded, monkeypatch
) -> None:
    from urllib.parse import quote

    from src.core.config import settings

    mixed_secret = "Cerebro_MixedCase_Sentinel_Value"
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", mixed_secret)

    client, factory = seeded
    bearer_tok = "eyJhbGciOiJIUzI1NiJ9.api_bearer_payload_99.sig_part"
    nonconv = "https://s3.example.org/obj?temp_url_sig=API_NONCONV_SIG"
    for _ in range(4):
        nonconv = quote(nonconv, safe="")

    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-uri-hardening",
            external_uri=(
                "https://swift.example.org/v1/acc/c/obj"
                "?temp_url_sig=API_SWIFT_SIG_111;access_token=API_SEMI_TOK_222"
                "#/cb?cookie=API_FRAG_COOKIE_333"
            ),
        )
        org_id = uuid.UUID(ORG_A)
        db.add(
            AgentArtifact(
                artifact_id="prov-uri-hardening-snap-doi",
                run_id="prov-uri-hardening",
                task_id="prov-uri-hardening-task",
                organization_id=org_id,
                kind="source_snapshot",
                media_type="text/plain",
                storage_uri="file:///tmp/snap-doi-mixed",
                content_sha256="66" * 32,
                status="final",
                trust="external_untrusted",
                producer="fetcher",
                producer_kind="system",
                metadata_={"doi": f"10.1000/{mixed_secret}"},
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add_all(
            [
                AgentEvidence(
                    evidence_id="prov-uri-hardening-ev-doi",
                    run_id="prov-uri-hardening",
                    task_id="prov-uri-hardening-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=f"doi:10.1000/{mixed_secret}",
                    snapshot_artifact_id="prov-uri-hardening-snap-doi",
                    content_sha256="66" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=20),
                ),
                AgentEvidence(
                    evidence_id="prov-uri-hardening-ev-matrix",
                    run_id="prov-uri-hardening",
                    task_id="prov-uri-hardening-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=f"https://app.example.org/api;jsessionid=API_MATRIX_444/doc?h=Bearer%20{bearer_tok}",
                    snapshot_artifact_id="prov-uri-hardening-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=21),
                ),
                AgentEvidence(
                    evidence_id="prov-uri-hardening-ev-nonconv",
                    run_id="prov-uri-hardening",
                    task_id="prov-uri-hardening-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=f"https://app.example.org/r?next={nonconv}",
                    snapshot_artifact_id="prov-uri-hardening-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:11-20",
                    locator_scheme="bytes",
                    locator_start=11,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=22),
                ),
            ]
        )
        await db.commit()

    resp = await client.get(
        "/api/v1/runs/prov-uri-hardening/provenance", headers=_as(ORG_A)
    )
    assert resp.status_code == 200, resp.text
    body = resp.text
    for forbidden in (
        "API_SWIFT_SIG_111",
        "API_SEMI_TOK_222",
        "API_FRAG_COOKIE_333",
        "API_MATRIX_444",
        "API_NONCONV_SIG",
        bearer_tok,
        mixed_secret,
        mixed_secret.lower(),
    ):
        assert forbidden not in body, f"Leaked: {forbidden}"


async def test_run_provenance_sqlite_uses_single_consistent_read_snapshot(
    tmp_path, monkeypatch
) -> None:
    from sqlalchemy import text, update

    from src.api.main import app
    from src.core.claims import run_provenance
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    db_path = tmp_path / "provenance_snapshot.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as connection:
        await connection.execute(text("PRAGMA journal_mode=WAL"))
        for model in (
            AgentRun,
            AgentRunTask,
            AgentTaskAttempt,
            AgentRunConfigSnapshot,
            AgentToolInvocation,
            AgentArtifact,
            AgentEvidence,
            AgentClaimSupport,
            AgentEvaluationResult,
            AgentRunEvent,
        ):
            await connection.run_sync(model.__table__.create)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async with factory() as seed_db:
        await _seed_provenance_run(seed_db, ORG_A, "prov-snap")
        await seed_db.execute(
            update(AgentRun)
            .where(AgentRun.run_id == "prov-snap")
            .values(status="running")
        )
        await seed_db.commit()

    async def session_override() -> AsyncIterator[AsyncSession]:
        async with factory() as db:
            yield db

    original_get_run = RunLifecycleRepository.get_run
    writer_committed = False

    async def _commit_concurrent_update() -> None:
        nonlocal writer_committed
        async with factory() as writer:
            await writer.execute(
                update(AgentRun)
                .where(AgentRun.run_id == "prov-snap")
                .values(status="succeeded")
            )
            await writer.execute(
                update(AgentRunTask)
                .where(AgentRunTask.run_id == "prov-snap")
                .values(assigned_worker_type="post_commit_worker")
            )
            await writer.commit()
        writer_committed = True

    async def _get_run_then_concurrent_commit(
        self: RunLifecycleRepository, run_id: str, **kwargs: Any
    ) -> Any:
        run = await original_get_run(self, run_id, **kwargs)
        if run_id == "prov-snap" and not writer_committed:
            await _commit_concurrent_update()
        return run

    app.dependency_overrides[get_jwt_service] = _JWT
    app.dependency_overrides[get_session] = session_override
    try:
        monkeypatch.setattr(
            RunLifecycleRepository, "get_run", _get_run_then_concurrent_commit
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as client:
            resp = await client.get(
                "/api/v1/runs/prov-snap/provenance", headers=_as(ORG_A)
            )
            assert resp.status_code == 200, resp.text
            assert writer_committed

            doc = resp.json()
            run_attrs = next(
                attrs
                for attrs in doc["activity"].values()
                if attrs.get("cerebro:run_id") == "prov-snap"
            )
            worker_types = {
                attrs["cerebro:worker_type"] for attrs in doc["agent"].values()
            }
            # Must reflect one consistent snapshot (pre-commit), never mixed.
            assert run_attrs["cerebro:status"] == "running"
            assert worker_types == {"literature_review"}

            # A subsequent export sees the committed post-update state consistently.
            after = await client.get(
                "/api/v1/runs/prov-snap/provenance", headers=_as(ORG_A)
            )
            assert after.status_code == 200, after.text
            after_doc = after.json()
            after_run = next(
                attrs
                for attrs in after_doc["activity"].values()
                if attrs.get("cerebro:run_id") == "prov-snap"
            )
            after_workers = {
                attrs["cerebro:worker_type"] for attrs in after_doc["agent"].values()
            }
            assert after_run["cerebro:status"] == "succeeded"
            assert after_workers == {"post_commit_worker"}

        # Also verify direct load_run_provenance_records establishes its own snapshot.
        writer_committed = False
        async with factory() as reset_db:
            await reset_db.execute(
                update(AgentRun)
                .where(AgentRun.run_id == "prov-snap")
                .values(status="running")
            )
            await reset_db.execute(
                update(AgentRunTask)
                .where(AgentRunTask.run_id == "prov-snap")
                .values(assigned_worker_type="literature_review")
            )
            await reset_db.commit()

        async with factory() as direct_db:
            records = await run_provenance.load_run_provenance_records(
                direct_db,
                run_id="prov-snap",
                organization_id=ORG_A,
            )
            assert records is not None
            assert writer_committed
            assert records.run.status == "running"
            assert {t.assigned_worker_type for t in records.tasks} == {
                "literature_review"
            }
    finally:
        app.dependency_overrides.pop(get_jwt_service, None)
        app.dependency_overrides.pop(get_session, None)
        await engine.dispose()


async def test_run_provenance_sql_edge_precount_matches_emitted_edges_with_unresolved_parents(
    seeded, monkeypatch
) -> None:
    from sqlalchemy import update

    from src.core.claims import _provenance_loader, run_provenance

    client, factory = seeded
    async with factory() as db:
        await _seed_provenance_run(db, ORG_A, "prov-edge-exact")
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-edge-other-run",
            upload_uri="uploaded-document://44444444-4444-4444-4444-444444444444",
        )
        await _seed_provenance_run(
            db,
            ORG_B,
            "prov-edge-other-org",
            upload_uri="uploaded-document://55555555-5555-5555-5555-555555555555",
        )
        # Add unresolved, cross-run, cross-tenant, self-loop, and duplicate IDs.
        # Emitted edge count stays exactly 12.
        await db.execute(
            update(AgentEvidence)
            .where(AgentEvidence.evidence_id == "prov-edge-exact-ev-2")
            .values(
                parent_evidence_ids=[
                    "prov-edge-exact-ev-1",
                    "prov-edge-exact-ev-1",
                    "prov-edge-exact-ev-2",
                    "unresolved-parent-id",
                    "prov-edge-other-run-ev-1",
                    "prov-edge-other-org-ev-1",
                ]
            )
        )
        await db.execute(
            update(AgentClaimSupport)
            .where(AgentClaimSupport.claim_support_id == "prov-edge-exact-cs-1")
            .values(
                evidence_ids=[
                    "prov-edge-exact-ev-1",
                    "prov-edge-exact-ev-1",
                    "prov-edge-exact-ev-2",
                    "unresolved-claim-ev-id",
                    "prov-edge-other-run-ev-1",
                    "prov-edge-other-org-ev-1",
                ],
                evidence_count=6,
            )
        )
        # Add an evidence row whose snapshot and producer belong to another run:
        # adds 0 resolvable edges (neither snapshot nor producer resolves in this run).
        db.add(
            AgentEvidence(
                evidence_id="prov-edge-exact-ev-unscoped-refs",
                run_id="prov-edge-exact",
                task_id="prov-edge-exact-task",
                organization_id=uuid.UUID(ORG_A),
                source_type="search_result",
                source_uri="https://papers.example.org/unscoped",
                snapshot_artifact_id="prov-edge-other-run-snap-1",
                content_sha256="11" * 32,
                locator="bytes:0-10",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=10,
                trust="external_untrusted",
                producer_kind="system",
                producer_tool_invocation_id="prov-edge-other-run-inv-1",
                parent_evidence_ids=["missing-only-parent"],
                acquired_at=T0 + timedelta(seconds=25),
            )
        )
        await db.commit()

    # Exact emitted edge count is 12: limit == 12 must succeed (no false 413).
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 12)
    ok = await client.get("/api/v1/runs/prov-edge-exact/provenance", headers=_as(ORG_A))
    assert ok.status_code == 200, ok.text
    doc = ok.json()
    emitted_edges = sum(
        len(doc.get(section, {}))
        for section in (
            "wasGeneratedBy",
            "wasDerivedFrom",
            "hadMember",
            "wasInfluencedBy",
            "wasAssociatedWith",
        )
    )
    assert emitted_edges == 12

    # One below emitted count must still reject 413 in SQL BEFORE hydration.
    called = False

    async def _fail_if_loaded(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal called
        called = True
        raise AssertionError("SQL edge pre-count failed to short-circuit hydration")

    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 11)
    monkeypatch.setattr(_provenance_loader, "_load_latest_claims_sql", _fail_if_loaded)
    rejected = await client.get(
        "/api/v1/runs/prov-edge-exact/provenance", headers=_as(ORG_A)
    )
    assert rejected.status_code == 413, rejected.text
    assert rejected.json()["error"]["details"]["counts"]["edges"] == 12
    assert not called


async def test_run_provenance_api_redacts_azure_code_doi_org_secret_and_upload_locator_annotations(
    seeded, monkeypatch
) -> None:
    from src.core.acquisition.search_result import RetrievedSource
    from src.core.config import settings

    mixed_secret = "Cerebro_DoiOrg_MixedCase_98765"
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", mixed_secret)

    doi_org_uri = RetrievedSource(doi=f"10.1000/{mixed_secret.lower()}").uri()
    assert doi_org_uri == f"https://doi.org/10.1000/{mixed_secret.lower()}"

    client, factory = seeded
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-re-review",
            external_uri="https://myfunc.azurewebsites.net/api/search?code=API_AZURE_FUNC_KEY_999&ref=ok",
        )
        org_id = uuid.UUID(ORG_A)
        db.add_all(
            [
                AgentEvidence(
                    evidence_id="prov-re-review-ev-doi-org",
                    run_id="prov-re-review",
                    task_id="prov-re-review-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri=doi_org_uri,
                    snapshot_artifact_id="prov-re-review-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=30),
                ),
                AgentEvidence(
                    evidence_id="prov-re-review-ev-upload-heading",
                    run_id="prov-re-review",
                    task_id="prov-re-review-task",
                    organization_id=org_id,
                    source_type="uploaded_document",
                    source_uri="uploaded-document://66666666-6666-6666-6666-666666666666",
                    snapshot_artifact_id="prov-re-review-snap-upload",
                    content_sha256="33" * 32,
                    locator="char:0-64|heading:Confidential_Restructuring_Memo|page:4",
                    locator_scheme="char",
                    locator_start=0,
                    locator_end=64,
                    trust="user_supplied",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=31),
                ),
            ]
        )
        await db.commit()

    resp = await client.get(
        "/api/v1/runs/prov-re-review/provenance", headers=_as(ORG_A)
    )
    assert resp.status_code == 200, resp.text
    body = resp.text
    for forbidden in (
        "API_AZURE_FUNC_KEY_999",
        mixed_secret,
        mixed_secret.lower(),
        "Confidential_Restructuring_Memo",
    ):
        assert forbidden not in body, f"Leaked: {forbidden}"

    doc = resp.json()
    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["prov-re-review-ev-1"]["cerebro:source_uri"] == (
        "https://myfunc.azurewebsites.net/api/search?code=[REDACTED]&ref=ok"
    )
    assert "cerebro:source_uri" not in ev_by_id["prov-re-review-ev-doi-org"]
    assert (
        ev_by_id["prov-re-review-ev-upload-heading"]["cerebro:locator"] == "char:0-64"
    )


async def test_run_provenance_sqlite_parent_edge_precount_scales_linearly_with_indexed_plan(
    tmp_path: Any,
) -> None:
    from sqlalchemy import event

    from src.core.claims._provenance_loader import (
        _count_run_provenance_edges_sql,
        _count_run_provenance_nodes,
    )

    org_a = uuid.UUID(ORG_A)
    org_b = uuid.UUID(ORG_B)

    async def _measure_sparse_graph(n: int) -> tuple[int, int, list[tuple[Any, ...]]]:
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / f'scale_{n}.db'}"
        )
        async with engine.begin() as conn:
            for model in (
                AgentRun,
                AgentRunTask,
                AgentTaskAttempt,
                AgentRunConfigSnapshot,
                AgentToolInvocation,
                AgentArtifact,
                AgentEvidence,
                AgentClaimSupport,
            ):
                await conn.run_sync(model.__table__.create)
        factory = async_sessionmaker(engine, expire_on_commit=False)

        async with factory() as seed_db:
            await _seed_provenance_run(
                seed_db,
                ORG_A,
                "other-run",
                upload_uri="uploaded-document://77777777-7777-7777-7777-777777777777",
            )
            await _seed_provenance_run(
                seed_db,
                ORG_B,
                "other-org-run",
                upload_uri="uploaded-document://88888888-8888-8888-8888-888888888888",
            )
            run_id = f"sparse-{n}"
            seed_db.add(
                AgentRun(
                    run_id=run_id,
                    tenant_id=ORG_A,
                    organization_id=org_a,
                    workflow_definition_id="research.literature",
                    workflow_definition_version="1.0.0",
                    routing_policy_id="policy.default",
                    routing_policy_version="1.0.0",
                    idempotency_key=f"idem-{run_id}",
                    requested_by="user-1",
                    status="succeeded",
                    created_at=T0,
                    updated_at=T0,
                )
            )
            seed_db.add(
                AgentRunTask(
                    task_id=f"{run_id}-task",
                    run_id=run_id,
                    organization_id=org_a,
                    task_key="lit",
                    task_type="research",
                    objective="obj",
                    idempotency_key=f"idem-{run_id}-task",
                    assigned_worker_type="literature_review",
                    status="succeeded",
                    created_at=T0,
                    updated_at=T0,
                )
            )
            seed_db.add(
                AgentArtifact(
                    artifact_id=f"{run_id}-snap",
                    run_id=run_id,
                    task_id=f"{run_id}-task",
                    organization_id=org_a,
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri="file:///tmp/sparse-snap",
                    content_sha256="11" * 32,
                    status="final",
                    trust="external_untrusted",
                    producer="fetcher",
                    producer_kind="system",
                    metadata_={},
                    created_at=T0,
                    updated_at=T0,
                )
            )
            ev_rows = [
                # Same run_id, different organization_id: exercises independent tenant scoping.
                AgentEvidence(
                    evidence_id=f"{run_id}-ev-foreign-org",
                    run_id=run_id,
                    task_id=f"{run_id}-task",
                    organization_id=org_b,
                    source_type="search_result",
                    source_uri="https://papers.example.org/foreign-org",
                    snapshot_artifact_id=f"{run_id}-snap",
                    content_sha256="11" * 32,
                    locator="bytes:9000-9001",
                    locator_scheme="bytes",
                    locator_start=9000,
                    locator_end=9001,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0,
                )
            ]
            for idx in range(n):
                ev_id = f"{run_id}-ev-{idx}"
                if idx == 0:
                    parents: list[str] = [
                        "missing-parent",
                        "other-run-ev-1",
                        "other-org-run-ev-1",
                        f"{run_id}-ev-foreign-org",
                    ]
                elif idx == 1:
                    parents = [ev_id]  # self-loop only -> 0 emitted parent edges
                else:
                    # 1 real in-run parent + duplicate + cross-run/cross-org noise
                    parents = [
                        f"{run_id}-ev-{idx - 1}",
                        f"{run_id}-ev-{idx - 1}",
                        "other-run-ev-1",
                        "other-org-run-ev-1",
                    ]
                ev_rows.append(
                    AgentEvidence(
                        evidence_id=ev_id,
                        run_id=run_id,
                        task_id=f"{run_id}-task",
                        organization_id=org_a,
                        source_type="search_result",
                        source_uri=f"https://papers.example.org/p/{idx}",
                        snapshot_artifact_id=f"{run_id}-snap",
                        content_sha256="11" * 32,
                        locator=f"bytes:{idx}-{idx + 1}",
                        locator_scheme="bytes",
                        locator_start=idx,
                        locator_end=idx + 1,
                        trust="external_untrusted",
                        producer_kind="system",
                        parent_evidence_ids=parents,
                        acquired_at=T0 + timedelta(seconds=idx),
                    )
                )
            seed_db.add_all(ev_rows)
            await seed_db.commit()

        captured_parent_sql: list[tuple[str, Any]] = []

        def _capture_sql(
            _conn: Any,
            _cursor: Any,
            statement: str,
            parameters: Any,
            _context: Any,
            _executemany: bool,
        ) -> None:
            if "parent_ev_elem" in statement:
                captured_parent_sql.append((statement, parameters))

        event.listen(engine.sync_engine, "before_cursor_execute", _capture_sql)
        try:
            async with factory() as db:
                counts = await _count_run_provenance_nodes(
                    db, run_id=f"sparse-{n}", organization_id=org_a
                )
                conn = await db.connection()
                raw = await conn.get_raw_connection()
                driver_conn = raw.driver_connection
                vm_ticks = 0

                def _tick() -> None:
                    nonlocal vm_ticks
                    vm_ticks += 1

                await driver_conn.set_progress_handler(_tick, 1)
                try:
                    total_edges = await _count_run_provenance_edges_sql(
                        db,
                        run_id=f"sparse-{n}",
                        organization_id=org_a,
                        counts=counts,
                    )
                finally:
                    await driver_conn.set_progress_handler(None, 0)

                assert len(captured_parent_sql) == 1
                parent_sql, parent_params = captured_parent_sql[0]
                plan = list(
                    (
                        await conn.exec_driver_sql(
                            f"EXPLAIN QUERY PLAN {parent_sql}", parent_params
                        )
                    ).all()
                )
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", _capture_sql)
            await engine.dispose()

        return total_edges, vm_ticks, plan

    edges_100, ops_100, plan_100 = await _measure_sparse_graph(100)
    edges_200, ops_200, _ = await _measure_sparse_graph(200)
    edges_400, ops_400, _ = await _measure_sparse_graph(400)

    # Exact emitted edge count: N snapshot edges + (N - 2) resolved parent edges.
    assert edges_100 == 100 + 98
    assert edges_200 == 200 + 198
    assert edges_400 == 400 + 398

    # Deterministic SQLite query plan check: parent lookup uses unique evidence_id index,
    # never a second idx_agent_evidence_org_run scan (which creates an O(N^2) nested loop).
    plan_details = [str(row[-1]) for row in plan_100]
    org_run_scans = [
        line for line in plan_details if "idx_agent_evidence_org_run" in line
    ]
    assert len(org_run_scans) == 1, (
        f"Quadratic double org_run scan in plan: {plan_details}"
    )
    assert any("evidence_id=?" in line for line in plan_details), (
        f"Expected indexed evidence_id lookup in plan: {plan_details}"
    )

    # Deterministic SQLite VM-instruction scaling check (quadratic is ~4x per 2x N / ~16x for 4x N).
    assert ops_200 / ops_100 < 3.0, f"Non-linear 2x scaling: {ops_100} -> {ops_200}"
    assert ops_400 / ops_100 < 6.0, f"Non-linear 4x scaling: {ops_100} -> {ops_400}"


async def test_run_provenance_api_redacts_azure_apim_and_functions_keys(seeded) -> None:
    from urllib.parse import quote

    client, factory = seeded
    nested_ocp = quote(
        "https://apim.example.org/v1/items?Ocp-Apim-Subscription-Key=API_OCP_NESTED_333",
        safe="",
    )
    nested_func = quote(
        "https://func.azurewebsites.net/api/run?x-functions-key=API_FUNC_NESTED_444",
        safe="",
    )
    sub_direct = "TEST_SUB_DIRECT_111"
    ocp_direct = "TEST_OCP_DIRECT_222"
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-az-keys",
            external_uri=(
                "https://apim.example.org/v1/search"
                f"?subscription-key={sub_direct}"
                f"&Ocp-Apim-Subscription-Key={ocp_direct}"
                "&subscription_id=sub-keep"
            ),
        )
        org_id = uuid.UUID(ORG_A)
        db.add_all(
            [
                AgentEvidence(
                    evidence_id="prov-az-keys-ev-nested",
                    run_id="prov-az-keys",
                    task_id="prov-az-keys-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=f"https://proxy.example.org/r?next={nested_ocp}&alt={nested_func}&ref=ok",
                    snapshot_artifact_id="prov-az-keys-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=30),
                ),
                AgentEvidence(
                    evidence_id="prov-az-keys-ev-matrix-frag",
                    run_id="prov-az-keys",
                    task_id="prov-az-keys-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=(
                        "https://func.azurewebsites.net/api;x-functions-key=API_FUNC_MATRIX_555;v=2/run"
                        "#/cb?subscription-key=API_SUB_FRAG_666&x-functions-key=API_FUNC_FRAG_777&page=1"
                    ),
                    snapshot_artifact_id="prov-az-keys-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:11-20",
                    locator_scheme="bytes",
                    locator_start=11,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=31),
                ),
            ]
        )
        await db.commit()

    resp = await client.get("/api/v1/runs/prov-az-keys/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    body = resp.text
    for forbidden in (
        sub_direct,
        ocp_direct,
        "API_OCP_NESTED_333",
        "API_FUNC_NESTED_444",
        "API_FUNC_MATRIX_555",
        "API_SUB_FRAG_666",
        "API_FUNC_FRAG_777",
    ):
        assert forbidden not in body, f"Leaked: {forbidden}"

    doc = resp.json()
    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["prov-az-keys-ev-1"]["cerebro:source_uri"] == (
        "https://apim.example.org/v1/search"
        "?subscription-key=[REDACTED]"
        "&Ocp-Apim-Subscription-Key=[REDACTED]"
        "&subscription_id=sub-keep"
    )
    assert "v=2/run" in ev_by_id["prov-az-keys-ev-matrix-frag"]["cerebro:source_uri"]
    assert "page=1" in ev_by_id["prov-az-keys-ev-matrix-frag"]["cerebro:source_uri"]


async def test_run_provenance_malformed_json_arrays_match_sql_edge_precount(
    seeded, monkeypatch
) -> None:
    from sqlalchemy import update

    from src.core.claims import _provenance_loader, run_provenance

    client, factory = seeded
    org_id = uuid.UUID(ORG_A)
    async with factory() as db:
        await _seed_provenance_run(db, ORG_A, "prov-mal-json")
        # Seed malformed parent_evidence_ids (dict, scalar int, string, mixed array)
        # and malformed claim evidence_ids (dict, scalar int, string, mixed array).
        await db.execute(
            update(AgentEvidence)
            .where(AgentEvidence.evidence_id == "prov-mal-json-ev-2")
            .values(
                parent_evidence_ids=[
                    "prov-mal-json-ev-1",
                    {"nested": 1},
                    ["list"],
                    123,
                    True,
                    None,
                    "prov-mal-json-ev-1",
                ]
            )
        )
        await db.execute(
            update(AgentClaimSupport)
            .where(AgentClaimSupport.claim_support_id == "prov-mal-json-cs-1")
            .values(
                evidence_ids=[
                    "prov-mal-json-ev-1",
                    {"nested": 2},
                    ["list"],
                    456,
                    False,
                    None,
                    "prov-mal-json-ev-2",
                ],
                evidence_count=7,
            )
        )
        db.add_all(
            [
                AgentEvidence(
                    evidence_id="prov-mal-json-ev-dict",
                    run_id="prov-mal-json",
                    task_id="prov-mal-json-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/mal-dict",
                    snapshot_artifact_id="prov-mal-json-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids={"prov-mal-json-ev-1": True},  # type: ignore[arg-type]
                    acquired_at=T0 + timedelta(seconds=40),
                ),
                AgentEvidence(
                    evidence_id="prov-mal-json-ev-scalar",
                    run_id="prov-mal-json",
                    task_id="prov-mal-json-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/mal-scalar",
                    snapshot_artifact_id="prov-mal-json-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:11-20",
                    locator_scheme="bytes",
                    locator_start=11,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=42,  # type: ignore[arg-type]
                    acquired_at=T0 + timedelta(seconds=41),
                ),
                AgentEvidence(
                    evidence_id="prov-mal-json-ev-str",
                    run_id="prov-mal-json",
                    task_id="prov-mal-json-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/mal-str",
                    snapshot_artifact_id="prov-mal-json-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:21-30",
                    locator_scheme="bytes",
                    locator_start=21,
                    locator_end=30,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids="prov-mal-json-ev-1",  # type: ignore[arg-type]
                    acquired_at=T0 + timedelta(seconds=42),
                ),
                AgentClaimSupport(
                    claim_support_id="prov-mal-json-cs-dict",
                    run_id="prov-mal-json",
                    artifact_id="prov-mal-json-report-1",
                    claim_id="char:100-110",
                    organization_id=org_id,
                    claim_text="Dict claim",
                    status="supported",
                    evidence_ids={"prov-mal-json-ev-1": True},  # type: ignore[arg-type]
                    evidence_count=1,
                    absent_evidence_reason=None,
                    evaluator_id="eval",
                    evaluator_version="1.0",
                    producer_kind="system",
                    explanation="ok",
                    evaluated_at=T0 + timedelta(minutes=3, seconds=10),
                    recorded_at=T0 + timedelta(minutes=3, seconds=10),
                ),
                AgentClaimSupport(
                    claim_support_id="prov-mal-json-cs-scalar",
                    run_id="prov-mal-json",
                    artifact_id="prov-mal-json-report-1",
                    claim_id="char:111-120",
                    organization_id=org_id,
                    claim_text="Scalar claim",
                    status="supported",
                    evidence_ids=99,  # type: ignore[arg-type]
                    evidence_count=1,
                    absent_evidence_reason=None,
                    evaluator_id="eval",
                    evaluator_version="1.0",
                    producer_kind="system",
                    explanation="ok",
                    evaluated_at=T0 + timedelta(minutes=3, seconds=11),
                    recorded_at=T0 + timedelta(minutes=3, seconds=11),
                ),
            ]
        )
        await db.commit()

    # Exact edge count: base 12 + 3 snapshot edges for extra ev + 2 hadMember for extra claims = 17.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 17)
    ok = await client.get("/api/v1/runs/prov-mal-json/provenance", headers=_as(ORG_A))
    assert ok.status_code == 200, ok.text
    doc = ok.json()
    emitted = sum(
        len(doc.get(section, {}))
        for section in (
            "wasGeneratedBy",
            "wasDerivedFrom",
            "hadMember",
            "wasInfluencedBy",
            "wasAssociatedWith",
        )
    )
    assert emitted == 17

    called = False

    async def _fail_if_loaded(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal called
        called = True
        raise AssertionError("SQL edge pre-count failed to short-circuit hydration")

    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 16)
    monkeypatch.setattr(_provenance_loader, "_load_latest_claims_sql", _fail_if_loaded)
    rejected = await client.get(
        "/api/v1/runs/prov-mal-json/provenance", headers=_as(ORG_A)
    )
    assert rejected.status_code == 413, rejected.text
    assert rejected.json()["error"]["details"]["counts"]["edges"] == 17
    assert not called


async def test_run_provenance_concurrent_exports_on_sqlite_wal(
    seeded, tmp_path, monkeypatch
) -> None:
    import asyncio

    from sqlalchemy import text

    from src.core.claims import run_provenance
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    client, factory = seeded
    async with factory() as db:
        await _seed_provenance_run(db, ORG_A, "prov-conc-1")
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-conc-2",
            upload_uri="uploaded-document://aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        )

    # Interleave concurrent exports inside get_run so any race on BEGIN DEFERRED
    # or sibling session close resetting driver_conn.in_transaction fails deterministically.
    original_get_run = RunLifecycleRepository.get_run
    snapshot_still_active: list[bool] = []

    async def _yielding_get_run(
        self: RunLifecycleRepository, run_id: str, **kwargs: Any
    ) -> Any:
        run = await original_get_run(self, run_id, **kwargs)
        await asyncio.sleep(0.01)
        conn = await self.session.connection()
        raw = await conn.get_raw_connection()
        driver_conn = getattr(raw, "driver_connection", None)
        snapshot_still_active.append(
            bool(getattr(driver_conn, "in_transaction", False))
        )
        return run

    monkeypatch.setattr(RunLifecycleRepository, "get_run", _yielding_get_run)

    # Launch concurrent HTTP exports on the file-backed SQLite WAL engine.
    responses = await asyncio.gather(
        client.get("/api/v1/runs/prov-conc-1/provenance", headers=_as(ORG_A)),
        client.get("/api/v1/runs/prov-conc-2/provenance", headers=_as(ORG_A)),
        client.get("/api/v1/runs/prov-conc-1/provenance", headers=_as(ORG_A)),
        client.get("/api/v1/runs/no-such-run/provenance", headers=_as(ORG_A)),
        client.get("/api/v1/runs/prov-conc-2/provenance", headers=_as(ORG_A)),
    )
    assert [r.status_code for r in responses] == [200, 200, 200, 404, 200], [
        (r.status_code, r.text) for r in responses
    ]
    assert responses[0].json() == responses[2].json()
    assert responses[1].json() == responses[4].json()
    # Every sibling kept its own active transaction snapshot across the yield.
    assert snapshot_still_active == [True] * 5

    # Error exit (413) must also release the shared connection cleanly for siblings.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 5)
    too_large_responses = await asyncio.gather(
        client.get("/api/v1/runs/prov-conc-1/provenance", headers=_as(ORG_A)),
        client.get("/api/v1/runs/prov-conc-2/provenance", headers=_as(ORG_A)),
    )
    assert [r.status_code for r in too_large_responses] == [413, 413]
    monkeypatch.undo()

    # After 413s, subsequent normal export succeeds without dangling transaction.
    after_413 = await client.get(
        "/api/v1/runs/prov-conc-1/provenance", headers=_as(ORG_A)
    )
    assert after_413.status_code == 200, after_413.text

    # Caller with an existing uncommitted write transaction must not be rolled back.
    async with factory() as writer_db:
        writer_db.add(
            AgentRunTask(
                task_id="prov-conc-uncommitted-task",
                run_id="prov-conc-1",
                organization_id=uuid.UUID(ORG_A),
                task_key="uncommitted",
                task_type="research",
                objective="keep uncommitted",
                idempotency_key="prov-conc-uncommitted-idem",
                assigned_worker_type="uncommitted_worker",
                status="succeeded",
                created_at=T0,
                updated_at=T0,
            )
        )
        await writer_db.flush()
        records = await run_provenance.load_run_provenance_records(
            writer_db, run_id="prov-conc-1", organization_id=ORG_A
        )
        assert records is not None
        assert "uncommitted_worker" in {t.assigned_worker_type for t in records.tasks}
        await writer_db.commit()

    # Verify committed write survived load_run_provenance_records.
    async with factory() as verify_db:
        post_records = await run_provenance.load_run_provenance_records(
            verify_db, run_id="prov-conc-1", organization_id=ORG_A
        )
        assert post_records is not None
        assert "uncommitted_worker" in {
            t.assigned_worker_type for t in post_records.tasks
        }

    # File-backed SQLite WAL must still allow concurrent exports on distinct connections.
    wal_path = tmp_path / "provenance_wal_concurrent.db"
    wal_engine = create_async_engine(f"sqlite+aiosqlite:///{wal_path}")
    try:
        async with wal_engine.begin() as conn:
            await conn.execute(text("PRAGMA journal_mode=WAL"))
            for model in (
                AgentRun,
                AgentRunTask,
                AgentTaskAttempt,
                AgentRunConfigSnapshot,
                AgentToolInvocation,
                AgentArtifact,
                AgentEvidence,
                AgentClaimSupport,
            ):
                await conn.run_sync(model.__table__.create)
        wal_factory = async_sessionmaker(wal_engine, expire_on_commit=False)
        async with wal_factory() as seed_db:
            await _seed_provenance_run(seed_db, ORG_A, "prov-wal-1")

        entered = 0
        both_entered = asyncio.Event()
        seen_driver_conns: set[int] = set()

        async def _wal_barrier_get_run(
            self: RunLifecycleRepository, run_id: str, **kwargs: Any
        ) -> Any:
            nonlocal entered
            conn = await self.session.connection()
            raw = await conn.get_raw_connection()
            seen_driver_conns.add(id(getattr(raw, "driver_connection", None)))
            entered += 1
            if entered == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=2.0)
            return await original_get_run(self, run_id, **kwargs)

        monkeypatch.setattr(RunLifecycleRepository, "get_run", _wal_barrier_get_run)

        async def _load_one() -> Any:
            async with wal_factory() as db:
                return await run_provenance.load_run_provenance_records(
                    db, run_id="prov-wal-1", organization_id=ORG_A
                )

        res_a, res_b = await asyncio.gather(_load_one(), _load_one())
        assert res_a is not None and res_b is not None
        assert len(seen_driver_conns) == 2
    finally:
        await wal_engine.dispose()


async def test_run_provenance_redacts_database_url_query_password_in_ordinary_source_path(
    seeded, monkeypatch
) -> None:
    from sqlalchemy.dialects.postgresql import asyncpg as sa_asyncpg
    from sqlalchemy.engine.url import make_url

    from src.core.config import settings

    db_url = (
        "postgresql+asyncpg://research@localhost:5432/research_db"
        "?password=DbQuery%2BPass+8842"
    )
    _, connect_kwargs = sa_asyncpg.dialect().create_connect_args(make_url(db_url))
    assert connect_kwargs["password"] == "DbQuery+Pass 8842"

    monkeypatch.setattr(settings, "DATABASE_URL", db_url)
    monkeypatch.setenv(
        "MAINTENANCE_DATABASE_URL",
        "postgresql+asyncpg://maint@localhost:5432/research_db?password=EnvQuerySecret_9917",
    )

    client, factory = seeded
    org_id = uuid.UUID(ORG_A)
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-db-qpw",
            external_uri="https://papers.example.org/archive/DbQuery+Pass%208842/summary",
        )
        db.add_all(
            [
                AgentEvidence(
                    evidence_id="prov-db-qpw-ev-raw",
                    run_id="prov-db-qpw",
                    task_id="prov-db-qpw-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri="https://papers.example.org/archive/DbQuery%2BPass+8842/raw",
                    snapshot_artifact_id="prov-db-qpw-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=30),
                ),
                AgentEvidence(
                    evidence_id="prov-db-qpw-ev-env",
                    run_id="prov-db-qpw",
                    task_id="prov-db-qpw-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri="https://papers.example.org/archive/EnvQuerySecret_9917/report.pdf",
                    snapshot_artifact_id="prov-db-qpw-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:11-20",
                    locator_scheme="bytes",
                    locator_start=11,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=31),
                ),
                AgentEvidence(
                    evidence_id="prov-db-qpw-ev-decoded-plain",
                    run_id="prov-db-qpw",
                    task_id="prov-db-qpw-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri="https://papers.example.org/archive/DbQuery+Pass+8842/plain",
                    snapshot_artifact_id="prov-db-qpw-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:21-30",
                    locator_scheme="bytes",
                    locator_start=21,
                    locator_end=30,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=32),
                ),
            ]
        )
        await db.commit()

    resp = await client.get("/api/v1/runs/prov-db-qpw/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    body = resp.text
    for forbidden in (
        "DbQuery%2BPass+8842",
        "DbQuery+Pass+8842",
        "DbQuery+Pass 8842",
        "DbQuery+Pass%208842",
        "EnvQuerySecret_9917",
    ):
        assert forbidden not in body, f"Leaked database query password: {forbidden}"

    doc = resp.json()
    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["prov-db-qpw-ev-env"]["cerebro:source_uri"] == (
        "https://papers.example.org/archive/[REDACTED]/report.pdf"
    )
    assert ev_by_id["prov-db-qpw-ev-raw"]["cerebro:source_uri"] == (
        "https://papers.example.org/archive/[REDACTED]/raw"
    )
    assert ev_by_id["prov-db-qpw-ev-decoded-plain"]["cerebro:source_uri"] == (
        "https://papers.example.org/archive/[REDACTED]/plain"
    )
    # Partially percent-encoded form of the asyncpg decoded password fails closed.
    assert "cerebro:source_uri" not in ev_by_id["prov-db-qpw-ev-1"]


async def test_run_provenance_redacts_semicolon_in_asyncpg_query_password(
    seeded, monkeypatch
) -> None:
    from sqlalchemy.dialects.postgresql import asyncpg as sa_asyncpg
    from sqlalchemy.engine.url import make_url

    from src.core.config import settings

    db_url = (
        "postgresql+asyncpg://research@localhost:5432/research_db"
        "?password=DbSemi;Pass%2B8842+end"
    )
    _, connect_kwargs = sa_asyncpg.dialect().create_connect_args(make_url(db_url))
    assert connect_kwargs["password"] == "DbSemi;Pass+8842 end"
    monkeypatch.setattr(settings, "DATABASE_URL", db_url)

    client, factory = seeded
    org_id = uuid.UUID(ORG_A)
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-db-semi",
            external_uri=(
                "https://papers.example.org/archive/DbSemi%3BPass%2B8842%20end/summary"
            ),
        )
        db.add(
            AgentEvidence(
                evidence_id="prov-db-semi-ev-raw",
                run_id="prov-db-semi",
                task_id="prov-db-semi-task",
                organization_id=org_id,
                source_type="web_page",
                source_uri=(
                    "https://papers.example.org/archive/DbSemi;Pass%2B8842+end/raw"
                ),
                snapshot_artifact_id="prov-db-semi-snap-2",
                content_sha256="22" * 32,
                locator="bytes:0-10",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=10,
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0 + timedelta(seconds=30),
            )
        )
        await db.commit()

    resp = await client.get("/api/v1/runs/prov-db-semi/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    body = resp.text
    for forbidden in (
        "DbSemi%3BPass%2B8842%20end",
        "DbSemi;Pass%2B8842+end",
        "DbSemi;Pass+8842+end",
        "DbSemi;Pass+8842 end",
        "Pass%2B8842",
        "8842",
    ):
        assert forbidden not in body, f"Leaked semicolon query password: {forbidden}"


async def test_run_provenance_redacts_hash_in_asyncpg_authority_password(
    seeded, monkeypatch
) -> None:
    from sqlalchemy.dialects.postgresql import asyncpg as sa_asyncpg
    from sqlalchemy.engine.url import make_url

    from src.core.config import settings

    db_url = (
        "postgresql+asyncpg://research:DbHash#Pass%2B8842@localhost:5432/research_db"
    )
    _, connect_kwargs = sa_asyncpg.dialect().create_connect_args(make_url(db_url))
    assert connect_kwargs["password"] == "DbHash#Pass+8842"
    monkeypatch.setattr(settings, "DATABASE_URL", db_url)

    client, factory = seeded
    org_id = uuid.UUID(ORG_A)
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-db-hash",
            external_uri=(
                "https://papers.example.org/archive/DbHash%23Pass%2B8842/summary"
            ),
        )
        db.add(
            AgentEvidence(
                evidence_id="prov-db-hash-ev-raw",
                run_id="prov-db-hash",
                task_id="prov-db-hash-task",
                organization_id=org_id,
                source_type="web_page",
                source_uri=(
                    "https://papers.example.org/archive/DbHash#Pass%2B8842/raw"
                ),
                snapshot_artifact_id="prov-db-hash-snap-2",
                content_sha256="22" * 32,
                locator="bytes:0-10",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=10,
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0 + timedelta(seconds=30),
            )
        )
        await db.commit()

    resp = await client.get("/api/v1/runs/prov-db-hash/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    body = resp.text
    for forbidden in (
        "DbHash%23Pass%2B8842",
        "DbHash#Pass%2B8842",
        "DbHash#Pass+8842",
        "Pass%2B8842",
        "8842",
    ):
        assert forbidden not in body, f"Leaked hash authority password: {forbidden}"


async def _create_provenance_sqlite_factory(
    url: str, *, wal: bool = False, **engine_kwargs: Any
) -> tuple[Any, async_sessionmaker[AsyncSession]]:
    from sqlalchemy import text

    engine = create_async_engine(url, **engine_kwargs)
    async with engine.begin() as conn:
        if wal:
            await conn.execute(text("PRAGMA journal_mode=WAL"))
        for model in (
            AgentRun,
            AgentRunTask,
            AgentTaskAttempt,
            AgentRunConfigSnapshot,
            AgentToolInvocation,
            AgentArtifact,
            AgentEvidence,
            AgentClaimSupport,
        ):
            await conn.run_sync(model.__table__.create)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


async def test_run_provenance_two_session_sqlite_wal_isolation_and_writer_rollback(
    tmp_path,
) -> None:
    from sqlalchemy import select, update
    from sqlalchemy.pool import NullPool

    from src.core.claims import run_provenance

    wal_path = tmp_path / "provenance_two_session_wal.db"
    wal_engine, wal_factory = await _create_provenance_sqlite_factory(
        f"sqlite+aiosqlite:///{wal_path}", wal=True, poolclass=NullPool
    )
    try:
        async with wal_factory() as seed_db:
            await _seed_provenance_run(seed_db, ORG_A, "prov-wal-iso")

        async with wal_factory() as writer_db:
            await writer_db.execute(
                update(AgentRun)
                .where(AgentRun.run_id == "prov-wal-iso")
                .values(status="failed")
            )
            async with wal_factory() as export_db:
                records = await run_provenance.load_run_provenance_records(
                    export_db, run_id="prov-wal-iso", organization_id=ORG_A
                )
                await export_db.commit()
                assert records is not None
                assert records.run.status == "succeeded"
            await writer_db.rollback()

        async with wal_factory() as verify_db:
            wal_status = (
                await verify_db.execute(
                    select(AgentRun.status).where(AgentRun.run_id == "prov-wal-iso")
                )
            ).scalar_one()
            assert wal_status == "succeeded"
    finally:
        await wal_engine.dispose()


async def test_run_provenance_redacts_redis_ssl_password_and_preserves_db_query_hash_prefix(
    seeded, monkeypatch
) -> None:
    import redis.connection
    from sqlalchemy.dialects.postgresql import asyncpg as sa_asyncpg
    from sqlalchemy.engine.url import make_url

    from src.core.config import settings

    redis_tls_url = (
        "rediss://localhost:6379/0?ssl_cert_reqs=required"
        "&ssl_password=RedisTls%2BPass+7741"
    )
    db_qhash_url = (
        "postgresql+asyncpg://research@localhost:5432/research_db"
        "?password=literature_review#DbSecret_9911"
    )
    assert redis.connection.parse_url(redis_tls_url)["ssl_password"] == (
        "RedisTls+Pass 7741"
    )
    _, db_kw = sa_asyncpg.dialect().create_connect_args(make_url(db_qhash_url))
    assert db_kw["password"] == "literature_review#DbSecret_9911"

    monkeypatch.setattr(settings, "REDIS_URL", redis_tls_url)
    monkeypatch.setattr(settings, "DATABASE_URL", db_qhash_url)

    client, factory = seeded
    org_id = uuid.UUID(ORG_A)
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-redis-qhash",
            external_uri=(
                "https://papers.example.org/archive/RedisTls+Pass%207741/summary"
            ),
        )
        db.add_all(
            [
                AgentEvidence(
                    evidence_id="prov-redis-qhash-ev-raw-tls",
                    run_id="prov-redis-qhash",
                    task_id="prov-redis-qhash-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=(
                        "https://papers.example.org/archive/RedisTls%2BPass+7741/raw"
                    ),
                    snapshot_artifact_id="prov-redis-qhash-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=30),
                ),
                AgentEvidence(
                    evidence_id="prov-redis-qhash-ev-full-db",
                    run_id="prov-redis-qhash",
                    task_id="prov-redis-qhash-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=(
                        "https://papers.example.org/archive/"
                        "literature_review#DbSecret_9911"
                    ),
                    snapshot_artifact_id="prov-redis-qhash-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:11-20",
                    locator_scheme="bytes",
                    locator_start=11,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=31),
                ),
                AgentEvidence(
                    evidence_id="prov-redis-qhash-ev-ordinary",
                    run_id="prov-redis-qhash",
                    task_id="prov-redis-qhash-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=(
                        "https://papers.example.org/topics/literature_review/summary"
                    ),
                    snapshot_artifact_id="prov-redis-qhash-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:21-30",
                    locator_scheme="bytes",
                    locator_start=21,
                    locator_end=30,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=32),
                ),
            ]
        )
        await db.commit()

    resp = await client.get(
        "/api/v1/runs/prov-redis-qhash/provenance", headers=_as(ORG_A)
    )
    assert resp.status_code == 200, resp.text
    body = resp.text
    for forbidden in (
        "RedisTls%2BPass+7741",
        "RedisTls+Pass+7741",
        "RedisTls+Pass 7741",
        "RedisTls+Pass%207741",
        "DbSecret_9911",
    ):
        assert forbidden not in body, f"Leaked secret: {forbidden}"

    doc = resp.json()
    worker_types = {attrs["cerebro:worker_type"] for attrs in doc["agent"].values()}
    assert worker_types == {"literature_review"}
    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["prov-redis-qhash-ev-ordinary"]["cerebro:source_uri"] == (
        "https://papers.example.org/topics/literature_review/summary"
    )


async def test_run_provenance_wal_snapshot_rolls_back_on_exit(
    tmp_path,
) -> None:
    from sqlalchemy import select, update
    from sqlalchemy.pool import NullPool

    from src.core.claims import run_provenance

    wal_path = tmp_path / "provenance_wal_reuse.db"
    engine, factory = await _create_provenance_sqlite_factory(
        f"sqlite+aiosqlite:///{wal_path}", wal=True, poolclass=NullPool
    )
    try:
        async with factory() as seed_db:
            await _seed_provenance_run(seed_db, ORG_A, "wal-reuse-1")
            await _seed_provenance_run(seed_db, ORG_A, "wal-reuse-2")

        async with factory() as sess1:
            rec1 = await run_provenance.load_run_provenance_records(
                sess1, run_id="wal-reuse-1", organization_id=ORG_A
            )
            assert rec1 is not None
            assert rec1.run.status == "succeeded"
            assert not sess1.in_transaction(), (
                "WAL snapshot leaked open transaction on exit"
            )

            async with factory() as sess2:
                await sess2.execute(
                    update(AgentRun)
                    .where(AgentRun.run_id == "wal-reuse-2")
                    .values(status="failed")
                )
                await sess2.commit()

            rec2 = await run_provenance.load_run_provenance_records(
                sess1, run_id="wal-reuse-2", organization_id=ORG_A
            )
            assert rec2 is not None
            assert rec2.run.status == "failed"
            assert not sess1.in_transaction()

            # Subsequent write on reused sess1 must not fail with SQLITE_BUSY_SNAPSHOT.
            await sess1.execute(
                update(AgentRun)
                .where(AgentRun.run_id == "wal-reuse-1")
                .values(status="cancelled")
            )
            await sess1.commit()

        # Positive control: caller-started transaction is NOT prematurely rolled back.
        async with factory() as sess3:
            await sess3.execute(select(1))
            assert sess3.in_transaction()
            rec3 = await run_provenance.load_run_provenance_records(
                sess3, run_id="wal-reuse-1", organization_id=ORG_A
            )
            assert rec3 is not None
            assert rec3.run.status == "cancelled"
            assert sess3.in_transaction()
            await sess3.rollback()
    finally:
        await engine.dispose()


async def _assert_sqlite_master_cleanup_for_backend(
    monkeypatch,
    *,
    label: str,
    url: str,
    use_wal: bool,
    poolclass: Any,
) -> None:
    import asyncio

    import pytest
    from sqlalchemy import event, select, update
    from sqlalchemy.ext.asyncio import AsyncConnection

    from src.core.claims import run_provenance

    orig_exec_driver_sql = AsyncConnection.exec_driver_sql
    engine, factory = await _create_provenance_sqlite_factory(
        url, wal=use_wal, poolclass=poolclass
    )
    try:
        async with factory() as seed_db:
            await _seed_provenance_run(seed_db, ORG_A, f"prov-sm-{label}")

        inject_exc: list[BaseException | None] = [None]

        def _maybe_fail_sqlite_master(
            _conn: Any,
            _cursor: Any,
            statement: str,
            _params: Any,
            _context: Any,
            _executemany: bool,
        ) -> None:
            if "sqlite_master" in statement and inject_exc[0] is not None:
                exc = inject_exc[0]
                inject_exc[0] = None
                raise exc

        event.listen(
            engine.sync_engine, "before_cursor_execute", _maybe_fail_sqlite_master
        )
        try:
            # Case 4a: RuntimeError during sqlite_master read cleans up loader-started tx & checkout.
            async with factory() as sess:
                inject_exc[0] = RuntimeError("sqlite_master read failure")
                with pytest.raises(RuntimeError, match="sqlite_master read failure"):
                    await run_provenance.load_run_provenance_records(
                        sess, run_id=f"prov-sm-{label}", organization_id=ORG_A
                    )
                assert not sess.in_transaction(), (
                    f"{label}: SQLAlchemy transaction leaked after sqlite_master failure"
                )

                ok = await run_provenance.load_run_provenance_records(
                    sess, run_id=f"prov-sm-{label}", organization_id=ORG_A
                )
                assert ok is not None
                assert not sess.in_transaction()

            # Case 4b-i: Task cancellation at the sqlite_master await after BEGIN DEFERRED
            # cleans up SQLAlchemy tx, driver tx, and checkout.
            cancel_flag = [True]

            async def _cancel_on_sqlite_master(
                self: AsyncConnection,
                statement: str,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                if "sqlite_master" in statement and cancel_flag[0]:
                    cancel_flag[0] = False
                    raise asyncio.CancelledError()
                return await orig_exec_driver_sql(self, statement, *args, **kwargs)

            monkeypatch.setattr(
                AsyncConnection, "exec_driver_sql", _cancel_on_sqlite_master
            )
            try:
                async with factory() as sess2:
                    with pytest.raises(asyncio.CancelledError):
                        await run_provenance.load_run_provenance_records(
                            sess2, run_id=f"prov-sm-{label}", organization_id=ORG_A
                        )
                    assert not sess2.in_transaction(), (
                        f"{label}: SQLAlchemy tx leaked after sqlite_master cancellation"
                    )

                    await sess2.execute(
                        update(AgentRun)
                        .where(AgentRun.run_id == f"prov-sm-{label}")
                        .values(status="cancelled")
                    )
                    await sess2.commit()
            finally:
                monkeypatch.setattr(
                    AsyncConnection, "exec_driver_sql", orig_exec_driver_sql
                )

            # Case 4b-ii: Cancellation inside cursor execution (WAL NullPool).
            async with factory() as sess2b:
                inject_exc[0] = asyncio.CancelledError()
                with pytest.raises(asyncio.CancelledError):
                    await run_provenance.load_run_provenance_records(
                        sess2b, run_id=f"prov-sm-{label}", organization_id=ORG_A
                    )
                assert not sess2b.in_transaction()
                ok2 = await run_provenance.load_run_provenance_records(
                    sess2b, run_id=f"prov-sm-{label}", organization_id=ORG_A
                )
                assert ok2 is not None
                assert ok2.run.status == "cancelled"

            # Case 4c: Caller-started transactions (lazy begin and active write) are preserved.
            async with factory() as sess3:
                await sess3.begin()
                assert sess3.in_transaction()
                inject_exc[0] = RuntimeError("sqlite_master caller tx failure")
                with pytest.raises(
                    RuntimeError, match="sqlite_master caller tx failure"
                ):
                    await run_provenance.load_run_provenance_records(
                        sess3, run_id=f"prov-sm-{label}", organization_id=ORG_A
                    )
                assert sess3.in_transaction(), (
                    f"{label}: caller-started lazy transaction was rolled back"
                )
                await sess3.rollback()

            async with factory() as sess4:
                await sess4.execute(
                    update(AgentRun)
                    .where(AgentRun.run_id == f"prov-sm-{label}")
                    .values(status="failed")
                )
                loaded = await run_provenance.load_run_provenance_records(
                    sess4, run_id=f"prov-sm-{label}", organization_id=ORG_A
                )
                assert loaded is not None
                assert loaded.run.status == "failed"
                assert sess4.in_transaction()
                still_pending = (
                    await sess4.execute(
                        select(AgentRun.status).where(
                            AgentRun.run_id == f"prov-sm-{label}"
                        )
                    )
                ).scalar_one()
                assert still_pending == "failed"
                await sess4.rollback()
        finally:
            event.remove(
                engine.sync_engine,
                "before_cursor_execute",
                _maybe_fail_sqlite_master,
            )
    finally:
        await engine.dispose()


async def test_run_provenance_sqlite_snapshot_cleans_up_on_sqlite_master_failure_and_cancellation(
    tmp_path, monkeypatch
) -> None:
    from sqlalchemy.pool import NullPool

    await _assert_sqlite_master_cleanup_for_backend(
        monkeypatch,
        label="wal_null_pool",
        url=f"sqlite+aiosqlite:///{tmp_path / 'sqlite_master_cleanup.db'}",
        use_wal=True,
        poolclass=NullPool,
    )


async def test_run_provenance_caller_tx_survives_cancellation_inside_driver_read(
    tmp_path, monkeypatch
) -> None:
    import asyncio
    from datetime import UTC, datetime

    import pytest
    from sqlalchemy import select
    from sqlalchemy.dialects.sqlite.aiosqlite import AsyncAdapt_aiosqlite_cursor
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.pool import AsyncAdaptedQueuePool

    from src.core.claims import run_provenance
    from src.models.db.run_lifecycle import AgentRun

    url = f"sqlite+aiosqlite:///{tmp_path / 'caller_tx_driver_cancel.db'}"
    engine, factory = await _create_provenance_sqlite_factory(
        url, wal=True, poolclass=AsyncAdaptedQueuePool
    )
    t0 = datetime(2026, 11, 7, tzinfo=UTC)
    orig_execute_async = AsyncAdapt_aiosqlite_cursor._execute_async

    try:
        async with factory() as seed:
            seed.add(
                AgentRun(
                    run_id="prov-cancel-driver-target",
                    tenant_id=ORG_A,
                    organization_id=uuid.UUID(ORG_A),
                    workflow_definition_id="wf.cancel",
                    workflow_definition_version="1.0",
                    routing_policy_id="rp.cancel",
                    routing_policy_version="1.0",
                    idempotency_key="prov-cancel-driver-target",
                    requested_by="seed",
                    status="succeeded",
                    created_at=t0,
                    updated_at=t0,
                )
            )
            await seed.commit()

        # Case 1: Caller-owned session transaction cancelled inside driver execution.
        entered = asyncio.Event()
        release = asyncio.Event()
        armed = [True]
        sql_after_cancel: list[str] = []
        cancelled_yet = [False]

        async def _paused_execute_async(
            self: Any, operation: Any, parameters: Any
        ) -> Any:
            op = str(operation)
            if cancelled_yet[0]:
                sql_after_cancel.append(op)
            if armed[0] and "FROM agent_runs" in op:
                armed[0] = False
                entered.set()
                await asyncio.wait_for(release.wait(), timeout=5.0)
            return await orig_execute_async(self, operation, parameters)

        with monkeypatch.context() as mp:
            mp.setattr(
                AsyncAdapt_aiosqlite_cursor, "_execute_async", _paused_execute_async
            )

            async with factory() as sess:
                sess.add(
                    AgentRun(
                        run_id="prov-cancel-driver-keep",
                        tenant_id=ORG_A,
                        organization_id=uuid.UUID(ORG_A),
                        workflow_definition_id="wf.cancel",
                        workflow_definition_version="1.0",
                        routing_policy_id="rp.cancel",
                        routing_policy_version="1.0",
                        idempotency_key="prov-cancel-driver-keep",
                        requested_by="caller",
                        status="running",
                        created_at=t0,
                        updated_at=t0,
                    )
                )
                await sess.flush()

                task = asyncio.create_task(
                    run_provenance.load_run_provenance_records(
                        sess,
                        run_id="prov-cancel-driver-target",
                        organization_id=ORG_A,
                    )
                )
                await asyncio.wait_for(entered.wait(), timeout=5.0)
                cancelled_yet[0] = True
                task.cancel()
                await asyncio.sleep(0.02)
                assert not task.done(), (
                    "in-flight caller-owned driver read must be joined before propagating cancellation"
                )
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task

                assert sess.in_transaction()
                assert not any("agent_evidence" in s for s in sql_after_cancel), (
                    f"later loader queries ran after cancellation: {sql_after_cancel}"
                )
                # Next query on the same caller transaction must NOT raise PendingRollbackError.
                seen = (
                    await sess.execute(
                        select(AgentRun.run_id).where(
                            AgentRun.run_id == "prov-cancel-driver-keep"
                        )
                    )
                ).scalar_one()
                assert seen == "prov-cancel-driver-keep"
                await sess.commit()

        async with factory() as verify_sess:
            persisted = (
                await verify_sess.execute(
                    select(AgentRun.run_id).where(
                        AgentRun.run_id == "prov-cancel-driver-keep"
                    )
                )
            ).scalar_one_or_none()
            assert persisted == "prov-cancel-driver-keep"

        # Case 2: Caller-owned AsyncConnection with outer transaction cancelled inside driver read.
        entered.clear()
        release.clear()
        armed[0] = True
        cancelled_yet[0] = False
        sql_after_cancel.clear()

        with monkeypatch.context() as mp:
            mp.setattr(
                AsyncAdapt_aiosqlite_cursor, "_execute_async", _paused_execute_async
            )

            async with (
                engine.begin() as caller_conn,
                AsyncSession(
                    bind=caller_conn,
                    expire_on_commit=False,
                    join_transaction_mode="conditional_savepoint",
                ) as bound_sess,
            ):
                bound_sess.add(
                    AgentRun(
                        run_id="prov-cancel-driver-keep-bound",
                        tenant_id=ORG_A,
                        organization_id=uuid.UUID(ORG_A),
                        workflow_definition_id="wf.cancel",
                        workflow_definition_version="1.0",
                        routing_policy_id="rp.cancel",
                        routing_policy_version="1.0",
                        idempotency_key="prov-cancel-driver-keep-bound",
                        requested_by="caller-bound",
                        status="running",
                        created_at=t0,
                        updated_at=t0,
                    )
                )
                await bound_sess.flush()

                task2 = asyncio.create_task(
                    run_provenance.load_run_provenance_records(
                        bound_sess,
                        run_id="prov-cancel-driver-target",
                        organization_id=ORG_A,
                    )
                )
                await asyncio.wait_for(entered.wait(), timeout=5.0)
                cancelled_yet[0] = True
                task2.cancel()
                await asyncio.sleep(0.02)
                assert not task2.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task2

                assert bound_sess.in_transaction()
                assert not caller_conn.invalidated
                seen2 = (
                    await bound_sess.execute(
                        select(AgentRun.run_id).where(
                            AgentRun.run_id == "prov-cancel-driver-keep-bound"
                        )
                    )
                ).scalar_one()
                assert seen2 == "prov-cancel-driver-keep-bound"

        async with factory() as verify_sess2:
            persisted2 = (
                await verify_sess2.execute(
                    select(AgentRun.run_id).where(
                        AgentRun.run_id == "prov-cancel-driver-keep-bound"
                    )
                )
            ).scalar_one_or_none()
            assert persisted2 == "prov-cancel-driver-keep-bound"
    finally:
        await engine.dispose()


async def test_run_provenance_fresh_session_bound_to_caller_connection_preserves_outer_transaction(
    tmp_path, monkeypatch
) -> None:
    import pytest
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.pool import NullPool

    from src.core.claims import run_provenance
    from src.core.claims._provenance_loader import ProvenanceTooLargeError

    backends: list[tuple[str, str, bool, Any]] = [
        (
            "wal_null_pool",
            f"sqlite+aiosqlite:///{tmp_path / 'caller_conn_wal.db'}",
            True,
            NullPool,
        ),
    ]

    for label, url, use_wal, poolclass in backends:
        engine, factory = await _create_provenance_sqlite_factory(
            url, wal=use_wal, poolclass=poolclass
        )
        try:
            async with engine.begin() as setup_conn:
                await setup_conn.execute(
                    text(
                        "CREATE TABLE caller_outer_tx_rows "
                        "(id TEXT PRIMARY KEY, note TEXT NOT NULL)"
                    )
                )
            async with factory() as seed_db:
                await _seed_provenance_run(seed_db, ORG_A, f"prov-outer-{label}")

            # Case 1a: Caller writes via engine.begin() connection, then opens a fresh
            # AsyncSession(bind=conn) (no session tx on entry) and loads provenance.
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "INSERT INTO caller_outer_tx_rows (id, note) "
                        "VALUES (:id, :note)"
                    ),
                    {"id": "before-load", "note": "must-commit"},
                )
                async with AsyncSession(bind=conn, expire_on_commit=False) as sess:
                    assert not sess.in_transaction()
                    assert conn.in_transaction()
                    records = await run_provenance.load_run_provenance_records(
                        sess, run_id=f"prov-outer-{label}", organization_id=ORG_A
                    )
                    assert records is not None
                    assert conn.in_transaction(), (
                        f"{label}: snapshot cleanup ended caller outer transaction"
                    )
                assert conn.in_transaction(), (
                    f"{label}: caller outer transaction lost after session exit"
                )

            # Fresh checkout must see the committed row.
            async with engine.connect() as verify_conn:
                rows = (
                    await verify_conn.execute(
                        text(
                            "SELECT id, note FROM caller_outer_tx_rows "
                            "WHERE id = 'before-load'"
                        )
                    )
                ).all()
                assert rows == [("before-load", "must-commit")], (
                    f"{label}: caller row lost after provenance load: {rows!r}"
                )

            # Case 1b: engine.begin() has NOT executed SQL yet (driver in_transaction=False,
            # conn.in_transaction()=True); fresh AsyncSession(bind=conn) loads provenance,
            # then caller inserts a row and commits.
            async with engine.begin() as conn:
                async with AsyncSession(bind=conn, expire_on_commit=False) as sess:
                    assert not sess.in_transaction()
                    assert conn.in_transaction()
                    records = await run_provenance.load_run_provenance_records(
                        sess, run_id=f"prov-outer-{label}", organization_id=ORG_A
                    )
                    assert records is not None
                    assert conn.in_transaction(), (
                        f"{label}: outer tx closed when no prior DML had run"
                    )
                await conn.execute(
                    text(
                        "INSERT INTO caller_outer_tx_rows (id, note) "
                        "VALUES (:id, :note)"
                    ),
                    {"id": "after-load", "note": "must-also-commit"},
                )

            async with engine.connect() as verify_conn:
                rows_after = (
                    await verify_conn.execute(
                        text(
                            "SELECT id, note FROM caller_outer_tx_rows "
                            "WHERE id = 'after-load'"
                        )
                    )
                ).all()
                assert rows_after == [("after-load", "must-also-commit")], (
                    f"{label}: post-load caller row lost: {rows_after!r}"
                )

            # Case 1c: Loader raises ProvenanceTooLargeError inside engine.begin();
            # caller catches it and outer transaction still commits cleanly.
            monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 1)
            try:
                async with engine.begin() as conn:
                    await conn.execute(
                        text(
                            "INSERT INTO caller_outer_tx_rows (id, note) "
                            "VALUES (:id, :note)"
                        ),
                        {"id": "after-error", "note": "survives-caught-error"},
                    )
                    async with AsyncSession(bind=conn, expire_on_commit=False) as sess:
                        assert not sess.in_transaction()
                        with pytest.raises(ProvenanceTooLargeError):
                            await run_provenance.load_run_provenance_records(
                                sess,
                                run_id=f"prov-outer-{label}",
                                organization_id=ORG_A,
                            )
                        assert conn.in_transaction(), (
                            f"{label}: outer tx rolled back on caught loader error"
                        )
            finally:
                monkeypatch.undo()

            async with engine.connect() as verify_conn:
                rows_err = (
                    await verify_conn.execute(
                        text(
                            "SELECT id, note FROM caller_outer_tx_rows "
                            "WHERE id = 'after-error'"
                        )
                    )
                ).all()
                assert rows_err == [("after-error", "survives-caught-error")], (
                    f"{label}: caller row lost after caught loader error: {rows_err!r}"
                )

            # Case 1d (control): engine.connect() WITHOUT an outer transaction;
            # loader starts the snapshot and MUST clean it up on exit.
            async with engine.connect() as conn:
                assert not conn.in_transaction()
                async with AsyncSession(bind=conn, expire_on_commit=False) as sess:
                    records = await run_provenance.load_run_provenance_records(
                        sess, run_id=f"prov-outer-{label}", organization_id=ORG_A
                    )
                    assert records is not None
                    assert not sess.in_transaction(), (
                        f"{label}: loader leaked session tx on non-transactional conn"
                    )
                assert not conn.in_transaction(), (
                    f"{label}: loader leaked conn tx on non-transactional conn"
                )
                raw = await conn.get_raw_connection()
                assert not raw.driver_connection.in_transaction, (
                    f"{label}: loader leaked driver tx on non-transactional conn"
                )
        finally:
            await engine.dispose()


async def test_run_provenance_api_redacts_sso_saml_oauth_cas_params_and_bare_jwts(
    seeded,
) -> None:
    import base64
    from urllib.parse import quote

    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    client, factory = seeded
    jar_payload_b64 = _b64u(b'{"iss":"app1","sub":"API_JAR_SECRET_1"}')
    jar_jwt = ".".join(
        (_b64u(b'{"alg":"RS256","typ":"JWT"}'), jar_payload_b64, "API_JAR_SIG_1")
    )
    path_jwt = ".".join(
        (
            _b64u(b'{"alg":"RS256"}'),
            _b64u(b'{"sub":"API_PATH_JWT_2"}'),
            "API_PATH_JWT_SIG_2",
        )
    )
    nested_sso = quote(
        "https://sso.example.org/acs?SAMLResponse=API_SAML_NESTED_3"
        "&client_assertion=API_CA_NESTED_3&ticket=API_CAS_NESTED_3",
        safe="",
    )
    benign_uri = (
        "https://idp.example.org/authorize"
        "?client_assertion_type=urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
        "&login_hint=researcher&request=summary&ticket_id=T-42&article=7"
    )

    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-sso-jwt",
            external_uri=(
                "https://sso.example.org/acs"
                "?SAMLResponse=API_SAML_DIRECT_1&client_assertion=API_CA_DIRECT_1"
                "&assertion=API_ASSERT_DIRECT_1&id_token_hint=API_IDH_DIRECT_1"
                "&access_token_hint=API_ACCH_DIRECT_1&SAMLart=API_ART_DIRECT_1"
                "&ticket=API_CAS_DIRECT_1&RelayState=home"
            ),
        )
        org_id = uuid.UUID(ORG_A)
        db.add_all(
            [
                AgentEvidence(
                    evidence_id="prov-sso-jwt-ev-jar",
                    run_id="prov-sso-jwt",
                    task_id="prov-sso-jwt-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=(
                        f"https://idp.example.org/authorize?client_id=app1"
                        f"&request={jar_jwt}&scope=openid"
                    ),
                    snapshot_artifact_id="prov-sso-jwt-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=20),
                ),
                AgentEvidence(
                    evidence_id="prov-sso-jwt-ev-nested-mat",
                    run_id="prov-sso-jwt",
                    task_id="prov-sso-jwt-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=(
                        f"https://proxy.example.org/api;ticket=API_MAT_TKT_4;v=2/r"
                        f"?ref=1&next={nested_sso}#/cb?SAMLart=API_FRAG_ART_4&page=1"
                    ),
                    snapshot_artifact_id="prov-sso-jwt-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:11-20",
                    locator_scheme="bytes",
                    locator_start=11,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=21),
                ),
                AgentEvidence(
                    evidence_id="prov-sso-jwt-ev-path-jwt",
                    run_id="prov-sso-jwt",
                    task_id="prov-sso-jwt-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=f"https://idp.example.org/auth/{path_jwt}/cb",
                    snapshot_artifact_id="prov-sso-jwt-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:21-30",
                    locator_scheme="bytes",
                    locator_start=21,
                    locator_end=30,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=22),
                ),
                AgentEvidence(
                    evidence_id="prov-sso-jwt-ev-benign",
                    run_id="prov-sso-jwt",
                    task_id="prov-sso-jwt-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=benign_uri,
                    snapshot_artifact_id="prov-sso-jwt-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:31-40",
                    locator_scheme="bytes",
                    locator_start=31,
                    locator_end=40,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=23),
                ),
            ]
        )
        await db.commit()

    resp = await client.get("/api/v1/runs/prov-sso-jwt/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    body = resp.text
    for forbidden in (
        "API_SAML_DIRECT_1",
        "API_CA_DIRECT_1",
        "API_ASSERT_DIRECT_1",
        "API_IDH_DIRECT_1",
        "API_ACCH_DIRECT_1",
        "API_ART_DIRECT_1",
        "API_CAS_DIRECT_1",
        "API_JAR_SIG_1",
        jar_payload_b64,
        "API_PATH_JWT_SIG_2",
        "API_SAML_NESTED_3",
        "API_CA_NESTED_3",
        "API_CAS_NESTED_3",
        "API_MAT_TKT_4",
        "API_FRAG_ART_4",
    ):
        assert forbidden not in body, f"Leaked: {forbidden}"

    doc = resp.json()
    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["prov-sso-jwt-ev-jar"]["cerebro:source_uri"] == (
        "https://idp.example.org/authorize?client_id=app1&request=[REDACTED]&scope=openid"
    )
    assert "v=2/r" in ev_by_id["prov-sso-jwt-ev-nested-mat"]["cerebro:source_uri"]
    assert "page=1" in ev_by_id["prov-sso-jwt-ev-nested-mat"]["cerebro:source_uri"]
    assert "cerebro:source_uri" not in ev_by_id["prov-sso-jwt-ev-path-jwt"]
    assert ev_by_id["prov-sso-jwt-ev-benign"]["cerebro:source_uri"] == benign_uri


async def test_run_provenance_api_redacts_oauth_device_pkce_and_verifier_params(
    seeded,
) -> None:
    from urllib.parse import quote

    client, factory = seeded
    nested_oauth = quote(
        "https://idp.example.org/token?device_code=API_DEV_NESTED_1"
        "&user_code=API_USR_NESTED_1&code_verifier=API_CV_NESTED_1"
        "&oauth_verifier=API_OV_NESTED_1",
        safe="",
    )
    benign_oauth_uri = (
        "https://idp.example.org/device"
        "?code_challenge=E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        "&code_challenge_method=S256"
        "&verification_uri=https://idp.example.org/activate"
        "&country_code=US&device_id=dev-1&user_id=u-1"
        "&oauth_version=1.0&oauth_nonce=n-1&verifier=orcid"
    )

    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-oauth-uri",
            external_uri=(
                "https://idp.example.org/token"
                "?device_code=API_DEV_DIRECT_1&user_code=API_USR_DIRECT_1"
                "&code_verifier=API_CV_DIRECT_1&oauth_verifier=API_OV_DIRECT_1"
                "&client_id=app1"
            ),
        )
        org_id = uuid.UUID(ORG_A)
        db.add_all(
            [
                AgentEvidence(
                    evidence_id="prov-oauth-ev-norm",
                    run_id="prov-oauth-uri",
                    task_id="prov-oauth-uri-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=(
                        "https://idp.example.org/cb"
                        "?DEVICE-CODE=API_DEV_NORM_2&userCode=API_USR_NORM_2"
                        "&pkce_code_verifier=API_CV_NORM_2"
                        "&x-oauth-verifier=API_OV_NORM_2&ref=2"
                    ),
                    snapshot_artifact_id="prov-oauth-uri-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=20),
                ),
                AgentEvidence(
                    evidence_id="prov-oauth-ev-nested-mat-frag",
                    run_id="prov-oauth-uri",
                    task_id="prov-oauth-uri-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=(
                        f"https://proxy.example.org/oauth;device_code=API_MAT_DEV_3;v=2/r"
                        f"?ref=3&next={nested_oauth}"
                        f"&verification_uri_complete=https://idp.example.org/activate?user_code=API_UNENC_USR_3"
                        f"#/cb?code_verifier=API_FRAG_CV_3&oauth_verifier=API_FRAG_OV_3&page=1"
                    ),
                    snapshot_artifact_id="prov-oauth-uri-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:11-20",
                    locator_scheme="bytes",
                    locator_start=11,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=21),
                ),
                AgentEvidence(
                    evidence_id="prov-oauth-ev-fail-closed",
                    run_id="prov-oauth-uri",
                    task_id="prov-oauth-uri-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri="https://idp.example.org/oauth%3Bcode_verifier%3DAPI_ENCMAT_CV_4/cb",
                    snapshot_artifact_id="prov-oauth-uri-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:21-30",
                    locator_scheme="bytes",
                    locator_start=21,
                    locator_end=30,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=22),
                ),
                AgentEvidence(
                    evidence_id="prov-oauth-ev-benign",
                    run_id="prov-oauth-uri",
                    task_id="prov-oauth-uri-task",
                    organization_id=org_id,
                    source_type="web_page",
                    source_uri=benign_oauth_uri,
                    snapshot_artifact_id="prov-oauth-uri-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:31-40",
                    locator_scheme="bytes",
                    locator_start=31,
                    locator_end=40,
                    trust="external_untrusted",
                    producer_kind="system",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=23),
                ),
            ]
        )
        await db.commit()

    resp = await client.get(
        "/api/v1/runs/prov-oauth-uri/provenance", headers=_as(ORG_A)
    )
    assert resp.status_code == 200, resp.text
    body = resp.text
    for forbidden in (
        "API_DEV_DIRECT_1",
        "API_USR_DIRECT_1",
        "API_CV_DIRECT_1",
        "API_OV_DIRECT_1",
        "API_DEV_NORM_2",
        "API_USR_NORM_2",
        "API_CV_NORM_2",
        "API_OV_NORM_2",
        "API_DEV_NESTED_1",
        "API_USR_NESTED_1",
        "API_CV_NESTED_1",
        "API_OV_NESTED_1",
        "API_MAT_DEV_3",
        "API_UNENC_USR_3",
        "API_FRAG_CV_3",
        "API_FRAG_OV_3",
        "API_ENCMAT_CV_4",
    ):
        assert forbidden not in body, f"Leaked: {forbidden}"

    doc = resp.json()
    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["prov-oauth-uri-ev-1"]["cerebro:source_uri"] == (
        "https://idp.example.org/token"
        "?device_code=[REDACTED]&user_code=[REDACTED]"
        "&code_verifier=[REDACTED]&oauth_verifier=[REDACTED]"
        "&client_id=app1"
    )
    assert "ref=2" in ev_by_id["prov-oauth-ev-norm"]["cerebro:source_uri"]
    assert "v=2/r" in ev_by_id["prov-oauth-ev-nested-mat-frag"]["cerebro:source_uri"]
    assert "page=1" in ev_by_id["prov-oauth-ev-nested-mat-frag"]["cerebro:source_uri"]
    assert "cerebro:source_uri" not in ev_by_id["prov-oauth-ev-fail-closed"]
    assert ev_by_id["prov-oauth-ev-benign"]["cerebro:source_uri"] == benign_oauth_uri


async def test_run_provenance_api_colliding_redacted_worker_name_matches_sql_precount_and_relations(
    seeded, monkeypatch
) -> None:
    import hashlib

    from src.core.claims import run_provenance
    from src.core.config import settings

    secret_val = "API_WORKER_COLLISION_SECRET_987"
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", secret_val)

    secret_worker = f"worker-{secret_val}"
    full_digest = hashlib.sha256(secret_worker.encode("utf-8")).hexdigest()
    literal_old16 = f"redacted-{full_digest[:16]}"
    literal_dot64 = f"redacted.{full_digest}"

    client, factory = seeded
    async with factory() as db:
        await _seed_provenance_run(db, ORG_A, "prov-agent-ns")
        org_id = uuid.UUID(ORG_A)
        extra_specs = [
            ("prov-agent-ns-t-sec", "prov-agent-ns-att-sec", secret_worker),
            ("prov-agent-ns-t-old16", "prov-agent-ns-att-old16", literal_old16),
            ("prov-agent-ns-t-dot64", "prov-agent-ns-att-dot64", literal_dot64),
        ]
        for idx, (task_id, attempt_id, worker_name) in enumerate(extra_specs, start=1):
            db.add(
                AgentRunTask(
                    task_id=task_id,
                    run_id="prov-agent-ns",
                    organization_id=org_id,
                    task_key=f"k-{idx}",
                    task_type="research",
                    objective="obj",
                    idempotency_key=f"idem-{task_id}",
                    assigned_worker_type=worker_name,
                    status="succeeded",
                    created_at=T0 + timedelta(seconds=idx),
                    updated_at=T0 + timedelta(seconds=idx),
                )
            )
            db.add(
                AgentTaskAttempt(
                    attempt_id=attempt_id,
                    task_id=task_id,
                    run_id="prov-agent-ns",
                    organization_id=org_id,
                    ordinal=1,
                    idempotency_key=f"idem-{attempt_id}",
                    status="succeeded",
                    started_at=T0 + timedelta(seconds=idx),
                    completed_at=T0 + timedelta(seconds=idx + 5),
                    created_at=T0 + timedelta(seconds=idx),
                    updated_at=T0 + timedelta(seconds=idx + 5),
                )
            )
        await db.commit()

    # Seeded run has 14 base nodes + 3 extra attempts + 3 extra distinct agents = 20 exact nodes.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 20)
    resp = await client.get("/api/v1/runs/prov-agent-ns/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    assert secret_val not in resp.text

    doc = resp.json()
    agents = doc["agent"]
    assert len(agents) == 4
    total_emitted = len(doc["activity"]) + len(doc["entity"]) + len(agents)
    assert total_emitted == 20

    redacted_node = f"cerebro:agent.redacted.{full_digest}"
    old16_node = f"cerebro:agent.raw.redacted-{full_digest[:16]}"
    dot64_node = f"cerebro:agent.raw.redacted_2e{full_digest}"
    base_node = "cerebro:agent.raw.literature_5freview"
    assert set(agents) == {redacted_node, old16_node, dot64_node, base_node}
    assert agents[redacted_node]["cerebro:worker_type"] == "worker-[REDACTED]"
    assert agents[old16_node]["cerebro:worker_type"] == literal_old16
    assert agents[dot64_node]["cerebro:worker_type"] == literal_dot64

    assoc = {
        rel["prov:activity"]: rel["prov:agent"]
        for rel in doc["wasAssociatedWith"].values()
    }
    assert assoc == {
        "cerebro:attempt.prov-agent-ns-att": base_node,
        "cerebro:attempt.prov-agent-ns-att-sec": redacted_node,
        "cerebro:attempt.prov-agent-ns-att-old16": old16_node,
        "cerebro:attempt.prov-agent-ns-att-dot64": dot64_node,
    }
    for rel in doc["wasAssociatedWith"].values():
        assert rel["prov:activity"] in doc["activity"]
        assert rel["prov:agent"] in agents

    # SQL pre-count (4 agents, 20 total nodes) agrees with emitted node count at limit=19.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 19)
    rejected = await client.get(
        "/api/v1/runs/prov-agent-ns/provenance", headers=_as(ORG_A)
    )
    assert rejected.status_code == 413
    details = rejected.json()["error"]["details"]
    assert details["counts"]["agents"] == 4
    assert details["counts"]["total"] == 20


async def test_run_provenance_loader_preserves_caller_identity_map_objects_across_sqlite_backends(
    tmp_path, monkeypatch
) -> None:
    import pytest
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import async_sessionmaker
    from sqlalchemy.pool import NullPool

    from src.core.claims import run_provenance
    from src.core.claims._provenance_loader import ProvenanceTooLargeError

    backends: list[tuple[str, str, bool, Any]] = [
        (
            "wal_null_pool",
            f"sqlite+aiosqlite:///{tmp_path / 'idmap_wal.db'}",
            True,
            NullPool,
        ),
    ]

    for label, url, use_wal, poolclass in backends:
        engine, factory = await _create_provenance_sqlite_factory(
            url, wal=use_wal, poolclass=poolclass
        )
        try:
            async with factory() as seed_db:
                await _seed_provenance_run(seed_db, ORG_A, f"prov-idmap-other-{label}")
                await _seed_provenance_run(seed_db, ORG_A, f"prov-idmap-target-{label}")

            # Case A: Missing-run lookup preserves unrelated caller-loaded object in
            # identity map, keeps it readable without lazy IO, and persists later edits.
            async with factory() as sess:
                other = (
                    await sess.execute(
                        select(AgentRun).where(
                            AgentRun.run_id == f"prov-idmap-other-{label}"
                        )
                    )
                ).scalar_one()
                other._caller_marker = "keep-me"  # type: ignore[attr-defined]
                await sess.commit()
                assert not sess.in_transaction()
                assert other in sess

                missing = await run_provenance.load_run_provenance_records(
                    sess, run_id="prov-does-not-exist", organization_id=ORG_A
                )
                assert missing is None
                assert not sess.in_transaction(), label
                assert other in sess, (
                    f"{label}: missing-run lookup detached caller object"
                )
                assert other.status == "succeeded", label
                assert other._caller_marker == "keep-me"  # type: ignore[attr-defined]
                assert not sess.dirty, label

                other.status = "cancelled"
                await sess.commit()

            async with factory() as verify_db:
                persisted = (
                    await verify_db.execute(
                        select(AgentRun.status).where(
                            AgentRun.run_id == f"prov-idmap-other-{label}"
                        )
                    )
                ).scalar_one()
                assert persisted == "cancelled", (
                    f"{label}: edit to caller object after missing-run lookup was lost"
                )

            # Case B: Existing different run lookup preserves unrelated caller object
            # while still expunging newly loaded provenance rows so they stay readable.
            async with factory() as sess:
                other = (
                    await sess.execute(
                        select(AgentRun).where(
                            AgentRun.run_id == f"prov-idmap-other-{label}"
                        )
                    )
                ).scalar_one()
                await sess.commit()
                assert not sess.in_transaction()

                records = await run_provenance.load_run_provenance_records(
                    sess, run_id=f"prov-idmap-target-{label}", organization_id=ORG_A
                )
                assert records is not None
                assert not sess.in_transaction(), label
                assert other in sess, label
                assert other.status == "cancelled", label
                assert records.run not in sess, (
                    f"{label}: loader leaked newly fetched run into caller identity map"
                )
                doc = run_provenance.build_run_provenance(records)
                assert doc["entity"]

                other.status = "failed"
                await sess.commit()

            async with factory() as verify_db:
                persisted = (
                    await verify_db.execute(
                        select(AgentRun.status).where(
                            AgentRun.run_id == f"prov-idmap-other-{label}"
                        )
                    )
                ).scalar_one()
                assert persisted == "failed", label

            # Case C: Lookup of the SAME run already loaded by caller keeps it attached,
            # readable by build_run_provenance without MissingGreenlet, and editable.
            async with factory() as sess:
                same_run = (
                    await sess.execute(
                        select(AgentRun).where(
                            AgentRun.run_id == f"prov-idmap-target-{label}"
                        )
                    )
                ).scalar_one()
                await sess.commit()
                assert not sess.in_transaction()

                records = await run_provenance.load_run_provenance_records(
                    sess, run_id=f"prov-idmap-target-{label}", organization_id=ORG_A
                )
                assert records is not None
                assert not sess.in_transaction(), label
                assert same_run in sess, label
                assert records.run is not same_run, label
                assert records.run not in sess, label
                assert records.run.run_id == same_run.run_id, label
                assert records.run.status == "succeeded", label
                doc = run_provenance.build_run_provenance(records)
                assert doc["activity"]
                assert same_run.status == "succeeded"

                same_run.status = "cancelled"
                await sess.commit()

            async with factory() as verify_db:
                persisted = (
                    await verify_db.execute(
                        select(AgentRun.status).where(
                            AgentRun.run_id == f"prov-idmap-target-{label}"
                        )
                    )
                ).scalar_one()
                assert persisted == "cancelled", label

            # Case D: ProvenanceTooLargeError cleanup also preserves caller identity map.
            monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 1)
            try:
                async with factory() as sess:
                    other = (
                        await sess.execute(
                            select(AgentRun).where(
                                AgentRun.run_id == f"prov-idmap-other-{label}"
                            )
                        )
                    ).scalar_one()
                    await sess.commit()
                    with pytest.raises(ProvenanceTooLargeError):
                        await run_provenance.load_run_provenance_records(
                            sess,
                            run_id=f"prov-idmap-target-{label}",
                            organization_id=ORG_A,
                        )
                    assert not sess.in_transaction(), label
                    assert other in sess, label
                    assert other.status == "failed", label
                    other.status = "succeeded"
                    await sess.commit()
            finally:
                monkeypatch.undo()

            async with factory() as verify_db:
                persisted = (
                    await verify_db.execute(
                        select(AgentRun.status).where(
                            AgentRun.run_id == f"prov-idmap-other-{label}"
                        )
                    )
                ).scalar_one()
                assert persisted == "succeeded", label

            # Case E: expire_on_commit=True session still keeps caller object attached
            # after missing-run lookup so post-lookup edits persist.
            expiring_factory = async_sessionmaker(engine, expire_on_commit=True)
            async with expiring_factory() as sess:
                other = (
                    await sess.execute(
                        select(AgentRun).where(
                            AgentRun.run_id == f"prov-idmap-other-{label}"
                        )
                    )
                ).scalar_one()
                await sess.commit()
                assert not sess.in_transaction()

                missing = await run_provenance.load_run_provenance_records(
                    sess, run_id="prov-still-missing", organization_id=ORG_A
                )
                assert missing is None
                assert not sess.in_transaction(), label
                assert other in sess, label
                other.status = "running"
                await sess.commit()

            async with factory() as verify_db:
                persisted = (
                    await verify_db.execute(
                        select(AgentRun.status).where(
                            AgentRun.run_id == f"prov-idmap-other-{label}"
                        )
                    )
                ).scalar_one()
                assert persisted == "running", label
        finally:
            await engine.dispose()


async def test_run_provenance_hydrates_fresh_snapshot_without_clobbering_stale_caller_identity_map(
    tmp_path,
) -> None:
    import pytest
    from sqlalchemy import select, update
    from sqlalchemy.pool import NullPool

    from src.api.services.run_read_service import RunReadService
    from src.core.claims import run_provenance
    from src.core.claims._provenance_loader import ProvenanceTooLargeError

    backends: list[tuple[str, str, bool, Any]] = [
        (
            "wal_null_pool",
            f"sqlite+aiosqlite:///{tmp_path / 'stale_idmap_wal.db'}",
            True,
            NullPool,
        ),
    ]

    for label, url, use_wal, poolclass in backends:
        engine, factory = await _create_provenance_sqlite_factory(
            url, wal=use_wal, poolclass=poolclass
        )
        run_id = f"prov-stale-{label.replace('_', '-')}"
        try:
            async with factory() as seed_db:
                await _seed_provenance_run(seed_db, ORG_A, run_id)
                await seed_db.execute(
                    update(AgentRun)
                    .where(AgentRun.run_id == run_id)
                    .values(status="running")
                )
                await seed_db.execute(
                    update(AgentRunTask)
                    .where(AgentRunTask.run_id == run_id)
                    .values(assigned_worker_type=None)
                )
                await seed_db.commit()

            # Case 1: Caller caches running/no-worker ORM rows, second session
            # commits succeeded + worker="synthesis_worker" (14 nodes, 12 edges).
            async with factory() as sess:
                cached_run = (
                    await sess.execute(
                        select(AgentRun).where(AgentRun.run_id == run_id)
                    )
                ).scalar_one()
                cached_task = (
                    await sess.execute(
                        select(AgentRunTask).where(AgentRunTask.run_id == run_id)
                    )
                ).scalar_one()
                cached_run._caller_marker = "keep-run"  # type: ignore[attr-defined]
                cached_task._caller_marker = "keep-task"  # type: ignore[attr-defined]
                await sess.commit()
                assert not sess.in_transaction()
                assert cached_run.status == "running"
                assert cached_task.assigned_worker_type is None

                async with factory() as sess2:
                    await sess2.execute(
                        update(AgentRun)
                        .where(AgentRun.run_id == run_id)
                        .values(status="succeeded")
                    )
                    await sess2.execute(
                        update(AgentRunTask)
                        .where(AgentRunTask.run_id == run_id)
                        .values(assigned_worker_type="synthesis_worker")
                    )
                    await sess2.commit()

                records = await run_provenance.load_run_provenance_records(
                    sess,
                    run_id=run_id,
                    organization_id=ORG_A,
                    max_nodes=14,
                    max_edges=12,
                )
                assert records is not None
                assert not sess.in_transaction(), label
                assert records.run.status == "succeeded", label
                assert [t.assigned_worker_type for t in records.tasks] == [
                    "synthesis_worker"
                ], label
                assert records.run is not cached_run, label
                assert records.run not in sess, label
                assert all(
                    t is not cached_task and t not in sess for t in records.tasks
                ), label

                doc = await RunReadService(sess, ORG_A).provenance(run_id)
                assert doc["activity"][f"cerebro:run.{run_id}"]["cerebro:status"] == (
                    "succeeded"
                ), label
                assert set(doc["agent"]) == {"cerebro:agent.raw.synthesis_5fworker"}, (
                    label
                )
                emitted_nodes = (
                    len(doc.get("activity", {}))
                    + len(doc.get("entity", {}))
                    + len(doc.get("agent", {}))
                )
                emitted_edges = sum(
                    len(doc.get(section, {}))
                    for section in (
                        "wasGeneratedBy",
                        "wasDerivedFrom",
                        "hadMember",
                        "wasInfluencedBy",
                        "wasAssociatedWith",
                    )
                )
                assert emitted_nodes == 14, label
                assert emitted_edges == 12, label

                with pytest.raises(ProvenanceTooLargeError) as node_err:
                    await run_provenance.load_run_provenance_records(
                        sess, run_id=run_id, organization_id=ORG_A, max_nodes=13
                    )
                assert node_err.value.counts["agents"] == 1
                assert node_err.value.total_nodes == 14

                with pytest.raises(ProvenanceTooLargeError) as edge_err:
                    await run_provenance.load_run_provenance_records(
                        sess, run_id=run_id, organization_id=ORG_A, max_edges=11
                    )
                assert edge_err.value.counts["edges"] == 12

                # Caller identity-map objects stay attached and unclobbered.
                assert cached_run in sess, label
                assert cached_task in sess, label
                assert cached_run.status == "running", label
                assert cached_task.assigned_worker_type is None, label
                assert cached_run._caller_marker == "keep-run", label  # type: ignore[attr-defined]
                assert cached_task._caller_marker == "keep-task", label  # type: ignore[attr-defined]
                assert not sess.dirty, label

            # Case 2 (reverse direction): Caller caches succeeded + worker, second
            # session commits failed + worker=None (13 nodes, 11 edges).
            async with factory() as sess:
                cached_run2 = (
                    await sess.execute(
                        select(AgentRun).where(AgentRun.run_id == run_id)
                    )
                ).scalar_one()
                cached_task2 = (
                    await sess.execute(
                        select(AgentRunTask).where(AgentRunTask.run_id == run_id)
                    )
                ).scalar_one()
                await sess.commit()
                assert cached_run2.status == "succeeded"
                assert cached_task2.assigned_worker_type == "synthesis_worker"

                async with factory() as sess2:
                    await sess2.execute(
                        update(AgentRun)
                        .where(AgentRun.run_id == run_id)
                        .values(status="failed")
                    )
                    await sess2.execute(
                        update(AgentRunTask)
                        .where(AgentRunTask.run_id == run_id)
                        .values(assigned_worker_type=None)
                    )
                    await sess2.commit()

                records2 = await run_provenance.load_run_provenance_records(
                    sess,
                    run_id=run_id,
                    organization_id=ORG_A,
                    max_nodes=13,
                    max_edges=11,
                )
                assert records2 is not None
                doc2 = run_provenance.build_run_provenance(
                    records2, max_nodes=13, max_edges=11
                )
                assert doc2["activity"][f"cerebro:run.{run_id}"]["cerebro:status"] == (
                    "failed"
                ), label
                assert "agent" not in doc2, label
                assert "wasAssociatedWith" not in doc2, label

                # Caller's cached objects stayed attached, unclobbered, and editable.
                assert cached_run2 in sess, label
                assert cached_task2 in sess, label
                assert cached_run2.status == "succeeded", label
                assert cached_task2.assigned_worker_type == "synthesis_worker", label
                cached_run2.status = "cancelled"
                await sess.commit()

            async with factory() as verify_db:
                persisted_status = (
                    await verify_db.execute(
                        select(AgentRun.status).where(AgentRun.run_id == run_id)
                    )
                ).scalar_one()
                assert persisted_status == "cancelled", label
        finally:
            await engine.dispose()


class _FakePgRouteSession:
    def __init__(
        self,
        *,
        in_tx: bool,
        bind_in_tx: bool = False,
        isolation: str = "repeatable read",
        preset_org: str | None = None,
    ) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace

        self._in_tx = in_tx
        self._bind_in_tx = bind_in_tx
        self._isolation = isolation
        self._preset_org = preset_org
        self.no_autoflush = nullcontext()
        self.events: list[tuple[Any, ...]] = []
        self._bind = SimpleNamespace(
            dialect=SimpleNamespace(name="postgresql"),
            in_transaction=lambda: self._bind_in_tx,
        )

    def get_bind(self) -> Any:
        return self._bind

    def in_transaction(self) -> bool:
        return self._in_tx

    async def rollback(self) -> None:
        self.events.append(("rollback",))
        self._in_tx = False
        self._isolation = "read committed"

    async def connection(
        self, *, execution_options: dict[str, Any] | None = None
    ) -> Any:
        from types import SimpleNamespace

        iso = (execution_options or {}).get("isolation_level")
        self.events.append(("connection", iso))
        if iso is not None:
            self._isolation = str(iso).lower()
        self._in_tx = True
        return SimpleNamespace()

    async def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> Any:
        from types import SimpleNamespace

        sql = str(stmt)
        if "transaction_isolation" in sql:
            return SimpleNamespace(scalar_one_or_none=lambda: self._isolation)
        if "current_setting" in sql:
            return SimpleNamespace(scalar_one_or_none=lambda: self._preset_org)
        if "set_config" in sql:
            self.events.append(("set_config", (params or {}).get("organization_id")))
        self._in_tx = True
        return SimpleNamespace()


async def test_run_provenance_postgres_service_preserves_caller_tx_and_route_uses_repeatable_read(
    monkeypatch,
) -> None:
    from src.api.routes import runs as runs_route
    from src.api.services.run_read_service import RunReadService
    from src.core.claims import _provenance_loader
    from src.core.claims._provenance_loader import RunProvenanceRecords
    from src.middleware.tenant_context import TenantContext

    org_a_uuid = uuid.UUID(ORG_A)
    stub_run = AgentRun(
        run_id="pg-unit-run",
        tenant_id=ORG_A,
        organization_id=org_a_uuid,
        workflow_definition_id="wf.pg",
        workflow_definition_version="1.0",
        routing_policy_id="rp.pg",
        routing_policy_version="1.0",
        idempotency_key="pg-unit-run",
        requested_by="u",
        status="succeeded",
        created_at=T0,
        updated_at=T0,
    )

    async def _fake_load(_conn: Any, spec: Any) -> RunProvenanceRecords:
        assert spec.run_id == "pg-unit-run"
        assert str(spec.organization_id) == ORG_A
        return RunProvenanceRecords(run=stub_run)

    monkeypatch.setattr(_provenance_loader, "_load_records_on_connection", _fake_load)

    # Case 1: Caller-owned active REPEATABLE READ session transaction must NOT
    # be rolled back or have its isolation level altered by RunReadService.provenance().
    active_sess = _FakePgRouteSession(in_tx=True)
    doc = await RunReadService(active_sess, ORG_A).provenance("pg-unit-run")  # type: ignore[arg-type]
    assert doc["activity"]["cerebro:run.pg-unit-run"]["cerebro:run_id"] == "pg-unit-run"
    assert active_sess.in_transaction()
    assert active_sess.events == [("connection", None)], (
        f"RunReadService.provenance mutated caller active PG tx: {active_sess.events!r}"
    )

    # Case 2: Caller-owned outer connection transaction (session.in_transaction() False,
    # bind.in_transaction() True) must NOT be rolled back or reset.
    outer_conn_sess = _FakePgRouteSession(in_tx=False, bind_in_tx=True)
    doc2 = await RunReadService(outer_conn_sess, ORG_A).provenance("pg-unit-run")  # type: ignore[arg-type]
    assert (
        doc2["activity"]["cerebro:run.pg-unit-run"]["cerebro:run_id"] == "pg-unit-run"
    )
    assert outer_conn_sess.events == [("connection", None)], (
        f"RunReadService.provenance mutated outer-conn PG tx: {outer_conn_sess.events!r}"
    )

    # Case 3: Clean direct session starts REPEATABLE READ without installing RLS org
    # and ends its loader-owned transaction in finally.
    clean_sess = _FakePgRouteSession(in_tx=False)
    doc3 = await RunReadService(clean_sess, ORG_A).provenance("pg-unit-run")  # type: ignore[arg-type]
    assert (
        doc3["activity"]["cerebro:run.pg-unit-run"]["cerebro:run_id"] == "pg-unit-run"
    )
    assert clean_sess.events == [("connection", "REPEATABLE READ"), ("rollback",)]
    assert not clean_sess.in_transaction()

    # Case 4: Route-owned provenance dependency resets the empty transaction opened by
    # get_tenant_context into a REPEATABLE READ + RLS snapshot, preserves it during the
    # load, and releases it once records are detached before building.
    route_sess = _FakePgRouteSession(in_tx=True)
    route_dep = getattr(runs_route, "_provenance_service", None)
    assert route_dep is not None, (
        "runs.py must own REPEATABLE READ + RLS initialization in _provenance_service"
    )
    service = await route_dep(
        tenant_context=TenantContext(user_id="u-1", organization_id=ORG_A),
        session=route_sess,
    )
    assert route_sess.events == [
        ("rollback",),
        ("connection", "REPEATABLE READ"),
        ("set_config", ORG_A),
    ]
    assert route_sess.in_transaction()
    route_sess.events.clear()
    doc4 = await service.provenance("pg-unit-run")
    assert (
        doc4["activity"]["cerebro:run.pg-unit-run"]["cerebro:run_id"] == "pg-unit-run"
    )
    assert route_sess.events == [("connection", None), ("rollback",)]
    assert not route_sess.in_transaction()


async def test_run_provenance_api_redacts_configured_secret_in_claim_id_and_crb_pat_in_uri(
    seeded, monkeypatch
) -> None:
    import hashlib

    from src.core.claims import run_provenance
    from src.core.config import settings

    secret_val = "API_CLAIM_ID_SECRET_TOKEN_7654"
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", secret_val)

    secret_claim = f"claim-{secret_val}"
    full_digest = hashlib.sha256(secret_claim.encode("utf-8")).hexdigest()
    literal_redacted = "claim-[REDACTED]"
    path_pat = "crb_pat_ApiPathTokenSecret_0123456789abcdef"
    partial_pat_tail = "ApiPartialTail9988"
    partial_pat = f"crb_pat_12345678%5F{partial_pat_tail}"
    query_pat = "crb_pat_ApiQueryTokenSecret_0123456789"
    benign_uri = "https://api.example.org/mcp/crb_pattern/ok?ref=1"

    client, factory = seeded
    async with factory() as db:
        await _seed_provenance_run(db, ORG_A, "prov-claim-pat")
        org_id = uuid.UUID(ORG_A)
        db.add(
            AgentClaimSupport(
                claim_support_id="prov-claim-pat-cs-sec",
                run_id="prov-claim-pat",
                artifact_id="prov-claim-pat-report-1",
                claim_id=secret_claim,
                organization_id=org_id,
                claim_text="Hidden claim body",
                status="supported",
                evidence_ids=["prov-claim-pat-ev-1"],
                evidence_count=1,
                absent_evidence_reason=None,
                evaluator_id="eval.claim",
                evaluator_version="1.0",
                producer_kind="system",
                explanation="ok",
                evaluated_at=T0 + timedelta(minutes=3),
                recorded_at=T0 + timedelta(minutes=3),
            )
        )
        db.add(
            AgentClaimSupport(
                claim_support_id="prov-claim-pat-cs-lit",
                run_id="prov-claim-pat",
                artifact_id="prov-claim-pat-report-1",
                claim_id=literal_redacted,
                organization_id=org_id,
                claim_text="Hidden claim body",
                status="supported",
                evidence_ids=["prov-claim-pat-ev-1"],
                evidence_count=1,
                absent_evidence_reason=None,
                evaluator_id="eval.claim",
                evaluator_version="1.0",
                producer_kind="system",
                explanation="ok",
                evaluated_at=T0 + timedelta(minutes=3, seconds=1),
                recorded_at=T0 + timedelta(minutes=3, seconds=1),
            )
        )
        for idx, (ev_id, uri) in enumerate(
            (
                (
                    "prov-claim-pat-ev-path",
                    f"https://api.example.org/mcp/{path_pat}/runs",
                ),
                (
                    "prov-claim-pat-ev-partial",
                    f"https://api.example.org/mcp/{partial_pat}/runs",
                ),
                (
                    "prov-claim-pat-ev-query",
                    f"https://api.example.org/r?item={query_pat}&ref=2",
                ),
                ("prov-claim-pat-ev-benign", benign_uri),
            ),
            start=1,
        ):
            db.add(
                AgentEvidence(
                    evidence_id=ev_id,
                    run_id="prov-claim-pat",
                    task_id="prov-claim-pat-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri=uri,
                    snapshot_artifact_id="prov-claim-pat-snap-1",
                    content_sha256="d" * 64,
                    locator=f"char:{idx * 10}-{idx * 10 + 9}",
                    locator_scheme="char",
                    locator_start=idx * 10,
                    locator_end=idx * 10 + 9,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-claim-pat-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=30 + idx),
                )
            )
        await db.commit()

    # 14 base nodes + 2 claims + 4 evidence = 20 exact nodes.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 20)
    resp = await client.get(
        "/api/v1/runs/prov-claim-pat/provenance", headers=_as(ORG_A)
    )
    assert resp.status_code == 200, resp.text
    for forbidden in (secret_val, path_pat, partial_pat_tail, query_pat):
        assert forbidden not in resp.text, f"Leaked via HTTP: {forbidden}"

    doc = resp.json()
    redacted_node = f"cerebro:claim.redacted.prov-claim-pat-report-1.{full_digest}"
    assert redacted_node in doc["entity"]
    assert doc["entity"][redacted_node]["cerebro:claim_id"] == "claim-[REDACTED]"
    hm_entities = {rel["prov:entity"] for rel in doc["hadMember"].values()}
    wib_influencees = {
        rel["prov:influencee"] for rel in doc["wasInfluencedBy"].values()
    }
    assert redacted_node in hm_entities
    assert redacted_node in wib_influencees

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert "cerebro:source_uri" not in ev_by_id["prov-claim-pat-ev-path"]
    assert "cerebro:source_uri" not in ev_by_id["prov-claim-pat-ev-partial"]
    assert ev_by_id["prov-claim-pat-ev-query"]["cerebro:source_uri"] == (
        "https://api.example.org/r?item=[REDACTED]&ref=2"
    )
    assert ev_by_id["prov-claim-pat-ev-benign"]["cerebro:source_uri"] == benign_uri


class _PgPoolStub:
    def __init__(self, size_val: int, max_overflow: int) -> None:
        self._size = size_val
        self._max_overflow = max_overflow

    def size(self) -> int:
        return self._size


class _PgAsyncEngineStub:
    def __init__(self, *, pool: Any) -> None:
        from types import SimpleNamespace

        self.sync_engine = SimpleNamespace(
            dialect=SimpleNamespace(name="postgresql"),
            pool=pool,
        )


def _make_pg_engine_stub(*, pool: Any) -> Any:
    from sqlalchemy.ext.asyncio import AsyncEngine

    class _Engine(AsyncEngine):
        def __init__(self) -> None:
            self.sync_engine = _PgAsyncEngineStub(pool=pool).sync_engine

    return _Engine()


def _make_pg_conn_stub(*, engine: Any, isolation: str) -> Any:
    from types import SimpleNamespace

    from sqlalchemy.ext.asyncio import AsyncConnection

    class _Conn(AsyncConnection):
        def __init__(self) -> None:
            self._engine = engine
            self._isolation = isolation
            self.events: list[tuple[Any, ...]] = []

        @property
        def engine(self) -> Any:
            return self._engine

        async def execute(self, stmt: Any, _params: Any = None) -> Any:
            sql = str(stmt)
            self.events.append(("conn_execute", sql))
            val = self._isolation if "transaction_isolation" in sql else None
            return SimpleNamespace(scalar_one_or_none=lambda: val)

    return _Conn()


class _PgCallerSessionStub:
    def __init__(
        self,
        *,
        bind: Any,
        in_tx: bool,
        bind_in_tx: bool = False,
        isolation: str | None = "read committed",
        preset_org: str | None = None,
    ) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace

        self.bind = bind
        self._in_tx = in_tx
        self._bind_in_tx = bind_in_tx
        self._isolation = isolation
        self._preset_org = preset_org
        self.events: list[tuple[Any, ...]] = []
        self.no_autoflush = nullcontext()
        self._sync_bind = SimpleNamespace(
            dialect=SimpleNamespace(name="postgresql"),
            in_transaction=lambda: self._bind_in_tx,
        )

    def get_bind(self) -> Any:
        return self._sync_bind

    def in_transaction(self) -> bool:
        return self._in_tx

    async def rollback(self) -> None:
        self.events.append(("rollback",))
        self._in_tx = False

    async def connection(
        self, *, execution_options: dict[str, Any] | None = None
    ) -> Any:
        from types import SimpleNamespace

        iso = (execution_options or {}).get("isolation_level")
        self.events.append(("connection", iso))
        if iso is not None:
            self._isolation = str(iso).lower()
        self._in_tx = True
        return SimpleNamespace()

    async def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> Any:
        from types import SimpleNamespace

        sql = str(stmt)
        if "transaction_isolation" in sql:
            self.events.append(("execute", sql))
            return SimpleNamespace(scalar_one_or_none=lambda: self._isolation)
        if "current_setting" in sql:
            self.events.append(("current_setting",))
            return SimpleNamespace(scalar_one_or_none=lambda: self._preset_org)
        if "set_config" in sql:
            self.events.append(("set_config", (params or {}).get("organization_id")))
        else:
            self.events.append(("execute", sql))
        return SimpleNamespace(scalar_one_or_none=lambda: None)


async def test_run_provenance_api_redacts_configured_secret_in_evidence_id_and_other_ids(
    seeded, monkeypatch
) -> None:
    import hashlib

    from src.core.claims import run_provenance
    from src.core.config import settings

    secret_val = "API_EVIDENCE_ID_SECRET_TOKEN_4321"
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", secret_val)

    secret_ev_id = f"prov-evsec-{secret_val}"
    secret_ev_digest = hashlib.sha256(secret_ev_id.encode("utf-8")).hexdigest()
    literal_redacted_ev_id = "prov-evsec-[REDACTED]"
    child_ev_id = "prov-evsec-child"
    secret_inv_id = f"prov-evsec-inv-{secret_val}"
    secret_inv_digest = hashlib.sha256(secret_inv_id.encode("utf-8")).hexdigest()
    secret_snap_id = f"prov-evsec-snap-{secret_val}"
    secret_snap_digest = hashlib.sha256(secret_snap_id.encode("utf-8")).hexdigest()
    secret_rep_id = f"prov-evsec-report-{secret_val}"
    secret_rep_digest = hashlib.sha256(secret_rep_id.encode("utf-8")).hexdigest()
    secret_task_id = f"prov-evsec-task-{secret_val}"
    secret_att_id = f"prov-evsec-att-{secret_val}"
    secret_att_digest = hashlib.sha256(secret_att_id.encode("utf-8")).hexdigest()

    client, factory = seeded
    async with factory() as db:
        await _seed_provenance_run(db, ORG_A, "prov-evsec")
        org_id = uuid.UUID(ORG_A)
        db.add(
            AgentRunTask(
                task_id=secret_task_id,
                run_id="prov-evsec",
                organization_id=org_id,
                task_key="sec_task",
                task_type="research",
                objective="Test task id redaction",
                idempotency_key="prov-evsec-task-idem",
                assigned_worker_type="literature_review",
                status="succeeded",
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentTaskAttempt(
                attempt_id=secret_att_id,
                task_id=secret_task_id,
                run_id="prov-evsec",
                organization_id=org_id,
                ordinal=1,
                idempotency_key="prov-evsec-att-idem",
                status="succeeded",
                started_at=T0,
                completed_at=T0 + timedelta(seconds=10),
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentToolInvocation(
                tool_invocation_id=secret_inv_id,
                run_id="prov-evsec",
                task_id=secret_task_id,
                attempt_id=secret_att_id,
                organization_id=org_id,
                tool_name="academic_search",
                tool_version="1.0",
                status="succeeded",
                capability_scope="search",
                idempotency_key="prov-evsec-inv-idem",
                input={},
                input_sha256="a" * 64,
                input_trust="application",
                output={},
                output_sha256="b" * 64,
                output_trust="external_untrusted",
                capability_decision_effect="allow",
                capability_grant_id="grant-1",
                request_fingerprint="e" * 64,
                producer_kind="system",
                requested_at=T0,
                completed_at=T0 + timedelta(seconds=5),
            )
        )
        db.add(
            AgentArtifact(
                artifact_id=secret_snap_id,
                run_id="prov-evsec",
                task_id=secret_task_id,
                attempt_id=secret_att_id,
                organization_id=org_id,
                kind="source_snapshot",
                media_type="text/plain",
                content_sha256="c" * 64,
                storage_uri="file:///private/evsec-snap.txt",
                status="final",
                trust="external_untrusted",
                producer="fetcher",
                producer_kind="system",
                created_at=T0,
                updated_at=T0,
            )
        )
        db.add(
            AgentArtifact(
                artifact_id=secret_rep_id,
                run_id="prov-evsec",
                task_id=secret_task_id,
                attempt_id=secret_att_id,
                organization_id=org_id,
                kind="research_report",
                media_type="application/json",
                content_sha256="d" * 64,
                storage_uri="file:///private/evsec-rep.json",
                status="final",
                trust="derived_untrusted",
                producer="synthesis_worker",
                producer_kind="system",
                created_at=T0 + timedelta(minutes=1),
                updated_at=T0 + timedelta(minutes=1),
            )
        )
        db.add_all(
            [
                AgentEvidence(
                    evidence_id=secret_ev_id,
                    run_id="prov-evsec",
                    task_id=secret_task_id,
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/evsec/1",
                    snapshot_artifact_id=secret_snap_id,
                    content_sha256="c" * 64,
                    locator="char:0-10",
                    locator_scheme="char",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id=secret_inv_id,
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=20),
                ),
                AgentEvidence(
                    evidence_id=literal_redacted_ev_id,
                    run_id="prov-evsec",
                    task_id=secret_task_id,
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/evsec/2",
                    snapshot_artifact_id=secret_snap_id,
                    content_sha256="c" * 64,
                    locator="char:11-20",
                    locator_scheme="char",
                    locator_start=11,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id=secret_inv_id,
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=21),
                ),
                AgentEvidence(
                    evidence_id=child_ev_id,
                    run_id="prov-evsec",
                    task_id=secret_task_id,
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/evsec/3",
                    snapshot_artifact_id=secret_snap_id,
                    content_sha256="c" * 64,
                    locator="char:21-30",
                    locator_scheme="char",
                    locator_start=21,
                    locator_end=30,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id=secret_inv_id,
                    parent_evidence_ids=[secret_ev_id],
                    acquired_at=T0 + timedelta(seconds=22),
                ),
            ]
        )
        db.add(
            AgentClaimSupport(
                claim_support_id="prov-evsec-cs-sec",
                run_id="prov-evsec",
                artifact_id=secret_rep_id,
                claim_id="char:0-25",
                organization_id=org_id,
                claim_text="Hidden claim body",
                status="supported",
                evidence_ids=[secret_ev_id, literal_redacted_ev_id],
                evidence_count=2,
                absent_evidence_reason=None,
                evaluator_id="eval.claim",
                evaluator_version="1.0",
                producer_kind="system",
                explanation="ok",
                evaluated_at=T0 + timedelta(minutes=3),
                recorded_at=T0 + timedelta(minutes=3),
            )
        )
        await db.commit()

    # 14 base + 1 attempt + 1 invocation + 1 snapshot + 1 report + 3 evidence + 1 claim = 22.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 22)
    resp = await client.get("/api/v1/runs/prov-evsec/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    assert secret_val not in resp.text, "Configured secret in IDs leaked via HTTP"

    doc = resp.json()
    ev_redacted_node = f"cerebro:evidence.redacted.{secret_ev_digest}"
    inv_redacted_node = f"cerebro:invocation.redacted.{secret_inv_digest}"
    snap_redacted_node = f"cerebro:snapshot.redacted.{secret_snap_digest}"
    rep_redacted_node = f"cerebro:report.redacted.{secret_rep_digest}"
    att_redacted_node = f"cerebro:attempt.redacted.{secret_att_digest}"
    claim_redacted_node = (
        f"cerebro:claim.redacted-artifact.{secret_rep_digest}.char_3a0-25"
    )

    assert ev_redacted_node in doc["entity"]
    assert doc["entity"][ev_redacted_node]["cerebro:evidence_id"] == (
        "prov-evsec-[REDACTED]"
    )
    assert "cerebro:evidence.prov-evsec-_5bREDACTED_5d" in doc["entity"]
    assert att_redacted_node in doc["activity"]
    # Span-merged redaction matches contracts.redaction.redact ("sk-API_..."
    # overlaps the secret span inside "prov-evsec-task-API_...").
    assert doc["activity"][att_redacted_node]["cerebro:task_id"] == (
        "prov-evsec-ta[REDACTED]"
    )
    assert inv_redacted_node in doc["activity"]
    assert snap_redacted_node in doc["entity"]
    assert rep_redacted_node in doc["entity"]
    assert claim_redacted_node in doc["entity"]

    wgb_pairs = {
        (rel["prov:entity"], rel["prov:activity"])
        for rel in doc["wasGeneratedBy"].values()
    }
    assert (ev_redacted_node, inv_redacted_node) in wgb_pairs
    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    assert (ev_redacted_node, snap_redacted_node) in wdf_pairs
    assert ("cerebro:evidence.prov-evsec-child", ev_redacted_node) in wdf_pairs
    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert (claim_redacted_node, ev_redacted_node) in wib_pairs
    assert (
        claim_redacted_node,
        "cerebro:evidence.prov-evsec-_5bREDACTED_5d",
    ) in wib_pairs


async def test_run_provenance_postgres_service_fails_closed_on_active_read_committed_and_never_opens_second_connection(
    monkeypatch,
) -> None:
    import pytest

    from src.api.services import run_read_service
    from src.api.services.run_read_service import RunReadService
    from src.core.claims import _provenance_loader
    from src.core.claims._provenance_loader import (
        ProvenanceSnapshotIsolationError,
        RunProvenanceRecords,
    )

    stub_run = AgentRun(
        run_id="pg-failclosed-run",
        tenant_id=ORG_A,
        organization_id=uuid.UUID(ORG_A),
        workflow_definition_id="wf.pg",
        workflow_definition_version="1.0",
        routing_policy_id="rp.pg",
        routing_policy_version="1.0",
        idempotency_key="pg-failclosed-run",
        requested_by="u",
        status="running",
        created_at=T0,
        updated_at=T0,
    )
    loaded_conns: list[Any] = []

    async def _fake_load(conn: Any, spec: Any) -> RunProvenanceRecords:
        loaded_conns.append(conn)
        return RunProvenanceRecords(run=stub_run)

    class _ForbidSecondSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError(
                "RunReadService.provenance must never open a second AsyncSession"
            )

    monkeypatch.setattr(_provenance_loader, "_load_records_on_connection", _fake_load)
    monkeypatch.setattr(run_read_service, "AsyncSession", _ForbidSecondSession)

    engine = _make_pg_engine_stub(pool=_PgPoolStub(size_val=5, max_overflow=10))
    single_engine = _make_pg_engine_stub(pool=_PgPoolStub(size_val=1, max_overflow=0))

    # Case 1: Active PG READ COMMITTED, READ UNCOMMITTED, or unknown isolation fails
    # closed without rollback or extra checkout.
    for bad_iso in ("read committed", "read uncommitted", None):
        rc_sess = _PgCallerSessionStub(bind=engine, in_tx=True, isolation=bad_iso)
        with pytest.raises(ProvenanceSnapshotIsolationError):
            await RunReadService(rc_sess, ORG_A).provenance("pg-failclosed-run")  # type: ignore[arg-type]
        assert rc_sess.in_transaction()
        assert ("rollback",) not in rc_sess.events
        assert loaded_conns == []

    # Case 2: Pool capacity 1 with active READ COMMITTED also fails closed (never silent fallback).
    single_sess = _PgCallerSessionStub(
        bind=single_engine, in_tx=True, isolation="read committed"
    )
    with pytest.raises(ProvenanceSnapshotIsolationError):
        await RunReadService(single_sess, ORG_A).provenance("pg-failclosed-run")  # type: ignore[arg-type]
    assert single_sess.in_transaction()
    assert ("rollback",) not in single_sess.events
    assert loaded_conns == []

    # Case 3: Outer AsyncConnection tx in READ COMMITTED fails closed without starting session tx.
    outer_conn = _make_pg_conn_stub(engine=engine, isolation="read committed")
    outer_sess = _PgCallerSessionStub(
        bind=outer_conn, in_tx=False, bind_in_tx=True, isolation="read committed"
    )
    with pytest.raises(ProvenanceSnapshotIsolationError):
        await RunReadService(outer_sess, ORG_A).provenance("pg-failclosed-run")  # type: ignore[arg-type]
    assert not outer_sess.in_transaction()
    assert outer_sess.events == []
    assert loaded_conns == []

    # Case 4: Active REPEATABLE READ and SERIALIZABLE reuse the exact caller session.
    for iso in ("repeatable read", "serializable"):
        loaded_conns.clear()
        snap_sess = _PgCallerSessionStub(bind=engine, in_tx=True, isolation=iso)
        doc = await RunReadService(snap_sess, ORG_A).provenance("pg-failclosed-run")  # type: ignore[arg-type]
        assert (
            doc["activity"]["cerebro:run.pg-failclosed-run"]["cerebro:status"]
            == "running"
        )
        assert len(loaded_conns) == 1

    # Case 5: Active outer AsyncConnection in REPEATABLE READ reuses caller session directly.
    loaded_conns.clear()
    outer_rr_conn = _make_pg_conn_stub(engine=engine, isolation="repeatable read")
    outer_rr_sess = _PgCallerSessionStub(
        bind=outer_rr_conn, in_tx=False, bind_in_tx=True, isolation="repeatable read"
    )
    doc_outer_rr = await RunReadService(outer_rr_sess, ORG_A).provenance(  # type: ignore[arg-type]
        "pg-failclosed-run"
    )
    assert (
        doc_outer_rr["activity"]["cerebro:run.pg-failclosed-run"]["cerebro:status"]
        == "running"
    )
    assert len(loaded_conns) == 1

    # Case 6: Clean sessions (both pre-scoped tenant_session(ORG_A) and explicitly
    # unscoped tenant_session(None)) open REPEATABLE READ, NEVER call set_config,
    # and end their loader-owned transaction in finally.
    loaded_conns.clear()
    scoped_clean = _PgCallerSessionStub(bind=engine, in_tx=False, preset_org=ORG_A)
    await RunReadService(scoped_clean, ORG_B).provenance("pg-failclosed-run")  # type: ignore[arg-type]
    assert scoped_clean.events == [("connection", "REPEATABLE READ"), ("rollback",)]
    assert not scoped_clean.in_transaction()
    assert len(loaded_conns) == 1

    loaded_conns.clear()
    unscoped_clean = _PgCallerSessionStub(bind=engine, in_tx=False, preset_org="")
    await RunReadService(unscoped_clean, ORG_A).provenance("pg-failclosed-run")  # type: ignore[arg-type]
    assert unscoped_clean.events == [("connection", "REPEATABLE READ"), ("rollback",)]
    assert not unscoped_clean.in_transaction()
    assert len(loaded_conns) == 1


async def test_run_provenance_api_redacts_bare_jwt_and_jwe_in_evidence_id(
    seeded, monkeypatch
) -> None:
    import base64
    import hashlib
    from datetime import timedelta

    from src.core.claims import run_provenance
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.evidence import AgentEvidence

    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    client, factory = seeded
    org_id = uuid.UUID(ORG_A)

    jws_hdr = _b64u(b'{"alg":"HS256","typ":"JWT"}')
    jws_pay = _b64u(b'{"sub":"API_BARE_JWT_EV_1"}')
    jws_sig = "API_BARE_JWT_SIG_1"
    jws_ev_id = f"{jws_hdr}.{jws_pay}.{jws_sig}"
    jws_ev_digest = hashlib.sha256(jws_ev_id.encode("utf-8")).hexdigest()

    jwe_hdr = _b64u(b'{"alg":"RSA-OAEP-256","enc":"A256GCM"}')
    jwe_ev_id = f"ev-{jwe_hdr}.API_JWE_EKEY_2.API_JWE_IV_2.API_JWE_CT_2.API_JWE_TAG_2"
    jwe_ev_digest = hashlib.sha256(jwe_ev_id.encode("utf-8")).hexdigest()

    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-jwt-evid",
            upload_uri="uploaded-document://12121212-1212-1212-1212-121212121212",
        )
        db.add_all(
            [
                AgentEvidence(
                    evidence_id=jws_ev_id,
                    run_id="prov-jwt-evid",
                    task_id="prov-jwt-evid-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/jwt-evid-1",
                    snapshot_artifact_id="prov-jwt-evid-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-jwt-evid-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=20),
                ),
                AgentEvidence(
                    evidence_id=jwe_ev_id,
                    run_id="prov-jwt-evid",
                    task_id="prov-jwt-evid-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/jwt-evid-2",
                    snapshot_artifact_id="prov-jwt-evid-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:10-20",
                    locator_scheme="bytes",
                    locator_start=10,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-jwt-evid-inv-1",
                    parent_evidence_ids=[jws_ev_id],
                    acquired_at=T0 + timedelta(seconds=21),
                ),
            ]
        )
        db.add(
            AgentClaimSupport(
                claim_support_id="prov-jwt-evid-cs-jwt",
                run_id="prov-jwt-evid",
                artifact_id="prov-jwt-evid-report-1",
                claim_id="char:50-70",
                organization_id=org_id,
                claim_text="Hidden claim body",
                status="supported",
                evidence_ids=[jws_ev_id, jwe_ev_id],
                evidence_count=2,
                absent_evidence_reason=None,
                evaluator_id="eval.claim",
                evaluator_version="1.0",
                producer_kind="system",
                explanation="ok",
                evaluated_at=T0 + timedelta(minutes=3),
                recorded_at=T0 + timedelta(minutes=3),
            )
        )
        await db.commit()

    # Base 14 + 2 evidence + 1 claim = 17 nodes; base 12 + 2 wgb + 2 snap + 1 parent + 1 hm + 2 wib = 20 edges.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 17)
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 20)
    resp = await client.get("/api/v1/runs/prov-jwt-evid/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    for forbidden in (
        jws_hdr,
        jws_pay,
        jws_sig,
        jwe_hdr,
        "API_JWE_EKEY_2",
        "API_JWE_IV_2",
        "API_JWE_CT_2",
        "API_JWE_TAG_2",
    ):
        assert forbidden not in resp.text, f"Bare JWT/JWE leaked via HTTP: {forbidden}"

    doc = resp.json()
    jws_node = f"cerebro:evidence.redacted.{jws_ev_digest}"
    jwe_node = f"cerebro:evidence.redacted.{jwe_ev_digest}"
    assert jws_node in doc["entity"]
    assert jwe_node in doc["entity"]
    assert doc["entity"][jws_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][jwe_node]["cerebro:evidence_id"] == "ev-[REDACTED]"

    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    assert (jwe_node, jws_node) in wdf_pairs
    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert ("cerebro:claim.prov-jwt-evid-report-1.char_3a50-70", jws_node) in wib_pairs
    assert ("cerebro:claim.prov-jwt-evid-report-1.char_3a50-70", jwe_node) in wib_pairs


async def test_run_provenance_api_redacts_adjacent_alphabetic_prefixed_jwt_in_run_id(
    seeded,
) -> None:
    import base64
    import hashlib

    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    client, factory = seeded
    hdr = _b64u(b'{"alg":"HS256","typ":"JWT"}')
    pay = _b64u(b'{"sub":"API_ADJ_RUN_JWT_1"}')
    sig = "API_ADJ_RUN_SIG_1_01234567890"
    run_id = f"run{hdr}.{pay}.{sig}"
    assert len(run_id) == 106
    run_digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()

    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            run_id,
            upload_uri="uploaded-document://13131313-1313-1313-1313-131313131313",
        )

    resp = await client.get(f"/api/v1/runs/{run_id}/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    for forbidden in (hdr, pay, sig, run_id):
        assert forbidden not in resp.text, (
            f"Adjacent-prefixed JWT in run_id leaked via HTTP: {forbidden}"
        )

    doc = resp.json()
    expected_run_node = f"cerebro:run.redacted.{run_digest}"
    assert expected_run_node in doc["activity"]
    assert doc["activity"][expected_run_node]["cerebro:run_id"] == "run[REDACTED]"
    wgb_activities = {rel["prov:activity"] for rel in doc["wasGeneratedBy"].values()}
    assert expected_run_node in wgb_activities


async def test_run_provenance_api_omits_long_jose_source_uris_and_redacts_double_encoded_secret_ids(
    seeded, monkeypatch
) -> None:
    import base64
    import hashlib
    import json
    from urllib.parse import quote

    from src.core.config import settings

    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    secret_val = "API_DBL_ENC/SECRET+99=XYZ"
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", secret_val)
    single_enc = quote(secret_val, safe="")
    double_enc = quote(single_enc, safe="")

    long_jws_hdr = _b64u(
        json.dumps({"alg": "HS256", "typ": "JWT", "x5c": ["X" * 3600]}).encode("utf-8")
    )
    long_jwe_hdr = _b64u(
        json.dumps({"alg": "RSA-OAEP-256", "enc": "A256GCM", "kid": "Y" * 3600}).encode(
            "utf-8"
        )
    )
    assert len(long_jws_hdr) > 4096 and len(long_jwe_hdr) > 4096
    pay = _b64u(b'{"sub":"API_LONG_JOSE_SUB"}')
    sig = "API_LONG_JOSE_SIG_777"
    benign_uri = "https://papers.example.org/archive/" + ("slug-" * 350) + "ok.2026.pdf"

    dbl_ev_id = f"prov-dbl-{double_enc}"
    dbl_ev_digest = hashlib.sha256(dbl_ev_id.encode("utf-8")).hexdigest()
    child_ev_id = "prov-dbl-child"

    client, factory = seeded
    org_id = uuid.UUID(ORG_A)
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-l5-remed",
            upload_uri="uploaded-document://14141414-1414-1414-1414-141414141414",
        )
        db.add_all(
            [
                AgentEvidence(
                    evidence_id="prov-long-jws-uri",
                    run_id="prov-l5-remed",
                    task_id="prov-l5-remed-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri=f"https://papers.example.org/runs/tok{long_jws_hdr}.{pay}.{sig}",
                    snapshot_artifact_id="prov-l5-remed-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-remed-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=20),
                ),
                AgentEvidence(
                    evidence_id="prov-long-jwe-uri",
                    run_id="prov-l5-remed",
                    task_id="prov-l5-remed-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri=f"https://papers.example.org/runs/tok{long_jwe_hdr}..IV_LONG_1.CT_LONG_1.TAG_LONG_1",
                    snapshot_artifact_id="prov-l5-remed-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:10-20",
                    locator_scheme="bytes",
                    locator_start=10,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-remed-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=21),
                ),
                AgentEvidence(
                    evidence_id="prov-long-benign-uri",
                    run_id="prov-l5-remed",
                    task_id="prov-l5-remed-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri=benign_uri,
                    snapshot_artifact_id="prov-l5-remed-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:20-30",
                    locator_scheme="bytes",
                    locator_start=20,
                    locator_end=30,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-remed-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=22),
                ),
                AgentEvidence(
                    evidence_id=dbl_ev_id,
                    run_id="prov-l5-remed",
                    task_id="prov-l5-remed-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/dbl-ev",
                    snapshot_artifact_id="prov-l5-remed-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:30-40",
                    locator_scheme="bytes",
                    locator_start=30,
                    locator_end=40,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-remed-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=23),
                ),
                AgentEvidence(
                    evidence_id=child_ev_id,
                    run_id="prov-l5-remed",
                    task_id="prov-l5-remed-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/dbl-child",
                    snapshot_artifact_id="prov-l5-remed-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:40-50",
                    locator_scheme="bytes",
                    locator_start=40,
                    locator_end=50,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-remed-inv-1",
                    parent_evidence_ids=[dbl_ev_id],
                    acquired_at=T0 + timedelta(seconds=24),
                ),
            ]
        )
        db.add(
            AgentClaimSupport(
                claim_support_id="prov-l5-remed-cs",
                run_id="prov-l5-remed",
                artifact_id="prov-l5-remed-report-1",
                claim_id="char:60-90",
                organization_id=org_id,
                claim_text="Hidden claim body",
                status="supported",
                evidence_ids=[dbl_ev_id],
                evidence_count=1,
                absent_evidence_reason=None,
                evaluator_id="eval.claim",
                evaluator_version="1.0",
                producer_kind="system",
                explanation="ok",
                evaluated_at=T0 + timedelta(minutes=3),
                recorded_at=T0 + timedelta(minutes=3),
            )
        )
        await db.commit()

    resp = await client.get("/api/v1/runs/prov-l5-remed/provenance", headers=_as(ORG_A))
    assert resp.status_code == 200, resp.text
    for forbidden in (
        long_jws_hdr,
        long_jwe_hdr,
        pay,
        sig,
        "IV_LONG_1",
        "CT_LONG_1",
        "TAG_LONG_1",
        secret_val,
        single_enc,
        double_enc,
    ):
        assert forbidden not in resp.text, f"Leaked via HTTP: {forbidden[:40]}"

    doc = resp.json()
    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert "cerebro:source_uri" not in ev_by_id["prov-long-jws-uri"]
    assert "cerebro:source_uri" not in ev_by_id["prov-long-jwe-uri"]
    assert ev_by_id["prov-long-benign-uri"]["cerebro:source_uri"] == benign_uri

    dbl_node = f"cerebro:evidence.redacted.{dbl_ev_digest}"
    assert dbl_node in doc["entity"]
    assert doc["entity"][dbl_node]["cerebro:evidence_id"] == "[REDACTED]"

    wgb_pairs = {
        (rel["prov:entity"], rel["prov:activity"])
        for rel in doc["wasGeneratedBy"].values()
    }
    assert (dbl_node, "cerebro:invocation.prov-l5-remed-inv-1") in wgb_pairs
    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    assert ("cerebro:evidence.prov-dbl-child", dbl_node) in wdf_pairs
    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert ("cerebro:claim.prov-l5-remed-report-1.char_3a60-90", dbl_node) in wib_pairs


async def test_run_provenance_api_redacts_mixed_form_percent_secret_ids_and_fails_closed_on_deep_jose_recursion(
    seeded, monkeypatch
) -> None:
    import base64
    import hashlib
    from urllib.parse import quote, quote_plus

    from src.core.config import settings

    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    secret_val = "API MIX+SEC/RET=88"
    monkeypatch.setattr(settings, "OPENALEX_API_KEY", secret_val)
    mixed_enc = quote_plus(quote(secret_val, safe=" +"))
    mixed_ev_id = f"prov-mix-{mixed_enc}"
    mixed_ev_digest = hashlib.sha256(mixed_ev_id.encode("utf-8")).hexdigest()

    depth = 10_000
    deep_eyj_hdr = _b64u(
        b'{"alg":"HS256","a":' + (b"[" * depth) + (b"]" * depth) + b"}"
    )
    deep_ws_hdr = _b64u(
        b' {"alg":"HS256","a":' + (b"[" * depth) + (b"]" * depth) + b"}"
    )
    pay = _b64u(b'{"sub":"API_DEEP_JOSE_SUB"}')
    sig = "API_DEEP_JOSE_SIG_321"
    benign_uri = "https://papers.example.org/clean-deep-sibling.pdf"

    client, factory = seeded
    org_id = uuid.UUID(ORG_A)
    async with factory() as db:
        await _seed_provenance_run(
            db,
            ORG_A,
            "prov-l5-mix-deep",
            upload_uri="uploaded-document://16161616-1616-1616-1616-161616161616",
        )
        db.add_all(
            [
                AgentEvidence(
                    evidence_id=mixed_ev_id,
                    run_id="prov-l5-mix-deep",
                    task_id="prov-l5-mix-deep-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri="https://papers.example.org/mixed-ev",
                    snapshot_artifact_id="prov-l5-mix-deep-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:0-10",
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=10,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-mix-deep-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=20),
                ),
                AgentEvidence(
                    evidence_id="prov-mix-child",
                    run_id="prov-l5-mix-deep",
                    task_id="prov-l5-mix-deep-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri=f"https://papers.example.org/items/{mixed_enc}",
                    snapshot_artifact_id="prov-l5-mix-deep-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:10-20",
                    locator_scheme="bytes",
                    locator_start=10,
                    locator_end=20,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-mix-deep-inv-1",
                    parent_evidence_ids=[mixed_ev_id],
                    acquired_at=T0 + timedelta(seconds=21),
                ),
                AgentEvidence(
                    evidence_id="prov-deep-eyj-uri",
                    run_id="prov-l5-mix-deep",
                    task_id="prov-l5-mix-deep-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri=f"https://papers.example.org/runs/{deep_eyj_hdr}.{pay}.{sig}",
                    snapshot_artifact_id="prov-l5-mix-deep-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:20-30",
                    locator_scheme="bytes",
                    locator_start=20,
                    locator_end=30,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-mix-deep-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=22),
                ),
                AgentEvidence(
                    evidence_id="prov-deep-ws-uri",
                    run_id="prov-l5-mix-deep",
                    task_id="prov-l5-mix-deep-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri=f"https://papers.example.org/runs/{deep_ws_hdr}.{pay}.{sig}",
                    snapshot_artifact_id="prov-l5-mix-deep-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:30-40",
                    locator_scheme="bytes",
                    locator_start=30,
                    locator_end=40,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-mix-deep-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=23),
                ),
                AgentEvidence(
                    evidence_id="prov-deep-benign",
                    run_id="prov-l5-mix-deep",
                    task_id="prov-l5-mix-deep-task",
                    organization_id=org_id,
                    source_type="search_result",
                    source_uri=benign_uri,
                    snapshot_artifact_id="prov-l5-mix-deep-snap-2",
                    content_sha256="22" * 32,
                    locator="bytes:40-50",
                    locator_scheme="bytes",
                    locator_start=40,
                    locator_end=50,
                    trust="external_untrusted",
                    producer_kind="system",
                    producer_tool_invocation_id="prov-l5-mix-deep-inv-1",
                    parent_evidence_ids=[],
                    acquired_at=T0 + timedelta(seconds=24),
                ),
            ]
        )
        db.add(
            AgentClaimSupport(
                claim_support_id="prov-l5-mix-deep-cs",
                run_id="prov-l5-mix-deep",
                artifact_id="prov-l5-mix-deep-report-1",
                claim_id="char:60-90",
                organization_id=org_id,
                claim_text="Hidden claim body",
                status="supported",
                evidence_ids=[mixed_ev_id],
                evidence_count=1,
                absent_evidence_reason=None,
                evaluator_id="eval.claim",
                evaluator_version="1.0",
                producer_kind="system",
                explanation="ok",
                evaluated_at=T0 + timedelta(minutes=3),
                recorded_at=T0 + timedelta(minutes=3),
            )
        )
        await db.commit()

    resp = await client.get(
        "/api/v1/runs/prov-l5-mix-deep/provenance", headers=_as(ORG_A)
    )
    assert resp.status_code == 200, resp.text
    for forbidden in (secret_val, mixed_enc, deep_eyj_hdr, deep_ws_hdr, pay, sig):
        assert forbidden not in resp.text, f"Leaked via HTTP: {forbidden[:40]}"

    doc = resp.json()
    mixed_node = f"cerebro:evidence.redacted.{mixed_ev_digest}"
    assert mixed_node in doc["entity"]
    assert doc["entity"][mixed_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert "cerebro:source_uri" not in doc["entity"]["cerebro:evidence.prov-mix-child"]
    assert (
        "cerebro:source_uri" not in doc["entity"]["cerebro:evidence.prov-deep-eyj-uri"]
    )
    assert (
        "cerebro:source_uri" not in doc["entity"]["cerebro:evidence.prov-deep-ws-uri"]
    )
    assert (
        doc["entity"]["cerebro:evidence.prov-deep-benign"]["cerebro:source_uri"]
        == benign_uri
    )

    wgb_pairs = {
        (rel["prov:entity"], rel["prov:activity"])
        for rel in doc["wasGeneratedBy"].values()
    }
    assert (mixed_node, "cerebro:invocation.prov-l5-mix-deep-inv-1") in wgb_pairs
    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    assert ("cerebro:evidence.prov-mix-child", mixed_node) in wdf_pairs
    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert (
        "cerebro:claim.prov-l5-mix-deep-report-1.char_3a60-90",
        mixed_node,
    ) in wib_pairs


class _BoundPgConnStub(AsyncConnection):
    def __init__(
        self,
        *,
        prior_opt_iso: str | None = None,
        live_iso: str = "READ COMMITTED",
        on_connect_iso: str | None = None,
    ) -> None:
        from types import SimpleNamespace

        self._exec_opts: dict[str, Any] = (
            {"isolation_level": prior_opt_iso} if prior_opt_iso is not None else {}
        )
        self._live_iso = live_iso
        self._tx_iso: str | None = None
        self._in_tx = False
        self._sync_connection = SimpleNamespace(
            engine=SimpleNamespace(
                dialect=SimpleNamespace(
                    name="postgresql",
                    _on_connect_isolation_level=on_connect_iso,
                )
            ),
            get_execution_options=lambda: dict(self._exec_opts),
        )
        self.iso_changes: list[str] = []
        self.tx_sql: list[str] = []

    @property
    def closed(self) -> bool:
        return False

    @property
    def invalidated(self) -> bool:
        return False

    @property
    def sync_connection(self) -> Any:
        return self._sync_connection

    @property
    def active_tx_isolation(self) -> str:
        return self._tx_iso if self._tx_iso is not None else self._live_iso

    def in_transaction(self) -> bool:
        return self._in_tx

    async def begin(self) -> None:
        self._in_tx = True

    async def get_isolation_level(self) -> str:
        return self._live_iso

    async def execute(self, stmt: Any, *_args: Any, **_kwargs: Any) -> Any:
        sql = str(stmt).strip()
        self.tx_sql.append(sql)
        if sql.upper() == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ":
            assert self._in_tx, "SET TRANSACTION must run inside an active transaction"
            self._tx_iso = "REPEATABLE READ"
        return None

    async def execution_options(self, **opt: Any) -> Any:
        if "isolation_level" in opt:
            iso = str(opt["isolation_level"])
            assert not self._in_tx, "Cannot change isolation while tx is open"
            self._exec_opts["isolation_level"] = iso
            if iso != "AUTOCOMMIT":
                self._live_iso = iso
            self.iso_changes.append(iso)
        return self

    async def rollback(self) -> None:
        self._in_tx = False
        self._tx_iso = None


class _BoundPgSessionStub:
    def __init__(
        self,
        conn: Any,
        *,
        execution_options: dict[str, Any] | None = None,
    ) -> None:
        from types import SimpleNamespace

        from sqlalchemy.util import immutabledict

        self.bind = conn
        self._in_tx = False
        self._sync_bind = SimpleNamespace(
            dialect=SimpleNamespace(name="postgresql"),
            in_transaction=conn.in_transaction,
        )
        self.sync_session = SimpleNamespace(
            execution_options=immutabledict(execution_options or {}),
        )

    def get_bind(self) -> Any:
        return self._sync_bind

    def in_transaction(self) -> bool:
        return self._in_tx

    async def connection(
        self, *, execution_options: dict[str, Any] | None = None
    ) -> Any:
        merged: dict[str, Any] = dict(self.sync_session.execution_options)
        if execution_options:
            merged.update(execution_options)
        iso = merged.get("isolation_level")
        if iso is not None:
            await self.bind.execution_options(isolation_level=iso)
        self._in_tx = True
        self.bind._in_tx = True
        return self.bind

    async def rollback(self) -> None:
        self._in_tx = False
        await self.bind.rollback()


async def test_run_provenance_clean_postgres_bound_connection_restores_prior_isolation_on_success_and_failure(
    monkeypatch,
) -> None:
    from src.core.claims import _provenance_loader
    from src.core.claims._provenance_loader import (
        ProvenanceTooLargeError,
        RunProvenanceRecords,
        load_run_provenance_records_with_limit,
    )

    org_a_uuid = uuid.UUID(ORG_A)
    stub_run = AgentRun(
        run_id="pg-bound-iso-run",
        tenant_id=ORG_A,
        organization_id=org_a_uuid,
        workflow_definition_id="wf.pg",
        workflow_definition_version="1.0",
        routing_policy_id="rp.pg",
        routing_policy_version="1.0",
        idempotency_key="pg-bound-iso-run",
        requested_by="u",
        status="succeeded",
        created_at=T0,
        updated_at=T0,
    )

    fail_load = False

    async def _fake_load(conn: Any, _spec: Any) -> RunProvenanceRecords:
        assert conn.active_tx_isolation == "REPEATABLE READ"
        if fail_load:
            raise ProvenanceTooLargeError(
                limit=1, total_nodes=2, counts={"runs": 1, "total": 2}
            )
        return RunProvenanceRecords(run=stub_run)

    monkeypatch.setattr(_provenance_loader, "_load_records_on_connection", _fake_load)

    # 1a. Success on inherited-isolation caller AsyncConnection sets tx-only
    # isolation without pinning isolation_level on the connection.
    conn_rc = _BoundPgConnStub(prior_opt_iso=None, live_iso="READ COMMITTED")
    sess_rc = _BoundPgSessionStub(conn_rc)
    loaded = await load_run_provenance_records_with_limit(
        sess_rc,  # type: ignore[arg-type]
        run_id="pg-bound-iso-run",
        organization_id=ORG_A,
        limit=100,
        edge_limit=100,
    )
    assert loaded is not None
    assert not sess_rc.in_transaction()
    assert not conn_rc.in_transaction()
    assert conn_rc.iso_changes == []
    assert "isolation_level" not in conn_rc.sync_connection.get_execution_options()
    assert conn_rc.tx_sql == ["SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"]

    # 1b. Failure on inherited-isolation caller AsyncConnection also preserves
    # inherited mode without pinning isolation_level on the connection.
    fail_load = True
    conn_rc_err = _BoundPgConnStub(prior_opt_iso=None, live_iso="READ COMMITTED")
    sess_rc_err = _BoundPgSessionStub(conn_rc_err)
    with pytest.raises(ProvenanceTooLargeError):
        await load_run_provenance_records_with_limit(
            sess_rc_err,  # type: ignore[arg-type]
            run_id="pg-bound-iso-run",
            organization_id=ORG_A,
            limit=1,
            edge_limit=100,
        )
    assert not sess_rc_err.in_transaction()
    assert not conn_rc_err.in_transaction()
    assert conn_rc_err.iso_changes == []
    assert "isolation_level" not in conn_rc_err.sync_connection.get_execution_options()
    assert conn_rc_err.tx_sql == ["SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"]

    # 2. Failure on explicit SERIALIZABLE caller AsyncConnection keeps SERIALIZABLE
    # untouched while scoping REPEATABLE READ to the export transaction only.
    conn_ser = _BoundPgConnStub(prior_opt_iso="SERIALIZABLE", live_iso="SERIALIZABLE")
    sess_ser = _BoundPgSessionStub(conn_ser)
    with pytest.raises(ProvenanceTooLargeError):
        await load_run_provenance_records_with_limit(
            sess_ser,  # type: ignore[arg-type]
            run_id="pg-bound-iso-run",
            organization_id=ORG_A,
            limit=1,
            edge_limit=100,
        )
    assert not sess_ser.in_transaction()
    assert not conn_ser.in_transaction()
    assert conn_ser.iso_changes == []
    assert conn_ser.tx_sql == ["SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"]
    assert (
        conn_ser.sync_connection.get_execution_options().get("isolation_level")
        == "SERIALIZABLE"
    )

    # 3. Engine-level AUTOCOMMIT caller AsyncConnection temporarily leaves AUTOCOMMIT
    # for the export transaction and restores AUTOCOMMIT on failure.
    conn_ac = _BoundPgConnStub(
        prior_opt_iso=None, live_iso="READ COMMITTED", on_connect_iso="AUTOCOMMIT"
    )
    sess_ac = _BoundPgSessionStub(conn_ac)
    with pytest.raises(ProvenanceTooLargeError):
        await load_run_provenance_records_with_limit(
            sess_ac,  # type: ignore[arg-type]
            run_id="pg-bound-iso-run",
            organization_id=ORG_A,
            limit=1,
            edge_limit=100,
        )
    assert not sess_ac.in_transaction()
    assert not conn_ac.in_transaction()
    assert conn_ac.iso_changes == ["REPEATABLE READ", "AUTOCOMMIT"]
    assert (
        conn_ac.sync_connection.get_execution_options().get("isolation_level")
        == "AUTOCOMMIT"
    )

    # 4. Engine-level AUTOCOMMIT overridden on connection to SERIALIZABLE keeps
    # SERIALIZABLE untouched via tx-only isolation.
    conn_override = _BoundPgConnStub(
        prior_opt_iso="SERIALIZABLE",
        live_iso="SERIALIZABLE",
        on_connect_iso="AUTOCOMMIT",
    )
    sess_override = _BoundPgSessionStub(conn_override)
    with pytest.raises(ProvenanceTooLargeError):
        await load_run_provenance_records_with_limit(
            sess_override,  # type: ignore[arg-type]
            run_id="pg-bound-iso-run",
            organization_id=ORG_A,
            limit=1,
            edge_limit=100,
        )
    assert not sess_override.in_transaction()
    assert not conn_override.in_transaction()
    assert conn_override.iso_changes == []
    assert conn_override.tx_sql == ["SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"]
    assert (
        conn_override.sync_connection.get_execution_options().get("isolation_level")
        == "SERIALIZABLE"
    )

    # 5. Caller-bound session with session-level isolation_level succeeds without
    # reapplying the option inside an active tx, keeps connection unpinned, and
    # restores session execution_options on both success and failure.
    for sess_iso in ("READ COMMITTED", "SERIALIZABLE", "AUTOCOMMIT"):
        fail_load = False
        conn_sess_ok = _BoundPgConnStub(prior_opt_iso=None, live_iso="READ COMMITTED")
        sess_opt_ok = _BoundPgSessionStub(
            conn_sess_ok, execution_options={"isolation_level": sess_iso}
        )
        loaded_opt = await load_run_provenance_records_with_limit(
            sess_opt_ok,  # type: ignore[arg-type]
            run_id="pg-bound-iso-run",
            organization_id=ORG_A,
            limit=100,
            edge_limit=100,
        )
        assert loaded_opt is not None
        assert not sess_opt_ok.in_transaction()
        assert not conn_sess_ok.in_transaction()
        assert conn_sess_ok.iso_changes == []
        assert (
            "isolation_level"
            not in conn_sess_ok.sync_connection.get_execution_options()
        )
        assert conn_sess_ok.tx_sql == [
            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"
        ]
        assert (
            sess_opt_ok.sync_session.execution_options.get("isolation_level")
            == sess_iso
        )

        fail_load = True
        conn_sess_err = _BoundPgConnStub(prior_opt_iso=None, live_iso="READ COMMITTED")
        sess_opt_err = _BoundPgSessionStub(
            conn_sess_err, execution_options={"isolation_level": sess_iso}
        )
        with pytest.raises(ProvenanceTooLargeError):
            await load_run_provenance_records_with_limit(
                sess_opt_err,  # type: ignore[arg-type]
                run_id="pg-bound-iso-run",
                organization_id=ORG_A,
                limit=1,
                edge_limit=100,
            )
        assert not sess_opt_err.in_transaction()
        assert not conn_sess_err.in_transaction()
        assert conn_sess_err.iso_changes == []
        assert (
            "isolation_level"
            not in conn_sess_err.sync_connection.get_execution_options()
        )
        assert conn_sess_err.tx_sql == [
            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"
        ]
        assert (
            sess_opt_err.sync_session.execution_options.get("isolation_level")
            == sess_iso
        )


async def test_load_run_provenance_includes_same_run_invocation_only_tasks_and_excludes_foreign_references(
    tmp_path: Any,
) -> None:
    """Tasks referenced only by same-run tool invocations keep cerebro:task_id,
    while foreign-run / foreign-org references are excluded on both sides.
    """
    from src.core.claims.run_provenance import (
        build_run_provenance,
        load_run_provenance_records,
    )
    from src.models.db.base import Base

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'inv_refs.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)

        org_a_id = uuid.UUID(ORG_A)
        org_b_id = uuid.UUID(ORG_B)
        d1 = "11" * 32
        d2 = "22" * 32
        d3 = "33" * 32

        async with factory() as db:
            await _seed_provenance_run(
                db,
                ORG_A,
                "inv-ref-run-a",
                upload_uri="uploaded-document://16161616-1616-1616-1616-161616161616",
            )
            await _seed_provenance_run(
                db,
                ORG_A,
                "inv-ref-run-b",
                upload_uri="uploaded-document://17171717-1717-1717-1717-171717171717",
            )
            await _seed_provenance_run(
                db,
                ORG_B,
                "inv-ref-run-c",
                upload_uri="uploaded-document://18181818-1818-1818-1818-181818181818",
            )

            # Same-run tasks with NO attempts and NOT worker-type representatives:
            # 1) assigned_worker_type=None, referenced only by a Run A invocation.
            # 2) duplicate assigned_worker_type="literature_review", referenced only by a Run A invocation.
            # 3) orphan in Run A referenced only by a foreign Run B invocation (must NOT be loaded).
            # 4) orphan in Run A referenced only by a foreign Org B invocation (must NOT be loaded).
            db.add_all(
                [
                    AgentRunTask(
                        task_id="inv-ref-run-a-only-none",
                        run_id="inv-ref-run-a",
                        organization_id=org_a_id,
                        task_key="inv-only-none",
                        task_type="research",
                        objective="obj",
                        idempotency_key="inv-ref-run-a-only-none-ik",
                        assigned_worker_type=None,
                        input={},
                        status="succeeded",
                        created_at=T0 + timedelta(seconds=5),
                        updated_at=T0 + timedelta(seconds=5),
                    ),
                    AgentRunTask(
                        task_id="inv-ref-run-a-only-dup-worker",
                        run_id="inv-ref-run-a",
                        organization_id=org_a_id,
                        task_key="inv-only-dup",
                        task_type="research",
                        objective="obj",
                        idempotency_key="inv-ref-run-a-only-dup-worker-ik",
                        assigned_worker_type="literature_review",
                        input={},
                        status="succeeded",
                        created_at=T0 + timedelta(seconds=6),
                        updated_at=T0 + timedelta(seconds=6),
                    ),
                    AgentRunTask(
                        task_id="inv-ref-run-a-orphan-foreign-run",
                        run_id="inv-ref-run-a",
                        organization_id=org_a_id,
                        task_key="orphan-run-b",
                        task_type="research",
                        objective="obj",
                        idempotency_key="inv-ref-run-a-orphan-foreign-run-ik",
                        assigned_worker_type=None,
                        input={},
                        status="succeeded",
                        created_at=T0 + timedelta(seconds=7),
                        updated_at=T0 + timedelta(seconds=7),
                    ),
                    AgentRunTask(
                        task_id="inv-ref-run-a-orphan-foreign-org",
                        run_id="inv-ref-run-a",
                        organization_id=org_a_id,
                        task_key="orphan-org-b",
                        task_type="research",
                        objective="obj",
                        idempotency_key="inv-ref-run-a-orphan-foreign-org-ik",
                        assigned_worker_type=None,
                        input={},
                        status="succeeded",
                        created_at=T0 + timedelta(seconds=8),
                        updated_at=T0 + timedelta(seconds=8),
                    ),
                ]
            )
            await db.flush()

            def _inv(
                inv_id: str,
                *,
                run_id: str,
                task_id: str,
                attempt_id: str,
                org_id: uuid.UUID,
                offset_s: int,
            ) -> AgentToolInvocation:
                return AgentToolInvocation(
                    tool_invocation_id=inv_id,
                    run_id=run_id,
                    task_id=task_id,
                    attempt_id=attempt_id,
                    organization_id=org_id,
                    tool_name="mcp.lookup",
                    tool_version="1.0.0",
                    status="succeeded",
                    capability_scope="plan-issued:mcp.lookup",
                    idempotency_key=f"{inv_id}-ik",
                    input={"q": "x"},
                    input_trust="user_supplied",
                    input_sha256=d1,
                    output={"ok": True},
                    output_trust="external_untrusted",
                    output_sha256=d2,
                    capability_decision_effect="allow",
                    capability_grant_id=f"{inv_id}-grant",
                    request_fingerprint=d3,
                    producer_kind="system",
                    requested_at=T0 + timedelta(seconds=offset_s),
                    completed_at=T0 + timedelta(seconds=offset_s + 1),
                )

            db.add_all(
                [
                    _inv(
                        "inv-same-none",
                        run_id="inv-ref-run-a",
                        task_id="inv-ref-run-a-only-none",
                        attempt_id="inv-ref-run-a-att",
                        org_id=org_a_id,
                        offset_s=20,
                    ),
                    _inv(
                        "inv-same-dup",
                        run_id="inv-ref-run-a",
                        task_id="inv-ref-run-a-only-dup-worker",
                        attempt_id="inv-ref-run-a-att",
                        org_id=org_a_id,
                        offset_s=21,
                    ),
                    _inv(
                        "inv-foreign-run",
                        run_id="inv-ref-run-a",
                        task_id="inv-ref-run-b-task",
                        attempt_id="inv-ref-run-a-att",
                        org_id=org_a_id,
                        offset_s=22,
                    ),
                    _inv(
                        "inv-foreign-org",
                        run_id="inv-ref-run-a",
                        task_id="inv-ref-run-c-task",
                        attempt_id="inv-ref-run-a-att",
                        org_id=org_a_id,
                        offset_s=23,
                    ),
                    _inv(
                        "inv-from-run-b-to-a-orphan",
                        run_id="inv-ref-run-b",
                        task_id="inv-ref-run-a-orphan-foreign-run",
                        attempt_id="inv-ref-run-b-att",
                        org_id=org_a_id,
                        offset_s=24,
                    ),
                    _inv(
                        "inv-from-org-b-to-a-orphan",
                        run_id="inv-ref-run-a",
                        task_id="inv-ref-run-a-orphan-foreign-org",
                        attempt_id="inv-ref-run-c-att",
                        org_id=org_b_id,
                        offset_s=25,
                    ),
                ]
            )
            await db.commit()

        async with factory() as read_db:
            records = await load_run_provenance_records(
                read_db, run_id="inv-ref-run-a", organization_id=ORG_A
            )
        assert records is not None
        loaded_task_ids = {t.task_id for t in records.tasks}
        assert loaded_task_ids == {
            "inv-ref-run-a-task",
            "inv-ref-run-a-only-none",
            "inv-ref-run-a-only-dup-worker",
        }
        assert "inv-ref-run-b-task" not in loaded_task_ids
        assert "inv-ref-run-c-task" not in loaded_task_ids
        assert "inv-ref-run-a-orphan-foreign-run" not in loaded_task_ids
        assert "inv-ref-run-a-orphan-foreign-org" not in loaded_task_ids

        doc = build_run_provenance(records)
        assert (
            doc["activity"]["cerebro:invocation.inv-same-none"]["cerebro:task_id"]
            == "inv-ref-run-a-only-none"
        )
        assert (
            doc["activity"]["cerebro:invocation.inv-same-dup"]["cerebro:task_id"]
            == "inv-ref-run-a-only-dup-worker"
        )
        assert (
            "cerebro:task_id"
            not in doc["activity"]["cerebro:invocation.inv-foreign-run"]
        )
        assert (
            "cerebro:task_id"
            not in doc["activity"]["cerebro:invocation.inv-foreign-org"]
        )
    finally:
        await engine.dispose()


async def test_run_provenance_sqlite_shared_connection_concurrency_and_waiter_cancellation(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two clean sessions sharing one file-backed SQLite AsyncConnection must not
    misclassify the peer's loader snapshot as caller-owned or roll back the holder's
    active transaction when a waiter is cancelled.
    """
    import asyncio

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.pool import AsyncAdaptedQueuePool

    from src.core.claims._provenance_loader import _lock_for_sqlite_target
    from src.core.claims.run_provenance import load_run_provenance_records
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    url = f"sqlite+aiosqlite:///{tmp_path / 'shared_conn_concurrency.db'}"
    engine, factory = await _create_provenance_sqlite_factory(
        url, wal=True, poolclass=AsyncAdaptedQueuePool
    )
    try:
        async with factory() as seed:
            await _seed_provenance_run(seed, ORG_A, "shared-sqlite-run")
            await seed.commit()

        async with engine.connect() as shared_conn:
            raw = await shared_conn.get_raw_connection()
            driver_conn = getattr(raw, "driver_connection", None)
            assert driver_conn is not None
            await shared_conn.rollback()
            assert not shared_conn.in_transaction()
            assert not getattr(driver_conn, "in_transaction", False)

            orig_get_run = RunLifecycleRepository.get_run
            s1_in_get_run = asyncio.Event()
            release_s1 = asyncio.Event()
            pause_first = [True]

            async def _paused_get_run(
                self: RunLifecycleRepository,
                run_id: str,
                *,
                organization_id: Any = None,
            ) -> Any:
                if pause_first[0]:
                    pause_first[0] = False
                    s1_in_get_run.set()
                    await release_s1.wait()
                return await orig_get_run(self, run_id, organization_id=organization_id)

            monkeypatch.setattr(RunLifecycleRepository, "get_run", _paused_get_run)

            # Part 1: s2 starts while s1 holds the SQLite snapshot lock.
            async with (
                AsyncSession(bind=shared_conn, expire_on_commit=False) as s1,
                AsyncSession(bind=shared_conn, expire_on_commit=False) as s2,
            ):
                t1 = asyncio.create_task(
                    load_run_provenance_records(
                        s1, run_id="shared-sqlite-run", organization_id=ORG_A
                    )
                )
                await asyncio.wait_for(s1_in_get_run.wait(), timeout=5.0)
                assert getattr(driver_conn, "in_transaction", False)

                lock = _lock_for_sqlite_target(driver_conn)
                t2 = asyncio.create_task(
                    load_run_provenance_records(
                        s2, run_id="shared-sqlite-run", organization_id=ORG_A
                    )
                )
                # Let s2 advance up to the lock wait.
                for _ in range(20):
                    await asyncio.sleep(0.01)
                    if lock.locked():
                        pass
                release_s1.set()
                rec1, rec2 = await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5.0)
                assert rec1 is not None and rec2 is not None
                assert not s1.in_transaction()
                assert not s2.in_transaction()
                assert not getattr(driver_conn, "in_transaction", False)

            # Part 2: cancelling s2 while it waits on the lock must NOT roll back
            # s1's active SQLite snapshot transaction.
            s1_in_get_run.clear()
            release_s1.clear()
            pause_first[0] = True

            async with (
                AsyncSession(bind=shared_conn, expire_on_commit=False) as s1,
                AsyncSession(bind=shared_conn, expire_on_commit=False) as s2,
            ):
                t1 = asyncio.create_task(
                    load_run_provenance_records(
                        s1, run_id="shared-sqlite-run", organization_id=ORG_A
                    )
                )
                await asyncio.wait_for(s1_in_get_run.wait(), timeout=5.0)
                assert getattr(driver_conn, "in_transaction", False)

                t2 = asyncio.create_task(
                    load_run_provenance_records(
                        s2, run_id="shared-sqlite-run", organization_id=ORG_A
                    )
                )
                for _ in range(20):
                    await asyncio.sleep(0.01)
                t2.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(t2, timeout=5.0)

                assert getattr(driver_conn, "in_transaction", False), (
                    "cancelling waiting session rolled back holder's active SQLite snapshot"
                )
                release_s1.set()
                rec1 = await asyncio.wait_for(t1, timeout=5.0)
                assert rec1 is not None
                assert not s1.in_transaction()
                assert not s2.in_transaction()
                assert not getattr(driver_conn, "in_transaction", False)
    finally:
        await engine.dispose()


class _ShieldTestPgConn:
    """Fake PostgreSQL AsyncConnection that pauses on a chosen setup phase."""

    def __init__(
        self,
        *,
        cancel_phase: str,
        entered: Any,
        release: Any,
        completed: Any,
    ) -> None:
        from types import SimpleNamespace

        self._cancel_phase = cancel_phase
        self._entered = entered
        self._release = release
        self._completed = completed
        self._in_tx = False
        is_autocommit = cancel_phase == "autocommit_session_connection"
        self.sync_connection = SimpleNamespace(
            dialect=SimpleNamespace(name="postgresql", connection_characteristics=None),
            get_execution_options=lambda: (
                {"isolation_level": "AUTOCOMMIT"} if is_autocommit else {}
            ),
        )
        self.restored_iso: str | None = None

    @property
    def closed(self) -> bool:
        return False

    @property
    def invalidated(self) -> bool:
        return False

    @property
    def dialect(self) -> Any:
        return self.sync_connection.dialect

    def in_transaction(self) -> bool:
        return self._in_tx

    async def begin(self) -> Any:
        from types import SimpleNamespace

        if self._cancel_phase == "bound_begin":
            self._entered.set()
            await self._release.wait()
            self._completed.set()
        self._in_tx = True
        return SimpleNamespace()

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        from types import SimpleNamespace

        if self._cancel_phase == "bound_set_isolation":
            self._entered.set()
            await self._release.wait()
            self._completed.set()
        return SimpleNamespace()

    async def rollback(self) -> None:
        self._in_tx = False

    async def execution_options(self, **opt: Any) -> Any:
        self.restored_iso = opt.get("isolation_level")
        return self


class _ShieldTestBoundPgSession:
    def __init__(self, fake_conn: Any) -> None:
        from types import SimpleNamespace

        self.bind = fake_conn
        self._in_tx = False
        self.sync_session = SimpleNamespace(execution_options={}, identity_map={})

    def get_bind(self) -> Any:
        return self.bind

    def in_transaction(self) -> bool:
        return self._in_tx

    async def connection(self, **kwargs: Any) -> Any:
        if self.bind._cancel_phase in {
            "bound_session_connection",
            "autocommit_session_connection",
        }:
            self.bind._entered.set()
            await self.bind._release.wait()
            self.bind._completed.set()
        self._in_tx = True
        return self.bind

    async def rollback(self) -> None:
        self._in_tx = False
        self.bind._in_tx = False


@pytest.mark.parametrize(
    "cancel_phase",
    [
        "bound_begin",
        "bound_set_isolation",
        "bound_session_connection",
        "autocommit_session_connection",
    ],
)
async def test_run_provenance_postgres_caller_bound_setup_calls_are_shielded(
    cancel_phase: str,
) -> None:
    """Cancelling a provenance load on a caller-bound PostgreSQL AsyncConnection
    during setup must join the in-flight driver call before propagating cancellation.
    """
    import asyncio

    from sqlalchemy.ext.asyncio import AsyncConnection

    from src.core.claims.run_provenance import load_run_provenance_records

    class _FakePgAsyncConn(_ShieldTestPgConn, AsyncConnection):
        pass

    entered = asyncio.Event()
    release = asyncio.Event()
    completed = asyncio.Event()
    fake_conn = _FakePgAsyncConn(
        cancel_phase=cancel_phase,
        entered=entered,
        release=release,
        completed=completed,
    )
    fake_sess = _ShieldTestBoundPgSession(fake_conn)
    task = asyncio.create_task(
        load_run_provenance_records(
            fake_sess,  # type: ignore[arg-type]
            run_id="pg-shield-setup",
            organization_id=ORG_A,
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=5.0)
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done(), (
        f"Phase {cancel_phase!r} aborted unshielded instead of joining in-flight call"
    )
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5.0)
    assert completed.is_set(), f"Phase {cancel_phase!r} did not finish before unwind"
    assert not fake_sess.in_transaction()
    assert not fake_conn.in_transaction()
    if cancel_phase == "autocommit_session_connection":
        assert fake_conn.restored_iso == "AUTOCOMMIT"


@pytest.mark.integration
async def test_direct_postgres_provenance_loader_ends_own_repeatable_read_tx_without_touching_caller_tx() -> (
    None
):
    """Real PostgreSQL proof: clean-session loader ends its REPEATABLE READ tx so a
    second export observes intervening commits, while caller-owned REPEATABLE READ tx
    stays open and preserves flushed uncommitted writes.
    """
    from sqlalchemy import text

    from src.api.services.run_read_service import RunReadService
    from src.core.claims._provenance_loader import ProvenanceSnapshotIsolationError
    from src.core.claims.run_provenance import (
        ProvenanceTooLargeError,
        load_run_provenance_records,
    )
    from src.models.db.base import Base
    from src.models.db.capability import AgentCapabilityGrant  # noqa: F401
    from tests.integration.container_lifecycle import managed_postgres_container

    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        pg_url = (
            f"postgresql+asyncpg://{container.username}:{container.password}@"
            f"{container.get_container_host_ip()}:{container.get_exposed_port(5432)}"
            f"/{container.dbname}"
        )
        from sqlalchemy.pool import NullPool

        engine = create_async_engine(pg_url, echo=False)
        bound_engine = create_async_engine(pg_url, echo=False, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            factory = async_sessionmaker(engine, expire_on_commit=False)

            async with factory() as seed_db:
                await seed_db.execute(
                    text("SET LOCAL session_replication_role = replica")
                )
                await _seed_provenance_run(
                    seed_db,
                    ORG_A,
                    "pg-fresh-run",
                    upload_uri="uploaded-document://15151515-1515-1515-1515-151515151515",
                )

            org_id = uuid.UUID(ORG_A)
            # 1. Clean session: direct loader ends its own REPEATABLE READ tx after export #1,
            # so export #2 on the same session observes a newly committed row from another session.
            async with factory() as clean_sess:
                rec1 = await load_run_provenance_records(
                    clean_sess, run_id="pg-fresh-run", organization_id=ORG_A
                )
                assert rec1 is not None
                assert not clean_sess.in_transaction()
                ev_ids_1 = {ev.evidence_id for ev in rec1.evidence}
                assert "pg-fresh-ev-later" not in ev_ids_1

                async with factory() as writer_sess:
                    writer_sess.add(
                        AgentEvidence(
                            evidence_id="pg-fresh-ev-later",
                            run_id="pg-fresh-run",
                            task_id="pg-fresh-run-task",
                            organization_id=org_id,
                            source_type="search_result",
                            source_uri="https://papers.example.org/pg-fresh-later",
                            snapshot_artifact_id="pg-fresh-run-snap-2",
                            content_sha256="22" * 32,
                            locator="bytes:0-10",
                            locator_scheme="bytes",
                            locator_start=0,
                            locator_end=10,
                            trust="external_untrusted",
                            producer_kind="system",
                            producer_tool_invocation_id="pg-fresh-run-inv-1",
                            parent_evidence_ids=[],
                            acquired_at=T0 + timedelta(seconds=30),
                        )
                    )
                    await writer_sess.commit()

                rec2 = await load_run_provenance_records(
                    clean_sess, run_id="pg-fresh-run", organization_id=ORG_A
                )
                assert rec2 is not None
                assert not clean_sess.in_transaction()
                ev_ids_2 = {ev.evidence_id for ev in rec2.evidence}
                assert "pg-fresh-ev-later" in ev_ids_2

                # Direct RunReadService.provenance on clean session also stays fresh across exports.
                doc1 = await RunReadService(clean_sess, ORG_A).provenance(
                    "pg-fresh-run"
                )
                assert not clean_sess.in_transaction()
                assert "cerebro:evidence.pg-fresh-ev-service" not in doc1["entity"]

                async with factory() as writer_sess:
                    writer_sess.add(
                        AgentEvidence(
                            evidence_id="pg-fresh-ev-service",
                            run_id="pg-fresh-run",
                            task_id="pg-fresh-run-task",
                            organization_id=org_id,
                            source_type="search_result",
                            source_uri="https://papers.example.org/pg-fresh-service",
                            snapshot_artifact_id="pg-fresh-run-snap-2",
                            content_sha256="22" * 32,
                            locator="bytes:10-20",
                            locator_scheme="bytes",
                            locator_start=10,
                            locator_end=20,
                            trust="external_untrusted",
                            producer_kind="system",
                            producer_tool_invocation_id="pg-fresh-run-inv-1",
                            parent_evidence_ids=[],
                            acquired_at=T0 + timedelta(seconds=31),
                        )
                    )
                    await writer_sess.commit()

                doc2 = await RunReadService(clean_sess, ORG_A).provenance(
                    "pg-fresh-run"
                )
                assert not clean_sess.in_transaction()
                assert "cerebro:evidence.pg-fresh-ev-service" in doc2["entity"]

                # Error path (ProvenanceTooLargeError) also ends loader-owned tx in finally.
                with pytest.raises(ProvenanceTooLargeError):
                    await load_run_provenance_records(
                        clean_sess,
                        run_id="pg-fresh-run",
                        organization_id=ORG_A,
                        max_nodes=1,
                    )
                assert not clean_sess.in_transaction()

            # 2. Caller-owned REPEATABLE READ tx: loader must NOT roll back or end caller's tx,
            # must see caller's flushed uncommitted row, and must stay on caller's snapshot.
            async with factory() as caller_sess:
                await caller_sess.connection(
                    execution_options={"isolation_level": "REPEATABLE READ"}
                )
                # Pin caller's REPEATABLE READ snapshot before concurrent commit.
                await caller_sess.execute(text("SELECT 1"))
                caller_sess.add(
                    AgentEvidence(
                        evidence_id="pg-caller-uncommitted",
                        run_id="pg-fresh-run",
                        task_id="pg-fresh-run-task",
                        organization_id=org_id,
                        source_type="search_result",
                        source_uri="https://papers.example.org/pg-caller-uncommitted",
                        snapshot_artifact_id="pg-fresh-run-snap-2",
                        content_sha256="22" * 32,
                        locator="bytes:20-30",
                        locator_scheme="bytes",
                        locator_start=20,
                        locator_end=30,
                        trust="external_untrusted",
                        producer_kind="system",
                        producer_tool_invocation_id="pg-fresh-run-inv-1",
                        parent_evidence_ids=[],
                        acquired_at=T0 + timedelta(seconds=32),
                    )
                )
                await caller_sess.flush()

                async with factory() as concurrent_sess:
                    concurrent_sess.add(
                        AgentEvidence(
                            evidence_id="pg-concurrent-after-pin",
                            run_id="pg-fresh-run",
                            task_id="pg-fresh-run-task",
                            organization_id=org_id,
                            source_type="search_result",
                            source_uri="https://papers.example.org/pg-concurrent",
                            snapshot_artifact_id="pg-fresh-run-snap-2",
                            content_sha256="22" * 32,
                            locator="bytes:30-40",
                            locator_scheme="bytes",
                            locator_start=30,
                            locator_end=40,
                            trust="external_untrusted",
                            producer_kind="system",
                            producer_tool_invocation_id="pg-fresh-run-inv-1",
                            parent_evidence_ids=[],
                            acquired_at=T0 + timedelta(seconds=33),
                        )
                    )
                    await concurrent_sess.commit()

                rec_caller = await load_run_provenance_records(
                    caller_sess, run_id="pg-fresh-run", organization_id=ORG_A
                )
                assert rec_caller is not None
                assert caller_sess.in_transaction()
                caller_ev_ids = {ev.evidence_id for ev in rec_caller.evidence}
                assert "pg-caller-uncommitted" in caller_ev_ids
                assert "pg-concurrent-after-pin" not in caller_ev_ids
                await caller_sess.rollback()

            # 3. Caller-owned READ COMMITTED tx still fails closed without rolling back.
            async with factory() as rc_sess:
                await rc_sess.execute(text("SELECT 1"))
                assert rc_sess.in_transaction()
                with pytest.raises(ProvenanceSnapshotIsolationError):
                    await load_run_provenance_records(
                        rc_sess, run_id="pg-fresh-run", organization_id=ORG_A
                    )
                assert rc_sess.in_transaction()
                await rc_sess.rollback()

            # 4. Clean AsyncSession bound to a caller-supplied PostgreSQL AsyncConnection
            # preserves inherited isolation (not pinned) and explicit modes on success and failure.
            # Use bound_engine (NullPool) so caller_conn starts genuinely unpinned:
            # sections 1-2 used execution_options(isolation_level=...) on `engine`'s
            # pooled connection, which SQLAlchemy's asyncpg reset_isolation_level pins
            # to default_isolation_level upon pool return.
            async with bound_engine.connect() as caller_conn:
                assert not caller_conn.in_transaction()
                assert (
                    "isolation_level"
                    not in caller_conn.sync_connection.get_execution_options()
                )
                raw_bound = await caller_conn.get_raw_connection()
                assert (
                    getattr(raw_bound.dbapi_connection, "isolation_level", None) is None
                )
                async with caller_conn.begin():
                    initial_iso = (
                        await caller_conn.execute(text("SHOW transaction_isolation"))
                    ).scalar_one()
                    assert str(initial_iso) == "read committed"

                # 4a) Inherited mode preserved after successful export: export runs in
                # REPEATABLE READ, leaves isolation_level unpinned, and changing
                # session default_transaction_isolation afterward takes effect.
                from unittest.mock import patch

                from src.repositories.run_lifecycle_repository import (
                    RunLifecycleRepository,
                )

                observed_bound_iso: list[str] = []
                orig_get_run = RunLifecycleRepository.get_run

                async def _observe_bound_iso(
                    self: Any,
                    run_id: str,
                    organization_id: Any = None,
                ) -> Any:
                    iso = (
                        await self.session.execute(text("SHOW transaction_isolation"))
                    ).scalar_one()
                    observed_bound_iso.append(str(iso))
                    return await orig_get_run(
                        self, run_id, organization_id=organization_id
                    )

                async with AsyncSession(
                    bind=caller_conn, expire_on_commit=False
                ) as bound_sess:
                    with patch.object(
                        RunLifecycleRepository, "get_run", _observe_bound_iso
                    ):
                        rec_bound = await load_run_provenance_records(
                            bound_sess, run_id="pg-fresh-run", organization_id=ORG_A
                        )
                    assert rec_bound is not None
                    assert observed_bound_iso == ["repeatable read"]
                    assert not bound_sess.in_transaction()
                    assert not caller_conn.in_transaction()

                assert (
                    "isolation_level"
                    not in caller_conn.sync_connection.get_execution_options()
                )
                async with caller_conn.begin():
                    next_iso = (
                        await caller_conn.execute(text("SHOW transaction_isolation"))
                    ).scalar_one()
                    assert str(next_iso) == "read committed"
                    await caller_conn.execute(
                        text("SET default_transaction_isolation = 'serializable'")
                    )

                async with caller_conn.begin():
                    inherited_after_success = (
                        await caller_conn.execute(text("SHOW transaction_isolation"))
                    ).scalar_one()
                    assert str(inherited_after_success) == "serializable"
                    await caller_conn.execute(
                        text("SET default_transaction_isolation = 'read committed'")
                    )

                # 4b) Inherited mode preserved after failed export: changing
                # session default_transaction_isolation afterward takes effect.
                async with AsyncSession(
                    bind=caller_conn, expire_on_commit=False
                ) as bound_sess:
                    with pytest.raises(ProvenanceTooLargeError):
                        await load_run_provenance_records(
                            bound_sess,
                            run_id="pg-fresh-run",
                            organization_id=ORG_A,
                            max_nodes=1,
                        )
                    assert not bound_sess.in_transaction()
                    assert not caller_conn.in_transaction()

                assert (
                    "isolation_level"
                    not in caller_conn.sync_connection.get_execution_options()
                )
                async with caller_conn.begin():
                    next_iso_err = (
                        await caller_conn.execute(text("SHOW transaction_isolation"))
                    ).scalar_one()
                    assert str(next_iso_err) == "read committed"
                    await caller_conn.execute(
                        text("SET default_transaction_isolation = 'serializable'")
                    )

                async with caller_conn.begin():
                    inherited_after_failure = (
                        await caller_conn.execute(text("SHOW transaction_isolation"))
                    ).scalar_one()
                    assert str(inherited_after_failure) == "serializable"
                    await caller_conn.execute(
                        text("SET default_transaction_isolation = 'read committed'")
                    )

                # 4b-ii) Bound session with an after_begin hook (e.g. RLS tenant scoping)
                # sets transaction isolation BEFORE after_begin queries and preserves inherited mode.
                from sqlalchemy import event
                from sqlalchemy.orm import Session as SyncSession

                from src.models.db.session import scope_to_organization

                async with AsyncSession(
                    bind=caller_conn, expire_on_commit=False
                ) as scoped_bound_sess:
                    scope_to_organization(scoped_bound_sess, ORG_A)
                    rec_scoped = await load_run_provenance_records(
                        scoped_bound_sess, run_id="pg-fresh-run", organization_id=ORG_A
                    )
                    assert rec_scoped is not None
                    assert not scoped_bound_sess.in_transaction()
                    assert not caller_conn.in_transaction()
                assert (
                    "isolation_level"
                    not in caller_conn.sync_connection.get_execution_options()
                )

                # 4b-iii) Class-level Session after_begin listener issuing SQL must run
                # AFTER SET TRANSACTION ISOLATION LEVEL REPEATABLE READ and observe
                # repeatable read while still preserving inherited connection isolation.
                class_listener_observed_iso: list[str] = []
                target_sync_conn = caller_conn.sync_connection

                def _class_after_begin(_s: Any, _tx: Any, sync_conn: Any) -> None:
                    if sync_conn is not target_sync_conn:
                        return
                    sync_conn.execute(text("SELECT 1"))
                    iso_val = sync_conn.execute(
                        text("SHOW transaction_isolation")
                    ).scalar_one()
                    class_listener_observed_iso.append(str(iso_val))

                event.listen(SyncSession, "after_begin", _class_after_begin)
                try:
                    async with AsyncSession(
                        bind=caller_conn, expire_on_commit=False
                    ) as class_hook_sess:
                        scope_to_organization(class_hook_sess, ORG_A)
                        rec_cls = await load_run_provenance_records(
                            class_hook_sess,
                            run_id="pg-fresh-run",
                            organization_id=ORG_A,
                        )
                        assert rec_cls is not None
                        assert not class_hook_sess.in_transaction()
                        assert not caller_conn.in_transaction()
                finally:
                    event.remove(SyncSession, "after_begin", _class_after_begin)
                assert class_listener_observed_iso
                assert all(
                    iso == "repeatable read" for iso in class_listener_observed_iso
                )
                assert (
                    "isolation_level"
                    not in caller_conn.sync_connection.get_execution_options()
                )

                # 4b-iv) Caller-bound session configured with a session-level
                # isolation_level succeeds without InvalidRequestError, runs the
                # export in REPEATABLE READ (before class-level after_begin hooks),
                # keeps caller_conn unpinned, and restores session options on both
                # success and failure.
                for sess_iso, expected_next_iso in (
                    ("READ COMMITTED", "read committed"),
                    ("SERIALIZABLE", "serializable"),
                    ("AUTOCOMMIT", None),
                ):
                    sess_iso_observed: list[str] = []

                    def _sess_iso_class_after_begin(
                        _s: Any,
                        _tx: Any,
                        sync_conn: Any,
                        *,
                        _target: Any = caller_conn.sync_connection,
                        _sink: list[str] = sess_iso_observed,
                    ) -> None:
                        if sync_conn is not _target:
                            return
                        iso_val = sync_conn.execute(
                            text("SHOW transaction_isolation")
                        ).scalar_one()
                        _sink.append(str(iso_val))

                    event.listen(
                        SyncSession, "after_begin", _sess_iso_class_after_begin
                    )
                    try:
                        async with AsyncSession(
                            bind=caller_conn,
                            expire_on_commit=False,
                            execution_options={"isolation_level": sess_iso},
                        ) as opt_sess:
                            rec_opt = await load_run_provenance_records(
                                opt_sess,
                                run_id="pg-fresh-run",
                                organization_id=ORG_A,
                            )
                            assert rec_opt is not None
                            assert not opt_sess.in_transaction()
                            assert not caller_conn.in_transaction()
                            assert (
                                opt_sess.sync_session.execution_options.get(
                                    "isolation_level"
                                )
                                == sess_iso
                            )
                            assert (
                                "isolation_level"
                                not in caller_conn.sync_connection.get_execution_options()
                            )

                            # Failure path (ProvenanceTooLargeError) also preserves
                            # session options and unpinned connection isolation.
                            with pytest.raises(ProvenanceTooLargeError):
                                await load_run_provenance_records(
                                    opt_sess,
                                    run_id="pg-fresh-run",
                                    organization_id=ORG_A,
                                    max_nodes=1,
                                )
                            assert not opt_sess.in_transaction()
                            assert not caller_conn.in_transaction()
                            assert (
                                opt_sess.sync_session.execution_options.get(
                                    "isolation_level"
                                )
                                == sess_iso
                            )
                            assert (
                                "isolation_level"
                                not in caller_conn.sync_connection.get_execution_options()
                            )

                            # Failure inside after_begin also cleans up and restores
                            # session options without pinning caller_conn.
                            def _boom_after_begin(
                                _s: Any, _tx: Any, _sync_conn: Any
                            ) -> None:
                                raise RuntimeError("boom-pg-after-begin")

                            event.listen(
                                opt_sess.sync_session,
                                "after_begin",
                                _boom_after_begin,
                            )
                            try:
                                with pytest.raises(
                                    RuntimeError, match="boom-pg-after-begin"
                                ):
                                    await load_run_provenance_records(
                                        opt_sess,
                                        run_id="pg-fresh-run",
                                        organization_id=ORG_A,
                                    )
                            finally:
                                event.remove(
                                    opt_sess.sync_session,
                                    "after_begin",
                                    _boom_after_begin,
                                )
                            assert not opt_sess.in_transaction()
                            assert not caller_conn.in_transaction()
                            assert (
                                opt_sess.sync_session.execution_options.get(
                                    "isolation_level"
                                )
                                == sess_iso
                            )
                            assert (
                                "isolation_level"
                                not in caller_conn.sync_connection.get_execution_options()
                            )
                    finally:
                        event.remove(
                            SyncSession, "after_begin", _sess_iso_class_after_begin
                        )
                    assert sess_iso_observed
                    assert all(iso == "repeatable read" for iso in sess_iso_observed)

                    # Confirm a subsequent normal session transaction on a fresh
                    # connection honors the restored session-level isolation_level.
                    async with (
                        bound_engine.connect() as verify_conn,
                        AsyncSession(
                            bind=verify_conn,
                            expire_on_commit=False,
                            execution_options={"isolation_level": sess_iso},
                        ) as verify_sess,
                    ):
                        with pytest.raises(ProvenanceTooLargeError):
                            await load_run_provenance_records(
                                verify_sess,
                                run_id="pg-fresh-run",
                                organization_id=ORG_A,
                                max_nodes=1,
                            )
                        assert (
                            verify_sess.sync_session.execution_options.get(
                                "isolation_level"
                            )
                            == sess_iso
                        )
                        if expected_next_iso is not None:
                            async with verify_sess.begin():
                                next_sess_iso = (
                                    await verify_sess.execute(
                                        text("SHOW transaction_isolation")
                                    )
                                ).scalar_one()
                                assert str(next_sess_iso) == expected_next_iso
                        else:
                            await verify_sess.execute(text("SELECT 1"))
                            assert (
                                verify_conn.sync_connection.get_execution_options().get(
                                    "isolation_level"
                                )
                                == "AUTOCOMMIT"
                            )
                            await verify_sess.rollback()

                # 4c) Explicit SERIALIZABLE restored on both success and failure.
                await caller_conn.execution_options(isolation_level="SERIALIZABLE")
                async with AsyncSession(
                    bind=caller_conn, expire_on_commit=False
                ) as bound_sess:
                    rec_ser = await load_run_provenance_records(
                        bound_sess, run_id="pg-fresh-run", organization_id=ORG_A
                    )
                    assert rec_ser is not None
                    assert not bound_sess.in_transaction()
                    assert not caller_conn.in_transaction()

                async with caller_conn.begin():
                    ser_iso = (
                        await caller_conn.execute(text("SHOW transaction_isolation"))
                    ).scalar_one()
                    assert str(ser_iso) == "serializable"

                async with AsyncSession(
                    bind=caller_conn, expire_on_commit=False
                ) as bound_sess:
                    with pytest.raises(ProvenanceTooLargeError):
                        await load_run_provenance_records(
                            bound_sess,
                            run_id="pg-fresh-run",
                            organization_id=ORG_A,
                            max_nodes=1,
                        )
                    assert not bound_sess.in_transaction()
                    assert not caller_conn.in_transaction()

                async with caller_conn.begin():
                    ser_iso_err = (
                        await caller_conn.execute(text("SHOW transaction_isolation"))
                    ).scalar_one()
                    assert str(ser_iso_err) == "serializable"

                # 4d) Explicit AUTOCOMMIT restored on success and failure.
                async with engine.begin() as ddl_conn:
                    await ddl_conn.execute(
                        text(
                            "CREATE TABLE IF NOT EXISTS _pg_autocommit_probe "
                            "(tag TEXT PRIMARY KEY)"
                        )
                    )

                await caller_conn.execution_options(isolation_level="AUTOCOMMIT")
                async with AsyncSession(
                    bind=caller_conn, expire_on_commit=False
                ) as bound_sess:
                    rec_ac = await load_run_provenance_records(
                        bound_sess, run_id="pg-fresh-run", organization_id=ORG_A
                    )
                    assert rec_ac is not None
                    assert not bound_sess.in_transaction()
                    assert not caller_conn.in_transaction()

                assert (
                    caller_conn.sync_connection.get_execution_options().get(
                        "isolation_level"
                    )
                    == "AUTOCOMMIT"
                )
                await caller_conn.execute(
                    text("INSERT INTO _pg_autocommit_probe (tag) VALUES (:tag)"),
                    {"tag": "after-success"},
                )
                async with engine.connect() as observer_conn:
                    seen_after_success = (
                        await observer_conn.execute(
                            text(
                                "SELECT tag FROM _pg_autocommit_probe WHERE tag = :tag"
                            ),
                            {"tag": "after-success"},
                        )
                    ).scalar_one_or_none()
                    assert seen_after_success == "after-success"
                await caller_conn.rollback()
                assert not caller_conn.in_transaction()

                async with AsyncSession(
                    bind=caller_conn, expire_on_commit=False
                ) as bound_sess:
                    with pytest.raises(ProvenanceTooLargeError):
                        await load_run_provenance_records(
                            bound_sess,
                            run_id="pg-fresh-run",
                            organization_id=ORG_A,
                            max_nodes=1,
                        )
                    assert not bound_sess.in_transaction()
                    assert not caller_conn.in_transaction()

                assert (
                    caller_conn.sync_connection.get_execution_options().get(
                        "isolation_level"
                    )
                    == "AUTOCOMMIT"
                )
                await caller_conn.execute(
                    text("INSERT INTO _pg_autocommit_probe (tag) VALUES (:tag)"),
                    {"tag": "after-failure"},
                )
                async with engine.connect() as observer_conn:
                    seen_after_failure = (
                        await observer_conn.execute(
                            text(
                                "SELECT tag FROM _pg_autocommit_probe WHERE tag = :tag"
                            ),
                            {"tag": "after-failure"},
                        )
                    ).scalar_one_or_none()
                    assert seen_after_failure == "after-failure"
                await caller_conn.rollback()
                assert not caller_conn.in_transaction()

            # 5. Active logical transaction under DBAPI AUTOCOMMIT must fail closed even
            # when PostgreSQL default_transaction_isolation is REPEATABLE READ.
            async with engine.connect() as ac_rr_conn:
                await ac_rr_conn.execution_options(isolation_level="AUTOCOMMIT")
                await ac_rr_conn.execute(
                    text("SET default_transaction_isolation = 'repeatable read'")
                )
                await ac_rr_conn.rollback()
                async with AsyncSession(
                    bind=ac_rr_conn, expire_on_commit=False
                ) as ac_rr_sess:
                    shown_iso = (
                        await ac_rr_sess.execute(text("SHOW transaction_isolation"))
                    ).scalar_one()
                    assert str(shown_iso) == "repeatable read"
                    assert ac_rr_sess.in_transaction()
                    with pytest.raises(ProvenanceSnapshotIsolationError):
                        await load_run_provenance_records(
                            ac_rr_sess, run_id="pg-fresh-run", organization_id=ORG_A
                        )
                    assert ac_rr_sess.in_transaction()
                    await ac_rr_sess.rollback()

            # 6. Engine-level AUTOCOMMIT overridden on connection to SERIALIZABLE restores
            # SERIALIZABLE (not AUTOCOMMIT) and rejects active AUTOCOMMIT + REPEATABLE READ.
            ac_engine = create_async_engine(
                pg_url, echo=False, isolation_level="AUTOCOMMIT"
            )
            try:
                async with ac_engine.connect() as eng_ac_conn:
                    await eng_ac_conn.execute(
                        text("SET default_transaction_isolation = 'repeatable read'")
                    )
                    await eng_ac_conn.rollback()
                    async with AsyncSession(
                        bind=eng_ac_conn, expire_on_commit=False
                    ) as eng_ac_sess:
                        await eng_ac_sess.execute(text("SELECT 1"))
                        assert eng_ac_sess.in_transaction()
                        with pytest.raises(ProvenanceSnapshotIsolationError):
                            await load_run_provenance_records(
                                eng_ac_sess,
                                run_id="pg-fresh-run",
                                organization_id=ORG_A,
                            )
                        await eng_ac_sess.rollback()

                    await eng_ac_conn.execution_options(isolation_level="SERIALIZABLE")
                    async with AsyncSession(
                        bind=eng_ac_conn, expire_on_commit=False
                    ) as override_sess:
                        rec_ov = await load_run_provenance_records(
                            override_sess,
                            run_id="pg-fresh-run",
                            organization_id=ORG_A,
                        )
                        assert rec_ov is not None
                        assert not override_sess.in_transaction()
                        assert not eng_ac_conn.in_transaction()
                    assert (
                        eng_ac_conn.sync_connection.get_execution_options().get(
                            "isolation_level"
                        )
                        == "SERIALIZABLE"
                    )
                    async with eng_ac_conn.begin() as tx:
                        ov_iso = (
                            await eng_ac_conn.execute(
                                text("SHOW transaction_isolation")
                            )
                        ).scalar_one()
                        assert str(ov_iso) == "serializable"
                        await eng_ac_conn.execute(
                            text(
                                "INSERT INTO _pg_autocommit_probe (tag) VALUES (:tag)"
                            ),
                            {"tag": "serializable-uncommitted"},
                        )
                        async with engine.connect() as observer_conn:
                            uncommitted_seen = (
                                await observer_conn.execute(
                                    text(
                                        "SELECT tag FROM _pg_autocommit_probe WHERE tag = :tag"
                                    ),
                                    {"tag": "serializable-uncommitted"},
                                )
                            ).scalar_one_or_none()
                            assert uncommitted_seen is None
                        await tx.rollback()
            finally:
                await ac_engine.dispose()
        finally:
            await bound_engine.dispose()
            await engine.dispose()


_V2_REPORT_TABLES = (
    AgentRun.__table__,
    AgentRunTask.__table__,
    AgentTaskAttempt.__table__,
    AgentArtifact.__table__,
    AgentToolInvocation.__table__,
    AgentEvidence.__table__,
    AgentClaimSupport.__table__,
    AgentEvaluationResult.__table__,
    AgentRunConfigSnapshot.__table__,
    AgentRunEvent.__table__,
)


@pytest.mark.asyncio
async def test_v2_research_report_claim_spans_align_across_write_read_eval_and_export(
    tmp_path: Path,
) -> None:
    """N3 Red: nested v2 worker output must yield identical prose claim spans
    across terminal write, read, delayed evaluation, and report export when
    raw JSON spans and prose spans differ."""
    from src.core.claims.recording import ClaimSupportRecorder
    from src.core.claims.run_citations import bind_run_citations
    from src.core.contracts import (
        Artifact,
        ArtifactStatus,
        Attempt,
        AttemptStatus,
        Evidence,
        ProducerKind,
        Run,
        RunStatus,
        Task,
        TaskStatus,
        TrustClassification,
    )
    from src.core.contracts.redaction import snapshot_digest
    from src.core.evaluation.fixture_support import FixtureManifest
    from src.core.evaluation.registry import EvaluationContext
    from src.repositories.artifact_repository import ArtifactRepository
    from src.repositories.claim_support_repository import ClaimSupportRepository
    from src.repositories.evidence_repository import EvidenceRepository
    from tests.helpers.v2_report_fixtures import (
        create_sqlite_test_db,
        make_v2_literature_review_payload,
        make_v2_report_pins,
    )

    engine, factory = await create_sqlite_test_db(_V2_REPORT_TABLES)

    try:
        org_uuid = uuid.UUID(ORG_A)
        run_id = "run-n3-align"
        task_id = "task-n3-align"
        attempt_id = "attempt-n3-align"
        finding_1 = 'Trial "Alpha" reduced stroke risk by eighteen percent in adults.'
        finding_2 = 'Cohort "Beta" lowered hospitalization rates by twelve percent.'
        snapshot_bytes = (
            b"Header text. "
            + finding_1.encode("utf-8")
            + b" "
            + finding_2.encode("utf-8")
        )
        store = FilesystemSnapshotStore(root=tmp_path)
        snap_uri = store.put(snapshot_bytes)
        snap_digest = snapshot_digest(snapshot_bytes)
        excerpt_start = len("Header text. ")
        excerpt_end = excerpt_start + len(finding_1)
        excerpt_digest = hashlib.sha256(finding_1.encode("utf-8")).hexdigest()

        final_output = make_v2_literature_review_payload(
            [finding_1, finding_2],
            stamped=False,
            extra_fields={
                "gaps": [
                    "Unrelated metadata sentence that must never become a material claim."
                ]
            },
            token="S1:P2",
            passage_index=2,
            evidence_id="ev-n3-1",
            snapshot_id="snap-n3-1",
            locator=f"char:{excerpt_start}-{excerpt_end}",
            excerpt_sha256=excerpt_digest,
        )

        pins = make_v2_report_pins()
        run_obj = Run(
            run_id=run_id,
            tenant_id=ORG_A,
            workflow_definition_id="literature_review",
            workflow_definition_version="1.0.0",
            routing_policy_id="default",
            routing_policy_version="1.0.0",
            idempotency_key="idem-n3-align",
            requested_by="user-n3",
            status=RunStatus.SUCCEEDED,
            created_at=T0,
            updated_at=T0,
            started_at=T0,
            completed_at=T0,
        )
        task_obj = Task(
            task_id=task_id,
            run_id=run_id,
            task_key="literature_review",
            task_type="literature_review",
            objective="Test v2 report spans",
            idempotency_key="idem-task-n3",
            status=TaskStatus.SUCCEEDED,
            created_at=T0,
            updated_at=T0,
            started_at=T0,
            completed_at=T0,
        )
        attempt_obj = Attempt(
            attempt_id=attempt_id,
            task_id=task_id,
            ordinal=1,
            idempotency_key="idem-attempt-n3",
            status=AttemptStatus.SUCCEEDED,
            created_at=T0,
            updated_at=T0,
            started_at=T0,
            completed_at=T0,
        )
        exec_status = ExecutionStatus(
            execution_id=run_id,
            project_id="proj-n3",
            status="completed",
            final_output=final_output,
            report_version="v2",
            pinned_versions=pins,
        )

        service = DirectExecutionService(session_factory=factory)
        final_report = service._build_final_report(
            exec_status,
            run=run_obj,
            task=task_obj,
            attempt=attempt_obj,
            occurred_at=T0,
        )

        async with factory() as write_session:
            write_session.add(
                AgentRun(
                    run_id=run_id,
                    tenant_id=ORG_A,
                    organization_id=org_uuid,
                    workflow_definition_id="literature_review",
                    workflow_definition_version="1.0.0",
                    routing_policy_id="default",
                    routing_policy_version="1.0.0",
                    idempotency_key="idem-n3-align",
                    requested_by="user-n3",
                    status="succeeded",
                    created_at=T0,
                    updated_at=T0,
                    started_at=T0,
                    completed_at=T0,
                )
            )
            write_session.add(
                AgentRunTask(
                    task_id=task_id,
                    run_id=run_id,
                    organization_id=org_uuid,
                    task_key="literature_review",
                    task_type="literature_review",
                    objective="Test v2 report spans",
                    idempotency_key="idem-task-n3",
                    dependency_ids=[],
                    status="succeeded",
                    created_at=T0,
                    updated_at=T0,
                    started_at=T0,
                    completed_at=T0,
                )
            )
            write_session.add(
                AgentTaskAttempt(
                    attempt_id=attempt_id,
                    task_id=task_id,
                    run_id=run_id,
                    organization_id=org_uuid,
                    ordinal=1,
                    idempotency_key="idem-attempt-n3",
                    status="succeeded",
                    created_at=T0,
                    updated_at=T0,
                    started_at=T0,
                    completed_at=T0,
                )
            )
            await write_session.flush()
            write_session.add(
                AgentRunConfigSnapshot(
                    config_snapshot_id="cfg-n3-align",
                    run_id=run_id,
                    tenant_id=ORG_A,
                    organization_id=org_uuid,
                    authority_id="direct_execution",
                    authority_version="1.0",
                    workflow_definition_id="literature_review",
                    workflow_definition_version="1.0.0",
                    routing_policy_id="default",
                    routing_policy_version="1.0.0",
                    configuration={"research_report_version": "v2"},
                    pinned_versions=pins.model_dump(mode="json"),
                    content_sha256="c" * 64,
                    created_at=T0,
                )
            )
            await ArtifactRepository(write_session).create_artifact(
                Artifact(
                    artifact_id="snap-n3-1",
                    run_id=run_id,
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri=snap_uri,
                    content_sha256=snap_digest,
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer="test",
                    created_at=T0,
                ),
                organization_id=org_uuid,
            )
            await EvidenceRepository(write_session).record_evidence(
                Evidence(
                    evidence_id="ev-n3-1",
                    run_id=run_id,
                    task_id=task_id,
                    source_type="web_page",
                    source_uri="https://example.org/n3",
                    snapshot_artifact_id="snap-n3-1",
                    content_sha256=snap_digest,
                    locator=f"char:0-{len(snapshot_bytes)}",
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer_kind=ProducerKind.SYSTEM,
                    acquired_at=T0,
                ),
                organization_id=org_uuid,
            )
            persisted = await ArtifactRepository(write_session).create_artifact(
                final_report.artifact, organization_id=org_uuid
            )
            resolution = service._resolve_final_report_claims(
                persisted,
                final_report=final_report,
                run=run_obj,
                resolved_at=T0,
            )
            await ClaimSupportRecorder(ClaimSupportRepository(write_session)).record(
                resolution, organization_id=org_uuid
            )
            await write_session.commit()

        write_claim_ids = [c.claim_id for c in resolution.inventory.claims]
        expected_prose = f"{finding_1}\n\n{finding_2}"
        assert write_claim_ids == [
            f"char:0-{len(finding_1)}",
            f"char:{len(finding_1) + 2}-{len(expected_prose)}",
        ]

        # New session: read, delayed evaluation, and report export must all see the exact same claim spans
        async with factory() as read_session:
            artifacts_page = await RunReadService(read_session, ORG_A).artifacts(
                run_id, limit=20
            )
            report_views = [
                a for a in artifacts_page.items if a.type == "research_report"
            ]
            assert len(report_views) == 1
            art_view = report_views[0]
            assert art_view.report_status == "v2"
            assert art_view.report_view is not None
            assert art_view.report_view.inventory_version == "material-claim:1.0"
            assert art_view.report_view.display_text == expected_prose
            assert [c.claim_id for c in art_view.claims] == write_claim_ids
            assert all(
                c.status == "unsupported"
                and c.absent_evidence_reason == "not_attempted"
                and c.evidence_ids == []
                for c in art_view.claims
            )
            assert len(art_view.report_view.findings) == 2
            assert all(len(f.citations) == 1 for f in art_view.report_view.findings)

            # Delayed evaluation
            manifest_raw = json.dumps(
                {
                    "manifest_id": "n3-fx",
                    "entries": [
                        {
                            "claim_text": finding_1,
                            "status": "supported",
                            "quote": finding_1,
                            "evidence_sha256": snap_digest,
                            "explanation": "Matched.",
                        }
                    ],
                }
            )
            manifest = FixtureManifest.from_json(
                manifest_raw,
                hashlib.sha256(manifest_raw.encode("utf-8")).hexdigest(),
            )
            eval_svc = ClaimSupportEvaluationService(manifest=manifest, store=store)
            ctx = EvaluationContext(
                session=read_session,
                organization_id=org_uuid,
                run_id=run_id,
                task_id=task_id,
                artifact_id=final_report.artifact.artifact_id,
                claims=(),
                trigger="terminal",
                request_id="req-n3-1",
                completed_at=T0 + timedelta(seconds=10),
            )
            eval_results = await eval_svc.evaluate(ctx)
            await read_session.commit()
            assert eval_results[0].status.value == "passed"

            # Re-read after delayed evaluation: verdicts updated, citation links intact
            artifacts_after = await RunReadService(read_session, ORG_A).artifacts(
                run_id, limit=20
            )
            art_after = next(
                a for a in artifacts_after.items if a.type == "research_report"
            )
            assert [c.claim_id for c in art_after.claims] == write_claim_ids
            assert art_after.claims[0].status == "supported"
            assert art_after.claims[1].status == "unsupported"
            assert art_after.claims[1].absent_evidence_reason == "not_attempted"
            assert art_after.report_view is not None
            assert all(len(f.citations) == 1 for f in art_after.report_view.findings)

            # Report export / citations
            bound = await bind_run_citations(
                read_session,
                run_id=run_id,
                organization_id=org_uuid,
                artifact_id=final_report.artifact.artifact_id,
            )
            assert bound is not None
            assert [r.claim_id for r in bound.result.records] == [write_claim_ids[0]]
            assert write_claim_ids[1] in {g.claim_id for g in bound.result.gaps}
            assert (
                {r.claim_id for r in bound.result.records}
                | {g.claim_id for g in bound.result.gaps}
            ) == set(write_claim_ids)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_v2_research_report_fail_closed_and_historical_legacy_readable(
    tmp_path: Path,
) -> None:
    """N3: stripped/malformed/inconsistent/unknown markers and bad digests fail
    closed as unavailable across read, latest report, eval, and export, while
    unmarked historical legacy records remain readable under legacy projection."""
    from src.core.claims.research_report import (
        INVENTORY_VERSION_METADATA_KEY,
        REPORT_INVENTORY_VERSION,
        REPORT_VERSION_METADATA_KEY,
        canonical_json,
    )
    from src.core.claims.run_citations import bind_run_citations
    from src.core.contracts import (
        Artifact,
        ArtifactStatus,
        Attempt,
        AttemptStatus,
        EvaluationStatus,
        ProducerKind,
        Run,
        RunStatus,
        Task,
        TaskStatus,
        TrustClassification,
    )
    from src.core.evaluation.fixture_support import FixtureManifest
    from src.core.evaluation.registry import EvaluationContext
    from src.repositories.artifact_repository import ArtifactRepository
    from tests.helpers.v2_report_fixtures import (
        canonical_json_and_sha256,
        create_sqlite_test_db,
        make_v2_literature_review_payload,
        make_v2_report_pins,
    )

    engine, factory = await create_sqlite_test_db(_V2_REPORT_TABLES)

    try:
        org_uuid = uuid.UUID(ORG_A)
        pins_v2 = make_v2_report_pins()
        finding = "Vitamin D supplementation reduced fractures in older adults."
        valid_v2 = make_v2_literature_review_payload([finding])
        valid_v2_raw, valid_v2_digest = canonical_json_and_sha256(valid_v2)

        stripped_raw = canonical_json({"literature_review": {"findings": [finding]}})
        stripped_digest = hashlib.sha256(stripped_raw.encode("utf-8")).hexdigest()

        unknown_v_raw = canonical_json(
            {
                "literature_review": {
                    "report_version": "v99",
                    "inventory_version": REPORT_INVENTORY_VERSION,
                    "report_findings": [],
                }
            }
        )
        unknown_v_digest = hashlib.sha256(unknown_v_raw.encode("utf-8")).hexdigest()

        legacy_payload = {
            "summary": "Historical legacy report summary remains readable.",
            "verification": {
                "literature_review": {
                    "passed": True,
                    "internal_note": "should be redacted",
                }
            },
        }
        legacy_raw = canonical_json(legacy_payload)
        legacy_digest = hashlib.sha256(legacy_raw.encode("utf-8")).hexdigest()

        bad_json_raw = "{malformed-bytes"
        bad_json_digest = hashlib.sha256(bad_json_raw.encode("utf-8")).hexdigest()
        array_raw = '["not", "an", "object"]'
        array_digest = hashlib.sha256(array_raw.encode("utf-8")).hexdigest()
        null_raw = "null"
        null_digest = hashlib.sha256(null_raw.encode("utf-8")).hexdigest()

        cases = [
            (
                "run-v2-ok",
                pins_v2,
                valid_v2_raw,
                valid_v2_digest,
                {
                    REPORT_VERSION_METADATA_KEY: "v2",
                    INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
                },
                "v2",
                None,
            ),
            (
                "run-v2-no-snapshot",
                None,
                valid_v2_raw,
                valid_v2_digest,
                {
                    REPORT_VERSION_METADATA_KEY: "v2",
                    INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
                },
                "unavailable",
                "missing_pinned_version",
            ),
            (
                "run-stripped-pin",
                pins_v2,
                stripped_raw,
                stripped_digest,
                {},
                "unavailable",
                "missing_expected_version_marker",
            ),
            (
                "run-bad-digest",
                pins_v2,
                valid_v2_raw,
                "0" * 64,
                {
                    REPORT_VERSION_METADATA_KEY: "v2",
                    INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
                },
                "unavailable",
                "digest_mismatch",
            ),
            (
                "run-unknown-ver",
                None,
                unknown_v_raw,
                unknown_v_digest,
                {
                    REPORT_VERSION_METADATA_KEY: "v99",
                    INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
                },
                "unavailable",
                "unknown_report_version",
            ),
            (
                "run-mismatch-meta",
                pins_v2,
                valid_v2_raw,
                valid_v2_digest,
                {
                    REPORT_VERSION_METADATA_KEY: "v2",
                    INVENTORY_VERSION_METADATA_KEY: "material-claim:9.9",
                },
                "unavailable",
                "inconsistent_version_markers",
            ),
            (
                "run-legacy-bad-json",
                None,
                bad_json_raw,
                bad_json_digest,
                {},
                "unavailable",
                "invalid_json",
            ),
            (
                "run-legacy-array",
                None,
                array_raw,
                array_digest,
                {},
                "unavailable",
                "malformed_report",
            ),
            (
                "run-legacy-null",
                None,
                null_raw,
                null_digest,
                {},
                "unavailable",
                "malformed_report",
            ),
            (
                "run-legacy-ok",
                None,
                legacy_raw,
                legacy_digest,
                {},
                "legacy",
                None,
            ),
        ]

        async with factory() as sess:
            for rid, pin_obj, raw, dig, extra_meta, _, _ in cases:
                sess.add(
                    AgentRun(
                        run_id=rid,
                        tenant_id=ORG_A,
                        organization_id=org_uuid,
                        workflow_definition_id="literature_review",
                        workflow_definition_version="1.0.0",
                        routing_policy_id="default",
                        routing_policy_version="1.0.0",
                        idempotency_key=f"idem-{rid}",
                        requested_by="user-n3",
                        status="succeeded",
                        created_at=T0,
                        updated_at=T0,
                        started_at=T0,
                        completed_at=T0,
                    )
                )
                if pin_obj is not None:
                    sess.add(
                        AgentRunConfigSnapshot(
                            config_snapshot_id=f"cfg-{rid}",
                            run_id=rid,
                            tenant_id=ORG_A,
                            organization_id=org_uuid,
                            authority_id="direct_execution",
                            authority_version="1.0",
                            workflow_definition_id="literature_review",
                            workflow_definition_version="1.0.0",
                            routing_policy_id="default",
                            routing_policy_version="1.0.0",
                            configuration={"research_report_version": "v2"},
                            pinned_versions=pin_obj.model_dump(mode="json"),
                            content_sha256="e" * 64,
                            created_at=T0,
                        )
                    )
                await sess.flush()
                await ArtifactRepository(sess).create_artifact(
                    Artifact(
                        artifact_id=f"art-{rid}",
                        run_id=rid,
                        kind="research_report",
                        media_type="application/json",
                        storage_uri=f"inline://art-{rid}",
                        content_sha256=dig,
                        status=ArtifactStatus.FINAL,
                        trust=TrustClassification.DERIVED_UNTRUSTED,
                        producer="direct_execution_service",
                        producer_kind=ProducerKind.SYSTEM,
                        created_at=T0,
                        metadata={"content": raw, **extra_meta},
                    ),
                    organization_id=org_uuid,
                )
            await sess.commit()

        store = FilesystemSnapshotStore(root=tmp_path)
        manifest_raw = json.dumps({"manifest_id": "empty", "entries": []})
        manifest = FixtureManifest.from_json(
            manifest_raw, hashlib.sha256(manifest_raw.encode("utf-8")).hexdigest()
        )
        eval_svc = ClaimSupportEvaluationService(manifest=manifest, store=store)

        async with factory() as sess:
            reader = RunReadService(sess, ORG_A)
            for rid, _, _, _, _, exp_status, exp_reason in cases:
                page = await reader.artifacts(rid, limit=10)
                assert len(page.items) == 1
                item = page.items[0]
                assert item.report_status == exp_status
                assert item.report_unavailable_reason == exp_reason
                if exp_status == "unavailable":
                    assert item.content is None
                    assert item.claims == []
                    assert item.evidence_ids == []
                    assert item.report_view is None
                    assert await reader.latest_research_report(rid) is None
                    assert (
                        await bind_run_citations(
                            sess,
                            run_id=rid,
                            organization_id=org_uuid,
                            artifact_id=f"art-{rid}",
                        )
                        is None
                    )
                    res = await eval_svc.evaluate(
                        EvaluationContext(
                            session=sess,
                            organization_id=org_uuid,
                            run_id=rid,
                            task_id="task-1",
                            artifact_id=f"art-{rid}",
                            claims=(),
                            trigger="terminal",
                            request_id=f"req-{rid}",
                            completed_at=T0,
                        )
                    )
                    assert res[0].status is EvaluationStatus.FAILED
                    assert res[0].error_code == "final_report_unverifiable"
                elif exp_status == "v2":
                    assert item.report_view is not None
                    assert len(item.report_view.findings) == 1
                else:
                    assert item.content_projection == "public"
                    assert item.report_view is None
                    assert isinstance(item.content, dict)
                    assert "internal_note" not in str(item.content)

        # Also verify legacy write with report_version='v1' stays byte-for-byte unchanged
        svc = DirectExecutionService(session_factory=factory)
        run_leg = Run(
            run_id="run-v1-bytes",
            tenant_id=ORG_A,
            workflow_definition_id="literature_review",
            workflow_definition_version="1.0.0",
            routing_policy_id="default",
            routing_policy_version="1.0.0",
            idempotency_key="idem-v1-bytes",
            requested_by="user-n3",
            status=RunStatus.SUCCEEDED,
            created_at=T0,
            updated_at=T0,
            started_at=T0,
            completed_at=T0,
        )
        task_leg = Task(
            task_id="task-v1-bytes",
            run_id="run-v1-bytes",
            task_key="literature_review",
            task_type="literature_review",
            objective="v1 check",
            idempotency_key="idem-task-v1-bytes",
            status=TaskStatus.SUCCEEDED,
            created_at=T0,
            updated_at=T0,
            started_at=T0,
            completed_at=T0,
        )
        attempt_leg = Attempt(
            attempt_id="att-v1-bytes",
            task_id="task-v1-bytes",
            ordinal=1,
            idempotency_key="idem-att-v1-bytes",
            status=AttemptStatus.SUCCEEDED,
            created_at=T0,
            updated_at=T0,
            started_at=T0,
            completed_at=T0,
        )
        v1_out = {"literature_review": {"findings": ["Legacy finding text."]}}
        built_v1 = svc._build_final_report(
            ExecutionStatus(
                execution_id="run-v1-bytes",
                project_id="proj-v1",
                status="completed",
                final_output=v1_out,
                report_version="v1",
            ),
            run=run_leg,
            task=task_leg,
            attempt=attempt_leg,
            occurred_at=T0,
        )
        assert built_v1.text == canonical_json(v1_out)
        assert REPORT_VERSION_METADATA_KEY not in built_v1.artifact.metadata
        assert INVENTORY_VERSION_METADATA_KEY not in built_v1.artifact.metadata
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_v2_research_report_retry_and_recovery_without_duplicates() -> None:
    """N3: retrying terminal transition commit on a v2 report is idempotent and
    leaves exactly one claim-support row per material claim."""
    from sqlalchemy import select

    from src.api.services.direct_execution_service import (
        DirectExecutionService,
        DurableWriteOutcome,
        ExecutionStatus,
        _DurableTransition,
    )
    from src.core.claims.research_report import (
        RESEARCH_REPORT_V2_VERSION,
        build_worker_report_findings,
    )
    from src.core.contracts import (
        Attempt,
        AttemptStatus,
        Run,
        RunStatus,
        Task,
        TaskStatus,
    )
    from src.models.db.run_event import AgentRunEventOutbox
    from tests.helpers.v2_report_fixtures import (
        create_sqlite_test_db,
        make_v2_report_pins,
    )

    engine, factory = await create_sqlite_test_db(
        [
            AgentRun.__table__,
            AgentRunTask.__table__,
            AgentTaskAttempt.__table__,
            AgentArtifact.__table__,
            AgentClaimSupport.__table__,
            AgentRunConfigSnapshot.__table__,
            AgentRunEvent.__table__,
            AgentRunEventOutbox.__table__,
        ]
    )

    try:
        org_uuid = uuid.UUID(ORG_A)
        run_id = "run-n3-retry"
        task_id = "task-n3-retry"
        attempt_id = "att-n3-retry"
        finding = 'Retry "Gamma" preserved all material claims without duplicates.'

        pins = make_v2_report_pins()
        async with factory() as sess:
            sess.add(
                AgentRun(
                    run_id=run_id,
                    tenant_id=ORG_A,
                    organization_id=org_uuid,
                    workflow_definition_id="literature_review",
                    workflow_definition_version="1.0.0",
                    routing_policy_id="default",
                    routing_policy_version="1.0.0",
                    idempotency_key="idem-n3-retry",
                    requested_by="user-n3",
                    status="running",
                    created_at=T0,
                    updated_at=T0,
                    started_at=T0,
                )
            )
            sess.add(
                AgentRunTask(
                    task_id=task_id,
                    run_id=run_id,
                    organization_id=org_uuid,
                    task_key="literature_review",
                    task_type="literature_review",
                    objective="Retry test",
                    idempotency_key="idem-task-n3-retry",
                    dependency_ids=[],
                    status="running",
                    created_at=T0,
                    updated_at=T0,
                    started_at=T0,
                )
            )
            sess.add(
                AgentTaskAttempt(
                    attempt_id=attempt_id,
                    task_id=task_id,
                    run_id=run_id,
                    organization_id=org_uuid,
                    ordinal=1,
                    idempotency_key="idem-att-n3-retry",
                    status="running",
                    created_at=T0,
                    updated_at=T0,
                    started_at=T0,
                )
            )
            sess.add(
                AgentRunConfigSnapshot(
                    config_snapshot_id="cfg-n3-retry",
                    run_id=run_id,
                    tenant_id=ORG_A,
                    organization_id=org_uuid,
                    authority_id="direct_execution",
                    authority_version="1.0",
                    workflow_definition_id="literature_review",
                    workflow_definition_version="1.0.0",
                    routing_policy_id="default",
                    routing_policy_version="1.0.0",
                    configuration={"research_report_version": "v2"},
                    pinned_versions=pins.model_dump(mode="json"),
                    content_sha256="f" * 64,
                    created_at=T0,
                )
            )
            await sess.commit()

        final_output = {
            "literature_review": {
                "report_version": RESEARCH_REPORT_V2_VERSION,
                "findings": [finding],
                "report_findings": build_worker_report_findings(
                    [
                        {
                            "finding": finding,
                            "refs": [],
                            "evidence_ids": [],
                            "passage_tokens": [],
                            "passage_bindings": [],
                            "unresolved_refs": [],
                        }
                    ]
                ),
            }
        }
        run_obj = Run(
            run_id=run_id,
            tenant_id=ORG_A,
            workflow_definition_id="literature_review",
            workflow_definition_version="1.0.0",
            routing_policy_id="default",
            routing_policy_version="1.0.0",
            idempotency_key="idem-n3-retry",
            requested_by="user-n3",
            status=RunStatus.SUCCEEDED,
            created_at=T0,
            updated_at=T0 + timedelta(seconds=1),
            started_at=T0,
            completed_at=T0 + timedelta(seconds=1),
        )
        task_obj = Task(
            task_id=task_id,
            run_id=run_id,
            task_key="literature_review",
            task_type="literature_review",
            objective="Retry test",
            idempotency_key="idem-task-n3-retry",
            status=TaskStatus.SUCCEEDED,
            created_at=T0,
            updated_at=T0 + timedelta(seconds=1),
            started_at=T0,
            completed_at=T0 + timedelta(seconds=1),
        )
        attempt_obj = Attempt(
            attempt_id=attempt_id,
            task_id=task_id,
            ordinal=1,
            idempotency_key="idem-att-n3-retry",
            status=AttemptStatus.SUCCEEDED,
            created_at=T0,
            updated_at=T0 + timedelta(seconds=1),
            started_at=T0,
            completed_at=T0 + timedelta(seconds=1),
        )
        svc = DirectExecutionService(session_factory=factory)
        final_report = svc._build_final_report(
            ExecutionStatus(
                execution_id=run_id,
                project_id="proj-retry",
                status="completed",
                final_output=final_output,
                report_version="v2",
                pinned_versions=pins,
            ),
            run=run_obj,
            task=task_obj,
            attempt=attempt_obj,
            occurred_at=T0 + timedelta(seconds=1),
        )
        transition = _DurableTransition(
            run=run_obj,
            task=task_obj,
            attempt=attempt_obj,
            event_type="run.completed",
            payload={"status": "succeeded"},
            occurred_at=T0 + timedelta(seconds=1),
            event_id=svc._transition_event_id(
                run=run_obj,
                task=task_obj,
                attempt=attempt_obj,
                event_type="run.completed",
            ),
            final_report=final_report,
        )

        # First commit succeeds; simulated retry/recovery commit is a clean no-op
        assert await svc._commit_transition(transition) is DurableWriteOutcome.RECORDED
        assert await svc._commit_transition(transition) is DurableWriteOutcome.RECORDED

        async with factory() as sess:
            rows = (
                (
                    await sess.execute(
                        select(AgentClaimSupport).where(
                            AgentClaimSupport.run_id == run_id
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(rows) == 1
            assert rows[0].claim_id == f"char:0-{len(finding)}"
            assert rows[0].claim_text == finding
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_terminal_outcome_codes_map_known_causes_and_redact_unknowns(
    seeded,
) -> None:
    client, factory = seeded
    leak = "OperationalError: SELECT * FROM secrets WHERE key='sk-leak-999'"
    cases: list[
        tuple[str, str, str | None, str | None, dict[str, Any] | None, str | None]
    ] = [
        (
            "run-ok",
            "succeeded",
            None,
            "run.succeeded",
            {"status": "succeeded"},
            "COMPLETED",
        ),
        (
            "run-cancel",
            "cancelled",
            "Execution cancelled by request",
            "run.cancelled",
            {},
            "CANCELLED",
        ),
        ("run-active", "running", None, None, None, None),
        (
            "run-missing-cfg",
            "failed",
            "execution failed",
            "run.failed",
            {"failure_code": "PLAN_PROVIDER_UNAVAILABLE"},
            "MISSING_CONFIGURATION",
        ),
        (
            "run-no-evidence",
            "failed",
            "worker outcomes did not satisfy the plan",
            "run.failed",
            {
                "failure_code": "WORKER_FAILED",
                "failures": [
                    {
                        "worker_id": "w1",
                        "status": "failed",
                        "code": "INSUFFICIENT_EVIDENCE",
                    }
                ],
            },
            "INSUFFICIENT_EVIDENCE",
        ),
        (
            "run-ungrounded",
            "failed",
            "worker outcomes did not satisfy the plan",
            "run.failed",
            {
                "failure_code": "WORKER_FAILED",
                "failures": [
                    {
                        "worker_id": "w1",
                        "status": "failed",
                        "code": "NO_GROUNDED_FINDING",
                    }
                ],
            },
            "UNGROUNDED_ANSWER",
        ),
        (
            "run-timeout",
            "failed",
            "worker outcomes did not satisfy the plan",
            "run.failed",
            {"failure_code": "WORKER_TIMEOUT"},
            "TIMEOUT",
        ),
        (
            "run-budget",
            "failed",
            "budget cap reached",
            "run.budget_exceeded",
            {"failure_code": "DAILY_SPEND_CAP_EXCEEDED"},
            "BUDGET_EXCEEDED",
        ),
        (
            "run-unknown-raw",
            "failed",
            leak,
            "run.failed",
            {"error": leak, "reason": leak},
            "EXECUTION_FAILED",
        ),
    ]

    async with factory() as db:
        for idx, (run_id, status, reason, event_type, payload, _expected) in enumerate(
            cases
        ):
            await _seed_run(db, ORG_A, run_id, minutes=idx, status=status)
            run = await db.get(AgentRun, await _run_pk(db, run_id))
            assert run is not None
            run.status_reason = reason
            if event_type is not None:
                db.add(
                    AgentRunEvent(
                        event_id=f"{run_id}-terminal-evt",
                        run_id=run_id,
                        organization_id=uuid.UUID(ORG_A),
                        aggregate_type="run",
                        aggregate_id=run_id,
                        sequence=1,
                        event_type=event_type,
                        event_type_version="1",
                        occurred_at=T0 + timedelta(minutes=idx),
                        producer="direct_execution_service",
                        deduplication_key=f"{run_id}-terminal",
                        payload=payload or {},
                    )
                )
        await db.commit()

    list_resp = await client.get("/api/v1/runs", headers=_as(ORG_A))
    assert list_resp.status_code == 200
    assert "sk-leak-999" not in list_resp.text
    list_by_id = {item["run_id"]: item for item in list_resp.json()["items"]}

    for run_id, _status, _reason, _event_type, _payload, expected_code in cases:
        detail_resp = await client.get(f"/api/v1/runs/{run_id}", headers=_as(ORG_A))
        assert detail_resp.status_code == 200
        assert "sk-leak-999" not in detail_resp.text
        detail = detail_resp.json()
        assert detail["terminal_outcome_code"] == expected_code
        assert list_by_id[run_id]["terminal_outcome_code"] == expected_code


@pytest.mark.asyncio
async def test_run_detail_cost_summary_distinguishes_states_lifetime_and_tenant_only_on_detail(
    seeded,
) -> None:
    from decimal import Decimal

    client, factory = seeded
    org_a_uuid = uuid.UUID(ORG_A)
    org_b_uuid = uuid.UUID(ORG_B)
    day_1 = datetime(2026, 12, 29, 23, 55, tzinfo=UTC)
    day_2 = datetime(2026, 12, 30, 0, 5, tzinfo=UTC)

    async with factory() as db:
        for idx, run_id in enumerate(
            (
                "cost-absent",
                "cost-released-only",
                "cost-true-zero",
                "cost-known-multiday",
                "cost-pending",
                "cost-unknown",
            )
        ):
            await _seed_run(db, ORG_A, run_id, minutes=idx, status="succeeded")

        db.add_all(
            [
                ModelCallReservation(
                    organization_id=org_a_uuid,
                    call_id="c-rel-1",
                    owner_kind="research_run",
                    owner_id="cost-released-only",
                    price_digest=DIGEST,
                    reserved_tokens=500,
                    reserved_cost_usd=Decimal("0.05000000"),
                    dispatch_state="reserved",
                    settlement_state="released_unsent",
                    created_at=day_2,
                    settled_at=day_2,
                ),
                ModelCallReservation(
                    organization_id=org_a_uuid,
                    call_id="c-zero-1",
                    owner_kind="research_run",
                    owner_id="cost-true-zero",
                    price_digest=DIGEST,
                    reserved_tokens=100,
                    reserved_cost_usd=Decimal("0.00000000"),
                    dispatch_state="may_have_sent",
                    settlement_state="settled_known",
                    actual_tokens=42,
                    actual_cost_usd=Decimal("0.00000000"),
                    created_at=day_2,
                    settled_at=day_2,
                ),
                # Two settled calls across a UTC day boundary + a foreign-tenant row
                # with the same owner_id that must never leak into ORG_A's summary.
                ModelCallReservation(
                    organization_id=org_a_uuid,
                    call_id="c-multi-1",
                    owner_kind="research_run",
                    owner_id="cost-known-multiday",
                    price_digest=DIGEST,
                    reserved_tokens=1000,
                    reserved_cost_usd=Decimal("0.10000000"),
                    dispatch_state="may_have_sent",
                    settlement_state="settled_known",
                    actual_tokens=300,
                    actual_cost_usd=Decimal("0.00123456"),
                    created_at=day_1,
                    settled_at=day_1,
                ),
                ModelCallReservation(
                    organization_id=org_a_uuid,
                    call_id="c-multi-2",
                    owner_kind="research_run",
                    owner_id="cost-known-multiday",
                    price_digest=DIGEST,
                    reserved_tokens=1000,
                    reserved_cost_usd=Decimal("0.10000000"),
                    dispatch_state="may_have_sent",
                    settlement_state="settled_known",
                    actual_tokens=450,
                    actual_cost_usd=Decimal("0.00234567"),
                    created_at=day_2,
                    settled_at=day_2,
                ),
                ModelCallReservation(
                    organization_id=org_b_uuid,
                    call_id="c-foreign-1",
                    owner_kind="research_run",
                    owner_id="cost-known-multiday",
                    price_digest=DIGEST,
                    reserved_tokens=9999,
                    reserved_cost_usd=Decimal("9.99000000"),
                    dispatch_state="may_have_sent",
                    settlement_state="settled_known",
                    actual_tokens=9999,
                    actual_cost_usd=Decimal("9.99000000"),
                    created_at=day_2,
                    settled_at=day_2,
                ),
                ModelCallReservation(
                    organization_id=org_a_uuid,
                    call_id="c-pend-1",
                    owner_kind="research_run",
                    owner_id="cost-pending",
                    price_digest=DIGEST,
                    reserved_tokens=500,
                    reserved_cost_usd=Decimal("0.05000000"),
                    dispatch_state="may_have_sent",
                    settlement_state="settled_known",
                    actual_tokens=100,
                    actual_cost_usd=Decimal("0.01000000"),
                    created_at=day_2,
                    settled_at=day_2,
                ),
                ModelCallReservation(
                    organization_id=org_a_uuid,
                    call_id="c-pend-2",
                    owner_kind="research_run",
                    owner_id="cost-pending",
                    price_digest=DIGEST,
                    reserved_tokens=600,
                    reserved_cost_usd=Decimal("0.06000000"),
                    dispatch_state="may_have_sent",
                    settlement_state="open",
                    created_at=day_2,
                ),
                ModelCallReservation(
                    organization_id=org_a_uuid,
                    call_id="c-unk-1",
                    owner_kind="research_run",
                    owner_id="cost-unknown",
                    price_digest=DIGEST,
                    reserved_tokens=500,
                    reserved_cost_usd=Decimal("0.05000000"),
                    dispatch_state="may_have_sent",
                    settlement_state="settled_known",
                    actual_tokens=100,
                    actual_cost_usd=Decimal("0.01000000"),
                    created_at=day_2,
                    settled_at=day_2,
                ),
                ModelCallReservation(
                    organization_id=org_a_uuid,
                    call_id="c-unk-2",
                    owner_kind="research_run",
                    owner_id="cost-unknown",
                    price_digest=DIGEST,
                    reserved_tokens=700,
                    reserved_cost_usd=Decimal("0.07000000"),
                    dispatch_state="may_have_sent",
                    settlement_state="settled_unknown",
                    created_at=day_2,
                    settled_at=day_2,
                ),
            ]
        )
        await db.commit()

    # List reads must NOT expose cost_summary (detail reads only).
    list_items = (await client.get("/api/v1/runs", headers=_as(ORG_A))).json()["items"]
    assert list_items
    for item in list_items:
        assert "cost_summary" not in item

    absent = (await client.get("/api/v1/runs/cost-absent", headers=_as(ORG_A))).json()[
        "cost_summary"
    ]
    assert absent["status"] == "absent"
    assert absent["total_cost_usd"] is None
    assert absent["total_calls"] == 0

    released = (
        await client.get("/api/v1/runs/cost-released-only", headers=_as(ORG_A))
    ).json()["cost_summary"]
    assert released["status"] == "absent"
    assert released["total_cost_usd"] is None
    assert released["released_unsent_calls"] == 1
    assert released["total_calls"] == 1

    zero = (await client.get("/api/v1/runs/cost-true-zero", headers=_as(ORG_A))).json()[
        "cost_summary"
    ]
    assert zero["status"] == "known"
    assert zero["total_cost_usd"] == "0.00000000"
    assert zero["known_calls"] == 1

    known = (
        await client.get("/api/v1/runs/cost-known-multiday", headers=_as(ORG_A))
    ).json()["cost_summary"]
    assert known["status"] == "known"
    assert known["total_cost_usd"] == "0.00358023"
    assert known["settled_known_cost_usd"] == "0.00358023"
    assert known["settled_known_tokens"] == 750
    assert known["known_calls"] == 2

    pending = (
        await client.get("/api/v1/runs/cost-pending", headers=_as(ORG_A))
    ).json()["cost_summary"]
    assert pending["status"] == "pending"
    assert pending["total_cost_usd"] is None
    assert pending["open_calls"] == 1
    assert pending["open_reserved_cost_usd"] == "0.06000000"

    unknown = (
        await client.get("/api/v1/runs/cost-unknown", headers=_as(ORG_A))
    ).json()["cost_summary"]
    assert unknown["status"] == "unknown"
    assert unknown["total_cost_usd"] is None
    assert unknown["unknown_calls"] == 1
    assert unknown["settled_unknown_reserved_cost_usd"] == "0.07000000"


@pytest.mark.asyncio
async def test_run_read_exposes_explicit_evaluation_delivery_state(seeded) -> None:
    client, factory = seeded
    org_a_uuid = uuid.UUID(ORG_A)
    org_b_uuid = uuid.UUID(ORG_B)

    async with factory() as db:
        for idx, run_id in enumerate(
            (
                "eval-disabled",
                "eval-queued",
                "eval-in-flight",
                "eval-retryable-failed",
                "eval-retryable-above-default",
                "eval-completed",
                "eval-failed",
                "eval-failed-custom-limit",
            )
        ):
            await _seed_run(
                db, ORG_A, run_id, minutes=idx, status="succeeded", events=1
            )

        # Foreign-tenant outbox row on eval-disabled must not leak into ORG_A.
        db.add(
            AgentRunEventOutbox(
                event_id="eval-disabled-event-1",
                run_id="eval-disabled",
                organization_id=org_b_uuid,
                destination="evaluation",
                idempotency_key="foreign-eval-disabled",
                payload={},
                status="pending",
            )
        )
        for run_id, outbox_status, attempts, last_error, delivered_at in (
            ("eval-queued", "pending", 0, None, None),
            ("eval-in-flight", "in_flight", 1, None, None),
            (
                "eval-retryable-failed",
                "failed",
                1,
                "handler raised TimeoutError",
                None,
            ),
            (
                "eval-retryable-above-default",
                "failed",
                10,
                "handler raised TimeoutError",
                None,
            ),
            ("eval-completed", "delivered", 1, None, T0),
            (
                "eval-failed",
                "failed",
                10,
                "dead-lettered after 10 attempts (max_attempts=10): handler raised TimeoutError",
                None,
            ),
            (
                "eval-failed-custom-limit",
                "failed",
                2,
                "dead-lettered after 2 attempts (max_attempts=2): handler raised TimeoutError",
                None,
            ),
        ):
            db.add(
                AgentRunEventOutbox(
                    event_id=f"{run_id}-event-1",
                    run_id=run_id,
                    organization_id=org_a_uuid,
                    destination="evaluation",
                    idempotency_key=f"idem-{run_id}",
                    payload={},
                    status=outbox_status,
                    attempts=attempts,
                    last_error=last_error,
                    delivered_at=delivered_at,
                )
            )
        await db.commit()

    expected = {
        "eval-disabled": "disabled",
        "eval-queued": "queued",
        "eval-in-flight": "queued",
        "eval-retryable-failed": "queued",
        "eval-retryable-above-default": "queued",
        "eval-completed": "completed",
        "eval-failed": "failed",
        "eval-failed-custom-limit": "failed",
    }
    for run_id, state in expected.items():
        detail_resp = await client.get(f"/api/v1/runs/{run_id}", headers=_as(ORG_A))
        evals_resp = await client.get(
            f"/api/v1/runs/{run_id}/evaluations", headers=_as(ORG_A)
        )
        detail = detail_resp.json()
        evals = evals_resp.json()
        assert detail["evaluation_delivery_state"] == state, run_id
        assert evals["evaluation_delivery_state"] == state, run_id
        for body in (detail_resp.text, evals_resp.text):
            assert "TimeoutError" not in body
            assert "dead-lettered" not in body


@pytest.mark.asyncio
async def test_run_read_tracks_outbox_relay_retries_then_dead_letter_with_custom_limit(
    seeded,
) -> None:
    """Real OutboxRelay retryable failures stay queued; exhausting a custom
    max_attempts limit dead-letters the row and flips both endpoints to failed
    without exposing private error text.
    """
    from sqlalchemy import select, update

    from src.api.services.event_publisher import EventPublisher
    from src.api.services.outbox_relay import OutboxRelay

    client, factory = seeded
    org_a_uuid = uuid.UUID(ORG_A)
    run_id = "eval-relay-custom-limit"

    async with factory() as db:
        await _seed_run(db, ORG_A, run_id, minutes=0, status="succeeded", events=1)
        db.add(
            AgentRunEventOutbox(
                event_id=f"{run_id}-event-1",
                run_id=run_id,
                organization_id=org_a_uuid,
                destination="evaluation",
                idempotency_key=f"idem-{run_id}",
                payload={},
                status="pending",
                available_at=T0,
            )
        )
        await db.commit()

    async def _failing_evaluation_handler(_row: AgentRunEventOutbox) -> bool:
        raise TimeoutError("private-relay-secret-detail")

    relay = OutboxRelay(
        session_factory=factory,
        event_publisher=EventPublisher(),
        max_attempts=2,
        destinations=frozenset({"evaluation"}),
        handlers={"evaluation": _failing_evaluation_handler},
    )

    # Attempt 1 fails -> status='failed' with backoff, still retryable -> queued.
    await relay.run_once()
    async with factory() as db:
        row = (
            await db.execute(
                select(AgentRunEventOutbox).where(
                    AgentRunEventOutbox.run_id == run_id,
                    AgentRunEventOutbox.destination == "evaluation",
                )
            )
        ).scalar_one()
        assert row.status == "failed"
        assert row.attempts == 1
        assert row.last_error == "handler raised TimeoutError"

    detail_retry = await client.get(f"/api/v1/runs/{run_id}", headers=_as(ORG_A))
    evals_retry = await client.get(
        f"/api/v1/runs/{run_id}/evaluations", headers=_as(ORG_A)
    )
    assert detail_retry.json()["evaluation_delivery_state"] == "queued"
    assert evals_retry.json()["evaluation_delivery_state"] == "queued"
    for body in (detail_retry.text, evals_retry.text):
        assert "private-relay-secret-detail" not in body
        assert "TimeoutError" not in body
        assert "dead-lettered" not in body

    # Expire backoff and run attempt 2 -> custom max_attempts=2 exhausted -> failed.
    async with factory() as db:
        await db.execute(
            update(AgentRunEventOutbox)
            .where(
                AgentRunEventOutbox.run_id == run_id,
                AgentRunEventOutbox.destination == "evaluation",
            )
            .values(available_at=T0)
        )
        await db.commit()

    await relay.run_once()
    async with factory() as db:
        row = (
            await db.execute(
                select(AgentRunEventOutbox).where(
                    AgentRunEventOutbox.run_id == run_id,
                    AgentRunEventOutbox.destination == "evaluation",
                )
            )
        ).scalar_one()
        assert row.status == "failed"
        assert row.attempts == 2
        assert (row.last_error or "").startswith("dead-lettered after 2 attempts")

    detail_dead = await client.get(f"/api/v1/runs/{run_id}", headers=_as(ORG_A))
    evals_dead = await client.get(
        f"/api/v1/runs/{run_id}/evaluations", headers=_as(ORG_A)
    )
    assert detail_dead.json()["evaluation_delivery_state"] == "failed"
    assert evals_dead.json()["evaluation_delivery_state"] == "failed"
    for body in (detail_dead.text, evals_dead.text):
        assert "private-relay-secret-detail" not in body
        assert "TimeoutError" not in body
        assert "dead-lettered" not in body


@pytest.mark.asyncio
async def test_run_read_keeps_unmarked_failure_queued_for_high_custom_relay_limit(
    seeded,
) -> None:
    """A custom relay with max_attempts=12 emits an unmarked retryable failure
    at attempt 10; the reader must keep it queued until the relay persists the
    dead-letter marker at attempt 12.
    """
    from sqlalchemy import select, update

    from src.api.services.event_publisher import EventPublisher
    from src.api.services.outbox_relay import OutboxRelay

    client, factory = seeded
    org_a_uuid = uuid.UUID(ORG_A)
    run_id = "eval-relay-high-custom-limit"

    async with factory() as db:
        await _seed_run(db, ORG_A, run_id, minutes=0, status="succeeded", events=1)
        db.add(
            AgentRunEventOutbox(
                event_id=f"{run_id}-event-1",
                run_id=run_id,
                organization_id=org_a_uuid,
                destination="evaluation",
                idempotency_key=f"idem-{run_id}",
                payload={},
                status="failed",
                attempts=9,
                available_at=T0,
                last_error="handler raised TimeoutError",
            )
        )
        await db.commit()

    async def _failing_evaluation_handler(_row: AgentRunEventOutbox) -> bool:
        raise TimeoutError("private-high-limit-secret")

    relay = OutboxRelay(
        session_factory=factory,
        event_publisher=EventPublisher(),
        max_attempts=12,
        destinations=frozenset({"evaluation"}),
        handlers={"evaluation": _failing_evaluation_handler},
    )

    # Attempt 10 fails under max_attempts=12 -> unmarked retryable failure -> queued.
    await relay.run_once()
    async with factory() as db:
        row = (
            await db.execute(
                select(AgentRunEventOutbox).where(
                    AgentRunEventOutbox.run_id == run_id,
                    AgentRunEventOutbox.destination == "evaluation",
                )
            )
        ).scalar_one()
        assert row.status == "failed"
        assert row.attempts == 10
        assert row.last_error == "handler raised TimeoutError"

    detail_10 = await client.get(f"/api/v1/runs/{run_id}", headers=_as(ORG_A))
    evals_10 = await client.get(
        f"/api/v1/runs/{run_id}/evaluations", headers=_as(ORG_A)
    )
    assert detail_10.json()["evaluation_delivery_state"] == "queued"
    assert evals_10.json()["evaluation_delivery_state"] == "queued"
    for body in (detail_10.text, evals_10.text):
        assert "private-high-limit-secret" not in body
        assert "TimeoutError" not in body
        assert "dead-lettered" not in body

    # Attempts 11 (still queued) and 12 (dead-lettered -> failed).
    for expected_state in ("queued", "failed"):
        async with factory() as db:
            await db.execute(
                update(AgentRunEventOutbox)
                .where(
                    AgentRunEventOutbox.run_id == run_id,
                    AgentRunEventOutbox.destination == "evaluation",
                )
                .values(available_at=T0)
            )
            await db.commit()
        await relay.run_once()
        detail = await client.get(f"/api/v1/runs/{run_id}", headers=_as(ORG_A))
        evals = await client.get(
            f"/api/v1/runs/{run_id}/evaluations", headers=_as(ORG_A)
        )
        assert detail.json()["evaluation_delivery_state"] == expected_state
        assert evals.json()["evaluation_delivery_state"] == expected_state
        for body in (detail.text, evals.text):
            assert "private-high-limit-secret" not in body
            assert "TimeoutError" not in body
            assert "dead-lettered" not in body

    async with factory() as db:
        row = (
            await db.execute(
                select(AgentRunEventOutbox).where(
                    AgentRunEventOutbox.run_id == run_id,
                    AgentRunEventOutbox.destination == "evaluation",
                )
            )
        ).scalar_one()
        assert row.attempts == 12
        assert (row.last_error or "").startswith(
            "dead-lettered after 12 attempts (max_attempts=12):"
        )


@pytest.mark.asyncio
async def test_evaluations_read_delivery_before_results_prevents_stale_completion_race(
    seeded,
) -> None:
    """Commit between canonical evaluation read and delivery read must never report
    ``completed`` alongside stale empty evaluation/claim rows under READ COMMITTED.
    """
    from sqlalchemy import update

    _client, factory = seeded
    org_a_uuid = uuid.UUID(ORG_A)
    run_id = "eval-race-commit-between-reads"

    async with factory() as db:
        await _seed_run(db, ORG_A, run_id, minutes=0, status="succeeded", events=1)
        db.add(
            AgentRunEventOutbox(
                event_id=f"{run_id}-event-1",
                run_id=run_id,
                organization_id=org_a_uuid,
                destination="evaluation",
                idempotency_key=f"idem-{run_id}",
                payload={},
                status="in_flight",
            )
        )
        # Also seed a run with canonical results but no outbox row (legacy/direct eval)
        # to verify disabled/completed fallback semantics are preserved.
        await _seed_run(
            db,
            ORG_A,
            "eval-no-outbox-with-result",
            minutes=1,
            status="succeeded",
            evaluate="passed",
        )
        await db.commit()

    committed = False

    async def _commit_worker_completion() -> None:
        nonlocal committed
        if committed:
            return
        committed = True
        async with factory() as writer_db:
            writer_db.add(
                AgentEvaluationResult(
                    evaluation_result_id=f"{run_id}-evaluation",
                    run_id=run_id,
                    organization_id=org_a_uuid,
                    evaluator_id="claims.coverage",
                    evaluator_version="1.0.0",
                    dimension="claims.coverage",
                    status="passed",
                    deterministic=True,
                    trigger="run.succeeded",
                    completed_at=T0,
                    recorded_at=T0,
                )
            )
            writer_db.add(
                AgentClaimSupport(
                    claim_support_id=f"{run_id}-claim-1",
                    run_id=run_id,
                    organization_id=org_a_uuid,
                    artifact_id=f"{run_id}-artifact",
                    claim_id="char:0-16",
                    claim_text="Supported claim.",
                    status="supported",
                    evidence_ids=[f"{run_id}-evidence"],
                    evidence_count=1,
                    absent_evidence_reason=None,
                    evaluator_id="fixture.claim_support",
                    evaluator_version="1",
                    producer_kind="system",
                    explanation="Verified by fixture containment.",
                    evaluated_at=T0,
                    recorded_at=T0,
                )
            )
            await writer_db.execute(
                update(AgentRunEventOutbox)
                .where(
                    AgentRunEventOutbox.organization_id == org_a_uuid,
                    AgentRunEventOutbox.run_id == run_id,
                    AgentRunEventOutbox.destination == "evaluation",
                )
                .values(status="delivered", delivered_at=T0)
            )
            await writer_db.commit()

    async with factory() as reader_db:
        service = RunReadService(reader_db, ORG_A)
        real_list_evals = service._evaluations.list_evaluations_for_run

        async def _list_evals_then_concurrent_commit(*args: Any, **kwargs: Any) -> Any:
            rows = await real_list_evals(*args, **kwargs)
            await _commit_worker_completion()
            return rows

        service._evaluations.list_evaluations_for_run = (  # type: ignore[method-assign]
            _list_evals_then_concurrent_commit
        )
        first = await service.evaluations(run_id, limit=None)

    assert committed is True
    assert first.items == []
    assert first.evaluation_delivery_state == "queued"

    async with factory() as fresh_db:
        fresh_service = RunReadService(fresh_db, ORG_A)
        second = await fresh_service.evaluations(run_id, limit=None)
        no_outbox_completed = await fresh_service.evaluations(
            "eval-no-outbox-with-result", limit=None
        )

    assert second.evaluation_delivery_state == "completed"
    assert len(second.items) == 1
    assert len(second.claim_supports) == 1
    assert no_outbox_completed.evaluation_delivery_state == "completed"
    assert len(no_outbox_completed.items) == 1


@pytest.mark.asyncio
async def test_terminal_outcome_maps_real_literature_failure_shapes_without_leaking_text(
    seeded,
) -> None:
    """Exercise the real classify_worker_result -> PlanExecutionResult.failures ->
    run.failed -> RunReadService path for ungrounded answers, sibling insufficient
    evidence, and private exception reasons.
    """
    from src.agents.base import AgentResult
    from src.ai_brain.integration.execution_plan_topology import (
        PlanExecutionResult,
        classify_worker_result,
    )
    from src.core.contracts import WorkerAssignment

    client, factory = seeded
    worker = WorkerAssignment(
        worker_id="literature_worker",
        worker_type="literature_review",
        objective="Review sources",
        output_schema={},
        permission_scopes=(),
        tool_allowlist=(),
    )
    private_leak = "RuntimeError: sk-private-leak-777 postgres://secret@db/cerebro"

    cases = [
        (
            "real-ungrounded",
            {
                "error": "ANALYSIS_FAILED: no_grounded_finding",
                "error_code": "ANALYSIS_FAILED",
                "reason": "no_grounded_finding",
                "analysis_status": "analysis_failed",
                "key_findings": [],
            },
            "UNGROUNDED_ANSWER",
            "no_grounded_finding",
        ),
        (
            "real-insufficient-evidence",
            {
                "error": "INSUFFICIENT_EVIDENCE: context_budget_exhausted",
                "error_code": "INSUFFICIENT_EVIDENCE",
                "reason": "context_budget_exhausted",
                "analysis_status": "no_evidence",
                "key_findings": [],
            },
            "INSUFFICIENT_EVIDENCE",
            None,
        ),
        (
            "real-analysis-private-error",
            {
                "error": f"ANALYSIS_FAILED: {private_leak}",
                "error_code": "ANALYSIS_FAILED",
                "reason": private_leak,
                "analysis_status": "analysis_failed",
                "key_findings": [],
            },
            "EXECUTION_FAILED",
            None,
        ),
    ]

    async with factory() as db:
        for idx, (run_id, output, _expected_outcome, expected_reason) in enumerate(
            cases
        ):
            agent_result = AgentResult(
                task_id=f"{run_id}-task",
                status="failed",
                output=output,
                confidence=0.0,
                execution_time=0.0,
            )
            outcome = classify_worker_result(worker, agent_result)
            plan_result = PlanExecutionResult(
                worker_results={str(worker.worker_id): agent_result},
                outcomes={str(worker.worker_id): outcome},
            )
            assert plan_result.failures[0]["reason"] == expected_reason

            await _seed_run(db, ORG_A, run_id, minutes=idx, status="failed")
            run = await db.get(AgentRun, await _run_pk(db, run_id))
            assert run is not None
            run.status_reason = "worker outcomes did not satisfy the plan"
            db.add(
                AgentRunEvent(
                    event_id=f"{run_id}-terminal-evt",
                    run_id=run_id,
                    organization_id=uuid.UUID(ORG_A),
                    aggregate_type="run",
                    aggregate_id=run_id,
                    sequence=1,
                    event_type="run.failed",
                    event_type_version="1",
                    occurred_at=T0 + timedelta(minutes=idx),
                    producer="direct_execution_service",
                    deduplication_key=f"{run_id}-terminal",
                    payload={
                        "error": "worker outcomes did not satisfy the plan",
                        "failure_code": "WORKER_FAILED",
                        "failures": plan_result.failures,
                    },
                )
            )
        await db.commit()

    list_resp = await client.get("/api/v1/runs", headers=_as(ORG_A))
    assert list_resp.status_code == 200
    assert "sk-private-leak-777" not in list_resp.text
    list_by_id = {item["run_id"]: item for item in list_resp.json()["items"]}

    for run_id, _output, expected_outcome, _expected_reason in cases:
        detail_resp = await client.get(f"/api/v1/runs/{run_id}", headers=_as(ORG_A))
        assert detail_resp.status_code == 200
        assert "sk-private-leak-777" not in detail_resp.text
        assert detail_resp.json()["terminal_outcome_code"] == expected_outcome
        assert list_by_id[run_id]["terminal_outcome_code"] == expected_outcome

        events_resp = await client.get(
            f"/api/v1/runs/{run_id}/event-history", headers=_as(ORG_A)
        )
        assert events_resp.status_code == 200
        assert "sk-private-leak-777" not in events_resp.text
