"""Unit tests for public verifier round and report-content projections."""

from __future__ import annotations

import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.api.services.run_read_service import (
    RESEARCH_REPORT_ARTIFACT_KIND,
    RunReadService,
    _public_payload,
    public_report_content,
    public_verification_summary,
    public_verifier_rounds,
)
from src.api.websocket import run_stream as run_stream_module
from src.api.websocket.run_stream import RunEventStreamReader, RunStreamEntitlement
from src.core.contracts import ArtifactStatus, RunEventCursor

ORG_ID = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
NOW = datetime(2026, 12, 27, tzinfo=UTC)
PLANTED_ISSUE = "FIXTURE-ISSUE-7f3a planted secret issue text"


def _make_run_row(run_id: str = "run-1") -> SimpleNamespace:
    return SimpleNamespace(
        run_id=run_id,
        workflow_definition_id="research.verified-synthesis",
        workflow_definition_version="2",
        routing_policy_id="research.verified-synthesis.policy",
        routing_policy_version="2",
    )


def _make_artifact_row(
    *,
    artifact_id: str = "art-1",
    run_id: str = "run-1",
    kind: str = RESEARCH_REPORT_ARTIFACT_KIND,
    status: str = ArtifactStatus.FINAL.value,
    metadata: Any = None,
    content_sha256: str | None = None,
    media_type: str = "application/json",
) -> SimpleNamespace:
    if content_sha256 is None:
        if isinstance(metadata, dict) and isinstance(metadata.get("content"), str):
            content_sha256 = hashlib.sha256(
                metadata["content"].encode("utf-8")
            ).hexdigest()
        else:
            content_sha256 = "0" * 64
    return SimpleNamespace(
        artifact_id=artifact_id,
        run_id=run_id,
        task_id="task-1",
        kind=kind,
        contract_schema_version="1",
        media_type=media_type,
        content_sha256=content_sha256,
        status=status,
        trust="derived_untrusted",
        producer="direct_execution_service",
        created_at=NOW,
        metadata_=metadata,
    )


def _service_with_artifacts(
    rows: list[Any], *, run_id: str = "run-1"
) -> RunReadService:
    service = RunReadService(session=None, organization_id=str(ORG_ID))  # type: ignore[arg-type]

    async def _get_run(rid: str, *, organization_id: uuid.UUID) -> Any:
        assert rid == run_id
        assert organization_id == ORG_ID
        return _make_run_row(run_id)

    async def _list_artifacts(
        rid: str, *, organization_id: uuid.UUID, limit: int | None = None
    ) -> list[Any]:
        del limit
        assert rid == run_id
        assert organization_id == ORG_ID
        return list(rows)

    async def _list_claims(
        rid: str,
        *,
        organization_id: uuid.UUID,
        latest_per_claim: bool = True,
        limit: int | None = None,
    ) -> list[Any]:
        del latest_per_claim, limit
        assert rid == run_id
        assert organization_id == ORG_ID
        return []

    async def _get_snapshot(rid: str, *, organization_id: uuid.UUID) -> Any:
        assert rid == run_id
        assert organization_id == ORG_ID
        return None

    service._runs = SimpleNamespace(get_run=_get_run)  # type: ignore[assignment]
    service._snapshots = SimpleNamespace(get_by_run=_get_snapshot)  # type: ignore[assignment]
    service._artifacts = SimpleNamespace(list_artifacts_for_run=_list_artifacts)  # type: ignore[assignment]
    service._claim_supports = SimpleNamespace(list_claim_supports_for_run=_list_claims)  # type: ignore[assignment]
    return service


def test_rounds_are_projected_to_the_public_shape() -> None:
    stored = [
        {
            "worker_id": "draft",
            "round": 1,
            "verdict": "revise",
            "issues": [PLANTED_ISSUE],
            "mast_labels": ["FM-1.1"],
            "mast_confidence": 0.9,
        },
        {
            "worker_id": "draft",
            "round": 2,
            "verdict": "pass",
            "issues": [],
            "mast_labels": [],
            "mast_confidence": 0.0,
        },
    ]

    assert public_verifier_rounds(stored) == [
        {"worker_id": "draft", "round": 1, "verdict": "revise", "issue_count": 1},
        {"worker_id": "draft", "round": 2, "verdict": "pass", "issue_count": 0},
    ]


def test_issue_text_and_mast_fields_never_appear() -> None:
    stored = [
        {
            "worker_id": "draft",
            "round": 1,
            "verdict": "revise",
            "issues": [PLANTED_ISSUE],
            "mast_labels": ["FM-2.3"],
            "mast_confidence": 0.85,
            "report": f"raw verifier prose: {PLANTED_ISSUE}",
        }
    ]

    projected = public_verifier_rounds(stored)
    serialized = json.dumps(projected)
    assert PLANTED_ISSUE not in serialized
    assert "mast_labels" not in serialized
    assert "mast_confidence" not in serialized
    assert '"issues"' not in serialized
    assert set(projected[0].keys()) == {"worker_id", "round", "verdict", "issue_count"}


@pytest.mark.parametrize("container", [None, {"worker_id": "draft"}, "revise", 42])
def test_malformed_containers_yield_an_empty_list(container: object) -> None:
    assert public_verifier_rounds(container) == []


def test_malformed_entries_are_skipped() -> None:
    stored: list[object] = [
        "not-a-dict",
        {"worker_id": "draft", "verdict": "pass"},
        {"worker_id": "draft", "round": True, "verdict": "pass"},
        {"worker_id": "draft", "round": 1, "verdict": None},
        {"worker_id": 123, "round": 1, "verdict": "pass"},
        {
            "worker_id": "synthesis",
            "round": 1,
            "verdict": "pass",
            "issues": "not-a-list",
        },
    ]

    assert public_verifier_rounds(stored) == [
        {"worker_id": "synthesis", "round": 1, "verdict": "pass", "issue_count": 0}
    ]


@pytest.mark.asyncio
async def test_artifact_without_rounds_exposes_an_empty_list() -> None:
    row = _make_artifact_row(media_type="text/plain", metadata={"content": "ok"})
    service = _service_with_artifacts([row])

    collection = await service.artifacts("run-1", limit=10)
    assert len(collection.items) == 1
    assert collection.items[0].verification_rounds == []


@pytest.mark.asyncio
async def test_artifact_with_non_dict_metadata_exposes_an_empty_list() -> None:
    rows = [
        _make_artifact_row(artifact_id="art-none", metadata=None),
        _make_artifact_row(artifact_id="art-str", metadata="corrupt"),
        _make_artifact_row(artifact_id="art-list", metadata=["x"]),
    ]
    service = _service_with_artifacts(rows)

    collection = await service.artifacts("run-1", limit=10)
    assert [item.verification_rounds for item in collection.items] == [[], [], []]


@pytest.mark.asyncio
async def test_invalidated_artifact_still_exposes_its_rounds() -> None:
    stored_rounds = [
        {
            "worker_id": "draft",
            "round": 1,
            "verdict": "revise",
            "issues": [PLANTED_ISSUE],
            "mast_labels": ["FM-1"],
        }
    ]
    row = _make_artifact_row(
        status=ArtifactStatus.INVALIDATED.value,
        media_type="text/plain",
        metadata={
            "content": "purged",
            "verification_rounds": stored_rounds,
        },
    )
    service = _service_with_artifacts([row])

    collection = await service.artifacts("run-1", limit=10)
    view = collection.items[0]
    assert view.content is None
    assert view.verification_rounds == [
        {"worker_id": "draft", "round": 1, "verdict": "revise", "issue_count": 1}
    ]
    assert PLANTED_ISSUE not in view.model_dump_json()


def test_event_history_payload_projects_nested_rounds() -> None:
    payload = {
        "workers_used": 2,
        "verification_rounds": [
            {
                "worker_id": "draft",
                "round": 1,
                "verdict": "revise",
                "issues": [PLANTED_ISSUE],
                "mast_labels": ["FM-1.2"],
                "mast_confidence": 0.7,
            },
            {
                "worker_id": "draft",
                "round": 2,
                "verdict": "pass",
                "issues": [],
            },
        ],
    }

    projected = _public_payload(payload)
    assert projected["verification_rounds"] == [
        {"worker_id": "draft", "round": 1, "verdict": "revise", "issue_count": 1},
        {"worker_id": "draft", "round": 2, "verdict": "pass", "issue_count": 0},
    ]
    assert PLANTED_ISSUE not in json.dumps(projected)


@pytest.mark.asyncio
async def test_stream_frames_use_the_public_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_error = "psycopg2 error: secret connection string"
    fake_row = SimpleNamespace(
        run_id="run-1",
        sequence=5,
        event_id="evt-5",
        event_type="run.failed",
        occurred_at=NOW,
        deduplication_key="dedupe-5",
        payload={
            "error": raw_error,
            "reason": "raw internal exception detail",
            "verification_rounds": [
                {
                    "worker_id": "draft",
                    "round": 1,
                    "verdict": "revise",
                    "issues": [PLANTED_ISSUE],
                    "mast_labels": ["FM-1.1"],
                }
            ],
        },
    )

    @asynccontextmanager
    async def _fake_tenant_session(_factory: Any, _org: uuid.UUID):
        yield object()

    class _FakeRepo:
        def __init__(self, _session: Any) -> None:
            pass

        async def read_events_after(
            self,
            run_id: str,
            *,
            after_sequence: int,
            limit: int,
            organization_id: uuid.UUID,
        ) -> list[Any]:
            del run_id, after_sequence, limit, organization_id
            return [fake_row]

    monkeypatch.setattr(run_stream_module, "tenant_session", _fake_tenant_session)
    monkeypatch.setattr(run_stream_module, "RunEventRepository", _FakeRepo)

    reader = RunEventStreamReader(
        session_factory=None,  # type: ignore[arg-type]
        entitlement=RunStreamEntitlement(organization_id=ORG_ID),
        destination="sse",
    )
    frames, _ = await reader.read_batch(RunEventCursor(run_id="run-1"))
    assert len(frames) == 1
    wire = json.dumps(frames[0].to_message())
    assert PLANTED_ISSUE not in wire
    assert raw_error not in wire
    assert frames[0].payload["error"] == "execution failed"
    assert frames[0].payload["reason"] == "execution failed"
    assert frames[0].payload["verification_rounds"] == [
        {"worker_id": "draft", "round": 1, "verdict": "revise", "issue_count": 1}
    ]


def test_report_content_verification_is_projected() -> None:
    content = {
        "narrative": "n",
        "verification": {
            "draft": {
                "verdict": "pass",
                "rounds": 2,
                "issues": ["PLANTED"],
                "revision_history": [{"round": 1, "issues": ["PLANTED"]}],
                "mast_labels": ["x"],
            }
        },
    }

    assert public_report_content(content) == {
        "narrative": "n",
        "verification": {
            "draft": {"verdict": "pass", "rounds": 2, "issue_count": 1},
        },
    }


@pytest.mark.asyncio
async def test_report_content_without_verification_is_returned_unchanged() -> None:
    content = {"narrative": "plain report", "sections": [1, 2]}
    assert public_report_content(content) == content

    row = _make_artifact_row(metadata={"content": json.dumps(content, sort_keys=True)})
    service = _service_with_artifacts([row])
    collection = await service.artifacts("run-1", limit=10)
    view = collection.items[0]
    assert view.content == content
    assert view.content_projection == "stored"


@pytest.mark.asyncio
async def test_a_projected_artifact_keeps_the_stored_digest_and_says_so() -> None:
    raw_content = {
        "draft": {"content": "revised draft"},
        "verification": {
            "draft": {
                "verdict": "pass",
                "rounds": 2,
                "issues": [PLANTED_ISSUE],
                "revision_history": [
                    {"round": 1, "verdict": "revise", "issues": [PLANTED_ISSUE]},
                    {"round": 2, "verdict": "pass", "issues": []},
                ],
                "mast_labels": ["FM-1"],
                "mast_confidence": 0.8,
            }
        },
    }
    raw_text = json.dumps(raw_content, sort_keys=True, separators=(",", ":"))
    expected_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    row = _make_artifact_row(
        metadata={"content": raw_text},
        content_sha256=expected_sha,
    )
    service = _service_with_artifacts([row])

    collection = await service.artifacts("run-1", limit=10)
    view = collection.items[0]
    assert view.content_sha256 == expected_sha
    assert view.content_projection == "public"
    assert view.content == {
        "draft": {"content": "revised draft"},
        "verification": {
            "draft": {"verdict": "pass", "rounds": 2, "issue_count": 1},
        },
    }
    assert PLANTED_ISSUE not in view.model_dump_json()


@pytest.mark.asyncio
async def test_a_report_stored_before_this_change_is_projected_on_read() -> None:
    # Mirrors DirectExecutionService._build_final_report: canonical JSON with full
    # verification map in metadata["content"] and raw rounds in metadata["verification_rounds"].
    final_output = {
        "draft": {"content": "historical draft"},
        "synthesis": {"comprehensive_narrative": "historical synthesis"},
        "verification": {
            "draft": {
                "verdict": "pass",
                "rounds": 2,
                "report": f"VERDICT: REVISE\n{PLANTED_ISSUE}",
                "issues": [],
                "mast_labels": ["FM-3"],
                "mast_confidence": 0.4,
                "revision_history": [
                    {
                        "round": 1,
                        "verdict": "revise",
                        "issues": [PLANTED_ISSUE],
                        "mast_labels": ["FM-3"],
                    },
                    {"round": 2, "verdict": "pass", "issues": []},
                ],
            }
        },
    }
    raw_text = json.dumps(final_output, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    row = _make_artifact_row(
        content_sha256=digest,
        metadata={
            "content": raw_text,
            "content_encoding": "utf-8",
            "serialization": "canonical_json",
            "source": "final_output",
            "verification_rounds": [
                {
                    "worker_id": "draft",
                    "round": 1,
                    "verdict": "revise",
                    "issues": [PLANTED_ISSUE],
                    "mast_labels": ["FM-3"],
                },
                {
                    "worker_id": "draft",
                    "round": 2,
                    "verdict": "pass",
                    "issues": [],
                },
            ],
        },
    )
    service = _service_with_artifacts([row])

    collection = await service.artifacts("run-1", limit=10)
    view = collection.items[0]
    assert view.content_sha256 == digest
    assert view.content_projection == "public"
    assert view.verification_rounds == [
        {"worker_id": "draft", "round": 1, "verdict": "revise", "issue_count": 1},
        {"worker_id": "draft", "round": 2, "verdict": "pass", "issue_count": 0},
    ]
    assert view.content["verification"] == {
        "draft": {"verdict": "pass", "rounds": 2, "issue_count": 0}
    }
    assert PLANTED_ISSUE not in view.model_dump_json()


@pytest.mark.asyncio
async def test_tampered_stored_content_is_still_withheld() -> None:
    raw = {
        "narrative": "tampered",
        "verification": {
            "draft": {"verdict": "pass", "rounds": 1, "issues": [PLANTED_ISSUE]}
        },
    }
    tampered = json.dumps(raw, sort_keys=True, separators=(",", ":"))
    projected_sha = hashlib.sha256(
        json.dumps(
            public_report_content(raw), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    # Digest matches the projected bytes rather than the stored bytes, so any
    # reader that projects before verifying the digest would accept tampered data.
    row = _make_artifact_row(
        metadata={"content": tampered},
        content_sha256=projected_sha,
    )
    service = _service_with_artifacts([row])

    collection = await service.artifacts("run-1", limit=10)
    view = collection.items[0]
    assert view.content is None
    assert view.content_projection == "stored"


@pytest.mark.parametrize("raw_verification", [None, ["bad"], "bad"])
def test_malformed_verification_values_project_to_an_empty_map(
    raw_verification: object,
) -> None:
    assert public_verification_summary(raw_verification) == {}
    assert public_report_content(
        {"narrative": "n", "verification": raw_verification}
    ) == {
        "narrative": "n",
        "verification": {},
    }


def test_the_stack_catalogue_fixture_is_not_imported_by_product_code() -> None:
    src_root = Path(__file__).resolve().parents[4] / "src"
    offenders = [
        str(path.relative_to(src_root.parent))
        for path in sorted(src_root.rglob("*.py"))
        if "stack_fixtures" in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], f"product code references stack_fixtures: {offenders}"


def _raw_verified_final_output() -> dict[str, Any]:
    return {
        "draft": {"content": "revised draft [fixture:revised]"},
        "synthesis": {
            "comprehensive_narrative": "FIXTURE-SYNTHESIS-NARRATIVE [fixture:revised]",
            "integrated_findings": ["Controlled fixture synthesis finding."],
            "confidence_assessment": "High confidence.",
        },
        "verification": {
            "draft": {
                "verdict": "pass",
                "rounds": 2,
                "issues": [],
                "report": f"VERDICT: REVISE\n1. {PLANTED_ISSUE}",
                "mast_labels": ["FM-1.1"],
                "mast_confidence": 0.8,
                "revision_history": [
                    {
                        "round": 1,
                        "verdict": "revise",
                        "issues": [f"1. {PLANTED_ISSUE}"],
                        "mast_labels": ["FM-1.1"],
                    },
                    {"round": 2, "verdict": "pass", "issues": []},
                ],
            },
            "synthesis": {
                "verdict": "pass",
                "rounds": 1,
                "issues": [],
                "revision_history": [{"round": 1, "verdict": "pass", "issues": []}],
            },
        },
    }


@pytest.mark.asyncio
async def test_direct_execution_results_projects_once_at_kernel_boundary() -> None:
    from src.api.services.direct_execution_service import (
        DirectExecutionService,
        ExecutionStatus,
    )
    from src.api.services.research_kernel import (
        compose_application_research_kernel,
        get_kernel_execution_results,
    )

    service = DirectExecutionService.__new__(DirectExecutionService)
    execution = ExecutionStatus(
        execution_id="exec-1",
        project_id=str(uuid.uuid4()),
        status="completed",
        organization_id=str(ORG_ID),
        final_output=_raw_verified_final_output(),
    )
    service.active_executions = {"exec-1": execution}
    kernel = compose_application_research_kernel(service)

    results = await get_kernel_execution_results(
        kernel, "exec-1", organization_id=str(ORG_ID)
    )
    assert results is not None
    assert PLANTED_ISSUE not in json.dumps(results)
    assert results["verification"] == {
        "draft": {"verdict": "pass", "rounds": 2, "issue_count": 0},
        "synthesis": {"verdict": "pass", "rounds": 1, "issue_count": 0},
    }


@pytest.mark.asyncio
async def test_kernel_and_mcp_results_project_verification_map() -> None:
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
        get_kernel_execution_results,
    )

    raw_output = _raw_verified_final_output()

    class _StubBackend:
        async def get_execution_results(
            self, execution_id: str, *, organization_id: str | None = None
        ) -> dict[str, Any]:
            del execution_id, organization_id
            return raw_output

        async def get_execution_status(
            self, execution_id: str, *, organization_id: str | None = None
        ) -> Any:
            del execution_id, organization_id
            return SimpleNamespace(run_id="run-1")

    kernel = compose_application_research_kernel(_StubBackend())  # type: ignore[arg-type]

    kernel_results = await get_kernel_execution_results(
        kernel,  # type: ignore[arg-type]
        "exec-1",
        organization_id=str(ORG_ID),
    )
    assert kernel_results is not None
    assert PLANTED_ISSUE not in json.dumps(kernel_results)
    assert kernel_results["verification"] == {
        "draft": {"verdict": "pass", "rounds": 2, "issue_count": 0},
        "synthesis": {"verdict": "pass", "rounds": 1, "issue_count": 0},
    }

    mcp_payload = await build_research_results_payload(
        kernel,  # type: ignore[arg-type]
        "exec-1",
        organization_id=str(ORG_ID),
        session_factory=None,
    )
    assert mcp_payload is not None
    assert PLANTED_ISSUE not in json.dumps(mcp_payload)
    assert mcp_payload["results"]["verification"] == {
        "draft": {"verdict": "pass", "rounds": 2, "issue_count": 0},
        "synthesis": {"verdict": "pass", "rounds": 1, "issue_count": 0},
    }


@pytest.mark.asyncio
async def test_latest_research_report_projects_verification_map() -> None:
    raw_text = json.dumps(
        _raw_verified_final_output(), sort_keys=True, separators=(",", ":")
    )
    expected_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    row = _make_artifact_row(
        metadata={"content": raw_text}, content_sha256=expected_sha
    )
    service = _service_with_artifacts([row])

    report = await service.latest_research_report("run-1")
    assert report is not None
    assert report["content_sha256"] == expected_sha
    assert PLANTED_ISSUE not in json.dumps(report)
    assert report["results"]["verification"] == {
        "draft": {"verdict": "pass", "rounds": 2, "issue_count": 0},
        "synthesis": {"verdict": "pass", "rounds": 1, "issue_count": 0},
    }


@pytest.mark.asyncio
async def test_project_results_final_output_fallback_projects_verification_map() -> (
    None
):
    from src.api.routes.research import get_research_results
    from src.api.services.direct_execution_service import (
        DirectExecutionService,
        ExecutionStatus,
    )
    from src.middleware.tenant_context import TenantContext

    project_id = uuid.uuid4()
    db_project = SimpleNamespace(
        id=project_id,
        results=[],
        project_metadata={},
        workflow_id=None,
    )

    class _StubRepo:
        session = None

        async def get_for_user(self, *_args: Any, **_kwargs: Any) -> Any:
            return db_project

    exec_service = DirectExecutionService.__new__(DirectExecutionService)
    exec_service.active_executions = {
        "exec-fallback": ExecutionStatus(
            execution_id="exec-fallback",
            project_id=str(project_id),
            status="completed",
            organization_id=str(ORG_ID),
            agent_results={},
            final_output=_raw_verified_final_output(),
        )
    }
    tenant = TenantContext(
        user_id=str(uuid.uuid4()),
        organization_id=str(ORG_ID),
    )

    payload = await get_research_results(
        project_id=project_id,
        repo=_StubRepo(),  # type: ignore[arg-type]
        tenant_context=tenant,
        execution_service=exec_service,
    )
    assert PLANTED_ISSUE not in json.dumps(payload)
    assert payload["results"]["verification"] == {
        "draft": {"verdict": "pass", "rounds": 2, "issue_count": 0},
        "synthesis": {"verdict": "pass", "rounds": 1, "issue_count": 0},
    }


def test_claim_inventory_on_verified_report_does_not_leak_issue_text() -> None:
    from src.api.services.run_read_service import public_report_text
    from src.core.claims.materiality import build_inventory

    plain_text = "A plain finding."
    assert public_report_text(plain_text) == plain_text

    verified_text = json.dumps(
        _raw_verified_final_output(), sort_keys=True, separators=(",", ":")
    )
    projected_text = public_report_text(verified_text)
    assert PLANTED_ISSUE not in projected_text
    inventory = build_inventory(
        artifact_id="art-1",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=projected_text,
    )
    assert all(PLANTED_ISSUE not in claim.text for claim in inventory.claims)


async def _sqlite_claim_session_factory() -> tuple[Any, Any]:
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

    from src.models.db.artifact import AgentArtifact
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.evaluation_result import AgentEvaluationResult
    from src.models.db.evidence import AgentEvidence
    from src.models.db.model_call_reservation import ModelCallReservation
    from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
    from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        for model in (
            AgentRun,
            AgentRunConfigSnapshot,
            AgentRunTask,
            AgentRunEvent,
            AgentRunEventOutbox,
            ModelCallReservation,
            AgentArtifact,
            AgentEvidence,
            AgentClaimSupport,
            AgentEvaluationResult,
        ):
            await conn.run_sync(model.__table__.create)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, factory


def _historical_report_payload_with_post_verification_claim() -> dict[str, Any]:
    return {
        "draft": {
            "content": (
                "Alpha baseline observation is supported by trials. "
                "Draft lead sentence before verification."
            )
        },
        "verification": {
            "draft": {
                "verdict": "revise",
                "rounds": 2,
                "issues": [f"1. {PLANTED_ISSUE}. Second verifier detail."],
                "revision_history": [
                    {
                        "round": 1,
                        "verdict": "revise",
                        "issues": [f"1. {PLANTED_ISSUE}. Second verifier detail."],
                    }
                ],
                "mast_labels": ["FM-1.1"],
            }
        },
        "z_findings": {
            "content": (
                "Post verification lead sentence. "
                "Sleep consolidation improves delayed recall across adult cohorts."
            )
        },
    }


@pytest.mark.asyncio
async def test_historical_claim_with_planted_issue_is_filtered_from_artifacts_evaluations_and_mcp() -> (
    None
):
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
    )
    from src.core.claims.materiality import build_inventory
    from src.models.db.artifact import AgentArtifact
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask

    raw_payload = _historical_report_payload_with_post_verification_claim()
    raw_text = json.dumps(raw_payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

    original_inventory = build_inventory(
        artifact_id="art-hist",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=raw_text,
    )
    planted_claims = [c for c in original_inventory.claims if PLANTED_ISSUE in c.text]
    before_claims = [
        c
        for c in original_inventory.claims
        if "Alpha baseline observation" in c.text and PLANTED_ISSUE not in c.text
    ]
    after_claims = [
        c
        for c in original_inventory.claims
        if "Sleep consolidation improves delayed recall" in c.text
    ]
    assert planted_claims, "positive control: raw inventory must contain planted issue"
    assert before_claims, (
        "positive control: raw inventory must contain pre-verification claim"
    )
    assert after_claims, (
        "positive control: raw inventory must contain post-verification claim"
    )

    engine, factory = await _sqlite_claim_session_factory()
    try:
        async with factory() as session:
            session.add(
                AgentRun(
                    run_id="run-hist",
                    tenant_id=str(ORG_ID),
                    organization_id=ORG_ID,
                    workflow_definition_id="research.verified-synthesis",
                    workflow_definition_version="2",
                    routing_policy_id="rp-1",
                    routing_policy_version="1",
                    idempotency_key="idem-hist",
                    requested_by="user-1",
                    status="succeeded",
                )
            )
            session.add(
                AgentRunTask(
                    task_id="task-hist",
                    run_id="run-hist",
                    organization_id=ORG_ID,
                    task_key="exec-hist",
                    task_type="research",
                    objective="historical report",
                    idempotency_key="task-idem-hist",
                    status="succeeded",
                )
            )
            session.add(
                AgentArtifact(
                    artifact_id="art-hist",
                    run_id="run-hist",
                    task_id="task-hist",
                    organization_id=ORG_ID,
                    kind=RESEARCH_REPORT_ARTIFACT_KIND,
                    media_type="application/json",
                    storage_uri="inline://art-hist",
                    content_sha256=digest,
                    status=ArtifactStatus.FINAL.value,
                    trust="derived_untrusted",
                    producer="direct_execution_service",
                    producer_kind="system",
                    metadata_={"content": raw_text},
                    created_at=NOW,
                    updated_at=NOW,
                )
            )
            for idx, claim in enumerate(
                [before_claims[0], planted_claims[0], after_claims[0]], start=1
            ):
                session.add(
                    AgentClaimSupport(
                        claim_support_id=f"cs-hist-{idx}",
                        run_id="run-hist",
                        artifact_id="art-hist",
                        claim_id=claim.claim_id,
                        organization_id=ORG_ID,
                        claim_text=claim.text,
                        status="supported",
                        evidence_ids=[f"ev-{idx}"],
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="fixture.claim_support",
                        evaluator_version="1",
                        producer_kind="system",
                        explanation="historical evaluation",
                        evaluated_at=NOW,
                        recorded_at=NOW,
                    )
                )
            await session.commit()

        async with factory() as session:
            read_service = RunReadService(session, str(ORG_ID))
            artifacts = await read_service.artifacts("run-hist", limit=10)
            evaluations = await read_service.evaluations("run-hist", limit=10)

        assert PLANTED_ISSUE not in artifacts.model_dump_json()
        assert PLANTED_ISSUE not in evaluations.model_dump_json()
        artifact_claim_texts = [c.claim_text for c in artifacts.items[0].claims]
        eval_claim_texts = [c.claim_text for c in evaluations.claim_supports]
        assert before_claims[0].text in artifact_claim_texts
        assert after_claims[0].text in artifact_claim_texts
        assert before_claims[0].text in eval_claim_texts
        assert after_claims[0].text in eval_claim_texts
        assert "ev-2" not in artifacts.items[0].evidence_ids

        class _StubBackend:
            async def get_execution_results(
                self, execution_id: str, *, organization_id: str | None = None
            ) -> dict[str, Any]:
                del execution_id, organization_id
                return raw_payload

            async def get_execution_status(
                self, execution_id: str, *, organization_id: str | None = None
            ) -> Any:
                del execution_id, organization_id
                return SimpleNamespace(run_id="run-hist")

        kernel = compose_application_research_kernel(_StubBackend())  # type: ignore[arg-type]
        mcp_payload = await build_research_results_payload(
            kernel,  # type: ignore[arg-type]
            "exec-hist",
            organization_id=str(ORG_ID),
            session_factory=factory,
        )
        assert mcp_payload is not None
        assert PLANTED_ISSUE not in json.dumps(mcp_payload)
        mcp_claim_texts = [
            c["claim_text"] for c in mcp_payload["claim_verdicts"]["claims"]
        ]
        assert before_claims[0].text in mcp_claim_texts
        assert after_claims[0].text in mcp_claim_texts
        assert mcp_payload["claim_verdicts"]["counts"]["supported"] == 2
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_tampered_and_invalidated_reports_withhold_persisted_claims() -> None:
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
    )
    from src.api.services.run_read_service import public_report_text
    from src.core.claims.materiality import build_inventory
    from src.models.db.artifact import AgentArtifact
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.run_lifecycle import AgentRun

    raw_payload = _historical_report_payload_with_post_verification_claim()
    raw_text = json.dumps(raw_payload, sort_keys=True, separators=(",", ":"))
    valid_digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    public_text = public_report_text(raw_text)
    public_inv = build_inventory(
        artifact_id="art-valid",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=public_text,
    )
    genuine_claim = next(
        c
        for c in public_inv.claims
        if "Sleep consolidation improves delayed recall" in c.text
    )

    engine, factory = await _sqlite_claim_session_factory()
    try:
        async with factory() as session:
            for run_id, art_id, art_status, art_digest in (
                ("run-valid", "art-valid", ArtifactStatus.FINAL.value, valid_digest),
                ("run-tampered", "art-tampered", ArtifactStatus.FINAL.value, "f" * 64),
                (
                    "run-invalidated",
                    "art-invalidated",
                    ArtifactStatus.INVALIDATED.value,
                    valid_digest,
                ),
            ):
                session.add(
                    AgentRun(
                        run_id=run_id,
                        tenant_id=str(ORG_ID),
                        organization_id=ORG_ID,
                        workflow_definition_id="research.verified-synthesis",
                        workflow_definition_version="2",
                        routing_policy_id="rp-1",
                        routing_policy_version="1",
                        idempotency_key=f"idem-{run_id}",
                        requested_by="user-1",
                        status="succeeded",
                    )
                )
                session.add(
                    AgentArtifact(
                        artifact_id=art_id,
                        run_id=run_id,
                        organization_id=ORG_ID,
                        kind=RESEARCH_REPORT_ARTIFACT_KIND,
                        media_type="application/json",
                        storage_uri=f"inline://{art_id}",
                        content_sha256=art_digest,
                        status=art_status,
                        trust="derived_untrusted",
                        producer="direct_execution_service",
                        producer_kind="system",
                        metadata_={"content": raw_text},
                        created_at=NOW,
                        updated_at=NOW,
                    )
                )
                session.add(
                    AgentClaimSupport(
                        claim_support_id=f"cs-{run_id}",
                        run_id=run_id,
                        artifact_id=art_id,
                        claim_id=genuine_claim.claim_id,
                        organization_id=ORG_ID,
                        claim_text=genuine_claim.text,
                        status="supported",
                        evidence_ids=["ev-genuine"],
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="fixture.claim_support",
                        evaluator_version="1",
                        producer_kind="system",
                        explanation="genuine public claim",
                        evaluated_at=NOW,
                        recorded_at=NOW,
                    )
                )
            await session.commit()

        class _Backend:
            def __init__(self, target_run: str) -> None:
                self._target_run = target_run

            async def get_execution_results(
                self, execution_id: str, *, organization_id: str | None = None
            ) -> dict[str, Any]:
                del execution_id, organization_id
                return raw_payload

            async def get_execution_status(
                self, execution_id: str, *, organization_id: str | None = None
            ) -> Any:
                del execution_id, organization_id
                return SimpleNamespace(run_id=self._target_run)

        # Positive control: genuine claim is visible when digest and status are valid.
        async with factory() as session:
            svc = RunReadService(session, str(ORG_ID))
            valid_artifacts = await svc.artifacts("run-valid", limit=10)
            valid_evals = await svc.evaluations("run-valid", limit=10)
        assert [c.claim_text for c in valid_artifacts.items[0].claims] == [
            genuine_claim.text
        ]
        assert valid_artifacts.items[0].evidence_ids == ["ev-genuine"]
        assert [c.claim_text for c in valid_evals.claim_supports] == [
            genuine_claim.text
        ]
        valid_mcp = await build_research_results_payload(
            compose_application_research_kernel(_Backend("run-valid")),  # type: ignore[arg-type]
            "exec-run-valid",
            organization_id=str(ORG_ID),
            session_factory=factory,
        )
        assert valid_mcp is not None
        assert [c["claim_text"] for c in valid_mcp["claim_verdicts"]["claims"]] == [
            genuine_claim.text
        ]

        # Independently breaking either digest or status must withhold the same claim.
        for run_id in ("run-tampered", "run-invalidated"):
            async with factory() as session:
                svc = RunReadService(session, str(ORG_ID))
                artifacts = await svc.artifacts(run_id, limit=10)
                evals = await svc.evaluations(run_id, limit=10)
            assert artifacts.items[0].claims == [], run_id
            assert artifacts.items[0].evidence_ids == [], run_id
            assert evals.claim_supports == [], run_id

            mcp_payload = await build_research_results_payload(
                compose_application_research_kernel(_Backend(run_id)),  # type: ignore[arg-type]
                f"exec-{run_id}",
                organization_id=str(ORG_ID),
                session_factory=factory,
            )
            assert mcp_payload is not None
            assert mcp_payload["claim_verdicts"]["claims"] == [], run_id
            assert PLANTED_ISSUE not in json.dumps(mcp_payload)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_rest_and_mcp_project_once_and_preserve_nonzero_issue_count() -> None:
    from src.api.routes import query_api
    from src.api.services.direct_execution_service import (
        DirectExecutionService,
        ExecutionStatus,
    )
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
    )
    from src.middleware.tenant_context import TenantContext

    final_output = _raw_verified_final_output()
    final_output["verification"]["draft"]["verdict"] = "revise"
    final_output["verification"]["draft"]["issues"] = [PLANTED_ISSUE]

    service = DirectExecutionService.__new__(DirectExecutionService)
    service.active_executions = {
        "exec-nonzero": ExecutionStatus(
            execution_id="exec-nonzero",
            project_id=str(uuid.uuid4()),
            status="completed",
            organization_id=str(ORG_ID),
            run_id="run-nonzero",
            final_output=final_output,
        )
    }
    kernel = compose_application_research_kernel(service)
    tenant = TenantContext(user_id=str(uuid.uuid4()), organization_id=str(ORG_ID))

    rest_results = await query_api.get_execution_results("exec-nonzero", kernel, tenant)
    assert PLANTED_ISSUE not in json.dumps(rest_results)
    assert rest_results["verification"]["draft"] == {
        "verdict": "revise",
        "rounds": 2,
        "issue_count": 1,
    }

    mcp_payload = await build_research_results_payload(
        kernel,
        "exec-nonzero",
        organization_id=str(ORG_ID),
        session_factory=None,
    )
    assert mcp_payload is not None
    assert PLANTED_ISSUE not in json.dumps(mcp_payload)
    assert mcp_payload["results"]["verification"]["draft"] == {
        "verdict": "revise",
        "rounds": 2,
        "issue_count": 1,
    }


@pytest.mark.asyncio
async def test_failed_execution_sanitizes_raw_errors_on_status_and_results() -> None:
    from src.api.routes import query_api
    from src.api.services.direct_execution_service import (
        DirectExecutionService,
        ExecutionStatus,
    )
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
        execution_status_payload,
    )
    from src.middleware.tenant_context import TenantContext

    planted_error = "PLANTED-ERR-9b2c postgres://secret@db/cerebro"
    service = DirectExecutionService.__new__(DirectExecutionService)
    service.active_executions = {
        "exec-raw-fail": ExecutionStatus(
            execution_id="exec-raw-fail",
            project_id=str(uuid.uuid4()),
            status="failed",
            organization_id=str(ORG_ID),
            run_id="run-raw-fail",
            errors=[planted_error],
            failure_code=None,
        ),
        "exec-coded-fail": ExecutionStatus(
            execution_id="exec-coded-fail",
            project_id=str(uuid.uuid4()),
            status="failed",
            organization_id=str(ORG_ID),
            run_id="run-coded-fail",
            errors=[planted_error],
            failure_code="BUDGET_EXCEEDED",
        ),
        "exec-untrusted-code": ExecutionStatus(
            execution_id="exec-untrusted-code",
            project_id=str(uuid.uuid4()),
            status="failed",
            organization_id=str(ORG_ID),
            run_id="run-untrusted-code",
            errors=[planted_error],
            failure_code=f"CUSTOM:{planted_error}",
        ),
    }
    kernel = compose_application_research_kernel(service)
    tenant = TenantContext(user_id=str(uuid.uuid4()), organization_id=str(ORG_ID))

    for exec_id, expected in (
        ("exec-raw-fail", ["execution failed"]),
        ("exec-coded-fail", ["BUDGET_EXCEEDED"]),
        ("exec-untrusted-code", ["execution failed"]),
    ):
        rest_status = await query_api.get_execution_status(exec_id, kernel, tenant)
        mcp_status = execution_status_payload(
            exec_id, service.active_executions[exec_id]
        )
        rest_results = await query_api.get_execution_results(exec_id, kernel, tenant)
        mcp_results = await build_research_results_payload(
            kernel, exec_id, organization_id=str(ORG_ID), session_factory=None
        )
        assert mcp_results is not None
        for label, payload in (
            ("rest_status", rest_status),
            ("mcp_status", mcp_status),
            ("rest_results", rest_results),
            ("mcp_results", mcp_results),
        ):
            assert planted_error not in json.dumps(payload), (exec_id, label, payload)
        assert rest_status["errors"] == expected
        assert mcp_status["errors"] == expected
        assert rest_results["details"] == expected
        assert mcp_results["results"]["details"] == expected


@pytest.mark.asyncio
async def test_persisted_project_result_rows_project_verification_map() -> None:
    from src.api.routes.research import get_research_results
    from src.middleware.tenant_context import TenantContext
    from src.models.db.research_result import ResearchResult

    project_id = uuid.uuid4()
    raw_content = _raw_verified_final_output()
    raw_content["verification"]["draft"]["issues"] = [PLANTED_ISSUE]
    row = ResearchResult(
        project_id=project_id,
        result_type="report",
        content=raw_content,
        result_metadata={},
    )

    class _StubRepo:
        session = None

        async def get_for_user(self, *_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(id=project_id, results=[row])

    tenant = TenantContext(user_id=str(uuid.uuid4()), organization_id=str(ORG_ID))
    payload = await get_research_results(
        project_id=project_id,
        repo=_StubRepo(),  # type: ignore[arg-type]
        tenant_context=tenant,
        execution_service=None,
    )
    assert PLANTED_ISSUE not in json.dumps(payload)
    assert payload["results"][0]["content"]["verification"] == {
        "draft": {"verdict": "pass", "rounds": 2, "issue_count": 1},
        "synthesis": {"verdict": "pass", "rounds": 1, "issue_count": 0},
    }
    # Persisted ORM row content is never mutated in place.
    assert row.content["verification"]["draft"]["issues"] == [PLANTED_ISSUE]


@pytest.mark.asyncio
async def test_historical_citation_binding_aligns_post_verification_claim_and_blocks_offset_collision() -> (
    None
):
    from src.api.services.run_read_service import public_report_text
    from src.core.claims.materiality import build_inventory
    from src.core.claims.run_citations import bind_run_citations
    from src.core.contracts.citation import (
        CitationField,
        MetadataCandidate,
        MetadataProvenance,
    )
    from src.models.db.artifact import AgentArtifact
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.evidence import AgentEvidence
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask

    raw_payload = _historical_report_payload_with_post_verification_claim()
    raw_text = json.dumps(raw_payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    public_text = public_report_text(raw_text)

    original_inv = build_inventory(
        artifact_id="art-cit",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=raw_text,
    )
    public_inv = build_inventory(
        artifact_id="art-cit",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=public_text,
    )
    orig_post_claim = next(
        c
        for c in original_inv.claims
        if "Sleep consolidation improves delayed recall" in c.text
    )
    pub_post_claim = next(
        c
        for c in public_inv.claims
        if "Sleep consolidation improves delayed recall" in c.text
    )
    orig_planted_claim = next(c for c in original_inv.claims if PLANTED_ISSUE in c.text)
    assert orig_post_claim.claim_id != pub_post_claim.claim_id, (
        "positive control: projection must shift the post-verification claim span"
    )
    assert orig_post_claim.text == pub_post_claim.text

    ev_post_sha = "a" * 64
    ev_wrong_sha = "b" * 64
    engine, factory = await _sqlite_claim_session_factory()
    try:
        async with factory() as session:
            session.add(
                AgentRun(
                    run_id="run-cit",
                    tenant_id=str(ORG_ID),
                    organization_id=ORG_ID,
                    workflow_definition_id="research.verified-synthesis",
                    workflow_definition_version="2",
                    routing_policy_id="rp-1",
                    routing_policy_version="1",
                    idempotency_key="idem-cit",
                    requested_by="user-1",
                    status="succeeded",
                )
            )
            session.add(
                AgentRunTask(
                    task_id="task-cit",
                    run_id="run-cit",
                    organization_id=ORG_ID,
                    task_key="exec-cit",
                    task_type="research",
                    objective="citation alignment",
                    idempotency_key="task-idem-cit",
                    status="succeeded",
                )
            )
            session.add(
                AgentArtifact(
                    artifact_id="art-cit",
                    run_id="run-cit",
                    task_id="task-cit",
                    organization_id=ORG_ID,
                    kind=RESEARCH_REPORT_ARTIFACT_KIND,
                    media_type="application/json",
                    storage_uri="inline://art-cit",
                    content_sha256=digest,
                    status=ArtifactStatus.FINAL.value,
                    trust="derived_untrusted",
                    producer="direct_execution_service",
                    producer_kind="system",
                    metadata_={"content": raw_text},
                    created_at=NOW,
                    updated_at=NOW,
                )
            )
            session.add(
                AgentArtifact(
                    artifact_id="snap-cit",
                    run_id="run-cit",
                    task_id="task-cit",
                    organization_id=ORG_ID,
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri="inline://snap-cit",
                    content_sha256=ev_post_sha,
                    status=ArtifactStatus.FINAL.value,
                    trust="external_untrusted",
                    producer="search",
                    producer_kind="system",
                    created_at=NOW,
                    updated_at=NOW,
                )
            )
            for ev_id, ev_sha, loc_start, loc_end in (
                ("ev-post", ev_post_sha, 0, 20),
                ("ev-wrong", ev_wrong_sha, 20, 40),
            ):
                session.add(
                    AgentEvidence(
                        evidence_id=ev_id,
                        run_id="run-cit",
                        task_id="task-cit",
                        organization_id=ORG_ID,
                        source_type="academic",
                        source_uri=f"https://example.test/{ev_id}",
                        snapshot_artifact_id="snap-cit",
                        content_sha256=ev_sha,
                        locator=f"char:{loc_start}-{loc_end}",
                        locator_scheme="char",
                        locator_start=loc_start,
                        locator_end=loc_end,
                        trust="external_untrusted",
                        producer_kind="system",
                        parent_evidence_ids=[],
                        acquired_at=NOW,
                    )
                )
            session.add_all(
                [
                    AgentClaimSupport(
                        claim_support_id="cs-cit-planted",
                        run_id="run-cit",
                        artifact_id="art-cit",
                        claim_id=orig_planted_claim.claim_id,
                        organization_id=ORG_ID,
                        claim_text=orig_planted_claim.text,
                        status="supported",
                        evidence_ids=["ev-wrong"],
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="fixture.claim_support",
                        evaluator_version="1",
                        producer_kind="system",
                        explanation="historical verifier claim",
                        evaluated_at=NOW,
                        recorded_at=NOW,
                    ),
                    # Colliding historical row at the NEW public offset with DIFFERENT text
                    # must NOT steal evidence binding from the shifted post-verification claim.
                    AgentClaimSupport(
                        claim_support_id="cs-cit-collision",
                        run_id="run-cit",
                        artifact_id="art-cit",
                        claim_id=pub_post_claim.claim_id,
                        organization_id=ORG_ID,
                        claim_text="Unrelated text that lived at this offset before projection.",
                        status="supported",
                        evidence_ids=["ev-wrong"],
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="fixture.claim_support",
                        evaluator_version="1",
                        producer_kind="system",
                        explanation="colliding historical offset",
                        evaluated_at=NOW,
                        recorded_at=NOW,
                    ),
                    AgentClaimSupport(
                        claim_support_id="cs-cit-post",
                        run_id="run-cit",
                        artifact_id="art-cit",
                        claim_id=orig_post_claim.claim_id,
                        organization_id=ORG_ID,
                        claim_text=orig_post_claim.text,
                        status="supported",
                        evidence_ids=["ev-post"],
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="fixture.claim_support",
                        evaluator_version="1",
                        producer_kind="system",
                        explanation="historical post-verification supported claim",
                        evaluated_at=NOW,
                        recorded_at=NOW,
                    ),
                ]
            )
            await session.commit()

        def _metadata_source(
            digests: dict[str, str],
        ) -> dict[str, list[MetadataCandidate]]:
            del digests
            return {
                "ev-post": [
                    MetadataCandidate(
                        field=CitationField.AUTHOR,
                        value="Walker",
                        position=0,
                        provenance=MetadataProvenance.REGISTRY,
                        evidence_id="ev-post",
                    ),
                    MetadataCandidate(
                        field=CitationField.YEAR,
                        value="2024",
                        position=0,
                        provenance=MetadataProvenance.REGISTRY,
                        evidence_id="ev-post",
                    ),
                    MetadataCandidate(
                        field=CitationField.DOI,
                        value="10.1234/sleep.2024",
                        position=0,
                        provenance=MetadataProvenance.REGISTRY,
                        evidence_id="ev-post",
                    ),
                ],
                "ev-wrong": [
                    MetadataCandidate(
                        field=CitationField.AUTHOR,
                        value="Wrong",
                        position=0,
                        provenance=MetadataProvenance.REGISTRY,
                        evidence_id="ev-wrong",
                    ),
                    MetadataCandidate(
                        field=CitationField.YEAR,
                        value="1999",
                        position=0,
                        provenance=MetadataProvenance.REGISTRY,
                        evidence_id="ev-wrong",
                    ),
                    MetadataCandidate(
                        field=CitationField.DOI,
                        value="10.1234/wrong.1999",
                        position=0,
                        provenance=MetadataProvenance.REGISTRY,
                        evidence_id="ev-wrong",
                    ),
                ],
            }

        async with factory() as session:
            bound = await bind_run_citations(
                session,
                run_id="run-cit",
                organization_id=ORG_ID,
                metadata_source=_metadata_source,  # type: ignore[arg-type]
            )

        assert bound is not None
        assert PLANTED_ISSUE not in bound.result.rendered_text
        assert [r.evidence_id for r in bound.minted] == ["ev-post"]
        assert [r.claim_id for r in bound.minted] == [pub_post_claim.claim_id]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_research_report_without_source_bytes_withholds_persisted_claims_on_all_surfaces() -> (
    None
):
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
    )
    from src.models.db.artifact import AgentArtifact
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.run_lifecycle import AgentRun

    engine, factory = await _sqlite_claim_session_factory()
    try:
        async with factory() as session:
            for run_id, art_id, metadata in (
                ("run-empty-meta", "art-empty-meta", {}),
                ("run-none-meta", "art-none-meta", None),
            ):
                session.add(
                    AgentRun(
                        run_id=run_id,
                        tenant_id=str(ORG_ID),
                        organization_id=ORG_ID,
                        workflow_definition_id="research.verified-synthesis",
                        workflow_definition_version="2",
                        routing_policy_id="rp-1",
                        routing_policy_version="1",
                        idempotency_key=f"idem-{run_id}",
                        requested_by="user-1",
                        status="succeeded",
                    )
                )
                session.add(
                    AgentArtifact(
                        artifact_id=art_id,
                        run_id=run_id,
                        organization_id=ORG_ID,
                        kind=RESEARCH_REPORT_ARTIFACT_KIND,
                        media_type="application/json",
                        storage_uri=f"inline://{art_id}",
                        content_sha256="a" * 64,
                        status=ArtifactStatus.FINAL.value,
                        trust="derived_untrusted",
                        producer="direct_execution_service",
                        producer_kind="system",
                        metadata_=metadata,
                        created_at=NOW,
                        updated_at=NOW,
                    )
                )
                session.add(
                    AgentClaimSupport(
                        claim_support_id=f"cs-{run_id}",
                        run_id=run_id,
                        artifact_id=art_id,
                        claim_id="char:0-50",
                        organization_id=ORG_ID,
                        claim_text=f"Persisted verifier claim: {PLANTED_ISSUE}",
                        status="supported",
                        evidence_ids=["ev-verifier"],
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="fixture.claim_support",
                        evaluator_version="1",
                        producer_kind="system",
                        explanation="historical verifier row",
                        evaluated_at=NOW,
                        recorded_at=NOW,
                    )
                )
            await session.commit()

        class _Backend:
            def __init__(self, target_run: str) -> None:
                self._target_run = target_run

            async def get_execution_results(
                self, execution_id: str, *, organization_id: str | None = None
            ) -> dict[str, Any]:
                del execution_id, organization_id
                return {"summary": "public output"}

            async def get_execution_status(
                self, execution_id: str, *, organization_id: str | None = None
            ) -> Any:
                del execution_id, organization_id
                return SimpleNamespace(run_id=self._target_run)

        for run_id in ("run-empty-meta", "run-none-meta"):
            async with factory() as session:
                svc = RunReadService(session, str(ORG_ID))
                artifacts = await svc.artifacts(run_id, limit=10)
                evals = await svc.evaluations(run_id, limit=10)
            assert artifacts.items[0].claims == [], run_id
            assert artifacts.items[0].evidence_ids == [], run_id
            assert evals.claim_supports == [], run_id
            assert PLANTED_ISSUE not in artifacts.model_dump_json(), run_id
            assert PLANTED_ISSUE not in evals.model_dump_json(), run_id

            mcp_payload = await build_research_results_payload(
                compose_application_research_kernel(_Backend(run_id)),  # type: ignore[arg-type]
                f"exec-{run_id}",
                organization_id=str(ORG_ID),
                session_factory=factory,
            )
            assert mcp_payload is not None
            assert mcp_payload["claim_verdicts"]["claims"] == [], run_id
            assert mcp_payload["claim_verdicts"]["counts"]["supported"] == 0, run_id
            assert PLANTED_ISSUE not in json.dumps(mcp_payload), run_id
    finally:
        await engine.dispose()


def test_duplicate_sentence_matches_by_surviving_occurrence_and_withholds_ambiguous() -> (
    None
):
    from src.api.services.run_read_service import (
        match_claim_rows_to_public_inventory,
        public_claim_support_rows,
        public_report_text,
    )
    from src.core.claims.materiality import build_inventory

    duplicate = "Sleep consolidation improves delayed recall across cohorts."
    payload = {
        "draft": {"content": f"Draft lead sentence. {duplicate} Draft tail sentence."},
        "verification": {
            "draft": {
                "verdict": "revise",
                "rounds": 2,
                "issues": [f"Verifier lead sentence. {duplicate} Verifier tail."],
            }
        },
        "z_body": {"content": f"Body lead sentence. {duplicate} Body tail sentence."},
    }
    original_text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    public_text = public_report_text(original_text)
    orig_inv = build_inventory(
        artifact_id="art-dup",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=original_text,
    )
    pub_inv = build_inventory(
        artifact_id="art-dup",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=public_text,
    )

    orig_dups = [c for c in orig_inv.claims if c.text.strip() == duplicate]
    pub_dups = [c for c in pub_inv.claims if c.text.strip() == duplicate]
    assert len(orig_dups) == 3, orig_dups
    assert len(pub_dups) == 2, pub_dups
    orig_draft_claim, orig_verif_claim, orig_body_claim = orig_dups
    pub_draft_claim, pub_body_claim = pub_dups
    assert orig_draft_claim.claim_id == pub_draft_claim.claim_id
    assert orig_body_claim.claim_id != pub_body_claim.claim_id

    def _row(claim_id: str, text: str, evidence_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            artifact_id="art-dup",
            claim_id=claim_id,
            claim_text=text,
            status="supported",
            evidence_ids=[evidence_id],
        )

    verif_row = _row(orig_verif_claim.claim_id, orig_verif_claim.text, "ev-verifier")
    draft_row = _row(orig_draft_claim.claim_id, orig_draft_claim.text, "ev-draft")
    body_row = _row(orig_body_claim.claim_id, orig_body_claim.text, "ev-body")

    # 1. Verifier-only row must NEVER attach its evidence to either public occurrence.
    verif_only = match_claim_rows_to_public_inventory(
        [verif_row],
        public_inventory=pub_inv,
        original_text=original_text,
        public_text=public_text,
    )
    assert verif_only == {}
    artifact_row = _make_artifact_row(
        artifact_id="art-dup", metadata={"content": original_text}
    )
    assert public_claim_support_rows([verif_row], {"art-dup": artifact_row}) == []

    # 2. Identical sentences with distinct evidence keep their own surviving evidence.
    all_matched = match_claim_rows_to_public_inventory(
        [verif_row, draft_row, body_row],
        public_inventory=pub_inv,
        original_text=original_text,
        public_text=public_text,
    )
    assert set(all_matched) == {pub_draft_claim.claim_id, pub_body_claim.claim_id}
    assert all_matched[pub_draft_claim.claim_id].evidence_ids == ["ev-draft"]
    assert all_matched[pub_body_claim.claim_id].evidence_ids == ["ev-body"]

    # 3. Body-only row maps only to the body occurrence, not the earlier draft one.
    body_only = match_claim_rows_to_public_inventory(
        [verif_row, body_row],
        public_inventory=pub_inv,
        original_text=original_text,
        public_text=public_text,
    )
    assert set(body_only) == {pub_body_claim.claim_id}
    assert body_only[pub_body_claim.claim_id].evidence_ids == ["ev-body"]

    # 4. Exact span collision: craft a report where a stripped verifier claim occupies
    #    the exact same char span as the shifted public body claim with identical text.
    base_colliding = {
        "verification": {
            "draft": {
                "verdict": "revise",
                "rounds": 1,
                "issues": [f"Lead. {duplicate} Tail."],
            }
        },
        "z_body": f"Lead. {duplicate} Tail.",
    }
    # Measure shift and pad verifier prefix so orig_verif_span == pub_body_span.
    probe_orig = json.dumps(base_colliding, sort_keys=True, separators=(",", ":"))
    probe_pub = public_report_text(probe_orig)
    probe_orig_inv = build_inventory(
        artifact_id="art-col",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=probe_orig,
    )
    probe_pub_inv = build_inventory(
        artifact_id="art-col",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=probe_pub,
    )
    probe_orig_verif = next(
        c for c in probe_orig_inv.claims if c.text.strip() == duplicate
    )
    probe_pub_body = next(
        c for c in probe_pub_inv.claims if c.text.strip() == duplicate
    )
    gap = probe_pub_body.span[0] - probe_orig_verif.span[0]
    assert gap > 0
    colliding_payload = {
        "verification": {
            "draft": {
                "verdict": "revise",
                "rounds": 1,
                "issues": [f"{'a' * gap}Lead. {duplicate} Tail."],
            }
        },
        "z_body": f"Lead. {duplicate} Tail.",
    }
    col_orig = json.dumps(colliding_payload, sort_keys=True, separators=(",", ":"))
    col_pub = public_report_text(col_orig)
    col_orig_inv = build_inventory(
        artifact_id="art-col",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=col_orig,
    )
    col_pub_inv = build_inventory(
        artifact_id="art-col",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=col_pub,
    )
    col_orig_dups = [c for c in col_orig_inv.claims if c.text.strip() == duplicate]
    col_pub_body = next(c for c in col_pub_inv.claims if c.text.strip() == duplicate)
    assert len(col_orig_dups) == 2
    assert col_orig_dups[0].claim_id == col_pub_body.claim_id, (
        "positive control: verifier span must collide with shifted public body span"
    )
    assert col_orig_dups[1].claim_id != col_pub_body.claim_id
    col_verif_row = _row(
        col_orig_dups[0].claim_id, col_orig_dups[0].text, "ev-verifier-collide"
    )
    col_body_row = _row(col_orig_dups[1].claim_id, col_orig_dups[1].text, "ev-body")
    assert (
        match_claim_rows_to_public_inventory(
            [col_verif_row],
            public_inventory=col_pub_inv,
            original_text=col_orig,
            public_text=col_pub,
        )
        == {}
    )
    # When both the colliding verifier row and the uniquely aligned body row are
    # present, discard only the colliding verifier row and keep the body row.
    for row_pair in ([col_verif_row, col_body_row], [col_body_row, col_verif_row]):
        col_both = match_claim_rows_to_public_inventory(
            row_pair,
            public_inventory=col_pub_inv,
            original_text=col_orig,
            public_text=col_pub,
        )
        assert set(col_both) == {col_pub_body.claim_id}
        assert col_both[col_pub_body.claim_id].evidence_ids == ["ev-body"]

    # 5. Non-canonical (pretty-printed) report with duplicate identical sentences in
    #    the same field cannot align spans unambiguously and must withhold.
    pretty_payload = {
        "verification": {
            "draft": {"verdict": "revise", "rounds": 1, "issues": [PLANTED_ISSUE]}
        },
        "z_body": {"content": f"Lead. {duplicate} Middle. {duplicate} Tail."},
    }
    pretty_orig = json.dumps(pretty_payload, indent=2, sort_keys=False)
    pretty_pub = public_report_text(pretty_orig)
    pretty_orig_inv = build_inventory(
        artifact_id="art-pretty",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=pretty_orig,
    )
    pretty_pub_inv = build_inventory(
        artifact_id="art-pretty",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=pretty_pub,
    )
    pretty_dups = [c for c in pretty_orig_inv.claims if c.text.strip() == duplicate]
    assert len(pretty_dups) == 2
    pretty_row = _row(pretty_dups[0].claim_id, pretty_dups[0].text, "ev-ambiguous")
    assert (
        match_claim_rows_to_public_inventory(
            [pretty_row],
            public_inventory=pretty_pub_inv,
            original_text=pretty_orig,
            public_text=pretty_pub,
        )
        == {}
    )


@pytest.mark.asyncio
async def test_oversized_digest_valid_report_omits_inline_content_but_preserves_claim_verdicts() -> (
    None
):
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
    )
    from src.api.services.run_read_service import (
        MAX_INLINE_ARTIFACT_CONTENT_BYTES,
        public_report_text,
    )
    from src.core.claims.materiality import build_inventory
    from src.models.db.artifact import AgentArtifact
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.run_lifecycle import AgentRun

    oversized_payload = {
        "appendix": "x" * (MAX_INLINE_ARTIFACT_CONTENT_BYTES + 16 * 1024),
        "verification": {
            "draft": {
                "verdict": "revise",
                "rounds": 2,
                "issues": [f"1. {PLANTED_ISSUE}. Extra verifier detail."],
            }
        },
        "z_findings": {
            "content": (
                "Oversized lead sentence. "
                "Sleep consolidation improves delayed recall across adult cohorts."
            )
        },
    }
    raw_text = json.dumps(oversized_payload, sort_keys=True, separators=(",", ":"))
    assert len(raw_text.encode("utf-8")) > MAX_INLINE_ARTIFACT_CONTENT_BYTES
    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

    public_text = public_report_text(raw_text)
    public_inv = build_inventory(
        artifact_id="art-large",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=public_text,
    )
    original_inv = build_inventory(
        artifact_id="art-large",
        artifact_kind=RESEARCH_REPORT_ARTIFACT_KIND,
        source=raw_text,
    )
    public_claim = next(
        c
        for c in public_inv.claims
        if "Sleep consolidation improves delayed recall" in c.text
    )
    planted_claim = next(c for c in original_inv.claims if PLANTED_ISSUE in c.text)

    engine, factory = await _sqlite_claim_session_factory()
    try:
        async with factory() as session:
            session.add(
                AgentRun(
                    run_id="run-large",
                    tenant_id=str(ORG_ID),
                    organization_id=ORG_ID,
                    workflow_definition_id="research.verified-synthesis",
                    workflow_definition_version="2",
                    routing_policy_id="rp-1",
                    routing_policy_version="1",
                    idempotency_key="idem-large",
                    requested_by="user-1",
                    status="succeeded",
                )
            )
            session.add(
                AgentArtifact(
                    artifact_id="art-large",
                    run_id="run-large",
                    organization_id=ORG_ID,
                    kind=RESEARCH_REPORT_ARTIFACT_KIND,
                    media_type="application/json",
                    storage_uri="inline://art-large",
                    content_sha256=digest,
                    status=ArtifactStatus.FINAL.value,
                    trust="derived_untrusted",
                    producer="direct_execution_service",
                    producer_kind="system",
                    metadata_={"content": raw_text},
                    created_at=NOW,
                    updated_at=NOW,
                )
            )
            session.add_all(
                [
                    AgentClaimSupport(
                        claim_support_id="cs-large-public",
                        run_id="run-large",
                        artifact_id="art-large",
                        claim_id=public_claim.claim_id,
                        organization_id=ORG_ID,
                        claim_text=public_claim.text,
                        status="supported",
                        evidence_ids=["ev-large"],
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="fixture.claim_support",
                        evaluator_version="1",
                        producer_kind="system",
                        explanation="oversized report claim",
                        evaluated_at=NOW,
                        recorded_at=NOW,
                    ),
                    AgentClaimSupport(
                        claim_support_id="cs-large-planted",
                        run_id="run-large",
                        artifact_id="art-large",
                        claim_id=planted_claim.claim_id,
                        organization_id=ORG_ID,
                        claim_text=planted_claim.text,
                        status="supported",
                        evidence_ids=["ev-verifier"],
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="fixture.claim_support",
                        evaluator_version="1",
                        producer_kind="system",
                        explanation="verifier claim in oversized report",
                        evaluated_at=NOW,
                        recorded_at=NOW,
                    ),
                ]
            )
            await session.commit()

        async with factory() as session:
            svc = RunReadService(session, str(ORG_ID))
            artifacts = await svc.artifacts("run-large", limit=10)
            evals = await svc.evaluations("run-large", limit=10)

        view = artifacts.items[0]
        assert view.content is None
        assert view.content_projection == "stored"
        assert [c.claim_text for c in view.claims] == [public_claim.text]
        assert view.evidence_ids == ["ev-large"]
        assert [c.claim_text for c in evals.claim_supports] == [public_claim.text]
        assert PLANTED_ISSUE not in artifacts.model_dump_json()
        assert PLANTED_ISSUE not in evals.model_dump_json()

        class _Backend:
            async def get_execution_results(
                self, execution_id: str, *, organization_id: str | None = None
            ) -> dict[str, Any]:
                del execution_id, organization_id
                return {"summary": "oversized"}

            async def get_execution_status(
                self, execution_id: str, *, organization_id: str | None = None
            ) -> Any:
                del execution_id, organization_id
                return SimpleNamespace(run_id="run-large")

        mcp_payload = await build_research_results_payload(
            compose_application_research_kernel(_Backend()),  # type: ignore[arg-type]
            "exec-large",
            organization_id=str(ORG_ID),
            session_factory=factory,
        )
        assert mcp_payload is not None
        assert [c["claim_text"] for c in mcp_payload["claim_verdicts"]["claims"]] == [
            public_claim.text
        ]
        assert mcp_payload["claim_verdicts"]["counts"]["supported"] == 1
        assert PLANTED_ISSUE not in json.dumps(mcp_payload)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_daily_spend_cap_failure_code_survives_status_and_results_reads() -> None:
    from src.api.routes import query_api
    from src.api.services.direct_execution_service import (
        DirectExecutionService,
        ExecutionStatus,
    )
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
        execution_status_payload,
    )
    from src.core.budget import DailySpendCapExceededError
    from src.middleware.tenant_context import TenantContext

    planted_error = "PLANTED-CAP-ERR internal account ledger detail"
    service = DirectExecutionService.__new__(DirectExecutionService)
    service.active_executions = {
        "exec-daily-cap": ExecutionStatus(
            execution_id="exec-daily-cap",
            project_id=str(uuid.uuid4()),
            status="failed",
            organization_id=str(ORG_ID),
            run_id="run-daily-cap",
            errors=[planted_error],
            failure_code=DailySpendCapExceededError.code,
        )
    }
    kernel = compose_application_research_kernel(service)
    tenant = TenantContext(user_id=str(uuid.uuid4()), organization_id=str(ORG_ID))

    rest_status = await query_api.get_execution_status("exec-daily-cap", kernel, tenant)
    mcp_status = execution_status_payload(
        "exec-daily-cap", service.active_executions["exec-daily-cap"]
    )
    rest_results = await query_api.get_execution_results(
        "exec-daily-cap", kernel, tenant
    )
    mcp_results = await build_research_results_payload(
        kernel, "exec-daily-cap", organization_id=str(ORG_ID), session_factory=None
    )
    assert mcp_results is not None
    for payload in (rest_status, mcp_status, rest_results, mcp_results):
        assert planted_error not in json.dumps(payload)
    assert rest_status["errors"] == ["DAILY_SPEND_CAP_EXCEEDED"]
    assert mcp_status["errors"] == ["DAILY_SPEND_CAP_EXCEEDED"]
    assert rest_results["details"] == ["DAILY_SPEND_CAP_EXCEEDED"]
    assert mcp_results["results"]["details"] == ["DAILY_SPEND_CAP_EXCEEDED"]


@pytest.mark.asyncio
async def test_allowlisted_failure_code_survives_execution_rehydration() -> None:
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

    from src.api.routes import query_api
    from src.api.services.direct_execution_service import (
        DirectExecutionService,
        DurableWriteOutcome,
        ExecutionStatus,
    )
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
        execution_status_payload,
    )
    from src.core.contracts import (
        Attempt,
        AttemptStatus,
        Run,
        RunStatus,
        Task,
        TaskStatus,
    )
    from src.middleware.tenant_context import TenantContext
    from src.models.db.capability import AgentCapabilityGrant
    from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
    from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        for model in (
            AgentRun,
            AgentRunTask,
            AgentTaskAttempt,
            AgentRunEvent,
            AgentRunEventOutbox,
            AgentCapabilityGrant,
            AgentRunConfigSnapshot,
        ):
            await conn.run_sync(model.__table__.create)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    planted_error = "PLANTED-REHYDRATE-ERR postgres://secret@db/cerebro"
    tenant = TenantContext(user_id=str(uuid.uuid4()), organization_id=str(ORG_ID))

    try:
        for idx, code in enumerate(("BUDGET_EXCEEDED", "DAILY_SPEND_CAP_EXCEEDED")):
            run_id = f"run-rehydrate-{idx}"
            task_id = f"task-rehydrate-{idx}"
            attempt_id = f"attempt-rehydrate-{idx}"
            exec_id = f"exec-rehydrate-{idx}"
            project_id = str(uuid.uuid4())

            run = Run(
                run_id=run_id,
                tenant_id=str(ORG_ID),
                workflow_definition_id="research.verified-synthesis",
                workflow_definition_version="2",
                routing_policy_id="rp-1",
                routing_policy_version="1",
                idempotency_key=f"idem-{run_id}",
                requested_by="user-1",
                status=RunStatus.RUNNING,
                created_at=NOW,
                updated_at=NOW,
                started_at=NOW,
            )
            task = Task(
                task_id=task_id,
                run_id=run_id,
                task_key=exec_id,
                task_type="research",
                objective="test rehydration",
                idempotency_key=f"task-idem-{run_id}",
                input={"project_id": project_id},
                status=TaskStatus.RUNNING,
                created_at=NOW,
                updated_at=NOW,
                started_at=NOW,
            )
            attempt = Attempt(
                attempt_id=attempt_id,
                task_id=task_id,
                ordinal=1,
                idempotency_key=f"attempt-idem-{run_id}",
                status=AttemptStatus.RUNNING,
                created_at=NOW,
                updated_at=NOW,
                started_at=NOW,
            )

            async with factory() as session:
                session.add(
                    AgentRun(
                        run_id=run_id,
                        tenant_id=str(ORG_ID),
                        organization_id=ORG_ID,
                        workflow_definition_id="research.verified-synthesis",
                        workflow_definition_version="2",
                        routing_policy_id="rp-1",
                        routing_policy_version="1",
                        idempotency_key=f"idem-{run_id}",
                        requested_by="user-1",
                        status=RunStatus.RUNNING.value,
                        created_at=NOW,
                        updated_at=NOW,
                        started_at=NOW,
                    )
                )
                session.add(
                    AgentRunTask(
                        task_id=task_id,
                        run_id=run_id,
                        organization_id=ORG_ID,
                        task_key=exec_id,
                        task_type="research",
                        objective="test rehydration",
                        idempotency_key=f"task-idem-{run_id}",
                        input={"project_id": project_id},
                        status=TaskStatus.RUNNING.value,
                        created_at=NOW,
                        updated_at=NOW,
                        started_at=NOW,
                    )
                )
                session.add(
                    AgentTaskAttempt(
                        attempt_id=attempt_id,
                        task_id=task_id,
                        run_id=run_id,
                        organization_id=ORG_ID,
                        ordinal=1,
                        idempotency_key=f"attempt-idem-{run_id}",
                        status=AttemptStatus.RUNNING.value,
                        created_at=NOW,
                        updated_at=NOW,
                        started_at=NOW,
                    )
                )
                await session.commit()

            live_service = DirectExecutionService(session_factory=factory)
            live_status = ExecutionStatus(
                execution_id=exec_id,
                project_id=project_id,
                status="failed",
                current_phase="failed",
                organization_id=str(ORG_ID),
                run_id=run_id,
                errors=[planted_error],
                failure_code=code,
            )
            live_status._run = run
            live_status._task = task
            live_status._attempt = attempt
            live_service.active_executions[exec_id] = live_status

            outcome = await live_service._persist_transition(
                live_status,
                run_target=RunStatus.FAILED,
                task_target=TaskStatus.FAILED,
                attempt_target=AttemptStatus.FAILED,
                event_type="run.budget_exceeded",
                payload={"code": code},
                reason=planted_error,
                fenced=False,
            )
            assert outcome is DurableWriteOutcome.RECORDED

            live_kernel = compose_application_research_kernel(live_service)
            before_rest_status = await query_api.get_execution_status(
                exec_id, live_kernel, tenant
            )
            before_mcp_status = execution_status_payload(exec_id, live_status)
            before_rest_results = await query_api.get_execution_results(
                exec_id, live_kernel, tenant
            )
            before_mcp_results = await build_research_results_payload(
                live_kernel,
                exec_id,
                organization_id=str(ORG_ID),
                session_factory=None,
            )
            assert before_mcp_results is not None

            # Rehydrate into a brand-new service with empty active_executions.
            fresh_service = DirectExecutionService(session_factory=factory)
            async with factory() as session:
                repo = RunLifecycleRepository(session)
                run_row = await repo.get_run(run_id, organization_id=ORG_ID)
                assert run_row is not None
                rehydrated = await fresh_service._rehydrate_execution(repo, run_row)
            assert rehydrated is not None
            assert rehydrated.failure_code == code
            fresh_service.active_executions[exec_id] = rehydrated

            fresh_kernel = compose_application_research_kernel(fresh_service)
            after_rest_status = await query_api.get_execution_status(
                exec_id, fresh_kernel, tenant
            )
            after_mcp_status = execution_status_payload(exec_id, rehydrated)
            after_rest_results = await query_api.get_execution_results(
                exec_id, fresh_kernel, tenant
            )
            after_mcp_results = await build_research_results_payload(
                fresh_kernel,
                exec_id,
                organization_id=str(ORG_ID),
                session_factory=None,
            )
            assert after_mcp_results is not None

            assert before_rest_status["errors"] == [code]
            assert after_rest_status["errors"] == before_rest_status["errors"]
            assert after_mcp_status["errors"] == before_mcp_status["errors"]
            assert after_rest_results["details"] == before_rest_results["details"]
            assert (
                after_mcp_results["results"]["details"]
                == before_mcp_results["results"]["details"]
            )
            for payload in (
                after_rest_status,
                after_mcp_status,
                after_rest_results,
                after_mcp_results,
            ):
                assert planted_error not in json.dumps(payload)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_build_research_results_payload_preserves_v2_verdicts_via_tenant_snapshot() -> (
    None
):
    from src.api.services.direct_execution_service import (
        DirectExecutionService,
        ExecutionStatus,
    )
    from src.api.services.research_kernel import (
        build_research_results_payload,
        compose_application_research_kernel,
    )
    from src.core.claims.research_report import (
        INVENTORY_VERSION_METADATA_KEY,
        REPORT_INVENTORY_VERSION,
        REPORT_VERSION_METADATA_KEY,
        RESEARCH_REPORT_V2_VERSION,
        build_worker_report_findings,
        canonical_json,
        parse_research_report,
    )
    from src.models.db.artifact import AgentArtifact
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask
    from src.services.prompts.agent_prompts import get_report_version_pin

    claim_text = (
        "Sleep consolidation stabilizes declarative memory traces across trials."
    )
    finding_sources = [
        {
            "finding": claim_text,
            "refs": ["E1"],
            "evidence_ids": ["ev-v2-1"],
            "passage_tokens": ["P1"],
            "passage_bindings": [
                {
                    "token": "P1",
                    "source_index": 1,
                    "passage_index": 1,
                    "source_ref": "E1",
                    "evidence_id": "ev-v2-1",
                    "locator": "bytes:0-12",
                    "excerpt_sha256": hashlib.sha256(b"passage-body").hexdigest(),
                }
            ],
            "unresolved_refs": [],
        }
    ]
    raw_payload = {
        "literature_review": {
            REPORT_VERSION_METADATA_KEY: RESEARCH_REPORT_V2_VERSION,
            INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
            "key_findings": [claim_text],
            "finding_sources": finding_sources,
            "report_findings": build_worker_report_findings(finding_sources),
        }
    }
    raw_text = canonical_json(raw_payload)
    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    pinned_v2 = {"components": [get_report_version_pin("v2").model_dump(mode="json")]}

    engine, factory = await _sqlite_claim_session_factory()
    other_org = uuid.uuid4()
    try:
        parsed_ok = parse_research_report(
            raw_text,
            artifact_id="art-v2-ok",
            expected_raw_artifact_sha256=digest,
        )
        (v2_claim_ok,) = parsed_ok.inventory.claims

        parsed_cross = parse_research_report(
            raw_text,
            artifact_id="art-v2-cross",
            expected_raw_artifact_sha256=digest,
        )
        (v2_claim_cross,) = parsed_cross.inventory.claims

        async with factory() as session:
            for run_id, task_id, art_id, claim, snap_org in (
                ("run-v2-ok", "task-v2-ok", "art-v2-ok", v2_claim_ok, ORG_ID),
                (
                    "run-v2-cross",
                    "task-v2-cross",
                    "art-v2-cross",
                    v2_claim_cross,
                    other_org,
                ),
            ):
                session.add(
                    AgentRun(
                        run_id=run_id,
                        tenant_id=str(ORG_ID),
                        organization_id=ORG_ID,
                        workflow_definition_id="wf",
                        workflow_definition_version="1",
                        routing_policy_id="rp",
                        routing_policy_version="1",
                        idempotency_key=f"idem-{run_id}",
                        requested_by="tester",
                        status="succeeded",
                    )
                )
                session.add(
                    AgentRunConfigSnapshot(
                        config_snapshot_id=f"cfg-{run_id}",
                        run_id=run_id,
                        tenant_id=str(snap_org),
                        organization_id=snap_org,
                        authority_id="auth-1",
                        authority_version="1.0.0",
                        workflow_definition_id="wf",
                        workflow_definition_version="1",
                        routing_policy_id="rp",
                        routing_policy_version="1",
                        pinned_versions=pinned_v2,
                        configuration={},
                        content_sha256=digest,
                    )
                )
                session.add(
                    AgentRunTask(
                        task_id=task_id,
                        run_id=run_id,
                        organization_id=ORG_ID,
                        task_key="t1",
                        task_type="research",
                        objective="v2 verdicts",
                        idempotency_key=f"task-idem-{run_id}",
                        status="succeeded",
                    )
                )
                session.add(
                    AgentArtifact(
                        artifact_id=art_id,
                        run_id=run_id,
                        task_id=task_id,
                        organization_id=ORG_ID,
                        kind=RESEARCH_REPORT_ARTIFACT_KIND,
                        media_type="application/json",
                        storage_uri=f"inline://{art_id}",
                        content_sha256=digest,
                        status=ArtifactStatus.FINAL.value,
                        trust="derived_untrusted",
                        producer="direct_execution_service",
                        producer_kind="system",
                        metadata_={
                            "content": raw_text,
                            REPORT_VERSION_METADATA_KEY: RESEARCH_REPORT_V2_VERSION,
                            INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
                        },
                        created_at=NOW,
                        updated_at=NOW,
                    )
                )
                session.add(
                    AgentClaimSupport(
                        claim_support_id=f"cs-{run_id}",
                        run_id=run_id,
                        artifact_id=art_id,
                        organization_id=ORG_ID,
                        claim_id=claim.claim_id,
                        claim_text=claim.text,
                        status="supported",
                        evidence_ids=["ev-v2-1"],
                        evidence_count=1,
                        evaluator_id="judge.v2",
                        evaluator_version="1.0",
                        producer_kind="system",
                        explanation="Verified against passage.",
                        evaluated_at=NOW,
                    )
                )
            await session.commit()

        service = DirectExecutionService.__new__(DirectExecutionService)
        service.active_executions = {
            "exec-v2-ok": ExecutionStatus(
                execution_id="exec-v2-ok",
                project_id=str(uuid.uuid4()),
                status="completed",
                organization_id=str(ORG_ID),
                run_id="run-v2-ok",
                final_output=raw_payload,
            ),
            "exec-v2-cross": ExecutionStatus(
                execution_id="exec-v2-cross",
                project_id=str(uuid.uuid4()),
                status="completed",
                organization_id=str(ORG_ID),
                run_id="run-v2-cross",
                final_output=raw_payload,
            ),
        }
        kernel = compose_application_research_kernel(service)

        async with factory() as session:
            read_svc = RunReadService(session, str(ORG_ID))
            rest_eval_ok = await read_svc.evaluations("run-v2-ok", limit=10)
            rest_eval_cross = await read_svc.evaluations("run-v2-cross", limit=10)

        mcp_ok = await build_research_results_payload(
            kernel,
            "exec-v2-ok",
            organization_id=str(ORG_ID),
            session_factory=factory,
        )
        mcp_cross = await build_research_results_payload(
            kernel,
            "exec-v2-cross",
            organization_id=str(ORG_ID),
            session_factory=factory,
        )

        assert mcp_ok is not None
        assert len(rest_eval_ok.claim_supports) == 1
        assert mcp_ok["claim_verdicts"]["verified"] is True
        assert mcp_ok["claim_verdicts"]["status"] == "verified"
        assert mcp_ok["claim_verdicts"]["counts"]["supported"] == 1
        assert [c["claim_id"] for c in mcp_ok["claim_verdicts"]["claims"]] == [
            c.claim_id for c in rest_eval_ok.claim_supports
        ]
        assert mcp_ok["claim_verdicts"]["claims"][0]["claim_text"] == claim_text

        assert mcp_cross is not None
        assert rest_eval_cross.claim_supports == []
        assert mcp_cross["claim_verdicts"]["verified"] is False
        assert mcp_cross["claim_verdicts"]["status"] == "unverified"
        assert mcp_cross["claim_verdicts"]["claims"] == []
    finally:
        await engine.dispose()
