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
        media_type="application/json",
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

    service._runs = SimpleNamespace(get_run=_get_run)  # type: ignore[assignment]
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
    row = _make_artifact_row(metadata={"content": json.dumps({"narrative": "ok"})})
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
        metadata={
            "content": json.dumps({"narrative": "purged"}),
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
async def test_direct_execution_results_projects_verification_map() -> None:
    from src.api.services.direct_execution_service import (
        DirectExecutionService,
        ExecutionStatus,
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

    results = await service.get_execution_results("exec-1", organization_id=str(ORG_ID))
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

    plain_text = json.dumps({"narrative": "A plain finding."}, sort_keys=True)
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
