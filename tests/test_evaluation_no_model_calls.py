"""Characterization: stand-alone evaluators in the default registry make no model call.

Verifies the full configured registry (claims coverage, fixture claim support,
and every citation dimension) against a seeded run while counting every outbound
call at the shared HTTP transport layer.
"""

import hashlib
import json
import urllib.request
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.claims.citation_validation import DIMENSIONS
from src.core.claims.materiality import build_inventory
from src.core.claims.recording import ClaimSupportRecorder
from src.core.claims.resolution import ClaimSupportResolver
from src.core.config import settings
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    Evidence,
    ProducerKind,
    TrustClassification,
)
from src.core.contracts.redaction import snapshot_digest
from src.core.evaluation.coverage import ClaimsCoverageEvaluator
from src.core.evaluation.dispatcher import EvaluationDispatcher
from src.core.evaluation.fixture_support import FIXTURE_EVALUATOR_ID
from src.core.evaluation.registry import build_default_registry
from src.models.db.base import Base
from src.models.db.claim_support import AgentClaimSupport
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from src.repositories.evidence_repository import EvidenceRepository
from tests.integration.wave4_helpers import seed_run_task_attempt

COVERAGE_EVALUATOR_ID = ClaimsCoverageEvaluator.evaluator_id

NOW = datetime(2026, 12, 24, tzinfo=UTC)
ORG = uuid.UUID("00000000-0000-0000-0000-0000000000ee")
SNAPSHOT = b"Aspirin reduced the risk of stroke in the trial cohort by 18 percent."
REPORT = (
    "Aspirin reduced stroke risk by 18 percent. Zinc cures every cold in every patient."
)
QUOTE = "reduced the risk of stroke in the trial cohort by 18 percent"


def _write_pinned(tmp_path: Path, name: str, payload: object) -> tuple[str, str]:
    text = json.dumps(payload)
    path = tmp_path / name
    path.write_text(text)
    return str(path), hashlib.sha256(text.encode()).hexdigest()


def _install_transport_counter(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    transport_calls: list[str] = []

    async def count_async_httpx(self: Any, request: Any, *args: Any, **kw: Any) -> Any:
        transport_calls.append(
            f"{type(self).__module__}.{type(self).__name__}:{request.url}"
        )
        raise AssertionError(f"unexpected async HTTP call to {request.url}")

    def count_sync_httpx(self: Any, request: Any, *args: Any, **kw: Any) -> Any:
        transport_calls.append(
            f"{type(self).__module__}.{type(self).__name__}:{request.url}"
        )
        raise AssertionError(f"unexpected sync HTTP call to {request.url}")

    def count_urlopen(url: Any, *args: Any, **kw: Any) -> Any:
        transport_calls.append(f"urllib:{url}")
        raise AssertionError(f"unexpected urllib call to {url}")

    monkeypatch.setattr(httpx.AsyncClient, "send", count_async_httpx)
    monkeypatch.setattr(httpx.Client, "send", count_sync_httpx)
    monkeypatch.setattr(httpx2.AsyncClient, "send", count_async_httpx)
    monkeypatch.setattr(httpx2.Client, "send", count_sync_httpx)
    monkeypatch.setattr(urllib.request, "urlopen", count_urlopen)
    return transport_calls


async def test_transport_counter_intercepts_gemini_sdk_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: Gemini SDK async and sync requests reach the transport counter without network."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    transport_calls = _install_transport_counter(monkeypatch)
    chat = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key="test-key",
        max_retries=1,
    )
    with pytest.raises(AssertionError, match="unexpected async HTTP call"):
        await chat.ainvoke("probe-async")
    with pytest.raises(AssertionError, match="unexpected sync HTTP call"):
        chat.invoke("probe-sync")
    assert len(transport_calls) == 2
    assert all("generativelanguage.googleapis.com" in c for c in transport_calls)


async def test_standalone_evaluators_make_zero_transport_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims = [
        c.text
        for c in build_inventory(
            artifact_id="report-1", artifact_kind="research_report", source=REPORT
        ).claims
    ]
    digest = snapshot_digest(SNAPSHOT)
    manifest_payload = {
        "manifest_id": "n15-eval-check",
        "entries": [
            {
                "claim_text": claims[0],
                "status": "supported",
                "evidence_sha256": digest,
                "quote": QUOTE,
                "explanation": "Authored fixture.",
                "authors": ["Smith"],
                "year": "2020",
                "doi": "10.1000/n15-eval",
            },
            {
                "claim_text": claims[1],
                "status": "unsupported",
                "evidence_sha256": digest,
                "quote": QUOTE,
                "explanation": "Authored unsupported.",
            },
        ],
    }
    corpus_payload = [
        {
            "doi": "10.1000/n15-eval",
            "first_author": "Smith",
            "year": 2020,
            "retracted": False,
        }
    ]
    manifest_path, manifest_sha = _write_pinned(
        tmp_path, "manifest.json", manifest_payload
    )
    corpus_path, corpus_sha = _write_pinned(tmp_path, "corpus.json", corpus_payload)
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir()

    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST", manifest_path)
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256", manifest_sha)
    monkeypatch.setattr(settings, "CITATION_CORPUS", corpus_path)
    monkeypatch.setattr(settings, "CITATION_CORPUS_SHA256", corpus_sha)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(snapshot_dir))

    registry = build_default_registry()
    registered_ids = {e.evaluator_id for e in registry.evaluators()}
    expected_ids = {COVERAGE_EVALUATOR_ID, FIXTURE_EVALUATOR_ID, *DIMENSIONS}
    assert registered_ids == expected_ids

    def _restore_utc(target: AgentClaimSupport, _context: Any) -> None:
        if target.evaluated_at is not None and target.evaluated_at.tzinfo is None:
            target.evaluated_at = target.evaluated_at.replace(tzinfo=UTC)

    event.listen(AgentClaimSupport, "load", _restore_utc)
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/eval.db")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)

        store = FilesystemSnapshotStore(root=snapshot_dir)
        async with factory() as session:
            await seed_run_task_attempt(session, organization_id=ORG)
            artifacts = ArtifactRepository(session)
            await artifacts.create_artifact(
                Artifact(
                    artifact_id="snap-1",
                    run_id="run-1",
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri=store.put(SNAPSHOT),
                    content_sha256=digest,
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer="acquisition-tool",
                    created_at=NOW,
                ),
                organization_id=ORG,
            )
            await EvidenceRepository(session).record_evidence(
                Evidence(
                    evidence_id="ev-1",
                    run_id="run-1",
                    task_id="task-1",
                    source_type="web_page",
                    source_uri="https://example.org/trial",
                    snapshot_artifact_id="snap-1",
                    content_sha256=digest,
                    locator=f"char:0-{len(SNAPSHOT)}",
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer_kind=ProducerKind.SYSTEM,
                    acquired_at=NOW,
                ),
                organization_id=ORG,
            )
            await artifacts.create_artifact(
                Artifact(
                    artifact_id="report-1",
                    run_id="run-1",
                    kind="research_report",
                    media_type="application/json",
                    storage_uri="inline://report-1",
                    content_sha256=hashlib.sha256(REPORT.encode()).hexdigest(),
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.DERIVED_UNTRUSTED,
                    producer="direct_execution_service",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=NOW,
                    metadata={"content": REPORT},
                ),
                organization_id=ORG,
            )
            inventory = build_inventory(
                artifact_id="report-1", artifact_kind="research_report", source=REPORT
            )
            counter = iter(range(1, 100))
            resolution = ClaimSupportResolver(
                id_factory=lambda: f"report-1:support-{next(counter)}"
            ).resolve(
                inventory=inventory,
                run_id="run-1",
                verdicts=(),
                resolved_at=NOW - timedelta(seconds=1),
            )
            await ClaimSupportRecorder(ClaimSupportRepository(session)).record(
                resolution, organization_id=ORG
            )
            await session.commit()

        transport_calls = _install_transport_counter(monkeypatch)

        dispatcher = EvaluationDispatcher(
            session_factory=factory, registry=registry, clock=lambda: NOW
        )
        recorded = await dispatcher.evaluate_run(
            run_id="run-1",
            organization_id=ORG,
            trigger="run.succeeded",
            artifact_id="report-1",
        )

        async with factory() as session:
            rows = await EvaluationResultRepository(session).list_evaluations_for_run(
                "run-1", organization_id=ORG, trigger="run.succeeded", limit=100
            )
    finally:
        event.remove(AgentClaimSupport, "load", _restore_utc)
        await engine.dispose()

    assert recorded == len(expected_ids)
    expected_verdicts = dict.fromkeys(expected_ids, "passed")
    assert {r.evaluator_id: r.status for r in rows} == expected_verdicts, [
        (r.evaluator_id, r.status, r.error_code) for r in rows
    ]
    assert transport_calls == []
