"""Unit tests for the ``library.search`` mediated tool, backend, and budget accessors."""

from __future__ import annotations

import json
import math
import socket
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import pytest
from cryptography.fernet import Fernet
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    MCP_TOOL_OUTBOUND_HOSTS,
    MCP_TOOL_SENSITIVITIES,
    TOOL_LIBRARY_SEARCH,
    TOOL_VERSION,
)
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import ToolCallIdentity
from src.core.acquisition.pdf_text import ExtractedText
from src.core.acquisition.resolution import locate
from src.core.acquisition.snapshots import (
    UPLOADED_DOCUMENT_URI_PREFIX,
    FilesystemSnapshotStore,
)
from src.core.acquisition.sources import SourceType
from src.core.budget import BudgetLedger
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    Attempt,
    AttemptStatus,
    CapabilityGrant,
    ExecutionBudget,
    ProducerKind,
    Run,
    RunStatus,
    SensitivityClass,
    Task,
    TaskStatus,
    TrustClassification,
)
from src.core.contracts.redaction import snapshot_digest
from src.core.library.embedder import DEFAULT_EMBEDDING_SPACE, EMBEDDING_DIMENSIONS
from src.core.library.search import (
    LIBRARY_SIMILARITY_CUTOFF,
    LibrarySearchHit,
    LibrarySearchInput,
    LibrarySearchOutput,
    SessionLibrarySearchBackend,
)
from src.core.memory_encryption import MemoryEncryption
from src.core.tools import ToolOutcomeStatus
from src.models.db.base import Base
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.capability_repository import CapabilityRepository
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    PublicPassageRecord,
    UploadPassageRecord,
)
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.tool_invocation_repository import ToolInvocationRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository

NOW = datetime.now(UTC)
SENTINEL = "xylophone-obsidian-sentinel-phrase-9941"
UPLOAD_FILENAME = "secret-manuscript-draft-9941.pdf"


def _unit_vec(axis: int, weight: float = 1.0, secondary: int = 1) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[axis] = weight
    if weight < 1.0:
        vec[secondary] = math.sqrt(max(0.0, 1.0 - weight * weight))
    return vec


class _FixedEmbedder:
    def __init__(
        self,
        vector: list[float],
        *,
        embedding_space: str = DEFAULT_EMBEDDING_SPACE,
    ) -> None:
        self._vector = vector
        self.embedding_space = embedding_space

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(self._vector) for _ in texts]


async def _make_db(
    tmp_path: Path, name: str = "l3_tool.db"
) -> tuple[async_sessionmaker[AsyncSession], Any]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/{name}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(engine, expire_on_commit=False), engine


async def _seed_run_chain(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    org_id: uuid.UUID,
    run_id: str,
    task_id: str,
    attempt_id: str,
    requested_by: str,
    grant_library: bool = True,
) -> list[CapabilityGrant]:
    grants: list[CapabilityGrant] = []
    if grant_library:
        grants.append(
            CapabilityGrant(
                grant_id=f"grant-lib-{run_id}",
                run_id=run_id,
                task_id=task_id,
                tool_name=TOOL_LIBRARY_SEARCH,
                tool_versions=(TOOL_VERSION,),
                capability_scope=f"plan-issued:{TOOL_LIBRARY_SEARCH}",
                sensitivity=SensitivityClass.READ_ONLY,
                max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
                allowed_hosts=(),
                requires_approval=False,
                issued_at=NOW - timedelta(minutes=1),
                expires_at=NOW + timedelta(hours=1),
            )
        )
    async with session_factory() as session:
        repo = RunLifecycleRepository(session)
        await repo.create_run(
            Run(
                run_id=run_id,
                tenant_id=str(org_id),
                workflow_definition_id="research.single-worker",
                workflow_definition_version="1",
                routing_policy_id="research.single-worker.policy",
                routing_policy_version="1",
                idempotency_key=f"idem-{run_id}",
                requested_by=requested_by,
                status=RunStatus.RUNNING,
                created_at=NOW,
                updated_at=NOW,
                started_at=NOW,
            ),
            organization_id=org_id,
        )
        await repo.create_task(
            Task(
                task_id=task_id,
                run_id=run_id,
                task_key="lit",
                task_type="literature_review",
                objective="Test objective",
                idempotency_key=f"idem-{task_id}",
                assigned_worker_type="literature_review",
                status=TaskStatus.RUNNING,
                created_at=NOW,
                updated_at=NOW,
                started_at=NOW,
            ),
            organization_id=org_id,
        )
        await repo.create_attempt(
            Attempt(
                attempt_id=attempt_id,
                task_id=task_id,
                ordinal=1,
                idempotency_key=f"idem-{attempt_id}",
                status=AttemptStatus.RUNNING,
                created_at=NOW,
                updated_at=NOW,
                started_at=NOW,
            ),
            run_id=run_id,
            organization_id=org_id,
        )
        cap_repo = CapabilityRepository(session)
        for grant in grants:
            await cap_repo.create_grant(grant, organization_id=org_id)
        await session.commit()
    return grants


def _make_cipher() -> MemoryEncryption:
    return MemoryEncryption(key=Fernet.generate_key().decode())


async def _seed_upload(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    cipher: MemoryEncryption,
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    text: str,
    filename: str = UPLOAD_FILENAME,
    expires_at: datetime | None = None,
) -> tuple[uuid.UUID, str]:
    text_sha = snapshot_digest(text.encode("utf-8"))
    extracted = ExtractedText(
        text=text,
        pages=(),
        text_sha256=text_sha,
        source_sha256=text_sha,
    )
    async with session_factory() as session:
        row = await UploadedDocumentRepository(session, cipher).create(
            organization_id=org_id,
            user_id=user_id,
            filename=filename,
            media_type="plain",
            extracted=extracted,
            extractor_version="test-1",
            invisible_chars_removed=0,
            declared_authors=["Author"],
            expires_at=expires_at or (NOW + timedelta(days=7)),
        )
        await session.commit()
        return row.id, text_sha


class TestLibrarySearchToolSpec:
    def test_tool_registered_local_read_only_with_closed_typed_models(self) -> None:
        integration = MCPIntegration(enable_fallback=False)
        spec = integration.boundary.specification(TOOL_LIBRARY_SEARCH)

        assert TOOL_LIBRARY_SEARCH == "library.search"
        assert spec.sensitivity is SensitivityClass.READ_ONLY
        assert spec.outbound_hosts == ()
        assert MCP_TOOL_SENSITIVITIES[TOOL_LIBRARY_SEARCH] is SensitivityClass.READ_ONLY
        assert MCP_TOOL_OUTBOUND_HOSTS[TOOL_LIBRARY_SEARCH] == ()
        assert spec.input_model is LibrarySearchInput
        assert spec.output_model is LibrarySearchOutput

        # Test 17: input model is closed and has no user_id or document_id field.
        assert LibrarySearchInput.model_config.get("extra") == "forbid"
        field_names = set(LibrarySearchInput.model_fields)
        assert not any("user" in name or "document" in name for name in field_names)

        # Test 5: output model is closed and has no free-text field.
        assert LibrarySearchOutput.model_config.get("extra") == "forbid"
        assert LibrarySearchHit.model_config.get("extra") == "forbid"
        assert set(LibrarySearchOutput.model_fields) == {"hits", "status"}
        assert (
            get_origin(LibrarySearchOutput.model_fields["status"].annotation) is Literal
        )
        assert set(LibrarySearchHit.model_fields) == {
            "kind",
            "content_sha256",
            "passage_locator",
            "score",
            "document_id",
        }
        assert get_origin(LibrarySearchHit.model_fields["kind"].annotation) is Literal
        assert set(get_args(LibrarySearchHit.model_fields["kind"].annotation)) == {
            "public",
            "upload",
        }

    def test_output_model_rejects_extra_fields_and_annotated_locators(self) -> None:
        digest = "a" * 64
        doc_id = uuid.uuid4()
        with pytest.raises(ValidationError):
            LibrarySearchHit.model_validate(
                {
                    "kind": "upload",
                    "content_sha256": digest,
                    "passage_locator": f"char:0-10|heading={SENTINEL}",
                    "score": 0.9,
                    "document_id": doc_id,
                }
            )
        with pytest.raises(ValidationError):
            LibrarySearchHit.model_validate(
                {
                    "kind": "upload",
                    "content_sha256": digest,
                    "passage_locator": "bytes:0-10",
                    "score": 0.9,
                    "document_id": doc_id,
                }
            )
        with pytest.raises(ValidationError):
            LibrarySearchHit.model_validate(
                {
                    "kind": "public",
                    "content_sha256": digest,
                    "passage_locator": "bytes:0-10",
                    "score": 0.9,
                    "text": SENTINEL,
                }
            )


class TestLibrarySearchBackendAndMediation:
    @pytest.mark.asyncio
    async def test_no_text_in_durable_output_and_no_egress(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Tests 5 & 14: stored invocation output holds no abstract text and opens no socket."""
        session_factory, engine = await _make_db(tmp_path)
        try:
            org_id = uuid.uuid4()
            user_id = uuid.uuid4()
            grants = await _seed_run_chain(
                session_factory,
                org_id=org_id,
                run_id="run-b",
                task_id="task-b",
                attempt_id="att-b",
                requested_by=str(user_id),
            )
            content = f"Paper Title\n\nAbstract with {SENTINEL} inside.".encode()
            digest = snapshot_digest(content)
            async with session_factory() as session:
                await LibraryPassageRepository(session).upsert_public_passages(
                    [
                        PublicPassageRecord(
                            content_sha256=digest,
                            locator=locate("bytes", 0, len(content)),
                            passage_sha256=digest,
                            source_type=SourceType.SEARCH_RESULT.value,
                            embedding=_unit_vec(0),
                            embedding_space=DEFAULT_EMBEDDING_SPACE,
                            first_seen_run_id=None,
                        )
                    ],
                    organization_id=org_id,
                )
                await session.commit()

            backend = SessionLibrarySearchBackend(
                session_factory=session_factory,
                organization_id=org_id,
                embedder=_FixedEmbedder(_unit_vec(0)),
                clock=lambda: NOW,
            )
            audit_store = SessionToolAuditStore(session_factory)
            integration = MCPIntegration(
                enable_fallback=False,
                audit_store=audit_store,
                identity=ToolCallIdentity("run-b", "task-b", "att-b", str(org_id)),
                grants=grants,
                library_backend=backend,
            )

            # Test 14: refuse any socket creation during handler execution.
            def _forbid_socket(*_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("library.search must not open any socket")

            monkeypatch.setattr(socket, "socket", _forbid_socket)
            monkeypatch.setattr(socket, "create_connection", _forbid_socket)

            outcome = await integration.boundary.invoke(
                tool_name=TOOL_LIBRARY_SEARCH,
                run_id="run-b",
                task_id="task-b",
                attempt_id="att-b",
                organization_id=str(org_id),
                capability_scope=grants[0].capability_scope,
                arguments={"query": "sentinel test", "k": 5},
                input_trust=TrustClassification.USER_SUPPLIED,
                grants=grants,
            )
            assert outcome.succeeded
            payload = dict(outcome.unwrap())
            assert len(payload["hits"]) == 1
            assert payload["hits"][0]["kind"] == "public"
            assert payload["hits"][0]["content_sha256"] == digest

            async with session_factory() as session:
                row = await ToolInvocationRepository(session).get_tool_invocation(
                    outcome.invocation.tool_invocation_id, organization_id=org_id
                )
                assert row is not None
                blob = json.dumps(
                    {
                        "input": row.input,
                        "output": row.output,
                        "status_reason": row.status_reason,
                    },
                    default=str,
                )
                assert SENTINEL not in blob
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_space_and_source_type_filter_and_per_doc_caps(
        self, tmp_path: Path
    ) -> None:
        """Test 12: filters embedding_space & source_type; caps 1/public, 3/upload; drops under cutoff."""
        session_factory, engine = await _make_db(tmp_path)
        try:
            org_id = uuid.uuid4()
            user_id = uuid.uuid4()
            cipher = _make_cipher()
            await _seed_run_chain(
                session_factory,
                org_id=org_id,
                run_id="run-filter",
                task_id="task-filter",
                attempt_id="att-filter",
                requested_by=str(user_id),
            )
            doc_id, doc_sha = await _seed_upload(
                session_factory,
                cipher=cipher,
                org_id=org_id,
                user_id=user_id,
                text="A" * 200,
            )
            pub_sha = "1" * 64
            below_sha = "2" * 64
            academic_sha = "3" * 64
            other_space_sha = "4" * 64
            async with session_factory() as session:
                repo = LibraryPassageRepository(session)
                await repo.upsert_public_passages(
                    [
                        # Two passages for same public snapshot -> keep only best 1
                        PublicPassageRecord(
                            content_sha256=pub_sha,
                            locator="bytes:0-20",
                            passage_sha256="a" * 64,
                            source_type=SourceType.SEARCH_RESULT.value,
                            embedding=_unit_vec(0, 0.90),
                            embedding_space=DEFAULT_EMBEDDING_SPACE,
                        ),
                        PublicPassageRecord(
                            content_sha256=pub_sha,
                            locator="bytes:20-40",
                            passage_sha256="b" * 64,
                            source_type=SourceType.SEARCH_RESULT.value,
                            embedding=_unit_vec(0, 0.70),
                            embedding_space=DEFAULT_EMBEDDING_SPACE,
                        ),
                        # Below cutoff -> dropped
                        PublicPassageRecord(
                            content_sha256=below_sha,
                            locator="bytes:0-20",
                            passage_sha256="c" * 64,
                            source_type=SourceType.SEARCH_RESULT.value,
                            embedding=_unit_vec(
                                0, max(0.0, LIBRARY_SIMILARITY_CUTOFF - 0.05)
                            ),
                            embedding_space=DEFAULT_EMBEDDING_SPACE,
                        ),
                        # Non-search_result source type -> filtered out
                        PublicPassageRecord(
                            content_sha256=academic_sha,
                            locator="bytes:0-20",
                            passage_sha256="d" * 64,
                            source_type=SourceType.ACADEMIC_PAPER.value,
                            embedding=_unit_vec(0, 0.99),
                            embedding_space=DEFAULT_EMBEDDING_SPACE,
                        ),
                        # Different embedding_space -> filtered out
                        PublicPassageRecord(
                            content_sha256=other_space_sha,
                            locator="bytes:0-20",
                            passage_sha256="e" * 64,
                            source_type=SourceType.SEARCH_RESULT.value,
                            embedding=_unit_vec(0, 0.99),
                            embedding_space="other/model@rev1",
                        ),
                    ],
                    organization_id=org_id,
                )
                # Four passages for one upload -> keep best 3 only
                await repo.upsert_upload_passages(
                    [
                        UploadPassageRecord(
                            content_sha256=doc_sha,
                            locator=f"char:{i * 10}-{(i + 1) * 10}",
                            passage_sha256=f"{i}" * 64,
                            embedding=_unit_vec(0, 0.95 - i * 0.05),
                            embedding_space=DEFAULT_EMBEDDING_SPACE,
                        )
                        for i in range(4)
                    ],
                    organization_id=org_id,
                    document_id=doc_id,
                )
                await session.commit()

            backend = SessionLibrarySearchBackend(
                session_factory=session_factory,
                organization_id=org_id,
                embedder=_FixedEmbedder(_unit_vec(0)),
                clock=lambda: NOW,
            )
            result = await backend.search(
                run_id="run-filter", request=LibrarySearchInput(query="q", k=10)
            )
            hits = result["hits"]
            pub_hits = [h for h in hits if h["kind"] == "public"]
            upload_hits = [h for h in hits if h["kind"] == "upload"]

            assert len(pub_hits) == 1
            assert pub_hits[0]["content_sha256"] == pub_sha
            assert pub_hits[0]["passage_locator"] == "bytes:0-20"
            assert len(upload_hits) == 3
            assert [h["passage_locator"] for h in upload_hits] == [
                "char:0-10",
                "char:10-20",
                "char:20-30",
            ]
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_owner_only_on_raw_tool_output(self, tmp_path: Path) -> None:
        """Test 17: foreign user upload, expired upload, and non-UUID requester yield zero upload handles."""
        session_factory, engine = await _make_db(tmp_path)
        try:
            org_id = uuid.uuid4()
            owner_id = uuid.uuid4()
            other_user_id = uuid.uuid4()
            cipher = _make_cipher()

            owner_doc, owner_sha = await _seed_upload(
                session_factory,
                cipher=cipher,
                org_id=org_id,
                user_id=owner_id,
                text="Owned unexpired passage text.",
                expires_at=NOW + timedelta(days=5),
            )
            expired_doc, expired_sha = await _seed_upload(
                session_factory,
                cipher=cipher,
                org_id=org_id,
                user_id=owner_id,
                text="Owned expired passage text.",
                expires_at=NOW - timedelta(minutes=1),
            )
            other_doc, other_sha = await _seed_upload(
                session_factory,
                cipher=cipher,
                org_id=org_id,
                user_id=other_user_id,
                text="Another user's upload in same org.",
                expires_at=NOW + timedelta(days=5),
            )

            async with session_factory() as session:
                repo = LibraryPassageRepository(session)
                for d_id, d_sha in (
                    (owner_doc, owner_sha),
                    (expired_doc, expired_sha),
                    (other_doc, other_sha),
                ):
                    await repo.upsert_upload_passages(
                        [
                            UploadPassageRecord(
                                content_sha256=d_sha,
                                locator="char:0-15",
                                passage_sha256=d_sha,
                                embedding=_unit_vec(0),
                                embedding_space=DEFAULT_EMBEDDING_SPACE,
                            )
                        ],
                        organization_id=org_id,
                        document_id=d_id,
                    )
                await session.commit()

            backend = SessionLibrarySearchBackend(
                session_factory=session_factory,
                organization_id=org_id,
                embedder=_FixedEmbedder(_unit_vec(0)),
                clock=lambda: NOW,
            )

            # Case A: owner sees ONLY their unexpired upload.
            grants_owner = await _seed_run_chain(
                session_factory,
                org_id=org_id,
                run_id="run-owner",
                task_id="task-owner",
                attempt_id="att-owner",
                requested_by=str(owner_id),
            )
            integ_owner = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity(
                    "run-owner", "task-owner", "att-owner", str(org_id)
                ),
                grants=grants_owner,
                library_backend=backend,
            )
            out_owner = await integ_owner.boundary.invoke(
                tool_name=TOOL_LIBRARY_SEARCH,
                run_id="run-owner",
                task_id="task-owner",
                attempt_id="att-owner",
                organization_id=str(org_id),
                capability_scope=grants_owner[0].capability_scope,
                arguments={"query": "passage", "k": 10},
                input_trust=TrustClassification.USER_SUPPLIED,
                grants=grants_owner,
            )
            assert out_owner.succeeded
            owner_doc_ids = {
                str(h["document_id"])
                for h in out_owner.unwrap()["hits"]
                if h["kind"] == "upload"
            }
            assert owner_doc_ids == {str(owner_doc)}

            # Case B: non-UUID requester sees ZERO uploads.
            grants_non_uuid = await _seed_run_chain(
                session_factory,
                org_id=org_id,
                run_id="run-nonuuid",
                task_id="task-nonuuid",
                attempt_id="att-nonuuid",
                requested_by="service-account-not-a-uuid",
            )
            integ_non_uuid = MCPIntegration(
                enable_fallback=False,
                audit_store=SessionToolAuditStore(session_factory),
                identity=ToolCallIdentity(
                    "run-nonuuid", "task-nonuuid", "att-nonuuid", str(org_id)
                ),
                grants=grants_non_uuid,
                library_backend=backend,
            )
            out_non_uuid = await integ_non_uuid.boundary.invoke(
                tool_name=TOOL_LIBRARY_SEARCH,
                run_id="run-nonuuid",
                task_id="task-nonuuid",
                attempt_id="att-nonuuid",
                organization_id=str(org_id),
                capability_scope=grants_non_uuid[0].capability_scope,
                arguments={"query": "passage", "k": 10},
                input_trust=TrustClassification.USER_SUPPLIED,
                grants=grants_non_uuid,
            )
            assert out_non_uuid.succeeded
            assert not any(h["kind"] == "upload" for h in out_non_uuid.unwrap()["hits"])
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_whole_invocation_row_never_contains_sentinel_or_filename(
        self, tmp_path: Path
    ) -> None:
        """Test 18: valid, invalid input, denied, failing handler, extra field, annotated locator."""
        session_factory, engine = await _make_db(tmp_path)
        try:
            org_id = uuid.uuid4()
            user_id = uuid.uuid4()
            grants = await _seed_run_chain(
                session_factory,
                org_id=org_id,
                run_id="run-inv",
                task_id="task-inv",
                attempt_id="att-inv",
                requested_by=str(user_id),
            )
            audit_store = SessionToolAuditStore(session_factory)
            identity = ToolCallIdentity("run-inv", "task-inv", "att-inv", str(org_id))

            class _FailingBackend:
                async def search(self, **_kw: Any) -> dict[str, Any]:
                    raise RuntimeError(f"leaked {SENTINEL} from {UPLOAD_FILENAME}")

            class _ExtraFieldBackend:
                async def search(self, **_kw: Any) -> dict[str, Any]:
                    return {
                        "hits": [
                            {
                                "kind": "upload",
                                "content_sha256": "a" * 64,
                                "passage_locator": "char:0-10",
                                "score": 0.9,
                                "document_id": str(uuid.uuid4()),
                                "text": SENTINEL,
                                "filename": UPLOAD_FILENAME,
                            }
                        ],
                        "status": "ok",
                    }

            class _AnnotatedLocatorBackend:
                async def search(self, **_kw: Any) -> dict[str, Any]:
                    return {
                        "hits": [
                            {
                                "kind": "upload",
                                "content_sha256": "a" * 64,
                                "passage_locator": f"char:0-10|heading={SENTINEL}",
                                "score": 0.9,
                                "document_id": str(uuid.uuid4()),
                            }
                        ],
                        "status": "ok",
                    }

            invocation_ids: list[str] = []

            # 1. Invalid input (extra field)
            integ_ok = MCPIntegration(
                enable_fallback=False,
                audit_store=audit_store,
                identity=identity,
                grants=grants,
            )
            out_invalid = await integ_ok.boundary.invoke(
                tool_name=TOOL_LIBRARY_SEARCH,
                run_id="run-inv",
                task_id="task-inv",
                attempt_id="att-inv",
                organization_id=str(org_id),
                capability_scope=grants[0].capability_scope,
                arguments={"query": "clean query", "user_id": str(user_id)},
                input_trust=TrustClassification.USER_SUPPLIED,
                grants=grants,
            )
            assert out_invalid.status is ToolOutcomeStatus.INVALID_INPUT
            invocation_ids.append(out_invalid.invocation.tool_invocation_id)

            # 2. Denied call (no grant)
            out_denied = await integ_ok.boundary.invoke(
                tool_name=TOOL_LIBRARY_SEARCH,
                run_id="run-inv",
                task_id="task-inv",
                attempt_id="att-inv",
                organization_id=str(org_id),
                capability_scope=grants[0].capability_scope,
                arguments={"query": "denied query"},
                input_trust=TrustClassification.USER_SUPPLIED,
                grants=(),
            )
            assert out_denied.status is ToolOutcomeStatus.DENIED
            invocation_ids.append(out_denied.invocation.tool_invocation_id)

            # 3. Failing handler
            integ_fail = MCPIntegration(
                enable_fallback=False,
                audit_store=audit_store,
                identity=identity,
                grants=grants,
                library_backend=_FailingBackend(),
            )
            out_fail = await integ_fail.boundary.invoke(
                tool_name=TOOL_LIBRARY_SEARCH,
                run_id="run-inv",
                task_id="task-inv",
                attempt_id="att-inv",
                organization_id=str(org_id),
                capability_scope=grants[0].capability_scope,
                arguments={"query": "failing query"},
                input_trust=TrustClassification.USER_SUPPLIED,
                grants=grants,
            )
            assert out_fail.status is ToolOutcomeStatus.FAILED
            invocation_ids.append(out_fail.invocation.tool_invocation_id)

            # 4. Backend returning extra field with sentinel & filename
            integ_extra = MCPIntegration(
                enable_fallback=False,
                audit_store=audit_store,
                identity=identity,
                grants=grants,
                library_backend=_ExtraFieldBackend(),
            )
            out_extra = await integ_extra.boundary.invoke(
                tool_name=TOOL_LIBRARY_SEARCH,
                run_id="run-inv",
                task_id="task-inv",
                attempt_id="att-inv",
                organization_id=str(org_id),
                capability_scope=grants[0].capability_scope,
                arguments={"query": "extra field query"},
                input_trust=TrustClassification.USER_SUPPLIED,
                grants=grants,
            )
            assert out_extra.status in {
                ToolOutcomeStatus.INVALID_OUTPUT,
                ToolOutcomeStatus.FAILED,
            }
            invocation_ids.append(out_extra.invocation.tool_invocation_id)

            # 5. Backend returning annotated locator with sentinel
            integ_annot = MCPIntegration(
                enable_fallback=False,
                audit_store=audit_store,
                identity=identity,
                grants=grants,
                library_backend=_AnnotatedLocatorBackend(),
            )
            out_annot = await integ_annot.boundary.invoke(
                tool_name=TOOL_LIBRARY_SEARCH,
                run_id="run-inv",
                task_id="task-inv",
                attempt_id="att-inv",
                organization_id=str(org_id),
                capability_scope=grants[0].capability_scope,
                arguments={"query": "annotated locator query"},
                input_trust=TrustClassification.USER_SUPPLIED,
                grants=grants,
            )
            assert out_annot.status in {
                ToolOutcomeStatus.INVALID_OUTPUT,
                ToolOutcomeStatus.FAILED,
            }
            invocation_ids.append(out_annot.invocation.tool_invocation_id)

            # Check every stored invocation row + outcome detail
            for out in (out_invalid, out_denied, out_fail, out_extra, out_annot):
                assert SENTINEL not in str(out.detail or "")
                assert UPLOAD_FILENAME not in str(out.detail or "")

            async with session_factory() as session:
                repo = ToolInvocationRepository(session)
                for inv_id in invocation_ids:
                    row = await repo.get_tool_invocation(inv_id, organization_id=org_id)
                    assert row is not None
                    serialized = json.dumps(
                        {
                            "input": row.input,
                            "output": row.output,
                            "error_code": row.error_code,
                            "status_reason": row.status_reason,
                            "denial": row.capability_denial_reason,
                        },
                        default=str,
                    )
                    assert SENTINEL not in serialized
                    assert UPLOAD_FILENAME not in serialized
        finally:
            await engine.dispose()


class TestArtifactLookupAndBudgetAccessors:
    @pytest.mark.asyncio
    async def test_find_public_snapshot_by_digest_scopes_org_and_skips_uploads(
        self, tmp_path: Path
    ) -> None:
        session_factory, engine = await _make_db(tmp_path)
        try:
            org_a = uuid.uuid4()
            org_b = uuid.uuid4()
            await _seed_run_chain(
                session_factory,
                org_id=org_a,
                run_id="run-a1",
                task_id="task-a1",
                attempt_id="att-a1",
                requested_by=str(uuid.uuid4()),
                grant_library=False,
            )
            await _seed_run_chain(
                session_factory,
                org_id=org_b,
                run_id="run-b1",
                task_id="task-b1",
                attempt_id="att-b1",
                requested_by=str(uuid.uuid4()),
                grant_library=False,
            )
            store = FilesystemSnapshotStore(root=tmp_path / "snaps")
            data = b"Title\n\nAbstract body."
            uri = store.put(data)
            digest = snapshot_digest(data)

            async with session_factory() as session:
                art_repo = ArtifactRepository(session)
                # Upload artifact with same digest must be ignored
                await art_repo.create_artifact(
                    Artifact(
                        artifact_id="art-upload-same-digest",
                        run_id="run-a1",
                        task_id="task-a1",
                        kind="source_snapshot",
                        media_type="text/plain; charset=utf-8",
                        storage_uri=f"{UPLOADED_DOCUMENT_URI_PREFIX}{uuid.uuid4()}",
                        content_sha256=digest,
                        status=ArtifactStatus.FINAL,
                        trust=TrustClassification.USER_SUPPLIED,
                        producer="document_upload",
                        producer_kind=ProducerKind.SYSTEM,
                        created_at=NOW - timedelta(hours=2),
                    ),
                    organization_id=org_a,
                )
                # Public snapshot in org_a
                await art_repo.create_artifact(
                    Artifact(
                        artifact_id="art-public-a",
                        run_id="run-a1",
                        task_id="task-a1",
                        kind="source_snapshot",
                        media_type="text/plain; charset=utf-8",
                        storage_uri=uri,
                        content_sha256=digest,
                        status=ArtifactStatus.FINAL,
                        trust=TrustClassification.EXTERNAL_UNTRUSTED,
                        producer="mcp.academic_search",
                        producer_kind=ProducerKind.SYSTEM,
                        created_at=NOW - timedelta(hours=1),
                        metadata={"source_uri": "https://arxiv.org/abs/2401.00001"},
                    ),
                    organization_id=org_a,
                )
                await session.commit()

            async with session_factory() as session:
                art_repo = ArtifactRepository(session)
                found_a = await art_repo.find_public_snapshot_by_digest(
                    digest, organization_id=org_a
                )
                found_b = await art_repo.find_public_snapshot_by_digest(
                    digest, organization_id=org_b
                )
                assert found_a is not None
                assert found_a.artifact_id == "art-public-a"
                assert found_b is None
        finally:
            await engine.dispose()

    def test_budget_ledger_tool_invocation_accessors(self) -> None:
        ledger = BudgetLedger(
            ExecutionBudget(
                max_cost_usd=Decimal("1.00"),
                max_total_tokens=10_000,
                max_tool_invocations=5,
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=60,
            )
        )
        assert ledger.max_tool_invocations == 5
        assert ledger.remaining_tool_invocations == 5
        ledger.charge_tool_invocation()
        assert ledger.remaining_tool_invocations == 4

    @pytest.mark.asyncio
    async def test_direct_search_library_skips_with_budget_instead_of_breaching(
        self,
    ) -> None:
        """Calling MCPIntegration.search_library directly respects spare invocations."""
        from unittest.mock import AsyncMock

        backend = AsyncMock()
        backend.search = AsyncMock(return_value={"hits": [], "status": "ok"})
        recorder = AsyncMock(
            return_value={
                "sources": [],
                "source_evidence": {
                    "recorded": [],
                    "already_recorded": 0,
                    "skipped": 0,
                    "failed": [],
                    "sources": [],
                },
                "upload_texts": {},
                "dropped_unverifiable": 0,
            }
        )

        # Case 1: ledger exactly at its tool limit (0 remaining)
        at_limit_ledger = BudgetLedger(
            ExecutionBudget(
                max_cost_usd=Decimal("1.00"),
                max_total_tokens=10_000,
                max_tool_invocations=2,
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=60,
            )
        )
        at_limit_ledger.charge_tool_invocation()
        at_limit_ledger.charge_tool_invocation()
        assert at_limit_ledger.remaining_tool_invocations == 0

        integ_at_limit = MCPIntegration(
            enable_fallback=False,
            library_backend=backend,
            library_recorder=recorder,
            budget=at_limit_ledger,
            identity=ToolCallIdentity.unbound(label="direct-budget-limit"),
        )
        res_limit = await integ_at_limit.search_library("query at limit")
        assert res_limit["success"] is False
        assert res_limit["skipped_reason"] == "budget"
        assert res_limit["tool_invocation_id"] is None
        assert at_limit_ledger.exceeded is None
        assert at_limit_ledger.tool_invocations == 2
        backend.search.assert_not_awaited()

        # Case 2: 2 remaining (leaving 1 < LIBRARY_MIN_SPARE_INVOCATIONS = 2) -> skip
        low_spare_ledger = BudgetLedger(
            ExecutionBudget(
                max_cost_usd=Decimal("1.00"),
                max_total_tokens=10_000,
                max_tool_invocations=2,
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=60,
            )
        )
        integ_low = MCPIntegration(
            enable_fallback=False,
            library_backend=backend,
            library_recorder=recorder,
            budget=low_spare_ledger,
            identity=ToolCallIdentity.unbound(label="direct-budget-low"),
        )
        res_low = await integ_low.search_library("query low spare")
        assert res_low["success"] is False
        assert res_low["skipped_reason"] == "budget"
        assert low_spare_ledger.exceeded is None
        assert low_spare_ledger.tool_invocations == 0
        backend.search.assert_not_awaited()

        # Case 3: 3 remaining (leaving 2 == LIBRARY_MIN_SPARE_INVOCATIONS) -> runs and charges 1
        ok_ledger = BudgetLedger(
            ExecutionBudget(
                max_cost_usd=Decimal("1.00"),
                max_total_tokens=10_000,
                max_tool_invocations=3,
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=60,
            )
        )
        integ_ok = MCPIntegration(
            enable_fallback=False,
            library_backend=backend,
            library_recorder=recorder,
            budget=ok_ledger,
            identity=ToolCallIdentity.unbound(label="direct-budget-ok"),
        )
        res_ok = await integ_ok.search_library("query with room")
        assert res_ok["success"] is True
        assert res_ok["skipped_reason"] is None
        assert ok_ledger.exceeded is None
        assert ok_ledger.tool_invocations == 1
        backend.search.assert_awaited_once()
