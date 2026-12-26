"""Migration, schema, constraint, cascade, isolation, and RLS tests for ``passage_entities``."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import CheckConstraint, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

from src.models.db.base import Base
from src.models.db.library_passage import EMBEDDING_DIMENSIONS
from src.models.db.passage_entity import PassageEntity
from src.models.db.session import tenant_session
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    PublicPassageRecord,
)
from src.repositories.passage_entity_repository import (
    PassageEntityRecord,
    PassageEntityRepository,
)
from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
TABLE_NAME = "passage_entities"
EXTRACTIONS_TABLE_NAME = "passage_entity_extractions"
PREVIOUS_HEAD = "f4c8a2e6b9d1"
PASSWORDS = {
    "cerebro_migrator": "migrator-pw",
    "cerebro_app": "app-pw",
    "cerebro_maint": "maint-pw",
}


@pytest_asyncio.fixture(autouse=True)
async def cleanup_database() -> AsyncIterator[None]:
    yield


@pytest_asyncio.fixture(autouse=True)
async def cleanup_redis() -> AsyncIterator[None]:
    yield


def _unit_vec(seed: float = 1.0) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[0] = seed
    return vec


def _alembic(url: str, *args: str, **env: str) -> str:
    result = subprocess.run(
        [str(ALEMBIC), *args],
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": url, **env},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return result.stdout


def _apply_roles(url: str) -> None:
    result = subprocess.run(
        [sys.executable, "docker/apply_roles.py"],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "ROLES_ADMIN_DATABASE_URL": url,
            "CEREBRO_MIGRATOR_PASSWORD": PASSWORDS["cerebro_migrator"],
            "CEREBRO_APP_PASSWORD": PASSWORDS["cerebro_app"],
            "CEREBRO_MAINT_PASSWORD": PASSWORDS["cerebro_maint"],
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


def _role_url(admin_url: str, role: str) -> str:
    rest = admin_url.split("@", 1)[1]
    return f"postgresql+asyncpg://{role}:{PASSWORDS[role]}@{rest}"


@pytest.fixture(name="server", scope="module")
def server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest.fixture(name="url", scope="module")
def url_fixture(server: PostgresContainer) -> str:
    host, port = server.get_container_host_ip(), server.get_exposed_port(5432)
    return f"postgresql://{server.username}:{server.password}@{host}:{port}/{server.dbname}"


@pytest.fixture(name="migrated", scope="module")
def migrated_fixture(url: str) -> str:
    _apply_roles(url)
    migrator_sync = _role_url(url, "cerebro_migrator").replace("+asyncpg", "")
    _alembic(url, "upgrade", "head", MIGRATION_DATABASE_URL=migrator_sync)
    _apply_roles(url)
    return url


@pytest_asyncio.fixture(name="connection")
async def connection_fixture(migrated: str) -> AsyncIterator[AsyncConnection]:
    engine = create_async_engine(
        migrated.replace("postgresql://", "postgresql+asyncpg://")
    )
    async with engine.connect() as connection:
        transaction = await connection.begin()
        try:
            yield connection
        finally:
            await transaction.rollback()
    await engine.dispose()


def test_single_alembic_head_chains_on_previous_head() -> None:
    heads = [
        line for line in _alembic("postgresql://x/y", "heads").splitlines() if line
    ]
    assert len(heads) == 1
    assert PREVIOUS_HEAD in _alembic("postgresql://x/y", "history")


async def test_orm_checks_and_indexes_exist_in_migrated_database(
    connection: AsyncConnection,
) -> None:
    for table_name in (TABLE_NAME, EXTRACTIONS_TABLE_NAME):
        table = Base.metadata.tables[table_name]
        declared_checks = {
            c.name
            for c in table.constraints
            if isinstance(c, CheckConstraint) and c.name
        }
        declared_indexes = {idx.name for idx in table.indexes if idx.name}
        found_checks = {
            r[0]
            for r in (
                await connection.execute(
                    text(
                        "SELECT con.conname FROM pg_constraint con "
                        "JOIN pg_class rel ON rel.oid = con.conrelid "
                        "WHERE rel.relname = :tbl"
                    ),
                    {"tbl": table_name},
                )
            ).all()
        }
        found_indexes = {
            r[0]
            for r in (
                await connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' AND tablename = :tbl"
                    ),
                    {"tbl": table_name},
                )
            ).all()
        }
        assert declared_checks and declared_checks <= found_checks
        assert declared_indexes and declared_indexes <= found_indexes


async def test_check_constraints_unique_constraint_and_cascade(
    migrated: str,
) -> None:
    org_id = uuid.uuid4()
    app_engine = create_async_engine(_role_url(migrated, "cerebro_app"))
    app_factory = async_sessionmaker(app_engine, expire_on_commit=False)
    digest = hashlib.sha256(b"pg-entity-passage").hexdigest()
    surf_sha = hashlib.sha256(b"BERT").hexdigest()

    try:
        async with tenant_session(app_factory, org_id) as session:
            await LibraryPassageRepository(session).upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=digest,
                        locator="bytes:0-100",
                        passage_sha256=digest,
                        source_type="search_result",
                        embedding=_unit_vec(),
                        embedding_space="pg-test@v1",
                    )
                ],
                organization_id=org_id,
            )
            passage = (
                await session.execute(
                    text("SELECT id FROM library_passages WHERE content_sha256 = :d"),
                    {"d": digest},
                )
            ).scalar_one()
            await session.commit()

        # Invalid entity type rejected by CHECK constraint.
        with pytest.raises(IntegrityError):
            async with tenant_session(app_factory, org_id) as session:
                session.add(
                    PassageEntity(
                        organization_id=org_id,
                        passage_id=passage,
                        type="person",
                        start=0,
                        end=4,
                        surface_sha256=surf_sha,
                        normalized="bert",
                        extractor="deepseek:deepseek-chat",
                        extractor_version="v1",
                    )
                )
                await session.flush()

        # Span too short (< 2) rejected by CHECK constraint.
        with pytest.raises(IntegrityError):
            async with tenant_session(app_factory, org_id) as session:
                session.add(
                    PassageEntity(
                        organization_id=org_id,
                        passage_id=passage,
                        type="method",
                        start=0,
                        end=1,
                        surface_sha256=surf_sha,
                        normalized="b",
                        extractor="deepseek:deepseek-chat",
                        extractor_version="v1",
                    )
                )
                await session.flush()

        # Span too long (> 80) rejected by CHECK constraint.
        with pytest.raises(IntegrityError):
            async with tenant_session(app_factory, org_id) as session:
                session.add(
                    PassageEntity(
                        organization_id=org_id,
                        passage_id=passage,
                        type="method",
                        start=0,
                        end=81,
                        surface_sha256=surf_sha,
                        normalized="a" * 81,
                        extractor="deepseek:deepseek-chat",
                        extractor_version="v1",
                    )
                )
                await session.flush()

        # Upsert is idempotent for same version; new version coexists.
        async with tenant_session(app_factory, org_id) as session:
            repo = PassageEntityRepository(session)
            rec_v1 = PassageEntityRecord(
                passage_id=passage,
                type="method",
                start=0,
                end=4,
                surface_sha256=surf_sha,
                normalized="bert",
                extractor="deepseek:deepseek-chat",
                extractor_version="v1",
            )
            assert await repo.upsert_entities([rec_v1], organization_id=org_id) == 1
            assert await repo.upsert_entities([rec_v1], organization_id=org_id) == 0
            rec_v2 = PassageEntityRecord(
                passage_id=passage,
                type="method",
                start=0,
                end=4,
                surface_sha256=surf_sha,
                normalized="bert",
                extractor="deepseek:deepseek-chat",
                extractor_version="v2",
            )
            assert await repo.upsert_entities([rec_v2], organization_id=org_id) == 1
            await session.commit()

        # Deleting the parent library_passages row cascades to passage_entities.
        async with tenant_session(app_factory, org_id) as session:
            await session.execute(
                text("DELETE FROM library_passages WHERE id = :pid"),
                {"pid": passage},
            )
            await session.commit()

        async with tenant_session(app_factory, org_id) as session:
            remaining = await session.scalar(
                text("SELECT count(*) FROM passage_entities WHERE passage_id = :pid"),
                {"pid": passage},
            )
            assert remaining == 0
    finally:
        await app_engine.dispose()


async def test_rls_isolation_and_role_privileges(migrated: str) -> None:
    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    admin_engine = create_async_engine(
        migrated.replace("postgresql://", "postgresql+asyncpg://")
    )
    app_engine = create_async_engine(_role_url(migrated, "cerebro_app"))
    app_factory = async_sessionmaker(app_engine, expire_on_commit=False)

    try:
        async with admin_engine.connect() as conn:
            rls_row = (
                await conn.execute(
                    text(
                        "SELECT relrowsecurity, relforcerowsecurity "
                        "FROM pg_class WHERE relname = 'passage_entities'"
                    )
                )
            ).one()
            assert rls_row == (True, True)

            policies = {
                r[0]
                for r in (
                    await conn.execute(
                        text(
                            "SELECT policyname FROM pg_policies "
                            "WHERE schemaname = 'public' AND tablename = 'passage_entities'"
                        )
                    )
                ).all()
            }
            assert policies == {"tenant_isolation_passage_entities"}

            maint_priv = await conn.scalar(
                text(
                    "SELECT has_table_privilege('cerebro_maint', 'public.passage_entities', 'SELECT') "
                    "OR has_table_privilege('cerebro_maint', 'public.passage_entities', 'DELETE') "
                    "OR has_table_privilege('cerebro_maint', 'public.passage_entities', 'INSERT') "
                    "OR has_table_privilege('cerebro_maint', 'public.passage_entities', 'UPDATE')"
                )
            )
            assert maint_priv is False

            ext_rls_row = (
                await conn.execute(
                    text(
                        "SELECT relrowsecurity, relforcerowsecurity "
                        "FROM pg_class WHERE relname = 'passage_entity_extractions'"
                    )
                )
            ).one()
            assert ext_rls_row == (True, True)
            ext_maint_priv = await conn.scalar(
                text(
                    "SELECT has_table_privilege('cerebro_maint', 'public.passage_entity_extractions', 'SELECT') "
                    "OR has_table_privilege('cerebro_maint', 'public.passage_entity_extractions', 'DELETE') "
                    "OR has_table_privilege('cerebro_maint', 'public.passage_entity_extractions', 'INSERT') "
                    "OR has_table_privilege('cerebro_maint', 'public.passage_entity_extractions', 'UPDATE')"
                )
            )
            assert ext_maint_priv is False

        digest = hashlib.sha256(b"rls-entity-passage").hexdigest()
        surf_sha = hashlib.sha256(b"BERT").hexdigest()
        async with tenant_session(app_factory, org_a) as session:
            await LibraryPassageRepository(session).upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=digest,
                        locator="bytes:0-50",
                        passage_sha256=digest,
                        source_type="search_result",
                        embedding=_unit_vec(),
                        embedding_space="rls@v1",
                    )
                ],
                organization_id=org_a,
            )
            pid = (
                await session.execute(
                    text("SELECT id FROM library_passages WHERE content_sha256 = :d"),
                    {"d": digest},
                )
            ).scalar_one()
            await PassageEntityRepository(session).upsert_entities(
                [
                    PassageEntityRecord(
                        passage_id=pid,
                        type="method",
                        start=0,
                        end=4,
                        surface_sha256=surf_sha,
                        normalized="bert",
                        extractor="deepseek:deepseek-chat",
                        extractor_version="v1",
                    )
                ],
                organization_id=org_a,
            )
            await session.commit()

        # Tenant B cannot see tenant A's entity rows.
        async with tenant_session(app_factory, org_b) as session:
            visible_b = await session.scalar(
                text("SELECT count(*) FROM passage_entities WHERE passage_id = :pid"),
                {"pid": pid},
            )
            assert visible_b == 0

        # Finding 5: Tenant B (valid RLS for org_b) cannot attach an entity to Tenant A's passage.
        with pytest.raises(IntegrityError):
            async with tenant_session(app_factory, org_b) as session:
                session.add(
                    PassageEntity(
                        organization_id=org_b,
                        passage_id=pid,
                        type="method",
                        start=0,
                        end=4,
                        surface_sha256=surf_sha,
                        normalized="bert",
                        extractor="deepseek:deepseek-chat",
                        extractor_version="v-cross-org",
                    )
                )
                await session.flush()

        # Tenant A can still write that exact span on its own passage.
        async with tenant_session(app_factory, org_a) as session:
            inserted_a = await PassageEntityRepository(session).upsert_entities(
                [
                    PassageEntityRecord(
                        passage_id=pid,
                        type="method",
                        start=0,
                        end=4,
                        surface_sha256=surf_sha,
                        normalized="bert",
                        extractor="deepseek:deepseek-chat",
                        extractor_version="v-cross-org",
                    )
                ],
                organization_id=org_a,
            )
            await session.commit()
        assert inserted_a == 1

        # Unscoped app session (no app.current_org_id) sees nothing and cannot insert.
        async with app_factory() as session:
            visible_none = await session.scalar(
                text("SELECT count(*) FROM passage_entities WHERE passage_id = :pid"),
                {"pid": pid},
            )
            assert visible_none == 0

        with pytest.raises(DBAPIError):
            async with app_factory() as session:
                await session.execute(
                    text(
                        "INSERT INTO passage_entities "
                        '(id, organization_id, passage_id, type, start, "end", '
                        "surface_sha256, normalized, extractor, extractor_version) "
                        "VALUES (:id, :org, :pid, 'method', 0, 4, :sha, 'bert', 'e', 'v1')"
                    ),
                    {
                        "id": uuid.uuid4(),
                        "org": org_a,
                        "pid": pid,
                        "sha": surf_sha,
                    },
                )
    finally:
        await app_engine.dispose()
        await admin_engine.dispose()


def test_downgrade_and_reupgrade_round_trip(migrated: str) -> None:
    migrator_sync = _role_url(migrated, "cerebro_migrator").replace("+asyncpg", "")
    _alembic(
        migrated,
        "downgrade",
        PREVIOUS_HEAD,
        MIGRATION_DATABASE_URL=migrator_sync,
    )
    _alembic(
        migrated,
        "upgrade",
        "head",
        MIGRATION_DATABASE_URL=migrator_sync,
    )
    _apply_roles(migrated)


async def test_cli_extract_entities_without_org_id_discovers_org_under_rls(
    migrated: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 2: unscoped CLI extract-entities discovers organizations under PostgreSQL FORCE RLS."""
    import json
    from datetime import UTC, datetime
    from decimal import Decimal

    from src.ai_brain.providers.base_provider import (
        BaseProvider,
        ModelRequest,
        ModelResponse,
    )
    from src.cli.commands.library import _ExtractEntitiesRequest, _run_extract_entities
    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.acquisition.sources import SourceType
    from src.core.config import settings
    from src.core.contracts import ProducerKind, TrustClassification
    from src.core.contracts.redaction import snapshot_digest
    from src.core.library import entity_extraction as ee_mod
    from src.models.db.artifact import AgentArtifact
    from src.models.db.evidence import AgentEvidence
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt

    org_id = uuid.uuid4()
    run_id = f"run-cli-rls-{uuid.uuid4().hex[:8]}"
    task_id = f"task-{run_id}"
    attempt_id = f"attempt-{run_id}"
    passage_text = "We evaluate BERT on SQuAD 2.0."
    raw = passage_text.encode("utf-8")
    digest = snapshot_digest(raw)
    store_root = tmp_path / "snapshots"
    store = FilesystemSnapshotStore(root=store_root)
    storage_uri = store.put(raw)
    locator = f"bytes:0-{len(raw)}"
    now = datetime.now(UTC)

    app_url = _role_url(migrated, "cerebro_app")
    maint_url = _role_url(migrated, "cerebro_maint")
    app_engine = create_async_engine(app_url)
    app_factory = async_sessionmaker(app_engine, expire_on_commit=False)

    try:
        async with tenant_session(app_factory, org_id) as session:
            session.add(
                AgentRun(
                    run_id=run_id,
                    tenant_id=str(org_id),
                    organization_id=org_id,
                    workflow_definition_id="research.single-worker",
                    workflow_definition_version="1.0.0",
                    routing_policy_id="research.single-worker.policy",
                    routing_policy_version="1",
                    idempotency_key=f"idem-{run_id}",
                    requested_by="user-1",
                    status="succeeded",
                )
            )
            session.add(
                AgentRunTask(
                    task_id=task_id,
                    run_id=run_id,
                    organization_id=org_id,
                    task_key="lit",
                    task_type="literature_review",
                    objective="test",
                    idempotency_key=f"idem-{task_id}",
                    assigned_worker_type="literature_review",
                    status="succeeded",
                )
            )
            session.add(
                AgentTaskAttempt(
                    attempt_id=attempt_id,
                    task_id=task_id,
                    run_id=run_id,
                    organization_id=org_id,
                    ordinal=1,
                    idempotency_key=f"idem-{attempt_id}",
                    status="succeeded",
                    started_at=now,
                    completed_at=now,
                )
            )
            await session.flush()
            artifact_id = f"art-{uuid.uuid4().hex[:10]}"
            session.add(
                AgentArtifact(
                    artifact_id=artifact_id,
                    run_id=run_id,
                    task_id=task_id,
                    attempt_id=attempt_id,
                    organization_id=org_id,
                    kind="source_snapshot",
                    media_type="text/plain; charset=utf-8",
                    storage_uri=storage_uri,
                    content_sha256=digest,
                    status="final",
                    trust=TrustClassification.EXTERNAL_UNTRUSTED.value,
                    producer="mcp.academic_search",
                    metadata_={"source_uri": "https://arxiv.org/abs/2401.00001"},
                    producer_kind=ProducerKind.SYSTEM.value,
                    created_at=now,
                )
            )
            await session.flush()
            session.add(
                AgentEvidence(
                    evidence_id=f"ev-{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    task_id=task_id,
                    organization_id=org_id,
                    source_type=SourceType.SEARCH_RESULT.value,
                    source_uri="https://arxiv.org/abs/2401.00001",
                    snapshot_artifact_id=artifact_id,
                    content_sha256=digest,
                    locator=locator,
                    locator_scheme="bytes",
                    locator_start=0,
                    locator_end=len(raw),
                    trust=TrustClassification.EXTERNAL_UNTRUSTED.value,
                    producer_kind=ProducerKind.SYSTEM.value,
                    parent_evidence_ids=[],
                    acquired_at=now,
                )
            )
            await session.flush()
            await LibraryPassageRepository(session).upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=digest,
                        locator=locator,
                        passage_sha256=digest,
                        source_type=SourceType.SEARCH_RESULT.value,
                        embedding=_unit_vec(),
                        embedding_space="cli-rls@v1",
                        first_seen_run_id=run_id,
                    )
                ],
                organization_id=org_id,
            )
            await session.commit()
    finally:
        await app_engine.dispose()

    bert_start = passage_text.index("BERT")
    canned = json.dumps(
        {
            "mentions": [
                {
                    "type": "method",
                    "start": bert_start,
                    "end": bert_start + 4,
                    "surface": "BERT",
                }
            ]
        }
    )

    class _RecordingProvider(BaseProvider):
        def _get_provider_name(self) -> str:
            return "stub_provider"

        def _get_model_cost_legacy(self, model_name: str) -> float:
            return 0.001

        async def generate(
            self, request: ModelRequest, model_name: str | None = None
        ) -> ModelResponse:
            return ModelResponse(
                request_id=request.request_id,
                content=canned,
                model_name=model_name or "stub-model",
                provider="stub_provider",
                prompt_tokens=20,
                completion_tokens=10,
                total_tokens=30,
                cost_estimate=0.00003,
                success=True,
                finish_reason="stop",
            )

    monkeypatch.setattr(settings, "DATABASE_URL", app_url)
    monkeypatch.setattr(settings, "MAINTENANCE_DATABASE_URL", maint_url)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(store_root))
    monkeypatch.setattr(
        ee_mod, "build_single_provider", lambda _name: _RecordingProvider({})
    )

    unscoped = await _run_extract_entities(
        _ExtractEntitiesRequest(
            provider="stub_provider",
            model="stub-model",
            max_cost_usd=Decimal("1.00"),
            limit=None,
            organization_id=None,
            extractor_version="v-cli-unscoped",
        )
    )
    scoped = await _run_extract_entities(
        _ExtractEntitiesRequest(
            provider="stub_provider",
            model="stub-model",
            max_cost_usd=Decimal("1.00"),
            limit=None,
            organization_id=org_id,
            extractor_version="v-cli-scoped",
        )
    )
    assert unscoped["organizations_processed"] >= 1
    assert unscoped["passages_extracted"] == scoped["passages_extracted"] == 1
    assert unscoped["mentions_stored"] == scoped["mentions_stored"] == 1
