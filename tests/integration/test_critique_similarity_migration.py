"""A critique's link to the similarity check it read: constraint, detach on delete, downgrade."""

import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession, create_async_engine
from testcontainers.postgres import PostgresContainer

from src.models.db.user import User

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
REVISION = "c9f4a2d7e1b3"


def _alembic(url: str, *args: str) -> str:
    result = subprocess.run(
        [str(ALEMBIC), *args],
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": url},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return result.stdout


@pytest.fixture(name="server", scope="module")
def server_fixture() -> Iterator[PostgresContainer]:
    with PostgresContainer(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest.fixture(name="url", scope="module")
def url_fixture(server: PostgresContainer) -> str:
    host, port = server.get_container_host_ip(), server.get_exposed_port(5432)
    return f"postgresql://{server.username}:{server.password}@{host}:{port}/{server.dbname}"


@pytest.fixture(name="migrated", scope="module")
def migrated_fixture(url: str) -> str:
    _alembic(url, "upgrade", "head")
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


def test_the_revision_is_the_single_head() -> None:
    heads = [
        line for line in _alembic("postgresql://x/y", "heads").splitlines() if line
    ]
    assert len(heads) == 1
    revisions = list(
        (REPO_ROOT / "alembic" / "versions").glob("*critique_similarity_check.py")
    )
    assert len(revisions) == 1
    history = _alembic("postgresql://x/y", "history", "-r", f":{REVISION}")
    assert REVISION in history
    assert "c9d4a7e2b6f1" in history
    assert 'down_revision: str | Sequence[str] | None = "' in revisions[0].read_text()


async def test_the_column_is_a_nullable_uuid_that_detaches_on_delete(
    connection: AsyncConnection,
) -> None:
    column = (
        await connection.execute(
            text(
                "SELECT data_type, is_nullable FROM information_schema.columns "
                "WHERE table_name = 'document_critiques' "
                "AND column_name = 'similarity_check_id'"
            )
        )
    ).one()
    assert tuple(column) == ("uuid", "YES")
    digest_column = (
        await connection.execute(
            text(
                "SELECT data_type, is_nullable FROM information_schema.columns "
                "WHERE table_name = 'similarity_checks' "
                "AND column_name = 'document_text_sha256'"
            )
        )
    ).one()
    assert tuple(digest_column) == ("character varying", "YES")
    action = await connection.scalar(
        text(
            "SELECT confdeltype FROM pg_constraint WHERE conname = "
            "'fk_document_critiques_similarity_check_id_similarity_checks'"
        )
    )
    assert action in ("n", b"n")


async def _seed(connection: AsyncConnection) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    document_id, check_id, critique_id, user_id = (uuid.uuid4() for _ in range(4))
    async with AsyncSession(bind=connection, expire_on_commit=False) as session:
        session.add(
            User(
                id=user_id,
                email=f"{user_id}@example.com",
                username=str(user_id),
                hashed_password="x",
            )
        )
        await session.flush()
    org = uuid.uuid4()
    await connection.execute(
        text(
            "INSERT INTO uploaded_documents (id, organization_id, user_id, "
            "filename_enc, media_type, source_sha256, text_sha256, char_count, "
            "pages, extractor_version, invisible_chars_removed, text_enc, "
            "declared_authors_enc, expires_at) VALUES (:id, :org, :usr, 'f', 'pdf', "
            "'s', 't', 5, '[]', 'v', 0, 'x', 'y', now())"
        ),
        {"id": document_id, "org": org, "usr": user_id},
    )
    await connection.execute(
        text(
            "INSERT INTO similarity_checks (id, document_id, organization_id, "
            "user_id, status, options, coverage, policy_versions) VALUES (:id, :doc, "
            ":org, :usr, 'succeeded', '{}', '{}', '{}')"
        ),
        {"id": check_id, "doc": document_id, "org": org, "usr": user_id},
    )
    await connection.execute(
        text(
            "INSERT INTO document_critiques (id, document_id, organization_id, "
            "user_id, status, model_id, temperature, prompt_versions, "
            "consent_text_version, consent_text_sha256, consent_recorded_at, "
            "reserved_units, role_outcomes, similarity_check_id) VALUES (:id, :doc, "
            ":org, :usr, 'succeeded', 'm', 0.2, '{}', 'critique-consent-v2', 's', "
            "now(), 1, '{}', :chk)"
        ),
        {
            "id": critique_id,
            "doc": document_id,
            "org": org,
            "usr": user_id,
            "chk": check_id,
        },
    )
    return document_id, check_id, critique_id


async def test_deleting_the_check_clears_the_link_and_keeps_the_critique(
    connection: AsyncConnection,
) -> None:
    _, check_id, critique_id = await _seed(connection)
    await connection.execute(
        text("DELETE FROM similarity_checks WHERE id = :id"), {"id": check_id}
    )
    row = (
        await connection.execute(
            text(
                "SELECT similarity_check_id, consent_text_version "
                "FROM document_critiques WHERE id = :id"
            ),
            {"id": critique_id},
        )
    ).one()
    assert tuple(row) == (None, "critique-consent-v2")


async def test_a_link_to_a_check_that_does_not_exist_is_refused(
    connection: AsyncConnection,
) -> None:
    _, _, critique_id = await _seed(connection)
    with pytest.raises(IntegrityError):
        await connection.execute(
            text(
                "UPDATE document_critiques SET similarity_check_id = :chk WHERE id = :id"
            ),
            {"chk": uuid.uuid4(), "id": critique_id},
        )


async def test_deleting_the_document_still_removes_the_critique_and_the_check(
    connection: AsyncConnection,
) -> None:
    document_id, check_id, critique_id = await _seed(connection)
    await connection.execute(
        text("DELETE FROM uploaded_documents WHERE id = :id"), {"id": document_id}
    )
    critiques = await connection.scalar(
        text("SELECT count(*) FROM document_critiques WHERE id = :id"),
        {"id": critique_id},
    )
    checks = await connection.scalar(
        text("SELECT count(*) FROM similarity_checks WHERE id = :id"), {"id": check_id}
    )
    assert (critiques, checks) == (0, 0)


async def test_downgrade_drops_the_column_and_upgrade_restores_it(url: str) -> None:
    _alembic(url, "upgrade", "head")
    _alembic(url, "downgrade", f"{REVISION}-1")
    engine = create_async_engine(url.replace("postgresql://", "postgresql+asyncpg://"))
    try:
        async with engine.connect() as connection:
            present = await connection.scalar(
                text(
                    "SELECT count(*) FROM information_schema.columns WHERE "
                    "(table_name = 'document_critiques' AND "
                    "column_name = 'similarity_check_id') OR "
                    "(table_name = 'similarity_checks' AND "
                    "column_name = 'document_text_sha256')"
                )
            )
            assert present == 0
    finally:
        await engine.dispose()
        _alembic(url, "upgrade", "head")


async def test_the_link_is_indexed_so_deleting_a_check_does_not_scan_critiques(
    connection: AsyncConnection,
) -> None:
    definition = await connection.scalar(
        text(
            "SELECT indexdef FROM pg_indexes WHERE "
            "indexname = 'ix_document_critiques_similarity_check'"
        )
    )
    assert definition is not None and "(similarity_check_id)" in definition
