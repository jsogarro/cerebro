"""The revision migration enforces what the ORM declares, and erasure reaches it."""

import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import CheckConstraint, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession, create_async_engine
from testcontainers.postgres import PostgresContainer

from src.models.db.base import Base
from src.models.db.document_revision import (
    ALL_REASON_CODES,
    OUTCOMES,
    REASONS_BY_OUTCOME,
    REVISION_STATUS_REASONS,
)
from src.models.db.job_constants import JOB_STATUSES
from src.models.db.user import User

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
NEW_TABLES = frozenset({"document_revisions", "revision_items"})
PREVIOUS_HEAD = "d8e4f2a6c9b1"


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


def test_there_is_exactly_one_head_and_it_chains_on_the_similarity_link() -> None:
    heads = [
        line for line in _alembic("postgresql://x/y", "heads").splitlines() if line
    ]
    assert len(heads) == 1
    assert "d3a9c5b7e1f2" in _alembic("postgresql://x/y", "history")
    revision = (
        REPO_ROOT / "alembic" / "versions" / "d3a9c5b7e1f2_add_document_revisions.py"
    ).read_text()
    assert f'down_revision: str | Sequence[str] | None = "{PREVIOUS_HEAD}"' in revision


async def test_tables_have_tenant_rls_policies(connection: AsyncConnection) -> None:
    rows = await connection.execute(
        text("SELECT tablename, policyname FROM pg_policies WHERE schemaname='public'")
    )
    policies = {(r[0], r[1]) for r in rows}
    assert {(t, f"tenant_isolation_{t}") for t in NEW_TABLES} <= policies
    flags = await connection.execute(
        text(
            "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class "
            "WHERE relname IN ('document_revisions', 'revision_items')"
        )
    )
    assert {r[0]: (r[1], r[2]) for r in flags.all()} == dict.fromkeys(
        NEW_TABLES, (True, True)
    )


async def test_every_orm_check_unique_and_index_exists_in_the_migrated_database(
    connection: AsyncConnection,
) -> None:
    tables = [t for t in Base.metadata.tables.values() if t.name in NEW_TABLES]
    declared_checks = {
        (t.name, c.name)
        for t in tables
        for c in t.constraints
        if isinstance(c, CheckConstraint) and c.name
    }
    declared_indexes = {(t.name, i.name) for t in tables for i in t.indexes}
    constraints = await connection.execute(
        text(
            "SELECT rel.relname, con.conname FROM pg_constraint con "
            "JOIN pg_class rel ON rel.oid = con.conrelid"
        )
    )
    found = {(r[0], r[1]) for r in constraints}
    indexes = await connection.execute(
        text("SELECT tablename, indexname FROM pg_indexes WHERE schemaname='public'")
    )
    assert declared_checks and declared_indexes
    assert declared_checks <= found
    assert declared_indexes <= {(r[0], r[1]) for r in indexes}
    assert {
        ("document_revisions", "uq_document_revisions_id_critique"),
        ("critique_findings", "uq_critique_findings_critique_id"),
        ("revision_items", "fk_revision_items_revision_critique"),
        ("revision_items", "fk_revision_items_critique_finding"),
    } <= found


async def _user(connection: AsyncConnection) -> uuid.UUID:
    user_id = uuid.uuid4()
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
    return user_id


async def _document(connection: AsyncConnection) -> tuple[uuid.UUID, uuid.UUID]:
    document_id, user_id = uuid.uuid4(), await _user(connection)
    await connection.execute(
        text(
            "INSERT INTO uploaded_documents (id, organization_id, user_id, "
            "filename_enc, media_type, source_sha256, text_sha256, char_count, "
            "pages, extractor_version, invisible_chars_removed, text_enc, "
            "declared_authors_enc, expires_at) VALUES (:id, gen_random_uuid(), :usr, "
            "'f', 'pdf', 's', 't', 5, '[]', 'v', 0, 'x', 'y', now())"
        ),
        {"id": document_id, "usr": user_id},
    )
    return document_id, user_id


async def _critique(
    connection: AsyncConnection, document_id: uuid.UUID, user_id: uuid.UUID
) -> uuid.UUID:
    critique_id = uuid.uuid4()
    await connection.execute(
        text(
            "INSERT INTO document_critiques (id, document_id, organization_id, "
            "user_id, status, model_id, temperature, prompt_versions, "
            "consent_text_version, consent_text_sha256, consent_recorded_at, "
            "reserved_units, role_outcomes) VALUES (:id, :doc, gen_random_uuid(), "
            ":usr, 'succeeded', 'm', 0.2, '{}', 'v', 's', now(), 1, '{}')"
        ),
        {"id": critique_id, "doc": document_id, "usr": user_id},
    )
    return critique_id


async def _finding(connection: AsyncConnection, critique_id: uuid.UUID) -> uuid.UUID:
    finding_id = uuid.uuid4()
    await connection.execute(
        text(
            "INSERT INTO critique_findings (id, critique_id, organization_id, "
            "user_id, role, category, severity, quote_enc, raw_start, raw_end, page, "
            "match_kind, problem_enc, fix_enc) VALUES (:id, :cid, "
            "gen_random_uuid(), gen_random_uuid(), 'methods', 'c', 'major', 'q', 0, 1, "
            "1, 'exact', 'p', 'f')"
        ),
        {"id": finding_id, "cid": critique_id},
    )
    return finding_id


async def _revision(
    connection: AsyncConnection,
    critique_id: uuid.UUID,
    *,
    status: str = "succeeded",
    reason: str | None = None,
) -> uuid.UUID:
    revision_id = uuid.uuid4()
    await connection.execute(
        text(
            "INSERT INTO document_revisions (id, critique_id, organization_id, "
            "user_id, status, status_reason, model_id, temperature, "
            "consent_text_version, consent_text_sha256, consent_recorded_at, "
            "reserved_units, counts) VALUES (:id, :cid, gen_random_uuid(), "
            "gen_random_uuid(), :status, :reason, 'm', 0.2, 'v', 's', now(), 1, '{}')"
        ),
        {"id": revision_id, "cid": critique_id, "status": status, "reason": reason},
    )
    return revision_id


async def _item(
    connection: AsyncConnection,
    revision_id: uuid.UUID,
    critique_id: uuid.UUID,
    *,
    finding_id: uuid.UUID | None = None,
    match_id: uuid.UUID | None = None,
    outcome: str = "accepted",
    reason: str | None = None,
    replacement: str | None = "r",
) -> None:
    await connection.execute(
        text(
            "INSERT INTO revision_items (id, revision_id, critique_id, "
            "organization_id, user_id, position, finding_id, similarity_match_id, "
            "outcome, reason, raw_start, raw_end, replacement_enc) VALUES "
            "(gen_random_uuid(), :rid, :cid, gen_random_uuid(), gen_random_uuid(), "
            "0, :fid, :mid, :outcome, :reason, 0, 1, :rep)"
        ),
        {
            "rid": revision_id,
            "cid": critique_id,
            "fid": finding_id,
            "mid": match_id,
            "outcome": outcome,
            "reason": reason,
            "rep": replacement,
        },
    )


async def _graph(
    connection: AsyncConnection,
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
    document_id, user_id = await _document(connection)
    critique_id = await _critique(connection, document_id, user_id)
    return (
        critique_id,
        await _finding(connection, critique_id),
        await _revision(connection, critique_id),
        document_id,
    )


@pytest.mark.parametrize("status", JOB_STATUSES)
async def test_every_job_status_is_accepted(
    connection: AsyncConnection, status: str
) -> None:
    document_id, user_id = await _document(connection)
    critique_id = await _critique(connection, document_id, user_id)
    await _revision(connection, critique_id, status=status)


@pytest.mark.parametrize("reason", [None, *REVISION_STATUS_REASONS])
async def test_every_status_reason_the_service_writes_is_accepted(
    connection: AsyncConnection, reason: str | None
) -> None:
    document_id, user_id = await _document(connection)
    critique_id = await _critique(connection, document_id, user_id)
    await _revision(connection, critique_id, status="failed", reason=reason)


@pytest.mark.parametrize(
    "override", [{"status": "cancelled"}, {"reason": "boom: exception text"}]
)
async def test_unknown_statuses_and_reasons_are_rejected(
    connection: AsyncConnection, override: dict[str, str]
) -> None:
    document_id, user_id = await _document(connection)
    critique_id = await _critique(connection, document_id, user_id)
    with pytest.raises(IntegrityError):
        await _revision(connection, critique_id, **override)


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [(o, r) for o, codes in REASONS_BY_OUTCOME.items() for r in codes],
)
async def test_every_reason_is_accepted_with_its_own_outcome(
    connection: AsyncConnection, outcome: str, reason: str
) -> None:
    critique_id, finding_id, revision_id, _ = await _graph(connection)
    await _item(
        connection,
        revision_id,
        critique_id,
        finding_id=finding_id,
        outcome=outcome,
        reason=reason,
        replacement=None,
    )


async def test_an_accepted_item_has_no_reason_and_carries_text(
    connection: AsyncConnection,
) -> None:
    critique_id, finding_id, revision_id, _ = await _graph(connection)
    await _item(connection, revision_id, critique_id, finding_id=finding_id)


@pytest.mark.parametrize(
    "override",
    [
        {"outcome": "rejected_guard", "reason": "model_flag", "replacement": None},
        {"outcome": "flagged", "reason": "markup", "replacement": None},
        {"outcome": "rejected_verifier", "reason": "markup", "replacement": None},
        {"outcome": "accepted", "reason": "markup"},
        {"outcome": "flagged", "reason": None, "replacement": None},
        {"outcome": "rejected_guard", "reason": "markup", "replacement": "text"},
        {"outcome": "accepted", "reason": None, "replacement": None},
        {"outcome": "applied", "reason": None},
    ],
)
async def test_outcome_reason_and_replacement_checks_reject_bad_rows(
    connection: AsyncConnection, override: dict[str, Any]
) -> None:
    critique_id, finding_id, revision_id, _ = await _graph(connection)
    with pytest.raises(IntegrityError):
        await _item(
            connection, revision_id, critique_id, finding_id=finding_id, **override
        )


async def test_the_reason_vocabulary_has_no_unlisted_code() -> None:
    assert len(ALL_REASON_CODES) == len(set(ALL_REASON_CODES))
    assert set(OUTCOMES) == {"accepted", *REASONS_BY_OUTCOME}


async def test_an_item_names_exactly_one_subject(connection: AsyncConnection) -> None:
    critique_id, _, revision_id, _ = await _graph(connection)
    with pytest.raises(IntegrityError):
        await _item(
            connection,
            revision_id,
            critique_id,
            outcome="flagged",
            reason="model_flag",
            replacement=None,
        )


async def test_a_finding_from_another_critique_cannot_be_attached(
    connection: AsyncConnection,
) -> None:
    critique_id, _, revision_id, document_id = await _graph(connection)
    user_id = await _user(connection)
    other_document = uuid.uuid4()
    await connection.execute(
        text("UPDATE uploaded_documents SET id = id WHERE id = :id"),
        {"id": document_id},
    )
    other_critique = await _critique(connection, document_id, user_id)
    foreign_finding = await _finding(connection, other_critique)
    assert other_document != foreign_finding
    with pytest.raises(IntegrityError):
        await _item(
            connection,
            revision_id,
            critique_id,
            finding_id=foreign_finding,
            outcome="flagged",
            reason="model_flag",
            replacement=None,
        )


async def test_an_item_critique_must_be_its_revisions_critique(
    connection: AsyncConnection,
) -> None:
    critique_id, _, revision_id, document_id = await _graph(connection)
    other_critique = await _critique(connection, document_id, await _user(connection))
    other_finding = await _finding(connection, other_critique)
    with pytest.raises(IntegrityError):
        await _item(
            connection,
            revision_id,
            other_critique,
            finding_id=other_finding,
            outcome="flagged",
            reason="model_flag",
            replacement=None,
        )
    assert critique_id != other_critique


async def test_deleting_a_critique_removes_its_revisions_and_items(
    connection: AsyncConnection,
) -> None:
    critique_id, finding_id, revision_id, _ = await _graph(connection)
    await _item(connection, revision_id, critique_id, finding_id=finding_id)
    await connection.execute(
        text("DELETE FROM document_critiques WHERE id = :id"), {"id": critique_id}
    )
    for sql in (
        "SELECT count(*) FROM document_revisions WHERE id = :id",
        "SELECT count(*) FROM revision_items WHERE revision_id = :id",
    ):
        assert await connection.scalar(text(sql), {"id": revision_id}) == 0


async def test_a_core_delete_of_the_document_reaches_revisions(
    connection: AsyncConnection,
) -> None:
    critique_id, finding_id, revision_id, document_id = await _graph(connection)
    await _item(connection, revision_id, critique_id, finding_id=finding_id)
    await connection.execute(
        text("DELETE FROM uploaded_documents WHERE id = :id"), {"id": document_id}
    )
    assert (
        await connection.scalar(
            text("SELECT count(*) FROM revision_items WHERE revision_id = :id"),
            {"id": revision_id},
        )
        == 0
    )


async def test_deleting_a_user_reaches_revisions_through_their_documents(
    connection: AsyncConnection,
) -> None:
    critique_id, finding_id, revision_id, document_id = await _graph(connection)
    await _item(connection, revision_id, critique_id, finding_id=finding_id)
    user_id = await connection.scalar(
        text("SELECT user_id FROM uploaded_documents WHERE id = :id"),
        {"id": document_id},
    )
    await connection.execute(text("DELETE FROM users WHERE id = :id"), {"id": user_id})
    assert (
        await connection.scalar(
            text("SELECT count(*) FROM document_revisions WHERE id = :id"),
            {"id": revision_id},
        )
        == 0
    )


async def test_downgrade_removes_tables_policies_and_the_unique_constraint(
    url: str,
) -> None:
    _alembic(url, "upgrade", "head")
    _alembic(url, "downgrade", PREVIOUS_HEAD)
    engine = create_async_engine(url.replace("postgresql://", "postgresql+asyncpg://"))
    try:
        async with engine.connect() as connection:
            tables = await connection.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname='public'")
            )
            assert not NEW_TABLES & {r[0] for r in tables}
            policies = await connection.execute(
                text("SELECT tablename FROM pg_policies WHERE schemaname='public'")
            )
            assert not NEW_TABLES & {r[0] for r in policies}
            unique = await connection.scalar(
                text(
                    "SELECT count(*) FROM pg_constraint "
                    "WHERE conname = 'uq_critique_findings_critique_id'"
                )
            )
            assert unique == 0
    finally:
        await engine.dispose()
        _alembic(url, "upgrade", "head")


async def _check_with_match(
    connection: AsyncConnection, document_id: uuid.UUID
) -> tuple[uuid.UUID, uuid.UUID]:
    check_id, match_id = uuid.uuid4(), uuid.uuid4()
    await connection.execute(
        text(
            "INSERT INTO similarity_checks (id, document_id, organization_id, user_id, "
            "status, options, coverage, policy_versions) SELECT :cid, :doc, "
            "organization_id, user_id, 'succeeded', '{}', '{}', '{}' "
            "FROM uploaded_documents WHERE id = :doc"
        ),
        {"cid": check_id, "doc": document_id},
    )
    await connection.execute(
        text(
            "INSERT INTO similarity_matches (id, check_id, organization_id, user_id, "
            "kind, attribution, from_user_upload, doc_start, doc_end, tokens, "
            "source_origin, source_id, source_title_enc, source_licence, "
            "source_text_kind, src_start, src_end, normalizations_applied, "
            "declared_author_overlap, section) SELECT :mid, :cid, organization_id, "
            "user_id, 'verbatim', 'unattributed', false, 0, 5, 9, 'openalex', 'W1', "
            "'t', '{}', 'abstract', 0, 5, '[]', false, 'body' "
            "FROM uploaded_documents WHERE id = :doc"
        ),
        {"mid": match_id, "cid": check_id, "doc": document_id},
    )
    return check_id, match_id


async def test_deleting_the_attached_check_clears_the_revisions_link_and_keeps_the_revision(
    connection: AsyncConnection,
) -> None:
    critique_id, _, revision_id, document_id = await _graph(connection)
    check_id, _ = await _check_with_match(connection, document_id)
    await connection.execute(
        text("UPDATE document_revisions SET similarity_check_id = :c WHERE id = :r"),
        {"c": check_id, "r": revision_id},
    )
    await connection.execute(
        text("DELETE FROM similarity_checks WHERE id = :c"), {"c": check_id}
    )
    link = await connection.execute(
        text(
            "SELECT count(*), count(similarity_check_id) FROM document_revisions WHERE id = :r"
        ),
        {"r": revision_id},
    )
    assert tuple(link.one()) == (1, 0)
    assert critique_id


async def test_a_flag_item_follows_its_match_and_its_check(
    connection: AsyncConnection,
) -> None:
    critique_id, _, revision_id, document_id = await _graph(connection)
    for delete_sql in (
        "DELETE FROM similarity_matches WHERE id = :m",
        "DELETE FROM similarity_checks WHERE id = (SELECT check_id FROM similarity_matches WHERE id = :m)",
    ):
        _, match_id = await _check_with_match(connection, document_id)
        await _item(
            connection,
            revision_id,
            critique_id,
            match_id=match_id,
            outcome="flagged",
            reason="similarity_flag",
            replacement=None,
        )
        await connection.execute(text(delete_sql), {"m": match_id})
        assert (
            await connection.scalar(
                text(
                    "SELECT count(*) FROM revision_items WHERE similarity_match_id = :m"
                ),
                {"m": match_id},
            )
            == 0
        )


async def test_an_item_cannot_point_at_a_match_that_does_not_exist(
    connection: AsyncConnection,
) -> None:
    critique_id, _, revision_id, _ = await _graph(connection)
    with pytest.raises(IntegrityError):
        await _item(
            connection,
            revision_id,
            critique_id,
            match_id=uuid.uuid4(),
            outcome="flagged",
            reason="similarity_flag",
            replacement=None,
        )


async def test_a_vanished_match_costs_only_its_own_flag(
    connection: AsyncConnection,
) -> None:
    from src.repositories.revision_repository import NewItem, RevisionRepository

    critique_id, finding_id, revision_id, document_id = await _graph(connection)
    _, alive = await _check_with_match(connection, document_id)
    org = await connection.scalar(
        text("SELECT organization_id FROM document_revisions WHERE id = :r"),
        {"r": revision_id},
    )
    user = await connection.scalar(
        text("SELECT user_id FROM document_revisions WHERE id = :r"), {"r": revision_id}
    )
    async with AsyncSession(bind=connection, expire_on_commit=False) as session:
        await RevisionRepository(session, None).add_items(
            revision_id=revision_id,
            critique_id=critique_id,
            organization_id=org,
            user_id=user,
            items=[
                NewItem(0, finding_id, None, "flagged", "model_flag", 0, 1),
                NewItem(1, None, uuid.uuid4(), "flagged", "similarity_flag", 0, 1),
                NewItem(2, None, alive, "flagged", "similarity_flag", 0, 1),
            ],
        )
    positions = await connection.execute(
        text(
            "SELECT position FROM revision_items WHERE revision_id = :r ORDER BY position"
        ),
        {"r": revision_id},
    )
    assert [r[0] for r in positions] == [0, 2]


_PG_TYPES = {
    "UUID": "uuid",
    "PortableUUID": "uuid",
    "String": "character varying",
    "Integer": "integer",
    "Float": "double precision",
    "Text": "text",
    "JSON": "json",
    "DateTime": "timestamp with time zone",
}


async def test_the_migrated_checks_types_nullability_and_ondelete_equal_the_orm(
    connection: AsyncConnection,
) -> None:
    from sqlalchemy import ForeignKeyConstraint

    tables = [t for t in Base.metadata.tables.values() if t.name in NEW_TABLES]
    defs = {
        (r[0], r[1]): r[2]
        for r in await connection.execute(
            text(
                "SELECT rel.relname, con.conname, pg_get_constraintdef(con.oid) "
                "FROM pg_constraint con JOIN pg_class rel ON rel.oid = con.conrelid "
                "WHERE con.contype = 'c'"
            )
        )
    }
    for table in tables:
        for constraint in table.constraints:
            if isinstance(constraint, CheckConstraint) and constraint.name:
                db = defs[(table.name, constraint.name)]
                orm = await _normalised_check(
                    connection, table.name, str(constraint.sqltext)
                )
                assert orm == db, constraint.name
        for column in table.columns:
            info = (
                await connection.execute(
                    text(
                        "SELECT data_type, is_nullable FROM information_schema.columns "
                        "WHERE table_name = :t AND column_name = :c"
                    ),
                    {"t": table.name, "c": column.name},
                )
            ).one()
            assert (info[1] == "YES") == bool(column.nullable), (
                table.name,
                column.name,
            )
            assert info[0] == _PG_TYPES[type(column.type).__name__], (
                table.name,
                column.name,
                info[0],
            )
    actions = {"c": "CASCADE", "n": "SET NULL", "a": "NO ACTION", "r": "RESTRICT"}
    rows = await connection.execute(
        text(
            "SELECT rel.relname, "
            "(SELECT array_agg(att.attname ORDER BY k.ord) FROM unnest(con.conkey) "
            "WITH ORDINALITY AS k(attnum, ord) JOIN pg_attribute att "
            "ON att.attrelid = con.conrelid AND att.attnum = k.attnum), "
            "con.confdeltype FROM pg_constraint con "
            "JOIN pg_class rel ON rel.oid = con.conrelid WHERE con.contype = 'f'"
        )
    )
    deltype = {
        (r[0], tuple(r[1])): actions[r[2].decode() if isinstance(r[2], bytes) else r[2]]
        for r in rows
    }
    for table in tables:
        for fk in (c for c in table.constraints if isinstance(c, ForeignKeyConstraint)):
            key = (table.name, tuple(fk.column_keys))
            ondelete = (fk.ondelete or "NO ACTION").upper()
            assert deltype[key] == ondelete, key


async def _normalised_check(
    connection: AsyncConnection, table: str, expression: str
) -> str:
    """Postgres's own rendering of the ORM's CHECK text, built on a copy of the table."""
    await connection.execute(text(f"CREATE TEMP TABLE probe (LIKE {table})"))
    try:
        await connection.execute(
            text(f"ALTER TABLE probe ADD CONSTRAINT probe_check CHECK ({expression})")
        )
        return str(
            await connection.scalar(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'probe_check'"
                )
            )
        )
    finally:
        await connection.execute(text("DROP TABLE probe"))
