"""PostgreSQL barrier tests for the document deletion-fence protocol.

Every assertion runs against a real PostgreSQL instance migrated through
Alembic with the production roles (``cerebro_app`` and ``cerebro_maint``) under
``FORCE ROW LEVEL SECURITY``.

Proves both concurrent linearizable orderings across ordinary delete, retention
expiry purge, and GDPR erasure:

* Order A: result writer acquires the parent row lock and pauses; deletion
  blocks on that lock; writer commits results; deletion unblocks and removes
  the parent and all committed derived records before returning.
* Order B: deletion locks the parent, invalidates ``deletion_generation``, and
  pauses before commit; result writer blocks on the parent lock; deletion
  commits; writer unblocks, sees the missing/invalidated fence, and writes zero
  derived records.
* No database lock is held while a model or network call runs.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.critique.model import ModelReply
from src.agents.critique.panel import KeptIssue
from src.api.routes.users import delete_user_gdpr, erase_user_documents
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.core.contracts.redaction import snapshot_digest
from src.core.memory_encryption import MemoryEncryption
from src.models.db.document_critique import (
    DOCUMENT_CRITIQUES,
    DocumentCritique,
)
from src.models.db.document_revision import DOCUMENT_REVISIONS
from src.models.db.session import tenant_session
from src.models.db.similarity_check import SIMILARITY_CHECKS
from src.models.db.user import User
from src.repositories.critique_repository import CritiqueRepository
from src.repositories.revision_repository import NewItem, RevisionRepository
from src.repositories.similarity_repository import (
    MatchRecord,
    NewCheck,
    SimilarityRepository,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.document_fence import FencedReviewModel, is_fence_intact
from src.services.document_jobs import run_job
from src.services.similarity_service import (
    RunResult,
    dependent_documents,
)
from src.services.similarity_service import (
    make_persist as make_similarity_persist,
)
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

KEY = Fernet.generate_key().decode()
TEXT = "Alpha sentence about methods. Beta sentence about observed results."


@pytest.fixture(autouse=True)
def _document_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)


def _cipher() -> MemoryEncryption:
    return MemoryEncryption(KEY, env_fallback=False)


async def _seed_user_and_doc(
    admin: Factory,
    app: Factory,
    *,
    expires_in: timedelta = timedelta(days=1),
    text_body: str = TEXT,
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    org_id, user_id = uuid.uuid4(), uuid.uuid4()
    async with admin() as session:
        session.add(
            User(
                id=user_id,
                organization_id=org_id,
                email=f"{user_id}@example.com",
                username=str(user_id),
                hashed_password="x",
            )
        )
        await session.commit()
    extracted = ExtractedText(
        text=text_body,
        pages=(PageSpan(1, 0, len(text_body)),),
        text_sha256=snapshot_digest(text_body.encode()),
        source_sha256=snapshot_digest(b"raw-upload"),
    )
    async with tenant_session(app, org_id) as session:
        doc = await UploadedDocumentRepository(session, _cipher()).create(
            organization_id=org_id,
            user_id=user_id,
            filename="paper.txt",
            media_type="plain",
            extracted=extracted,
            extractor_version="test-1",
            invisible_chars_removed=0,
            declared_authors=["Ada"],
            expires_at=datetime.now(UTC) + expires_in,
        )
        await session.commit()
        return org_id, user_id, doc.id


async def _seed_critique(
    app: Factory, org_id: uuid.UUID, user_id: uuid.UUID, doc_id: uuid.UUID
) -> tuple[uuid.UUID, datetime]:
    async with tenant_session(app, org_id) as session:
        row = await CritiqueRepository(session, _cipher()).create(
            document_id=doc_id,
            organization_id=org_id,
            user_id=user_id,
            model_id="gemini-2.5-flash",
            temperature=0.2,
            prompt_versions={"methods": "a" * 64},
            consent_text_version="critique-consent-v1",
            consent_text_sha256="b" * 64,
            reserved_units=100,
            captured_deletion_generation=0,
        )
        await session.commit()
        return row.id, row.created_at


async def _seed_similarity(
    app: Factory, org_id: uuid.UUID, user_id: uuid.UUID, doc_id: uuid.UUID
) -> tuple[uuid.UUID, datetime]:
    async with tenant_session(app, org_id) as session:
        row = await SimilarityRepository(session, _cipher()).create(
            NewCheck(
                document_id=doc_id,
                organization_id=org_id,
                user_id=user_id,
                options={"own_uploads": False, "comparison_document_ids": []},
                policy_versions={},
                document_text_sha256=snapshot_digest(TEXT.encode()),
                captured_deletion_generation=0,
            )
        )
        await session.commit()
        return row.id, row.created_at


async def _seed_revision(
    app: Factory, org_id: uuid.UUID, user_id: uuid.UUID, doc_id: uuid.UUID
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, datetime]:
    async with tenant_session(app, org_id) as session:
        critiques = CritiqueRepository(session, _cipher())
        critique = await critiques.create(
            document_id=doc_id,
            organization_id=org_id,
            user_id=user_id,
            model_id="gemini-2.5-flash",
            temperature=0.2,
            prompt_versions={},
            consent_text_version="critique-consent-v1",
            consent_text_sha256="b" * 64,
            reserved_units=100,
            captured_deletion_generation=0,
        )
        critique.status = "succeeded"
        await critiques.add_findings(
            critique_id=critique.id,
            organization_id=org_id,
            user_id=user_id,
            issues=[
                KeptIssue(
                    role="methods",
                    category="clarity",
                    severity="major",
                    quote="Alpha sentence",
                    raw_start=0,
                    raw_end=14,
                    page=1,
                    problem="unclear",
                    fix="clarify",
                )
            ],
        )
        findings = await RevisionRepository(session, _cipher()).eligible_findings(
            critique.id, organization_id=org_id, user_id=user_id
        )
        revision = await RevisionRepository(session, _cipher()).create(
            critique_id=critique.id,
            organization_id=org_id,
            user_id=user_id,
            model_id="gemini-2.5-flash",
            temperature=0.2,
            consent_text_version="revision-consent-v1",
            consent_text_sha256="c" * 64,
            reserved_units=100,
            captured_deletion_generation=0,
        )
        await session.commit()
        return critique.id, findings[0].id, revision.id, revision.created_at


async def _wait_for_blocked_lock(
    admin: Factory, task: asyncio.Task[Any], *, timeout_s: float = 10.0
) -> bool:
    """Poll ``pg_locks`` until a backend is genuinely waiting on a row/tx lock."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        if task.done():
            return False
        async with admin() as session:
            waiting = await session.scalar(
                text(
                    "SELECT count(*) FROM pg_locks "
                    "WHERE NOT granted AND locktype IN ('transactionid', 'tuple')"
                )
            )
        if waiting:
            return True
        await asyncio.sleep(0.05)
    return False


async def _admin_counts(
    admin: Factory, doc_id: uuid.UUID, org_id: uuid.UUID
) -> dict[str, int]:
    async with admin() as session:
        return {
            "documents": int(
                await session.scalar(
                    text("SELECT count(*) FROM uploaded_documents WHERE id = :d"),
                    {"d": doc_id},
                )
                or 0
            ),
            "critiques": int(
                await session.scalar(
                    text(
                        "SELECT count(*) FROM document_critiques WHERE document_id = :d"
                    ),
                    {"d": doc_id},
                )
                or 0
            ),
            "findings": int(
                await session.scalar(
                    text(
                        "SELECT count(*) FROM critique_findings WHERE organization_id = :o"
                    ),
                    {"o": org_id},
                )
                or 0
            ),
            "checks": int(
                await session.scalar(
                    text(
                        "SELECT count(*) FROM similarity_checks WHERE document_id = :d"
                    ),
                    {"d": doc_id},
                )
                or 0
            ),
            "matches": int(
                await session.scalar(
                    text(
                        "SELECT count(*) FROM similarity_matches WHERE organization_id = :o"
                    ),
                    {"o": org_id},
                )
                or 0
            ),
            "revisions": int(
                await session.scalar(
                    text(
                        "SELECT count(*) FROM document_revisions WHERE organization_id = :o"
                    ),
                    {"o": org_id},
                )
                or 0
            ),
            "revision_items": int(
                await session.scalar(
                    text(
                        "SELECT count(*) FROM revision_items WHERE organization_id = :o"
                    ),
                    {"o": org_id},
                )
                or 0
            ),
        }


async def _assert_all_reads_empty(
    app: Factory,
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    doc_id: uuid.UUID,
    *,
    critique_id: uuid.UUID | None = None,
    check_id: uuid.UUID | None = None,
    revision_id: uuid.UUID | None = None,
) -> None:
    async with tenant_session(app, org_id) as session:
        docs = UploadedDocumentRepository(session, _cipher())
        assert (
            await docs.get_meta(doc_id, organization_id=org_id, user_id=user_id) is None
        )
        assert (
            await docs.get_text(doc_id, organization_id=org_id, user_id=user_id) is None
        )
        assert await docs.list_recent(organization_id=org_id, user_id=user_id) == []
        if critique_id is not None:
            critiques = CritiqueRepository(session, _cipher())
            assert (
                await critiques.get(
                    critique_id, organization_id=org_id, user_id=user_id
                )
                is None
            )
            assert (
                await critiques.list_for_document(
                    doc_id, organization_id=org_id, user_id=user_id
                )
                == []
            )
        if check_id is not None:
            checks = SimilarityRepository(session, _cipher())
            assert (
                await checks.get(check_id, organization_id=org_id, user_id=user_id)
                is None
            )
            assert (
                await checks.list_for_document(
                    doc_id, organization_id=org_id, user_id=user_id
                )
                == []
            )
        if revision_id is not None:
            revisions = RevisionRepository(session, _cipher())
            assert (
                await revisions.get(
                    revision_id, organization_id=org_id, user_id=user_id
                )
                is None
            )


def _persist_critique(
    critique_id: uuid.UUID, org_id: uuid.UUID, user_id: uuid.UUID, calls: list[int]
) -> Any:
    async def persist(
        session: AsyncSession, _result: Any
    ) -> tuple[str, dict[str, Any]]:
        calls.append(1)
        await CritiqueRepository(session, _cipher()).add_findings(
            critique_id=critique_id,
            organization_id=org_id,
            user_id=user_id,
            issues=[
                KeptIssue(
                    role="methods",
                    category="clarity",
                    severity="major",
                    quote="Alpha sentence",
                    raw_start=0,
                    raw_end=14,
                    page=1,
                    problem="unclear",
                    fix="clarify",
                )
            ],
        )
        return "succeeded", {}

    return persist


# ---- Order A: Writer locks parent first -> Delete waits -> Writer commits -> Delete removes ----


@pytest.mark.parametrize("delete_mode", ["ordinary", "purge", "gdpr"])
async def test_order_a_writer_locks_first_then_delete_waits_and_removes_committed_result(
    admin: Factory, app: Factory, maint: Factory, delete_mode: str
) -> None:
    org_id, user_id, doc_id = await _seed_user_and_doc(admin, app)
    critique_id, created_at = await _seed_critique(app, org_id, user_id, doc_id)

    writer_locked = asyncio.Event()
    release_writer = asyncio.Event()
    persist_calls: list[int] = []

    async def on_parent_locked() -> None:
        writer_locked.set()
        await asyncio.wait_for(release_writer.wait(), 10)

    async def work() -> str:
        if delete_mode == "purge":
            # Set expiry right before _finish acquires FOR UPDATE (no lock held here)
            # so slow setup/_start never races against a short TTL.
            async with admin() as session:
                await session.execute(
                    text(
                        "UPDATE uploaded_documents "
                        "SET expires_at = now() + interval '1500 milliseconds' "
                        "WHERE id = :d"
                    ),
                    {"d": doc_id},
                )
                await session.commit()
        return "done"

    writer_task = asyncio.create_task(
        run_job(
            table=DOCUMENT_CRITIQUES,
            job_id=critique_id,
            organization_id=org_id,
            document_id=doc_id,
            user_id=user_id,
            created_at=created_at,
            deadline_s=30,
            session_factory=app,
            semaphore=asyncio.Semaphore(1),
            work=work,
            persist=_persist_critique(critique_id, org_id, user_id, persist_calls),
            on_parent_locked=on_parent_locked,
        )
    )
    await asyncio.wait_for(writer_locked.wait(), 10)

    purge_now = datetime.now(UTC)
    if delete_mode == "purge":
        # Poll Postgres's own clock until expires_at has passed while the writer holds the lock.
        deadline = asyncio.get_running_loop().time() + 10.0
        while asyncio.get_running_loop().time() < deadline:
            async with admin() as session:
                row = (
                    await session.execute(
                        text(
                            "SELECT now() >= expires_at, now() "
                            "FROM uploaded_documents WHERE id = :d"
                        ),
                        {"d": doc_id},
                    )
                ).one()
            if row[0]:
                purge_now = row[1]
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("document did not reach expiry in PostgreSQL within timeout")

    async def run_delete() -> int:
        if delete_mode == "ordinary":
            async with tenant_session(app, org_id) as session:
                ok = await UploadedDocumentRepository(session, None).delete(
                    doc_id, organization_id=org_id, user_id=user_id
                )
                await session.commit()
                return int(ok)
        if delete_mode == "purge":
            async with maint() as session:
                count = await UploadedDocumentRepository(session, None).purge_expired(
                    purge_now
                )
                await session.commit()
                return count
        async with tenant_session(app, org_id) as session:
            count, _ = await erase_user_documents(session, user_id)
            await session.commit()
            return count

    delete_task = asyncio.create_task(run_delete())
    assert await _wait_for_blocked_lock(admin, delete_task), (
        f"{delete_mode} delete did not block on the writer's parent row lock"
    )

    release_writer.set()
    await asyncio.wait_for(writer_task, 10)
    deleted_count = await asyncio.wait_for(delete_task, 10)

    assert persist_calls == [1]
    assert deleted_count >= 1
    assert all(v == 0 for v in (await _admin_counts(admin, doc_id, org_id)).values())
    await _assert_all_reads_empty(app, org_id, user_id, doc_id, critique_id=critique_id)


# ---- Order B: Delete locks & invalidates fence first -> Writer waits -> Delete commits -> Writer writes zero rows ----


@pytest.mark.parametrize("delete_mode", ["ordinary", "purge", "gdpr"])
async def test_order_b_delete_fences_first_then_writer_waits_and_writes_zero_rows(
    admin: Factory, app: Factory, maint: Factory, delete_mode: str
) -> None:
    org_id, user_id, doc_id = await _seed_user_and_doc(admin, app)
    critique_id, created_at = await _seed_critique(app, org_id, user_id, doc_id)

    work_started = asyncio.Event()
    finish_work = asyncio.Event()
    delete_fenced = asyncio.Event()
    release_delete = asyncio.Event()
    persist_calls: list[int] = []

    async def work() -> str:
        work_started.set()
        await asyncio.wait_for(finish_work.wait(), 10)
        return "late-result"

    async def on_fenced() -> None:
        delete_fenced.set()
        await asyncio.wait_for(release_delete.wait(), 10)

    writer_task = asyncio.create_task(
        run_job(
            table=DOCUMENT_CRITIQUES,
            job_id=critique_id,
            organization_id=org_id,
            document_id=doc_id,
            user_id=user_id,
            created_at=created_at,
            deadline_s=30,
            session_factory=app,
            semaphore=asyncio.Semaphore(1),
            work=work,
            persist=_persist_critique(critique_id, org_id, user_id, persist_calls),
        )
    )
    await asyncio.wait_for(work_started.wait(), 10)

    if delete_mode == "purge":
        # Writer holds no DB lock inside work(), so admin can expire deterministically.
        async with admin() as session:
            await session.execute(
                text(
                    "UPDATE uploaded_documents "
                    "SET expires_at = now() - interval '1 second' "
                    "WHERE id = :d"
                ),
                {"d": doc_id},
            )
            await session.commit()

    async def run_delete() -> int:
        if delete_mode == "ordinary":
            async with tenant_session(app, org_id) as session:
                ok = await UploadedDocumentRepository(session, None).delete(
                    doc_id,
                    organization_id=org_id,
                    user_id=user_id,
                    on_fenced=on_fenced,
                )
                await session.commit()
                return int(ok)
        if delete_mode == "purge":
            async with maint() as session:
                count = await UploadedDocumentRepository(session, None).purge_expired(
                    datetime.now(UTC), on_fenced=on_fenced
                )
                await session.commit()
                return count
        async with tenant_session(app, org_id) as session:
            count, _ = await erase_user_documents(session, user_id, on_fenced=on_fenced)
            await session.commit()
            return count

    delete_task = asyncio.create_task(run_delete())
    await asyncio.wait_for(delete_fenced.wait(), 10)

    # Now let the writer enter _finish; it must block on the delete's parent row lock.
    finish_work.set()
    assert await _wait_for_blocked_lock(admin, writer_task), (
        f"writer did not block on {delete_mode} delete's parent row lock"
    )

    release_delete.set()
    deleted_count = await asyncio.wait_for(delete_task, 10)
    await asyncio.wait_for(writer_task, 10)

    assert deleted_count >= 1
    assert persist_calls == []
    assert all(v == 0 for v in (await _admin_counts(admin, doc_id, org_id)).values())
    await _assert_all_reads_empty(app, org_id, user_id, doc_id, critique_id=critique_id)


# ---- Revision and Similarity writers honor the same barrier protocol ----


async def test_revision_writer_and_delete_serialize_in_both_orders(
    admin: Factory, app: Factory
) -> None:
    def _make_persist(
        revision_id: uuid.UUID,
        critique_id: uuid.UUID,
        finding_id: uuid.UUID,
        org_id: uuid.UUID,
        user_id: uuid.UUID,
        calls: list[int],
    ) -> Any:
        async def persist(
            session: AsyncSession, _result: Any
        ) -> tuple[str, dict[str, Any]]:
            calls.append(1)
            await RevisionRepository(session, _cipher()).add_items(
                revision_id=revision_id,
                critique_id=critique_id,
                organization_id=org_id,
                user_id=user_id,
                items=[
                    NewItem(
                        position=0,
                        finding_id=finding_id,
                        similarity_match_id=None,
                        outcome="accepted",
                        reason=None,
                        raw_start=0,
                        raw_end=14,
                        replacement="Clear sentence",
                        note="clarified",
                    )
                ],
            )
            return "succeeded", {"counts": {"accepted": 1}}

        return persist

    # Order A: revision writer locks parent first -> delete waits -> writer commits -> delete removes.
    org_a, user_a, doc_a = await _seed_user_and_doc(admin, app)
    critique_a, finding_a, revision_a, created_a = await _seed_revision(
        app, org_a, user_a, doc_a
    )
    writer_locked = asyncio.Event()
    release_writer = asyncio.Event()
    persisted_a: list[int] = []

    async def on_parent_locked() -> None:
        writer_locked.set()
        await asyncio.wait_for(release_writer.wait(), 10)

    async def work_a() -> str:
        return "rev"

    writer_a = asyncio.create_task(
        run_job(
            table=DOCUMENT_REVISIONS,
            job_id=revision_a,
            organization_id=org_a,
            document_id=doc_a,
            user_id=user_a,
            created_at=created_a,
            deadline_s=30,
            session_factory=app,
            semaphore=asyncio.Semaphore(1),
            work=work_a,
            persist=_make_persist(
                revision_a, critique_a, finding_a, org_a, user_a, persisted_a
            ),
            on_parent_locked=on_parent_locked,
        )
    )
    await asyncio.wait_for(writer_locked.wait(), 10)

    async def delete_doc_a() -> bool:
        async with tenant_session(app, org_a) as session:
            ok = await UploadedDocumentRepository(session, None).delete(
                doc_a, organization_id=org_a, user_id=user_a
            )
            await session.commit()
            return ok

    delete_a = asyncio.create_task(delete_doc_a())
    assert await _wait_for_blocked_lock(admin, delete_a)

    release_writer.set()
    await asyncio.wait_for(writer_a, 10)
    assert await asyncio.wait_for(delete_a, 10) is True
    assert persisted_a == [1]
    assert all(v == 0 for v in (await _admin_counts(admin, doc_a, org_a)).values())
    await _assert_all_reads_empty(
        app, org_a, user_a, doc_a, critique_id=critique_a, revision_id=revision_a
    )

    # Order B: delete fences first -> revision writer waits -> delete commits -> writer writes zero rows.
    org_b, user_b, doc_b = await _seed_user_and_doc(admin, app)
    critique_b, finding_b, revision_b, created_b = await _seed_revision(
        app, org_b, user_b, doc_b
    )
    work_started = asyncio.Event()
    finish_work = asyncio.Event()
    delete_fenced = asyncio.Event()
    release_delete = asyncio.Event()
    persisted_b: list[int] = []

    async def work_b() -> str:
        work_started.set()
        await asyncio.wait_for(finish_work.wait(), 10)
        return "late-rev"

    async def on_fenced() -> None:
        delete_fenced.set()
        await asyncio.wait_for(release_delete.wait(), 10)

    writer_b = asyncio.create_task(
        run_job(
            table=DOCUMENT_REVISIONS,
            job_id=revision_b,
            organization_id=org_b,
            document_id=doc_b,
            user_id=user_b,
            created_at=created_b,
            deadline_s=30,
            session_factory=app,
            semaphore=asyncio.Semaphore(1),
            work=work_b,
            persist=_make_persist(
                revision_b, critique_b, finding_b, org_b, user_b, persisted_b
            ),
        )
    )
    await asyncio.wait_for(work_started.wait(), 10)

    async def delete_doc_b() -> bool:
        async with tenant_session(app, org_b) as session:
            ok = await UploadedDocumentRepository(session, None).delete(
                doc_b, organization_id=org_b, user_id=user_b, on_fenced=on_fenced
            )
            await session.commit()
            return ok

    delete_b = asyncio.create_task(delete_doc_b())
    await asyncio.wait_for(delete_fenced.wait(), 10)

    finish_work.set()
    assert await _wait_for_blocked_lock(admin, writer_b)

    release_delete.set()
    assert await asyncio.wait_for(delete_b, 10) is True
    await asyncio.wait_for(writer_b, 10)
    assert persisted_b == []
    assert all(v == 0 for v in (await _admin_counts(admin, doc_b, org_b)).values())
    await _assert_all_reads_empty(
        app, org_b, user_b, doc_b, critique_id=critique_b, revision_id=revision_b
    )


async def test_similarity_writer_locks_comparison_documents_in_ordered_protocol(
    admin: Factory, app: Factory
) -> None:
    """Deleting a comparison doc concurrently drops its matches without deadlock."""
    org_id, user_id, doc_id = await _seed_user_and_doc(admin, app)
    extracted = ExtractedText(
        text=TEXT,
        pages=(PageSpan(1, 0, len(TEXT)),),
        text_sha256=snapshot_digest(TEXT.encode()),
        source_sha256=snapshot_digest(b"comp"),
    )
    async with tenant_session(app, org_id) as session:
        comp_doc = await UploadedDocumentRepository(session, _cipher()).create(
            organization_id=org_id,
            user_id=user_id,
            filename="other.txt",
            media_type="plain",
            extracted=extracted,
            extractor_version="test-1",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        await session.commit()
        comp_id = comp_doc.id

    check_id, created_at = await _seed_similarity(app, org_id, user_id, doc_id)
    work_started = asyncio.Event()
    finish_work = asyncio.Event()
    delete_fenced = asyncio.Event()
    release_delete = asyncio.Event()

    async def work() -> RunResult:
        work_started.set()
        await asyncio.wait_for(finish_work.wait(), 10)
        return RunResult(
            matches=[
                MatchRecord(
                    kind="verbatim",
                    attribution="unattributed",
                    from_user_upload=True,
                    doc_start=0,
                    doc_end=20,
                    tokens=4,
                    source_origin="comparison",
                    source_document_id=comp_id,
                    source_id=str(comp_id),
                    source_title="other.txt",
                    source_year=None,
                    source_licence={},
                    source_text_kind="full_text",
                    src_start=0,
                    src_end=20,
                    source_excerpt="Alpha sentence",
                )
            ],
            coverage={"unavailable_sources": 0, "partial_reasons": []},
            status="succeeded",
            document_text_sha256=snapshot_digest(TEXT.encode()),
        )

    async def on_fenced() -> None:
        delete_fenced.set()
        await asyncio.wait_for(release_delete.wait(), 10)

    writer_task = asyncio.create_task(
        run_job(
            table=SIMILARITY_CHECKS,
            job_id=check_id,
            organization_id=org_id,
            document_id=doc_id,
            user_id=user_id,
            dependent_document_ids=dependent_documents,
            created_at=created_at,
            deadline_s=30,
            session_factory=app,
            semaphore=asyncio.Semaphore(1),
            work=work,
            persist=make_similarity_persist(
                check_id=check_id, organization_id=org_id, user_id=user_id
            ),
        )
    )
    await asyncio.wait_for(work_started.wait(), 10)

    async def delete_comp() -> bool:
        async with tenant_session(app, org_id) as session:
            ok = await UploadedDocumentRepository(session, None).delete(
                comp_id,
                organization_id=org_id,
                user_id=user_id,
                on_fenced=on_fenced,
            )
            await session.commit()
            return ok

    delete_task = asyncio.create_task(delete_comp())
    await asyncio.wait_for(delete_fenced.wait(), 10)

    finish_work.set()
    assert await _wait_for_blocked_lock(admin, writer_task)

    release_delete.set()
    assert await asyncio.wait_for(delete_task, 10) is True
    await asyncio.wait_for(writer_task, 10)

    async with tenant_session(app, org_id) as session:
        view = await SimilarityRepository(session, _cipher()).get(
            check_id, organization_id=org_id, user_id=user_id
        )
    assert view is not None
    assert view.status == "partial"
    assert "source_unavailable" in view.coverage["partial_reasons"]
    assert view.matches == ()


# ---- Fence generation mismatch, pre-provider check, and zero locks across model calls ----


async def test_incremented_deletion_generation_rejects_result_commit_and_provider_calls(
    admin: Factory, app: Factory
) -> None:
    org_id, user_id, doc_id = await _seed_user_and_doc(admin, app)
    critique_id, _created_at = await _seed_critique(app, org_id, user_id, doc_id)

    # Bump deletion_generation directly to isolate generation-check enforcement.
    async with admin() as session:
        await session.execute(
            text(
                "UPDATE uploaded_documents SET deletion_generation = deletion_generation + 1 "
                "WHERE id = :d"
            ),
            {"d": doc_id},
        )
        await session.commit()

    assert (
        await is_fence_intact(
            app,
            document_id=doc_id,
            organization_id=org_id,
            user_id=user_id,
            table=DOCUMENT_CRITIQUES,
            job_id=critique_id,
        )
        is False
    )

    provider_calls = 0

    class _InnerModel:
        model_id = "stub"
        temperature = 0.2

        async def complete(self, prompt: str) -> ModelReply:
            nonlocal provider_calls
            provider_calls += 1
            return ModelReply("ok", "STOP", 1, 1)

    fenced_model = FencedReviewModel(
        _InnerModel(),
        session_factory=app,
        document_id=doc_id,
        organization_id=org_id,
        user_id=user_id,
        table=DOCUMENT_CRITIQUES,
        job_id=critique_id,
    )
    with pytest.raises(asyncio.CancelledError):
        await fenced_model.complete("prompt")
    assert provider_calls == 0

    # Even if a job row is already 'running', _finish must reject on generation mismatch.
    async with admin() as session:
        await session.execute(
            text("UPDATE document_critiques SET status = 'running' WHERE id = :id"),
            {"id": critique_id},
        )
        await session.commit()

    persist_calls: list[int] = []
    # Run _finish directly through run_job by resetting generation? No, test _finish directly:
    from src.services.document_jobs import _finish, _Job

    await _finish(
        _Job(app, DOCUMENT_CRITIQUES, critique_id, org_id, doc_id, user_id),
        "result",
        _persist_critique(critique_id, org_id, user_id, persist_calls),
    )
    assert persist_calls == []
    assert (await _admin_counts(admin, doc_id, org_id))["findings"] == 0


async def test_no_database_lock_is_held_during_model_or_network_call(
    admin: Factory, app: Factory
) -> None:
    org_id, user_id, doc_id = await _seed_user_and_doc(admin, app)
    critique_id, created_at = await _seed_critique(app, org_id, user_id, doc_id)

    locks_seen_during_work: list[tuple[str, str]] = []
    persist_calls: list[int] = []

    async def work() -> str:
        # Inspect pg_locks from a separate admin connection while "model/network call" runs.
        async with admin() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT c.relname, l.mode "
                        "FROM pg_locks l "
                        "JOIN pg_class c ON c.oid = l.relation "
                        "JOIN pg_stat_activity a ON a.pid = l.pid "
                        "WHERE a.usename = 'cerebro_app' "
                        "AND c.relname IN ('uploaded_documents', 'document_critiques', "
                        "'critique_findings', 'similarity_checks', 'document_revisions')"
                    )
                )
            ).all()
            locks_seen_during_work.extend((r[0], r[1]) for r in rows)
        return "ok"

    await run_job(
        table=DOCUMENT_CRITIQUES,
        job_id=critique_id,
        organization_id=org_id,
        document_id=doc_id,
        user_id=user_id,
        created_at=created_at,
        deadline_s=30,
        session_factory=app,
        semaphore=asyncio.Semaphore(1),
        work=work,
        persist=_persist_critique(critique_id, org_id, user_id, persist_calls),
    )

    assert locks_seen_during_work == []
    assert persist_calls == [1]
    async with tenant_session(app, org_id) as session:
        critique = await session.get(DocumentCritique, critique_id)
    assert critique is not None and critique.status == "succeeded"


async def test_delete_user_gdpr_under_force_rls_commits_and_releases_locks_before_memory_purge(
    admin: Factory, app: Factory
) -> None:
    """Calling delete_user_gdpr directly as cerebro_app sets tenant context from
    RLS-exempt ``users``, fences/erases documents and jobs, and holds zero DB locks
    or open transactions when ``memory_system.purge_user_data`` executes.
    """
    org_id, user_id, doc_id = await _seed_user_and_doc(admin, app)
    critique_id, _finding_id, revision_id, _rev_created = await _seed_revision(
        app, org_id, user_id, doc_id
    )
    check_id, _chk_created = await _seed_similarity(app, org_id, user_id, doc_id)
    other_org, other_user, other_doc = await _seed_user_and_doc(admin, app)

    cancelled_tasks: list[str] = []

    async def _park(name: str) -> None:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled_tasks.append(name)
            raise

    jobs: set[asyncio.Task[None]] = {
        asyncio.create_task(
            _park(f"critique:{critique_id}"), name=f"critique:{critique_id}"
        ),
        asyncio.create_task(
            _park(f"revision:{critique_id}:{revision_id}"),
            name=f"revision:{critique_id}:{revision_id}",
        ),
        asyncio.create_task(
            _park(f"similarity:{check_id}"), name=f"similarity:{check_id}"
        ),
    }
    await asyncio.sleep(0)

    observed_locks: list[tuple[str, str]] = []
    observed_idle_in_tx: list[int] = []
    observed_counts_during_purge: dict[str, int] = {}
    observed_user_count_during_purge: list[int] = []

    class _InspectingMemory:
        async def purge_user_data(self, target_user_id: str) -> dict[str, int]:
            assert target_user_id == str(user_id)
            async with admin() as session:
                lock_rows = (
                    await session.execute(
                        text(
                            "SELECT c.relname, l.mode "
                            "FROM pg_locks l "
                            "JOIN pg_class c ON c.oid = l.relation "
                            "JOIN pg_stat_activity a ON a.pid = l.pid "
                            "WHERE a.usename = 'cerebro_app' "
                            "AND c.relname IN ('users', 'uploaded_documents', "
                            "'document_critiques', 'critique_findings', "
                            "'similarity_checks', 'document_revisions', 'revision_items')"
                        )
                    )
                ).all()
                observed_locks.extend((r[0], r[1]) for r in lock_rows)
                idle_in_tx = int(
                    await session.scalar(
                        text(
                            "SELECT count(*) FROM pg_stat_activity "
                            "WHERE usename = 'cerebro_app' "
                            "AND state = 'idle in transaction'"
                        )
                    )
                    or 0
                )
                observed_idle_in_tx.append(idle_in_tx)
                user_count = int(
                    await session.scalar(
                        text("SELECT count(*) FROM users WHERE id = :u"),
                        {"u": user_id},
                    )
                    or 0
                )
                observed_user_count_during_purge.append(user_count)
            observed_counts_during_purge.update(
                await _admin_counts(admin, doc_id, org_id)
            )
            return {"working_memory": 1}

    class _Jwt:
        async def revoke_all_user_tokens(self, target_user_id: str) -> int:
            assert target_user_id == str(user_id)
            return 1

    # Raw cerebro_app session with NO tenant context pre-set.
    async with app() as db:
        body = await delete_user_gdpr(
            user_id,
            db=db,
            memory_system=_InspectingMemory(),  # type: ignore[arg-type]
            audit_logger=None,
            current_user=SimpleNamespace(id=user_id, is_superuser=False),  # type: ignore[arg-type]
            jwt_service=_Jwt(),  # type: ignore[arg-type]
            document_jobs=jobs,
        )

    assert observed_locks == []
    assert observed_idle_in_tx == [0]
    assert observed_user_count_during_purge == [0]
    assert all(v == 0 for v in observed_counts_during_purge.values())
    assert set(cancelled_tasks) == {
        f"critique:{critique_id}",
        f"revision:{critique_id}:{revision_id}",
        f"similarity:{check_id}",
    }
    assert body["memory_purged"] is True
    assert body["deleted"]["uploaded_documents"] == 1
    assert body["deleted"]["users"] == 1
    assert body["deleted"]["memory"] == {"working_memory": 1}
    # Bystander in another organization is completely untouched.
    assert (await _admin_counts(admin, other_doc, other_org))["documents"] == 1
    async with tenant_session(app, other_org) as session:
        assert (
            await UploadedDocumentRepository(session, _cipher()).get_meta(
                other_doc, organization_id=other_org, user_id=other_user
            )
            is not None
        )
