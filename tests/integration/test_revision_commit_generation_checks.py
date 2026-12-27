"""PostgreSQL boundary tests for each revision commit generation check."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select, update

from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.core.contracts.redaction import snapshot_digest
from src.core.memory_encryption import MemoryEncryption
from src.models.db.document_revision import DOCUMENT_REVISIONS, DocumentRevision
from src.models.db.session import tenant_session
from src.models.db.uploaded_document import UploadedDocument
from src.models.db.user import User
from src.repositories.critique_repository import CritiqueRepository
from src.repositories.revision_repository import RevisionRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.document_fence import lock_and_verify_for_commit
from src.services.document_jobs import transition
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
TEXT = "We was testing the claim. The result are clear.\n"


@pytest.fixture(autouse=True)
def _document_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)


def _cipher() -> MemoryEncryption:
    return MemoryEncryption(KEY, env_fallback=False)


async def _seed_running_revision(
    admin: Factory,
    app: Factory,
    *,
    generation: int = 2,
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID, int]:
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
        text=TEXT,
        pages=(PageSpan(1, 0, len(TEXT)),),
        text_sha256=snapshot_digest(TEXT.encode()),
        source_sha256=snapshot_digest(b"raw-upload"),
    )
    async with tenant_session(app, org_id) as session:
        doc = await UploadedDocumentRepository(session, _cipher()).create(
            organization_id=org_id,
            user_id=user_id,
            filename="manuscript.txt",
            media_type="plain",
            extracted=extracted,
            extractor_version="test-1",
            invisible_chars_removed=0,
            declared_authors=["Ada"],
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        await session.commit()
        doc_id = doc.id

    async with admin() as session:
        await session.execute(
            update(UploadedDocument)
            .where(UploadedDocument.id == doc_id)
            .values(deletion_generation=generation)
        )
        await session.commit()

    async with tenant_session(app, org_id) as session:
        critique = await CritiqueRepository(session, _cipher()).create(
            document_id=doc_id,
            organization_id=org_id,
            user_id=user_id,
            model_id="gemini-2.5-flash",
            temperature=0.2,
            prompt_versions={"methods": "a" * 64},
            consent_text_version="critique-consent-v1",
            consent_text_sha256="b" * 64,
            reserved_units=100,
            captured_deletion_generation=generation,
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
            captured_deletion_generation=generation,
        )
        await session.commit()
        revision_id = revision.id

    async with admin() as session:
        await session.execute(
            update(DocumentRevision)
            .where(DocumentRevision.id == revision_id)
            .values(status="running", started_at=datetime.now(UTC))
        )
        await session.commit()

    return org_id, user_id, doc_id, revision_id, generation


async def test_lock_and_verify_rejects_a_moved_generation(
    admin: Factory, app: Factory
) -> None:
    org_id, user_id, doc_id, revision_id, g = await _seed_running_revision(admin, app)

    # Positive control: matching generation succeeds.
    async with tenant_session(app, org_id) as session:
        ok_result = await lock_and_verify_for_commit(
            session,
            table=DOCUMENT_REVISIONS,
            job_id=revision_id,
            document_id=doc_id,
            organization_id=org_id,
            user_id=user_id,
            expected_status="running",
        )
        assert ok_result == (True, g, set())
        await session.rollback()

    async with admin() as session:
        await session.execute(
            update(UploadedDocument)
            .where(UploadedDocument.id == doc_id)
            .values(deletion_generation=g + 1)
        )
        await session.commit()

    async with tenant_session(app, org_id) as session:
        rejected = await lock_and_verify_for_commit(
            session,
            table=DOCUMENT_REVISIONS,
            job_id=revision_id,
            document_id=doc_id,
            organization_id=org_id,
            user_id=user_id,
            expected_status="running",
        )
        assert rejected == (False, None, set())
        await session.rollback()


async def test_the_final_transition_rejects_a_moved_generation(
    admin: Factory, app: Factory
) -> None:
    org_id, _user_id, _doc_id, revision_id, g = await _seed_running_revision(admin, app)

    async with tenant_session(app, org_id) as session:
        rejected = await transition(
            session,
            DOCUMENT_REVISIONS,
            revision_id,
            expected="running",
            new="succeeded",
            expected_generation=g + 1,
        )
        await session.commit()
    assert rejected is False

    async with admin() as session:
        status_after_reject = await session.scalar(
            select(DocumentRevision.status).where(DocumentRevision.id == revision_id)
        )
    assert status_after_reject == "running"

    # Positive control: matching generation transitions the row.
    async with tenant_session(app, org_id) as session:
        accepted = await transition(
            session,
            DOCUMENT_REVISIONS,
            revision_id,
            expected="running",
            new="succeeded",
            expected_generation=g,
        )
        await session.commit()
    assert accepted is True

    async with admin() as session:
        status_after_accept = await session.scalar(
            select(DocumentRevision.status).where(DocumentRevision.id == revision_id)
        )
    assert status_after_accept == "succeeded"
