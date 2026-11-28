"""The revision API: admission order, consent, runs, persistence, downloads, isolation."""

import asyncio
import json
import re
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import pytest_asyncio
import structlog
from cryptography.fernet import Fernet
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.critique.model import ModelReply
from src.agents.critique.panel import KeptIssue
from src.agents.verification_agent import VERIFICATION_INSTRUCTIONS
from src.api.main import app
from src.api.routes.critiques import get_job_session_factory
from src.api.routes.revisions import get_revision_models
from src.auth.models import TokenPayload
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.core.memory_encryption import document_cipher
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.document_critique import DocumentCritique
from src.models.db.document_revision import DocumentRevision, RevisionItem
from src.models.db.session import get_session
from src.models.db.uploaded_document import UploadedDocument, UsageLedger
from src.repositories.critique_repository import CritiqueRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services import revision_service as service
from src.services.revision.apply import apply_edits
from src.services.revision.core import CONCURRENT_WINDOWS
from src.services.revision.guards import Edit
from tests.test_critiques_api import make_check as _make_check

TOKEN = "t"
KEY = Fernet.generate_key().decode()
ORG_A, USER_A = uuid.uuid4(), uuid.uuid4()
ORG_B, USER_B = uuid.uuid4(), uuid.uuid4()
S_A = "We recruited forty participants from one university and measured reaction times twice."
S_B = "The treatment improves reaction times in every tested group."
S_C = "Limitations are discussed later in the paper."
TEXT = " ".join((S_A, S_B, S_C))
B_SOFT = S_B.replace("improves", "may improve")
CONSENT = {
    "model_id": "gemini-2.5-flash",
    "hosts": ["generativelanguage.googleapis.com"],
    "consent_text_version": "revision-consent-v1",
    "includes_similarity_check": False,
    "acknowledged": True,
}
SERVER_VALUES = {
    "model_id": "gemini-2.5-flash",
    "hosts": ["generativelanguage.googleapis.com"],
    "consent_text_versions": ["revision-consent-v1"],
}


async def make_check(
    factory: async_sessionmaker[AsyncSession],
    document_id: uuid.UUID,
    *,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
    **kw: Any,
) -> uuid.UUID:
    return await _make_check(factory, document_id, org=org, user=user, **kw)


def body(
    similarity_check_id: uuid.UUID | None = None, **consent: Any
) -> dict[str, Any]:
    merged = CONSENT | consent
    if similarity_check_id is not None and "includes_similarity_check" not in consent:
        merged["includes_similarity_check"] = True
    return {
        "consent": merged,
        "similarity_check_id": (
            str(similarity_check_id) if similarity_check_id else None
        ),
    }


class _AuditLogger:
    async def log_event(self, **event: Any) -> str:
        return "audit"

    async def flush_buffer(self) -> None:
        return None


class Caller:
    user, org = USER_A, ORG_A


class _JWTService:
    async def validate_token(self, token: str) -> TokenPayload:
        now = datetime.now(UTC)
        return TokenPayload(
            sub=str(Caller.user),
            email="a@example.com",
            organization_id=str(Caller.org),
            jti="jti",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


def ok(replacement: str) -> ModelReply:
    payload = {
        "action": "edit",
        "replacement": replacement,
        "note": "n",
        "complete": True,
    }
    return ModelReply(json.dumps(payload), "STOP", 3, 3)


def flag(note: str) -> ModelReply:
    return ModelReply(
        json.dumps({"action": "flag", "note": note, "complete": True}), "STOP", 1, 1
    )


def default_generation(prompt: str) -> ModelReply:
    if S_B in prompt:
        return ok(B_SOFT)
    if S_A in prompt:
        return ok(S_A[:-1] + " (Doe, 2021).")
    return flag("needs a citation")


class Stub:
    """One provider stand-in; counts calls and can be held back."""

    model_id = "stub"
    temperature = 0.2

    def __init__(self, handler: Callable[[str], ModelReply | Exception]) -> None:
        self.handler = handler
        self.prompts: list[str] = []
        self.gate = asyncio.Event()
        self.gate.set()

    async def complete(self, prompt: str) -> ModelReply:
        self.prompts.append(prompt)
        await self.gate.wait()
        out = self.handler(prompt)
        if isinstance(out, Exception):
            raise out
        return out


@pytest.fixture(name="generator")
def generator_fixture() -> Stub:
    return Stub(default_generation)


@pytest.fixture(name="verifier")
def verifier_fixture() -> Stub:
    return Stub(lambda prompt: ModelReply("VERDICT: PASS\nISSUES: None", "STOP", 1, 1))


@pytest_asyncio.fixture(name="factory")
async def factory_fixture(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    monkeypatch.setattr(settings, "DOCUMENT_REVISION_ENABLED", True)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    monkeypatch.setattr(settings, "PROVIDER_TERMS_VERIFIED_ON", "2026-11-26")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "not-a-real-key")
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/r.db")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest_asyncio.fixture(name="client")
async def client_fixture(
    factory: async_sessionmaker[AsyncSession], generator: Stub, verifier: Stub
) -> AsyncIterator[httpx.AsyncClient]:
    Caller.user, Caller.org = USER_A, ORG_A

    async def override_session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session
            await session.commit()

    async def override_tenant() -> TenantContext:
        return TenantContext(user_id=str(Caller.user), organization_id=str(Caller.org))

    overrides = {
        get_session: override_session,
        get_tenant_context: override_tenant,
        get_jwt_service: _JWTService,
        get_revision_models: lambda: lambda: (generator, verifier),
        get_job_session_factory: lambda: factory,
    }
    app.dependency_overrides.update(overrides)
    missing = object()
    previous = getattr(app.state, "audit_logger", missing)
    app.state.audit_logger = _AuditLogger()
    app.state.document_jobs = set()
    app.state.critique_reserved = 0
    app.state.revision_semaphore = asyncio.Semaphore(1)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as http:
        yield http
        await drain()
    for dependency in overrides:
        app.dependency_overrides.pop(dependency, None)
    if previous is missing:
        del app.state.audit_logger
    else:
        app.state.audit_logger = previous
    del (
        app.state.document_jobs,
        app.state.revision_semaphore,
        app.state.critique_reserved,
    )


async def drain() -> None:
    jobs = list(app.state.document_jobs)
    if jobs:
        await asyncio.wait_for(asyncio.gather(*jobs, return_exceptions=True), 10)


async def make_document(
    factory: async_sessionmaker[AsyncSession],
    *,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
    filename: str = "paper.txt",
) -> uuid.UUID:
    extracted = ExtractedText(TEXT, (PageSpan(1, 0, len(TEXT)),), "a" * 64, "b" * 64)
    async with factory() as session:
        row = await UploadedDocumentRepository(session, document_cipher()).create(
            organization_id=org,
            user_id=user,
            filename=filename,
            media_type="plain",
            extracted=extracted,
            extractor_version="t",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=datetime.now(UTC) + timedelta(days=30),
        )
        await session.commit()
        return row.id


def issue(role: str, quote: str, severity: str = "major") -> KeptIssue:
    start = TEXT.index(quote)
    return KeptIssue(
        role=role,
        category="overclaim" if role == "claims_evidence" else "design",
        severity=severity,
        quote=quote,
        raw_start=start,
        raw_end=start + len(quote),
        page=1,
        problem="The claim is stronger than the evidence shown.",
        fix="Soften the wording.",
    )


ALL_FINDINGS = (
    issue("claims_evidence", "improves reaction times"),
    issue("methods", "recruited forty participants", "minor"),
    issue("claims_evidence", "discussed later", "minor"),
)


async def make_critique(
    factory: async_sessionmaker[AsyncSession],
    document_id: uuid.UUID,
    *,
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
    status: str = "succeeded",
    findings: tuple[KeptIssue, ...] = ALL_FINDINGS,
) -> uuid.UUID:
    async with factory() as session:
        repository = CritiqueRepository(session, document_cipher())
        row = await repository.create(
            document_id=document_id,
            organization_id=org,
            user_id=user,
            model_id="gemini-2.5-flash",
            temperature=0.2,
            prompt_versions={},
            consent_text_version="critique-consent-v1",
            consent_text_sha256="0" * 64,
            reserved_units=1,
        )
        await session.execute(
            update(DocumentCritique)
            .where(DocumentCritique.id == row.id)
            .values(status=status)
        )
        await repository.add_findings(
            critique_id=row.id, organization_id=org, user_id=user, issues=findings
        )
        await session.commit()
        return row.id


async def start(
    client: httpx.AsyncClient, critique_id: uuid.UUID, **kw: Any
) -> httpx.Response:
    return await client.post(
        f"/api/v1/critiques/{critique_id}/revisions", json=body(**kw)
    )


async def run_to_end(
    client: httpx.AsyncClient, critique_id: uuid.UUID, **kw: Any
) -> str:
    response = await start(client, critique_id, **kw)
    assert response.status_code == 202, response.text
    await drain()
    return str(response.json()["id"])


async def count(factory: async_sessionmaker[AsyncSession], model: Any) -> int:
    async with factory() as session:
        return int(await session.scalar(select(func.count()).select_from(model)) or 0)


async def seed_ledger(
    factory: async_sessionmaker[AsyncSession], kind: str, rows: int, units: int = 1
) -> None:
    async with factory() as session:
        for _ in range(rows):
            session.add(
                UsageLedger(
                    id=uuid.uuid4(),
                    organization_id=ORG_A,
                    user_id=USER_A,
                    kind=kind,
                    units=units,
                    created_at=datetime.now(UTC),
                )
            )
        await session.commit()


async def seed_job(
    factory: async_sessionmaker[AsyncSession],
    critique_id: uuid.UUID,
    *,
    age_s: float = 0,
    status: str = "running",
    kind: str = "revision",
    org: uuid.UUID = ORG_A,
    user: uuid.UUID = USER_A,
) -> None:
    async with factory() as session:
        created = datetime.now(UTC) - timedelta(seconds=age_s)
        if kind == "revision":
            session.add(
                DocumentRevision(
                    critique_id=critique_id,
                    organization_id=org,
                    user_id=user,
                    status=status,
                    model_id="m",
                    temperature=0.2,
                    consent_text_version="v",
                    consent_text_sha256="0" * 64,
                    consent_recorded_at=created,
                    reserved_units=1,
                    counts={},
                    created_at=created,
                )
            )
        await session.commit()


# ---- admission order -------------------------------------------------------------------


async def test_unauthenticated_is_401_flag_off_is_404_after_auth(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    url = f"/api/v1/critiques/{critique_id}/revisions"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as bare:
        assert (await bare.post(url, json=body())).status_code == 401
    monkeypatch.setattr(settings, "DOCUMENT_REVISION_ENABLED", False)
    assert (await start(client, critique_id)).status_code == 404
    assert (await client.get(url)).status_code == 404


async def test_a_foreign_critique_is_404(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    foreign = await make_critique(
        factory,
        await make_document(factory, org=ORG_B, user=USER_B),
        org=ORG_B,
        user=USER_B,
    )
    assert (await start(client, foreign)).status_code == 404
    assert (await start(client, uuid.uuid4())).status_code == 404


async def test_terms_date_empty_is_409_and_no_key_is_503_with_no_ledger_row(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    monkeypatch.setattr(settings, "PROVIDER_TERMS_VERIFIED_ON", "")
    response = await start(client, critique_id)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "provider_terms_unverified"
    monkeypatch.setattr(settings, "PROVIDER_TERMS_VERIFIED_ON", "2026-11-26")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    response = await start(client, critique_id)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "provider_not_configured"
    assert await count(factory, UsageLedger) == 0 and generator.prompts == []


@pytest.mark.parametrize("status", ["queued", "running", "failed"])
async def test_an_unfinished_or_failed_critique_is_409(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession], status: str
) -> None:
    critique_id = await make_critique(
        factory, await make_document(factory), status=status
    )
    response = await start(client, critique_id)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "critique_not_finished"


async def test_a_partial_critique_can_be_revised(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(
        factory, await make_document(factory), status="partial"
    )
    assert (await start(client, critique_id)).status_code == 202
    await drain()


async def test_a_critique_with_no_findings_is_409(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(
        factory, await make_document(factory), findings=()
    )
    response = await start(client, critique_id)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "no_findings_to_revise"
    assert await count(factory, UsageLedger) == 0


@pytest.mark.parametrize(
    "override",
    [
        {"model_id": "gemini-2.5-pro"},
        {"hosts": ["evil.example"]},
        {"hosts": []},
        {"consent_text_version": "revision-consent-v0"},
        {"consent_text_version": "critique-consent-v1"},
        {"includes_similarity_check": True},
    ],
)
async def test_a_consent_that_differs_from_the_server_is_409_with_the_server_values(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
    override: dict[str, Any],
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    response = await start(client, critique_id, **override)
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "consent_mismatch"
    assert error["details"] | SERVER_VALUES == error["details"]
    assert error["details"]["includes_similarity_check"] is False
    assert await count(factory, UsageLedger) == 0 and generator.prompts == []


async def test_a_check_named_without_the_echo_is_409_and_with_it_is_accepted(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    check_id = await make_check(factory, document_id, matches=1)
    wrong = await client.post(
        f"/api/v1/critiques/{critique_id}/revisions",
        json=body(includes_similarity_check=False)
        | {"similarity_check_id": str(check_id)},
    )
    assert wrong.status_code == 409
    assert wrong.json()["error"]["details"]["includes_similarity_check"] is True
    assert (
        await start(client, critique_id, similarity_check_id=check_id)
    ).status_code == 202
    await drain()


async def test_acknowledged_false_is_422(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    assert (await start(client, critique_id, acknowledged=False)).status_code == 422
    assert await count(factory, UsageLedger) == 0


async def test_a_check_of_another_document_or_user_is_404_and_an_unfinished_one_409(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    other_document = await make_document(factory)
    elsewhere = await make_check(factory, other_document)
    assert (
        await start(client, critique_id, similarity_check_id=elsewhere)
    ).status_code == 404
    foreign_document = await make_document(factory, org=ORG_B, user=USER_B)
    foreign = await make_check(factory, foreign_document, org=ORG_B, user=USER_B)
    assert (
        await start(client, critique_id, similarity_check_id=foreign)
    ).status_code == 404
    running = await make_check(factory, document_id, status="running")
    response = await start(client, critique_id, similarity_check_id=running)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "similarity_check_not_complete"


async def test_a_fourth_revision_in_a_day_is_429(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    await seed_ledger(factory, "revision", 3)
    response = await start(client, critique_id)
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "user_daily"


async def test_a_third_concurrent_job_in_the_org_is_429(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    await make_critique(factory, await make_document(factory), status="running")
    await seed_job(factory, critique_id)
    response = await start(client, critique_id)
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "org_concurrent"


async def test_a_revision_running_for_1100_s_still_counts_but_a_stale_one_does_not(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    await make_critique(factory, await make_document(factory), status="running")
    await seed_job(factory, critique_id, age_s=1_100)
    assert (await start(client, critique_id)).status_code == 429
    async with factory() as session:
        await session.execute(
            update(DocumentRevision).values(
                created_at=datetime.now(UTC) - timedelta(seconds=1_400)
            )
        )
        await session.commit()
    assert (await start(client, critique_id)).status_code == 202
    await drain()


async def test_revision_ledger_rows_reduce_the_critique_budget_and_reserve_the_worst_case(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    await run_to_end(client, critique_id)
    async with factory() as session:
        ledger = (await session.execute(select(UsageLedger))).scalar_one()
        revision = (await session.execute(select(DocumentRevision))).scalar_one()
    assert ledger.kind == "revision" and ledger.units == 3 * 6 * 10_000
    assert revision.reserved_units == ledger.units
    assert revision.consent_text_sha256 == service.REVISION_CONSENT.sha256


# ---- persistence -----------------------------------------------------------------------


async def test_a_run_stores_one_item_per_finding_and_serves_it(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
    verifier: Stub,
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert got["status"] == "succeeded" and got["critique_id"] == str(critique_id)
    outcomes = {(i["outcome"], i["reason"]) for i in got["items"]}
    assert outcomes == {
        ("accepted", None),
        ("rejected_guard", "new_or_moved_citation"),
        ("flagged", "model_flag"),
    }
    accepted = next(i for i in got["items"] if i["outcome"] == "accepted")
    assert accepted["replacement"] == B_SOFT
    assert all(
        i["replacement"] is None for i in got["items"] if i["outcome"] != "accepted"
    )
    assert got["counts"]["eligible"] == 3 and got["counts"]["accepted"] == 1
    assert got["counts"]["rejected"] == {"new_or_moved_citation": 1}
    assert got["counts"]["generation_calls"] == 3 and got["counts"]["verify_calls"] == 1
    assert len(generator.prompts) == 3 and len(verifier.prompts) == 1
    assert verifier.prompts[0].startswith(VERIFICATION_INSTRUCTIONS)
    assert "(Doe, 2021)" not in json.dumps(got)


async def test_the_revised_text_is_the_original_with_only_the_accepted_edit(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    revised = await client.get(f"/api/v1/revisions/{revision_id}/revised")
    start_at = TEXT.index(S_B)
    expected = apply_edits(TEXT, [Edit(0, start_at, start_at + len(S_B), B_SOFT)])
    assert revised.text == expected
    tracked = (await client.get(f"/api/v1/revisions/{revision_id}/tracked")).text
    assert f"[-{S_B}-]{{+{B_SOFT}+}}" in tracked and "F-1" in tracked
    assert "Author flags" not in tracked or "author flags" in tracked
    assert "(Doe, 2021)" not in tracked


async def test_manual_inserts_cannot_put_replacement_text_on_a_rejected_item(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    async with factory() as session:
        item = (
            await session.execute(
                select(RevisionItem).where(RevisionItem.outcome == "rejected_guard")
            )
        ).scalar_one()
        item.replacement_enc = "text"
        with pytest.raises(IntegrityError):
            await session.flush()
    assert revision_id


async def test_a_similarity_check_adds_fixed_flags_and_no_label_reaches_a_model(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
    verifier: Stub,
) -> None:
    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    check_id = await make_check(
        factory, document_id, matches=2, title="DISTINCTIVE SOURCE TITLE"
    )
    revision_id = await run_to_end(client, critique_id, similarity_check_id=check_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    flags = [i for i in got["items"] if i["reason"] == "similarity_flag"]
    assert len(flags) == 2 and all(i["similarity_match_id"] for i in flags)
    assert got["similarity_check_id"] == str(check_id)
    assert all("DISTINCTIVE" not in p for p in generator.prompts + verifier.prompts)
    # The matches sit over the first sentence, so its critique finding is not revised.
    assert len(generator.prompts) == 2
    assert {"overlaps_other_finding"} <= {i["reason"] for i in got["items"]}
    tracked = (await client.get(f"/api/v1/revisions/{revision_id}/tracked")).text
    assert "the source was: DISTINCTIVE SOURCE TITLE 0" in tracked


# ---- headers ---------------------------------------------------------------------------


async def test_downloads_are_plain_text_with_a_server_chosen_filename(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    document_id = await make_document(factory, filename="../x\n.pdf")
    critique_id = await make_critique(factory, document_id)
    revision_id = await run_to_end(client, critique_id)
    for suffix in ("tracked", "revised"):
        response = await client.get(f"/api/v1/revisions/{revision_id}/{suffix}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/plain; charset=utf-8"
        assert response.headers["content-disposition"] == (
            f'attachment; filename="revision-{revision_id}-{suffix}.txt"'
        )
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["cache-control"] == "no-store"
        assert "x\n" not in response.headers["content-disposition"]


async def test_downloads_of_an_unfinished_revision_are_409(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    generator.gate.clear()
    critique_id = await make_critique(factory, await make_document(factory))
    response = await start(client, critique_id)
    revision_id = response.json()["id"]
    for suffix in ("tracked", "revised"):
        r = await client.get(f"/api/v1/revisions/{revision_id}/{suffix}")
        assert r.status_code == 409
        assert r.headers["cache-control"] == "no-store"
    generator.gate.set()
    await drain()


async def test_delete_and_error_responses_carry_no_store_cache_control(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    missing_id = uuid.uuid4()

    mismatch = await start(client, critique_id, model_id="wrong")
    assert mismatch.status_code == 409
    assert mismatch.headers["cache-control"] == "no-store"

    unacked = await start(client, critique_id, acknowledged=False)
    assert unacked.status_code == 422
    assert unacked.headers["cache-control"] == "no-store"

    missing_get = await client.get(f"/api/v1/revisions/{missing_id}")
    assert missing_get.status_code == 404
    assert missing_get.headers["cache-control"] == "no-store"

    missing_del = await client.delete(f"/api/v1/revisions/{missing_id}")
    assert missing_del.status_code == 404
    assert missing_del.headers["cache-control"] == "no-store"

    revision_id = await run_to_end(client, critique_id)
    deleted = await client.delete(f"/api/v1/revisions/{revision_id}")
    assert deleted.status_code == 204
    assert deleted.headers["cache-control"] == "no-store"

    monkeypatch.setattr(settings, "DOCUMENT_REVISION_ENABLED", False)
    disabled = await client.get(f"/api/v1/revisions/{missing_id}")
    assert disabled.status_code == 404
    assert disabled.headers["cache-control"] == "no-store"


# ---- tenant isolation ------------------------------------------------------------------


async def test_every_route_treats_another_orgs_revision_as_missing(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    Caller.user, Caller.org = USER_B, ORG_B
    for path in (
        f"/api/v1/revisions/{revision_id}",
        f"/api/v1/revisions/{revision_id}/tracked",
        f"/api/v1/revisions/{revision_id}/revised",
        f"/api/v1/critiques/{critique_id}/revisions",
    ):
        assert (await client.get(path)).status_code == 404, path
    assert (await client.delete(f"/api/v1/revisions/{revision_id}")).status_code == 404
    assert (await start(client, critique_id)).status_code == 404
    Caller.user, Caller.org = USER_A, ORG_A
    assert (await client.get(f"/api/v1/revisions/{revision_id}")).status_code == 200


async def test_another_user_in_the_same_org_gets_404(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    Caller.user = uuid.uuid4()
    assert (await client.get(f"/api/v1/revisions/{revision_id}")).status_code == 404
    assert (
        await client.get(f"/api/v1/revisions/{revision_id}/tracked")
    ).status_code == 404


async def test_the_list_returns_a_summary_and_is_capped(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    listing = (await client.get(f"/api/v1/critiques/{critique_id}/revisions")).json()
    assert [r["id"] for r in listing] == [revision_id]
    assert "items" not in listing[0]
    assert (
        await client.get(f"/api/v1/critiques/{critique_id}/revisions?limit=21")
    ).status_code == 422


# ---- deletion --------------------------------------------------------------------------


async def test_delete_removes_the_revision_and_its_items_and_keeps_the_quota_spent(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    assert (await client.delete(f"/api/v1/revisions/{revision_id}")).status_code == 204
    assert (await client.get(f"/api/v1/revisions/{revision_id}")).status_code == 404
    assert await count(factory, DocumentRevision) == 0
    assert await count(factory, UsageLedger) == 1


async def test_deleting_a_running_revision_stops_its_calls_and_leaves_no_items(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    generator.gate.clear()
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = (await start(client, critique_id)).json()["id"]
    for _ in range(100):
        if generator.prompts:
            break
        await asyncio.sleep(0.01)
    assert (await client.delete(f"/api/v1/revisions/{revision_id}")).status_code == 204
    generator.gate.set()
    await drain()
    assert await count(factory, RevisionItem) == 0


# ---- terminal reasons ------------------------------------------------------------------


async def test_a_run_whose_every_generation_call_fails_is_failed_with_its_reason(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    generator.handler = lambda prompt: RuntimeError("boom with SECRET text")
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert (got["status"], got["status_reason"]) == ("failed", "generation_failed_all")
    assert "SECRET" not in json.dumps(got)


async def test_some_failed_generations_make_the_run_partial(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    def handler(prompt: str) -> ModelReply | Exception:
        return RuntimeError("x") if S_C in prompt else default_generation(prompt)

    generator.handler = handler
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert got["status"] == "partial"
    assert {i["reason"] for i in got["items"]} >= {"generation_failed"}


async def test_the_tracing_refusal_fails_the_run_before_any_call(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert (got["status"], got["status_reason"]) == ("failed", "tracing_enabled")
    assert generator.prompts == []


async def test_a_cancelled_run_is_failed_as_interrupted(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    generator.gate.clear()
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = (await start(client, critique_id)).json()["id"]
    for _ in range(100):
        if generator.prompts:
            break
        await asyncio.sleep(0.01)
    for task in list(app.state.document_jobs):
        task.cancel()
    await asyncio.gather(*app.state.document_jobs, return_exceptions=True)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert (got["status"], got["status_reason"]) == ("failed", "interrupted")


async def test_an_internal_error_in_persist_is_failed_as_internal_error(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def explode(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(service, "propose_revision", explode)
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert (got["status"], got["status_reason"]) == ("failed", "internal_error")


# ---- logging ---------------------------------------------------------------------------


async def test_no_log_record_or_stored_reason_carries_model_or_document_text(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    sentinel = "ZZSENTINELZZ"
    generator.handler = lambda prompt: ModelReply(
        f'{{"action": "edit", "replacement": "{sentinel}"', "STOP", 1, 1
    )
    critique_id = await make_critique(factory, await make_document(factory))
    with structlog.testing.capture_logs() as captured:
        revision_id = await run_to_end(client, critique_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    blob = repr(captured) + json.dumps(got)
    assert sentinel not in blob
    for fragment in (S_A[:20], S_B[:20]):
        assert fragment not in repr(captured)


# ---- config ----------------------------------------------------------------------------


async def test_the_critique_config_describes_the_revision_consent(
    client: httpx.AsyncClient,
) -> None:
    config = (await client.get("/api/v1/critique-config")).json()["revision"]
    assert config["consent"]["version"] == "revision-consent-v1"
    assert config["consent"]["sha256"] == service.REVISION_CONSENT.sha256
    assert config["max_windows"] == 20 and config["calls_per_window_max"] == 6
    assert re.search(r"whole paper is not sent", config["consent"]["text"])


async def test_no_revision_route_accepts_text_in_its_body() -> None:
    schema = app.openapi()
    bodies = 0
    for path, methods in schema["paths"].items():
        if "/revisions" not in path:
            continue
        for operation in methods.values():
            for media in operation.get("requestBody", {}).get("content", {}).values():
                bodies += 1
                ref = media["schema"]["$ref"].rsplit("/", 1)[1]
                properties = schema["components"]["schemas"][ref]["properties"]
                assert set(properties) == {"consent", "similarity_check_id"}
                consent = schema["components"]["schemas"]["RevisionConsent"][
                    "properties"
                ]
                assert set(consent) == {
                    "model_id",
                    "hosts",
                    "consent_text_version",
                    "includes_similarity_check",
                    "acknowledged",
                }
                for name in ("model_id", "consent_text_version"):
                    assert consent[name]["maxLength"] <= 100
    assert bodies == 1


async def test_admission_uses_the_shared_lock_and_budget_kinds(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api.routes import revisions
    from src.services.document_jobs import MODEL_ADMIT_LOCK, MODEL_JOB_KINDS

    seen: dict[str, Any] = {}
    real = revisions.admit

    async def spy(session: AsyncSession, **kwargs: Any) -> uuid.UUID:
        seen.update(kwargs)
        return await real(session, **kwargs)

    monkeypatch.setattr(revisions, "admit", spy)
    critique_id = await make_critique(factory, await make_document(factory))
    await run_to_end(client, critique_id)
    assert seen["lock"] == MODEL_ADMIT_LOCK and seen["budget_kinds"] == MODEL_JOB_KINDS
    assert seen["kind"] == "revision" and seen["limits"] == service.REVISION_LIMITS


async def test_an_expired_documents_revisions_read_as_missing(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    from src.models.db.uploaded_document import UploadedDocument

    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    revision_id = await run_to_end(client, critique_id)
    async with factory() as session:
        await session.execute(
            update(UploadedDocument).values(
                expires_at=datetime.now(UTC) - timedelta(days=1)
            )
        )
        await session.commit()
    for path in (
        f"/api/v1/revisions/{revision_id}",
        f"/api/v1/revisions/{revision_id}/tracked",
        f"/api/v1/revisions/{revision_id}/revised",
        f"/api/v1/critiques/{critique_id}/revisions",
    ):
        assert (await client.get(path)).status_code == 404, path


async def test_an_own_upload_match_never_puts_its_filename_in_a_stored_note(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    check_id = await make_check(
        factory, document_id, matches=1, own_filename="SECRET_B_TITLE.pdf"
    )
    revision_id = await run_to_end(client, critique_id, similarity_check_id=check_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).text
    tracked = (await client.get(f"/api/v1/revisions/{revision_id}/tracked")).text
    assert "SECRET_B_TITLE" not in got + tracked
    assert "one of your own uploads" in tracked


async def test_a_fixed_text_flag_is_not_labelled_as_written_by_the_model(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    check_id = await make_check(factory, document_id, matches=1)
    revision_id = await run_to_end(client, critique_id, similarity_check_id=check_id)
    tracked = (await client.get(f"/api/v1/revisions/{revision_id}/tracked")).text
    similarity_lines = [
        ln for ln in tracked.splitlines() if "Quote and cite this passage" in ln
    ]
    assert similarity_lines and all(
        "written by the model" not in ln for ln in similarity_lines
    )
    assert any("written by the model" in ln for ln in tracked.splitlines())


async def _wait_for_a_prompt(generator: Stub, expected: int = 1) -> None:
    for _ in range(200):
        if len(generator.prompts) >= expected:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"expected at least {expected} model call(s)")


async def test_deleting_the_critique_stops_a_running_revision_of_it(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_CRITIQUE_ENABLED", True)
    generator.gate.clear()
    critique_id = await make_critique(factory, await make_document(factory))
    await start(client, critique_id)
    await _wait_for_a_prompt(generator, CONCURRENT_WINDOWS)
    before = len(generator.prompts)
    assert (await client.delete(f"/api/v1/critiques/{critique_id}")).status_code == 204
    generator.gate.set()
    await drain()
    assert len(generator.prompts) == before
    assert await count(factory, RevisionItem) == 0


async def test_deleting_a_running_revision_sends_no_further_calls(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    generator.gate.clear()
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = (await start(client, critique_id)).json()["id"]
    await _wait_for_a_prompt(generator, CONCURRENT_WINDOWS)
    before = len(generator.prompts)
    assert (await client.delete(f"/api/v1/revisions/{revision_id}")).status_code == 204
    generator.gate.set()
    await drain()
    assert len(generator.prompts) == before


async def test_a_check_deleted_while_the_run_is_going_costs_only_its_flags(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    from sqlalchemy import delete

    from src.models.db.similarity_check import SimilarityMatch

    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    check_id = await make_check(factory, document_id, matches=2)
    generator.gate.clear()
    revision_id = (
        await start(client, critique_id, similarity_check_id=check_id)
    ).json()["id"]
    await _wait_for_a_prompt(generator)
    async with factory() as session:
        await session.execute(delete(SimilarityMatch))
        await session.commit()
    generator.gate.set()
    await drain()
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert got["status"] == "succeeded"
    assert [i["reason"] for i in got["items"] if i["similarity_match_id"]] == []
    assert len(got["items"]) == 3


async def test_downloads_of_a_failed_revision_are_409_not_the_unchanged_original(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    generator.handler = lambda prompt: RuntimeError("x")
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    for suffix in ("tracked", "revised"):
        response = await client.get(f"/api/v1/revisions/{revision_id}/{suffix}")
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "no_result"


async def test_the_stale_deadline_is_1200_s_plus_grace_on_read(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    await seed_job(factory, critique_id, age_s=1_250)
    async with factory() as session:
        revision_id = (await session.execute(select(DocumentRevision.id))).scalar_one()
    assert (await client.get(f"/api/v1/revisions/{revision_id}")).json()[
        "status"
    ] == "running"
    async with factory() as session:
        await session.execute(
            update(DocumentRevision).values(
                created_at=datetime.now(UTC) - timedelta(seconds=1_400)
            )
        )
        await session.commit()
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert (got["status"], got["status_reason"]) == ("failed", "deadline_exceeded")


async def test_a_stale_queued_revision_gives_back_its_reservation_on_read(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    generator.gate.clear()
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = (await start(client, critique_id)).json()["id"]
    await _wait_for_a_prompt(generator)
    async with factory() as session:
        await session.execute(
            update(DocumentRevision).values(
                status="queued", created_at=datetime.now(UTC) - timedelta(seconds=1_400)
            )
        )
        await session.commit()
    assert await count(factory, UsageLedger) == 1
    await client.get(f"/api/v1/revisions/{revision_id}")
    assert await count(factory, UsageLedger) == 0
    generator.gate.set()
    await drain()


async def test_only_this_orgs_queued_and_running_revisions_take_its_slots(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    other = await make_critique(
        factory,
        await make_document(factory, org=ORG_B, user=USER_B),
        org=ORG_B,
        user=USER_B,
    )
    await seed_job(factory, other, org=ORG_B, user=USER_B)
    await seed_job(factory, other, org=ORG_B, user=USER_B, status="queued")
    await seed_job(factory, critique_id, status="succeeded")
    assert (await start(client, critique_id)).status_code == 202
    await drain()
    await seed_job(factory, critique_id, status="queued")
    await seed_job(factory, critique_id, status="running")
    assert (await start(client, critique_id)).status_code == 429


async def test_a_busy_worker_refuses_with_429(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    app.state.critique_reserved = 4
    response = await start(client, critique_id)
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "worker_busy"
    assert await count(factory, UsageLedger) == 0


async def test_the_list_is_newest_first(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    first = await run_to_end(client, critique_id)
    second = await run_to_end(client, critique_id)
    async with factory() as session:
        await session.execute(
            update(DocumentRevision)
            .where(DocumentRevision.id == uuid.UUID(first))
            .values(created_at=datetime.now(UTC) - timedelta(hours=1))
        )
        await session.commit()
    listing = (await client.get(f"/api/v1/critiques/{critique_id}/revisions")).json()
    assert [r["id"] for r in listing] == [second, first]


async def test_the_config_reports_whether_the_flag_is_on(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (await client.get("/api/v1/critique-config")).json()["revision"][
        "flag_enabled"
    ] is True
    monkeypatch.setattr(settings, "DOCUMENT_REVISION_ENABLED", False)
    assert (await client.get("/api/v1/critique-config")).json()["revision"][
        "flag_enabled"
    ] is False


async def _attributed_check(
    factory: async_sessionmaker[AsyncSession],
    document_id: uuid.UUID,
    attributions: list[str],
    spans: list[tuple[int, int]] | None = None,
) -> uuid.UUID:
    from src.models.db.similarity_check import SimilarityCheck
    from src.repositories.similarity_repository import (
        MatchRecord,
        NewCheck,
        SimilarityRepository,
    )

    rows = [
        MatchRecord(
            kind="verbatim",
            attribution=attribution,
            from_user_upload=False,
            doc_start=spans[i][0] if spans else i,
            doc_end=spans[i][1] if spans else i + 20,
            tokens=100 - i,
            source_origin="openalex",
            source_document_id=None,
            source_id=f"https://openalex.org/W{i}",
            source_title=f"Title {i}",
            source_year=2010,
            source_licence={},
            source_text_kind="abstract",
            src_start=0,
            src_end=9,
            source_excerpt=None,
        )
        for i, attribution in enumerate(attributions)
    ]
    async with factory() as session:
        doc = await session.get(UploadedDocument, document_id)
        repository = SimilarityRepository(session, document_cipher())
        check = await repository.create(
            NewCheck(
                document_id=document_id,
                organization_id=ORG_A,
                user_id=USER_A,
                options={},
                policy_versions={},
                document_text_sha256=doc.text_sha256 if doc is not None else None,
            )
        )
        await repository.add_matches(
            check_id=check.id, organization_id=ORG_A, user_id=USER_A, matches=rows
        )
        row = await session.get(SimilarityCheck, check.id)
        assert row is not None
        row.status = "succeeded"
        await session.commit()
        return check.id


async def test_only_unattributed_matches_become_flags(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    check_id = await _attributed_check(
        factory,
        document_id,
        [
            "unattributed",
            "quoted_and_cited",
            "quoted_uncited",
            "cited_unquoted",
            "unattributed",
        ],
    )
    revision_id = await run_to_end(client, critique_id, similarity_check_id=check_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert len([i for i in got["items"] if i["reason"] == "similarity_flag"]) == 2


async def test_a_run_with_no_accepted_edit_has_nothing_to_download_as_revised(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    generator.handler = lambda prompt: flag("needs a citation")
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    assert got["status"] == "succeeded" and got["counts"]["accepted"] == 0
    revised = await client.get(f"/api/v1/revisions/{revision_id}/revised")
    assert (
        revised.status_code == 409 and revised.json()["error"]["code"] == "no_changes"
    )
    assert (
        await client.get(f"/api/v1/revisions/{revision_id}/tracked")
    ).status_code == 200


async def test_another_user_in_the_same_org_is_refused_on_every_route(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    critique_id = await make_critique(factory, await make_document(factory))
    revision_id = await run_to_end(client, critique_id)
    Caller.user = uuid.uuid4()
    for path in (
        f"/api/v1/revisions/{revision_id}/revised",
        f"/api/v1/critiques/{critique_id}/revisions",
    ):
        assert (await client.get(path)).status_code == 404, path
    assert (await client.delete(f"/api/v1/revisions/{revision_id}")).status_code == 404
    assert (await start(client, critique_id)).status_code == 404
    Caller.user = USER_A
    assert (await client.get(f"/api/v1/revisions/{revision_id}")).status_code == 200


async def test_deleting_the_document_stops_its_running_revision(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    generator.gate.clear()
    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    await start(client, critique_id)
    await _wait_for_a_prompt(generator, CONCURRENT_WINDOWS)
    before = len(generator.prompts)
    assert (await client.delete(f"/api/v1/documents/{document_id}")).status_code == 204
    generator.gate.set()
    await drain()
    assert len(generator.prompts) == before


async def test_an_unattributed_match_beyond_the_flag_cap_still_blocks_edits_over_it(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    generator: Stub,
) -> None:
    from src.services.revision_service import MAX_SIMILARITY_FLAGS

    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    c_start = TEXT.index(S_C)
    a_start = TEXT.index("recruited")
    spans = [(c_start + i, c_start + i + 10) for i in range(MAX_SIMILARITY_FLAGS)]
    spans.append((a_start, a_start + 9))
    check_id = await _attributed_check(
        factory, document_id, ["unattributed"] * len(spans), spans
    )
    generator.handler = lambda prompt: (
        ok(S_A.replace("recruited", "enrolled"))
        if S_A in prompt
        else default_generation(prompt)
    )
    revision_id = await run_to_end(client, critique_id, similarity_check_id=check_id)
    got = (await client.get(f"/api/v1/revisions/{revision_id}")).json()
    by_start = {i["raw_start"]: i for i in got["items"] if i["finding_id"]}
    assert by_start[a_start]["reason"] == "overlaps_other_finding"
    assert not any("recruited" in p and S_A in p for p in generator.prompts)
    flags = [i for i in got["items"] if i["reason"] == "similarity_flag"]
    assert len(flags) == MAX_SIMILARITY_FLAGS
    assert all(i["raw_start"] != a_start for i in flags)


async def test_deleting_a_document_cancels_its_critique_and_similarity_jobs_only(
    client: httpx.AsyncClient, factory: async_sessionmaker[AsyncSession]
) -> None:
    document_id = await make_document(factory)
    critique_id = await make_critique(factory, document_id)
    check_id = await make_check(factory, document_id)
    other = await make_document(factory)
    other_critique = await make_critique(factory, other)

    def job(name: str) -> asyncio.Task[None]:
        task = asyncio.create_task(asyncio.sleep(30), name=name)
        app.state.document_jobs.add(task)
        return task

    mine = [job(f"critique:{critique_id}"), job(f"similarity:{check_id}")]
    unrelated = job(f"critique:{other_critique}")
    await asyncio.sleep(0)
    assert (await client.delete(f"/api/v1/documents/{document_id}")).status_code == 204
    assert all(t.cancelled() for t in mine)
    assert not unrelated.cancelled()
    unrelated.cancel()
    await asyncio.gather(unrelated, return_exceptions=True)
    app.state.document_jobs.clear()
