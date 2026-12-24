"""Run the critique panel over a stored document and persist what it keeps.

The panel (``src.agents.critique``) is pure. This module owns the provider model,
the consent text a caller must agree to, the budget reservation, and the plain
text report rendered on each read.
"""

import asyncio
import hashlib
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, TypeGuard

from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.critique import panel
from src.agents.critique.model import (
    GeminiReviewModel,
    ModelGovernor,
    ModelReply,
    ModelSend,
    ReviewModel,
    TracingEnabledRefusal,
)
from src.agents.critique.panel import (
    PRIOR_FINDINGS_MAX_CHARS,
    PanelResult,
    ReuseEntry,
    claims_reference_verification,
    one_line,
    run_panel,
    template_sha256,
)
from src.agents.critique.roles import ROLES
from src.agents.supervisors.verification_loop import MAX_VERIFICATION_REVISION_ROUNDS
from src.core.config import settings
from src.core.memory_encryption import document_cipher
from src.core.untrusted_text import sanitize_model_field
from src.models.db.document_critique import DOCUMENT_CRITIQUES
from src.models.db.session import tenant_session
from src.repositories.critique_repository import (
    CritiqueRepository,
    CritiqueView,
)
from src.repositories.document_job_journal import (
    DocumentJobJournalOwner,
    DocumentJobKind,
)
from src.repositories.similarity_repository import (
    MAX_REPORT_MATCHES,
    CheckView,
    SimilarityRepository,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.document_fence import FencedReviewModel
from src.services.document_jobs import JobLimits, Outcome, SessionFactory
from src.services.gemini_limiter import RateLimiter
from src.services.model_invocation import (
    CallJournal,
    CallPrice,
    ModelInvocationContext,
    invoke_model,
    price_digest,
)
from src.services.revision.core import GENERATION_ATTEMPTS, REVISION_MAX_FINDINGS

# The API enforces this at admission; the panel refuses anything longer as well.
CRITIQUE_MAX_CHARS = panel.CRITIQUE_MAX_CHARS
CRITIQUE_MODEL_ID = "gemini-2.5-flash"
CRITIQUE_TEMPERATURE = 0.2


@dataclass(frozen=True)
class ModelPricing:
    """Published per-token rates (USD) and maximum output token allowance."""

    input_usd_per_token: Decimal
    output_usd_per_token: Decimal
    max_output_tokens: int


# Standard paid-tier Gemini API rates and output limit for gemini-2.5-flash.
# Input: $0.30 / 1M tokens; Output (including thinking): $2.50 / 1M tokens;
# Max output tokens: 65,536.
# Source: https://ai.google.dev/gemini-api/docs/pricing and
# https://ai.google.dev/gemini-api/docs/models (checked 2026-12-24).
DOCUMENT_MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-2.5-flash": ModelPricing(
        input_usd_per_token=Decimal("0.30") / Decimal(1_000_000),
        output_usd_per_token=Decimal("2.50") / Decimal(1_000_000),
        max_output_tokens=65_536,
    ),
}

CRITIQUE_PER_WORKER_CONCURRENCY = 1
CRITIQUE_PER_USER_DAILY = 5
CRITIQUE_PER_ORG_CONCURRENT = 2
CRITIQUE_RESERVE_FACTOR = 10
CRITIQUE_PROMPT_OVERHEAD_CHARS = 8_000
CRITIQUE_PRIOR_FINDINGS_CHARS = 2 * PRIOR_FINDINGS_MAX_CHARS
CRITIQUE_ORG_DAILY_CHARS = 60_000_000
CRITIQUE_GLOBAL_DAILY_CHARS = 300_000_000
CRITIQUE_REUSE_CONTEXT_CHARS = 27_000
MAX_REUSE_ENTRIES = 30
MAX_REUSE_QUOTE_CHARS = 600
MAX_REUSE_TITLE_CHARS = 200
CALLS_PER_RUN_MAX = 2 * len(ROLES)
REVISION_CALLS_PER_RUN_MAX = (
    REVISION_MAX_FINDINGS * MAX_VERIFICATION_REVISION_ROUNDS * (GENERATION_ATTEMPTS + 1)
)
_JOB_CALL_BOUNDS: dict[DocumentJobKind, int] = {
    "critique": CALLS_PER_RUN_MAX,
    "revision": REVISION_CALLS_PER_RUN_MAX,
}
PROVIDER = "google-gemini"
PROVIDER_HOSTS = ["generativelanguage.googleapis.com"]

CRITIQUE_LIMITS = JobLimits(
    per_user_daily=CRITIQUE_PER_USER_DAILY,
    per_org_daily_units=CRITIQUE_ORG_DAILY_CHARS,
    global_daily_units=CRITIQUE_GLOBAL_DAILY_CHARS,
    per_org_concurrent=CRITIQUE_PER_ORG_CONCURRENT,
)

# One limiter for critique and revision, so a worker never exceeds 10 model
# requests a minute or 2 at once across both. It is per worker.
MODEL_RATE_LIMITER = RateLimiter(rate_limit=10, rate_period=60, max_concurrent=2)

CONSENT_TEXT_V1 = (
    "The full text of this document will be sent in up to 10 requests to Google's "
    "Gemini API (host generativelanguage.googleapis.com, model gemini-2.5-flash) "
    "using this service's shared API key. The provider's terms for that key govern "
    "how long the provider keeps the text. Do not upload material you are not "
    "entitled to share with a third party, such as a manuscript you received for "
    "confidential peer review. Results are model-generated and uncalibrated."
)


@dataclass(frozen=True)
class Consent:
    version: str
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


# The variant a run must echo when it reads a similarity check: it names the extra data sent.
CONSENT_TEXT_V2 = (
    CONSENT_TEXT_V1
    + " This request also sends quotes from this document that matched other sources, "
    "plus those sources' published titles and years. Titles of your own other uploads "
    "are not sent."
)

CONSENTS = (
    Consent("critique-consent-v1", CONSENT_TEXT_V1),
    Consent("critique-consent-v2", CONSENT_TEXT_V2),
)

REPORT_FOOTER = (
    "References were not checked against any registry.",
    "No text-reuse check was attached to this critique.",
    "Delimiting reduces but does not prevent instructions inside the document from "
    "influencing the reviewers.",
    "A missing finding is not evidence that a problem is absent.",
)
REPORT_DISCLAIMER = (
    "Model-assisted and uncalibrated. All roles use one model family; they are not "
    "independent reviewers."
)
VERDICT_WARNING = (
    "Warning: this finding uses verdict wording, which this system does not produce."
)
_VERDICT_WORDING = re.compile(
    r"\bscor(?:e|es|ed|ing)\b|\baccept\w*|\breject\w*"
    r"|\bpass(?:\s*/\s*|\s+or\s+)fail\b|\bpass(?:es|ed)?\s+(?:all|every|the)\s+checks?\b"
    r"|\boriginal(?:ity)?\b|\bplagiari[sz]\w*|\bfabricat\w*|\b(?:un)?publishable\b"
    r"|\bgrade[:\s]|\b\d+(?:\.\d+)?\s*/\s*10\b|\brated?\b[^.\n]{0,20}\d+\s*/\s*\d+"
    r"|\d+(?:\.\d+)?\s*%",
    re.IGNORECASE,
)
REFERENCE_WARNING = (
    "Warning: this finding asserts something about references that no part of this "
    "system checked."
)


def reserved_units(char_count: int, with_check: bool = False) -> int:
    """Worst-case input characters one critique can send to the provider."""
    units = (
        char_count + CRITIQUE_PROMPT_OVERHEAD_CHARS
    ) * CRITIQUE_RESERVE_FACTOR + CRITIQUE_PRIOR_FINDINGS_CHARS
    # The citations reviewer's two possible calls each carry the reuse block.
    return units + (2 * CRITIQUE_REUSE_CONTEXT_CHARS if with_check else 0)


def prompt_versions(with_check: bool = False) -> dict[str, str]:
    return {role.name: template_sha256(role, with_check) for role in ROLES}


def build_reuse_context(text: str, check: CheckView) -> list[ReuseEntry]:
    """What the citations reviewer may see of a check: no excerpt, no URL, no filename."""
    eligible = sorted(
        (m for m in check.matches if m.attribution != "quoted_and_cited"),
        key=lambda m: (-m.tokens, m.doc_start),
    )[:MAX_REUSE_ENTRIES]
    uploads: dict[str, int] = {}
    entries = []
    for match in eligible:
        own = match.source_origin in ("own_upload", "comparison")
        if own:
            number = uploads.setdefault(match.source_id, len(uploads) + 1)
            label = f"own upload #{number}"
        else:
            label = (
                sanitize_model_field(match.source_title, MAX_REUSE_TITLE_CHARS)[0]
                or "(untitled)"
            )
        entries.append(
            ReuseEntry(
                doc_quote=one_line(text[match.doc_start : match.doc_end])[
                    :MAX_REUSE_QUOTE_CHARS
                ],
                kind=match.kind,
                attribution=match.attribution,
                from_user_upload=match.from_user_upload,
                source_label=label,
                source_year=None if own else match.source_year,
            )
        )
    return entries


@dataclass(frozen=True)
class AdaptedReviewResponse:
    """Adapter from ``ModelReply`` to the attributes ``normalize_response`` reads."""

    success: bool
    content: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    usage_estimated: bool
    cost_estimate: Decimal | None
    provider: str
    model_name: str
    request_id: str | None = None
    error_message: str | None = None


def _is_token_count(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def adapt_review_reply(
    reply: ModelReply, *, model_id: str, pricing: ModelPricing
) -> AdaptedReviewResponse:
    """Translate ``ModelReply`` for ``normalize_response``; missing or inconsistent counts settle unknown."""
    input_tokens = reply.input_tokens
    output_tokens = reply.output_tokens
    reported_total = reply.total_tokens
    if (
        _is_token_count(input_tokens)
        and _is_token_count(output_tokens)
        and _is_token_count(reported_total)
        and reported_total == input_tokens + output_tokens
        and not (reply.text and output_tokens == 0)
    ):
        prompt_tokens: int | None = input_tokens
        completion_tokens: int | None = output_tokens
        total_tokens: int | None = reported_total
        cost_estimate: Decimal | None = (
            Decimal(input_tokens) * pricing.input_usd_per_token
            + Decimal(output_tokens) * pricing.output_usd_per_token
        )
        usage_estimated = False
    else:
        prompt_tokens = None
        completion_tokens = None
        total_tokens = None
        cost_estimate = None
        usage_estimated = True
    return AdaptedReviewResponse(
        success=True,
        content=reply.text,
        finish_reason=reply.finish_reason or None,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        usage_estimated=usage_estimated,
        cost_estimate=cost_estimate,
        provider=PROVIDER,
        model_name=model_id,
    )


def document_job_ceilings(
    job_kind: DocumentJobKind, reserved_units_count: int, model_id: str
) -> tuple[int, Decimal]:
    """Derive a document job's token and USD ceilings from ``reserved_units`` and call bound."""
    pricing = DOCUMENT_MODEL_PRICING.get(model_id)
    if pricing is None:
        return 0, Decimal(0)
    max_tokens = (
        4 * reserved_units_count
        + _JOB_CALL_BOUNDS[job_kind] * pricing.max_output_tokens
    )
    higher_rate = max(pricing.input_usd_per_token, pricing.output_usd_per_token)
    return max_tokens, Decimal(max_tokens) * higher_rate


def make_document_job_owner(
    job_kind: DocumentJobKind,
    job_id: uuid.UUID,
    *,
    reserved_units: int,
    model_id: str = CRITIQUE_MODEL_ID,
) -> DocumentJobJournalOwner:
    """Build the ``DocumentJobJournalOwner`` with derived token and USD ceilings."""
    max_tokens, max_cost_usd = document_job_ceilings(job_kind, reserved_units, model_id)
    return DocumentJobJournalOwner(
        job_kind,
        job_id,
        max_tokens=max_tokens,
        max_cost_usd=max_cost_usd,
    )


class _FencedCallJournal:
    """Recheck the deletion fence after reservation, right before marking dispatch."""

    def __init__(
        self, inner: CallJournal, fence_check: Callable[[], Awaitable[bool]]
    ) -> None:
        self._inner = inner
        self._fence_check = fence_check

    async def reserve(
        self,
        call_id: str,
        *,
        tokens: int,
        cost_usd: Decimal,
        price_digest: str,
        fencing_token: int | None = None,
        attempt_ref: str | None = None,
    ) -> None:
        await self._inner.reserve(
            call_id,
            tokens=tokens,
            cost_usd=cost_usd,
            price_digest=price_digest,
            fencing_token=fencing_token,
            attempt_ref=attempt_ref,
        )

    async def mark_may_have_sent(
        self, call_id: str, *, fencing_token: int | None = None
    ) -> None:
        if not await self._fence_check():
            raise asyncio.CancelledError("document deletion fence invalidated")
        await self._inner.mark_may_have_sent(call_id, fencing_token=fencing_token)

    async def settle_known(
        self,
        call_id: str,
        *,
        tokens: int,
        cost_usd: Decimal,
        fencing_token: int | None = None,
    ) -> bool:
        return await self._inner.settle_known(
            call_id,
            tokens=tokens,
            cost_usd=cost_usd,
            fencing_token=fencing_token,
        )

    async def settle_unknown(
        self, call_id: str, *, fencing_token: int | None = None
    ) -> bool:
        return await self._inner.settle_unknown(call_id, fencing_token=fencing_token)

    async def release_unsent(
        self, call_id: str, *, fencing_token: int | None = None
    ) -> bool:
        return await self._inner.release_unsent(call_id, fencing_token=fencing_token)


def make_document_job_governor(
    *,
    journal: CallJournal,
    model_id: str,
    fence_check: Callable[[], Awaitable[bool]] | None = None,
) -> ModelGovernor:
    """Wrap one review model send with deletion-fence re-check and ``invoke_model``."""
    governed_journal: CallJournal = (
        _FencedCallJournal(journal, fence_check) if fence_check is not None else journal
    )

    async def govern(prompt: str, send: ModelSend) -> ModelReply:
        if fence_check is not None and not await fence_check():
            raise asyncio.CancelledError("document deletion fence invalidated")
        ctx = ModelInvocationContext(journal=governed_journal)
        pricing = DOCUMENT_MODEL_PRICING.get(model_id)
        if pricing is None:

            async def _unpriced(_remaining: float | None) -> AdaptedReviewResponse:
                raise RuntimeError("invoke_model must refuse an unpriced call")

            await invoke_model(ctx, _unpriced, estimated_tokens=0, price=None)
            raise RuntimeError("invoke_model must refuse an unpriced call")

        input_bound = len(prompt.encode("utf-8"))
        output_bound = pricing.max_output_tokens
        estimated_tokens = input_bound + output_bound
        reserved_cost = (
            Decimal(input_bound) * pricing.input_usd_per_token
            + Decimal(output_bound) * pricing.output_usd_per_token
        )
        price = CallPrice(
            cost_usd=reserved_cost,
            digest=price_digest(
                PROVIDER,
                model_id,
                pricing.input_usd_per_token,
                pricing.output_usd_per_token,
                pricing.max_output_tokens,
            ),
        )
        raw_reply: ModelReply | None = None

        async def _call(_remaining: float | None) -> AdaptedReviewResponse:
            nonlocal raw_reply
            raw_reply = await send(prompt)
            return adapt_review_reply(raw_reply, model_id=model_id, pricing=pricing)

        await invoke_model(ctx, _call, estimated_tokens=estimated_tokens, price=price)
        if raw_reply is None:
            raise RuntimeError("governed call returned without invoking send")
        return raw_reply

    return govern


def build_review_model() -> ReviewModel:
    """The one provider model; ``max_retries=1`` so a call is one provider request."""
    chat = ChatGoogleGenerativeAI(
        model=CRITIQUE_MODEL_ID,
        google_api_key=settings.GEMINI_API_KEY,
        temperature=CRITIQUE_TEMPERATURE,
        max_retries=1,
    )
    return GeminiReviewModel(chat, MODEL_RATE_LIMITER)


def make_work(
    *,
    session_factory: SessionFactory,
    document_id: uuid.UUID,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    model: ReviewModel,
    similarity_check_id: uuid.UUID | None = None,
    critique_id: uuid.UUID | None = None,
) -> Callable[[], Awaitable[PanelResult | None]]:
    active_model: ReviewModel = (
        FencedReviewModel(
            model,
            session_factory=session_factory,
            document_id=document_id,
            organization_id=organization_id,
            user_id=user_id,
            table=DOCUMENT_CRITIQUES,
            job_id=critique_id,
        )
        if critique_id is not None
        else model
    )

    async def work() -> PanelResult | None:
        async with tenant_session(session_factory, organization_id) as session:
            cipher = document_cipher()
            document = await UploadedDocumentRepository(session, cipher).get_text(
                document_id, organization_id=organization_id, user_id=user_id
            )
            check = None
            if similarity_check_id is not None:
                check = await SimilarityRepository(session, cipher).get(
                    similarity_check_id,
                    organization_id=organization_id,
                    user_id=user_id,
                    limit=MAX_REPORT_MATCHES,
                )
        if document is None:
            raise LookupError("document unavailable")
        # A check deleted since admission (or whose recorded digest no longer matches)
        # leaves nothing to attach: the run goes ahead without it.
        matching_check = (
            check
            if check is not None
            and check.document_id == document_id
            and check.document_text_sha256 == document.text_sha256
            else None
        )
        context = (
            build_reuse_context(document.text, matching_check)
            if matching_check is not None
            else None
        )
        try:
            return await run_panel(document, model=active_model, reuse_context=context)
        except TracingEnabledRefusal:
            # Nothing was sent; the run fails with its reason.
            return None

    return work


def final_status(panel: PanelResult) -> str:
    succeeded = sum(r.status == "succeeded" for r in panel.roles)
    if succeeded == len(ROLES):
        return "succeeded"
    return "partial" if succeeded else "failed"


def role_outcomes(panel: PanelResult) -> dict[str, dict[str, Any]]:
    return {
        r.role: {
            "status": r.status,
            "kept": len(r.issues),
            "dropped": dict(r.drops),
            "fields_sanitized": r.fields_sanitized,
            "finish_reason": r.finish_reason,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "error_type": r.error_type,
        }
        for r in panel.roles
    }


def make_persist(
    *, critique_id: uuid.UUID, organization_id: uuid.UUID, user_id: uuid.UUID
) -> Callable[[AsyncSession, PanelResult | None], Awaitable[Outcome]]:
    async def persist(session: AsyncSession, panel: PanelResult | None) -> Outcome:
        if panel is None:
            return "failed", {"status_reason": "tracing_enabled"}
        await CritiqueRepository(session, document_cipher()).add_findings(
            critique_id=critique_id,
            organization_id=organization_id,
            user_id=user_id,
            issues=[issue for r in panel.roles for issue in r.issues],
        )
        status = final_status(panel)
        fields: dict[str, Any] = {
            "role_outcomes": role_outcomes(panel),
            # What actually ran: a check deleted before the run leaves no reuse block.
            "prompt_versions": {r.role: r.template_sha256 for r in panel.roles},
        }
        if status == "failed":
            fields["status_reason"] = "all_roles_failed"
        return status, fields

    return persist


def _dropped(counts: dict[str, int]) -> str:
    return ", ".join(f"{reason} {n}" for reason, n in sorted(counts.items())) or "none"


def _check_sentence(critique: CritiqueView, check: CheckView | None) -> str:
    if check is not None:
        searched = check.coverage.get("sources_searched", {})
        counts = ", ".join(
            f"{origin} {row.get('candidates', 0)}"
            for origin, row in sorted(searched.items())
        )
        day = check.completed_at.date().isoformat() if check.completed_at else "n/a"
        reasons = check.coverage.get("partial_reasons") or []
        partial = (
            f"This check was partial: {', '.join(map(str, reasons))}. "
            if check.status == "partial"
            else ""
        )
        return (
            f"A similarity check ({check.id}, {day}) was attached. "
            f"Sources searched: {counts or 'none recorded'}. {partial}"
            "No match means none was found in the sources searched. "
            "It does not show the text is unique."
        )
    if critique.similarity_check_id is not None:
        return (
            "A similarity check was attached to this critique but could not be read, "
            "so its coverage is not shown."
        )
    if critique.consent_text_version == CONSENTS[1].version:
        # v2 is accepted only with a check attached, so this can only be a deletion.
        return "A similarity check was attached and has since been deleted."
    return REPORT_FOOTER[1]


def render_report(
    critique: CritiqueView,
    document_text_sha256: str,
    check: CheckView | None = None,
) -> str:
    """Plain text only, so a client can never auto-load a URL the model was induced to write."""
    completed = critique.completed_at.isoformat() if critique.completed_at else "n/a"
    versions = ", ".join(
        f"{role} {sha[:12]}" for role, sha in critique.prompt_versions.items()
    )
    lines = [
        "Critique report",
        f"Model: {critique.model_id} (temperature {critique.temperature})",
        f"Status: {critique.status}"
        + (f" ({critique.status_reason})" if critique.status_reason else ""),
        f"Completed: {completed}",
        f"Document text sha256: {document_text_sha256}",
        f"Prompt versions: {versions}",
        REPORT_DISCLAIMER,
        "",
        "Roles (a finding is kept only when its quote is located in the document; "
        "dropped counts say how many were not located, not how precise the rest are):",
    ]
    for role, outcome in critique.role_outcomes.items():
        lines.append(
            f"- {role}: {outcome['status']}, kept {outcome['kept']}, "
            f"dropped {_dropped(outcome['dropped'])}"
        )
    lines += ["", f"Findings: {len(critique.findings)}"]
    for number, finding in enumerate(critique.findings, start=1):
        lines += [
            "",
            f"{number}. [{finding.severity}] {finding.role} / {finding.category}, "
            f"page {finding.page}",
            f'   Quote: "{one_line(finding.quote)}"',
        ]
        if finding.second_quote:
            lines.append(f'   Second quote: "{one_line(finding.second_quote)}"')
        lines += [f"   Problem: {finding.problem}", f"   Fix: {finding.fix}"]
        if claims_reference_verification(
            finding.problem
        ) or claims_reference_verification(finding.fix):
            lines.append(f"   {REFERENCE_WARNING}")
        if _VERDICT_WORDING.search(finding.problem) or _VERDICT_WORDING.search(
            finding.fix
        ):
            lines.append(f"   {VERDICT_WARNING}")
    lines += [
        "",
        REPORT_FOOTER[0],
        _check_sentence(critique, check),
        *REPORT_FOOTER[2:],
    ]
    return "\n".join(lines) + "\n"
