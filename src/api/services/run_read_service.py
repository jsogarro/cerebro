"""Read-only, tenant-scoped projections of durable runs.

Every read starts from the caller's organization. A run that does not exist and
a run another organization owns raise the same ``RunNotFoundError``, so run ids
cannot be probed across tenants. Projections carry what a client may see; they
never hand back ORM rows, storage locations or an unscoped id.
"""

import asyncio
import base64
import binascii
import hashlib
import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.claims.materiality import (
    STRUCTURED_FINDINGS_POLICY_ID,
    ClaimInventory,
    MaterialClaim,
    build_inventory,
    build_structured_finding_inventory,
)
from src.core.claims.research_report import (
    PassageDescriptor,
    ResearchReportV2,
    build_citation_handle,
    decode_research_report_artifact,
    match_v2_claim_rows,
    resolve_citation_handle,
)
from src.core.claims.run_provenance import (
    build_run_provenance,
    load_run_provenance_records,
)
from src.core.contracts import ArtifactStatus, RunEventCursor
from src.core.evaluation.events import EVALUATION_DESTINATION, TERMINAL_RUN_EVENTS
from src.core.evaluation.registry import cached_default_registry, evaluation_states
from src.core.secret_settings import configured_secret_values
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.run_event import (
    AgentRunEvent,
    AgentRunEventOutbox,
    EventDeliveryStatus,
)
from src.models.db.session import await_uninterruptible
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from src.repositories.model_call_reservation_repository import (
    RunCostJournalSummary,
    RunCostStatus,
    get_run_cost_journal_summary,
)
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from src.repositories.run_event_repository import RunEventRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.tenant_scope import (
    get_run_organization_id,
    normalize_organization_id,
)

MAX_PAGE = 200
DEFAULT_PAGE = 50
# ponytail: states are computed over at most this many canonical rows; a run
# with more per-claim rows than this needs a SQL aggregate instead.
MAX_STATE_ROWS = 5000
MAX_INLINE_ARTIFACT_CONTENT_BYTES = 512 * 1024
RESEARCH_REPORT_ARTIFACT_KIND = "research_report"


# The writers record fixed reasons and, on one failure path, ``str(exception)``,
# which can carry SQL, parameters and provider URLs. Only these fixed strings
# leave the service; anything else reads as the generic failure.
_PUBLIC_REASONS = frozenset(
    {
        "heartbeat crashed",
        "renewal refused",
        "lease unconfirmed",
        "PROCESS_INTERRUPTED",
        "interrupted by restart",
        "Execution cancelled by request",
        "worker outcomes did not satisfy the plan",
        "execution failed",
    }
)
_GENERIC_FAILURE = "execution failed"
_FREE_TEXT_KEYS = frozenset({"error", "errors", "details", "detail", "exception"})
_PUBLIC_FAILURE_CODES = frozenset(
    {
        "BUDGET_EXCEEDED",
        "DAILY_SPEND_CAP_EXCEEDED",
        "DEADLINE_EXCEEDED",
        "INSUFFICIENT_EVIDENCE",
        "MISSING_CONFIGURATION",
        "PLAN_PROVIDER_UNAVAILABLE",
        "PROCESS_INTERRUPTED",
        "TASK_TIMEOUT",
        "TIMEOUT",
        "UNGROUNDED_ANSWER",
        "VERIFIER_FAILED",
        "VERIFIER_TIMEOUT",
        "WORKER_FAILED",
        "WORKER_TIMEOUT",
    }
)

TerminalOutcomeCode = Literal[
    "COMPLETED",
    "CANCELLED",
    "MISSING_CONFIGURATION",
    "INSUFFICIENT_EVIDENCE",
    "UNGROUNDED_ANSWER",
    "TIMEOUT",
    "BUDGET_EXCEEDED",
    "EXECUTION_FAILED",
]
EvaluationDeliveryState = Literal["disabled", "queued", "completed", "failed"]

_BUDGET_OUTCOME_CODES = frozenset(
    {"BUDGET_EXCEEDED", "DAILY_SPEND_CAP_EXCEEDED", "INSUFFICIENT_BUDGET"}
)
_CONFIG_OUTCOME_CODES = frozenset(
    {
        "MISSING_CONFIGURATION",
        "CONFIGURATION_MISSING",
        "PROVIDER_NOT_CONFIGURED",
        "PLAN_PROVIDER_UNAVAILABLE",
        "PROVIDER_UNAVAILABLE",
    }
)
_EVIDENCE_OUTCOME_CODES = frozenset({"INSUFFICIENT_EVIDENCE", "NO_EVIDENCE"})
_UNGROUNDED_OUTCOME_CODES = frozenset(
    {
        "UNGROUNDED_ANSWER",
        "NO_GROUNDED_FINDING",
        "UNGROUNDED_FINDINGS",
        "ZERO_CONFIDENCE",
    }
)
_TIMEOUT_OUTCOME_CODES = frozenset(
    {
        "TIMEOUT",
        "WORKER_TIMEOUT",
        "TASK_TIMEOUT",
        "DEADLINE_EXCEEDED",
        "VERIFIER_TIMEOUT",
    }
)
_OUTCOME_CODE_GROUPS: tuple[tuple[frozenset[str], TerminalOutcomeCode], ...] = (
    (_BUDGET_OUTCOME_CODES, "BUDGET_EXCEEDED"),
    (_CONFIG_OUTCOME_CODES, "MISSING_CONFIGURATION"),
    (_EVIDENCE_OUTCOME_CODES, "INSUFFICIENT_EVIDENCE"),
    (_UNGROUNDED_OUTCOME_CODES, "UNGROUNDED_ANSWER"),
    (_TIMEOUT_OUTCOME_CODES, "TIMEOUT"),
)


def _fmt_usd(value: Decimal) -> str:
    """Format a USD Decimal without scientific notation at Postgres numeric(18,8) scale."""
    return format(value.quantize(Decimal("0.00000001")), "f")


def _extract_structured_codes(
    *,
    status_reason: str | None,
    terminal_event_payload: Mapping[str, Any] | None,
) -> set[str]:
    codes: set[str] = set()
    if isinstance(terminal_event_payload, Mapping):
        failure_code = terminal_event_payload.get("failure_code")
        if isinstance(failure_code, str) and failure_code.strip():
            codes.add(failure_code.strip().upper())
        failures = terminal_event_payload.get("failures")
        if isinstance(failures, list):
            for entry in failures:
                if not isinstance(entry, Mapping):
                    continue
                for field in ("code", "reason"):
                    val = entry.get(field)
                    if isinstance(val, str) and val.strip():
                        codes.add(val.strip().upper())
    if isinstance(status_reason, str) and status_reason.strip():
        codes.add(status_reason.strip().upper())
    return codes


def public_terminal_outcome_code(
    *,
    status: str,
    status_reason: str | None = None,
    terminal_event_type: str | None = None,
    terminal_event_payload: Mapping[str, Any] | None = None,
) -> TerminalOutcomeCode | None:
    """Map a durable terminal run outcome to a finite, safe code without raw text."""
    if status == "succeeded":
        return "COMPLETED"
    if status == "cancelled":
        return "CANCELLED"
    if status != "failed":
        return None
    if terminal_event_type == "run.budget_exceeded":
        return "BUDGET_EXCEEDED"
    codes = _extract_structured_codes(
        status_reason=status_reason,
        terminal_event_payload=terminal_event_payload,
    )
    for group, outcome in _OUTCOME_CODE_GROUPS:
        if codes & group:
            return outcome
    return "EXECUTION_FAILED"


def public_reason(reason: str | None) -> str | None:
    if reason is None or reason in _PUBLIC_REASONS:
        return reason
    return _GENERIC_FAILURE


def public_execution_errors(
    errors: object, *, failure_code: object = None
) -> list[str]:
    """Return an allowlisted failure code or generic message; never raw error text."""
    if isinstance(failure_code, str) and failure_code in _PUBLIC_FAILURE_CODES:
        return [failure_code]
    has_errors = isinstance(errors, (list, tuple)) and len(errors) > 0
    if has_errors or (isinstance(failure_code, str) and bool(failure_code)):
        return [_GENERIC_FAILURE]
    return []


def public_verifier_rounds(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    projected: list[dict[str, object]] = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        worker_id = entry.get("worker_id")
        round_num = entry.get("round")
        verdict = entry.get("verdict")
        if (
            not isinstance(worker_id, str)
            or not isinstance(round_num, int)
            or isinstance(round_num, bool)
            or not isinstance(verdict, str)
        ):
            continue
        issues = entry.get("issues")
        issue_count = len(issues) if isinstance(issues, list) else 0
        projected.append(
            {
                "worker_id": worker_id,
                "round": round_num,
                "verdict": verdict,
                "issue_count": issue_count,
            }
        )
    return projected


def public_verification_summary(value: object) -> dict[str, dict[str, object]]:
    if not isinstance(value, dict):
        return {}
    summary: dict[str, dict[str, object]] = {}
    for worker_id, record in value.items():
        if not isinstance(worker_id, str) or not isinstance(record, dict):
            continue
        verdict = record.get("verdict")
        rounds = record.get("rounds")
        if (
            not isinstance(verdict, str)
            or not isinstance(rounds, int)
            or isinstance(rounds, bool)
        ):
            continue
        issues = record.get("issues")
        issue_count = len(issues) if isinstance(issues, list) else 0
        summary[worker_id] = {
            "verdict": verdict,
            "rounds": rounds,
            "issue_count": issue_count,
        }
    return summary


def public_report_content(content: object) -> object:
    if isinstance(content, dict) and "verification" in content:
        return {
            **content,
            "verification": public_verification_summary(content["verification"]),
        }
    return content


def public_report_text(text: str) -> str:
    """Project canonical JSON report text before claim segmentation so raw
    verifier issue strings never enter claim-support records."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return text
    if not isinstance(parsed, dict) or "verification" not in parsed:
        return text
    return json.dumps(
        public_report_content(parsed),
        sort_keys=True,
        separators=(",", ":"),
    )


def _public_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: (
            public_reason(value)
            if key == "reason"
            else public_verifier_rounds(value)
            if key == "verification_rounds"
            else _GENERIC_FAILURE
            if key in _FREE_TEXT_KEYS
            else value
        )
        for key, value in payload.items()
    }


class RunNotFoundError(LookupError):
    """No run with this id is visible to the caller."""


class InvalidCursorError(ValueError):
    """The cursor is malformed or was issued for a different request."""


class RunCostSummaryView(BaseModel):
    """Lifetime tenant-scoped cost journal summary returned on run detail reads only."""

    status: RunCostStatus
    total_cost_usd: str | None = None
    settled_known_cost_usd: str
    settled_known_tokens: int
    settled_unknown_reserved_cost_usd: str
    settled_unknown_reserved_tokens: int
    open_reserved_cost_usd: str
    open_reserved_tokens: int
    known_calls: int
    unknown_calls: int
    open_calls: int
    released_unsent_calls: int
    total_calls: int


def _cost_summary_view(summary: RunCostJournalSummary) -> RunCostSummaryView:
    return RunCostSummaryView(
        status=summary.status,
        total_cost_usd=(
            _fmt_usd(summary.total_cost_usd)
            if summary.total_cost_usd is not None
            else None
        ),
        settled_known_cost_usd=_fmt_usd(summary.settled_known_cost_usd),
        settled_known_tokens=summary.settled_known_tokens,
        settled_unknown_reserved_cost_usd=_fmt_usd(
            summary.settled_unknown_reserved_cost_usd
        ),
        settled_unknown_reserved_tokens=summary.settled_unknown_reserved_tokens,
        open_reserved_cost_usd=_fmt_usd(summary.open_reserved_cost_usd),
        open_reserved_tokens=summary.open_reserved_tokens,
        known_calls=summary.known_calls,
        unknown_calls=summary.unknown_calls,
        open_calls=summary.open_calls,
        released_unsent_calls=summary.released_unsent_calls,
        total_calls=summary.total_calls,
    )


class RunSummary(BaseModel):
    run_id: str
    workflow_id: str
    workflow_version: str
    routing_policy_id: str
    routing_policy_version: str
    status: str
    status_reason: str | None
    terminal_outcome_code: TerminalOutcomeCode | None = None
    objective: str | None
    dry_run: bool = False
    parent_run_id: str | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    cancellation_requested_at: datetime | None


class RunDetail(RunSummary):
    """Detail-only run projection carrying lifetime cost journal and evaluation delivery state."""

    cost_summary: RunCostSummaryView
    evaluation_delivery_state: EvaluationDeliveryState


class RunPage(BaseModel):
    items: list[RunSummary]
    next_cursor: str | None


class AttemptView(BaseModel):
    attempt_id: str
    ordinal: int
    status: str
    status_reason: str | None
    started_at: datetime | None
    completed_at: datetime | None


class TaskView(BaseModel):
    task_id: str
    run_id: str
    task_key: str
    task_type: str
    phase: str
    objective: str
    dependency_ids: list[str]
    status: str
    status_reason: str | None
    started_at: datetime | None
    completed_at: datetime | None
    attempts: list[AttemptView]


class ClaimSupportView(BaseModel):
    """Latest stored claim-support verdict bound to a run artifact and evidence."""

    claim_support_id: str
    run_id: str
    artifact_id: str
    claim_id: str
    claim_text: str
    status: str
    evidence_ids: list[str]
    absent_evidence_reason: str | None = None
    evaluator_id: str
    evaluator_version: str
    producer_kind: str
    explanation: str
    evaluated_at: datetime


class ReportCitationHandleView(BaseModel):
    """Opaque citation handle bound to a digest-verified v2 finding passage."""

    handle: str
    evidence_id: str | None = None
    source_ref: str
    resolvable: bool


class ReportUnresolvedRefView(BaseModel):
    """Unresolved reference recorded on a v2 finding without excerpt resolution."""

    ref: str
    reason: str


class ReportFindingView(BaseModel):
    """One accepted v2 finding with prose span, linked claim ids, and citation handles."""

    finding_id: str
    ordinal: int
    text: str
    prose_span: tuple[int, int]
    claim_ids: list[str]
    citations: list[ReportCitationHandleView]
    unresolved_refs: list[ReportUnresolvedRefView] = Field(default_factory=list)


class ResearchReportView(BaseModel):
    """Safe, versioned report projection derived from a digest-verified v2 artifact."""

    report_version: str
    inventory_version: str
    prose_sha256: str
    display_text: str
    findings: list[ReportFindingView]


@dataclass(frozen=True, slots=True)
class ResolvedReportCitation:
    """Verified passage binding resolved from an authenticated run's v2 report."""

    artifact_id: str
    raw_artifact_sha256: str
    finding_ordinal: int
    passage: PassageDescriptor


async def resolve_run_citation_handle(
    session: AsyncSession,
    run_id: str,
    citation_handle: str,
    *,
    organization_id: str | uuid.UUID,
) -> ResolvedReportCitation | None:
    """Resolve an opaque citation handle against a run's digest-verified v2 reports."""
    normalized_org = normalize_organization_id(organization_id)
    if not isinstance(citation_handle, str) or not citation_handle.startswith("ch_"):
        return None
    run_org = await get_run_organization_id(session, run_id)
    if run_org is None or run_org != normalized_org:
        return None

    snapshot = await RunConfigSnapshotRepository(session).get_by_run(
        run_id, organization_id=normalized_org
    )
    pinned_versions = snapshot.pinned_versions if snapshot is not None else None
    artifacts = await ArtifactRepository(session).list_artifacts_for_run(
        run_id, organization_id=normalized_org
    )
    for artifact in reversed(artifacts):
        if artifact.run_id != run_id or artifact.kind != RESEARCH_REPORT_ARTIFACT_KIND:
            continue
        decoded = decode_research_report_artifact(
            artifact, pinned_versions=pinned_versions
        )
        if decoded.status != "v2" or decoded.report is None:
            continue
        resolved = resolve_citation_handle(decoded.report, citation_handle)
        if resolved is not None:
            finding, passage = resolved
            return ResolvedReportCitation(
                artifact_id=decoded.report.artifact_id,
                raw_artifact_sha256=decoded.report.raw_artifact_sha256,
                finding_ordinal=finding.ordinal,
                passage=passage,
            )
    return None


class ArtifactView(BaseModel):
    artifact_id: str
    run_id: str
    task_id: str | None
    type: str
    schema_version: str
    workflow_id: str
    workflow_version: str
    media_type: str
    content_sha256: str
    status: str
    trust: str
    producer: str
    created_at: datetime
    content: Any | None = None
    content_projection: Literal["stored", "public"] = "stored"
    report_status: Literal["legacy", "v2", "unavailable"] | None = None
    report_unavailable_reason: str | None = None
    report_view: ResearchReportView | None = None
    verification_rounds: list[dict[str, object]] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    claims: list[ClaimSupportView] = Field(default_factory=list)


class EvaluationView(BaseModel):
    evaluation_id: str
    run_id: str
    task_id: str | None
    artifact_id: str | None
    evaluator_id: str
    evaluator_version: str
    dimension: str
    status: str
    method: str
    score: float | None
    error_code: str | None
    rationale: str | None
    trigger: str
    completed_at: datetime


class EvaluatorState(BaseModel):
    evaluator_id: str
    evaluator_version: str
    dimension: str
    status: str


class RunEventView(BaseModel):
    event_id: str
    run_id: str
    sequence: int
    event_type: str
    version: str
    occurred_at: datetime
    payload: dict[str, Any]


EventView = RunEventView


_T = TypeVar("_T")


class Collection(BaseModel, Generic[_T]):
    """A bounded child collection; ``truncated`` says rows were left out."""

    items: list[_T]
    truncated: bool


class EvaluationCollection(Collection[EvaluationView]):
    """Stored results plus one state per registered evaluator, so a dimension
    that never ran reads ``not_attempted`` instead of being absent."""

    evaluator_states: list[EvaluatorState]
    claim_supports: list[ClaimSupportView] = Field(default_factory=list)
    evaluation_delivery_state: EvaluationDeliveryState = "disabled"


class EventPage(BaseModel):
    """``next_cursor`` is always the position after ``items``, so a client that
    has read everything can resume from it; ``has_more`` says a further page
    exists now."""

    items: list[RunEventView]
    next_cursor: str
    has_more: bool


def _filter_binding(organization_id: uuid.UUID, **filters: str | None) -> str:
    material = json.dumps([str(organization_id), sorted(filters.items())])
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def _encode_run_cursor(created_at: datetime, run_id: str, binding: str) -> str:
    # SQLite returns naive datetimes even for timezone-aware columns; stamp UTC
    # so every issued cursor carries an offset and passes _decode_run_cursor.
    timestamp = (
        created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=UTC)
    )
    raw = json.dumps({"t": timestamp.isoformat(), "r": run_id, "f": binding})
    return base64.urlsafe_b64encode(raw.encode()).decode("ascii")


def _decode_run_cursor(token: str, binding: str) -> tuple[datetime, str]:
    try:
        raw = json.loads(base64.urlsafe_b64decode(token.encode("ascii")))
        if not isinstance(raw, dict) or not isinstance(raw.get("t"), str):
            raise ValueError("cursor payload is malformed")
        created_at = datetime.fromisoformat(raw["t"])
        run_id = raw["r"]
        issued_for = raw["f"]
    except (binascii.Error, ValueError, KeyError, TypeError) as error:
        raise InvalidCursorError("cursor is not valid") from error
    if created_at.tzinfo is None or not isinstance(run_id, str):
        raise InvalidCursorError("cursor is not valid")
    if issued_for != binding:
        raise InvalidCursorError("cursor does not belong to this request")
    return (created_at, run_id)


def _limit(limit: int | None) -> int:
    return min(max(limit or DEFAULT_PAGE, 1), MAX_PAGE)


def _claim_support_view(row: Any, *, claim_id: str | None = None) -> ClaimSupportView:
    return ClaimSupportView(
        claim_support_id=row.claim_support_id,
        run_id=row.run_id,
        artifact_id=row.artifact_id,
        claim_id=claim_id if claim_id is not None else row.claim_id,
        claim_text=row.claim_text,
        status=row.status,
        evidence_ids=list(row.evidence_ids or ()),
        absent_evidence_reason=row.absent_evidence_reason,
        evaluator_id=row.evaluator_id,
        evaluator_version=row.evaluator_version,
        producer_kind=row.producer_kind,
        explanation=row.explanation,
        evaluated_at=row.evaluated_at,
    )


def _verified_report_raw_and_parsed(
    artifact: Any, *, enforce_inline_limit: bool = True
) -> tuple[str, Any] | None:
    if (
        artifact.kind != RESEARCH_REPORT_ARTIFACT_KIND
        or artifact.status == ArtifactStatus.INVALIDATED.value
    ):
        return None
    metadata = artifact.metadata_ if isinstance(artifact.metadata_, dict) else {}
    raw_content = metadata.get("content")
    if not isinstance(raw_content, str):
        return None
    raw_bytes = raw_content.encode("utf-8")
    if enforce_inline_limit and len(raw_bytes) > MAX_INLINE_ARTIFACT_CONTENT_BYTES:
        return None
    if hashlib.sha256(raw_bytes).hexdigest() != artifact.content_sha256:
        return None
    try:
        return raw_content, json.loads(raw_content)
    except ValueError:
        return None


def _verified_report_content(artifact: Any) -> Any | None:
    verified = _verified_report_raw_and_parsed(artifact, enforce_inline_limit=True)
    return verified[1] if verified is not None else None


def _skip_json_ws(text: str, pos: int) -> int:
    length = len(text)
    while pos < length and text[pos].isspace():
        pos += 1
    return pos


def _decode_json_member(
    decoder: json.JSONDecoder, text: str, pos: int
) -> tuple[str, tuple[int, int], int] | None:
    try:
        key, pos = decoder.raw_decode(text, pos)
    except ValueError:
        return None
    pos = _skip_json_ws(text, pos)
    if not isinstance(key, str) or pos >= len(text) or text[pos] != ":":
        return None
    val_start = _skip_json_ws(text, pos + 1)
    try:
        _, val_end = decoder.raw_decode(text, val_start)
    except ValueError:
        return None
    return key, (val_start, val_end), _skip_json_ws(text, val_end)


def _json_top_level_value_spans(text: str) -> dict[str, tuple[int, int]] | None:
    """Return ``{key: (value_start, value_end)}`` for a JSON object string."""
    decoder = json.JSONDecoder()
    pos = _skip_json_ws(text, 0)
    if pos >= len(text) or text[pos] != "{":
        return None
    pos = _skip_json_ws(text, pos + 1)
    spans: dict[str, tuple[int, int]] = {}
    if pos < len(text) and text[pos] == "}":
        return spans if not text[pos + 1 :].strip() else None
    while pos < len(text):
        member = _decode_json_member(decoder, text, pos)
        if member is None or member[0] in spans:
            return None
        key, span, pos = member
        spans[key] = span
        if pos < len(text) and text[pos] == "}":
            return spans if not text[pos + 1 :].strip() else None
        if pos >= len(text) or text[pos] != ",":
            return None
        pos = _skip_json_ws(text, pos + 1)
    return None


def _containing_non_verification_key(
    span: tuple[int, int], spans: Mapping[str, tuple[int, int]]
) -> str | None:
    start, end = span
    for key, (k_start, k_end) in spans.items():
        if key != "verification" and k_start <= start and end <= k_end:
            return key
    return None


def _unique_reformatted_matches(
    reformatted_orig: Mapping[tuple[str, str], list[MaterialClaim]],
    public_inventory: ClaimInventory,
    pub_spans: Mapping[str, tuple[int, int]],
) -> dict[str, str]:
    pub_by_key_text: dict[tuple[str, str], list[MaterialClaim]] = {}
    for pub_claim in public_inventory.claims:
        key = _containing_non_verification_key(pub_claim.span, pub_spans)
        if key is not None:
            pub_by_key_text.setdefault((key, pub_claim.text), []).append(pub_claim)
    # Without byte-exact field alignment, only a unique occurrence within the
    # same top-level field is unambiguous; duplicates fail closed.
    return {
        orig_claims[0].claim_id: pub_claims[0].claim_id
        for key_text, orig_claims in reformatted_orig.items()
        if len(orig_claims) == 1
        and len(pub_claims := pub_by_key_text.get(key_text, [])) == 1
    }


@dataclass(frozen=True, slots=True)
class _ReportSpanAlignment:
    orig_v_start: int
    orig_v_end: int
    prefix_unchanged: bool
    suffix_unchanged: bool
    suffix_delta: int
    orig_spans: Mapping[str, tuple[int, int]]
    pub_spans: Mapping[str, tuple[int, int]]
    original_text: str
    public_text: str

    def aligned_span(
        self,
        orig_claim: MaterialClaim,
        reformatted_orig: dict[tuple[str, str], list[MaterialClaim]],
    ) -> tuple[int, int] | None:
        orig_start, orig_end = orig_claim.span
        if orig_end <= self.orig_v_start and self.prefix_unchanged:
            return (orig_start, orig_end)
        if orig_start >= self.orig_v_end and self.suffix_unchanged:
            return (orig_start + self.suffix_delta, orig_end + self.suffix_delta)
        key = _containing_non_verification_key(orig_claim.span, self.orig_spans)
        if key is None or key not in self.pub_spans:
            return None
        k_os, k_oe = self.orig_spans[key]
        k_ps, k_pe = self.pub_spans[key]
        if self.original_text[k_os:k_oe] == self.public_text[k_ps:k_pe]:
            return (orig_start - k_os + k_ps, orig_end - k_os + k_ps)
        reformatted_orig.setdefault((key, orig_claim.text), []).append(orig_claim)
        return None


def _surviving_claim_id_map(
    *,
    original_inventory: ClaimInventory,
    public_inventory: ClaimInventory,
    original_text: str,
    public_text: str,
) -> dict[str, str]:
    """Map surviving original claim ids outside ``verification`` to public claim ids."""
    orig_spans = _json_top_level_value_spans(original_text)
    pub_spans = _json_top_level_value_spans(public_text)
    if (
        orig_spans is None
        or pub_spans is None
        or "verification" not in orig_spans
        or "verification" not in pub_spans
    ):
        return {}

    orig_v_start, orig_v_end = orig_spans["verification"]
    pub_v_start, pub_v_end = pub_spans["verification"]
    alignment = _ReportSpanAlignment(
        orig_v_start=orig_v_start,
        orig_v_end=orig_v_end,
        prefix_unchanged=original_text[:orig_v_start] == public_text[:pub_v_start],
        suffix_unchanged=original_text[orig_v_end:] == public_text[pub_v_end:],
        suffix_delta=pub_v_end - orig_v_end,
        orig_spans=orig_spans,
        pub_spans=pub_spans,
        original_text=original_text,
        public_text=public_text,
    )
    public_by_span = {claim.span: claim for claim in public_inventory.claims}
    mapping: dict[str, str] = {}
    reformatted_orig: dict[tuple[str, str], list[MaterialClaim]] = {}

    for orig_claim in original_inventory.claims:
        orig_start, orig_end = orig_claim.span
        if orig_start < orig_v_end and orig_end > orig_v_start:
            # Overlaps the replaced verification value; never survives projection.
            continue
        target_span = alignment.aligned_span(orig_claim, reformatted_orig)
        if target_span is not None:
            pub_claim = public_by_span.get(target_span)
            if pub_claim is not None and pub_claim.text == orig_claim.text:
                mapping[orig_claim.claim_id] = pub_claim.claim_id

    if reformatted_orig:
        mapping.update(
            _unique_reformatted_matches(reformatted_orig, public_inventory, pub_spans)
        )
    return mapping


def match_claim_rows_to_public_inventory(
    claim_rows: Sequence[Any],
    *,
    public_inventory: ClaimInventory,
    original_text: str,
    public_text: str,
) -> dict[str, Any]:
    """Align persisted claim-support rows to a digest-verified public inventory.

    Matches surviving source occurrences by exact span alignment outside the
    projected ``verification`` subtree and withholds ambiguous matches (such as
    duplicate sentences without unique span alignment or span collisions with
    stripped verifier text).
    """
    public_by_id = {claim.claim_id: claim for claim in public_inventory.claims}
    if public_text == original_text:
        matched: dict[str, Any] = {}
        ambiguous_pub_ids: set[str] = set()
        for row in claim_rows:
            pub_claim = public_by_id.get(row.claim_id)
            if pub_claim is not None and pub_claim.text == row.claim_text:
                if pub_claim.claim_id in matched:
                    ambiguous_pub_ids.add(pub_claim.claim_id)
                else:
                    matched[pub_claim.claim_id] = row
        for pub_id in ambiguous_pub_ids:
            matched.pop(pub_id, None)
        return matched

    inventory_builder = (
        build_structured_finding_inventory
        if public_inventory.policy_id == STRUCTURED_FINDINGS_POLICY_ID
        else build_inventory
    )
    original_inventory = inventory_builder(
        artifact_id=public_inventory.artifact_id,
        artifact_kind=public_inventory.artifact_kind,
        source=original_text,
    )
    original_by_id = {claim.claim_id: claim for claim in original_inventory.claims}
    orig_to_pub = _surviving_claim_id_map(
        original_inventory=original_inventory,
        public_inventory=public_inventory,
        original_text=original_text,
        public_text=public_text,
    )

    direct_matches: dict[str, Any] = {}
    historical_matches: dict[str, list[Any]] = {}
    ambiguous_pub_ids = set()

    for row in claim_rows:
        pub_claim = public_by_id.get(row.claim_id)
        direct_ok = pub_claim is not None and pub_claim.text == row.claim_text
        orig_claim = original_by_id.get(row.claim_id)
        orig_ok = orig_claim is not None and orig_claim.text == row.claim_text
        mapped_pub_id = (
            orig_to_pub.get(orig_claim.claim_id)
            if orig_ok and orig_claim is not None
            else None
        )

        if direct_ok and pub_claim is not None:
            if orig_ok and mapped_pub_id != pub_claim.claim_id:
                # Discard only the colliding row so a uniquely aligned
                # historical row for pub_claim can still attach.
                continue
            if pub_claim.claim_id in direct_matches:
                ambiguous_pub_ids.add(pub_claim.claim_id)
            else:
                direct_matches[pub_claim.claim_id] = row
        elif mapped_pub_id is not None:
            historical_matches.setdefault(mapped_pub_id, []).append(row)

    matched = {
        pub_id: row
        for pub_id, row in direct_matches.items()
        if pub_id not in ambiguous_pub_ids
    }
    for pub_id, rows in historical_matches.items():
        if pub_id in ambiguous_pub_ids or pub_id in matched:
            continue
        if len(rows) == 1:
            matched[pub_id] = rows[0]

    return matched


def _build_research_report_view(
    report: ResearchReportV2, *, inventory_version: str
) -> ResearchReportView:
    findings: list[ReportFindingView] = []
    for finding in report.findings:
        citations = [
            ReportCitationHandleView(
                handle=build_citation_handle(
                    artifact_id=report.artifact_id,
                    raw_artifact_sha256=report.raw_artifact_sha256,
                    finding_ordinal=finding.ordinal,
                    binding_index=idx,
                ),
                evidence_id=binding.evidence_id,
                source_ref=binding.source_ref,
                resolvable=binding.has_resolvable_locator
                and binding.evidence_id is not None,
            )
            for idx, binding in enumerate(finding.passage_bindings)
        ]
        unresolved = [
            ReportUnresolvedRefView(ref=u.ref, reason=u.reason)
            for u in finding.unresolved_refs
        ]
        findings.append(
            ReportFindingView(
                finding_id=finding.finding_id,
                ordinal=finding.ordinal,
                text=finding.text,
                prose_span=(finding.prose_span.start, finding.prose_span.end),
                claim_ids=[c.claim_id for c in finding.claims],
                citations=citations,
                unresolved_refs=unresolved,
            )
        )
    return ResearchReportView(
        report_version=report.report_version,
        inventory_version=inventory_version,
        prose_sha256=report.prose_sha256,
        display_text=report.display_text,
        findings=findings,
    )


def _is_structured_judged_row(row: Any) -> bool:
    return (
        getattr(row, "evaluator_id", None) == "claim-support-judge"
        and getattr(row, "producer_kind", None) == "model_turn"
        and getattr(row, "prompt_id", None) is not None
        and getattr(row, "prompt_version", None) is not None
        and getattr(row, "template_sha256", None) is not None
        and getattr(row, "rendered_sha256", None) is not None
    )


def _is_structured_abstained_row(row: Any) -> bool:
    explanation = getattr(row, "explanation", None)
    return (
        getattr(row, "evaluator_id", None) == "claim-support-resolver"
        and getattr(row, "producer_kind", None) == "system"
        and getattr(row, "status", None) == "unsupported"
        and getattr(row, "absent_evidence_reason", None) == "not_attempted"
        and not getattr(row, "evidence_ids", None)
        and isinstance(explanation, str)
        and (
            explanation == "judge_abstained"
            or explanation.startswith("judge_abstained:")
        )
    )


def _is_structured_explicit_negative_row(row: Any) -> bool:
    if getattr(row, "status", None) != "unsupported":
        return False
    if _is_structured_abstained_row(row):
        return False
    is_fill_in = (
        getattr(row, "evaluator_id", None) == "claim-support-resolver"
        and getattr(row, "producer_kind", None) == "system"
        and getattr(row, "absent_evidence_reason", None) == "not_attempted"
        and not getattr(row, "evidence_ids", None)
    )
    return not is_fill_in


def _match_structured_public_rows(
    artifact: Any,
    rows: Sequence[Any],
    *,
    raw_text: str,
    public_text: str,
) -> list[tuple[str, Any]] | None:
    structured_judged = [row for row in rows if _is_structured_judged_row(row)]
    explicit_neg = [row for row in rows if _is_structured_explicit_negative_row(row)]
    has_structured_pass = (
        bool(structured_judged)
        or bool(explicit_neg)
        or any(_is_structured_abstained_row(row) for row in rows)
    )
    if not has_structured_pass:
        return None
    structured_inv = build_structured_finding_inventory(
        artifact_id=artifact.artifact_id,
        artifact_kind=artifact.kind,
        source=public_text,
    )
    if structured_inv.policy_id != STRUCTURED_FINDINGS_POLICY_ID:
        return None
    matched_judged = (
        match_claim_rows_to_public_inventory(
            structured_judged,
            public_inventory=structured_inv,
            original_text=raw_text,
            public_text=public_text,
        )
        if structured_judged
        else {}
    )
    matched_neg = (
        match_claim_rows_to_public_inventory(
            explicit_neg,
            public_inventory=structured_inv,
            original_text=raw_text,
            public_text=public_text,
        )
        if explicit_neg
        else {}
    )
    other_rows = [
        row
        for row in rows
        if not _is_structured_judged_row(row)
        and not _is_structured_explicit_negative_row(row)
    ]
    matched_other = (
        match_claim_rows_to_public_inventory(
            other_rows,
            public_inventory=structured_inv,
            original_text=raw_text,
            public_text=public_text,
        )
        if other_rows
        else {}
    )
    matched_structured = {**matched_other, **matched_judged, **matched_neg}
    if not matched_structured:
        return None
    return [
        (claim.claim_id, matched_structured[claim.claim_id])
        for claim in structured_inv.claims
        if claim.claim_id in matched_structured
    ]


def _public_claim_rows_for_artifact(
    artifact: Any,
    rows: Sequence[Any],
    *,
    pinned_versions: Any = None,
) -> list[tuple[str, Any]]:
    if artifact.kind != RESEARCH_REPORT_ARTIFACT_KIND:
        return [(row.claim_id, row) for row in rows]
    decoded = decode_research_report_artifact(artifact, pinned_versions=pinned_versions)
    if not decoded.is_available:
        return []
    if decoded.status == "v2" and decoded.report is not None:
        matched = match_v2_claim_rows(rows, report=decoded.report)
        return [
            (claim.claim_id, matched[claim.claim_id])
            for claim in decoded.report.inventory.claims
            if claim.claim_id in matched
        ]
    raw_text = decoded.raw_text
    parsed = decoded.parsed
    if raw_text is None or parsed is None:
        return []
    public_text = public_report_text(raw_text)
    structured_rows = _match_structured_public_rows(
        artifact, rows, raw_text=raw_text, public_text=public_text
    )
    if structured_rows is not None:
        return structured_rows
    if not (isinstance(parsed, dict) and "verification" in parsed):
        return [
            (row.claim_id, row)
            for row in rows
            if isinstance(row.claim_text, str) and row.claim_text in raw_text
        ]
    public_inventory = build_inventory(
        artifact_id=artifact.artifact_id,
        artifact_kind=artifact.kind,
        source=public_text,
    )
    matched = match_claim_rows_to_public_inventory(
        rows,
        public_inventory=public_inventory,
        original_text=raw_text,
        public_text=public_text,
    )
    return [
        (claim.claim_id, matched[claim.claim_id])
        for claim in public_inventory.claims
        if claim.claim_id in matched
    ]


def public_claim_support_rows(
    claim_rows: Sequence[Any],
    artifacts_by_id: Mapping[str, Any],
    *,
    pinned_versions_by_run: Mapping[str, Any] | None = None,
) -> list[tuple[str, Any]]:
    """Filter and align persisted claim-support rows against verified public reports."""
    rows_by_artifact: dict[str, list[Any]] = {}
    for row in claim_rows:
        rows_by_artifact.setdefault(row.artifact_id, []).append(row)

    result: list[tuple[str, Any]] = []
    for artifact_id, rows in rows_by_artifact.items():
        artifact = artifacts_by_id.get(artifact_id)
        if artifact is not None:
            pinned = (
                pinned_versions_by_run.get(artifact.run_id)
                if pinned_versions_by_run is not None
                else None
            )
            result.extend(
                _public_claim_rows_for_artifact(artifact, rows, pinned_versions=pinned)
            )
    return result


class RunReadService:
    def __init__(
        self,
        session: AsyncSession,
        organization_id: str,
        *,
        release_provenance_snapshot: bool = False,
    ) -> None:
        self._session = session
        self._org = uuid.UUID(organization_id)
        self._release_provenance_snapshot = release_provenance_snapshot
        self._runs = RunLifecycleRepository(session)
        self._snapshots = RunConfigSnapshotRepository(session)
        self._artifacts = ArtifactRepository(session)
        self._claim_supports = ClaimSupportRepository(session)
        self._evaluations = EvaluationResultRepository(session)
        self._events = RunEventRepository(session)

    async def _require_run(self, run_id: str) -> Any:
        run = await self._runs.get_run(run_id, organization_id=self._org)
        if run is None:
            raise RunNotFoundError(run_id)
        return run

    async def _latest_terminal_events(
        self, run_ids: Sequence[str]
    ) -> dict[str, AgentRunEvent]:
        if not run_ids:
            return {}
        rows = (
            await self._session.execute(
                select(AgentRunEvent)
                .where(
                    AgentRunEvent.organization_id == self._org,
                    AgentRunEvent.run_id.in_(run_ids),
                    AgentRunEvent.event_type.in_(TERMINAL_RUN_EVENTS),
                )
                .order_by(AgentRunEvent.run_id, AgentRunEvent.sequence.desc())
            )
        ).scalars()
        latest: dict[str, AgentRunEvent] = {}
        for event in rows:
            if event.run_id not in latest:
                latest[event.run_id] = event
        return latest

    async def _outbox_evaluation_delivery_state(
        self, run_id: str
    ) -> EvaluationDeliveryState | None:
        outbox_row = (
            await self._session.execute(
                select(AgentRunEventOutbox)
                .where(
                    AgentRunEventOutbox.organization_id == self._org,
                    AgentRunEventOutbox.run_id == run_id,
                    AgentRunEventOutbox.destination == EVALUATION_DESTINATION,
                )
                .order_by(AgentRunEventOutbox.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if outbox_row is None:
            return None
        if outbox_row.status == EventDeliveryStatus.DELIVERED.value:
            return "completed"
        if outbox_row.status in {
            EventDeliveryStatus.PENDING.value,
            EventDeliveryStatus.IN_FLIGHT.value,
        }:
            return "queued"
        if outbox_row.status == EventDeliveryStatus.FAILED.value:
            from src.api.services.outbox_relay import is_outbox_row_dead_lettered

            return "failed" if is_outbox_row_dead_lettered(outbox_row) else "queued"
        return "failed"

    async def _evaluation_delivery_state(
        self, run_id: str, *, has_results: bool | None = None
    ) -> EvaluationDeliveryState:
        outbox_state = await self._outbox_evaluation_delivery_state(run_id)
        if outbox_state is not None:
            return outbox_state
        if has_results is None:
            existing = (
                await self._session.execute(
                    select(AgentEvaluationResult.id)
                    .where(
                        AgentEvaluationResult.organization_id == self._org,
                        AgentEvaluationResult.run_id == run_id,
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
            has_results = existing is not None
        return "completed" if has_results else "disabled"

    async def _summaries(self, rows: list[Any]) -> list[RunSummary]:
        if not rows:
            return []
        run_ids = [row.run_id for row in rows]
        objectives = await self._runs.first_task_objectives(
            run_ids, organization_id=self._org
        )
        snapshots = await self._snapshots.get_by_runs(
            run_ids, organization_id=self._org
        )
        failed_run_ids = [row.run_id for row in rows if row.status == "failed"]
        terminal_events = await self._latest_terminal_events(failed_run_ids)
        summaries: list[RunSummary] = []
        for row in rows:
            snap = snapshots.get(row.run_id)
            config = (
                snap.configuration
                if snap is not None and isinstance(snap.configuration, dict)
                else {}
            )
            launch_meta = config.get("launch")
            launch_dict = launch_meta if isinstance(launch_meta, dict) else {}
            raw_parent = launch_dict.get("parent_run_id")
            terminal_event = terminal_events.get(row.run_id)
            summaries.append(
                RunSummary(
                    run_id=row.run_id,
                    workflow_id=row.workflow_definition_id,
                    workflow_version=row.workflow_definition_version,
                    routing_policy_id=row.routing_policy_id,
                    routing_policy_version=row.routing_policy_version,
                    status=row.status,
                    status_reason=public_reason(row.status_reason),
                    terminal_outcome_code=public_terminal_outcome_code(
                        status=row.status,
                        status_reason=row.status_reason,
                        terminal_event_type=(
                            terminal_event.event_type
                            if terminal_event is not None
                            else None
                        ),
                        terminal_event_payload=(
                            terminal_event.payload
                            if terminal_event is not None
                            else None
                        ),
                    ),
                    objective=objectives.get(row.run_id),
                    dry_run=bool(launch_dict.get("dry_run", False)),
                    parent_run_id=raw_parent if isinstance(raw_parent, str) else None,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                    started_at=row.started_at,
                    completed_at=row.completed_at,
                    cancellation_requested_at=row.cancellation_requested_at,
                )
            )
        return summaries

    async def list_runs(
        self,
        *,
        limit: int | None,
        cursor: str | None,
        workflow_id: str | None,
        status: str | None,
    ) -> RunPage:
        size = _limit(limit)
        binding = _filter_binding(self._org, workflow_id=workflow_id, status=status)
        after = _decode_run_cursor(cursor, binding) if cursor else None
        rows = await self._runs.list_runs_page(
            organization_id=self._org,
            limit=size + 1,
            workflow_id=workflow_id,
            status=status,
            after=after,
        )
        page, more = rows[:size], len(rows) > size
        next_cursor = (
            _encode_run_cursor(page[-1].created_at, page[-1].run_id, binding)
            if more
            else None
        )
        return RunPage(items=await self._summaries(page), next_cursor=next_cursor)

    async def get_run(self, run_id: str) -> RunDetail:
        run = await self._require_run(run_id)
        summary = (await self._summaries([run]))[0]
        cost_journal = await get_run_cost_journal_summary(
            self._session, self._org, run.run_id
        )
        delivery_state = await self._evaluation_delivery_state(run.run_id)
        return RunDetail(
            **summary.model_dump(),
            cost_summary=_cost_summary_view(cost_journal),
            evaluation_delivery_state=delivery_state,
        )

    async def tasks(self, run_id: str, *, limit: int | None) -> Collection[TaskView]:
        await self._require_run(run_id)
        size = _limit(limit)
        fetched = await self._runs.get_tasks_for_run(
            run_id, organization_id=self._org, limit=size + 1
        )
        rows, more = fetched[:size], len(fetched) > size
        attempts: dict[str, list[AttemptView]] = {}
        for attempt in await self._runs.get_attempts_for_run(
            run_id, organization_id=self._org, task_ids=[t.task_id for t in rows]
        ):
            attempts.setdefault(attempt.task_id, []).append(
                AttemptView(
                    attempt_id=attempt.attempt_id,
                    ordinal=attempt.ordinal,
                    status=attempt.status,
                    status_reason=public_reason(attempt.status_reason),
                    started_at=attempt.started_at,
                    completed_at=attempt.completed_at,
                )
            )
        return Collection(
            items=[
                TaskView(
                    task_id=task.task_id,
                    run_id=task.run_id,
                    task_key=task.task_key,
                    task_type=task.task_type,
                    phase=task.task_type,
                    objective=task.objective,
                    dependency_ids=list(task.dependency_ids),
                    status=task.status,
                    status_reason=public_reason(task.status_reason),
                    started_at=task.started_at,
                    completed_at=task.completed_at,
                    attempts=attempts.get(task.task_id, []),
                )
                for task in rows
            ],
            truncated=more,
        )

    async def artifacts(
        self, run_id: str, *, limit: int | None
    ) -> Collection[ArtifactView]:
        run = await self._require_run(run_id)
        size = _limit(limit)
        rows = await self._artifacts.list_artifacts_for_run(
            run_id, organization_id=self._org, limit=size + 1
        )
        claim_rows = await self._claim_supports.list_claim_supports_for_run(
            run_id,
            organization_id=self._org,
            latest_per_claim=True,
            limit=MAX_STATE_ROWS,
        )
        snapshot = await self._snapshots.get_by_run(run_id, organization_id=self._org)
        pinned_versions = snapshot.pinned_versions if snapshot is not None else None
        artifacts_by_id = {row.artifact_id: row for row in rows[:size]}
        claims_by_artifact: dict[str, list[ClaimSupportView]] = {}
        for effective_claim_id, claim_row in public_claim_support_rows(
            claim_rows,
            artifacts_by_id,
            pinned_versions_by_run={run_id: pinned_versions},
        ):
            claims_by_artifact.setdefault(claim_row.artifact_id, []).append(
                _claim_support_view(claim_row, claim_id=effective_claim_id)
            )
        items: list[ArtifactView] = []
        for row in rows[:size]:
            claims = claims_by_artifact.get(row.artifact_id, [])
            evidence_ids = sorted(
                {ev_id for claim in claims for ev_id in claim.evidence_ids}
            )
            metadata = row.metadata_ if isinstance(row.metadata_, dict) else {}
            report_status: Literal["legacy", "v2", "unavailable"] | None = None
            report_unavailable_reason: str | None = None
            report_view: ResearchReportView | None = None
            content: Any | None = None
            content_projection: Literal["stored", "public"] = "stored"

            if row.kind == RESEARCH_REPORT_ARTIFACT_KIND:
                decoded = decode_research_report_artifact(
                    row, pinned_versions=pinned_versions
                )
                report_status = decoded.status
                if not decoded.is_available:
                    report_unavailable_reason = decoded.reason
                    claims = []
                    evidence_ids = []
                else:
                    if (
                        decoded.parsed is not None
                        and decoded.raw_bytes_len <= MAX_INLINE_ARTIFACT_CONTENT_BYTES
                    ):
                        if (
                            isinstance(decoded.parsed, dict)
                            and "verification" in decoded.parsed
                        ):
                            content = public_report_content(decoded.parsed)
                            content_projection = "public"
                        else:
                            content = decoded.parsed
                            content_projection = "stored"
                    if (
                        decoded.status == "v2"
                        and decoded.report is not None
                        and decoded.inventory_version is not None
                    ):
                        report_view = _build_research_report_view(
                            decoded.report,
                            inventory_version=decoded.inventory_version,
                        )
            items.append(
                ArtifactView(
                    artifact_id=row.artifact_id,
                    run_id=row.run_id,
                    task_id=row.task_id,
                    type=row.kind,
                    schema_version=row.contract_schema_version,
                    workflow_id=run.workflow_definition_id,
                    workflow_version=run.workflow_definition_version,
                    media_type=row.media_type,
                    content_sha256=row.content_sha256,
                    status=row.status,
                    trust=row.trust,
                    producer=row.producer,
                    created_at=row.created_at,
                    content=content,
                    content_projection=content_projection,
                    report_status=report_status,
                    report_unavailable_reason=report_unavailable_reason,
                    report_view=report_view,
                    verification_rounds=public_verifier_rounds(
                        metadata.get("verification_rounds")
                    ),
                    evidence_ids=evidence_ids,
                    claims=claims,
                )
            )
        return Collection(items=items, truncated=len(rows) > size)

    async def evaluations(
        self, run_id: str, *, limit: int | None
    ) -> EvaluationCollection:
        await self._require_run(run_id)
        size = _limit(limit)
        # Under READ COMMITTED, observing delivery before canonical evaluation
        # and claim rows guarantees a "completed" state sees committed rows
        # instead of reporting "completed" alongside stale empty results.
        outbox_delivery_state = await self._outbox_evaluation_delivery_state(run_id)
        # States come from every canonical row, not the page: a later failure
        # beyond ``limit`` must still read as failed.
        canonical = await self._evaluations.list_evaluations_for_run(
            run_id,
            organization_id=self._org,
            latest_only=True,
            limit=MAX_STATE_ROWS,
        )
        claim_rows = await self._claim_supports.list_claim_supports_for_run(
            run_id,
            organization_id=self._org,
            latest_per_claim=True,
            limit=MAX_STATE_ROWS,
        )
        artifacts_by_id = (
            await self._artifacts.get_artifacts_by_ids(
                [row.artifact_id for row in claim_rows],
                organization_id=self._org,
            )
            if claim_rows
            else {}
        )
        snapshot = await self._snapshots.get_by_run(run_id, organization_id=self._org)
        pinned_versions = snapshot.pinned_versions if snapshot is not None else None
        public_claims = public_claim_support_rows(
            claim_rows,
            artifacts_by_id,
            pinned_versions_by_run={run_id: pinned_versions},
        )
        rows = canonical[:size]
        registry = await asyncio.to_thread(cached_default_registry)
        states = evaluation_states(registry, canonical)
        delivery_state: EvaluationDeliveryState = (
            outbox_delivery_state
            if outbox_delivery_state is not None
            else ("completed" if canonical else "disabled")
        )
        return EvaluationCollection(
            items=[
                EvaluationView(
                    evaluation_id=row.evaluation_result_id,
                    run_id=row.run_id,
                    task_id=row.task_id,
                    artifact_id=row.artifact_id,
                    evaluator_id=row.evaluator_id,
                    evaluator_version=row.evaluator_version,
                    dimension=row.dimension,
                    status=row.status,
                    method="deterministic" if row.deterministic else "model-assisted",
                    score=row.score,
                    error_code=row.error_code,
                    rationale=row.rationale,
                    trigger=row.trigger,
                    completed_at=row.completed_at,
                )
                for row in rows
            ],
            truncated=len(canonical) > size,
            evaluator_states=[
                EvaluatorState(
                    evaluator_id=evaluator,
                    evaluator_version=version,
                    dimension=dimension,
                    status=status,
                )
                for (evaluator, version, dimension), status in states.items()
            ],
            claim_supports=[
                _claim_support_view(row, claim_id=effective_claim_id)
                for effective_claim_id, row in public_claims
            ],
            evaluation_delivery_state=delivery_state,
        )

    async def event_history(
        self, run_id: str, *, limit: int | None, cursor: str | None
    ) -> EventPage:
        await self._require_run(run_id)
        after = 0
        if cursor:
            try:
                position = RunEventCursor.decode(cursor)
            except ValueError as error:
                raise InvalidCursorError("cursor is not valid") from error
            if position.run_id != run_id:
                raise InvalidCursorError("cursor does not belong to this run")
            after = position.last_sequence
        size = _limit(limit)
        rows = await self._events.read_events_after(
            run_id, after_sequence=after, limit=size + 1, organization_id=self._org
        )
        page = rows[:size]
        last = page[-1].sequence if page else after
        return EventPage(
            items=[
                RunEventView(
                    event_id=row.event_id,
                    run_id=row.run_id,
                    sequence=row.sequence,
                    event_type=row.event_type,
                    version=row.event_type_version,
                    occurred_at=row.occurred_at,
                    payload=_public_payload(row.payload),
                )
                for row in page
            ],
            next_cursor=RunEventCursor(run_id=run_id, last_sequence=last).encode(),
            has_more=len(rows) > size,
        )

    async def latest_research_report(self, run_id: str) -> dict[str, Any] | None:
        """Read and digest-verify the latest persisted ``research_report`` artifact for a run."""
        run = await self._runs.get_run(run_id, organization_id=self._org)
        if run is None:
            return None
        snapshot = await self._snapshots.get_by_run(run_id, organization_id=self._org)
        pinned_versions = snapshot.pinned_versions if snapshot is not None else None
        artifacts = await self._artifacts.list_artifacts_for_run(
            run_id, organization_id=self._org
        )
        for artifact in reversed(artifacts):
            if artifact.kind != RESEARCH_REPORT_ARTIFACT_KIND:
                continue
            decoded = decode_research_report_artifact(
                artifact, pinned_versions=pinned_versions
            )
            if (
                not decoded.is_available
                or decoded.parsed is None
                or decoded.raw_bytes_len > MAX_INLINE_ARTIFACT_CONTENT_BYTES
            ):
                continue
            return {
                "run_id": artifact.run_id,
                "artifact_id": artifact.artifact_id,
                "content_sha256": artifact.content_sha256,
                "results": public_report_content(decoded.parsed),
            }
        return None

    async def latest_research_report_for_project(
        self,
        project_id: str,
        *,
        run_id: str | None = None,
        execution_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Read the latest persisted ``research_report`` artifact linked to a project."""
        candidates = list(
            await self._runs.find_latest_run_ids_for_project(
                project_id,
                organization_id=self._org,
                execution_id=execution_id,
            )
        )
        if run_id and run_id not in candidates:
            candidates.append(run_id)
        for candidate_run_id in candidates:
            report = await self.latest_research_report(candidate_run_id)
            if report is not None:
                return report
        return None

    async def provenance(self, run_id: str) -> dict[str, Any]:
        """Project a tenant-scoped run into a W3C PROV-JSON document."""
        release_snapshot = self._release_provenance_snapshot
        self._release_provenance_snapshot = False
        try:
            records = await load_run_provenance_records(
                self._session,
                run_id=run_id,
                organization_id=self._org,
            )
        finally:
            if release_snapshot and self._session.in_transaction():
                await await_uninterruptible(self._session.rollback())
        if records is None:
            raise RunNotFoundError(run_id)
        return await asyncio.to_thread(
            build_run_provenance,
            records,
            known_secret_values=configured_secret_values(),
        )


__all__ = [
    "DEFAULT_PAGE",
    "MAX_INLINE_ARTIFACT_CONTENT_BYTES",
    "MAX_PAGE",
    "MAX_STATE_ROWS",
    "RESEARCH_REPORT_ARTIFACT_KIND",
    "ArtifactView",
    "AttemptView",
    "ClaimSupportView",
    "Collection",
    "EvaluationCollection",
    "EvaluationDeliveryState",
    "EvaluationView",
    "EvaluatorState",
    "EventPage",
    "EventView",
    "InvalidCursorError",
    "ReportCitationHandleView",
    "ReportFindingView",
    "ReportUnresolvedRefView",
    "ResearchReportView",
    "ResolvedReportCitation",
    "RunCostSummaryView",
    "RunDetail",
    "RunEventView",
    "RunNotFoundError",
    "RunPage",
    "RunReadService",
    "RunSummary",
    "TaskView",
    "TerminalOutcomeCode",
    "match_claim_rows_to_public_inventory",
    "public_claim_support_rows",
    "public_execution_errors",
    "public_reason",
    "public_report_content",
    "public_report_text",
    "public_terminal_outcome_code",
    "public_verification_summary",
    "public_verifier_rounds",
    "resolve_run_citation_handle",
]
