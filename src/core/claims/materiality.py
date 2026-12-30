"""What counts as a material claim — the denominator Wave 7 divides by.

A release gate reads ``n(unsupported) / n(material claims)``. Both halves are
decisions, and only one of them is obviously so. This module is the other one,
written down rather than left implicit in whatever code happened to build the
list.

**Materiality is a deny-list, and that direction is the point.** A claim that
never enters the inventory is not evaluated, not counted, and not missed:
the gate reads a smaller denominator and a better ratio, and nothing anywhere
fails. An allow-list policy — *material iff it looks like a claim* — makes that
the normal outcome for every statement whose shape the policy did not
anticipate. So every segment of a deliverable artifact is material **unless**
it matches an enumerated exclusion, each exclusion is named, and the excluded
segments are kept in the inventory rather than dropped, so the denominator's
derivation can be audited instead of trusted.

**Two totality properties make "no statement was skipped" checkable:**

1. :func:`segment_source` covers the source exactly — the segments are
   contiguous, non-overlapping, and reassemble to the original string
   character for character. There is no gap for a statement to fall into.
2. :func:`build_inventory` gives every segment exactly one disposition:
   material, or excluded with a reason. There is no third outcome and no
   silent drop.

**An unclassified artifact kind raises.** Scoping materiality by artifact kind
is necessary — a source snapshot's prose is the *source's* claims, not ours —
but a kind nobody has classified must not default to "not deliverable". That
default yields an empty inventory, and an empty denominator is indistinguishable
downstream from a clean sheet: ``0/0`` fails no gate. A new artifact kind
therefore stops the pipeline until someone classifies it.

**What this module does not establish.** Whether a given exclusion is *correct*
is a policy-quality question, not a structural one. Excluding a real assertion
as a heading is still possible; what is not possible is excluding it invisibly.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, TypeGuard

from src.core.contracts.locators import canonical_span

__all__ = [
    "DELIVERABLE_ARTIFACT_KINDS",
    "MATERIALITY_POLICY_ID",
    "MATERIALITY_POLICY_VERSION",
    "MINIMUM_ASSERTION_WORDS",
    "NON_DELIVERABLE_ARTIFACT_KINDS",
    "STRUCTURED_FINDINGS_POLICY_ID",
    "STRUCTURED_FINDINGS_POLICY_VERSION",
    "ClaimExclusionReason",
    "ClaimInventory",
    "ExcludedSegment",
    "GroundedFindings",
    "MaterialClaim",
    "SourceSegment",
    "StructuredFinding",
    "UnclassifiedArtifactKindError",
    "build_inventory",
    "build_structured_finding_inventory",
    "extract_grounded_findings",
    "segment_source",
]

MATERIALITY_POLICY_ID: Final[str] = "material-claim"
"""Stable name for this policy, recorded wherever a denominator is reported."""

MATERIALITY_POLICY_VERSION: Final[str] = "1.0"
"""Bump on any change that can move a segment between material and excluded.

A gate number is only comparable across runs that used the same policy.
"""

STRUCTURED_FINDINGS_POLICY_ID: Final[str] = (
    "material-claim.grounded-literature-findings"
)
"""Opt-in policy for grounded ``worker-1`` canonical JSON literature reports."""

STRUCTURED_FINDINGS_POLICY_VERSION: Final[str] = "1.0"

MINIMUM_ASSERTION_WORDS: Final[int] = 4
"""Below this, a segment is a heading or a label rather than an assertion.

The floor is a real risk to the denominator — a terse assertion ("Latency
halved.") is excluded — and it is the one exclusion here that trades recall for
noise. It is kept because section headings otherwise dominate the denominator
of every report, and it is recorded as an exclusion rather than a drop so the
trade is visible in the inventory.
"""

DELIVERABLE_ARTIFACT_KINDS: Final[frozenset[str]] = frozenset(
    {
        "analysis",
        "answer",
        "comparative_analysis",
        "literature_review",
        "report",
        "research_report",
        "summary",
    }
)
"""Artifact kinds whose prose asserts something *this system* is claiming."""

NON_DELIVERABLE_ARTIFACT_KINDS: Final[frozenset[str]] = frozenset(
    {
        "plan",
        "prompt_log",
        "source_snapshot",
        "tool_output",
        "trace",
    }
)
"""Artifact kinds whose prose is input, intermediate state, or someone else's.

A source snapshot is the clearest case: its sentences are assertions by the
source, and holding this system to them would count every retrieved page's
claims against its own gate.
"""


class ClaimExclusionReason(StrEnum):
    """Why a segment of a deliverable artifact is not a material claim.

    Typed for the same reason :class:`AbsentEvidenceReason` is: the set of
    exclusions applied to a corpus is a number someone has to review, and prose
    reasons cannot be aggregated.
    """

    NOT_A_DELIVERABLE_ARTIFACT = "not_a_deliverable_artifact"
    """The artifact's kind is registered as not carrying our own claims."""

    NO_ALPHABETIC_CONTENT = "no_alphabetic_content"
    """Whitespace, punctuation, or rules — the separators segmentation keeps."""

    INTERROGATIVE = "interrogative"
    """A question asserts nothing, so there is nothing to support."""

    BELOW_MINIMUM_ASSERTION_LENGTH = "below_minimum_assertion_length"
    """Shorter than :data:`MINIMUM_ASSERTION_WORDS`; a heading or a label."""

    NON_CLAIM_METADATA = "non_claim_metadata"
    """Structured report syntax or non-finding metadata outside claim spans."""


class UnclassifiedArtifactKindError(ValueError):
    """An artifact kind belongs to neither registered set.

    Deliberately not a silent "not deliverable": that produces an empty
    denominator, and an empty denominator passes every gate.
    """


@dataclass(frozen=True, slots=True)
class SourceSegment:
    """One contiguous piece of an artifact's text, with its char offsets.

    ``text`` is the verbatim slice including the whitespace that follows it, so
    the segments of a source concatenate back to that source exactly.
    """

    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class MaterialClaim:
    """One claim that counts toward the denominator.

    ``claim_id`` is the claim's canonical span within the artifact, spelled in
    the frozen locator grammar. That makes the id deterministic and stable
    across re-evaluations of the same artifact without a registry to consult —
    re-running the policy over the same bytes yields the same ids, which is what
    lets an append-only claim-support history line up.
    """

    claim_id: str
    text: str
    span: tuple[int, int]


@dataclass(frozen=True, slots=True)
class ExcludedSegment:
    """One segment the policy kept out of the denominator, and why."""

    span: tuple[int, int]
    text: str
    reason: ClaimExclusionReason


@dataclass(frozen=True, slots=True)
class ClaimInventory:
    """The frozen denominator for one artifact.

    ``source_sha256`` binds the inventory to the exact text it segmented, so a
    denominator can be checked against the artifact it claims to describe
    rather than assumed to match.
    """

    artifact_id: str
    artifact_kind: str
    source_sha256: str
    policy_id: str
    policy_version: str
    claims: tuple[MaterialClaim, ...]
    exclusions: tuple[ExcludedSegment, ...]

    def __post_init__(self) -> None:
        claim_ids = [claim.claim_id for claim in self.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError(
                f"claim ids must be unique within artifact {self.artifact_id!r}"
            )

    @property
    def material_claim_count(self) -> int:
        """The gate's denominator."""

        return len(self.claims)


_BOUNDARY = re.compile(r"(?<=[.!?])[ \t]+|\n+")


def segment_source(source: str) -> tuple[SourceSegment, ...]:
    """Split ``source`` into contiguous, non-overlapping, total segments.

    The separator that ends a segment is kept *on* that segment rather than
    discarded, which is what makes reassembly exact. A splitter that dropped
    whitespace would still look correct on every readable sample while leaving
    no way to prove nothing fell between two segments.
    """

    segments: list[SourceSegment] = []
    cursor = 0
    for match in _BOUNDARY.finditer(source):
        end = match.end()
        if end <= cursor:
            continue
        segments.append(SourceSegment(text=source[cursor:end], start=cursor, end=end))
        cursor = end
    if cursor < len(source):
        segments.append(
            SourceSegment(text=source[cursor:], start=cursor, end=len(source))
        )
    return tuple(segments)


def build_inventory(
    *, artifact_id: str, artifact_kind: str, source: str
) -> ClaimInventory:
    """Derive the material-claim denominator for one artifact.

    Args:
        artifact_id: The artifact whose text this is.
        artifact_kind: Must be registered in exactly one of
            :data:`DELIVERABLE_ARTIFACT_KINDS` or
            :data:`NON_DELIVERABLE_ARTIFACT_KINDS`.
        source: The artifact's text, verbatim.

    Returns:
        Every segment of ``source``, partitioned into material claims and
        named exclusions. The two together account for the whole source.

    Raises:
        UnclassifiedArtifactKindError: ``artifact_kind`` is registered in
            neither set, so whether its statements are material is unknown.
    """

    deliverable = _is_deliverable(artifact_kind)

    claims: list[MaterialClaim] = []
    exclusions: list[ExcludedSegment] = []
    for segment in segment_source(source):
        text, span = _tighten(segment)
        reason = _exclusion_for(text, deliverable=deliverable)
        if reason is not None:
            exclusions.append(ExcludedSegment(span=span, text=text, reason=reason))
            continue
        claims.append(
            MaterialClaim(
                claim_id=canonical_span("char", span[0], span[1]),
                text=text,
                span=span,
            )
        )

    return ClaimInventory(
        artifact_id=artifact_id,
        artifact_kind=artifact_kind,
        source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
        policy_id=MATERIALITY_POLICY_ID,
        policy_version=MATERIALITY_POLICY_VERSION,
        claims=tuple(claims),
        exclusions=tuple(exclusions),
    )


def _is_deliverable(artifact_kind: str) -> bool:
    if artifact_kind in DELIVERABLE_ARTIFACT_KINDS:
        return True
    if artifact_kind in NON_DELIVERABLE_ARTIFACT_KINDS:
        return False
    raise UnclassifiedArtifactKindError(
        f"artifact kind {artifact_kind!r} is registered as neither deliverable "
        f"nor non-deliverable; classify it rather than letting it contribute "
        f"an empty claim denominator"
    )


def _tighten(segment: SourceSegment) -> tuple[str, tuple[int, int]]:
    """Return the segment's content without its surrounding whitespace.

    The offsets move with the text so a claim id spans what the claim says, not
    the blank line after it.
    """

    lead = len(segment.text) - len(segment.text.lstrip())
    trail = len(segment.text) - len(segment.text.rstrip())
    return (
        segment.text.strip(),
        (segment.start + lead, segment.end - trail),
    )


def _exclusion_for(text: str, *, deliverable: bool) -> ClaimExclusionReason | None:
    if not deliverable:
        return ClaimExclusionReason.NOT_A_DELIVERABLE_ARTIFACT
    if not any(character.isalpha() for character in text):
        return ClaimExclusionReason.NO_ALPHABETIC_CONTENT
    if text.endswith("?"):
        return ClaimExclusionReason.INTERROGATIVE
    if len(text.split()) < MINIMUM_ASSERTION_WORDS:
        return ClaimExclusionReason.BELOW_MINIMUM_ASSERTION_LENGTH
    return None


_JSON_WS = re.compile(r"[ \t\n\r]*")
_JSON_DECODER = json.JSONDecoder()
_RESEARCH_REPORT_KIND: Final[str] = "research_report"


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _parse_unique_json(source: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(source, object_pairs_hook=_no_duplicate_keys)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_nonempty_str_list(value: Any, *, unique: bool = False) -> TypeGuard[list[str]]:
    if not isinstance(value, list) or not value:
        return False
    if not all(isinstance(item, str) and bool(item.strip()) for item in value):
        return False
    return not unique or len(value) == len(set(value))


def _valid_finding_source(finding: str, entry: Any) -> bool:
    if not isinstance(entry, dict) or entry.get("finding") != finding:
        return False
    refs = entry.get("refs")
    eids = entry.get("evidence_ids")
    if not _is_nonempty_str_list(refs, unique=True):
        return False
    if not _is_nonempty_str_list(eids, unique=True):
        return False
    return set(refs) <= set(eids)


def _valid_ungrounded_findings(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, dict) and isinstance(item.get("finding"), str)
        for item in value
    )


def _extract_full_text_evidence_pairs(
    value: Any, recorded_search_ids: frozenset[str]
) -> tuple[tuple[str, str], ...] | None:
    if not isinstance(value, list):
        return None
    pairs: list[tuple[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            return None
        ref = item.get("ref")
        search_eid = item.get("search_evidence_id")
        status = item.get("status")
        if not all(
            isinstance(field, str) and bool(field.strip())
            for field in (ref, search_eid, status)
        ):
            return None
        evidence_id = item.get("evidence_id")
        if status == "acquired":
            if (
                search_eid not in recorded_search_ids
                or not isinstance(evidence_id, str)
                or not evidence_id.strip()
            ):
                return None
            pairs.append((evidence_id, search_eid))
        elif evidence_id is not None:
            return None
    return tuple(pairs)


def _is_grounded_worker_report(parsed: dict[str, Any]) -> bool:
    if set(parsed) - {"verification"} != {"worker-1"}:
        return False
    worker = parsed.get("worker-1")
    if not isinstance(worker, dict):
        return False
    source_evidence = worker.get("source_evidence")
    key_findings = worker.get("key_findings")
    finding_sources = worker.get("finding_sources")
    if not (
        worker.get("analysis_status") == "grounded"
        and worker.get("evidence_status") == "recorded"
        and isinstance(source_evidence, dict)
        and _is_nonempty_str_list(source_evidence.get("recorded"))
    ):
        return False
    recorded_search_ids = frozenset(source_evidence["recorded"])
    return (
        _is_nonempty_str_list(key_findings)
        and isinstance(finding_sources, list)
        and len(finding_sources) == len(key_findings)
        and all(
            _valid_finding_source(kf, fs)
            for kf, fs in zip(key_findings, finding_sources, strict=True)
        )
        and (
            "ungrounded_findings" not in worker
            or _valid_ungrounded_findings(worker["ungrounded_findings"])
        )
        and (
            "full_text" not in worker
            or _extract_full_text_evidence_pairs(
                worker["full_text"], recorded_search_ids
            )
            is not None
        )
    )


def _skip_ws(source: str, idx: int) -> int:
    match = _JSON_WS.match(source, idx)
    return match.end() if match is not None else idx


def _scan_object_value_spans(source: str, obj_start: int) -> dict[str, tuple[int, int]]:
    spans: dict[str, tuple[int, int]] = {}
    idx = _skip_ws(source, obj_start + 1)
    if source[idx] == "}":
        return spans
    while True:
        key, idx = _JSON_DECODER.raw_decode(source, idx)
        idx = _skip_ws(source, idx)
        val_start = _skip_ws(source, idx + 1)
        _, val_end = _JSON_DECODER.raw_decode(source, val_start)
        spans[key] = (val_start, val_end)
        idx = _skip_ws(source, val_end)
        if source[idx] == "}":
            return spans
        idx = _skip_ws(source, idx + 1)


def _scan_array_item_spans(source: str, arr_start: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    idx = _skip_ws(source, arr_start + 1)
    if source[idx] == "]":
        return spans
    while True:
        item_start = idx
        _, item_end = _JSON_DECODER.raw_decode(source, item_start)
        spans.append((item_start, item_end))
        idx = _skip_ws(source, item_end)
        if source[idx] == "]":
            return spans
        idx = _skip_ws(source, idx + 1)


@dataclass(frozen=True, slots=True)
class StructuredFinding:
    """One grounded or ungrounded finding located inside canonical JSON."""

    span: tuple[int, int]
    raw_text: str
    prose_text: str
    evidence_ids: tuple[str, ...] | None


@dataclass(frozen=True, slots=True)
class GroundedFindings:
    """Validated ``worker-1`` findings and recorded evidence ids from JSON."""

    findings: tuple[StructuredFinding, ...]
    recorded_evidence_ids: frozenset[str]
    full_text_search_pairs: tuple[tuple[str, str], ...] = ()


def _tighten_span(
    source: str, raw_start: int, raw_end: int
) -> tuple[tuple[int, int], str]:
    raw_slice = source[raw_start:raw_end]
    lead = len(raw_slice) - len(raw_slice.lstrip())
    trail = len(raw_slice) - len(raw_slice.rstrip())
    start, end = raw_start + lead, raw_end - trail
    return (start, end), source[start:end]


def extract_grounded_findings(source: str) -> GroundedFindings | None:
    """Extract validated ``worker-1`` finding spans, decoded prose, and evidence refs."""
    parsed = _parse_unique_json(source)
    if parsed is None or not _is_grounded_worker_report(parsed):
        return None
    worker = parsed["worker-1"]
    root_spans = _scan_object_value_spans(source, _skip_ws(source, 0))
    worker_spans = _scan_object_value_spans(source, root_spans["worker-1"][0])
    kf_spans = _scan_array_item_spans(source, worker_spans["key_findings"][0])
    findings: list[StructuredFinding] = []
    for (item_s, item_e), kf_prose, fs in zip(
        kf_spans, worker["key_findings"], worker["finding_sources"], strict=True
    ):
        span, raw_text = _tighten_span(source, item_s + 1, item_e - 1)
        findings.append(
            StructuredFinding(
                span=span,
                raw_text=raw_text,
                prose_text=kf_prose.strip(),
                evidence_ids=tuple(fs["evidence_ids"]),
            )
        )
    if "ungrounded_findings" in worker_spans:
        ug_spans = _scan_array_item_spans(
            source, worker_spans["ungrounded_findings"][0]
        )
        for (entry_s, _), ug in zip(
            ug_spans, worker["ungrounded_findings"], strict=True
        ):
            entry_spans = _scan_object_value_spans(source, entry_s)
            f_start, f_end = entry_spans["finding"]
            if f_end - f_start > 2 and source[f_start + 1 : f_end - 1].strip():
                span, raw_text = _tighten_span(source, f_start + 1, f_end - 1)
                findings.append(
                    StructuredFinding(
                        span=span,
                        raw_text=raw_text,
                        prose_text=ug["finding"].strip(),
                        evidence_ids=None,
                    )
                )
    findings.sort(key=lambda item: item.span[0])
    recorded = frozenset(worker["source_evidence"]["recorded"])
    full_text_pairs = (
        _extract_full_text_evidence_pairs(worker["full_text"], recorded) or ()
        if "full_text" in worker
        else ()
    )
    return GroundedFindings(
        findings=tuple(findings),
        recorded_evidence_ids=recorded | frozenset(ft for ft, _ in full_text_pairs),
        full_text_search_pairs=full_text_pairs,
    )


def build_structured_finding_inventory(
    *, artifact_id: str, artifact_kind: str, source: str
) -> ClaimInventory:
    """Opt-in versioned materiality policy for grounded ``worker-1`` JSON reports.

    Falls back to :func:`build_inventory` for non-matching shapes, non-report
    kinds, malformed or ambiguous JSON, or non-deliverable artifacts so legacy
    and fixture callers remain unchanged.
    """
    deliverable = _is_deliverable(artifact_kind)
    if not deliverable or artifact_kind != _RESEARCH_REPORT_KIND:
        return build_inventory(
            artifact_id=artifact_id, artifact_kind=artifact_kind, source=source
        )
    extracted = extract_grounded_findings(source)
    if extracted is None:
        return build_inventory(
            artifact_id=artifact_id, artifact_kind=artifact_kind, source=source
        )

    claims: list[MaterialClaim] = []
    exclusions: list[ExcludedSegment] = []
    cursor = 0
    for finding in extracted.findings:
        start, end = finding.span
        if start > cursor:
            exclusions.append(
                ExcludedSegment(
                    span=(cursor, start),
                    text=source[cursor:start],
                    reason=ClaimExclusionReason.NON_CLAIM_METADATA,
                )
            )
        reason = _exclusion_for(finding.prose_text, deliverable=True)
        if reason is not None:
            exclusions.append(
                ExcludedSegment(span=(start, end), text=finding.raw_text, reason=reason)
            )
        else:
            claims.append(
                MaterialClaim(
                    claim_id=canonical_span("char", start, end),
                    text=finding.raw_text,
                    span=(start, end),
                )
            )
        cursor = end

    if cursor < len(source):
        exclusions.append(
            ExcludedSegment(
                span=(cursor, len(source)),
                text=source[cursor:],
                reason=ClaimExclusionReason.NON_CLAIM_METADATA,
            )
        )

    return ClaimInventory(
        artifact_id=artifact_id,
        artifact_kind=artifact_kind,
        source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
        policy_id=STRUCTURED_FINDINGS_POLICY_ID,
        policy_version=STRUCTURED_FINDINGS_POLICY_VERSION,
        claims=tuple(claims),
        exclusions=tuple(exclusions),
    )
