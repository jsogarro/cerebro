"""Versioned v2 research report and single material-claim inventory.

Turns a single-worker v2 canonical JSON report artifact into one deterministic
prose projection, one ``ClaimInventory`` (via :mod:`src.core.claims.materiality`
unchanged), and position-linked findings with validated passage descriptors.

Two invariants hold by construction:

1. **Zero metadata claims.** Display prose is generated solely from accepted
   finding texts in worker order; metadata fields (gaps, quality assessment,
   verification summaries, ungrounded findings, retrieved abstracts) never enter
   the prose or the claim inventory.
2. **No span conflation.** Finding and claim spans are 0-based character ranges
   in ``display_text`` (:class:`ProseCharSpan`). Snapshot passage locators stay
   typed as :class:`PassageDescriptor` values validated against the frozen
   locator grammar (``bytes``, ``char``, or ``line``) with no duplicated
   excerpt bodies.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Final, Literal

from src.core.claims.materiality import (
    MATERIALITY_POLICY_ID,
    MATERIALITY_POLICY_VERSION,
    ClaimInventory,
    ExcludedSegment,
    MaterialClaim,
    build_inventory,
)
from src.core.contracts.locators import (
    CanonicalSpan,
    InvalidLocatorError,
    Locator,
    canonical_span,
    parse_locator,
)

__all__ = [
    "FINDING_SEPARATOR",
    "INVENTORY_VERSION_METADATA_KEY",
    "REPORT_ARTIFACT_KIND",
    "REPORT_CONTENT_METADATA_KEY",
    "REPORT_INVENTORY_VERSION",
    "REPORT_VERSION_METADATA_KEY",
    "RESEARCH_REPORT_V2_VERSION",
    "SUPPORTED_INVENTORY_VERSIONS",
    "SUPPORTED_REPORT_VERSIONS",
    "ClaimSpanAlignmentError",
    "DecodedResearchReport",
    "MalformedResearchReportError",
    "PassageDescriptor",
    "ProseCharSpan",
    "ReportFinding",
    "ResearchReportError",
    "ResearchReportV2",
    "UnresolvedRefDescriptor",
    "UnsupportedReportVersionError",
    "build_citation_handle",
    "build_worker_report_findings",
    "canonical_json",
    "decode_research_report_artifact",
    "extract_pinned_report_version",
    "format_finding_id",
    "link_claims_to_findings",
    "match_v2_claim_rows",
    "parse_research_report",
    "resolve_citation_handle",
    "stamp_v2_report_payload",
]

RESEARCH_REPORT_V2_VERSION: Final[str] = "v2"
SUPPORTED_REPORT_VERSIONS: Final[frozenset[str]] = frozenset(
    {RESEARCH_REPORT_V2_VERSION}
)
REPORT_INVENTORY_VERSION: Final[str] = (
    f"{MATERIALITY_POLICY_ID}:{MATERIALITY_POLICY_VERSION}"
)
SUPPORTED_INVENTORY_VERSIONS: Final[frozenset[str]] = frozenset(
    {REPORT_INVENTORY_VERSION}
)
REPORT_ARTIFACT_KIND: Final[str] = "research_report"
REPORT_CONTENT_METADATA_KEY: Final[str] = "content"
REPORT_VERSION_METADATA_KEY: Final[str] = "report_version"
INVENTORY_VERSION_METADATA_KEY: Final[str] = "inventory_version"
_REPORT_VERSION_PIN_COMPONENT_ID: Final[str] = "research-report:version"
FINDING_SEPARATOR: Final[str] = "\n\n"

_FORBIDDEN_EXCERPT_KEYS: Final[frozenset[str]] = frozenset(
    {"body", "content", "excerpt", "excerpt_text", "raw_text", "snippet", "text"}
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")


class ResearchReportError(ValueError):
    """Base error for invalid or unsupported v2 research report payloads."""


class UnsupportedReportVersionError(ResearchReportError):
    """The report carries no supported v2 version discriminator."""


class MalformedResearchReportError(ResearchReportError):
    """The report payload violates the v2 schema or digest contract."""


class ClaimSpanAlignmentError(ResearchReportError):
    """A claim span crosses a finding boundary, matches multiple findings, or is orphaned."""


def canonical_json(value: Any) -> str:
    """Serialize ``value`` deterministically as UTF-8 canonical JSON."""
    try:
        serialized = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        serialized.encode("utf-8")
    except (OverflowError, RecursionError, TypeError, UnicodeError, ValueError) as exc:
        raise MalformedResearchReportError(
            "research report value cannot be serialized as canonical JSON"
        ) from exc
    else:
        return serialized


def format_finding_id(artifact_id: str, ordinal: int) -> str:
    """Build the deterministic identifier for one finding within an artifact."""
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        raise MalformedResearchReportError("artifact_id must be a non-empty string")
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise MalformedResearchReportError(
            f"finding ordinal must be a non-negative integer, got {ordinal!r}"
        )
    return f"{artifact_id}#finding:{ordinal}"


def _require_non_empty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MalformedResearchReportError(f"{field_name} must be a non-empty string")
    return value


def _optional_non_empty_str(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise MalformedResearchReportError(
            f"{field_name} must be a non-empty string or None"
        )
    return value


def _require_positive_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MalformedResearchReportError(
            f"{field_name} must be a positive integer, got {value!r}"
        )
    return value


def _optional_positive_int(value: Any, *, field_name: str) -> int | None:
    if value is None:
        return None
    return _require_positive_int(value, field_name=field_name)


def _require_str_tuple(value: Any, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise MalformedResearchReportError(f"{field_name} must be a list of strings")
    return tuple(
        _require_non_empty_str(item, field_name=f"{field_name}[]") for item in value
    )


@dataclass(frozen=True, slots=True)
class ProseCharSpan:
    """Half-open 0-based character range within ``ResearchReportV2.display_text``."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.start, bool)
            or isinstance(self.end, bool)
            or not isinstance(self.start, int)
            or not isinstance(self.end, int)
            or self.start < 0
            or self.end <= self.start
        ):
            raise MalformedResearchReportError(
                f"invalid prose char span: ({self.start!r}, {self.end!r})"
            )

    @property
    def unit(self) -> str:
        return "char"

    def as_canonical_span(self) -> str:
        return canonical_span("char", self.start, self.end)

    def contains(self, span: tuple[int, int]) -> bool:
        return self.start <= span[0] and span[1] <= self.end

    def overlaps(self, span: tuple[int, int]) -> bool:
        return max(self.start, span[0]) < min(self.end, span[1])


@dataclass(frozen=True, slots=True)
class PassageDescriptor:
    """Validated pointer to one displayed source passage, without excerpt body."""

    token: str
    source_index: int
    passage_index: int
    source_ref: str
    evidence_id: str | None = None
    snapshot_id: str | None = None
    locator: str | None = None
    excerpt_sha256: str | None = None
    is_upload: bool = False
    document_id: str | None = None
    page: int | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.token, field_name="passage.token")
        _require_positive_int(self.source_index, field_name="passage.source_index")
        _require_positive_int(self.passage_index, field_name="passage.passage_index")
        _require_non_empty_str(self.source_ref, field_name="passage.source_ref")
        _optional_non_empty_str(self.evidence_id, field_name="passage.evidence_id")
        _optional_non_empty_str(self.snapshot_id, field_name="passage.snapshot_id")
        _optional_non_empty_str(self.document_id, field_name="passage.document_id")
        _optional_positive_int(self.page, field_name="passage.page")
        if not isinstance(self.is_upload, bool):
            raise MalformedResearchReportError("passage.is_upload must be a bool")
        if self.locator is not None:
            if not isinstance(self.locator, str):
                raise MalformedResearchReportError("passage.locator must be a string")
            try:
                parse_locator(self.locator)
            except InvalidLocatorError as exc:
                raise MalformedResearchReportError(
                    f"invalid passage locator {self.locator!r}: {exc}"
                ) from exc
        if self.excerpt_sha256 is not None and (
            not isinstance(self.excerpt_sha256, str)
            or not _SHA256_RE.fullmatch(self.excerpt_sha256)
        ):
            raise MalformedResearchReportError(
                f"invalid passage excerpt_sha256: {self.excerpt_sha256!r}"
            )

    @property
    def parsed_locator(self) -> Locator | None:
        if self.locator is None:
            return None
        return parse_locator(self.locator)

    @property
    def locator_span(self) -> CanonicalSpan | None:
        parsed = self.parsed_locator
        return parsed.canonical if parsed is not None else None

    @property
    def locator_unit(self) -> str | None:
        span = self.locator_span
        return span.scheme if span is not None else None

    @property
    def has_resolvable_locator(self) -> bool:
        return (
            self.locator is not None
            and self.snapshot_id is not None
            and self.excerpt_sha256 is not None
        )

    @classmethod
    def from_dict(cls, raw: Any) -> PassageDescriptor:
        if not isinstance(raw, Mapping):
            raise MalformedResearchReportError(
                "passage descriptor must be a JSON object"
            )
        forbidden = _FORBIDDEN_EXCERPT_KEYS.intersection(raw.keys())
        if forbidden:
            raise MalformedResearchReportError(
                f"passage descriptor must not store duplicated excerpt body keys: {sorted(forbidden)}"
            )
        return cls(
            token=_require_non_empty_str(raw.get("token"), field_name="passage.token"),
            source_index=_require_positive_int(
                raw.get("source_index"), field_name="passage.source_index"
            ),
            passage_index=_require_positive_int(
                raw.get("passage_index"), field_name="passage.passage_index"
            ),
            source_ref=_require_non_empty_str(
                raw.get("source_ref"), field_name="passage.source_ref"
            ),
            evidence_id=_optional_non_empty_str(
                raw.get("evidence_id"), field_name="passage.evidence_id"
            ),
            snapshot_id=_optional_non_empty_str(
                raw.get("snapshot_id"), field_name="passage.snapshot_id"
            ),
            locator=_optional_non_empty_str(
                raw.get("locator"), field_name="passage.locator"
            ),
            excerpt_sha256=_optional_non_empty_str(
                raw.get("excerpt_sha256"), field_name="passage.excerpt_sha256"
            ),
            is_upload=raw.get("is_upload", False),
            document_id=_optional_non_empty_str(
                raw.get("document_id"), field_name="passage.document_id"
            ),
            page=_optional_positive_int(raw.get("page"), field_name="passage.page"),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class UnresolvedRefDescriptor:
    """One ref on a finding that could not be bound unambiguously."""

    ref: str
    reason: str
    candidate_tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.ref, field_name="unresolved_ref.ref")
        _require_non_empty_str(self.reason, field_name="unresolved_ref.reason")
        for tok in self.candidate_tokens:
            _require_non_empty_str(tok, field_name="unresolved_ref.candidate_tokens[]")

    @classmethod
    def from_dict(cls, raw: Any) -> UnresolvedRefDescriptor:
        if not isinstance(raw, Mapping):
            raise MalformedResearchReportError("unresolved_ref must be a JSON object")
        return cls(
            ref=_require_non_empty_str(raw.get("ref"), field_name="unresolved_ref.ref"),
            reason=_require_non_empty_str(
                raw.get("reason"), field_name="unresolved_ref.reason"
            ),
            candidate_tokens=_require_str_tuple(
                raw.get("candidate_tokens", ()),
                field_name="unresolved_ref.candidate_tokens",
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "reason": self.reason,
            "candidate_tokens": list(self.candidate_tokens),
        }


@dataclass(frozen=True, slots=True)
class ReportFinding:
    """One accepted finding positioned in ``display_text`` with linked claims."""

    artifact_id: str
    ordinal: int
    finding_id: str
    text: str
    prose_span: ProseCharSpan
    refs: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    passage_tokens: tuple[str, ...]
    passage_bindings: tuple[PassageDescriptor, ...]
    unresolved_refs: tuple[UnresolvedRefDescriptor, ...]
    claims: tuple[MaterialClaim, ...] = ()
    exclusions: tuple[ExcludedSegment, ...] = ()


@dataclass(frozen=True, slots=True)
class ResearchReportV2:
    """Parsed v2 research report with single display prose and claim inventory."""

    artifact_id: str
    report_version: str
    worker_id: str | None
    raw_artifact_sha256: str
    prose_sha256: str
    display_text: str
    findings: tuple[ReportFinding, ...]
    inventory: ClaimInventory
    _finding_by_claim_id: Mapping[str, ReportFinding] = field(
        init=False, repr=False, compare=False
    )
    _finding_by_id: Mapping[str, ReportFinding] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        by_claim: dict[str, ReportFinding] = {}
        by_id: dict[str, ReportFinding] = {}
        for finding in self.findings:
            by_id[finding.finding_id] = finding
            for claim in finding.claims:
                by_claim[claim.claim_id] = finding
        object.__setattr__(self, "_finding_by_claim_id", by_claim)
        object.__setattr__(self, "_finding_by_id", by_id)

    def finding_for_claim(self, claim_id: str) -> ReportFinding:
        """Return the unique finding containing ``claim_id``."""
        return self._finding_by_claim_id[claim_id]

    def finding_by_id(self, finding_id: str) -> ReportFinding:
        """Return the finding identified by ``finding_id``."""
        return self._finding_by_id[finding_id]


def _validate_finding_bindings(
    *,
    refs: tuple[str, ...],
    evidence_ids: tuple[str, ...],
    passage_tokens: tuple[str, ...],
    passage_bindings: tuple[PassageDescriptor, ...],
    field_prefix: str,
) -> None:
    binding_tokens = tuple(binding.token for binding in passage_bindings)
    if len(set(binding_tokens)) != len(binding_tokens):
        raise MalformedResearchReportError(
            f"{field_prefix}.passage_bindings contains duplicate passage tokens"
        )
    if passage_tokens != binding_tokens:
        raise MalformedResearchReportError(
            f"{field_prefix}.passage_tokens {list(passage_tokens)!r} must match "
            f"passage_bindings tokens {list(binding_tokens)!r}"
        )
    expected_refs = tuple(
        dict.fromkeys(binding.source_ref for binding in passage_bindings)
    )
    if refs != expected_refs:
        raise MalformedResearchReportError(
            f"{field_prefix}.refs {list(refs)!r} must match "
            f"passage_bindings source_refs {list(expected_refs)!r}"
        )
    expected_evidence_ids = tuple(
        dict.fromkeys(
            binding.evidence_id
            for binding in passage_bindings
            if binding.evidence_id is not None
        )
    )
    if evidence_ids != expected_evidence_ids:
        raise MalformedResearchReportError(
            f"{field_prefix}.evidence_ids {list(evidence_ids)!r} must match "
            f"passage_bindings evidence_ids {list(expected_evidence_ids)!r}"
        )


def _validate_global_token_bindings(
    passage_bindings: Sequence[PassageDescriptor],
    *,
    seen_tokens: dict[str, PassageDescriptor],
    field_prefix: str,
) -> None:
    for binding in passage_bindings:
        existing = seen_tokens.get(binding.token)
        if existing is None:
            seen_tokens[binding.token] = binding
        elif existing != binding:
            raise MalformedResearchReportError(
                f"{field_prefix}.passage_bindings redefines passage token "
                f"{binding.token!r} with conflicting binding metadata"
            )


def build_worker_report_findings(
    finding_sources: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build the versioned, typed ``report_findings`` list for worker output.

    Called at the single-worker v2 output seam before canonical serialization.
    Preserves worker order and stores only validated passage descriptors.
    """
    if not isinstance(finding_sources, Sequence) or isinstance(
        finding_sources, str | bytes
    ):
        raise MalformedResearchReportError("finding_sources must be a sequence")
    entries: list[dict[str, Any]] = []
    seen_tokens: dict[str, PassageDescriptor] = {}
    for ordinal, raw in enumerate(finding_sources):
        if not isinstance(raw, Mapping):
            raise MalformedResearchReportError(
                f"finding_sources[{ordinal}] must be a mapping"
            )
        text = _require_non_empty_str(
            raw.get("finding"), field_name=f"finding_sources[{ordinal}].finding"
        )
        refs = _require_str_tuple(
            raw.get("refs", ()), field_name=f"finding_sources[{ordinal}].refs"
        )
        evidence_ids = _require_str_tuple(
            raw.get("evidence_ids", ()),
            field_name=f"finding_sources[{ordinal}].evidence_ids",
        )
        passage_tokens = _require_str_tuple(
            raw.get("passage_tokens", ()),
            field_name=f"finding_sources[{ordinal}].passage_tokens",
        )
        raw_bindings = raw.get("passage_bindings", ())
        if not isinstance(raw_bindings, list | tuple):
            raise MalformedResearchReportError(
                f"finding_sources[{ordinal}].passage_bindings must be a list"
            )
        binding_objs = tuple(PassageDescriptor.from_dict(item) for item in raw_bindings)
        _validate_finding_bindings(
            refs=refs,
            evidence_ids=evidence_ids,
            passage_tokens=passage_tokens,
            passage_bindings=binding_objs,
            field_prefix=f"finding_sources[{ordinal}]",
        )
        _validate_global_token_bindings(
            binding_objs,
            seen_tokens=seen_tokens,
            field_prefix=f"finding_sources[{ordinal}]",
        )
        bindings = [item.as_dict() for item in binding_objs]
        raw_unresolved = raw.get("unresolved_refs", ())
        if not isinstance(raw_unresolved, list | tuple):
            raise MalformedResearchReportError(
                f"finding_sources[{ordinal}].unresolved_refs must be a list"
            )
        unresolved = [
            UnresolvedRefDescriptor.from_dict(item).as_dict() for item in raw_unresolved
        ]
        entries.append(
            {
                "ordinal": ordinal,
                "text": text,
                "refs": list(refs),
                "evidence_ids": list(evidence_ids),
                "passage_tokens": list(passage_tokens),
                "passage_bindings": bindings,
                "unresolved_refs": unresolved,
            }
        )
    return entries


def link_claims_to_findings(
    findings: Sequence[ReportFinding],
    inventory: ClaimInventory,
) -> tuple[tuple[ReportFinding, ...], dict[str, ReportFinding]]:
    """Link each inventory claim and exclusion to its uniquely containing finding.

    Rejects any span that crosses a finding boundary, matches multiple findings,
    or falls outside every finding.
    """
    claims_by_ordinal: dict[int, list[MaterialClaim]] = {
        f.ordinal: [] for f in findings
    }
    exclusions_by_ordinal: dict[int, list[ExcludedSegment]] = {
        f.ordinal: [] for f in findings
    }

    for claim in inventory.claims:
        owner = _resolve_unique_owner(
            findings, span=claim.span, label=f"claim {claim.claim_id!r}"
        )
        claims_by_ordinal[owner.ordinal].append(claim)

    for exclusion in inventory.exclusions:
        if exclusion.span[0] >= exclusion.span[1]:
            continue
        owner = _resolve_unique_owner(
            findings,
            span=exclusion.span,
            label=f"excluded segment {exclusion.span}",
        )
        exclusions_by_ordinal[owner.ordinal].append(exclusion)

    linked_findings = tuple(
        replace(
            finding,
            claims=tuple(claims_by_ordinal[finding.ordinal]),
            exclusions=tuple(exclusions_by_ordinal[finding.ordinal]),
        )
        for finding in findings
    )
    claim_map: dict[str, ReportFinding] = {}
    for finding in linked_findings:
        for claim in finding.claims:
            claim_map[claim.claim_id] = finding
    return linked_findings, claim_map


def _resolve_unique_owner(
    findings: Sequence[ReportFinding],
    *,
    span: tuple[int, int],
    label: str,
) -> ReportFinding:
    containing: list[ReportFinding] = []
    for finding in findings:
        if finding.prose_span.contains(span):
            containing.append(finding)
        elif finding.prose_span.overlaps(span):
            raise ClaimSpanAlignmentError(
                f"{label} with span {span} crosses finding {finding.finding_id!r} "
                f"boundary ({finding.prose_span.start}, {finding.prose_span.end})"
            )
    if len(containing) > 1:
        ids = [f.finding_id for f in containing]
        raise ClaimSpanAlignmentError(
            f"{label} with span {span} has ambiguous finding containment: {ids}"
        )
    if not containing:
        raise ClaimSpanAlignmentError(
            f"{label} with span {span} is not contained in any finding"
        )
    return containing[0]


def _extract_worker_payload(
    parsed: Mapping[str, Any],
) -> tuple[str | None, Mapping[str, Any]]:
    if "report_version" in parsed:
        _validate_report_version(parsed["report_version"])
        return None, parsed

    matches: list[tuple[str, Mapping[str, Any]]] = []
    for key, value in parsed.items():
        if isinstance(value, Mapping) and "report_version" in value:
            _validate_report_version(value["report_version"])
            matches.append((key, value))

    if not matches:
        raise UnsupportedReportVersionError(
            "report payload does not declare a supported report_version"
        )
    if len(matches) > 1:
        raise MalformedResearchReportError(
            f"v2 research report requires a single worker payload, found {[k for k, _ in matches]}"
        )
    return matches[0]


def _validate_report_version(version: Any) -> str:
    if not isinstance(version, str):
        raise MalformedResearchReportError(
            f"report_version must be a string, got {type(version).__name__}"
        )
    if version not in SUPPORTED_REPORT_VERSIONS:
        raise UnsupportedReportVersionError(
            f"unsupported research report version: {version!r}"
        )
    return version


def _parse_finding_entry(
    item: Any,
    *,
    artifact_id: str,
    expected_ordinal: int,
    start: int,
) -> tuple[ReportFinding, str, int]:
    if not isinstance(item, Mapping):
        raise MalformedResearchReportError(
            f"report_findings[{expected_ordinal}] must be a JSON object"
        )
    ordinal = item.get("ordinal")
    if (
        isinstance(ordinal, bool)
        or not isinstance(ordinal, int)
        or ordinal != expected_ordinal
    ):
        raise MalformedResearchReportError(
            f"report_findings[{expected_ordinal}] has invalid ordinal {ordinal!r}; "
            f"expected {expected_ordinal}"
        )
    text = _require_non_empty_str(
        item.get("text"), field_name=f"report_findings[{ordinal}].text"
    )
    end = start + len(text)

    raw_bindings = item.get("passage_bindings")
    if not isinstance(raw_bindings, list):
        raise MalformedResearchReportError(
            f"report_findings[{ordinal}].passage_bindings must be a list"
        )
    bindings = tuple(PassageDescriptor.from_dict(b) for b in raw_bindings)

    raw_unresolved = item.get("unresolved_refs", [])
    if not isinstance(raw_unresolved, list):
        raise MalformedResearchReportError(
            f"report_findings[{ordinal}].unresolved_refs must be a list"
        )
    unresolved = tuple(UnresolvedRefDescriptor.from_dict(u) for u in raw_unresolved)

    refs = _require_str_tuple(
        item.get("refs"), field_name=f"report_findings[{ordinal}].refs"
    )
    evidence_ids = _require_str_tuple(
        item.get("evidence_ids"),
        field_name=f"report_findings[{ordinal}].evidence_ids",
    )
    passage_tokens = _require_str_tuple(
        item.get("passage_tokens"),
        field_name=f"report_findings[{ordinal}].passage_tokens",
    )
    _validate_finding_bindings(
        refs=refs,
        evidence_ids=evidence_ids,
        passage_tokens=passage_tokens,
        passage_bindings=bindings,
        field_prefix=f"report_findings[{ordinal}]",
    )

    finding = ReportFinding(
        artifact_id=artifact_id,
        ordinal=ordinal,
        finding_id=format_finding_id(artifact_id, ordinal),
        text=text,
        prose_span=ProseCharSpan(start=start, end=end),
        refs=refs,
        evidence_ids=evidence_ids,
        passage_tokens=passage_tokens,
        passage_bindings=bindings,
        unresolved_refs=unresolved,
    )
    return finding, text, end


def parse_research_report(
    raw_json: str,
    *,
    artifact_id: str,
    expected_raw_artifact_sha256: str | None = None,
) -> ResearchReportV2:
    """Parse canonical JSON into a typed v2 report and its one claim inventory."""
    _require_non_empty_str(artifact_id, field_name="artifact_id")
    if not isinstance(raw_json, str) or not raw_json.strip():
        raise MalformedResearchReportError("raw report JSON must be a non-empty string")

    raw_artifact_sha256 = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    if (
        expected_raw_artifact_sha256 is not None
        and raw_artifact_sha256 != expected_raw_artifact_sha256
    ):
        raise MalformedResearchReportError(
            f"raw artifact digest mismatch: expected {expected_raw_artifact_sha256}, "
            f"got {raw_artifact_sha256}"
        )

    try:
        parsed = json.loads(raw_json)
    except ValueError as exc:
        raise MalformedResearchReportError(
            f"report artifact is not valid JSON: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise MalformedResearchReportError("report artifact root must be a JSON object")

    worker_id, worker_payload = _extract_worker_payload(parsed)
    if INVENTORY_VERSION_METADATA_KEY in worker_payload:
        _validate_inventory_version(worker_payload[INVENTORY_VERSION_METADATA_KEY])
    raw_findings = worker_payload.get("report_findings")
    if not isinstance(raw_findings, list):
        raise MalformedResearchReportError(
            "v2 worker payload must carry a 'report_findings' list"
        )

    texts: list[str] = []
    unlinked: list[ReportFinding] = []
    seen_tokens: dict[str, PassageDescriptor] = {}
    cursor = 0

    for expected_ordinal, item in enumerate(raw_findings):
        if expected_ordinal > 0:
            cursor += len(FINDING_SEPARATOR)
        finding, text, cursor = _parse_finding_entry(
            item,
            artifact_id=artifact_id,
            expected_ordinal=expected_ordinal,
            start=cursor,
        )
        _validate_global_token_bindings(
            finding.passage_bindings,
            seen_tokens=seen_tokens,
            field_prefix=f"report_findings[{finding.ordinal}]",
        )
        texts.append(text)
        unlinked.append(finding)

    display_text = FINDING_SEPARATOR.join(texts)
    prose_sha256 = hashlib.sha256(display_text.encode("utf-8")).hexdigest()
    inventory = build_inventory(
        artifact_id=artifact_id,
        artifact_kind=REPORT_ARTIFACT_KIND,
        source=display_text,
    )
    linked_findings, _ = link_claims_to_findings(unlinked, inventory)

    return ResearchReportV2(
        artifact_id=artifact_id,
        report_version=RESEARCH_REPORT_V2_VERSION,
        worker_id=worker_id,
        raw_artifact_sha256=raw_artifact_sha256,
        prose_sha256=prose_sha256,
        display_text=display_text,
        findings=linked_findings,
        inventory=inventory,
    )


def _validate_inventory_version(version: Any) -> str:
    if not isinstance(version, str):
        raise MalformedResearchReportError(
            f"inventory_version must be a string, got {type(version).__name__}"
        )
    if version not in SUPPORTED_INVENTORY_VERSIONS:
        raise UnsupportedReportVersionError(
            f"unsupported research report inventory version: {version!r}"
        )
    return version


def build_citation_handle(
    *,
    artifact_id: str,
    raw_artifact_sha256: str,
    finding_ordinal: int,
    binding_index: int,
) -> str:
    """Build an opaque, deterministic citation handle for one finding binding."""
    material = (
        f"cite:{artifact_id}:{raw_artifact_sha256}:{finding_ordinal}:{binding_index}"
    )
    return "ch_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


def resolve_citation_handle(
    report: ResearchReportV2, handle: str
) -> tuple[ReportFinding, PassageDescriptor] | None:
    """Resolve an opaque citation handle against a digest-verified v2 report."""
    if not isinstance(handle, str) or not handle.startswith("ch_"):
        return None
    for finding in report.findings:
        for binding_index, binding in enumerate(finding.passage_bindings):
            expected = build_citation_handle(
                artifact_id=report.artifact_id,
                raw_artifact_sha256=report.raw_artifact_sha256,
                finding_ordinal=finding.ordinal,
                binding_index=binding_index,
            )
            if expected == handle:
                return finding, binding
    return None


def stamp_v2_report_payload(final_output: Any) -> dict[str, Any]:
    """Return a shallow copy of ``final_output`` with the v2 inventory marker stamped."""
    if not isinstance(final_output, Mapping):
        raise MalformedResearchReportError("v2 final_output must be a JSON object")
    worker_id, worker_payload = _extract_worker_payload(final_output)
    existing_iv = worker_payload.get(INVENTORY_VERSION_METADATA_KEY)
    if existing_iv is not None:
        _validate_inventory_version(existing_iv)

    if worker_id is None:
        stamped = dict(final_output)
        stamped[INVENTORY_VERSION_METADATA_KEY] = REPORT_INVENTORY_VERSION
        return stamped

    stamped_worker = dict(worker_payload)
    stamped_worker[INVENTORY_VERSION_METADATA_KEY] = REPORT_INVENTORY_VERSION
    stamped_root = dict(final_output)
    stamped_root[worker_id] = stamped_worker
    return stamped_root


def _expected_report_version_pin_sha256(version: str) -> str:
    return hashlib.sha256(
        f"{_REPORT_VERSION_PIN_COMPONENT_ID}:{version}".encode()
    ).hexdigest()


def _pin_component_fields(item: Any) -> tuple[Any, Any, Any, Any]:
    if isinstance(item, Mapping):
        kind = item.get("kind")
        return (
            getattr(kind, "value", kind),
            item.get("component_id"),
            item.get("version"),
            item.get("content_sha256"),
        )
    kind = getattr(item, "kind", None)
    return (
        getattr(kind, "value", kind),
        getattr(item, "component_id", None),
        getattr(item, "version", None),
        getattr(item, "content_sha256", None),
    )


def _validate_matched_pin(
    matched: list[tuple[Any, Any]],
) -> tuple[str | None, str | None]:
    if not matched:
        return None, None
    if len(matched) > 1:
        return None, "inconsistent_pinned_version"
    version, content_sha256 = matched[0]
    err: str | None = None
    if not isinstance(version, str):
        err = "malformed_pinned_version"
    elif version not in ("v1", RESEARCH_REPORT_V2_VERSION):
        err = "unknown_pinned_version"
    elif version == "v1" and content_sha256 is None:
        err = None
    elif not isinstance(content_sha256, str) or not _SHA256_RE.fullmatch(
        content_sha256
    ):
        err = "malformed_pinned_version"
    elif content_sha256 != _expected_report_version_pin_sha256(version):
        err = "inconsistent_pinned_version"
    if err is not None:
        return None, err
    return version, None


def extract_pinned_report_version(
    pinned_versions: Any,
) -> tuple[str | None, str | None]:
    """Extract ``(pinned_version, error_reason)`` from trusted admission pins."""
    if pinned_versions is None:
        return None, None
    if isinstance(pinned_versions, Mapping):
        components = pinned_versions.get("components", ())
    elif hasattr(pinned_versions, "components"):
        components = pinned_versions.components
    else:
        return None, "malformed_pinned_version"
    if not isinstance(components, list | tuple):
        return None, "malformed_pinned_version"
    matched = [
        (version, content_sha256)
        for kind_val, component_id, version, content_sha256 in (
            _pin_component_fields(item) for item in components
        )
        if kind_val == "policy" and component_id == _REPORT_VERSION_PIN_COMPONENT_ID
    ]
    return _validate_matched_pin(matched)


@dataclass(frozen=True, slots=True)
class DecodedResearchReport:
    """Result of the shared version-aware research report artifact decoder."""

    status: Literal["legacy", "v2", "unavailable"]
    reason: str | None = None
    raw_text: str | None = None
    raw_bytes_len: int = 0
    parsed: Any = None
    report: ResearchReportV2 | None = None
    inventory_version: str | None = None
    content_sha256: str | None = None

    @property
    def is_available(self) -> bool:
        return self.status in ("legacy", "v2")


def _unavailable(reason: str) -> DecodedResearchReport:
    return DecodedResearchReport(status="unavailable", reason=reason)


def _collect_payload_markers(
    parsed: Any,
) -> tuple[list[tuple[str | None, Any]], list[tuple[str | None, Any]]]:
    rv_entries: list[tuple[str | None, Any]] = []
    iv_entries: list[tuple[str | None, Any]] = []
    if not isinstance(parsed, Mapping):
        return rv_entries, iv_entries
    if REPORT_VERSION_METADATA_KEY in parsed:
        rv_entries.append((None, parsed[REPORT_VERSION_METADATA_KEY]))
    if INVENTORY_VERSION_METADATA_KEY in parsed:
        iv_entries.append((None, parsed[INVENTORY_VERSION_METADATA_KEY]))
    for key, value in parsed.items():
        if isinstance(value, Mapping):
            if REPORT_VERSION_METADATA_KEY in value:
                rv_entries.append((str(key), value[REPORT_VERSION_METADATA_KEY]))
            if INVENTORY_VERSION_METADATA_KEY in value:
                iv_entries.append((str(key), value[INVENTORY_VERSION_METADATA_KEY]))
    return rv_entries, iv_entries


def _check_marker_pair(
    meta_val: Any,
    payload_val: Any,
    *,
    supported: frozenset[str],
    unknown_reason: str,
) -> str | None:
    if not isinstance(meta_val, str) or not isinstance(payload_val, str):
        return "malformed_version_marker"
    if meta_val != payload_val:
        return "inconsistent_version_markers"
    if meta_val not in supported:
        return unknown_reason
    return None


def _validate_v2_markers(
    metadata: Mapping[str, Any],
    payload_rv_entries: list[tuple[str | None, Any]],
    payload_iv_entries: list[tuple[str | None, Any]],
    *,
    pinned_rv: str | None,
) -> tuple[str | None, str | None]:
    if pinned_rv == "v1":
        return None, "inconsistent_pinned_version"
    if (
        REPORT_VERSION_METADATA_KEY not in metadata
        or INVENTORY_VERSION_METADATA_KEY not in metadata
        or not payload_rv_entries
        or not payload_iv_entries
    ):
        return None, "missing_expected_version_marker"
    if (
        len(payload_rv_entries) > 1
        or len(payload_iv_entries) > 1
        or payload_rv_entries[0][0] != payload_iv_entries[0][0]
    ):
        return None, "inconsistent_version_markers"

    meta_iv = metadata[INVENTORY_VERSION_METADATA_KEY]
    err = _check_marker_pair(
        metadata[REPORT_VERSION_METADATA_KEY],
        payload_rv_entries[0][1],
        supported=SUPPORTED_REPORT_VERSIONS,
        unknown_reason="unknown_report_version",
    ) or _check_marker_pair(
        meta_iv,
        payload_iv_entries[0][1],
        supported=SUPPORTED_INVENTORY_VERSIONS,
        unknown_reason="unknown_inventory_version",
    )
    if err is None and pinned_rv is None:
        err = "missing_pinned_version"
    elif err is None and pinned_rv != metadata[REPORT_VERSION_METADATA_KEY]:
        err = "inconsistent_pinned_version"
    if err is not None:
        return None, err
    return meta_iv, None


def _verify_raw_artifact(
    artifact: Any,
) -> tuple[Mapping[str, Any], str, int, str] | str:
    if artifact is None or getattr(artifact, "kind", None) != REPORT_ARTIFACT_KIND:
        return "not_a_research_report"
    if getattr(artifact, "status", None) == "invalidated":
        return "artifact_invalidated"

    raw_metadata = getattr(artifact, "metadata_", None)
    if not isinstance(raw_metadata, Mapping):
        raw_metadata = getattr(artifact, "metadata", None)
    metadata: Mapping[str, Any] = (
        raw_metadata if isinstance(raw_metadata, Mapping) else {}
    )
    raw_text = metadata.get(REPORT_CONTENT_METADATA_KEY)
    if not isinstance(raw_text, str):
        return "missing_content"

    raw_bytes = raw_text.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest != getattr(artifact, "content_sha256", None):
        return "digest_mismatch"
    return metadata, raw_text, len(raw_bytes), digest


def _parse_v2_or_unavailable(
    *,
    artifact_id: str,
    raw_text: str,
    parsed: Any,
    digest: str,
    inventory_version: str | None,
) -> DecodedResearchReport:
    try:
        report = parse_research_report(
            raw_text,
            artifact_id=artifact_id,
            expected_raw_artifact_sha256=digest,
        )
    except UnsupportedReportVersionError:
        return _unavailable("unknown_report_version")
    except ResearchReportError:
        return _unavailable("malformed_report")

    return DecodedResearchReport(
        status="v2",
        raw_text=raw_text,
        raw_bytes_len=len(raw_text.encode("utf-8")),
        parsed=parsed,
        report=report,
        inventory_version=inventory_version,
        content_sha256=digest,
    )


def _decode_legacy_or_unavailable(
    *,
    pinned_rv: str | None,
    raw_text: str,
    raw_bytes_len: int,
    parsed: Any,
    digest: str,
) -> DecodedResearchReport:
    if pinned_rv == RESEARCH_REPORT_V2_VERSION:
        return _unavailable("missing_expected_version_marker")
    if not isinstance(parsed, Mapping):
        return _unavailable("malformed_report")
    return DecodedResearchReport(
        status="legacy",
        raw_text=raw_text,
        raw_bytes_len=raw_bytes_len,
        parsed=parsed,
        content_sha256=digest,
    )


def _is_explicit_plain_text_media_type(artifact: Any) -> bool:
    media_type = getattr(artifact, "media_type", None)
    if not isinstance(media_type, str):
        return False
    return media_type.split(";", 1)[0].strip().lower() == "text/plain"


def _decode_plain_text_or_unavailable(
    *,
    artifact: Any,
    verified: tuple[Mapping[str, Any], str, int, str],
    pinned_rv: str | None,
) -> DecodedResearchReport:
    metadata, raw_text, raw_bytes_len, digest = verified
    has_rv = REPORT_VERSION_METADATA_KEY in metadata
    has_iv = INVENTORY_VERSION_METADATA_KEY in metadata
    serialization = metadata.get("serialization")
    stripped = raw_text.lstrip()

    err: str | None = None
    if not _is_explicit_plain_text_media_type(artifact):
        err = "invalid_json"
    elif has_rv or has_iv:
        if (has_rv and not isinstance(metadata[REPORT_VERSION_METADATA_KEY], str)) or (
            has_iv and not isinstance(metadata[INVENTORY_VERSION_METADATA_KEY], str)
        ):
            err = "malformed_version_marker"
        else:
            err = "invalid_json"
    elif pinned_rv == RESEARCH_REPORT_V2_VERSION:
        err = "missing_expected_version_marker"
    elif (isinstance(serialization, str) and "json" in serialization.lower()) or (
        not stripped or stripped.startswith(("{", "["))
    ):
        err = "invalid_json"

    if err is not None:
        return _unavailable(err)
    return DecodedResearchReport(
        status="legacy",
        raw_text=raw_text,
        raw_bytes_len=raw_bytes_len,
        parsed=None,
        content_sha256=digest,
    )


def decode_research_report_artifact(
    artifact: Any,
    *,
    pinned_versions: Any = None,
) -> DecodedResearchReport:
    """Version-aware decoder shared by terminal write, read, evaluation, and export."""
    verified = _verify_raw_artifact(artifact)
    if isinstance(verified, str):
        return _unavailable(verified)
    metadata, raw_text, raw_bytes_len, digest = verified

    pinned_rv, pin_err = extract_pinned_report_version(pinned_versions)
    if pin_err is not None:
        return _unavailable(pin_err)

    try:
        parsed = json.loads(raw_text)
    except ValueError:
        return _decode_plain_text_or_unavailable(
            artifact=artifact,
            verified=verified,
            pinned_rv=pinned_rv,
        )

    payload_rv, payload_iv = _collect_payload_markers(parsed)
    any_marker = (
        REPORT_VERSION_METADATA_KEY in metadata
        or INVENTORY_VERSION_METADATA_KEY in metadata
        or bool(payload_rv)
        or bool(payload_iv)
    )

    if not any_marker:
        return _decode_legacy_or_unavailable(
            pinned_rv=pinned_rv,
            raw_text=raw_text,
            raw_bytes_len=raw_bytes_len,
            parsed=parsed,
            digest=digest,
        )

    inventory_version, marker_err = _validate_v2_markers(
        metadata, payload_rv, payload_iv, pinned_rv=pinned_rv
    )
    return (
        _unavailable(marker_err)
        if marker_err is not None
        else _parse_v2_or_unavailable(
            artifact_id=artifact.artifact_id,
            raw_text=raw_text,
            parsed=parsed,
            digest=digest,
            inventory_version=inventory_version,
        )
    )


def match_v2_claim_rows(
    claim_rows: Sequence[Any],
    *,
    report: ResearchReportV2,
) -> dict[str, Any]:
    """Match persisted claim-support rows to a validated v2 report inventory.

    Matches strictly by ``(artifact_id, projected claim_id span, exact claim_text)``
    and withholds ambiguous duplicates.
    """
    claims_by_id = {claim.claim_id: claim for claim in report.inventory.claims}
    matched: dict[str, Any] = {}
    ambiguous: set[str] = set()
    for row in claim_rows:
        if getattr(row, "artifact_id", None) != report.artifact_id:
            continue
        claim = claims_by_id.get(row.claim_id)
        if claim is None or row.claim_text != claim.text:
            continue
        if claim.claim_id in matched:
            ambiguous.add(claim.claim_id)
        else:
            matched[claim.claim_id] = row
    for claim_id in ambiguous:
        matched.pop(claim_id, None)
    return matched
