"""The denominator: which statements in an artifact are material claims.

Wave 7 reads ``n(unsupported) / n(material claims)``. These tests are about the
divisor. Every one of them is written against the same hazard: a claim that
quietly leaves the denominator improves the release number without anything
failing, so the properties worth proving are *coverage* and *disposition*, not
whether any individual sentence was classified the way a reader would.
"""

import hashlib
import json
from datetime import UTC, datetime
from itertools import pairwise
from typing import Any

import pytest

from src.core.claims import (
    DELIVERABLE_ARTIFACT_KINDS,
    MATERIALITY_POLICY_ID,
    MATERIALITY_POLICY_VERSION,
    NON_DELIVERABLE_ARTIFACT_KINDS,
    ClaimExclusionReason,
    UnclassifiedArtifactKindError,
    build_inventory,
    segment_source,
)
from src.core.claims.materiality import (
    STRUCTURED_FINDINGS_POLICY_ID,
    STRUCTURED_FINDINGS_POLICY_VERSION,
    build_structured_finding_inventory,
    extract_grounded_findings,
)
from src.core.claims.resolution import ClaimSupportResolver
from src.core.contracts import AbsentEvidenceReason, ClaimSupportStatus
from src.core.contracts.locators import parse_locator

DELIVERABLE_KIND = "research_report"

MIXED_SOURCE = (
    "The model improves accuracy by 5%.\n\n"
    "## Results\n"
    "Does the improvement hold out of sample?  It does; see Table 3.\n"
    "Latency fell from 210ms to 180ms!\n"
)


UNTERMINATED_SOURCE = "The final sentence carries no terminator and no newline"


def test_the_coverage_sources_exercise_the_shapes_that_break_coverage() -> None:
    """The parametrized cases below are only as good as the inputs they use.

    A mutation that dropped the trailing-remainder branch of the splitter
    survived reassembly equality, because every sample happened to end on a
    boundary and the branch was never reached. So the properties of the sample
    set are asserted here rather than assumed: without an unterminated source,
    the coverage test proves coverage only of sources that end tidily.
    """
    assert "\n\n" in MIXED_SOURCE, "must exercise blank-line runs"
    assert "  " in MIXED_SOURCE, "must exercise repeated spaces"
    assert {".", "?", "!"} <= set(MIXED_SOURCE), "must mix terminators"
    assert not UNTERMINATED_SOURCE[-1].isspace(), "must not end on a boundary"
    assert UNTERMINATED_SOURCE[-1] not in ".!?", "must not end on a terminator"


@pytest.mark.parametrize(
    "source", [MIXED_SOURCE, UNTERMINATED_SOURCE], ids=["mixed", "unterminated"]
)
def test_segmentation_reproduces_the_source_byte_for_byte(source: str) -> None:
    """Coverage is the property, not sentence quality.

    Reassembly equality is what makes "every statement was considered" a
    checkable fact rather than a claim about the splitter — a splitter that
    silently normalized whitespace, or dropped a trailing remainder, cannot
    satisfy it.
    """
    segments = segment_source(source)

    assert "".join(segment.text for segment in segments) == source


@pytest.mark.parametrize(
    "source", [MIXED_SOURCE, UNTERMINATED_SOURCE], ids=["mixed", "unterminated"]
)
def test_segments_are_contiguous_and_non_overlapping(source: str) -> None:
    segments = segment_source(source)

    assert segments[0].start == 0
    assert segments[-1].end == len(source)
    for earlier, later in pairwise(segments):
        assert earlier.end == later.start


def test_every_segment_is_material_or_carries_a_named_exclusion() -> None:
    """There is no third disposition — that is the whole guarantee here."""
    segments = segment_source(MIXED_SOURCE)

    inventory = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=DELIVERABLE_KIND,
        source=MIXED_SOURCE,
    )

    assert len(inventory.claims) + len(inventory.exclusions) == len(segments)
    accounted = [claim.span for claim in inventory.claims]
    accounted += [exclusion.span for exclusion in inventory.exclusions]
    for segment in segments:
        within = [
            span
            for span in accounted
            if segment.start <= span[0] and span[1] <= segment.end
        ]
        assert len(within) == 1, f"segment {segment.start}-{segment.end} unaccounted"


def test_an_ordinary_assertion_is_material() -> None:
    inventory = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=DELIVERABLE_KIND,
        source="The model improves accuracy by 5%.",
    )

    assert [claim.text for claim in inventory.claims] == [
        "The model improves accuracy by 5%."
    ]


def test_an_assertion_matching_no_recognized_pattern_is_still_material() -> None:
    """Materiality is a deny-list, and this is the test that proves it.

    An allow-list policy — "material iff it looks like a claim" — passes every
    test built from well-formed prose while silently dropping the malformed,
    the translated, and the tabular. Those omissions shrink the denominator,
    which is the one direction of error a release gate cannot detect. So the
    subject here is deliberately an assertion no pattern would recognize: no
    subject-verb-object shape, no citation, no number in prose position.
    """
    odd_but_asserted = "throughput :: 4.1k rps sustained, p99 unchanged"
    assert not odd_but_asserted[0].isupper(), "must not read as ordinary prose"
    assert not odd_but_asserted.endswith("."), "must lack a sentence terminator"

    inventory = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=DELIVERABLE_KIND,
        source=odd_but_asserted,
    )

    assert [claim.text for claim in inventory.claims] == [odd_but_asserted]


def test_a_question_is_excluded_as_interrogative() -> None:
    inventory = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=DELIVERABLE_KIND,
        source="Does the improvement hold out of sample?",
    )

    assert inventory.claims == ()
    assert [exclusion.reason for exclusion in inventory.exclusions] == [
        ClaimExclusionReason.INTERROGATIVE
    ]


def test_a_short_fragment_is_excluded_below_the_assertion_length_floor() -> None:
    inventory = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=DELIVERABLE_KIND,
        source="## Results",
    )

    assert inventory.claims == ()
    assert [exclusion.reason for exclusion in inventory.exclusions] == [
        ClaimExclusionReason.BELOW_MINIMUM_ASSERTION_LENGTH
    ]


def test_an_unclassified_artifact_kind_raises_rather_than_emptying_the_denominator() -> (
    None
):
    """A zero denominator and a passing gate are indistinguishable.

    ``n(unsupported) / n(material)`` over an empty inventory is not a failure
    anywhere downstream — it is a clean sheet. So an artifact kind nobody has
    classified must stop the pipeline rather than contribute nothing to it.
    """
    unknown_kind = "unregistered_kind"
    assert unknown_kind not in DELIVERABLE_ARTIFACT_KINDS
    assert unknown_kind not in NON_DELIVERABLE_ARTIFACT_KINDS

    with pytest.raises(UnclassifiedArtifactKindError):
        build_inventory(
            artifact_id="artifact-1",
            artifact_kind=unknown_kind,
            source="The model improves accuracy by 5%.",
        )


def test_a_non_deliverable_artifact_excludes_its_statements_by_name() -> None:
    """Out of scope is recorded per statement, not by returning nothing.

    An empty result would be indistinguishable from "this artifact had no
    prose", and the two call for different responses.
    """
    non_deliverable = sorted(NON_DELIVERABLE_ARTIFACT_KINDS)[0]

    inventory = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=non_deliverable,
        source="The model improves accuracy by 5%.",
    )

    assert inventory.claims == ()
    assert [exclusion.reason for exclusion in inventory.exclusions] == [
        ClaimExclusionReason.NOT_A_DELIVERABLE_ARTIFACT
    ]


def test_claim_ids_are_canonical_locator_spans_and_are_stable() -> None:
    first = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=DELIVERABLE_KIND,
        source=MIXED_SOURCE,
    )
    second = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=DELIVERABLE_KIND,
        source=MIXED_SOURCE,
    )

    assert [claim.claim_id for claim in first.claims] == [
        claim.claim_id for claim in second.claims
    ]
    for claim in first.claims:
        span = parse_locator(claim.claim_id).canonical
        assert span.scheme == "char"
        assert MIXED_SOURCE[span.start : span.end] == claim.text


def test_the_inventory_names_the_exact_source_it_segmented() -> None:
    inventory = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=DELIVERABLE_KIND,
        source=MIXED_SOURCE,
    )

    assert (
        inventory.source_sha256
        == hashlib.sha256(MIXED_SOURCE.encode("utf-8")).hexdigest()
    )


def test_claim_ids_are_unique_within_an_inventory() -> None:
    inventory = build_inventory(
        artifact_id="artifact-1",
        artifact_kind=DELIVERABLE_KIND,
        source=MIXED_SOURCE,
    )

    claim_ids = [claim.claim_id for claim in inventory.claims]
    assert len(claim_ids) == len(set(claim_ids))
    assert len(claim_ids) > 1, "a single-claim inventory cannot show collision"


def _grounded_worker_report(
    findings: list[str] | None = None,
    *,
    worker_overrides: dict[str, Any] | None = None,
    top_overrides: dict[str, Any] | None = None,
) -> str:
    texts = findings or [
        f"Finding {idx} shows sleep consolidates declarative memory traces."
        for idx in range(1, 7)
    ]
    finding_sources = [
        {
            "finding": text,
            "refs": [f"ev-{idx}", f"ev-{idx + 1}"] if idx <= 2 else [f"ev-{idx}"],
            "evidence_ids": [f"ev-{idx}", f"ev-{idx + 1}"]
            if idx <= 2
            else [f"ev-{idx}"],
        }
        for idx, text in enumerate(texts, start=1)
    ]
    worker: dict[str, Any] = {
        "analysis_status": "grounded",
        "evidence_status": "recorded",
        "key_findings": texts,
        "finding_sources": finding_sources,
        "ungrounded_findings": [],
        "source_evidence": {"recorded": [f"ev-{i}" for i in range(1, 9)]},
        "doi_confirmation": [
            {
                "ref": f"ev-{i}",
                "evidence_id": f"ev-cr-{i}",
                "doi": f"10.1000/sleep.{i}",
                "status": "confirmed",
            }
            for i in range(1, 9)
        ],
        "sources_found": [
            {
                "title": f"External paper {i} on sleep architecture.",
                "abstract": (
                    f"Study {i} measured overnight consolidation in adults. "
                    "Recall improved after slow-wave sleep."
                ),
                "year": 2024,
            }
            for i in range(1, 9)
        ],
        "research_gaps": ["Longitudinal multi-year sleep studies remain sparse."],
        "quality_assessment": "Moderate-to-high methodological rigor across cohorts.",
    }
    if worker_overrides:
        worker.update(worker_overrides)
    payload: dict[str, Any] = {"worker-1": worker}
    if top_overrides:
        payload.update(top_overrides)
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )


def test_structured_policy_extracts_exact_findings_with_total_coverage() -> None:
    source = _grounded_worker_report(
        top_overrides={"verification": {"worker-1": {"verdict": "pass"}}}
    )
    legacy = build_inventory(
        artifact_id="art-1", artifact_kind=DELIVERABLE_KIND, source=source
    )
    structured = build_structured_finding_inventory(
        artifact_id="art-1", artifact_kind=DELIVERABLE_KIND, source=source
    )

    assert (legacy.policy_id, legacy.policy_version) == (
        MATERIALITY_POLICY_ID,
        MATERIALITY_POLICY_VERSION,
    )
    assert legacy.material_claim_count > 6
    assert (structured.policy_id, structured.policy_version) == (
        STRUCTURED_FINDINGS_POLICY_ID,
        STRUCTURED_FINDINGS_POLICY_VERSION,
    )
    assert structured.material_claim_count == 6
    assert (
        structured.source_sha256 == hashlib.sha256(source.encode("utf-8")).hexdigest()
    )

    key_findings_offset = source.index('"key_findings":[')
    for idx, claim in enumerate(structured.claims, start=1):
        span = parse_locator(claim.claim_id).canonical
        assert span.scheme == "char"
        assert (span.start, span.end) == claim.span
        assert source[span.start : span.end] == claim.text
        assert span.start > key_findings_offset
        assert claim.text == (
            f"Finding {idx} shows sleep consolidates declarative memory traces."
        )

    assert structured.exclusions
    assert all(
        e.reason is ClaimExclusionReason.NON_CLAIM_METADATA
        for e in structured.exclusions
    )
    ordered = sorted(
        [*structured.claims, *structured.exclusions], key=lambda item: item.span[0]
    )
    assert ordered[0].span[0] == 0
    assert ordered[-1].span[1] == len(source)
    for earlier, later in pairwise(ordered):
        assert earlier.span[1] == later.span[0]
    assert "".join(item.text for item in ordered) == source


def test_structured_policy_handles_duplicates_escapes_ungrounded_and_exclusions() -> (
    None
):
    dup = "Slow-wave sleep stabilizes hippocampal memory traces."
    escaped = 'The "active consolidation" model explains overnight recall gains.'
    question = "Does REM sleep also consolidate procedural motor skills?"
    ungrounded = "Ungrounded assertion with no recorded source reference."
    source = _grounded_worker_report(
        findings=[dup, dup, escaped, question],
        worker_overrides={
            "ungrounded_findings": [
                {"finding": ungrounded, "reason": "missing_ref"},
                {"finding": "", "reason": "malformed_finding"},
            ]
        },
    )

    inventory = build_structured_finding_inventory(
        artifact_id="art-2", artifact_kind=DELIVERABLE_KIND, source=source
    )

    assert inventory.policy_id == STRUCTURED_FINDINGS_POLICY_ID
    assert [c.text for c in inventory.claims] == [
        dup,
        dup,
        r"The \"active consolidation\" model explains overnight recall gains.",
        ungrounded,
    ]
    assert len({c.claim_id for c in inventory.claims}) == 4
    for claim in inventory.claims:
        assert source[claim.span[0] : claim.span[1]] == claim.text
        assert claim.text in source
    assert any(
        e.reason is ClaimExclusionReason.INTERROGATIVE and e.text == question
        for e in inventory.exclusions
    )


@pytest.mark.parametrize(
    ("kind", "source"),
    [
        (DELIVERABLE_KIND, MIXED_SOURCE),
        ("summary", _grounded_worker_report()),
        (DELIVERABLE_KIND, "{not valid json"),
        (
            DELIVERABLE_KIND,
            '{"worker-1":{"analysis_status":"grounded","analysis_status":"grounded"}}',
        ),
        (DELIVERABLE_KIND, _grounded_worker_report(top_overrides={"worker-2": {}})),
        (
            DELIVERABLE_KIND,
            _grounded_worker_report(worker_overrides={"analysis_status": "ungrounded"}),
        ),
        (
            DELIVERABLE_KIND,
            _grounded_worker_report(
                worker_overrides={"evidence_status": "not_recorded"}
            ),
        ),
        (
            DELIVERABLE_KIND,
            _grounded_worker_report(
                findings=["One grounded finding with enough words."],
                worker_overrides={
                    "finding_sources": [
                        {
                            "finding": "Different mismatched finding text here.",
                            "refs": ["ev-1"],
                            "evidence_ids": ["ev-1"],
                        }
                    ]
                },
            ),
        ),
        (
            DELIVERABLE_KIND,
            _grounded_worker_report(
                findings=["One grounded finding with enough words."],
                worker_overrides={
                    "finding_sources": [
                        {
                            "finding": "One grounded finding with enough words.",
                            "refs": ["ev-1"],
                            "evidence_ids": ["ev-2"],
                        }
                    ]
                },
            ),
        ),
        (
            DELIVERABLE_KIND,
            _grounded_worker_report(
                worker_overrides={"source_evidence": {"recorded": []}}
            ),
        ),
        (
            DELIVERABLE_KIND,
            _grounded_worker_report(worker_overrides={"ungrounded_findings": "bad"}),
        ),
    ],
    ids=[
        "legacy-prose",
        "non-research-report-kind",
        "malformed-json",
        "duplicate-json-key",
        "multi-worker",
        "ungrounded-status",
        "unrecorded-status",
        "mismatched-finding-text",
        "mismatched-ref-evidence-id",
        "empty-recorded-evidence",
        "malformed-ungrounded-findings",
    ],
)
def test_structured_policy_falls_back_to_legacy_for_non_matching_inputs(
    kind: str, source: str
) -> None:
    expected = build_inventory(artifact_id="art-3", artifact_kind=kind, source=source)
    actual = build_structured_finding_inventory(
        artifact_id="art-3", artifact_kind=kind, source=source
    )

    assert actual == expected
    assert actual.policy_id == MATERIALITY_POLICY_ID


def test_structured_policy_still_enforces_artifact_kind_classification() -> None:
    with pytest.raises(UnclassifiedArtifactKindError):
        build_structured_finding_inventory(
            artifact_id="art-4", artifact_kind="unregistered", source=MIXED_SOURCE
        )

    non_deliverable = sorted(NON_DELIVERABLE_ARTIFACT_KINDS)[0]
    inv = build_structured_finding_inventory(
        artifact_id="art-4",
        artifact_kind=non_deliverable,
        source=_grounded_worker_report(),
    )
    assert inv.claims == ()
    assert all(
        e.reason is ClaimExclusionReason.NOT_A_DELIVERABLE_ARTIFACT
        for e in inv.exclusions
    )


def test_structured_inventory_marks_no_claims_supported_without_verdicts() -> None:
    source = _grounded_worker_report()
    inventory = build_structured_finding_inventory(
        artifact_id="art-5", artifact_kind=DELIVERABLE_KIND, source=source
    )
    seq = 0

    def next_id() -> str:
        nonlocal seq
        seq += 1
        return f"art-5:support-{seq}"

    resolution = ClaimSupportResolver(id_factory=next_id).resolve(
        inventory=inventory,
        run_id="run-1",
        verdicts=(),
        resolved_at=datetime(2026, 12, 29, 12, 0, tzinfo=UTC),
    )

    assert resolution.material_claim_count == 6
    assert all(
        s.status is ClaimSupportStatus.UNSUPPORTED
        and s.absent_evidence_reason is AbsentEvidenceReason.NOT_ATTEMPTED
        for s in resolution.supports
    )


def test_extract_grounded_findings_validates_and_includes_acquired_full_text_ids() -> (
    None
):
    source = _grounded_worker_report(
        worker_overrides={
            "full_text": [
                {
                    "ref": "ev-1",
                    "search_evidence_id": "ev-1",
                    "status": "acquired",
                    "evidence_id": "ev-ft-1",
                },
                {
                    "ref": "ev-2",
                    "search_evidence_id": "ev-2",
                    "status": "failed",
                },
                {
                    "ref": "ev-3",
                    "search_evidence_id": "ev-3",
                    "status": "skipped_cap",
                },
            ]
        }
    )

    extracted = extract_grounded_findings(source)

    assert extracted is not None
    assert "ev-ft-1" in extracted.recorded_evidence_ids
    assert "ev-1" in extracted.recorded_evidence_ids
    assert len(extracted.recorded_evidence_ids) == 9


@pytest.mark.parametrize(
    "bad_full_text",
    [
        "not-a-list",
        [{"ref": "ev-1", "search_evidence_id": "ev-1", "status": "acquired"}],
        [
            {
                "ref": "ev-1",
                "search_evidence_id": "ev-unrecorded",
                "status": "acquired",
                "evidence_id": "ev-ft-1",
            }
        ],
        [
            {
                "ref": "ev-1",
                "search_evidence_id": "ev-1",
                "status": "failed",
                "evidence_id": "ev-ft-should-not-exist",
            }
        ],
    ],
)
def test_extract_grounded_findings_rejects_malformed_full_text(
    bad_full_text: Any,
) -> None:
    source = _grounded_worker_report(worker_overrides={"full_text": bad_full_text})

    assert extract_grounded_findings(source) is None
