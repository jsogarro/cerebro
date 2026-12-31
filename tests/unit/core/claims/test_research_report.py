"""Tests for the versioned v2 research report and claim inventory contract."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.literature_review_agent import LiteratureReviewAgent
from src.agents.models import AgentTask
from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY
from src.core.claims.materiality import (
    ClaimExclusionReason,
    ClaimInventory,
    MaterialClaim,
)
from src.core.claims.research_report import (
    FINDING_SEPARATOR,
    RESEARCH_REPORT_V2_VERSION,
    ClaimSpanAlignmentError,
    MalformedResearchReportError,
    PassageDescriptor,
    ProseCharSpan,
    ReportFinding,
    ResearchReportV2,
    UnsupportedReportVersionError,
    build_worker_report_findings,
    canonical_json,
    format_finding_id,
    link_claims_to_findings,
    parse_research_report,
)
from src.core.config import settings
from src.core.contracts.pinning import PinnedVersions
from src.services.prompts.agent_prompts import (
    REPORT_VERSION_CONTEXT_KEY,
    get_agent_prompt_pin,
    get_report_version_pin,
)


@pytest.fixture(autouse=True)
def _disable_live_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MULTI_PROVIDER_ROUTING_ENABLED", False)


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


_DEFAULT_PASSAGE: dict[str, Any] = {
    "token": "P1",
    "source_index": 1,
    "passage_index": 1,
    "source_ref": "ev-1",
    "evidence_id": "ev-1",
    "snapshot_id": "snap-1",
    "locator": "bytes:100-180",
    "excerpt_sha256": SHA_A,
    "is_upload": False,
    "document_id": None,
    "page": None,
}


def _passage(**overrides: Any) -> dict[str, Any]:
    if "label" in overrides:
        overrides["token"] = overrides.pop("label")
    unknown = set(overrides) - _DEFAULT_PASSAGE.keys()
    if unknown:
        raise TypeError(f"Unexpected _passage keyword(s): {sorted(unknown)}")
    return {**_DEFAULT_PASSAGE, **overrides}


def _finding_source(
    finding: str,
    *,
    refs: list[str],
    evidence_ids: list[str],
    passage_tokens: list[str],
    passage_bindings: list[dict[str, Any]],
    **extra: Any,
) -> dict[str, Any]:
    unresolved_refs = extra.pop("unresolved_refs", None)
    if extra:
        raise TypeError(f"Unexpected _finding_source keyword(s): {sorted(extra)}")
    return {
        "finding": finding,
        "refs": refs,
        "evidence_ids": evidence_ids,
        "passage_tokens": passage_tokens,
        "passage_bindings": passage_bindings,
        "unresolved_refs": unresolved_refs or [],
    }


def _nested_v2_payload(
    finding_sources: list[dict[str, Any]],
    *,
    worker_id: str = "literature_review",
    extra_worker_fields: dict[str, Any] | None = None,
    extra_top_level: dict[str, Any] | None = None,
) -> dict[str, Any]:
    worker_output: dict[str, Any] = {
        "report_version": RESEARCH_REPORT_V2_VERSION,
        "key_findings": [item["finding"] for item in finding_sources],
        "finding_sources": finding_sources,
        "report_findings": build_worker_report_findings(finding_sources),
        "research_gaps": [
            "Metadata gap sentence must never become a material claim in the inventory."
        ],
        "quality_assessment": (
            "Metadata quality assessment sentence must never enter claim inventory."
        ),
        "search_strategy": (
            "Metadata search strategy sentence must never enter claim inventory."
        ),
        "ungrounded_findings": [
            {
                "finding": "Dropped ungrounded sentence must never enter claim inventory.",
                "reason": "ref_not_shown",
            }
        ],
        "sources_found": [
            {
                "title": "Metadata source title sentence must never enter claim inventory.",
                "abstract": "Metadata source abstract sentence must never enter claim inventory.",
            }
        ],
    }
    if extra_worker_fields:
        worker_output.update(extra_worker_fields)
    payload: dict[str, Any] = {worker_id: worker_output}
    if extra_top_level:
        payload.update(extra_top_level)
    return payload


def test_duplicate_sentences_multi_sentence_finding_and_zero_metadata_claims() -> None:
    """Red core: identical sentences in different positions, multi-sentence finding,
    and metadata sentences yield distinct spans, correct source membership, and zero
    metadata claims."""
    repeated = "Interest rates increased inflation persistence across cohorts."
    multi = (
        "Inflation expectations rose sharply after the shock. "
        "Core services prices followed with a two-quarter lag."
    )
    p1 = _passage(
        label="P1",
        source_index=1,
        passage_index=1,
        source_ref="ev-1",
        evidence_id="ev-1",
        snapshot_id="snap-1",
        locator="bytes:0-90",
        excerpt_sha256=SHA_A,
    )
    p2 = _passage(
        label="P2",
        source_index=2,
        passage_index=1,
        source_ref="ev-2",
        evidence_id="ev-2",
        snapshot_id="snap-2",
        locator="char:12-88",
        excerpt_sha256=SHA_B,
    )
    p3 = _passage(
        label="P3",
        source_index=2,
        passage_index=2,
        source_ref="ev-2",
        evidence_id="ev-2",
        snapshot_id="snap-2",
        locator="line:3-6|page:2",
        excerpt_sha256=SHA_C,
        page=2,
    )
    payload = _nested_v2_payload(
        [
            _finding_source(
                repeated,
                refs=["ev-1"],
                evidence_ids=["ev-1"],
                passage_tokens=["P1"],
                passage_bindings=[p1],
            ),
            _finding_source(
                multi,
                refs=["ev-1", "ev-2"],
                evidence_ids=["ev-1", "ev-2"],
                passage_tokens=["P1", "P2"],
                passage_bindings=[p1, p2],
            ),
            _finding_source(
                repeated,
                refs=["ev-2"],
                evidence_ids=["ev-2"],
                passage_tokens=["P3"],
                passage_bindings=[p3],
            ),
        ],
        extra_top_level={
            "verification": {
                "summary": "Top-level verification metadata sentence must never be a claim."
            }
        },
    )
    raw = canonical_json(payload)
    report = parse_research_report(raw, artifact_id="art-42")

    assert isinstance(report, ResearchReportV2)
    assert report.report_version == "v2"
    assert report.worker_id == "literature_review"
    assert report.display_text == FINDING_SEPARATOR.join([repeated, multi, repeated])
    assert len(report.findings) == 3

    f0, f1, f2 = report.findings
    assert [f.ordinal for f in report.findings] == [0, 1, 2]
    assert [f.finding_id for f in report.findings] == [
        format_finding_id("art-42", 0),
        format_finding_id("art-42", 1),
        format_finding_id("art-42", 2),
    ]
    assert report.display_text[f0.prose_span.start : f0.prose_span.end] == repeated
    assert report.display_text[f1.prose_span.start : f1.prose_span.end] == multi
    assert report.display_text[f2.prose_span.start : f2.prose_span.end] == repeated
    assert f0.prose_span != f2.prose_span

    # Distinct spans and claim IDs for identical sentences in different positions.
    assert len(f0.claims) == 1
    assert len(f1.claims) == 2
    assert len(f2.claims) == 1
    assert f0.claims[0].text == repeated
    assert f2.claims[0].text == repeated
    assert f0.claims[0].span != f2.claims[0].span
    assert f0.claims[0].claim_id != f2.claims[0].claim_id

    # Multi-sentence finding owns both constituent claims and multi-source refs in order.
    assert [c.text for c in f1.claims] == [
        "Inflation expectations rose sharply after the shock.",
        "Core services prices followed with a two-quarter lag.",
    ]
    assert f1.refs == ("ev-1", "ev-2")
    assert f1.evidence_ids == ("ev-1", "ev-2")
    assert f1.passage_tokens == ("P1", "P2")
    assert [b.token for b in f1.passage_bindings] == ["P1", "P2"]

    # Source membership stays isolated per position even for duplicate sentences.
    assert f0.evidence_ids == ("ev-1",)
    assert f2.evidence_ids == ("ev-2",)
    assert report.finding_for_claim(f0.claims[0].claim_id).finding_id == f0.finding_id
    assert report.finding_for_claim(f2.claims[0].claim_id).finding_id == f2.finding_id
    for claim in f1.claims:
        assert report.finding_for_claim(claim.claim_id).finding_id == f1.finding_id

    # Zero metadata claims: inventory contains ONLY the 4 finding claims.
    assert report.inventory.material_claim_count == 4
    all_claim_texts = {c.text for c in report.inventory.claims}
    assert not any("Metadata" in text or "metadata" in text for text in all_claim_texts)
    assert not any("ungrounded" in text for text in all_claim_texts)

    # Digests are distinct: raw canonical JSON vs generated prose.
    expected_raw_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    expected_prose_sha = hashlib.sha256(report.display_text.encode("utf-8")).hexdigest()
    assert report.raw_artifact_sha256 == expected_raw_sha
    assert report.prose_sha256 == expected_prose_sha
    assert report.inventory.source_sha256 == expected_prose_sha
    assert report.raw_artifact_sha256 != report.prose_sha256

    # Locator units are preserved and never conflated with prose char spans.
    assert f0.passage_bindings[0].locator_unit == "bytes"
    assert f1.passage_bindings[1].locator_unit == "char"
    assert f2.passage_bindings[0].locator_unit == "line"
    assert f2.passage_bindings[0].locator == "line:3-6|page:2"


def test_short_and_interrogative_findings_remain_visible_when_excluded() -> None:
    p1 = _passage(label="P1", locator="bytes:10-40")
    payload = _nested_v2_payload(
        [
            _finding_source(
                "Latency halved.",
                refs=["ev-1"],
                evidence_ids=["ev-1"],
                passage_tokens=["P1"],
                passage_bindings=[p1],
            ),
            _finding_source(
                "Does latency stay low under heavy load?",
                refs=["ev-1"],
                evidence_ids=["ev-1"],
                passage_tokens=["P1"],
                passage_bindings=[p1],
            ),
            _finding_source(
                "Throughput doubled across every evaluated production workload.",
                refs=["ev-1"],
                evidence_ids=["ev-1"],
                passage_tokens=["P1"],
                passage_bindings=[p1],
            ),
        ]
    )
    report = parse_research_report(canonical_json(payload), artifact_id="art-excl")

    assert len(report.findings) == 3
    short_finding, question_finding, material_finding = report.findings

    assert short_finding.text == "Latency halved."
    assert short_finding.claims == ()
    assert len(short_finding.exclusions) == 1
    assert (
        short_finding.exclusions[0].reason
        is ClaimExclusionReason.BELOW_MINIMUM_ASSERTION_LENGTH
    )

    assert question_finding.text == "Does latency stay low under heavy load?"
    assert question_finding.claims == ()
    assert len(question_finding.exclusions) == 1
    assert question_finding.exclusions[0].reason is ClaimExclusionReason.INTERROGATIVE

    assert len(material_finding.claims) == 1
    assert material_finding.exclusions == ()
    assert report.inventory.material_claim_count == 1


def test_canonical_json_double_round_trip_preserves_text_ordinals_hashes_and_refs() -> (
    None
):
    p1 = _passage(
        label="P1",
        source_index=1,
        passage_index=1,
        source_ref="ev-1",
        evidence_id="ev-1",
        snapshot_id="snap-1",
        locator="bytes:200-264",
        excerpt_sha256=SHA_A,
    )
    p2 = _passage(
        label="P2",
        source_index=2,
        passage_index=1,
        source_ref="ev-2",
        evidence_id="ev-2",
        snapshot_id=None,
        locator=None,
        excerpt_sha256=None,
    )
    unresolved = [
        {
            "ref": "ev-3",
            "reason": "ambiguous_source_ref",
            "candidate_tokens": ["P3", "P4"],
        }
    ]
    payload = _nested_v2_payload(
        [
            _finding_source(
                'Quoted "alpha\\beta" finding with — unicode and\nline break.',
                refs=["ev-2", "ev-1"],
                evidence_ids=["ev-2", "ev-1"],
                passage_tokens=["P2", "P1"],
                passage_bindings=[p2, p1],
                unresolved_refs=unresolved,
            ),
            _finding_source(
                "Second finding preserves strict worker ordering.",
                refs=["ev-1"],
                evidence_ids=["ev-1"],
                passage_tokens=["P1"],
                passage_bindings=[p1],
            ),
        ]
    )

    raw_1 = canonical_json(payload)
    report_1 = parse_research_report(
        raw_1,
        artifact_id="art-rt",
        expected_raw_artifact_sha256=hashlib.sha256(raw_1.encode("utf-8")).hexdigest(),
    )

    # Round-trip 1 -> 2 -> 3
    raw_2 = canonical_json(json.loads(raw_1))
    report_2 = parse_research_report(raw_2, artifact_id="art-rt")
    raw_3 = canonical_json(json.loads(raw_2))
    report_3 = parse_research_report(raw_3, artifact_id="art-rt")

    assert raw_1 == raw_2 == raw_3
    assert report_1.display_text == report_2.display_text == report_3.display_text
    assert (
        report_1.raw_artifact_sha256
        == report_2.raw_artifact_sha256
        == report_3.raw_artifact_sha256
    )
    assert report_1.prose_sha256 == report_2.prose_sha256 == report_3.prose_sha256
    assert [f.ordinal for f in report_1.findings] == [0, 1]
    assert [f.ordinal for f in report_3.findings] == [0, 1]
    assert [f.finding_id for f in report_1.findings] == [
        f.finding_id for f in report_3.findings
    ]
    assert report_1.findings[0].refs == ("ev-2", "ev-1")
    assert report_3.findings[0].refs == ("ev-2", "ev-1")
    assert report_1.findings[0].evidence_ids == ("ev-2", "ev-1")
    assert report_3.findings[0].evidence_ids == ("ev-2", "ev-1")
    assert report_1.findings[0].passage_tokens == ("P2", "P1")
    assert report_3.findings[0].passage_tokens == ("P2", "P1")
    assert (
        report_1.findings[0].passage_bindings == report_3.findings[0].passage_bindings
    )
    assert report_1.findings[0].unresolved_refs == report_3.findings[0].unresolved_refs
    assert report_1.inventory == report_3.inventory
    assert report_1.findings[0].passage_bindings[0].has_resolvable_locator is False
    assert report_1.findings[0].passage_bindings[1].has_resolvable_locator is True


def test_escaped_and_multibyte_text_uses_char_spans_not_utf8_byte_offsets() -> None:
    finding_text = '\u03b1 = 0.05 \u2014 "quoted\\path" improved recall significantly.'
    p1 = _passage(label="P1", locator="bytes:10-90")
    payload = _nested_v2_payload(
        [
            _finding_source(
                finding_text,
                refs=["ev-1"],
                evidence_ids=["ev-1"],
                passage_tokens=["P1"],
                passage_bindings=[p1],
            )
        ]
    )
    report = parse_research_report(canonical_json(payload), artifact_id="art-utf8")

    finding = report.findings[0]
    assert finding.prose_span == ProseCharSpan(0, len(finding_text))
    assert len(finding_text.encode("utf-8")) > len(finding_text)
    assert finding.claims[0].span == (0, len(finding_text))
    assert finding.claims[0].claim_id == f"char:0-{len(finding_text)}"
    assert finding.passage_bindings[0].locator == "bytes:10-90"
    assert finding.passage_bindings[0].locator_unit == "bytes"


def test_link_claims_to_findings_rejects_crossing_ambiguous_and_orphan_spans() -> None:
    f0 = ReportFinding(
        artifact_id="art-1",
        ordinal=0,
        finding_id="art-1#finding:0",
        text="First finding text here.",
        prose_span=ProseCharSpan(0, 24),
        refs=("ev-1",),
        evidence_ids=("ev-1",),
        passage_tokens=("P1",),
        passage_bindings=(),
        unresolved_refs=(),
    )
    f1 = ReportFinding(
        artifact_id="art-1",
        ordinal=1,
        finding_id="art-1#finding:1",
        text="Second finding text here.",
        prose_span=ProseCharSpan(26, 51),
        refs=("ev-2",),
        evidence_ids=("ev-2",),
        passage_tokens=("P2",),
        passage_bindings=(),
        unresolved_refs=(),
    )

    # Crossing span (overlaps f0 and extends past f0.end).
    crossing_inv = ClaimInventory(
        artifact_id="art-1",
        artifact_kind="research_report",
        source_sha256=SHA_A,
        policy_id="material-claim",
        policy_version="1.0",
        claims=(
            MaterialClaim(
                claim_id="char:10-30",
                text="crossing claim text",
                span=(10, 30),
            ),
        ),
        exclusions=(),
    )
    with pytest.raises(ClaimSpanAlignmentError, match="crosses"):
        link_claims_to_findings((f0, f1), crossing_inv)

    # Ambiguous span (overlapping findings both contain the claim).
    f1_overlap = ReportFinding(
        artifact_id="art-1",
        ordinal=1,
        finding_id="art-1#finding:1",
        text="Overlapping finding.",
        prose_span=ProseCharSpan(0, 24),
        refs=("ev-2",),
        evidence_ids=("ev-2",),
        passage_tokens=("P2",),
        passage_bindings=(),
        unresolved_refs=(),
    )
    ambiguous_inv = ClaimInventory(
        artifact_id="art-1",
        artifact_kind="research_report",
        source_sha256=SHA_A,
        policy_id="material-claim",
        policy_version="1.0",
        claims=(
            MaterialClaim(
                claim_id="char:0-24",
                text="First finding text here.",
                span=(0, 24),
            ),
        ),
        exclusions=(),
    )
    with pytest.raises(ClaimSpanAlignmentError, match="ambiguous"):
        link_claims_to_findings((f0, f1_overlap), ambiguous_inv)

    # Orphan claim (outside every finding span).
    orphan_inv = ClaimInventory(
        artifact_id="art-1",
        artifact_kind="research_report",
        source_sha256=SHA_A,
        policy_id="material-claim",
        policy_version="1.0",
        claims=(
            MaterialClaim(
                claim_id="char:60-80",
                text="Orphan claim outside findings.",
                span=(60, 80),
            ),
        ),
        exclusions=(),
    )
    with pytest.raises(ClaimSpanAlignmentError, match="not contained"):
        link_claims_to_findings((f0, f1), orphan_inv)


def test_empty_malformed_and_unknown_versions_are_rejected() -> None:
    # Empty raw inputs.
    with pytest.raises(MalformedResearchReportError):
        parse_research_report("", artifact_id="art-1")
    with pytest.raises(MalformedResearchReportError):
        parse_research_report("   ", artifact_id="art-1")
    with pytest.raises(MalformedResearchReportError):
        parse_research_report("{not json", artifact_id="art-1")
    with pytest.raises(MalformedResearchReportError):
        parse_research_report("[]", artifact_id="art-1")

    # Empty object -> missing version discriminator.
    with pytest.raises(UnsupportedReportVersionError):
        parse_research_report("{}", artifact_id="art-1")

    # Unknown / v1 versions.
    for bad_version in ("v1", "v3", ""):
        raw = canonical_json({"literature_review": {"report_version": bad_version}})
        with pytest.raises(UnsupportedReportVersionError):
            parse_research_report(raw, artifact_id="art-1")

    raw_non_str_version = canonical_json({"literature_review": {"report_version": 2}})
    with pytest.raises(MalformedResearchReportError):
        parse_research_report(raw_non_str_version, artifact_id="art-1")

    # Empty findings list in valid v2 report is allowed and produces empty prose/inventory.
    empty_v2 = canonical_json(
        {"literature_review": {"report_version": "v2", "report_findings": []}}
    )
    empty_report = parse_research_report(empty_v2, artifact_id="art-empty")
    assert empty_report.display_text == ""
    assert empty_report.findings == ()
    assert empty_report.inventory.material_claim_count == 0
    assert empty_report.prose_sha256 == hashlib.sha256(b"").hexdigest()
    assert empty_report.raw_artifact_sha256 != empty_report.prose_sha256

    # Missing report_findings in v2.
    with pytest.raises(MalformedResearchReportError):
        parse_research_report(
            canonical_json({"literature_review": {"report_version": "v2"}}),
            artifact_id="art-1",
        )

    # Non-contiguous ordinal.
    bad_ordinal = canonical_json(
        {
            "literature_review": {
                "report_version": "v2",
                "report_findings": [
                    {
                        "ordinal": 2,
                        "text": "Valid finding sentence here.",
                        "refs": ["ev-1"],
                        "evidence_ids": ["ev-1"],
                        "passage_tokens": ["P1"],
                        "passage_bindings": [_passage()],
                        "unresolved_refs": [],
                    }
                ],
            }
        }
    )
    with pytest.raises(MalformedResearchReportError, match="ordinal"):
        parse_research_report(bad_ordinal, artifact_id="art-1")

    # Digest mismatch check.
    with pytest.raises(MalformedResearchReportError, match="digest"):
        parse_research_report(
            empty_v2,
            artifact_id="art-empty",
            expected_raw_artifact_sha256="0" * 64,
        )


def test_passage_descriptor_rejects_excerpt_bodies_and_bad_locators() -> None:
    for forbidden_key in (
        "text",
        "excerpt",
        "excerpt_text",
        "content",
        "body",
        "snippet",
    ):
        bad = {
            **_passage(),
            forbidden_key: "Duplicated excerpt body must not be stored.",
        }
        with pytest.raises(MalformedResearchReportError, match="excerpt"):
            PassageDescriptor.from_dict(bad)

    with pytest.raises(MalformedResearchReportError, match="locator"):
        PassageDescriptor.from_dict(_passage(locator="bytes:50-10"))

    with pytest.raises(MalformedResearchReportError, match="locator"):
        PassageDescriptor.from_dict(_passage(locator="page:2"))

    with pytest.raises(MalformedResearchReportError, match="excerpt_sha256"):
        PassageDescriptor.from_dict(_passage(excerpt_sha256="not-a-sha256"))


@pytest.mark.asyncio
async def test_worker_seam_emits_typed_report_findings_for_v2_and_not_v1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-worker v2 output carries report_findings before canonical serialization,
    preserving existing keys and worker nesting; v1 output is unchanged."""
    src_1 = {
        "id": "2401.00001",
        "source": "arxiv",
        "title": "Paper 1",
        "abstract": "Abstract for paper 1.",
        "url": "https://example.org/p1",
        "doi": "10.1000/p1",
        "year": 2024,
        "relevance_score": 0.9,
    }
    src_2 = {
        "id": "2401.00002",
        "source": "arxiv",
        "title": "Paper 2",
        "abstract": "Abstract for paper 2.",
        "url": "https://example.org/p2",
        "doi": "10.1000/p2",
        "year": 2024,
        "relevance_score": 0.8,
    }
    search_result = {
        "success": True,
        "data_source": "mcp_tools",
        "sources": [src_1, src_2],
        "databases_searched": ["arxiv"],
        "search_strategy": "MCP academic search",
        "source_evidence": {
            "recorded": ["ev-1", "ev-2"],
            "failed": [],
            "sources": [
                {"index": 0, "disposition": "recorded", "evidence_id": "ev-1"},
                {"index": 1, "disposition": "recorded", "evidence_id": "ev-2"},
            ],
        },
    }

    def _make_agent(model_reply: str) -> LiteratureReviewAgent:
        mcp = MagicMock()
        mcp.enable_fallback = False
        mcp.search_academic_sources = AsyncMock(return_value=search_result)
        mcp.format_citations = AsyncMock(return_value={"citations": []})
        agent = LiteratureReviewAgent(
            gemini_service=AsyncMock(),
            config={"mcp_integration": mcp},
        )
        monkeypatch.setattr(
            agent, "_send_with_routing", AsyncMock(return_value=(model_reply, 0.9))
        )
        return agent

    # v2 run
    agent_v2 = _make_agent(
        json.dumps(
            {
                "literature_analysis": {
                    "key_findings": [
                        {
                            "finding": "Combined finding cites both passages.",
                            "refs": ["P1", "P2"],
                        },
                    ],
                    "research_gaps": ["Metadata gap should not enter inventory."],
                    "methodologies_used": ["Panel regression"],
                    "quality_assessment": "Strong methodology across studies.",
                }
            }
        )
    )
    v2_prompt_pin = get_agent_prompt_pin("literature_review", report_version="v2")
    assert v2_prompt_pin is not None
    pinned = PinnedVersions(
        workflow_definition_id="wf-1",
        workflow_definition_version="1",
        routing_policy_id="rp-1",
        routing_policy_version="1",
        event_envelope_version="1",
        components=(v2_prompt_pin, get_report_version_pin("v2")),
    )
    task_v2 = AgentTask(
        id="task-v2",
        agent_type="literature_review",
        input_data={"query": "inflation dynamics", "max_sources": 5},
        context={
            "run_id": "run-v2",
            PINNED_VERSIONS_CONTEXT_KEY: pinned,
            REPORT_VERSION_CONTEXT_KEY: "v2",
        },
    )
    res_v2 = await agent_v2.execute(task_v2)
    assert res_v2.status == "success"
    assert res_v2.output["report_version"] == "v2"
    assert "report_findings" in res_v2.output
    assert "finding_sources" in res_v2.output
    assert "key_findings" in res_v2.output

    # Nested worker output round-trips cleanly through parse_research_report.
    nested_json = canonical_json({"literature_review": res_v2.output})
    report = parse_research_report(nested_json, artifact_id="art-worker-1")
    assert len(report.findings) == 1
    assert report.findings[0].text == "Combined finding cites both passages."
    assert report.findings[0].refs == ("ev-1", "ev-2")
    assert report.findings[0].passage_tokens == ("P1", "P2")
    assert report.inventory.material_claim_count == 1

    # v1 run omits report_version and report_findings.
    agent_v1 = _make_agent(
        json.dumps(
            {
                "literature_analysis": {
                    "key_findings": [
                        {"finding": "Legacy v1 finding.", "refs": ["ev-1"]}
                    ],
                    "research_gaps": ["Gap 1"],
                    "methodologies_used": ["Panel"],
                    "quality_assessment": "Strong",
                }
            }
        )
    )
    task_v1 = AgentTask(
        id="task-v1",
        agent_type="literature_review",
        input_data={"query": "inflation dynamics", "max_sources": 5},
        context={},
    )
    res_v1 = await agent_v1.execute(task_v1)
    assert res_v1.status == "success"
    assert "report_version" not in res_v1.output
    assert "report_findings" not in res_v1.output


def test_shared_decoder_citation_handles_and_pin_enforcement() -> None:
    """N3: shared decoder validates digests, markers, pins, handles, and row matching."""
    from types import SimpleNamespace

    from src.core.claims.research_report import (
        INVENTORY_VERSION_METADATA_KEY,
        REPORT_INVENTORY_VERSION,
        REPORT_VERSION_METADATA_KEY,
        build_citation_handle,
        decode_research_report_artifact,
        extract_pinned_report_version,
        match_v2_claim_rows,
        resolve_citation_handle,
        stamp_v2_report_payload,
    )

    finding_text = 'Study "One" lowered risk by twenty percent in adults.'
    raw_payload = {
        "literature_review": {
            "report_version": "v2",
            "report_findings": build_worker_report_findings(
                [
                    {
                        "finding": finding_text,
                        "refs": ["ev-1"],
                        "evidence_ids": ["ev-1"],
                        "passage_tokens": ["P1"],
                        "passage_bindings": [_passage()],
                        "unresolved_refs": [],
                    }
                ]
            ),
        }
    }
    stamped = stamp_v2_report_payload(raw_payload)
    # Does not mutate caller's input
    assert INVENTORY_VERSION_METADATA_KEY not in raw_payload["literature_review"]
    assert (
        stamped["literature_review"][INVENTORY_VERSION_METADATA_KEY]
        == REPORT_INVENTORY_VERSION
    )

    raw_json = canonical_json(stamped)
    digest = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    pin_v2 = {"components": [get_report_version_pin("v2").model_dump(mode="json")]}
    pin_v1 = {"components": [get_report_version_pin("v1").model_dump(mode="json")]}

    assert extract_pinned_report_version(pin_v2) == ("v2", None)
    assert extract_pinned_report_version(pin_v1) == ("v1", None)
    assert extract_pinned_report_version(None) == (None, None)
    assert extract_pinned_report_version(
        {
            "components": [
                {
                    "kind": "policy",
                    "component_id": "research-report:version",
                    "version": "v9",
                }
            ]
        }
    ) == (None, "unknown_pinned_version")

    art = SimpleNamespace(
        artifact_id="art-u1",
        run_id="run-u1",
        kind="research_report",
        status="final",
        content_sha256=digest,
        metadata_={
            "content": raw_json,
            REPORT_VERSION_METADATA_KEY: "v2",
            INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
        },
    )
    decoded = decode_research_report_artifact(art, pinned_versions=pin_v2)
    assert decoded.status == "v2"
    assert decoded.report is not None
    assert decoded.inventory_version == REPORT_INVENTORY_VERSION

    # Opaque citation handle round-trips and rejects unknown handles
    handle = build_citation_handle(
        artifact_id="art-u1",
        raw_artifact_sha256=digest,
        finding_ordinal=0,
        binding_index=0,
    )
    assert handle.startswith("ch_")
    resolved = resolve_citation_handle(decoded.report, handle)
    assert resolved is not None
    assert resolved[0].finding_id == "art-u1#finding:0"
    assert resolved[1].token == "P1"
    assert resolve_citation_handle(decoded.report, "ch_" + "0" * 24) is None

    # v1 pin vs v2 artifact fails closed
    assert (
        decode_research_report_artifact(art, pinned_versions=pin_v1).status
        == "unavailable"
    )

    # Row matching requires exact artifact, projected span, and exact text; rejects duplicates
    claim = decoded.report.inventory.claims[0]
    row_ok = SimpleNamespace(
        artifact_id="art-u1", claim_id=claim.claim_id, claim_text=claim.text
    )
    row_wrong_art = SimpleNamespace(
        artifact_id="art-other", claim_id=claim.claim_id, claim_text=claim.text
    )
    row_wrong_text = SimpleNamespace(
        artifact_id="art-u1", claim_id=claim.claim_id, claim_text="Different text."
    )
    assert match_v2_claim_rows(
        [row_ok, row_wrong_art, row_wrong_text], report=decoded.report
    ) == {claim.claim_id: row_ok}
    assert match_v2_claim_rows([row_ok, row_ok], report=decoded.report) == {}


def test_shared_decoder_rejects_unpinned_v2_and_malformed_legacy() -> None:
    """N3: v2 requires matching trusted v2 pin; legacy requires valid JSON object."""
    from types import SimpleNamespace

    from src.core.claims.research_report import (
        INVENTORY_VERSION_METADATA_KEY,
        REPORT_INVENTORY_VERSION,
        REPORT_VERSION_METADATA_KEY,
        decode_research_report_artifact,
        stamp_v2_report_payload,
    )

    def _make_art(raw: str, extra_meta: dict[str, Any] | None = None) -> Any:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return SimpleNamespace(
            artifact_id="art-u2",
            run_id="run-u2",
            kind="research_report",
            status="final",
            content_sha256=digest,
            metadata_={"content": raw, **(extra_meta or {})},
        )

    pin_v2 = {"components": [get_report_version_pin("v2").model_dump(mode="json")]}
    pin_v1 = {"components": [get_report_version_pin("v1").model_dump(mode="json")]}
    pin_empty: dict[str, list[object]] = {"components": []}

    stamped = stamp_v2_report_payload(
        {
            "literature_review": {
                "report_version": "v2",
                "report_findings": build_worker_report_findings(
                    [
                        {
                            "finding": "Study showed positive outcome.",
                            "refs": ["ev-1"],
                            "evidence_ids": ["ev-1"],
                            "passage_tokens": ["P1"],
                            "passage_bindings": [_passage()],
                            "unresolved_refs": [],
                        }
                    ]
                ),
            }
        }
    )
    v2_meta = {
        REPORT_VERSION_METADATA_KEY: "v2",
        INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
    }
    v2_art = _make_art(canonical_json(stamped), v2_meta)

    # Positive controls: pinned v2 and valid legacy JSON object
    ok_v2 = decode_research_report_artifact(v2_art, pinned_versions=pin_v2)
    assert ok_v2.status == "v2"
    assert ok_v2.reason is None
    assert ok_v2.report is not None

    legacy_art = _make_art(canonical_json({"summary": "Legacy report."}))
    ok_legacy = decode_research_report_artifact(legacy_art, pinned_versions=None)
    assert ok_legacy.status == "legacy"
    assert ok_legacy.reason is None
    assert ok_legacy.parsed == {"summary": "Legacy report."}
    assert (
        decode_research_report_artifact(legacy_art, pinned_versions=pin_v1).status
        == "legacy"
    )

    # Blocker 1: versioned v2 rejected when trusted report pin is missing or mismatched
    no_snap = decode_research_report_artifact(v2_art, pinned_versions=None)
    assert no_snap.status == "unavailable"
    assert no_snap.reason == "missing_pinned_version"

    no_pin = decode_research_report_artifact(v2_art, pinned_versions=pin_empty)
    assert no_pin.status == "unavailable"
    assert no_pin.reason == "missing_pinned_version"

    wrong_pin = decode_research_report_artifact(v2_art, pinned_versions=pin_v1)
    assert wrong_pin.status == "unavailable"
    assert wrong_pin.reason == "inconsistent_pinned_version"

    # Marker-reason semantics preserved even when snapshot/pin is missing
    unknown_v_art = _make_art(
        canonical_json(
            {
                "literature_review": {
                    "report_version": "v99",
                    "inventory_version": REPORT_INVENTORY_VERSION,
                    "report_findings": [],
                }
            }
        ),
        {
            REPORT_VERSION_METADATA_KEY: "v99",
            INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
        },
    )
    unknown_res = decode_research_report_artifact(unknown_v_art, pinned_versions=None)
    assert unknown_res.status == "unavailable"
    assert unknown_res.reason == "unknown_report_version"

    missing_meta_art = _make_art(canonical_json(stamped))
    missing_meta_res = decode_research_report_artifact(
        missing_meta_art, pinned_versions=None
    )
    assert missing_meta_res.status == "unavailable"
    assert missing_meta_res.reason == "missing_expected_version_marker"

    # Blocker 2: invalid JSON and non-object legacy payloads rejected
    bad_json_art = _make_art("{not valid json")
    bad_json_res = decode_research_report_artifact(bad_json_art, pinned_versions=None)
    assert bad_json_res.status == "unavailable"
    assert bad_json_res.reason == "invalid_json"
    assert (
        decode_research_report_artifact(bad_json_art, pinned_versions=pin_v1).reason
        == "invalid_json"
    )

    for non_obj_raw in ('["a", "b"]', "[]", "null", '"plain string"', "42"):
        non_obj_art = _make_art(non_obj_raw)
        non_obj_res = decode_research_report_artifact(non_obj_art, pinned_versions=None)
        assert non_obj_res.status == "unavailable"
        assert non_obj_res.reason == "malformed_report"

    # Marker-reason semantics preserved for v2-pinned non-object payload
    v2_pinned_array = decode_research_report_artifact(
        _make_art("[]"), pinned_versions=pin_v2
    )
    assert v2_pinned_array.status == "unavailable"
    assert v2_pinned_array.reason == "missing_expected_version_marker"


def test_extract_pinned_report_version_validates_policy_pin_content_sha256() -> None:
    """Trusted policy pin must carry the exact SHA-256 digest matching its version."""
    from types import SimpleNamespace

    from src.core.claims.research_report import (
        INVENTORY_VERSION_METADATA_KEY,
        REPORT_INVENTORY_VERSION,
        REPORT_VERSION_METADATA_KEY,
        decode_research_report_artifact,
        extract_pinned_report_version,
        stamp_v2_report_payload,
    )

    v1_pin = get_report_version_pin("v1").model_dump(mode="json")
    v2_pin = get_report_version_pin("v2").model_dump(mode="json")

    assert extract_pinned_report_version({"components": [v1_pin]}) == ("v1", None)
    assert extract_pinned_report_version({"components": [v2_pin]}) == ("v2", None)

    # Missing, None, or non-sha256 content_sha256 fails closed as malformed.
    for bad_hash in (None, "", "not-a-sha256", "A" * 64, 123):
        pin_missing = {
            "components": [
                {
                    "kind": "policy",
                    "component_id": "research-report:version",
                    "version": "v2",
                    **({} if bad_hash is None else {"content_sha256": bad_hash}),
                }
            ]
        }
        assert extract_pinned_report_version(pin_missing) == (
            None,
            "malformed_pinned_version",
        )

    # Tampered or cross-version sha256 fails closed as inconsistent.
    tampered_v2 = {
        "components": [
            {
                **v2_pin,
                "content_sha256": "0" * 64,
            }
        ]
    }
    swapped_v1_digest_on_v2 = {
        "components": [
            {
                **v2_pin,
                "content_sha256": v1_pin["content_sha256"],
            }
        ]
    }
    assert extract_pinned_report_version(tampered_v2) == (
        None,
        "inconsistent_pinned_version",
    )
    assert extract_pinned_report_version(swapped_v1_digest_on_v2) == (
        None,
        "inconsistent_pinned_version",
    )

    # Shared decoder rejects v2 artifact when pin digest is missing or tampered.
    stamped = stamp_v2_report_payload(
        {
            "literature_review": {
                "report_version": "v2",
                "report_findings": build_worker_report_findings(
                    [
                        {
                            "finding": "Study showed positive outcome.",
                            "refs": ["ev-1"],
                            "evidence_ids": ["ev-1"],
                            "passage_tokens": ["P1"],
                            "passage_bindings": [_passage()],
                            "unresolved_refs": [],
                        }
                    ]
                ),
            }
        }
    )
    raw_json = canonical_json(stamped)
    art = SimpleNamespace(
        artifact_id="art-pin-sha",
        run_id="run-pin-sha",
        kind="research_report",
        media_type="application/json",
        status="final",
        content_sha256=hashlib.sha256(raw_json.encode("utf-8")).hexdigest(),
        metadata_={
            "content": raw_json,
            REPORT_VERSION_METADATA_KEY: "v2",
            INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
        },
    )
    assert (
        decode_research_report_artifact(art, pinned_versions=tampered_v2).reason
        == "inconsistent_pinned_version"
    )
    assert (
        decode_research_report_artifact(
            art,
            pinned_versions={
                "components": [
                    {
                        "kind": "policy",
                        "component_id": "research-report:version",
                        "version": "v2",
                    }
                ]
            },
        ).reason
        == "malformed_pinned_version"
    )


def test_shared_decoder_preserves_historical_explicit_text_plain_and_denies_malformed() -> (
    None
):
    """Historical digest-verified text/plain without v2 pins, JSON, or markers decodes as legacy."""
    from types import SimpleNamespace

    from src.core.claims.research_report import (
        INVENTORY_VERSION_METADATA_KEY,
        REPORT_INVENTORY_VERSION,
        REPORT_VERSION_METADATA_KEY,
        decode_research_report_artifact,
    )

    pin_v1 = {"components": [get_report_version_pin("v1").model_dump(mode="json")]}
    pin_v2 = {"components": [get_report_version_pin("v2").model_dump(mode="json")]}

    def _make_art(
        raw: str,
        *,
        media_type: str | None = "text/plain",
        extra_meta: dict[str, Any] | None = None,
        digest_override: str | None = None,
    ) -> Any:
        digest = (
            digest_override
            if digest_override is not None
            else hashlib.sha256(raw.encode("utf-8")).hexdigest()
        )
        return SimpleNamespace(
            artifact_id="art-plain",
            run_id="run-plain",
            kind="research_report",
            media_type=media_type,
            status="final",
            content_sha256=digest,
            metadata_={"content": raw, **(extra_meta or {})},
        )

    prose = "Aspirin reduced stroke risk by 18 percent."
    expected_sha = hashlib.sha256(prose.encode("utf-8")).hexdigest()

    # Explicit text/plain (with or without charset parameter) without v2 pins or markers succeeds.
    for mt in ("text/plain", "text/plain; charset=utf-8", "TEXT/PLAIN"):
        decoded = decode_research_report_artifact(
            _make_art(prose, media_type=mt), pinned_versions=None
        )
        assert decoded.status == "legacy"
        assert decoded.is_available is True
        assert decoded.raw_text == prose
        assert decoded.parsed is None
        assert decoded.content_sha256 == expected_sha

    # Also allowed under v1 pin.
    assert (
        decode_research_report_artifact(
            _make_art(prose, media_type="text/plain"), pinned_versions=pin_v1
        ).status
        == "legacy"
    )

    # Cryptographic digest check remains enforced for text/plain.
    bad_digest = decode_research_report_artifact(
        _make_art(prose, media_type="text/plain", digest_override="0" * 64),
        pinned_versions=None,
    )
    assert bad_digest.status == "unavailable"
    assert bad_digest.reason == "digest_mismatch"

    # Non-text/plain or missing media_type with plain prose fails closed.
    for bad_mt in (None, "", "application/json", "text/markdown"):
        res = decode_research_report_artifact(
            _make_art(prose, media_type=bad_mt), pinned_versions=None
        )
        assert res.status == "unavailable"
        assert res.reason == "invalid_json"

    # v2 pin rejects plain text.
    v2_plain = decode_research_report_artifact(
        _make_art(prose, media_type="text/plain"), pinned_versions=pin_v2
    )
    assert v2_plain.status == "unavailable"
    assert v2_plain.reason == "missing_expected_version_marker"

    # Any metadata markers (valid or malformed) on text/plain fail closed.
    for marker_meta in (
        {REPORT_VERSION_METADATA_KEY: "v2"},
        {REPORT_VERSION_METADATA_KEY: 123},
        {REPORT_VERSION_METADATA_KEY: None},
        {INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION},
        {INVENTORY_VERSION_METADATA_KEY: None},
    ):
        marked = decode_research_report_artifact(
            _make_art(prose, media_type="text/plain", extra_meta=marker_meta),
            pinned_versions=None,
        )
        assert marked.status == "unavailable"

    # Malformed JSON remains denied even with text/plain media_type.
    for bad_json in ("{not valid json", '{"report_version": "v2"', "[1, 2", "   "):
        res = decode_research_report_artifact(
            _make_art(bad_json, media_type="text/plain"), pinned_versions=None
        )
        assert res.status == "unavailable"
        assert res.reason == "invalid_json"

    # Canonical JSON serialization metadata denies plain prose fallback.
    serialized_plain = decode_research_report_artifact(
        _make_art(
            prose,
            media_type="text/plain",
            extra_meta={"serialization": "canonical_json"},
        ),
        pinned_versions=None,
    )
    assert serialized_plain.status == "unavailable"
    assert serialized_plain.reason == "invalid_json"

    # Valid non-object JSON on text/plain still fails closed as malformed_report.
    for non_obj in ("[]", "42", '"just a string"'):
        res = decode_research_report_artifact(
            _make_art(non_obj, media_type="text/plain"), pinned_versions=None
        )
        assert res.status == "unavailable"
        assert res.reason == "malformed_report"


def test_passage_descriptor_has_resolvable_locator_requires_excerpt_sha256() -> None:
    """has_resolvable_locator must align with evidence_service._cited_passage_request."""
    full = PassageDescriptor.from_dict(
        _passage(snapshot_id="snap-1", locator="bytes:10-40", excerpt_sha256=SHA_A)
    )
    assert full.has_resolvable_locator is True

    no_digest = PassageDescriptor.from_dict(
        _passage(snapshot_id="snap-1", locator="bytes:10-40", excerpt_sha256=None)
    )
    assert no_digest.has_resolvable_locator is False

    no_locator = PassageDescriptor.from_dict(
        _passage(snapshot_id="snap-1", locator=None, excerpt_sha256=SHA_A)
    )
    assert no_locator.has_resolvable_locator is False

    no_snapshot = PassageDescriptor.from_dict(
        _passage(snapshot_id=None, locator="bytes:10-40", excerpt_sha256=SHA_A)
    )
    assert no_snapshot.has_resolvable_locator is False


def test_parse_research_report_rejects_inconsistent_v2_bindings() -> None:
    """v2 parser and builder reject mismatched refs, evidence_ids, tokens, and descriptors."""
    p1_a = _passage(label="P1", source_ref="A", evidence_id="ev-A")
    p2_b = _passage(label="P2", source_index=2, source_ref="B", evidence_id="ev-B")
    p1_b_ref = _passage(label="P1", source_ref="B", evidence_id="ev-A")
    p1_b_ev = _passage(label="P1", source_ref="A", evidence_id="ev-B")
    p1_no_ev = _passage(label="P1", source_ref="A", evidence_id=None)

    bad_entries: list[tuple[str, dict[str, Any]]] = [
        (
            "passage_tokens",
            {
                "refs": ["A"],
                "evidence_ids": ["ev-A"],
                "passage_tokens": ["P1"],
                "passage_bindings": [p2_b],
            },
        ),
        (
            "refs",
            {
                "refs": ["A"],
                "evidence_ids": ["ev-A"],
                "passage_tokens": ["P1"],
                "passage_bindings": [p1_b_ref],
            },
        ),
        (
            "evidence_ids",
            {
                "refs": ["A"],
                "evidence_ids": ["ev-A"],
                "passage_tokens": ["P1"],
                "passage_bindings": [p1_b_ev],
            },
        ),
        (
            "passage_tokens",
            {
                "refs": ["A"],
                "evidence_ids": ["ev-A"],
                "passage_tokens": ["P1"],
                "passage_bindings": [p1_a, p2_b],
            },
        ),
        (
            "refs",
            {
                "refs": ["A", "B"],
                "evidence_ids": ["ev-A"],
                "passage_tokens": ["P1"],
                "passage_bindings": [p1_a],
            },
        ),
        (
            "evidence_ids",
            {
                "refs": ["A"],
                "evidence_ids": ["ev-A", "ev-B"],
                "passage_tokens": ["P1"],
                "passage_bindings": [p1_a],
            },
        ),
        (
            "evidence_ids",
            {
                "refs": ["A"],
                "evidence_ids": ["ev-A"],
                "passage_tokens": ["P1"],
                "passage_bindings": [p1_no_ev],
            },
        ),
        (
            "evidence_ids",
            {
                "refs": ["A"],
                "evidence_ids": [],
                "passage_tokens": ["P1"],
                "passage_bindings": [p1_a],
            },
        ),
        (
            "passage_tokens",
            {
                "refs": ["A"],
                "evidence_ids": ["ev-A"],
                "passage_tokens": ["P1"],
                "passage_bindings": [],
            },
        ),
        (
            "duplicate",
            {
                "refs": ["A"],
                "evidence_ids": ["ev-A"],
                "passage_tokens": ["P1", "P1"],
                "passage_bindings": [p1_a, p1_a],
            },
        ),
    ]

    for expected_match, fields in bad_entries:
        raw_report = canonical_json(
            {
                "literature_review": {
                    "report_version": "v2",
                    "report_findings": [
                        {
                            "ordinal": 0,
                            "text": "Finding with inconsistent binding metadata.",
                            "unresolved_refs": [],
                            **fields,
                        }
                    ],
                }
            }
        )
        with pytest.raises(MalformedResearchReportError, match=expected_match):
            parse_research_report(raw_report, artifact_id="art-bad-binding")

        with pytest.raises(MalformedResearchReportError, match=expected_match):
            build_worker_report_findings(
                [
                    {
                        "finding": "Finding with inconsistent binding metadata.",
                        "unresolved_refs": [],
                        **fields,
                    }
                ]
            )


def test_parse_research_report_preserves_valid_shared_refs_duplicate_evidence_and_unresolved() -> (
    None
):
    """Valid shared refs, duplicate evidence across passages, None evidence_id, and unresolved refs pass."""
    p1_shared = _passage(
        label="P1",
        source_index=1,
        passage_index=1,
        source_ref="S1",
        evidence_id="ev-1",
    )
    p2_shared = _passage(
        label="P2",
        source_index=1,
        passage_index=2,
        source_ref="S1",
        evidence_id="ev-1",
    )
    p3_no_ev = _passage(
        label="P3",
        source_index=2,
        passage_index=1,
        source_ref="S2",
        evidence_id=None,
    )
    payload = _nested_v2_payload(
        [
            _finding_source(
                "Two passages from one source share ref and evidence_id.",
                refs=["S1"],
                evidence_ids=["ev-1"],
                passage_tokens=["P1", "P2"],
                passage_bindings=[p1_shared, p2_shared],
                unresolved_refs=[
                    {
                        "ref": "S1",
                        "reason": "ambiguous_source_ref",
                        "candidate_tokens": ["P1", "P2"],
                    }
                ],
            ),
            _finding_source(
                "Passage without evidence_id keeps empty evidence_ids.",
                refs=["S2"],
                evidence_ids=[],
                passage_tokens=["P3"],
                passage_bindings=[p3_no_ev],
            ),
            _finding_source(
                "Unresolved-only finding with no bound passages remains valid.",
                refs=[],
                evidence_ids=[],
                passage_tokens=[],
                passage_bindings=[],
                unresolved_refs=[
                    {
                        "ref": "S3",
                        "reason": "ambiguous_source_ref",
                        "candidate_tokens": ["P4", "P5"],
                    }
                ],
            ),
        ]
    )
    report = parse_research_report(canonical_json(payload), artifact_id="art-valid")
    assert len(report.findings) == 3
    assert report.findings[0].refs == ("S1",)
    assert report.findings[0].evidence_ids == ("ev-1",)
    assert report.findings[0].passage_tokens == ("P1", "P2")
    assert len(report.findings[0].unresolved_refs) == 1
    assert report.findings[1].evidence_ids == ()
    assert report.findings[2].passage_bindings == ()
    assert len(report.findings[2].unresolved_refs) == 1

    from tests.helpers.v2_report_fixtures import make_v2_literature_review_payload

    helper_payload = make_v2_literature_review_payload(
        ["Helper fixture finding parses cleanly."]
    )
    helper_report = parse_research_report(
        canonical_json(helper_payload), artifact_id="art-helper"
    )
    assert helper_report.findings[0].refs == ("S1",)
    assert helper_report.findings[0].passage_tokens == ("S1:P1",)
    assert helper_report.findings[0].evidence_ids == ("ev-1",)


def test_legacy_v1_pin_without_digest_is_backwards_compatible_but_v2_and_bad_digests_fail() -> (
    None
):
    """Legacy v1 policy pins with content_sha256=None decode legacy reports; bad/v2 missing digests fail."""
    from types import SimpleNamespace

    from src.core.claims.research_report import (
        INVENTORY_VERSION_METADATA_KEY,
        REPORT_INVENTORY_VERSION,
        REPORT_VERSION_METADATA_KEY,
        decode_research_report_artifact,
        extract_pinned_report_version,
        stamp_v2_report_payload,
    )

    v1_pin_no_key = {
        "components": [
            {
                "kind": "policy",
                "component_id": "research-report:version",
                "version": "v1",
            }
        ]
    }
    v1_pin_none = {
        "components": [
            {
                "kind": "policy",
                "component_id": "research-report:version",
                "version": "v1",
                "content_sha256": None,
            }
        ]
    }
    assert extract_pinned_report_version(v1_pin_no_key) == ("v1", None)
    assert extract_pinned_report_version(v1_pin_none) == ("v1", None)

    # Incorrect or malformed present digests on v1 still fail closed.
    v2_pin = get_report_version_pin("v2").model_dump(mode="json")
    for bad_present in ("", "not-a-sha256", "A" * 64, 123):
        assert extract_pinned_report_version(
            {
                "components": [
                    {
                        "kind": "policy",
                        "component_id": "research-report:version",
                        "version": "v1",
                        "content_sha256": bad_present,
                    }
                ]
            }
        ) == (None, "malformed_pinned_version")
    for wrong_sha in ("0" * 64, v2_pin["content_sha256"]):
        assert extract_pinned_report_version(
            {
                "components": [
                    {
                        "kind": "policy",
                        "component_id": "research-report:version",
                        "version": "v1",
                        "content_sha256": wrong_sha,
                    }
                ]
            }
        ) == (None, "inconsistent_pinned_version")

    # v2 pin with None or omitted content_sha256 still fails closed.
    for v2_missing in (
        {"kind": "policy", "component_id": "research-report:version", "version": "v2"},
        {
            "kind": "policy",
            "component_id": "research-report:version",
            "version": "v2",
            "content_sha256": None,
        },
    ):
        assert extract_pinned_report_version({"components": [v2_missing]}) == (
            None,
            "malformed_pinned_version",
        )

    # Decoder accepts legacy artifact under v1 pin with missing/None digest.
    legacy_raw = canonical_json({"literature_review": {"key_findings": ["Legacy."]}})
    legacy_art = SimpleNamespace(
        artifact_id="art-legacy-v1",
        run_id="run-legacy-v1",
        kind="research_report",
        media_type="application/json",
        status="final",
        content_sha256=hashlib.sha256(legacy_raw.encode("utf-8")).hexdigest(),
        metadata_={"content": legacy_raw},
    )
    for pin in (v1_pin_no_key, v1_pin_none):
        decoded = decode_research_report_artifact(legacy_art, pinned_versions=pin)
        assert decoded.status == "legacy"
        assert decoded.reason is None

    # Decoder still rejects v2 artifact under v1 pin with missing digest.
    v2_stamped = stamp_v2_report_payload(
        {
            "literature_review": {
                "report_version": "v2",
                "report_findings": build_worker_report_findings(
                    [
                        {
                            "finding": "Study showed positive outcome.",
                            "refs": ["ev-1"],
                            "evidence_ids": ["ev-1"],
                            "passage_tokens": ["P1"],
                            "passage_bindings": [_passage()],
                            "unresolved_refs": [],
                        }
                    ]
                ),
            }
        }
    )
    v2_raw = canonical_json(v2_stamped)
    v2_art = SimpleNamespace(
        artifact_id="art-v2-vs-v1",
        run_id="run-v2-vs-v1",
        kind="research_report",
        media_type="application/json",
        status="final",
        content_sha256=hashlib.sha256(v2_raw.encode("utf-8")).hexdigest(),
        metadata_={
            "content": v2_raw,
            REPORT_VERSION_METADATA_KEY: "v2",
            INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
        },
    )
    mismatch = decode_research_report_artifact(v2_art, pinned_versions=v1_pin_none)
    assert mismatch.status == "unavailable"
    assert mismatch.reason == "inconsistent_pinned_version"


def test_global_token_bindings_allow_identical_reuse_and_reject_conflicts() -> None:
    """Identical reuse of a passage token across findings passes; conflicting redefinitions fail."""
    p1 = _passage(
        label="P1",
        source_index=1,
        passage_index=1,
        source_ref="ev-1",
        evidence_id="ev-1",
        snapshot_id="snap-1",
        locator="bytes:100-180",
        excerpt_sha256=SHA_A,
    )
    valid_sources = [
        _finding_source(
            "First finding cites the shared passage cleanly.",
            refs=["ev-1"],
            evidence_ids=["ev-1"],
            passage_tokens=["P1"],
            passage_bindings=[p1],
        ),
        _finding_source(
            "Second finding reuses the exact same passage token.",
            refs=["ev-1"],
            evidence_ids=["ev-1"],
            passage_tokens=["P1"],
            passage_bindings=[dict(p1)],
        ),
    ]
    built = build_worker_report_findings(valid_sources)
    report = parse_research_report(
        canonical_json(_nested_v2_payload(valid_sources)),
        artifact_id="art-shared-ok",
    )
    assert len(built) == 2
    assert report.findings[0].passage_bindings == report.findings[1].passage_bindings

    conflicts: list[tuple[dict[str, Any], list[str], list[str]]] = [
        (_passage(label="P1", evidence_id="ev-2"), ["ev-1"], ["ev-2"]),
        (_passage(label="P1", snapshot_id="snap-2"), ["ev-1"], ["ev-1"]),
        (_passage(label="P1", locator="bytes:200-260"), ["ev-1"], ["ev-1"]),
        (_passage(label="P1", excerpt_sha256=SHA_B), ["ev-1"], ["ev-1"]),
        (_passage(label="P1", source_ref="ev-2"), ["ev-2"], ["ev-1"]),
        (_passage(label="P1", page=2), ["ev-1"], ["ev-1"]),
    ]

    for conflicting_p1, refs, evidence_ids in conflicts:
        bad_sources = [
            _finding_source(
                "First finding binds P1 to original evidence.",
                refs=["ev-1"],
                evidence_ids=["ev-1"],
                passage_tokens=["P1"],
                passage_bindings=[p1],
            ),
            _finding_source(
                "Second finding redefines P1 with conflicting metadata.",
                refs=refs,
                evidence_ids=evidence_ids,
                passage_tokens=["P1"],
                passage_bindings=[conflicting_p1],
            ),
        ]
        with pytest.raises(MalformedResearchReportError, match="conflicting"):
            build_worker_report_findings(bad_sources)

        raw_bad = canonical_json(
            {
                "literature_review": {
                    "report_version": RESEARCH_REPORT_V2_VERSION,
                    "report_findings": [
                        {
                            "ordinal": 0,
                            "text": "First finding binds P1 to original evidence.",
                            "refs": ["ev-1"],
                            "evidence_ids": ["ev-1"],
                            "passage_tokens": ["P1"],
                            "passage_bindings": [p1],
                            "unresolved_refs": [],
                        },
                        {
                            "ordinal": 1,
                            "text": "Second finding redefines P1 with conflicting metadata.",
                            "refs": refs,
                            "evidence_ids": evidence_ids,
                            "passage_tokens": ["P1"],
                            "passage_bindings": [conflicting_p1],
                            "unresolved_refs": [],
                        },
                    ],
                }
            }
        )
        with pytest.raises(MalformedResearchReportError, match="conflicting"):
            parse_research_report(raw_bad, artifact_id="art-shared-conflict")
