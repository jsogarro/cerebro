"""Tests for Path B paper-loop grammar checking, copyedit_paper, and Q15 revise_paper protection (T7-T8 + Q15)."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, create_autospec

import pytest

from src.agents.communication.talkhier_message import (
    MessageType,
    TalkHierContent,
    TalkHierMessage,
)
from src.agents.models import AgentResult, AgentTask
from src.agents.schemas.research_paper import (
    CopyeditPatch,
    CopyeditPatches,
    PaperReview,
)
from src.agents.supervisors.base_supervisor import SupervisionState
from src.agents.supervisors.research_quality_validator import ResearchQualityValidator
from src.agents.supervisors.research_supervisor import ResearchSupervisor
from src.agents.verification_agent import VerificationAgent
from src.api.services.component_catalog import build_application_component_registry
from src.api.services.real_supervisor_executor import RealSupervisorExecutor
from src.core.config import settings
from src.core.kernel import RegistryEntry, TypedRegistry
from src.core.kernel.component_keys import AGENT_KEYS
from src.models.supervisor_api_models import (
    CoordinationMode,
    SupervisionStrategy,
    WorkerInfo,
    WorkerStatus,
)
from src.services.grammar_check import CheckResult, GrammarFinding, protected_span_texts

SEEDED_INTRO = (
    "The results was significant (Smith et al., 2020), with 42.7% of "
    '"patients who completed the protocol" improving.'
)


class _ConsensusScore:
    def __init__(
        self, overall_score: float = 0.95, evidence_quality: float = 0.92
    ) -> None:
        self.overall_score = overall_score
        self.evidence_quality = evidence_quality


class _ConsensusBuilder:
    async def evaluate_consensus(self, messages: list[Any]) -> _ConsensusScore:
        return _ConsensusScore()


class _CommProtocol:
    def __init__(self) -> None:
        self.consensus_builder = _ConsensusBuilder()


class _FakeGemini:
    def __init__(
        self,
        *,
        reviews: list[PaperReview] | None = None,
        copyedit: CopyeditPatches | Exception | None = None,
        revised_sections: dict[str, str] | None = None,
        draft_sections: dict[str, str] | None = None,
    ) -> None:
        self.reviews = list(reviews or [])
        self.copyedit = copyedit
        self.revised_sections = dict(revised_sections or {})
        self.draft_sections = dict(draft_sections or {})
        self.review_prompts: list[str] = []
        self.copyedit_prompts: list[str] = []
        self.generate_content_prompts: list[str] = []

    async def generate_structured_content(self, prompt: str, schema: type[Any]) -> Any:
        if schema is PaperReview:
            self.review_prompts.append(prompt)
            return self.reviews.pop(0) if len(self.reviews) > 1 else self.reviews[0]
        if schema is CopyeditPatches:
            self.copyedit_prompts.append(prompt)
            if isinstance(self.copyedit, Exception):
                raise self.copyedit
            assert self.copyedit is not None
            return self.copyedit
        raise AssertionError(f"Unexpected schema: {schema}")

    async def generate_content(self, prompt: str) -> str:
        self.generate_content_prompts.append(prompt)
        for section, text in self.revised_sections.items():
            if f"ORIGINAL {section.upper().replace('_', ' ')}:" in prompt:
                return text
        for section, text in self.draft_sections.items():
            if section in prompt.lower():
                return text
        return "Clean academic prose without issues."


def _paper_dict(intro: str = SEEDED_INTRO) -> dict[str, Any]:
    return {
        "title": "The title was intentionally unchecked",
        "abstract": "This study investigates clinical outcomes cleanly.",
        "introduction": intro,
        "literature_review": "Prior studies established baseline effects.",
        "methodology": "We conducted a randomized trial.",
        "findings": "Primary outcomes improved across cohorts.",
        "discussion": "These observations align with prior models.",
        "conclusion": "Future work should evaluate long-term follow-up.",
        "references": ["Smith et al. (2020) was not checked."],
        "revision_count": 0,
    }


def _make_validator(gemini: Any) -> ResearchQualityValidator:
    return ResearchQualityValidator(
        gemini_service=gemini,
        communication_protocol=_CommProtocol(),
        get_agent_type=lambda: "research_supervisor",
        quality_threshold=0.85,
        max_revisions=2,
    )


def _seeded_check(text: str, *_args: Any, **_kwargs: Any) -> CheckResult:
    findings: list[GrammarFinding] = []
    if "The results was" in text:
        idx = text.index("was")
        findings.append(
            GrammarFinding(
                rule_id="SINGULAR_VERB_AFTER_THESE_OR_THOSE",
                category="GRAMMAR",
                issue_type="grammar",
                severity="major",
                raw_start=idx,
                raw_end=idx + 3,
                text="was",
                message="Use plural verb 'were'.",
                replacements=("were",),
            )
        )
    return CheckResult(
        status="checked",
        engine_version="6.8",
        findings=tuple(findings),
        skipped={},
        dropped={},
        checked_chars=len(text),
    )


# ---------------------------------------------------------------------------
# T7: graduate_review grammar check & recording
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_graduate_review_checks_sections_and_records_round_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")
    checked_texts: list[str] = []

    async def fake_check(text: str, *args: Any, **kwargs: Any) -> CheckResult:
        checked_texts.append(text)
        return _seeded_check(text)

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_check
    )
    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.5,
                meets_graduate_standard=True,
                general_feedback="Strong paper.",
            )
        ]
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict())
        }
    )

    await validator.graduate_review({"supervision_state": state})

    # Title and references are NOT checked; abstract..conclusion (7 sections) ARE checked.
    assert len(checked_texts) == 7
    assert all("intentionally unchecked" not in t for t in checked_texts)
    assert all("was not checked" not in t for t in checked_texts)
    # Review prompt has NO grammar block.
    assert "GRAMMAR" not in gemini.review_prompts[0].upper()

    grammar = state.supervision_metadata["grammar"]
    assert grammar["status"] == "checked"
    assert grammar["engine"] == "languagetool"
    assert grammar["engine_version"] == "6.8"
    assert len(grammar["rounds"]) == 1
    r0 = grammar["rounds"][0]
    assert r0["round"] == 0
    assert r0["status"] == "checked"
    assert r0["major"] == 1
    assert r0["minor"] == 0
    assert set(r0["section_hashes"]) == {
        "abstract",
        "introduction",
        "literature_review",
        "methodology",
        "findings",
        "discussion",
        "conclusion",
    }
    assert any(
        f["rule_id"] == "SINGULAR_VERB_AFTER_THESE_OR_THOSE" and f["text"] == "was"
        for f in r0["findings"]
    )


@pytest.mark.asyncio
async def test_grammar_findings_do_not_change_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")

    async def fake_check(text: str, *args: Any, **kwargs: Any) -> CheckResult:
        return _seeded_check(text)

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_check
    )
    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.5,
                meets_graduate_standard=True,
                general_feedback="Ready.",
            )
        ]
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict())
        }
    )

    await validator.graduate_review({"supervision_state": state})
    assert state.supervision_metadata["grammar"]["final"]["major"] == 1
    assert validator.should_revise_paper({"supervision_state": state}) == "accept"


@pytest.mark.asyncio
async def test_graduate_review_completes_when_checker_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")

    async def fake_down(*args: Any, **kwargs: Any) -> CheckResult:
        return CheckResult(status="not_checked", reason="unavailable")

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_down
    )
    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.2,
                meets_graduate_standard=True,
                general_feedback="Good.",
            )
        ]
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict())
        }
    )

    await validator.graduate_review({"supervision_state": state})
    assert (
        state.worker_results["graduate_review"].intermediate_outputs["overall_score"]
        == 9.2
    )
    assert state.supervision_metadata["grammar"]["status"] == "not_checked"
    assert state.supervision_metadata["grammar"]["reason"] == "unavailable"


@pytest.mark.asyncio
async def test_graduate_review_records_disabled_when_url_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "")
    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.1,
                meets_graduate_standard=True,
                general_feedback="Good.",
            )
        ]
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict())
        }
    )

    await validator.graduate_review({"supervision_state": state})
    assert state.supervision_metadata["grammar"]["status"] == "disabled"

    empty_state = SupervisionState(
        worker_results={"draft_paper": TalkHierContent(intermediate_outputs={})}
    )
    await validator.graduate_review({"supervision_state": empty_state})
    assert empty_state.supervision_metadata["grammar"]["status"] == "disabled"


@pytest.mark.asyncio
async def test_graduate_review_degrades_cleanly_on_unexpected_grammar_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")

    async def exploding_check(*args: Any, **kwargs: Any) -> CheckResult:
        raise RuntimeError("unexpected grammar failure")

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", exploding_check
    )
    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.3,
                meets_graduate_standard=True,
                general_feedback="Solid paper.",
            )
        ]
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict())
        }
    )

    await validator.graduate_review({"supervision_state": state})
    assert (
        state.worker_results["graduate_review"].intermediate_outputs["overall_score"]
        == 9.3
    )
    assert state.supervision_metadata["grammar"]["status"] == "not_checked"
    assert state.supervision_metadata["grammar"]["reason"] == "unexpected_error"


@pytest.mark.asyncio
async def test_supervisor_result_and_real_executor_expose_grammar_metadata() -> None:
    supervisor = ResearchSupervisor()
    state_empty = SupervisionState(task_id="t1")
    res_default = await supervisor._build_supervision_result(
        state_empty,
        AgentTask(id="t1", agent_type="research", input_data={}),
        datetime.now(),
    )
    assert res_default.metadata["grammar"] == {"status": "not_run"}

    state_checked = SupervisionState(
        task_id="t2",
        supervision_metadata={
            "grammar": {"status": "checked", "final": {"major": 0, "minor": 1}}
        },
    )
    res_checked = await supervisor._build_supervision_result(
        state_checked,
        AgentTask(id="t2", agent_type="research", input_data={}),
        datetime.now(),
    )
    assert res_checked.metadata["grammar"]["status"] == "checked"

    bridge = MagicMock()
    exec_result = MagicMock()
    exec_result.quality_score = 0.9
    exec_result.execution_time_seconds = 1.0
    exec_result.workers_used = ["literature_review"]
    exec_result.refinement_rounds = 1
    exec_result.agent_result = res_checked
    bridge.executor.execute = AsyncMock(return_value=exec_result)

    executor = RealSupervisorExecutor({"research": ResearchSupervisor}, bridge)
    worker = WorkerInfo(
        worker_id="w1",
        worker_type="literature_review",
        status=WorkerStatus.IDLE,
        capabilities=[],
    )
    out = await executor.execute_with_workers(
        supervisor_type="research",
        task="test query",
        workers=[worker],
        strategy=SupervisionStrategy.DIRECT,
        coordination_mode=CoordinationMode.SEQUENTIAL,
        quality_threshold=0.8,
        timeout_seconds=60,
    )
    assert out["_execution_metadata"]["grammar"]["status"] == "checked"


# ---------------------------------------------------------------------------
# T8: copyedit_paper bounded span-patch node
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_copyedit_paper_applies_bounded_patch_and_rechecks_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")

    async def fake_check(text: str, *args: Any, **kwargs: Any) -> CheckResult:
        return _seeded_check(text)

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_check
    )
    # Seed two findings: G1 is valid ("was" -> "were"), plus an extra unsafe digit patch for G2.
    intro = SEEDED_INTRO + " Teh conclusion stands."

    async def fake_check_two(text: str, *args: Any, **kwargs: Any) -> CheckResult:
        res = _seeded_check(text)
        findings = list(res.findings)
        if "Teh" in text:
            idx = text.index("Teh")
            findings.append(
                GrammarFinding(
                    rule_id="MORFOLOGIK_RULE_EN_US",
                    category="TYPOS",
                    issue_type="misspelling",
                    severity="minor",
                    raw_start=idx,
                    raw_end=idx + 3,
                    text="Teh",
                    message="Possible spelling mistake.",
                    replacements=("The",),
                )
            )
        return CheckResult(
            status="checked",
            engine_version="6.8",
            findings=tuple(findings),
            checked_chars=len(text),
        )

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_check_two
    )

    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.5,
                meets_graduate_standard=True,
                general_feedback="Good.",
            )
        ],
        copyedit=CopyeditPatches(
            patches=[
                CopyeditPatch(id="G1", replacement="were"),
                CopyeditPatch(id="G2", replacement="The 2"),  # unsafe digit!
            ]
        ),
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict(intro))
        }
    )
    before_protected = protected_span_texts(intro)

    await validator.graduate_review({"supervision_state": state})
    await validator.copyedit_paper({"supervision_state": state})

    final_intro = state.worker_results["draft_paper"].intermediate_outputs[
        "introduction"
    ]
    assert "The results were significant" in final_intro
    assert "Teh conclusion stands." in final_intro  # unsafe patch rejected
    assert protected_span_texts(final_intro) == before_protected
    assert "(Smith et al., 2020)" in final_intro
    assert "42.7%" in final_intro
    assert '"patients who completed the protocol"' in final_intro
    assert "G1" in gemini.copyedit_prompts[0]

    grammar = state.supervision_metadata["grammar"]
    assert grammar["status"] == "checked"
    assert grammar["copyedit"]["applied"] == 1
    assert grammar["copyedit"]["rejected"]["unsafe_patch"] == 1
    assert grammar["final"]["major"] == 0
    assert all(
        f["rule_id"] != "SINGULAR_VERB_AFTER_THESE_OR_THOSE"
        for f in grammar["final"]["findings"]
    )

    # Max 1 pass: calling copyedit_paper a second time is a no-op.
    calls_before = len(gemini.copyedit_prompts)
    await validator.copyedit_paper({"supervision_state": state})
    assert len(gemini.copyedit_prompts) == calls_before


@pytest.mark.asyncio
async def test_finding_overlapping_citation_is_ineligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")
    intro = "Prior studies (Smith et al., 2020) confirmed the effect."
    cite_start = intro.index("Smith")

    async def fake_check(text: str, *args: Any, **kwargs: Any) -> CheckResult:
        findings = ()
        if text == intro:
            findings = (
                GrammarFinding(
                    rule_id="CITATION_STYLE",
                    category="GRAMMAR",
                    issue_type="grammar",
                    severity="major",
                    raw_start=cite_start,
                    raw_end=cite_start + 5,
                    text="Smith",
                    message="Some grammar issue inside citation.",
                    replacements=("Smyth",),
                ),
            )
        return CheckResult(
            status="checked",
            engine_version="6.8",
            findings=findings,
            checked_chars=len(text),
        )

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_check
    )
    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.5,
                meets_graduate_standard=True,
                general_feedback="Good.",
            )
        ],
        copyedit=CopyeditPatches(patches=[CopyeditPatch(id="G1", replacement="Smyth")]),
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict(intro))
        }
    )

    await validator.graduate_review({"supervision_state": state})
    await validator.copyedit_paper({"supervision_state": state})

    assert gemini.copyedit_prompts == []
    assert (
        state.worker_results["draft_paper"].intermediate_outputs["introduction"]
        == intro
    )
    assert (
        state.supervision_metadata["grammar"]["copyedit"]["rejected"]["protected"] == 1
    )


@pytest.mark.asyncio
async def test_copyedit_paper_reverts_section_when_postcondition_violated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")
    # Adjacent to a protected span: replacing "with" with "http://evil.org" or creating a new
    # protected span (e.g. a URL or citation) violates protected_span_texts(after) == before.
    # Here we simulate a replacement that slips past validate_patch by monkeypatching validate_patch
    # to return None so we specifically exercise the postcondition revert path in copyedit_paper.
    intro = SEEDED_INTRO

    async def fake_check(text: str, *args: Any, **kwargs: Any) -> CheckResult:
        return _seeded_check(text)

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_check
    )
    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.validate_patch",
        lambda _m, _r: None,
    )
    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.5,
                meets_graduate_standard=True,
                general_feedback="Good.",
            )
        ],
        copyedit=CopyeditPatches(
            patches=[CopyeditPatch(id="G1", replacement="were 99")]
        ),
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict(intro))
        }
    )

    await validator.graduate_review({"supervision_state": state})
    await validator.copyedit_paper({"supervision_state": state})

    assert (
        state.worker_results["draft_paper"].intermediate_outputs["introduction"]
        == intro
    )
    copyedit = state.supervision_metadata["grammar"]["copyedit"]
    assert "introduction" in copyedit["reverted_sections"]
    assert copyedit["rejected"]["protected_changed"] == 1
    assert copyedit["applied"] == 0


@pytest.mark.asyncio
async def test_copyedit_paper_rechecks_stale_section_and_handles_writer_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")
    check_calls: list[str] = []

    async def fake_check(text: str, *args: Any, **kwargs: Any) -> CheckResult:
        check_calls.append(text)
        return _seeded_check(text)

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_check
    )
    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.5,
                meets_graduate_standard=True,
                general_feedback="Good.",
            )
        ],
        copyedit=RuntimeError("writer outage"),
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict())
        }
    )

    await validator.graduate_review({"supervision_state": state})
    # Mutate introduction after review so its sha256 is stale.
    mutated = "The results was mutated after review."
    state.worker_results["draft_paper"].intermediate_outputs["introduction"] = mutated
    calls_before = len(check_calls)

    await validator.copyedit_paper({"supervision_state": state})

    assert len(check_calls) == calls_before + 1
    assert check_calls[-1] == mutated
    assert (
        state.worker_results["draft_paper"].intermediate_outputs["introduction"]
        == mutated
    )
    copyedit = state.supervision_metadata["grammar"]["copyedit"]
    assert copyedit["status"] == "skipped"
    assert copyedit["reason"] == "writer_failed"


@pytest.mark.asyncio
async def test_copyedit_paper_skips_when_checker_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")

    async def fake_down(*args: Any, **kwargs: Any) -> CheckResult:
        return CheckResult(status="not_checked", reason="unavailable")

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_down
    )
    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=9.5,
                meets_graduate_standard=True,
                general_feedback="Good.",
            )
        ],
        copyedit=CopyeditPatches(patches=[CopyeditPatch(id="G1", replacement="were")]),
    )
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=_paper_dict())
        }
    )

    await validator.graduate_review({"supervision_state": state})
    await validator.copyedit_paper({"supervision_state": state})

    assert gemini.copyedit_prompts == []
    assert state.supervision_metadata["grammar"]["copyedit"]["status"] == "skipped"
    assert state.supervision_metadata["grammar"]["copyedit"]["reason"] == "unavailable"


# ---------------------------------------------------------------------------
# Q15: Protected-span postcondition on revise_paper
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_revise_paper_reverts_section_when_citation_or_number_changes() -> None:
    corrupted_intro = (
        "The results were significant (Smith et al., 2021), with 45.0% of "
        '"patients who completed the protocol" improving.'
    )
    clean_abstract = "This study investigates clinical outcomes with enhanced clarity."
    gemini = _FakeGemini(
        revised_sections={
            "introduction": corrupted_intro,
            "abstract": clean_abstract,
        }
    )
    validator = _make_validator(gemini)
    paper = _paper_dict(SEEDED_INTRO)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=paper),
            "graduate_review": TalkHierContent(
                intermediate_outputs={
                    "overall_score": 7.0,
                    "critical_issues": ["Clarify abstract"],
                    "section_reviews": [],
                }
            ),
        }
    )

    await validator.revise_paper({"supervision_state": state})

    revised = state.worker_results["draft_paper"].intermediate_outputs
    # Introduction altered protected citation/number -> reverted verbatim!
    assert revised["introduction"] == SEEDED_INTRO
    # Abstract preserved protected spans (none altered) -> accepted!
    assert revised["abstract"] == clean_abstract
    grammar = state.supervision_metadata["grammar"]
    assert "introduction" in grammar["revision_reverted_sections"]
    assert grammar["revision_rejected"]["protected_changed"] == 1


@pytest.mark.asyncio
async def test_revise_paper_accepts_section_when_protected_spans_are_byte_identical() -> (
    None
):
    safe_revised_intro = (
        "Across cohorts, the results was significant (Smith et al., 2020), with 42.7% of "
        '"patients who completed the protocol" improving markedly.'
    )
    gemini = _FakeGemini(revised_sections={"introduction": safe_revised_intro})
    validator = _make_validator(gemini)
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(
                intermediate_outputs=_paper_dict(SEEDED_INTRO)
            ),
            "graduate_review": TalkHierContent(
                intermediate_outputs={
                    "overall_score": 7.0,
                    "critical_issues": [],
                    "section_reviews": [],
                }
            ),
        }
    )

    await validator.revise_paper({"supervision_state": state})

    revised = state.worker_results["draft_paper"].intermediate_outputs
    assert revised["introduction"] == safe_revised_intro
    assert (
        state.supervision_metadata.get("grammar", {}).get(
            "revision_reverted_sections", []
        )
        == []
    )


@pytest.mark.asyncio
async def test_revise_paper_reverts_section_when_quote_url_or_math_changes() -> None:
    orig = (
        'Participants said "the protocol worked" at https://example.org/study '
        "with $p < 0.05$."
    )
    bad = (
        'Participants said "the protocol succeeded" at https://example.org/study '
        "with $p < 0.05$."
    )
    gemini = _FakeGemini(revised_sections={"findings": bad})
    validator = _make_validator(gemini)
    paper = _paper_dict()
    paper["findings"] = orig
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=paper),
            "graduate_review": TalkHierContent(
                intermediate_outputs={
                    "overall_score": 7.0,
                    "critical_issues": [],
                    "section_reviews": [],
                }
            ),
        }
    )

    await validator.revise_paper({"supervision_state": state})
    assert state.worker_results["draft_paper"].intermediate_outputs["findings"] == orig
    assert (
        "findings"
        in state.supervision_metadata["grammar"]["revision_reverted_sections"]
    )


@pytest.mark.asyncio
async def test_revise_paper_reverts_on_number_sign_flip_or_dropped_leading_dot() -> (
    None
):
    orig_findings = "Mean effect was -0.05 with p < .05 across cohorts."
    orig_discussion = "Reduction was \u221242.7% relative to baseline."
    gemini = _FakeGemini(
        revised_sections={
            "findings": "Mean effect was 0.05 with p < 05 across cohorts.",
            "discussion": "Reduction was 42.7% relative to baseline.",
        }
    )
    validator = _make_validator(gemini)
    paper = _paper_dict()
    paper["findings"] = orig_findings
    paper["discussion"] = orig_discussion
    state = SupervisionState(
        worker_results={
            "draft_paper": TalkHierContent(intermediate_outputs=paper),
            "graduate_review": TalkHierContent(
                intermediate_outputs={
                    "overall_score": 7.0,
                    "critical_issues": [],
                    "section_reviews": [],
                }
            ),
        }
    )

    await validator.revise_paper({"supervision_state": state})
    revised = state.worker_results["draft_paper"].intermediate_outputs
    assert revised["findings"] == orig_findings
    assert revised["discussion"] == orig_discussion
    reverted = state.supervision_metadata["grammar"]["revision_reverted_sections"]
    assert "findings" in reverted
    assert "discussion" in reverted


# ---------------------------------------------------------------------------
# End-to-end Path B LangGraph flow (ResearchSupervisor.execute)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_research_supervisor_graph_routes_accept_through_copyedit_to_consensus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "http://lt.local")

    async def fake_check(text: str, *args: Any, **kwargs: Any) -> CheckResult:
        return _seeded_check(text)

    monkeypatch.setattr(
        "src.agents.supervisors.research_quality_validator.check_text", fake_check
    )

    gemini = _FakeGemini(
        reviews=[
            PaperReview(
                overall_score=7.0,
                meets_graduate_standard=False,
                general_feedback="Needs revision.",
            ),
            PaperReview(
                overall_score=9.5,
                meets_graduate_standard=True,
                general_feedback="Accepted.",
            ),
        ],
        copyedit=CopyeditPatches(patches=[CopyeditPatch(id="G1", replacement="were")]),
        draft_sections={"introduction": SEEDED_INTRO},
        revised_sections={"introduction": SEEDED_INTRO},
    )

    verifier = create_autospec(VerificationAgent, instance=True, spec_set=True)
    verifier.execute = AsyncMock(
        return_value=AgentResult(
            task_id="v1",
            status="completed",
            output={"content": "VERDICT: PASS\nISSUES: None"},
            confidence=0.95,
            execution_time=0.0,
        )
    )
    factory = create_autospec(VerificationAgent, spec_set=True, return_value=verifier)
    registry = TypedRegistry(
        RegistryEntry(
            e.key, factory if e.key == AGENT_KEYS["verification"] else e.component
        )
        for e in build_application_component_registry().entries
    )

    supervisor = ResearchSupervisor(
        gemini_service=gemini,
        cache_client=MagicMock(),
        config={"component_registry": registry, "quality_threshold": 0.5},
    )
    for worker_name in supervisor.worker_definitions:
        supervisor.active_workers[worker_name] = MagicMock()

    async def fake_send(worker: Any, message: TalkHierMessage) -> TalkHierMessage:
        return TalkHierMessage(
            from_agent=message.to_agent,
            to_agent=message.from_agent,
            message_type=MessageType.WORKER_REPORT,
            content=TalkHierContent(
                content=f"{message.to_agent} completed.",
                intermediate_outputs={"sources_found": []},
                confidence_score=0.9,
            ),
        )

    supervisor.communication_protocol = MagicMock()
    supervisor.communication_protocol._send_message_to_agent = AsyncMock(
        side_effect=fake_send
    )
    supervisor.communication_protocol.consensus_builder = _ConsensusBuilder()
    supervisor.quality_validator.communication_protocol = (
        supervisor.communication_protocol
    )

    result = await supervisor.execute(
        AgentTask(
            id="task-e2e",
            agent_type="research",
            input_data={"query": "clinical outcomes"},
        )
    )

    final_paper = result.output["worker_results"]["draft_paper"].intermediate_outputs
    assert final_paper["revision_count"] == 1
    assert "The results were significant" in final_paper["introduction"]
    assert protected_span_texts(final_paper["introduction"]) == protected_span_texts(
        SEEDED_INTRO
    )
    grammar = result.metadata["grammar"]
    assert grammar["status"] == "checked"
    assert len(grammar["rounds"]) == 2
    assert grammar["copyedit"]["applied"] == 1
    assert grammar["final"]["major"] == 0
