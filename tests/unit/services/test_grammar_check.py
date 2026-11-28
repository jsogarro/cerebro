"""Unit tests for the core grammar checker service (T1-T4 + protected spans)."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.config import settings
from src.services.grammar_check import (
    DISABLED_RULES,
    MAX_FINDINGS_PER_RULE,
    MAX_FINDINGS_TOTAL,
    MESSAGE_MAX_CHARS,
    REPLACEMENT_MAX_CHARS,
    annotate_markdown,
    annotate_plain,
    apply_patches,
    check_text,
    protected_span_texts,
    protected_spans,
    validate_patch,
)


def _reconstruct(annotated: Any) -> str:
    return "".join(
        item.get("text", item.get("markup", ""))
        for chunk in annotated.chunks
        for item in chunk.items
    )


def _interpreted(annotated: Any) -> str:
    return "".join(
        item["text"] if "text" in item else item.get("interpretAs", "")
        for chunk in annotated.chunks
        for item in chunk.items
    )


def _utf16_offset(text: str, py_index: int) -> int:
    return len(text[:py_index].encode("utf-16-le")) // 2


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _lt_match(
    text: str,
    start: int,
    end: int,
    *,
    rule_id: str = "AGREEMENT_ERROR",
    category_id: str = "GRAMMAR",
    issue_type: str = "grammar",
    message: str = "Possible agreement error.",
    replacements: list[str] | None = None,
    chunk_start: int = 0,
) -> dict[str, Any]:
    local_text = text[chunk_start:]
    local_start = start - chunk_start
    local_end = end - chunk_start
    return {
        "message": message,
        "offset": _utf16_offset(local_text, local_start),
        "length": _utf16_len(local_text[local_start:local_end]),
        "replacements": [{"value": r} for r in (replacements or ["were"])],
        "context": {
            "text": text[max(0, start - 10) : end + 10],
            "offset": 0,
            "length": 1,
        },
        "rule": {
            "id": rule_id,
            "issueType": issue_type,
            "category": {"id": category_id, "name": category_id.title()},
            "urls": [{"value": "https://example.invalid/rule"}],
        },
    }


def _mock_client(
    handler: Any,
) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------
# T1: annotate_plain + chunking
# ---------------------------------------------------------------------------


def test_annotate_plain_roundtrips_exact_raw_text() -> None:
    text = (
        "The results was significant (Smith et al., 2020).\n"
        "See https://example.org/paper and $x + y = 2$ for details.\n\n"
        "Another para-\ngraph with ```code\nblock``` here.\n\n"
        "References\nSmith, J. (2020). Example."
    )
    annotated = annotate_plain(text)
    assert _reconstruct(annotated) == text


def test_annotate_plain_skips_last_references_section_to_end() -> None:
    text = (
        "References\n"
        "This early heading is in prose.\n\n"
        "Main findings was clear.\n\n"
        "References\n"
        "Smith (2020). Title.\n\n"
        "Appendix A\n"
        "After references."
    )
    annotated = annotate_plain(text)
    assert _reconstruct(annotated) == text
    assert annotated.skipped.get("references", 0) >= 1
    second_ref = text.rindex("References")
    assert any(s <= second_ref and e == len(text) for s, e in annotated.skipped_spans)
    prose_pos = text.index("Main findings was clear.")
    assert not any(s <= prose_pos < e for s, e in annotated.skipped_spans)


def test_annotate_plain_marks_citations_math_urls_and_code_fences_as_markup() -> None:
    text = (
        "Prior work (Smith et al., 2020) and (Alpha, 2019; Beta, 2021) showed "
        "that $a^2 + b^2$ and $$E = mc^2$$ and \\(u\\) and \\[v\\] with \\alpha "
        "and \U0001d400\U0001d401 at https://doi.org/10.1000/xyz123.\n"
        "```python\nx = 1\n```\n"
        "Done."
    )
    annotated = annotate_plain(text)
    assert _reconstruct(annotated) == text
    for reason in ("citations", "math", "urls", "code"):
        assert annotated.skipped.get(reason, 0) >= 1
    markup_by_raw = {
        item["markup"]: item.get("interpretAs", "")
        for chunk in annotated.chunks
        for item in chunk.items
        if "markup" in item
    }
    assert markup_by_raw.get("$a^2 + b^2$") == "X"
    assert markup_by_raw.get("$$E = mc^2$$") == "X"
    assert markup_by_raw.get("\U0001d400\U0001d401") == "X"
    assert markup_by_raw.get("(Smith et al., 2020)") == ""
    assert markup_by_raw.get("(Alpha, 2019; Beta, 2021)") == ""


def test_annotate_plain_normalizes_single_newlines_and_linebreak_hyphens_without_skipping() -> (
    None
):
    text = "The signifi-\ncant results\nwas clear.\n\nSecond paragraph."
    annotated = annotate_plain(text)
    assert _reconstruct(annotated) == text
    items = [item for chunk in annotated.chunks for item in chunk.items]
    assert {"markup": "-\n", "interpretAs": ""} in items
    assert {"markup": "\n", "interpretAs": " "} in items
    assert annotated.skipped_spans == ()


def test_annotate_plain_chunks_long_text_with_exact_raw_offsets() -> None:
    para = "The experiment yielded clear results across cohorts. " * 4
    text = "\n\n".join(f"Paragraph {i}: {para}" for i in range(12))
    annotated = annotate_plain(text, chunk_size=400)
    assert len(annotated.chunks) >= 3
    assert _reconstruct(annotated) == text
    cursor = 0
    for chunk in annotated.chunks:
        assert chunk.raw_start == cursor
        rebuilt = "".join(
            item.get("text", item.get("markup", "")) for item in chunk.items
        )
        assert rebuilt == text[chunk.raw_start : chunk.raw_end]
        assert chunk.raw_end - chunk.raw_start <= 400
        cursor = chunk.raw_end
    assert cursor == len(text)


def test_annotate_plain_does_not_skip_currency_amounts_as_math() -> None:
    text = "The budget rose from $10 million to $20 million across sites."
    annotated = annotate_plain(text)
    assert annotated.skipped.get("math", 0) == 0


# ---------------------------------------------------------------------------
# T2: annotate_markdown
# ---------------------------------------------------------------------------


def test_annotate_markdown_roundtrips_exact_raw_text() -> None:
    text = (
        "# Study Report\n\n"
        "**Generated:** 2026-11-28\n"
        "**Quality Score:** 0.92\n\n"
        "## Findings\n\n"
        "- The results was clear.\n"
        "  (Confidence: 0.85)\n\n"
        "| Col1 | Col2 |\n"
        "| --- | --- |\n"
        "| 1 | 2 |\n\n"
        "See [the study](https://example.org/s) and `code_id`[^1].\n"
        "![chart](chart.png)\n\n"
        "## References\n\n"
        "- Smith (2020).\n"
    )
    annotated = annotate_markdown(text)
    assert _reconstruct(annotated) == text


def test_annotate_markdown_tracks_section_headings_and_skips_heading_markup() -> None:
    text = "# Title\n\n## Introduction\n\nIntro prose.\n\n### Methods\n\nMethod prose."
    annotated = annotate_markdown(text)
    assert annotated.skipped.get("headings", 0) == 3
    intro_pos = text.index("Intro prose.")
    method_pos = text.index("Method prose.")
    assert annotated.section_at(intro_pos) == "Introduction"
    assert annotated.section_at(method_pos) == "Methods"


def test_annotate_markdown_skips_metadata_confidence_tables_images_footnotes_and_references() -> (
    None
):
    text = (
        "# Report\n\n"
        "**Generated:** 2026-11-28\n"
        "**Quality Score:** 95%\n\n"
        "## Body\n\n"
        "Valid prose here[^1].\n"
        "  (Confidence: 0.90)\n\n"
        "| Metric | Value |\n"
        "| --- | --- |\n"
        "| F1 | 0.9 |\n\n"
        "![fig](fig.png)\n\n"
        "## References\n\n"
        "- Ref entry with bad grammer.\n"
    )
    annotated = annotate_markdown(text)
    for key in (
        "metadata",
        "confidence",
        "tables",
        "images",
        "footnotes",
        "references",
    ):
        assert annotated.skipped.get(key, 0) >= 1, key
    ref_word = text.index("grammer")
    assert any(s <= ref_word < e for s, e in annotated.skipped_spans)


def test_annotate_markdown_checks_link_text_while_skipping_url_and_inline_code() -> (
    None
):
    text = (
        "Read [the results was](https://example.org/x) and run `foo_bar` with **bold**."
    )
    annotated = annotate_markdown(text)
    assert _reconstruct(annotated) == text
    interpreted = _interpreted(annotated)
    assert "](" not in interpreted
    assert "https://example.org/x" not in interpreted
    assert interpreted == "Read the results was and run X with bold."
    link_text_pos = text.index("the results was")
    url_pos = text.index("https://example.org/x")
    code_pos = text.index("`foo_bar`")
    assert not any(s <= link_text_pos < e for s, e in annotated.skipped_spans)
    assert any(s <= url_pos < e for s, e in annotated.skipped_spans)
    assert any(s <= code_pos < e for s, e in annotated.skipped_spans)


@pytest.mark.asyncio
async def test_annotate_markdown_link_followed_by_grammar_issue_preserves_exact_offsets() -> (
    None
):
    text = (
        "See [label](https://example.com/path) and the results was clearly reported, "
        "unlike `[raw](https://ignored.example)` and [`code`](https://example.com/c)."
    )
    annotated = annotate_markdown(text)
    assert _reconstruct(annotated) == text
    interpreted = _interpreted(annotated)
    assert "](" not in interpreted
    assert (
        interpreted == "See label and the results was clearly reported, unlike X and X."
    )

    was_start = text.index("was")
    was_end = was_start + 3
    match = _lt_match(text, was_start, was_end)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"software": {"version": "6.8"}, "matches": [match]}
        )

    async with _mock_client(handler) as client:
        res = await check_text(
            text, annotate_markdown, "en-US", base_url="http://lt.local", client=client
        )

    assert res.status == "checked"
    assert len(res.findings) == 1
    finding = res.findings[0]
    assert (finding.raw_start, finding.raw_end) == (was_start, was_end)
    assert finding.text == text[finding.raw_start : finding.raw_end] == "was"


def test_annotate_plain_and_markdown_handle_crlf_line_endings() -> None:
    plain = (
        "First line\r\nwrapped.\r\n\r\nSecond para.\r\n\r\nReferences\r\nSmith (2020)."
    )
    annotated_plain = annotate_plain(plain)
    assert _reconstruct(annotated_plain) == plain
    assert annotated_plain.skipped.get("references", 0) == 1
    assert (
        _interpreted(annotated_plain)
        == "First line wrapped.\r\n\r\nSecond para.\r\n\r\n"
    )

    md = (
        "## Results\r\n\r\n"
        "The results was clear.\r\n\r\n"
        "## References\r\n\r\n"
        "- Smith (2020).\r\n"
    )
    annotated_md = annotate_markdown(md)
    assert _reconstruct(annotated_md) == md
    assert annotated_md.skipped.get("references", 0) == 1
    assert annotated_md.section_at(md.index("was")) == "Results"


def test_annotate_markdown_preserves_newlines_without_pdf_layout_joins() -> None:
    text = "Line one-\nline two\nline three."
    annotated = annotate_markdown(text)
    items = [item for chunk in annotated.chunks for item in chunk.items]
    assert {"markup": "-\n", "interpretAs": ""} not in items
    assert {"markup": "\n", "interpretAs": " "} not in items


def test_annotate_markdown_list_markers_become_paragraph_breaks() -> None:
    text = "## Findings\n\n- First item\n- Second item\n1. Third item"
    annotated = annotate_markdown(text)
    items = [item for chunk in annotated.chunks for item in chunk.items]
    assert {"markup": "- ", "interpretAs": "\n\n"} in items
    assert {"markup": "1. ", "interpretAs": "\n\n"} in items


# ---------------------------------------------------------------------------
# T3: Grounding + sanitizing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grounding_slices_exact_text_and_sets_severity() -> None:
    text = "The results was clear and teh model worked."
    m1 = _lt_match(
        text,
        text.index("was"),
        text.index("was") + 3,
        rule_id="SUBJECT_VERB_AGREEMENT",
        category_id="GRAMMAR",
        issue_type="grammar",
        replacements=["were"],
    )
    m2 = _lt_match(
        text,
        text.index("teh"),
        text.index("teh") + 3,
        rule_id="MORFOLOGIK_RULE_EN_US",
        category_id="TYPOS",
        issue_type="misspelling",
        message="Possible spelling mistake.",
        replacements=["the"],
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"software": {"version": "6.8"}, "matches": [m1, m2]}
        )

    async with _mock_client(handler) as client:
        res = await check_text(
            text, annotate_plain, "en-US", base_url="http://lt.local", client=client
        )

    assert res.status == "checked"
    assert len(res.findings) == 2
    assert (
        res.findings[0].text
        == text[res.findings[0].raw_start : res.findings[0].raw_end]
        == "was"
    )
    assert res.findings[0].severity == "major"
    assert (
        res.findings[1].text
        == text[res.findings[1].raw_start : res.findings[1].raw_end]
        == "teh"
    )
    assert res.findings[1].severity == "minor"


@pytest.mark.asyncio
async def test_utf16_offset_after_astral_char_slices_correct_word() -> None:
    # Astral character U+1F9EC takes 2 UTF-16 code units but 1 Python code point.
    text = "Sample \U0001f9ec results was clear."
    start = text.index("was")
    end = start + 3
    match = _lt_match(text, start, end)
    # Sanity check: UTF-16 offset differs from Python index by +1.
    assert match["offset"] == start + 1

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"software": {"version": "6.8"}, "matches": [match]}
        )

    async with _mock_client(handler) as client:
        res = await check_text(
            text, annotate_plain, "en-US", base_url="http://lt.local", client=client
        )

    assert len(res.findings) == 1
    finding = res.findings[0]
    assert (finding.raw_start, finding.raw_end) == (start, end)
    assert finding.text == "was"
    assert finding.text == text[finding.raw_start : finding.raw_end]


@pytest.mark.asyncio
async def test_grounding_drops_bad_offset_and_surrogate_mid_offset() -> None:
    text = "A \U0001f9ec test."
    # Offset 3 lands inside the surrogate pair of U+1F9EC (UTF-16 units 2..4).
    bad_matches = [
        {
            "message": "m",
            "offset": -1,
            "length": 2,
            "replacements": [],
            "rule": {"id": "R1", "issueType": "grammar", "category": {"id": "GRAMMAR"}},
        },
        {
            "message": "m",
            "offset": 999,
            "length": 2,
            "replacements": [],
            "rule": {"id": "R1", "issueType": "grammar", "category": {"id": "GRAMMAR"}},
        },
        {
            "message": "m",
            "offset": 3,
            "length": 1,
            "replacements": [],
            "rule": {"id": "R1", "issueType": "grammar", "category": {"id": "GRAMMAR"}},
        },
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"software": {"version": "6.8"}, "matches": bad_matches}
        )

    async with _mock_client(handler) as client:
        res = await check_text(
            text, annotate_plain, "en-US", base_url="http://lt.local", client=client
        )

    assert res.findings == ()
    assert res.dropped["bad_offset"] == 3


@pytest.mark.asyncio
async def test_grounding_drops_finding_overlapping_skipped_span() -> None:
    text = "Results (Smith et al., 2020) are clear."
    start = text.index("Smith")
    match = _lt_match(text, start, start + 5)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"software": {"version": "6.8"}, "matches": [match]}
        )

    async with _mock_client(handler) as client:
        res = await check_text(
            text, annotate_plain, "en-US", base_url="http://lt.local", client=client
        )

    assert res.findings == ()
    assert res.dropped["in_skipped"] == 1


@pytest.mark.asyncio
async def test_grounding_drops_off_page_finding() -> None:
    text = "Page one was bad.\nPage two was fine."
    extracted = ExtractedText(
        text=text,
        pages=(PageSpan(1, 0, 17), PageSpan(2, 18, len(text))),
        text_sha256="a" * 64,
        source_sha256="b" * 64,
    )
    sep_idx = text.index("\n")
    m_sep = _lt_match(text, sep_idx, sep_idx + 1)
    m_p2 = _lt_match(text, text.rindex("was"), text.rindex("was") + 3)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"software": {"version": "6.8"}, "matches": [m_sep, m_p2]}
        )

    async with _mock_client(handler) as client:
        res = await check_text(
            text,
            annotate_plain,
            "en-US",
            base_url="http://lt.local",
            page_of=extracted.page_of,
            client=client,
        )

    assert res.dropped["off_page"] == 1
    assert len(res.findings) == 1
    assert res.findings[0].page == 2


@pytest.mark.asyncio
async def test_grounding_drops_unsafe_rule_category_or_issue_type() -> None:
    text = "The results was clear."
    s = text.index("was")
    bad = [
        _lt_match(text, s, s + 3, rule_id="bad-rule!"),
        _lt_match(text, s, s + 3, category_id="bad cat"),
        _lt_match(text, s, s + 3, issue_type="GRAMMAR_CAPS"),
        _lt_match(text, s, s + 3, rule_id="AGREEMENT\n"),
        _lt_match(text, s, s + 3, category_id="GRAMMAR\n"),
        _lt_match(text, s, s + 3, issue_type="grammar\n"),
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"software": {"version": "6.8"}, "matches": bad}
        )

    async with _mock_client(handler) as client:
        res = await check_text(
            text, annotate_plain, "en-US", base_url="http://lt.local", client=client
        )

    assert res.findings == ()
    assert res.dropped["unsafe_field"] == 6


@pytest.mark.asyncio
async def test_grounding_sanitizes_message_and_replacements_and_drops_url_context() -> (
    None
):
    text = "The results was clear."
    s = text.index("was")
    long_msg = "Check <script>alert(1)</script> https://evil.test " + ("word " * 100)
    reps = [
        "were",
        "is <img src=x>",
        "a" * 150,
        "four",
        "five",
        "six",
        "seven",
    ]
    match = _lt_match(text, s, s + 3, message=long_msg, replacements=reps)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"software": {"version": "6.8"}, "matches": [match]}
        )

    async with _mock_client(handler) as client:
        res = await check_text(
            text, annotate_plain, "en-US", base_url="http://lt.local", client=client
        )

    assert len(res.findings) == 1
    f = res.findings[0]
    assert len(f.message) <= MESSAGE_MAX_CHARS
    assert "<script>" not in f.message
    assert "https://evil.test" not in f.message
    assert len(f.replacements) <= 5
    assert all(len(r) <= REPLACEMENT_MAX_CHARS for r in f.replacements)
    assert all("<img" not in r for r in f.replacements)
    assert not hasattr(f, "url")
    assert not hasattr(f, "context")


@pytest.mark.asyncio
async def test_jargon_drop_and_rule_and_total_caps() -> None:
    # "TalkHier" appears 3 times -> dropped as jargon; "teh" appears once -> kept.
    # Also test per-rule cap (25) and total cap (500).
    tokens = ["TalkHier", "TalkHier", "TalkHier", "teh"] + [f"w{i}" for i in range(600)]
    text = " ".join(tokens)
    matches = []
    # 3 occurrences of TalkHier (misspelling)
    pos = 0
    for _ in range(3):
        idx = text.index("TalkHier", pos)
        matches.append(
            _lt_match(
                text,
                idx,
                idx + len("TalkHier"),
                rule_id="SPELL",
                category_id="TYPOS",
                issue_type="misspelling",
            )
        )
        pos = idx + 1
    teh_idx = text.index("teh")
    matches.append(
        _lt_match(
            text,
            teh_idx,
            teh_idx + 3,
            rule_id="SPELL",
            category_id="TYPOS",
            issue_type="misspelling",
        )
    )
    # 30 findings for RULE_A (capped at 25 -> 5 dropped)
    for i in range(30):
        tok = f"w{i}"
        idx = text.index(tok)
        matches.append(_lt_match(text, idx, idx + len(tok), rule_id="RULE_A"))
    # 520 findings across distinct rules to hit total cap 500
    for i in range(30, 550):
        tok = f"w{i}"
        idx = text.index(tok)
        matches.append(_lt_match(text, idx, idx + len(tok), rule_id=f"RULE_{i // 20}"))

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"software": {"version": "6.8"}, "matches": matches}
        )

    async with _mock_client(handler) as client:
        res = await check_text(
            text, annotate_plain, "en-US", base_url="http://lt.local", client=client
        )

    assert res.dropped["jargon"] == 3
    assert res.dropped["rule_cap"] == 5
    assert len(res.findings) == MAX_FINDINGS_TOTAL
    assert res.dropped["total_cap"] > 0
    assert (
        sum(1 for f in res.findings if f.rule_id == "RULE_A") == MAX_FINDINGS_PER_RULE
    )
    assert any(f.text == "teh" for f in res.findings)
    assert all(f.text != "TalkHier" for f in res.findings)


# ---------------------------------------------------------------------------
# T4: Engine client (httpx.MockTransport)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_text_disabled_when_url_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_CHECK_URL", "")
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"matches": []})

    async with _mock_client(handler) as client:
        res = await check_text(
            "The results was clear.", annotate_plain, "en-US", client=client
        )

    assert res.status == "disabled"
    assert res.reason is None
    assert not called


@pytest.mark.asyncio
async def test_check_text_sends_annotated_data_language_and_disabled_rules() -> None:
    captured: list[dict[str, list[str]]] = []
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        captured.append(parse_qs(request.content.decode()))
        return httpx.Response(200, json={"software": {"version": "6.8"}, "matches": []})

    async with _mock_client(handler) as client:
        res = await check_text(
            "Hello world.",
            annotate_plain,
            "en-GB",
            base_url="http://lt.local/",
            client=client,
        )

    assert res.status == "checked"
    assert res.engine_version == "6.8"
    assert paths == ["/v2/check"]
    form = captured[0]
    assert form["language"] == ["en-GB"]
    assert form["disabledRules"] == [",".join(DISABLED_RULES)]
    payload = json.loads(form["data"][0])
    assert "annotation" in payload


@pytest.mark.asyncio
async def test_unavailable_returns_not_checked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with _mock_client(handler) as client:
        res = await check_text(
            "The results was clear.",
            annotate_plain,
            "en-US",
            base_url="http://lt.local",
            client=client,
        )

    assert res.status == "not_checked"
    assert res.reason == "unavailable"
    assert res.findings == ()


@pytest.mark.asyncio
async def test_invalid_url_and_closed_client_return_not_checked() -> None:
    res_bad_url = await check_text(
        "The results was clear.",
        annotate_plain,
        "en-US",
        base_url="http://[::1",
    )
    assert res_bad_url.status == "not_checked"
    assert res_bad_url.reason == "unavailable"
    assert res_bad_url.findings == ()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"matches": []})

    client = _mock_client(handler)
    await client.aclose()
    res_closed = await check_text(
        "The results was clear.",
        annotate_plain,
        "en-US",
        base_url="http://lt.local",
        client=client,
    )
    assert res_closed.status == "not_checked"
    assert res_closed.reason == "unavailable"
    assert res_closed.findings == ()


@pytest.mark.asyncio
async def test_timeout_returns_not_checked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with _mock_client(handler) as client:
        res = await check_text(
            "The results was clear.",
            annotate_plain,
            "en-US",
            base_url="http://lt.local",
            timeout_s=1.0,
            client=client,
        )

    assert res.status == "not_checked"
    assert res.reason == "timeout"


@pytest.mark.asyncio
async def test_too_long_returns_not_checked_without_calling_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GRAMMAR_MAX_CHARS", 50)
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"matches": []})

    async with _mock_client(handler) as client:
        res = await check_text(
            "a" * 51, annotate_plain, "en-US", base_url="http://lt.local", client=client
        )

    assert res.status == "not_checked"
    assert res.reason == "too_long"
    assert not called


@pytest.mark.asyncio
async def test_multi_chunk_merges_findings_and_attaches_markdown_section() -> None:
    text = (
        "## Intro\n\n"
        + ("Good text. " * 25)
        + "\n\n## Results\n\nThe results was clear."
    )
    was_start = text.index("was")
    was_end = was_start + 3

    def handler(request: httpx.Request) -> httpx.Response:
        form = parse_qs(request.content.decode())
        items = json.loads(form["data"][0])["annotation"]
        chunk_raw = "".join(i.get("text", i.get("markup", "")) for i in items)
        if "was" in chunk_raw:
            local_start = chunk_raw.index("was")
            return httpx.Response(
                200,
                json={
                    "software": {"version": "6.8"},
                    "matches": [_lt_match(chunk_raw, local_start, local_start + 3)],
                },
            )
        return httpx.Response(200, json={"software": {"version": "6.8"}, "matches": []})

    async with _mock_client(handler) as client:
        res = await check_text(
            text,
            lambda t: annotate_markdown(t, chunk_size=200),
            "en-US",
            base_url="http://lt.local",
            client=client,
        )

    assert res.status == "checked"
    assert len(res.findings) == 1
    assert (res.findings[0].raw_start, res.findings[0].raw_end) == (was_start, was_end)
    assert res.findings[0].section == "Results"


# ---------------------------------------------------------------------------
# Protected spans & patches (V4 mutation targets)
# ---------------------------------------------------------------------------


def test_protected_spans_cover_citations_numbers_quotes_urls_and_math_code() -> None:
    text = (
        "The results was significant (Smith et al., 2020), with 42.7% of "
        '"patients who completed the protocol" at https://example.org/p '
        "and $p < 0.05$ plus `code_1`."
    )
    texts = protected_span_texts(text)
    assert "(Smith et al., 2020)" in texts
    assert "42.7%" in texts
    assert '"patients who completed the protocol"' in texts
    assert "https://example.org/p" in texts
    assert "$p < 0.05$" in texts
    assert "`code_1`" in texts
    # Non-protected prose word "was" is outside all protected spans.
    was_pos = text.index("was")
    assert not any(s <= was_pos < e for s, e in protected_spans(text))


def test_patch_applied_at_exact_span() -> None:
    text = "The results was significant (Smith et al., 2020), with 42.7% improving."
    start = text.index("was")
    updated, ok = apply_patches(text, [(start, start + 3, "were")])
    assert ok is True
    assert (
        updated
        == "The results were significant (Smith et al., 2020), with 42.7% improving."
    )


def test_patch_introducing_digit_rejected() -> None:
    assert validate_patch("was", "were 2") == "unsafe_patch"


def test_patch_validation_rejects_unsafe_replacements() -> None:
    assert validate_patch("was", "was") == "unsafe_patch"
    assert validate_patch("was", "were\nnow") == "unsafe_patch"
    assert validate_patch("was", "(Smith, 2020)") == "unsafe_patch"
    assert validate_patch("was", '"were"') == "unsafe_patch"
    assert validate_patch("was", "were [1]") == "unsafe_patch"
    assert validate_patch("was", "a" * 50) == "unsafe_patch"
    assert validate_patch("was", "were <script>x</script>") == "unsafe_patch"
    assert validate_patch("was", "were") is None


def test_postcondition_reverts_section_when_protected_text_changes() -> None:
    text = "The results was significant (Smith et al., 2020), with 42.7% improving."
    # Attempt to patch over the percentage directly
    pct_start = text.index("42.7%")
    updated, ok = apply_patches(text, [(pct_start, pct_start + 5, "fifty percent")])
    assert ok is False
    assert updated == text


def test_protected_spans_include_signed_numbers_and_leading_dot_decimals() -> None:
    text = (
        "Effect was -3.14 (p < .05, r = -.34), gain +2.5%, drop \u221242.7%, "
        "during COVID-19."
    )
    texts = protected_span_texts(text)
    assert "-3.14" in texts
    assert ".05" in texts
    assert "-.34" in texts
    assert "+2.5%" in texts
    assert "\u221242.7%" in texts
    assert "19" in texts
    assert "-19" not in texts
    assert protected_span_texts("Effect was -0.05.") != protected_span_texts(
        "Effect was 0.05."
    )
    assert protected_span_texts("p < .05") != protected_span_texts("p < 05")
