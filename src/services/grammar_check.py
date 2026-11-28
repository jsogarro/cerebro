"""Deterministic English grammar and spelling checker backed by LanguageTool.

Annotates plain text and Markdown into LanguageTool's ``AnnotatedText`` payload
so exact character offsets roundtrip back to the original document while
skipping non-prose spans (references, citations, math, code, URLs, tables).
Also provides protected-span extraction and bounded patch validation/application
for the research paper loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from src.core.claims.citation_prose import find_unrendered_citation_prose
from src.core.config import settings
from src.core.untrusted_text import sanitize_model_field

ENGINE_NAME = "languagetool"
ALLOWED_LANGUAGES: frozenset[str] = frozenset({"en-US", "en-GB"})
DISABLED_RULES: tuple[str, ...] = (
    "WHITESPACE_RULE",
    "COMMA_PARENTHESIS_WHITESPACE",
    "EN_QUOTES",
    "DASH_RULE",
    "PUNCTUATION_PARAGRAPH_END",
)
MAX_FINDINGS_PER_RULE = 25
MAX_FINDINGS_TOTAL = 500
MESSAGE_MAX_CHARS = 300
REPLACEMENT_MAX_CHARS = 100
MAX_REPLACEMENTS = 5
JARGON_MIN_OCCURRENCES = 3
CHUNK_MAX_CHARS = 18_000

_RULE_ID_RE = re.compile(r"\A[A-Z0-9_]{1,100}\Z")
_ISSUE_TYPE_RE = re.compile(r"\A[a-z-]{1,40}\Z")
_WORD_RE = re.compile(r"\b\w+\b")

# Shared non-prose patterns
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\r\n]+`")
_DISPLAY_MATH_RE = re.compile(r"\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]")
_INLINE_MATH_RE = re.compile(
    r"(?<!\$)\$(?!\$)(?!\s)([^$\r\n]+?)(?<!\s)\$(?![\$\d])|\\\((?:[^\\\r\n]|\\[^)])+\\\)"
)
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?")
_UNICODE_MATH_RE = re.compile(r"[\U0001D400-\U0001D7FF]+")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>()]+")
_DOI_RE = re.compile(r"(?:doi:\s*)?\b10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)
_MULTI_CITATION_RE = re.compile(r"\([^()]*\d{4}[a-z]?;[^()]*\)")
_TRAILING_URL_PUNCT = ".,;:)]"

# Plain-text layout patterns
_PLAIN_REFS_RE = re.compile(
    r"(?im)^[ \t]*(?:references|bibliography|works cited|literature cited)[ \t]*\r?$"
)
_LINEBREAK_HYPHEN_RE = re.compile(r"-[ \t]*\r?\n[ \t]*")
_SINGLE_NEWLINE_RE = re.compile(r"(?<![\r\n])\r?\n(?!\r?\n)")

# Markdown patterns
_MD_REFS_RE = re.compile(
    r"(?im)^#{1,6}[ \t]+(?:references|bibliography|works cited|literature cited)[ \t]*#*[ \t]*\r?$"
)
_MD_HEADING_RE = re.compile(r"(?m)^(#{1,6})[ \t]+([^\r\n]+?)[ \t]*#*[ \t]*\r?$")
_MD_METADATA_RE = re.compile(r"(?m)^\*\*[^*\r\n]+:\*\*[^\r\n]*\r?$")
_MD_CONFIDENCE_LINE_RE = re.compile(r"(?m)^[ \t]*\(Confidence:[^)\r\n]*\)[ \t]*\r?$")
_MD_CONFIDENCE_INLINE_RE = re.compile(r"[ \t]*\(Confidence:[^)\r\n]*\)")
_MD_TABLE_LINE_RE = re.compile(r"(?m)^[ \t]*\|[^\r\n]*\|[ \t]*\r?$")
_MD_IMAGE_RE = re.compile(r"!\[[^\]\r\n]*\]\([^)\r\n]*\)")
_MD_FOOTNOTE_RE = re.compile(r"\[\^[^\]\r\n]+\]")
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]\r\n]+)\]\(([^)\r\n]*)\)")
_MD_LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*(?:[-*+]|\d+\.)[ \t]+")
_MD_STRONG_RE = re.compile(r"(?<!\w)(\*\*|__|~~)(?!\s)([^\r\n]+?)(?<!\s)\1(?!\w)")
_MD_EM_RE = re.compile(r"(?<!\w)(\*|_)(?!\s)([^\r\n*_]+?)(?<!\s)\1(?!\w)")

# Protected-span patterns (beyond citations, URLs, DOIs, math, code)
_NUMBER_RE = re.compile(r"(?<!\w)[+\-\u2212]?(?:\d|\.\d)(?:[\d.,:%/-]*[\d%])?")
_QUOTE_RE = re.compile(r'"[^"\n]{1,500}"|\u201c[^\u201d\n]{1,500}\u201d')
_FORBIDDEN_PATCH_CHARS = frozenset('"\u201c\u201d[]\n\r')


@dataclass(frozen=True)
class GrammarFinding:
    rule_id: str
    category: str
    issue_type: str
    severity: Literal["major", "minor"]
    raw_start: int
    raw_end: int
    text: str
    message: str
    replacements: tuple[str, ...]
    page: int | None = None
    section: str | None = None


@dataclass(frozen=True)
class AnnotatedChunk:
    raw_start: int
    raw_end: int
    items: tuple[dict[str, str], ...]

    @property
    def has_text(self) -> bool:
        return any("text" in item and item["text"] for item in self.items)


@dataclass(frozen=True)
class AnnotatedDocument:
    chunks: tuple[AnnotatedChunk, ...]
    skipped: dict[str, int]
    skipped_spans: tuple[tuple[int, int], ...]
    sections: tuple[tuple[int, int, str], ...]
    checked_chars: int

    def section_at(self, offset: int) -> str | None:
        if not self.sections:
            return None
        starts = [span[0] for span in self.sections]
        idx = bisect_right(starts, offset) - 1
        if idx < 0:
            return None
        s_start, s_end, title = self.sections[idx]
        return title if s_start <= offset < s_end else None


@dataclass(frozen=True)
class CheckResult:
    status: Literal["checked", "not_checked", "disabled"]
    reason: str | None = None
    engine_version: str | None = None
    findings: tuple[GrammarFinding, ...] = ()
    skipped: dict[str, int] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)
    checked_chars: int = 0


@dataclass(frozen=True)
class _MarkupSpan:
    start: int
    end: int
    interpret_as: str
    skip_reason: str | None


def _overlaps(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(start < s_end and s_start < end for s_start, s_end in spans)


def _add_non_overlapping(
    target: list[_MarkupSpan],
    occupied: list[tuple[int, int]],
    start: int,
    end: int,
    interpret_as: str,
    skip_reason: str | None,
) -> bool:
    if end <= start or _overlaps(start, end, occupied):
        return False
    target.append(_MarkupSpan(start, end, interpret_as, skip_reason))
    occupied.append((start, end))
    return True


def _trimmed_end(text: str, start: int, end: int) -> int:
    trimmed = text[start:end].rstrip(_TRAILING_URL_PUNCT)
    return start + len(trimmed)


def _collect_shared_skips(
    text: str,
    spans: list[_MarkupSpan],
    occupied: list[tuple[int, int]],
    *,
    include_inline_code: bool,
) -> None:
    for m in _CODE_FENCE_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "code")
    if include_inline_code:
        for m in _INLINE_CODE_RE.finditer(text):
            _add_non_overlapping(spans, occupied, m.start(), m.end(), "X", "code")
    for m in _DISPLAY_MATH_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "X", "math")
    for m in _INLINE_MATH_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "X", "math")
    for m in _LATEX_CMD_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "math")
    for m in _UNICODE_MATH_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "X", "math")
    for m in _URL_RE.finditer(text):
        end = _trimmed_end(text, m.start(), m.end())
        _add_non_overlapping(spans, occupied, m.start(), end, "X", "urls")
    for m in _DOI_RE.finditer(text):
        end = _trimmed_end(text, m.start(), m.end())
        _add_non_overlapping(spans, occupied, m.start(), end, "X", "urls")
    for finding in find_unrendered_citation_prose(text):
        _add_non_overlapping(
            spans, occupied, finding.start, finding.end, "", "citations"
        )
    for m in _MULTI_CITATION_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "citations")


def _split_text_piece(piece: str, limit: int) -> list[str]:
    parts: list[str] = []
    start = 0
    length = len(piece)
    while start < length:
        if length - start <= limit:
            parts.append(piece[start:])
            break
        window = piece[start : start + limit]
        cut = -1
        for sep in ("\n\n", "\n", " "):
            pos = window.rfind(sep)
            if pos > 0:
                cut = pos + len(sep)
                break
        if cut <= 0:
            cut = limit
        parts.append(piece[start : start + cut])
        start += cut
    return parts


def _build_chunks(
    text: str,
    markup_spans: list[_MarkupSpan],
    chunk_size: int,
) -> tuple[tuple[AnnotatedChunk, ...], int]:
    ordered = sorted(markup_spans, key=lambda s: s.start)
    segments: list[tuple[int, int, dict[str, str]]] = []
    cursor = 0
    checked_chars = 0
    for span in ordered:
        if span.start > cursor:
            seg = text[cursor : span.start]
            checked_chars += len(seg)
            segments.append((cursor, span.start, {"text": seg}))
        item: dict[str, str] = {
            "markup": text[span.start : span.end],
            "interpretAs": span.interpret_as,
        }
        segments.append((span.start, span.end, item))
        cursor = span.end
    if cursor < len(text):
        seg = text[cursor:]
        checked_chars += len(seg)
        segments.append((cursor, len(text), {"text": seg}))

    if not segments:
        return (), 0

    chunks: list[AnnotatedChunk] = []
    cur_items: list[dict[str, str]] = []
    cur_start = segments[0][0]
    cur_end = cur_start

    def flush() -> None:
        nonlocal cur_items, cur_start, cur_end
        if cur_items:
            chunks.append(AnnotatedChunk(cur_start, cur_end, tuple(cur_items)))
            cur_items = []

    for seg_start, seg_end, item in segments:
        seg_len = seg_end - seg_start
        if "text" in item and seg_len > chunk_size:
            # Flush current chunk, then split the oversized text segment cleanly.
            if cur_items:
                flush()
            offset = seg_start
            for piece in _split_text_piece(item["text"], chunk_size):
                p_end = offset + len(piece)
                chunks.append(AnnotatedChunk(offset, p_end, ({"text": piece},)))
                offset = p_end
            cur_start = seg_end
            cur_end = seg_end
            continue

        if cur_items and (seg_end - cur_start) > chunk_size:
            if "text" in item:
                remaining = chunk_size - (cur_end - cur_start)
                if remaining > 0:
                    parts = _split_text_piece(item["text"], remaining)
                    first = parts[0]
                    cur_items.append({"text": first})
                    cur_end = seg_start + len(first)
                    flush()
                    tail = item["text"][len(first) :]
                    cur_start = cur_end
                    offset = cur_end
                    for piece in _split_text_piece(tail, chunk_size):
                        p_end = offset + len(piece)
                        if p_end == seg_end and len(piece) < chunk_size:
                            cur_items = [{"text": piece}]
                            cur_start = offset
                            cur_end = p_end
                        else:
                            chunks.append(
                                AnnotatedChunk(offset, p_end, ({"text": piece},))
                            )
                            cur_start = p_end
                            cur_end = p_end
                        offset = p_end
                    continue
            flush()
            cur_start = seg_start

        if not cur_items:
            cur_start = seg_start
        cur_items.append(item)
        cur_end = seg_end

    flush()
    return tuple(chunks), checked_chars


def _finalize_annotation(
    text: str,
    spans: list[_MarkupSpan],
    sections: tuple[tuple[int, int, str], ...],
    chunk_size: int,
) -> AnnotatedDocument:
    skipped: dict[str, int] = {}
    skipped_spans: list[tuple[int, int]] = []
    for span in sorted(spans, key=lambda s: s.start):
        if span.skip_reason is not None:
            skipped[span.skip_reason] = skipped.get(span.skip_reason, 0) + 1
            skipped_spans.append((span.start, span.end))
    chunks, checked_chars = _build_chunks(text, spans, chunk_size)
    return AnnotatedDocument(
        chunks=chunks,
        skipped=skipped,
        skipped_spans=tuple(skipped_spans),
        sections=sections,
        checked_chars=checked_chars,
    )


def annotate_plain(
    text: str, *, chunk_size: int = CHUNK_MAX_CHARS
) -> AnnotatedDocument:
    """Annotate plain text (e.g., extracted manuscript) for LanguageTool."""
    spans: list[_MarkupSpan] = []
    occupied: list[tuple[int, int]] = []

    ref_matches = list(_PLAIN_REFS_RE.finditer(text))
    if ref_matches:
        last_ref = ref_matches[-1]
        _add_non_overlapping(
            spans, occupied, last_ref.start(), len(text), "", "references"
        )

    _collect_shared_skips(text, spans, occupied, include_inline_code=False)

    # PDF layout normalizations: not counted as skipped content so findings can
    # match across wrapped lines and hyphenated line breaks.
    for m in _LINEBREAK_HYPHEN_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", None)
    for m in _SINGLE_NEWLINE_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), " ", None)

    return _finalize_annotation(text, spans, (), chunk_size)


def annotate_markdown(
    text: str, *, chunk_size: int = CHUNK_MAX_CHARS
) -> AnnotatedDocument:
    """Annotate Markdown text (reports, paper sections) for LanguageTool."""
    spans: list[_MarkupSpan] = []
    occupied: list[tuple[int, int]] = []

    ref_matches = list(_MD_REFS_RE.finditer(text))
    if ref_matches:
        last_ref = ref_matches[-1]
        _add_non_overlapping(
            spans, occupied, last_ref.start(), len(text), "", "references"
        )

    # Code fences precede headings so '# comment' inside code is not a heading.
    for m in _CODE_FENCE_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "code")

    heading_entries: list[tuple[int, int, str]] = []
    for m in _MD_HEADING_RE.finditer(text):
        if _add_non_overlapping(
            spans, occupied, m.start(), m.end(), "\n\n", "headings"
        ):
            title, _ = sanitize_model_field(m.group(2), 200)
            heading_entries.append((m.start(), m.end(), title))

    sections_list: list[tuple[int, int, str]] = []
    for idx, (_h_start, h_end, title) in enumerate(heading_entries):
        next_start = (
            heading_entries[idx + 1][0] if idx + 1 < len(heading_entries) else len(text)
        )
        sections_list.append((h_end, next_start, title))

    for m in _MD_METADATA_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "metadata")
    for m in _MD_CONFIDENCE_LINE_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "confidence")
    for m in _MD_CONFIDENCE_INLINE_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "confidence")
    for m in _MD_TABLE_LINE_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "tables")
    for m in _MD_IMAGE_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "images")
    for m in _MD_FOOTNOTE_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "", "footnotes")

    # Inline code precedes links so `[a](url)` inside backticks stays code while
    # ``[`code`](url)`` still strips its link brackets and destination cleanly.
    for m in _INLINE_CODE_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "X", "code")

    # Links precede shared skips so bare URL detection does not claim the link
    # destination and leave literal `](` / `)` tokens in prose.
    for m in _MD_LINK_RE.finditer(text):
        text_start, text_end = m.span(1)
        if _overlaps(m.start(), text_start, occupied) or _overlaps(
            text_end, m.end(), occupied
        ):
            continue
        _add_non_overlapping(spans, occupied, m.start(), text_start, "", None)
        _add_non_overlapping(spans, occupied, text_end, m.end(), "", "urls")

    _collect_shared_skips(text, spans, occupied, include_inline_code=False)

    for m in _MD_LIST_MARKER_RE.finditer(text):
        _add_non_overlapping(spans, occupied, m.start(), m.end(), "\n\n", None)

    for pattern in (_MD_STRONG_RE, _MD_EM_RE):
        for m in pattern.finditer(text):
            marker_len = len(m.group(1))
            _add_non_overlapping(
                spans, occupied, m.start(), m.start() + marker_len, "", None
            )
            _add_non_overlapping(
                spans, occupied, m.end() - marker_len, m.end(), "", None
            )

    return _finalize_annotation(text, spans, tuple(sections_list), chunk_size)


def _utf16_index_map(text: str) -> dict[int, int]:
    """Map every valid UTF-16 code-unit offset in ``text`` to its Python index."""
    mapping: dict[int, int] = {0: 0}
    u16 = 0
    for py_idx, ch in enumerate(text):
        u16 += 2 if ord(ch) > 0xFFFF else 1
        mapping[u16] = py_idx + 1
    return mapping


async def _engine_check(
    items: Sequence[dict[str, str]],
    language: str,
    *,
    base_url: str,
    timeout_s: float,
    client: httpx.AsyncClient | None = None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Send one annotated chunk to LanguageTool ``/v2/check``."""
    url = f"{base_url.rstrip('/')}/v2/check"
    form = {
        "language": language,
        "data": json.dumps({"annotation": list(items)}),
        "disabledRules": ",".join(DISABLED_RULES),
    }
    if client is not None:
        response = await client.post(url, data=form, timeout=timeout_s)
    else:
        async with httpx.AsyncClient(timeout=timeout_s) as owned:
            response = await owned.post(url, data=form)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("LanguageTool response must be a JSON object")
    software = payload.get("software")
    raw_version = software.get("version") if isinstance(software, dict) else None
    version = (
        sanitize_model_field(str(raw_version), 60)[0]
        if raw_version is not None
        else None
    )
    matches = payload.get("matches")
    if not isinstance(matches, list):
        raise ValueError("LanguageTool response missing matches list")
    return version or None, [m for m in matches if isinstance(m, dict)]


def _ground_chunk_matches(
    text: str,
    chunk: AnnotatedChunk,
    matches: Sequence[dict[str, Any]],
    annotated: AnnotatedDocument,
    page_of: Callable[[int], int] | None,
    dropped: dict[str, int],
) -> list[GrammarFinding]:
    chunk_text = text[chunk.raw_start : chunk.raw_end]
    u16_map = _utf16_index_map(chunk_text)
    findings: list[GrammarFinding] = []

    for match in matches:
        raw_offset = match.get("offset")
        raw_length = match.get("length")
        if (
            not isinstance(raw_offset, int)
            or isinstance(raw_offset, bool)
            or not isinstance(raw_length, int)
            or isinstance(raw_length, bool)
            or raw_offset < 0
            or raw_length <= 0
        ):
            dropped["bad_offset"] = dropped.get("bad_offset", 0) + 1
            continue

        local_start = u16_map.get(raw_offset)
        local_end = u16_map.get(raw_offset + raw_length)
        if local_start is None or local_end is None or local_end <= local_start:
            dropped["bad_offset"] = dropped.get("bad_offset", 0) + 1
            continue

        raw_start = chunk.raw_start + local_start
        raw_end = chunk.raw_start + local_end
        if not (0 <= raw_start < raw_end <= len(text)):
            dropped["bad_offset"] = dropped.get("bad_offset", 0) + 1
            continue

        if _overlaps(raw_start, raw_end, annotated.skipped_spans):
            dropped["in_skipped"] = dropped.get("in_skipped", 0) + 1
            continue

        rule = match.get("rule")
        if not isinstance(rule, dict):
            dropped["unsafe_field"] = dropped.get("unsafe_field", 0) + 1
            continue
        rule_id = rule.get("id")
        issue_type = rule.get("issueType")
        category_obj = rule.get("category")
        category = category_obj.get("id") if isinstance(category_obj, dict) else None

        if (
            not isinstance(rule_id, str)
            or not _RULE_ID_RE.match(rule_id)
            or not isinstance(category, str)
            or not _RULE_ID_RE.match(category)
            or not isinstance(issue_type, str)
            or not _ISSUE_TYPE_RE.match(issue_type)
        ):
            dropped["unsafe_field"] = dropped.get("unsafe_field", 0) + 1
            continue

        page: int | None = None
        if page_of is not None:
            try:
                page = page_of(raw_start)
            except IndexError:
                dropped["off_page"] = dropped.get("off_page", 0) + 1
                continue

        raw_message = match.get("message")
        message, _ = sanitize_model_field(
            str(raw_message) if raw_message is not None else "", MESSAGE_MAX_CHARS
        )

        raw_reps = match.get("replacements")
        replacements: list[str] = []
        if isinstance(raw_reps, list):
            for entry in raw_reps[:MAX_REPLACEMENTS]:
                if not isinstance(entry, dict):
                    continue
                val = entry.get("value")
                if not isinstance(val, str):
                    continue
                clean, _ = sanitize_model_field(val, REPLACEMENT_MAX_CHARS)
                if clean or val == "":
                    replacements.append(clean)

        severity: Literal["major", "minor"] = (
            "major" if issue_type == "grammar" else "minor"
        )
        findings.append(
            GrammarFinding(
                rule_id=rule_id,
                category=category,
                issue_type=issue_type,
                severity=severity,
                raw_start=raw_start,
                raw_end=raw_end,
                text=text[raw_start:raw_end],
                message=message,
                replacements=tuple(replacements),
                page=page,
                section=annotated.section_at(raw_start),
            )
        )

    return findings


def _apply_jargon_and_caps(
    text: str,
    findings: list[GrammarFinding],
    dropped: dict[str, int],
) -> tuple[GrammarFinding, ...]:
    word_counts: dict[str, int] = {}
    if any(f.issue_type == "misspelling" for f in findings):
        for token in _WORD_RE.findall(text.lower()):
            word_counts[token] = word_counts.get(token, 0) + 1

    per_rule: dict[str, int] = {}
    kept: list[GrammarFinding] = []
    for finding in findings:
        if finding.issue_type == "misspelling":
            token = finding.text.strip().lower()
            if word_counts.get(token, 0) >= JARGON_MIN_OCCURRENCES:
                dropped["jargon"] = dropped.get("jargon", 0) + 1
                continue
        if len(kept) >= MAX_FINDINGS_TOTAL:
            dropped["total_cap"] = dropped.get("total_cap", 0) + 1
            continue
        count = per_rule.get(finding.rule_id, 0)
        if count >= MAX_FINDINGS_PER_RULE:
            dropped["rule_cap"] = dropped.get("rule_cap", 0) + 1
            continue
        per_rule[finding.rule_id] = count + 1
        kept.append(finding)

    return tuple(kept)


async def check_text(
    text: str,
    annotate: Callable[[str], AnnotatedDocument] = annotate_plain,
    language: str = "en-US",
    *,
    timeout_s: float = 15.0,
    base_url: str | None = None,
    page_of: Callable[[int], int] | None = None,
    client: httpx.AsyncClient | None = None,
) -> CheckResult:
    """Check ``text`` with LanguageTool; never raises on engine or I/O failures."""
    url = (settings.GRAMMAR_CHECK_URL if base_url is None else base_url).strip()
    if not url:
        return CheckResult(status="disabled")
    if language not in ALLOWED_LANGUAGES:
        return CheckResult(status="not_checked", reason="unsupported_language")
    if len(text) > settings.GRAMMAR_MAX_CHARS:
        return CheckResult(status="not_checked", reason="too_long")

    annotated = annotate(text)
    if not any(chunk.has_text for chunk in annotated.chunks):
        return CheckResult(
            status="checked",
            engine_version=None,
            findings=(),
            skipped=dict(annotated.skipped),
            dropped={},
            checked_chars=annotated.checked_chars,
        )

    deadline = time.monotonic() + timeout_s
    engine_version: str | None = None
    all_findings: list[GrammarFinding] = []
    dropped: dict[str, int] = {}

    for chunk in annotated.chunks:
        if not chunk.has_text:
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return CheckResult(
                status="not_checked",
                reason="timeout",
                engine_version=engine_version,
                skipped=dict(annotated.skipped),
                dropped=dropped,
                checked_chars=annotated.checked_chars,
            )
        try:
            version, matches = await _engine_check(
                chunk.items,
                language,
                base_url=url,
                timeout_s=remaining,
                client=client,
            )
        except (httpx.TimeoutException, TimeoutError):
            return CheckResult(
                status="not_checked",
                reason="timeout",
                engine_version=engine_version,
                skipped=dict(annotated.skipped),
                dropped=dropped,
                checked_chars=annotated.checked_chars,
            )
        except (httpx.HTTPError, httpx.InvalidURL, RuntimeError, ValueError, OSError):
            return CheckResult(
                status="not_checked",
                reason="unavailable",
                engine_version=engine_version,
                skipped=dict(annotated.skipped),
                dropped=dropped,
                checked_chars=annotated.checked_chars,
            )

        if version is not None:
            engine_version = version
        all_findings.extend(
            _ground_chunk_matches(text, chunk, matches, annotated, page_of, dropped)
        )

    kept = _apply_jargon_and_caps(text, all_findings, dropped)
    return CheckResult(
        status="checked",
        reason=None,
        engine_version=engine_version,
        findings=kept,
        skipped=dict(annotated.skipped),
        dropped=dropped,
        checked_chars=annotated.checked_chars,
    )


def protected_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return sorted, merged half-open spans that rewrites and copyedits must keep byte-identical."""
    raw: list[tuple[int, int]] = []

    for pattern in (
        _CODE_FENCE_RE,
        _INLINE_CODE_RE,
        _DISPLAY_MATH_RE,
        _INLINE_MATH_RE,
        _LATEX_CMD_RE,
        _UNICODE_MATH_RE,
        _QUOTE_RE,
        _MULTI_CITATION_RE,
    ):
        for m in pattern.finditer(text):
            raw.append((m.start(), m.end()))

    for m in _URL_RE.finditer(text):
        end = _trimmed_end(text, m.start(), m.end())
        if end > m.start():
            raw.append((m.start(), end))

    for m in _DOI_RE.finditer(text):
        end = _trimmed_end(text, m.start(), m.end())
        if end > m.start():
            raw.append((m.start(), end))

    for finding in find_unrendered_citation_prose(text):
        raw.append((finding.start, finding.end))

    for m in _NUMBER_RE.finditer(text):
        raw.append((m.start(), m.end()))

    if not raw:
        return ()

    raw.sort()
    merged: list[tuple[int, int]] = [raw[0]]
    for start, end in raw[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def protected_span_texts(text: str) -> tuple[str, ...]:
    """Return the exact ordered substrings of every protected span in ``text``."""
    return tuple(text[start:end] for start, end in protected_spans(text))


def validate_patch(matched: str, replacement: str) -> str | None:
    """Return ``None`` if ``replacement`` is a safe bounded copyedit, else ``'unsafe_patch'``."""
    if replacement == matched:
        return "unsafe_patch"
    if len(replacement) > 2 * len(matched) + 20:
        return "unsafe_patch"
    if any(ch in _FORBIDDEN_PATCH_CHARS for ch in replacement):
        return "unsafe_patch"
    if any(ch.isdigit() for ch in replacement):
        return "unsafe_patch"
    if find_unrendered_citation_prose(replacement):
        return "unsafe_patch"
    sanitized, removed = sanitize_model_field(
        replacement, max(len(replacement), 1) + 10
    )
    if removed or sanitized != replacement:
        return "unsafe_patch"
    return None


def apply_patches(
    text: str,
    patches: Sequence[tuple[int, int, str]],
) -> tuple[str, bool]:
    """Apply non-overlapping ``(start, end, replacement)`` patches right-to-left.

    Enforces the byte-identical ordered protected-span postcondition: if the
    protected spans before and after differ in any way, the original ``text``
    is returned with ``ok=False``.
    """
    if not patches:
        return text, True

    ordered = sorted(patches, key=lambda p: (p[0], p[1]))
    for idx, (start, end, _rep) in enumerate(ordered):
        if not (0 <= start < end <= len(text)):
            return text, False
        if idx > 0 and start < ordered[idx - 1][1]:
            return text, False

    before_protected = protected_span_texts(text)
    updated = text
    for start, end, replacement in reversed(ordered):
        updated = updated[:start] + replacement + updated[end:]

    if protected_span_texts(updated) != before_protected:
        return text, False
    return updated, True


PATH_A_GRAMMAR_TIMEOUT_S = 15.0
_MAX_SUMMARY_OUTPUTS = 32
_SUMMARY_KEY_MAX_CHARS = 100
_SUMMARY_KEY_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_logger = logging.getLogger(__name__)


def _sanitize_summary_key(raw: str, used: set[str]) -> str:
    """Bound and sanitize a plan output key before writing it to run events."""
    cleaned, _ = sanitize_model_field(raw, _SUMMARY_KEY_MAX_CHARS)
    safe = _SUMMARY_KEY_UNSAFE_RE.sub("_", cleaned).strip("_")
    base = (safe or "output")[:_SUMMARY_KEY_MAX_CHARS]
    candidate = base
    suffix = 2
    while candidate in used:
        tag = f"_{suffix}"
        candidate = f"{base[: _SUMMARY_KEY_MAX_CHARS - len(tag)]}{tag}"
        suffix += 1
    used.add(candidate)
    return candidate


def _extract_plan_content_strings(
    plan_output: Mapping[str, Any] | None,
) -> list[tuple[str, str]]:
    """Extract deterministic ``(output_key, text)`` pairs from plan outputs."""
    if not isinstance(plan_output, Mapping):
        return []
    extracted: list[tuple[str, str]] = []
    for key in sorted(plan_output, key=str):
        value = plan_output[key]
        if isinstance(value, str) and value.strip():
            extracted.append((str(key), value))
        elif isinstance(value, Mapping):
            content = value.get("content")
            if isinstance(content, str) and content.strip():
                extracted.append((str(key), content))
    return extracted


def _summary_payload(
    *,
    status: Literal["checked", "not_checked", "disabled"],
    reason: str | None = None,
    engine_version: str | None = None,
    checked_outputs: int = 0,
    major: int = 0,
    minor: int = 0,
    by_output: dict[str, dict[str, int]] | None = None,
    omitted_outputs: int = 0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": status,
        "reason": reason,
        "engine": ENGINE_NAME,
        "engine_version": engine_version,
        "checked_outputs": checked_outputs,
        "major": major,
        "minor": minor,
        "findings_count": major + minor,
    }
    if by_output is not None:
        payload["by_output"] = by_output
    if omitted_outputs > 0:
        payload["omitted_outputs"] = omitted_outputs
    return payload


async def _summarize_plan_grammar_inner(
    plan_output: Mapping[str, Any] | None,
    *,
    timeout_s: float,
    language: str,
) -> dict[str, Any]:
    if not settings.GRAMMAR_CHECK_URL.strip():
        return _summary_payload(status="disabled")

    items = _extract_plan_content_strings(plan_output)
    if not items:
        return _summary_payload(status="checked", by_output={})

    omitted_outputs = max(0, len(items) - _MAX_SUMMARY_OUTPUTS)
    deadline = time.monotonic() + timeout_s
    engine_version: str | None = None
    major = 0
    minor = 0
    checked_outputs = 0
    by_output: dict[str, dict[str, int]] = {}
    used_keys: set[str] = set()

    for key, text in items[:_MAX_SUMMARY_OUTPUTS]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _summary_payload(
                status="not_checked",
                reason="timeout",
                engine_version=engine_version,
                checked_outputs=checked_outputs,
                major=major,
                minor=minor,
                omitted_outputs=omitted_outputs,
            )
        try:
            # Enforce a true wall-clock ceiling; scalar httpx timeouts bound each
            # phase independently and can stall longer on slow-drip responses.
            result = await asyncio.wait_for(
                check_text(
                    text,
                    annotate_markdown,
                    language,
                    timeout_s=remaining,
                ),
                timeout=remaining,
            )
        except (httpx.TimeoutException, TimeoutError):
            return _summary_payload(
                status="not_checked",
                reason="timeout",
                engine_version=engine_version,
                checked_outputs=checked_outputs,
                major=major,
                minor=minor,
                omitted_outputs=omitted_outputs,
            )
        except (httpx.HTTPError, httpx.InvalidURL, OSError, RuntimeError, ValueError):
            return _summary_payload(
                status="not_checked",
                reason="unavailable",
                engine_version=engine_version,
                checked_outputs=checked_outputs,
                major=major,
                minor=minor,
                omitted_outputs=omitted_outputs,
            )

        if result.status == "disabled":
            return _summary_payload(status="disabled")
        if result.status != "checked":
            return _summary_payload(
                status="not_checked",
                reason=result.reason or "unavailable",
                engine_version=engine_version or result.engine_version,
                checked_outputs=checked_outputs,
                major=major,
                minor=minor,
                omitted_outputs=omitted_outputs,
            )

        if result.engine_version is not None:
            engine_version = result.engine_version
        out_major = sum(1 for f in result.findings if f.severity == "major")
        out_minor = len(result.findings) - out_major
        major += out_major
        minor += out_minor
        checked_outputs += 1
        by_output[_sanitize_summary_key(key, used_keys)] = {
            "major": out_major,
            "minor": out_minor,
            "checked_chars": result.checked_chars,
        }

    return _summary_payload(
        status="checked",
        engine_version=engine_version,
        checked_outputs=checked_outputs,
        major=major,
        minor=minor,
        by_output=by_output,
        omitted_outputs=omitted_outputs,
    )


async def summarize_plan_grammar(
    plan_output: Mapping[str, Any] | None,
    *,
    timeout_s: float = PATH_A_GRAMMAR_TIMEOUT_S,
    language: str = "en-US",
) -> dict[str, Any]:
    """Record-only grammar summary over Path A worker outputs; fails open."""
    try:
        return await _summarize_plan_grammar_inner(
            plan_output,
            timeout_s=timeout_s,
            language=language,
        )
    except Exception:
        # Advisory post-execution summary must never fail or trigger @retry on
        # an already-succeeded workflow; asyncio.CancelledError still propagates.
        _logger.warning("Path A grammar summary failed unexpectedly", exc_info=True)
        return _summary_payload(status="not_checked", reason="unexpected_error")
