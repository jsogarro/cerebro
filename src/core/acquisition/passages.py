"""Sentence-aligned, page-aware passage windowing in Unicode code points.

Pure function over text and optional ``PageSpan`` boundaries: produces
deterministic, overlapping code-point windows that cover each segment without
ever crossing a page boundary or splitting a character.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, final

from src.core.acquisition.pdf_text import PageSpan
from src.core.acquisition.search_result import (
    idf_weights,
    query_identifiers,
    score_span,
    tokenize,
)
from src.core.budget import estimate_prompt_tokens

DEFAULT_WINDOW_CHARS: Final[int] = 900
DEFAULT_OVERLAP_CHARS: Final[int] = 150
DEFAULT_TOP_K_PASSAGES: Final[int] = 3

_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_BOUNDARY_RE: Final[re.Pattern[str]] = re.compile(r"\S+\s*|\s+")
_HEX_RUN_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-fA-F]{16,}")
_DENSE_TOKEN_UNIT_RE: Final[re.Pattern[str]] = re.compile(
    r"[0-9a-fA-F]{16,}|[A-Za-z]+|[0-9]|[^\sA-Za-z0-9]"
)


def estimate_dense_tokens(text: str) -> int:
    """Estimate subword tokens with BPE-aware pricing for dense passage text.

    Models single-digit BPE tokenizers (e.g., DeepSeek V3, Llama 3, Qwen) and
    cl100k/o200k without external files: lowercase/title-case words stay near
    one token, while digits, hex identifiers, punctuation, acronyms, CamelCase,
    and non-ASCII symbols count densely.
    """
    if not text:
        return 0
    total = 0
    for match in _DENSE_TOKEN_UNIT_RE.finditer(text):
        tok = match.group(0)
        if (
            len(tok) >= 16
            and _HEX_RUN_RE.fullmatch(tok)
            and any(ch.isdigit() for ch in tok)
        ):
            total += (len(tok) * 3 + 3) // 4
        elif tok.isascii() and tok.isalpha():
            n = len(tok)
            if tok.islower() or (tok[0].isupper() and tok[1:].islower()):
                total += 1 if n <= 8 else (n + 5) // 6
            else:
                total += (n + 1) // 2
        elif tok.isascii():
            total += 1
        else:
            total += len(tok.encode("utf-8"))
    return max(1, total)


@dataclass(frozen=True, slots=True)
class PassageWindow:
    """Half-open ``[start, end)`` code-point window within the input text."""

    start: int
    end: int
    text: str
    page: int | None = None


@final
@dataclass(frozen=True, slots=True)
class ReadPassage:
    """One passage window resolved from an evidence snapshot."""

    locator: str
    passage_sha256: str
    text: str
    page: int | None = None


@final
@dataclass(frozen=True, slots=True)
class SelectedPassage:
    """One passage selected by lexical relevance for prompt inclusion."""

    locator: str
    passage_sha256: str
    text: str
    score: float
    page: int | None = None


def _split_long_unit(
    text: str, start: int, end: int, max_chars: int
) -> list[tuple[int, int]]:
    """Break a single sentence longer than ``max_chars`` on word or code-point bounds."""
    if end - start <= max_chars:
        return [(start, end)]

    chunks: list[tuple[int, int]] = []
    tokens = [
        (start + match.start(), start + match.end())
        for match in _WORD_BOUNDARY_RE.finditer(text[start:end])
    ]
    cur_start: int | None = None
    cur_end: int = start
    for tok_start, tok_end in tokens:
        if tok_end - tok_start > max_chars:
            if cur_start is not None:
                chunks.append((cur_start, cur_end))
                cur_start = None
            pos = tok_start
            while pos < tok_end:
                nxt = min(pos + max_chars, tok_end)
                chunks.append((pos, nxt))
                pos = nxt
            continue
        if cur_start is None:
            cur_start, cur_end = tok_start, tok_end
        elif tok_end - cur_start <= max_chars:
            cur_end = tok_end
        else:
            chunks.append((cur_start, cur_end))
            cur_start, cur_end = tok_start, tok_end
    if cur_start is not None:
        chunks.append((cur_start, cur_end))
    return chunks


def _atomic_units(segment: str, max_chars: int) -> list[tuple[int, int]]:
    """Split ``segment`` into contiguous sentence-aligned units bounded by ``max_chars``."""
    raw_spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_SPLIT_RE.finditer(segment):
        end = match.end()
        if end > cursor:
            raw_spans.append((cursor, end))
            cursor = end
    if cursor < len(segment):
        raw_spans.append((cursor, len(segment)))
    if not raw_spans:
        raw_spans = [(0, len(segment))]

    units: list[tuple[int, int]] = []
    for span_start, span_end in raw_spans:
        units.extend(_split_long_unit(segment, span_start, span_end, max_chars))
    return units


@dataclass(frozen=True, slots=True)
class _Segment:
    start: int
    end: int
    page: int | None


def _window_segment(
    text: str,
    segment_bounds: _Segment,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[PassageWindow]:
    seg_start, seg_end, page = (
        segment_bounds.start,
        segment_bounds.end,
        segment_bounds.page,
    )
    if seg_end <= seg_start:
        return []
    segment = text[seg_start:seg_end]
    if len(segment) <= max_chars:
        return [PassageWindow(start=seg_start, end=seg_end, text=segment, page=page)]

    units = _atomic_units(segment, max_chars)
    windows: list[PassageWindow] = []
    i = 0
    n = len(units)
    while i < n:
        win_start = units[i][0]
        j = i
        while j + 1 < n and units[j + 1][1] - win_start <= max_chars:
            j += 1
        win_end = units[j][1]
        abs_start = seg_start + win_start
        abs_end = seg_start + win_end
        windows.append(
            PassageWindow(
                start=abs_start,
                end=abs_end,
                text=text[abs_start:abs_end],
                page=page,
            )
        )
        if j + 1 >= n:
            break
        next_i = j + 1
        if overlap_chars > 0:
            # Walk back from j to keep trailing complete units within overlap_chars.
            k = j
            while k > i and win_end - units[k][0] <= overlap_chars:
                next_i = k
                k -= 1
        i = next_i
    return windows


def passage_windows(
    text: str,
    *,
    pages: Sequence[PageSpan] = (),
    max_chars: int = DEFAULT_WINDOW_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[PassageWindow]:
    """Partition ``text`` into overlapping, sentence-aligned code-point windows.

    When ``pages`` is provided, each non-empty ``PageSpan`` is windowed
    independently so no window ever crosses a page boundary.
    """
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError(
            f"overlap_chars must satisfy 0 <= overlap_chars < max_chars "
            f"(got overlap_chars={overlap_chars}, max_chars={max_chars})"
        )
    if not text:
        return []

    text_len = len(text)
    if not pages:
        return _window_segment(
            text,
            _Segment(0, text_len, None),
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )

    ordered = sorted(pages, key=lambda span: (span.start, span.end, span.page))
    windows: list[PassageWindow] = []
    for span in ordered:
        if not (0 <= span.start <= span.end <= text_len):
            raise ValueError(f"page span {span!r} is outside text length {text_len}")
        if span.end == span.start:
            continue
        windows.extend(
            _window_segment(
                text,
                _Segment(span.start, span.end, span.page),
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )
    return windows


def select_passages(
    query: str,
    windows: Sequence[ReadPassage],
    *,
    k: int = DEFAULT_TOP_K_PASSAGES,
    token_budget: int,
    per_passage_overhead_tokens: int = 0,
    token_counter: Callable[[str], int] = estimate_prompt_tokens,
) -> list[SelectedPassage]:
    """Select up to ``k`` lexically relevant passages within ``token_budget``.

    Scores each window with :func:`score_span` using IDF computed over
    ``windows``, breaks ties by document position, packs greedily within
    ``token_budget``, and returns the chosen passages in document order.
    """
    if k <= 0 or token_budget <= 0 or not windows:
        return []

    query_terms = tokenize(query)
    query_ids = query_identifiers(query)
    idf = idf_weights(query_terms, [{"abstract": win.text} for win in windows])

    scored = [
        (
            pos,
            score_span(
                win.text,
                query_terms=query_terms,
                query_ids=query_ids,
                idf=idf,
            ),
            win,
        )
        for pos, win in enumerate(windows)
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))

    chosen: list[tuple[int, SelectedPassage]] = []
    used_tokens = 0
    for pos, score, win in scored:
        if len(chosen) >= k:
            break
        cost = token_counter(win.text) + per_passage_overhead_tokens
        if used_tokens + cost > token_budget:
            continue
        chosen.append(
            (
                pos,
                SelectedPassage(
                    locator=win.locator,
                    passage_sha256=win.passage_sha256,
                    text=win.text,
                    score=score,
                    page=win.page,
                ),
            )
        )
        used_tokens += cost

    chosen.sort(key=lambda item: item[0])
    return [passage for _, passage in chosen]


__all__ = [
    "DEFAULT_OVERLAP_CHARS",
    "DEFAULT_TOP_K_PASSAGES",
    "DEFAULT_WINDOW_CHARS",
    "PassageWindow",
    "ReadPassage",
    "SelectedPassage",
    "estimate_dense_tokens",
    "passage_windows",
    "select_passages",
]
