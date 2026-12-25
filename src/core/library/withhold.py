"""Verbatim upload-passage withholding on worker exit paths."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Final

UPLOAD_VERBATIM_MIN_WORDS: Final[int] = 8
_WORD_RE: Final[re.Pattern[str]] = re.compile(r"\S+")
_EDGE_PUNCT: Final[str] = ".,;:!?\"'()[]{}<>`~“”‘’"


def _normalize_word(raw: str) -> str:
    folded = raw.casefold()
    stripped = folded.strip(_EDGE_PUNCT)
    return stripped or folded


def _tokenize_with_spans(text: str) -> list[tuple[int, int, str]]:
    return [
        (m.start(), m.end(), _normalize_word(m.group(0)))
        for m in _WORD_RE.finditer(text)
    ]


def withhold_upload_verbatim(
    text: str,
    shown_upload_passages: Sequence[tuple[str, str]],
    *,
    min_words: int = UPLOAD_VERBATIM_MIN_WORDS,
) -> tuple[str, bool]:
    """Replace any run of ``min_words``+ consecutive words matching a shown upload passage.

    Matching is case-folded and whitespace-normalised. Returns ``(updated_text, matched)``.
    """
    if not text or not shown_upload_passages or min_words <= 0:
        return text, False

    tokens = _tokenize_with_spans(text)
    if len(tokens) < min_words:
        return text, False

    passage_words_list: list[tuple[str, list[str]]] = []
    ngram_index: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for p_idx, (ev_id, passage_text) in enumerate(shown_upload_passages):
        p_words = [w for _, _, w in _tokenize_with_spans(passage_text)]
        passage_words_list.append((ev_id, p_words))
        if len(p_words) < min_words:
            continue
        for pos in range(len(p_words) - min_words + 1):
            gram = tuple(p_words[pos : pos + min_words])
            ngram_index.setdefault(gram, []).append((p_idx, pos))

    if not ngram_index:
        return text, False

    text_words = [w for _, _, w in tokens]
    out_parts: list[str] = []
    cursor_char = 0
    matched = False
    i = 0
    n_tokens = len(tokens)

    while i <= n_tokens - min_words:
        gram = tuple(text_words[i : i + min_words])
        candidates = ngram_index.get(gram)
        if not candidates:
            i += 1
            continue

        best_len = min_words
        best_ev_id = passage_words_list[candidates[0][0]][0]
        for p_idx, p_pos in candidates:
            ev_id, p_words = passage_words_list[p_idx]
            run_len = min_words
            while (
                i + run_len < n_tokens
                and p_pos + run_len < len(p_words)
                and text_words[i + run_len] == p_words[p_pos + run_len]
            ):
                run_len += 1
            if run_len > best_len:
                best_len = run_len
                best_ev_id = ev_id

        span_start = tokens[i][0]
        span_end = tokens[i + best_len - 1][1]
        out_parts.append(text[cursor_char:span_start])
        out_parts.append(f"[withheld: uploaded document, evidence {best_ev_id}]")
        cursor_char = span_end
        matched = True
        i += best_len

    if not matched:
        return text, False
    out_parts.append(text[cursor_char:])
    return "".join(out_parts), True


def scrub_structure_verbatim(
    value: Any,
    shown_upload_passages: Sequence[tuple[str, str]],
    *,
    min_words: int = UPLOAD_VERBATIM_MIN_WORDS,
) -> Any:
    """Recursively withhold verbatim upload runs in every string inside ``value``."""
    if not shown_upload_passages:
        return value
    if isinstance(value, str):
        updated, _ = withhold_upload_verbatim(
            value, shown_upload_passages, min_words=min_words
        )
        return updated
    if isinstance(value, list):
        return [
            scrub_structure_verbatim(item, shown_upload_passages, min_words=min_words)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            scrub_structure_verbatim(item, shown_upload_passages, min_words=min_words)
            for item in value
        )
    if isinstance(value, dict):
        return {
            key: scrub_structure_verbatim(
                item, shown_upload_passages, min_words=min_words
            )
            for key, item in value.items()
        }
    return value


__all__ = [
    "UPLOAD_VERBATIM_MIN_WORDS",
    "scrub_structure_verbatim",
    "withhold_upload_verbatim",
]
