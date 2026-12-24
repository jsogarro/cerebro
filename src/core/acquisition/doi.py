"""DOI validation and title matching helpers shared across Crossref verification."""

from __future__ import annotations

import re
import unicodedata
from typing import Final
from urllib.parse import quote

__all__ = [
    "MAX_DOI_LENGTH",
    "TITLE_MATCH_THRESHOLD",
    "encode_doi_path",
    "is_valid_doi",
    "titles_match",
]

MAX_DOI_LENGTH: Final[int] = 256
TITLE_MATCH_THRESHOLD: Final[float] = 0.8
_DOI_STRUCTURE: Final[re.Pattern[str]] = re.compile(r"^10\.\d+/(.+)$", re.ASCII)


def is_valid_doi(value: object) -> bool:
    """Return True when ``value`` is a well-formed bare DOI string.

    Requires the ``10.<digits>/<suffix>`` form with no whitespace or control
    characters, no ``.`` or ``..`` path segment, and length at most 256
    characters.
    """
    if not isinstance(value, str) or not value or len(value) > MAX_DOI_LENGTH:
        return False
    for ch in value:
        if ch.isspace() or unicodedata.category(ch).startswith("C"):
            return False
    match = _DOI_STRUCTURE.match(value)
    if match is None:
        return False
    suffix = match.group(1)
    return not any(seg in {".", ".."} for seg in suffix.replace("\\", "/").split("/"))


def encode_doi_path(doi: str) -> str:
    """Percent-encode a DOI path without letting HTTP clients collapse dot segments."""
    return "/".join(
        "%2E" if seg == "." else "%2E%2E" if seg == ".." else quote(seg, safe="")
        for seg in doi.split("/")
    )


def _title_tokens(title: str | None) -> set[str]:
    if not title or not isinstance(title, str):
        return set()
    cleaned = "".join(
        ch for ch in title.casefold() if not unicodedata.category(ch).startswith("P")
    )
    return set(cleaned.split())


def titles_match(a: str | None, b: str | None) -> bool:
    """Return True when both titles have tokens and Jaccard overlap is >= 0.8."""
    tokens_a = _title_tokens(a)
    tokens_b = _title_tokens(b)
    if not tokens_a or not tokens_b:
        return False
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b) >= TITLE_MATCH_THRESHOLD
