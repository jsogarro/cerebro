"""DOI validation and title matching helpers shared across Crossref verification."""

from __future__ import annotations

import re
import unicodedata
from typing import Final
from urllib.parse import quote

__all__ = [
    "DOI_URI_PREFIX",
    "MAX_DOI_LENGTH",
    "TITLE_MATCH_THRESHOLD",
    "ascii_lower_doi",
    "encode_doi_path",
    "is_valid_citation_doi",
    "is_valid_doi",
    "normalize_citation_doi",
    "normalize_doi",
    "titles_match",
]

MAX_DOI_LENGTH: Final[int] = 256
TITLE_MATCH_THRESHOLD: Final[float] = 0.8
_FORBIDDEN_CITATION_DOI_CHARS: Final[frozenset[str]] = frozenset("<>\"'`")
_DOI_STRUCTURE: Final[re.Pattern[str]] = re.compile(r"^10\.\d+/(.+)$", re.ASCII)
DOI_URI_PREFIX: Final[re.Pattern[str]] = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE | re.ASCII
)
_ASCII_UPPER_TO_LOWER: Final[dict[int, int]] = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)


def ascii_lower_doi(value: str) -> str:
    """Fold ASCII letters only (DOI case-insensitivity is ASCII-only per ISO 26324)."""
    return value.translate(_ASCII_UPPER_TO_LOWER)


def is_valid_doi(value: object, *, max_length: int = MAX_DOI_LENGTH) -> bool:
    """Return True when ``value`` is a well-formed bare DOI string.

    Requires the ``10.<digits>/<suffix>`` form with no whitespace or control
    characters, no ``.`` or ``..`` path segment, and length at most ``max_length``
    characters (default 256).
    """
    if not isinstance(value, str) or not value or len(value) > max_length:
        return False
    for ch in value:
        if ch.isspace() or unicodedata.category(ch).startswith("C"):
            return False
    match = _DOI_STRUCTURE.match(value)
    if match is None:
        return False
    suffix = match.group(1)
    return not any(seg in {".", ".."} for seg in suffix.replace("\\", "/").split("/"))


def is_valid_citation_doi(value: object, *, max_length: int = MAX_DOI_LENGTH) -> bool:
    """Return True when ``value`` passes ``is_valid_doi`` and holds printable ASCII without markup quotes."""
    if not isinstance(value, str) or not is_valid_doi(value, max_length=max_length):
        return False
    return all(
        0x21 <= ord(ch) <= 0x7E and ch not in _FORBIDDEN_CITATION_DOI_CHARS
        for ch in value
    )


def normalize_citation_doi(
    value: object, *, max_length: int = MAX_DOI_LENGTH
) -> str | None:
    """Validate a reference/relation DOI strictly and return its ASCII-lowercased form."""
    if not isinstance(value, str) or not is_valid_citation_doi(
        value, max_length=max_length
    ):
        return None
    return ascii_lower_doi(value)


def normalize_doi(value: object, *, max_length: int = MAX_DOI_LENGTH) -> str | None:
    """Normalize a validated DOI for comparison without stripping trailing slashes."""
    if not isinstance(value, str):
        return None
    cleaned = DOI_URI_PREFIX.sub("", value.strip()).strip()
    if not is_valid_doi(cleaned, max_length=max_length):
        return None
    return ascii_lower_doi(cleaned)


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
