"""Apply accepted edits to the original text."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from src.services.revision.guards import Edit


def apply_edits(original: str, edits: Sequence[Edit]) -> str:
    """Replace each edit's span; text outside the spans is untouched. Edits must not overlap."""
    ordered = sorted(edits, key=lambda e: e.start)
    for before, after in pairwise(ordered):
        if after.start < before.end:
            raise ValueError("edits overlap")
    text = original
    for edit in reversed(ordered):
        text = text[: edit.start] + edit.replacement + text[edit.end :]
    return text
