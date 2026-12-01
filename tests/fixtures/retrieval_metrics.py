"""Pure deterministic retrieval metrics for the retrieval gold set."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from src.core.acquisition.resolution import UnresolvableLocatorError, resolve
from src.core.contracts.locators import InvalidLocatorError


@dataclass(frozen=True, slots=True)
class ShownEntry:
    """One ranked item shown to the model by an evaluation arm."""

    key: str
    origin: str
    text: str
    locator: str | None = None
    snapshot_bytes: bytes | None = None


@dataclass(frozen=True, slots=True)
class NegativeControlResult:
    """Outcome for a negative-control case where no source is relevant."""

    clean: bool
    shown_count: int


def recall_at_k(
    ranked_keys: Sequence[str],
    relevant_keys: Collection[str],
    k: int = 10,
) -> float | None:
    """Fraction of ``relevant_keys`` present in ``ranked_keys[:k]``, or ``None`` when undefined."""
    relevant = set(relevant_keys)
    if not relevant:
        return None
    if k <= 0:
        return 0.0
    return len(set(ranked_keys[:k]) & relevant) / len(relevant)


def mrr(
    ranked_keys: Sequence[str],
    relevant_keys: Collection[str],
) -> float | None:
    """Reciprocal rank of the first relevant key, or ``None`` when ``relevant_keys`` is empty."""
    relevant = set(relevant_keys)
    if not relevant:
        return None
    for rank, key in enumerate(ranked_keys, start=1):
        if key in relevant:
            return 1.0 / rank
    return 0.0


def span_survived(
    entries: Sequence[ShownEntry],
    answer_span: Mapping[str, str] | None,
) -> bool | None:
    """Return whether ``answer_span`` is inside the shown excerpt and its locator resolves to it."""
    if not answer_span:
        return None
    target_key = answer_span["key"]
    sentence = answer_span["sentence"]
    if not sentence:
        return False
    for entry in entries:
        if entry.key != target_key:
            continue
        if (
            sentence not in entry.text
            or not entry.locator
            or entry.snapshot_bytes is None
        ):
            continue
        try:
            resolved = resolve(entry.locator, entry.snapshot_bytes).decode("utf-8")
        except (InvalidLocatorError, UnresolvableLocatorError, UnicodeDecodeError):
            continue
        if sentence in resolved:
            return True
    return False


def negative_control_clean(
    entries: Sequence[ShownEntry],
    relevant_keys: Collection[str] = (),
) -> NegativeControlResult:
    """Report whether a negative-control case showed zero sources and how many were shown."""
    if relevant_keys:
        raise ValueError("negative_control_clean requires empty relevant_keys")
    shown = len(entries)
    return NegativeControlResult(clean=shown == 0, shown_count=shown)
