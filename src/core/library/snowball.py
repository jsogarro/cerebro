"""Pure two-citer citation snowball candidate selection for ``library.search`` (L4 Part B)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

DEFAULT_SNOWBALL_MIN_CITING_WORKS: Final[int] = 2
SNOWBALL_SCORE_DAMPING: Final[float] = 0.85


@dataclass(frozen=True, slots=True)
class SnowballPassageCandidate:
    """One library passage belonging to a cited work, scored against the query."""

    work_id: str
    content_sha256: str
    passage_locator: str
    passage_score: float


@dataclass(frozen=True, slots=True)
class SnowballSelection:
    """One selected citation-snowball candidate ready to compete in ``select_bounded_sources``."""

    work_id: str
    content_sha256: str
    passage_locator: str
    score: float
    passage_score: float
    citing_work_count: int


def _snowball_candidate_score(
    passage_score: float,
    citer_scores: Sequence[float],
    *,
    min_citing_works: int,
) -> float:
    top_citers = sorted(citer_scores, reverse=True)[:min_citing_works]
    damped_citer = min(top_citers) * SNOWBALL_SCORE_DAMPING if top_citers else 0.0
    combined = max(passage_score, damped_citer)
    if not math.isfinite(combined):
        return 0.0
    return max(-1.0, min(1.0, combined))


def _collapse_citing_work_scores(
    top_hit_work_scores: Sequence[tuple[str, float]],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for work_id, raw_score in top_hit_work_scores:
        if not work_id or not math.isfinite(raw_score):
            continue
        prev = scores.get(work_id)
        if prev is None or raw_score > prev:
            scores[work_id] = raw_score
    return scores


def _collect_citers_by_cited(
    citations: Sequence[tuple[str, str]],
    citing_work_scores: Mapping[str, float],
) -> dict[str, set[str]]:
    citers_by_cited: dict[str, set[str]] = defaultdict(set)
    for citing_id, cited_id in citations:
        if (
            citing_id in citing_work_scores
            and cited_id not in citing_work_scores
            and citing_id != cited_id
        ):
            citers_by_cited[cited_id].add(citing_id)
    return citers_by_cited


def _dedupe_and_cap(
    selected: list[SnowballSelection], *, max_candidates: int
) -> list[SnowballSelection]:
    selected.sort(
        key=lambda item: (
            -item.citing_work_count,
            -item.score,
            item.content_sha256,
            item.passage_locator,
        )
    )
    deduped: list[SnowballSelection] = []
    seen_digests: set[str] = set()
    for item in selected:
        if item.content_sha256 in seen_digests:
            continue
        seen_digests.add(item.content_sha256)
        deduped.append(item)
        if len(deduped) >= max_candidates:
            break
    return deduped


def select_snowball_candidates(
    *,
    top_hit_work_scores: Sequence[tuple[str, float]],
    citations: Sequence[tuple[str, str]],
    library_passages_by_work: Mapping[str, Sequence[SnowballPassageCandidate]],
    min_citing_works: int = DEFAULT_SNOWBALL_MIN_CITING_WORKS,
    max_candidates: int = 10,
) -> list[SnowballSelection]:
    """Select library works cited by at least ``min_citing_works`` distinct top-hit works.

    Two passages or snapshots belonging to one citing work collapse to a single
    entry in ``citing_work_scores`` so a single citing work never satisfies the
    threshold on its own. Cited works with no entry in ``library_passages_by_work``
    are ignored (never fetched).
    """
    if min_citing_works < 1 or max_candidates <= 0 or not top_hit_work_scores:
        return []

    citing_work_scores = _collapse_citing_work_scores(top_hit_work_scores)
    if len(citing_work_scores) < min_citing_works:
        return []

    citers_by_cited = _collect_citers_by_cited(citations, citing_work_scores)
    selected: list[SnowballSelection] = []
    for cited_id, citers in citers_by_cited.items():
        if len(citers) < min_citing_works:
            continue
        passages = [
            p
            for p in library_passages_by_work.get(cited_id, ())
            if math.isfinite(p.passage_score)
        ]
        if not passages:
            continue
        best = min(
            passages,
            key=lambda p: (-p.passage_score, p.content_sha256, p.passage_locator),
        )
        score = _snowball_candidate_score(
            best.passage_score,
            [citing_work_scores[c] for c in citers],
            min_citing_works=min_citing_works,
        )
        selected.append(
            SnowballSelection(
                work_id=cited_id,
                content_sha256=best.content_sha256,
                passage_locator=best.passage_locator,
                score=score,
                passage_score=best.passage_score,
                citing_work_count=len(citers),
            )
        )
    return _dedupe_and_cap(selected, max_candidates=max_candidates)


__all__ = [
    "DEFAULT_SNOWBALL_MIN_CITING_WORKS",
    "SNOWBALL_SCORE_DAMPING",
    "SnowballPassageCandidate",
    "SnowballSelection",
    "select_snowball_candidates",
]
