"""The evaluator interface and the registry the dispatcher runs.

Production code registers evaluators here; nothing in this package imports
experiment tooling from ``src.evals``.
"""

import json
import uuid
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.contracts import EvaluationResult
from src.core.contracts.base import canonical_sha256
from src.core.contracts.pinning import PinnedComponentKind, PinnedComponentVersion
from src.core.evaluation.events import derive_evaluation_result_id

NOT_ATTEMPTED = "not_attempted"
"""What a reader reports for a dimension with no stored row.

Deliberately not an ``EvaluationStatus``: it is the absence of a verdict, and
must never be countable as one.
"""


# A dimension judged per subject reads as its worst row, so a later pass on one
# claim cannot hide a failure on another.
_SEVERITY = {"passed": 0, "abstained": 1, "failed": 2, "error": 3}


@dataclass(frozen=True)
class ClaimView:
    """The latest support judgment for one claim of the evaluated artifact."""

    claim_id: str
    status: str
    absent_evidence_reason: str | None


@dataclass(frozen=True)
class EvaluationContext:
    run_id: str
    organization_id: uuid.UUID
    task_id: str | None
    artifact_id: str | None
    claims: tuple[ClaimView, ...]
    trigger: str
    completed_at: datetime
    # Read-only by convention: results are written by the dispatcher.
    session: AsyncSession
    request_id: str | None = None

    def result_id(
        self,
        evaluator: "Evaluator",
        *,
        subject_id: str | None = None,
        discriminator: str = "",
    ) -> str:
        """Id for one of this evaluator's rows, separated by trigger and subject
        so a per-claim evaluator cannot forget to keep its rows apart."""
        fold = f"{self.trigger}|{discriminator}"
        if subject_id is not None:
            fold += f"|subject:{subject_id}"
        return derive_evaluation_result_id(
            organization_id=self.organization_id,
            run_id=self.run_id,
            evaluator_id=evaluator.evaluator_id,
            evaluator_version=evaluator.evaluator_version,
            dimension=evaluator.dimension,
            artifact_id=self.artifact_id,
            discriminator=fold,
        )


class Evaluator(Protocol):
    evaluator_id: str
    evaluator_version: str
    dimension: str
    reads_claim_support: bool
    """True when a claim-support pass can change this evaluator's verdict."""

    async def evaluate(self, ctx: EvaluationContext) -> Sequence[EvaluationResult]: ...


class EvaluatorRegistry:
    def __init__(self) -> None:
        self._evaluators: dict[tuple[str, str], Evaluator] = {}
        self._input_digests: dict[tuple[str, str], str] = {}

    def register(
        self, evaluator: Evaluator, *, input_sha256: str | None = None
    ) -> None:
        key = (evaluator.evaluator_id, evaluator.evaluator_version)
        if key in self._evaluators:
            raise ValueError(f"evaluator {key!r} is already registered")
        self._evaluators[key] = evaluator
        if input_sha256 is not None:
            self._input_digests[key] = input_sha256

    def pins(self) -> tuple[PinnedComponentVersion, ...]:
        digest_counts: Counter[str] = Counter()
        pins = []
        for name, version in sorted(self._evaluators):
            component_id = json.dumps([name, version], separators=(",", ":"))
            if len(component_id) > 255:
                digest = canonical_sha256(component_id)
                # Keep bounded IDs unique even if two encoded pairs hash alike.
                component_id = f"{digest}:{digest_counts[digest]}"
                digest_counts[digest] += 1
            pins.append(
                PinnedComponentVersion(
                    kind=PinnedComponentKind.EVALUATOR,
                    component_id=component_id,
                    version=version,
                    content_sha256=self._input_digests.get((name, version)),
                )
            )
        return tuple(pins)

    def evaluators(self) -> tuple[Evaluator, ...]:
        return tuple(self._evaluators[key] for key in sorted(self._evaluators))

    def claim_dependent_ids(self) -> frozenset[str]:
        return frozenset(
            e.evaluator_id for e in self._evaluators.values() if e.reads_claim_support
        )


def build_default_registry() -> EvaluatorRegistry:
    """Coverage always; the fixture support pass and citation checks only when
    their pinned manifest or corpus is configured, so a deployment without one
    records nothing it cannot stand behind."""
    from src.core.config import settings
    from src.core.evaluation.coverage import ClaimsCoverageEvaluator
    from src.core.evaluation.fixture_support import load_fixture_manifest

    registry = EvaluatorRegistry()
    registry.register(ClaimsCoverageEvaluator())

    manifest = load_fixture_manifest(
        settings.CLAIM_SUPPORT_FIXTURE_MANIFEST,
        settings.CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256,
    )
    if manifest:
        from src.api.services.claim_support_evaluation_service import (
            ClaimSupportEvaluationService,
        )
        from src.core.acquisition.snapshots import FilesystemSnapshotStore

        registry.register(
            ClaimSupportEvaluationService(
                manifest,
                FilesystemSnapshotStore(root=Path(settings.SOURCE_SNAPSHOT_DIR)),
            ),
            input_sha256=manifest.sha256,
        )

    if settings.CITATION_CORPUS:
        from src.core.claims.citation_validation import FixtureCorpus
        from src.core.evaluation.citation_checks import citation_check_evaluators

        corpus = FixtureCorpus.from_json(
            Path(settings.CITATION_CORPUS).read_text(),
            settings.CITATION_CORPUS_SHA256 or "",
        )
        for evaluator in citation_check_evaluators(
            corpus, manifest.metadata_candidates if manifest else None
        ):
            registry.register(
                evaluator,
                input_sha256=canonical_sha256(
                    {
                        "corpus": settings.CITATION_CORPUS_SHA256,
                        "manifest": manifest.sha256 if manifest else None,
                    }
                ),
            )
    return registry


_REGISTRY_CACHE: dict[
    tuple[
        str | None,
        str | None,
        tuple[int, int] | None,
        str | None,
        str | None,
        tuple[int, int] | None,
        str,
    ],
    EvaluatorRegistry,
] = {}


def _file_signature(path_value: str | None) -> tuple[int, int] | None:
    if not path_value:
        return None
    try:
        stat = Path(path_value).stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def cached_default_registry() -> EvaluatorRegistry:
    """Return ``build_default_registry()`` cached by settings and file stat.

    Avoids re-reading and SHA-256 hashing pinned manifest/corpus files on every
    HTTP read while still invalidating immediately if configuration or on-disk
    files change.
    """
    from src.core.config import settings

    key = (
        settings.CLAIM_SUPPORT_FIXTURE_MANIFEST,
        settings.CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256,
        _file_signature(settings.CLAIM_SUPPORT_FIXTURE_MANIFEST),
        settings.CITATION_CORPUS,
        settings.CITATION_CORPUS_SHA256,
        _file_signature(settings.CITATION_CORPUS),
        str(settings.SOURCE_SNAPSHOT_DIR),
    )
    cached = _REGISTRY_CACHE.get(key)
    if cached is not None:
        return cached
    registry = build_default_registry()
    if len(_REGISTRY_CACHE) >= 16:
        _REGISTRY_CACHE.clear()
    _REGISTRY_CACHE[key] = registry
    return registry


def evaluation_states(
    registry: EvaluatorRegistry, canonical_rows: Iterable[object]
) -> Mapping[tuple[str, str, str], str]:
    """Status per registered ``(evaluator, version, dimension)``.

    ``canonical_rows`` is the latest-only view; several rows for one dimension
    (one per subject) reduce to the worst. A registered evaluator with no
    row reads ``not_attempted``, so an evaluation that never ran cannot be
    mistaken for one that passed.
    """
    worst: dict[tuple[str, str, str], str] = {}
    for row in canonical_rows:
        key = (row.evaluator_id, row.evaluator_version, row.dimension)  # type: ignore[attr-defined]
        status: str = row.status  # type: ignore[attr-defined]
        if key not in worst or _SEVERITY[status] > _SEVERITY[worst[key]]:
            worst[key] = status
    return {
        (e.evaluator_id, e.evaluator_version, e.dimension): worst.get(
            (e.evaluator_id, e.evaluator_version, e.dimension), NOT_ATTEMPTED
        )
        for e in registry.evaluators()
    }
