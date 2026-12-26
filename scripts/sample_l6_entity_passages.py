#!/usr/bin/env python3
"""Seeded sampler for the L6 Part A 40-passage owner labelling set.

Offline dry-check (default, no database or network):
    CEREBRO_DISABLE_DOTENV=1 .venv/bin/python scripts/sample_l6_entity_passages.py

Live sampling from the owner's library (writes unlabelled JSON outside the repo):
    .venv/bin/python scripts/sample_l6_entity_passages.py \\
        --live --organization-id <ORG_UUID> \\
        --output /tmp/l6_unlabelled_40.json --seed 20261225 --count 40

Exit codes:
  0: sample written (or offline dry-check succeeded)
  1: insufficient eligible public passages in the library
  2: invalid CLI arguments (for example, --output inside the repository)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if "--live" not in sys.argv:
    os.environ.setdefault("SECRET_KEY", "x" * 32)

from sqlalchemy import select  # noqa: E402

from src.core.acquisition.snapshots import (  # noqa: E402
    FilesystemSnapshotStore,
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SourcePurgedError,
)
from src.core.config import settings  # noqa: E402
from src.core.library.entity_extraction import (  # noqa: E402
    ENTITY_TYPES,
    PassageReadConfig,
    read_public_passage_text,
    resolve_public_passage_evidence,
)
from src.core.secret_settings import configured_secret_map  # noqa: E402
from src.core.tools.secrets import MappingSecretProvider  # noqa: E402
from src.models.db.library_passage import LibraryPassage  # noqa: E402
from src.models.db.session import (  # noqa: E402
    close_db,
    get_session_factory,
    init_db,
    tenant_session,
)

DEFAULT_SAMPLE_COUNT = 40
DEFAULT_SEED = 20261225

LABELLING_GUIDE: dict[str, Any] = {
    "types": sorted(ENTITY_TYPES),
    "span_convention": "Half-open Unicode code-point offsets [start, end) into `text` where `text[start:end] == surface`.",
    "span_rules": [
        "Length must be 2 to 80 characters inclusive.",
        "Do not cross a sentence boundary.",
        "Do not include non-overlapping duplicates; pick the exact canonical mention span.",
    ],
    "type_boundaries": {
        "method": "Models, architectures, algorithms, training/inference procedures (e.g., BERT, LoRA, AdamW).",
        "dataset": "Named corpora, benchmarks when cited as data collections (e.g., SQuAD 2.0, ImageNet, PubMedQA).",
        "metric": "Quantitative evaluation measures (e.g., F1, BLEU, ROUGE-L, MRR, recall@10, accuracy).",
        "task": "Research problems or benchmark tasks when framed as the objective (e.g., question answering, named entity recognition).",
    },
}


@dataclass(frozen=True, slots=True)
class SampledPassage:
    passage_id: str
    content_sha256: str
    locator: str
    source_type: str
    text: str
    labels: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class _SamplerConfig:
    live: bool
    org_id: uuid.UUID | None
    output_path: Path
    count: int
    seed: int


def _git_output(cwd: Path, *args: str) -> str | None:
    git_bin = shutil.which("git")
    if git_bin is None:
        return None
    try:
        res = subprocess.run(
            [git_bin, "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return res.stdout.strip()


def _known_repo_roots(repo_root: Path) -> tuple[set[Path], Path | None, set[str]]:
    roots: set[Path] = {repo_root}
    worktrees = _git_output(repo_root, "worktree", "list", "--porcelain")
    if worktrees:
        for line in worktrees.splitlines():
            if line.startswith("worktree "):
                roots.add(Path(line[len("worktree ") :]).resolve())
    common_raw = _git_output(
        repo_root, "rev-parse", "--path-format=absolute", "--git-common-dir"
    )
    common_dir = Path(common_raw).resolve() if common_raw else None
    if common_dir is not None:
        roots.add(common_dir)
        if common_dir.name == ".git":
            roots.add(common_dir.parent.resolve())
    root_commits_raw = _git_output(repo_root, "rev-list", "--max-parents=0", "HEAD")
    root_commits = (
        {line.strip() for line in root_commits_raw.splitlines() if line.strip()}
        if root_commits_raw
        else set()
    )
    return roots, common_dir, root_commits


def _nearest_existing_dir(path: Path) -> Path | None:
    current = path if path.is_dir() else path.parent
    while True:
        if current.exists() and current.is_dir():
            return current
        parent = current.parent
        if parent == current:
            return None
        current = parent


def _assert_outside_repo(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    repo_root = PROJECT_ROOT.resolve()
    roots, repo_common, repo_root_commits = _known_repo_roots(repo_root)
    for root in roots:
        if resolved == root or root in resolved.parents:
            raise ValueError(
                f"refusing to write labelled/unlabelled gate set inside the repository: {resolved}"
            )
    existing_dir = _nearest_existing_dir(resolved)
    if existing_dir is not None:
        target_common_raw = _git_output(
            existing_dir, "rev-parse", "--path-format=absolute", "--git-common-dir"
        )
        target_common = Path(target_common_raw).resolve() if target_common_raw else None
        if (
            target_common is not None
            and repo_common is not None
            and target_common == repo_common
        ):
            raise ValueError(
                f"refusing to write labelled/unlabelled gate set inside the repository: {resolved}"
            )
        if target_common is not None and repo_root_commits:
            target_commits_raw = _git_output(
                existing_dir, "rev-list", "--max-parents=0", "HEAD"
            )
            target_commits = (
                {
                    line.strip()
                    for line in target_commits_raw.splitlines()
                    if line.strip()
                }
                if target_commits_raw
                else set()
            )
            if repo_root_commits & target_commits:
                raise ValueError(
                    f"refusing to write labelled/unlabelled gate set inside the repository: {resolved}"
                )
    return resolved


def sample_passages_deterministic(
    pool: list[SampledPassage],
    *,
    count: int,
    seed: int,
) -> list[SampledPassage]:
    """Deterministically sample ``count`` passages from ``pool`` using a SHA-256 keyed order."""

    def _order_key(p: SampledPassage) -> tuple[str, str, str]:
        digest = hashlib.sha256(
            f"{seed}\x00{p.content_sha256}\x00{p.locator}\x00{p.passage_id}".encode()
        ).hexdigest()
        return (digest, p.content_sha256, p.passage_id)

    ordered = sorted(pool, key=_order_key)
    return ordered[:count]


def _synthetic_dry_run_pool(count: int) -> list[SampledPassage]:
    templates = [
        "We fine-tune BERT on SQuAD 2.0 for extractive question answering and report F1 score.",
        "RoBERTa improves accuracy on MNLI for natural language inference under low-resource regimes.",
        "Using LoRA adaptation on Llama-3 yields higher ROUGE-L on PubMedQA summarization.",
        "Dense Passage Retrieval achieves strong recall@10 on Natural Questions open-domain retrieval.",
    ]
    pool: list[SampledPassage] = []
    for idx in range(max(count, 45)):
        body = f"Sample {idx + 1}: {templates[idx % len(templates)]}"
        pool.append(
            SampledPassage(
                passage_id=str(uuid.UUID(int=idx + 1)),
                content_sha256=f"{idx + 1:064x}",
                locator=f"bytes:0-{len(body.encode('utf-8'))}",
                source_type="search_result",
                text=body,
                labels=[],
            )
        )
    return pool


async def _load_live_public_passages(
    *,
    organization_id: uuid.UUID,
) -> list[SampledPassage]:
    read_config = PassageReadConfig(
        organization_id=organization_id,
        store=FilesystemSnapshotStore(root=Path(settings.SOURCE_SNAPSHOT_DIR)),
        secret_provider=MappingSecretProvider(configured_secret_map()),
    )
    await init_db()
    try:
        session_factory = get_session_factory()
        async with tenant_session(session_factory, organization_id) as session:
            passages = list(
                (
                    await session.execute(
                        select(LibraryPassage)
                        .where(LibraryPassage.organization_id == organization_id)
                        .order_by(LibraryPassage.created_at, LibraryPassage.id)
                    )
                )
                .scalars()
                .all()
            )

        pool: list[SampledPassage] = []
        for passage in passages:
            async with tenant_session(session_factory, organization_id) as session:
                elig = await resolve_public_passage_evidence(
                    session, passage, organization_id=organization_id
                )
                if not elig.eligible or elig.evidence is None:
                    continue
                try:
                    text_body = await read_public_passage_text(
                        session,
                        passage=passage,
                        evidence_row=elig.evidence,
                        read_config=read_config,
                    )
                except (
                    LookupError,
                    SnapshotNotFoundError,
                    SnapshotIntegrityError,
                    SourcePurgedError,
                    OSError,
                ):
                    continue
            pool.append(
                SampledPassage(
                    passage_id=str(passage.id),
                    content_sha256=passage.content_sha256,
                    locator=passage.locator,
                    source_type=passage.source_type,
                    text=text_body,
                    labels=[],
                )
            )
        return pool
    finally:
        await close_db()


def build_sample_payload(
    passages: list[SampledPassage],
    *,
    seed: int,
    live: bool,
    organization_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "mode": "live" if live else "dry_run",
        "seed": seed,
        "count": len(passages),
        "labelling_guide": LABELLING_GUIDE,
        "passages": [asdict(p) for p in passages],
    }
    if organization_id is not None:
        payload["organization_id"] = str(organization_id)
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seeded sampler for L6 Part A entity-extraction labelling set."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Read eligible public passages from DATABASE_URL (default: offline dry-check)",
    )
    parser.add_argument(
        "--organization-id",
        default=None,
        help="Tenant organization UUID (required with --live)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destination JSON path strictly outside the repository",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_SAMPLE_COUNT,
        help=f"Number of passages to sample (default: {DEFAULT_SAMPLE_COUNT})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for deterministic sampling (default: {DEFAULT_SEED})",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> _SamplerConfig:
    if args.count <= 0:
        raise ValueError("--count must be positive.")

    org_id: uuid.UUID | None = None
    if args.live:
        if not args.organization_id:
            raise ValueError("--organization-id is required with --live.")
        if not args.output:
            raise ValueError("--output (outside the repo) is required with --live.")
        org_id = uuid.UUID(args.organization_id)

    raw_output = (
        Path(args.output)
        if args.output
        else Path(tempfile.gettempdir()) / f"l6_dry_run_sample_{args.seed}.json"
    )
    output_path = _assert_outside_repo(raw_output)
    return _SamplerConfig(
        live=args.live,
        org_id=org_id,
        output_path=output_path,
        count=args.count,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    try:
        cfg = _validate_args(_parse_args(argv))
    except ValueError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    if cfg.live and cfg.org_id is not None:
        pool = asyncio.run(_load_live_public_passages(organization_id=cfg.org_id))
    else:
        pool = _synthetic_dry_run_pool(cfg.count)

    if len(pool) < cfg.count:
        sys.stderr.write(
            f"Error: only {len(pool)} eligible public passages found; need {cfg.count}.\n"
        )
        return 1

    sampled = sample_passages_deterministic(pool, count=cfg.count, seed=cfg.seed)
    payload = build_sample_payload(
        sampled,
        seed=cfg.seed,
        live=cfg.live,
        organization_id=cfg.org_id,
    )

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"Wrote {len(sampled)} passages (mode={payload['mode']}, seed={cfg.seed}) "
        f"to {cfg.output_path}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
