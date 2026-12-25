#!/usr/bin/env python3
"""Evaluate L6 Part A scientific entity extraction against a labelled passage set.

Offline dry-check (default, zero network or provider cost):
    CEREBRO_DISABLE_DOTENV=1 .venv/bin/python scripts/eval_l6_entity_extraction.py

Live owner-run gate check against the labelled 40-passage set (bounded by --max-cost-usd):
    .venv/bin/python scripts/eval_l6_entity_extraction.py \\
        --live --labels /path/outside/repo/l6_labelled_40.json \\
        --provider deepseek --model deepseek-chat --max-cost-usd 1.00

Exit codes:
  0: evaluation completed and met the L6 Part A merge gate
  1: evaluation completed but missed the L6 Part A merge gate
  2: invalid CLI arguments, malformed labels file, or budget exceeded
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if "--live" not in sys.argv:
    os.environ.setdefault("SECRET_KEY", "x" * 32)

from src.core.budget import BudgetExceededError, BudgetLedger  # noqa: E402
from src.core.contracts import ExecutionBudget  # noqa: E402
from src.core.library.entity_extraction import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    ENTITY_TYPES,
    ModelEntityExtractor,
    RawMention,
    VerifiedMention,
    build_single_provider,
    verify_mentions,
)

EXACT_PRECISION_GATE = 0.75
EXACT_RECALL_GATE = 0.60
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 20261225
WILSON_Z_95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class LabelledSpan:
    type: str
    start: int
    end: int
    surface: str


@dataclass(frozen=True, slots=True)
class LabelledPassage:
    passage_id: str
    text: str
    labels: tuple[LabelledSpan, ...]


@dataclass(frozen=True, slots=True)
class PassageCounts:
    passage_id: str
    predicted: int
    gold: int
    exact_tp: int
    overlap_tp: int
    span_valid: int


@dataclass(frozen=True, slots=True)
class ScoreContext:
    mode: str
    provider: str
    model: str
    total_tokens: int
    total_cost_usd: Decimal
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    mode: str
    provider: str
    model: str
    passage_count: int
    gold_total: int
    predicted_total: int
    exact_tp: int
    overlap_tp: int
    exact_precision: float
    exact_precision_boot_lb: float
    exact_precision_wilson_lb: float
    exact_recall: float
    exact_recall_boot_lb: float
    exact_recall_wilson_lb: float
    overlap_precision: float
    overlap_precision_boot_lb: float
    overlap_precision_wilson_lb: float
    overlap_recall: float
    overlap_recall_boot_lb: float
    overlap_recall_wilson_lb: float
    span_existence_rate: float
    total_tokens: int
    total_cost_usd: Decimal
    cost_per_1000_passages: Decimal
    passed_gate: bool


def wilson_lower_bound(successes: int, total: int, *, z: float = WILSON_Z_95) -> float:
    """Two-sided 95% Wilson score interval lower bound (reference only)."""
    if total <= 0:
        return 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return max(0.0, (center - margin) / denom)


def _match_counts_for_passage(
    passage_id: str,
    text: str,
    predicted: Sequence[VerifiedMention],
    gold: Sequence[LabelledSpan],
) -> PassageCounts:
    span_valid = sum(
        1
        for m in predicted
        if 0 <= m.start < m.end <= len(text) and text[m.start : m.end] == m.surface
    )

    gold_exact_keys = {(g.type, g.start, g.end) for g in gold}
    pred_exact_keys = {(p.type, p.start, p.end) for p in predicted}
    exact_tp = len(gold_exact_keys & pred_exact_keys)

    used_gold: set[int] = set()
    used_pred: set[int] = set()
    overlap_tp = 0
    for pi, p in enumerate(predicted):
        for gi, g in enumerate(gold):
            if gi in used_gold:
                continue
            if p.type == g.type and p.start == g.start and p.end == g.end:
                used_pred.add(pi)
                used_gold.add(gi)
                overlap_tp += 1
                break
    for pi, p in enumerate(predicted):
        if pi in used_pred:
            continue
        for gi, g in enumerate(gold):
            if gi in used_gold:
                continue
            if p.type == g.type and p.start < g.end and g.start < p.end:
                used_pred.add(pi)
                used_gold.add(gi)
                overlap_tp += 1
                break

    return PassageCounts(
        passage_id=passage_id,
        predicted=len(predicted),
        gold=len(gold),
        exact_tp=exact_tp,
        overlap_tp=overlap_tp,
        span_valid=span_valid,
    )


def _splitmix64_next(state: int) -> tuple[int, int]:
    """Deterministic 64-bit SplitMix64 step for reproducible bootstrap resampling."""
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


def passage_bootstrap_lower_bound(
    passage_counts: Sequence[PassageCounts],
    *,
    num_attr: str,
    den_attr: str,
    iterations: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> float:
    """Lower bound of the 95% passage-cluster bootstrap interval (2.5th percentile)."""
    n = len(passage_counts)
    if n == 0:
        return 0.0
    pairs = [(getattr(p, num_attr), getattr(p, den_attr)) for p in passage_counts]
    state = seed & 0xFFFFFFFFFFFFFFFF
    samples: list[float] = []
    for _ in range(iterations):
        num = 0
        den = 0
        for _ in range(n):
            state, draw = _splitmix64_next(state)
            p_num, p_den = pairs[draw % n]
            num += p_num
            den += p_den
        samples.append(num / den if den > 0 else 0.0)
    samples.sort()
    idx = max(0, int(0.025 * len(samples)))
    return samples[idx]


def score_predictions(
    passages: Sequence[LabelledPassage],
    predictions_by_id: dict[str, Sequence[VerifiedMention]],
    *,
    context: ScoreContext,
) -> EvaluationReport:
    """Compute exact/overlap precision & recall, passage bootstrap LB, Wilson LB, and gate status."""
    counts = [
        _match_counts_for_passage(
            p.passage_id,
            p.text,
            predictions_by_id.get(p.passage_id, ()),
            p.labels,
        )
        for p in passages
    ]
    gold_total = sum(c.gold for c in counts)
    pred_total = sum(c.predicted for c in counts)
    exact_tp = sum(c.exact_tp for c in counts)
    overlap_tp = sum(c.overlap_tp for c in counts)
    span_valid = sum(c.span_valid for c in counts)

    exact_prec = exact_tp / pred_total if pred_total else 0.0
    exact_rec = exact_tp / gold_total if gold_total else 0.0
    overlap_prec = overlap_tp / pred_total if pred_total else 0.0
    overlap_rec = overlap_tp / gold_total if gold_total else 0.0
    span_rate = span_valid / pred_total if pred_total else 1.0

    exact_prec_boot = passage_bootstrap_lower_bound(
        counts,
        num_attr="exact_tp",
        den_attr="predicted",
        iterations=context.bootstrap_samples,
        seed=context.bootstrap_seed,
    )
    exact_rec_boot = passage_bootstrap_lower_bound(
        counts,
        num_attr="exact_tp",
        den_attr="gold",
        iterations=context.bootstrap_samples,
        seed=context.bootstrap_seed + 1,
    )
    overlap_prec_boot = passage_bootstrap_lower_bound(
        counts,
        num_attr="overlap_tp",
        den_attr="predicted",
        iterations=context.bootstrap_samples,
        seed=context.bootstrap_seed + 2,
    )
    overlap_rec_boot = passage_bootstrap_lower_bound(
        counts,
        num_attr="overlap_tp",
        den_attr="gold",
        iterations=context.bootstrap_samples,
        seed=context.bootstrap_seed + 3,
    )

    n_passages = len(passages)
    cost_per_1k = (
        (context.total_cost_usd * Decimal("1000") / Decimal(n_passages)).quantize(
            Decimal("0.0001")
        )
        if n_passages > 0
        else Decimal("0.0000")
    )
    passed = (
        exact_prec_boot >= EXACT_PRECISION_GATE
        and exact_rec_boot >= EXACT_RECALL_GATE
        and span_rate == 1.0
    )

    return EvaluationReport(
        mode=context.mode,
        provider=context.provider,
        model=context.model,
        passage_count=n_passages,
        gold_total=gold_total,
        predicted_total=pred_total,
        exact_tp=exact_tp,
        overlap_tp=overlap_tp,
        exact_precision=exact_prec,
        exact_precision_boot_lb=exact_prec_boot,
        exact_precision_wilson_lb=wilson_lower_bound(exact_tp, pred_total),
        exact_recall=exact_rec,
        exact_recall_boot_lb=exact_rec_boot,
        exact_recall_wilson_lb=wilson_lower_bound(exact_tp, gold_total),
        overlap_precision=overlap_prec,
        overlap_precision_boot_lb=overlap_prec_boot,
        overlap_precision_wilson_lb=wilson_lower_bound(overlap_tp, pred_total),
        overlap_recall=overlap_rec,
        overlap_recall_boot_lb=overlap_rec_boot,
        overlap_recall_wilson_lb=wilson_lower_bound(overlap_tp, gold_total),
        span_existence_rate=span_rate,
        total_tokens=context.total_tokens,
        total_cost_usd=context.total_cost_usd,
        cost_per_1000_passages=cost_per_1k,
        passed_gate=passed,
    )


def format_report_table(report: EvaluationReport) -> str:
    """Format the L6 Part A absolute gate table (exact + overlap + cost/1k)."""
    prec_gate = (
        "PASS" if report.exact_precision_boot_lb >= EXACT_PRECISION_GATE else "FAIL"
    )
    rec_gate = "PASS" if report.exact_recall_boot_lb >= EXACT_RECALL_GATE else "FAIL"
    overall = "PASS" if report.passed_gate else "FAIL"

    lines = [
        f"L6 Part A Entity Extraction Gate ({report.mode} | {report.provider}:{report.model})",
        f"Passages: {report.passage_count} | Gold mentions: {report.gold_total} | Stored mentions: {report.predicted_total}",
        "",
        "| Metric | Exact | Exact 95% Boot LB | Exact Wilson LB (ref) | Overlap | Overlap 95% Boot LB | Baseline | Threshold | Gate |",
        "|---|---|---|---|---|---|---|---|---|",
        (
            f"| Precision | {report.exact_precision:.3f} ({report.exact_tp}/{report.predicted_total}) "
            f"| {report.exact_precision_boot_lb:.3f} "
            f"| {report.exact_precision_wilson_lb:.3f} "
            f"| {report.overlap_precision:.3f} ({report.overlap_tp}/{report.predicted_total}) "
            f"| {report.overlap_precision_boot_lb:.3f} "
            f"| none (absolute) | >= {EXACT_PRECISION_GATE:.2f} | {prec_gate} |"
        ),
        (
            f"| Recall | {report.exact_recall:.3f} ({report.exact_tp}/{report.gold_total}) "
            f"| {report.exact_recall_boot_lb:.3f} "
            f"| {report.exact_recall_wilson_lb:.3f} "
            f"| {report.overlap_recall:.3f} ({report.overlap_tp}/{report.gold_total}) "
            f"| {report.overlap_recall_boot_lb:.3f} "
            f"| none (absolute) | >= {EXACT_RECALL_GATE:.2f} | {rec_gate} |"
        ),
        "",
        f"Span existence rate: {report.span_existence_rate:.3f}",
        f"Tokens: {report.total_tokens} | Total cost: ${report.total_cost_usd:.4f} | Cost per 1,000 passages: ${report.cost_per_1000_passages:.4f}",
        f"Overall L6 Part A Gate: {overall}",
    ]
    return "\n".join(lines)


def _parse_label_span(pid: str, text: str, label: Any) -> LabelledSpan:
    if not isinstance(label, dict):
        raise TypeError(f"passage {pid!r} has non-object label")
    etype = label.get("type")
    start = label.get("start")
    end = label.get("end")
    surface = label.get("surface")
    if etype not in ENTITY_TYPES:
        raise ValueError(f"passage {pid!r} has invalid label type {etype!r}")
    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(end, int)
        or isinstance(end, bool)
        or not isinstance(surface, str)
        or not (0 <= start < end <= len(text))
        or text[start:end] != surface
    ):
        raise ValueError(
            f"passage {pid!r} label span {start}:{end} does not match surface {surface!r}"
        )
    return LabelledSpan(type=etype, start=start, end=end, surface=surface)


def load_labelled_passages(path: Path) -> list[LabelledPassage]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("passages") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError("labels file must contain a non-empty 'passages' list")
    parsed: list[LabelledPassage] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise TypeError(f"passage entry {idx} must be an object")
        pid = str(entry.get("passage_id") or f"p-{idx}")
        text = entry.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError(f"passage {pid!r} missing non-empty text")
        raw_labels = entry.get("labels", [])
        if not isinstance(raw_labels, list):
            raise TypeError(f"passage {pid!r} labels must be a list")
        spans = [_parse_label_span(pid, text, label) for label in raw_labels]
        parsed.append(LabelledPassage(passage_id=pid, text=text, labels=tuple(spans)))
    return parsed


def _synthetic_labelled_fixture() -> list[LabelledPassage]:
    """40-passage offline dry-check fixture with 160 verified gold spans."""
    templates = [
        (
            "We evaluate BERT on SQuAD 2.0 for question answering and achieve high F1 score.",
            [
                ("method", "BERT"),
                ("dataset", "SQuAD 2.0"),
                ("task", "question answering"),
                ("metric", "F1 score"),
            ],
        ),
        (
            "Fine-tuning RoBERTa on MNLI for natural language inference improves accuracy.",
            [
                ("method", "RoBERTa"),
                ("dataset", "MNLI"),
                ("task", "natural language inference"),
                ("metric", "accuracy"),
            ],
        ),
        (
            "Applying LoRA to PubMedQA biomedical summarization increases ROUGE-L.",
            [
                ("method", "LoRA"),
                ("dataset", "PubMedQA"),
                ("task", "biomedical summarization"),
                ("metric", "ROUGE-L"),
            ],
        ),
        (
            "Dense Passage Retrieval improves recall@10 on Natural Questions passage retrieval.",
            [
                ("method", "Dense Passage Retrieval"),
                ("metric", "recall@10"),
                ("dataset", "Natural Questions"),
                ("task", "passage retrieval"),
            ],
        ),
    ]
    passages: list[LabelledPassage] = []
    for idx in range(40):
        body, specs = templates[idx % len(templates)]
        text = f"Passage {idx + 1}: {body}"
        spans: list[LabelledSpan] = []
        for etype, surface in specs:
            start = text.index(surface)
            spans.append(
                LabelledSpan(
                    type=etype,
                    start=start,
                    end=start + len(surface),
                    surface=surface,
                )
            )
        passages.append(
            LabelledPassage(
                passage_id=f"dry-{idx + 1:02d}",
                text=text,
                labels=tuple(spans),
            )
        )
    return passages


def _stub_dry_run_predictions(
    passages: Sequence[LabelledPassage],
) -> dict[str, tuple[VerifiedMention, ...]]:
    """Deterministic offline stub exercising ``verify_mentions``."""
    preds: dict[str, tuple[VerifiedMention, ...]] = {}
    for p in passages:
        raw_candidates = [
            RawMention(type=g.type, start=g.start, end=g.end, surface=g.surface)
            for g in p.labels
        ]
        preds[p.passage_id] = verify_mentions(p.text, raw_candidates).verified
    return preds


async def _run_live_extraction(
    passages: Sequence[LabelledPassage],
    *,
    provider_name: str,
    model_name: str,
    max_cost_usd: Decimal,
) -> tuple[dict[str, tuple[VerifiedMention, ...]], int, Decimal]:
    provider = build_single_provider(provider_name)
    extractor = ModelEntityExtractor(
        provider=provider,
        provider_name=provider_name,
        model_name=model_name,
        max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
    )
    ledger = BudgetLedger(
        ExecutionBudget(
            max_cost_usd=max_cost_usd,
            max_total_tokens=1_000_000_000,
            max_tool_invocations=0,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=60,
        ),
        tool_class_limits={},
    )
    preds: dict[str, tuple[VerifiedMention, ...]] = {}
    for p in passages:
        result = await extractor.extract(p.text, ledger=ledger)
        preds[p.passage_id] = result.verification.verified if result.succeeded else ()
    return preds, ledger.tokens_used, ledger.cost_used


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate L6 Part A entity extraction against a labelled passage set."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Invoke real named provider (default: offline dry-check)",
    )
    parser.add_argument(
        "--labels",
        default=None,
        help="Path to owner-labelled JSON file (required with --live)",
    )
    parser.add_argument(
        "--provider",
        default="stub_dry_run",
        help="Single model provider name (required with --live; no fallback)",
    )
    parser.add_argument(
        "--model",
        default="stub-model",
        help="Model identifier on --provider (required with --live)",
    )
    parser.add_argument(
        "--max-cost-usd",
        default="0.00",
        help="Hard USD budget ceiling (required positive with --live)",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help=f"Passage-level bootstrap iterations (default: {DEFAULT_BOOTSTRAP_SAMPLES})",
    )
    return parser.parse_args(argv)


def _execute_eval(args: argparse.Namespace) -> EvaluationReport:
    try:
        max_cost = Decimal(args.max_cost_usd)
    except InvalidOperation as exc:
        raise ValueError(f"invalid --max-cost-usd: {args.max_cost_usd!r}") from exc
    if not max_cost.is_finite() or max_cost < 0:
        raise ValueError("--max-cost-usd must be finite and >= 0.")

    if args.live:
        if not args.labels:
            raise ValueError("--labels is required with --live.")
        if args.provider == "stub_dry_run" or args.model == "stub-model":
            raise ValueError("--provider and --model are required with --live.")
        if max_cost <= 0:
            raise ValueError("--max-cost-usd must be > 0 with --live.")
        passages = load_labelled_passages(Path(args.labels))
        preds, total_tokens, total_cost = asyncio.run(
            _run_live_extraction(
                passages,
                provider_name=args.provider,
                model_name=args.model,
                max_cost_usd=max_cost,
            )
        )
        mode = "live"
    else:
        passages = (
            load_labelled_passages(Path(args.labels))
            if args.labels
            else _synthetic_labelled_fixture()
        )
        preds = _stub_dry_run_predictions(passages)
        total_tokens = 0
        total_cost = Decimal("0")
        mode = "offline-dry-check"

    return score_predictions(
        passages,
        preds,
        context=ScoreContext(
            mode=mode,
            provider=args.provider,
            model=args.model,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            bootstrap_samples=args.bootstrap_samples,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        report = _execute_eval(args)
    except (
        OSError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
        BudgetExceededError,
    ) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    sys.stdout.write(format_report_table(report) + "\n")
    return 0 if report.passed_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
