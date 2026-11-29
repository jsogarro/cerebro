#!/usr/bin/env python3
"""Evaluate a multi-worker workflow comparison report against the promotion gate.

Reads a JSON comparison report produced by ``WorkflowComparisonReport.to_dict()``,
runs ``WorkflowPromotionGate``, and optionally verifies immutable catalogue
promotion against ``get_workflow_catalog()`` without modifying defaults.

Exit codes:
  0: promotion approved (and verified if ``--verify-promotion`` was passed)
  2: promotion rejected (sufficient evidence, failed benefit/regression/budget gate)
  3: insufficient evidence, fixture-only report, or invalid/unreadable input
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evals.workflow_comparison import (  # noqa: E402
    ComparisonError,
    WorkflowComparisonReport,
    reject_json_constant,
)
from src.evals.workflow_promotion import (  # noqa: E402
    WorkflowPromotionPolicy,
    evaluate_promotion,
)


def _load_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=reject_json_constant,
    )


def _write_output_safely(path: Path, payload: dict[str, Any]) -> None:
    """Refuse in-repo or existing paths and write decision JSON with mode 0600."""
    resolved = path.resolve()
    if resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError("output path must be outside the repository")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(
        str(resolved),
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a workflow comparison report for catalogue promotion."
    )
    parser.add_argument(
        "--report",
        required=True,
        type=Path,
        help="Path to the JSON WorkflowComparisonReport file.",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Optional path to a JSON WorkflowPromotionPolicy file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional new path outside the repository to write the JSON decision (mode 0600).",
    )
    parser.add_argument(
        "--verify-promotion",
        action="store_true",
        help="Verify immutable catalogue promotion without mutating defaults.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = WorkflowComparisonReport.from_dict(_load_json(args.report))
        policy = (
            WorkflowPromotionPolicy.from_dict(_load_json(args.policy))
            if args.policy is not None
            else WorkflowPromotionPolicy()
        )
    except (OSError, ValueError, KeyError, TypeError, ComparisonError) as exc:
        print(f"invalid comparison input: {exc}", file=sys.stderr)
        return 3

    decision = evaluate_promotion(report, policy=policy)
    payload: dict[str, Any] = decision.to_dict()

    if args.verify_promotion and decision.approved:
        from src.api.services.workflow_catalog import (
            PromotionRejectedError,
            get_test_workflow_catalog,
            get_workflow_catalog,
            promote_workflow_variant,
        )

        try:
            promoted = promote_workflow_variant(
                get_workflow_catalog(),
                decision.candidate_workflow_id,
                decision,
                candidate_catalog=get_test_workflow_catalog(),
                expected_report_digest=report.report_digest(),
            )
            payload["promoted_catalog_hash"] = promoted.catalog_hash
        except PromotionRejectedError as exc:
            payload["promotion_verification_error"] = str(exc)
            if args.output is not None:
                try:
                    _write_output_safely(args.output, payload)
                except (OSError, ValueError) as write_exc:
                    print(f"invalid output path: {write_exc}", file=sys.stderr)
                    return 3
            print(f"promotion verification failed: {exc}", file=sys.stderr)
            return 3

    if args.output is not None:
        try:
            _write_output_safely(args.output, payload)
        except (OSError, ValueError) as exc:
            print(f"invalid output path: {exc}", file=sys.stderr)
            return 3

    if decision.approved:
        return 0
    if decision.status == "rejected":
        return 2
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
