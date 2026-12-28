"""Multi-domain merge node helpers honoring MULTI_DOMAIN_MERGE_* settings."""

from __future__ import annotations

from typing import Any

from src.agents.models import AgentResult
from src.agents.supervisors.verification_loop import extract_verifiable_text
from src.core.config import settings
from src.core.contracts.pinning import PinnedComponentKind, PinnedVersions

VALID_MULTI_DOMAIN_MERGE_STRATEGIES = frozenset({"concat", "llm"})
MERGE_POLICY_ID = "multi-domain-merge"


def resolve_multi_domain_merge_config(
    pins: PinnedVersions | None = None,
) -> tuple[str, int]:
    """Use the admitted strategy and character limit when available."""
    version = (
        pins.version_of(PinnedComponentKind.POLICY, MERGE_POLICY_ID) if pins else None
    )
    if version is None:
        strategy = str(settings.MULTI_DOMAIN_MERGE_STRATEGY).strip().lower()
        char_limit = int(settings.MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT)
    else:
        strategy, raw_limit = version.split(":")
        char_limit = int(raw_limit)
    if strategy not in VALID_MULTI_DOMAIN_MERGE_STRATEGIES:
        raise ValueError(
            f"MULTI_DOMAIN_MERGE_STRATEGY must be one of "
            f"{sorted(VALID_MULTI_DOMAIN_MERGE_STRATEGIES)}; got {strategy!r}"
        )
    if char_limit < 1:
        raise ValueError(
            f"MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT must be >= 1; got {char_limit}"
        )
    return strategy, char_limit


def bound_upstream_for_multi_domain(
    upstream: dict[str, dict[str, Any]],
    char_limit: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], list[str]]:
    """Bound every parent domain output to ``char_limit`` characters."""
    bounded_upstream: dict[str, dict[str, Any]] = {}
    per_domain_outputs: dict[str, str] = {}
    truncated_domains: list[str] = []

    for worker_id, entry in upstream.items():
        text = extract_verifiable_text(entry.get("output"))
        if len(text) > char_limit:
            bounded_text = text[:char_limit]
            truncated_domains.append(worker_id)
        else:
            bounded_text = text
        per_domain_outputs[worker_id] = bounded_text
        bounded_upstream[worker_id] = {
            **entry,
            "output": {"content": bounded_text},
        }

    return bounded_upstream, per_domain_outputs, truncated_domains


def build_concat_merge_result(
    *,
    task_id: str,
    domains: tuple[str, ...],
    per_domain_outputs: dict[str, str],
    char_limit: int,
    truncated_domains: list[str],
) -> AgentResult:
    """Deterministically concatenate bounded domain outputs without an LLM call."""
    non_empty = {
        worker_id: text
        for worker_id, text in per_domain_outputs.items()
        if text.strip()
    }
    if not non_empty:
        return AgentResult(
            task_id=task_id,
            status="failed",
            output={
                "error": "No non-empty domain outputs to merge",
                "error_code": "EMPTY_MERGE_INPUT",
                "merge_strategy": "concat",
                "domains": list(domains),
                "per_domain_outputs": dict(per_domain_outputs),
                "per_domain_char_limit": char_limit,
                "truncated_domains": list(truncated_domains),
            },
            confidence=0.0,
            execution_time=0.0,
            metadata={
                "merge_strategy": "concat",
                "domains_merged": 0,
            },
        )
    sections = [
        f"## {worker_id}\n{text}" for worker_id, text in per_domain_outputs.items()
    ]
    merged_text = "\n\n".join(sections)
    return AgentResult(
        task_id=task_id,
        status="success",
        output={
            "content": merged_text,
            "comprehensive_narrative": merged_text,
            "merge_strategy": "concat",
            "domains": list(domains),
            "per_domain_outputs": dict(per_domain_outputs),
            "per_domain_char_limit": char_limit,
            "truncated_domains": list(truncated_domains),
        },
        confidence=0.9,
        execution_time=0.0,
        metadata={
            "merge_strategy": "concat",
            "domains_merged": len(non_empty),
        },
    )


__all__ = [
    "VALID_MULTI_DOMAIN_MERGE_STRATEGIES",
    "bound_upstream_for_multi_domain",
    "build_concat_merge_result",
    "resolve_multi_domain_merge_config",
]
