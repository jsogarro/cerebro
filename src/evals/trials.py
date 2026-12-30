"""Request and verify independently seeded, plan-backed evaluation runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, ValidationError

from src.core.contracts.base import ContentSha256, canonical_sha256
from src.core.contracts.generation import GenerationOverride
from src.core.generation_record import GenerationRecord

if TYPE_CHECKING:
    from src.ai_brain.router.routing_types import RoutingExecutionPolicy


class TrialsNotIndependentError(ValueError):
    """The trial policy or its recorded execution cannot establish independence."""


class TrialRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    trial_index: int
    temperature: float
    pins_sha256: ContentSha256
    output_sha256: ContentSha256
    seed_sent: int
    cache_bypassed: bool
    attempt: int
    call_count: int


def derive_trial_seed(run_key: str, trial_index: int) -> int:
    """Derive a 31-bit seed and reject a collision with an earlier index."""
    if trial_index < 0:
        raise ValueError("trial_index must be nonnegative")

    def seed_at(index: int) -> int:
        return int(canonical_sha256([run_key, index])[:8], 16) >> 1

    seed = seed_at(trial_index)
    if any(seed_at(index) == seed for index in range(trial_index)):
        raise TrialsNotIndependentError("trial seed collision")
    return seed


def independent_trial_policy(run_key: str, trial_index: int) -> RoutingExecutionPolicy:
    from src.ai_brain.router.routing_types import RoutingExecutionPolicy
    from src.core.config import settings

    if settings.MEMORY_INFORMED_ROUTING_ENABLED:
        raise TrialsNotIndependentError("memory routing is enabled")
    return RoutingExecutionPolicy(
        adaptive_routing_allowed=False,
        memory_routing_allowed=False,
        generation=GenerationOverride(
            seed=derive_trial_seed(run_key, trial_index), bypass_cache=True, strict=True
        ),
    )


def _final_attempt_calls(payload: Mapping[str, Any]) -> list[GenerationRecord]:
    generation = payload.get("generation")
    if not isinstance(generation, Mapping):
        raise TrialsNotIndependentError("seed never reached the wire")
    if generation.get("truncated") is not False:
        raise TrialsNotIndependentError("missing or truncated generation evidence")
    attempt = payload.get("workflow_attempt")
    if (
        type(attempt) is not int
        or attempt < 1
        or type(generation.get("attempt")) is not int
        or generation["attempt"] != attempt
    ):
        raise TrialsNotIndependentError("unverified workflow attempt")
    records = generation.get("records")
    if not isinstance(records, list):
        raise TrialsNotIndependentError("seed never reached the wire")
    calls = []
    for record in records:
        if (
            not isinstance(record, Mapping)
            or type(record.get("attempt")) is not int
            or not 1 <= record["attempt"] <= attempt
        ):
            raise TrialsNotIndependentError("unverified generation attempt")
        if record["attempt"] == attempt:
            try:
                calls.append(
                    GenerationRecord.model_validate(
                        {"seed": None, "upstream_cache_hit": None, **record}
                    )
                )
            except ValidationError as exc:
                raise TrialsNotIndependentError("invalid generation evidence") from exc
    count = payload.get("attempt_call_count")
    if type(count) is not int or count != len(calls):
        raise TrialsNotIndependentError(
            "generation count differs from dispatched calls"
        )
    if len({call.call_id for call in calls}) != count:
        raise TrialsNotIndependentError("duplicate generation call")
    return calls


def trial_record_from_payload(
    payload: Mapping[str, Any],
    *,
    run_key: str,
    trial_index: int,
    pins_sha256: ContentSha256,
    output_sha256: ContentSha256,
) -> TrialRecord:
    """Read the generation evidence from a run.succeeded event."""
    calls = _final_attempt_calls(payload)
    if payload.get("stateful_routing_disabled") is not True:
        raise TrialsNotIndependentError("stateful routing restrictions unverified")
    if any(not call.strict for call in calls):
        raise TrialsNotIndependentError("non-strict generation call")
    expected = derive_trial_seed(run_key, trial_index)
    seed = calls[0].seed if calls else None
    if seed is None or any(call.seed != expected for call in calls):
        raise TrialsNotIndependentError("seed never reached the wire")
    if any(call.upstream_cache_hit is None for call in calls):
        raise TrialsNotIndependentError("cache state unverified")
    temperature = calls[0].temperature
    if temperature is None or any(call.temperature != temperature for call in calls):
        raise TrialsNotIndependentError("no single observed temperature")
    return TrialRecord(
        trial_index=trial_index,
        temperature=temperature,
        pins_sha256=pins_sha256,
        output_sha256=output_sha256,
        attempt=calls[0].attempt,
        call_count=len(calls),
        seed_sent=seed,
        cache_bypassed=all(
            call.cache_bypass and call.upstream_cache_hit is False for call in calls
        ),
    )
