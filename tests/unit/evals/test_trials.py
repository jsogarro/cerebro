import os
import subprocess
import sys
from uuid import uuid4

import pytest

from src.core.config import settings
from src.core.generation_record import GenerationObserver, GenerationRecord
from src.evals import trials


def _call(**changes):
    fields = {
        "call_id": uuid4().hex,
        "seed": trials.derive_trial_seed("run", 1),
        "strict": True,
        "cache_bypass": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "reasoning_effort": None,
        "model_requested": "a/b",
        "model_observed": "a/b",
        "upstream_provider": "provider",
        "generation_id_sha256": None,
        "upstream_cache_hit": False,
        "prompt_sha256": "c" * 64,
        "finish_reason": "stop",
    }
    return GenerationRecord(**(fields | changes))


def _record(*calls, attempt=1, truncated=False, **evidence):
    observer = GenerationObserver()
    for call in calls:
        observer.record(call)
    observer.start_attempt(attempt)
    payload = observer.payload()
    if truncated is None:
        del payload["truncated"]
    else:
        payload["truncated"] = truncated
    return _read(
        {
            "generation": payload,
            "workflow_attempt": attempt,
            "attempt_call_count": sum(call.attempt == attempt for call in calls),
            "stateful_routing_disabled": True,
            **evidence,
        }
    )


def _read(payload):
    return trials.trial_record_from_payload(
        payload,
        run_key="run",
        trial_index=1,
        pins_sha256="a" * 64,
        output_sha256="b" * 64,
    )


def test_trial_seeds_are_distinct_and_reproducible():
    seeds = [trials.derive_trial_seed("run", i) for i in range(8)]
    assert len(set(seeds)) == 8
    assert all(0 <= seed < 2**31 for seed in seeds)
    assert seeds == [trials.derive_trial_seed("run", i) for i in range(8)]
    assert seeds != [trials.derive_trial_seed("another run", i) for i in range(8)]


def test_trial_seeds_match_across_interpreters():
    command = [
        sys.executable,
        "-c",
        "from src.evals.trials import derive_trial_seed; "
        "print([derive_trial_seed('run', i) for i in range(8)])",
    ]
    first, second = (
        subprocess.check_output(command, env={**os.environ, "PYTHONHASHSEED": salt})
        for salt in ("1", "2")
    )
    assert first == second


@pytest.mark.parametrize("count", [2, None, True])
def test_call_count_must_match_the_attempt(count):
    with pytest.raises(trials.TrialsNotIndependentError, match="count"):
        _record(_call(), attempt_call_count=count)


def test_duplicate_call_cannot_replace_a_dropped_call():
    call = _call()
    with pytest.raises(trials.TrialsNotIndependentError, match="duplicate"):
        _record(call, call)


@pytest.mark.parametrize("truncated", [None, 0])
def test_completeness_must_be_explicit(truncated):
    with pytest.raises(trials.TrialsNotIndependentError, match="truncated"):
        _record(_call(), truncated=truncated)


def test_observer_cannot_identify_the_succeeding_attempt():
    with pytest.raises(trials.TrialsNotIndependentError, match="attempt"):
        _record(_call(), _call(attempt=2, seed=None), workflow_attempt=2)


def test_record_cannot_belong_to_a_later_attempt():
    with pytest.raises(trials.TrialsNotIndependentError, match="attempt"):
        _record(_call(), _call(attempt=2))


@pytest.mark.parametrize("restricted", [False, None])
def test_routing_restrictions_must_be_confirmed(restricted):
    with pytest.raises(trials.TrialsNotIndependentError, match="routing"):
        _record(_call(), stateful_routing_disabled=restricted)


def test_strictness_must_be_confirmed_on_each_call():
    with pytest.raises(trials.TrialsNotIndependentError, match="strict"):
        _record(_call(), _call(strict=False))


def test_trial_record_has_only_verification_fields():
    marker = "CASE-PRIVATE-731"
    record = _record(_call(model_observed=marker, upstream_provider=marker))
    assert record.model_dump() == {
        "trial_index": 1,
        "temperature": 0.7,
        "pins_sha256": "a" * 64,
        "output_sha256": "b" * 64,
        "seed_sent": trials.derive_trial_seed("run", 1),
        "cache_bypassed": True,
        "attempt": 1,
        "call_count": 1,
    }


def test_seed_collision_is_refused(monkeypatch):
    monkeypatch.setattr(trials, "canonical_sha256", lambda _: "a" * 64)
    with pytest.raises(trials.TrialsNotIndependentError, match="collision"):
        trials.derive_trial_seed("run", 1)


def test_independent_trial_policy_restricts_routing_and_carries_override():
    policy = trials.independent_trial_policy("run", 1)
    assert policy.restricts_routing
    assert not policy.adaptive_routing_allowed and not policy.memory_routing_allowed
    assert not policy.fixture_mode and policy.provider_execution_allowed
    assert policy.generation.strict and policy.generation.bypass_cache
    assert policy.generation.seed == trials.derive_trial_seed("run", 1)


def test_policy_refused_when_memory_routing_is_enabled(monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_INFORMED_ROUTING_ENABLED", True)
    with pytest.raises(trials.TrialsNotIndependentError, match="memory"):
        trials.independent_trial_policy("run", 1)


def test_record_uses_only_the_succeeding_attempt():
    record = _record(
        _call(attempt=1, seed=123, model_observed="failed"),
        _call(attempt=1, upstream_cache_hit=None, upstream_provider="failed"),
        _call(attempt=2, temperature=0.6),
        attempt=2,
    )
    assert record.attempt == 2
    assert record.temperature == 0.6
    assert record.call_count == 1
    assert record.cache_bypassed


@pytest.mark.parametrize(
    "changes", [{"upstream_cache_hit": True}, {"cache_bypass": False}]
)
def test_upstream_cache_hit_is_not_independent(changes):
    assert not _record(_call(), _call(**changes)).cache_bypassed


def test_unverified_cache_state_raises_even_after_a_hit():
    with pytest.raises(
        trials.TrialsNotIndependentError, match="cache state unverified"
    ):
        _record(_call(upstream_cache_hit=True), _call(upstream_cache_hit=None))


def test_record_built_from_payload_not_from_intent():
    record = _record(_call())
    assert record.seed_sent == trials.derive_trial_seed("run", 1)
    assert record.attempt == record.call_count == 1
    for calls in [(), (_call(), _call(seed=123)), (_call(seed=None),)]:
        with pytest.raises(
            trials.TrialsNotIndependentError, match="seed never reached the wire"
        ):
            _record(*calls)


def test_incomplete_evidence_cannot_certify_a_trial():
    with pytest.raises(trials.TrialsNotIndependentError, match="truncated"):
        _record(_call(), truncated=True)
    for temperature in (None, 0.3):
        with pytest.raises(trials.TrialsNotIndependentError, match="temperature"):
            _record(_call(), _call(temperature=temperature))


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("seed", "seed never reached the wire"),
        ("upstream_cache_hit", "cache state unverified"),
    ],
)
def test_missing_wire_field_has_the_same_outcome_as_null(field, message):
    call = _call().model_dump(mode="json")
    del call[field]
    payload = {
        "workflow_attempt": 1,
        "attempt_call_count": 1,
        "stateful_routing_disabled": True,
        "generation": {"attempt": 1, "records": [call], "truncated": False},
    }
    with pytest.raises(trials.TrialsNotIndependentError, match=message):
        _read(payload)
