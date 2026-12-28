"""Executable invariants for the run-level generation policy."""

import math

import pytest
from pydantic import ValidationError

from src.core.contracts.base import canonical_sha256
from src.core.contracts.generation import (
    JUDGE_POLICY,
    JUDGE_SIDE_FAMILIES,
    WORKER_POLICY,
    GenerationOverride,
    GenerationPolicy,
    resolve_policy,
)

_WORKER_POLICY_DIGEST = (
    "d1a0a79c8c47cff359848cda081dfb213499ad363ffa6e660c7b811920a423ce"
)


def test_worker_policy_preserves_todays_values() -> None:
    assert WORKER_POLICY.temperature == 0.7
    assert WORKER_POLICY.top_p == 0.9
    assert WORKER_POLICY.seed is None
    assert WORKER_POLICY.strict is False
    assert WORKER_POLICY.bypass_cache is False


def test_judge_side_families_constant() -> None:
    assert frozenset({"openai", "x-ai"}) == JUDGE_SIDE_FAMILIES
    for slug in ("openai/gpt-5.4-mini", "x-ai/grok-4.3"):
        assert slug.split("/")[0] in JUDGE_SIDE_FAMILIES


def test_judge_policy_is_reasoning_and_strict() -> None:
    assert JUDGE_POLICY.temperature is None
    assert JUDGE_POLICY.top_p is None
    assert JUDGE_POLICY.reasoning_effort == "low"
    assert JUDGE_POLICY.max_tokens == 3200
    assert JUDGE_POLICY.include_usage is True
    assert JUDGE_POLICY.strict is True


def test_non_strict_policy_requires_sampling_params() -> None:
    with pytest.raises(ValidationError):
        GenerationPolicy(strict=False, temperature=None, top_p=0.9)
    with pytest.raises(ValidationError):
        GenerationPolicy(strict=False, temperature=0.7, top_p=None)

    policy = GenerationPolicy(strict=True, temperature=None, top_p=None)

    assert policy.temperature is None
    assert policy.top_p is None


def test_resolve_policy_never_readds_sampling_params() -> None:
    resolved = resolve_policy(
        JUDGE_POLICY, GenerationOverride(seed=3, strict=True, bypass_cache=True)
    )

    assert resolved.temperature is None
    assert resolved.top_p is None


@pytest.mark.parametrize(
    "field, value",
    [
        ("temperature", -0.1),
        ("temperature", 2.1),
        ("temperature", math.nan),
        ("top_p", 0.0),
        ("top_p", 1.01),
        ("seed", -1),
        ("seed", 2**31),
    ],
)
def test_ranges_are_enforced(field: str, value: float) -> None:
    values: dict[str, object] = {"temperature": 0.7, "top_p": 0.9, field: value}

    with pytest.raises(ValidationError):
        GenerationPolicy(**values)


def test_override_cannot_carry_temperature() -> None:
    with pytest.raises(ValidationError):
        GenerationOverride.model_validate({"seed": 1, "temperature": 0.0})


def test_resolve_policy_applies_override_only() -> None:
    resolved = resolve_policy(
        WORKER_POLICY, GenerationOverride(seed=11, bypass_cache=True, strict=True)
    )

    assert resolved.seed == 11
    assert resolved.bypass_cache is True
    assert resolved.strict is True
    assert resolved.temperature == WORKER_POLICY.temperature
    assert resolved.top_p == WORKER_POLICY.top_p
    assert resolve_policy(WORKER_POLICY, None) == WORKER_POLICY


def test_policy_digest_literal() -> None:
    digest = canonical_sha256(WORKER_POLICY.model_dump(mode="json"))

    assert digest == _WORKER_POLICY_DIGEST


_FIXED_BASE = GenerationPolicy(
    seed=7, bypass_cache=True, strict=True, reasoning_effort="low", max_tokens=100
)


def test_resolve_policy_with_an_empty_override_preserves_the_whole_policy() -> None:
    assert resolve_policy(_FIXED_BASE, GenerationOverride()) == _FIXED_BASE


@pytest.mark.parametrize("field", ["strict", "bypass_cache"])
def test_resolve_policy_cannot_weaken_a_flag_the_base_sets(field: str) -> None:
    resolved = resolve_policy(_FIXED_BASE, GenerationOverride(**{field: False}))

    assert getattr(resolved, field) is True


def test_resolve_policy_cannot_clear_a_fixed_seed() -> None:
    assert resolve_policy(_FIXED_BASE, GenerationOverride()).seed == 7


def test_resolve_policy_accepts_a_seed_equal_to_the_fixed_one() -> None:
    assert resolve_policy(_FIXED_BASE, GenerationOverride(seed=7)).seed == 7


def test_resolve_policy_fills_an_unset_seed() -> None:
    assert resolve_policy(WORKER_POLICY, GenerationOverride(seed=9)).seed == 9


def test_resolve_policy_rejects_a_seed_that_conflicts_with_the_fixed_one() -> None:
    with pytest.raises(ValueError, match="seed"):
        resolve_policy(_FIXED_BASE, GenerationOverride(seed=9))
