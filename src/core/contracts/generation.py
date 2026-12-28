"""Sampling and routing parameters a model call is made under.

A run is only reproducible if the parameters that shape each generation are a
declared contract rather than literals scattered across call sites. ``None``
on a sampling field means "not sent": reasoning models reject or ignore
``temperature`` and ``top_p``, so the provider must omit the key, not send null.
"""

from typing import Final, Literal, Self

from pydantic import Field, model_validator

from .base import ContractModel

GENERATION_OVERRIDE_CONTEXT_KEY: Final[str] = "generation_override"
GENERATION_OBSERVER_CONTEXT_KEY: Final[str] = "generation_observer"

JUDGE_MODEL_SLUGS: Final = frozenset({"openai/gpt-5.4-mini", "x-ai/grok-4.3"})
# Model-family prefixes (``slug.split("/")[0]``) of every judge-side slug.
JUDGE_SIDE_FAMILIES: Final[frozenset[str]] = frozenset({"openai", "x-ai"})
GENERATION_POLICY_UNSUPPORTED: Final = "generation_policy_unsupported"


def is_judge_model(model: str) -> bool:
    """Compare the base model ID independently of OpenRouter routing modifiers."""
    slug = model.strip().lower().removeprefix("openrouter/").removeprefix("openrouter:")
    return slug.partition(":")[0] in JUDGE_MODEL_SLUGS


class GenerationPolicyUnsupportedError(RuntimeError):
    """The selected provider cannot enforce the requested generation policy."""


class GenerationPolicy(ContractModel):
    """Immutable generation parameters for one call site."""

    temperature: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    include_usage: bool = False
    seed: int | None = Field(default=None, ge=0, lt=2**31)
    bypass_cache: bool = False
    strict: bool = False

    @model_validator(mode="after")
    def require_sampling_params_unless_strict(self) -> Self:
        # Only a strict policy is refused by providers that cannot omit the keys.
        if not self.strict and (self.temperature is None or self.top_p is None):
            raise ValueError("A non-strict policy must set both temperature and top_p")
        return self


class GenerationOverride(ContractModel):
    """The only fields a run may change on a call site's policy."""

    seed: int | None = Field(default=None, ge=0, lt=2**31)
    bypass_cache: bool = False
    strict: bool = False


WORKER_POLICY: Final[GenerationPolicy] = GenerationPolicy(temperature=0.7, top_p=0.9)

JUDGE_POLICY: Final[GenerationPolicy] = GenerationPolicy(
    reasoning_effort="low",
    max_tokens=3200,
    include_usage=True,
    strict=True,
)


def resolve_policy(
    base: GenerationPolicy, override: GenerationOverride | None
) -> GenerationPolicy:
    """Apply ``override`` to ``base``; an override can only tighten a policy."""

    if override is None:
        return base
    if base.seed is not None and override.seed not in (None, base.seed):
        raise ValueError("Generation override conflicts with the fixed base seed")
    return base.model_copy(
        update={
            "seed": base.seed if override.seed is None else override.seed,
            "bypass_cache": base.bypass_cache or override.bypass_cache,
            "strict": base.strict or override.strict,
        }
    )
