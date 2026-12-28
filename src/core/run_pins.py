"""Component identities captured from the execution authority at admission."""

from typing import Final

from src.core.claims.resolution import RESOLVER_EVALUATOR_VERSION
from src.core.contracts.base import canonical_sha256
from src.core.contracts.generation import WORKER_POLICY
from src.core.contracts.pinning import PinnedComponentKind as Kind
from src.core.contracts.pinning import PinnedComponentVersion
from src.models.execution_authority import ExecutionAuthorityBinding
from src.services.prompts.agent_prompts import (
    collect_worker_prompt_pins,
    get_agent_prompt_pin,
)

VERIFIER_EVALUATOR_VERSION: Final = "1"


def evaluator_pins() -> tuple[PinnedComponentVersion, ...]:
    """Identify evaluators, including the source digest of the verification prompt."""
    verifier = get_agent_prompt_pin("verification")
    if verifier is None or verifier.content_sha256 is None:
        raise ValueError("The verification gate requires a verifiable prompt")
    return (
        PinnedComponentVersion(
            kind=Kind.EVALUATOR,
            component_id="claim-support-resolver",
            version=RESOLVER_EVALUATOR_VERSION,
        ),
        PinnedComponentVersion(
            kind=Kind.EVALUATOR,
            component_id="verification-gate",
            version=VERIFIER_EVALUATOR_VERSION,
            content_sha256=verifier.content_sha256,
        ),
    )


def collect_run_pins(
    binding: ExecutionAuthorityBinding, *, catalog_hash: str | None = None
) -> tuple[PinnedComponentVersion, ...]:
    pins = list(
        collect_worker_prompt_pins(worker.worker_type for worker in binding.workers)
    )
    routes = binding.provider_model_policy
    for index, route in enumerate((routes.primary, *routes.fallbacks)):
        role = "primary" if index == 0 else f"fallback-{index}"
        pins.append(
            PinnedComponentVersion(
                kind=Kind.MODEL,
                component_id=f"route:{role}",
                version=f"{route.provider}/{route.model}",
                content_sha256=canonical_sha256(
                    {"provider": route.provider, "model": route.model}
                ),
            )
        )
    pins.append(
        PinnedComponentVersion(
            kind=Kind.POLICY,
            component_id="generation-policy:worker",
            version="1",
            content_sha256=canonical_sha256(WORKER_POLICY.model_dump(mode="json")),
        )
    )
    for worker in binding.workers:
        schema = worker.model_dump(mode="json", include={"output_schema"})[
            "output_schema"
        ]
        digest = canonical_sha256(schema)
        pins.append(
            PinnedComponentVersion(
                kind=Kind.ARTIFACT_SCHEMA,
                component_id=f"worker:{worker.worker_id}:output_schema",
                version=digest[:12],
                content_sha256=digest,
            )
        )
    pins.extend(evaluator_pins())
    if catalog_hash is not None:
        pins.append(
            PinnedComponentVersion(
                kind=Kind.POLICY,
                component_id="model-catalog",
                version=catalog_hash[:12],
                content_sha256=catalog_hash,
            )
        )
    return tuple(pins)
