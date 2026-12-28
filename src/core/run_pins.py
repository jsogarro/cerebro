"""Component identities captured from the execution authority at admission."""

from typing import Final

from src.agents.supervisors.verification_loop import (
    MAX_VERIFICATION_REVISION_ROUNDS,
    VERIFICATION_LOOP_EVALUATOR,
)
from src.ai_brain.integration.multi_domain_merge import (
    MERGE_POLICY_ID,
    resolve_multi_domain_merge_config,
)
from src.core.claims.resolution import RESOLVER_EVALUATOR_VERSION
from src.core.config import settings
from src.core.contracts.base import canonical_sha256
from src.core.contracts.generation import WORKER_POLICY
from src.core.contracts.pinning import PinnedComponentKind as Kind
from src.core.contracts.pinning import PinnedComponentVersion
from src.core.evaluation.registry import EvaluatorRegistry, cached_default_registry
from src.core.tools.trajectory import dependencies_from_edges
from src.models.execution_authority import ExecutionAuthorityBinding
from src.services.prompts.agent_prompts import get_agent_prompt_pin

VERIFIER_EVALUATOR_VERSION: Final = "1"


def evaluator_pins(
    binding: ExecutionAuthorityBinding, registry: EvaluatorRegistry | None
) -> list[PinnedComponentVersion]:
    pins = [
        PinnedComponentVersion(
            kind=Kind.EVALUATOR,
            component_id="claim-support-resolver",
            version=RESOLVER_EVALUATOR_VERSION,
        )
    ]
    if VERIFICATION_LOOP_EVALUATOR in binding.evaluator_requirements:
        verifier = get_agent_prompt_pin("verification")
        if verifier is None or verifier.content_sha256 is None:
            raise ValueError("The verification gate requires a verifiable prompt")
        pins.append(
            PinnedComponentVersion(
                kind=Kind.EVALUATOR,
                component_id="verification-gate",
                version=f"{VERIFIER_EVALUATOR_VERSION}/rounds={MAX_VERIFICATION_REVISION_ROUNDS}",
                content_sha256=verifier.content_sha256,
            )
        )
    if settings.EVALUATION_DISPATCH_ENABLED:
        registered = (registry or cached_default_registry()).pins()
        registered_ids = {pin.component_id for pin in registered}
        for index, builtin in enumerate(pins):
            component_id = builtin.component_id
            suffix = 0
            while component_id in registered_ids:
                suffix += 1
                component_id = f"builtin:{builtin.component_id}:{suffix}"
            if component_id != builtin.component_id:
                pins[index] = builtin.model_copy(update={"component_id": component_id})
        pins.extend(registered)
    return pins


def collect_run_pins(
    binding: ExecutionAuthorityBinding,
    *,
    catalog_hash: str | None = None,
    registry: EvaluatorRegistry | None = None,
) -> tuple[PinnedComponentVersion, ...]:
    pins = evaluator_pins(binding, registry)
    routes = binding.provider_model_policy
    for index, route in enumerate((routes.primary, *routes.fallbacks)):
        role = "primary" if index == 0 else f"fallback-{index}"
        version = f"{route.provider}/{route.model}"
        digest = canonical_sha256({"provider": route.provider, "model": route.model})
        pins.append(
            PinnedComponentVersion(
                kind=Kind.MODEL,
                component_id=f"route:{role}",
                version=version if len(version) <= 100 else digest,
                content_sha256=digest,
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
    if len(binding.domains) > 1:
        dependencies = dependencies_from_edges(
            (w.worker_id for w in binding.workers), binding.edges
        )
        if any(
            w.worker_type == "synthesis" and dependencies[w.worker_id]
            for w in binding.workers
        ):
            strategy, char_limit = resolve_multi_domain_merge_config()
            pins.append(
                PinnedComponentVersion(
                    kind=Kind.POLICY,
                    component_id=MERGE_POLICY_ID,
                    version=f"{strategy}:{char_limit}",
                )
            )
    for worker in binding.workers:
        schema = worker.model_dump(mode="json", include={"output_schema"})[
            "output_schema"
        ]
        digest = canonical_sha256(schema)
        component_id = f"worker:{worker.worker_id}:output_schema"
        if len(component_id) > 255:
            component_id = (
                f"worker-sha256:{canonical_sha256(worker.worker_id)}:output_schema"
            )
        pins.append(
            PinnedComponentVersion(
                kind=Kind.ARTIFACT_SCHEMA,
                component_id=component_id,
                version=digest[:12],
                content_sha256=digest,
            )
        )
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
