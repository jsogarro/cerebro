"""Canonical TalkHier refinement prompt rendering via ``src.core.tools.prompts``."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.communication.talkhier_message import (
    MessageType,
    TalkHierContent,
    TalkHierMessage,
)
from src.agents.supervisors.base_supervisor import BaseSupervisor, SupervisionState
from src.core.tools.prompts import PromptRegistry, PromptRenderer
from src.core.tools.secrets import MappingSecretProvider


class _RefinementTestSupervisor(BaseSupervisor):
    def _register_worker_types(self) -> None:
        pass

    def _build_workflow_graph(self) -> None:
        pass

    async def _coordinate_workers(self, state, task):  # type: ignore[no-untyped-def]
        return state


@pytest.mark.asyncio
async def test_coordinate_refinement_round_uses_core_prompt_registry_without_prompt_manager() -> (
    None
):
    supervisor = _RefinementTestSupervisor(
        supervisor_type="test",
        domain="research",
    )
    broadcast_calls: list[tuple[MessageType, TalkHierContent, list[str]]] = []

    async def fake_broadcast(
        message_type: MessageType,
        content: TalkHierContent | str,
        worker_subset: list[str] | None = None,
    ) -> list[TalkHierMessage]:
        assert isinstance(content, TalkHierContent)
        broadcast_calls.append((message_type, content, list(worker_subset or [])))
        return [
            TalkHierMessage(
                from_agent="literature_review",
                to_agent="test_supervisor",
                message_type=MessageType.WORKER_REPORT,
                content=TalkHierContent(content="refined answer", confidence_score=0.9),
            )
        ]

    supervisor.broadcast_to_workers = fake_broadcast  # type: ignore[method-assign]
    supervisor.communication_protocol.consensus_builder.evaluate_consensus = AsyncMock(
        return_value=MagicMock(overall_score=0.91, evidence_quality=0.88)
    )

    state = SupervisionState(
        task_id="t-refine",
        original_query="Compare retrieval benchmarks",
        domain="research",
        allocated_workers=["literature_review"],
        worker_results={"literature_review": {"summary": "initial finding"}},
        consensus_score=0.65,
    )

    updated = await supervisor.coordinate_refinement_round(state, round_number=1)

    assert len(broadcast_calls) == 1
    msg_type, content, workers = broadcast_calls[0]
    assert msg_type == MessageType.REFINEMENT_REQUEST
    assert workers == ["literature_review"]
    assert "Compare retrieval benchmarks" in content.content
    assert "0.65" in content.content
    assert "0.85" in content.content
    assert updated.refinement_round == 1
    assert updated.consensus_score == pytest.approx(0.91)
    assert len(updated.phase_history) == 1


def test_refinement_prompt_registry_redacts_secrets_and_blocks_format_injection() -> (
    None
):
    from src.agents.supervisors.refinement_prompts import (
        REFINEMENT_ROUND_PROMPT_ID,
        REFINEMENT_ROUND_PROMPT_VERSION,
        build_refinement_prompt_registry,
    )

    registry = build_refinement_prompt_registry()
    assert isinstance(registry, PromptRegistry)
    secret = "super-secret-token-value-99999"
    renderer = PromptRenderer(
        registry=registry,
        secret_provider=MappingSecretProvider({"api_key": secret}),
    )

    rendered = renderer.render(
        prompt_id=REFINEMENT_ROUND_PROMPT_ID,
        version=REFINEMENT_ROUND_PROMPT_VERSION,
        variables={
            "round": "1",
            "initial_query": f"leak {secret} and {{x.__class__}}",
            "domain_context": "research",
            "consensus_score": "0.6",
            "target_threshold": "0.85",
            "previous_outputs": "{}",
        },
    )

    assert secret not in rendered.text
    assert "{x.__class__}" in rendered.text
    assert rendered.binding.matches_rendered(rendered.text)
