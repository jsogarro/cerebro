"""Tests for prompt identity wiring at the renderer, registry, and tool boundary.

Covers:
1. Pin and registry agreement across all five tracked agent prompt types.
2. PromptRenderer.bind redaction and self-verifying binding parity with render.
3. build_tool_boundary configures PromptIdentityVerifier by default.
4. Replay follows the model turn (rendered_sha256 scoped when a prompt is present)
   while keeping no-prompt idempotency keys unchanged.
"""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from src.agents.tools.mediation import InMemoryToolAuditStore, build_tool_boundary
from src.core.contracts.capabilities import SensitivityClass
from src.core.contracts.pinning import PinnedComponentVersion, PinnedVersions
from src.core.contracts.provenance import PromptBinding
from src.core.contracts.redaction import boundary_digest
from src.core.tools import (
    IdempotencyConflictError,
    MappingSecretProvider,
    NullSecretProvider,
    PromptBindingRefusedError,
    PromptRegistry,
    PromptRenderer,
    PromptTemplate,
    RenderedPrompt,
    ToolBoundary,
    ToolSpec,
)
from src.services.prompts import agent_prompts

from .conftest import (
    ATTEMPT_ID,
    GRANT_ID,
    RUN_ID,
    SCOPE,
    TASK_ID,
    TOOL_NAME,
    TOOL_VERSION,
    EchoInput,
    EchoOutput,
    FrozenClock,
    invoke_kwargs,
)


def _pinned_versions(*components: PinnedComponentVersion) -> PinnedVersions:
    return PinnedVersions(
        workflow_definition_id="wf-test",
        workflow_definition_version="1.0.0",
        routing_policy_id="rp-test",
        routing_policy_version="1.0.0",
        event_envelope_version="1.0",
        components=components,
    )


class TestAgentPromptRegistryAndPinsAgree:
    @pytest.mark.parametrize(
        "agent_type",
        sorted(agent_prompts.AGENT_PROMPT_TEMPLATE_METADATA.keys()),
    )
    def test_registry_digest_matches_agent_prompt_pin(self, agent_type: str) -> None:
        pin = agent_prompts.get_agent_prompt_pin(agent_type)
        assert pin is not None
        assert pin.content_sha256 is not None

        registry = agent_prompts.build_agent_prompt_registry()
        assert registry.digest_of(pin.component_id, pin.version) == pin.content_sha256

    def test_registry_covers_all_five_tracked_types(self) -> None:
        assert len(agent_prompts.AGENT_PROMPT_TEMPLATE_METADATA) == 5
        registry = agent_prompts.build_agent_prompt_registry()
        for agent_type in agent_prompts.AGENT_PROMPT_TEMPLATE_METADATA:
            pin = agent_prompts.get_agent_prompt_pin(agent_type)
            assert pin is not None
            template = registry.get(pin.component_id, pin.version)
            assert template.prompt_id == pin.component_id
            assert template.version == pin.version


class TestPromptRendererBind:
    def test_bind_redacts_secret_and_mints_matching_digests(self) -> None:
        secret = "sk-live-secret-token-9876543210"
        registry = PromptRegistry()
        source = "def generate(x): return f'hello {x}'"
        registry.register(
            PromptTemplate(
                prompt_id="literature_review:generate_literature_agent_prompt",
                version="1.1.0",
                source=source,
            )
        )
        renderer = PromptRenderer(
            registry=registry,
            secret_provider=MappingSecretProvider({"api_key": secret}),
        )

        bound = renderer.bind(
            prompt_id="literature_review:generate_literature_agent_prompt",
            version="1.1.0",
            rendered_text=f"Prompt body with {secret} inside.",
        )

        assert secret not in bound.text
        assert bound.template_source == source
        assert (
            bound.binding.prompt_id
            == "literature_review:generate_literature_agent_prompt"
        )
        assert bound.binding.prompt_version == "1.1.0"
        assert (
            bound.binding.rendered_sha256
            == hashlib.sha256(bound.text.encode("utf-8")).hexdigest()
        )
        assert (
            bound.binding.template_sha256
            == hashlib.sha256(source.encode("utf-8")).hexdigest()
        )
        bound.verify()


class TestBuildToolBoundaryVerifiesPrompts:
    async def test_matching_prompt_and_pin_succeeds_and_records_binding(
        self, echo_spec: ToolSpec, clock: FrozenClock
    ) -> None:
        store = InMemoryToolAuditStore()
        boundary = build_tool_boundary(audit_store=store, clock=clock)
        boundary.register(echo_spec)

        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        rendered = agent_prompts.bind_agent_prompt(
            "literature_review",
            "Final assembled prompt text.",
            secret_provider=NullSecretProvider(),
        )

        outcome = await boundary.invoke(
            **invoke_kwargs(
                prompt=rendered,
                pinned_versions=_pinned_versions(pin),
            )
        )

        assert outcome.succeeded
        assert outcome.invocation.prompt_binding is not None
        assert outcome.invocation.prompt_binding.template_sha256 == pin.content_sha256
        assert store.invocations[-1].prompt_binding is not None
        assert (
            store.invocations[-1].prompt_binding.template_sha256 == pin.content_sha256
        )

    async def test_prompt_in_neither_pins_nor_registry_is_refused(
        self, echo_spec: ToolSpec, clock: FrozenClock
    ) -> None:
        boundary = build_tool_boundary(
            audit_store=InMemoryToolAuditStore(), clock=clock
        )
        boundary.register(echo_spec)

        unknown_source = "unregistered template source"
        unknown_text = "unregistered rendered text"
        unknown_prompt = RenderedPrompt(
            template_source=unknown_source,
            text=unknown_text,
            binding=PromptBinding.for_rendered(
                prompt_id="unknown_agent:unknown_prompt",
                prompt_version="1.0.0",
                template_source=unknown_source,
                rendered_text=unknown_text,
            ),
        )

        with pytest.raises(
            PromptBindingRefusedError, match="no template is registered"
        ):
            await boundary.invoke(
                **invoke_kwargs(
                    prompt=unknown_prompt,
                    pinned_versions=_pinned_versions(),
                )
            )

    async def test_boundary_without_verifier_refuses_matching_prompt(
        self,
        boundary_dependencies: dict[str, Any],
        echo_spec: ToolSpec,
    ) -> None:
        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        rendered = agent_prompts.bind_agent_prompt(
            "literature_review",
            "Final assembled prompt text.",
            secret_provider=NullSecretProvider(),
        )
        del boundary_dependencies["prompt_verifier"]
        unwired = ToolBoundary(**boundary_dependencies)
        unwired.register(echo_spec)

        with pytest.raises(
            PromptBindingRefusedError, match="no PromptIdentityVerifier"
        ):
            await unwired.invoke(
                **invoke_kwargs(
                    prompt=rendered,
                    pinned_versions=_pinned_versions(pin),
                )
            )


class TestReplayFollowsModelTurn:
    async def test_same_turn_replays_but_different_turn_executes_again(
        self, clock: FrozenClock
    ) -> None:
        handler_calls = 0

        async def counting_handler(args: EchoInput, _ctx: Any) -> dict[str, Any]:
            nonlocal handler_calls
            handler_calls += 1
            return {"echoed": f"{args.query}#{handler_calls}"}

        store = InMemoryToolAuditStore()
        boundary = build_tool_boundary(audit_store=store, clock=clock)
        boundary.register(
            ToolSpec(
                name=TOOL_NAME,
                version=TOOL_VERSION,
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting_handler,  # type: ignore[arg-type]
            )
        )

        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        pins = _pinned_versions(pin)
        turn_one = agent_prompts.bind_agent_prompt(
            "literature_review",
            "Turn 1 prompt text",
            secret_provider=NullSecretProvider(),
        )
        turn_two = agent_prompts.bind_agent_prompt(
            "literature_review",
            "Turn 1 prompt text\n<REVISION_FEEDBACK>fix citations</REVISION_FEEDBACK>",
            secret_provider=NullSecretProvider(),
        )

        first = await boundary.invoke(
            **invoke_kwargs(prompt=turn_one, pinned_versions=pins)
        )
        replay = await boundary.invoke(
            **invoke_kwargs(prompt=turn_one, pinned_versions=pins)
        )

        assert handler_calls == 1
        assert first.succeeded and replay.succeeded
        assert (
            replay.invocation.tool_invocation_id == first.invocation.tool_invocation_id
        )
        assert replay.invocation.prompt_binding == turn_one.binding

        second_turn = await boundary.invoke(
            **invoke_kwargs(prompt=turn_two, pinned_versions=pins)
        )

        assert handler_calls == 2
        assert second_turn.succeeded
        assert (
            second_turn.invocation.tool_invocation_id
            != first.invocation.tool_invocation_id
        )
        assert second_turn.invocation.prompt_binding == turn_two.binding
        assert second_turn.unwrap()["echoed"] == "hello#2"

    async def test_no_prompt_idempotency_key_is_unchanged(
        self, echo_spec: ToolSpec, clock: FrozenClock
    ) -> None:
        boundary = build_tool_boundary(
            audit_store=InMemoryToolAuditStore(), clock=clock
        )
        boundary.register(echo_spec)

        outcome = await boundary.invoke(**invoke_kwargs())

        assert outcome.succeeded
        assert outcome.invocation.prompt_binding is None
        expected_key = boundary_digest(
            {
                "tool_name": echo_spec.name,
                "tool_version": echo_spec.version,
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "capability_scope": SCOPE,
                "input_sha256": boundary_digest(outcome.invocation.input),
            }
        )
        assert outcome.invocation.idempotency_key == expected_key
        assert outcome.decision is not None
        assert outcome.decision.grant_id == GRANT_ID

    async def test_explicit_idempotency_key_rejects_different_prompt_turn(
        self, echo_spec: ToolSpec, clock: FrozenClock
    ) -> None:
        boundary = build_tool_boundary(
            audit_store=InMemoryToolAuditStore(), clock=clock
        )
        boundary.register(echo_spec)

        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        pins = _pinned_versions(pin)
        turn_one = agent_prompts.bind_agent_prompt(
            "literature_review",
            "Turn 1 prompt text",
            secret_provider=NullSecretProvider(),
        )
        turn_two = agent_prompts.bind_agent_prompt(
            "literature_review",
            "Turn 2 prompt text",
            secret_provider=NullSecretProvider(),
        )

        first = await boundary.invoke(
            **invoke_kwargs(
                prompt=turn_one,
                pinned_versions=pins,
                idempotency_key="explicit-turn-key",
            )
        )
        assert first.succeeded

        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    prompt=turn_two,
                    pinned_versions=pins,
                    idempotency_key="explicit-turn-key",
                )
            )

    async def test_redacted_input_with_prompt_isolates_turns_and_distinct_secrets(
        self, clock: FrozenClock
    ) -> None:
        secret_a = "sk-live-alpha-secret-1111111111"
        secret_b = "sk-live-beta-secret-2222222222"
        provider = MappingSecretProvider({"a": secret_a, "b": secret_b})
        handler_calls = 0

        async def counting_handler(params: EchoInput, _ctx: Any) -> EchoOutput:
            nonlocal handler_calls
            handler_calls += 1
            return EchoOutput(echoed=f"{params.query}#{handler_calls}")

        boundary = build_tool_boundary(
            audit_store=InMemoryToolAuditStore(),
            clock=clock,
            secret_provider=provider,
        )
        boundary.register(
            ToolSpec(
                name=TOOL_NAME,
                version=TOOL_VERSION,
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting_handler,  # type: ignore[arg-type]
            )
        )

        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        pins = _pinned_versions(pin)
        turn_one = agent_prompts.bind_agent_prompt(
            "literature_review", "Turn 1", secret_provider=provider
        )
        turn_two = agent_prompts.bind_agent_prompt(
            "literature_review", "Turn 2", secret_provider=provider
        )

        first = await boundary.invoke(
            **invoke_kwargs(
                arguments={"query": f"prefix {secret_a}"},
                prompt=turn_one,
                pinned_versions=pins,
            )
        )
        same_turn_replay = await boundary.invoke(
            **invoke_kwargs(
                arguments={"query": f"prefix {secret_a}"},
                prompt=turn_one,
                pinned_versions=pins,
            )
        )
        same_turn_other_secret = await boundary.invoke(
            **invoke_kwargs(
                arguments={"query": f"prefix {secret_b}"},
                prompt=turn_one,
                pinned_versions=pins,
            )
        )
        next_turn_same_secret = await boundary.invoke(
            **invoke_kwargs(
                arguments={"query": f"prefix {secret_a}"},
                prompt=turn_two,
                pinned_versions=pins,
            )
        )

        assert (
            first.succeeded
            and same_turn_replay.succeeded
            and same_turn_other_secret.succeeded
            and next_turn_same_secret.succeeded
        )
        assert handler_calls == 3
        assert (
            same_turn_replay.invocation.tool_invocation_id
            == first.invocation.tool_invocation_id
        )
        assert (
            same_turn_other_secret.invocation.tool_invocation_id
            != first.invocation.tool_invocation_id
        )
        assert (
            next_turn_same_secret.invocation.tool_invocation_id
            != first.invocation.tool_invocation_id
        )
        assert next_turn_same_secret.invocation.prompt_binding == turn_two.binding

    async def test_different_templates_with_identical_rendered_text_do_not_share_replay(
        self, clock: FrozenClock
    ) -> None:
        handler_calls = 0

        async def counting_handler(params: EchoInput, _ctx: Any) -> EchoOutput:
            nonlocal handler_calls
            handler_calls += 1
            return EchoOutput(echoed=f"{params.query}#{handler_calls}")

        boundary = build_tool_boundary(
            audit_store=InMemoryToolAuditStore(), clock=clock
        )
        boundary.register(
            ToolSpec(
                name=TOOL_NAME,
                version=TOOL_VERSION,
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting_handler,  # type: ignore[arg-type]
            )
        )

        lit_pin = agent_prompts.get_agent_prompt_pin("literature_review")
        comp_pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
        assert lit_pin is not None and comp_pin is not None
        pins = _pinned_versions(lit_pin, comp_pin)

        shared_text = "Identical rendered prompt text"
        lit_prompt = agent_prompts.bind_agent_prompt(
            "literature_review",
            shared_text,
            secret_provider=NullSecretProvider(),
        )
        comp_prompt = agent_prompts.bind_agent_prompt(
            "comparative_analysis",
            shared_text,
            secret_provider=NullSecretProvider(),
        )
        assert (
            lit_prompt.binding.rendered_sha256 == comp_prompt.binding.rendered_sha256
        )
        assert lit_prompt.binding.prompt_id != comp_prompt.binding.prompt_id

        first = await boundary.invoke(
            **invoke_kwargs(prompt=lit_prompt, pinned_versions=pins)
        )
        second = await boundary.invoke(
            **invoke_kwargs(prompt=comp_prompt, pinned_versions=pins)
        )

        assert first.succeeded and second.succeeded
        assert handler_calls == 2
        assert (
            second.invocation.tool_invocation_id
            != first.invocation.tool_invocation_id
        )
        assert first.invocation.prompt_binding == lit_prompt.binding
        assert second.invocation.prompt_binding == comp_prompt.binding

        explicit_first = await boundary.invoke(
            **invoke_kwargs(
                prompt=lit_prompt,
                pinned_versions=pins,
                idempotency_key="explicit-shared-text-key",
            )
        )
        assert explicit_first.succeeded
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    prompt=comp_prompt,
                    pinned_versions=pins,
                    idempotency_key="explicit-shared-text-key",
                )
            )


class TestAdmittedPinsAndMCPForwarding:
    async def test_mcp_integration_forwards_prompt_and_pinned_versions(self) -> None:
        from unittest.mock import AsyncMock

        from src.agents.integrations.mcp_integration import MCPIntegration
        from src.core.contracts.pinning import PinnedComponentKind

        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        pins = _pinned_versions(pin)
        stale_pins = _pinned_versions(
            PinnedComponentVersion(
                kind=PinnedComponentKind.PROMPT,
                component_id=pin.component_id,
                version=pin.version,
                content_sha256="0" * 64,
            )
        )
        rendered = agent_prompts.bind_agent_prompt(
            "literature_review",
            "Prompt text for MCP test",
            secret_provider=NullSecretProvider(),
        )

        client = AsyncMock()
        client.health_check.return_value = {"client": "healthy"}
        client.format_citations.return_value = {
            "success": True,
            "formatted_citations": ["Author (2026). Title."],
            "style": "APA",
            "total_sources": 1,
        }
        client.build_knowledge_graph.return_value = {
            "success": True,
            "graph": {"nodes": 0, "edges": 0},
            "entities": [],
            "relationships": [],
        }

        store = InMemoryToolAuditStore()
        integration = MCPIntegration(
            mcp_client=client,
            enable_fallback=False,
            audit_store=store,
            pinned_versions=pins,
        )

        cit = await integration.format_citations(
            sources=[{"title": "T", "authors": ["A"], "year": 2026}],
            style="APA",
            prompt=rendered,
        )
        kg = await integration.build_knowledge_graph(
            text="Some text",
            prompt=rendered,
        )

        assert cit["success"] is True
        assert kg["success"] is True
        bindings = [
            inv.prompt_binding
            for inv in store.invocations
            if inv.status.value == "succeeded"
        ]
        assert len(bindings) == 2
        assert all(
            b is not None and b.template_sha256 == pin.content_sha256 for b in bindings
        )

        stale_integration = MCPIntegration(
            mcp_client=client,
            enable_fallback=False,
            audit_store=InMemoryToolAuditStore(),
            pinned_versions=stale_pins,
        )
        with pytest.raises(PromptBindingRefusedError, match="admitted with"):
            await stale_integration.format_citations(
                sources=[{"title": "T", "authors": ["A"], "year": 2026}],
                style="APA",
                prompt=rendered,
            )

    def test_durable_agent_task_context_includes_pinned_versions_key(self) -> None:
        from datetime import UTC, datetime

        from src.api.services.direct_execution_service import (
            DirectExecutionService,
            ExecutionStatus,
        )
        from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY
        from src.core.contracts import (
            Attempt,
            Run,
            RunStatus,
            Task,
            TaskStatus,
        )

        pin = agent_prompts.get_agent_prompt_pin("literature_review")
        assert pin is not None
        pins = _pinned_versions(pin)
        now = datetime.now(UTC)
        status = ExecutionStatus(
            execution_id="exec-1",
            project_id="proj-1",
            status="pending",
            pinned_versions=pins,
            _run=Run(
                run_id="run-1",
                tenant_id="org-1",
                requested_by="user-1",
                workflow_definition_id="wf-1",
                workflow_definition_version="1.0.0",
                routing_policy_id="rp-1",
                routing_policy_version="1.0.0",
                idempotency_key="idem-1",
                status=RunStatus.QUEUED,
                created_at=now,
                updated_at=now,
            ),
            _task=Task(
                task_id="task-1",
                run_id="run-1",
                task_key="root",
                task_type="research",
                objective="test",
                idempotency_key="task-idem-1",
                status=TaskStatus.READY,
                created_at=now,
                updated_at=now,
            ),
            _attempt=Attempt(
                attempt_id="attempt-1",
                task_id="task-1",
                ordinal=1,
                idempotency_key="attempt-idem-1",
                created_at=now,
                updated_at=now,
            ),
        )

        ctx = DirectExecutionService._durable_agent_task_context(status)
        assert ctx[PINNED_VERSIONS_CONTEXT_KEY] == pins
