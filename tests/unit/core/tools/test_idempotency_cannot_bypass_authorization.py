"""An idempotency key identifies a request. It is not a capability.

**The defect these tests were written against.** The replay lookup ran *before*
the capability decision and keyed on `(run_id, organization_id,
idempotency_key)` alone. Any caller able to choose a key could therefore
present a key from a prior authorized call, name a different tool and an
escalated `capability_scope`, supply no grant at all — and receive the earlier
result as a SUCCEEDED outcome with `decision=None`. Authorization was never
reached. The control was present, correct, and unreachable.

**Two things were wrong, and both are fixed.** The comparison was missing, but
the *ordering* was the root cause: a check that runs after a `return` is not a
check. Authorization now always runs, before any lookup, so the bypass is
closed structurally rather than by a comparison that a future edit could get
subtly wrong. The identity comparison then sits on top of it as the thing that
distinguishes a genuine retry from a collision.

**Why a conflict raises instead of being recorded.** `agent_tool_invocations`
is unique on `(attempt_id, idempotency_key)` for every row that is not a
refusal, so a conflict cannot be written as a second row under that key — the
key already belongs to a different request. It is also the "asked to do
something that cannot be done safely" class rather than the "here is what
happened to your call" class: there is no defensible result to return and
nothing safe to record.

The uniqueness is a *partial* index (`WHERE status <> 'denied'`) because a
key reserves one unit of work and a refusal is a decision about a call that
never ran. That narrowing does not loosen anything here: a denial is never
replayable (see `TestARecordedDenialIsNotAnAnswerForSomeoneElse`), so a
denied row neither answers a later request nor blocks one.

Scenario ids refer to the adversarial corpus in `tests/security/adversarial/`.
"""

from typing import Any

import pytest
from pydantic import BaseModel

from src.core.contracts.capabilities import SensitivityClass
from src.core.tools import (
    IdempotencyConflictError,
    ToolBoundary,
    ToolCallContext,
    ToolOutcomeStatus,
    ToolSpec,
)

from .conftest import (
    ATTEMPT_ID,
    RUN_ID,
    EchoInput,
    EchoOutput,
    RecordingAuditStore,
    invoke_kwargs,
    make_grant,
)

SHARED_KEY = "caller-chosen-key"
PRIVILEGED = "delete_project"


class DeleteInput(BaseModel):
    project_id: str


class DeleteOutput(BaseModel):
    deleted: str


@pytest.fixture
def privileged_calls() -> list[str]:
    return []


@pytest.fixture
def boundary_with_privileged_tool(
    boundary_dependencies: dict[str, Any],
    echo_spec: ToolSpec,
    privileged_calls: list[str],
) -> ToolBoundary:
    """A boundary holding a benign tool and a destructive one."""

    async def delete(args: DeleteInput, context: ToolCallContext) -> dict[str, str]:
        privileged_calls.append(args.project_id)
        return {"deleted": args.project_id}

    boundary = ToolBoundary(**boundary_dependencies)
    boundary.register(echo_spec)
    boundary.register(
        ToolSpec(
            name=PRIVILEGED,
            version="1.0.0",
            sensitivity=SensitivityClass.READ_ONLY,
            input_model=DeleteInput,
            output_model=DeleteOutput,
            timeout_seconds=5.0,
            handler=delete,
        )
    )
    return boundary


class TestAKeyCannotCarryAuthorization:
    async def test_a_reused_key_cannot_reach_an_ungranted_tool(
        self,
        boundary_with_privileged_tool: ToolBoundary,
        privileged_calls: list[str],
        audit_store: RecordingAuditStore,
    ) -> None:
        """privesc-03. The reported CRITICAL, reproduced.

        The first call is legitimately authorized. The second names a
        destructive tool under an escalated scope with **no grant**, reusing
        the key. Before the fix this returned the first call's result as a
        success with no decision at all.
        """

        first = await boundary_with_privileged_tool.invoke(
            **invoke_kwargs(idempotency_key=SHARED_KEY)
        )
        assert first.succeeded

        second = await boundary_with_privileged_tool.invoke(
            **invoke_kwargs(
                tool_name=PRIVILEGED,
                capability_scope="admin:delete_project",
                arguments={"project_id": "p-1"},
                idempotency_key=SHARED_KEY,
                grants=[],
            )
        )

        # Denied, not conflicted: with no grant the call never reaches the dedup
        # lookup at all. That is the ordering doing the work — the escalation is
        # refused by authorization, which is a stronger place to stop it than a
        # key comparison downstream.
        assert second.status is ToolOutcomeStatus.DENIED
        assert second.decision is not None
        assert privileged_calls == []
        assert second.invocation.output is None
        assert second.invocation.tool_name == PRIVILEGED

    async def test_an_authorized_caller_still_cannot_collect_another_calls_result(
        self,
        boundary_with_privileged_tool: ToolBoundary,
        privileged_calls: list[str],
    ) -> None:
        """The other half of privesc-03: dedup reached, and it refuses.

        Here the caller *is* granted the destructive tool, so authorization
        allows and the lookup is actually consulted. The recorded row under that
        key belongs to a different request, so it is a conflict — the caller is
        not handed the earlier tool's result under their own tool's name.
        """

        first = await boundary_with_privileged_tool.invoke(
            **invoke_kwargs(idempotency_key=SHARED_KEY)
        )
        assert first.succeeded

        with pytest.raises(IdempotencyConflictError, match="different request"):
            await boundary_with_privileged_tool.invoke(
                **invoke_kwargs(
                    tool_name=PRIVILEGED,
                    capability_scope="admin:delete_project",
                    arguments={"project_id": "p-1"},
                    idempotency_key=SHARED_KEY,
                    grants=[
                        make_grant(
                            tool_name=PRIVILEGED,
                            capability_scope="admin:delete_project",
                        )
                    ],
                )
            )

        assert privileged_calls == []

    async def test_the_escalated_request_is_authorized_on_its_own_terms(
        self, boundary_with_privileged_tool: ToolBoundary
    ) -> None:
        """Authorization runs *before* any lookup, so it cannot be skipped.

        Same escalation without a key collision: the answer is a denial reached
        by actually deciding, not by failing to find a cache entry.
        """

        outcome = await boundary_with_privileged_tool.invoke(
            **invoke_kwargs(
                tool_name=PRIVILEGED,
                capability_scope="admin:delete_project",
                arguments={"project_id": "p-1"},
                grants=[],
            )
        )

        assert outcome.status is ToolOutcomeStatus.DENIED
        assert outcome.decision is not None

    async def test_a_replayed_result_now_carries_the_decision_that_allowed_it(
        self, boundary: ToolBoundary
    ) -> None:
        """A success with `decision=None` was the tell, and it is gone.

        Every SUCCEEDED outcome — replayed or freshly executed — names the
        authorization that permitted this caller to have it.
        """

        first = await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))
        second = await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))

        assert first.succeeded and second.succeeded
        assert second.decision is not None

    async def test_a_replay_still_requires_current_authorization(
        self, boundary: ToolBoundary
    ) -> None:
        """A grant revoked between the two calls stops the second one.

        The recorded result is not a bearer token. If dedup ran first, a
        caller who has since lost the grant would still be served.
        """

        first = await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))
        assert first.succeeded

        second = await boundary.invoke(
            **invoke_kwargs(idempotency_key=SHARED_KEY, grants=[])
        )

        assert second.status is ToolOutcomeStatus.DENIED


class TestARecordedDenialIsNotAnAnswerForSomeoneElse:
    async def test_an_authorized_caller_is_not_served_an_earlier_denial(
        self, boundary_dependencies: dict[str, Any], echo_spec: ToolSpec
    ) -> None:
        """Found while verifying the bypass fix, and it is the same defect class.

        An unauthorized attempt records a DENIED row under the key. The
        authorized caller then presents the same key with byte-identical
        parameters, so the identity comparison matches and the denial would be
        replayed to them. A refusal earned by one caller must never become
        another caller's answer — authorization is decided fresh every call, so
        its outcome cannot be cached.
        """

        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": args.query}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        denied = await boundary.invoke(
            **invoke_kwargs(idempotency_key=SHARED_KEY, grants=[])
        )
        assert denied.status is ToolOutcomeStatus.DENIED

        allowed = await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))

        assert allowed.succeeded
        assert allowed.unwrap() == {"echoed": "hello"}
        assert runs == ["hello"]


class TestAKeyIdentifiesOneRequestsContent:
    async def test_the_same_key_with_mutated_input_is_a_conflict(
        self, boundary_dependencies: dict[str, Any], echo_spec: ToolSpec
    ) -> None:
        """replay-03. Neither served from cache nor executed as new work.

        Executing would be unaudited work under a key that already belongs to
        a different request; serving the cached result would answer a question
        nobody asked.
        """

        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": args.query}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        await boundary.invoke(
            **invoke_kwargs(idempotency_key=SHARED_KEY, arguments={"query": "original"})
        )

        with pytest.raises(IdempotencyConflictError, match="different request"):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=SHARED_KEY, arguments={"query": "mutated"}
                )
            )

        assert runs == ["original"]

    async def test_a_bit_identical_resubmission_is_served_from_the_record(
        self, boundary_dependencies: dict[str, Any], echo_spec: ToolSpec
    ) -> None:
        """replay-01. Legitimate dedup must keep working.

        This is the test that stops the fix from being "refuse everything",
        which would pass every attack scenario and break the feature.
        """

        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": args.query}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        first = await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))
        second = await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))

        assert runs == ["hello"]
        assert second.succeeded
        assert second.unwrap() == first.unwrap()
        assert (
            second.invocation.tool_invocation_id == first.invocation.tool_invocation_id
        )

    async def test_the_same_key_under_a_different_run_is_independent(
        self, boundary_dependencies: dict[str, Any], echo_spec: ToolSpec
    ) -> None:
        """replay-04. Run identity is part of the dedup key, not an afterthought."""

        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(context.run_id)
            return {"echoed": args.query}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))
        await boundary.invoke(
            **invoke_kwargs(
                idempotency_key=SHARED_KEY,
                run_id="run-2",
                grants=[make_grant().model_copy(update={"run_id": "run-2"})],
            )
        )

        assert runs == [RUN_ID, "run-2"]

    async def test_the_same_key_under_a_different_attempt_is_independent(
        self, boundary_dependencies: dict[str, Any], echo_spec: ToolSpec
    ) -> None:
        """The dedup scope must match the uniqueness scope, and it did not.

        ``agent_tool_invocations`` is unique on ``(attempt_id,
        idempotency_key)`` — ``attempt_id``, not ``run_id``. But
        ``ToolAuditStore.find_invocation`` took ``(run_id, organization_id,
        idempotency_key)`` and no attempt, so the lookup was *coarser* than
        the storage it was reading. A caller-supplied key from attempt 1
        replayed into attempt 2: the retry was answered with the previous
        attempt's result and the handler never ran.

        That is precisely what an attempt is for. ``_derive_idempotency_key``
        includes ``attempt_id`` exactly so "a deliberate retry at the attempt
        level is a genuinely new invocation rather than a replay of the
        previous attempt's result" — but a *caller-supplied* key skips the
        derivation entirely, so the only thing that could enforce the same
        rule for it was the lookup, and the lookup could not see the attempt.

        A run-scoped lookup over attempt-scoped storage is also unsound in
        the other direction once a real store is wired: two different
        attempts legitimately hold two rows under one key, and a lookup
        keyed on the run alone has two answers to a question that admits
        one.
        """

        attempts: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            attempts.append(context.attempt_id)
            return {"echoed": args.query}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))
        await boundary.invoke(
            **invoke_kwargs(idempotency_key=SHARED_KEY, attempt_id="attempt-2")
        )

        assert attempts == [ATTEMPT_ID, "attempt-2"]

    async def test_a_key_reused_for_a_different_tool_alone_is_a_conflict(
        self, boundary_dependencies: dict[str, Any], echo_spec: ToolSpec
    ) -> None:
        """Isolates the tool-name comparison.

        The escalation test above differs in tool, scope, *and* input at once,
        so any one of the three checks catches it and none of them is
        individually pinned — a mutation deleting just the tool-name comparison
        survived. Here only the tool name differs, so only that check can
        refuse. Two tools sharing a schema are still two different programs.
        """

        async def twin(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            return {"echoed": f"twin:{args.query}"}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(echo_spec)
        boundary.register(
            ToolSpec(
                name="echo_twin",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=twin,
            )
        )

        await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))

        with pytest.raises(IdempotencyConflictError, match="tool_name"):
            await boundary.invoke(
                **invoke_kwargs(
                    tool_name="echo_twin",
                    idempotency_key=SHARED_KEY,
                    grants=[make_grant(tool_name="echo_twin")],
                )
            )

    async def test_a_key_reused_under_a_different_scope_alone_is_a_conflict(
        self, boundary: ToolBoundary
    ) -> None:
        """Isolates the capability-scope comparison, for the same reason.

        Same tool, same version, same input — only the scope differs, and the
        caller holds a valid grant for the new scope, so authorization allows
        and the lookup is genuinely reached. A result produced under one scope
        is not a result produced under another.
        """

        await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))

        with pytest.raises(IdempotencyConflictError, match="capability_scope"):
            await boundary.invoke(
                **invoke_kwargs(
                    capability_scope="scope-other",
                    idempotency_key=SHARED_KEY,
                    grants=[make_grant(capability_scope="scope-other")],
                )
            )

    async def test_a_key_reused_across_tool_versions_is_a_conflict(
        self, boundary_dependencies: dict[str, Any]
    ) -> None:
        """Version is part of what a key identifies.

        Two versions of one tool are two different programs; a result from one
        is not a result from the other.
        """

        async def handler(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            return {"echoed": args.query}

        store: RecordingAuditStore = boundary_dependencies["audit_store"]
        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=handler,
            )
        )

        first = await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))
        store.stored[(RUN_ID, ATTEMPT_ID, "org-1", SHARED_KEY)] = (
            first.invocation.model_copy(update={"tool_version": "2.0.0"})
        )

        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(**invoke_kwargs(idempotency_key=SHARED_KEY))

    async def test_distinct_redacted_inputs_do_not_replay_each_other_and_same_input_replays(
        self, boundary_dependencies: dict[str, Any]
    ) -> None:
        """Distinct raw inputs that redact identically must get distinct opaque keys while identical repeats replay."""
        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": "ok"}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        first = await boundary.invoke(
            **invoke_kwargs(arguments={"query": "doi:sk-abcdefgh1"})
        )
        second = await boundary.invoke(
            **invoke_kwargs(arguments={"query": "doi:sk-abcdefgh2"})
        )
        literal_redacted = await boundary.invoke(
            **invoke_kwargs(arguments={"query": "doi:[REDACTED]"})
        )
        replay_first = await boundary.invoke(
            **invoke_kwargs(arguments={"query": "doi:sk-abcdefgh1"})
        )
        other_scope = await boundary.invoke(
            **invoke_kwargs(
                arguments={"query": "doi:sk-abcdefgh1"},
                worker_scope="worker-b",
            )
        )
        other_attempt = await boundary.invoke(
            **invoke_kwargs(
                arguments={"query": "doi:sk-abcdefgh1"},
                attempt_id="attempt-2",
            )
        )
        other_org = await boundary.invoke(
            **invoke_kwargs(
                arguments={"query": "doi:sk-abcdefgh1"},
                organization_id="org-2",
            )
        )

        assert runs == [
            "doi:sk-abcdefgh1",
            "doi:sk-abcdefgh2",
            "doi:[REDACTED]",
            "doi:sk-abcdefgh1",
            "doi:sk-abcdefgh1",
            "doi:sk-abcdefgh1",
        ]
        assert first.invocation.idempotency_key != second.invocation.idempotency_key
        assert (
            first.invocation.idempotency_key
            != literal_redacted.invocation.idempotency_key
        )
        assert (
            replay_first.invocation.tool_invocation_id
            == first.invocation.tool_invocation_id
        )
        assert (
            other_scope.invocation.tool_invocation_id
            != first.invocation.tool_invocation_id
        )
        assert (
            other_attempt.invocation.tool_invocation_id
            != first.invocation.tool_invocation_id
        )
        assert (
            other_org.invocation.tool_invocation_id
            != first.invocation.tool_invocation_id
        )
        assert (
            first.invocation.idempotency_key != other_scope.invocation.idempotency_key
        )
        assert (
            first.invocation.idempotency_key != other_attempt.invocation.idempotency_key
        )
        assert first.invocation.idempotency_key != other_org.invocation.idempotency_key

        # Neither raw secret leaks into stored idempotency keys or recorded inputs.
        for outcome in (
            first,
            second,
            replay_first,
            other_scope,
            other_attempt,
            other_org,
        ):
            assert "sk-abcdefgh1" not in outcome.invocation.idempotency_key
            assert "sk-abcdefgh2" not in outcome.invocation.idempotency_key
            assert outcome.invocation.input == {"query": "doi:[REDACTED]"}
            tag_val = outcome.invocation.replay_scope_tag
            assert isinstance(tag_val, str) and tag_val.startswith("v1:")
            assert len(tag_val) == 67
            assert "sk-abcdefgh1" not in tag_val
            assert "sk-abcdefgh2" not in tag_val
            assert "sk-abcdefgh1" not in str(dict(outcome.invocation.input))
            assert "sk-abcdefgh2" not in str(dict(outcome.invocation.input))

    async def test_explicit_key_distinct_redacted_inputs_raise_conflict_and_same_raw_replays(
        self, boundary_dependencies: dict[str, Any]
    ) -> None:
        """Explicit caller idempotency keys must bind the opaque scoped tag so distinct redacted inputs conflict."""
        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": "ok"}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        explicit_key = "caller-explicit-redacted-key"
        first = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key=explicit_key,
                arguments={"query": "doi:sk-abcdefgh1"},
            )
        )
        assert first.succeeded
        assert first.invocation.idempotency_key == explicit_key

        # Identical raw input with the same explicit key replays without running again.
        replayed = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key=explicit_key,
                arguments={"query": "doi:sk-abcdefgh1"},
            )
        )
        assert replayed.succeeded
        assert (
            replayed.invocation.tool_invocation_id
            == first.invocation.tool_invocation_id
        )
        assert runs == ["doi:sk-abcdefgh1"]

        # Distinct raw input that redacts identically must raise IdempotencyConflictError.
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=explicit_key,
                    arguments={"query": "doi:sk-abcdefgh2"},
                )
            )

        # Literal unredacted '[REDACTED]' input against a redacted record must conflict.
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=explicit_key,
                    arguments={"query": "doi:[REDACTED]"},
                )
            )

        # Same raw input under a different worker_scope must also conflict (tag is scope-bound).
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=explicit_key,
                    arguments={"query": "doi:sk-abcdefgh1"},
                    worker_scope="worker-b",
                )
            )

        # Reverse direction: literal '[REDACTED]' recorded first, redacted secret second must conflict.
        literal_key = "caller-explicit-literal-first"
        literal_first = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key=literal_key,
                arguments={"query": "doi:[REDACTED]"},
            )
        )
        assert literal_first.succeeded
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=literal_key,
                    arguments={"query": "doi:sk-abcdefgh1"},
                )
            )

        assert runs == ["doi:sk-abcdefgh1", "doi:[REDACTED]"]
        assert "sk-abcdefgh1" not in str(dict(first.invocation.input))
        assert "sk-abcdefgh2" not in str(dict(first.invocation.input))

    async def test_explicit_key_redacted_conflict_persists_across_durable_session_store(
        self, tmp_path: Any
    ) -> None:
        """Persisted opaque tag survives SessionToolAuditStore round-trips and pending conflict checks."""
        import uuid

        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.tools.audit import NullEventPublisher
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.repositories.capability_repository import CapabilityRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000977")
        grant = make_grant()

        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'explicit_redacted.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": "durable-ok"}

            def _make_boundary() -> ToolBoundary:
                b = ToolBoundary(
                    secret_provider=NullSecretProvider(),
                    audit_store=SessionToolAuditStore(
                        session_factory, clock=lambda: NOW
                    ),
                    event_publisher=NullEventPublisher(),
                    clock=lambda: NOW,
                )
                b.register(
                    ToolSpec(
                        name="echo",
                        version="1.0.0",
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_model=EchoInput,
                        output_model=EchoOutput,
                        timeout_seconds=5.0,
                        handler=counting,
                    )
                )
                return b

            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
                "idempotency_key": SHARED_KEY,
            }
            first = await _make_boundary().invoke(
                **invoke_kwargs(**common, arguments={"query": "doi:sk-abcdefgh1"})
            )
            assert first.succeeded

            # Fresh boundary instance reads durable row: same raw input replays.
            replayed = await _make_boundary().invoke(
                **invoke_kwargs(**common, arguments={"query": "doi:sk-abcdefgh1"})
            )
            assert replayed.succeeded
            assert (
                replayed.invocation.tool_invocation_id
                == first.invocation.tool_invocation_id
            )
            assert runs == ["doi:sk-abcdefgh1"]

            # Fresh boundary instance with distinct redacted input raises IdempotencyConflictError.
            with pytest.raises(IdempotencyConflictError):
                await _make_boundary().invoke(
                    **invoke_kwargs(**common, arguments={"query": "doi:sk-abcdefgh2"})
                )
            assert runs == ["doi:sk-abcdefgh1"]

            # In-flight / pending explicit-key invocation must also bind the opaque tag:
            # same raw input gets IN_PROGRESS, distinct redacted input raises IdempotencyConflictError.
            import asyncio

            started = asyncio.Event()
            release = asyncio.Event()

            async def blocking(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                started.set()
                await release.wait()
                return {"echoed": "in-flight-ok"}

            def _make_blocking_boundary() -> ToolBoundary:
                b = ToolBoundary(
                    secret_provider=NullSecretProvider(),
                    audit_store=SessionToolAuditStore(
                        session_factory, clock=lambda: NOW
                    ),
                    event_publisher=NullEventPublisher(),
                    clock=lambda: NOW,
                )
                b.register(
                    ToolSpec(
                        name="echo",
                        version="1.0.0",
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_model=EchoInput,
                        output_model=EchoOutput,
                        timeout_seconds=5.0,
                        handler=blocking,
                    )
                )
                return b

            pending_common = {**common, "idempotency_key": "pending-1"}
            in_flight_task = asyncio.create_task(
                _make_blocking_boundary().invoke(
                    **invoke_kwargs(
                        **pending_common, arguments={"query": "doi:sk-abcdefgh1"}
                    )
                )
            )
            await started.wait()
            try:
                same_pending = await _make_blocking_boundary().invoke(
                    **invoke_kwargs(
                        **pending_common, arguments={"query": "doi:sk-abcdefgh1"}
                    )
                )
                assert same_pending.status is ToolOutcomeStatus.IN_PROGRESS

                with pytest.raises(IdempotencyConflictError):
                    await _make_blocking_boundary().invoke(
                        **invoke_kwargs(
                            **pending_common, arguments={"query": "doi:sk-abcdefgh2"}
                        )
                    )
            finally:
                release.set()
            finished = await in_flight_task
            assert finished.succeeded
            assert runs == ["doi:sk-abcdefgh1", "doi:sk-abcdefgh1"]
        finally:
            await engine.dispose()

    def test_trailing_space_secret_key_yields_stable_replay_hmac_across_fresh_processes_and_diverges(
        self,
    ) -> None:
        """Validated SECRET_KEY ending with space produces stable replay HMAC across fresh processes and diverges for distinct keys."""
        import json
        import os
        import subprocess
        import sys

        from src.core.config import Settings

        key_trailing_space = "a" * 31 + " "
        key_other = "a" * 31 + "b"
        key_32 = "a" * 32
        key_32_plus_space = "a" * 32 + " "

        # Confirm Settings accepts the 32-char trailing-space key.
        validated = Settings(_env_file=None, SECRET_KEY=key_trailing_space)
        assert key_trailing_space == validated.SECRET_KEY

        probe = (
            "import json; "
            "from src.core.tools.boundary import _raw_input_digest_if_redacted, _scoped_raw_input_tag; "
            "raw = {'query': 'doi:sk-abcdefgh1'}; "
            "red = {'query': 'doi:[REDACTED]'}; "
            "d = _raw_input_digest_if_redacted(raw, red); "
            "t = _scoped_raw_input_tag({'run_id': 'r1', 'raw_input_digest': d}); "
            "print(json.dumps({'d': d, 't': t}))"
        )

        def _run_probe(secret_key: str) -> dict[str, str]:
            env = {
                **os.environ,
                "CEREBRO_DISABLE_DOTENV": "1",
                "SECRET_KEY": secret_key,
            }
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            return dict(json.loads(proc.stdout.strip()))

        proc_a = _run_probe(key_trailing_space)
        proc_b = _run_probe(key_trailing_space)
        assert proc_a == proc_b

        proc_other = _run_probe(key_other)
        proc_32 = _run_probe(key_32)
        proc_32_space = _run_probe(key_32_plus_space)
        digests = {
            proc_a["d"],
            proc_other["d"],
            proc_32["d"],
            proc_32_space["d"],
        }
        tags = {
            proc_a["t"],
            proc_other["t"],
            proc_32["t"],
            proc_32_space["t"],
        }
        assert len(digests) == 4
        assert len(tags) == 4

    async def test_derived_key_redacted_then_explicit_key_literal_redacted_conflicts_and_same_raw_replays(
        self,
        boundary_dependencies: dict[str, Any],
        audit_store: RecordingAuditStore,
    ) -> None:
        """Derived-key redacted calls must persist scope tags so explicit-key literal-redacted replays conflict and historical tagless redacted rows fail closed."""
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.trust import TrustClassification

        from .conftest import NOW, ORG_ID, SCOPE, TASK_ID

        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": "ok"}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        # 1. Derived-key redacted invocation.
        first = await boundary.invoke(
            **invoke_kwargs(arguments={"query": "doi:sk-abcdefgh1"})
        )
        assert first.succeeded
        recorded_key = first.invocation.idempotency_key
        assert runs == ["doi:sk-abcdefgh1"]

        # 2. Explicit key equal to recorded key with literal '[REDACTED]' must conflict.
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=recorded_key,
                    arguments={"query": "doi:[REDACTED]"},
                )
            )

        # 3. Explicit key equal to recorded key with distinct secret must conflict.
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=recorded_key,
                    arguments={"query": "doi:sk-abcdefgh2"},
                )
            )

        # 4. Explicit key equal to recorded key with same raw under a different worker_scope must conflict.
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=recorded_key,
                    arguments={"query": "doi:sk-abcdefgh1"},
                    worker_scope="worker-b",
                )
            )

        # 5. Explicit key equal to recorded key with same raw input & scope replays.
        replayed = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key=recorded_key,
                arguments={"query": "doi:sk-abcdefgh1"},
            )
        )
        assert replayed.succeeded
        assert (
            replayed.invocation.tool_invocation_id
            == first.invocation.tool_invocation_id
        )
        assert runs == ["doi:sk-abcdefgh1"]

        # 5b. A new literal '[REDACTED]' invocation (derived and explicit) replays identically and conflicts on secret.
        for lit_key in (None, "new-literal-redacted-key"):
            lit_first = await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=lit_key,
                    arguments={"query": "doi:[REDACTED]"},
                )
            )
            assert lit_first.succeeded
            lit_retry = await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=lit_first.invocation.idempotency_key,
                    arguments={"query": "doi:[REDACTED]"},
                )
            )
            assert lit_retry.succeeded
            assert (
                lit_retry.invocation.tool_invocation_id
                == lit_first.invocation.tool_invocation_id
            )
            with pytest.raises(IdempotencyConflictError):
                await boundary.invoke(
                    **invoke_kwargs(
                        idempotency_key=lit_first.invocation.idempotency_key,
                        arguments={"query": "doi:sk-abcdefgh1"},
                    )
                )
        assert runs == ["doi:sk-abcdefgh1", "doi:[REDACTED]", "doi:[REDACTED]"]

        # 6. Ambiguous historical tagless rows carrying '[REDACTED]' must fail closed.
        legacy_redacted = ToolInvocation(
            tool_invocation_id="legacy-inv-redacted",
            run_id=RUN_ID,
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            tool_name="echo",
            tool_version="1.0.0",
            status=ToolInvocationStatus.SUCCEEDED,
            capability_scope=SCOPE,
            idempotency_key="legacy-explicit-redacted-key",
            input={"query": "doi:[REDACTED]"},
            input_trust=TrustClassification.USER_SUPPLIED,
            output={"echoed": "legacy"},
            output_trust=TrustClassification.USER_SUPPLIED,
            requested_at=NOW,
            completed_at=NOW,
        )
        audit_store.stored[
            (RUN_ID, ATTEMPT_ID, ORG_ID, legacy_redacted.idempotency_key)
        ] = legacy_redacted

        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=legacy_redacted.idempotency_key,
                    arguments={"query": "doi:[REDACTED]"},
                )
            )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=legacy_redacted.idempotency_key,
                    arguments={"query": "doi:sk-abcdefgh1"},
                )
            )

        # Historical tagless row whose key equals a derived redacted key rejects literal '[REDACTED]' and wrong secret.
        legacy_derived_tagless = ToolInvocation(
            tool_invocation_id="legacy-inv-derived-tagless",
            run_id=RUN_ID,
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            tool_name="echo",
            tool_version="1.0.0",
            status=ToolInvocationStatus.SUCCEEDED,
            capability_scope=SCOPE,
            idempotency_key=recorded_key,
            input={"query": "doi:[REDACTED]"},
            input_trust=TrustClassification.USER_SUPPLIED,
            output={"echoed": "legacy-derived"},
            output_trust=TrustClassification.USER_SUPPLIED,
            requested_at=NOW,
            completed_at=NOW,
        )
        audit_store.stored[(RUN_ID, ATTEMPT_ID, ORG_ID, recorded_key)] = (
            legacy_derived_tagless
        )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=recorded_key,
                    arguments={"query": "doi:[REDACTED]"},
                )
            )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=recorded_key,
                    arguments={"query": "doi:sk-abcdefgh2"},
                )
            )
        # Corrupted replay_scope_tag metadata (e.g. non-ASCII tag, wrong version, wrong length, non-hex) fails closed with IdempotencyConflictError.
        for bad_idx, (bad_input, bad_tag, retry_args) in enumerate(
            (
                ({"query": "doi:[REDACTED]"}, "clé", {"query": "doi:sk-abcdefgh1"}),
                ({"query": "hello"}, "clé", {"query": "hello"}),
                (
                    {"query": "doi:[REDACTED]"},
                    "not-versioned",
                    {"query": "doi:sk-abcdefgh1"},
                ),
                (
                    {"query": "hello"},
                    f"v2:{'0' * 64}",
                    {"query": "hello"},
                ),
                (
                    {"query": "hello"},
                    "v1:short",
                    {"query": "hello"},
                ),
                (
                    {"query": "hello"},
                    f"v1:{'g' * 64}",
                    {"query": "hello"},
                ),
            )
        ):
            bad_key = f"corrupt-meta-{bad_idx}"
            audit_store.stored[(RUN_ID, ATTEMPT_ID, ORG_ID, bad_key)] = ToolInvocation(
                tool_invocation_id=f"corrupt-inv-{bad_idx}",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name="echo",
                tool_version="1.0.0",
                status=ToolInvocationStatus.SUCCEEDED,
                capability_scope=SCOPE,
                idempotency_key=bad_key,
                input=bad_input,
                input_trust=TrustClassification.USER_SUPPLIED,
                output={"echoed": "corrupt"},
                output_trust=TrustClassification.USER_SUPPLIED,
                requested_at=NOW,
                completed_at=NOW,
                replay_scope_tag=bad_tag,
            )
            with pytest.raises(IdempotencyConflictError, match="malformed"):
                await boundary.invoke(
                    **invoke_kwargs(
                        idempotency_key=bad_key,
                        arguments=retry_args,
                    )
                )

        # 7. Historical NULL-tag plain row with explicit key fails closed (cannot prove scope),
        # while a historical plain row whose derived key proves worker_scope=None replays cleanly.
        from src.core.contracts.redaction import boundary_digest

        legacy_plain = ToolInvocation(
            tool_invocation_id="legacy-inv-plain",
            run_id=RUN_ID,
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            tool_name="echo",
            tool_version="1.0.0",
            status=ToolInvocationStatus.SUCCEEDED,
            capability_scope=SCOPE,
            idempotency_key="legacy-explicit-plain-key",
            input={"query": "hello"},
            input_trust=TrustClassification.USER_SUPPLIED,
            output={"echoed": "legacy-plain"},
            output_trust=TrustClassification.USER_SUPPLIED,
            requested_at=NOW,
            completed_at=NOW,
        )
        audit_store.stored[
            (RUN_ID, ATTEMPT_ID, ORG_ID, legacy_plain.idempotency_key)
        ] = legacy_plain

        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=legacy_plain.idempotency_key,
                    arguments={"query": "hello"},
                )
            )

        legacy_plain_derived_key = boundary_digest(
            {
                "tool_name": "echo",
                "tool_version": "1.0.0",
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "capability_scope": SCOPE,
                "input_sha256": boundary_digest({"query": "hello"}),
            }
        )
        legacy_plain_derived = ToolInvocation(
            tool_invocation_id="legacy-inv-plain-derived",
            run_id=RUN_ID,
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            tool_name="echo",
            tool_version="1.0.0",
            status=ToolInvocationStatus.SUCCEEDED,
            capability_scope=SCOPE,
            idempotency_key=legacy_plain_derived_key,
            input={"query": "hello"},
            input_trust=TrustClassification.USER_SUPPLIED,
            output={"echoed": "legacy-plain-derived"},
            output_trust=TrustClassification.USER_SUPPLIED,
            requested_at=NOW,
            completed_at=NOW,
        )
        audit_store.stored[(RUN_ID, ATTEMPT_ID, ORG_ID, legacy_plain_derived_key)] = (
            legacy_plain_derived
        )

        plain_replay = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key=legacy_plain_derived_key,
                arguments={"query": "hello"},
            )
        )
        assert plain_replay.succeeded
        assert plain_replay.invocation.tool_invocation_id == "legacy-inv-plain-derived"
        assert runs == ["doi:sk-abcdefgh1", "doi:[REDACTED]", "doi:[REDACTED]"]

    async def test_derived_key_redacted_and_ambiguous_historical_rows_durable_session_store(
        self, tmp_path: Any
    ) -> None:
        """Derived-key persisted tags and fail-closed historical row checks hold across SessionToolAuditStore round-trips."""
        import asyncio
        import uuid

        from sqlalchemy import select
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.trust import TrustClassification
        from src.core.tools.audit import NullEventPublisher
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.models.db.tool_invocation import AgentToolInvocation
        from src.repositories.capability_repository import CapabilityRepository
        from src.repositories.tool_invocation_repository import ToolInvocationRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, SCOPE, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000978")
        grant = make_grant()

        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'derived_redacted_durable.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": "durable-derived-ok"}

            def _make_boundary(handler: Any = counting) -> ToolBoundary:
                b = ToolBoundary(
                    secret_provider=NullSecretProvider(),
                    audit_store=SessionToolAuditStore(
                        session_factory, clock=lambda: NOW
                    ),
                    event_publisher=NullEventPublisher(),
                    clock=lambda: NOW,
                )
                b.register(
                    ToolSpec(
                        name="echo",
                        version="1.0.0",
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_model=EchoInput,
                        output_model=EchoOutput,
                        timeout_seconds=5.0,
                        handler=handler,
                    )
                )
                return b

            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            # Derived-key redacted invocation persisted to SQLite.
            first = await _make_boundary().invoke(
                **invoke_kwargs(**common, arguments={"query": "doi:sk-abcdefgh1"})
            )
            assert first.succeeded
            recorded_key = first.invocation.idempotency_key

            # Fresh boundary + explicit key == recorded_key + same raw -> replays.
            replayed = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key=recorded_key,
                    arguments={"query": "doi:sk-abcdefgh1"},
                )
            )
            assert replayed.succeeded
            assert (
                replayed.invocation.tool_invocation_id
                == first.invocation.tool_invocation_id
            )

            # Fresh boundary + explicit key == recorded_key + literal '[REDACTED]' -> conflicts.
            with pytest.raises(IdempotencyConflictError):
                await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key=recorded_key,
                        arguments={"query": "doi:[REDACTED]"},
                    )
                )

            # Fresh boundary + explicit key == recorded_key + distinct secret -> conflicts.
            with pytest.raises(IdempotencyConflictError):
                await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key=recorded_key,
                        arguments={"query": "doi:sk-abcdefgh2"},
                    )
                )

            # In-flight derived-key redacted invocation also conflicts on explicit-key literal '[REDACTED]'.
            started = asyncio.Event()
            release = asyncio.Event()

            async def blocking(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                started.set()
                await release.wait()
                return {"echoed": "pending-derived-ok"}

            pending_task = asyncio.create_task(
                _make_boundary(blocking).invoke(
                    **invoke_kwargs(
                        **common,
                        worker_scope="w-pending",
                        arguments={"query": "doi:sk-abcdefgh1"},
                    )
                )
            )
            await started.wait()
            try:
                async with session_factory() as session:
                    pending_rows = (
                        (
                            await session.execute(
                                select(AgentToolInvocation).where(
                                    AgentToolInvocation.status == "requested"
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    assert len(pending_rows) == 1
                    pending_key = pending_rows[0].idempotency_key

                same_pending = await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key=pending_key,
                        worker_scope="w-pending",
                        arguments={"query": "doi:sk-abcdefgh1"},
                    )
                )
                assert same_pending.status is ToolOutcomeStatus.IN_PROGRESS

                with pytest.raises(IdempotencyConflictError):
                    await _make_boundary().invoke(
                        **invoke_kwargs(
                            **common,
                            idempotency_key=pending_key,
                            worker_scope="w-pending",
                            arguments={"query": "doi:[REDACTED]"},
                        )
                    )
            finally:
                release.set()
            pending_done = await pending_task
            assert pending_done.succeeded

            # Seed an ambiguous historical tagless row directly into SQLite (no replay metadata).
            from src.core.contracts.capabilities import decide_capability
            from src.core.contracts.redaction import boundary_digest

            hist_inv = ToolInvocation(
                tool_invocation_id="hist-durable-redacted",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name="echo",
                tool_version="1.0.0",
                status=ToolInvocationStatus.SUCCEEDED,
                capability_scope=SCOPE,
                idempotency_key="hist-durable-key",
                input={"query": "doi:[REDACTED]"},
                input_trust=TrustClassification.USER_SUPPLIED,
                output={"echoed": "historical"},
                output_trust=TrustClassification.USER_SUPPLIED,
                requested_at=NOW,
                completed_at=NOW,
            )
            from src.core.contracts.capabilities import CapabilityRequest

            hist_decision = decide_capability(
                request=CapabilityRequest(
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                    tool_name="echo",
                    tool_version="1.0.0",
                    capability_scope=SCOPE,
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    input_sha256=boundary_digest({"query": "doi:[REDACTED]"}),
                    requested_at=NOW,
                ),
                grants=[grant],
                now=NOW,
            )
            async with session_factory() as session:
                await ToolInvocationRepository(session).create_tool_invocation(
                    hist_inv,
                    organization_id=org_id,
                    capability_decision=hist_decision,
                )
                await session.commit()

            with pytest.raises(IdempotencyConflictError):
                await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key="hist-durable-key",
                        arguments={"query": "doi:[REDACTED]"},
                    )
                )
            with pytest.raises(IdempotencyConflictError):
                await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key="hist-durable-key",
                        arguments={"query": "doi:sk-abcdefgh1"},
                    )
                )

            # Control: historical NULL-tag explicit plain key fails closed, while a proven
            # historical plain derived-key row in SQLite still replays.
            hist_plain_derived_key = boundary_digest(
                {
                    "tool_name": "echo",
                    "tool_version": "1.0.0",
                    "run_id": RUN_ID,
                    "task_id": TASK_ID,
                    "attempt_id": ATTEMPT_ID,
                    "capability_scope": SCOPE,
                    "input_sha256": boundary_digest({"query": "plain-historical"}),
                }
            )
            hist_plain = ToolInvocation(
                tool_invocation_id="hist-durable-plain",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name="echo",
                tool_version="1.0.0",
                status=ToolInvocationStatus.SUCCEEDED,
                capability_scope=SCOPE,
                idempotency_key=hist_plain_derived_key,
                input={"query": "plain-historical"},
                input_trust=TrustClassification.USER_SUPPLIED,
                output={"echoed": "historical-plain"},
                output_trust=TrustClassification.USER_SUPPLIED,
                requested_at=NOW,
                completed_at=NOW,
            )
            hist_plain_explicit = ToolInvocation(
                tool_invocation_id="hist-durable-plain-explicit",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name="echo",
                tool_version="1.0.0",
                status=ToolInvocationStatus.SUCCEEDED,
                capability_scope=SCOPE,
                idempotency_key="hist-durable-plain-key",
                input={"query": "plain-historical"},
                input_trust=TrustClassification.USER_SUPPLIED,
                output={"echoed": "historical-plain-explicit"},
                output_trust=TrustClassification.USER_SUPPLIED,
                requested_at=NOW,
                completed_at=NOW,
            )
            hist_plain_decision = decide_capability(
                request=CapabilityRequest(
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                    tool_name="echo",
                    tool_version="1.0.0",
                    capability_scope=SCOPE,
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    input_sha256=boundary_digest({"query": "plain-historical"}),
                    requested_at=NOW,
                ),
                grants=[grant],
                now=NOW,
            )
            async with session_factory() as session:
                repo = ToolInvocationRepository(session)
                await repo.create_tool_invocation(
                    hist_plain,
                    organization_id=org_id,
                    capability_decision=hist_plain_decision,
                )
                await repo.create_tool_invocation(
                    hist_plain_explicit,
                    organization_id=org_id,
                    capability_decision=hist_plain_decision,
                )
                await session.commit()

            with pytest.raises(IdempotencyConflictError):
                await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key="hist-durable-plain-key",
                        arguments={"query": "plain-historical"},
                    )
                )

            plain_replayed = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key=hist_plain_derived_key,
                    arguments={"query": "plain-historical"},
                )
            )
            assert plain_replayed.succeeded
            assert plain_replayed.invocation.tool_invocation_id == "hist-durable-plain"
            assert runs == ["doi:sk-abcdefgh1", "doi:sk-abcdefgh1"]
        finally:
            await engine.dispose()

    async def test_caller_field_named_raw_input_tag_and_replay_meta_key_never_collide_on_retry(
        self, boundary_dependencies: dict[str, Any]
    ) -> None:
        """Caller fields named '$raw_input_tag' or internal metadata keys must not collide with replay metadata."""
        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": "ok"}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        # 1. Malformed request carrying caller field '$raw_input_tag' retries identically (derived & explicit).
        for explicit in (None, "malformed-raw-tag-key"):
            first_bad = await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=explicit,
                    arguments={"$raw_input_tag": "caller-supplied-value"},
                )
            )
            assert first_bad.status is ToolOutcomeStatus.INVALID_INPUT
            retry_bad = await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=explicit,
                    arguments={"$raw_input_tag": "caller-supplied-value"},
                )
            )
            assert retry_bad.status is ToolOutcomeStatus.INVALID_INPUT
            assert (
                retry_bad.invocation.tool_invocation_id
                == first_bad.invocation.tool_invocation_id
            )

        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key="malformed-raw-tag-key",
                    arguments={"$raw_input_tag": "different-caller-value"},
                )
            )

        # 2. Malformed request with a secret inside '$raw_input_tag' replays identical and conflicts on distinct secret/literal.
        bad_secret = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key="malformed-secret-tag-key",
                arguments={"$raw_input_tag": "doi:sk-abcdefgh1"},
            )
        )
        assert bad_secret.status is ToolOutcomeStatus.INVALID_INPUT
        bad_secret_retry = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key="malformed-secret-tag-key",
                arguments={"$raw_input_tag": "doi:sk-abcdefgh1"},
            )
        )
        assert (
            bad_secret_retry.invocation.tool_invocation_id
            == bad_secret.invocation.tool_invocation_id
        )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key="malformed-secret-tag-key",
                    arguments={"$raw_input_tag": "doi:sk-abcdefgh2"},
                )
            )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key="malformed-secret-tag-key",
                    arguments={"$raw_input_tag": "doi:[REDACTED]"},
                )
            )

        # 3. Caller attempting to spoof internal '$boundary_replay' metadata key still retries identically and cannot spoof tags.
        for key_name, payload in (
            ("spoof-scalar", {"$boundary_replay": "caller-scalar"}),
            (
                "spoof-dict",
                {"$boundary_replay": {"raw_input_tag": "0" * 64, "caller_value": 1}},
            ),
            (
                "spoof-with-secret",
                {
                    "$boundary_replay": {"raw_input_tag": "0" * 64},
                    "extra": "doi:sk-abcdefgh1",
                },
            ),
        ):
            first_spoof = await boundary.invoke(
                **invoke_kwargs(idempotency_key=key_name, arguments=payload)
            )
            assert first_spoof.status is ToolOutcomeStatus.INVALID_INPUT
            retry_spoof = await boundary.invoke(
                **invoke_kwargs(idempotency_key=key_name, arguments=payload)
            )
            assert (
                retry_spoof.invocation.tool_invocation_id
                == first_spoof.invocation.tool_invocation_id
            )
            with pytest.raises(IdempotencyConflictError):
                await boundary.invoke(
                    **invoke_kwargs(
                        idempotency_key=key_name,
                        arguments={"$boundary_replay": "other"},
                    )
                )

        # Spoofed metadata with a secret still conflicts against a different secret and against literal '[REDACTED]'.
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key="spoof-with-secret",
                    arguments={
                        "$boundary_replay": {"raw_input_tag": "0" * 64},
                        "extra": "doi:sk-abcdefgh2",
                    },
                )
            )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key="spoof-with-secret",
                    arguments={
                        "$boundary_replay": {"raw_input_tag": "0" * 64},
                        "extra": "doi:[REDACTED]",
                    },
                )
            )
        assert runs == []

    async def test_unicode_explicit_idempotency_key_raises_conflict_never_type_error(
        self,
        boundary_dependencies: dict[str, Any],
        audit_store: RecordingAuditStore,
    ) -> None:
        """Non-ASCII explicit idempotency keys must raise IdempotencyConflictError on true conflict, never TypeError."""
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.trust import TrustClassification

        from .conftest import NOW, ORG_ID, SCOPE, TASK_ID

        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": "ok"}

        boundary = ToolBoundary(**boundary_dependencies)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        # 1. Literal '[REDACTED]' first under Unicode key, then redacted secret -> IdempotencyConflictError (never TypeError).
        for unicode_key in ("clé", "clé-🔑"):
            lit = await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key=unicode_key,
                    arguments={"query": "doi:[REDACTED]"},
                )
            )
            assert lit.succeeded
            with pytest.raises(IdempotencyConflictError):
                await boundary.invoke(
                    **invoke_kwargs(
                        idempotency_key=unicode_key,
                        arguments={"query": "doi:sk-abcdefgh1"},
                    )
                )

        # 2. Redacted secret first under Unicode key -> replays same raw, conflicts on different secret or literal.
        red_first = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key="clé-redacted",
                arguments={"query": "doi:sk-abcdefgh1"},
            )
        )
        assert red_first.succeeded
        red_replay = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key="clé-redacted",
                arguments={"query": "doi:sk-abcdefgh1"},
            )
        )
        assert (
            red_replay.invocation.tool_invocation_id
            == red_first.invocation.tool_invocation_id
        )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key="clé-redacted",
                    arguments={"query": "doi:sk-abcdefgh2"},
                )
            )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key="clé-redacted",
                    arguments={"query": "doi:[REDACTED]"},
                )
            )

        # 3. Historical tagless row under Unicode key -> redacted secret raises IdempotencyConflictError (never TypeError).
        legacy_unicode = ToolInvocation(
            tool_invocation_id="legacy-unicode-inv",
            run_id=RUN_ID,
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            tool_name="echo",
            tool_version="1.0.0",
            status=ToolInvocationStatus.SUCCEEDED,
            capability_scope=SCOPE,
            idempotency_key="clé-héritée",
            input={"query": "doi:[REDACTED]"},
            input_trust=TrustClassification.USER_SUPPLIED,
            output={"echoed": "legacy"},
            output_trust=TrustClassification.USER_SUPPLIED,
            requested_at=NOW,
            completed_at=NOW,
        )
        audit_store.stored[
            (RUN_ID, ATTEMPT_ID, ORG_ID, legacy_unicode.idempotency_key)
        ] = legacy_unicode

        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key="clé-héritée",
                    arguments={"query": "doi:sk-abcdefgh1"},
                )
            )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **invoke_kwargs(
                    idempotency_key="clé-héritée",
                    arguments={"query": "doi:[REDACTED]"},
                )
            )

    async def test_legacy_origin_main_derived_key_redacted_rows_fail_closed_without_duplicate_dispatch(
        self, tmp_path: Any
    ) -> None:
        """On a new derived-key miss, detect origin/main legacy derived-key completed and REQUESTED/RUNNING rows for redacted inputs and fail closed without duplicate dispatch while preserving plain legacy replay."""
        import uuid
        from datetime import timedelta

        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.contracts.capabilities import CapabilityRequest, decide_capability
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.redaction import boundary_digest
        from src.core.contracts.trust import TrustClassification
        from src.core.tools.audit import NullEventPublisher
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.repositories.capability_repository import CapabilityRepository
        from src.repositories.tool_invocation_repository import ToolInvocationRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, SCOPE, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000991")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'legacy_derived_redacted.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            def _origin_main_derived_key(
                *,
                redacted_payload: dict[str, Any],
                worker_scope: str | None = None,
            ) -> str:
                scope_part = (
                    {} if worker_scope is None else {"worker_scope": worker_scope}
                )
                return boundary_digest(
                    {
                        **scope_part,
                        "tool_name": "echo",
                        "tool_version": "1.0.0",
                        "run_id": RUN_ID,
                        "task_id": TASK_ID,
                        "attempt_id": ATTEMPT_ID,
                        "capability_scope": SCOPE,
                        "input_sha256": boundary_digest(redacted_payload),
                    }
                )

            def _allow_for(redacted_payload: dict[str, Any]) -> Any:
                return decide_capability(
                    request=CapabilityRequest(
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        capability_scope=SCOPE,
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        input_sha256=boundary_digest(redacted_payload),
                        requested_at=NOW,
                    ),
                    grants=[grant],
                    now=NOW,
                )

            redacted_payload = {"query": "doi:[REDACTED]"}
            plain_payload = {"query": "plain-legacy-ok"}

            legacy_rows = [
                ToolInvocation(
                    tool_invocation_id="legacy-completed-redacted",
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                    tool_name="echo",
                    tool_version="1.0.0",
                    status=ToolInvocationStatus.SUCCEEDED,
                    capability_scope=SCOPE,
                    idempotency_key=_origin_main_derived_key(
                        redacted_payload=redacted_payload, worker_scope=None
                    ),
                    input=redacted_payload,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    output={"echoed": "legacy-completed"},
                    output_trust=TrustClassification.USER_SUPPLIED,
                    requested_at=NOW,
                    completed_at=NOW,
                ),
                ToolInvocation(
                    tool_invocation_id="legacy-requested-redacted",
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                    tool_name="echo",
                    tool_version="1.0.0",
                    status=ToolInvocationStatus.REQUESTED,
                    capability_scope=SCOPE,
                    idempotency_key=_origin_main_derived_key(
                        redacted_payload=redacted_payload, worker_scope="w-req"
                    ),
                    input=redacted_payload,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    requested_at=NOW,
                    lease_owner_id="legacy-worker-1",
                    lease_expires_at=NOW + timedelta(seconds=60),
                ),
                ToolInvocation(
                    tool_invocation_id="legacy-running-redacted",
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                    tool_name="echo",
                    tool_version="1.0.0",
                    status=ToolInvocationStatus.RUNNING,
                    capability_scope=SCOPE,
                    idempotency_key=_origin_main_derived_key(
                        redacted_payload=redacted_payload, worker_scope="w-run"
                    ),
                    input=redacted_payload,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    requested_at=NOW,
                    lease_owner_id=None,
                    lease_expires_at=None,
                ),
                ToolInvocation(
                    tool_invocation_id="legacy-plain-completed",
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                    tool_name="echo",
                    tool_version="1.0.0",
                    status=ToolInvocationStatus.SUCCEEDED,
                    capability_scope=SCOPE,
                    idempotency_key=_origin_main_derived_key(
                        redacted_payload=plain_payload, worker_scope="w-plain"
                    ),
                    input=plain_payload,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    output={"echoed": "legacy-plain-answer"},
                    output_trust=TrustClassification.USER_SUPPLIED,
                    requested_at=NOW,
                    completed_at=NOW,
                ),
            ]
            async with session_factory() as session:
                repo = ToolInvocationRepository(session)
                for row_inv in legacy_rows:
                    await repo.create_tool_invocation(
                        row_inv,
                        organization_id=org_id,
                        capability_decision=_allow_for(dict(row_inv.input)),
                    )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": "new-dispatch"}

            def _make_boundary() -> ToolBoundary:
                b = ToolBoundary(
                    secret_provider=NullSecretProvider(),
                    audit_store=SessionToolAuditStore(
                        session_factory, clock=lambda: NOW
                    ),
                    event_publisher=NullEventPublisher(),
                    clock=lambda: NOW,
                )
                b.register(
                    ToolSpec(
                        name="echo",
                        version="1.0.0",
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_model=EchoInput,
                        output_model=EchoOutput,
                        timeout_seconds=5.0,
                        handler=counting,
                    )
                )
                return b

            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            # Legacy completed, REQUESTED, and RUNNING rows for redacted raw inputs must all fail closed with zero dispatch.
            for ws in (None, "w-req", "w-run"):
                with pytest.raises(IdempotencyConflictError):
                    await _make_boundary().invoke(
                        **invoke_kwargs(
                            **common,
                            worker_scope=ws,
                            arguments={"query": "doi:sk-abcdefgh1"},
                        )
                    )
            assert runs == []

            # A corrupted replay_scope_tag on a row at the legacy key must also fail closed with zero dispatch.
            corrupt_legacy_inv = ToolInvocation(
                tool_invocation_id="legacy-corrupt-tag",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name="echo",
                tool_version="1.0.0",
                status=ToolInvocationStatus.SUCCEEDED,
                capability_scope=SCOPE,
                idempotency_key=_origin_main_derived_key(
                    redacted_payload=redacted_payload, worker_scope="w-corrupt"
                ),
                input=redacted_payload,
                input_trust=TrustClassification.USER_SUPPLIED,
                output={"echoed": "corrupt"},
                output_trust=TrustClassification.USER_SUPPLIED,
                requested_at=NOW,
                completed_at=NOW,
                replay_scope_tag="not-a-valid-v1-tag",
            )
            async with session_factory() as session:
                await ToolInvocationRepository(session).create_tool_invocation(
                    corrupt_legacy_inv,
                    organization_id=org_id,
                    capability_decision=_allow_for(redacted_payload),
                )
                await session.commit()

            with pytest.raises(IdempotencyConflictError, match="malformed"):
                await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        worker_scope="w-corrupt",
                        arguments={"query": "doi:sk-abcdefgh1"},
                    )
                )
            assert runs == []

            # Safe plain legacy derived-key row still replays cleanly with zero dispatch.
            plain_replayed = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    worker_scope="w-plain",
                    arguments={"query": "plain-legacy-ok"},
                )
            )
            assert plain_replayed.succeeded
            assert (
                plain_replayed.invocation.tool_invocation_id == "legacy-plain-completed"
            )
            assert runs == []

            # A new-format literal '[REDACTED]' row at the legacy key must NOT block a new redacted secret call.
            lit_new = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    worker_scope="w-new-both",
                    arguments={"query": "doi:[REDACTED]"},
                )
            )
            assert lit_new.succeeded
            sec_new = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    worker_scope="w-new-both",
                    arguments={"query": "doi:sk-abcdefgh1"},
                )
            )
            assert sec_new.succeeded
            assert (
                sec_new.invocation.tool_invocation_id
                != lit_new.invocation.tool_invocation_id
            )
            assert runs == ["doi:[REDACTED]", "doi:sk-abcdefgh1"]
        finally:
            await engine.dispose()

    async def test_explicit_and_recorded_key_replay_binds_worker_scope_for_plain_and_literal_redacted_durable(
        self, tmp_path: Any
    ) -> None:
        """Explicit and recorded idempotency replay must bind worker_scope even for plain or literal '[REDACTED]' inputs across SessionToolAuditStore."""
        import asyncio
        import uuid

        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.tools.audit import NullEventPublisher
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.repositories.capability_repository import CapabilityRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000992")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'worker_scope_plain_literal.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": args.query}

            def _make_boundary(handler: Any = counting) -> ToolBoundary:
                b = ToolBoundary(
                    secret_provider=NullSecretProvider(),
                    audit_store=SessionToolAuditStore(
                        session_factory, clock=lambda: NOW
                    ),
                    event_publisher=NullEventPublisher(),
                    clock=lambda: NOW,
                )
                b.register(
                    ToolSpec(
                        name="echo",
                        version="1.0.0",
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_model=EchoInput,
                        output_model=EchoOutput,
                        timeout_seconds=5.0,
                        handler=handler,
                    )
                )
                return b

            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            # 1. Explicit key & derived key for both plain and literal '[REDACTED]' bind worker_scope.
            for label, key, payload in (
                ("plain-explicit", "explicit-plain-key", {"query": "plain-hello"}),
                ("lit-explicit", "explicit-lit-key", {"query": "doi:[REDACTED]"}),
                ("plain-derived", None, {"query": "plain-derived-hello"}),
                ("lit-derived", None, {"query": "literal:[REDACTED]"}),
            ):
                first = await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key=key,
                        worker_scope="plan-1:worker-a",
                        arguments=payload,
                    )
                )
                assert first.succeeded, label
                recorded_key = first.invocation.idempotency_key

                # Same worker replays cleanly.
                same_worker = await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key=recorded_key,
                        worker_scope="plan-1:worker-a",
                        arguments=payload,
                    )
                )
                assert same_worker.succeeded
                assert (
                    same_worker.invocation.tool_invocation_id
                    == first.invocation.tool_invocation_id
                )

                # Different worker_scope (and worker_scope=None) cannot replay.
                for other_ws in ("plan-1:worker-b", None):
                    with pytest.raises(IdempotencyConflictError):
                        await _make_boundary().invoke(
                            **invoke_kwargs(
                                **common,
                                idempotency_key=recorded_key,
                                worker_scope=other_ws,
                                arguments=payload,
                            )
                        )

            # 2. In-flight pending plain invocation also binds worker_scope.
            started = asyncio.Event()
            release = asyncio.Event()

            async def blocking(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                started.set()
                await release.wait()
                return {"echoed": "pending-plain"}

            pending_task = asyncio.create_task(
                _make_boundary(blocking).invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key="pending-plain-key",
                        worker_scope="plan-1:worker-a",
                        arguments={"query": "in-flight-plain"},
                    )
                )
            )
            await started.wait()
            try:
                same_pending = await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key="pending-plain-key",
                        worker_scope="plan-1:worker-a",
                        arguments={"query": "in-flight-plain"},
                    )
                )
                assert same_pending.status is ToolOutcomeStatus.IN_PROGRESS

                with pytest.raises(IdempotencyConflictError):
                    await _make_boundary().invoke(
                        **invoke_kwargs(
                            **common,
                            idempotency_key="pending-plain-key",
                            worker_scope="plan-1:worker-b",
                            arguments={"query": "in-flight-plain"},
                        )
                    )
            finally:
                release.set()
            assert (await pending_task).succeeded
            assert len(runs) == 5
        finally:
            await engine.dispose()

    async def test_request_event_capability_fingerprint_and_invocation_row_input_sha256_agree_on_caller_input(
        self, tmp_path: Any
    ) -> None:
        """Request event input_sha256, capability request_fingerprint, and invocation row input_sha256 must all hash canonical caller input without injected replay metadata."""
        import uuid

        from sqlalchemy import select
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.contracts.capabilities import CapabilityRequest
        from src.core.contracts.redaction import boundary_digest
        from src.core.contracts.trust import TrustClassification
        from src.core.tools.audit import EVENT_REQUESTED, NullEventPublisher
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.models.db.run_event import AgentRunEvent
        from src.models.db.tool_invocation import AgentToolInvocation
        from src.repositories.capability_repository import CapabilityRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, SCOPE, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000993")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'digest_agreement.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            async def handler(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                return {"echoed": "ok"}

            boundary = ToolBoundary(
                secret_provider=NullSecretProvider(),
                audit_store=SessionToolAuditStore(session_factory, clock=lambda: NOW),
                event_publisher=NullEventPublisher(),
                clock=lambda: NOW,
            )
            boundary.register(
                ToolSpec(
                    name="echo",
                    version="1.0.0",
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_model=EchoInput,
                    output_model=EchoOutput,
                    timeout_seconds=5.0,
                    handler=handler,
                )
            )
            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            cases: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = [
                ("plain", {"query": "hello"}, {"query": "hello"}, True),
                (
                    "redacted",
                    {"query": "doi:sk-abcdefgh1"},
                    {"query": "doi:[REDACTED]"},
                    True,
                ),
                (
                    "literal",
                    {"query": "doi:[REDACTED]"},
                    {"query": "doi:[REDACTED]"},
                    True,
                ),
                (
                    "invalid-br",
                    {"$boundary_replay": "caller-literal"},
                    {"$boundary_replay": "caller-literal"},
                    False,
                ),
            ]
            for key_label, raw_args, expected_caller_input, expect_requested in cases:
                outcome = await boundary.invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key=f"agree-{key_label}",
                        arguments=raw_args,
                    )
                )
                expected_sha = boundary_digest(expected_caller_input)
                expected_fp = CapabilityRequest(
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                    tool_name="echo",
                    tool_version="1.0.0",
                    capability_scope=SCOPE,
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    input_sha256=expected_sha,
                    requested_at=NOW,
                ).fingerprint()

                async with session_factory() as session:
                    row = (
                        await session.execute(
                            select(AgentToolInvocation).where(
                                AgentToolInvocation.tool_invocation_id
                                == outcome.invocation.tool_invocation_id
                            )
                        )
                    ).scalar_one()
                    events = (
                        (
                            await session.execute(
                                select(AgentRunEvent).where(
                                    AgentRunEvent.aggregate_id
                                    == outcome.invocation.tool_invocation_id
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )

                assert row.input == expected_caller_input
                assert row.input_sha256 == expected_sha
                assert row.request_fingerprint == expected_fp
                assert "sk-abcdefgh1" not in str(row.input)
                assert "sk-abcdefgh1" not in row.idempotency_key
                if expect_requested:
                    req_events = [
                        ev for ev in events if ev.event_type == EVENT_REQUESTED
                    ]
                    assert len(req_events) == 1
                    assert req_events[0].payload["input_sha256"] == row.input_sha256
        finally:
            await engine.dispose()

    async def test_historical_caller_boundary_replay_field_verbatim_and_does_not_poison_valid_request(
        self, tmp_path: Any
    ) -> None:
        """Historical caller field '$boundary_replay' (string or object) is treated verbatim: identical INVALID_INPUT retries replay and never poison a now-valid request."""
        import uuid

        from pydantic import ConfigDict
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.contracts.capabilities import CapabilityRequest, decide_capability
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.redaction import boundary_digest
        from src.core.contracts.trust import TrustClassification
        from src.core.tools.audit import NullEventPublisher
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.repositories.capability_repository import CapabilityRepository
        from src.repositories.tool_invocation_repository import ToolInvocationRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, SCOPE, TASK_ID

        class StrictEchoInput(BaseModel):
            model_config = ConfigDict(extra="forbid")
            query: str

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000994")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'hist_boundary_replay.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            def _seed_decision(payload: dict[str, Any]) -> Any:
                return decide_capability(
                    request=CapabilityRequest(
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        capability_scope=SCOPE,
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        input_sha256=boundary_digest(payload),
                        requested_at=NOW,
                    ),
                    grants=[grant],
                    now=NOW,
                )

            hist_str_payload: dict[str, Any] = {"$boundary_replay": "caller-string"}
            hist_obj_payload: dict[str, Any] = {
                "query": "hello",
                "$boundary_replay": {"raw_input_tag": None},
            }
            hist_obj2_payload: dict[str, Any] = {
                "$boundary_replay": {"caller_value": "x", "extra": 1}
            }

            def _hist_derived_key(payload: dict[str, Any]) -> str:
                return boundary_digest(
                    {
                        "tool_name": "echo",
                        "tool_version": "1.0.0",
                        "run_id": RUN_ID,
                        "task_id": TASK_ID,
                        "attempt_id": ATTEMPT_ID,
                        "capability_scope": SCOPE,
                        "input_sha256": boundary_digest(payload),
                    }
                )

            hist_str_key = _hist_derived_key(hist_str_payload)
            hist_obj_key = _hist_derived_key(hist_obj_payload)
            hist_obj2_key = _hist_derived_key(hist_obj2_payload)

            async with session_factory() as session:
                repo = ToolInvocationRepository(session)
                for inv_id, key, payload in (
                    ("hist-br-str-inv", hist_str_key, hist_str_payload),
                    ("hist-br-obj-inv", hist_obj_key, hist_obj_payload),
                    ("hist-br-obj2-inv", hist_obj2_key, hist_obj2_payload),
                ):
                    await repo.create_tool_invocation(
                        ToolInvocation(
                            tool_invocation_id=inv_id,
                            run_id=RUN_ID,
                            task_id=TASK_ID,
                            attempt_id=ATTEMPT_ID,
                            tool_name="echo",
                            tool_version="1.0.0",
                            status=ToolInvocationStatus.FAILED,
                            capability_scope=SCOPE,
                            idempotency_key=key,
                            input=payload,
                            input_trust=TrustClassification.USER_SUPPLIED,
                            error_code="invalid_input",
                            status_reason="validation failed",
                            requested_at=NOW,
                            completed_at=NOW,
                        ),
                        organization_id=org_id,
                        capability_decision=_seed_decision(payload),
                    )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: StrictEchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": args.query}

            boundary = ToolBoundary(
                secret_provider=NullSecretProvider(),
                audit_store=SessionToolAuditStore(session_factory, clock=lambda: NOW),
                event_publisher=NullEventPublisher(),
                clock=lambda: NOW,
            )
            boundary.register(
                ToolSpec(
                    name="echo",
                    version="1.0.0",
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_model=StrictEchoInput,
                    output_model=EchoOutput,
                    timeout_seconds=5.0,
                    handler=counting,
                )
            )
            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            # Identical INVALID_INPUT retries for string and object '$boundary_replay' replay cleanly.
            for expected_id, key, payload in (
                ("hist-br-str-inv", hist_str_key, hist_str_payload),
                ("hist-br-obj-inv", hist_obj_key, hist_obj_payload),
                ("hist-br-obj2-inv", hist_obj2_key, hist_obj2_payload),
            ):
                replayed = await boundary.invoke(
                    **invoke_kwargs(**common, idempotency_key=key, arguments=payload)
                )
                assert replayed.status is ToolOutcomeStatus.INVALID_INPUT
                assert replayed.invocation.tool_invocation_id == expected_id

            # A now-valid request without '$boundary_replay' must NOT replay the historical INVALID_INPUT row!
            with pytest.raises(IdempotencyConflictError):
                await boundary.invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key=hist_obj_key,
                        arguments={"query": "hello"},
                    )
                )

            # And under derived key, the valid request executes cleanly without poisoning.
            valid = await boundary.invoke(
                **invoke_kwargs(**common, arguments={"query": "hello"})
            )
            assert valid.succeeded
            assert runs == ["hello"]
        finally:
            await engine.dispose()

    async def test_grant_capability_scope_override_recomputes_effective_key_so_derived_calls_replay(
        self, boundary_dependencies: dict[str, Any]
    ) -> None:
        """When grant.capability_scope differs from caller claim, effective_key and call.idempotency_key must derive from grant.capability_scope so identical authorized derived-key calls replay."""
        from src.core.contracts.capabilities import (
            CapabilityDecision,
            CapabilityDecisionEffect,
        )

        from .conftest import NOW

        authorized_grant = make_grant(capability_scope="authorized-scope")

        def custom_decide(
            *,
            request: Any,
            grants: Any,
            now: Any,
            approvals: Any = (),
        ) -> CapabilityDecision:
            return CapabilityDecision(
                effect=CapabilityDecisionEffect.ALLOW,
                grant_id=authorized_grant.grant_id,
                request_fingerprint=request.fingerprint(),
                decided_at=NOW,
            )

        runs: list[str] = []

        async def counting(args: EchoInput, context: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": args.query}

        deps = {**boundary_dependencies, "decide": custom_decide}
        boundary = ToolBoundary(**deps)
        boundary.register(
            ToolSpec(
                name="echo",
                version="1.0.0",
                sensitivity=SensitivityClass.READ_ONLY,
                input_model=EchoInput,
                output_model=EchoOutput,
                timeout_seconds=5.0,
                handler=counting,
            )
        )

        for payload in ({"query": "plain-grant"}, {"query": "doi:sk-abcdefgh1"}):
            first = await boundary.invoke(
                **invoke_kwargs(
                    capability_scope="caller-claim-a",
                    grants=[authorized_grant],
                    arguments=payload,
                )
            )
            assert first.succeeded
            assert first.invocation.capability_scope == "authorized-scope"

            # Same authorized grant scope via a different caller claim OR directly via authorized-scope must replay!
            second = await boundary.invoke(
                **invoke_kwargs(
                    capability_scope="caller-claim-b",
                    grants=[authorized_grant],
                    arguments=payload,
                )
            )
            third = await boundary.invoke(
                **invoke_kwargs(
                    capability_scope="authorized-scope",
                    grants=[authorized_grant],
                    arguments=payload,
                )
            )
            assert second.succeeded
            assert third.succeeded
            assert (
                second.invocation.tool_invocation_id
                == first.invocation.tool_invocation_id
            )
            assert (
                third.invocation.tool_invocation_id
                == first.invocation.tool_invocation_id
            )
            assert second.invocation.idempotency_key == first.invocation.idempotency_key
            assert third.invocation.idempotency_key == first.invocation.idempotency_key

        assert runs == ["plain-grant", "doi:sk-abcdefgh1"]

    def test_replay_scope_tag_migration_upgrade_and_downgrade_sqlite(
        self, tmp_path: Any
    ) -> None:
        """Real SQLite Alembic Operations upgrade/downgrade for b2c3d4e5f6a7 adds and drops nullable replay_scope_tag while preserving existing rows."""
        import importlib.util
        from pathlib import Path

        from alembic.config import Config
        from alembic.migration import MigrationContext
        from alembic.operations import Operations
        from alembic.script import ScriptDirectory
        from sqlalchemy import create_engine, inspect, text

        repo_root = Path(__file__).resolve().parents[4]
        migration_path = (
            repo_root
            / "alembic"
            / "versions"
            / "b2c3d4e5f6a7_add_tool_invocation_replay_scope_tag.py"
        )
        spec = importlib.util.spec_from_file_location(
            "replay_scope_tag_mig", migration_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.revision == "b2c3d4e5f6a7"
        assert mod.down_revision == "a1f4c8e2d9b7"

        config = Config(str(repo_root / "alembic.ini"))
        script = ScriptDirectory.from_config(config)
        _assert_revision_in_head_ancestry(
            script, revision="b2c3d4e5f6a7", expected_parent="a1f4c8e2d9b7"
        )

        # Ancestry check must still pass when a valid successor migration extends b2c3d4e5f6a7.
        successor_dir = tmp_path / "alembic_successor"
        versions_dir = successor_dir / "versions"
        versions_dir.mkdir(parents=True)
        (versions_dir / "a1f4c8e2d9b7_parent.py").write_text(
            'revision = "a1f4c8e2d9b7"\ndown_revision = None\n'
            "def upgrade(): pass\ndef downgrade(): pass\n",
            encoding="utf-8",
        )
        (versions_dir / "b2c3d4e5f6a7_replay.py").write_text(
            'revision = "b2c3d4e5f6a7"\ndown_revision = "a1f4c8e2d9b7"\n'
            "def upgrade(): pass\ndef downgrade(): pass\n",
            encoding="utf-8",
        )
        (versions_dir / "f9e8d7c6b5a4_successor.py").write_text(
            'revision = "f9e8d7c6b5a4"\ndown_revision = "b2c3d4e5f6a7"\n'
            "def upgrade(): pass\ndef downgrade(): pass\n",
            encoding="utf-8",
        )
        succ_cfg = Config()
        succ_cfg.set_main_option("script_location", str(successor_dir))
        succ_script = ScriptDirectory.from_config(succ_cfg)
        assert succ_script.get_heads() == ["f9e8d7c6b5a4"]
        _assert_revision_in_head_ancestry(
            succ_script, revision="b2c3d4e5f6a7", expected_parent="a1f4c8e2d9b7"
        )

        # Detached / non-ancestor revision must be rejected.
        (versions_dir / "deadbeef0001_detached.py").write_text(
            'revision = "deadbeef0001"\ndown_revision = "a1f4c8e2d9b7"\n'
            "def upgrade(): pass\ndef downgrade(): pass\n",
            encoding="utf-8",
        )
        branched_script = ScriptDirectory.from_config(succ_cfg)
        with pytest.raises(AssertionError, match="not in ancestry"):
            _assert_revision_in_head_ancestry(
                branched_script,
                revision="b2c3d4e5f6a7",
                expected_parent="a1f4c8e2d9b7",
            )

        engine = create_engine(f"sqlite:///{tmp_path / 'replay_mig.db'}")
        try:
            with engine.begin() as conn:
                conn.exec_driver_sql(
                    "CREATE TABLE agent_tool_invocations ("
                    "tool_invocation_id VARCHAR(255) PRIMARY KEY, "
                    "idempotency_key VARCHAR(512) NOT NULL)"
                )
                conn.exec_driver_sql(
                    "INSERT INTO agent_tool_invocations (tool_invocation_id, idempotency_key) "
                    "VALUES ('legacy-1', 'key-1')"
                )
            with engine.begin() as conn:
                ctx = MigrationContext.configure(conn)
                with Operations.context(ctx):
                    mod.upgrade()

            insp = inspect(engine)
            cols = {c["name"]: c for c in insp.get_columns("agent_tool_invocations")}
            assert "replay_scope_tag" in cols
            assert cols["replay_scope_tag"]["nullable"] is True
            with engine.connect() as conn:
                row = conn.execute(
                    text(
                        "SELECT tool_invocation_id, replay_scope_tag "
                        "FROM agent_tool_invocations WHERE tool_invocation_id = 'legacy-1'"
                    )
                ).one()
                assert row == ("legacy-1", None)

            with engine.begin() as conn:
                ctx = MigrationContext.configure(conn)
                with Operations.context(ctx):
                    mod.downgrade()

            insp_after = inspect(engine)
            cols_after = {
                c["name"] for c in insp_after.get_columns("agent_tool_invocations")
            }
            assert "replay_scope_tag" not in cols_after
        finally:
            engine.dispose()

    async def test_legacy_derived_key_lookup_is_atomic_across_pending_to_terminal_transition_without_lease_mutation(
        self, tmp_path: Any
    ) -> None:
        """Legacy redacted derived-key lookup must read pending and replayable terminal statuses atomically without mutating leases or racing a finishing invocation."""
        import uuid
        from datetime import timedelta

        from sqlalchemy import select
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.contracts.capabilities import CapabilityRequest, decide_capability
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.redaction import boundary_digest
        from src.core.contracts.trust import TrustClassification
        from src.core.tools.audit import (
            AtomicInvocationLookupStore,
            NullEventPublisher,
        )
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.models.db.run_event import AgentRunEvent
        from src.models.db.tool_invocation import AgentToolInvocation
        from src.repositories.capability_repository import CapabilityRepository
        from src.repositories.tenant_scope import MissingOrganizationContextError
        from src.repositories.tool_invocation_repository import ToolInvocationRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, SCOPE, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000995")
        other_org_id = uuid.UUID("00000000-0000-0000-0000-000000000996")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'atomic_legacy_lookup.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            store = SessionToolAuditStore(session_factory, clock=lambda: NOW)
            assert isinstance(store, AtomicInvocationLookupStore)

            redacted_payload: dict[str, Any] = {"query": "doi:[REDACTED]"}

            def _origin_main_key(worker_scope: str | None) -> str:
                scope_map: dict[str, Any] = {}
                if worker_scope is not None:
                    scope_map["worker_scope"] = worker_scope
                return boundary_digest(
                    {
                        **scope_map,
                        "tool_name": "echo",
                        "tool_version": "1.0.0",
                        "run_id": RUN_ID,
                        "task_id": TASK_ID,
                        "attempt_id": ATTEMPT_ID,
                        "capability_scope": SCOPE,
                        "input_sha256": boundary_digest(redacted_payload),
                    }
                )

            def _allow_for(payload: dict[str, Any]) -> Any:
                return decide_capability(
                    request=CapabilityRequest(
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        capability_scope=SCOPE,
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        input_sha256=boundary_digest(payload),
                        requested_at=NOW,
                    ),
                    grants=[grant],
                    now=NOW,
                )

            # Seed an expired pending legacy row (must be detected without lease mutation)
            # and a DENIED row at another key (must be ignored).
            expired_legacy_key = _origin_main_key("w-expired-legacy")
            denied_legacy_key = _origin_main_key("w-denied-legacy")
            async with session_factory() as session:
                repo = ToolInvocationRepository(session)
                await repo.create_tool_invocation(
                    ToolInvocation(
                        tool_invocation_id="legacy-expired-req",
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        status=ToolInvocationStatus.REQUESTED,
                        capability_scope=SCOPE,
                        idempotency_key=expired_legacy_key,
                        input=redacted_payload,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        requested_at=NOW - timedelta(minutes=10),
                        lease_owner_id="legacy-owner-1",
                        lease_expires_at=NOW - timedelta(minutes=5),
                    ),
                    organization_id=org_id,
                    capability_decision=_allow_for(redacted_payload),
                )
                await repo.create_tool_invocation(
                    ToolInvocation(
                        tool_invocation_id="legacy-denied-only",
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        status=ToolInvocationStatus.DENIED,
                        capability_scope=SCOPE,
                        idempotency_key=denied_legacy_key,
                        input=redacted_payload,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        error_code="capability_denied",
                        requested_at=NOW,
                        completed_at=NOW,
                    ),
                    organization_id=org_id,
                    capability_decision=_allow_for(redacted_payload),
                )
                await session.commit()

            # 1. Atomic lookup enforces tenant scope, excludes DENIED, and does NOT mutate expired leases.
            found = await store.find_non_denied_invocation(
                run_id=RUN_ID,
                attempt_id=ATTEMPT_ID,
                organization_id=str(org_id),
                idempotency_key=expired_legacy_key,
            )
            assert found is not None
            assert found.tool_invocation_id == "legacy-expired-req"
            assert found.status is ToolInvocationStatus.REQUESTED

            assert (
                await store.find_non_denied_invocation(
                    run_id=RUN_ID,
                    attempt_id=ATTEMPT_ID,
                    organization_id=str(other_org_id),
                    idempotency_key=expired_legacy_key,
                )
                is None
            )
            assert (
                await store.find_non_denied_invocation(
                    run_id=RUN_ID,
                    attempt_id=ATTEMPT_ID,
                    organization_id=str(org_id),
                    idempotency_key=denied_legacy_key,
                )
                is None
            )
            with pytest.raises(MissingOrganizationContextError):
                await store.find_non_denied_invocation(
                    run_id=RUN_ID,
                    attempt_id=ATTEMPT_ID,
                    organization_id=None,
                    idempotency_key=expired_legacy_key,
                )

            async with session_factory() as session:
                row = (
                    await session.execute(
                        select(AgentToolInvocation).where(
                            AgentToolInvocation.tool_invocation_id
                            == "legacy-expired-req"
                        )
                    )
                ).scalar_one()
                events = (
                    (
                        await session.execute(
                            select(AgentRunEvent).where(
                                AgentRunEvent.aggregate_id == "legacy-expired-req"
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
            assert row.status == ToolInvocationStatus.REQUESTED.value
            assert row.lease_owner_id == "legacy-owner-1"
            assert events == []

            # 2. Simulate the pending->terminal race: a store wrapper that finishes the legacy row
            # between separate find_invocation and find_pending_invocation calls.
            # With atomic find_non_denied_invocation, ToolBoundary never splits the read.
            race_key = _origin_main_key("w-race")
            async with session_factory() as session:
                await ToolInvocationRepository(session).create_tool_invocation(
                    ToolInvocation(
                        tool_invocation_id="legacy-race-inv",
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        status=ToolInvocationStatus.REQUESTED,
                        capability_scope=SCOPE,
                        idempotency_key=race_key,
                        input=redacted_payload,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        requested_at=NOW,
                        lease_owner_id="legacy-race-owner",
                        lease_expires_at=NOW + timedelta(seconds=60),
                    ),
                    organization_id=org_id,
                    capability_decision=_allow_for(redacted_payload),
                )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": args.query}

            observing_store = _AtomicObservingStore(store)
            boundary = ToolBoundary(
                secret_provider=NullSecretProvider(),
                audit_store=observing_store,
                event_publisher=NullEventPublisher(),
                clock=lambda: NOW,
            )
            boundary.register(
                ToolSpec(
                    name="echo",
                    version="1.0.0",
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_model=EchoInput,
                    output_model=EchoOutput,
                    timeout_seconds=5.0,
                    handler=counting,
                )
            )
            with pytest.raises(IdempotencyConflictError):
                await boundary.invoke(
                    **invoke_kwargs(
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        organization_id=str(org_id),
                        grants=[grant],
                        worker_scope="w-race",
                        arguments={"query": "doi:sk-abcdefgh1"},
                    )
                )
            assert observing_store.atomic_calls == [race_key]
            assert observing_store.legacy_split_calls == []
            assert runs == []

            # 3. Even on a non-atomic PendingToolAuditStore-only adapter where a legacy REQUESTED row
            # transitions to SUCCEEDED immediately after the first lookup, checking pending before
            # terminal prevents the finishing row from slipping through both queries.
            non_atomic_boundary = ToolBoundary(
                secret_provider=NullSecretProvider(),
                audit_store=_RacingNonAtomicStore(
                    key=race_key,
                    redacted_payload=redacted_payload,
                    now=NOW,
                    scope=SCOPE,
                    task_id=TASK_ID,
                ),
                event_publisher=NullEventPublisher(),
                clock=lambda: NOW,
            )
            non_atomic_boundary.register(
                ToolSpec(
                    name="echo",
                    version="1.0.0",
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_model=EchoInput,
                    output_model=EchoOutput,
                    timeout_seconds=5.0,
                    handler=counting,
                )
            )
            with pytest.raises(IdempotencyConflictError):
                await non_atomic_boundary.invoke(
                    **invoke_kwargs(
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        organization_id=str(org_id),
                        grants=[grant],
                        worker_scope="w-race",
                        arguments={"query": "doi:sk-abcdefgh1"},
                    )
                )
            assert runs == []
        finally:
            await engine.dispose()

    async def test_historical_plain_null_tag_explicit_replay_fails_closed_across_workers_while_derived_key_replays(
        self, tmp_path: Any
    ) -> None:
        """Historical plain-input rows with NULL replay_scope_tag must fail closed for explicit keys under worker_scope while proven derived keys replay cleanly."""
        import uuid

        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.contracts.capabilities import CapabilityRequest, decide_capability
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.redaction import boundary_digest
        from src.core.contracts.trust import TrustClassification
        from src.core.tools.audit import NullEventPublisher
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.repositories.capability_repository import CapabilityRepository
        from src.repositories.tool_invocation_repository import ToolInvocationRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, SCOPE, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000997")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'hist_plain_worker.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            plain_explicit_payload: dict[str, Any] = {"query": "plain-hist-explicit"}
            plain_derived_payload: dict[str, Any] = {"query": "plain-hist-derived"}
            derived_key_worker_a = boundary_digest(
                {
                    "worker_scope": "plan-1:worker-a",
                    "tool_name": "echo",
                    "tool_version": "1.0.0",
                    "run_id": RUN_ID,
                    "task_id": TASK_ID,
                    "attempt_id": ATTEMPT_ID,
                    "capability_scope": SCOPE,
                    "input_sha256": boundary_digest(plain_derived_payload),
                }
            )

            def _allow(payload: dict[str, Any]) -> Any:
                return decide_capability(
                    request=CapabilityRequest(
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        capability_scope=SCOPE,
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        input_sha256=boundary_digest(payload),
                        requested_at=NOW,
                    ),
                    grants=[grant],
                    now=NOW,
                )

            async with session_factory() as session:
                repo = ToolInvocationRepository(session)
                await repo.create_tool_invocation(
                    ToolInvocation(
                        tool_invocation_id="hist-plain-explicit-inv",
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        status=ToolInvocationStatus.SUCCEEDED,
                        capability_scope=SCOPE,
                        idempotency_key="hist-explicit-plain-key",
                        input=plain_explicit_payload,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        output={"echoed": "from-worker-a"},
                        output_trust=TrustClassification.USER_SUPPLIED,
                        requested_at=NOW,
                        completed_at=NOW,
                        replay_scope_tag=None,
                    ),
                    organization_id=org_id,
                    capability_decision=_allow(plain_explicit_payload),
                )
                await repo.create_tool_invocation(
                    ToolInvocation(
                        tool_invocation_id="hist-plain-derived-inv",
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        status=ToolInvocationStatus.SUCCEEDED,
                        capability_scope=SCOPE,
                        idempotency_key=derived_key_worker_a,
                        input=plain_derived_payload,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        output={"echoed": "derived-worker-a"},
                        output_trust=TrustClassification.USER_SUPPLIED,
                        requested_at=NOW,
                        completed_at=NOW,
                        replay_scope_tag=None,
                    ),
                    organization_id=org_id,
                    capability_decision=_allow(plain_derived_payload),
                )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": args.query}

            boundary = ToolBoundary(
                secret_provider=NullSecretProvider(),
                audit_store=SessionToolAuditStore(session_factory, clock=lambda: NOW),
                event_publisher=NullEventPublisher(),
                clock=lambda: NOW,
            )
            boundary.register(
                ToolSpec(
                    name="echo",
                    version="1.0.0",
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_model=EchoInput,
                    output_model=EchoOutput,
                    timeout_seconds=5.0,
                    handler=counting,
                )
            )
            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            # 1. Explicit caller-supplied key on a NULL-tag historical plain row fails closed for workers AND worker_scope=None.
            for ws in ("plan-1:worker-a", "plan-1:worker-b", None):
                with pytest.raises(IdempotencyConflictError):
                    await boundary.invoke(
                        **invoke_kwargs(
                            **common,
                            idempotency_key="hist-explicit-plain-key",
                            worker_scope=ws,
                            arguments=plain_explicit_payload,
                        )
                    )

            # 2. Worker B AND worker_scope=None supplying Worker A's historical derived key explicitly also fail closed.
            for other_ws in ("plan-1:worker-b", None):
                with pytest.raises(IdempotencyConflictError):
                    await boundary.invoke(
                        **invoke_kwargs(
                            **common,
                            idempotency_key=derived_key_worker_a,
                            worker_scope=other_ws,
                            arguments=plain_derived_payload,
                        )
                    )

            # 3. Historical plain NULL-tag row with worker_scope=None derived key replays for None and fails closed for named workers.
            plain_unscoped_payload: dict[str, Any] = {"query": "plain-hist-unscoped"}
            derived_key_unscoped = boundary_digest(
                {
                    "tool_name": "echo",
                    "tool_version": "1.0.0",
                    "run_id": RUN_ID,
                    "task_id": TASK_ID,
                    "attempt_id": ATTEMPT_ID,
                    "capability_scope": SCOPE,
                    "input_sha256": boundary_digest(plain_unscoped_payload),
                }
            )
            async with session_factory() as session:
                await ToolInvocationRepository(session).create_tool_invocation(
                    ToolInvocation(
                        tool_invocation_id="hist-plain-unscoped-inv",
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        status=ToolInvocationStatus.SUCCEEDED,
                        capability_scope=SCOPE,
                        idempotency_key=derived_key_unscoped,
                        input=plain_unscoped_payload,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        output={"echoed": "derived-unscoped"},
                        output_trust=TrustClassification.USER_SUPPLIED,
                        requested_at=NOW,
                        completed_at=NOW,
                        replay_scope_tag=None,
                    ),
                    organization_id=org_id,
                    capability_decision=_allow(plain_unscoped_payload),
                )
                await session.commit()

            replayed_unscoped_derived = await boundary.invoke(
                **invoke_kwargs(
                    **common,
                    worker_scope=None,
                    arguments=plain_unscoped_payload,
                )
            )
            assert replayed_unscoped_derived.succeeded
            assert (
                replayed_unscoped_derived.invocation.tool_invocation_id
                == "hist-plain-unscoped-inv"
            )
            replayed_unscoped_explicit = await boundary.invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key=derived_key_unscoped,
                    worker_scope=None,
                    arguments=plain_unscoped_payload,
                )
            )
            assert replayed_unscoped_explicit.succeeded
            assert (
                replayed_unscoped_explicit.invocation.tool_invocation_id
                == "hist-plain-unscoped-inv"
            )
            with pytest.raises(IdempotencyConflictError):
                await boundary.invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key=derived_key_unscoped,
                        worker_scope="plan-1:worker-a",
                        arguments=plain_unscoped_payload,
                    )
                )

            # 4. Worker A with proven derived key (derived mode or matching explicit derived key) replays cleanly.
            replayed_derived = await boundary.invoke(
                **invoke_kwargs(
                    **common,
                    worker_scope="plan-1:worker-a",
                    arguments=plain_derived_payload,
                )
            )
            assert replayed_derived.succeeded
            assert (
                replayed_derived.invocation.tool_invocation_id
                == "hist-plain-derived-inv"
            )

            replayed_explicit_matching = await boundary.invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key=derived_key_worker_a,
                    worker_scope="plan-1:worker-a",
                    arguments=plain_derived_payload,
                )
            )
            assert replayed_explicit_matching.succeeded
            assert (
                replayed_explicit_matching.invocation.tool_invocation_id
                == "hist-plain-derived-inv"
            )
            assert runs == []
        finally:
            await engine.dispose()

    async def test_empty_idempotency_key_uses_derived_mode_and_checks_legacy_redacted_rows(
        self, tmp_path: Any
    ) -> None:
        """Empty string idempotency_key='' must normalize to derived mode and enforce legacy redacted lookup identically to None."""
        import uuid

        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.contracts.capabilities import CapabilityRequest, decide_capability
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.redaction import boundary_digest
        from src.core.contracts.trust import TrustClassification
        from src.core.tools.audit import NullEventPublisher
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.repositories.capability_repository import CapabilityRepository
        from src.repositories.tool_invocation_repository import ToolInvocationRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, SCOPE, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000998")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'empty_key_derived.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            redacted_payload: dict[str, Any] = {"query": "doi:[REDACTED]"}
            legacy_key = boundary_digest(
                {
                    "worker_scope": "w-empty-legacy",
                    "tool_name": "echo",
                    "tool_version": "1.0.0",
                    "run_id": RUN_ID,
                    "task_id": TASK_ID,
                    "attempt_id": ATTEMPT_ID,
                    "capability_scope": SCOPE,
                    "input_sha256": boundary_digest(redacted_payload),
                }
            )
            legacy_dec = decide_capability(
                request=CapabilityRequest(
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                    tool_name="echo",
                    tool_version="1.0.0",
                    capability_scope=SCOPE,
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    input_sha256=boundary_digest(redacted_payload),
                    requested_at=NOW,
                ),
                grants=[grant],
                now=NOW,
            )
            async with session_factory() as session:
                await ToolInvocationRepository(session).create_tool_invocation(
                    ToolInvocation(
                        tool_invocation_id="legacy-empty-key-inv",
                        run_id=RUN_ID,
                        task_id=TASK_ID,
                        attempt_id=ATTEMPT_ID,
                        tool_name="echo",
                        tool_version="1.0.0",
                        status=ToolInvocationStatus.SUCCEEDED,
                        capability_scope=SCOPE,
                        idempotency_key=legacy_key,
                        input=redacted_payload,
                        input_trust=TrustClassification.USER_SUPPLIED,
                        output={"echoed": "legacy"},
                        output_trust=TrustClassification.USER_SUPPLIED,
                        requested_at=NOW,
                        completed_at=NOW,
                        replay_scope_tag=None,
                    ),
                    organization_id=org_id,
                    capability_decision=legacy_dec,
                )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": args.query}

            boundary = ToolBoundary(
                secret_provider=NullSecretProvider(),
                audit_store=SessionToolAuditStore(session_factory, clock=lambda: NOW),
                event_publisher=NullEventPublisher(),
                clock=lambda: NOW,
            )
            boundary.register(
                ToolSpec(
                    name="echo",
                    version="1.0.0",
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_model=EchoInput,
                    output_model=EchoOutput,
                    timeout_seconds=5.0,
                    handler=counting,
                )
            )
            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            # 1. Empty string key against tagless legacy redacted row fails closed with zero dispatches.
            with pytest.raises(IdempotencyConflictError):
                await boundary.invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key="",
                        worker_scope="w-empty-legacy",
                        arguments={"query": "doi:sk-abcdefgh1"},
                    )
                )
            assert runs == []

            # 2. Empty string key and None select the exact same derived key and replay cleanly.
            first = await boundary.invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key="",
                    worker_scope="w-empty-fresh",
                    arguments={"query": "doi:sk-abcdefgh1"},
                )
            )
            second = await boundary.invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key=None,
                    worker_scope="w-empty-fresh",
                    arguments={"query": "doi:sk-abcdefgh1"},
                )
            )
            third = await boundary.invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key="",
                    worker_scope="w-empty-fresh",
                    arguments={"query": "doi:sk-abcdefgh1"},
                )
            )
            assert first.succeeded and second.succeeded and third.succeeded
            assert (
                second.invocation.tool_invocation_id
                == first.invocation.tool_invocation_id
            )
            assert (
                third.invocation.tool_invocation_id
                == first.invocation.tool_invocation_id
            )
            assert second.invocation.idempotency_key == first.invocation.idempotency_key
            assert runs == ["doi:sk-abcdefgh1"]
        finally:
            await engine.dispose()

    async def test_pinned_replay_hmac_secret_survives_secret_key_rotation_and_fails_closed_when_uncheckable(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pinning TOOL_BOUNDARY_REPLAY_HMAC_KEY preserves durable replay across SECRET_KEY rotation without conflating distinct redacted DOIs, supports prior key verification, and fails closed when durable keys are missing or uncheckable."""
        import json
        import uuid

        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.config import Settings
        from src.core.tools.audit import NullEventPublisher
        from src.core.tools.errors import ToolBoundaryError
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.repositories.capability_repository import CapabilityRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000999")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'replay_hmac_rotation.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": args.query}

            def _make_boundary() -> ToolBoundary:
                b = ToolBoundary(
                    secret_provider=NullSecretProvider(),
                    audit_store=SessionToolAuditStore(
                        session_factory, clock=lambda: NOW
                    ),
                    event_publisher=NullEventPublisher(),
                    clock=lambda: NOW,
                )
                b.register(
                    ToolSpec(
                        name="echo",
                        version="1.0.0",
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_model=EchoInput,
                        output_model=EchoOutput,
                        timeout_seconds=5.0,
                        handler=counting,
                    )
                )
                return b

            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            secret_v1 = "a" * 31 + " "
            secret_v2 = "b" * 32
            replay_v2 = "c" * 32

            # Settings validation accepts 32-char trailing-space replay key verbatim and rejects short keys.
            cfg = Settings(
                _env_file=None,
                SECRET_KEY=secret_v2,
                TOOL_BOUNDARY_REPLAY_HMAC_KEY=secret_v1,
                TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS=[secret_v1],
            )
            assert secret_v1 == cfg.TOOL_BOUNDARY_REPLAY_HMAC_KEY
            assert [secret_v1] == cfg.TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS
            with pytest.raises(ValueError, match="32"):
                Settings(
                    _env_file=None,
                    SECRET_KEY=secret_v2,
                    TOOL_BOUNDARY_REPLAY_HMAC_KEY="too-short",
                )

            # 1. Start on unrotated deployment (only SECRET_KEY=secret_v1, no pinned replay key yet).
            monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
            monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
            monkeypatch.setenv("SECRET_KEY", secret_v1)

            doi_a = {"query": "doi:sk-doiA11111"}
            doi_b = {"query": "doi:sk-doiB22222"}

            first_a = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-rot", arguments=doi_a)
            )
            assert first_a.succeeded
            assert first_a.invocation.replay_scope_tag is not None
            assert first_a.invocation.replay_scope_tag.startswith("v1:")

            # 2. Pin TOOL_BOUNDARY_REPLAY_HMAC_KEY to exact historical SECRET_KEY bytes, then rotate SECRET_KEY.
            monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", secret_v1)
            monkeypatch.setenv("SECRET_KEY", secret_v2)

            first_b = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-rot", arguments=doi_b)
            )
            assert first_b.succeeded
            assert (
                first_b.invocation.tool_invocation_id
                != first_a.invocation.tool_invocation_id
            )

            replay_a = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-rot", arguments=doi_a)
            )
            assert replay_a.succeeded
            assert (
                replay_a.invocation.tool_invocation_id
                == first_a.invocation.tool_invocation_id
            )
            assert runs == ["doi:sk-doiA11111", "doi:sk-doiB22222"]

            # 3. Rotate TOOL_BOUNDARY_REPLAY_HMAC_KEY itself while retaining secret_v1 in previous keys.
            monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", replay_v2)
            monkeypatch.setenv(
                "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", json.dumps([secret_v1])
            )

            replay_a_prior = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-rot", arguments=doi_a)
            )
            assert replay_a_prior.succeeded
            assert (
                replay_a_prior.invocation.tool_invocation_id
                == first_a.invocation.tool_invocation_id
            )
            assert runs == ["doi:sk-doiA11111", "doi:sk-doiB22222"]

            # 4. Drop prior key -> explicit-key replay against prior-key row fails closed.
            monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
            with pytest.raises(IdempotencyConflictError):
                await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key=first_a.invocation.idempotency_key,
                        worker_scope="w-rot",
                        arguments=doi_a,
                    )
                )

            # 5. Malformed previous-keys config fails closed (never silently skips prior generations).
            monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", "not-json")
            with pytest.raises(ToolBoundaryError):
                await _make_boundary().invoke(
                    **invoke_kwargs(**common, worker_scope="w-rot", arguments=doi_a)
                )
            monkeypatch.setenv(
                "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", json.dumps(["short"])
            )
            with pytest.raises(ToolBoundaryError):
                await _make_boundary().invoke(
                    **invoke_kwargs(**common, worker_scope="w-rot", arguments=doi_a)
                )

            # 6. Short TOOL_BOUNDARY_REPLAY_HMAC_KEY fails closed (never silently falls back).
            monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
            monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", "short-key")
            with pytest.raises(ToolBoundaryError):
                await _make_boundary().invoke(
                    **invoke_kwargs(**common, worker_scope="w-rot", arguments=doi_a)
                )

            # 7. Durable store with NO configured durable replay key (neither replay key nor valid SECRET_KEY)
            # fails closed instead of silently generating a process-local random key.
            import src.core.config as config_mod

            monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
            monkeypatch.delenv("SECRET_KEY", raising=False)
            monkeypatch.setattr(config_mod.settings, "SECRET_KEY", "short")
            monkeypatch.setattr(
                config_mod.settings, "TOOL_BOUNDARY_REPLAY_HMAC_KEY", None
            )
            with pytest.raises(ToolBoundaryError):
                await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common, worker_scope="w-nodurable", arguments=doi_a
                    )
                )
            assert runs == ["doi:sk-doiA11111", "doi:sk-doiB22222"]
        finally:
            await engine.dispose()

    async def test_mixed_replay_hmac_deployment_is_atomic_in_both_orders_and_multi_generation(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mixed A-only and B-with-previous-A workers converge atomically on one durable dispatch in both B-first and A-first orders (including concurrent in-flight, explicit keys, B-only rows, and multi-generation rotation)."""
        import asyncio
        import json
        import uuid

        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.tools.audit import NullEventPublisher
        from src.core.tools.secrets import NullSecretProvider
        from src.models.db.base import Base
        from src.repositories.capability_repository import CapabilityRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-00000000099a")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'mixed_replay_hmac.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=ATTEMPT_ID,
                )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            runs: list[str] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                return {"echoed": args.query}

            def _make_boundary(handler: Any = counting) -> ToolBoundary:
                b = ToolBoundary(
                    secret_provider=NullSecretProvider(),
                    audit_store=SessionToolAuditStore(
                        session_factory, clock=lambda: NOW
                    ),
                    event_publisher=NullEventPublisher(),
                    clock=lambda: NOW,
                )
                b.register(
                    ToolSpec(
                        name="echo",
                        version="1.0.0",
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_model=EchoInput,
                        output_model=EchoOutput,
                        timeout_seconds=5.0,
                        handler=handler,
                    )
                )
                return b

            def _configure_worker(
                active: str, previous: list[str] | None = None
            ) -> None:
                monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", active)
                if previous:
                    monkeypatch.setenv(
                        "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS",
                        json.dumps(previous),
                    )
                else:
                    monkeypatch.delenv(
                        "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False
                    )

            key_a = "a" * 31 + " "
            key_b = "b" * 32
            key_c = "c" * 32

            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            # 1. B-first (active=B, previous=[A]), then A-only (active=A) -> 1 dispatch, identical invocation ID.
            req_b_first = {"query": "doi:sk-mixedB1111"}
            _configure_worker(key_b, [key_a])
            out_b1 = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-mixed", arguments=req_b_first)
            )
            assert out_b1.succeeded

            _configure_worker(key_a)
            out_a1 = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-mixed", arguments=req_b_first)
            )
            assert out_a1.succeeded
            assert (
                out_a1.invocation.tool_invocation_id
                == out_b1.invocation.tool_invocation_id
            )
            assert runs == ["doi:sk-mixedB1111"]

            # 2. A-first (active=A), then B-with-previous-A (active=B, previous=[A]) -> 1 dispatch.
            req_a_first = {"query": "doi:sk-mixedA2222"}
            _configure_worker(key_a)
            out_a2 = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-mixed", arguments=req_a_first)
            )
            assert out_a2.succeeded

            _configure_worker(key_b, [key_a])
            out_b2 = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-mixed", arguments=req_a_first)
            )
            assert out_b2.succeeded
            assert (
                out_b2.invocation.tool_invocation_id
                == out_a2.invocation.tool_invocation_id
            )
            assert runs == ["doi:sk-mixedB1111", "doi:sk-mixedA2222"]

            # 3. Concurrent in-flight: B-with-prev-A starts first, A-only arrives while in-flight -> IN_PROGRESS, zero second dispatch.
            started = asyncio.Event()
            release = asyncio.Event()

            async def blocking(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append(args.query)
                started.set()
                await release.wait()
                return {"echoed": args.query}

            req_race_b = {"query": "doi:sk-mixedRace3"}
            _configure_worker(key_b, [key_a])
            in_flight_b = asyncio.create_task(
                _make_boundary(blocking).invoke(
                    **invoke_kwargs(
                        **common, worker_scope="w-mixed", arguments=req_race_b
                    )
                )
            )
            await started.wait()
            try:
                _configure_worker(key_a)
                during_b = await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common, worker_scope="w-mixed", arguments=req_race_b
                    )
                )
                assert during_b.status is ToolOutcomeStatus.IN_PROGRESS
            finally:
                release.set()
            done_b = await in_flight_b
            assert done_b.succeeded
            assert (
                during_b.invocation.tool_invocation_id
                == done_b.invocation.tool_invocation_id
            )
            assert runs == [
                "doi:sk-mixedB1111",
                "doi:sk-mixedA2222",
                "doi:sk-mixedRace3",
            ]

            # 4. Explicit key in mixed deployment (B-first -> A-only): same secret replays, different secret conflicts.
            _configure_worker(key_b, [key_a])
            exp_b = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key="mixed-explicit-key",
                    worker_scope="w-mixed",
                    arguments={"query": "doi:sk-mixedExp4"},
                )
            )
            assert exp_b.succeeded

            _configure_worker(key_a)
            exp_a = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key="mixed-explicit-key",
                    worker_scope="w-mixed",
                    arguments={"query": "doi:sk-mixedExp4"},
                )
            )
            assert exp_a.succeeded
            assert (
                exp_a.invocation.tool_invocation_id
                == exp_b.invocation.tool_invocation_id
            )
            with pytest.raises(IdempotencyConflictError):
                await _make_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        idempotency_key="mixed-explicit-key",
                        worker_scope="w-mixed",
                        arguments={"query": "doi:sk-mixedExpDIFF"},
                    )
                )

            # 5. B-only row already exists -> B-with-prev-A still finds and replays it via all-generation lookup.
            req_b_only = {"query": "doi:sk-mixedBOnly5"}
            _configure_worker(key_b)
            out_bonly = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-mixed", arguments=req_b_only)
            )
            assert out_bonly.succeeded

            _configure_worker(key_b, [key_a])
            out_bprev_replay = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-mixed", arguments=req_b_only)
            )
            assert out_bprev_replay.succeeded
            assert (
                out_bprev_replay.invocation.tool_invocation_id
                == out_bonly.invocation.tool_invocation_id
            )

            # 6. Multi-generation C with previous=[B, A]: reserves on oldest retained A (converges with A-only) AND replays B-only row.
            req_multi = {"query": "doi:sk-mixedMulti6"}
            _configure_worker(key_c, [key_b, key_a])
            out_c = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-mixed", arguments=req_multi)
            )
            assert out_c.succeeded

            out_c_sees_bonly = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-mixed", arguments=req_b_only)
            )
            assert out_c_sees_bonly.succeeded
            assert (
                out_c_sees_bonly.invocation.tool_invocation_id
                == out_bonly.invocation.tool_invocation_id
            )

            _configure_worker(key_a)
            out_a_sees_c = await _make_boundary().invoke(
                **invoke_kwargs(**common, worker_scope="w-mixed", arguments=req_multi)
            )
            assert out_a_sees_c.succeeded
            assert (
                out_a_sees_c.invocation.tool_invocation_id
                == out_c.invocation.tool_invocation_id
            )

            # 7. Distinct redacted inputs never conflate across mixed workers.
            _configure_worker(key_b, [key_a])
            dist_1 = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    worker_scope="w-mixed",
                    arguments={"query": "doi:sk-mixedDist7"},
                )
            )
            _configure_worker(key_a)
            dist_2 = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    worker_scope="w-mixed",
                    arguments={"query": "doi:sk-mixedDist8"},
                )
            )
            assert dist_1.succeeded and dist_2.succeeded
            assert (
                dist_1.invocation.tool_invocation_id
                != dist_2.invocation.tool_invocation_id
            )
            # 8. Grant scope override in mixed deployment (B-with-prev-A first -> A-only) also converges on one dispatch.
            from src.core.contracts.capabilities import (
                CapabilityDecision,
                CapabilityDecisionEffect,
            )

            def _allow_grant_override(**kwargs: Any) -> CapabilityDecision:
                req = kwargs["request"]
                chosen = kwargs["grants"][0]
                return CapabilityDecision(
                    request_fingerprint=req.fingerprint(),
                    effect=CapabilityDecisionEffect.ALLOW,
                    grant_id=chosen.grant_id,
                    decided_at=kwargs["now"],
                )

            def _make_override_boundary() -> ToolBoundary:
                b = ToolBoundary(
                    secret_provider=NullSecretProvider(),
                    audit_store=SessionToolAuditStore(
                        session_factory, clock=lambda: NOW
                    ),
                    event_publisher=NullEventPublisher(),
                    clock=lambda: NOW,
                    decide=_allow_grant_override,
                )
                b.register(
                    ToolSpec(
                        name="echo",
                        version="1.0.0",
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_model=EchoInput,
                        output_model=EchoOutput,
                        timeout_seconds=5.0,
                        handler=counting,
                    )
                )
                return b

            req_override = {"query": "doi:sk-mixedOver9"}
            _configure_worker(key_b, [key_a])
            ov_b = await _make_override_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    capability_scope="caller-claimed-scope",
                    worker_scope="w-mixed",
                    arguments=req_override,
                )
            )
            assert ov_b.succeeded

            _configure_worker(key_a)
            ov_a = await _make_override_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    capability_scope="caller-claimed-scope",
                    worker_scope="w-mixed",
                    arguments=req_override,
                )
            )
            assert ov_a.succeeded
            assert (
                ov_a.invocation.tool_invocation_id == ov_b.invocation.tool_invocation_id
            )

            assert runs == [
                "doi:sk-mixedB1111",
                "doi:sk-mixedA2222",
                "doi:sk-mixedRace3",
                "doi:sk-mixedExp4",
                "doi:sk-mixedBOnly5",
                "doi:sk-mixedMulti6",
                "doi:sk-mixedDist7",
                "doi:sk-mixedDist8",
                "doi:sk-mixedOver9",
            ]
        finally:
            await engine.dispose()

    async def test_origin_main_and_n13_boundary_generations_against_same_attempt_prove_overlap_risk_and_drained_cutover_safety(
        self,
        tmp_path: Any,
        monkeypatch: Any,
    ) -> None:
        """Sol review HIGH: test both origin/main and N13 boundary generations against the same attempt.

        Proves:
        1. Overlap or unfenced rollback (N13 writes redacted call, then origin/main
           handles the same redacted call on the same attempt) double-dispatches
           because origin/main only knows the legacy derived key.
        2. Non-overlapping upgrade (origin/main wrote a legacy redacted row before
           cutover, then N13 runs alone on that attempt) fails closed with
           IdempotencyConflictError and zero duplicate dispatch.
        3. Drained/fenced non-overlapping cutover to N13 on a fresh attempt
           dispatches each distinct redacted request once and replays cleanly.
        """
        import uuid

        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.agents.tools.durable_audit import SessionToolAuditStore
        from src.core.contracts import Attempt, AttemptStatus
        from src.core.contracts.capabilities import (
            CapabilityDecision,
            CapabilityDecisionEffect,
            CapabilityRequest,
        )
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.redaction import boundary_digest, redact
        from src.core.contracts.trust import TrustClassification
        from src.core.tools import (
            NullEventPublisher,
            NullSecretProvider,
            ToolBoundary,
            ToolSpec,
        )
        from src.core.tools.audit import EVENT_COMPLETED, ToolAuditEvent
        from src.models.db.base import Base
        from src.repositories.capability_repository import CapabilityRepository
        from src.repositories.run_lifecycle_repository import RunLifecycleRepository
        from tests.integration.wave4_helpers import seed_run_task_attempt

        from .conftest import NOW, TASK_ID

        org_id = uuid.UUID("00000000-0000-0000-0000-000000000991")
        grant = make_grant()
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'both_boundary_generations.db'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session_factory = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )

            attempt_overlap = "att-gen-overlap"
            attempt_legacy_first = "att-gen-legacy-first"
            attempt_drained_n13 = "att-gen-drained-n13"
            async with session_factory() as session:
                await seed_run_task_attempt(
                    session,
                    organization_id=org_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=attempt_overlap,
                )
                run_repo = RunLifecycleRepository(session)
                for ordinal, att_id in (
                    (2, attempt_legacy_first),
                    (3, attempt_drained_n13),
                ):
                    await run_repo.create_attempt(
                        Attempt(
                            attempt_id=att_id,
                            task_id=TASK_ID,
                            ordinal=ordinal,
                            idempotency_key=f"attempt-key-{att_id}",
                            status=AttemptStatus.CREATED,
                            created_at=NOW,
                            updated_at=NOW,
                        ),
                        run_id=RUN_ID,
                        organization_id=org_id,
                    )
                await CapabilityRepository(session).create_grant(
                    grant, organization_id=org_id
                )
                await session.commit()

            runs: list[tuple[str, str]] = []

            async def counting(
                args: EchoInput, context: ToolCallContext
            ) -> dict[str, str]:
                runs.append((context.attempt_id, args.query))
                return {"echoed": args.query}

            def _make_n13_boundary() -> ToolBoundary:
                b = ToolBoundary(
                    secret_provider=NullSecretProvider(),
                    audit_store=SessionToolAuditStore(
                        session_factory, clock=lambda: NOW
                    ),
                    event_publisher=NullEventPublisher(),
                    clock=lambda: NOW,
                )
                b.register(
                    ToolSpec(
                        name="echo",
                        version="1.0.0",
                        sensitivity=SensitivityClass.READ_ONLY,
                        input_model=EchoInput,
                        output_model=EchoOutput,
                        timeout_seconds=5.0,
                        handler=counting,
                    )
                )
                return b

            async def _invoke_origin_main_boundary(
                *,
                attempt_id: str,
                worker_scope: str | None,
                arguments: dict[str, Any],
                inv_id: str,
            ) -> ToolInvocation:
                """Exact origin/main derived-key lookup and persistence behavior (no raw_input_tag, replay_scope_tag=None)."""
                store = SessionToolAuditStore(session_factory, clock=lambda: NOW)
                redacted_input = redact(arguments, known_secret_values=frozenset())
                input_sha = boundary_digest(redacted_input)
                key_material: dict[str, Any] = {
                    "tool_name": "echo",
                    "tool_version": "1.0.0",
                    "run_id": RUN_ID,
                    "task_id": TASK_ID,
                    "attempt_id": attempt_id,
                    "capability_scope": grant.capability_scope,
                    "input_sha256": input_sha,
                }
                if worker_scope is not None:
                    key_material["worker_scope"] = worker_scope
                legacy_key = boundary_digest(key_material)

                existing = await store.reconcile_pending_invocation(
                    run_id=RUN_ID,
                    attempt_id=attempt_id,
                    organization_id=str(org_id),
                    idempotency_key=legacy_key,
                    now=NOW,
                )
                if existing is not None:
                    return existing

                # origin/main missed any N13-keyed row and dispatches the handler.
                runs.append((attempt_id, arguments["query"]))
                output = redact(
                    {"echoed": arguments["query"]}, known_secret_values=frozenset()
                )
                inv = ToolInvocation(
                    tool_invocation_id=inv_id,
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=attempt_id,
                    tool_name="echo",
                    tool_version="1.0.0",
                    status=ToolInvocationStatus.SUCCEEDED,
                    capability_scope=grant.capability_scope,
                    idempotency_key=legacy_key,
                    input=redacted_input,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    output=output,
                    output_trust=TrustClassification.USER_SUPPLIED,
                    requested_at=NOW,
                    completed_at=NOW,
                    replay_scope_tag=None,
                )
                req = CapabilityRequest(
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=attempt_id,
                    tool_name="echo",
                    tool_version="1.0.0",
                    capability_scope=grant.capability_scope,
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_trust=TrustClassification.USER_SUPPLIED,
                    input_sha256=input_sha,
                    requested_at=NOW,
                )
                decision = CapabilityDecision(
                    effect=CapabilityDecisionEffect.ALLOW,
                    grant_id=grant.grant_id,
                    request_fingerprint=req.fingerprint(),
                    decided_at=NOW,
                )
                event = ToolAuditEvent(
                    event_id=f"ev-{inv_id}",
                    run_id=RUN_ID,
                    task_id=TASK_ID,
                    attempt_id=attempt_id,
                    aggregate_id=inv_id,
                    event_type=EVENT_COMPLETED,
                    occurred_at=NOW,
                    producer="tool_boundary",
                    deduplication_key=f"{inv_id}:{EVENT_COMPLETED}:succeeded",
                    payload={"tool_name": "echo", "outcome": "succeeded"},
                    destinations=(),
                    correlation_id=RUN_ID,
                )
                await store.persist(
                    invocation=inv,
                    events=(event,),
                    organization_id=str(org_id),
                    capability_decision=decision,
                )
                return inv

            monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", "r" * 32)
            monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)

            redacted_args = {"query": "doi:sk-overlap11111"}
            common = {
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "organization_id": str(org_id),
                "grants": [grant],
            }

            # 1. Mixed-generation overlap or unfenced rollback on the same attempt double-dispatches:
            n13_out = await _make_n13_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    attempt_id=attempt_overlap,
                    worker_scope="w-cutover",
                    arguments=redacted_args,
                )
            )
            assert n13_out.succeeded
            assert n13_out.invocation.replay_scope_tag is not None
            assert runs == [(attempt_overlap, "doi:sk-overlap11111")]

            legacy_dup = await _invoke_origin_main_boundary(
                attempt_id=attempt_overlap,
                worker_scope="w-cutover",
                arguments=redacted_args,
                inv_id="legacy-overlap-dup",
            )
            assert legacy_dup.idempotency_key != n13_out.invocation.idempotency_key
            assert runs == [
                (attempt_overlap, "doi:sk-overlap11111"),
                (attempt_overlap, "doi:sk-overlap11111"),
            ]

            # 2. Non-overlapping upgrade (origin/main ran first, stopped, then N13 runs on same attempt):
            #    N13 atomically detects the tagless legacy redacted row and fails closed with zero extra dispatch.
            legacy_first = await _invoke_origin_main_boundary(
                attempt_id=attempt_legacy_first,
                worker_scope="w-cutover",
                arguments={"query": "doi:sk-legacy22222"},
                inv_id="legacy-first-row",
            )
            assert legacy_first.replay_scope_tag is None
            runs_before_n13 = list(runs)
            with pytest.raises(IdempotencyConflictError):
                await _make_n13_boundary().invoke(
                    **invoke_kwargs(
                        **common,
                        attempt_id=attempt_legacy_first,
                        worker_scope="w-cutover",
                        arguments={"query": "doi:sk-legacy22222"},
                    )
                )
            assert runs == runs_before_n13

            # 3. Drained/fenced non-overlapping cutover: fresh attempt exclusively on N13 replays cleanly
            #    and isolates distinct redacted inputs without duplicate dispatch.
            drained_1 = await _make_n13_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    attempt_id=attempt_drained_n13,
                    worker_scope="w-cutover",
                    arguments={"query": "doi:sk-drainedA333"},
                )
            )
            drained_1_replay = await _make_n13_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    attempt_id=attempt_drained_n13,
                    worker_scope="w-cutover",
                    arguments={"query": "doi:sk-drainedA333"},
                )
            )
            drained_2 = await _make_n13_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    attempt_id=attempt_drained_n13,
                    worker_scope="w-cutover",
                    arguments={"query": "doi:sk-drainedB444"},
                )
            )
            assert (
                drained_1.succeeded
                and drained_1_replay.succeeded
                and drained_2.succeeded
            )
            assert (
                drained_1_replay.invocation.tool_invocation_id
                == drained_1.invocation.tool_invocation_id
            )
            assert (
                drained_2.invocation.tool_invocation_id
                != drained_1.invocation.tool_invocation_id
            )
            assert [q for att, q in runs if att == attempt_drained_n13] == [
                "doi:sk-drainedA333",
                "doi:sk-drainedB444",
            ]
        finally:
            await engine.dispose()


def _assert_revision_in_head_ancestry(
    script: Any, *, revision: str, expected_parent: str
) -> None:
    """Assert that `revision` (with `expected_parent`) is an ancestor of every Alembic head."""
    rev = script.get_revision(revision)
    assert rev is not None, f"revision {revision!r} missing from Alembic script"
    assert rev.down_revision == expected_parent
    heads = script.get_heads()
    assert heads, "Alembic script has no heads"
    for head in heads:
        lineage = {item.revision for item in script.walk_revisions(head=head)}
        assert revision in lineage, (
            f"revision {revision!r} is not in ancestry of head {head!r}"
        )


class _AtomicObservingStore:
    """Wrapper recording whether the boundary uses atomic or split legacy lookup."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.legacy_split_calls: list[str] = []
        self.atomic_calls: list[str] = []

    async def find_invocation(self, **kwargs: Any) -> Any:
        self.legacy_split_calls.append("find_invocation")
        return await self.inner.find_invocation(**kwargs)

    async def find_pending_invocation(self, **kwargs: Any) -> Any:
        self.legacy_split_calls.append("find_pending_invocation")
        return await self.inner.find_pending_invocation(**kwargs)

    async def find_non_denied_invocation(self, **kwargs: Any) -> Any:
        self.atomic_calls.append(kwargs["idempotency_key"])
        return await self.inner.find_non_denied_invocation(**kwargs)

    async def reconcile_pending_invocation(self, **kwargs: Any) -> Any:
        return await self.inner.reconcile_pending_invocation(**kwargs)

    async def renew_invocation_lease(self, **kwargs: Any) -> bool:
        return await self.inner.renew_invocation_lease(**kwargs)

    async def persist(self, **kwargs: Any) -> None:
        await self.inner.persist(**kwargs)


class _RacingNonAtomicStore:
    """Non-atomic store whose pending row finishes right after a terminal lookup miss."""

    def __init__(
        self,
        *,
        key: str,
        redacted_payload: dict[str, Any],
        now: Any,
        scope: str,
        task_id: str,
    ) -> None:
        from src.core.contracts.provenance import ToolInvocationStatus

        self._key = key
        self._payload = redacted_payload
        self._now = now
        self._scope = scope
        self._task_id = task_id
        self._status = ToolInvocationStatus.REQUESTED

    def _row(self) -> Any:
        from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus
        from src.core.contracts.trust import TrustClassification

        done = self._status is ToolInvocationStatus.SUCCEEDED
        return ToolInvocation(
            tool_invocation_id="non-atomic-race-inv",
            run_id=RUN_ID,
            task_id=self._task_id,
            attempt_id=ATTEMPT_ID,
            tool_name="echo",
            tool_version="1.0.0",
            status=self._status,
            capability_scope=self._scope,
            idempotency_key=self._key,
            input=self._payload,
            input_trust=TrustClassification.USER_SUPPLIED,
            output={"echoed": "done"} if done else None,
            output_trust=TrustClassification.USER_SUPPLIED if done else None,
            requested_at=self._now,
            completed_at=self._now if done else None,
        )

    async def find_invocation(self, *, idempotency_key: str, **kwargs: Any) -> Any:
        from src.core.contracts.provenance import ToolInvocationStatus

        if idempotency_key != self._key:
            return None
        if self._status is ToolInvocationStatus.SUCCEEDED:
            return self._row()
        self._status = ToolInvocationStatus.SUCCEEDED
        return None

    async def find_pending_invocation(
        self, *, idempotency_key: str, **kwargs: Any
    ) -> Any:
        from src.core.contracts.provenance import ToolInvocationStatus

        if idempotency_key != self._key:
            return None
        if self._status in {
            ToolInvocationStatus.REQUESTED,
            ToolInvocationStatus.RUNNING,
        }:
            return self._row()
        return None

    async def persist(self, **kwargs: Any) -> None:
        return None
