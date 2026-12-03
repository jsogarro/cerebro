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

        # 7. Unambiguous historical plain (non-redacted) row still replays cleanly.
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

        plain_replay = await boundary.invoke(
            **invoke_kwargs(
                idempotency_key=legacy_plain.idempotency_key,
                arguments={"query": "hello"},
            )
        )
        assert plain_replay.succeeded
        assert plain_replay.invocation.tool_invocation_id == "legacy-inv-plain"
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

            # Control: unambiguous historical plain (unredacted) row in SQLite still replays.
            hist_plain = ToolInvocation(
                tool_invocation_id="hist-durable-plain",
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
                output={"echoed": "historical-plain"},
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
                await ToolInvocationRepository(session).create_tool_invocation(
                    hist_plain,
                    organization_id=org_id,
                    capability_decision=hist_plain_decision,
                )
                await session.commit()

            plain_replayed = await _make_boundary().invoke(
                **invoke_kwargs(
                    **common,
                    idempotency_key="hist-durable-plain-key",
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

            async with session_factory() as session:
                repo = ToolInvocationRepository(session)
                for inv_id, key, payload in (
                    ("hist-br-str-inv", "hist-br-str-key", hist_str_payload),
                    ("hist-br-obj-inv", "hist-br-obj-key", hist_obj_payload),
                    ("hist-br-obj2-inv", "hist-br-obj2-key", hist_obj2_payload),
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
                ("hist-br-str-inv", "hist-br-str-key", hist_str_payload),
                ("hist-br-obj-inv", "hist-br-obj-key", hist_obj_payload),
                ("hist-br-obj2-inv", "hist-br-obj2-key", hist_obj2_payload),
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
                        idempotency_key="hist-br-obj-key",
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
        assert script.get_heads() == ["b2c3d4e5f6a7"]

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
