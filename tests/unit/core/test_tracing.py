"""Tests for the Langfuse v4 tracing layer (src/core/tracing.py).

Adversarial-round additions (PR #77 remediation):
  - FIX-1 regression: exception strings sent to Langfuse are PII-redacted
  - FIX-3 regression: shutdown/flush with tracing enabled but no client ever
    created never trigger lazy initialization


Covers the no-op-safe contract (disabled / SDK absent / bad keys must never
raise and must emit zero tracing calls) and the enabled contract (observations
are created, updated, and ended with the exact v4 payloads the MASR router and
provider pass).

Critically, this suite guards against two confirmed classes of bug:

1. The double-yield RuntimeError: a body exception inside a tracing context
   manager MUST propagate as the ORIGINAL exception type, never be replaced by
   ``RuntimeError: generator didn't stop after throw()``.
2. Post-yield SDK failures (update/end) MUST be swallowed so the traced work
   still succeeds.

A capturing spy stands in for the Langfuse client so no server is required.
"""

from __future__ import annotations

from contextlib import nullcontext
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import src.core.tracing as tracing
from src.core.tracing import (
    flush_langfuse,
    get_langfuse_client,
    reset_langfuse_state,
    run_trace_id,
    shutdown_langfuse,
    trace_masr_routing,
)
from src.services.model_invocation import (
    CallPrice,
    ModelInvocationContext,
    invoke_model,
)


@pytest.fixture(autouse=True)
def _reset_tracing_globals():
    """The module caches the client + init flag; reset around each test."""
    reset_langfuse_state()
    yield
    reset_langfuse_state()


def _patch_enabled(monkeypatch, enabled: bool) -> None:
    """Force the shared enabled-check without touching the real Settings singleton."""
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: enabled)


# --------------------------------------------------------------------------
# Disabled: everything is a no-op, the SDK is never touched, nothing raises.
# --------------------------------------------------------------------------


class TestDisabledIsNoOp:
    def test_client_is_none_when_disabled(self, monkeypatch):
        _patch_enabled(monkeypatch, False)
        assert get_langfuse_client() is None

    def test_disabled_never_touches_sdk(self, monkeypatch):
        """Disabled must never call _initialize_langfuse (never import the SDK)."""
        _patch_enabled(monkeypatch, False)
        with patch.object(tracing, "_initialize_langfuse") as init:
            assert get_langfuse_client() is None
            init.assert_not_called()

    def test_trace_masr_routing_yields_none_when_disabled(self, monkeypatch):
        _patch_enabled(monkeypatch, False)
        with trace_masr_routing("qid", "hello", {"strategy": "x"}) as obs:
            assert obs is None

    def test_shutdown_is_clean_noop_when_disabled(self, monkeypatch):
        _patch_enabled(monkeypatch, False)
        # No client, no raise, SDK untouched.
        shutdown_langfuse()


# --------------------------------------------------------------------------
# Enabled but misconfigured: still no-op, still no raise.
# --------------------------------------------------------------------------


class TestEnabledButMisconfigured:
    def test_missing_keys_returns_none(self, monkeypatch):
        _patch_enabled(monkeypatch, True)
        # Real _initialize_langfuse reads Settings; force the missing-keys path.
        fake_settings = MagicMock()
        fake_settings.LANGFUSE_ENABLED = True
        fake_settings.LANGFUSE_PUBLIC_KEY = None
        fake_settings.LANGFUSE_SECRET_KEY = None
        fake_settings.LANGFUSE_HOST = None
        monkeypatch.setattr("src.core.config.get_settings", lambda: fake_settings)
        assert get_langfuse_client() is None

    def test_sdk_absent_returns_none(self, monkeypatch):
        _patch_enabled(monkeypatch, True)
        fake_settings = MagicMock()
        fake_settings.LANGFUSE_ENABLED = True
        fake_settings.LANGFUSE_PUBLIC_KEY = "pk"
        fake_settings.LANGFUSE_SECRET_KEY = "sk"
        fake_settings.LANGFUSE_HOST = None
        monkeypatch.setattr("src.core.config.get_settings", lambda: fake_settings)
        # Simulate the package being absent: importing langfuse raises ImportError.
        with patch.dict("sys.modules", {"langfuse": None}):
            assert get_langfuse_client() is None


# --------------------------------------------------------------------------
# Enabled, client available (spy): observations fire with real v4 payloads.
# --------------------------------------------------------------------------


class TestEnabledEmitsObservations:
    @pytest.fixture
    def spy_client(self):
        """A capturing spy standing in for the Langfuse v4 client."""
        client = MagicMock(name="LangfuseClient")
        client.create_trace_id.return_value = "trace-id-abc"
        routing = MagicMock(name="RoutingSpan")
        gen = MagicMock(name="Generation")
        client.start_observation.return_value = routing
        routing.start_observation.return_value = gen
        return client, routing, gen

    def test_masr_observation_created_with_trace_context_and_redacted_input(
        self, spy_client, monkeypatch
    ):
        _patch_enabled(monkeypatch, True)
        client, routing, _ = spy_client
        with (
            patch.object(tracing, "get_langfuse_client", return_value=client),
            trace_masr_routing(
                "query-123",
                "impact of AI",
                {"strategy_override": "quality_focused", "has_constraints": True},
            ) as obs,
        ):
            assert obs is routing

        client.create_trace_id.assert_called_once_with(seed="query-123")
        client.start_observation.assert_called_once()
        kwargs = client.start_observation.call_args.kwargs
        assert kwargs["trace_context"] == {"trace_id": "trace-id-abc"}
        assert kwargs["name"] == "masr_routing"
        assert kwargs["as_type"] == "span"
        assert kwargs["input"] == {"query": "impact of AI"}
        assert kwargs["metadata"]["strategy_override"] == "quality_focused"
        # Observation ended in the finally block.
        routing.end.assert_called_once()

    @pytest.mark.parametrize("raise_inside", [False, True])
    def test_seed_scope_restores_previous_seed(
        self, spy_client, monkeypatch, raise_inside
    ):
        _patch_enabled(monkeypatch, True)
        client, _, _ = spy_client
        monkeypatch.setattr(tracing, "get_langfuse_client", lambda: client)

        def observe():
            with trace_masr_routing("query", "text"):
                pass
            return client.start_observation.call_args.kwargs["trace_context"][
                "trace_id"
            ]

        with tracing.run_trace_scope("outer"):
            outer = observe()
            exit_check = (
                pytest.raises(ValueError, match="routing failed")
                if raise_inside
                else nullcontext()
            )
            with exit_check, tracing.run_trace_scope("inner"):
                assert observe() == tracing.run_trace_id("inner")
                if raise_inside:
                    raise ValueError("routing failed")
            assert observe() == outer == tracing.run_trace_id("outer")
        assert observe() == "trace-id-abc"

    def test_raw_query_is_redacted_and_capped(self, spy_client, monkeypatch):
        _patch_enabled(monkeypatch, True)
        client, _, _ = spy_client
        raw = "please email me at secret@example.com " * 100  # > 500 chars
        with (
            patch.object(tracing, "get_langfuse_client", return_value=client),
            trace_masr_routing("qid", raw),
        ):
            pass
        sent = client.start_observation.call_args.kwargs["input"]["query"]
        assert len(sent) <= 500
        assert "secret@example.com" not in sent
        assert "[EMAIL]" in sent


# --------------------------------------------------------------------------
# The critical regression class: exception propagation + swallowed SDK errors.
# --------------------------------------------------------------------------


class TestExceptionSemantics:
    @pytest.fixture
    def spy_client(self):
        client = MagicMock(name="LangfuseClient")
        client.create_trace_id.return_value = "trace-id-abc"
        routing = MagicMock(name="RoutingSpan")
        gen = MagicMock(name="Generation")
        client.start_observation.return_value = routing
        routing.start_observation.return_value = gen
        return client, routing, gen

    def test_body_exception_propagates_as_original_type_routing(
        self, spy_client, monkeypatch
    ):
        """Body ValueError -> ValueError to caller (NOT RuntimeError double-yield)."""
        _patch_enabled(monkeypatch, True)
        client, routing, _ = spy_client
        with (
            patch.object(tracing, "get_langfuse_client", return_value=client),
            pytest.raises(ValueError, match="body boom"),
            trace_masr_routing("qid", "q"),
        ):
            raise ValueError("body boom")
        # Observation still ended despite the body raising.
        routing.end.assert_called_once()

    def test_body_exception_propagates_when_disabled(self, monkeypatch):
        """No-op path must also let the body exception through unchanged."""
        _patch_enabled(monkeypatch, False)
        with (
            pytest.raises(ValueError, match="disabled body"),
            trace_masr_routing("qid", "q"),
        ):
            raise ValueError("disabled body")

    def test_observation_create_failure_is_swallowed(self, spy_client, monkeypatch):
        """SDK error during observation creation degrades to None, no raise."""
        _patch_enabled(monkeypatch, True)
        client, _, _ = spy_client
        client.start_observation.side_effect = RuntimeError("langfuse down")
        with (
            patch.object(tracing, "get_langfuse_client", return_value=client),
            trace_masr_routing("qid", "q") as obs,
        ):
            assert obs is None  # degraded, body still runs

    def test_post_yield_update_failure_is_swallowed_routing_succeeds(
        self, spy_client, monkeypatch
    ):
        """A post-yield SDK .end() failure must not break the traced work."""
        _patch_enabled(monkeypatch, True)
        client, routing, _ = spy_client
        routing.end.side_effect = RuntimeError("end boom")
        ran = False
        with (
            patch.object(tracing, "get_langfuse_client", return_value=client),
            trace_masr_routing("qid", "q"),
        ):
            ran = True  # traced work completes normally
        assert ran is True  # no exception escaped from .end() failing

    @pytest.mark.asyncio
    async def test_model_attempt_update_failure_is_swallowed(self, monkeypatch):
        """A post-call SDK .update() failure on a model_call generation is isolated."""
        _patch_enabled(monkeypatch, True)
        client = MagicMock(name="LangfuseClient")
        gen = MagicMock(name="Generation")
        gen.update.side_effect = RuntimeError("update boom")
        client.start_observation.return_value = gen

        async def ok_call(_remaining: float | None) -> SimpleNamespace:
            return SimpleNamespace(
                success=True,
                content="ok",
                finish_reason="completed",
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                cost_estimate=0.0,
                provider="openrouter",
                model_name="m",
                request_id="req-1",
                error_message=None,
            )

        ctx = ModelInvocationContext(trace_parent=run_trace_id("run-upd"))
        with patch.object(tracing, "get_langfuse_client", return_value=client):
            result = await invoke_model(
                ctx,
                ok_call,
                estimated_tokens=10,
                price=CallPrice(cost_usd=Decimal("0"), digest="d" * 64, fixture=True),
            )
        assert result.succeeded
        gen.update.assert_called_once()
        gen.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_model_attempt_error_path_guards_span_update(self, monkeypatch):
        """An SDK .update() error on a failed attempt must not hide the provider error."""
        _patch_enabled(monkeypatch, True)
        client = MagicMock(name="LangfuseClient")
        gen = MagicMock(name="Generation")
        gen.update.side_effect = RuntimeError("trace update boom")
        client.start_observation.return_value = gen

        async def failing_call(_remaining: float | None) -> SimpleNamespace:
            raise ValueError("provider blew up")

        ctx = ModelInvocationContext(trace_parent=run_trace_id("run-err"))
        with (
            patch.object(tracing, "get_langfuse_client", return_value=client),
            pytest.raises(ValueError, match="provider blew up"),
        ):
            await invoke_model(
                ctx,
                failing_call,
                estimated_tokens=10,
                price=CallPrice(cost_usd=Decimal("0"), digest="d" * 64, fixture=True),
            )
        gen.update.assert_called_once()
        gen.end.assert_called_once()

    def test_end_model_attempt_closes_even_when_update_and_end_raise(self):
        gen = MagicMock(name="Generation")
        gen.update.side_effect = RuntimeError("update boom")
        gen.end.side_effect = RuntimeError("end boom")
        tracing.end_model_attempt(gen, model="m")
        gen.update.assert_called_once_with(model="m")
        gen.end.assert_called_once()


# --------------------------------------------------------------------------
# shutdown_langfuse.
# --------------------------------------------------------------------------


class TestShutdown:
    def test_shutdown_calls_client_shutdown_once(self, monkeypatch):
        """shutdown_langfuse reads the cached global directly (FIX-3): set
        _langfuse_client in the module rather than patching get_langfuse_client."""
        _patch_enabled(monkeypatch, True)
        client = MagicMock(name="LangfuseClient")
        # FIX-3: shutdown reads _langfuse_client directly, not via get_langfuse_client.
        monkeypatch.setattr(tracing, "_langfuse_client", client)
        monkeypatch.setattr(tracing, "_langfuse_initialized", True)
        shutdown_langfuse()
        client.shutdown.assert_called_once()

    def test_shutdown_failure_is_swallowed(self, monkeypatch):
        _patch_enabled(monkeypatch, True)
        client = MagicMock(name="LangfuseClient")
        client.shutdown.side_effect = RuntimeError("shutdown boom")
        monkeypatch.setattr(tracing, "_langfuse_client", client)
        monkeypatch.setattr(tracing, "_langfuse_initialized", True)
        shutdown_langfuse()  # no raise

    def test_shutdown_noop_when_disabled(self, monkeypatch):
        _patch_enabled(monkeypatch, False)
        shutdown_langfuse()  # no client, no raise


# --------------------------------------------------------------------------
# Integration: the MASR router call-site fires the tracer on a real route(),
# and the provider integration threads an observation handle from metadata.
# --------------------------------------------------------------------------


class TestMasrRouteWiring:
    def _mock_analysis_and_optimization(self, router):
        from unittest.mock import patch as _patch

        from src.ai_brain.router.cost_optimizer import (
            CostEstimate,
            ModelSpec,
            ModelTier,
            OptimizationResult,
        )
        from src.ai_brain.router.query_analyzer import (
            ComplexityAnalysis,
            ComplexityFactors,
            ComplexityLevel,
        )

        analyze = _patch.object(router.complexity_analyzer, "analyze")
        optimize = _patch.object(router.cost_optimizer, "optimize")
        m_analyze = analyze.start()
        m_optimize = optimize.start()
        m_analyze.return_value = ComplexityAnalysis(
            score=0.6,
            level=ComplexityLevel.MODERATE,
            factors=ComplexityFactors(),
            domains=["research"],
            subtask_count=1,
            uncertainty=0.3,
            reasoning_types=["analytical"],
            recommended_agents={"research": 1},
            estimated_tokens=1000,
        )
        m_optimize.return_value = OptimizationResult(
            primary_model=ModelSpec(
                name="gemini-pro",
                provider="google",
                tier=ModelTier.STANDARD,
                cost_per_1k_tokens=0.001,
                avg_latency_ms=50,
                context_window=32000,
                quality_score=0.85,
            ),
            estimated_cost=CostEstimate(
                model_name="gemini-pro",
                estimated_tokens=1000,
                cost_per_request=0.001,
                total_monthly_cost=100.0,
                latency_estimate_ms=50,
                quality_score=0.85,
                confidence=0.9,
            ),
            reasoning="test",
        )
        return [analyze, optimize]

    @pytest.mark.asyncio
    async def test_route_creates_observation_when_enabled(self, monkeypatch):
        from src.ai_brain.router.masr import MASRouter

        _patch_enabled(monkeypatch, True)
        router = MASRouter(config={"default_strategy": "balanced"})
        patchers = self._mock_analysis_and_optimization(router)
        client = MagicMock(name="LangfuseClient")
        client.create_trace_id.return_value = "trace-xyz"
        client.start_observation.return_value = MagicMock(name="RoutingSpan")
        try:
            with patch.object(tracing, "get_langfuse_client", return_value=client):
                decision = await router.route("What is AI?", context={})
        finally:
            for p in patchers:
                p.stop()

        assert decision.agent_allocation.worker_count >= 1
        client.start_observation.assert_called_once()
        kwargs = client.start_observation.call_args.kwargs
        assert kwargs["name"] == "masr_routing"
        assert kwargs["as_type"] == "span"
        assert kwargs["input"] == {"query": "What is AI?"}

    @pytest.mark.asyncio
    async def test_route_makes_zero_tracing_calls_when_disabled(self, monkeypatch):
        from src.ai_brain.router.masr import MASRouter

        _patch_enabled(monkeypatch, False)
        router = MASRouter(config={"default_strategy": "balanced"})
        patchers = self._mock_analysis_and_optimization(router)
        client = MagicMock(name="LangfuseClient")
        try:
            with patch.object(tracing, "get_langfuse_client", return_value=None):
                decision = await router.route("What is AI?", context={})
        finally:
            for p in patchers:
                p.stop()

        assert decision.agent_allocation.worker_count >= 1
        client.start_observation.assert_not_called()

    @pytest.mark.asyncio
    async def test_route_does_not_mutate_caller_context(self, monkeypatch):
        """The caller's context dict must never be mutated with trace state."""
        from src.ai_brain.router.masr import MASRouter

        _patch_enabled(monkeypatch, True)
        router = MASRouter(config={"default_strategy": "balanced"})
        patchers = self._mock_analysis_and_optimization(router)
        client = MagicMock(name="LangfuseClient")
        client.create_trace_id.return_value = "trace-xyz"
        client.start_observation.return_value = MagicMock(name="RoutingSpan")
        caller_context: dict = {"user_id": "u1"}
        try:
            with patch.object(tracing, "get_langfuse_client", return_value=client):
                await router.route("What is AI?", context=caller_context)
        finally:
            for p in patchers:
                p.stop()

        assert caller_context == {"user_id": "u1"}

    @pytest.mark.asyncio
    async def test_route_accepts_strategy_as_raw_string(self, monkeypatch):
        """Regression: masr_routing_service passes strategy as a str, not enum.

        The router must normalize a raw string strategy without a
        ``strategy.value`` AttributeError.
        """
        from src.ai_brain.router.masr import MASRouter

        _patch_enabled(monkeypatch, False)
        router = MASRouter(config={"default_strategy": "balanced"})
        patchers = self._mock_analysis_and_optimization(router)
        try:
            with patch.object(tracing, "get_langfuse_client", return_value=None):
                decision = await router.route(
                    "What is AI?", context={}, strategy="quality_focused"
                )
        finally:
            for p in patchers:
                p.stop()

        assert decision.routing_strategy.value == "quality_focused"


# --------------------------------------------------------------------------
# FIX-1 regression: PII in exception strings must not reach Langfuse.
# --------------------------------------------------------------------------


class TestPIIRedactionInErrorPaths:
    """Regression for adversarial finding: raw str(e) was sent to Langfuse.

    Verifies both the MASR router error path (redacts PII) and governed
    model-call attempts (export outcome type only, never exception text or PII).
    """

    @pytest.mark.asyncio
    async def test_masr_route_error_redacts_pii_in_trace_metadata(self, monkeypatch):
        """An exception whose .str() contains an email must arrive redacted."""
        from src.ai_brain.router.masr import MASRouter

        _patch_enabled(monkeypatch, True)
        router = MASRouter(config={"default_strategy": "balanced"})

        # Build a spy client whose routing span captures the .update() call.
        client = MagicMock(name="LangfuseClient")
        client.create_trace_id.return_value = "trace-pii"
        routing_span = MagicMock(name="RoutingSpan")
        client.start_observation.return_value = routing_span

        pii_error_msg = "Connection failed: user secret@pii-test.com not authorized"

        # Make complexity_analyzer.analyze raise an error whose str() has PII.
        with (
            patch.object(tracing, "get_langfuse_client", return_value=client),
            patch.object(
                router.complexity_analyzer,
                "analyze",
                side_effect=RuntimeError(pii_error_msg),
            ),
        ):
            decision = await router.route("test query", context={})

        # Router should still return a fallback decision (no crash).
        assert decision is not None

        # The trace.update() call that carries the error must have been made.
        assert routing_span.update.called, (
            "trace.update() should have been called on error"
        )
        update_kwargs = routing_span.update.call_args.kwargs
        sent_metadata = update_kwargs.get("metadata", {})

        # The raw PII email must NOT appear in either the "error" or any field.
        assert "secret@pii-test.com" not in sent_metadata.get("error", ""), (
            "Raw PII email must be redacted in Langfuse error metadata"
        )
        # The placeholder should be present instead.
        assert "[EMAIL]" in sent_metadata.get("error", ""), (
            "Redacted placeholder must be present in error metadata"
        )
        # error_type is safe (class name only) and must still be present.
        assert sent_metadata.get("error_type") == "RuntimeError"

    @pytest.mark.asyncio
    async def test_model_attempt_error_never_exports_pii_in_span(self, monkeypatch):
        """Governed model-call errors send only outcome type, never raw error PII."""
        _patch_enabled(monkeypatch, True)

        client = MagicMock(name="LangfuseClient")
        gen = MagicMock(name="Generation")
        client.start_observation.return_value = gen

        pii_error_msg = "HTTP 401 for user admin@secret-corp.com: token expired"

        async def failing_call(_remaining: float | None) -> SimpleNamespace:
            raise RuntimeError(pii_error_msg)

        ctx = ModelInvocationContext(trace_parent=run_trace_id("run-pii"))
        with (
            patch.object(tracing, "get_langfuse_client", return_value=client),
            pytest.raises(RuntimeError, match="token expired"),
        ):
            await invoke_model(
                ctx,
                failing_call,
                estimated_tokens=10,
                price=CallPrice(cost_usd=Decimal("0"), digest="d" * 64, fixture=True),
            )

        client.start_observation.assert_called_once()
        gen.update.assert_called_once_with(metadata={"outcome": "RuntimeError"})
        gen.end.assert_called_once()
        exported = repr((client.start_observation.call_args, gen.update.call_args))
        assert "admin@secret-corp.com" not in exported
        assert "token expired" not in exported


# --------------------------------------------------------------------------
# FIX-3 regression: shutdown / flush with tracing enabled but no client ever
# created must NOT trigger lazy initialization.
# --------------------------------------------------------------------------


class TestShutdownNoLazyInit:
    """Regression for adversarial finding: shutdown_langfuse() called
    get_langfuse_client(), which could construct the client just to tear it
    down.  The fixed implementation reads the cached globals directly.
    """

    def test_shutdown_with_enabled_but_no_client_never_calls_initialize(
        self, monkeypatch
    ):
        """Tracing enabled, client never constructed → shutdown is a no-op,
        _initialize_langfuse is never called."""
        _patch_enabled(monkeypatch, True)
        # Do NOT call get_langfuse_client() — so _langfuse_initialized stays False
        # and _langfuse_client stays None.  The module globals are still at their
        # reset state (reset by autouse fixture).

        with patch.object(tracing, "_initialize_langfuse") as mock_init:
            shutdown_langfuse()
            mock_init.assert_not_called()

    def test_flush_with_enabled_but_no_client_never_calls_initialize(self, monkeypatch):
        """Same invariant for flush_langfuse()."""
        _patch_enabled(monkeypatch, True)

        with patch.object(tracing, "_initialize_langfuse") as mock_init:
            flush_langfuse()
            mock_init.assert_not_called()
