"""ExecutionBudget ceilings are enforced, not merely declared.

Covers the ledger itself and each enforcement point: pre-dispatch admission,
the model-call boundary (including truncation retries), the tool boundary,
the topology executor, and the terminal state the service records.
"""

from __future__ import annotations

import contextlib
import json
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.agents.llm_worker_base import LLMWorkerAgentBase
from src.agents.models import AgentResult, AgentTask
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
)
from src.api.services.direct_execution_service import (
    DirectExecutionService,
    ExecutionStatus,
)
from src.core.budget import (
    BUDGET_LEDGER_CONTEXT_KEY,
    BudgetDimension,
    BudgetExceededError,
    BudgetLedger,
    ReportedUsage,
)
from src.core.contracts import (
    CollaborationMode,
    ExecutionBudget,
    RoutingEdge,
    RunStatus,
    WorkerAssignment,
)
from src.core.contracts.trust import TrustClassification
from tests.helpers.tool_registry import create_default_registry
from tests.test_direct_execution_no_retry_loop import (
    _AllocStub,
    _ComplexityAnalysisStub,
    _DecisionStub,
    _make_project,
)
from tests.test_execution_plan_conformance import _plan


def _budget(
    *,
    cost: str = "1",
    tokens: int = 100_000,
    tools: int = 5,
) -> ExecutionBudget:
    return ExecutionBudget(
        max_cost_usd=Decimal(cost),
        max_total_tokens=tokens,
        max_tool_invocations=tools,
        max_parallel_tasks=2,
        max_attempts_per_task=1,
        task_timeout_seconds=30,
    )


def _usage(tokens: int, cost: str = "0.01") -> ReportedUsage:
    return ReportedUsage(total_tokens=tokens, cost_usd=Decimal(cost))


def _with_budget(plan: Any, budget: ExecutionBudget) -> Any:
    decision = plan.routing_decision.model_copy(update={"budget": budget})
    return plan.model_copy(update={"routing_decision": decision})


class TestLedger:
    def test_refuses_call_that_does_not_fit_tokens(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        with pytest.raises(BudgetExceededError) as caught:
            ledger.reserve_call(1001)
        assert caught.value.dimension is BudgetDimension.TOKENS

    def test_reservations_held_by_concurrent_calls_count(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        ledger.reserve_call(600)
        with pytest.raises(BudgetExceededError):
            ledger.reserve_call(600)

    def test_settle_replaces_reservation_with_reported_usage(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        reservation = ledger.reserve_call(900)
        ledger.settle(reservation, _usage(100))
        assert ledger.tokens_used == 100
        ledger.reserve_call(900)

    def test_refuses_once_cost_ceiling_cannot_hold_another_call(self) -> None:
        ledger = BudgetLedger(_budget(cost="0.015"))
        ledger.settle(ledger.reserve_call(10), _usage(10, "0.01"))
        with pytest.raises(BudgetExceededError) as caught:
            ledger.reserve_call(10)
        assert caught.value.dimension is BudgetDimension.COST

    def test_calls_in_flight_each_hold_the_largest_observed_call_cost(self) -> None:
        ledger = BudgetLedger(_budget(cost="0.025"))
        ledger.settle(ledger.reserve_call(10), _usage(10, "0.01"))
        ledger.reserve_call(10)  # 0.01 used + 0.01 held <= 0.025
        with pytest.raises(BudgetExceededError) as caught:
            ledger.reserve_call(10)  # a second in flight would hold 0.03
        assert caught.value.dimension is BudgetDimension.COST

    def test_first_call_is_refused_when_its_estimated_cost_cannot_fit(self) -> None:
        ledger = BudgetLedger(_budget(cost="0.01"))
        with pytest.raises(BudgetExceededError) as caught:
            ledger.reserve_call(10, estimated_cost=Decimal("0.05"))
        assert caught.value.dimension is BudgetDimension.COST

    def test_parallel_calls_each_hold_their_estimated_cost(self) -> None:
        ledger = BudgetLedger(_budget(cost="0.05"))
        ledger.reserve_call(10, estimated_cost=Decimal("0.03"))
        with pytest.raises(BudgetExceededError):
            ledger.reserve_call(10, estimated_cost=Decimal("0.03"))

    def test_overshoot_reported_after_the_fact_is_recorded(self) -> None:
        ledger = BudgetLedger(_budget(cost="0.005"))
        ledger.settle(ledger.reserve_call(10), _usage(10, "0.01"))
        assert ledger.exceeded is not None
        with pytest.raises(BudgetExceededError):
            ledger.ensure_not_exceeded()

    def test_token_overshoot_reported_after_the_fact_is_recorded(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        ledger.settle(ledger.reserve_call(500), _usage(1500))
        assert ledger.exceeded is not None
        assert ledger.exceeded.dimension is BudgetDimension.TOKENS

    @pytest.mark.parametrize(
        "usage",
        [
            ReportedUsage(total_tokens=10, cost_usd=Decimal("NaN")),
            ReportedUsage(total_tokens=10, cost_usd=Decimal("Infinity")),
            ReportedUsage(total_tokens=10, cost_usd=Decimal("-1")),
            ReportedUsage(total_tokens=-5, cost_usd=Decimal("0.01")),
        ],
    )
    def test_malformed_usage_is_treated_as_unknown(self, usage: ReportedUsage) -> None:
        ledger = BudgetLedger(_budget())
        ledger.settle(ledger.reserve_call(700), usage)
        assert ledger.tokens_used == 700
        assert ledger.unknown_usage_calls == 1

    def test_unknown_usage_is_charged_the_reservation_not_zero(self) -> None:
        ledger = BudgetLedger(_budget())
        ledger.settle(ledger.reserve_call(700), None)
        assert ledger.tokens_used == 700
        assert ledger.unknown_usage_calls == 1

    def test_unknown_usage_fails_closed_on_cost(self) -> None:
        ledger = BudgetLedger(_budget())
        ledger.settle(ledger.reserve_call(10), None)
        with pytest.raises(BudgetExceededError) as caught:
            ledger.reserve_call(10)
        assert caught.value.dimension is BudgetDimension.COST

    def test_a_reservation_settles_once(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        reservation = ledger.reserve_call(600)
        ledger.settle(reservation, _usage(100))
        ledger.settle(reservation, _usage(100))
        ledger.settle(reservation, None)
        assert ledger.tokens_used == 100 and ledger.unknown_usage_calls == 0
        # A second subtraction would have driven the held total negative and
        # let this oversized pair of calls through.
        ledger.reserve_call(900)
        with pytest.raises(BudgetExceededError):
            ledger.reserve_call(100)

    def test_release_returns_the_hold_without_charging(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        reservation = ledger.reserve_call(900)
        ledger.release(reservation)
        assert ledger.tokens_used == 0 and ledger.unknown_usage_calls == 0
        ledger.reserve_call(900)

    def test_a_reservation_releases_once(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        reservation = ledger.reserve_call(600)
        ledger.release(reservation)
        ledger.release(reservation)
        ledger.reserve_call(900)
        with pytest.raises(BudgetExceededError):
            ledger.reserve_call(200)

    def test_a_released_reservation_cannot_be_settled_afterwards(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        reservation = ledger.reserve_call(900)
        ledger.release(reservation)
        ledger.settle(reservation, None)
        assert ledger.tokens_used == 0 and ledger.unknown_usage_calls == 0

    def test_tool_invocations_are_capped(self) -> None:
        ledger = BudgetLedger(_budget(tools=2))
        ledger.charge_tool_invocation()
        ledger.charge_tool_invocation()
        with pytest.raises(BudgetExceededError) as caught:
            ledger.charge_tool_invocation()
        assert caught.value.dimension is BudgetDimension.TOOL_INVOCATIONS

    def test_exceeded_is_sticky(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        with pytest.raises(BudgetExceededError):
            ledger.reserve_call(5000)
        with pytest.raises(BudgetExceededError):
            ledger.charge_tool_invocation()


class _Worker(LLMWorkerAgentBase):
    agent_type = "test_budget"

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return query


def _task(ledger: BudgetLedger | None) -> AgentTask:
    context = {BUDGET_LEDGER_CONTEXT_KEY: ledger} if ledger else {}
    return AgentTask(
        id="t", agent_type="test_budget", input_data={"query": "q"}, context=context
    )


# A route is priced here: an unpriced one is refused, so the ledger arithmetic
# below runs against an explicitly zero-priced fixture provider.
_FIXTURE_DECISION = {"primary_model": {"provider": "fixture", "name": "m"}}


def _route(responses: list[Any]) -> Any:
    router = MagicMock()
    router.route_and_generate = AsyncMock(side_effect=responses)
    fixture = MagicMock()
    fixture.estimate_cost = MagicMock(return_value=0.0)
    router.registry.providers = {"fixture": fixture}
    return SimpleNamespace(router=router)


def _response(tokens: int, cost: float = 0.01, success: bool = True) -> Any:
    return SimpleNamespace(
        success=success, total_tokens=tokens, cost_estimate=cost, content="x"
    )


class TestModelCallBoundary:
    async def test_call_that_cannot_fit_never_reaches_the_provider(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        route = _route([_response(10)])
        request = SimpleNamespace(prompt="p", max_tokens=2000)
        with pytest.raises(BudgetExceededError):
            await _Worker()._metered_route_and_generate(
                route, request, _task(ledger), _FIXTURE_DECISION
            )
        route.router.route_and_generate.assert_not_called()

    async def test_call_is_priced_from_the_provider_before_it_runs(self) -> None:
        provider = MagicMock()
        provider.estimate_cost = MagicMock(return_value=0.5)
        route = _route([_response(10)])
        route.router.registry.providers = {"gemini": provider}
        ledger = BudgetLedger(_budget(cost="0.1"))
        request = SimpleNamespace(prompt="p", max_tokens=1000)
        decision = {"primary_model": {"provider": "gemini", "name": "m"}}
        with pytest.raises(BudgetExceededError) as caught:
            await _Worker()._metered_route_and_generate(
                route, request, _task(ledger), decision
            )
        assert caught.value.dimension is BudgetDimension.COST
        route.router.route_and_generate.assert_not_called()

    async def test_pricing_failure_refuses_the_call_instead_of_assuming_free(
        self,
    ) -> None:
        provider = MagicMock()
        provider.estimate_cost = MagicMock(side_effect=RuntimeError("bad price table"))
        route = _route([_response(10)])
        route.router.registry.providers = {"gemini": provider}
        request = SimpleNamespace(prompt="p", max_tokens=1000)
        decision = {"primary_model": {"provider": "gemini", "name": "m"}}
        with pytest.raises(BudgetExceededError) as caught:
            await _Worker()._metered_route_and_generate(
                route, request, _task(BudgetLedger(_budget())), decision
            )
        assert caught.value.dimension is BudgetDimension.COST
        route.router.route_and_generate.assert_not_called()

    async def test_unregistered_provider_is_unavailable_not_unpriced(self) -> None:
        from src.agents.llm_worker_base import PlanProviderUnavailableError

        route = _route([_response(10)])
        route.router.registry.providers = {}
        request = SimpleNamespace(prompt="p", max_tokens=1000)
        decision = {"primary_model": {"provider": "gemini", "name": "m"}}
        with pytest.raises(PlanProviderUnavailableError):
            await _Worker()._metered_route_and_generate(
                route, request, _task(BudgetLedger(_budget())), decision
            )
        route.router.route_and_generate.assert_not_called()

    async def test_explicit_zero_price_provider_is_admitted(self) -> None:
        route = _route([_response(10)])
        request = SimpleNamespace(prompt="p", max_tokens=1000)
        await _Worker()._metered_route_and_generate(
            route, request, _task(BudgetLedger(_budget())), _FIXTURE_DECISION
        )
        route.router.route_and_generate.assert_awaited_once()

    async def test_output_heavy_research_reservation_uses_published_output_rate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.ai_brain.providers.gemini_provider import GeminiProvider
        from src.services import gemini_service as gemini_service_module
        from src.services.model_invocation import (
            MODEL_INVOCATION_CONTEXT_KEY,
            MODEL_PRICING,
            ModelInvocationContext,
        )

        monkeypatch.setattr(
            gemini_service_module, "ChatGoogleGenerativeAI", lambda **_k: None
        )
        provider = GeminiProvider({"api_key": "k"})
        pricing = MODEL_PRICING["gemini-2.5-flash"]
        prompt = "要約してください"
        output_tokens = 10_000
        prompt_tokens = len(prompt.encode("utf-8"))
        expected_cost = (
            Decimal(prompt_tokens) * pricing.input_usd_per_token
            + Decimal(output_tokens) * pricing.output_usd_per_token
        )

        reserved: list[tuple[int, Decimal]] = []

        class _RecordingJournal:
            async def reserve(
                self, call_id: str, *, tokens: int, cost_usd: Decimal, **_kwargs: Any
            ) -> None:
                del call_id
                reserved.append((tokens, cost_usd))

            async def mark_may_have_sent(self, call_id: str, **_kwargs: Any) -> None:
                del call_id

            async def settle_known(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

            async def settle_unknown(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

            async def release_unsent(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

        decision = {"primary_model": {"provider": "gemini", "name": "gemini-2.5-flash"}}
        request = SimpleNamespace(prompt=prompt, max_tokens=output_tokens)

        response = _response(100)
        response.prompt_tokens = 8
        response.completion_tokens = 92
        route = _route([response])
        route.router.registry.providers = {"gemini": provider}
        task = AgentTask(
            id="t-reserve",
            agent_type="test_budget",
            input_data={"query": "q"},
            context={
                MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                    ledger=BudgetLedger(_budget(cost="1")),
                    journal=_RecordingJournal(),
                )
            },
        )
        await _Worker()._metered_route_and_generate(route, request, task, decision)

        assert len(reserved) == 1
        reserved_tokens, reserved_cost = reserved[0]
        assert reserved_tokens == prompt_tokens + output_tokens
        assert reserved_cost >= Decimal(output_tokens) * pricing.output_usd_per_token
        assert reserved_cost == expected_cost

        # A ceiling between the old flat rate ($0.010) and output rate ($0.025) must refuse.
        tight_route = _route([_response(100)])
        tight_route.router.registry.providers = {"gemini": provider}
        tight_ledger = BudgetLedger(_budget(cost="0.02"))
        with pytest.raises(BudgetExceededError) as caught:
            await _Worker()._metered_route_and_generate(
                tight_route, request, _task(tight_ledger), decision
            )
        assert caught.value.dimension is BudgetDimension.COST
        tight_route.router.route_and_generate.assert_not_called()

    async def test_every_enabled_catalog_model_has_pricing_entry(self) -> None:
        from src.ai_brain.config.model_config_manager import (
            DEFAULT_MODEL_CONFIG_DIR,
            ModelConfigManager,
        )
        from src.services.model_invocation import MODEL_PRICING

        env_files = {
            path.stem
            for path in DEFAULT_MODEL_CONFIG_DIR.glob("*.yaml")
            if path.stem != "base"
        }
        assert {"development", "production"} <= env_files
        environments = sorted(env_files | {"staging"})

        for environment in environments:
            manager = ModelConfigManager({"environment": environment})
            try:
                snapshot = await manager.reload_configuration()
            finally:
                await manager.close()
            enabled_providers = snapshot.config.get_enabled_providers()
            enabled_models = [
                model_id
                for model_id, spec in snapshot.config.get_enabled_models().items()
                if spec.provider in enabled_providers
            ]
            assert enabled_models, (
                f"{environment} catalog must enable at least one routable model"
            )

            missing = sorted(m for m in enabled_models if m not in MODEL_PRICING)
            assert not missing, (
                f"{environment} enabled catalog models missing pricing entries: {missing}"
            )

            for model_id in enabled_models:
                pricing = MODEL_PRICING[model_id]
                assert pricing.input_usd_per_token >= 0
                assert pricing.output_usd_per_token >= 0
                assert pricing.max_output_tokens > 0

    async def test_enabled_deepseek_and_llama_models_reserve_with_table_rates(
        self,
    ) -> None:
        from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
        from src.ai_brain.providers.llama_provider import LlamaProvider
        from src.services.model_invocation import (
            MODEL_INVOCATION_CONTEXT_KEY,
            MODEL_PRICING,
            ModelInvocationContext,
        )

        deepseek = DeepSeekProvider({"api_key": "k"})
        llama = LlamaProvider({})

        prompt = "Summarize."
        prompt_tokens = len(prompt.encode("utf-8"))
        ds_pricing = MODEL_PRICING["deepseek-v3"]
        expected_ds_cost = (
            Decimal(prompt_tokens) * ds_pricing.input_usd_per_token
            + Decimal(8_000) * ds_pricing.output_usd_per_token
        )
        assert expected_ds_cost > 0
        assert (
            deepseek.estimate_cost(prompt_tokens, 8_000, "deepseek-v3")
            == expected_ds_cost
        )
        assert llama.estimate_cost(prompt_tokens, 4_000, "llama3.3:70b") == Decimal(0)
        assert llama.estimate_cost(prompt_tokens, 4_000, "llama3.3:8b") == Decimal(0)

        reserved: list[tuple[int, Decimal]] = []

        class _RecordingJournal:
            async def reserve(
                self, call_id: str, *, tokens: int, cost_usd: Decimal, **_kwargs: Any
            ) -> None:
                del call_id
                reserved.append((tokens, cost_usd))

            async def mark_may_have_sent(self, call_id: str, **_kwargs: Any) -> None:
                del call_id

            async def settle_known(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

            async def settle_unknown(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

            async def release_unsent(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

        for provider_name, provider, model_name, max_tokens, expected_cost in [
            ("deepseek", deepseek, "deepseek-v3", 8_000, expected_ds_cost),
            ("llama", llama, "llama3.3:70b", 4_000, Decimal(0)),
        ]:
            reserved.clear()
            route = _route([_response(100)])
            route.router.registry.providers = {provider_name: provider}
            decision = {
                "primary_model": {"provider": provider_name, "name": model_name}
            }
            task = AgentTask(
                id=f"t-{provider_name}",
                agent_type="test_budget",
                input_data={"query": "q"},
                context={
                    MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                        ledger=BudgetLedger(_budget(cost="1")),
                        journal=_RecordingJournal(),
                    )
                },
            )
            await _Worker()._metered_route_and_generate(
                route,
                SimpleNamespace(prompt=prompt, max_tokens=max_tokens),
                task,
                decision,
            )
            assert reserved == [(prompt_tokens + max_tokens, expected_cost)]

    @pytest.mark.parametrize(
        ("provider_name", "model_name"),
        [
            ("gemini", "unpriced-test-model"),
            ("deepseek", "unpriced-test-model"),
            ("llama", "unpriced-test-model"),
        ],
    )
    async def test_research_model_without_pricing_entry_is_refused(
        self,
        monkeypatch: pytest.MonkeyPatch,
        provider_name: str,
        model_name: str,
    ) -> None:
        from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
        from src.ai_brain.providers.gemini_provider import GeminiProvider
        from src.ai_brain.providers.llama_provider import LlamaProvider
        from src.services import gemini_service as gemini_service_module
        from src.services.model_invocation import (
            MODEL_INVOCATION_CONTEXT_KEY,
            MODEL_PRICING,
            ModelInvocationContext,
        )

        assert model_name not in MODEL_PRICING
        monkeypatch.setattr(
            gemini_service_module, "ChatGoogleGenerativeAI", lambda **_k: None
        )
        providers: dict[str, Any] = {
            "gemini": GeminiProvider({"api_key": "k"}),
            "deepseek": DeepSeekProvider({"api_key": "k"}),
            "llama": LlamaProvider({}),
        }

        reserved: list[str] = []

        class _RecordingJournal:
            async def reserve(self, call_id: str, **_kwargs: Any) -> None:
                reserved.append(call_id)

            async def mark_may_have_sent(self, call_id: str, **_kwargs: Any) -> None:
                del call_id

            async def settle_known(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

            async def settle_unknown(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

            async def release_unsent(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

        route = _route([_response(100)])
        route.router.registry.providers = {provider_name: providers[provider_name]}
        decision = {"primary_model": {"provider": provider_name, "name": model_name}}
        task = AgentTask(
            id="t-unpriced",
            agent_type="test_budget",
            input_data={"query": "q"},
            context={
                MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                    ledger=BudgetLedger(_budget(cost="10")),
                    journal=_RecordingJournal(),
                )
            },
        )
        with pytest.raises(BudgetExceededError) as caught:
            await _Worker()._metered_route_and_generate(
                route,
                SimpleNamespace(prompt="Summarize.", max_tokens=2000),
                task,
                decision,
            )
        assert caught.value.dimension is BudgetDimension.COST
        assert reserved == []
        route.router.route_and_generate.assert_not_called()

    async def test_gemini_provider_settles_published_model_with_separate_output_rate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.gemini_provider import GeminiProvider
        from src.services import gemini_service as gemini_service_module
        from src.services.gemini_service import GeminiResult
        from src.services.model_invocation import MODEL_PRICING

        monkeypatch.setattr(
            gemini_service_module, "ChatGoogleGenerativeAI", lambda **_k: None
        )

        async def fake_generate(
            _self: Any,
            _prompt: str,
            *,
            record_metrics: bool = True,
            options: Any = None,
        ) -> GeminiResult:
            del record_metrics, options
            return GeminiResult("ok", "STOP", 100, 10_000, 10_100)

        monkeypatch.setattr(
            gemini_service_module.GeminiService,
            "generate_content_result",
            fake_generate,
        )
        pricing = MODEL_PRICING["gemini-2.5-flash"]
        provider = GeminiProvider({"api_key": "k"})
        response = await provider.generate(
            ModelRequest(prompt="hi", max_tokens=10_000), "gemini-2.5-flash"
        )
        expected = float(
            Decimal(100) * pricing.input_usd_per_token
            + Decimal(10_000) * pricing.output_usd_per_token
        )
        assert response.success, response.error_message
        assert response.cost_estimate is not None
        assert response.cost_estimate >= float(
            Decimal(10_000) * pricing.output_usd_per_token
        )
        assert response.cost_estimate == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("prompt_tokens", "completion_tokens", "total_tokens"),
        [
            (None, None, 100),
            (60, None, 100),
            (None, 40, 100),
            (30, 30, 100),
            (100, 0, 100),
        ],
    )
    async def test_gemini_missing_or_inconsistent_breakdown_settles_unknown_in_journal(
        self,
        tmp_path: Any,
        monkeypatch: pytest.MonkeyPatch,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        total_tokens: int,
    ) -> None:
        import uuid

        from sqlalchemy import select
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.gemini_provider import GeminiProvider
        from src.ai_brain.providers.model_router import ModelRouter
        from src.models.db.base import Base
        from src.models.db.model_call_reservation import ModelCallReservation
        from src.repositories.model_call_reservation_repository import (
            ModelCallReservationRepository,
            OwnerBudget,
        )
        from src.services import gemini_service as gemini_service_module
        from src.services.gemini_service import GeminiResult
        from src.services.model_invocation import (
            MODEL_INVOCATION_CONTEXT_KEY,
            MODEL_PRICING,
            ModelInvocationContext,
        )

        monkeypatch.setattr(
            gemini_service_module, "ChatGoogleGenerativeAI", lambda **_k: None
        )

        async def fake_generate(
            _self: Any,
            _prompt: str,
            *,
            record_metrics: bool = True,
            options: Any = None,
        ) -> GeminiResult:
            del record_metrics, options
            return GeminiResult(
                "answer text", "STOP", prompt_tokens, completion_tokens, total_tokens
            )

        monkeypatch.setattr(
            gemini_service_module.GeminiService,
            "generate_content_result",
            fake_generate,
        )

        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/journal.db")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            factory = async_sessionmaker(engine, expire_on_commit=False)

            class _LiveOwner:
                kind = "research_run"
                owner_id = f"run-{uuid.uuid4()}"

                async def lock(
                    self, session: AsyncSession, organization_id: uuid.UUID
                ) -> OwnerBudget:
                    del session, organization_id
                    return OwnerBudget(
                        max_tokens=100_000,
                        max_cost_usd=Decimal("1"),
                        fencing_token=1,
                        live=True,
                    )

            org_id = uuid.uuid4()
            journal = ModelCallReservationRepository(
                factory,
                organization_id=org_id,
                owner=_LiveOwner(),
                daily_limit_usd=Decimal("100"),
            )
            ledger = BudgetLedger(_budget(cost="1"))
            provider = GeminiProvider({"api_key": "k"})
            router = ModelRouter({"providers": {}, "enable_fallback": False})
            router.registry.providers["gemini"] = provider

            prompt = "Summarize."
            max_tokens = 10_000
            pricing = MODEL_PRICING["gemini-2.5-flash"]
            expected_prompt = len(prompt.encode("utf-8"))
            expected_reserved_cost = (
                Decimal(expected_prompt) * pricing.input_usd_per_token
                + Decimal(max_tokens) * pricing.output_usd_per_token
            )

            task = AgentTask(
                id="t-missing-breakdown",
                agent_type="test_budget",
                input_data={"query": "q"},
                context={
                    MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                        ledger=ledger,
                        journal=journal,
                        fencing_token=1,
                    )
                },
            )
            decision = {
                "primary_model": {"provider": "gemini", "name": "gemini-2.5-flash"}
            }
            await _Worker()._metered_route_and_generate(
                SimpleNamespace(router=router),
                ModelRequest(prompt=prompt, max_tokens=max_tokens),
                task,
                decision,
            )

            async with factory() as session:
                rows = (
                    (await session.execute(select(ModelCallReservation)))
                    .scalars()
                    .all()
                )
            assert len(rows) == 1
            row = rows[0]
            assert row.settlement_state == "settled_unknown"
            assert row.actual_tokens is None
            assert row.actual_cost_usd is None
            assert row.reserved_tokens == expected_prompt + max_tokens
            assert Decimal(str(row.reserved_cost_usd)) == expected_reserved_cost

            totals = await journal.totals()
            assert totals.known_cost_usd == Decimal(0)
            assert totals.uncertain_cost_usd == expected_reserved_cost
            assert ledger.unknown_usage_calls == 1
        finally:
            await engine.dispose()

    @pytest.mark.parametrize(
        "usage_payload",
        [
            {"total_tokens": 100},
            {"prompt_tokens": 60, "total_tokens": 100},
            {"prompt_tokens": 30, "completion_tokens": 30, "total_tokens": 100},
            {"prompt_tokens": 100, "completion_tokens": 0, "total_tokens": 100},
        ],
    )
    async def test_deepseek_missing_or_inconsistent_breakdown_settles_unknown_in_journal(
        self,
        tmp_path: Any,
        usage_payload: dict[str, Any],
    ) -> None:
        import uuid

        from sqlalchemy import select
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
        from src.ai_brain.providers.model_router import ModelRouter
        from src.models.db.base import Base
        from src.models.db.model_call_reservation import ModelCallReservation
        from src.repositories.model_call_reservation_repository import (
            ModelCallReservationRepository,
            OwnerBudget,
        )
        from src.services.model_invocation import (
            MODEL_INVOCATION_CONTEXT_KEY,
            MODEL_PRICING,
            ModelInvocationContext,
        )

        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/ds_journal.db")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            factory = async_sessionmaker(engine, expire_on_commit=False)

            class _LiveOwner:
                kind = "research_run"
                owner_id = f"run-{uuid.uuid4()}"

                async def lock(
                    self, session: AsyncSession, organization_id: uuid.UUID
                ) -> OwnerBudget:
                    del session, organization_id
                    return OwnerBudget(
                        max_tokens=100_000,
                        max_cost_usd=Decimal("1"),
                        fencing_token=1,
                        live=True,
                    )

            journal = ModelCallReservationRepository(
                factory,
                organization_id=uuid.uuid4(),
                owner=_LiveOwner(),
                daily_limit_usd=Decimal("100"),
            )
            ledger = BudgetLedger(_budget(cost="1"))
            provider = DeepSeekProvider({"api_key": "k"})
            mock_http_response = MagicMock()
            mock_http_response.status_code = 200
            mock_http_response.json.return_value = {
                "choices": [
                    {
                        "message": {"content": "answer text"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage_payload,
            }
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_http_response)
            provider.client = mock_client

            router = ModelRouter({"providers": {}, "enable_fallback": False})
            router.registry.providers["deepseek"] = provider

            prompt = "Summarize."
            max_tokens = 2_000
            pricing = MODEL_PRICING["deepseek-v3"]
            expected_prompt = len(prompt.encode("utf-8"))
            expected_reserved_cost = (
                Decimal(expected_prompt) * pricing.input_usd_per_token
                + Decimal(max_tokens) * pricing.output_usd_per_token
            )

            task = AgentTask(
                id="t-ds-missing-breakdown",
                agent_type="test_budget",
                input_data={"query": "q"},
                context={
                    MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                        ledger=ledger,
                        journal=journal,
                        fencing_token=1,
                    )
                },
            )
            decision = {
                "primary_model": {"provider": "deepseek", "name": "deepseek-v3"}
            }
            await _Worker()._metered_route_and_generate(
                SimpleNamespace(router=router),
                ModelRequest(prompt=prompt, max_tokens=max_tokens),
                task,
                decision,
            )

            async with factory() as session:
                rows = (
                    (await session.execute(select(ModelCallReservation)))
                    .scalars()
                    .all()
                )
            assert len(rows) == 1
            row = rows[0]
            assert row.settlement_state == "settled_unknown"
            assert row.actual_tokens is None
            assert row.actual_cost_usd is None
            assert Decimal(str(row.reserved_cost_usd)) == expected_reserved_cost
            assert ledger.unknown_usage_calls == 1
        finally:
            await engine.dispose()

    @pytest.mark.parametrize(
        "usage_payload",
        [
            {"total_tokens": 100},
            {"prompt_tokens": 30, "completion_tokens": 30, "total_tokens": 100},
            {"prompt_tokens": 100, "completion_tokens": 0, "total_tokens": 100},
        ],
    )
    async def test_openrouter_and_llama_missing_breakdown_normalize_as_unknown(
        self,
        usage_payload: dict[str, Any],
    ) -> None:
        from datetime import datetime

        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.llama_provider import LlamaProvider
        from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
        from src.services.model_invocation import UsageCertainty, normalize_response

        openrouter = OpenRouterProvider({"api_key": "k"})
        or_response = openrouter._process_api_response(
            {
                "choices": [
                    {
                        "message": {"content": "answer text"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage_payload,
            },
            ModelRequest(prompt="Summarize.", max_tokens=100),
            "deepseek/deepseek-chat",
            datetime.now(),
        )
        assert or_response.usage_estimated is True
        or_normalized = normalize_response(or_response)
        assert or_normalized.usage_certainty is UsageCertainty.UNKNOWN
        assert or_normalized.cost_usd is None
        assert or_normalized.total_tokens is None

        llama = LlamaProvider({})
        mock_http_response = MagicMock()
        mock_http_response.json.return_value = {
            "response": "answer text",
            "done": True,
            "prompt_eval_count": 20,
        }
        llama_response = await llama._process_api_response(
            mock_http_response,
            ModelRequest(prompt="Summarize.", max_tokens=100),
            "llama3.3:70b",
            datetime.now(),
        )
        assert llama_response.usage_estimated is True
        llama_normalized = normalize_response(llama_response)
        assert llama_normalized.usage_certainty is UsageCertainty.UNKNOWN
        assert llama_normalized.cost_usd is None
        assert llama_normalized.total_tokens is None

    async def test_openrouter_default_tier_slugs_have_pricing_entries(self) -> None:
        from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
        from src.core.config import settings
        from src.services.model_invocation import MODEL_PRICING

        provider = OpenRouterProvider({"api_key": "k"})
        default_slugs = set(settings.OPENROUTER_TIER_MAPPING.values()) | set(
            provider.tier_mapping.values()
        )
        assert default_slugs
        missing = sorted(s for s in default_slugs if s not in MODEL_PRICING)
        assert not missing, f"OpenRouter default tier slugs missing pricing: {missing}"
        for slug in default_slugs:
            pricing = MODEL_PRICING[slug]
            assert pricing.input_usd_per_token > 0
            assert pricing.output_usd_per_token > 0
            assert pricing.max_output_tokens > 0

    @pytest.mark.parametrize(
        ("complexity_score", "expected_slug"),
        [
            (0.2, "deepseek/deepseek-chat"),
            (0.5, "anthropic/claude-sonnet-4.6"),
            (0.85, "anthropic/claude-sonnet-4.6"),
        ],
    )
    async def test_governed_legacy_openrouter_resolves_tier_prices_and_dispatches_same_model(
        self,
        monkeypatch: pytest.MonkeyPatch,
        complexity_score: float,
        expected_slug: str,
    ) -> None:
        from src.core.config import settings
        from src.services.model_invocation import (
            MODEL_INVOCATION_CONTEXT_KEY,
            MODEL_PRICING,
            ModelInvocationContext,
        )

        monkeypatch.setattr(settings, "MULTI_PROVIDER_ROUTING_ENABLED", True)
        monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "test-key")
        monkeypatch.setattr(
            settings,
            "OPENROUTER_TIER_MAPPING",
            {
                "simple": "deepseek/deepseek-chat",
                "balanced": "anthropic/claude-sonnet-4.6",
                "complex": "anthropic/claude-sonnet-4.6",
            },
        )

        worker = _Worker()
        route = worker._build_legacy_openrouter_route()
        assert route is not None
        openrouter = route.router.registry.providers["openrouter"]
        openrouter.validate_slugs_on_startup = False

        mock_http_response = MagicMock()
        mock_http_response.status_code = 200
        mock_http_response.json.return_value = {
            "choices": [
                {
                    "message": {"content": "OpenRouter answer"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_http_response)
        openrouter.client = mock_client
        openrouter._config_loaded = True

        tier_select_calls: list[str | None] = []
        original_select = openrouter._select_model_from_tier

        def spy_select(tier: str | None) -> str:
            tier_select_calls.append(tier)
            return original_select(tier)

        openrouter._select_model_from_tier = spy_select

        reserved: list[tuple[int, Decimal]] = []
        settled_known: list[tuple[int, Decimal]] = []

        class _RecordingJournal:
            async def reserve(
                self, call_id: str, *, tokens: int, cost_usd: Decimal, **_kwargs: Any
            ) -> None:
                del call_id
                reserved.append((tokens, cost_usd))

            async def mark_may_have_sent(self, call_id: str, **_kwargs: Any) -> None:
                del call_id

            async def settle_known(
                self, call_id: str, *, tokens: int, cost_usd: Decimal, **_kwargs: Any
            ) -> bool:
                del call_id
                settled_known.append((tokens, cost_usd))
                return True

            async def settle_unknown(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

            async def release_unsent(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

        prompt = "Summarize."
        task = AgentTask(
            id="t-openrouter-governed",
            agent_type="test_budget",
            input_data={"query": "q", "complexity_score": complexity_score},
            context={
                MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                    ledger=BudgetLedger(_budget(cost="1")),
                    journal=_RecordingJournal(),
                )
            },
        )
        content, _confidence = await worker._generate_with_routing(prompt, task)

        assert content == "OpenRouter answer"
        assert len(tier_select_calls) == 1
        post = mock_client.post.await_args
        dispatched_payload = json.loads(
            await httpx.Request("POST", *post.args, **post.kwargs).aread()
        )
        assert dispatched_payload["model"] == expected_slug

        pricing = MODEL_PRICING[expected_slug]
        prompt_tokens = len(prompt.encode("utf-8"))
        expected_reserved_cost = (
            Decimal(prompt_tokens) * pricing.input_usd_per_token
            + Decimal(2000) * pricing.output_usd_per_token
        )
        assert reserved == [(prompt_tokens + 2000, expected_reserved_cost)]
        assert len(settled_known) == 1
        assert settled_known[0][0] == 30
        expected_actual = (
            Decimal(10) * pricing.input_usd_per_token
            + Decimal(20) * pricing.output_usd_per_token
        )
        assert float(settled_known[0][1]) == pytest.approx(float(expected_actual))

    async def test_governed_legacy_openrouter_refuses_unpriced_tier_slug_before_dispatch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.core.config import settings
        from src.services.model_invocation import (
            MODEL_INVOCATION_CONTEXT_KEY,
            MODEL_PRICING,
            ModelInvocationContext,
        )

        unpriced_slug = "unpriced/custom-slug"
        assert unpriced_slug not in MODEL_PRICING
        monkeypatch.setattr(settings, "MULTI_PROVIDER_ROUTING_ENABLED", True)
        monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "test-key")
        monkeypatch.setattr(
            settings,
            "OPENROUTER_TIER_MAPPING",
            {
                "simple": unpriced_slug,
                "balanced": "anthropic/claude-sonnet-4.6",
                "complex": "anthropic/claude-sonnet-4.6",
            },
        )

        worker = _Worker()
        route = worker._build_legacy_openrouter_route()
        assert route is not None
        openrouter = route.router.registry.providers["openrouter"]
        openrouter.validate_slugs_on_startup = False
        mock_client = AsyncMock()
        mock_client.post = AsyncMock()
        openrouter.client = mock_client
        openrouter._config_loaded = True

        reserved: list[str] = []

        class _RecordingJournal:
            async def reserve(self, call_id: str, **_kwargs: Any) -> None:
                reserved.append(call_id)

            async def mark_may_have_sent(self, call_id: str, **_kwargs: Any) -> None:
                del call_id

            async def settle_known(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

            async def settle_unknown(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

            async def release_unsent(self, call_id: str, **_kwargs: Any) -> bool:
                del call_id
                return True

        task = AgentTask(
            id="t-openrouter-unpriced",
            agent_type="test_budget",
            input_data={"query": "q", "complexity_score": 0.2},
            context={
                MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                    ledger=BudgetLedger(_budget(cost="10")),
                    journal=_RecordingJournal(),
                )
            },
        )
        with pytest.raises(BudgetExceededError) as caught:
            await worker._generate_with_routing("Summarize.", task)

        assert caught.value.dimension is BudgetDimension.COST
        assert unpriced_slug in str(caught.value)
        assert reserved == []
        mock_client.post.assert_not_called()

    @pytest.mark.parametrize(
        ("prompt_tokens", "completion_tokens", "total_tokens", "content", "expected"),
        [
            (60, 40, None, "answer text", (60, 40, 100)),
            (100, 0, None, "", (100, 0, 100)),
            (60, None, None, "answer text", None),
            (None, 40, None, "answer text", None),
            (None, None, 100, "answer text", None),
            (60, 40, 99, "answer text", None),
            (60, 40, 101, "answer text", None),
            (60, 40, "100", "answer text", None),
            (60, 40, True, "answer text", None),
            (0, 0, None, "", None),
            (100, 0, None, "answer text", None),
        ],
    )
    def test_resolve_reported_usage_derives_absent_total_and_rejects_invalid(
        self,
        prompt_tokens: object,
        completion_tokens: object,
        total_tokens: object,
        content: str,
        expected: tuple[int, int, int] | None,
    ) -> None:
        from src.ai_brain.providers.base_provider import resolve_reported_usage

        assert (
            resolve_reported_usage(
                prompt_tokens, completion_tokens, total_tokens, content=content
            )
            == expected
        )

    @pytest.mark.parametrize(
        ("provider_name", "model_name"),
        [
            ("deepseek", "deepseek-v3"),
            ("openrouter", "deepseek/deepseek-chat"),
        ],
    )
    async def test_missing_total_tokens_settles_known_and_admits_second_reservation(
        self,
        tmp_path: Any,
        provider_name: str,
        model_name: str,
    ) -> None:
        import uuid

        from sqlalchemy import select
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
        from src.ai_brain.providers.model_router import ModelRouter
        from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
        from src.models.db.base import Base
        from src.models.db.model_call_reservation import ModelCallReservation
        from src.repositories.model_call_reservation_repository import (
            ModelCallReservationRepository,
            OwnerBudget,
        )
        from src.services.model_invocation import (
            MODEL_INVOCATION_CONTEXT_KEY,
            MODEL_PRICING,
            ModelInvocationContext,
        )

        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path}/{provider_name}_no_total.db"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            factory = async_sessionmaker(engine, expire_on_commit=False)

            class _LiveOwner:
                kind = "research_run"
                owner_id = f"run-{uuid.uuid4()}"

                async def lock(
                    self, session: AsyncSession, organization_id: uuid.UUID
                ) -> OwnerBudget:
                    del session, organization_id
                    return OwnerBudget(
                        max_tokens=100_000,
                        max_cost_usd=Decimal("1"),
                        fencing_token=1,
                        live=True,
                    )

            journal = ModelCallReservationRepository(
                factory,
                organization_id=uuid.uuid4(),
                owner=_LiveOwner(),
                daily_limit_usd=Decimal("100"),
            )
            ledger = BudgetLedger(_budget(cost="1"))

            provider: Any
            if provider_name == "deepseek":
                provider = DeepSeekProvider({"api_key": "k"})
            else:
                provider = OpenRouterProvider(
                    {"api_key": "k", "validate_slugs_on_startup": False}
                )
            provider._config_loaded = True
            provider.supported_models = [model_name]

            mock_http_response = MagicMock()
            mock_http_response.status_code = 200
            mock_http_response.raise_for_status = MagicMock()
            mock_http_response.json.return_value = {
                "choices": [
                    {
                        "message": {"content": "answer text"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 60,
                    "completion_tokens": 40,
                },
            }
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_http_response)
            provider.client = mock_client

            router = ModelRouter({"providers": {}, "enable_fallback": False})
            router.registry.providers[provider_name] = provider

            task = AgentTask(
                id=f"t-{provider_name}-no-total",
                agent_type="test_budget",
                input_data={"query": "q"},
                context={
                    MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                        ledger=ledger,
                        journal=journal,
                        fencing_token=1,
                    )
                },
            )
            decision = {
                "primary_model": {"provider": provider_name, "name": model_name}
            }
            pricing = MODEL_PRICING[model_name]
            expected_call_cost = (
                Decimal(60) * pricing.input_usd_per_token
                + Decimal(40) * pricing.output_usd_per_token
            )

            first = await _Worker()._metered_route_and_generate(
                SimpleNamespace(router=router),
                ModelRequest(prompt="Summarize.", max_tokens=500),
                task,
                decision,
            )
            assert first.success is True
            assert first.total_tokens == 100
            assert first.usage_estimated is False
            assert ledger.unknown_usage_calls == 0

            # Second reservation for the same owner must be admitted.
            second = await _Worker()._metered_route_and_generate(
                SimpleNamespace(router=router),
                ModelRequest(prompt="Continue.", max_tokens=500),
                task,
                decision,
            )
            assert second.success is True

            async with factory() as session:
                rows = (
                    (await session.execute(select(ModelCallReservation)))
                    .scalars()
                    .all()
                )
            assert len(rows) == 2
            for row in rows:
                assert row.settlement_state == "settled_known"
                assert row.actual_tokens == 100
                assert float(Decimal(str(row.actual_cost_usd))) == pytest.approx(
                    float(expected_call_cost)
                )
            totals = await journal.totals()
            assert totals.uncertain_cost_usd == Decimal(0)
            assert totals.known_tokens == 200
        finally:
            await engine.dispose()

    async def test_production_selection_rules_prefer_enabled_priced_capable_models(
        self,
    ) -> None:
        from src.ai_brain.config.model_config_manager import ModelConfigManager
        from src.services.model_invocation import MODEL_PRICING

        manager = ModelConfigManager({"environment": "production"})
        try:
            snapshot = await manager.reload_configuration()
        finally:
            await manager.close()

        enabled_providers = snapshot.config.get_enabled_providers()
        enabled_models = {
            model_id: spec
            for model_id, spec in snapshot.config.get_enabled_models().items()
            if spec.provider in enabled_providers
        }
        raw = snapshot.config.model_dump()
        selection_rules = raw["selection_rules"]
        multimodal_pref = selection_rules["domain_preferences"]["multimodal"]
        assert multimodal_pref["preferred_models"]
        assert "gemini-pro-vision" not in multimodal_pref["preferred_models"]
        assert "gemini-2.5-flash" in multimodal_pref["preferred_models"]

        rule_entries: list[tuple[str, dict[str, Any]]] = [
            (name, rule)
            for name, rule in selection_rules.items()
            if isinstance(rule, dict) and "preferred_models" in rule
        ]
        rule_entries.extend(
            (f"domain_preferences.{domain}", rule)
            for domain, rule in selection_rules["domain_preferences"].items()
        )
        for rule_name, rule in rule_entries:
            required_caps = set(rule.get("required_capabilities", []))
            for model_id in rule["preferred_models"]:
                assert model_id in enabled_models, (
                    f"production {rule_name} prefers disabled/unroutable model {model_id!r}"
                )
                assert model_id in MODEL_PRICING, (
                    f"production {rule_name} prefers unpriced model {model_id!r}"
                )
                model_caps = {
                    cap.value if hasattr(cap, "value") else str(cap)
                    for cap in enabled_models[model_id].capabilities
                }
                assert required_caps <= model_caps, (
                    f"production {rule_name} model {model_id!r} lacks {required_caps - model_caps}"
                )

    async def test_model_router_selects_enabled_priced_multimodal_model_or_fails_explicitly(
        self,
        tmp_path: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import shutil

        from src.ai_brain.config.model_config_manager import (
            DEFAULT_MODEL_CONFIG_DIR,
            ModelConfigManager,
        )
        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
        from src.ai_brain.providers.gemini_provider import GeminiProvider
        from src.ai_brain.providers.model_router import ModelRouter
        from src.services import gemini_service as gemini_service_module
        from src.services.gemini_service import GeminiResult
        from src.services.model_invocation import MODEL_PRICING

        monkeypatch.setattr(
            gemini_service_module, "ChatGoogleGenerativeAI", lambda **_k: None
        )
        dispatched_models: list[str] = []

        async def fake_generate(
            _self: Any,
            _prompt: str,
            *,
            record_metrics: bool = True,
            options: Any = None,
        ) -> GeminiResult:
            del record_metrics
            dispatched_models.append(options.model_name if options else "")
            return GeminiResult("image description", "STOP", 20, 10, 30)

        monkeypatch.setattr(
            gemini_service_module.GeminiService,
            "generate_content_result",
            fake_generate,
        )

        # Case 1: production catalog + Gemini available selects gemini-2.5-flash.
        prod_manager = ModelConfigManager({"environment": "production"})
        await prod_manager.initialize()
        try:
            gemini = GeminiProvider({"api_key": "k"})
            gemini.model_config_manager = prod_manager
            deepseek = DeepSeekProvider({"api_key": "k"})
            deepseek.model_config_manager = prod_manager

            router = ModelRouter({"providers": {}, "enable_fallback": False})
            router.registry.providers["deepseek"] = deepseek
            router.registry.providers["gemini"] = gemini

            for complexity in (0.5, 0.9):
                dispatched_models.clear()
                response = await router.route_and_generate(
                    ModelRequest(
                        prompt="Describe this chart.",
                        domain="multimodal",
                        complexity_score=complexity,
                    )
                )
                assert response.success is True, response.error_message
                assert response.provider == "gemini"
                assert response.model_name == "gemini-2.5-flash"
                assert response.model_name in MODEL_PRICING
                assert dispatched_models == ["gemini-2.5-flash"]
        finally:
            await prod_manager.close()

        # Case 2: only non-multimodal provider available returns explicit unsupported route.
        ds_only_router = ModelRouter({"providers": {}, "enable_fallback": False})
        ds_provider = DeepSeekProvider({"api_key": "k"})
        ds_provider.generate = AsyncMock(side_effect=AssertionError("must not call"))  # type: ignore[method-assign]
        ds_only_router.registry.providers["deepseek"] = ds_provider
        unsupported = await ds_only_router.route_and_generate(
            ModelRequest(prompt="Describe this chart.", domain="multimodal")
        )
        assert unsupported.success is False
        assert unsupported.provider == "router"
        assert unsupported.error_type == "unsupported_route"
        ds_provider.generate.assert_not_called()

        # Case 3: Gemini registered, but no enabled priced multimodal model exists.
        catalog_dir = tmp_path / "models_no_mm"
        shutil.copytree(DEFAULT_MODEL_CONFIG_DIR, catalog_dir)
        prod_yaml = catalog_dir / "production.yaml"
        prod_yaml.write_text(
            prod_yaml.read_text(encoding="utf-8").replace(
                "  gemini-2.5-flash:\n    enabled: true",
                "  gemini-2.5-flash:\n    enabled: false",
            ),
            encoding="utf-8",
        )
        no_mm_manager = ModelConfigManager(
            {"config_dir": str(catalog_dir), "environment": "production"}
        )
        await no_mm_manager.initialize()
        try:
            disabled_gemini = GeminiProvider({"api_key": "k"})
            disabled_gemini.model_config_manager = no_mm_manager
            disabled_gemini.generate = AsyncMock(  # type: ignore[method-assign]
                side_effect=AssertionError("must not call")
            )
            no_mm_router = ModelRouter({"providers": {}, "enable_fallback": False})
            no_mm_router.registry.providers["gemini"] = disabled_gemini
            no_mm_response = await no_mm_router.route_and_generate(
                ModelRequest(prompt="Describe this chart.", domain="multimodal")
            )
            assert no_mm_response.success is False
            assert no_mm_response.provider == "router"
            assert no_mm_response.error_type == "unsupported_route"
            disabled_gemini.generate.assert_not_called()
        finally:
            await no_mm_manager.close()

        # Case 4: legacy GeminiProvider (no ModelConfigManager) still picks gemini-2.5-flash.
        legacy_router = ModelRouter({"providers": {}, "enable_fallback": False})
        legacy_router.registry.providers["gemini"] = GeminiProvider({"api_key": "k"})
        dispatched_models.clear()
        legacy_response = await legacy_router.route_and_generate(
            ModelRequest(prompt="Describe this chart.", domain="multimodal")
        )
        assert legacy_response.success is True, legacy_response.error_message
        assert legacy_response.model_name == "gemini-2.5-flash"
        assert dispatched_models == ["gemini-2.5-flash"]

    async def test_openrouter_only_multimodal_routes_to_priced_sonnet_slug(
        self,
    ) -> None:
        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.model_router import ModelRouter
        from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
        from src.services.model_invocation import MODEL_PRICING

        openrouter = OpenRouterProvider(
            {"api_key": "k", "validate_slugs_on_startup": False}
        )
        openrouter._config_loaded = True
        openrouter.supported_capabilities = (
            openrouter._get_supported_capabilities_legacy()
        )
        openrouter.supported_models = openrouter._get_supported_models_legacy()

        mock_http_response = MagicMock()
        mock_http_response.status_code = 200
        mock_http_response.raise_for_status = MagicMock()
        mock_http_response.json.return_value = {
            "choices": [
                {
                    "message": {"content": "chart description"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
            },
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_http_response)
        openrouter.client = mock_client

        router = ModelRouter({"providers": {}, "enable_fallback": False})
        router.registry.providers["openrouter"] = openrouter

        for complexity in (0.5, 0.9):
            mock_client.post.reset_mock()
            response = await router.route_and_generate(
                ModelRequest(
                    prompt="Describe this chart.",
                    domain="multimodal",
                    complexity_score=complexity,
                )
            )
            assert response.success is True, response.error_message
            assert response.provider == "openrouter"
            assert response.model_name == "anthropic/claude-sonnet-4.6"
            assert response.model_name in MODEL_PRICING
            post = mock_client.post.await_args
            dispatched_payload = json.loads(
                await httpx.Request("POST", *post.args, **post.kwargs).aread()
            )
            assert dispatched_payload["model"] == "anthropic/claude-sonnet-4.6"

        # Explicit model capabilities lacking multimodal must still be rejected.
        restricted = OpenRouterProvider(
            {"api_key": "k", "validate_slugs_on_startup": False}
        )
        restricted._legacy_model_specs["anthropic/claude-sonnet-4.6"][
            "capabilities"
        ] = ["text_generation", "chat"]
        restricted_client = AsyncMock()
        restricted.client = restricted_client
        restricted_router = ModelRouter({"providers": {}, "enable_fallback": False})
        restricted_router.registry.providers["openrouter"] = restricted
        rejected = await restricted_router.route_and_generate(
            ModelRequest(prompt="Describe this chart.", domain="multimodal")
        )
        assert rejected.success is False
        assert rejected.error_type == "unsupported_route"
        restricted_client.post.assert_not_called()

        # Unpriced OpenRouter tier slug must still be rejected.
        unpriced = OpenRouterProvider(
            {
                "api_key": "k",
                "validate_slugs_on_startup": False,
                "tier_mapping": {"balanced": "unpriced/custom-vision"},
            }
        )
        unpriced_client = AsyncMock()
        unpriced.client = unpriced_client
        unpriced_router = ModelRouter({"providers": {}, "enable_fallback": False})
        unpriced_router.registry.providers["openrouter"] = unpriced
        unpriced_resp = await unpriced_router.route_and_generate(
            ModelRequest(prompt="Describe this chart.", domain="multimodal")
        )
        assert unpriced_resp.success is False
        assert unpriced_resp.error_type == "unsupported_route"
        unpriced_client.post.assert_not_called()

    async def test_multimodal_failed_primary_falls_back_to_second_capable_route(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.gemini_provider import GeminiProvider
        from src.ai_brain.providers.model_router import ModelRouter
        from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
        from src.services import gemini_service as gemini_service_module

        monkeypatch.setattr(
            gemini_service_module, "ChatGoogleGenerativeAI", lambda **_k: None
        )

        async def fail_gemini(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("gemini outage")

        monkeypatch.setattr(
            gemini_service_module.GeminiService,
            "generate_content_result",
            fail_gemini,
        )

        gemini = GeminiProvider({"api_key": "k"})
        openrouter = OpenRouterProvider(
            {"api_key": "k", "validate_slugs_on_startup": False}
        )
        openrouter._config_loaded = True
        openrouter.supported_capabilities = (
            openrouter._get_supported_capabilities_legacy()
        )
        openrouter.supported_models = openrouter._get_supported_models_legacy()

        mock_http_response = MagicMock()
        mock_http_response.status_code = 200
        mock_http_response.raise_for_status = MagicMock()
        mock_http_response.json.return_value = {
            "choices": [
                {
                    "message": {"content": "fallback multimodal answer"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
            },
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_http_response)
        openrouter.client = mock_client

        router = ModelRouter({"providers": {}, "enable_fallback": True})
        router.registry.providers["gemini"] = gemini
        router.registry.providers["openrouter"] = openrouter

        response = await router.route_and_generate(
            ModelRequest(prompt="Describe this chart.", domain="multimodal")
        )
        assert response.success is True, response.error_message
        assert response.provider == "openrouter"
        assert response.model_name == "anthropic/claude-sonnet-4.6"
        assert response.content == "fallback multimodal answer"
        assert router.fallback_count == 1
        assert router.success_count == 1

    async def test_default_route_failed_primary_falls_back_without_attribute_error(
        self,
    ) -> None:
        from src.ai_brain.providers.base_provider import ModelRequest, ModelResponse
        from src.ai_brain.providers.model_router import ModelRouter

        primary = MagicMock()
        primary.generate = AsyncMock(
            return_value=ModelResponse(
                request_id="req-1",
                provider="deepseek",
                success=False,
                error_message="primary failed",
                error_type="generation_error",
            )
        )
        fallback = MagicMock()
        fallback.generate = AsyncMock(
            return_value=ModelResponse(
                request_id="req-1",
                provider="openrouter",
                model_name="anthropic/claude-sonnet-4.6",
                content="fallback ok",
                success=True,
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            )
        )

        router = ModelRouter({"providers": {}, "enable_fallback": True})
        router.registry.providers["deepseek"] = primary
        router.registry.providers["openrouter"] = fallback

        response = await router.route_and_generate(
            ModelRequest(prompt="Analyze this.", complexity_score=0.9)
        )
        assert response.success is True
        assert response.provider == "openrouter"
        assert response.content == "fallback ok"
        assert router.fallback_count == 1
        assert router.success_count == 1

    @pytest.mark.parametrize(
        ("provider_name", "model_name"),
        [
            ("openrouter", "deepseek/deepseek-chat"),
            ("deepseek", "deepseek-v3"),
        ],
    )
    async def test_null_tool_only_response_fails_router_and_allows_fallback(
        self,
        provider_name: str,
        model_name: str,
    ) -> None:
        from src.ai_brain.providers.base_provider import ModelRequest, ModelResponse
        from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
        from src.ai_brain.providers.model_router import ModelRouter
        from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
        from src.services.model_invocation import MODEL_PRICING

        def _make_provider() -> Any:
            if provider_name == "deepseek":
                prov: Any = DeepSeekProvider({"api_key": "k"})
            else:
                prov = OpenRouterProvider(
                    {"api_key": "k", "validate_slugs_on_startup": False}
                )
            prov._config_loaded = True
            prov.supported_models = [model_name]
            tool_only_http = MagicMock()
            tool_only_http.status_code = 200
            tool_only_http.raise_for_status = MagicMock()
            tool_only_http.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 60,
                    "completion_tokens": 40,
                    "total_tokens": 100,
                },
            }
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=tool_only_http)
            prov.client = mock_client
            return prov

        pricing = MODEL_PRICING[model_name]
        expected_cost = float(
            Decimal(60) * pricing.input_usd_per_token
            + Decimal(40) * pricing.output_usd_per_token
        )

        # Without fallback: router reports failure, does not count success, keeps billed usage.
        no_fb_router = ModelRouter({"providers": {}, "enable_fallback": False})
        no_fb_router.registry.providers[provider_name] = _make_provider()
        no_fb_response = await no_fb_router.route_and_generate(
            ModelRequest(prompt="Search papers.", max_tokens=500),
            routing_decision={
                "primary_model": {"provider": provider_name, "name": model_name},
                "fallback_models": [],
            },
        )
        assert no_fb_response.success is False
        assert no_fb_router.success_count == 0
        assert no_fb_response.total_tokens == 100
        assert no_fb_response.usage_estimated is False
        assert no_fb_response.cost_estimate == pytest.approx(expected_cost)

        # With fallback: router takes the fallback and succeeds.
        fb_provider = MagicMock()
        fb_provider.generate = AsyncMock(
            return_value=ModelResponse(
                request_id="req-fb",
                provider="fallback",
                model_name="fallback-model",
                content="fallback text answer",
                success=True,
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
            )
        )
        fb_router = ModelRouter({"providers": {}, "enable_fallback": True})
        fb_router.registry.providers[provider_name] = _make_provider()
        fb_router.registry.providers["fallback"] = fb_provider
        fb_response = await fb_router.route_and_generate(
            ModelRequest(prompt="Search papers.", max_tokens=500),
            routing_decision={
                "primary_model": {"provider": provider_name, "name": model_name},
                "fallback_models": [
                    SimpleNamespace(provider="fallback", name="fallback-model")
                ],
            },
        )
        assert fb_response.success is True
        assert fb_response.provider == "fallback"
        assert fb_response.content == "fallback text answer"
        assert fb_router.fallback_count == 1
        assert fb_router.success_count == 1

    async def test_openrouter_stream_does_not_yield_empty_text_for_null_tool_only_response(
        self,
    ) -> None:
        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.model_router import ModelRouter
        from src.ai_brain.providers.openrouter_provider import OpenRouterProvider

        openrouter = OpenRouterProvider(
            {"api_key": "k", "validate_slugs_on_startup": False}
        )
        openrouter._config_loaded = True
        openrouter.supported_models = ["deepseek/deepseek-chat"]
        tool_only_http = MagicMock()
        tool_only_http.status_code = 200
        tool_only_http.raise_for_status = MagicMock()
        tool_only_http.json.return_value = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "search", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 60,
                "completion_tokens": 40,
                "total_tokens": 100,
            },
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=tool_only_http)
        openrouter.client = mock_client

        request = ModelRequest(prompt="Search papers.", max_tokens=500)
        direct_chunks = [
            chunk
            async for chunk in openrouter.stream(request, "deepseek/deepseek-chat")
        ]
        assert "" not in direct_chunks
        assert len(direct_chunks) == 1
        assert direct_chunks[0].startswith("Error: ")

        router = ModelRouter({"providers": {}, "enable_fallback": False})
        router.registry.providers["openrouter"] = openrouter
        routed_chunks = [
            chunk
            async for chunk in router.stream_response(
                request,
                {
                    "primary_model": {
                        "provider": "openrouter",
                        "name": "deepseek/deepseek-chat",
                    }
                },
            )
        ]
        assert "" not in routed_chunks
        assert len(routed_chunks) == 1
        assert routed_chunks[0].startswith("Error: ")

    @pytest.mark.parametrize(
        ("provider_name", "model_name"),
        [
            ("openrouter", "deepseek/deepseek-chat"),
            ("deepseek", "deepseek-v3"),
        ],
    )
    async def test_tool_only_null_content_response_settles_known_and_admits_next_call(
        self,
        tmp_path: Any,
        provider_name: str,
        model_name: str,
    ) -> None:
        import uuid

        from sqlalchemy import select
        from sqlalchemy.ext.asyncio import (
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )

        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
        from src.ai_brain.providers.model_router import ModelRouter
        from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
        from src.models.db.base import Base
        from src.models.db.model_call_reservation import ModelCallReservation
        from src.repositories.model_call_reservation_repository import (
            ModelCallReservationRepository,
            OwnerBudget,
        )
        from src.services.model_invocation import (
            MODEL_INVOCATION_CONTEXT_KEY,
            MODEL_PRICING,
            ModelInvocationContext,
            UsageCertainty,
        )

        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path}/{provider_name}_tool_null.db"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            factory = async_sessionmaker(engine, expire_on_commit=False)

            class _LiveOwner:
                kind = "research_run"
                owner_id = f"run-{uuid.uuid4()}"

                async def lock(
                    self, session: AsyncSession, organization_id: uuid.UUID
                ) -> OwnerBudget:
                    del session, organization_id
                    return OwnerBudget(
                        max_tokens=100_000,
                        max_cost_usd=Decimal("1"),
                        fencing_token=1,
                        live=True,
                    )

            journal = ModelCallReservationRepository(
                factory,
                organization_id=uuid.uuid4(),
                owner=_LiveOwner(),
                daily_limit_usd=Decimal("100"),
            )
            ledger = BudgetLedger(_budget(cost="1"))

            provider: Any
            if provider_name == "deepseek":
                provider = DeepSeekProvider({"api_key": "k"})
            else:
                provider = OpenRouterProvider(
                    {"api_key": "k", "validate_slugs_on_startup": False}
                )
            provider._config_loaded = True
            provider.supported_models = [model_name]

            tool_only_http = MagicMock()
            tool_only_http.status_code = 200
            tool_only_http.raise_for_status = MagicMock()
            tool_only_http.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 60,
                    "completion_tokens": 40,
                    "total_tokens": 100,
                },
            }
            followup_http = MagicMock()
            followup_http.status_code = 200
            followup_http.raise_for_status = MagicMock()
            followup_http.json.return_value = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "final answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 60,
                    "completion_tokens": 40,
                    "total_tokens": 100,
                },
            }
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(side_effect=[tool_only_http, followup_http])
            provider.client = mock_client

            router = ModelRouter({"providers": {}, "enable_fallback": False})
            router.registry.providers[provider_name] = provider

            task = AgentTask(
                id=f"t-{provider_name}-tool-null",
                agent_type="test_budget",
                input_data={"query": "q"},
                context={
                    MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                        ledger=ledger,
                        journal=journal,
                        fencing_token=1,
                    )
                },
            )
            decision = {
                "primary_model": {"provider": provider_name, "name": model_name}
            }
            pricing = MODEL_PRICING[model_name]
            expected_call_cost = (
                Decimal(60) * pricing.input_usd_per_token
                + Decimal(40) * pricing.output_usd_per_token
            )

            first_result = await _Worker()._route_call(
                SimpleNamespace(router=router),
                ModelRequest(prompt="Search papers.", max_tokens=500),
                task,
                decision,
            )
            # Tool-only result is not a usable text answer, yet settles its reported charge.
            assert first_result.succeeded is False
            assert first_result.response.success is False
            assert router.success_count == 0
            assert first_result.usage_certainty is UsageCertainty.REPORTED
            assert first_result.total_tokens == 100
            assert ledger.unknown_usage_calls == 0

            # Follow-up reservation for the same owner is admitted.
            second_result = await _Worker()._route_call(
                SimpleNamespace(router=router),
                ModelRequest(prompt="Summarize.", max_tokens=500),
                task,
                decision,
            )
            assert second_result.succeeded is True
            assert second_result.content == "final answer"
            assert router.success_count == 1

            async with factory() as session:
                rows = (
                    (await session.execute(select(ModelCallReservation)))
                    .scalars()
                    .all()
                )
            assert len(rows) == 2
            for row in rows:
                assert row.settlement_state == "settled_known"
                assert row.actual_tokens == 100
                assert float(Decimal(str(row.actual_cost_usd))) == pytest.approx(
                    float(expected_call_cost)
                )
            totals = await journal.totals()
            assert totals.uncertain_cost_usd == Decimal(0)
            assert totals.known_tokens == 200
        finally:
            await engine.dispose()

    def test_provider_confidence_helpers_accept_null_content(self) -> None:
        from src.ai_brain.providers.base_provider import ModelRequest
        from src.ai_brain.providers.deepseek_provider import DeepSeekProvider
        from src.ai_brain.providers.openrouter_provider import OpenRouterProvider

        req = ModelRequest(prompt="test", max_tokens=100)
        or_conf = OpenRouterProvider({"api_key": "k"})._estimate_confidence(None, req)
        ds_conf = DeepSeekProvider({"api_key": "k"})._calculate_confidence_score(
            None, "tool_calls", req, {}
        )
        assert 0.0 <= or_conf <= 1.0
        assert 0.0 <= ds_conf <= 1.0

    async def test_retries_draw_on_the_same_budget(self) -> None:
        ledger = BudgetLedger(_budget(tokens=3000))
        route = _route([_response(1000), _response(1000)])
        request = SimpleNamespace(prompt="p", max_tokens=1000)
        worker, task = _Worker(), _task(ledger)
        await worker._metered_route_and_generate(
            route, request, task, _FIXTURE_DECISION
        )
        with pytest.raises(BudgetExceededError):
            # 1000 spent + a retry reserving 2002 > 3000
            retry = SimpleNamespace(prompt="p", max_tokens=2000)
            await worker._metered_route_and_generate(
                route, retry, task, _FIXTURE_DECISION
            )
        assert route.router.route_and_generate.await_count == 1
        assert ledger.tokens_used == 1000

    async def test_response_without_usage_is_charged_the_reservation(self) -> None:
        ledger = BudgetLedger(_budget())
        route = _route([_response(0)])
        request = SimpleNamespace(prompt="p", max_tokens=1000)
        await _Worker()._metered_route_and_generate(
            route, request, _task(ledger), _FIXTURE_DECISION
        )
        assert ledger.tokens_used >= 1000
        assert ledger.unknown_usage_calls == 1

    async def test_failed_response_is_unknown_usage_not_zero(self) -> None:
        # A router turns a timeout or parse failure after a billed generation
        # into a failed response, so failure does not prove nothing was spent.
        ledger = BudgetLedger(_budget())
        route = _route([_response(0, success=False)])
        request = SimpleNamespace(prompt="p", max_tokens=1000)
        await _Worker()._metered_route_and_generate(
            route, request, _task(ledger), _FIXTURE_DECISION
        )
        assert ledger.tokens_used >= 1000
        assert ledger.unknown_usage_calls == 1

    async def test_provider_error_settles_the_reservation(self) -> None:
        ledger = BudgetLedger(_budget())
        route = _route([RuntimeError("boom")])
        request = SimpleNamespace(prompt="p", max_tokens=1000)
        with pytest.raises(RuntimeError):
            await _Worker()._metered_route_and_generate(
                route, request, _task(ledger), _FIXTURE_DECISION
            )
        assert ledger.tokens_used >= 1000

    async def test_budget_error_is_not_converted_to_provider_unavailable(
        self,
    ) -> None:
        from src.agents.llm_worker_base import _GenerationRoute

        ledger = BudgetLedger(_budget(tokens=10))
        worker = _Worker()
        task = AgentTask(
            id="t",
            agent_type="test_budget",
            input_data={"query": "q"},
            context={BUDGET_LEDGER_CONTEXT_KEY: ledger},
        )
        priced = _GenerationRoute(
            router=_route([_response(10)]).router,
            routing_decision=_FIXTURE_DECISION,
            fail_closed=True,
        )
        with (
            patch.object(worker, "_select_generation_route", return_value=priced),
            pytest.raises(BudgetExceededError) as caught,
        ):
            await worker._generate_with_routing("prompt", task)
        assert caught.value.dimension is BudgetDimension.TOKENS


class TestToolBoundary:
    async def test_invocation_beyond_ceiling_is_refused_before_the_tool_runs(
        self,
    ) -> None:
        registry = create_default_registry()
        ledger = BudgetLedger(_budget(tools=1))
        params = {"expression": "1+1"}
        await registry.execute("arithmetic", params, budget=ledger)
        with (
            patch.object(registry.boundary, "invoke", AsyncMock()) as invoke,
            pytest.raises(BudgetExceededError),
        ):
            await registry.execute("arithmetic", params, budget=ledger)
        invoke.assert_not_called()

    async def test_zero_tool_budget_refuses_every_call(self) -> None:
        registry = create_default_registry()
        with pytest.raises(BudgetExceededError):
            await registry.execute(
                "arithmetic",
                {"expression": "1+1"},
                budget=BudgetLedger(_budget(tools=0)),
            )

    async def test_budget_error_in_tool_follow_up_generation_propagates(self) -> None:
        registry = MagicMock()
        registry.execute = AsyncMock(
            return_value=SimpleNamespace(success=True, value=1, error=None)
        )
        worker = _Worker()
        call = SimpleNamespace(name="arithmetic", arguments={})
        with (
            patch.object(
                worker,
                "_generate_with_routing",
                AsyncMock(
                    side_effect=BudgetExceededError(
                        BudgetDimension.TOKENS, limit=1, used=1, requested=1
                    )
                ),
            ),
            pytest.raises(BudgetExceededError),
        ):
            await worker._execute_model_tool_call(
                _task(BudgetLedger(_budget())), "p", registry, call, None
            )

    async def test_worker_propagates_budget_error_instead_of_a_tool_failure(
        self,
    ) -> None:
        registry = MagicMock()
        registry.execute = AsyncMock(
            side_effect=BudgetExceededError(
                BudgetDimension.TOOL_INVOCATIONS, limit=0, used=0, requested=1
            )
        )
        call = SimpleNamespace(name="arithmetic", arguments={})
        with pytest.raises(BudgetExceededError):
            await _Worker()._execute_model_tool_call(
                _task(BudgetLedger(_budget(tools=0))), "p", registry, call, None
            )


class TestMCPToolPath:
    async def test_mcp_invocation_beyond_ceiling_is_refused_before_the_boundary(
        self,
    ) -> None:
        from src.agents.integrations.mcp_integration import (
            TOOL_ACADEMIC_SEARCH,
            MCPIntegration,
        )

        integration = MCPIntegration(
            mcp_client=MagicMock(),
            budget=BudgetLedger(_budget(tools=1)),
        )
        invoke = AsyncMock(return_value=MagicMock())
        with patch.object(integration.boundary, "invoke", invoke):
            await integration._invoke(
                TOOL_ACADEMIC_SEARCH,
                {},
                identity=None,
                input_trust=TrustClassification.APPLICATION,
            )
            with pytest.raises(BudgetExceededError):
                await integration._invoke(
                    TOOL_ACADEMIC_SEARCH,
                    {},
                    identity=None,
                    input_trust=TrustClassification.APPLICATION,
                )
        assert invoke.await_count == 1


def _executor(worker_executor: Any) -> ExecutionPlanTopologyExecutor:
    return ExecutionPlanTopologyExecutor(
        worker_executor=worker_executor, capability_checker=lambda _: True
    )


def _task_for_plan() -> AgentTask:
    return AgentTask(id="run", agent_type="execution_plan", input_data={})


class TestTopologyExecutor:
    def test_plan_that_cannot_fit_is_refused_before_dispatch(self) -> None:
        worker_executor = AsyncMock()
        plan = _with_budget(_plan(), _budget(tokens=1000))
        with pytest.raises(BudgetExceededError):
            _executor(worker_executor).admit(plan)
        worker_executor.assert_not_called()

    async def test_run_stops_before_the_call_that_would_exceed(self) -> None:
        workers = (
            WorkerAssignment(
                worker_id=name,
                worker_type="synthesis",
                objective=name,
                output_schema={},
                permission_scopes=(),
                tool_allowlist=(),
            )
            for name in ("first", "second")
        )
        plan = _with_budget(
            _plan(
                mode=CollaborationMode.HIERARCHICAL,
                workers=tuple(workers),
                edges=(
                    RoutingEdge(
                        source_node_id="root",
                        target_node_id="first",
                        relation="delegates",
                    ),
                    RoutingEdge(
                        source_node_id="first",
                        target_node_id="second",
                        relation="depends_on",
                    ),
                    RoutingEdge(
                        source_node_id="root",
                        target_node_id="second",
                        relation="delegates",
                    ),
                ),
            ),
            _budget(tokens=5000),
        )
        executed: list[str] = []

        async def worker_executor(
            worker: WorkerAssignment, task: AgentTask
        ) -> AgentResult:
            ledger = task.context[BUDGET_LEDGER_CONTEXT_KEY]
            reservation = ledger.reserve_call(3000)
            ledger.settle(reservation, _usage(3000))
            executed.append(str(worker.worker_id))
            return AgentResult(
                task_id=task.id,
                status="success",
                output={},
                confidence=1.0,
                execution_time=0.0,
            )

        with pytest.raises(BudgetExceededError):
            await _executor(worker_executor).execute(plan, _task_for_plan())
        assert executed == ["first"]

    async def test_no_worker_starts_once_the_ledger_is_exceeded(self) -> None:
        ledger = BudgetLedger(_budget(tokens=1000))
        with pytest.raises(BudgetExceededError):
            ledger.reserve_call(5000)
        worker_executor = AsyncMock()
        task = AgentTask(
            id="run",
            agent_type="execution_plan",
            input_data={},
            context={BUDGET_LEDGER_CONTEXT_KEY: ledger},
        )
        with pytest.raises(BudgetExceededError):
            await _executor(worker_executor).execute(_plan(), task)
        worker_executor.assert_not_called()

    async def test_overshoot_settled_by_a_successful_worker_fails_the_run(
        self,
    ) -> None:
        async def worker_executor(
            worker: WorkerAssignment, task: AgentTask
        ) -> AgentResult:
            ledger = task.context[BUDGET_LEDGER_CONTEXT_KEY]
            ledger.settle(ledger.reserve_call(10), _usage(10**7))
            return AgentResult(
                task_id=task.id,
                status="success",
                output={},
                confidence=1.0,
                execution_time=0.0,
            )

        one_worker = (
            WorkerAssignment(
                worker_id="only",
                worker_type="synthesis",
                objective="only",
                output_schema={},
                permission_scopes=(),
                tool_allowlist=(),
            ),
        )
        plan = _plan(
            mode=CollaborationMode.DIRECT, workers=one_worker, supervisor_id=None
        )
        with pytest.raises(BudgetExceededError):
            await _executor(worker_executor).execute(plan, _task_for_plan())

    async def test_worker_that_swallows_the_error_still_fails_the_run(self) -> None:
        plan = _plan()

        async def worker_executor(
            worker: WorkerAssignment, task: AgentTask
        ) -> AgentResult:
            ledger = task.context[BUDGET_LEDGER_CONTEXT_KEY]
            with contextlib.suppress(BudgetExceededError):
                ledger.reserve_call(10**9)
            return AgentResult(
                task_id=task.id,
                status="failed",
                output={},
                confidence=0.0,
                execution_time=0.0,
            )

        with pytest.raises(BudgetExceededError):
            await _executor(worker_executor).execute(plan, _task_for_plan())

    async def test_supplied_ledger_is_shared_not_replaced(self) -> None:
        ledger = BudgetLedger(_plan().routing_decision.budget)
        seen: list[Any] = []

        async def worker_executor(
            worker: WorkerAssignment, task: AgentTask
        ) -> AgentResult:
            seen.append(task.context[BUDGET_LEDGER_CONTEXT_KEY])
            return AgentResult(
                task_id=task.id,
                status="success",
                output={},
                confidence=1.0,
                execution_time=0.0,
            )

        task = AgentTask(
            id="run",
            agent_type="execution_plan",
            input_data={},
            context={BUDGET_LEDGER_CONTEXT_KEY: ledger},
        )
        await _executor(worker_executor).execute(_plan(), task)
        assert seen and all(item is ledger for item in seen)


def _service_with_bridge(bridge_effect: Any) -> DirectExecutionService:
    router = MagicMock()
    router.route = AsyncMock(
        return_value=_DecisionStub(_AllocStub(), _ComplexityAnalysisStub())
    )
    bridge = MagicMock()
    bridge.execute_execution_plan = AsyncMock(side_effect=bridge_effect)
    return DirectExecutionService(
        masr_router=router, supervisor_bridge=bridge, event_publisher=None
    )


class TestProviderFailureIsNotABudgetFailure:
    """A fail-closed provider error ends the run as that error, after one attempt."""

    async def test_plan_provider_failure_is_terminal_and_keeps_its_failure_code(
        self,
    ) -> None:
        from src.agents.llm_worker_base import (
            PlanProviderUnavailableError,
            _GenerationRoute,
        )

        failed = SimpleNamespace(
            success=False,
            content="",
            error_message="provider down",
            total_tokens=0,
            cost_estimate=0.0,
            finish_reason="error",
        )
        route = _route([failed, failed, failed])
        generation_route = _GenerationRoute(
            router=route.router,
            routing_decision=_FIXTURE_DECISION,
            fail_closed=True,
        )

        async def bridge(_plan: Any, task: AgentTask) -> Any:
            worker_task = AgentTask(
                id="w",
                agent_type="test_budget",
                input_data={"query": "q"},
                context=task.context,
            )
            with patch.object(
                _Worker, "_select_generation_route", return_value=generation_route
            ):
                await _Worker()._generate_with_routing("prompt", worker_task)

        service = _service_with_bridge(None)
        service.supervisor_bridge.execute_execution_plan = AsyncMock(side_effect=bridge)
        project = _make_project()
        status = ExecutionStatus(
            execution_id="exec-p", project_id=str(project.id), status="pending"
        )
        persisted: list[dict[str, Any]] = []

        async def record(_status: Any, **kwargs: Any) -> Any:
            persisted.append(kwargs)
            return MagicMock()

        retry = service._execute_research_workflow.retry
        with (
            patch.object(retry, "sleep", AsyncMock()),
            patch.object(service, "_persist_transition", side_effect=record),
            patch.object(service, "_record_attempt_failure", AsyncMock()),
            patch.object(service, "_settle_terminal_state"),
            pytest.raises(PlanProviderUnavailableError),
        ):
            await service._execute_research_workflow(
                project,
                status,
                {},
                routing_decision=_DecisionStub(_AllocStub(), _ComplexityAnalysisStub()),
                execution_plan=_plan(),
            )

        assert service.supervisor_bridge.execute_execution_plan.await_count == 1
        assert persisted[-1]["event_type"] == "run.failed"
        assert status.failure_code == "PLAN_PROVIDER_UNAVAILABLE"


class TestServiceTerminalState:
    async def test_budget_exceeded_is_terminal_persisted_and_not_retried(
        self,
    ) -> None:
        error = BudgetExceededError(
            BudgetDimension.TOKENS, limit=1000, used=900, requested=500
        )
        service = _service_with_bridge(error)
        project = _make_project()
        status = ExecutionStatus(
            execution_id="exec-b", project_id=str(project.id), status="pending"
        )
        persisted: list[dict[str, Any]] = []

        async def record(_status: Any, **kwargs: Any) -> Any:
            persisted.append(kwargs)
            return MagicMock()

        with (
            patch.object(service, "_persist_transition", side_effect=record),
            patch.object(service, "_settle_terminal_state"),
            pytest.raises(BudgetExceededError),
        ):
            await service._execute_research_workflow(
                project,
                status,
                {},
                routing_decision=_DecisionStub(_AllocStub(), _ComplexityAnalysisStub()),
                execution_plan=_plan(),
            )

        assert service.supervisor_bridge.execute_execution_plan.await_count == 1
        terminal = persisted[-1]
        assert terminal["run_target"] is RunStatus.FAILED
        assert terminal["event_type"] == "run.budget_exceeded"
        assert terminal["payload"]["dimension"] == "tokens"
        assert status.failure_code == "BUDGET_EXCEEDED"

    async def test_workflow_attempts_share_one_ledger(self) -> None:
        service = _service_with_bridge(RuntimeError("provider down"))
        project = _make_project()
        status = ExecutionStatus(
            execution_id="exec-r", project_id=str(project.id), status="pending"
        )
        contexts: list[Any] = []

        async def capture(_plan: Any, task: AgentTask) -> Any:
            contexts.append(task.context[BUDGET_LEDGER_CONTEXT_KEY])
            raise RuntimeError("provider down")

        service.supervisor_bridge.execute_execution_plan = capture
        for _ in range(2):
            with (
                patch.object(service, "_record_attempt_failure", AsyncMock()),
                patch.object(service, "_persist_transition", AsyncMock()),
                contextlib.suppress(RuntimeError),
            ):
                await service._execute_research_workflow.__wrapped__(
                    service,
                    project,
                    status,
                    {},
                    routing_decision=_DecisionStub(
                        _AllocStub(), _ComplexityAnalysisStub()
                    ),
                    execution_plan=_plan(),
                )
        assert len(contexts) == 2 and contexts[0] is contexts[1]
