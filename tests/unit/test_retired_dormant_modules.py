"""Guardrails confirming retired dormant modules and dead helpers stay removed."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.ai_brain.experimentation.statistical import enhanced_statistical_engine
from src.ai_brain.integration.masr_supervisor_bridge import SupervisorConfiguration
from src.api.services import direct_execution_service
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.masr_routing_service import MASRRoutingService

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_supervision_feedback_learner_is_retired() -> None:
    assert not (REPO_ROOT / "src" / "ai_brain" / "learning").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.ai_brain.learning.supervision_feedback")

    service = MASRRoutingService()
    assert not hasattr(service, "feedback_learner")


def test_unused_supervisor_configuration_manager_is_retired() -> None:
    assert not (
        REPO_ROOT / "src" / "ai_brain" / "config" / "supervisor_config.py"
    ).exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.ai_brain.config.supervisor_config")

    service = MASRRoutingService()
    assert not hasattr(service, "config_manager")
    # Live supervisor configuration model remains available.
    assert SupervisorConfiguration is not None


@pytest.mark.asyncio
async def test_statistical_engine_exposes_only_bandit_primitives() -> None:
    retired_symbols = (
        "FrequentistAnalyzer",
        "BayesianAnalyzer",
        "EnhancedStatisticalEngine",
        "PowerAnalysisResult",
        "StatisticalMethod",
        "StatisticalTestResult",
        "SCIPY_AVAILABLE",
        "STATSMODELS_AVAILABLE",
        "BAYESIAN_AVAILABLE",
        "MAB_AVAILABLE",
        "DEFAULT_MULTIPLE_COMPARISON_METHOD",
    )
    for symbol in retired_symbols:
        assert not hasattr(enhanced_statistical_engine, symbol), (
            f"Retired statistical symbol still exposed: {symbol}"
        )

    assert set(enhanced_statistical_engine.__all__) == {
        "BanditAlgorithm",
        "BanditResult",
        "MultiBanditOptimizer",
    }

    bandit = enhanced_statistical_engine.MultiBanditOptimizer({})
    await bandit.initialize_bandit(
        2, enhanced_statistical_engine.BanditAlgorithm.THOMPSON_SAMPLING
    )
    await bandit.update_bandit(0, 0.9)
    result = await bandit.select_arm()
    assert isinstance(result, enhanced_statistical_engine.BanditResult)
    assert result.selected_arm in (0, 1)


def test_direct_execution_service_retires_dead_attributes_and_temporal_shims() -> None:
    service = DirectExecutionService()
    for dead_attr in (
        "enable_retry",
        "max_retries",
        "default_timeout_seconds",
        "_fast_path_provider",
        "_fast_path_passes_quality",
        "max_domain_parallelism",
    ):
        assert not hasattr(service, dead_attr), (
            f"Dead DirectExecutionService attribute still present: {dead_attr}"
        )

    for legacy_shim in (
        "create_research_plan",
        "execute_agent_task",
        "aggregate_results",
    ):
        assert not hasattr(direct_execution_service, legacy_shim), (
            f"Dead Temporal migration shim still exported: {legacy_shim}"
        )
