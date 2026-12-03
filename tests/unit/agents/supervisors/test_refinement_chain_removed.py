"""Verify the uncalled supervisor refinement chain is removed."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util

import pytest

from src.agents.supervisors.analytics_supervisor import AnalyticsSupervisor
from src.agents.supervisors.base_supervisor import BaseSupervisor
from src.agents.supervisors.content_supervisor import ContentSupervisor
from src.agents.supervisors.finance_supervisor import FinanceSupervisor
from src.agents.supervisors.research_supervisor import ResearchSupervisor
from src.agents.supervisors.supervisor_factory import (
    SupervisorCapability,
    SupervisorFactory,
)
from src.ai_brain.integration.masr_supervisor_bridge import SupervisorConfiguration
from src.core import telemetry

CONCRETE_SUPERVISORS = (
    AnalyticsSupervisor,
    ContentSupervisor,
    FinanceSupervisor,
    ResearchSupervisor,
)


@pytest.mark.parametrize(
    "supervisor_cls",
    (BaseSupervisor, *CONCRETE_SUPERVISORS),
)
@pytest.mark.parametrize(
    "method_name",
    [
        "coordinate_refinement_round",
        "broadcast_to_workers",
        "execute_workers_parallel",
        "_measure_worker_results_tokens",
    ],
)
def test_supervisors_have_no_refinement_chain_methods(
    supervisor_cls: type[BaseSupervisor], method_name: str
) -> None:
    assert not hasattr(supervisor_cls, method_name)


@pytest.mark.parametrize("supervisor_cls", CONCRETE_SUPERVISORS)
def test_supervisor_instance_has_no_max_parallel_workers_attribute(
    supervisor_cls: type[BaseSupervisor],
) -> None:
    default_supervisor = supervisor_cls()
    configured_supervisor = supervisor_cls(config={"max_parallel_workers": 3})

    assert not hasattr(default_supervisor, "max_parallel_workers")
    assert not hasattr(configured_supervisor, "max_parallel_workers")


def test_supervisor_configuration_has_no_max_parallel_workers_field() -> None:
    field_names = {f.name for f in dataclasses.fields(SupervisorConfiguration)}
    assert "max_parallel_workers" not in field_names

    with pytest.raises(TypeError, match="max_parallel_workers"):
        SupervisorConfiguration(
            supervisor_type="content",
            domain="content",
            worker_allocation=[],
            quality_threshold=0.85,
            max_refinement_rounds=1,
            timeout_seconds=60,
            max_parallel_workers=2,  # type: ignore[call-arg]
        )


def test_refinement_prompts_module_is_removed() -> None:
    assert importlib.util.find_spec("src.agents.supervisors.refinement_prompts") is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.agents.supervisors.refinement_prompts")


@pytest.mark.parametrize("attr_name", ["count_tokens_capped", "_MAX_MEASURE_CHARS"])
def test_telemetry_has_no_orphaned_capped_counter(attr_name: str) -> None:
    assert not hasattr(telemetry, attr_name)


def test_content_supervisor_spec_does_not_advertise_parallel_coordination() -> None:
    spec = SupervisorFactory().get_supervisor_spec("content")
    assert spec is not None
    assert SupervisorCapability.PARALLEL_COORDINATION not in spec.capabilities
    assert SupervisorCapability.SEQUENTIAL_COORDINATION in spec.capabilities
