"""Verify the uncalled supervisor refinement chain is removed."""

from __future__ import annotations

import dataclasses
import importlib.util

import pytest

from src.agents.supervisors.base_supervisor import BaseSupervisor
from src.agents.supervisors.content_supervisor import ContentSupervisor
from src.ai_brain.integration.masr_supervisor_bridge import SupervisorConfiguration


@pytest.mark.parametrize(
    "method_name",
    [
        "coordinate_refinement_round",
        "broadcast_to_workers",
        "execute_workers_parallel",
        "_measure_worker_results_tokens",
    ],
)
def test_base_supervisor_has_no_refinement_chain_methods(method_name: str) -> None:
    assert not hasattr(BaseSupervisor, method_name)


def test_supervisor_instance_has_no_max_parallel_workers_attribute() -> None:
    default_supervisor = ContentSupervisor()
    configured_supervisor = ContentSupervisor(config={"max_parallel_workers": 3})

    assert not hasattr(default_supervisor, "max_parallel_workers")
    assert not hasattr(configured_supervisor, "max_parallel_workers")


def test_supervisor_configuration_has_no_max_parallel_workers_field() -> None:
    field_names = {f.name for f in dataclasses.fields(SupervisorConfiguration)}
    assert "max_parallel_workers" not in field_names


def test_refinement_prompts_module_is_removed() -> None:
    assert importlib.util.find_spec("src.agents.supervisors.refinement_prompts") is None
