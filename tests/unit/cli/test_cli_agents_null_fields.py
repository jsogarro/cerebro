"""Tests for CLI handling of null estimated_cost and null supervisor_allocations."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

from click.testing import CliRunner

from src.cli.main import cli


def _invoke_agents(args: list[str], *, post: dict[str, Any]) -> Any:
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.post.return_value = post
    with patch("src.cli.commands.agents.ResearchAPIClient", return_value=client):
        return CliRunner().invoke(cli, ["--no-color", "agents", *args])


def test_cli_agents_route_with_null_estimated_cost_prints_na_and_exits_zero() -> None:
    """Step 11 case 1: estimated_cost null + valid allocations -> prints n/a, exits 0."""
    result = _invoke_agents(
        ["route", "test query"],
        post={
            "selected_models": [{"model_id": "deepseek-v3"}],
            "estimated_cost": None,
            "strategy": "balanced",
            "supervisor_allocations": [{"supervisor_type": "research"}],
        },
    )

    assert result.exit_code == 0, result.output
    assert "n/a" in result.output
    assert "research" in result.output


def test_cli_agents_route_with_null_supervisor_allocations_prints_cost_and_exits_zero() -> (
    None
):
    """Step 11 case 2: numeric estimated_cost + supervisor_allocations null -> prints cost, exits 0."""
    result = _invoke_agents(
        ["route", "test query"],
        post={
            "selected_models": [{"model_id": "deepseek-v3"}],
            "estimated_cost": 1.2345,
            "strategy": "balanced",
            "supervisor_allocations": None,
        },
    )

    assert result.exit_code == 0, result.output
    assert "$1.2345" in result.output


def test_cli_agents_estimate_with_null_estimated_cost_prints_na_and_exits_zero() -> (
    None
):
    """Guard estimate command as well when estimated_cost and breakdown are null."""
    result = _invoke_agents(
        ["estimate", "test query"],
        post={
            "estimated_cost": None,
            "breakdown": None,
        },
    )

    assert result.exit_code == 0, result.output
    assert "$0.0000" not in result.output
    lines = result.output.splitlines()
    for label in ("Model Inference", "Agent Coordination", "Total Estimate"):
        matching = [line for line in lines if label in line]
        assert matching, f"missing row {label!r} in output:\n{result.output}"
        assert "n/a" in matching[0], f"expected n/a for {label!r}, got {matching[0]!r}"
