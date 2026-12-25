"""Tests for honest TalkHier analytics in both empty and populated branches."""

from __future__ import annotations

import json

import pytest

from src.api.services.talkhier_session_manager import TalkHierSessionManager
from src.models.talkhier_api_models import AnalyticsResponse, ProtocolType


@pytest.mark.asyncio
async def test_talkhier_analytics_empty_and_populated_return_honest_values() -> None:
    """Row 16: timeout_rate and average_rounds_to_consensus are null; strategy_performance is {}."""
    manager = TalkHierSessionManager()
    assert not hasattr(manager, "_calculate_strategy_performance")

    # Empty branch (no sessions)
    empty_raw = await manager.get_analytics(
        time_range="24h", protocol_type=None, min_quality=None
    )
    empty_payload = json.loads(AnalyticsResponse(**empty_raw).model_dump_json())
    assert empty_payload["timeout_rate"] is None
    assert empty_payload["strategy_performance"] == {}
    assert "average_rounds_to_consensus" in empty_payload["consensus_patterns"]
    assert empty_payload["consensus_patterns"]["average_rounds_to_consensus"] is None

    # Populated branch (two sessions)
    for idx in range(2):
        session_id = f"session-{idx}"
        await manager.register_session(
            session_id, {"protocol_type": ProtocolType.STANDARD}
        )
        await manager.update_round_metrics(
            session_id,
            {"quality": 0.85, "consensus": 0.9, "duration_ms": 1500},
        )

    populated_raw = await manager.get_analytics(
        time_range="24h", protocol_type=None, min_quality=None
    )
    populated_payload = json.loads(AnalyticsResponse(**populated_raw).model_dump_json())
    assert populated_payload["total_sessions"] == 2
    assert populated_payload["timeout_rate"] is None
    assert populated_payload["strategy_performance"] == {}
    assert "average_rounds_to_consensus" in populated_payload["consensus_patterns"]
    assert (
        populated_payload["consensus_patterns"]["average_rounds_to_consensus"] is None
    )
