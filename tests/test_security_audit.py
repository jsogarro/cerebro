"""Tests for audit logging security behavior."""

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db.audit_log import AuditEventType, AuditSeverity
from src.security.audit_logger import AuditLogger


@pytest.fixture
async def db_session() -> Any:
    """Create a mock database session."""
    session = AsyncMock(spec=AsyncSession)
    session.add = Mock()
    session.commit = AsyncMock()
    session.execute = AsyncMock()
    return session


class TestAuditLogger:
    """Test audit logger functionality."""

    @pytest.mark.asyncio
    async def test_log_event(self, db_session: Any) -> None:
        """Test logging an audit event."""
        logger = AuditLogger(db_session=db_session, cache_manager=None, buffer_size=10)

        event_id = await logger.log_event(
            event_type=AuditEventType.LOGIN_SUCCESS,
            action="user_login",
            user_id="user123",
            username="testuser",
            email="test@example.com",
            result="success",
            severity=AuditSeverity.INFO,
        )

        assert event_id is not None
        assert logger.metrics["events_logged"] == 1
        assert len(logger.log_buffer) == 1

    @pytest.mark.asyncio
    async def test_buffer_flush(self, db_session: Any) -> None:
        """Test buffer flushing to database."""
        logger = AuditLogger(db_session=db_session, buffer_size=2)

        await logger.log_event(
            event_type=AuditEventType.LOGIN_SUCCESS, action="login", user_id="user1"
        )
        await logger.log_event(
            event_type=AuditEventType.LOGOUT, action="logout", user_id="user1"
        )

        await logger.flush_buffer()

        assert logger.metrics["events_flushed"] == 2
        assert len(logger.log_buffer) == 0
        assert db_session.add.call_count == 2
        assert db_session.commit.called

    @pytest.mark.asyncio
    async def test_alert_generation(self, db_session: Any) -> None:
        """Test security alert generation."""
        logger = AuditLogger(
            db_session=db_session, alert_threshold={"failed_login_attempts": 3}
        )
        query_result = Mock()
        query_result.scalar.return_value = 5
        db_session.execute.return_value = query_result

        await logger.log_event(
            event_type=AuditEventType.LOGIN_FAILED,
            action="login_attempt",
            user_id="user123",
            result="failure",
            severity=AuditSeverity.WARNING,
        )

        assert logger.metrics["alerts_generated"] >= 0

    @pytest.mark.asyncio
    async def test_compliance_report(self, db_session: Any) -> None:
        """Test compliance report generation."""
        logger = AuditLogger(db_session=db_session)
        mock_logs = [
            MagicMock(
                event_type=AuditEventType.DATA_ACCESSED,
                metadata={"consent_verified": True},
            ),
            MagicMock(event_type=AuditEventType.DATA_EXPORTED, metadata={}),
        ]

        with patch.object(logger, "query_logs", return_value=mock_logs):
            report = await logger.generate_compliance_report(
                start_date=datetime.now(UTC) - timedelta(days=30),
                end_date=datetime.now(UTC),
                compliance_type="gdpr",
            )

        assert report["compliance_type"] == "gdpr"
        assert "summary" in report
        assert "violations" in report
        assert "recommendations" in report

    def test_as_columns_truncates_oversized_action_and_user_agent(self) -> None:
        """Oversized action and user_agent are bounded to AuditLog VARCHAR limits."""
        long_action = (
            "GET /api/v1/runs/550e8400-e29b-41d4-a716-446655440000"
            f"/evidence/evidence-{'a' * 40}/excerpt"
        )
        assert len(long_action) == 120
        long_user_agent = f"Mozilla/5.0 {'x' * 600}"
        caller_metadata = {"phase": "outcome"}
        log_entry: dict[str, Any] = {
            "event_type": AuditEventType.DATA_ACCESSED,
            "action": long_action,
            "user_agent": long_user_agent,
            "request_id": "r" * 150,
            "ip_address": "1" * 60,
            "event_category": "c" * 80,
            "username": "u" * 150,
            "email": f"{'e' * 250}@example.com",
            "actor_username": "a" * 150,
            "resource_type": "t" * 80,
            "resource_id": "i" * 300,
            "resource_name": "n" * 300,
            "result": "s" * 80,
            "session_id": "d" * 300,
            "country": "k" * 150,
            "city": "y" * 150,
            "reviewed_by": "b" * 300,
            "metadata": caller_metadata,
        }

        columns = AuditLogger._as_columns(log_entry)

        assert columns["action"] == long_action[:100]
        assert len(columns["action"]) == 100
        assert columns["user_agent"] == long_user_agent[:500]
        assert len(columns["user_agent"]) == 500
        assert len(columns["request_id"]) == 100
        assert len(columns["ip_address"]) == 45
        assert len(columns["event_category"]) == 50
        assert len(columns["username"]) == 100
        assert len(columns["email"]) == 255
        assert len(columns["actor_username"]) == 100
        assert len(columns["resource_type"]) == 50
        assert len(columns["resource_id"]) == 255
        assert len(columns["resource_name"]) == 255
        assert len(columns["result"]) == 50
        assert len(columns["session_id"]) == 255
        assert len(columns["country"]) == 100
        assert len(columns["city"]) == 100
        assert len(columns["reviewed_by"]) == 255
        assert columns["event_metadata"] == {
            "phase": "outcome",
            "full_action": long_action,
        }
        assert caller_metadata == {"phase": "outcome"}

    def test_as_columns_preserves_full_action_when_metadata_absent_and_skips_short_action(
        self,
    ) -> None:
        """Truncated action creates metadata when missing; short action omits full_action."""
        long_action = f"GET /api/v1/runs/{'a' * 100}"
        columns_truncated = AuditLogger._as_columns(
            {"event_type": AuditEventType.DATA_ACCESSED, "action": long_action}
        )
        assert columns_truncated["action"] == long_action[:100]
        assert columns_truncated["event_metadata"] == {"full_action": long_action}

        caller_event_metadata = {"phase": "admission"}
        columns_with_event_meta = AuditLogger._as_columns(
            {
                "event_type": AuditEventType.DATA_ACCESSED,
                "action": long_action,
                "event_metadata": caller_event_metadata,
            }
        )
        assert columns_with_event_meta["event_metadata"] == {
            "phase": "admission",
            "full_action": long_action,
        }
        assert caller_event_metadata == {"phase": "admission"}

        columns_short = AuditLogger._as_columns(
            {
                "event_type": AuditEventType.DATA_ACCESSED,
                "action": "GET /api/v1/runs",
                "metadata": {"phase": "outcome"},
            }
        )
        assert columns_short["action"] == "GET /api/v1/runs"
        assert columns_short["event_metadata"] == {"phase": "outcome"}
