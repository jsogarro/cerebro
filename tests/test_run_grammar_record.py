"""Unit and SQLite integration tests for Path A record-only grammar summaries."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from src.api.services.execution_authority_resolver import (
    MappingExecutionAuthorityResolver,
)
from src.models.db.base import Base
from src.models.execution_authority import ExecutionAuthorityReference
from src.services import grammar_check
from tests.integration.test_direct_execution_run_persistence import (
    ORG_ID,
    _make_binding,
    _make_service,
    _project,
    _terminal_event,
    _wait_for_run_status,
)


@pytest_asyncio.fixture
async def sqlite_engine(tmp_path: Any) -> AsyncIterator[AsyncEngine]:
    # File-backed SQLite gives each AsyncSession its own connection so polling
    # sessions never observe uncommitted mid-transaction state on a shared StaticPool.
    db_path = tmp_path / "grammar_record.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield engine
    finally:
        await engine.dispose()


def _sample_finding(
    *,
    severity: str = "major",
    rule_id: str = "SUBJECT_VERB_AGREEMENT",
    text: str = "was",
) -> grammar_check.GrammarFinding:
    return grammar_check.GrammarFinding(
        rule_id=rule_id,
        category="GRAMMAR",
        issue_type="grammar" if severity == "major" else "typographical",
        severity="major" if severity == "major" else "minor",
        raw_start=0,
        raw_end=len(text),
        text=text,
        message="Agreement mismatch.",
        replacements=("were",),
    )


@pytest.mark.asyncio
async def test_summarize_plan_grammar_disabled_when_url_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(grammar_check.settings, "GRAMMAR_CHECK_URL", "")
    called = False

    async def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("check_text must not run when disabled")

    monkeypatch.setattr(grammar_check, "check_text", fail_if_called)

    summary = await grammar_check.summarize_plan_grammar(
        {"worker-1": {"content": "The results was clear."}}
    )
    assert summary["status"] == "disabled"
    assert summary["reason"] is None
    assert summary["checked_outputs"] == 0
    assert not called


@pytest.mark.asyncio
async def test_summarize_plan_grammar_handles_raising_checker_without_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        grammar_check.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    async def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(grammar_check, "check_text", boom)

    summary = await grammar_check.summarize_plan_grammar(
        {"worker-1": {"content": "The results was clear."}}
    )
    assert summary["status"] == "not_checked"
    assert summary["reason"] == "unavailable"


@pytest.mark.asyncio
async def test_summarize_plan_grammar_records_bounded_counts_without_raw_prose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        grammar_check.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )
    secret_prose = "SENSITIVE_MANUSCRIPT_SENTINEL The results was clear."

    async def fake_check(
        text: str,
        annotate: Any,
        language: str = "en-US",
        *,
        timeout_s: float = 15.0,
    ) -> grammar_check.CheckResult:
        assert annotate is grammar_check.annotate_markdown
        assert language == "en-US"
        assert timeout_s > 0
        return grammar_check.CheckResult(
            status="checked",
            engine_version="6.8",
            findings=(
                _sample_finding(severity="major"),
                _sample_finding(severity="minor", rule_id="TYPO_RULE", text="clear"),
            ),
            checked_chars=len(text),
        )

    monkeypatch.setattr(grammar_check, "check_text", fake_check)

    summary = await grammar_check.summarize_plan_grammar(
        {
            "worker-1": {"content": secret_prose},
            "worker-2": {"non_string": 42},
        }
    )
    assert summary["status"] == "checked"
    assert summary["engine"] == "languagetool"
    assert summary["engine_version"] == "6.8"
    assert summary["checked_outputs"] == 1
    assert summary["major"] == 1
    assert summary["minor"] == 1
    assert summary["findings_count"] == 2
    assert summary["by_output"] == {
        "worker-1": {"major": 1, "minor": 1, "checked_chars": len(secret_prose)}
    }
    assert "SENSITIVE_MANUSCRIPT_SENTINEL" not in str(summary)


@pytest.mark.asyncio
async def test_path_a_run_records_disabled_when_grammar_url_blank(
    sqlite_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grammar_check.settings, "GRAMMAR_CHECK_URL", "")
    session_factory = sessionmaker(
        sqlite_engine, class_=AsyncSession, expire_on_commit=False
    )
    run_id = "path-a-grammar-disabled"
    resolver = MappingExecutionAuthorityResolver(
        {("persistence-authority", "1"): _make_binding(run_id)}
    )
    service = _make_service(session_factory=session_factory, resolver=resolver)

    async def _execute(_plan: Any, _task: Any) -> Any:
        return SimpleNamespace(
            output={"worker-1": {"content": "The results was significant."}},
            workers_used=1,
            succeeded=True,
        )

    service.supervisor_bridge.execute_execution_plan.side_effect = _execute

    await service.start_research_execution(
        _project(),
        authority_reference=ExecutionAuthorityReference(
            authority_id="persistence-authority", authority_version="1"
        ),
        organization_id=ORG_ID,
    )
    await _wait_for_run_status(session_factory, run_id, "succeeded")

    event = await _terminal_event(session_factory, run_id)
    assert event.event_type == "run.succeeded"
    assert event.payload["grammar"]["status"] == "disabled"
    assert event.payload["grammar"]["reason"] is None
    await service.close()


@pytest.mark.asyncio
async def test_path_a_run_succeeds_and_records_not_checked_when_checker_unavailable(
    sqlite_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        grammar_check.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    async def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("languagetool down")

    monkeypatch.setattr(grammar_check, "check_text", unavailable)

    session_factory = sessionmaker(
        sqlite_engine, class_=AsyncSession, expire_on_commit=False
    )
    run_id = "path-a-grammar-unavailable"
    resolver = MappingExecutionAuthorityResolver(
        {("persistence-authority", "1"): _make_binding(run_id)}
    )
    service = _make_service(session_factory=session_factory, resolver=resolver)
    original_output = {"worker-1": {"content": "The results was significant."}}

    async def _execute(_plan: Any, _task: Any) -> Any:
        return SimpleNamespace(
            output=original_output,
            workers_used=1,
            succeeded=True,
        )

    service.supervisor_bridge.execute_execution_plan.side_effect = _execute

    execution_id = await service.start_research_execution(
        _project(),
        authority_reference=ExecutionAuthorityReference(
            authority_id="persistence-authority", authority_version="1"
        ),
        organization_id=ORG_ID,
    )
    await _wait_for_run_status(session_factory, run_id, "succeeded")

    event = await _terminal_event(session_factory, run_id)
    assert event.event_type == "run.succeeded"
    assert event.payload["grammar"]["status"] == "not_checked"
    assert event.payload["grammar"]["reason"] == "unavailable"
    assert service.active_executions[execution_id].final_output == original_output
    await service.close()


@pytest.mark.asyncio
async def test_path_a_run_records_checked_counts_without_altering_output(
    sqlite_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        grammar_check.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    async def fake_check(
        text: str,
        annotate: Any,
        language: str = "en-US",
        *,
        timeout_s: float = 15.0,
    ) -> grammar_check.CheckResult:
        assert annotate is grammar_check.annotate_markdown
        return grammar_check.CheckResult(
            status="checked",
            engine_version="6.8",
            findings=(
                _sample_finding(severity="major"),
                _sample_finding(severity="minor", rule_id="STYLE_RULE", text="clear"),
            ),
            checked_chars=len(text),
        )

    monkeypatch.setattr(grammar_check, "check_text", fake_check)

    session_factory = sessionmaker(
        sqlite_engine, class_=AsyncSession, expire_on_commit=False
    )
    run_id = "path-a-grammar-checked"
    resolver = MappingExecutionAuthorityResolver(
        {("persistence-authority", "1"): _make_binding(run_id)}
    )
    service = _make_service(session_factory=session_factory, resolver=resolver)
    original_output = {
        "worker-1": {"content": "The results was clear and reproducible."}
    }

    async def _execute(_plan: Any, _task: Any) -> Any:
        return SimpleNamespace(
            output=original_output,
            workers_used=1,
            succeeded=True,
        )

    service.supervisor_bridge.execute_execution_plan.side_effect = _execute

    execution_id = await service.start_research_execution(
        _project(),
        authority_reference=ExecutionAuthorityReference(
            authority_id="persistence-authority", authority_version="1"
        ),
        organization_id=ORG_ID,
    )
    await _wait_for_run_status(session_factory, run_id, "succeeded")

    event = await _terminal_event(session_factory, run_id)
    assert event.event_type == "run.succeeded"
    grammar = event.payload["grammar"]
    assert grammar["status"] == "checked"
    assert grammar["engine"] == "languagetool"
    assert grammar["engine_version"] == "6.8"
    assert grammar["checked_outputs"] == 1
    assert grammar["major"] == 1
    assert grammar["minor"] == 1
    assert grammar["findings_count"] == 2
    assert service.active_executions[execution_id].final_output == original_output
    assert service.active_executions[execution_id].agent_results == original_output
    await service.close()


@pytest.mark.asyncio
async def test_fixture_mode_run_leaves_grammar_untouched(
    sqlite_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        grammar_check.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    async def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("fixture mode must not invoke grammar checking")

    monkeypatch.setattr(grammar_check, "check_text", fail_if_called)

    session_factory = sessionmaker(
        sqlite_engine, class_=AsyncSession, expire_on_commit=False
    )
    run_id = "path-a-grammar-fixture-unchanged"
    resolver = MappingExecutionAuthorityResolver(
        {("persistence-authority", "1"): _make_binding(run_id)}
    )
    service = _make_service(session_factory=session_factory, resolver=resolver)

    execution_id = await service.start_research_execution(
        _project(),
        execution_policy=RoutingExecutionPolicy.fixture(),
        fixture_result={"summary": "Fixture prose."},
        authority_reference=ExecutionAuthorityReference(
            authority_id="persistence-authority", authority_version="1"
        ),
        organization_id=ORG_ID,
    )
    for _ in range(50):
        if service.active_executions[execution_id].status == "completed":
            break
        await asyncio.sleep(0.02)
    assert service.active_executions[execution_id].status == "completed"

    event = await _terminal_event(session_factory, run_id)
    assert event.payload == {"fixture_mode": True}
    await service.close()


@pytest.mark.asyncio
async def test_summarize_plan_grammar_enforces_hard_wall_clock_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    monkeypatch.setattr(
        grammar_check.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    async def slow_check(*_args: Any, **_kwargs: Any) -> grammar_check.CheckResult:
        await asyncio.sleep(5)
        raise AssertionError("wall-clock wait_for should cancel slow check")

    monkeypatch.setattr(grammar_check, "check_text", slow_check)

    started = time.monotonic()
    summary = await grammar_check.summarize_plan_grammar(
        {"worker-1": {"content": "Slow drip response."}},
        timeout_s=0.05,
    )
    elapsed = time.monotonic() - started

    assert summary["status"] == "not_checked"
    assert summary["reason"] == "timeout"
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_summarize_plan_grammar_unexpected_exception_fails_open_on_path_a(
    sqlite_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        grammar_check.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    async def explode(*_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("unexpected internal grammar bug")

    monkeypatch.setattr(grammar_check, "check_text", explode)

    session_factory = sessionmaker(
        sqlite_engine, class_=AsyncSession, expire_on_commit=False
    )
    run_id = "path-a-grammar-unexpected-error"
    resolver = MappingExecutionAuthorityResolver(
        {("persistence-authority", "1"): _make_binding(run_id)}
    )
    service = _make_service(session_factory=session_factory, resolver=resolver)
    calls = 0

    async def _execute(_plan: Any, _task: Any) -> Any:
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            output={"worker-1": {"content": "Completed research output."}},
            workers_used=1,
            succeeded=True,
        )

    service.supervisor_bridge.execute_execution_plan.side_effect = _execute

    await service.start_research_execution(
        _project(),
        authority_reference=ExecutionAuthorityReference(
            authority_id="persistence-authority", authority_version="1"
        ),
        organization_id=ORG_ID,
    )
    await _wait_for_run_status(session_factory, run_id, "succeeded")

    event = await _terminal_event(session_factory, run_id)
    assert event.event_type == "run.succeeded"
    assert event.payload["grammar"]["status"] == "not_checked"
    assert event.payload["grammar"]["reason"] == "unexpected_error"
    assert calls == 1
    await service.close()


@pytest.mark.asyncio
async def test_summarize_plan_grammar_sanitizes_keys_and_reports_omitted_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        grammar_check.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    async def ok_check(
        text: str,
        annotate: Any,
        language: str = "en-US",
        *,
        timeout_s: float = 15.0,
    ) -> grammar_check.CheckResult:
        del annotate, language, timeout_s
        return grammar_check.CheckResult(
            status="checked",
            engine_version="6.8",
            findings=(),
            checked_chars=len(text),
        )

    monkeypatch.setattr(grammar_check, "check_text", ok_check)

    # 35 outputs exceed _MAX_SUMMARY_OUTPUTS (32), including an oversized dirty key.
    plan_output: dict[str, Any] = {
        f"worker-{i:02d}": {"content": f"Sentence {i}."} for i in range(33)
    }
    dirty_key = "bad/key with spaces\n" + ("x" * 150)
    plan_output[dirty_key] = {"content": "Dirty key output."}
    plan_output["worker/01"] = {"content": "Collision candidate."}

    summary = await grammar_check.summarize_plan_grammar(plan_output)
    assert summary["status"] == "checked"
    assert summary["checked_outputs"] == 32
    assert summary["omitted_outputs"] == 3
    assert len(summary["by_output"]) == 32
    for key in summary["by_output"]:
        assert len(key) <= 100
        assert "\n" not in key
        assert " " not in key
        assert "/" not in key
