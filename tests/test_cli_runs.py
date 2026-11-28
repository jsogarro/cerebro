"""Tests for `research-cli runs` subcommands and bounded SSE following (P08 step 11)."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from click.testing import CliRunner

from src.cli.client import APIError, ResearchAPIClient, SSEStreamExhaustedError
from src.cli.config import CLIConfig
from src.cli.main import cli


def _sample_run(status: str = "succeeded") -> dict[str, Any]:
    return {
        "run_id": "run-001",
        "workflow_id": "research.single-worker",
        "workflow_version": "1",
        "routing_policy_id": "research.single-worker.policy",
        "routing_policy_version": "1",
        "status": status,
        "status_reason": None,
        "objective": "Investigate solar storage",
        "dry_run": True,
        "parent_run_id": None,
        "created_at": "2026-11-28T12:00:00+00:00",
        "updated_at": "2026-11-28T12:01:00+00:00",
        "started_at": "2026-11-28T12:00:01+00:00",
        "completed_at": "2026-11-28T12:01:00+00:00" if status == "succeeded" else None,
        "cancellation_requested_at": None,
    }


def _sample_tasks() -> dict[str, Any]:
    return {
        "items": [
            {
                "task_id": "task-1",
                "run_id": "run-001",
                "task_key": "exec-1",
                "task_type": "literature_review",
                "phase": "literature_review",
                "objective": "Investigate solar storage",
                "dependency_ids": [],
                "status": "succeeded",
                "status_reason": None,
                "started_at": "2026-11-28T12:00:02+00:00",
                "completed_at": "2026-11-28T12:00:50+00:00",
                "attempts": [
                    {
                        "attempt_id": "att-1",
                        "ordinal": 1,
                        "status": "succeeded",
                        "status_reason": None,
                        "started_at": "2026-11-28T12:00:02+00:00",
                        "completed_at": "2026-11-28T12:00:50+00:00",
                    }
                ],
            }
        ],
        "truncated": False,
    }


def _sample_artifacts() -> dict[str, Any]:
    return {
        "items": [
            {
                "artifact_id": "art-1",
                "run_id": "run-001",
                "task_id": "task-1",
                "type": "research_report",
                "schema_version": "1",
                "workflow_id": "research.single-worker",
                "workflow_version": "1",
                "media_type": "application/json",
                "content_sha256": "a" * 64,
                "status": "final",
                "trust": "derived_untrusted",
                "producer": "direct_execution_service",
                "created_at": "2026-11-28T12:00:55+00:00",
            }
        ],
        "truncated": False,
    }


def _sample_evaluations(*, missing: bool = True) -> dict[str, Any]:
    if missing:
        return {
            "items": [],
            "truncated": False,
            "evaluator_states": [
                {
                    "evaluator_id": "claims.coverage",
                    "evaluator_version": "1",
                    "dimension": "claim_coverage",
                    "status": "not_attempted",
                }
            ],
        }
    return {
        "items": [
            {
                "evaluation_id": "eval-1",
                "run_id": "run-001",
                "task_id": "task-1",
                "artifact_id": "art-1",
                "evaluator_id": "claims.coverage",
                "evaluator_version": "1",
                "dimension": "claim_coverage",
                "status": "passed",
                "method": "deterministic",
                "score": 1.0,
                "error_code": None,
                "rationale": "All claims covered",
                "trigger": "run.succeeded",
                "completed_at": "2026-11-28T12:01:02+00:00",
            },
            {
                "evaluation_id": "eval-2",
                "run_id": "run-001",
                "task_id": "task-1",
                "artifact_id": "art-1",
                "evaluator_id": "fixture.claim_support",
                "evaluator_version": "1",
                "dimension": "claim_support",
                "status": "abstained",
                "method": "deterministic",
                "score": None,
                "error_code": None,
                "rationale": "No fixture match",
                "trigger": "run.succeeded",
                "completed_at": "2026-11-28T12:01:03+00:00",
            },
        ],
        "truncated": False,
        "evaluator_states": [
            {
                "evaluator_id": "claims.coverage",
                "evaluator_version": "1",
                "dimension": "claim_coverage",
                "status": "passed",
            },
            {
                "evaluator_id": "fixture.claim_support",
                "evaluator_version": "1",
                "dimension": "claim_support",
                "status": "abstained",
            },
        ],
    }


def _sample_history() -> dict[str, Any]:
    return {
        "items": [
            {
                "event_id": "ev-1",
                "run_id": "run-001",
                "sequence": 1,
                "event_type": "run.created",
                "version": "1",
                "occurred_at": "2026-11-28T12:00:00+00:00",
                "payload": {"status": "created"},
            },
            {
                "event_id": "ev-2",
                "run_id": "run-001",
                "sequence": 2,
                "event_type": "run.succeeded",
                "version": "1",
                "occurred_at": "2026-11-28T12:01:00+00:00",
                "payload": {"status": "succeeded"},
            },
        ],
        "next_cursor": "cur-2",
        "has_more": False,
    }


def test_cli_runs_help_imports_without_server_secret_key() -> None:
    env = {key: value for key, value in os.environ.items() if key != "SECRET_KEY"}
    result = subprocess.run(
        [sys.executable, "-c", "from src.cli.main import cli; cli(['runs', '--help'])"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for sub in ("list", "get", "detail", "history", "evaluations", "cancel"):
        assert sub in result.stdout


def test_runs_list_get_detail_history_evaluations_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.cli.commands.runs as runs_module

    fake_client = AsyncMock()
    fake_client.__aenter__.return_value = fake_client
    fake_client.__aexit__.return_value = None
    fake_client.list_runs.return_value = {
        "items": [_sample_run()],
        "next_cursor": "next-cur-1",
    }
    fake_client.get_run.return_value = _sample_run()
    fake_client.get_run_tasks.return_value = _sample_tasks()
    fake_client.get_run_artifacts.return_value = _sample_artifacts()
    fake_client.get_run_evaluations.return_value = _sample_evaluations(missing=True)
    fake_client.get_run_event_history.return_value = _sample_history()
    fake_client.cancel_run.return_value = _sample_run(status="cancelling")

    monkeypatch.setattr(runs_module, "ResearchAPIClient", lambda **_kwargs: fake_client)

    runner = CliRunner()

    # list (json + filters)
    res_list = runner.invoke(
        cli,
        [
            "--no-color",
            "-f",
            "json",
            "runs",
            "list",
            "--limit",
            "10",
            "--workflow-id",
            "research.single-worker",
            "--status",
            "succeeded",
        ],
    )
    assert res_list.exit_code == 0, res_list.output
    listed = json.loads(res_list.output)
    assert listed["items"][0]["run_id"] == "run-001"
    fake_client.list_runs.assert_awaited_once_with(
        limit=10,
        cursor=None,
        workflow_id="research.single-worker",
        status="succeeded",
    )

    # list (csv)
    res_list_csv = runner.invoke(cli, ["--no-color", "-f", "csv", "runs", "list"])
    assert res_list_csv.exit_code == 0, res_list_csv.output
    rows = list(csv.DictReader(io.StringIO(res_list_csv.output.strip())))
    assert rows[0]["run_id"] == "run-001"

    res_get = runner.invoke(cli, ["--no-color", "-f", "json", "runs", "get", "run-001"])
    assert res_get.exit_code == 0, res_get.output
    assert json.loads(res_get.output)["status"] == "succeeded"

    # detail (table) shows run, task, artifact digest prefix, and honest not_attempted
    res_detail = runner.invoke(cli, ["--no-color", "runs", "detail", "run-001"])
    assert res_detail.exit_code == 0, res_detail.output
    assert "run-001" in res_detail.output
    assert "literature_review" in res_detail.output
    assert "research_report" in res_detail.output
    assert "not_attempted" in res_detail.output

    # history
    res_hist = runner.invoke(
        cli,
        ["--no-color", "runs", "history", "run-001", "--limit", "25", "--cursor", "c0"],
    )
    assert res_hist.exit_code == 0, res_hist.output
    assert "run.created" in res_hist.output
    assert "run.succeeded" in res_hist.output
    assert "cur-2" in res_hist.output
    fake_client.get_run_event_history.assert_awaited_once_with(
        "run-001", limit=25, cursor="c0"
    )

    # evaluations when missing: MUST show not_attempted honestly, never passed
    res_eval_missing = runner.invoke(
        cli, ["--no-color", "runs", "evaluations", "run-001"]
    )
    assert res_eval_missing.exit_code == 0, res_eval_missing.output
    assert "not_attempted" in res_eval_missing.output
    assert "passed" not in res_eval_missing.output.lower()

    # evaluations when populated: distinguishes passed and abstained
    fake_client.get_run_evaluations.return_value = _sample_evaluations(missing=False)
    res_eval_pop = runner.invoke(cli, ["--no-color", "runs", "evaluations", "run-001"])
    assert res_eval_pop.exit_code == 0, res_eval_pop.output
    assert "passed" in res_eval_pop.output
    assert "abstained" in res_eval_pop.output

    # cancel reports truthful cancelling status and never claims refund
    res_cancel = runner.invoke(
        cli, ["--no-color", "runs", "cancel", "run-001", "--force"]
    )
    assert res_cancel.exit_code == 0, res_cancel.output
    assert "cancelling" in res_cancel.output.lower()
    assert "refund" not in res_cancel.output.lower()
    fake_client.cancel_run.assert_awaited_once_with("run-001")


def test_runs_evaluations_empty_states_shows_not_attempted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.cli.commands.runs as runs_module

    fake_client = AsyncMock()
    fake_client.__aenter__.return_value = fake_client
    fake_client.__aexit__.return_value = None
    fake_client.get_run_evaluations.return_value = {
        "items": [],
        "truncated": False,
        "evaluator_states": [],
    }
    monkeypatch.setattr(runs_module, "ResearchAPIClient", lambda **_kwargs: fake_client)

    res = CliRunner().invoke(cli, ["--no-color", "runs", "evaluations", "run-001"])
    assert res.exit_code == 0, res.output
    assert "not_attempted" in res.output


def test_runs_get_404_exits_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.cli.commands.runs as runs_module

    fake_client = AsyncMock()
    fake_client.__aenter__.return_value = fake_client
    fake_client.__aexit__.return_value = None
    fake_client.get_run.side_effect = APIError(404, "Run not found")
    monkeypatch.setattr(runs_module, "ResearchAPIClient", lambda **_kwargs: fake_client)

    res = CliRunner().invoke(cli, ["--no-color", "runs", "get", "missing-run"])
    assert res.exit_code == 1
    assert "not found" in res.output.lower()


@pytest.mark.asyncio
async def test_client_sse_follow_resumes_with_cursor_and_deduplicates() -> None:
    seen_requests: list[tuple[str, str | None, str | None]] = []

    frame_1 = {
        "event_id": "ev-1",
        "idempotency_key": "idem-1",
        "run_id": "run-001",
        "sequence": 1,
        "event_type": "run.started",
        "cursor": "cur-1",
        "occurred_at": "2026-11-28T12:00:00+00:00",
        "payload": {},
    }
    frame_2 = {
        "event_id": "ev-2",
        "idempotency_key": "idem-2",
        "run_id": "run-001",
        "sequence": 2,
        "event_type": "run.succeeded",
        "cursor": "cur-2",
        "occurred_at": "2026-11-28T12:01:00+00:00",
        "payload": {},
    }

    attempt = 0

    class _FlakyStream(httpx.AsyncByteStream):
        def __init__(self, which: int) -> None:
            self._which = which

        async def __aiter__(self) -> AsyncIterator[bytes]:
            if self._which == 1:
                yield (
                    f"id: cur-1\nevent: run.started\ndata: {json.dumps(frame_1)}\n\n"
                ).encode()
                raise httpx.ReadError("connection dropped mid-stream")
            # Reconnect replays frame_1 (at-least-once) and then delivers terminal frame_2.
            yield (
                f"id: cur-1\nevent: run.started\ndata: {json.dumps(frame_1)}\n\n"
                f"id: cur-2\nevent: run.succeeded\ndata: {json.dumps(frame_2)}\n\n"
            ).encode()

        async def aclose(self) -> None:
            return None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        seen_requests.append(
            (
                str(request.url),
                request.headers.get("Authorization"),
                request.headers.get("Last-Event-ID"),
            )
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FlakyStream(attempt),
        )

    cfg = CLIConfig(
        api_url="http://test-api.local", auth_token="tok-secret", max_retries=2
    )
    with (
        patch("src.cli.client.config", cfg),
        patch("src.cli.client.asyncio.sleep", new_callable=AsyncMock),
    ):
        client = ResearchAPIClient()
        client.client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://test-api.local",
            headers=dict(client.client.headers),
        )
        received = [
            ev async for ev in client.stream_run_events("run-001", max_reconnects=2)
        ]

    assert [ev["event_type"] for ev in received] == ["run.started", "run.succeeded"]
    assert len(seen_requests) == 2
    # Bearer header used, token never placed in URL.
    assert seen_requests[0][1] == "Bearer tok-secret"
    assert "tok-secret" not in seen_requests[0][0]
    # Reconnect passes the last cursor via Last-Event-ID.
    assert seen_requests[1][2] == "cur-1"


@pytest.mark.asyncio
async def test_client_sse_follow_exhausts_bounded_reconnects() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("stream unreachable")

    cfg = CLIConfig(
        api_url="http://test-api.local", auth_token="tok-secret", max_retries=1
    )
    with (
        patch("src.cli.client.config", cfg),
        patch("src.cli.client.asyncio.sleep", new_callable=AsyncMock),
    ):
        client = ResearchAPIClient()
        client.client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://test-api.local",
            headers=dict(client.client.headers),
        )
        with pytest.raises(SSEStreamExhaustedError) as exc_info:
            async for _ in client.stream_run_events("run-001", max_reconnects=1):
                pass
    assert calls == 2  # initial attempt + 1 bounded reconnect
    assert exc_info.value.attempts == 2


def test_runs_follow_csv_emits_single_header_for_multiple_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.cli.commands.runs as runs_module

    events = [
        {
            "sequence": 1,
            "event_type": "run.created",
            "occurred_at": "2026-11-28T12:00:00+00:00",
            "cursor": "c1",
            "payload": {"a": 1},
        },
        {
            "sequence": 2,
            "event_type": "run.succeeded",
            "occurred_at": "2026-11-28T12:01:00+00:00",
            "cursor": "c2",
            "payload": {"a": 2},
        },
    ]

    async def _fake_stream(
        *_args: Any, **_kwargs: Any
    ) -> AsyncIterator[dict[str, Any]]:
        for ev in events:
            yield ev

    fake_client = AsyncMock()
    fake_client.__aenter__.return_value = fake_client
    fake_client.__aexit__.return_value = None
    fake_client.stream_run_events = _fake_stream
    monkeypatch.setattr(runs_module, "ResearchAPIClient", lambda **_kwargs: fake_client)

    res = CliRunner().invoke(
        cli, ["--no-color", "-f", "csv", "runs", "follow", "run-1"]
    )
    assert res.exit_code == 0, res.output
    rows = list(csv.reader(io.StringIO(res.output.strip())))
    assert len(rows) == 3
    assert rows[0] == ["sequence", "event_type", "occurred_at", "cursor", "payload"]
    assert rows[1][0] == "1" and rows[1][1] == "run.created"
    assert rows[2][0] == "2" and rows[2][1] == "run.succeeded"


def test_runs_follow_yaml_and_detail_csv_empty_evals_and_negative_reconnects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yaml

    import src.cli.commands.runs as runs_module

    events = [
        {"sequence": 1, "event_type": "run.created", "cursor": "c1", "payload": {}},
        {"sequence": 2, "event_type": "run.succeeded", "cursor": "c2", "payload": {}},
    ]

    async def _fake_stream(
        *_args: Any, **_kwargs: Any
    ) -> AsyncIterator[dict[str, Any]]:
        for ev in events:
            yield ev

    fake_client = AsyncMock()
    fake_client.__aenter__.return_value = fake_client
    fake_client.__aexit__.return_value = None
    fake_client.stream_run_events = _fake_stream
    fake_client.get_run.return_value = _sample_run()
    fake_client.get_run_tasks.return_value = _sample_tasks()
    fake_client.get_run_artifacts.return_value = _sample_artifacts()
    fake_client.get_run_evaluations.return_value = {
        "items": [],
        "truncated": False,
        "evaluator_states": [],
    }
    monkeypatch.setattr(runs_module, "ResearchAPIClient", lambda **_kwargs: fake_client)

    runner = CliRunner()

    yaml_res = runner.invoke(
        cli, ["--no-color", "-f", "yaml", "runs", "follow", "run-1"]
    )
    assert yaml_res.exit_code == 0, yaml_res.output
    docs = list(yaml.safe_load_all(yaml_res.output))
    assert [d["event_type"] for d in docs] == ["run.created", "run.succeeded"]

    detail_csv = runner.invoke(
        cli, ["--no-color", "-f", "csv", "runs", "detail", "run-001"]
    )
    assert detail_csv.exit_code == 0, detail_csv.output
    parsed = list(csv.DictReader(io.StringIO(detail_csv.output.strip())))
    eval_rows = [r for r in parsed if r["section"] == "evaluation"]
    assert eval_rows == [{"section": "evaluation", "id": "", "status": "not_attempted"}]

    neg_follow = runner.invoke(
        cli, ["--no-color", "runs", "follow", "run-1", "--max-reconnects", "-1"]
    )
    assert neg_follow.exit_code != 0
    neg_history = runner.invoke(
        cli,
        [
            "--no-color",
            "runs",
            "history",
            "run-1",
            "--follow",
            "--max-reconnects",
            "-1",
        ],
    )
    assert neg_history.exit_code != 0
