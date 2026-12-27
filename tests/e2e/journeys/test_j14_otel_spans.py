"""J14: OpenTelemetry span export, HTTP client positive control, DB separation, and scrubbing."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest

from src.services.grammar_check import annotate_plain
from tests.e2e.journeys.harness import (
    PASSWORD,
    SINK_URL,
    Account,
    launch_run,
    wait_for_run,
)

pytestmark = pytest.mark.e2e

_EXPECTED_SERVICE_NAME = "cerebro-api-e2e"
_ALLOWED_HTTP_HOSTS = frozenset({"languagetool-e2e", "qdrant", "otlp-sink"})
_MANUSCRIPT = b"We was testing the claim. The result are clear.\n"
_WARMUP_MANUSCRIPT = b"We was warming up.\n"
_SPAN_POLL_TIMEOUT_S = 15.0
_SPAN_POLL_INTERVAL_S = 0.5
_WARMUP_TIMEOUT_S = 90.0
_WARMUP_RETRY_INTERVAL_S = 1.0

_FIRST_RUN_TRACE: dict[str, str] = {}
_WARMUP_STATE: dict[str, bool] = {"languagetool": False}


def _new_traceparent() -> tuple[str, str]:
    trace_id = uuid.uuid4().hex
    parent_span_id = uuid.uuid4().hex[:16]
    return trace_id, f"00-{trace_id}-{parent_span_id}-01"


def _http_client_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only HTTP client spans; SQLAlchemy CLIENT spans carry db.system instead."""
    return [
        span
        for span in spans
        if span.get("kind") == "CLIENT"
        and "http.request.method" in (span.get("attributes") or {})
    ]


async def _fetch_spans(
    *, run_id: str | None = None, trace_id: str | None = None
) -> list[dict[str, Any]]:
    params: dict[str, str] = {}
    if run_id is not None:
        params["run_id"] = run_id
    if trace_id is not None:
        params["trace_id"] = trace_id
    async with httpx.AsyncClient(base_url=SINK_URL, timeout=10.0) as sink:
        response = await sink.get("/spans", params=params)
    assert response.status_code == 200, response.text
    return list(response.json())


async def _run_and_collect_workflow_spans(
    client: httpx.AsyncClient, account: Account
) -> tuple[str, list[dict[str, Any]]]:
    run_id = await launch_run(client, account)
    await wait_for_run(client, account, run_id)

    deadline = time.monotonic() + _SPAN_POLL_TIMEOUT_S
    last_spans: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        last_spans = await _fetch_spans(run_id=run_id)
        workflow_spans = [
            s
            for s in last_spans
            if str(s.get("name", "")).startswith("invoke_workflow ")
        ]
        agent_spans = [
            s for s in last_spans if str(s.get("name", "")).startswith("invoke_agent ")
        ]
        if workflow_spans and agent_spans:
            _FIRST_RUN_TRACE["run_id"] = run_id
            _FIRST_RUN_TRACE["trace_id"] = str(workflow_spans[0]["trace_id"])
            return run_id, last_spans
        await asyncio.sleep(_SPAN_POLL_INTERVAL_S)
    raise AssertionError(
        f"timed out waiting for workflow and agent spans for run {run_id}; "
        f"saw {len(last_spans)} spans: {[s.get('name') for s in last_spans]}"
    )


async def _wait_for_trace_server_span(trace_id: str) -> list[dict[str, Any]]:
    """Wait for the request's SERVER span so all synchronous child spans are exported."""
    deadline = time.monotonic() + _SPAN_POLL_TIMEOUT_S
    last_spans: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        last_spans = await _fetch_spans(trace_id=trace_id)
        if any(
            span.get("kind") == "SERVER" and span.get("trace_id") == trace_id
            for span in last_spans
        ):
            return last_spans
        await asyncio.sleep(_SPAN_POLL_INTERVAL_S)
    raise AssertionError(
        f"timed out waiting for SERVER span for trace_id={trace_id}; "
        f"saw {len(last_spans)} spans: {[s.get('name') for s in last_spans]}"
    )


async def _warm_languagetool(client: httpx.AsyncClient, account: Account) -> None:
    """Complete one /v2/check before opening the measured request window.

    LanguageTool's healthcheck calls /v2/languages, so the first /v2/check on a
    cold JVM can hit the grammar route's 30-second deadline and return 503.
    """
    if _WARMUP_STATE["languagetool"]:
        return

    uploaded = await client.post(
        "/api/v1/documents",
        headers=account.headers,
        files={"file": ("j14_warmup.txt", _WARMUP_MANUSCRIPT, "text/plain")},
    )
    assert uploaded.status_code == 201, uploaded.text
    warmup_doc_id = uploaded.json()["id"]

    deadline = time.monotonic() + _WARMUP_TIMEOUT_S
    last_status = 0
    last_text = ""
    while time.monotonic() < deadline:
        resp = await client.get(
            f"/api/v1/documents/{warmup_doc_id}/grammar",
            headers=account.headers,
            timeout=60.0,
        )
        last_status = resp.status_code
        last_text = resp.text
        if resp.status_code == 200:
            assert resp.json()["findings"], resp.text
            _WARMUP_STATE["languagetool"] = True
            return
        if resp.status_code not in {429, 503}:
            raise AssertionError(
                f"unexpected grammar warmup status {resp.status_code}: {resp.text}"
            )
        await asyncio.sleep(_WARMUP_RETRY_INTERVAL_S)

    raise AssertionError(
        f"LanguageTool warmup did not succeed within {_WARMUP_TIMEOUT_S}s; "
        f"last status={last_status}: {last_text}"
    )


async def _trigger_grammar_and_wait_for_span(
    client: httpx.AsyncClient, account: Account
) -> list[dict[str, Any]]:
    expected_chunks = len(annotate_plain(_MANUSCRIPT.decode("utf-8")).chunks)
    assert expected_chunks == 1

    await _warm_languagetool(client, account)

    uploaded = await client.post(
        "/api/v1/documents",
        headers=account.headers,
        files={"file": ("j14_manuscript.txt", _MANUSCRIPT, "text/plain")},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]

    trace_id, traceparent = _new_traceparent()
    grammar_resp = await client.get(
        f"/api/v1/documents/{document_id}/grammar",
        headers={**account.headers, "traceparent": traceparent},
        timeout=60.0,
    )
    assert grammar_resp.status_code == 200, grammar_resp.text
    assert grammar_resp.json()["findings"], grammar_resp.text

    trace_spans = await _wait_for_trace_server_span(trace_id)
    matched = [
        span
        for span in _http_client_spans(trace_spans)
        if (span.get("attributes") or {}).get("server.address") == "languagetool-e2e"
        and (span.get("attributes") or {}).get("http.request.method") == "POST"
        and (span.get("attributes") or {}).get("url.path") == "/v2/check"
    ]

    assert len(matched) == expected_chunks, (
        f"expected {expected_chunks} POST /v2/check client span(s) to languagetool-e2e "
        f"for trace_id={trace_id}, found {len(matched)}: {matched}"
    )
    return matched


async def test_a_run_exports_workflow_and_agent_spans(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j14run")
    run_id, spans = await _run_and_collect_workflow_spans(client, alice)

    workflow_spans = [
        s for s in spans if str(s.get("name", "")).startswith("invoke_workflow ")
    ]
    agent_spans = [
        s for s in spans if str(s.get("name", "")).startswith("invoke_agent ")
    ]
    assert len(workflow_spans) == 1, workflow_spans
    assert len(agent_spans) >= 1, agent_spans

    for span in [*workflow_spans, *agent_spans]:
        assert (span.get("attributes") or {}).get("cerebro.run_id") == run_id, span
        assert span.get("service_name") == _EXPECTED_SERVICE_NAME, span


async def test_a_grammar_check_exports_a_client_span_to_the_sidecar(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j14gram")
    matched = await _trigger_grammar_and_wait_for_span(client, alice)
    assert matched[0].get("service_name") == _EXPECTED_SERVICE_NAME


async def test_http_client_spans_after_the_positive_control_name_only_stack_hosts(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j14hosts")
    await _trigger_grammar_and_wait_for_span(client, alice)

    all_spans = await _fetch_spans()
    http_spans = _http_client_spans(all_spans)
    assert http_spans, "expected at least one HTTP client span after positive control"

    for span in http_spans:
        host = (span.get("attributes") or {}).get("server.address")
        assert host in _ALLOWED_HTTP_HOSTS, (
            f"unexpected HTTP client host {host!r} in span {span}"
        )


async def test_database_spans_are_exported_and_are_not_http_spans(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    if "trace_id" not in _FIRST_RUN_TRACE:
        alice = await new_account("j14db")
        await _run_and_collect_workflow_spans(client, alice)
    run_id = _FIRST_RUN_TRACE["run_id"]
    trace_id = _FIRST_RUN_TRACE["trace_id"]

    deadline = time.monotonic() + _SPAN_POLL_TIMEOUT_S
    db_spans: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        trace_spans = await _fetch_spans(trace_id=trace_id)
        db_spans = [
            span
            for span in trace_spans
            if span.get("kind") == "CLIENT"
            and "db.system" in (span.get("attributes") or {})
        ]
        if db_spans:
            break
        await asyncio.sleep(_SPAN_POLL_INTERVAL_S)

    assert db_spans, (
        f"expected at least one CLIENT span with db.system for run {run_id} "
        f"(trace_id={trace_id})"
    )
    assert _http_client_spans(db_spans) == []


async def test_exported_spans_carry_no_credentials(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j14cred")
    trace_id, traceparent = _new_traceparent()
    resp = await client.get(
        "/api/v1/workflows",
        headers={**alice.headers, "traceparent": traceparent},
    )
    assert resp.status_code == 200, resp.text

    await _wait_for_trace_server_span(trace_id)

    async with httpx.AsyncClient(base_url=SINK_URL, timeout=10.0) as sink:
        raw_response = await sink.get("/spans")
    assert raw_response.status_code == 200, raw_response.text
    raw_text = raw_response.text
    assert raw_text != "[]", "expected exported spans in sink"

    forbidden = {
        "access_token": alice.token,
        "password": PASSWORD,
        "fixture_gemini_key": "e2e-fixture-key-never-sent",
        "app_db_password": "app-dev-only",
    }
    for label, secret in forbidden.items():
        assert secret not in raw_text, f"leaked {label} in exported spans"
