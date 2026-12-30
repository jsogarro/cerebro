"""Tier 2: one budget-capped paid run of the real research and critique paths.

Never runs in CI and is excluded from every default run. The stack under test
is docker-compose.live.yml; its daily spend cap is the dollar ceiling, and the
product's model-call journal, read from /api/v1/costs, is the only account of
spend. The test writes that account as receipts for ``proof_bundle.py finalize
--tier live``.
"""

from __future__ import annotations

import asyncio
import hashlib
import html as html_lib
import json
import os
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import pytest

from scripts import proof_bundle
from scripts.live_smoke_window import RUN_TIMEOUT_SECONDS, fits_before_utc_midnight
from src.agents.critique.roles import ROLES
from src.core.claims.materiality import (
    STRUCTURED_FINDINGS_POLICY_ID,
    build_structured_finding_inventory,
    extract_grounded_findings,
)
from src.services.report_structure_builder import _strip_trailing_evidence_ids
from tests.e2e.journeys.harness import (
    BASE_URL,
    DATABASE_DSN,
    Account,
    launch_run,
    register,
    wait_for_run,
)

pytestmark = pytest.mark.live_eval

MAX_SMOKE_USD = Decimal("0.25")
RUN_WAIT_S = 240.0
REPORT_WAIT_S = 120.0
CRITIQUE_WAIT_S = 300.0
MANUSCRIPT = b"We was testing the claim. The result are clear.\n"
RESEARCH_WORKFLOW_ID = "research.single-worker"
RESEARCH_REQUEST = "Summarize recent literature on sleep and memory"


def _refuse(reason: str) -> None:
    pytest.fail(f"refusing a paid run: {reason}", pytrace=False)


def _resolve_judge_cap(research_cap: Decimal) -> Decimal | None:
    raw = os.environ.get("LIVE_SMOKE_JUDGE_MAX_USD", "").strip()
    if not raw:
        return None
    if os.environ.get("LIVE_SMOKE_RESEARCH_ONLY") != "1":
        _refuse("LIVE_SMOKE_JUDGE_MAX_USD requires LIVE_SMOKE_RESEARCH_ONLY=1")
    try:
        judge_cap = Decimal(raw)
    except InvalidOperation:
        judge_cap = None
    if (
        judge_cap is None
        or not judge_cap.is_finite()
        or judge_cap <= Decimal(0)
        or (research_cap + judge_cap) > MAX_SMOKE_USD
    ):
        _refuse("invalid judge budget or combined budget exceeds cap")
    if not os.environ.get("LIVE_JUDGE_API_KEY", "").strip():
        _refuse("LIVE_JUDGE_API_KEY is required when LIVE_SMOKE_JUDGE_MAX_USD is set")
    return judge_cap


@pytest.fixture(scope="module", autouse=True)
def live_limits() -> dict[str, Any]:
    """Stop before the first request unless the stack proves it is the capped live stack."""
    for variable in ("CI", "GITHUB_ACTIONS"):
        if variable in os.environ:
            _refuse(f"{variable} is set")
    if os.environ.get("LIVE_SMOKE_ACK_SPEND") != "1":
        _refuse("LIVE_SMOKE_ACK_SPEND is not 1")
    headers = {"X-Live-Control-Token": os.environ.get("LIVE_CONTROL_TOKEN", "")}
    try:
        authorized_cap = Decimal(os.environ.get("LIVE_SMOKE_MAX_USD", ""))
        response = httpx.get(f"{BASE_URL}/__live__/limits", headers=headers, timeout=10)
        limits = response.json() if response.status_code == 200 else {}
        cap: Decimal | None = Decimal(str(limits.get("daily_cap_usd")))
    except (httpx.HTTPError, ValueError, InvalidOperation):
        limits, cap = {}, None
    if not (
        limits.get("live") is True
        and limits.get("interactions_api") is False
        and limits.get("research_provider") == "gemini"
        and limits.get("model") == "gemini-2.5-flash"
        and limits.get("serving_model") == "gemini-3.5-flash-lite"
        and cap is not None
        and cap.is_finite()
        and authorized_cap.is_finite()
        and cap == authorized_cap
        and Decimal(0) <= cap <= MAX_SMOKE_USD
    ):
        _refuse("the stack does not report acceptable live limits")
    judge_cap = _resolve_judge_cap(cap)
    reported_judge_cap = limits.get("judge_cap_usd")
    if judge_cap is not None or reported_judge_cap is not None:
        try:
            stack_judge_cap = (
                Decimal(str(reported_judge_cap))
                if reported_judge_cap is not None
                else None
            )
        except InvalidOperation:
            stack_judge_cap = None
        if (
            judge_cap is None
            or stack_judge_cap is None
            or not stack_judge_cap.is_finite()
            or stack_judge_cap != judge_cap
        ):
            _refuse("the stack judge_cap_usd does not match LIVE_SMOKE_JUDGE_MAX_USD")
    if not fits_before_utc_midnight(time.time()):
        _refuse("the run could cross UTC midnight")
    resolved = dict(limits)
    if judge_cap is not None:
        resolved["judge_cap_usd"] = str(judge_cap)
    return resolved


def _staging() -> Path:
    return Path(os.environ["LIVE_STAGING"])


def _write_json(path: Path, body: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _spend_entry(
    costs: dict[str, Any], owner_kind: str, owner_id: str
) -> dict[str, Any] | None:
    return next(
        (
            run
            for run in costs["runs"]
            if run["owner_kind"] == owner_kind and run["owner_id"] == owner_id
        ),
        None,
    )


async def _costs(client: httpx.AsyncClient, account: Account) -> dict[str, Any]:
    response = await client.get("/api/v1/costs", headers=account.headers)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


async def _stored_digest_matches(run_id: str) -> bool:
    connection = await asyncpg.connect(DATABASE_DSN)
    try:
        row = await connection.fetchrow(
            "SELECT content_sha256, metadata FROM agent_artifacts "
            "WHERE run_id = $1 AND kind = 'research_report' "
            "ORDER BY created_at DESC LIMIT 1",
            run_id,
        )
    finally:
        await connection.close()
    assert row is not None, f"no research_report artifact for {run_id}"
    metadata = (
        json.loads(row["metadata"])
        if isinstance(row["metadata"], str)
        else row["metadata"]
    )
    stored = metadata["content"].encode("utf-8")
    return hashlib.sha256(stored).hexdigest() == row["content_sha256"]


async def _poll(
    client: httpx.AsyncClient,
    account: Account,
    path: str,
    *,
    done: Any,
    timeout_s: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    body: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = await client.get(path, headers=account.headers)
        assert response.status_code == 200, response.text
        body = response.json()
        if done(body):
            return body
        await asyncio.sleep(2.0)
    raise TimeoutError(f"{path} did not finish within {timeout_s}s: {body}")


async def _judge_claims(
    client: httpx.AsyncClient,
    account: Account,
    run_id: str,
    judge_max_usd: str,
    outcome: dict[str, Any],
    *,
    expected_artifact_id: str | None = None,
) -> None:
    api_key = os.environ.get("LIVE_JUDGE_API_KEY", "").strip()
    assert api_key, "LIVE_JUDGE_API_KEY must be set when judge is enabled"
    headers = {
        **account.headers,
        "X-Live-Control-Token": os.environ.get("LIVE_CONTROL_TOKEN", ""),
    }
    response = await client.post(
        f"/__live__/runs/{run_id}/judge-claims",
        headers=headers,
        json={
            "openrouter_api_key": api_key,
            "max_usd": judge_max_usd,
            "pass_key": "live-smoke",
        },
        timeout=180.0,
    )
    assert response.status_code == 200, f"judge-claims failed: {response.status_code}"
    body: dict[str, Any] = response.json()
    receipt = {
        key: body.get(key)
        for key in (
            "run_id",
            "artifact_id",
            "model",
            "generator_pin",
            "judged_count",
            "recorded_count",
            "abstentions",
            "skipped_reason",
            "max_usd",
            "known_calls",
            "unknown_calls",
            "open_calls",
            "total_tokens",
            "cost_usd",
            "unknown_cost_usd",
            "budget_exceeded",
        )
    }
    outcome["judge"] = receipt
    _write_json(_staging() / "live" / "live_judge.json", receipt)
    if receipt["budget_exceeded"]:
        _write_json(
            _staging() / "live" / "budget_refusal.json", {"judge_run_id": run_id}
        )
    cost = Decimal(str(receipt["cost_usd"]))
    unknown_cost = Decimal(str(receipt["unknown_cost_usd"]))
    assert receipt["run_id"] == run_id, receipt
    assert isinstance(receipt["artifact_id"], str) and receipt["artifact_id"].strip(), (
        receipt
    )
    if expected_artifact_id is not None:
        assert receipt["artifact_id"] == expected_artifact_id, receipt
    assert isinstance(receipt["model"], str) and receipt["model"].strip(), receipt
    assert (
        isinstance(receipt["generator_pin"], str) and receipt["generator_pin"].strip()
    ), receipt
    assert Decimal(str(receipt["max_usd"])) == Decimal(judge_max_usd), receipt
    assert receipt["skipped_reason"] is None, receipt
    assert receipt["judged_count"] >= 1, receipt
    assert receipt["recorded_count"] >= 1, receipt
    assert receipt["known_calls"] >= 1, receipt
    assert receipt["unknown_calls"] == 0, receipt
    assert receipt["open_calls"] == 0, receipt
    assert receipt["total_tokens"] > 0, receipt
    assert Decimal(0) < cost <= Decimal(judge_max_usd), receipt
    assert unknown_cost == Decimal(0), receipt
    assert receipt["budget_exceeded"] is False, receipt


_RUN_HTML_LABELS = (
    "Supported",
    "Partially supported",
    "Disputed",
    "Judge abstained",
    "Unsupported",
    "Ungrounded",
    "Not evaluated",
)
_FORBIDDEN_RUN_HTML_SNIPPETS = (
    "Research Quality Metrics",
    "Analyzed 0 sources",
    "Identified 0 key findings",
    "no_evidence_slot",
    "claim_unsupported",
    "state-of-the-art AI research methodologies",
)


def _verify_run_bound_html(html_text: str, report_content: Any) -> None:
    raw = (
        report_content
        if isinstance(report_content, str)
        else json.dumps(report_content, ensure_ascii=False, separators=(",", ":"))
    )
    extracted = extract_grounded_findings(raw)
    if extracted is None or not extracted.findings:
        return
    inventory = build_structured_finding_inventory(
        artifact_id="live-smoke-html-check",
        artifact_kind="research_report",
        source=raw,
    )
    if inventory.policy_id != STRUCTURED_FINDINGS_POLICY_ID or not inventory.claims:
        return
    material_spans = {claim.span for claim in inventory.claims}
    material_findings = [
        finding for finding in extracted.findings if finding.span in material_spans
    ]
    if not material_findings:
        return
    assert "<article>" in html_text, "run-bound HTML missing finding articles"
    assert "Finding 1" in html_text, "run-bound HTML missing numbered findings"
    assert any(f"· {label}</small>" in html_text for label in _RUN_HTML_LABELS), (
        "run-bound HTML missing support status labels"
    )
    for snippet in _FORBIDDEN_RUN_HTML_SNIPPETS:
        assert snippet not in html_text, (
            f"run-bound HTML contains forbidden {snippet!r}"
        )
    unescaped = html_lib.unescape(html_text)
    for finding in material_findings:
        expected = _strip_trailing_evidence_ids(
            finding.prose_text, finding.evidence_ids or ()
        )
        assert expected in unescaped, f"finding missing from HTML: {expected!r}"


async def _research(
    client: httpx.AsyncClient,
    account: Account,
    outcome: dict[str, Any],
    *,
    require_citations: bool = False,
    judge_max_usd: str | None = None,
) -> None:
    run_id = await launch_run(client, account, objective=RESEARCH_REQUEST)
    outcome["research"] = {"run_id": run_id, "run_status": "launched"}
    run = await wait_for_run(
        client,
        account,
        run_id,
        until=frozenset({"succeeded", "failed"}),
        timeout_s=RUN_WAIT_S,
    )
    outcome["research"]["run_status"] = run["status"]
    if run["status"] == "failed":
        params = {"limit": "100"}
        while True:
            events = await client.get(
                f"/api/v1/runs/{run_id}/event-history",
                headers=account.headers,
                params=params,
            )
            events.raise_for_status()
            page = events.json()
            if any(
                event["payload"].get("code") == "DAILY_SPEND_CAP_EXCEEDED"
                for event in page["items"]
            ):
                _write_json(_staging() / "live/budget_refusal.json", {"run_id": run_id})
                break
            if not page["has_more"]:
                break
            params["cursor"] = page["next_cursor"]
    assert run["status"] == "succeeded", run

    evidence = await client.get(
        f"/api/v1/runs/{run_id}/evidence", headers=account.headers
    )
    assert evidence.status_code == 200, evidence.text
    availability = []
    for item in evidence.json()["items"]:
        excerpt = await client.get(
            f"/api/v1/runs/{run_id}/evidence/{item['evidence_id']}/excerpt",
            headers=account.headers,
        )
        assert excerpt.status_code == 200, excerpt.text
        availability.append(excerpt.json()["availability"])
    assert "available" in availability, availability

    artifacts = await client.get(
        f"/api/v1/runs/{run_id}/artifacts", headers=account.headers
    )
    assert artifacts.status_code == 200, artifacts.text
    report = next(
        i for i in artifacts.json()["items"] if i["type"] == "research_report"
    )
    assert report["content"] is not None
    assert await _stored_digest_matches(run_id)
    report_artifact_id = report.get("artifact_id")
    if isinstance(report_artifact_id, str) and report_artifact_id.strip():
        outcome["research"]["artifact_id"] = report_artifact_id
    else:
        report_artifact_id = None
    _write_json(_staging() / "live/research-output.json", report)

    if judge_max_usd is not None:
        await _judge_claims(
            client,
            account,
            run_id,
            judge_max_usd,
            outcome,
            expected_artifact_id=report_artifact_id,
        )

    generated = await client.post(
        "/api/v1/reports/generate",
        headers=account.headers,
        json={
            "title": "Sleep and memory",
            "query": RESEARCH_REQUEST,
            "run_id": run_id,
            "formats": ["html", "json"],
        },
    )
    assert generated.status_code == 202, generated.text
    report_id = generated.json()["id"]
    brief = await _poll(
        client,
        account,
        f"/api/v1/reports/{report_id}",
        done=lambda body: body["generation_status"] in {"completed", "failed"},
        timeout_s=REPORT_WAIT_S,
    )
    assert brief["generation_status"] == "completed", brief
    assert brief["citation_binding"] == "run_bound", brief
    html = await client.get(
        f"/api/v1/reports/{report_id}/download/html", headers=account.headers
    )
    assert html.status_code == 200, html.text
    excerpts: dict[str, Any] = {}
    for citation in brief["citations"]:
        evidence_id = citation["evidence_id"]
        excerpt = await client.get(
            f"/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt",
            headers=account.headers,
        )
        assert excerpt.status_code == 200, excerpt.text
        excerpts[evidence_id] = excerpt.json()
    staging = _staging()
    _write_json(staging / "report" / "research-brief.json", brief)
    (staging / "report" / "research-brief.html").write_text(html.text, encoding="utf-8")
    if require_citations or brief["citations"]:
        receipt = proof_bundle.verify_citations(brief, excerpts, html.text)
        outcome["research"]["citation_verified"] = receipt.status == "pass"
        assert receipt.status == "pass", receipt.detail
        _verify_run_bound_html(html.text, report["content"])
    else:
        outcome["research"]["citation_verified"] = "none_minted"


async def _critique(
    client: httpx.AsyncClient, account: Account, outcome: dict[str, Any]
) -> None:
    uploaded = await client.post(
        "/api/v1/documents",
        headers=account.headers,
        files={"file": ("manuscript.txt", MANUSCRIPT, "text/plain")},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]
    config = (
        await client.get("/api/v1/critique-config", headers=account.headers)
    ).json()
    started = await client.post(
        f"/api/v1/documents/{document_id}/critiques",
        headers=account.headers,
        json={
            "model_id": config["model_id"],
            "hosts": config["hosts"],
            "consent_text_version": config["consents"][0]["version"],
            "acknowledged": True,
        },
    )
    assert started.status_code == 202, started.text
    critique_id = started.json()["id"]
    outcome["critique"] = {
        "critique_id": critique_id,
        "status": "started",
        "findings": 0,
    }
    critique = await _poll(
        client,
        account,
        f"/api/v1/critiques/{critique_id}",
        done=lambda body: body["status"] not in {"queued", "running"},
        timeout_s=CRITIQUE_WAIT_S,
    )
    _write_json(_staging() / "live/critique-output.json", critique)
    if any(
        role.get("error_type") == "DailySpendCapExceededError"
        for role in critique["role_outcomes"].values()
    ):
        _write_json(
            _staging() / "live/budget_refusal.json", {"critique_id": critique_id}
        )
    outcome["critique"]["status"] = critique["status"]
    outcome["critique"]["findings"] = len(critique["findings"])
    assert critique["status"] == "succeeded", critique
    assert critique["findings"], "a critique with no findings proves nothing"
    text = MANUSCRIPT.decode()
    for finding in critique["findings"]:
        assert text[finding["raw_start"] : finding["raw_end"]] == finding["quote"]


def _require_clean_accounting(entry: dict[str, Any] | None, min_calls: int) -> None:
    assert entry is not None, "the journal has no calls for this owner"
    assert entry["call_count"] >= min_calls, entry
    assert entry["unknown_call_count"] == 0, entry
    assert entry["open_call_count"] == 0, entry


def _accounting(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "provider_calls": entry["call_count"],
        "tokens": entry["total_counted_tokens"],
        "cost_usd": entry["total_counted_cost_usd"],
    }


def build_receipts(
    costs: dict[str, Any], limits: dict[str, Any], outcome: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """The receipts ``proof_bundle.py finalize --tier live`` decides on, by file name.

    A receipt for a path that never reached the journal is left out, so the
    bundle records it as missing rather than as a pass.
    """
    live_spend: dict[str, Any] = {
        "cap_usd": limits["daily_cap_usd"],
        "daily_budget_limit_usd": costs["daily_budget_limit_usd"],
        "total_counted_cost_usd": costs["total_counted_cost_usd"],
        "total_counted_tokens": costs["total_counted_tokens"],
        "known_calls": costs["known_calls"],
        "unknown_calls": costs["unknown_calls"],
        "open_calls": costs["open_calls"],
        "runs": costs["runs"],
    }
    if limits.get("judge_cap_usd") is not None:
        live_spend["judge_cap_usd"] = str(limits["judge_cap_usd"])
    receipts: dict[str, dict[str, Any]] = {"live_spend": live_spend}
    served = {"model": limits["model"], "serving_model": limits["serving_model"]}
    research = outcome.get("research") or {}
    if entry := _spend_entry(costs, "research_run", research.get("run_id", "")):
        receipts["live_research"] = {
            **research,
            **served,
            "workflow_id": RESEARCH_WORKFLOW_ID,
            **_accounting(entry),
        }
    if judge := outcome.get("judge"):
        receipts["live_judge"] = dict(judge)
    critique = outcome.get("critique") or {}
    # The journal names a critique's calls by their document-job owner.
    owner_id = f"critique:{critique.get('critique_id', '')}"
    if entry := _spend_entry(costs, "document_job", owner_id):
        receipts["live_critique"] = {
            **critique,
            **served,
            "critique_id": owner_id,
            **_accounting(entry),
        }
    return receipts


async def _record_spend(
    client: httpx.AsyncClient,
    account: Account,
    limits: dict[str, Any],
    outcome: dict[str, Any],
) -> dict[str, Any]:
    """Write the receipts and snapshots the live bundle needs; return the costs overview."""
    staging = _staging()
    costs = await _costs(client, account)
    _write_json(staging / "snapshots" / "costs.json", costs)
    ready = await client.get("/ready")
    _write_json(
        staging / "snapshots" / "ready.json",
        {"http_status": ready.status_code, **ready.json()},
    )
    for name, receipt in build_receipts(costs, limits, outcome).items():
        _write_json(staging / "live" / f"{name}.json", receipt)
    if costs["cap_exceeded"]:
        _write_json(staging / "live" / "budget_refusal.json", {"cap_exceeded": True})
    if research := outcome.get("research"):
        await proof_bundle._collect_otel_spans(
            os.environ["LIVE_OTLP_SINK_URL"], research["run_id"], staging
        )
    return costs


@pytest.mark.timeout(RUN_TIMEOUT_SECONDS)
async def test_one_capped_paid_run_of_research_and_critique(
    live_limits: dict[str, Any],
) -> None:
    research_only = os.environ.get("LIVE_SMOKE_RESEARCH_ONLY") == "1"
    judge_max_usd = live_limits.get("judge_cap_usd") if research_only else None
    outcome: dict[str, Any] = {}
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60.0) as client:
        account = await register(client, "live")
        try:
            await _research(
                client,
                account,
                outcome,
                require_citations=research_only,
                judge_max_usd=judge_max_usd,
            )
            if not research_only:
                await _critique(client, account, outcome)
        finally:
            costs = await _record_spend(client, account, live_limits, outcome)

    cap = Decimal(live_limits["daily_cap_usd"])
    assert Decimal(costs["daily_budget_limit_usd"]) == cap
    assert Decimal(costs["total_counted_cost_usd"]) <= cap
    assert costs["known_calls"] >= 1, costs
    assert costs["unknown_calls"] == 0
    assert costs["open_calls"] == 0
    research_id = outcome["research"]["run_id"]
    _require_clean_accounting(_spend_entry(costs, "research_run", research_id), 1)
    if judge := outcome.get("judge"):
        total_combined = Decimal(costs["total_counted_cost_usd"]) + Decimal(
            str(judge["cost_usd"])
        )
        assert total_combined <= MAX_SMOKE_USD, (costs, judge)
    if not research_only:
        critique_owner = f"critique:{outcome['critique']['critique_id']}"
        _require_clean_accounting(
            _spend_entry(costs, "document_job", critique_owner), len(ROLES)
        )
