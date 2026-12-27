"""J1: sign in, find a workflow, start a live run against fixture providers, inspect it, produce a report.

Steps that main cannot serve yet are strict defect records, one per step, each
failing on the assertion that checks the missing feature.
"""

import asyncio
import json
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.api.services.research_kernel import (
    build_research_results_payload,
    compose_application_research_kernel,
)
from tests.e2e.journeys.harness import (
    create_project,
    launch_run,
    openapi,
    seed_run_with_evidence,
    wait_for_report,
    wait_for_run,
    wait_for_supported_claims,
)

pytestmark = pytest.mark.e2e


async def test_project_roundtrip_is_persisted_for_the_callers_organization(
    client, db, new_account
):
    alice = await new_account("alice")
    project_id = await create_project(client, alice, "golden")

    row = await db.fetchrow(
        "SELECT user_id::text, organization_id::text, status::text FROM research_projects WHERE id = $1::uuid",
        project_id,
    )
    assert (row["user_id"], row["organization_id"]) == (alice.user_id, alice.org_id)
    assert row["status"].lower() == "draft"

    fetched = await client.get(
        f"/api/v1/research/projects/{project_id}", headers=alice.headers
    )
    assert fetched.status_code == 200
    assert fetched.json()["id"] == project_id
    listed = await client.get("/api/v1/research/projects", headers=alice.headers)
    assert project_id in [p["id"] for p in listed.json()]


async def test_a_report_on_a_project_without_results_is_refused(client, new_account):
    alice = await new_account("alice")
    project_id = await create_project(client, alice, "report source")
    response = await client.post(
        "/api/v1/reports/generate",
        headers=alice.headers,
        json={"title": "J1", "query": "q", "project_id": project_id},
    )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "report_source_unavailable"


async def test_report_request_creates_a_tenant_owned_row(client, db, new_account):
    alice = await new_account("alice")
    response = await client.post(
        "/api/v1/reports/generate",
        headers=alice.headers,
        json={
            "title": "J1",
            "query": "q",
            "workflow_data": {"aggregated_results": {"sources": []}},
        },
    )
    assert response.status_code == 202, response.text

    row = None
    for _ in range(10):
        row = await db.fetchrow(
            "SELECT organization_id::text, user_id::text FROM generated_reports WHERE id = $1::uuid",
            response.json()["id"],
        )
        if row:
            break
        await asyncio.sleep(0.5)
    assert row is not None, "the 202 named a report that was never committed"
    assert (row["organization_id"], row["user_id"]) == (alice.org_id, alice.user_id)


async def test_workflow_catalogue_is_served(client, new_account):
    response = await client.get(
        "/api/v1/workflows", headers=(await new_account("alice")).headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["catalog_hash"]) == 64
    workflow = next(
        w for w in body["workflows"] if w["workflow_id"] == "research.single-worker"
    )
    assert workflow["supports_dry_run"] is False


async def test_live_run_can_be_started(client, db, new_account):
    alice = await new_account("alice")
    idem_key = f"j1-live-run-{uuid.uuid4().hex[:12]}"
    payload = {
        "workflow_id": "research.single-worker",
        "objective": "Summarize recent literature on sleep and memory",
        "dry_run": False,
    }
    headers = {**alice.headers, "Idempotency-Key": idem_key}

    response = await client.post("/api/v1/runs", headers=headers, json=payload)
    assert response.status_code == 201, response.text
    body = response.json()
    run_id = body["run_id"]
    assert body["workflow_id"] == "research.single-worker"
    assert body["dry_run"] is False
    assert body["replayed"] is False
    assert body["correlation_id"]

    row = await db.fetchrow(
        """SELECT organization_id::text, workflow_definition_id, requested_by
           FROM agent_runs WHERE run_id = $1""",
        run_id,
    )
    assert row is not None, "POST /api/v1/runs did not persist an agent_runs row"
    assert row["organization_id"] == alice.org_id
    assert row["workflow_definition_id"] == "research.single-worker"
    assert row["requested_by"] == alice.user_id

    snap_config = await db.fetchval(
        "SELECT configuration FROM agent_run_config_snapshots WHERE run_id = $1",
        run_id,
    )
    config = json.loads(snap_config) if isinstance(snap_config, str) else snap_config
    assert config["launch"]["dry_run"] is False

    replay = await client.post("/api/v1/runs", headers=headers, json=payload)
    assert replay.status_code == 201, replay.text
    assert replay.json()["run_id"] == run_id
    assert replay.json()["replayed"] is True


async def test_run_evidence_lists_stored_evidence_metadata(client, db, new_account):
    alice = await new_account("alice")
    run_id, evidence_id = await seed_run_with_evidence(db, alice.org_id)

    response = await client.get(
        f"/api/v1/runs/{run_id}/evidence", headers=alice.headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["run_id"] == run_id
    assert [item["evidence_id"] for item in body["items"]] == [evidence_id]
    assert body["items"][0]["trust"] == "external_untrusted"
    assert body["next_cursor"] is None


async def test_run_detail_routes_serve_tasks_and_stored_evidence(
    client, db, new_account
):
    alice = await new_account("alice")
    run_id, evidence_id = await seed_run_with_evidence(db, alice.org_id)

    run = await client.get(f"/api/v1/runs/{run_id}", headers=alice.headers)
    assert run.status_code == 200, run.text
    tasks = await client.get(f"/api/v1/runs/{run_id}/tasks", headers=alice.headers)
    assert [t["status"] for t in tasks.json()["items"]] == ["succeeded"]
    evidence = await client.get(
        f"/api/v1/runs/{run_id}/evidence", headers=alice.headers
    )
    assert [e["evidence_id"] for e in evidence.json()["items"]] == [evidence_id]
    history = await client.get(
        f"/api/v1/runs/{run_id}/event-history", headers=alice.headers
    )
    assert history.status_code == 200, history.text
    assert history.json()["items"] == [] and history.json()["has_more"] is False


async def test_run_detail_shows_verifier_rounds(client, db, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    planted_issue = "FIXTURE-ISSUE-7f3a"
    expected_rounds = [
        ("draft", 1, "revise", 1),
        ("draft", 2, "pass", 0),
        ("synthesis", 1, "pass", 0),
    ]

    run_id = await launch_run(client, alice, workflow_id="research.verified-synthesis")
    await wait_for_run(client, alice, run_id)

    artifacts_resp = await client.get(
        f"/api/v1/runs/{run_id}/artifacts", headers=alice.headers
    )
    assert artifacts_resp.status_code == 200, artifacts_resp.text
    report_artifact = next(
        item
        for item in artifacts_resp.json()["items"]
        if item["type"] == "research_report"
    )

    assert (
        sorted(
            (r["worker_id"], r["round"], r["verdict"], r["issue_count"])
            for r in report_artifact["verification_rounds"]
        )
        == expected_rounds
    ), report_artifact["verification_rounds"]
    assert {r["worker_id"] for r in report_artifact["verification_rounds"]} == {
        "draft",
        "synthesis",
    }

    narrative = report_artifact["content"]["synthesis"]["comprehensive_narrative"]
    assert "FIXTURE-SYNTHESIS-NARRATIVE" in narrative, narrative
    assert "[fixture:revised]" in narrative, narrative

    # Positive control for the plant in storage: metadata holds the planted
    # string both in verification_rounds and inside the raw stored content JSON.
    stored_row = await db.fetchrow(
        """SELECT content_sha256, metadata
           FROM agent_artifacts
           WHERE run_id = $1 AND kind = 'research_report'
           ORDER BY created_at DESC
           LIMIT 1""",
        run_id,
    )
    assert stored_row is not None, f"no stored research_report artifact for {run_id}"
    raw_metadata = (
        json.loads(stored_row["metadata"])
        if isinstance(stored_row["metadata"], str)
        else stored_row["metadata"]
    )
    assert planted_issue in json.dumps(raw_metadata.get("verification_rounds")), (
        "positive control failed: stored metadata.verification_rounds lacks planted issue"
    )
    stored_content_raw = raw_metadata.get("content")
    assert (
        isinstance(stored_content_raw, str) and planted_issue in stored_content_raw
    ), "positive control failed: stored metadata.content lacks planted issue"
    stored_content = json.loads(stored_content_raw)
    stored_sha256 = stored_row["content_sha256"]

    # Every read surface must omit the planted issue from its entire raw body.
    run_resp = await client.get(f"/api/v1/runs/{run_id}", headers=alice.headers)
    assert run_resp.status_code == 200, run_resp.text
    assert planted_issue not in run_resp.text, f"GET /runs/{run_id} leaked issue text"

    assert planted_issue not in artifacts_resp.text, (
        f"GET /runs/{run_id}/artifacts leaked issue text"
    )

    tasks_resp = await client.get(f"/api/v1/runs/{run_id}/tasks", headers=alice.headers)
    assert tasks_resp.status_code == 200, tasks_resp.text
    assert planted_issue not in tasks_resp.text, (
        f"GET /runs/{run_id}/tasks leaked issue text"
    )
    execution_id = tasks_resp.json()["items"][0]["task_key"]

    evals_resp = await client.get(
        f"/api/v1/runs/{run_id}/evaluations", headers=alice.headers
    )
    assert evals_resp.status_code == 200, evals_resp.text
    assert planted_issue not in evals_resp.text, (
        f"GET /runs/{run_id}/evaluations leaked issue text"
    )

    evidence_resp = await client.get(
        f"/api/v1/runs/{run_id}/evidence", headers=alice.headers
    )
    assert evidence_resp.status_code == 200, evidence_resp.text
    assert planted_issue not in evidence_resp.text, (
        f"GET /runs/{run_id}/evidence leaked issue text"
    )

    history_events: list[dict[str, Any]] = []
    cursor: str | None = None
    page_num = 0
    while True:
        page_num += 1
        params = {"cursor": cursor} if cursor else None
        hist_resp = await client.get(
            f"/api/v1/runs/{run_id}/event-history",
            headers=alice.headers,
            params=params,
        )
        assert hist_resp.status_code == 200, hist_resp.text
        assert planted_issue not in hist_resp.text, (
            f"GET /runs/{run_id}/event-history page {page_num} leaked issue text"
        )
        page_body = hist_resp.json()
        history_events.extend(page_body["items"])
        if not page_body["has_more"]:
            break
        cursor = page_body["next_cursor"]

    sse_resp = await client.get(f"/api/v1/runs/{run_id}/events", headers=alice.headers)
    assert sse_resp.status_code == 200, sse_resp.text
    assert "run.succeeded" in sse_resp.text, sse_resp.text
    assert planted_issue not in sse_resp.text, (
        f"GET /runs/{run_id}/events (SSE) leaked issue text"
    )

    exec_status_resp = await client.get(
        f"/api/v1/query/execution/{execution_id}/status", headers=alice.headers
    )
    assert exec_status_resp.status_code == 200, exec_status_resp.text
    assert planted_issue not in exec_status_resp.text, (
        f"GET /query/execution/{execution_id}/status leaked issue text"
    )

    exec_results_resp = await client.get(
        f"/api/v1/query/execution/{execution_id}/results", headers=alice.headers
    )
    assert exec_results_resp.status_code == 200, exec_results_resp.text
    assert planted_issue not in exec_results_resp.text, (
        f"GET /query/execution/{execution_id}/results leaked issue text"
    )

    # Project-bound run: durable-report branch and in-memory fallback branch.
    proj_resp = await client.post(
        "/api/v1/research/projects",
        headers={
            **alice.headers,
            "Idempotency-Key": f"j1-proj-{uuid.uuid4().hex[:12]}",
        },
        json={
            "title": "J1 verified project",
            "user_id": alice.user_id,
            "query": {
                "text": "Summarize sleep and memory",
                "domains": ["research"],
                "depth_level": "survey",
            },
            "workflow_id": "research.verified-synthesis",
        },
    )
    assert proj_resp.status_code == 201, proj_resp.text
    proj_body = proj_resp.json()
    project_id = proj_body["id"]
    proj_run_id = proj_body["metadata"]["run_id"]
    await wait_for_run(client, alice, proj_run_id)

    proj_durable_resp = await client.get(
        f"/api/v1/research/projects/{project_id}/results", headers=alice.headers
    )
    assert proj_durable_resp.status_code == 200, proj_durable_resp.text
    proj_durable_body = proj_durable_resp.json()
    assert "artifact_id" in proj_durable_body, proj_durable_body
    assert set(proj_durable_body["results"].get("verification", {})) == {
        "draft",
        "synthesis",
    }, proj_durable_body
    assert planted_issue not in proj_durable_resp.text, (
        f"GET /research/projects/{project_id}/results (durable) leaked issue text"
    )

    # Invalidate the durable report artifact so the route exercises its in-memory fallback.
    await db.execute(
        """UPDATE agent_artifacts
           SET status = 'invalidated'
           WHERE run_id = $1 AND kind = 'research_report'""",
        proj_run_id,
    )
    proj_fallback_resp = await client.get(
        f"/api/v1/research/projects/{project_id}/results", headers=alice.headers
    )
    assert proj_fallback_resp.status_code == 200, proj_fallback_resp.text
    proj_fallback_body = proj_fallback_resp.json()
    assert "artifact_id" not in proj_fallback_body, proj_fallback_body
    # A verified plan run populates execution.agent_results with worker output
    # (no verification map) and adds verification only to final_output, so the
    # fallback route selects agent_results here. The final_output fallback case
    # (empty agent_results with a verification map in final_output) is unreachable
    # from this live run and is covered in unit tests
    # (test_project_results_final_output_fallback_projects_verification_map).
    assert set(proj_fallback_body["results"]) == {"draft", "synthesis"}, (
        proj_fallback_body
    )
    assert "verification" not in proj_fallback_body["results"], proj_fallback_body
    assert planted_issue not in proj_fallback_resp.text, (
        f"GET /research/projects/{project_id}/results (fallback) leaked issue text"
    )

    # MCP get_research_results payload builder called in-process against the stored output.
    class _StoredExecutionBackend:
        async def get_execution_results(
            self, eid: str, *, organization_id: str | None = None
        ) -> dict[str, Any]:
            del eid, organization_id
            return stored_content

        async def get_execution_status(
            self, eid: str, *, organization_id: str | None = None
        ) -> Any:
            del eid, organization_id
            return SimpleNamespace(run_id=run_id)

    mcp_kernel = compose_application_research_kernel(_StoredExecutionBackend())  # type: ignore[arg-type]
    mcp_payload = await build_research_results_payload(
        mcp_kernel,
        execution_id,
        organization_id=alice.org_id,
        session_factory=None,
    )
    assert mcp_payload is not None
    assert planted_issue not in json.dumps(mcp_payload), (
        "MCP get_research_results payload builder leaked issue text"
    )

    # Run-bound report downloads (html, markdown, json).
    gen_resp = await client.post(
        "/api/v1/reports/generate",
        headers=alice.headers,
        json={
            "title": "J1 verified report",
            "query": "q",
            "run_id": run_id,
            "formats": ["html", "markdown", "json"],
        },
    )
    assert gen_resp.status_code == 202, gen_resp.text
    verified_report_id = gen_resp.json()["id"]
    assert await wait_for_report(db, verified_report_id) == "completed"
    for fmt in ("html", "markdown", "json"):
        dl_resp = await client.get(
            f"/api/v1/reports/{verified_report_id}/download/{fmt}",
            headers=alice.headers,
        )
        assert dl_resp.status_code == 200, dl_resp.text
        assert planted_issue not in dl_resp.text, (
            f"GET /reports/{verified_report_id}/download/{fmt} leaked issue text"
        )

    # Projected verification summary and digest semantics on /artifacts.
    projected_verification = report_artifact["content"]["verification"]
    assert set(projected_verification) == {"draft", "synthesis"}
    for worker_id in ("draft", "synthesis"):
        entry = projected_verification[worker_id]
        assert set(entry) == {"verdict", "rounds", "issue_count"}
        stored_rec = stored_content["verification"][worker_id]
        stored_issues = stored_rec.get("issues")
        assert entry == {
            "verdict": stored_rec["verdict"],
            "rounds": stored_rec["rounds"],
            "issue_count": len(stored_issues) if isinstance(stored_issues, list) else 0,
        }
    assert report_artifact["content_projection"] == "public"
    assert report_artifact["content_sha256"] == stored_sha256
    assert exec_results_resp.json()["verification"] == projected_verification
    assert mcp_payload["results"]["verification"] == projected_verification

    # Terminal event in event-history carries the same projected rounds.
    terminal_event = next(
        evt for evt in reversed(history_events) if evt["event_type"] == "run.succeeded"
    )
    assert (
        sorted(
            (r["worker_id"], r["round"], r["verdict"], r["issue_count"])
            for r in terminal_event["payload"]["verification_rounds"]
        )
        == expected_rounds
    ), terminal_event["payload"]

    # Cross-tenant isolation: Bob gets 404 on every read surface.
    for path in (
        f"/api/v1/runs/{run_id}/artifacts",
        f"/api/v1/runs/{run_id}/event-history",
        f"/api/v1/runs/{run_id}/events",
        f"/api/v1/query/execution/{execution_id}/status",
        f"/api/v1/query/execution/{execution_id}/results",
    ):
        bob_resp = await client.get(path, headers=bob.headers)
        assert bob_resp.status_code == 404, f"Bob saw {bob_resp.status_code} on {path}"


async def test_claim_verdicts_are_exposed(client, db, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    schemas = (await openapi(client, alice))["components"]["schemas"]
    assert any("claimsupport" in name.lower().replace("_", "") for name in schemas), (
        sorted(schemas)
    )

    run_id, evidence_id = await seed_run_with_evidence(db, alice.org_id)
    artifact_id = await db.fetchval(
        "SELECT snapshot_artifact_id FROM agent_evidence WHERE evidence_id = $1",
        evidence_id,
    )
    claim_support_id = f"p23-cs-{uuid.uuid4().hex[:12]}"
    await db.execute(
        """INSERT INTO agent_claim_supports (
             id, claim_support_id, run_id, artifact_id, claim_id,
             organization_id, claim_text, status, evidence_ids, evidence_count,
             absent_evidence_reason, evaluator_id, evaluator_version,
             producer_kind, explanation, evaluated_at, recorded_at)
           VALUES (
             gen_random_uuid(), $1, $2, $3, 'char:0-24', $4::uuid,
             'Fixture claim supported by stored evidence.', 'supported',
             $5::json, 1, NULL, 'fixture.claim_support', '1', 'system',
             'method=containment fixture=p23: labelled supported.', now(), now())""",
        claim_support_id,
        run_id,
        artifact_id,
        alice.org_id,
        json.dumps([evidence_id]),
    )

    evals = await client.get(
        f"/api/v1/runs/{run_id}/evaluations", headers=alice.headers
    )
    assert evals.status_code == 200, evals.text
    claim_supports = evals.json()["claim_supports"]
    assert len(claim_supports) == 1
    assert claim_supports[0]["claim_support_id"] == claim_support_id
    assert claim_supports[0]["status"] == "supported"
    assert claim_supports[0]["evidence_ids"] == [evidence_id]
    assert claim_supports[0]["producer_kind"] == "system"

    artifacts = await client.get(
        f"/api/v1/runs/{run_id}/artifacts", headers=alice.headers
    )
    assert artifacts.status_code == 200, artifacts.text
    assert any(
        c["claim_support_id"] == claim_support_id and c["evidence_ids"] == [evidence_id]
        for artifact in artifacts.json()["items"]
        for c in artifact["claims"]
    )

    assert (
        await client.get(f"/api/v1/runs/{run_id}/evaluations", headers=bob.headers)
    ).status_code == 404


async def test_report_is_generated_and_downloadable(client, db, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    run_id = await launch_run(client, alice)
    await wait_for_run(client, alice, run_id)
    await wait_for_supported_claims(client, alice, run_id)

    response = await client.post(
        "/api/v1/reports/generate",
        headers=alice.headers,
        json={
            "title": "J1",
            "query": "q",
            "run_id": run_id,
            "formats": ["html", "markdown", "json"],
        },
    )
    assert response.status_code == 202, response.text
    report_id = response.json()["id"]

    assert await wait_for_report(db, report_id) == "completed"
    fetched = await client.get(f"/api/v1/reports/{report_id}", headers=alice.headers)
    assert fetched.status_code == 200, fetched.text
    report_body = fetched.json()
    assert report_body["citation_binding"] == "run_bound", report_body
    citations = report_body["citations"]
    assert citations, report_body

    for citation in citations:
        evidence_id = citation["evidence_id"]
        excerpt_resp = await client.get(
            f"/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt",
            headers=alice.headers,
        )
        assert excerpt_resp.status_code == 200, excerpt_resp.text
        excerpt_body = excerpt_resp.json()
        assert excerpt_body["availability"] == "available", excerpt_body
        assert excerpt_body["content_sha256"] == citation["evidence_sha256"], (
            excerpt_body
        )
        assert excerpt_body["locator"] == citation["locator"], excerpt_body
        assert excerpt_body["excerpt"], excerpt_body

    # Control (a): no stored bytes -> unavailable.
    seeded_run_id, seeded_evidence_id = await seed_run_with_evidence(db, alice.org_id)
    ctrl_a = await client.get(
        f"/api/v1/runs/{seeded_run_id}/evidence/{seeded_evidence_id}/excerpt",
        headers=alice.headers,
    )
    assert ctrl_a.status_code == 200, ctrl_a.text
    assert ctrl_a.json()["availability"] == "unavailable", ctrl_a.json()

    # Controls (b) and (c) on a separate fixture run so the report's own evidence stays untouched.
    control_run = await launch_run(client, alice)
    await wait_for_run(client, alice, control_run)
    e0 = await db.fetchrow(
        """SELECT e.evidence_id, e.task_id, e.source_type, e.source_uri,
                  e.snapshot_artifact_id, e.content_sha256, e.locator,
                  e.locator_scheme, e.locator_start, e.locator_end, e.trust,
                  a.kind, a.media_type, a.storage_uri, a.status, a.trust AS art_trust,
                  a.producer
           FROM agent_evidence e
           JOIN agent_artifacts a ON a.artifact_id = e.snapshot_artifact_id
           WHERE e.run_id = $1 AND e.organization_id = $2::uuid
           ORDER BY e.recorded_at ASC
           LIMIT 1""",
        control_run,
        alice.org_id,
    )
    assert e0 is not None, f"control run {control_run} stored no evidence rows"

    e0_resp = await client.get(
        f"/api/v1/runs/{control_run}/evidence/{e0['evidence_id']}/excerpt",
        headers=alice.headers,
    )
    assert e0_resp.status_code == 200, e0_resp.text
    assert e0_resp.json()["availability"] == "available", e0_resp.json()
    assert e0_resp.json()["excerpt"], e0_resp.json()

    true_digest = e0["content_sha256"]
    bad_first = "1" if true_digest[0] != "1" else "2"
    mismatched_digest = bad_first + true_digest[1:]

    snap1_id = f"x1-snap1-{uuid.uuid4().hex[:12]}"
    e1_id = f"x1-e1-{uuid.uuid4().hex[:12]}"
    e2_id = f"x1-e2-{uuid.uuid4().hex[:12]}"
    e2_start = int(e0["locator_start"])
    e2_end = (
        int(e0["locator_end"]) - 1
        if int(e0["locator_end"]) - e2_start >= 2
        else int(e0["locator_end"]) + 1
    )
    e2_locator = f"{e0['locator_scheme']}:{e2_start}-{e2_end}"

    async with db.transaction():
        await db.execute(
            """INSERT INTO agent_artifacts (id, artifact_id, run_id, task_id,
                 organization_id, kind, media_type, storage_uri, content_sha256,
                 status, trust, producer, metadata, producer_kind, created_at,
                 updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3, $4::uuid, $5, $6, $7, $8,
                 $9, $10, $11, '{}'::json, 'system', now(), now())""",
            snap1_id,
            control_run,
            e0["task_id"],
            alice.org_id,
            e0["kind"],
            e0["media_type"],
            e0["storage_uri"],
            mismatched_digest,
            e0["status"],
            e0["art_trust"],
            e0["producer"],
        )
        # Control (b): readable snapshot, mismatched row digest (SNAP1 has D', E1 has D).
        await db.execute(
            """INSERT INTO agent_evidence (id, evidence_id, run_id, task_id,
                 organization_id, source_type, source_uri, snapshot_artifact_id,
                 content_sha256, locator, locator_scheme, locator_start,
                 locator_end, trust, producer_kind, parent_evidence_ids,
                 acquired_at)
               VALUES (gen_random_uuid(), $1, $2, $3, $4::uuid, $5, $6, $7,
                 $8, $9, $10, $11, $12, $13, 'system', '[]'::json, now())""",
            e1_id,
            control_run,
            e0["task_id"],
            alice.org_id,
            e0["source_type"],
            e0["source_uri"],
            snap1_id,
            true_digest,
            e0["locator"],
            e0["locator_scheme"],
            int(e0["locator_start"]),
            int(e0["locator_end"]),
            e0["trust"],
        )
        # Control (c): row digests agree (D' == D'), but stored bytes hash to D != D'.
        await db.execute(
            """INSERT INTO agent_evidence (id, evidence_id, run_id, task_id,
                 organization_id, source_type, source_uri, snapshot_artifact_id,
                 content_sha256, locator, locator_scheme, locator_start,
                 locator_end, trust, producer_kind, parent_evidence_ids,
                 acquired_at)
               VALUES (gen_random_uuid(), $1, $2, $3, $4::uuid, $5, $6, $7,
                 $8, $9, $10, $11, $12, $13, 'system', '[]'::json, now())""",
            e2_id,
            control_run,
            e0["task_id"],
            alice.org_id,
            e0["source_type"],
            e0["source_uri"],
            snap1_id,
            mismatched_digest,
            e2_locator,
            e0["locator_scheme"],
            e2_start,
            e2_end,
            e0["trust"],
        )

    ctrl_b = await client.get(
        f"/api/v1/runs/{control_run}/evidence/{e1_id}/excerpt",
        headers=alice.headers,
    )
    assert ctrl_b.status_code == 200, ctrl_b.text
    assert ctrl_b.json()["availability"] == "unavailable", ctrl_b.json()

    ctrl_c = await client.get(
        f"/api/v1/runs/{control_run}/evidence/{e2_id}/excerpt",
        headers=alice.headers,
    )
    assert ctrl_c.status_code == 200, ctrl_c.text
    assert ctrl_c.json()["availability"] == "unavailable", ctrl_c.json()

    # Positive control for (c): E0 (same bytes, true digest) is still available.
    e0_again = await client.get(
        f"/api/v1/runs/{control_run}/evidence/{e0['evidence_id']}/excerpt",
        headers=alice.headers,
    )
    assert e0_again.status_code == 200, e0_again.text
    assert e0_again.json()["availability"] == "available", e0_again.json()
    assert e0_again.json()["excerpt"], e0_again.json()

    md_dl = await client.get(
        f"/api/v1/reports/{report_id}/download/markdown", headers=alice.headers
    )
    assert md_dl.status_code == 200, md_dl.status_code
    html_dl = await client.get(
        f"/api/v1/reports/{report_id}/download/html", headers=alice.headers
    )
    assert html_dl.status_code == 200, html_dl.status_code
    for citation in citations:
        assert citation["in_text"] in html_dl.text, (
            f"missing citation {citation['in_text']!r} in HTML download"
        )

    # Cross-tenant isolation: Bob gets 404 on report, downloads, and excerpt.
    assert (
        await client.get(f"/api/v1/reports/{report_id}", headers=bob.headers)
    ).status_code == 404
    for fmt in ("markdown", "html", "json"):
        assert (
            await client.get(
                f"/api/v1/reports/{report_id}/download/{fmt}", headers=bob.headers
            )
        ).status_code == 404
    assert (
        await client.get(
            f"/api/v1/runs/{run_id}/evidence/{citations[0]['evidence_id']}/excerpt",
            headers=bob.headers,
        )
    ).status_code == 404
