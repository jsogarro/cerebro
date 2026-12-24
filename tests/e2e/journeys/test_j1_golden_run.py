"""J1: sign in, find a workflow, start a live run against fixture providers, inspect it, produce a report.

Steps that main cannot serve yet are strict defect records, one per step, each
failing on the assertion that checks the missing feature.
"""

import asyncio
import json
import uuid

import pytest

from tests.e2e.journeys.harness import (
    create_project,
    openapi,
    seed_run_with_evidence,
)

pytestmark = pytest.mark.e2e


def _missing(packet: str, what: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(
        strict=True, raises=AssertionError, reason=f"{packet}: {what}"
    )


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


@_missing("P13", "verifier rounds are not recorded, so run detail cannot show them")
async def test_run_detail_shows_verifier_rounds(client, db, new_account):
    alice = await new_account("alice")
    run_id, _ = await seed_run_with_evidence(db, alice.org_id)
    tasks = (
        await client.get(f"/api/v1/runs/{run_id}/tasks", headers=alice.headers)
    ).json()["items"]
    assert any(task["task_type"] == "verifier_round" for task in tasks), [
        task["task_type"] for task in tasks
    ]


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


@_missing("P06", "the report exposes no citations bound to stored evidence")
async def test_report_is_generated_and_downloadable(client, db, new_account):
    alice = await new_account("alice")
    project_id = await create_project(client, alice, "report source")
    response = await client.post(
        "/api/v1/reports/generate",
        headers=alice.headers,
        json={
            "title": "J1",
            "query": "q",
            "project_id": project_id,
            "user_id": alice.user_id,
        },
    )
    assert response.status_code == 202, response.text
    report_id = response.json()["id"]

    status = "pending"
    for _ in range(20):
        status = await db.fetchval(
            "SELECT generation_status FROM generated_reports WHERE id = $1::uuid",
            report_id,
        )
        if status != "pending":
            break
        await asyncio.sleep(1)
    assert status == "completed", status
    fetched = await client.get(f"/api/v1/reports/{report_id}", headers=alice.headers)
    assert fetched.status_code == 200, fetched.status_code
    downloaded = await client.get(
        f"/api/v1/reports/{report_id}/download/markdown", headers=alice.headers
    )
    assert downloaded.status_code == 200, downloaded.status_code
    citations = fetched.json().get("citations")
    assert citations and all(c.get("evidence_id") for c in citations), fetched.text
    pytest.fail("citations landed: assert each evidence_id resolves to stored evidence")
