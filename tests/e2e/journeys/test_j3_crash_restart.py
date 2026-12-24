"""J3: an interrupted run is marked honestly; restart is an explicit linked new run."""

import json
import uuid

import pytest

from tests.e2e.journeys.harness import create_project

pytestmark = pytest.mark.e2e


async def test_cancelled_project_is_recorded_as_cancelled(client, db, new_account):
    alice = await new_account("alice")
    project_id = await create_project(client, alice, "to cancel")

    cancelled = await client.post(
        f"/api/v1/research/projects/{project_id}/cancel", headers=alice.headers
    )
    assert cancelled.status_code == 204

    status = await db.fetchval(
        "SELECT status::text FROM research_projects WHERE id = $1::uuid", project_id
    )
    assert status.lower() == "cancelled"


async def test_interrupted_run_restarts_as_a_linked_new_run(client, db, new_account):
    alice = await new_account("alice")
    bob = await new_account("bob")

    interrupted_run_id = f"j3-interrupted-{uuid.uuid4().hex[:12]}"
    live_run_id = f"j3-live-{uuid.uuid4().hex[:12]}"
    foreign_run_id = f"j3-foreign-{uuid.uuid4().hex[:12]}"

    async with db.transaction():
        for run_id, org_id, user_id, run_status, reason in (
            (
                interrupted_run_id,
                alice.org_id,
                alice.user_id,
                "failed",
                "PROCESS_INTERRUPTED",
            ),
            (live_run_id, alice.org_id, alice.user_id, "running", None),
            (
                foreign_run_id,
                bob.org_id,
                bob.user_id,
                "failed",
                "PROCESS_INTERRUPTED",
            ),
        ):
            await db.execute(
                """INSERT INTO agent_runs (id, run_id, tenant_id, organization_id,
                     workflow_definition_id, workflow_definition_version,
                     routing_policy_id, routing_policy_version, idempotency_key,
                     requested_by, status, status_reason, started_at, completed_at,
                     created_at, updated_at)
                   VALUES (gen_random_uuid(), $1, $2, $3::uuid,
                     'research.single-worker', '1',
                     'research.single-worker.policy', '1', $1, $4, $5, $6,
                     now(), CASE WHEN $7 THEN now() ELSE NULL END,
                     now(), now())""",
                run_id,
                org_id,
                org_id,
                user_id,
                run_status,
                reason,
                run_status == "failed",
            )

    base_payload = {
        "workflow_id": "research.single-worker",
        "objective": "Summarize recent literature on sleep and memory",
        "dry_run": False,
    }

    # Restarting an interrupted run creates a linked new run.
    restart_key = f"j3-restart-{uuid.uuid4().hex[:12]}"
    restarted = await client.post(
        "/api/v1/runs",
        headers={**alice.headers, "Idempotency-Key": restart_key},
        json={**base_payload, "parent_run_id": interrupted_run_id},
    )
    assert restarted.status_code == 201, restarted.text
    restarted_body = restarted.json()
    new_run_id = restarted_body["run_id"]
    assert new_run_id != interrupted_run_id
    assert restarted_body["parent_run_id"] == interrupted_run_id

    snap_config = await db.fetchval(
        "SELECT configuration FROM agent_run_config_snapshots WHERE run_id = $1",
        new_run_id,
    )
    config = json.loads(snap_config) if isinstance(snap_config, str) else snap_config
    assert config["launch"]["parent_run_id"] == interrupted_run_id

    # Foreign parent returns nondisclosing 404.
    foreign = await client.post(
        "/api/v1/runs",
        headers={**alice.headers, "Idempotency-Key": f"j3-f-{uuid.uuid4().hex[:12]}"},
        json={**base_payload, "parent_run_id": foreign_run_id},
    )
    assert foreign.status_code == 404, foreign.text

    # Active/live parent returns 409.
    active = await client.post(
        "/api/v1/runs",
        headers={**alice.headers, "Idempotency-Key": f"j3-a-{uuid.uuid4().hex[:12]}"},
        json={**base_payload, "parent_run_id": live_run_id},
    )
    assert active.status_code == 409, active.text

    # Reusing the restart Idempotency-Key with a different parent conflicts (409).
    conflict = await client.post(
        "/api/v1/runs",
        headers={**alice.headers, "Idempotency-Key": restart_key},
        json={**base_payload, "parent_run_id": None},
    )
    assert conflict.status_code == 409, conflict.text
