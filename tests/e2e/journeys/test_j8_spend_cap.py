"""J8: daily spend cap stops launches at the cap (counting unknown spend), and /costs matches the journal."""

import uuid
from decimal import Decimal

import pytest

from tests.e2e.journeys.harness import require_operation, require_path_containing

pytestmark = pytest.mark.e2e


async def test_run_is_refused_at_the_daily_cap_and_ledger_matches(
    client, db, new_account
):
    alice = await new_account("alice")
    bob = await new_account("bob")

    await require_path_containing(client, alice, "/costs")
    await require_operation(client, alice, "GET", "/api/v1/costs")

    initial = await client.get("/api/v1/costs", headers=alice.headers)
    assert initial.status_code == 200, initial.text
    initial_body = initial.json()
    assert Decimal(initial_body["total_counted_cost_usd"]) == Decimal("0")
    assert initial_body["runs"] == []

    daily_limit = Decimal(initial_body["daily_budget_limit_usd"])
    assert daily_limit > Decimal("0")

    # Settled spend alone is 60% of the cap; unknown spend adds 40% so total == cap.
    known_cost = (daily_limit * Decimal("0.60")).quantize(Decimal("0.00000001"))
    unknown_cost = (daily_limit - known_cost).quantize(Decimal("0.00000001"))
    run_known = f"j8-known-{uuid.uuid4().hex[:10]}"
    run_unknown = f"j8-unknown-{uuid.uuid4().hex[:10]}"
    digest = "a" * 64

    async with db.transaction():
        await db.execute(
            """INSERT INTO model_call_reservations (
                 id, organization_id, call_id, owner_kind, owner_id,
                 price_digest, reserved_tokens, reserved_cost_usd,
                 dispatch_state, settlement_state, actual_tokens, actual_cost_usd,
                 created_at, settled_at
               ) VALUES (
                 gen_random_uuid(), $1::uuid, $2, 'research_run', $3,
                 $4, 1200, $5, 'may_have_sent', 'settled_known', 1200, $5,
                 now(), now()
               )""",
            alice.org_id,
            f"j8-call-known-{uuid.uuid4().hex[:10]}",
            run_known,
            digest,
            known_cost,
        )
        await db.execute(
            """INSERT INTO model_call_reservations (
                 id, organization_id, call_id, owner_kind, owner_id,
                 price_digest, reserved_tokens, reserved_cost_usd,
                 dispatch_state, settlement_state, actual_tokens, actual_cost_usd,
                 created_at, settled_at
               ) VALUES (
                 gen_random_uuid(), $1::uuid, $2, 'research_run', $3,
                 $4, 800, $5, 'may_have_sent', 'settled_unknown', NULL, NULL,
                 now(), now()
               )""",
            alice.org_id,
            f"j8-call-unknown-{uuid.uuid4().hex[:10]}",
            run_unknown,
            digest,
            unknown_cost,
        )

    # /api/v1/costs matches the durable journal for Alice and isolates Bob.
    alice_costs = await client.get("/api/v1/costs", headers=alice.headers)
    assert alice_costs.status_code == 200, alice_costs.text
    alice_body = alice_costs.json()
    journal_sum = await db.fetchval(
        """SELECT COALESCE(SUM(
             CASE settlement_state
               WHEN 'settled_known' THEN actual_cost_usd
               WHEN 'settled_unknown' THEN reserved_cost_usd
               WHEN 'open' THEN reserved_cost_usd
               ELSE 0
             END
           ), 0)
           FROM model_call_reservations
           WHERE organization_id = $1::uuid
             AND created_at >= date_trunc('day', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'""",
        alice.org_id,
    )
    assert Decimal(alice_body["settled_cost_usd"]) == known_cost
    assert Decimal(alice_body["unknown_cost_usd"]) == unknown_cost
    assert Decimal(alice_body["total_counted_cost_usd"]) == Decimal(str(journal_sum))
    assert alice_body["cap_exceeded"] is True
    assert {r["owner_id"] for r in alice_body["runs"]} >= {run_known, run_unknown}

    bob_costs = await client.get("/api/v1/costs", headers=bob.headers)
    assert bob_costs.status_code == 200, bob_costs.text
    bob_body = bob_costs.json()
    assert Decimal(bob_body["total_counted_cost_usd"]) == Decimal("0")
    assert bob_body["runs"] == []

    # Alice's launch is refused at the daily cap with 429 and zero new agent_runs rows.
    alice_idem = f"j8-refused-{uuid.uuid4().hex[:12]}"
    refused = await client.post(
        "/api/v1/runs",
        headers={**alice.headers, "Idempotency-Key": alice_idem},
        json={
            "workflow_id": "research.single-worker",
            "objective": "Summarize recent literature on sleep and memory",
            "dry_run": False,
        },
    )
    assert refused.status_code == 429, refused.text
    assert refused.json()["error"]["code"] == "DAILY_SPEND_CAP_EXCEEDED"
    stored = await db.fetchval(
        "SELECT count(*) FROM agent_runs WHERE idempotency_key = $1",
        alice_idem,
    )
    assert stored == 0

    # Bob is unaffected by Alice's daily spend cap.
    bob_launch = await client.post(
        "/api/v1/runs",
        headers={**bob.headers, "Idempotency-Key": f"j8-ok-{uuid.uuid4().hex[:12]}"},
        json={
            "workflow_id": "research.single-worker",
            "objective": "Summarize recent literature on sleep and memory",
            "dry_run": False,
        },
    )
    assert bob_launch.status_code == 201, bob_launch.text
