"""J9: semantic memory recall, organization scoping, and GDPR erasure."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import asyncpg
import httpx
import pytest
import redis.asyncio as aioredis

from tests.e2e.journeys.harness import QDRANT_URL, REDIS_URL, Account

NewAccount = Callable[[str], Awaitable[Account]]

pytestmark = pytest.mark.e2e

COLLECTION = "cerebro_semantic"


async def _points(org_id: str) -> list[dict[str, Any]]:
    """Scroll all points in ``cerebro_semantic`` keyed to ``org_id``."""
    points: list[dict[str, Any]] = []
    offset: Any = None
    async with httpx.AsyncClient(base_url=QDRANT_URL, timeout=15.0) as qdrant:
        while True:
            body: dict[str, Any] = {
                "filter": {
                    "must": [
                        {
                            "key": "organization_id",
                            "match": {"value": org_id},
                        }
                    ]
                },
                "limit": 100,
                "with_payload": True,
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset
            response = await qdrant.post(
                f"/collections/{COLLECTION}/points/scroll", json=body
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            points.extend(result.get("points", []))
            offset = result.get("next_page_offset")
            if offset is None:
                break
    return points


async def _point_status(point_id: str) -> tuple[int, dict[str, Any] | None]:
    async with httpx.AsyncClient(base_url=QDRANT_URL, timeout=15.0) as qdrant:
        response = await qdrant.get(f"/collections/{COLLECTION}/points/{point_id}")
    if response.status_code == 200:
        return 200, response.json().get("result")
    return response.status_code, None


async def _store_semantic(
    client: httpx.AsyncClient, account: Account, content: str
) -> str:
    response = await client.post(
        "/api/v1/memory",
        headers=account.headers,
        json={"tier": "semantic", "content": content},
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def test_recall_returns_the_matching_entry_and_only_the_callers(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice, bob = await new_account("alice"), await new_account("bob")
    shared_content = f"Chloroplast photophosphorylation token {uuid.uuid4().hex[:8]}"
    other_content = f"Superconducting transmon coherence token {uuid.uuid4().hex[:8]}"

    alice_first = await _store_semantic(client, alice, shared_content)
    alice_second = await _store_semantic(client, alice, other_content)
    bob_entry = await _store_semantic(client, bob, shared_content)

    for query_text, expected_id in (
        (shared_content, alice_first),
        (other_content, alice_second),
    ):
        top = await client.get(
            "/api/v1/memory",
            headers=alice.headers,
            params={"tier": "semantic", "q": query_text, "limit": 1},
        )
        assert top.status_code == 200, top.text
        assert [item["id"] for item in top.json()["items"]] == [expected_id]

    broad = await client.get(
        "/api/v1/memory",
        headers=alice.headers,
        params={"tier": "semantic", "q": shared_content},
    )
    assert broad.status_code == 200, broad.text
    returned_ids = [item["id"] for item in broad.json()["items"]]
    assert alice_first in returned_ids, returned_ids
    assert set(returned_ids) <= {alice_first, alice_second}, returned_ids
    assert bob_entry not in returned_ids


async def test_semantic_points_are_keyed_by_organization(
    client: httpx.AsyncClient,
    new_account: NewAccount,
    record_property: Callable[[str, object], None],
) -> None:
    alice, bob = await new_account("alice"), await new_account("bob")
    c1 = f"Semantic organization keying alpha {uuid.uuid4().hex[:8]}"
    c2 = f"Semantic organization keying beta {uuid.uuid4().hex[:8]}"

    alice_1 = await _store_semantic(client, alice, c1)
    alice_2 = await _store_semantic(client, alice, c2)
    bob_1 = await _store_semantic(client, bob, c1)

    alice_points = await _points(alice.org_id)
    bob_points = await _points(bob.org_id)

    assert len(alice_points) == 2, alice_points
    assert len(bob_points) == 1, bob_points
    assert {str(p["payload"].get("item_id") or p["id"]) for p in alice_points} == {
        alice_1,
        alice_2,
    }
    assert {str(p["payload"].get("item_id") or p["id"]) for p in bob_points} == {bob_1}

    for point in alice_points:
        assert point["payload"]["organization_id"] == alice.org_id
    for point in bob_points:
        assert point["payload"]["organization_id"] == bob.org_id

    # Semantic tier stores payload content in plaintext (D11); record rather than fail.
    assert {point["payload"]["content"] for point in alice_points} == {c1, c2}
    assert bob_points[0]["payload"]["content"] == c1
    record_property("semantic_payload_content_storage", "plaintext")


async def test_gdpr_erasure_removes_the_users_points_and_spares_others(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    alice, bob = await new_account("alice"), await new_account("bob")
    await _store_semantic(client, alice, f"Alice private fact 1 {uuid.uuid4().hex[:8]}")
    await _store_semantic(client, alice, f"Alice private fact 2 {uuid.uuid4().hex[:8]}")
    bob_entry_id = await _store_semantic(
        client, bob, f"Bob private fact 1 {uuid.uuid4().hex[:8]}"
    )

    uploaded = await client.post(
        "/api/v1/documents",
        headers=alice.headers,
        files={"file": ("gdpr.txt", b"Alice uploaded document.\n", "text/plain")},
    )
    assert uploaded.status_code == 201, uploaded.text
    docs_before = await db.fetchval(
        "SELECT count(*) FROM uploaded_documents WHERE user_id = $1::uuid",
        alice.user_id,
    )
    assert docs_before == 1

    alice_ids = [str(p["id"]) for p in await _points(alice.org_id)]
    bob_ids = [str(p["id"]) for p in await _points(bob.org_id)]
    assert len(alice_ids) == 2, alice_ids
    assert len(bob_ids) == 1, bob_ids

    erased = await client.delete(
        f"/api/v1/users/{alice.user_id}/gdpr", headers=alice.headers
    )
    assert erased.status_code == 200, erased.text
    body = erased.json()
    assert body["erasure_status"] == "complete", body
    assert body["memory_purged"] is True, body

    not_erased = body["not_erased"]
    for store in ("audit_logs", "agent_runs", "agent_evidence"):
        assert store in not_erased, not_erased
        assert "retained" in not_erased[store], (store, not_erased[store])

    for pid in alice_ids:
        status_code, _ = await _point_status(pid)
        assert status_code == 404, (pid, status_code)
    for pid in bob_ids:
        status_code, _ = await _point_status(pid)
        assert status_code == 200, (pid, status_code)

    docs_after = await db.fetchval(
        "SELECT count(*) FROM uploaded_documents WHERE user_id = $1::uuid",
        alice.user_id,
    )
    assert docs_after == 0

    bob_list = await client.get(
        "/api/v1/memory", headers=bob.headers, params={"tier": "semantic"}
    )
    assert bob_list.status_code == 200, bob_list.text
    assert [item["id"] for item in bob_list.json()["items"]] == [bob_entry_id]


async def test_erasure_is_scoped_to_the_users_organization(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    await _store_semantic(
        client, alice, f"Alice org-scoped fact {uuid.uuid4().hex[:8]}"
    )

    alice_ids = [str(p["id"]) for p in await _points(alice.org_id)]
    assert len(alice_ids) == 1, alice_ids

    other_org_id = str(uuid.uuid4())
    assert other_org_id != alice.org_id
    seeded_id = str(uuid.uuid4())

    async with httpx.AsyncClient(base_url=QDRANT_URL, timeout=15.0) as qdrant:
        col_resp = await qdrant.get(f"/collections/{COLLECTION}")
        assert col_resp.status_code == 200, col_resp.text
        vector_size = int(
            col_resp.json()["result"]["config"]["params"]["vectors"]["size"]
        )
        assert vector_size > 0

        try:
            upsert = await qdrant.put(
                f"/collections/{COLLECTION}/points",
                params={"wait": "true"},
                json={
                    "points": [
                        {
                            "id": seeded_id,
                            "vector": [1.0] + [0.0] * (vector_size - 1),
                            "payload": {
                                "item_id": seeded_id,
                                "user_id": alice.user_id,
                                "organization_id": other_org_id,
                                "content": "same user in another organization",
                            },
                        }
                    ]
                },
            )
            assert upsert.status_code == 200, upsert.text

            before_status, _ = await _point_status(seeded_id)
            assert before_status == 200

            erased = await client.delete(
                f"/api/v1/users/{alice.user_id}/gdpr", headers=alice.headers
            )
            assert erased.status_code == 200, erased.text

            for pid in alice_ids:
                status_code, _ = await _point_status(pid)
                assert status_code == 404, (pid, status_code)

            after_status, after_point = await _point_status(seeded_id)
            assert after_status == 200
            assert after_point is not None
            assert after_point["payload"]["user_id"] == alice.user_id
            assert after_point["payload"]["organization_id"] == other_org_id
        finally:
            await qdrant.post(
                f"/collections/{COLLECTION}/points/delete",
                params={"wait": "true"},
                json={"points": [seeded_id]},
            )


async def test_erasure_revokes_tokens_independently_of_the_user_row(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    erased = await client.delete(
        f"/api/v1/users/{alice.user_id}/gdpr", headers=alice.headers
    )
    assert erased.status_code == 200, erased.text

    async with aioredis.from_url(REDIS_URL, decode_responses=True) as redis_client:
        marker = await redis_client.get(f"blacklist:user:{alice.user_id}")
    assert marker is not None and len(str(marker)) > 0, marker

    after = await client.get("/api/v1/memory", headers=alice.headers)
    assert after.status_code == 401, after.text


async def test_a_user_cannot_erase_another_user(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice, bob = await new_account("alice"), await new_account("bob")
    await _store_semantic(client, alice, f"Alice protected fact {uuid.uuid4().hex[:8]}")

    alice_ids = [str(p["id"]) for p in await _points(alice.org_id)]
    assert len(alice_ids) == 1, alice_ids

    forbidden = await client.delete(
        f"/api/v1/users/{alice.user_id}/gdpr", headers=bob.headers
    )
    assert forbidden.status_code == 403, forbidden.text

    remaining_ids = [str(p["id"]) for p in await _points(alice.org_id)]
    assert remaining_ids == alice_ids
    for pid in alice_ids:
        status_code, _ = await _point_status(pid)
        assert status_code == 200, (pid, status_code)
