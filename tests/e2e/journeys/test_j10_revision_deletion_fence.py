"""J10: document revision acceptance, deletion fences, and cross-org isolation."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any

import asyncpg
import httpx
import pytest

from tests.e2e.journeys.harness import (
    PASSWORD,
    Account,
    control_headers,
    record_secret,
)

NewAccount = Callable[[str], Awaitable[Account]]

pytestmark = pytest.mark.e2e

MANUSCRIPT = b"We was testing the claim. The result are clear.\n"
EXPECTED_REVISED = "We were testing the claim. The result are clear.\n"
EXPECTED_REPLACEMENT = "We were testing the claim."


async def _barrier_reset(client: httpx.AsyncClient) -> dict[str, Any]:
    resp = await client.post(
        "/__e2e__/revision-barrier/reset", headers=control_headers()
    )
    assert resp.status_code == 200, resp.text
    return dict(resp.json())


async def _barrier_arm(client: httpx.AsyncClient, hold: str) -> dict[str, Any]:
    resp = await client.post(
        "/__e2e__/revision-barrier/arm",
        headers=control_headers(),
        json={"hold": hold},
    )
    assert resp.status_code == 200, resp.text
    return dict(resp.json())


async def _barrier_status(client: httpx.AsyncClient) -> dict[str, Any]:
    resp = await client.get("/__e2e__/revision-barrier", headers=control_headers())
    assert resp.status_code == 200, resp.text
    return dict(resp.json())


async def _barrier_release(client: httpx.AsyncClient) -> dict[str, Any]:
    resp = await client.post(
        "/__e2e__/revision-barrier/release", headers=control_headers()
    )
    assert resp.status_code == 200, resp.text
    return dict(resp.json())


def _revision_task_name(critique_id: str, revision_id: str) -> str:
    return f"revision:{critique_id}:{revision_id}"


def _active_tasks(barrier: dict[str, Any]) -> list[str]:
    tasks = barrier["active_revision_tasks"]
    assert isinstance(tasks, list), barrier
    return [str(name) for name in tasks]


async def _wait_for_task_end(
    client: httpx.AsyncClient, task_name: str, timeout_s: float = 30.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = await _barrier_status(client)
        if task_name not in _active_tasks(last):
            return last
        await asyncio.sleep(0.1)
    raise TimeoutError(
        f"revision task {task_name!r} still active after {timeout_s}s: {last}"
    )


async def _wait_for_barrier_and_running(
    client: httpx.AsyncClient,
    account: Account,
    revision_id: str,
    role: str,
    *,
    task_name: str,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    entered_key = f"{role}_entered"
    blocked_key = f"{role}_blocked"
    deadline = time.monotonic() + timeout_s
    last_barrier: dict[str, Any] = {}
    last_status: str | None = None
    while time.monotonic() < deadline:
        last_barrier = await _barrier_status(client)
        tasks = _active_tasks(last_barrier)
        rev_resp = await client.get(
            f"/api/v1/revisions/{revision_id}", headers=account.headers
        )
        if rev_resp.status_code == 200:
            last_status = str(rev_resp.json().get("status"))
        if (
            last_barrier[entered_key] == 1
            and last_barrier[blocked_key] is True
            and task_name in tasks
            and last_status == "running"
        ):
            return last_barrier
        await asyncio.sleep(0.1)
    raise TimeoutError(
        f"revision {revision_id} did not hold at {role} with active task {task_name!r} "
        f"within {timeout_s}s; barrier={last_barrier}, status={last_status!r}"
    )


async def _upload_and_critique(
    client: httpx.AsyncClient, account: Account
) -> tuple[str, str, dict[str, Any]]:
    config_resp = await client.get("/api/v1/critique-config", headers=account.headers)
    assert config_resp.status_code == 200, config_resp.text
    config = config_resp.json()

    uploaded = await client.post(
        "/api/v1/documents",
        headers=account.headers,
        files={"file": ("manuscript.txt", MANUSCRIPT, "text/plain")},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = str(uploaded.json()["id"])

    consent = config["consents"][0]
    started = await client.post(
        f"/api/v1/documents/{document_id}/critiques",
        headers=account.headers,
        json={
            "model_id": config["model_id"],
            "hosts": config["hosts"],
            "consent_text_version": consent["version"],
            "acknowledged": True,
        },
    )
    assert started.status_code == 202, started.text
    critique_id = str(started.json()["id"])

    deadline = time.monotonic() + 30.0
    critique: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = await client.get(
            f"/api/v1/critiques/{critique_id}", headers=account.headers
        )
        assert resp.status_code == 200, resp.text
        critique = resp.json()
        if critique["status"] not in ("queued", "running"):
            break
        await asyncio.sleep(0.2)
    assert critique.get("status") == "succeeded", critique
    assert critique.get("findings"), critique
    return document_id, critique_id, config


def _valid_revision_payload(config: dict[str, Any]) -> dict[str, Any]:
    rev_cfg = config["revision"]
    return {
        "consent": {
            "model_id": rev_cfg["model_id"],
            "hosts": rev_cfg["hosts"],
            "consent_text_version": rev_cfg["consent"]["version"],
            "includes_similarity_check": False,
            "acknowledged": True,
        },
        "similarity_check_id": None,
    }


async def _start_revision(
    client: httpx.AsyncClient,
    account: Account,
    critique_id: str,
    payload: dict[str, Any],
) -> str:
    started = await client.post(
        f"/api/v1/critiques/{critique_id}/revisions",
        headers=account.headers,
        json=payload,
    )
    assert started.status_code == 202, started.text
    return str(started.json()["id"])


async def _poll_revision_terminal(
    client: httpx.AsyncClient,
    account: Account,
    revision_id: str,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = await client.get(
            f"/api/v1/revisions/{revision_id}", headers=account.headers
        )
        assert resp.status_code == 200, resp.text
        last = dict(resp.json())
        if last.get("status") not in ("queued", "running"):
            return last
        await asyncio.sleep(0.2)
    raise TimeoutError(
        f"revision {revision_id} did not reach terminal status within {timeout_s}s: {last}"
    )


async def test_revision_applies_only_the_accepted_edit(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    await _barrier_reset(client)
    alice = await new_account("alice")
    _document_id, critique_id, config = await _upload_and_critique(client, alice)

    mismatch = await client.post(
        f"/api/v1/critiques/{critique_id}/revisions",
        headers=alice.headers,
        json={
            "consent": {
                "model_id": config["model_id"],
                "hosts": config["hosts"],
                "consent_text_version": "wrong",
                "includes_similarity_check": False,
                "acknowledged": True,
            },
            "similarity_check_id": None,
        },
    )
    assert mismatch.status_code == 409, mismatch.text
    error = mismatch.json()["error"]
    assert error["code"] == "consent_mismatch", error
    server_values = error["details"]

    revision_id = await _start_revision(
        client,
        alice,
        critique_id,
        {
            "consent": {
                "model_id": server_values["model_id"],
                "hosts": server_values["hosts"],
                "consent_text_version": server_values["consent_text_versions"][0],
                "includes_similarity_check": server_values["includes_similarity_check"],
                "acknowledged": True,
            },
            "similarity_check_id": None,
        },
    )

    revision = await _poll_revision_terminal(client, alice, revision_id)
    assert revision["status"] == "succeeded", revision

    accepted = [item for item in revision["items"] if item["outcome"] == "accepted"]
    assert len(accepted) == 1, revision["items"]
    assert accepted[0]["replacement"] == EXPECTED_REPLACEMENT

    revised = await client.get(
        f"/api/v1/revisions/{revision_id}/revised", headers=alice.headers
    )
    assert revised.status_code == 200, revised.text
    assert revised.text == EXPECTED_REVISED
    assert revised.headers.get("cache-control") == "no-store"
    assert revised.headers.get("x-content-type-options") == "nosniff"

    tracked = await client.get(
        f"/api/v1/revisions/{revision_id}/tracked", headers=alice.headers
    )
    assert tracked.status_code == 200, tracked.text
    assert tracked.headers.get("cache-control") == "no-store"
    assert tracked.headers.get("x-content-type-options") == "nosniff"


@pytest.mark.timeout(90)
async def test_deleting_the_document_while_a_revision_is_running_leaves_nothing_readable(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    await _barrier_reset(client)
    try:
        alice = await new_account("alice")
        document_id, critique_id, config = await _upload_and_critique(client, alice)

        await _barrier_arm(client, "generator")
        revision_id = await _start_revision(
            client, alice, critique_id, _valid_revision_payload(config)
        )
        task_name = _revision_task_name(critique_id, revision_id)
        await _wait_for_barrier_and_running(
            client, alice, revision_id, "generator", task_name=task_name
        )

        deleted = await client.delete(
            f"/api/v1/documents/{document_id}", headers=alice.headers
        )
        assert deleted.status_code == 204, deleted.text

        await _barrier_release(client)
        barrier = await _wait_for_task_end(client, task_name)
        assert barrier["verifier_calls"] == 0, barrier

        after = await client.get(
            f"/api/v1/revisions/{revision_id}", headers=alice.headers
        )
        assert after.status_code == 404, after.text

        item_count = await db.fetchval(
            "SELECT count(*) FROM revision_items WHERE revision_id = $1::uuid",
            revision_id,
        )
        assert item_count == 0
    finally:
        await _barrier_reset(client)


@pytest.mark.timeout(90)
async def test_the_provider_call_fence_stops_the_next_call(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    await _barrier_reset(client)
    try:
        alice = await new_account("alice")
        document_id, critique_id, config = await _upload_and_critique(client, alice)

        await _barrier_arm(client, "generator")
        revision_id = await _start_revision(
            client, alice, critique_id, _valid_revision_payload(config)
        )
        task_name = _revision_task_name(critique_id, revision_id)
        await _wait_for_barrier_and_running(
            client, alice, revision_id, "generator", task_name=task_name
        )

        # Bump deletion_generation directly while keeping the document and revision rows.
        await db.execute(
            "UPDATE uploaded_documents SET deletion_generation = deletion_generation + 1 "
            "WHERE id = $1::uuid",
            document_id,
        )

        await _barrier_release(client)
        barrier = await _wait_for_task_end(client, task_name)

        assert barrier["verifier_calls"] == 0, barrier
        assert barrier["generator_calls"] == 1, barrier

        row = await db.fetchrow(
            "SELECT status, status_reason FROM document_revisions WHERE id = $1::uuid",
            revision_id,
        )
        assert row is not None
        assert row["status"] == "failed", dict(row)
        assert row["status_reason"] == "interrupted", dict(row)

        rev_resp = await client.get(
            f"/api/v1/revisions/{revision_id}", headers=alice.headers
        )
        assert rev_resp.status_code == 200, rev_resp.text
        rev_body = rev_resp.json()
        assert rev_body["status"] == "failed", rev_body
        assert rev_body["status_reason"] == "interrupted", rev_body

        item_count = await db.fetchval(
            "SELECT count(*) FROM revision_items WHERE revision_id = $1::uuid",
            revision_id,
        )
        assert item_count == 0
    finally:
        await _barrier_reset(client)


@pytest.mark.timeout(90)
async def test_the_commit_checks_discard_a_completed_result(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    await _barrier_reset(client)
    try:
        alice = await new_account("alice")
        document_id, critique_id, config = await _upload_and_critique(client, alice)

        # Hold inside the verifier (the last provider call), after its pre-call fence passed.
        await _barrier_arm(client, "verifier")
        revision_id = await _start_revision(
            client, alice, critique_id, _valid_revision_payload(config)
        )
        task_name = _revision_task_name(critique_id, revision_id)
        before = await _wait_for_barrier_and_running(
            client, alice, revision_id, "verifier", task_name=task_name
        )
        gen_before = before["generator_calls"]
        ver_before = before["verifier_calls"]
        assert gen_before == 1 and ver_before == 1, before

        await db.execute(
            "UPDATE uploaded_documents SET deletion_generation = deletion_generation + 1 "
            "WHERE id = $1::uuid",
            document_id,
        )

        await _barrier_release(client)
        after = await _wait_for_task_end(client, task_name)

        item_count = await db.fetchval(
            "SELECT count(*) FROM revision_items WHERE revision_id = $1::uuid",
            revision_id,
        )
        assert item_count == 0

        # Commit rejection rolls back without writing a terminal status.
        row = await db.fetchrow(
            "SELECT status, completed_at FROM document_revisions WHERE id = $1::uuid",
            revision_id,
        )
        assert row is not None
        assert row["status"] == "running", dict(row)
        assert row["completed_at"] is None, dict(row)

        rev_resp = await client.get(
            f"/api/v1/revisions/{revision_id}", headers=alice.headers
        )
        assert rev_resp.status_code == 200, rev_resp.text
        assert rev_resp.json()["status"] != "succeeded", rev_resp.json()

        assert after["generator_calls"] == gen_before, after
        assert after["verifier_calls"] == ver_before, after

        doc_resp = await client.get(
            f"/api/v1/documents/{document_id}", headers=alice.headers
        )
        assert doc_resp.status_code == 200, doc_resp.text
    finally:
        await _barrier_reset(client)


async def _same_org_account(
    client: httpx.AsyncClient,
    db: asyncpg.Connection,
    new_account: NewAccount,
    org_id: str,
    prefix: str,
) -> Account:
    account = await new_account(prefix)
    await db.execute(
        "UPDATE users SET organization_id = $1::uuid WHERE id = $2::uuid",
        org_id,
        account.user_id,
    )
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": account.email, "password": PASSWORD},
    )
    assert login.status_code == 200, login.text
    tokens = login.json()["tokens"]
    token = str(tokens["access_token"])
    record_secret(token)
    if tokens.get("refresh_token"):
        record_secret(str(tokens["refresh_token"]))
    payload = token.split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    assert claims["organization_id"] == org_id, claims
    return Account(
        email=account.email,
        user_id=account.user_id,
        org_id=org_id,
        headers={"Authorization": f"Bearer {token}"},
        token=token,
    )


async def test_revisions_are_invisible_across_organizations(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    await _barrier_reset(client)
    alice, bob = await new_account("alice"), await new_account("bob")
    coworker = await _same_org_account(client, db, new_account, alice.org_id, "carol")
    assert coworker.org_id == alice.org_id and coworker.user_id != alice.user_id

    _document_id, critique_id, config = await _upload_and_critique(client, alice)
    payload = _valid_revision_payload(config)
    revision_id = await _start_revision(client, alice, critique_id, payload)
    revision = await _poll_revision_terminal(client, alice, revision_id)
    assert revision["status"] == "succeeded", revision

    routes: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
        ("POST", f"/api/v1/critiques/{critique_id}/revisions", payload),
        ("GET", f"/api/v1/critiques/{critique_id}/revisions", None),
        ("GET", f"/api/v1/revisions/{revision_id}", None),
        ("GET", f"/api/v1/revisions/{revision_id}/tracked", None),
        ("GET", f"/api/v1/revisions/{revision_id}/revised", None),
        ("DELETE", f"/api/v1/revisions/{revision_id}", None),
    )
    for caller in (bob, coworker):
        for method, path, body in routes:
            resp = await client.request(method, path, headers=caller.headers, json=body)
            assert resp.status_code == 404, (
                caller.email,
                method,
                path,
                resp.status_code,
                resp.text,
            )

    own = await client.get(f"/api/v1/revisions/{revision_id}", headers=alice.headers)
    assert own.status_code == 200, own.text
