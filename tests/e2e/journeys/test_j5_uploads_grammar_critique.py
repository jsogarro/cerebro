"""J5: manuscript upload, grammar findings, critique, upload as run evidence."""

import asyncio
import hashlib

import pytest

from tests.e2e.journeys.harness import seed_run

pytestmark = pytest.mark.e2e

MANUSCRIPT = b"We was testing the claim. The result are clear.\n"


def _missing(packet: str, what: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(
        strict=True, raises=AssertionError, reason=f"{packet}: {what}"
    )


async def test_manuscript_upload_is_stored(client, new_account):
    alice = await new_account("alice")
    response = await client.post(
        "/api/v1/documents",
        headers=alice.headers,
        files={"file": ("manuscript.txt", MANUSCRIPT, "text/plain")},
    )
    assert response.status_code == 201, response.status_code
    body = response.json()
    assert body["text_sha256"] == hashlib.sha256(MANUSCRIPT).hexdigest()
    assert body["char_count"] == len(MANUSCRIPT.decode())
    assert "text" not in body


@_missing("P22", "LanguageTool sidecar is not wired in the e2e stack yet")
async def test_grammar_findings_have_correct_slices(client, new_account):
    alice = await new_account("alice")
    uploaded = await client.post(
        "/api/v1/documents",
        headers=alice.headers,
        files={"file": ("manuscript.txt", MANUSCRIPT, "text/plain")},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]
    response = await client.get(
        f"/api/v1/documents/{document_id}/grammar",
        headers=alice.headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["findings"], body
    raw = MANUSCRIPT.decode()
    for finding in body["findings"]:
        assert raw[finding["raw_start"] : finding["raw_end"]] == finding["text"]


async def test_critique_runs_on_a_fixture_model(client, new_account):
    alice = await new_account("alice")
    config = (await client.get("/api/v1/critique-config", headers=alice.headers)).json()
    uploaded = await client.post(
        "/api/v1/documents",
        headers=alice.headers,
        files={"file": ("manuscript.txt", MANUSCRIPT, "text/plain")},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]

    consent = config["consents"][0]
    started = await client.post(
        f"/api/v1/documents/{document_id}/critiques",
        headers=alice.headers,
        json={
            "model_id": config["model_id"],
            "hosts": config["hosts"],
            "consent_text_version": consent["version"],
            "acknowledged": True,
        },
    )
    assert started.status_code == 202, started.text
    critique_id = started.json()["id"]

    critique = {}
    for _ in range(60):
        critique = (
            await client.get(f"/api/v1/critiques/{critique_id}", headers=alice.headers)
        ).json()
        if critique["status"] not in ("queued", "running"):
            break
        await asyncio.sleep(0.5)
    assert critique["status"] == "succeeded", critique
    assert critique["findings"]
    # Offsets are located by the service from the document, so the quote and its
    # position must be the ones the fixture model named, not merely self-consistent.
    quote = "We was testing the claim."
    assert {
        (f["quote"], f["raw_start"], f["raw_end"]) for f in critique["findings"]
    } == {(quote, 0, len(quote))}


async def test_upload_is_usable_as_run_evidence(client, db, new_account):
    alice = await new_account("alice")
    uploaded = await client.post(
        "/api/v1/documents",
        headers=alice.headers,
        files={"file": ("manuscript.txt", MANUSCRIPT, "text/plain")},
    )
    assert uploaded.status_code == 201, uploaded.text
    doc = uploaded.json()
    document_id = doc["id"]
    expected_digest = hashlib.sha256(MANUSCRIPT).hexdigest()
    assert doc["text_sha256"] == expected_digest

    run_id = await seed_run(db, alice.org_id, status="running")

    attached = await client.post(
        f"/api/v1/documents/{document_id}/evidence",
        headers=alice.headers,
        json={"run_id": run_id},
    )
    assert attached.status_code == 201, attached.text
    assert attached.headers.get("cache-control") == "no-store"
    attached_body = attached.json()
    assert attached_body["content_sha256"] == expected_digest
    assert attached_body["trust"] == "user_supplied"
    assert attached_body["source_status"] == "available"
    assert MANUSCRIPT.decode().strip() not in attached.text

    replay = await client.post(
        f"/api/v1/documents/{document_id}/evidence",
        headers=alice.headers,
        json={"run_id": run_id},
    )
    assert replay.status_code == 200, replay.text
    assert replay.json()["evidence_id"] == attached_body["evidence_id"]

    evidence_before = await client.get(
        f"/api/v1/runs/{run_id}/evidence",
        headers=alice.headers,
    )
    assert evidence_before.status_code == 200, evidence_before.text
    items_before = evidence_before.json()["items"]
    assert len(items_before) == 1
    assert items_before[0]["evidence_id"] == attached_body["evidence_id"]
    assert items_before[0]["content_sha256"] == expected_digest
    assert items_before[0]["trust"] == "user_supplied"
    assert items_before[0]["source_status"] == "available"

    deleted = await client.delete(
        f"/api/v1/documents/{document_id}",
        headers=alice.headers,
    )
    assert deleted.status_code == 204, deleted.text

    evidence_after = await client.get(
        f"/api/v1/runs/{run_id}/evidence",
        headers=alice.headers,
    )
    assert evidence_after.status_code == 200, evidence_after.text
    items_after = evidence_after.json()["items"]
    assert len(items_after) == 1
    assert items_after[0]["evidence_id"] == attached_body["evidence_id"]
    assert items_after[0]["content_sha256"] == expected_digest
    assert items_after[0]["source_status"] == "source_purged"
