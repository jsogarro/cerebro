"""Shared plumbing for the journey suite.

Journeys talk to a running stack over HTTP and read its database directly, so
an outcome is proved by a row or a response body, not by a status code alone.
"""

import asyncio
import base64
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from src.core.contracts.states import TERMINAL_RUN_STATUSES, RunStatus

_REPO_ROOT = Path(__file__).resolve().parents[3]

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000")
# DATABASE_URL is deliberately not read: tests/conftest.py points it at SQLite.
DATABASE_DSN = os.environ.get(
    "E2E_DATABASE_URL", "postgresql://research:research123@localhost:5432/research_db"
)
STACK_ID = os.environ.get("E2E_STACK_ID", "default")
APP_DATABASE_DSN = os.environ.get(
    "E2E_APP_DATABASE_URL",
    "postgresql://cerebro_app:app-dev-only@localhost:5432/research_db",
)
REDIS_URL = os.environ.get("E2E_REDIS_URL", "redis://localhost:6379/0")
QDRANT_URL = os.environ.get("E2E_QDRANT_URL", "http://localhost:6333")
SINK_URL = os.environ.get("E2E_OTLP_SINK_URL", "http://localhost:4319")
PASSWORD = "Xy9!zAbCdEfG"


class ControlTokenUnavailableError(RuntimeError):
    """Raised when neither E2E_CONTROL_TOKEN nor the token handoff file provides a token."""


ControlTokenUnavailable = ControlTokenUnavailableError


def control_token() -> str:
    """Resolve the e2e control token lazily from env or handoff file."""
    env_val = os.environ.get("E2E_CONTROL_TOKEN", "").strip()
    if env_val:
        return env_val

    token_file = Path(
        os.environ.get("E2E_CONTROL_TOKEN_FILE", str(_REPO_ROOT / ".e2e-run" / "token"))
    )
    if token_file.is_file():
        file_val = token_file.read_text(encoding="utf-8").strip()
        if file_val:
            return file_val

    raise ControlTokenUnavailable(
        f"E2E control token unavailable: E2E_CONTROL_TOKEN is unset and "
        f"{token_file} does not exist or is empty"
    )


def control_headers() -> dict[str, str]:
    return {"X-E2E-Control-Token": control_token()}


def record_secret(value: str) -> None:
    """Append a credential value to the proof-bundle needles file when configured."""
    needles_dir = os.environ.get("E2E_NEEDLES_DIR", "").strip()
    if not needles_dir or not value:
        return
    target = Path(needles_dir) / "python.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(value + "\n")


@dataclass(frozen=True)
class Account:
    email: str
    user_id: str
    org_id: str
    headers: dict[str, str]
    token: str


def _jwt_claims(token: str) -> dict[str, Any]:
    payload = token.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))


async def register(client: httpx.AsyncClient, prefix: str) -> Account:
    """Register a fresh user; every registration gets its own organization."""
    suffix = uuid.uuid4().hex[:8]
    response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": f"{prefix}_{suffix}@example.com",
            "username": f"{prefix}_{suffix}",
            "password": PASSWORD,
            "confirm_password": PASSWORD,
            "accept_terms": True,
        },
    )
    assert response.status_code == 201, response.text
    body = response.json()
    tokens = body["tokens"]
    token = tokens["access_token"]
    record_secret(PASSWORD)
    record_secret(token)
    if tokens.get("refresh_token"):
        record_secret(tokens["refresh_token"])
    org_id = _jwt_claims(token)["organization_id"]
    assert org_id, "registration issued a token without an organization claim"
    return Account(
        email=body["user"]["email"],
        user_id=body["user"]["id"],
        org_id=org_id,
        headers={"Authorization": f"Bearer {token}"},
        token=token,
    )


async def launch_run(
    client: httpx.AsyncClient,
    account: Account,
    *,
    workflow_id: str = "research.single-worker",
    objective: str = "Summarize recent literature on sleep and memory",
) -> str:
    """Launch a live run served by the stack's fixture providers."""
    response = await client.post(
        "/api/v1/runs",
        headers={**account.headers, "Idempotency-Key": f"e2e-{uuid.uuid4().hex[:12]}"},
        json={
            "workflow_id": workflow_id,
            "objective": objective,
            "dry_run": False,
        },
    )
    if response.status_code != 201:
        raise AssertionError(response.text)
    return str(response.json()["run_id"])


async def wait_for_run(
    client: httpx.AsyncClient,
    account: Account,
    run_id: str,
    *,
    until: frozenset[str] = frozenset({RunStatus.SUCCEEDED.value}),
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Poll a run until it enters ``until`` or fails on another terminal state."""
    terminal = frozenset(status.value for status in TERMINAL_RUN_STATUSES)
    deadline = time.monotonic() + timeout_s
    last_status: str | None = None
    last_body: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = await client.get(f"/api/v1/runs/{run_id}", headers=account.headers)
        if response.status_code != 200:
            raise AssertionError(response.text)
        last_body = response.json()
        last_status = str(last_body.get("status", ""))
        if last_status in until:
            return last_body
        if last_status in terminal:
            raise AssertionError(
                f"run {run_id} reached terminal status {last_status!r}, expected {sorted(until)}: {last_body}"
            )
        await asyncio.sleep(0.5)
    raise TimeoutError(
        f"run {run_id} did not reach {sorted(until)} within {timeout_s}s; last status={last_status!r}"
    )


async def wait_for_supported_claims(
    client: httpx.AsyncClient,
    account: Account,
    run_id: str,
    *,
    timeout_s: float = 30.0,
) -> list[dict[str, Any]]:
    """Poll /evaluations until a supported claim with non-empty evidence_ids appears."""
    deadline = time.monotonic() + timeout_s
    last_claims: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        response = await client.get(
            f"/api/v1/runs/{run_id}/evaluations", headers=account.headers
        )
        if response.status_code != 200:
            raise AssertionError(response.text)
        last_claims = list(response.json().get("claim_supports", []))
        if any(
            item.get("status") == "supported" and item.get("evidence_ids")
            for item in last_claims
        ):
            return last_claims
        await asyncio.sleep(0.5)
    raise TimeoutError(
        f"run {run_id} had no supported claims with evidence within {timeout_s}s; last={last_claims}"
    )


async def wait_for_report(db: Any, report_id: str, *, timeout_s: float = 60.0) -> str:
    """Poll generated_reports through pending and generating until completed or failed."""
    deadline = time.monotonic() + timeout_s
    last_status: str | None = None
    while time.monotonic() < deadline:
        status = await db.fetchval(
            "SELECT generation_status FROM generated_reports WHERE id = $1::uuid",
            report_id,
        )
        last_status = str(status) if status is not None else None
        if last_status in {"completed", "failed"}:
            return last_status
        await asyncio.sleep(0.5)
    raise TimeoutError(
        f"report {report_id} did not complete within {timeout_s}s; last status={last_status!r}"
    )


async def create_project(
    client: httpx.AsyncClient, account: Account, title: str
) -> str:
    response = await client.post(
        "/api/v1/research/projects",
        headers=account.headers,
        json={
            "title": title,
            "user_id": account.user_id,
            "query": {"text": f"{title}?", "domains": ["AI"], "depth_level": "survey"},
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


async def openapi(client: httpx.AsyncClient, account: Account) -> dict[str, Any]:
    response = await client.get("/openapi.json", headers=account.headers)
    assert response.status_code == 200, response.text
    return response.json()


async def require_operation(
    client: httpx.AsyncClient, account: Account, method: str, path: str
) -> None:
    """Assert the stack exposes ``method path``; the journey step is missing if not."""
    paths = (await openapi(client, account))["paths"]
    assert method.lower() in paths.get(path, {}), f"{method} {path} is not served"


async def require_path_containing(
    client: httpx.AsyncClient, account: Account, fragment: str
) -> None:
    paths = sorted((await openapi(client, account))["paths"])
    assert any(fragment in p for p in paths), f"no served path contains {fragment!r}"


async def seed_run(db: Any, org_id: str, *, status: str = "running") -> str:
    """Insert one run for ``org_id`` in ``status`` (default non-terminal)."""
    run_id = f"p12e-run-{uuid.uuid4().hex[:12]}"
    async with db.transaction():
        await db.execute(
            """INSERT INTO agent_runs (id, run_id, tenant_id, organization_id,
                 workflow_definition_id, workflow_definition_version,
                 routing_policy_id, routing_policy_version, idempotency_key,
                 requested_by, status, created_at, updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3::uuid, 'p12e', '1', 'p12e', '1',
                 $1, 'p12e', $4, now(), now())""",
            run_id,
            org_id,
            org_id,
            status,
        )
    return run_id


async def seed_run_with_evidence(db: Any, org_id: str) -> tuple[str, str]:
    """Insert one run, task, snapshot artifact and evidence row for ``org_id``."""
    run_id, task_id, artifact_id, evidence_id = (
        f"p23-{kind}-{uuid.uuid4().hex[:12]}" for kind in ("run", "task", "art", "ev")
    )
    digest = uuid.uuid4().hex * 2
    async with db.transaction():
        await db.execute(
            """INSERT INTO agent_runs (id, run_id, tenant_id, organization_id,
                 workflow_definition_id, workflow_definition_version,
                 routing_policy_id, routing_policy_version, idempotency_key,
                 requested_by, status, created_at, updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3::uuid, 'p23', '1', 'p23', '1',
                 $1, 'p23', 'succeeded', now(), now())""",
            run_id,
            org_id,
            org_id,
        )
        await db.execute(
            """INSERT INTO agent_run_tasks (id, task_id, run_id, organization_id,
                 task_key, task_type, objective, idempotency_key, dependency_ids,
                 input, status, created_at, updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3::uuid, 'k', 't', 'o', $1,
                 '[]'::json, '{}'::json, 'succeeded', now(), now())""",
            task_id,
            run_id,
            org_id,
        )
        await db.execute(
            """INSERT INTO agent_artifacts (id, artifact_id, run_id, task_id,
                 organization_id, kind, media_type, storage_uri, content_sha256,
                 status, trust, producer, metadata, producer_kind, created_at,
                 updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3, $4::uuid, 'source_snapshot',
                 'text/plain', 'p23://x', $5, 'final', 'external_untrusted', 'p23',
                 '{}'::json, 'system', now(), now())""",
            artifact_id,
            run_id,
            task_id,
            org_id,
            digest,
        )
        await db.execute(
            """INSERT INTO agent_evidence (id, evidence_id, run_id, task_id,
                 organization_id, source_type, source_uri, snapshot_artifact_id,
                 content_sha256, locator, locator_scheme, locator_start,
                 locator_end, trust, producer_kind, parent_evidence_ids,
                 acquired_at)
               VALUES (gen_random_uuid(), $1, $2, $3, $4::uuid, 'web', 'p23://x', $5,
                 $6, 'char:0-4', 'char', 0, 4, 'external_untrusted', 'system',
                 '[]'::json, now())""",
            evidence_id,
            run_id,
            task_id,
            org_id,
            artifact_id,
            digest,
        )
    return run_id, evidence_id
