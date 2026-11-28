"""J7: research-cli against the stack: health, create, status, results (csv), refine, runs."""

import asyncio
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

from tests.e2e.journeys.harness import BASE_URL

pytestmark = pytest.mark.e2e

REPO_ROOT = Path(__file__).resolve().parents[3]


async def research_cli(token: str, *args: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as home:
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": home,
            "RESEARCH_API_URL": BASE_URL,
            "RESEARCH_AUTH_TOKEN": token,
            "NO_COLOR": "1",
            "COLUMNS": "200",
        }
        return await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", "from src.cli.main import cli; cli()", *args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )


async def _created_project(account) -> str:
    created = await research_cli(
        account.token,
        "-f",
        "json",
        "projects",
        "create",
        "-t",
        "cli journey",
        "-q",
        "What is ML",
        "-d",
        "AI",
        "--depth",
        "survey",
    )
    assert created.returncode == 0, created.stdout + created.stderr
    return json.loads(created.stdout[created.stdout.index("{") :])["id"]


async def _seed_project_report_run(
    db, *, org_id: str, user_id: str, project_id: str
) -> str:
    """Insert a succeeded durable run and digest-verified research_report for a project."""
    run_id = f"j7-run-{uuid.uuid4().hex[:12]}"
    task_id = f"j7-task-{uuid.uuid4().hex[:12]}"
    artifact_id = f"j7-art-{uuid.uuid4().hex[:12]}"
    report_payload = json.dumps(
        {"summary": "Durable CLI results, verified", "finding_count": 2},
        sort_keys=True,
    )
    digest = hashlib.sha256(report_payload.encode("utf-8")).hexdigest()
    async with db.transaction():
        await db.execute(
            """INSERT INTO agent_runs (id, run_id, tenant_id, organization_id,
                 workflow_definition_id, workflow_definition_version,
                 routing_policy_id, routing_policy_version, idempotency_key,
                 requested_by, status, created_at, updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3::uuid,
                 'research.single-worker', '1',
                 'research.single-worker.policy', '1', $1, $4,
                 'succeeded', now(), now())""",
            run_id,
            org_id,
            org_id,
            user_id,
        )
        await db.execute(
            """INSERT INTO agent_run_tasks (id, task_id, run_id, organization_id,
                 task_key, task_type, objective, idempotency_key, dependency_ids,
                 input, status, created_at, updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3::uuid, $1,
                 'literature_review', 'What is ML', $1,
                 '[]'::json, $4::json, 'succeeded', now(), now())""",
            task_id,
            run_id,
            org_id,
            json.dumps({"project_id": project_id}),
        )
        await db.execute(
            """INSERT INTO agent_artifacts (id, artifact_id, run_id, task_id,
                 organization_id, kind, media_type, storage_uri, content_sha256,
                 status, trust, producer, metadata, producer_kind, created_at,
                 updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3, $4::uuid, 'research_report',
                 'application/json', $5, $6, 'final', 'derived_untrusted',
                 'direct_execution_service', $7::json, 'system', now(), now())""",
            artifact_id,
            run_id,
            task_id,
            org_id,
            f"memory://artifacts/{artifact_id}",
            digest,
            json.dumps({"content": report_payload}),
        )
    return run_id


async def test_cli_health_reports_the_stack_healthy_and_ready(new_account):
    result = await research_cli((await new_account("cli")).token, "health")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "API is healthy" in result.stdout
    assert "API is ready" in result.stdout


async def test_cli_create_and_status_match_the_database(db, new_account):
    account = await new_account("cli")
    project_id = await _created_project(account)

    row = await db.fetchrow(
        "SELECT title, organization_id::text FROM research_projects WHERE id = $1::uuid",
        project_id,
    )
    assert (row["title"], row["organization_id"]) == ("cli journey", account.org_id)

    status = await research_cli(
        account.token, "-f", "json", "projects", "get", project_id
    )
    assert status.returncode == 0, status.stdout + status.stderr
    assert json.loads(status.stdout[status.stdout.index("{") :])["status"] == "pending"
    progress = await research_cli(account.token, "projects", "progress", project_id)
    assert progress.returncode == 0, progress.stdout + progress.stderr


async def test_cli_results_exports_csv(db, new_account, tmp_path):
    account = await new_account("cli")
    project_id = await _created_project(account)
    run_id = await _seed_project_report_run(
        db, org_id=account.org_id, user_id=account.user_id, project_id=project_id
    )

    results = await research_cli(
        account.token,
        "-f",
        "csv",
        "projects",
        "results",
        project_id,
    )
    assert results.returncode == 0, results.stdout + results.stderr
    rows = list(csv.reader(io.StringIO(results.stdout.strip())))
    assert rows[0] == ["field", "value"], results.stdout
    exported = dict(rows[1:])
    assert exported["project_id"] == project_id
    assert exported["run_id"] == run_id
    assert exported["results.summary"] == "Durable CLI results, verified"

    out_csv = tmp_path / "results.csv"
    saved = await research_cli(
        account.token,
        "-f",
        "csv",
        "projects",
        "results",
        project_id,
        "-o",
        str(out_csv),
    )
    assert saved.returncode == 0, saved.stdout + saved.stderr
    file_rows = list(csv.reader(io.StringIO(out_csv.read_text().strip())))
    assert dict(file_rows[1:])["run_id"] == run_id

    # Verify `research-cli runs` reads the same durable run and reports missing evaluations honestly.
    run_get = await research_cli(account.token, "-f", "json", "runs", "get", run_id)
    assert run_get.returncode == 0, run_get.stdout + run_get.stderr
    assert json.loads(run_get.stdout)["run_id"] == run_id

    run_evals = await research_cli(account.token, "runs", "evaluations", run_id)
    assert run_evals.returncode == 0, run_evals.stdout + run_evals.stderr
    assert "not_attempted" in run_evals.stdout


async def test_cli_refine_updates_the_scope(db, new_account):
    account = await new_account("cli")
    project_id = await _created_project(account)

    refined = await research_cli(
        account.token,
        "projects",
        "refine",
        project_id,
        "-s",
        "region=EU",
    )
    assert refined.returncode == 0, refined.stdout + refined.stderr

    raw_meta = await db.fetchval(
        "SELECT metadata FROM research_projects WHERE id = $1::uuid",
        project_id,
    )
    metadata = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
    assert metadata["scope"]["parameters"]["region"] == "EU"

    fetched = await research_cli(
        account.token, "-f", "json", "projects", "get", project_id
    )
    assert fetched.returncode == 0, fetched.stdout + fetched.stderr
    body = json.loads(fetched.stdout[fetched.stdout.index("{") :])
    assert body["scope"]["parameters"]["region"] == "EU"

    # Active run linked to the project blocks refinement with 409.
    active_run_id = f"j7-active-{uuid.uuid4().hex[:12]}"
    active_task_id = f"j7-atask-{uuid.uuid4().hex[:12]}"
    async with db.transaction():
        await db.execute(
            """INSERT INTO agent_runs (id, run_id, tenant_id, organization_id,
                 workflow_definition_id, workflow_definition_version,
                 routing_policy_id, routing_policy_version, idempotency_key,
                 requested_by, status, created_at, updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3::uuid,
                 'research.single-worker', '1',
                 'research.single-worker.policy', '1', $1, $4,
                 'running', now(), now())""",
            active_run_id,
            account.org_id,
            account.org_id,
            account.user_id,
        )
        await db.execute(
            """INSERT INTO agent_run_tasks (id, task_id, run_id, organization_id,
                 task_key, task_type, objective, idempotency_key, dependency_ids,
                 input, status, created_at, updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3::uuid, $1,
                 'literature_review', 'What is ML', $1,
                 '[]'::json, $4::json, 'running', now(), now())""",
            active_task_id,
            active_run_id,
            account.org_id,
            json.dumps({"project_id": project_id}),
        )

    blocked = await research_cli(
        account.token,
        "projects",
        "refine",
        project_id,
        "-s",
        "region=US",
    )
    assert blocked.returncode != 0
    still_raw = await db.fetchval(
        "SELECT metadata FROM research_projects WHERE id = $1::uuid",
        project_id,
    )
    still_meta = json.loads(still_raw) if isinstance(still_raw, str) else still_raw
    assert still_meta["scope"]["parameters"]["region"] == "EU"
