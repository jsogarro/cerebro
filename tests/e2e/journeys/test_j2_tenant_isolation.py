"""J2: two organizations, every read surface returns only the caller's rows."""

import asyncpg
import pytest

from src.repositories.evidence_repository import EvidenceRepository
from tests.e2e.journeys.harness import (
    APP_DATABASE_DSN,
    DATABASE_DSN,
    control_headers,
    create_project,
    require_operation,
    seed_run_with_evidence,
)

pytestmark = pytest.mark.e2e


async def test_projects_are_invisible_across_organizations(client, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    assert alice.org_id != bob.org_id
    project_id = await create_project(client, alice, "alice only")

    own = await client.get(
        f"/api/v1/research/projects/{project_id}", headers=alice.headers
    )
    assert own.status_code == 200
    assert (await client.get("/api/v1/research/projects", headers=alice.headers)).json()

    assert (
        await client.get(f"/api/v1/research/projects/{project_id}", headers=bob.headers)
    ).status_code == 404
    assert (
        await client.get("/api/v1/research/projects", headers=bob.headers)
    ).json() == []
    for method, suffix in (("GET", "progress"), ("GET", "results"), ("POST", "cancel")):
        other = await client.request(
            method,
            f"/api/v1/research/projects/{project_id}/{suffix}",
            headers=bob.headers,
        )
        assert other.status_code == 404, (suffix, other.text)


async def test_reports_are_invisible_across_organizations(client, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    requested = await client.post(
        "/api/v1/reports/generate",
        headers=alice.headers,
        json={"title": "alice report", "query": "q", "user_id": alice.user_id},
    )
    assert requested.status_code == 202, requested.text
    report_id = requested.json()["id"]

    own = await client.get(
        f"/api/v1/reports/{report_id}/integrity", headers=alice.headers
    )
    assert own.status_code == 200, own.text
    assert (await client.get("/api/v1/reports", headers=bob.headers)).json()[
        "reports"
    ] == []
    for suffix in ("", "/download/markdown"):
        other = await client.get(
            f"/api/v1/reports/{report_id}{suffix}", headers=bob.headers
        )
        assert other.status_code == 404, (suffix, other.text)
    integrity = await client.get(
        f"/api/v1/reports/{report_id}/integrity", headers=bob.headers
    )
    assert integrity.status_code == 404, integrity.text


async def test_run_event_stream_hides_another_organizations_run(
    client, db, new_account
):
    alice, bob = await new_account("alice"), await new_account("bob")
    run_id, _ = await seed_run_with_evidence(db, alice.org_id)

    async with client.stream(
        "GET", f"/api/v1/runs/{run_id}/events", headers=alice.headers
    ) as own:
        assert own.status_code == 200
    other = await client.get(f"/api/v1/runs/{run_id}/events", headers=bob.headers)
    assert other.status_code == 404


async def test_run_evidence_hides_another_organizations_run(client, db, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    run_id, evidence_id = await seed_run_with_evidence(db, alice.org_id)

    own = await client.get(f"/api/v1/runs/{run_id}/evidence", headers=alice.headers)
    assert own.status_code == 200, own.text
    assert [item["evidence_id"] for item in own.json()["items"]] == [evidence_id]

    other = await client.get(f"/api/v1/runs/{run_id}/evidence", headers=bob.headers)
    assert other.status_code == 404, other.text


async def test_evidence_reads_are_scoped_to_the_callers_organization(db, new_account):
    """The repository read the HTTP evidence route is built on."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    alice, bob = await new_account("alice"), await new_account("bob")
    run_id, evidence_id = await seed_run_with_evidence(db, alice.org_id)

    engine = create_async_engine(
        DATABASE_DSN.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with async_sessionmaker(engine)() as session:
            repository = EvidenceRepository(session)
            owned = await repository.list_evidence_for_run(
                run_id, organization_id=alice.org_id
            )
            assert [row.evidence_id for row in owned] == [evidence_id]
            assert (
                await repository.list_evidence_for_run(
                    run_id, organization_id=bob.org_id
                )
                == []
            )
            assert (
                await repository.get_evidence(evidence_id, organization_id=bob.org_id)
                is None
            )
    finally:
        await engine.dispose()


async def test_row_level_security_hides_rows_from_a_non_owner_role(db, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    run_id, _ = await seed_run_with_evidence(db, alice.org_id)
    await db.execute(
        """DO $$ BEGIN
             IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'p23_rls_probe') THEN
               CREATE ROLE p23_rls_probe NOLOGIN;
             END IF;
           END $$"""
    )
    await db.execute("GRANT SELECT ON agent_evidence, agent_runs TO p23_rls_probe")

    async def visible_to(org_id: str) -> int:
        async with db.transaction():
            await db.execute("SET LOCAL ROLE p23_rls_probe")
            await db.execute(
                "SELECT set_config('app.current_org_id', $1, true)", org_id
            )
            return await db.fetchval(
                "SELECT count(*) FROM agent_evidence WHERE run_id = $1", run_id
            )

    assert await visible_to(alice.org_id) == 1
    assert await visible_to(bob.org_id) == 0


async def test_application_database_role_is_subject_to_row_level_security():
    app_db = await asyncpg.connect(APP_DATABASE_DSN)
    try:
        current_user = await app_db.fetchval("SELECT current_user")
        assert current_user == "cerebro_app", current_user
        role = await app_db.fetchrow(
            "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
        )
        assert not (role["rolsuper"] or role["rolbypassrls"]), dict(role)
    finally:
        await app_db.close()


async def test_the_api_runtime_pool_connects_as_the_restricted_role(client, db):
    response = await client.get("/__e2e__/db-identity", headers=control_headers())
    assert response.status_code == 200, response.text
    runtime = response.json()["runtime"]
    assert runtime["current_user"] == "cerebro_app", runtime

    backend = await db.fetchrow(
        "SELECT pid, usename, client_addr::text AS client_addr "
        "FROM pg_stat_activity WHERE pid = $1",
        runtime["backend_pid"],
    )
    assert backend is not None, runtime
    assert backend["usename"] == "cerebro_app", dict(backend)
    assert not (runtime["rolsuper"] or runtime["rolbypassrls"]), runtime

    observed_addr = backend["client_addr"]
    assert observed_addr, dict(backend)
    assert runtime["client_addr"] == observed_addr, (runtime, dict(backend))
    sessions = await db.fetch(
        """SELECT a.pid, a.usename, r.rolsuper, r.rolbypassrls
           FROM pg_stat_activity a
           JOIN pg_roles r ON r.rolname = a.usename
           WHERE a.client_addr = $1::inet""",
        observed_addr,
    )
    assert sessions, observed_addr
    for row in sessions:
        assert row["usename"] in {"cerebro_app", "cerebro_maint"}, dict(row)
        assert not (row["rolsuper"] or row["rolbypassrls"]), dict(row)


async def test_application_role_reads_nothing_without_a_tenant(db, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    run_id, _ = await seed_run_with_evidence(db, alice.org_id)

    app_db = await asyncpg.connect(APP_DATABASE_DSN)
    try:
        unset_count = await app_db.fetchval(
            "SELECT count(*) FROM agent_evidence WHERE run_id = $1", run_id
        )
        assert unset_count == 0, unset_count

        async def visible_to(org_id: str) -> int:
            async with app_db.transaction():
                await app_db.execute(
                    "SELECT set_config('app.current_org_id', $1, true)", org_id
                )
                return await app_db.fetchval(
                    "SELECT count(*) FROM agent_evidence WHERE run_id = $1", run_id
                )

        assert await visible_to(alice.org_id) == 1
        assert await visible_to(bob.org_id) == 0
    finally:
        await app_db.close()


async def test_migration_and_maintenance_roles_are_separate(db):
    rows = await db.fetch(
        "SELECT rolname, rolsuper, rolbypassrls FROM pg_roles "
        "WHERE rolname IN ('cerebro_migrator', 'cerebro_maint')"
    )
    roles = {row["rolname"]: dict(row) for row in rows}
    assert set(roles) == {"cerebro_migrator", "cerebro_maint"}, roles
    assert roles["cerebro_migrator"]["rolbypassrls"] is True, roles["cerebro_migrator"]
    assert roles["cerebro_migrator"]["rolsuper"] is False, roles["cerebro_migrator"]
    assert roles["cerebro_maint"]["rolbypassrls"] is False, roles["cerebro_maint"]
    assert roles["cerebro_maint"]["rolsuper"] is False, roles["cerebro_maint"]

    owner = await db.fetchval(
        """SELECT pg_get_userbyid(c.relowner)
           FROM pg_class c
           JOIN pg_namespace n ON n.oid = c.relnamespace
           WHERE n.nspname = 'public' AND c.relname = 'agent_runs'"""
    )
    assert owner == "cerebro_migrator", owner


@pytest.mark.parametrize(
    ("path", "lists_rows"),
    [
        ("/api/v1/runs", True),
        ("/api/v1/runs/{run_id}", False),
        ("/api/v1/runs/{run_id}/tasks", True),
        ("/api/v1/runs/{run_id}/evidence", True),
        ("/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt", False),
        ("/api/v1/runs/{run_id}/artifacts", True),
        ("/api/v1/runs/{run_id}/evaluations", False),
        ("/api/v1/runs/{run_id}/event-history", False),
    ],
    ids=[
        "runs",
        "detail",
        "tasks",
        "evidence",
        "evidence-excerpt",
        "artifacts",
        "evaluations",
        "event-history",
    ],
)
async def test_run_read_route_is_served_and_isolated(
    client, db, new_account, path, lists_rows
):
    alice, bob = await new_account("alice"), await new_account("bob")
    run_id, evidence_id = await seed_run_with_evidence(db, alice.org_id)
    await require_operation(client, alice, "GET", path)

    url = path.format(run_id=run_id, evidence_id=evidence_id)
    own = await client.get(url, headers=alice.headers)
    assert own.status_code == 200, own.text
    if lists_rows:
        assert own.json()["items"], own.text
        assert run_id in own.text or evidence_id in own.text

    other = await client.get(url, headers=bob.headers)
    if "{run_id}" in path:
        assert other.status_code == 404, other.text
    else:
        assert other.status_code == 200, other.text
        assert other.json()["items"] == []
    assert run_id not in other.text and evidence_id not in other.text


@pytest.mark.parametrize("path", ["/api/v1/admin/alerts", "/api/v1/admin/audit-events"])
async def test_a_tenant_user_cannot_read_global_audit_or_alerts(
    client, new_account, path
):
    for name in ("alice", "bob"):
        response = await client.get(path, headers=(await new_account(name)).headers)
        assert response.status_code == 403, (name, response.status_code)


async def test_documents_listing_is_served(client, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    uploaded = await client.post(
        "/api/v1/documents",
        headers=alice.headers,
        files={"file": ("mine.txt", b"Alice's own manuscript text.\n", "text/plain")},
    )
    assert uploaded.status_code == 201, uploaded.text

    own = await client.get("/api/v1/documents", headers=alice.headers)
    assert own.status_code == 200, own.status_code
    assert [d["id"] for d in own.json()] == [uploaded.json()["id"]]

    foreign = await client.get("/api/v1/documents", headers=bob.headers)
    assert foreign.status_code == 200, foreign.status_code
    assert foreign.json() == []


async def test_memory_is_invisible_across_organizations(client, new_account):
    alice, bob = await new_account("alice"), await new_account("bob")
    created = await client.post(
        "/api/v1/memory",
        headers=alice.headers,
        json={
            "tier": "semantic",
            "content": "Alice organization private memory fact",
            "domain": "research",
            "tags": ["isolation"],
        },
    )
    assert created.status_code == 201, created.text
    memory_id = created.json()["id"]
    assert created.json()["trust_classification"] == "derived_untrusted"

    own_list = await client.get("/api/v1/memory", headers=alice.headers)
    assert own_list.status_code == 200, own_list.text
    assert [item["id"] for item in own_list.json()["items"]] == [memory_id]

    own_detail = await client.get(f"/api/v1/memory/{memory_id}", headers=alice.headers)
    assert own_detail.status_code == 200, own_detail.text
    assert own_detail.json()["id"] == memory_id

    bob_list = await client.get("/api/v1/memory", headers=bob.headers)
    assert bob_list.status_code == 200, bob_list.text
    assert bob_list.json()["items"] == []

    bob_detail = await client.get(f"/api/v1/memory/{memory_id}", headers=bob.headers)
    assert bob_detail.status_code == 404, bob_detail.text

    bob_delete = await client.delete(f"/api/v1/memory/{memory_id}", headers=bob.headers)
    assert bob_delete.status_code == 404, bob_delete.text

    alice_delete = await client.delete(
        f"/api/v1/memory/{memory_id}", headers=alice.headers
    )
    assert alice_delete.status_code == 204, alice_delete.text
    assert (
        await client.get(f"/api/v1/memory/{memory_id}", headers=alice.headers)
    ).status_code == 404
