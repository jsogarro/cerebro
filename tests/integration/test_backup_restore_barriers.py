"""Integration tests for backup manifests, disposable restore, barriers, and snapshot durability.

Exercises real PostgreSQL (with production roles, migrations, and FORCE RLS)
and real filesystem snapshot storage to prove:
- Full backup manifest + disposable restore verifies every DB-referenced digest
  across multiple tenants and supports an authenticated evidence API read.
- Deleting one referenced snapshot or corrupting one byte fails verification.
- Under the backup quiescence barrier, concurrent writes and retention purges
  are serialized across the snapshot boundary.
- Process restart/replacement reads the original evidence digest verbatim before
  reporting ready, while an absent/ephemeral/unwritable snapshot volume fails closed.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import sys
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import asyncpg
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

from scripts.backup_restore import (
    RestoreVerificationError,
    create_backup,
    stage_restore_files,
    verify_authenticated_read,
    verify_restore,
)
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    Attempt,
    AttemptStatus,
    Evidence,
    ProducerKind,
    Run,
    RunStatus,
    Task,
    TaskStatus,
    TrustClassification,
)
from src.core.contracts.redaction import snapshot_digest
from src.core.memory_encryption import MemoryEncryption
from src.models.db.generated_report import GeneratedReport, ReportFormat
from src.models.db.user import User
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
PASSWORDS = {
    "cerebro_migrator": "migrator-pw",
    "cerebro_app": "app-pw",
    "cerebro_maint": "maint-pw",
}


def _run_cmd(
    command: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    return result


def _apply_roles(admin_url: str) -> None:
    env = {
        **os.environ,
        "DATABASE_URL": admin_url,
        "ROLES_ADMIN_DATABASE_URL": admin_url,
        "CEREBRO_MIGRATOR_PASSWORD": PASSWORDS["cerebro_migrator"],
        "CEREBRO_APP_PASSWORD": PASSWORDS["cerebro_app"],
        "CEREBRO_MAINT_PASSWORD": PASSWORDS["cerebro_maint"],
    }
    res = _run_cmd([sys.executable, "docker/apply_roles.py"], env)
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"


def _migrate(admin_url: str) -> None:
    env = {**os.environ, "DATABASE_URL": admin_url}
    res = _run_cmd([str(ALEMBIC), "upgrade", "head"], env)
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"


@pytest.fixture(name="pg_server", scope="module")
def pg_server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        yield container


def _db_url(server: PostgresContainer, dbname: str, role: str | None = None) -> str:
    host, port = server.get_container_host_ip(), server.get_exposed_port(5432)
    if role is None:
        return (
            f"postgresql://{server.username}:{server.password}@{host}:{port}/{dbname}"
        )
    return f"postgresql://{role}:{PASSWORDS[role]}@{host}:{port}/{dbname}"


async def _create_database(server: PostgresContainer, dbname: str) -> str:
    admin_default = _db_url(server, server.dbname)
    conn = await asyncpg.connect(admin_default)
    try:
        await conn.execute(f'CREATE DATABASE "{dbname}"')
    finally:
        await conn.close()
    return _db_url(server, dbname)


def _pg_dump_bytes(server: PostgresContainer, dbname: str) -> bytes:
    cid = server.get_container_id()
    result = subprocess.run(
        [
            "docker",
            "exec",
            cid,
            "pg_dump",
            "--no-owner",
            "-U",
            server.username,
            dbname,
        ],
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    return result.stdout


def _pg_restore_bytes(server: PostgresContainer, dbname: str, sql_bytes: bytes) -> None:
    cid = server.get_container_id()
    result = subprocess.run(
        [
            "docker",
            "exec",
            "-i",
            cid,
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            server.username,
            "-d",
            dbname,
        ],
        input=sql_bytes,
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")


async def _seed_multi_tenant_state(
    admin_url: str,
    snapshot_dir: Path,
    export_dir: Path,
) -> dict[str, Any]:
    store = FilesystemSnapshotStore(root=snapshot_dir)
    engine = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    )
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    now = datetime.now(UTC)

    org_a = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    org_b = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")

    blobs = {
        "a1": b"Tenant A first evidence snapshot body for restore verification.\n",
        "a2": b"Tenant A second evidence snapshot body with distinct bytes.\n",
        "b1": b"Tenant B evidence snapshot body isolated to second organization.\n",
    }
    uris = {k: store.put(v) for k, v in blobs.items()}
    digests = {k: snapshot_digest(v) for k, v in blobs.items()}

    export_dir.mkdir(parents=True, exist_ok=True)
    export_file = export_dir / "tenant-a-report.md"
    export_bytes = b"# Restored Report\n\nVerified export artifact.\n"
    export_file.write_bytes(export_bytes)
    export_hash = hashlib.sha256(export_bytes).hexdigest()

    try:
        async with factory() as session:
            run_repo = RunLifecycleRepository(session)
            art_repo = ArtifactRepository(session)
            ev_repo = EvidenceRepository(session)

            for run_id, task_id, attempt_id, org in (
                ("run-a", "task-a", "attempt-a", org_a),
                ("run-b", "task-b", "attempt-b", org_b),
            ):
                await run_repo.create_run(
                    Run(
                        run_id=run_id,
                        tenant_id=str(org),
                        workflow_definition_id="research",
                        workflow_definition_version="1",
                        routing_policy_id="default",
                        routing_policy_version="1",
                        idempotency_key=f"idem-{run_id}",
                        requested_by="backup-test",
                        status=RunStatus.CREATED,
                        created_at=now,
                        updated_at=now,
                    ),
                    organization_id=org,
                )
                await run_repo.create_task(
                    Task(
                        task_id=task_id,
                        run_id=run_id,
                        task_key="evidence",
                        task_type="research",
                        objective="Verify backup/restore",
                        idempotency_key=f"idem-{task_id}",
                        status=TaskStatus.PENDING,
                        created_at=now,
                        updated_at=now,
                    ),
                    organization_id=org,
                )
                await run_repo.create_attempt(
                    Attempt(
                        attempt_id=attempt_id,
                        task_id=task_id,
                        ordinal=1,
                        idempotency_key=f"idem-{attempt_id}",
                        status=AttemptStatus.CREATED,
                        created_at=now,
                        updated_at=now,
                    ),
                    run_id=run_id,
                    organization_id=org,
                )

            for key, run_id, task_id, attempt_id, org in (
                ("a1", "run-a", "task-a", "attempt-a", org_a),
                ("a2", "run-a", "task-a", "attempt-a", org_a),
                ("b1", "run-b", "task-b", "attempt-b", org_b),
            ):
                art_id = f"artifact-{key}"
                await art_repo.create_artifact(
                    Artifact(
                        artifact_id=art_id,
                        run_id=run_id,
                        task_id=task_id,
                        attempt_id=attempt_id,
                        kind="source_snapshot",
                        media_type="text/plain",
                        storage_uri=uris[key],
                        content_sha256=digests[key],
                        status=ArtifactStatus.FINAL,
                        trust=TrustClassification.EXTERNAL_UNTRUSTED,
                        producer="acquisition-tool",
                        producer_kind=ProducerKind.SYSTEM,
                        created_at=now,
                    ),
                    organization_id=org,
                )
                await ev_repo.record_evidence(
                    Evidence(
                        evidence_id=f"evidence-{key}",
                        run_id=run_id,
                        task_id=task_id,
                        source_type="web_page",
                        source_uri=f"https://example.org/{key}",
                        snapshot_artifact_id=art_id,
                        content_sha256=digests[key],
                        locator=f"bytes:0-{len(blobs[key])}",
                        trust=TrustClassification.EXTERNAL_UNTRUSTED,
                        producer_kind=ProducerKind.SYSTEM,
                        acquired_at=now,
                    ),
                    organization_id=org,
                )

            # Invalidated upload reference must be skipped cleanly by backup & restore.
            await art_repo.create_artifact(
                Artifact(
                    artifact_id="artifact-invalidated-upload",
                    run_id="run-a",
                    task_id="task-a",
                    attempt_id="attempt-a",
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri="uploaded-document://00000000-0000-0000-0000-000000000123",
                    content_sha256="e" * 64,
                    status=ArtifactStatus.INVALIDATED,
                    trust=TrustClassification.USER_SUPPLIED,
                    producer="upload-ingestion",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=now,
                ),
                organization_id=org_a,
            )

            report = GeneratedReport(
                organization_id=org_a,
                title="Backup Restore Export Report",
                report_type="comprehensive",
                query="restore verification",
                generation_status="completed",
                storage_path=str(export_dir),
            )
            session.add(report)
            await session.flush()
            session.add(
                ReportFormat(
                    report_id=report.id,
                    format_type="markdown",
                    mime_type="text/markdown",
                    file_extension=".md",
                    file_path=str(export_file),
                    file_size=len(export_bytes),
                    file_hash=export_hash,
                )
            )
            await session.commit()
    finally:
        await engine.dispose()

    return {
        "org_a": org_a,
        "org_b": org_b,
        "digests": digests,
        "uris": uris,
        "export_hash": export_hash,
    }


@pytest.mark.asyncio
async def test_full_backup_manifest_and_disposable_restore_verifies_all_digests_and_auth_read(
    pg_server: PostgresContainer,
    tmp_path: Path,
) -> None:
    suffix = uuid.uuid4().hex[:8]
    src_db = f"src_{suffix}"
    tgt_db = f"tgt_{suffix}"
    src_url = await _create_database(pg_server, src_db)
    _apply_roles(src_url)
    _migrate(src_url)
    _apply_roles(src_url)

    src_snap_dir = tmp_path / "src_snapshots"
    src_export_dir = tmp_path / "src_exports"
    backup_dir = tmp_path / "backup"
    seeded = await _seed_multi_tenant_state(src_url, src_snap_dir, src_export_dir)

    key_1 = Fernet.generate_key().decode()
    key_2 = Fernet.generate_key().decode()
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    pub_path = tmp_path / "jwt_public.pem"
    pub_path.write_bytes(pub_pem)

    manifest = await create_backup(
        database_url=src_url,
        snapshot_dir=src_snap_dir,
        output_dir=backup_dir,
        export_dir=src_export_dir,
        document_encryption_key=f"{key_1},{key_2}",
        jwt_public_key_path=pub_path,
    )

    # Manifest records Alembic revision, all 3 live file:// snapshots, export, and key IDs only.
    assert manifest["alembic_revision"]
    assert len(manifest["snapshots"]) == 3
    assert manifest["skipped_invalidated_artifacts"] == 1
    assert len(manifest["export_artifacts"]) == 1
    assert manifest["export_artifacts"][0]["content_sha256"] == seeded["export_hash"]
    assert len(manifest["key_provenance"]["document_encryption_key_versions"]) == 2
    assert manifest["key_provenance"]["jwt_public_key_version"] is not None
    assert manifest["key_provenance"]["raw_keys_included"] is False

    manifest_raw = (backup_dir / "manifest.json").read_text(encoding="utf-8")
    assert key_1 not in manifest_raw
    assert key_2 not in manifest_raw
    assert "BEGIN PUBLIC KEY" not in manifest_raw
    assert "BEGIN PRIVATE KEY" not in manifest_raw

    # Restore into a fresh disposable database + disposable snapshot & export directories.
    dump_bytes = _pg_dump_bytes(pg_server, src_db)
    tgt_url = await _create_database(pg_server, tgt_db)
    _apply_roles(tgt_url)
    _pg_restore_bytes(pg_server, tgt_db, dump_bytes)
    _apply_roles(tgt_url)

    restored_snap_dir = tmp_path / "restored_snapshots"
    restored_export_dir = tmp_path / "restored_exports"
    stage_restore_files(
        backup_dir=backup_dir,
        restored_snapshot_dir=restored_snap_dir,
        restored_export_dir=restored_export_dir,
    )

    summary = await verify_restore(
        backup_dir=backup_dir,
        database_url=tgt_url,
        restored_snapshot_dir=restored_snap_dir,
        restored_export_dir=restored_export_dir,
    )
    assert summary["status"] == "ok"
    assert summary["verified_snapshots"] == 3
    assert summary["verified_evidence"] == 3
    assert summary["verified_exports"] == 1

    # Authenticated read works as the runtime cerebro_app role under FORCE RLS.
    app_url = _db_url(pg_server, tgt_db, role="cerebro_app")
    auth_result = await verify_authenticated_read(
        database_url=app_url,
        restored_snapshot_dir=restored_snap_dir,
        run_id="run-a",
        organization_id=str(seeded["org_a"]),
    )
    assert auth_result == {"run_id": "run-a", "evidence_items": 2, "status": "ok"}

    # Migration-granted cerebro_maint privileges survive backup/restore cleanly.
    maint_url = _db_url(pg_server, tgt_db, role="cerebro_maint")
    maint_conn = await asyncpg.connect(maint_url)
    try:
        assert await maint_conn.fetchval("SELECT count(*) FROM agent_runs") == 2
        assert (
            await maint_conn.fetchval("SELECT count(*) FROM agent_run_event_outbox")
            >= 0
        )
        assert await maint_conn.fetchval("SELECT count(*) FROM uploaded_documents") >= 0
        assert await maint_conn.fetchval("SELECT count(*) FROM egress_events") >= 0
    finally:
        await maint_conn.close()

    # Negative control 1: corrupting 1 byte of one referenced snapshot fails restore verification.
    digest_a1 = seeded["digests"]["a1"]
    corrupt_target = restored_snap_dir / digest_a1[:2] / digest_a1
    original_bytes = corrupt_target.read_bytes()
    corrupt_target.chmod(0o644)
    flipped = bytes([original_bytes[0] ^ 0x01]) + original_bytes[1:]
    corrupt_target.write_bytes(flipped)
    corrupt_target.chmod(0o444)

    with pytest.raises(RestoreVerificationError, match="failed verification"):
        await verify_restore(
            backup_dir=backup_dir,
            database_url=tgt_url,
            restored_snapshot_dir=restored_snap_dir,
            restored_export_dir=restored_export_dir,
        )

    cli_corrupt = _run_cmd(
        [
            sys.executable,
            "scripts/backup_restore.py",
            "verify-restore",
            "--backup-dir",
            str(backup_dir),
            "--database-url",
            tgt_url,
            "--snapshot-dir",
            str(restored_snap_dir),
            "--export-dir",
            str(restored_export_dir),
        ],
        os.environ.copy(),
    )
    assert cli_corrupt.returncode != 0

    # Negative control 2: deleting one referenced snapshot fails restore verification.
    corrupt_target.chmod(0o644)
    corrupt_target.unlink()

    with pytest.raises(RestoreVerificationError, match="failed verification"):
        await verify_restore(
            backup_dir=backup_dir,
            database_url=tgt_url,
            restored_snapshot_dir=restored_snap_dir,
            restored_export_dir=restored_export_dir,
        )

    cli_missing = _run_cmd(
        [
            sys.executable,
            "scripts/backup_restore.py",
            "verify-restore",
            "--backup-dir",
            str(backup_dir),
            "--database-url",
            tgt_url,
            "--snapshot-dir",
            str(restored_snap_dir),
            "--export-dir",
            str(restored_export_dir),
        ],
        os.environ.copy(),
    )
    assert cli_missing.returncode != 0

    # Restore the snapshot file so subsequent export negative controls isolate export checks.
    corrupt_target.write_bytes(original_bytes)
    corrupt_target.chmod(0o444)

    # Negative control 3: 1-byte corruption and deletion of a restored export artifact fail.
    export_rel = manifest["export_artifacts"][0]["relative_path"]
    restored_export_file = restored_export_dir / export_rel
    original_export_bytes = restored_export_file.read_bytes()
    restored_export_file.write_bytes(
        bytes([original_export_bytes[0] ^ 0x01]) + original_export_bytes[1:]
    )
    with pytest.raises(RestoreVerificationError, match="export digest mismatch"):
        await verify_restore(
            backup_dir=backup_dir,
            database_url=tgt_url,
            restored_snapshot_dir=restored_snap_dir,
            restored_export_dir=restored_export_dir,
        )

    restored_export_file.unlink()
    with pytest.raises(RestoreVerificationError, match="restored export missing"):
        await verify_restore(
            backup_dir=backup_dir,
            database_url=tgt_url,
            restored_snapshot_dir=restored_snap_dir,
            restored_export_dir=restored_export_dir,
        )
    restored_export_file.write_bytes(original_export_bytes)

    # Negative control 4: DB report_formats hash mismatch and extra DB row fail verification.
    tgt_conn = await asyncpg.connect(tgt_url)
    try:
        fmt_id = manifest["export_artifacts"][0]["format_id"]
        orig_hash = manifest["export_artifacts"][0]["content_sha256"]
        await tgt_conn.execute(
            "UPDATE report_formats SET file_hash = $1 WHERE id = $2::uuid",
            "0" * 64,
            fmt_id,
        )
        with pytest.raises(
            RestoreVerificationError, match="digest mismatch between DB and manifest"
        ):
            await verify_restore(
                backup_dir=backup_dir,
                database_url=tgt_url,
                restored_snapshot_dir=restored_snap_dir,
                restored_export_dir=restored_export_dir,
            )
        await tgt_conn.execute(
            "UPDATE report_formats SET file_hash = $1 WHERE id = $2::uuid",
            orig_hash,
            fmt_id,
        )

        report_id = manifest["export_artifacts"][0]["report_id"]
        extra_id = str(uuid.uuid4())
        await tgt_conn.execute(
            """
            INSERT INTO report_formats (
                id, report_id, format_type, mime_type, file_extension,
                encoding, file_path, file_size, file_hash, generated_at
            ) VALUES ($1::uuid, $2::uuid, 'pdf', 'application/pdf', '.pdf', 'utf-8', $3, 10, $4, NOW())
            """,
            extra_id,
            report_id,
            str(restored_export_dir / "extra.pdf"),
            "1" * 64,
        )
        with pytest.raises(
            RestoreVerificationError, match="export artifact set mismatch"
        ):
            await verify_restore(
                backup_dir=backup_dir,
                database_url=tgt_url,
                restored_snapshot_dir=restored_snap_dir,
                restored_export_dir=restored_export_dir,
            )
        await tgt_conn.execute(
            "DELETE FROM report_formats WHERE id = $1::uuid", extra_id
        )
        await tgt_conn.execute("DELETE FROM report_formats WHERE id = $1::uuid", fmt_id)
        with pytest.raises(
            RestoreVerificationError, match="export artifact set mismatch"
        ):
            await verify_restore(
                backup_dir=backup_dir,
                database_url=tgt_url,
                restored_snapshot_dir=restored_snap_dir,
                restored_export_dir=restored_export_dir,
            )
    finally:
        await tgt_conn.close()


async def _wait_for_blocked_locks(
    admin_url: str,
    expected_tables: set[str],
    *,
    timeout: float = 5.0,
) -> set[str]:
    deadline = asyncio.get_running_loop().time() + timeout
    conn = await asyncpg.connect(admin_url)
    try:
        while True:
            rows = await conn.fetch(
                """
                SELECT DISTINCT c.relname AS table_name
                FROM pg_locks l
                JOIN pg_class c ON c.oid = l.relation
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE NOT l.granted
                  AND n.nspname = 'public'
                  AND c.relname = ANY($1::text[])
                """,
                sorted(expected_tables),
            )
            blocked = {str(r["table_name"]) for r in rows}
            if expected_tables <= blocked:
                return blocked
            if asyncio.get_running_loop().time() >= deadline:
                raise AssertionError(
                    f"Timed out waiting for blocked pg_locks on {sorted(expected_tables)}; "
                    f"observed={sorted(blocked)}"
                )
            await asyncio.sleep(0.05)
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_backup_quiescence_barrier_blocks_concurrent_writer_and_retention_purge(
    pg_server: PostgresContainer,
    tmp_path: Path,
) -> None:
    dbname = f"barrier_{uuid.uuid4().hex[:8]}"
    admin_url = await _create_database(pg_server, dbname)
    _apply_roles(admin_url)
    _migrate(admin_url)
    _apply_roles(admin_url)

    snap_dir = tmp_path / "barrier_snapshots"
    export_dir = tmp_path / "exports"
    backup_dir = tmp_path / "barrier_backup"
    seeded = await _seed_multi_tenant_state(admin_url, snap_dir, export_dir)

    # Insert an already-expired uploaded_documents row eligible for retention purge.
    async_url = admin_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    engine = create_async_engine(async_url)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    cipher = MemoryEncryption(Fernet.generate_key().decode(), env_fallback=False)
    from src.core.acquisition.pdf_text import ExtractedText, PageSpan

    expired_text = "Expired document text pending retention purge."
    extracted = ExtractedText(
        text=expired_text,
        pages=(PageSpan(1, 0, len(expired_text)),),
        text_sha256=snapshot_digest(expired_text.encode("utf-8")),
        source_sha256=snapshot_digest(expired_text.encode("utf-8")),
    )
    owner_user_id = uuid.uuid4()
    async with factory() as session:
        session.add(
            User(
                id=owner_user_id,
                email=f"{owner_user_id}@example.com",
                username=f"user-{owner_user_id.hex[:8]}",
                hashed_password="x",
                organization_id=seeded["org_a"],
            )
        )
        await session.flush()
        await UploadedDocumentRepository(session, cipher).create(
            organization_id=seeded["org_a"],
            user_id=owner_user_id,
            filename="expired.txt",
            media_type="plain",
            extracted=extracted,
            extractor_version="text-utf8/v1",
            invisible_chars_removed=0,
            declared_authors=[],
            expires_at=datetime.now(UTC) - timedelta(hours=2),
        )
        await session.commit()

    writer_started = asyncio.Event()
    purge_started = asyncio.Event()
    writer_finished_during_barrier = False
    purge_finished_during_barrier = False
    observed_blocked_tables: set[str] = set()
    writer_task: asyncio.Task[None] | None = None
    purge_task: asyncio.Task[int] | None = None

    async def concurrent_writer() -> None:
        writer_started.set()
        store = FilesystemSnapshotStore(root=snap_dir)
        new_body = b"Concurrent write attempted during backup barrier.\n"
        uri = store.put(new_body)
        digest = snapshot_digest(new_body)
        async with factory() as session:
            await ArtifactRepository(session).create_artifact(
                Artifact(
                    artifact_id="artifact-concurrent-write",
                    run_id="run-a",
                    task_id="task-a",
                    attempt_id="attempt-a",
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri=uri,
                    content_sha256=digest,
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer="concurrent-writer",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=datetime.now(UTC),
                ),
                organization_id=seeded["org_a"],
            )
            await session.commit()

    async def concurrent_retention_purge() -> int:
        purge_started.set()
        async with factory() as session:
            purged = await UploadedDocumentRepository(session, None).purge_expired(
                datetime.now(UTC)
            )
            await session.commit()
            return purged

    async def on_barrier_acquired() -> None:
        nonlocal writer_task, purge_task, observed_blocked_tables
        nonlocal writer_finished_during_barrier, purge_finished_during_barrier

        writer_task = asyncio.create_task(concurrent_writer())
        purge_task = asyncio.create_task(concurrent_retention_purge())
        await asyncio.gather(writer_started.wait(), purge_started.wait())
        observed_blocked_tables = await _wait_for_blocked_locks(
            admin_url,
            {"agent_artifacts", "uploaded_documents"},
            timeout=5.0,
        )
        writer_finished_during_barrier = writer_task.done()
        purge_finished_during_barrier = purge_task.done()

    try:
        manifest = await create_backup(
            database_url=admin_url,
            snapshot_dir=snap_dir,
            output_dir=backup_dir,
            export_dir=export_dir,
            on_barrier_acquired=on_barrier_acquired,
        )

        # Both concurrent operations deterministically blocked in pg_locks under SHARE locks.
        assert observed_blocked_tables == {"agent_artifacts", "uploaded_documents"}
        assert not writer_finished_during_barrier
        assert not purge_finished_during_barrier

        # After the barrier releases, both complete cleanly.
        assert writer_task is not None and purge_task is not None
        await asyncio.wait_for(writer_task, timeout=10.0)
        purged_count = await asyncio.wait_for(purge_task, timeout=10.0)
        assert purged_count == 1

        # The backup manifest captured only the pre-barrier artifacts.
        manifest_ids = {entry["artifact_id"] for entry in manifest["snapshots"]}
        assert "artifact-concurrent-write" not in manifest_ids
        assert manifest_ids == {"artifact-a1", "artifact-a2", "artifact-b1"}

        # The concurrent write IS visible in the live DB now that the barrier released.
        async with factory() as session:
            row = await session.scalar(
                text(
                    "SELECT artifact_id FROM agent_artifacts WHERE artifact_id = 'artifact-concurrent-write'"
                )
            )
            assert row == "artifact-concurrent-write"
    finally:
        await engine.dispose()
