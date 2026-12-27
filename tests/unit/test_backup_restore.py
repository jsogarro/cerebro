"""Unit tests for backup/restore security, snapshot export ordering, and fail-closed durability."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from scripts import backup_restore as br
from src.api import main as api_main
from src.api.routes import health
from src.core.acquisition.snapshots import (
    FilesystemSnapshotStore,
    SnapshotStorageUnavailableError,
    verify_snapshot_storage,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeConn:
    """Minimal asyncpg connection stand-in recording statement and transaction order."""

    def __init__(
        self,
        *,
        tables: list[str] | None = None,
        artifacts: list[dict[str, Any]] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        exports: list[dict[str, Any]] | None = None,
        has_report_formats: bool = True,
        snapshot_id: str = "00000003-00000042-1",
    ) -> None:
        self.tables = tables if tables is not None else list(br.BARRIER_TABLES)
        self.artifacts = artifacts or []
        self.evidence = evidence or []
        self.exports = exports or []
        self.has_report_formats = has_report_formats
        self.snapshot_id = snapshot_id
        self.events: list[str] = []
        self.in_tx = False
        self.closed = False

    @asynccontextmanager
    async def transaction(self, *, isolation: str | None = None) -> Any:
        self.events.append(f"BEGIN:{isolation}")
        self.in_tx = True
        try:
            yield
        finally:
            self.in_tx = False
            self.events.append("COMMIT")

    async def execute(self, sql: str, *_args: Any) -> str:
        self.events.append(f"EXEC:{sql.strip().splitlines()[0]}")
        return "OK"

    async def fetchval(self, sql: str, *_args: Any) -> Any:
        self.events.append(f"FETCHVAL:{sql.strip().splitlines()[0]}")
        if "pg_export_snapshot" in sql:
            return self.snapshot_id
        if "to_regclass('public.report_formats')" in sql:
            return self.has_report_formats
        return None

    async def fetch(self, sql: str, *_args: Any) -> list[dict[str, Any]]:
        self.events.append(f"FETCH:{sql.strip().splitlines()[0]}")
        if "FROM pg_tables" in sql:
            return [{"tablename": t} for t in self.tables]
        if "FROM alembic_version" in sql:
            return [{"version_num": "head_rev"}]
        if "FROM agent_artifacts" in sql:
            return self.artifacts
        if "FROM agent_evidence" in sql:
            return self.evidence
        if "FROM report_formats" in sql:
            return self.exports
        return []

    async def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    "bad_digest",
    [
        "",
        "short",
        "../etc/passwd" + "a" * 51,
        "A" * 64,
        "g" * 64,
        "a" * 63 + "/",
        "a" * 65,
    ],
)
def test_relative_snapshot_path_rejects_invalid_digests(bad_digest: str) -> None:
    with pytest.raises(ValueError, match="invalid sha256 digest"):
        br._relative_snapshot_path(bad_digest)


def test_relative_snapshot_path_accepts_lowercase_sha256() -> None:
    digest = "0123456789abcdef" * 4
    assert br._relative_snapshot_path(digest) == f"01/{digest}"


@pytest.mark.asyncio
async def test_create_backup_locks_before_snapshot_and_exports_snapshot_to_pg_dump(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    conn = _FakeConn(snapshot_id="00000009-00000123-1")

    async def fake_connect(_url: str) -> _FakeConn:
        return conn

    dump_calls: list[dict[str, Any]] = []

    def fake_pg_dump(
        database_url: str, dump_path: Path, *, snapshot_id: str | None = None
    ) -> None:
        dump_calls.append(
            {
                "database_url": database_url,
                "dump_path": dump_path,
                "snapshot_id": snapshot_id,
                "in_tx": conn.in_tx,
            }
        )
        dump_path.write_text("-- dump\n", encoding="utf-8")

    monkeypatch.setattr(br.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(br, "_run_pg_dump", fake_pg_dump)

    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    out_dir = tmp_path / "out"
    dump_path = out_dir / "dump.sql"

    await br.create_backup(
        database_url="postgresql://user:secret@localhost:5432/db",
        snapshot_dir=snap_dir,
        output_dir=out_dir,
        dump_sql_path=dump_path,
    )

    begin_idx = conn.events.index("BEGIN:repeatable_read")
    pg_tables_idx = next(i for i, e in enumerate(conn.events) if "FROM pg_tables" in e)
    lock_idx = next(i for i, e in enumerate(conn.events) if "LOCK TABLE" in e)
    export_idx = next(i for i, e in enumerate(conn.events) if "pg_export_snapshot" in e)

    assert pg_tables_idx < begin_idx
    assert lock_idx == begin_idx + 1
    assert export_idx == lock_idx + 1
    assert len(dump_calls) == 1
    assert dump_calls[0]["snapshot_id"] == "00000009-00000123-1"
    assert dump_calls[0]["in_tx"] is True


def test_run_pg_dump_uses_pgpassword_streams_to_file_and_preserves_acls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(
        cmd: list[str],
        *,
        stdout: Any,
        stderr: Any,
        env: dict[str, str],
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        captured["cmd"] = cmd
        captured["env"] = env
        captured["stdout_fileno"] = stdout.fileno()
        captured["check"] = check
        stdout.write(b"GRANT SELECT ON TABLE public.agent_runs TO cerebro_maint;\n")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(br.shutil, "which", lambda _name: "/usr/bin/pg_dump")
    monkeypatch.setattr(br.subprocess, "run", fake_run)

    dump_path = tmp_path / "nested" / "dump.sql"
    br._run_pg_dump(
        "postgresql+asyncpg://research:super%2Fsecret@127.0.0.1:5432/research_db",
        dump_path,
        snapshot_id="00000001-00000002-1",
    )

    cmd = captured["cmd"]
    assert "--no-owner" in cmd
    assert "--no-acl" not in cmd
    assert "--snapshot" in cmd
    assert "00000001-00000002-1" in cmd
    assert all("super" not in arg and "secret" not in arg for arg in cmd)
    assert captured["env"]["PGPASSWORD"] == "super/secret"
    assert (
        dump_path.read_text(encoding="utf-8")
        == "GRANT SELECT ON TABLE public.agent_runs TO cerebro_maint;\n"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.txt",
        "sub/../../outside.txt",
        "/etc/passwd",
    ],
)
async def test_create_backup_rejects_export_path_traversal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_path: str,
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("top-secret", encoding="utf-8")
    export_dir = tmp_path / "exports"
    export_dir.mkdir()
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()

    conn = _FakeConn(
        exports=[
            {
                "format_id": "fmt-1",
                "report_id": "rep-1",
                "format_type": "markdown",
                "file_path": bad_path,
                "file_hash": None,
                "file_size": 10,
            }
        ]
    )

    async def fake_connect(_url: str) -> _FakeConn:
        return conn

    monkeypatch.setattr(br.asyncpg, "connect", fake_connect)

    with pytest.raises(br.BackupIntegrityError, match="escapes export root"):
        await br.create_backup(
            database_url="postgresql://u:p@localhost/db",
            snapshot_dir=snap_dir,
            output_dir=tmp_path / "backup",
            export_dir=export_dir,
        )


@pytest.mark.asyncio
async def test_create_backup_omits_relative_path_for_draft_and_rejects_bad_digest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()

    good_digest = "a" * 64
    conn_draft = _FakeConn(
        artifacts=[
            {
                "artifact_id": "art-draft",
                "organization_id": "11111111-1111-1111-1111-111111111111",
                "run_id": "run-1",
                "storage_uri": f"file://{snap_dir / 'aa' / good_digest}",
                "content_sha256": good_digest,
                "status": "draft",
            }
        ]
    )

    async def connect_draft(_url: str) -> _FakeConn:
        return conn_draft

    monkeypatch.setattr(br.asyncpg, "connect", connect_draft)
    manifest = await br.create_backup(
        database_url="postgresql://u:p@localhost/db",
        snapshot_dir=snap_dir,
        output_dir=tmp_path / "backup-draft",
    )
    assert len(manifest["snapshots"]) == 1
    assert "relative_path" not in manifest["snapshots"][0]

    conn_bad = _FakeConn(
        artifacts=[
            {
                "artifact_id": "art-bad",
                "organization_id": "11111111-1111-1111-1111-111111111111",
                "run_id": "run-1",
                "storage_uri": "file:///tmp/x",
                "content_sha256": "../" + "a" * 61,
                "status": "draft",
            }
        ]
    )

    async def connect_bad(_url: str) -> _FakeConn:
        return conn_bad

    monkeypatch.setattr(br.asyncpg, "connect", connect_bad)
    with pytest.raises(br.BackupIntegrityError, match="invalid digest"):
        await br.create_backup(
            database_url="postgresql://u:p@localhost/db",
            snapshot_dir=snap_dir,
            output_dir=tmp_path / "backup-bad",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_rel", ["../secret.txt", "/etc/passwd", "a/../../b"])
async def test_verify_restore_rejects_export_path_traversal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_rel: str,
) -> None:
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir()
    restored_snaps = tmp_path / "restored_snaps"
    restored_snaps.mkdir()
    restored_exports = tmp_path / "restored_exports"
    restored_exports.mkdir()

    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"secret")
    secret_hash = hashlib.sha256(b"secret").hexdigest()

    manifest = {
        "manifest_version": "1",
        "alembic_revision": "head_rev",
        "snapshots": [],
        "export_artifacts": [
            {
                "format_id": "fmt-1",
                "report_id": "rep-1",
                "format_type": "markdown",
                "relative_path": bad_rel,
                "content_sha256": secret_hash,
            }
        ],
    }
    (backup_dir / br.MANIFEST_FILENAME).write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    conn = _FakeConn(
        exports=[
            {
                "format_id": "fmt-1",
                "report_id": "rep-1",
                "format_type": "markdown",
                "file_path": "report.md",
                "file_hash": secret_hash,
                "file_size": 6,
            }
        ]
    )

    async def fake_connect(_url: str) -> _FakeConn:
        return conn

    monkeypatch.setattr(br.asyncpg, "connect", fake_connect)

    with pytest.raises(br.RestoreVerificationError, match="unsafe relative path"):
        await br.verify_restore(
            backup_dir=backup_dir,
            database_url="postgresql://u:p@localhost/db",
            restored_snapshot_dir=restored_snaps,
            restored_export_dir=restored_exports,
        )


def test_restart_continuity_and_fail_closed_snapshot_durability(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from src.api.main import app

    persistent_dir = tmp_path / "persistent_volume"
    payload = b"Evidence persisted across restart/replacement.\n"
    uri = FilesystemSnapshotStore(root=persistent_dir).put(payload)

    # Simulate replacement process booting against the persistent volume.
    replacement_store = FilesystemSnapshotStore(root=persistent_dir)
    replacement_store.verify_ready(require_existing=True, expected_uris=[uri])
    assert replacement_store.get(uri) == payload

    async def ok() -> None:
        return None

    app.state.audit_logger = SimpleNamespace(
        flush_task=SimpleNamespace(done=lambda: False)
    )
    monkeypatch.setattr(health, "_check_database", ok)
    monkeypatch.setattr(health, "_check_redis", ok)
    monkeypatch.setattr(health, "_check_jwt_keys", ok)
    try:
        # Healthy persistent directory -> /ready is 200.
        monkeypatch.setattr(health.settings, "ENVIRONMENT", "development")
        monkeypatch.setattr(health.settings, "SOURCE_SNAPSHOT_DIR", str(persistent_dir))
        resp_ok = TestClient(app).get("/ready")
        assert resp_ok.status_code == 200
        assert resp_ok.json()["checks"]["snapshot_store"] == "ok"

        # Absent volume in production -> fails startup check and /ready returns 503.
        absent = tmp_path / "unmounted_volume"
        monkeypatch.setattr(health.settings, "ENVIRONMENT", "production")
        monkeypatch.setattr(health.settings, "SOURCE_SNAPSHOT_DIR", str(absent))
        with pytest.raises(SnapshotStorageUnavailableError):
            verify_snapshot_storage(absent, require_existing=True, forbid_temp=True)
        resp_absent = TestClient(app).get("/ready")
        assert resp_absent.status_code == 503
        assert resp_absent.json()["checks"]["snapshot_store"] == "unavailable"
        assert not absent.exists()

        # Ephemeral /tmp in production -> fails startup check and /ready returns 503.
        monkeypatch.setattr(health.settings, "SOURCE_SNAPSHOT_DIR", "/tmp/cerebro-bad")
        with pytest.raises(SnapshotStorageUnavailableError):
            verify_snapshot_storage(
                Path("/tmp/cerebro-bad"), require_existing=True, forbid_temp=True
            )
        resp_tmp = TestClient(app).get("/ready")
        assert resp_tmp.status_code == 503
        assert resp_tmp.json()["checks"]["snapshot_store"] == "unavailable"

        # Unwritable volume -> fails startup check and /ready returns 503.
        readonly = tmp_path / "readonly_volume"
        readonly.mkdir()
        readonly.chmod(0o555)
        try:
            monkeypatch.setattr(health.settings, "ENVIRONMENT", "development")
            monkeypatch.setattr(health.settings, "SOURCE_SNAPSHOT_DIR", str(readonly))
            with pytest.raises(SnapshotStorageUnavailableError):
                verify_snapshot_storage(readonly, require_existing=True)
            resp_ro = TestClient(app).get("/ready")
            assert resp_ro.status_code == 503
            assert resp_ro.json()["checks"]["snapshot_store"] == "unavailable"
        finally:
            readonly.chmod(0o755)
    finally:
        del app.state.audit_logger


@pytest.mark.parametrize(
    "bad_dir_kind",
    ["missing", "ephemeral"],
)
def test_production_lifespan_fails_closed_for_missing_or_ephemeral_snapshot_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_dir_kind: str,
) -> None:
    target = (
        str(tmp_path / "missing-prod-snapshots")
        if bad_dir_kind == "missing"
        else "/tmp/cerebro-ephemeral-snapshots"
    )
    monkeypatch.setattr(api_main.settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(
        api_main.settings, "DOCUMENT_ENCRYPTION_KEY", Fernet.generate_key().decode()
    )
    monkeypatch.setattr(api_main.settings, "SOURCE_SNAPSHOT_DIR", target)

    with (
        pytest.raises(SnapshotStorageUnavailableError),
        TestClient(api_main.app),
    ):
        pass


def test_verify_restore_shell_script_is_executable_and_valid_bash() -> None:
    script = REPO_ROOT / "scripts" / "verify_restore.sh"
    assert script.is_file()
    assert os.access(script, os.X_OK), "scripts/verify_restore.sh must be executable"
    result = subprocess.run(
        ["bash", "-n", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_verify_restore_waits_for_postgres_over_tcp(tmp_path: Path) -> None:
    # The image's init phase runs a socket-only server that a socket probe
    # reports ready before the final server starts, resetting the drill's TCP
    # connections; only a TCP probe waits for the server the drill uses.
    calls = tmp_path / "docker-calls.txt"
    stub = tmp_path / "bin" / "docker"
    stub.parent.mkdir()
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{calls}"\n'
        'case "$1" in run) echo stub-cid ;; port) echo 127.0.0.1:1 ;; esac\n'
    )
    stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{stub.parent}:{os.environ['PATH']}",
        "PYTHON_BIN": "/usr/bin/false",
    }

    subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "verify_restore.sh")],
        env=env,
        capture_output=True,
        timeout=60,
        check=False,
    )

    probes = [c for c in calls.read_text().splitlines() if "pg_isready" in c]
    assert probes
    assert all("-h 127.0.0.1" in c for c in probes), probes
