#!/usr/bin/env python3
"""Backup manifest generation, quiescence barrier, and disposable restore verification.

Captures a consistent snapshot of the PostgreSQL schema revision, live ``file://``
snapshot artifacts, filesystem-backed report exports, and non-secret key-version
provenance under a PostgreSQL quiescence barrier (advisory lock + ``REPEATABLE READ``
+ ``SHARE`` table locks that serialize concurrent writers and retention purges).

Restore verification runs strictly against a disposable database and disposable
snapshot directory, checking every database-referenced digest byte-for-byte and
optionally exercising an authenticated run-evidence API read.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404 - invokes pinned pg_dump only when requested
import sys
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import asyncpg  # noqa: E402

from src.core.acquisition.resolution import resolve  # noqa: E402
from src.core.acquisition.snapshots import (  # noqa: E402
    FilesystemSnapshotStore,
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    verify_snapshot_storage,
)
from src.core.contracts.redaction import snapshot_digest  # noqa: E402

MANIFEST_VERSION = "1"
MANIFEST_FILENAME = "manifest.json"
BACKUP_LOCK_NAMESPACE = 1128616514  # "CERB"
BACKUP_LOCK_ID = 1111573323  # "BACK"

BARRIER_TABLES: tuple[str, ...] = (
    "agent_artifacts",
    "agent_evidence",
    "uploaded_documents",
    "generated_reports",
    "report_formats",
)


class BackupIntegrityError(RuntimeError):
    """Raised when the source database or snapshot store fails integrity checks."""


class RestoreVerificationError(RuntimeError):
    """Raised when a restored database or snapshot directory fails verification."""


def _asyncpg_url(database_url: str) -> str:
    return database_url.replace("postgresql+asyncpg://", "postgresql://", 1).replace(
        "postgresql+psycopg2://", "postgresql://", 1
    )


def derive_key_provenance(
    *,
    document_encryption_key: str = "",
    jwt_public_key_path: Path | None = None,
) -> dict[str, Any]:
    """Derive non-secret key version identifiers for restore provenance.

    Raw encryption keys and private signing keys are never stored in the backup
    manifest; operators retain those versions in their external secret manager.
    """
    doc_key_ids: list[str] = []
    for idx, part in enumerate(
        (k.strip() for k in document_encryption_key.split(",") if k.strip()), start=1
    ):
        digest = hashlib.sha256(
            b"cerebro:document-key-version:" + part.encode("utf-8")
        ).hexdigest()[:16]
        doc_key_ids.append(f"document-key-v{idx}-{digest}")

    jwt_public_key_id: str | None = None
    if jwt_public_key_path is not None and jwt_public_key_path.is_file():
        pub_digest = hashlib.sha256(jwt_public_key_path.read_bytes()).hexdigest()[:16]
        jwt_public_key_id = f"jwt-pub-{pub_digest}"

    return {
        "document_encryption_key_versions": doc_key_ids,
        "jwt_public_key_version": jwt_public_key_id,
        "secret_manager_required": True,
        "raw_keys_included": False,
    }


def _copy_file_atomic(src: Path, dst: Path, *, mode: int | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".tmp-{uuid.uuid4().hex}"
    try:
        shutil.copyfile(src, tmp)
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _relative_snapshot_path(digest: str) -> str:
    if not _SHA256_HEX_RE.fullmatch(digest):
        raise ValueError(f"invalid sha256 digest: {digest!r}")
    return f"{digest[:2]}/{digest}"


def _resolve_contained_export_path(
    root: Path,
    raw: str,
    *,
    format_id: str,
    error_cls: type[Exception],
    allow_absolute: bool,
) -> Path:
    base = root.expanduser().resolve()
    candidate = Path(raw)
    if not allow_absolute and (candidate.is_absolute() or ".." in candidate.parts):
        raise error_cls(
            f"export format {format_id!r} has unsafe relative path: {raw!r}"
        )
    resolved = (
        candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
    )
    if not resolved.is_relative_to(base) or resolved == base:
        raise error_cls(
            f"export format {format_id!r} path escapes export root: {raw!r}"
        )
    return resolved


def _strip_url_password(database_url: str) -> tuple[str, str | None]:
    normalized = _asyncpg_url(database_url)
    parts = urlsplit(normalized)
    password: str | None = (
        unquote(parts.password) if parts.password is not None else None
    )

    netloc = parts.netloc
    if parts.password is not None:
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = host
        if parts.username is not None:
            netloc = f"{parts.username}@{netloc}"
        if parts.port is not None:
            netloc = f"{netloc}:{parts.port}"

    query = parts.query
    if query:
        filtered: list[tuple[str, str]] = []
        for key, value in parse_qsl(query, keep_blank_values=True):
            if key == "password":
                if password is None:
                    password = value
                continue
            filtered.append((key, value))
        query = urlencode(filtered)

    sanitized = urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
    return sanitized, password


def _run_pg_dump(
    database_url: str,
    dump_path: Path,
    *,
    snapshot_id: str | None = None,
) -> None:
    pg_dump = shutil.which("pg_dump")
    if pg_dump is None:
        raise BackupIntegrityError("pg_dump executable not found on PATH")
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    sanitized_url, password = _strip_url_password(database_url)
    env = os.environ.copy()
    if password is not None:
        env["PGPASSWORD"] = password
    cmd = [pg_dump, "--no-owner"]
    if snapshot_id is not None:
        cmd.extend(["--snapshot", snapshot_id])
    cmd.extend(["--dbname", sanitized_url])

    tmp_path = dump_path.parent / f".tmp-{uuid.uuid4().hex}"
    try:
        with tmp_path.open("wb") as fh:
            result = subprocess.run(  # nosec B603
                cmd,
                stdout=fh,
                stderr=subprocess.PIPE,
                env=env,
                check=False,
            )
        if result.returncode != 0:
            raise BackupIntegrityError(
                f"pg_dump failed ({result.returncode}): "
                f"{result.stderr.decode('utf-8', errors='replace')}"
            )
        os.replace(tmp_path, dump_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


async def _existing_barrier_tables(conn: asyncpg.Connection) -> list[str]:
    rows = await conn.fetch(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename = ANY($1::text[])",
        list(BARRIER_TABLES),
    )
    present = {row["tablename"] for row in rows}
    return [table for table in BARRIER_TABLES if table in present]


async def create_backup(
    *,
    database_url: str,
    snapshot_dir: Path,
    output_dir: Path,
    export_dir: Path | None = None,
    dump_sql_path: Path | None = None,
    document_encryption_key: str = "",
    jwt_public_key_path: Path | None = None,
    on_barrier_acquired: Callable[[], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Capture a consistent backup manifest and snapshot/export bytes under quiescence."""
    snapshot_root = Path(snapshot_dir).expanduser().resolve()
    store = FilesystemSnapshotStore(root=snapshot_root)
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    backup_snapshots_dir = out_root / "snapshots"
    backup_exports_dir = out_root / "exports"

    conn = await asyncpg.connect(_asyncpg_url(database_url))
    try:
        await conn.execute(
            "SELECT pg_advisory_lock($1, $2)", BACKUP_LOCK_NAMESPACE, BACKUP_LOCK_ID
        )
        try:
            tables = await _existing_barrier_tables(conn)
            async with conn.transaction(isolation="repeatable_read"):
                if tables:
                    table_list = ", ".join(tables)
                    await conn.execute(f"LOCK TABLE {table_list} IN SHARE MODE")

                snapshot_id: str | None = None
                if dump_sql_path is not None:
                    snapshot_id = str(
                        await conn.fetchval("SELECT pg_export_snapshot()")
                    )

                if on_barrier_acquired is not None:
                    await on_barrier_acquired()

                rev_rows = await conn.fetch(
                    "SELECT version_num FROM alembic_version ORDER BY version_num"
                )
                revisions = [str(r["version_num"]) for r in rev_rows]
                if not revisions:
                    raise BackupIntegrityError(
                        "alembic_version table has no schema revision"
                    )

                artifact_rows = await conn.fetch(
                    """
                    SELECT artifact_id,
                           organization_id::text AS organization_id,
                           run_id,
                           storage_uri,
                           content_sha256,
                           status
                    FROM agent_artifacts
                    WHERE deleted_at IS NULL
                    ORDER BY artifact_id
                    """
                )

                snapshots_manifest: list[dict[str, Any]] = []
                live_file_digests: dict[str, str] = {}
                skipped_invalidated = 0

                for row in artifact_rows:
                    status = str(row["status"])
                    storage_uri = str(row["storage_uri"])
                    if status == "invalidated":
                        skipped_invalidated += 1
                        continue
                    if not storage_uri.startswith("file://"):
                        continue

                    artifact_id = str(row["artifact_id"])
                    expected_digest = str(row["content_sha256"])
                    try:
                        rel_snapshot = _relative_snapshot_path(expected_digest)
                    except ValueError as exc:
                        raise BackupIntegrityError(
                            f"artifact {artifact_id!r} has invalid digest: {exc}"
                        ) from exc

                    entry: dict[str, Any] = {
                        "artifact_id": artifact_id,
                        "organization_id": row["organization_id"],
                        "run_id": str(row["run_id"]),
                        "storage_uri": storage_uri,
                        "content_sha256": expected_digest,
                        "status": status,
                    }

                    if status == "final":
                        try:
                            data = store.get(storage_uri)
                        except (SnapshotNotFoundError, SnapshotIntegrityError) as exc:
                            raise BackupIntegrityError(
                                f"artifact {artifact_id!r} failed snapshot verification: {exc}"
                            ) from exc
                        actual_digest = snapshot_digest(data)
                        if actual_digest != expected_digest:
                            raise BackupIntegrityError(
                                f"artifact {artifact_id!r} digest mismatch: "
                                f"db={expected_digest} disk={actual_digest}"
                            )
                        src_path = snapshot_root / rel_snapshot
                        dst_path = backup_snapshots_dir / rel_snapshot
                        if not dst_path.exists():
                            try:
                                _copy_file_atomic(src_path, dst_path, mode=0o444)
                            except FileNotFoundError as exc:
                                raise BackupIntegrityError(
                                    f"artifact {artifact_id!r} vanished during backup copy: {src_path}"
                                ) from exc
                        entry["relative_path"] = rel_snapshot
                        entry["byte_length"] = len(data)
                        live_file_digests[artifact_id] = expected_digest

                    snapshots_manifest.append(entry)

                evidence_rows = await conn.fetch(
                    """
                    SELECT evidence_id, run_id, snapshot_artifact_id, content_sha256
                    FROM agent_evidence
                    ORDER BY evidence_id
                    """
                )
                checked_evidence = 0
                for ev in evidence_rows:
                    art_id = str(ev["snapshot_artifact_id"])
                    if art_id not in live_file_digests:
                        continue
                    if str(ev["content_sha256"]) != live_file_digests[art_id]:
                        raise BackupIntegrityError(
                            f"evidence {ev['evidence_id']!r} digest disagrees with "
                            f"artifact {art_id!r}"
                        )
                    checked_evidence += 1

                export_manifest: list[dict[str, Any]] = []
                if "report_formats" in tables:
                    export_rows = await conn.fetch(
                        """
                        SELECT id::text AS format_id,
                               report_id::text AS report_id,
                               format_type,
                               file_path,
                               file_hash,
                               file_size
                        FROM report_formats
                        WHERE deleted_at IS NULL
                          AND file_path IS NOT NULL
                          AND file_path <> ''
                        ORDER BY id
                        """
                    )
                    if export_rows and export_dir is None:
                        raise BackupIntegrityError(
                            "report_formats contains filesystem exports; --export-dir is required"
                        )
                    export_root = (
                        Path(export_dir).expanduser().resolve()
                        if export_dir is not None
                        else None
                    )
                    for exp in export_rows:
                        assert export_root is not None
                        resolved_exp = _resolve_contained_export_path(
                            export_root,
                            str(exp["file_path"]),
                            format_id=str(exp["format_id"]),
                            error_cls=BackupIntegrityError,
                            allow_absolute=True,
                        )
                        if not resolved_exp.is_file():
                            raise BackupIntegrityError(
                                f"export format {exp['format_id']!r} missing file {resolved_exp}"
                            )
                        exp_bytes = resolved_exp.read_bytes()
                        exp_digest = hashlib.sha256(exp_bytes).hexdigest()
                        if exp["file_hash"] and str(exp["file_hash"]) != exp_digest:
                            raise BackupIntegrityError(
                                f"export format {exp['format_id']!r} digest mismatch: "
                                f"db={exp['file_hash']} disk={exp_digest}"
                            )
                        rel_name = f"{exp['format_id']}-{resolved_exp.name}"
                        dst_exp = _resolve_contained_export_path(
                            backup_exports_dir,
                            rel_name,
                            format_id=str(exp["format_id"]),
                            error_cls=BackupIntegrityError,
                            allow_absolute=False,
                        )
                        _copy_file_atomic(resolved_exp, dst_exp)
                        export_manifest.append(
                            {
                                "format_id": str(exp["format_id"]),
                                "report_id": str(exp["report_id"]),
                                "format_type": str(exp["format_type"]),
                                "original_path": str(exp["file_path"]),
                                "relative_path": rel_name,
                                "content_sha256": exp_digest,
                                "byte_length": len(exp_bytes),
                            }
                        )

                if dump_sql_path is not None:
                    await asyncio.to_thread(
                        _run_pg_dump,
                        database_url,
                        dump_sql_path,
                        snapshot_id=snapshot_id,
                    )

                manifest: dict[str, Any] = {
                    "manifest_version": MANIFEST_VERSION,
                    "created_at": datetime.now(UTC).isoformat(),
                    "alembic_revision": revisions[0]
                    if len(revisions) == 1
                    else revisions,
                    "source_snapshot_dir": str(snapshot_root),
                    "snapshots": snapshots_manifest,
                    "skipped_invalidated_artifacts": skipped_invalidated,
                    "evidence_verified_count": checked_evidence,
                    "export_artifacts": export_manifest,
                    "key_provenance": derive_key_provenance(
                        document_encryption_key=document_encryption_key,
                        jwt_public_key_path=jwt_public_key_path,
                    ),
                }

            (out_root / MANIFEST_FILENAME).write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return manifest
        finally:
            await conn.execute(
                "SELECT pg_advisory_unlock($1, $2)",
                BACKUP_LOCK_NAMESPACE,
                BACKUP_LOCK_ID,
            )
    finally:
        await conn.close()


def stage_restore_files(
    *,
    backup_dir: Path,
    restored_snapshot_dir: Path,
    restored_export_dir: Path | None = None,
) -> None:
    """Copy backed-up snapshot and export files into disposable restore directories."""
    b_root = Path(backup_dir).expanduser().resolve()
    snap_src = b_root / "snapshots"
    snap_dst = Path(restored_snapshot_dir).expanduser().resolve()
    snap_dst.mkdir(parents=True, exist_ok=True)
    if snap_src.is_dir():
        for src_file in sorted(snap_src.rglob("*")):
            if src_file.is_file():
                rel = src_file.relative_to(snap_src)
                _copy_file_atomic(src_file, snap_dst / rel, mode=0o444)

    exp_src = b_root / "exports"
    if restored_export_dir is not None and exp_src.is_dir():
        exp_dst = Path(restored_export_dir).expanduser().resolve()
        exp_dst.mkdir(parents=True, exist_ok=True)
        for src_file in sorted(exp_src.rglob("*")):
            if src_file.is_file():
                rel = src_file.relative_to(exp_src)
                _copy_file_atomic(src_file, exp_dst / rel)


async def verify_restore(
    *,
    backup_dir: Path,
    database_url: str,
    restored_snapshot_dir: Path,
    restored_export_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify every manifest and DB-referenced snapshot/export byte-for-byte."""
    b_root = Path(backup_dir).expanduser().resolve()
    manifest_path = b_root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise RestoreVerificationError(f"backup manifest missing: {manifest_path}")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))

    restored_root = verify_snapshot_storage(
        Path(restored_snapshot_dir), require_existing=True
    )
    store = FilesystemSnapshotStore(root=restored_root)

    conn = await asyncpg.connect(_asyncpg_url(database_url))
    try:
        rev_rows = await conn.fetch(
            "SELECT version_num FROM alembic_version ORDER BY version_num"
        )
        revisions = [str(r["version_num"]) for r in rev_rows]
        actual_rev: str | list[str] = revisions[0] if len(revisions) == 1 else revisions
        if actual_rev != manifest.get("alembic_revision"):
            raise RestoreVerificationError(
                f"alembic revision mismatch: expected {manifest.get('alembic_revision')!r}, "
                f"got {actual_rev!r}"
            )

        db_rows = await conn.fetch(
            """
            SELECT artifact_id,
                   organization_id::text AS organization_id,
                   run_id,
                   storage_uri,
                   content_sha256,
                   status
            FROM agent_artifacts
            WHERE deleted_at IS NULL
              AND status <> 'invalidated'
              AND storage_uri LIKE 'file://%'
            ORDER BY artifact_id
            """
        )

        manifest_by_id = {
            entry["artifact_id"]: entry for entry in manifest.get("snapshots", [])
        }
        db_by_id = {str(r["artifact_id"]): r for r in db_rows}

        missing_from_db = sorted(set(manifest_by_id) - set(db_by_id))
        extra_in_db = sorted(set(db_by_id) - set(manifest_by_id))
        if missing_from_db or extra_in_db:
            raise RestoreVerificationError(
                f"artifact set mismatch between manifest and restored DB: "
                f"missing_from_db={missing_from_db} extra_in_db={extra_in_db}"
            )

        verified_snapshots: dict[str, bytes] = {}
        for artifact_id, row in db_by_id.items():
            entry = manifest_by_id[artifact_id]
            expected_digest = str(row["content_sha256"])
            if expected_digest != entry["content_sha256"]:
                raise RestoreVerificationError(
                    f"artifact {artifact_id!r} digest mismatch between DB and manifest"
                )
            if str(row["status"]) != "final":
                continue

            try:
                rel_snapshot = _relative_snapshot_path(expected_digest)
            except ValueError as exc:
                raise RestoreVerificationError(
                    f"artifact {artifact_id!r} has invalid digest: {exc}"
                ) from exc
            restored_path = restored_root / rel_snapshot
            restored_uri = f"file://{restored_path}"
            try:
                data = store.get(restored_uri)
            except (SnapshotNotFoundError, SnapshotIntegrityError) as exc:
                raise RestoreVerificationError(
                    f"restored snapshot failed verification for artifact {artifact_id!r}: {exc}"
                ) from exc
            actual_digest = snapshot_digest(data)
            if actual_digest != expected_digest:
                raise RestoreVerificationError(
                    f"restored snapshot digest mismatch for {artifact_id!r}: "
                    f"expected={expected_digest} actual={actual_digest}"
                )
            verified_snapshots[artifact_id] = data

        evidence_rows = await conn.fetch(
            """
            SELECT evidence_id, snapshot_artifact_id, content_sha256, locator
            FROM agent_evidence
            ORDER BY evidence_id
            """
        )
        verified_evidence = 0
        for ev in evidence_rows:
            art_id = str(ev["snapshot_artifact_id"])
            if art_id not in verified_snapshots:
                continue
            expected_digest = str(ev["content_sha256"])
            data = verified_snapshots[art_id]
            if snapshot_digest(data) != expected_digest:
                raise RestoreVerificationError(
                    f"restored evidence {ev['evidence_id']!r} digest mismatch"
                )
            try:
                resolve(str(ev["locator"]), data)
            except Exception as exc:
                raise RestoreVerificationError(
                    f"restored evidence {ev['evidence_id']!r} locator failed to resolve: {exc}"
                ) from exc
            verified_evidence += 1

        has_report_formats = bool(
            await conn.fetchval(
                "SELECT to_regclass('public.report_formats') IS NOT NULL"
            )
        )
        manifest_exports = manifest.get("export_artifacts", [])
        manifest_exports_by_id: dict[str, dict[str, Any]] = {}
        for exp in manifest_exports:
            fid = str(exp["format_id"])
            if fid in manifest_exports_by_id:
                raise RestoreVerificationError(
                    f"duplicate export format_id in manifest: {fid!r}"
                )
            manifest_exports_by_id[fid] = exp

        if not has_report_formats:
            if manifest_exports_by_id:
                raise RestoreVerificationError(
                    "manifest lists export_artifacts but report_formats table is missing in restored DB"
                )
            export_db_rows: list[Any] = []
        else:
            export_db_rows = await conn.fetch(
                """
                SELECT id::text AS format_id,
                       report_id::text AS report_id,
                       format_type,
                       file_path,
                       file_hash,
                       file_size
                FROM report_formats
                WHERE deleted_at IS NULL
                  AND file_path IS NOT NULL
                  AND file_path <> ''
                ORDER BY id
                """
            )

        db_exports_by_id = {str(r["format_id"]): r for r in export_db_rows}
        missing_exports_from_db = sorted(
            set(manifest_exports_by_id) - set(db_exports_by_id)
        )
        extra_exports_in_db = sorted(
            set(db_exports_by_id) - set(manifest_exports_by_id)
        )
        if missing_exports_from_db or extra_exports_in_db:
            raise RestoreVerificationError(
                "export artifact set mismatch between manifest and restored DB: "
                f"missing_from_db={missing_exports_from_db} "
                f"extra_in_db={extra_exports_in_db}"
            )

        exp_base = (
            Path(restored_export_dir).expanduser().resolve()
            if restored_export_dir is not None
            else (b_root / "exports").resolve()
        )
        verified_exports = 0
        for format_id, db_exp in db_exports_by_id.items():
            exp = manifest_exports_by_id[format_id]
            expected_hash = str(exp["content_sha256"])
            if db_exp["file_hash"] and str(db_exp["file_hash"]) != expected_hash:
                raise RestoreVerificationError(
                    f"export {format_id!r} digest mismatch between DB and manifest: "
                    f"db={db_exp['file_hash']} manifest={expected_hash}"
                )
            rel = str(exp["relative_path"])
            exp_path = _resolve_contained_export_path(
                exp_base,
                rel,
                format_id=format_id,
                error_cls=RestoreVerificationError,
                allow_absolute=False,
            )
            if not exp_path.is_file():
                raise RestoreVerificationError(
                    f"restored export missing: {format_id!r} ({exp_path})"
                )
            actual_hash = hashlib.sha256(exp_path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                raise RestoreVerificationError(
                    f"restored export digest mismatch for {format_id!r}: "
                    f"expected={expected_hash} actual={actual_hash}"
                )
            verified_exports += 1

        return {
            "status": "ok",
            "alembic_revision": actual_rev,
            "verified_snapshots": len(verified_snapshots),
            "verified_evidence": verified_evidence,
            "verified_exports": verified_exports,
        }
    finally:
        await conn.close()


async def verify_authenticated_read(
    *,
    database_url: str,
    restored_snapshot_dir: Path,
    run_id: str,
    organization_id: str,
) -> dict[str, Any]:
    """Run an authenticated GET /api/v1/runs/{run_id}/evidence against restored data."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

    from src.api.main import app
    from src.auth.jwt_service import JWTService
    from src.middleware.auth_middleware import get_jwt_service
    from src.models.db.session import get_session

    async_url = _asyncpg_url(database_url).replace(
        "postgresql://", "postgresql+asyncpg://", 1
    )
    engine = create_async_engine(async_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    class _InMemoryRevocationStore:
        async def exists(self, _key: str) -> int:
            return 0

        async def get(self, _key: str) -> None:
            return None

        async def setex(self, _key: str, _ttl: int, _value: str) -> bool:
            return True

    import tempfile

    with tempfile.TemporaryDirectory(prefix="cerebro-restore-jwt-") as key_dir:
        priv_path = Path(key_dir) / "jwt_private.pem"
        pub_path = Path(key_dir) / "jwt_public.pem"
        priv_path.write_bytes(priv_pem)
        pub_path.write_bytes(pub_pem)
        jwt_service = JWTService(
            redis_client=_InMemoryRevocationStore(),
            private_key_path=str(priv_path),
            public_key_path=str(pub_path),
        )
        token_pair = await jwt_service.generate_token_pair(
            user_id=str(uuid.uuid4()),
            email="restore-drill@example.com",
            roles=["researcher"],
            organization_id=organization_id,
        )

    async def override_session() -> Any:
        async with factory() as session:
            yield session

    async def override_jwt() -> JWTService:
        return jwt_service

    class _NoOpAuditLogger:
        async def log_event(self, **_kwargs: Any) -> str:
            return "restore-drill-audit"

        async def flush_buffer(self) -> None:
            return None

    previous_overrides = dict(app.dependency_overrides)
    previous_audit = getattr(app.state, "audit_logger", None)
    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_jwt_service] = override_jwt
    app.state.audit_logger = _NoOpAuditLogger()
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport, base_url="http://restore"
        ) as client:
            unauth = await client.get(f"/api/v1/runs/{run_id}/evidence")
            if unauth.status_code != 401:
                raise RestoreVerificationError(
                    f"expected 401 for unauthenticated evidence read, got {unauth.status_code}"
                )
            resp = await client.get(
                f"/api/v1/runs/{run_id}/evidence",
                headers={"Authorization": f"Bearer {token_pair.access_token}"},
            )
            if resp.status_code != 200:
                raise RestoreVerificationError(
                    f"authenticated evidence read failed ({resp.status_code}): {resp.text}"
                )
            payload = resp.json()
            items = payload.get("items", [])
            if not items:
                raise RestoreVerificationError(
                    f"authenticated evidence read returned 0 items for run {run_id!r}"
                )
            store = FilesystemSnapshotStore(
                root=Path(restored_snapshot_dir).expanduser().resolve()
            )
            for item in items:
                digest = item["content_sha256"]
                try:
                    rel_snapshot = _relative_snapshot_path(digest)
                except ValueError as exc:
                    raise RestoreVerificationError(
                        f"evidence {item['evidence_id']!r} has invalid digest: {exc}"
                    ) from exc
                uri = f"file://{store.root / rel_snapshot}"
                data = store.get(uri)
                if snapshot_digest(data) != digest:
                    raise RestoreVerificationError(
                        f"evidence {item['evidence_id']!r} digest mismatch on readback"
                    )
                resolve(item["locator"], data)
            return {"run_id": run_id, "evidence_items": len(items), "status": "ok"}
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
        if previous_audit is None:
            if hasattr(app.state, "audit_logger"):
                delattr(app.state, "audit_logger")
        else:
            app.state.audit_logger = previous_audit
        await engine.dispose()


async def seed_drill_dataset(
    *, database_url: str, snapshot_dir: Path
) -> dict[str, str]:
    """Seed a deterministic multi-tenant dataset for a disposable restore drill."""
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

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
    from src.repositories.artifact_repository import ArtifactRepository
    from src.repositories.evidence_repository import EvidenceRepository
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    snapshot_root = verify_snapshot_storage(Path(snapshot_dir))
    store = FilesystemSnapshotStore(root=snapshot_root)
    async_url = _asyncpg_url(database_url).replace(
        "postgresql://", "postgresql+asyncpg://", 1
    )
    engine = create_async_engine(async_url)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    now = datetime.now(UTC)

    org_a = uuid.UUID("11111111-1111-1111-1111-111111111111")
    org_b = uuid.UUID("22222222-2222-2222-2222-222222222222")
    body_a = b"Tenant A durable source evidence payload for restore verification.\n"
    body_b = b"Tenant B durable source evidence payload for restore verification.\n"
    uri_a = store.put(body_a)
    uri_b = store.put(body_b)
    digest_a = snapshot_digest(body_a)
    digest_b = snapshot_digest(body_b)

    try:
        async with factory() as session:
            run_repo = RunLifecycleRepository(session)
            art_repo = ArtifactRepository(session)
            ev_repo = EvidenceRepository(session)

            for label, org, body, uri, digest in (
                ("a", org_a, body_a, uri_a, digest_a),
                ("b", org_b, body_b, uri_b, digest_b),
            ):
                run_id = f"drill-run-{label}"
                task_id = f"drill-task-{label}"
                attempt_id = f"drill-attempt-{label}"
                art_id = f"drill-artifact-{label}"
                await run_repo.create_run(
                    Run(
                        run_id=run_id,
                        tenant_id=str(org),
                        workflow_definition_id="research",
                        workflow_definition_version="1",
                        routing_policy_id="default",
                        routing_policy_version="1",
                        idempotency_key=f"idem-{run_id}",
                        requested_by="restore-drill",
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
                        objective="Restore drill",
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
                await art_repo.create_artifact(
                    Artifact(
                        artifact_id=art_id,
                        run_id=run_id,
                        task_id=task_id,
                        attempt_id=attempt_id,
                        kind="source_snapshot",
                        media_type="text/plain",
                        storage_uri=uri,
                        content_sha256=digest,
                        status=ArtifactStatus.FINAL,
                        trust=TrustClassification.EXTERNAL_UNTRUSTED,
                        producer="restore-drill",
                        producer_kind=ProducerKind.SYSTEM,
                        created_at=now,
                    ),
                    organization_id=org,
                )
                await ev_repo.record_evidence(
                    Evidence(
                        evidence_id=f"drill-evidence-{label}",
                        run_id=run_id,
                        task_id=task_id,
                        source_type="web_page",
                        source_uri=f"https://example.org/{label}",
                        snapshot_artifact_id=art_id,
                        content_sha256=digest,
                        locator=f"bytes:0-{len(body)}",
                        trust=TrustClassification.EXTERNAL_UNTRUSTED,
                        producer_kind=ProducerKind.SYSTEM,
                        acquired_at=now,
                    ),
                    organization_id=org,
                )

            # Invalidated upload reference must be skipped during backup/restore checks.
            await art_repo.create_artifact(
                Artifact(
                    artifact_id="drill-upload-invalidated",
                    run_id="drill-run-a",
                    task_id="drill-task-a",
                    attempt_id="drill-attempt-a",
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri="uploaded-document://00000000-0000-0000-0000-000000000099",
                    content_sha256="f" * 64,
                    status=ArtifactStatus.INVALIDATED,
                    trust=TrustClassification.USER_SUPPLIED,
                    producer="upload-ingestion",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=now,
                ),
                organization_id=org_a,
            )
            await session.commit()
        return {"run_id": "drill-run-a", "organization_id": str(org_a)}
    finally:
        await engine.dispose()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_backup = sub.add_parser("backup", help="Create a backup manifest and copy bytes")
    p_backup.add_argument("--database-url", required=True)
    p_backup.add_argument("--snapshot-dir", type=Path, required=True)
    p_backup.add_argument("--output-dir", type=Path, required=True)
    p_backup.add_argument("--export-dir", type=Path, default=None)
    p_backup.add_argument("--dump-sql", type=Path, default=None)
    p_backup.add_argument("--jwt-public-key-path", type=Path, default=None)

    p_stage = sub.add_parser("stage", help="Stage backup files into disposable dirs")
    p_stage.add_argument("--backup-dir", type=Path, required=True)
    p_stage.add_argument("--snapshot-dir", type=Path, required=True)
    p_stage.add_argument("--export-dir", type=Path, default=None)

    p_verify = sub.add_parser(
        "verify-restore", help="Verify restored DB and snapshot bytes against manifest"
    )
    p_verify.add_argument("--backup-dir", type=Path, required=True)
    p_verify.add_argument("--database-url", required=True)
    p_verify.add_argument("--snapshot-dir", type=Path, required=True)
    p_verify.add_argument("--export-dir", type=Path, default=None)
    p_verify.add_argument("--verify-run-id", default=None)
    p_verify.add_argument("--verify-org-id", default=None)

    p_seed = sub.add_parser("seed-drill", help="Seed a disposable drill database")
    p_seed.add_argument("--database-url", required=True)
    p_seed.add_argument("--snapshot-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "backup":
            result = asyncio.run(
                create_backup(
                    database_url=args.database_url,
                    snapshot_dir=args.snapshot_dir,
                    output_dir=args.output_dir,
                    export_dir=args.export_dir,
                    dump_sql_path=args.dump_sql,
                    document_encryption_key=os.environ.get(
                        "DOCUMENT_ENCRYPTION_KEY", ""
                    ),
                    jwt_public_key_path=args.jwt_public_key_path,
                )
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "stage":
            stage_restore_files(
                backup_dir=args.backup_dir,
                restored_snapshot_dir=args.snapshot_dir,
                restored_export_dir=args.export_dir,
            )
            return 0
        if args.command == "verify-restore":
            summary = asyncio.run(
                verify_restore(
                    backup_dir=args.backup_dir,
                    database_url=args.database_url,
                    restored_snapshot_dir=args.snapshot_dir,
                    restored_export_dir=args.export_dir,
                )
            )
            if args.verify_run_id and args.verify_org_id:
                summary["authenticated_read"] = asyncio.run(
                    verify_authenticated_read(
                        database_url=args.database_url,
                        restored_snapshot_dir=args.snapshot_dir,
                        run_id=args.verify_run_id,
                        organization_id=args.verify_org_id,
                    )
                )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
        if args.command == "seed-drill":
            seeded = asyncio.run(
                seed_drill_dataset(
                    database_url=args.database_url,
                    snapshot_dir=args.snapshot_dir,
                )
            )
            print(json.dumps(seeded, sort_keys=True))
            return 0
    except (BackupIntegrityError, RestoreVerificationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
