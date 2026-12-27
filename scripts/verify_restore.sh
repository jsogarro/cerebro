#!/usr/bin/env bash
set -euo pipefail

# Disposable backup/restore verification drill.
#
# Never touches a live or production database or snapshot volume. Every Docker
# container started by this script receives a unique run-scoped name and label,
# and only containers created by this invocation are removed on exit.
#
# Usage:
#   ./scripts/verify_restore.sh
#   ./scripts/verify_restore.sh --backup-dir /path/to/backup [--verify-run-id ID --verify-org-id UUID]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
        PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi
ALEMBIC_BIN="${ALEMBIC_BIN:-$(dirname "$PYTHON_BIN")/alembic}"

POSTGRES_IMAGE="${POSTGRES_IMAGE:-pgvector/pgvector:pg16}"
BACKUP_DIR=""
VERIFY_RUN_ID=""
VERIFY_ORG_ID=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --backup-dir)
            BACKUP_DIR="$2"
            shift 2
            ;;
        --verify-run-id)
            VERIFY_RUN_ID="$2"
            shift 2
            ;;
        --verify-org-id)
            VERIFY_ORG_ID="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--backup-dir DIR] [--verify-run-id RUN_ID --verify-org-id ORG_ID]"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

RUN_ID="cerebro-restore-$(date +%Y%m%d%H%M%S)-$$-${RANDOM}"
WORK_DIR="$(mktemp -d -t "${RUN_ID}-XXXXXX")"
CREATED_CONTAINERS=()

# Isolate the disposable drill from any host .env or live credentials.
export CEREBRO_DISABLE_DOTENV="true"
export ENVIRONMENT="test"
export SECRET_KEY="disposable-restore-drill-secret-key-32-chars"
export ENABLE_RATE_LIMITING="false"

cleanup() {
    local cid
    for cid in "${CREATED_CONTAINERS[@]:-}"; do
        if [ -n "$cid" ]; then
            docker rm -f -v "$cid" >/dev/null 2>&1 || true
        fi
    done
    while IFS= read -r cid; do
        if [ -n "$cid" ]; then
            docker rm -f -v "$cid" >/dev/null 2>&1 || true
        fi
    done < <(docker ps -aq --filter "label=cerebro.restore_drill=${RUN_ID}" 2>/dev/null || true)
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

start_disposable_postgres() {
    local container_name="$1"
    local cid
    cid="$(docker run -d \
        --name "$container_name" \
        --label "cerebro.restore_drill=${RUN_ID}" \
        -e POSTGRES_USER=research \
        -e POSTGRES_PASSWORD=drill-only-pw \
        -e POSTGRES_DB=research_db \
        -p 127.0.0.1::5432 \
        "$POSTGRES_IMAGE")"

    local i
    for i in $(seq 1 30); do
        # TCP, not the socket: the image's init-phase server is socket-only.
        if docker exec "$cid" pg_isready -h 127.0.0.1 -U research -d research_db >/dev/null 2>&1; then
            echo "$cid"
            return 0
        fi
        sleep 1
    done
    echo "ERROR: disposable postgres container ${container_name} failed to become ready" >&2
    return 1
}

container_host_port() {
    local cid="$1"
    docker port "$cid" 5432/tcp | head -n 1 | awk -F: '{print $NF}'
}

apply_roles() {
    local admin_url="$1"
    ROLES_ADMIN_DATABASE_URL="$admin_url" \
    CEREBRO_MIGRATOR_PASSWORD="migrator-drill-pw" \
    CEREBRO_APP_PASSWORD="app-drill-pw" \
    CEREBRO_MAINT_PASSWORD="maint-drill-pw" \
        "$PYTHON_BIN" "${REPO_ROOT}/docker/apply_roles.py"
}

if [ -z "$BACKUP_DIR" ]; then
    echo "Starting self-contained disposable backup/restore drill (${RUN_ID})..."
    SRC_SNAP_DIR="${WORK_DIR}/source_snapshots"
    BACKUP_DIR="${WORK_DIR}/backup"
    mkdir -p "$SRC_SNAP_DIR" "$BACKUP_DIR"

    SRC_CID="$(start_disposable_postgres "${RUN_ID}-src-pg")"
    CREATED_CONTAINERS+=("$SRC_CID")
    SRC_PORT="$(container_host_port "$SRC_CID")"
    SRC_ADMIN_URL="postgresql://research:drill-only-pw@127.0.0.1:${SRC_PORT}/research_db"

    apply_roles "$SRC_ADMIN_URL"
    (
        cd "$REPO_ROOT"
        MIGRATION_DATABASE_URL="postgresql+asyncpg://cerebro_migrator:migrator-drill-pw@127.0.0.1:${SRC_PORT}/research_db" \
        DATABASE_URL="$SRC_ADMIN_URL" \
            "$ALEMBIC_BIN" upgrade head >/dev/null
    )
    apply_roles "$SRC_ADMIN_URL"

    SEED_JSON="$("$PYTHON_BIN" "${REPO_ROOT}/scripts/backup_restore.py" seed-drill \
        --database-url "$SRC_ADMIN_URL" \
        --snapshot-dir "$SRC_SNAP_DIR")"
    VERIFY_RUN_ID="$("$PYTHON_BIN" -c 'import json, sys; print(json.loads(sys.argv[1])["run_id"])' "$SEED_JSON")"
    VERIFY_ORG_ID="$("$PYTHON_BIN" -c 'import json, sys; print(json.loads(sys.argv[1])["organization_id"])' "$SEED_JSON")"

    "$PYTHON_BIN" "${REPO_ROOT}/scripts/backup_restore.py" backup \
        --database-url "$SRC_ADMIN_URL" \
        --snapshot-dir "$SRC_SNAP_DIR" \
        --output-dir "$BACKUP_DIR" >/dev/null
    docker exec "$SRC_CID" pg_dump --no-owner -U research research_db > "${BACKUP_DIR}/dump.sql"
fi

if [ ! -f "${BACKUP_DIR}/manifest.json" ] || [ ! -f "${BACKUP_DIR}/dump.sql" ]; then
    echo "ERROR: backup directory ${BACKUP_DIR} must contain manifest.json and dump.sql" >&2
    exit 1
fi

if [ -z "$VERIFY_RUN_ID" ] && [ -z "$VERIFY_ORG_ID" ]; then
    FIRST_SNAPSHOT="$("$PYTHON_BIN" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    manifest = json.load(fh)
for entry in manifest.get("snapshots", []):
    if entry.get("status") == "final" and entry.get("run_id") and entry.get("organization_id"):
        print(entry["run_id"])
        print(entry["organization_id"])
        break
' "${BACKUP_DIR}/manifest.json")"
    if [ -n "$FIRST_SNAPSHOT" ]; then
        VERIFY_RUN_ID="$(printf '%s\n' "$FIRST_SNAPSHOT" | sed -n '1p')"
        VERIFY_ORG_ID="$(printf '%s\n' "$FIRST_SNAPSHOT" | sed -n '2p')"
    fi
fi

RESTORE_SNAP_DIR="${WORK_DIR}/restored_snapshots"
RESTORE_EXPORT_DIR="${WORK_DIR}/restored_exports"
mkdir -p "$RESTORE_SNAP_DIR" "$RESTORE_EXPORT_DIR"

TGT_CID="$(start_disposable_postgres "${RUN_ID}-tgt-pg")"
CREATED_CONTAINERS+=("$TGT_CID")
TGT_PORT="$(container_host_port "$TGT_CID")"
TGT_ADMIN_URL="postgresql://research:drill-only-pw@127.0.0.1:${TGT_PORT}/research_db"
TGT_APP_URL="postgresql://cerebro_app:app-drill-pw@127.0.0.1:${TGT_PORT}/research_db"
TGT_MAINT_URL="postgresql://cerebro_maint:maint-drill-pw@127.0.0.1:${TGT_PORT}/research_db"

apply_roles "$TGT_ADMIN_URL"
docker exec -i "$TGT_CID" psql -v ON_ERROR_STOP=1 -U research -d research_db < "${BACKUP_DIR}/dump.sql" >/dev/null
apply_roles "$TGT_ADMIN_URL"

# Confirm migration-granted cerebro_maint privileges survived restore.
"$PYTHON_BIN" -c '
import asyncio, sys, asyncpg
async def check(url: str) -> None:
    conn = await asyncpg.connect(url)
    try:
        for table in ("agent_runs", "agent_run_event_outbox", "uploaded_documents", "egress_events"):
            await conn.fetchval(f"SELECT count(*) FROM {table}")
    finally:
        await conn.close()
asyncio.run(check(sys.argv[1]))
' "$TGT_MAINT_URL"

"$PYTHON_BIN" "${REPO_ROOT}/scripts/backup_restore.py" stage \
    --backup-dir "$BACKUP_DIR" \
    --snapshot-dir "$RESTORE_SNAP_DIR" \
    --export-dir "$RESTORE_EXPORT_DIR"

VERIFY_ARGS=(
    --backup-dir "$BACKUP_DIR"
    --database-url "$TGT_ADMIN_URL"
    --snapshot-dir "$RESTORE_SNAP_DIR"
    --export-dir "$RESTORE_EXPORT_DIR"
)
if [ -n "$VERIFY_RUN_ID" ] && [ -n "$VERIFY_ORG_ID" ]; then
    VERIFY_ARGS+=(--verify-run-id "$VERIFY_RUN_ID" --verify-org-id "$VERIFY_ORG_ID")
fi

"$PYTHON_BIN" "${REPO_ROOT}/scripts/backup_restore.py" verify-restore "${VERIFY_ARGS[@]}"

if [ -n "$VERIFY_RUN_ID" ] && [ -n "$VERIFY_ORG_ID" ]; then
    # Also confirm the runtime role (cerebro_app) under FORCE RLS can authenticate and read the run.
    PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" "$PYTHON_BIN" -c '
import asyncio, sys
from pathlib import Path
from scripts.backup_restore import verify_authenticated_read
res = asyncio.run(verify_authenticated_read(
    database_url=sys.argv[1],
    restored_snapshot_dir=Path(sys.argv[2]),
    run_id=sys.argv[3],
    organization_id=sys.argv[4],
))
assert res["status"] == "ok" and res["evidence_items"] >= 1, res
' "$TGT_APP_URL" "$RESTORE_SNAP_DIR" "$VERIFY_RUN_ID" "$VERIFY_ORG_ID"
fi

echo "Disposable restore verification PASSED (${RUN_ID})."
