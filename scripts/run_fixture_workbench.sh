#!/usr/bin/env bash
# Self-contained offline fixture workbench proof.
#
# Provisions a disposable Postgres + Redis pair, applies roles and migrations,
# starts the real FastAPI app wired with deterministic fixture adapters and the
# pinned claim-support containment manifest, runs Playwright's real-backend
# golden-run journey (including an API restart and durable reload), and tears
# down only its own processes and containers on exit.

set -euo pipefail

# Never leak operator provider credentials or load local .env files.
unset OPENAI_API_KEY ANTHROPIC_API_KEY GOOGLE_API_KEY GEMINI_API_KEY \
      DEEPSEEK_API_KEY OPENROUTER_API_KEY TAVILY_API_KEY PERPLEXITY_API_KEY \
      OPENALEX_API_KEY HF_TOKEN LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY
export CEREBRO_DISABLE_DOTENV=true
export ENABLE_LIVE_EVAL=0
export LANGFUSE_ENABLED=false
export ENVIRONMENT=development
export LOG_LEVEL=INFO

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
        PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

RUN_SUFFIX="$$-$(date +%s)"
PG_CONTAINER="cerebro-fx-pg-${RUN_SUFFIX}"
REDIS_CONTAINER="cerebro-fx-redis-${RUN_SUFFIX}"
PG_PORT="${FIXTURE_PG_PORT:-15432}"
REDIS_PORT="${FIXTURE_REDIS_PORT:-16379}"
API_PORT="${FIXTURE_API_PORT:-18000}"
WEB_PORT="${FIXTURE_WEB_PORT:-15173}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cerebro-fixture-workbench-${RUN_SUFFIX}.XXXXXX")"
ARTIFACT_DIR="${FIXTURE_ARTIFACT_DIR:-${REPO_ROOT}/cerebro/web/test-results/fixture-workbench}"
SNAPSHOT_DIR="${TMP_DIR}/source_snapshots"
API_PID_FILE="${TMP_DIR}/api.pid"
API_LOG_FILE="${ARTIFACT_DIR}/api.log"
RESTART_HELPER="${TMP_DIR}/restart_api.sh"

mkdir -p "${SNAPSHOT_DIR}" "${ARTIFACT_DIR}"

stop_pid() {
    local pid="$1"
    if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
        return 0
    fi
    kill "${pid}" 2>/dev/null || true
    for _ in $(seq 1 75); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
        sleep 0.2
    done
    kill -9 "${pid}" 2>/dev/null || true
    for _ in $(seq 1 25); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
        sleep 0.2
    done
}

cleanup() {
    local exit_code=$?
    if [[ -f "${API_PID_FILE}" ]]; then
        local api_pid
        api_pid="$(cat "${API_PID_FILE}" 2>/dev/null || true)"
        stop_pid "${api_pid}"
    fi
    docker rm -f "${PG_CONTAINER}" "${REDIS_CONTAINER}" >/dev/null 2>&1 || true
    rm -rf "${TMP_DIR}"
    return "${exit_code}"
}
trap cleanup EXIT

for cmd in docker curl npm; do
    if ! command -v "${cmd}" >/dev/null 2>&1; then
        echo "ERROR: required command '${cmd}' not found in PATH" >&2
        exit 1
    fi
done

if ! docker info >/dev/null 2>&1; then
    echo "ERROR: Docker daemon is not reachable" >&2
    exit 1
fi

MANIFEST_PATH="${REPO_ROOT}/tests/e2e/fixtures/claim_support_manifest.json"
if [[ ! -f "${MANIFEST_PATH}" ]]; then
    echo "ERROR: fixture manifest not found at ${MANIFEST_PATH}" >&2
    exit 1
fi
MANIFEST_SHA256="$("${PYTHON_BIN}" -c "import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())" "${MANIFEST_PATH}")"

# Deterministic test-only signing and encryption credentials.
export SECRET_KEY="fixture-workbench-secret-key-32-bytes-minimum-test-only"
export JWT_SECRET_KEY="fixture-workbench-jwt-secret-key-32-bytes-test-only-01"
export DOCUMENT_ENCRYPTION_KEY="ZTJlLW9ubHkta2V5LW5vdC1mb3ItcmVhbC11c2UtMDE="
export PROVIDER_TERMS_VERIFIED_ON="2026-01-01"
export SOURCE_SNAPSHOT_DIR="${SNAPSHOT_DIR}"
export CLAIM_SUPPORT_FIXTURE_MANIFEST="${MANIFEST_PATH}"
export CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256="${MANIFEST_SHA256}"
export EVALUATION_DISPATCH_ENABLED="true"
export MCP_TOOL_PATH_ENABLED="true"
export MAX_REQUESTS_PER_MINUTE="1000"
export CORS_ORIGINS="[\"http://127.0.0.1:${WEB_PORT}\",\"http://localhost:${WEB_PORT}\"]"

export ROLES_ADMIN_DATABASE_URL="postgresql+asyncpg://research:research123@127.0.0.1:${PG_PORT}/research_db"
export CEREBRO_MIGRATOR_PASSWORD="migrator-fixture-only"
export CEREBRO_APP_PASSWORD="app-fixture-only"
export CEREBRO_MAINT_PASSWORD="maint-fixture-only"
export MIGRATION_DATABASE_URL="postgresql+asyncpg://cerebro_migrator:${CEREBRO_MIGRATOR_PASSWORD}@127.0.0.1:${PG_PORT}/research_db"
export DATABASE_URL="postgresql+asyncpg://cerebro_app:${CEREBRO_APP_PASSWORD}@127.0.0.1:${PG_PORT}/research_db"
export MAINTENANCE_DATABASE_URL="postgresql+asyncpg://cerebro_maint:${CEREBRO_MAINT_PASSWORD}@127.0.0.1:${PG_PORT}/research_db"
export REDIS_URL="redis://127.0.0.1:${REDIS_PORT}/0"
export PYTHONPATH="${REPO_ROOT}"

echo "Starting disposable Postgres (${PG_CONTAINER}) and Redis (${REDIS_CONTAINER})..."
docker run -d --name "${PG_CONTAINER}" \
    -e POSTGRES_USER=research \
    -e POSTGRES_PASSWORD=research123 \
    -e POSTGRES_DB=research_db \
    -p "127.0.0.1:${PG_PORT}:5432" \
    pgvector/pgvector:pg16 >/dev/null

docker run -d --name "${REDIS_CONTAINER}" \
    -p "127.0.0.1:${REDIS_PORT}:6379" \
    redis:7-alpine >/dev/null

echo "Waiting for Postgres and Redis..."
for _ in $(seq 1 30); do
    if docker exec "${PG_CONTAINER}" pg_isready -U research -d research_db >/dev/null 2>&1 \
        && docker exec "${REDIS_CONTAINER}" redis-cli ping >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if ! docker exec "${PG_CONTAINER}" pg_isready -U research -d research_db >/dev/null 2>&1; then
    echo "ERROR: disposable Postgres did not become ready in time" >&2
    exit 1
fi

echo "Applying database roles and running Alembic migrations..."
(
    cd "${REPO_ROOT}"
    "${PYTHON_BIN}" docker/apply_roles.py
    "${PYTHON_BIN}" -m alembic upgrade head
    "${PYTHON_BIN}" docker/apply_roles.py
)

wait_for_api() {
    local url="http://127.0.0.1:${API_PORT}/ready"
    local api_pid
    api_pid="$(cat "${API_PID_FILE}" 2>/dev/null || true)"
    for _ in $(seq 1 45); do
        if [[ -n "${api_pid}" ]] && ! kill -0 "${api_pid}" 2>/dev/null; then
            echo "ERROR: fixture API (pid ${api_pid}) exited before becoming ready" >&2
            tail -n 60 "${API_LOG_FILE}" >&2 || true
            return 1
        fi
        if curl -fsS "${url}" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "ERROR: fixture API did not become ready at ${url}" >&2
    tail -n 60 "${API_LOG_FILE}" >&2 || true
    return 1
}

start_api() {
    (
        cd "${REPO_ROOT}"
        "${PYTHON_BIN}" -m uvicorn tests.e2e.stack_app:app \
            --host 127.0.0.1 \
            --port "${API_PORT}" \
            >>"${API_LOG_FILE}" 2>&1 &
        echo $! >"${API_PID_FILE}"
    )
    wait_for_api
}

cat >"${RESTART_HELPER}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
if [[ -f "${API_PID_FILE}" ]]; then
    pid="\$(cat "${API_PID_FILE}" 2>/dev/null || true)"
    if [[ -n "\${pid}" ]] && kill -0 "\${pid}" 2>/dev/null; then
        kill "\${pid}" 2>/dev/null || true
        for _ in \$(seq 1 75); do
            if ! kill -0 "\${pid}" 2>/dev/null; then
                break
            fi
            sleep 0.2
        done
        if kill -0 "\${pid}" 2>/dev/null; then
            kill -9 "\${pid}" 2>/dev/null || true
            for _ in \$(seq 1 25); do
                if ! kill -0 "\${pid}" 2>/dev/null; then
                    break
                fi
                sleep 0.2
            done
        fi
        if kill -0 "\${pid}" 2>/dev/null; then
            echo "ERROR: previous fixture API (pid \${pid}) did not exit" >&2
            exit 1
        fi
    fi
fi
cd "${REPO_ROOT}"
"${PYTHON_BIN}" -m uvicorn tests.e2e.stack_app:app \
    --host 127.0.0.1 \
    --port "${API_PORT}" \
    >>"${API_LOG_FILE}" 2>&1 &
new_pid=\$!
echo "\${new_pid}" >"${API_PID_FILE}"
for _ in \$(seq 1 45); do
    if ! kill -0 "\${new_pid}" 2>/dev/null; then
        echo "ERROR: restarted fixture API (pid \${new_pid}) exited before becoming ready" >&2
        tail -n 60 "${API_LOG_FILE}" >&2 || true
        exit 1
    fi
    if curl -fsS "http://127.0.0.1:${API_PORT}/ready" >/dev/null 2>&1; then
        exit 0
    fi
    sleep 1
done
echo "ERROR: restarted fixture API did not become ready" >&2
tail -n 60 "${API_LOG_FILE}" >&2 || true
exit 1
EOF
chmod +x "${RESTART_HELPER}"

echo "Starting real FastAPI backend in deterministic fixture profile on port ${API_PORT}..."
: >"${API_LOG_FILE}"
start_api

echo "Running Playwright real-backend Golden Run (zero workbench API stubs)..."
(
    cd "${REPO_ROOT}/cerebro/web"
    PLAYWRIGHT_REAL_BACKEND=1 \
    PLAYWRIGHT_ISOLATED=1 \
    PLAYWRIGHT_PORT="${WEB_PORT}" \
    PLAYWRIGHT_BACKEND_URL="http://127.0.0.1:${API_PORT}" \
    VITE_API_URL="http://127.0.0.1:${API_PORT}" \
    PLAYWRIGHT_RESTART_CMD="${RESTART_HELPER}" \
    npx playwright test golden-run.spec.ts --retries=0 --trace=retain-on-failure
)

echo "Fixture workbench journey passed. Server log: ${API_LOG_FILE}"
