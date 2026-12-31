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
FIXTURE_PROFILE="${FIXTURE_PROFILE:-all}"
FIXTURE_NO_MANIFEST_V2_ENABLED="${FIXTURE_NO_MANIFEST_V2_ENABLED:-true}"
DEFAULT_NO_MANIFEST_TAG="@n6-reopen"
DEFAULT_LEGACY_LATE_TAG="@n6-legacy-late"
FIXTURE_NO_MANIFEST_TAG="${FIXTURE_NO_MANIFEST_TAG:-${DEFAULT_NO_MANIFEST_TAG}}"
FIXTURE_LEGACY_LATE_TAG="${FIXTURE_LEGACY_LATE_TAG:-${DEFAULT_LEGACY_LATE_TAG}}"

GOLDEN_EXPECTED_TITLES=(
    "backend is reachable"
    "starts and inspects the fixture-backed Golden Run without intercepted workbench APIs"
    "submits the browser form default fractional-cent ceiling to a positive-priced recording provider"
)
LEGACY_LATE_EXPECTED_TITLES=(
    "@n6-legacy-late manifest-backed late assessment updates after deferred evaluation"
)
NO_MANIFEST_EXPECTED_TITLES=(
    "@n6-reopen cold browser reopen, keyboard walkthrough, multi-passage and unresolved citations"
    "@n6-reopen open source purge, expiry, and delayed response after invalidation"
    "@n6-reopen contradictory, insufficient evidence, and provider failure cases"
)
PG_PORT="${FIXTURE_PG_PORT:-15432}"
REDIS_PORT="${FIXTURE_REDIS_PORT:-16379}"
API_PORT="${FIXTURE_API_PORT:-18000}"
WEB_PORT="${FIXTURE_WEB_PORT:-15173}"

ARTIFACT_DIR="${FIXTURE_ARTIFACT_DIR:-${REPO_ROOT}/.e2e-run/fixture-workbench-${RUN_SUFFIX}}"
mkdir -p "${ARTIFACT_DIR}"

ACTIVE_CONTAINERS=()
ACTIVE_PID_FILES=()
ACTIVE_TMP_DIRS=()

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
    local pid_file
    for pid_file in "${ACTIVE_PID_FILES[@]:-}"; do
        if [[ -n "${pid_file}" && -f "${pid_file}" ]]; then
            local api_pid
            api_pid="$(cat "${pid_file}" 2>/dev/null || true)"
            stop_pid "${api_pid}"
        fi
    done
    local container
    for container in "${ACTIVE_CONTAINERS[@]:-}"; do
        if [[ -n "${container}" ]]; then
            docker rm -f "${container}" >/dev/null 2>&1 || true
        fi
    done
    local tmp_dir
    for tmp_dir in "${ACTIVE_TMP_DIRS[@]:-}"; do
        if [[ -n "${tmp_dir}" && -d "${tmp_dir}" ]]; then
            rm -rf "${tmp_dir}"
        fi
    done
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

# Ephemeral test-only signing and encryption values generated per run.
SECRET_KEY="$("${PYTHON_BIN}" -c "import secrets; print(secrets.token_hex(32))")"
JWT_SECRET_KEY="$("${PYTHON_BIN}" -c "import secrets; print(secrets.token_hex(32))")"
DOCUMENT_ENCRYPTION_KEY="$("${PYTHON_BIN}" -c "import base64, secrets; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())")"
export SECRET_KEY JWT_SECRET_KEY DOCUMENT_ENCRYPTION_KEY
export PROVIDER_TERMS_VERIFIED_ON="2026-01-01"
export EVALUATION_DISPATCH_ENABLED="true"
export MCP_TOOL_PATH_ENABLED="true"
export CHECK_PASSWORD_BREACHES="false"
export FIXTURE_BLOCK_OUTBOUND="1"
export MAX_REQUESTS_PER_MINUTE="1000"

export CEREBRO_MIGRATOR_PASSWORD="migrator-fixture-only"
export CEREBRO_APP_PASSWORD="app-fixture-only"
export CEREBRO_MAINT_PASSWORD="maint-fixture-only"
export PYTHONPATH="${REPO_ROOT}"

verify_playwright_report() {
    local report_path="$1"
    shift
    "${PYTHON_BIN}" - "$report_path" "$@" <<'PY'
from collections import Counter
import json
import pathlib
import sys

report = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
expected_titles = sys.argv[2:]
stats = report.get("stats") or {}
expected = int(stats.get("expected", 0))
unexpected = int(stats.get("unexpected", 0))
flaky = int(stats.get("flaky", 0))
skipped = int(stats.get("skipped", 0))
total = expected + unexpected + flaky

def walk_suites(suites):
    titles = []
    spec_unexpected = 0
    spec_flaky = 0
    spec_skipped = 0
    if not isinstance(suites, list):
        return titles, spec_unexpected, spec_flaky, spec_skipped
    for suite in suites:
        if not isinstance(suite, dict):
            continue
        for spec in suite.get("specs") or []:
            if not isinstance(spec, dict):
                continue
            title = spec.get("title")
            if isinstance(title, str):
                titles.append(title)
            for test_entry in spec.get("tests") or []:
                if not isinstance(test_entry, dict):
                    continue
                status = test_entry.get("status")
                if status == "unexpected":
                    spec_unexpected += 1
                elif status == "flaky":
                    spec_flaky += 1
                elif status == "skipped":
                    spec_skipped += 1
        child_titles, child_unexpected, child_flaky, child_skipped = walk_suites(suite.get("suites") or [])
        titles.extend(child_titles)
        spec_unexpected += child_unexpected
        spec_flaky += child_flaky
        spec_skipped += child_skipped
    return titles, spec_unexpected, spec_flaky, spec_skipped

if total <= 0:
    print(f"ERROR: Playwright selected zero tests (stats={stats})", file=sys.stderr)
    sys.exit(1)

observed_titles, spec_unexpected, spec_flaky, spec_skipped = walk_suites(report.get("suites"))
if unexpected > 0 or spec_unexpected > 0:
    print(
        f"ERROR: Playwright reported unexpected failure(s) (stats_unexpected={unexpected}, spec_unexpected={spec_unexpected}, stats={stats})",
        file=sys.stderr,
    )
    sys.exit(1)
if flaky > 0 or spec_flaky > 0:
    print(
        f"ERROR: Playwright reported flaky test(s) (stats_flaky={flaky}, spec_flaky={spec_flaky}, stats={stats})",
        file=sys.stderr,
    )
    sys.exit(1)
if skipped > 0 or spec_skipped > 0:
    print(
        f"ERROR: Playwright reported skipped test(s) (stats_skipped={skipped}, spec_skipped={spec_skipped}, stats={stats})",
        file=sys.stderr,
    )
    sys.exit(1)

if expected_titles:
    if not isinstance(report.get("suites"), list):
        print("ERROR: Playwright report missing 'suites' list for exact title verification", file=sys.stderr)
        sys.exit(1)
    expected_counts = Counter(expected_titles)
    observed_counts = Counter(observed_titles)
    if observed_counts != expected_counts:
        missing = sorted((expected_counts - observed_counts).elements())
        extra = sorted((observed_counts - expected_counts).elements())
        print(
            f"ERROR: Playwright selection mismatch: missing={missing}, unexpected={extra}, observed={observed_titles}",
            file=sys.stderr,
        )
        sys.exit(1)

print(
    f"Verified Playwright selection: total={total}, passed={expected}, failed={unexpected}, flaky={flaky}, skipped={skipped}"
)
PY
}

run_profile() {
    local profile_name="$1"
    local pg_port="$2"
    local redis_port="$3"
    local api_port="$4"
    local web_port="$5"
    local v2_enabled="$6"
    local use_manifest="$7"
    local spec_target="$8"
    local grep_tag="${9:-}"
    local extra_spec="${10:-}"
    local extra_tag="${11:-}"

    local pg_container="cerebro-fx-pg-${profile_name}-${RUN_SUFFIX}"
    local redis_container="cerebro-fx-redis-${profile_name}-${RUN_SUFFIX}"
    local tmp_dir
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/cerebro-fixture-${profile_name}-${RUN_SUFFIX}.XXXXXX")"
    local snapshot_dir="${tmp_dir}/source_snapshots"
    local jwt_private_key="${tmp_dir}/jwt_private.pem"
    local jwt_public_key="${tmp_dir}/jwt_public.pem"
    local api_env_file="${tmp_dir}/api.env"
    local api_pid_file="${tmp_dir}/api.pid"
    local api_log_file="${ARTIFACT_DIR}/api-${profile_name}.log"
    local restart_helper="${tmp_dir}/restart_api.sh"
    local report_json="${ARTIFACT_DIR}/playwright-${profile_name}.json"

    ACTIVE_CONTAINERS+=("${pg_container}" "${redis_container}")
    ACTIVE_PID_FILES+=("${api_pid_file}")
    ACTIVE_TMP_DIRS+=("${tmp_dir}")
    mkdir -p "${snapshot_dir}"

    export SOURCE_SNAPSHOT_DIR="${snapshot_dir}"
    export JWT_PRIVATE_KEY_PATH="${jwt_private_key}"
    export JWT_PUBLIC_KEY_PATH="${jwt_public_key}"
    export RESEARCH_REPORT_V2_ENABLED="${v2_enabled}"
    export CORS_ORIGINS="[\"http://127.0.0.1:${web_port}\",\"http://localhost:${web_port}\"]"
    export ROLES_ADMIN_DATABASE_URL="postgresql+asyncpg://research:research123@127.0.0.1:${pg_port}/research_db"
    export MIGRATION_DATABASE_URL="postgresql+asyncpg://cerebro_migrator:${CEREBRO_MIGRATOR_PASSWORD}@127.0.0.1:${pg_port}/research_db"
    export DATABASE_URL="postgresql+asyncpg://cerebro_app:${CEREBRO_APP_PASSWORD}@127.0.0.1:${pg_port}/research_db"
    export MAINTENANCE_DATABASE_URL="postgresql+asyncpg://cerebro_maint:${CEREBRO_MAINT_PASSWORD}@127.0.0.1:${pg_port}/research_db"
    export REDIS_URL="redis://127.0.0.1:${redis_port}/0"

    if [[ "${use_manifest}" == "true" ]]; then
        export CLAIM_SUPPORT_FIXTURE_MANIFEST="${MANIFEST_PATH}"
        export CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256="${MANIFEST_SHA256}"
    else
        unset CLAIM_SUPPORT_FIXTURE_MANIFEST CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256
    fi

    # Persist the exact profile environment so Playwright-invoked restarts keep
    # identical signing keys, DB/Redis targets, and manifest/v2 flags.
    : >"${api_env_file}"
    chmod 600 "${api_env_file}"
    local env_var
    for env_var in \
        CEREBRO_DISABLE_DOTENV ENABLE_LIVE_EVAL LANGFUSE_ENABLED ENVIRONMENT LOG_LEVEL \
        SECRET_KEY JWT_SECRET_KEY DOCUMENT_ENCRYPTION_KEY \
        JWT_PRIVATE_KEY_PATH JWT_PUBLIC_KEY_PATH \
        PROVIDER_TERMS_VERIFIED_ON EVALUATION_DISPATCH_ENABLED MCP_TOOL_PATH_ENABLED \
        CHECK_PASSWORD_BREACHES FIXTURE_BLOCK_OUTBOUND MAX_REQUESTS_PER_MINUTE \
        PYTHONPATH SOURCE_SNAPSHOT_DIR RESEARCH_REPORT_V2_ENABLED CORS_ORIGINS \
        DATABASE_URL MAINTENANCE_DATABASE_URL REDIS_URL; do
        printf 'export %s=%q\n' "${env_var}" "${!env_var}" >>"${api_env_file}"
    done
    if [[ "${use_manifest}" == "true" ]]; then
        printf 'export CLAIM_SUPPORT_FIXTURE_MANIFEST=%q\n' "${CLAIM_SUPPORT_FIXTURE_MANIFEST}" >>"${api_env_file}"
        printf 'export CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256=%q\n' "${CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256}" >>"${api_env_file}"
    else
        printf 'unset CLAIM_SUPPORT_FIXTURE_MANIFEST CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256\n' >>"${api_env_file}"
    fi
    if [[ -n "${FIXTURE_MUTATION:-}" ]]; then
        printf 'export FIXTURE_MUTATION=%q\n' "${FIXTURE_MUTATION}" >>"${api_env_file}"
    else
        printf 'unset FIXTURE_MUTATION\n' >>"${api_env_file}"
    fi

    echo "[${profile_name}] Starting disposable Postgres (${pg_container}) and Redis (${redis_container})..."
    docker run -d --name "${pg_container}" \
        -e POSTGRES_USER=research \
        -e POSTGRES_PASSWORD=research123 \
        -e POSTGRES_DB=research_db \
        -p "127.0.0.1:${pg_port}:5432" \
        pgvector/pgvector:pg16 >/dev/null

    docker run -d --name "${redis_container}" \
        -p "127.0.0.1:${redis_port}:6379" \
        redis:7-alpine >/dev/null

    echo "[${profile_name}] Waiting for Postgres and Redis..."
    for _ in $(seq 1 30); do
        if docker exec "${pg_container}" pg_isready -h 127.0.0.1 -U research -d research_db >/dev/null 2>&1 \
            && docker exec "${redis_container}" redis-cli ping >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done

    if ! docker exec "${pg_container}" pg_isready -h 127.0.0.1 -U research -d research_db >/dev/null 2>&1; then
        echo "ERROR: disposable Postgres (${pg_container}) did not become ready in time" >&2
        return 1
    fi

    if ! docker exec "${redis_container}" redis-cli ping >/dev/null 2>&1; then
        echo "ERROR: disposable Redis (${redis_container}) did not become ready in time" >&2
        return 1
    fi

    echo "[${profile_name}] Applying database roles and running Alembic migrations..."
    (
        cd "${REPO_ROOT}"
        "${PYTHON_BIN}" docker/apply_roles.py
        "${PYTHON_BIN}" -m alembic upgrade head
        "${PYTHON_BIN}" docker/apply_roles.py
    )

    cat >"${restart_helper}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
if [[ -f "${api_pid_file}" ]]; then
    pid="\$(cat "${api_pid_file}" 2>/dev/null || true)"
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
# shellcheck disable=SC1090
source "${api_env_file}"
"${PYTHON_BIN}" -m uvicorn tests.e2e.stack_app:app \
    --host 127.0.0.1 \
    --port "${api_port}" \
    >>"${api_log_file}" 2>&1 &
new_pid=\$!
echo "\${new_pid}" >"${api_pid_file}"
for _ in \$(seq 1 45); do
    if ! kill -0 "\${new_pid}" 2>/dev/null; then
        echo "ERROR: restarted fixture API (pid \${new_pid}) exited before becoming ready" >&2
        tail -n 60 "${api_log_file}" >&2 || true
        exit 1
    fi
    if curl -fsS "http://127.0.0.1:${api_port}/ready" >/dev/null 2>&1; then
        exit 0
    fi
    sleep 1
done
echo "ERROR: restarted fixture API did not become ready" >&2
tail -n 60 "${api_log_file}" >&2 || true
exit 1
EOF
    chmod +x "${restart_helper}"

    echo "[${profile_name}] Starting real FastAPI backend (v2=${v2_enabled}, manifest=${use_manifest}) on port ${api_port}..."
    : >"${api_log_file}"
    "${restart_helper}"

    local pw_args=("${spec_target}" "--workers=1" "--retries=0" "--trace=retain-on-failure" "--reporter=list,json")
    if [[ -n "${grep_tag}" ]]; then
        pw_args+=("--grep" "${grep_tag}")
    fi

    echo "[${profile_name}] Running Playwright (${pw_args[*]})..."
    local pw_exit=0
    (
        cd "${REPO_ROOT}/cerebro/web"
        PLAYWRIGHT_REAL_BACKEND=1 \
        PLAYWRIGHT_ISOLATED=1 \
        PLAYWRIGHT_PORT="${web_port}" \
        PLAYWRIGHT_BACKEND_URL="http://127.0.0.1:${api_port}" \
        VITE_API_URL="http://127.0.0.1:${api_port}" \
        PLAYWRIGHT_RESTART_CMD="${restart_helper}" \
        PLAYWRIGHT_JSON_OUTPUT_NAME="${report_json}" \
        npx playwright test "${pw_args[@]}"
    ) || pw_exit=$?

    local primary_expected_titles=()
    if [[ "${profile_name}" == "legacy" && -z "${grep_tag}" ]]; then
        primary_expected_titles=("${GOLDEN_EXPECTED_TITLES[@]}")
    elif [[ "${profile_name}" == "no-manifest" && "${grep_tag}" == "${DEFAULT_NO_MANIFEST_TAG}" ]]; then
        primary_expected_titles=("${NO_MANIFEST_EXPECTED_TITLES[@]}")
    fi

    if [[ -f "${report_json}" ]]; then
        if [[ ${#primary_expected_titles[@]} -gt 0 ]]; then
            verify_playwright_report "${report_json}" "${primary_expected_titles[@]}" || return 1
        else
            verify_playwright_report "${report_json}" || return 1
        fi
    elif [[ ${pw_exit} -eq 0 ]]; then
        echo "ERROR: Playwright did not write JSON report at ${report_json}" >&2
        return 1
    fi

    if [[ ${pw_exit} -eq 0 && -n "${extra_spec}" ]]; then
        # Restart the API from this outer shell between Playwright invocations:
        # local playwright-gate cleans up child servers spawned via PLAYWRIGHT_RESTART_CMD
        # when the primary Playwright command exits.
        echo "[${profile_name}] Restarting real FastAPI backend before additional Playwright suite..."
        "${restart_helper}"

        local extra_report_json="${ARTIFACT_DIR}/playwright-${profile_name}-extra.json"
        local extra_args=("${extra_spec}" "--workers=1" "--retries=0" "--trace=retain-on-failure" "--reporter=list,json")
        if [[ -n "${extra_tag}" ]]; then
            extra_args+=("--grep" "${extra_tag}")
        fi
        echo "[${profile_name}] Running additional Playwright suite (${extra_args[*]})..."
        (
            cd "${REPO_ROOT}/cerebro/web"
            PLAYWRIGHT_REAL_BACKEND=1 \
            PLAYWRIGHT_ISOLATED=1 \
            PLAYWRIGHT_PORT="${web_port}" \
            PLAYWRIGHT_BACKEND_URL="http://127.0.0.1:${api_port}" \
            VITE_API_URL="http://127.0.0.1:${api_port}" \
            PLAYWRIGHT_RESTART_CMD="${restart_helper}" \
            PLAYWRIGHT_JSON_OUTPUT_NAME="${extra_report_json}" \
            npx playwright test "${extra_args[@]}"
        ) || pw_exit=$?

        local extra_expected_titles=()
        if [[ "${profile_name}" == "legacy" && "${extra_tag}" == "${DEFAULT_LEGACY_LATE_TAG}" ]]; then
            extra_expected_titles=("${LEGACY_LATE_EXPECTED_TITLES[@]}")
        fi

        if [[ -f "${extra_report_json}" ]]; then
            if [[ ${#extra_expected_titles[@]} -gt 0 ]]; then
                verify_playwright_report "${extra_report_json}" "${extra_expected_titles[@]}" || return 1
            else
                verify_playwright_report "${extra_report_json}" || return 1
            fi
        elif [[ ${pw_exit} -eq 0 ]]; then
            echo "ERROR: Playwright did not write JSON report at ${extra_report_json}" >&2
            return 1
        fi
    fi

    local api_pid
    api_pid="$(cat "${api_pid_file}" 2>/dev/null || true)"
    stop_pid "${api_pid}"
    docker rm -f "${pg_container}" "${redis_container}" >/dev/null 2>&1 || true

    if [[ ${pw_exit} -ne 0 ]]; then
        echo "[${profile_name}] FAILED (exit ${pw_exit}). Server log: ${api_log_file}" >&2
        return "${pw_exit}"
    fi
    echo "[${profile_name}] PASSED. Server log: ${api_log_file}"
}

case "${FIXTURE_PROFILE}" in
    legacy)
        run_profile "legacy" "${PG_PORT}" "${REDIS_PORT}" "${API_PORT}" "${WEB_PORT}" \
            "false" "true" "golden-run.spec.ts" "" \
            "real/workflows-runs.real.spec.ts" "${FIXTURE_LEGACY_LATE_TAG}"
        ;;
    no-manifest)
        run_profile "no-manifest" "$((PG_PORT + 1))" "$((REDIS_PORT + 1))" "$((API_PORT + 1))" "$((WEB_PORT + 1))" \
            "${FIXTURE_NO_MANIFEST_V2_ENABLED}" "false" "real/workflows-runs.real.spec.ts" "${FIXTURE_NO_MANIFEST_TAG}"
        ;;
    all)
        run_profile "legacy" "${PG_PORT}" "${REDIS_PORT}" "${API_PORT}" "${WEB_PORT}" \
            "false" "true" "golden-run.spec.ts" "" \
            "real/workflows-runs.real.spec.ts" "${FIXTURE_LEGACY_LATE_TAG}"
        run_profile "no-manifest" "$((PG_PORT + 1))" "$((REDIS_PORT + 1))" "$((API_PORT + 1))" "$((WEB_PORT + 1))" \
            "${FIXTURE_NO_MANIFEST_V2_ENABLED}" "false" "real/workflows-runs.real.spec.ts" "${FIXTURE_NO_MANIFEST_TAG}"
        ;;
    *)
        echo "ERROR: unsupported FIXTURE_PROFILE '${FIXTURE_PROFILE}' (expected legacy, no-manifest, or all)" >&2
        exit 1
        ;;
esac
