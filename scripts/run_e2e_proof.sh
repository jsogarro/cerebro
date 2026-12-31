#!/usr/bin/env bash
# End-to-end proof artifact runner for the offline Tier 1 verification stack.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

run_internal_phase() {
    local phase="$1"
    shift
    case "${phase}" in
        playwright)
            local web_dir="$1"
            local staging="$2"
            local -a specs=("golden-run.spec.ts")
            if [[ -d "${web_dir}/tests/e2e/real" ]]; then
                specs+=("tests/e2e/real")
            fi
            cd "${web_dir}" || exit 1
            local rc=0
            PLAYWRIGHT_JSON_OUTPUT_NAME="${staging}/playwright/results.json" \
            PLAYWRIGHT_JUNIT_OUTPUT_NAME="${staging}/junit/playwright.xml" \
                npx playwright test "${specs[@]}" --grep-invert "@n6-reopen" --retries=0 --trace=on --reporter=list,json,junit || rc=$?
            if [[ -d "${web_dir}/test-results/real-backend/screenshots" ]]; then
                cp -f "${web_dir}/test-results/real-backend/screenshots"/*.png "${staging}/playwright/screenshots/" 2>/dev/null || true
            fi
            exit "${rc}"
            ;;
        restore)
            local restore_script="$1"
            local log_out="$2"
            if command -v docker-gate >/dev/null 2>&1; then
                docker-gate "${restore_script}" > "${log_out}" 2>&1
            else
                "${restore_script}" > "${log_out}" 2>&1
            fi
            exit $?
            ;;
        logs)
            local log_out="$1"
            local -a compose_words=()
            read -r -a compose_words <<< "${E2E_COMPOSE}"
            if [[ -n "${E2E_COMPOSE_FILE_BASE:-}" && -n "${E2E_COMPOSE_FILE_E2E:-}" ]]; then
                "${compose_words[@]}" -p "${COMPOSE_PROJECT_NAME}" \
                    -f "${E2E_COMPOSE_FILE_BASE}" -f "${E2E_COMPOSE_FILE_E2E}" \
                    logs --no-color > "${log_out}"
            else
                local -a file_words=()
                read -r -a file_words <<< "${E2E_COMPOSE_FILES}"
                "${compose_words[@]}" -p "${COMPOSE_PROJECT_NAME}" "${file_words[@]}" \
                    logs --no-color > "${log_out}"
            fi
            exit $?
            ;;
        *)
            echo "run_e2e_proof: unknown internal phase: ${phase}" >&2
            exit 64
            ;;
    esac
}

if [[ "${1:-}" == "--internal-phase" ]]; then
    shift
    run_internal_phase "$@"
fi

SKIP_RESTORE_DRILL=0
KEEP_STACK=0
WAIT_SECONDS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-restore-drill)
            SKIP_RESTORE_DRILL=1
            shift
            ;;
        --keep-stack)
            KEEP_STACK=1
            shift
            ;;
        --wait-seconds)
            [[ $# -ge 2 ]] || { echo "run_e2e_proof: --wait-seconds requires a value" >&2; exit 64; }
            WAIT_SECONDS="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--skip-restore-drill] [--keep-stack] [--wait-seconds N]"
            exit 0
            ;;
        *)
            echo "run_e2e_proof: unknown argument: $1" >&2
            exit 64
            ;;
    esac
done

if [[ -n "${E2E_STACK_CMD:-}" ]]; then
    STACK_BIN="${E2E_STACK_CMD}"
elif command -v e2e_stack.sh >/dev/null 2>&1; then
    STACK_BIN="e2e_stack.sh"
else
    STACK_BIN="${SCRIPT_DIR}/e2e_stack.sh"
fi

declare -a PYTHON_CMD=()
if [[ -n "${E2E_PYTHON_CMD:-}" ]]; then
    read -r -a PYTHON_CMD <<< "${E2E_PYTHON_CMD}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_CMD=("${REPO_ROOT}/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
    PYTHON_CMD=("uv" "run" "--project" "${REPO_ROOT}" "python")
elif command -v python >/dev/null 2>&1; then
    PYTHON_CMD=("python")
else
    PYTHON_CMD=("python3")
fi

declare -a PYTEST_CMD=()
if [[ -n "${E2E_PYTEST_CMD:-}" ]]; then
    read -r -a PYTEST_CMD <<< "${E2E_PYTEST_CMD}"
elif [[ -x "${REPO_ROOT}/.venv/bin/pytest" ]]; then
    PYTEST_CMD=("${REPO_ROOT}/.venv/bin/pytest")
elif command -v uv >/dev/null 2>&1; then
    PYTEST_CMD=("uv" "run" "--project" "${REPO_ROOT}" "--extra" "dev" "pytest")
elif command -v pytest >/dev/null 2>&1; then
    PYTEST_CMD=("pytest")
else
    PYTEST_CMD=("${REPO_ROOT}/.venv/bin/pytest")
fi

PROOF_ROOT="${E2E_PROOF_ROOT:-${REPO_ROOT}/proof-artifacts}"
UTC_TS="$(date -u +%Y%m%dT%H%M%SZ)"
SHA7="$(git -C "${REPO_ROOT}" rev-parse --short=7 HEAD 2>/dev/null || echo "unknown")"
RUN_DIR="${PROOF_ROOT}/${UTC_TS}-${SHA7}"
if [[ -e "${RUN_DIR}" ]]; then
    RUN_DIR="${RUN_DIR}-$$"
fi
STAGING="${RUN_DIR}/staging"
PUBLISH_DIR="${RUN_DIR}/publish"
OWNER_FILE="${STAGING}/stack-owner.env"

mkdir -p \
    "${STAGING}/exit" \
    "${STAGING}/needles" \
    "${STAGING}/junit" \
    "${STAGING}/playwright/screenshots" \
    "${STAGING}/playwright/traces" \
    "${STAGING}/report" \
    "${STAGING}/snapshots" \
    "${STAGING}/otel" \
    "${STAGING}/db" \
    "${STAGING}/backup" \
    "${STAGING}/logs" \
    "${PUBLISH_DIR}/diagnostic"

prep_rc=0
"${PYTHON_CMD[@]}" "${SCRIPT_DIR}/proof_bundle.py" prepare --publish "${PUBLISH_DIR}" --tier offline >&2 || prep_rc=$?
if [[ "${prep_rc}" -ne 0 ]]; then
    echo "run_e2e_proof: diagnostic prepare failed (exit ${prep_rc})" >&2
    exit "${prep_rc}"
fi

UP_ARGS=(up --owner-file "${OWNER_FILE}")
if [[ -n "${WAIT_SECONDS}" ]]; then
    UP_ARGS+=(--wait-seconds "${WAIT_SECONDS}")
fi

FINALIZED=0
FINALIZE_RC=1
FINISH_RAN=0
UP_FAILED_RC=""
SIGNAL_RC=""

run_finalize() {
    if [[ "${FINALIZED}" -eq 1 ]]; then
        return 0
    fi
    FINALIZED=1
    local rc=0
    "${PYTHON_CMD[@]}" "${SCRIPT_DIR}/proof_bundle.py" finalize \
        --staging "${STAGING}" \
        --publish "${PUBLISH_DIR}" \
        --tier offline >&2 || rc=$?
    FINALIZE_RC="${rc}"
}

finish() {
    # Ignore INT/TERM before mutating cleanup state so teardown cannot be skipped.
    trap '' INT TERM
    if [[ "${FINISH_RAN}" -eq 1 ]]; then
        return 0
    fi
    FINISH_RAN=1
    trap - EXIT
    if [[ -f "${OWNER_FILE}" ]]; then
        if [[ "${FINALIZED}" -eq 0 ]]; then
            run_finalize
        fi
        if [[ "${KEEP_STACK}" -eq 0 ]]; then
            "${STACK_BIN}" down --owner-file "${OWNER_FILE}" >&2 || true
        fi
    fi
    "${PYTHON_CMD[@]}" "${SCRIPT_DIR}/proof_bundle.py" select --publish "${PUBLISH_DIR}"
    if [[ -n "${UP_FAILED_RC}" ]]; then
        exit "${UP_FAILED_RC}"
    fi
    if [[ -n "${SIGNAL_RC}" ]]; then
        exit "${SIGNAL_RC}"
    fi
    exit "${FINALIZE_RC}"
}

# Arm cleanup before acquisition; teardown is decided by the ownership record.
trap finish EXIT
trap 'SIGNAL_RC=130; exit 130' INT
trap 'SIGNAL_RC=143; exit 143' TERM

up_rc=0
"${STACK_BIN}" "${UP_ARGS[@]}" >/dev/null || up_rc=$?
if [[ "${up_rc}" -ne 0 ]]; then
    UP_FAILED_RC="${up_rc}"
    exit "${up_rc}"
fi

set -a
# shellcheck disable=SC1090
. "${OWNER_FILE}"
set +a

# Register the stack control token as a needle before any producer runs.
(
    umask 077
    printf '%s\n' "${E2E_CONTROL_TOKEN}" > "${STAGING}/needles/control.txt"
)

export E2E_NEEDLES_DIR="${STAGING}/needles"
export CEREBRO_DISABLE_DOTENV="true"
export SECRET_KEY="ci-test-secret-key-32-bytes-of-entropy-for-jwt-signing-only"
export JWT_SECRET_KEY="ci-test-jwt-key-for-e2e-suite-only-0000000000"
export PLAYWRIGHT_REAL_BACKEND="1"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"

run_phase() {
    local name="$1"
    local timeout_s="$2"
    shift 2
    local rc=0
    python3 "${SCRIPT_DIR}/e2e_deadline.py" -k 15 "${timeout_s}" "$@" >&2 || rc=$?
    printf '%s\n' "${rc}" > "${STAGING}/exit/${name}.code"
    return 0
}

T_PYTHON="${E2E_PHASE_TIMEOUT_PYTHON:-345}"
T_PW="${E2E_PHASE_TIMEOUT_PLAYWRIGHT:-165}"
T_COLLECT="${E2E_PHASE_TIMEOUT_COLLECT:-120}"
T_RESTORE="${E2E_PHASE_TIMEOUT_RESTORE:-165}"
T_LOGS="${E2E_PHASE_TIMEOUT_LOGS:-45}"

# Phase 1: Python E2E suite
run_phase python_e2e "${T_PYTHON}" \
    "${PYTEST_CMD[@]}" "${REPO_ROOT}/tests/e2e/" --no-cov \
    --junit-xml="${STAGING}/junit/python-e2e.xml" -v

# Phase 2: Playwright real-backend suite
run_phase playwright "${T_PW}" \
    bash "${SCRIPT_DIR}/run_e2e_proof.sh" --internal-phase playwright \
    "${REPO_ROOT}/cerebro/web" "${STAGING}"

# Phase 3: Collect stack receipts, report, and OTel spans
run_phase collect "${T_COLLECT}" \
    "${PYTHON_CMD[@]}" "${SCRIPT_DIR}/proof_bundle.py" collect \
    --base-url "${BASE_URL}" \
    --database-url "${E2E_DATABASE_URL}" \
    --app-database-url "${E2E_APP_DATABASE_URL}" \
    --sink-url "${E2E_OTLP_SINK_URL}" \
    --control-token "${E2E_CONTROL_TOKEN}" \
    --staging "${STAGING}"

# Phase 4: Disposable backup/restore drill
if [[ "${SKIP_RESTORE_DRILL}" -eq 0 ]]; then
    run_phase restore_drill "${T_RESTORE}" \
        bash "${SCRIPT_DIR}/run_e2e_proof.sh" --internal-phase restore \
        "${SCRIPT_DIR}/verify_restore.sh" "${STAGING}/backup/verify_restore.log"
    restore_rc="$(cat "${STAGING}/exit/restore_drill.code" 2>/dev/null || echo 1)"
    printf '{"exit_code": %s}\n' "${restore_rc}" > "${STAGING}/backup/restore-receipt.json"
fi

# Phase 5: Compose logs (using compose binary, project, and files from the owner record)
run_phase compose_logs "${T_LOGS}" \
    bash "${SCRIPT_DIR}/run_e2e_proof.sh" --internal-phase logs \
    "${STAGING}/logs/docker-compose.log"

run_finalize
finish
