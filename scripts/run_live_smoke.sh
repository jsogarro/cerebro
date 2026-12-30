#!/usr/bin/env bash
# Budget-capped live Gemini smoke: one paid run of research and critique.
#
#   scripts/run_live_smoke.sh --yes-spend [--max-usd 0.25] [--keep-stack] [--research-only] [--judge-max-usd 0.05]
#
# Exit codes: 0 pass; 1 smoke failed; 2 refused before any network call;
# 3 budget refusal or incomplete accounting; 4 a secret was found in the bundle.
# The product's daily spend cap (COST_DAILY_BUDGET_LIMIT = --max-usd) is the
# dollar ceiling; spend is read back from /api/v1/costs.

set +x
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HARD_MAX_USD="0.25"
MAX_USD="0.05"
JUDGE_MAX_USD=""
YES_SPEND=0
KEEP_STACK=0
RESEARCH_ONLY=0
MODEL="gemini-2.5-flash"

refuse() {
    echo "run_live_smoke: refused: $1" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --yes-spend)
            YES_SPEND=1
            shift
            ;;
        --max-usd)
            [[ $# -ge 2 ]] || refuse "--max-usd needs a value"
            MAX_USD="$2"
            shift 2
            ;;
        --keep-stack)
            KEEP_STACK=1
            shift
            ;;
        --research-only)
            RESEARCH_ONLY=1
            shift
            ;;
        --judge-max-usd)
            [[ $# -ge 2 ]] || refuse "--judge-max-usd needs a value"
            JUDGE_MAX_USD="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 --yes-spend [--max-usd N] [--keep-stack] [--research-only] [--judge-max-usd N]"
            exit 0
            ;;
        *)
            refuse "unknown argument: $1"
            ;;
    esac
done

# Guards, in order. Nothing before this point touches docker, curl or the network.
if [[ -n "${CI+x}" || -n "${GITHUB_ACTIONS+x}" ]]; then
    refuse "CI or GITHUB_ACTIONS is set; a paid run never happens in CI"
fi
if [[ "${YES_SPEND}" -ne 1 ]]; then
    refuse "this run spends real money; pass --yes-spend"
fi
if ! [[ "${MAX_USD}" =~ ^[0-9]+([.][0-9]+)?$ ]] \
    || ! python3 -c 'from decimal import Decimal; import sys; sys.exit(not 0 < Decimal(sys.argv[1]) <= Decimal(sys.argv[2]))' "${MAX_USD}" "${HARD_MAX_USD}"; then
    refuse "--max-usd must be above 0 and at most ${HARD_MAX_USD}"
fi
if [[ -n "${JUDGE_MAX_USD}" ]]; then
    if [[ "${RESEARCH_ONLY}" -ne 1 ]]; then
        refuse "--judge-max-usd requires --research-only"
    fi
    if ! [[ "${JUDGE_MAX_USD}" =~ ^[0-9]+([.][0-9]+)?$ ]] \
        || ! python3 -c 'from decimal import Decimal; import sys; j, m, h = map(Decimal, sys.argv[1:4]); sys.exit(not (0 < j <= h and m + j <= h))' \
            "${JUDGE_MAX_USD}" "${MAX_USD}" "${HARD_MAX_USD}"; then
        refuse "--judge-max-usd must be above 0 and --max-usd + --judge-max-usd at most ${HARD_MAX_USD}"
    fi
fi
if [[ "${LIVE_SMOKE_DRY_BOOT:-0}" != 1 ]] \
    && ! python3 "${SCRIPT_DIR}/live_smoke_window.py" "$(date -u +%s)"; then
    refuse "the run could cross UTC midnight"
fi

# Keys are read by name and never sourced, echoed or placed on a command line.
read_key_from_file() {
    local var_name="$1" file="$2" line value
    [[ -r "${file}" ]] || return 1
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line#export }"
        case "${line}" in
            "${var_name}"=*) value="${line#"${var_name}"=}" ;;
            *) continue ;;
        esac
        value="${value%\"}"
        value="${value#\"}"
        value="${value%\'}"
        value="${value#\'}"
        [[ -n "${value}" ]] || continue
        printf '%s' "${value}"
        return 0
    done < "${file}"
    return 1
}

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
    GEMINI_API_KEY="$(read_key_from_file GEMINI_API_KEY "${REPO_ROOT}/.env" || read_key_from_file GEMINI_API_KEY "${HOME}/.env" || true)"
fi
[[ -n "${GEMINI_API_KEY}" ]] || refuse "no GEMINI_API_KEY in the environment, ${REPO_ROOT}/.env or ~/.env"
export GEMINI_API_KEY

JUDGE_API_KEY=""
if [[ -n "${JUDGE_MAX_USD}" ]]; then
    JUDGE_API_KEY="${OPENROUTER_API_KEY:-}"
    if [[ -z "${JUDGE_API_KEY}" ]]; then
        JUDGE_API_KEY="$(read_key_from_file OPENROUTER_API_KEY "${REPO_ROOT}/.env" || read_key_from_file OPENROUTER_API_KEY "${HOME}/.env" || true)"
    fi
    [[ -n "${JUDGE_API_KEY}" ]] || refuse "no OPENROUTER_API_KEY in the environment, ${REPO_ROOT}/.env or ~/.env"
fi
unset OPENROUTER_API_KEY LIVE_JUDGE_API_KEY

declare -a COMPOSE_CMD=(docker compose)
if [[ -n "${E2E_COMPOSE:-}" ]]; then
    COMPOSE_CMD=("${E2E_COMPOSE}")
fi

declare -a PYTHON_CMD=()
if [[ -n "${E2E_PYTHON_CMD:-}" ]]; then
    read -r -a PYTHON_CMD <<< "${E2E_PYTHON_CMD}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_CMD=("${REPO_ROOT}/.venv/bin/python")
else
    PYTHON_CMD=(python3)
fi
declare -a PYTEST_CMD=()
if [[ -n "${E2E_PYTEST_CMD:-}" ]]; then
    read -r -a PYTEST_CMD <<< "${E2E_PYTEST_CMD}"
else
    PYTEST_CMD=("${PYTHON_CMD[@]}" -m pytest)
fi

TIER="live"
if [[ "${RESEARCH_ONLY}" -eq 1 ]]; then
    TIER="live_research"
fi

PROOF_ROOT="${E2E_PROOF_ROOT:-${REPO_ROOT}/proof-artifacts}"
UTC_TS="$(date -u +%Y%m%dT%H%M%SZ)"
SHA7="$(git -C "${REPO_ROOT}" rev-parse --short=7 HEAD 2>/dev/null || echo unknown)"
RUN_DIR="${PROOF_ROOT}/${UTC_TS}-${SHA7}-${TIER}"
if [[ -e "${RUN_DIR}" ]]; then
    RUN_DIR="${RUN_DIR}-$$"
fi
STAGING="${RUN_DIR}/staging"
PUBLISH_DIR="${RUN_DIR}/publish"
mkdir -p \
    "${STAGING}/exit" "${STAGING}/needles" "${STAGING}/junit" "${STAGING}/report" \
    "${STAGING}/snapshots" "${STAGING}/otel" "${STAGING}/live" "${STAGING}/logs" \
    "${PUBLISH_DIR}/diagnostic"

LIVE_CONTROL_TOKEN="$(openssl rand -hex 24)"
export LIVE_CONTROL_TOKEN
LIVE_ENCRYPTION_KEY="$(openssl rand -base64 32 | tr '+/' '_-')"
export LIVE_ENCRYPTION_KEY

# Needles first: the key and the control token are registered before any
# container starts, so every later artifact is scanned for them.
(
    umask 077
    printf '%s\n' "${GEMINI_API_KEY}" > "${STAGING}/needles/provider.txt"
    printf '%s\n' "${LIVE_CONTROL_TOKEN}" > "${STAGING}/needles/control.txt"
    printf '%s\n' "${LIVE_ENCRYPTION_KEY}" > "${STAGING}/needles/encryption.txt"
    if [[ -n "${JUDGE_API_KEY}" ]]; then
        printf '%s\n' "${JUDGE_API_KEY}" > "${STAGING}/needles/judge_provider.txt"
    fi
)

export LIVE_SMOKE_ACK_SPEND=1
export LIVE_SMOKE_MAX_USD="${MAX_USD}"
export LIVE_SMOKE_RESEARCH_ONLY="${RESEARCH_ONLY}"
export LIVE_SMOKE_JUDGE_MAX_USD="${JUDGE_MAX_USD}"
export COMPOSE_PROJECT_NAME="cerebro-live-smoke-$$"
export API_HOST_PORT="${API_HOST_PORT:-18100}"
export POSTGRES_HOST_PORT="${POSTGRES_HOST_PORT:-15532}"
export REDIS_HOST_PORT="${REDIS_HOST_PORT:-16479}"
export QDRANT_HOST_PORT="${QDRANT_HOST_PORT:-16433}"
export OTLP_SINK_HOST_PORT="${OTLP_SINK_HOST_PORT:-14319}"
BASE_URL="http://127.0.0.1:${API_HOST_PORT}"

compose() {
    env -u OPENROUTER_API_KEY -u LIVE_JUDGE_API_KEY -u DEEPSEEK_API_KEY \
        docker-gate "${COMPOSE_CMD[@]}" \
        -f "${REPO_ROOT}/docker-compose.yml" -f "${REPO_ROOT}/docker-compose.live.yml" "$@"
}

# GET with one header, passed through curl's stdin config so the value stays off argv.
get_with_header() {
    local name="$1" value="$2" url="$3"
    printf 'header = "%s: %s"\n' "${name}" "${value}" \
        | curl -q -fsS --max-time 30 -K - "${url}"
}

STACK_STARTED=0
FINALIZE_RC=1
FINAL_RC=""
FINISH_RAN=0

# shellcheck disable=SC2329  # run by the EXIT trap
finish() {
    trap '' INT TERM
    [[ "${FINISH_RAN}" -eq 0 ]] || return 0
    FINISH_RAN=1
    trap - EXIT
    local rc="${FINAL_RC:-${FINALIZE_RC}}"
    if [[ "${STACK_STARTED}" -eq 1 && "${KEEP_STACK}" -eq 0 ]] && ! compose down -v --remove-orphans >&2; then
        echo "run_live_smoke: teardown failed; clean up Compose project ${COMPOSE_PROJECT_NAME}" >&2
        if [[ "${rc}" -eq 0 ]]; then
            rc=1
        fi
    fi
    "${PYTHON_CMD[@]}" "${SCRIPT_DIR}/proof_bundle.py" select --publish "${PUBLISH_DIR}"
    exit "${rc}"
}
trap finish EXIT
trap 'FINAL_RC=130; exit 130' INT
trap 'FINAL_RC=143; exit 143' TERM

# A refusal after the run directory exists still ends with a diagnostic to upload.
refuse_stack() {
    echo "run_live_smoke: refused: $1" >&2
    FINAL_RC=2
    exit 2
}

wait_ready() {
    local attempt=0
    while [[ "${attempt}" -lt 60 ]]; do
        if curl -fsS --max-time 5 "${BASE_URL}/ready" >/dev/null 2>&1; then
            return 0
        fi
        attempt=$((attempt + 1))
        sleep 5
    done
    return 1
}

check_dry_boot() {
    local body
    body="$(get_with_header X-Live-Control-Token "${LIVE_CONTROL_TOKEN}" "${BASE_URL}/__live__/limits")" || return 1
    "${PYTHON_CMD[@]}" -c '
import json, sys
from decimal import Decimal
limits = json.load(sys.stdin)
sys.exit(not (limits["live"] is True and limits["interactions_api"] is False and Decimal(str(limits["daily_cap_usd"])) == 0))
' <<< "${body}" || return 1
    curl -fsS --max-time 10 "${BASE_URL}/ready" | "${PYTHON_CMD[@]}" -c \
        'import json,sys; sys.exit(json.load(sys.stdin)["checks"]["grammar"] != "disabled")' || return 1
    local token password
    # Avoid the email local part ("dry") and prevent 3-char sequential/repeated hex runs.
    password="Pref7!$(openssl rand -hex 12 | sed 's/./&x/g')" || return 1
    token="$(printf '{"email":"dry@example.com","username":"dry_boot","password":"%s","confirm_password":"%s","accept_terms":true}' "${password}" "${password}" \
        | curl -fsS --max-time 15 -H 'Content-Type: application/json' --data-binary @- "${BASE_URL}/api/v1/auth/register" \
        | "${PYTHON_CMD[@]}" -c 'import json,sys; print(json.load(sys.stdin)["tokens"]["access_token"])')" || return 1
    get_with_header Authorization "Bearer ${token}" "${BASE_URL}/api/v1/costs" | "${PYTHON_CMD[@]}" -c '
from decimal import Decimal
import json, sys
costs = json.load(sys.stdin)
sys.exit(not (Decimal(str(costs["daily_budget_limit_usd"])) == 0 and costs["runs"] == []
              and all(costs[key] == 0 for key in ("known_calls", "open_calls", "unknown_calls"))))
' || return 1
    if [[ "${LIVE_SMOKE_DRY_BOOT:-0}" != 1 && "${RESEARCH_ONLY}" -ne 1 ]]; then
        get_with_header Authorization "Bearer ${token}" "${BASE_URL}/api/v1/critique-config" | "${PYTHON_CMD[@]}" -c \
            'import json,sys; sys.exit(json.load(sys.stdin)["enabled"] is not True)'
    fi
}

"${PYTHON_CMD[@]}" "${SCRIPT_DIR}/proof_bundle.py" prepare --publish "${PUBLISH_DIR}" --tier "${TIER}" >&2 || {
    FINAL_RC=1
    exit 1
}

# Checks before the paid stack. The rendered config holds the key, so only its
# exit status is read.
compose config --quiet >&2 || refuse_stack "docker compose config failed"

STACK_STARTED=1
LIVE_SMOKE_MAX_USD=0 LIVE_SMOKE_JUDGE_MAX_USD="" LIVE_SMOKE_DRY_BOOT=1 \
    compose up -d --wait --wait-timeout 300 api otlp-sink >&2 \
    || refuse_stack "the dry boot did not start"
wait_ready || refuse_stack "the dry boot never became ready"
check_dry_boot || refuse_stack "the zero-cap preflight failed its limits, readiness, accounting or critique configuration checks"
compose down -v --remove-orphans >&2 || refuse_stack "the dry boot could not be removed for Compose project ${COMPOSE_PROJECT_NAME}"
STACK_STARTED=0
if [[ "${LIVE_SMOKE_DRY_BOOT:-0}" == 1 ]]; then
    FINAL_RC=0
    exit 0
fi

MODELS="$(get_with_header x-goog-api-key "${GEMINI_API_KEY}" "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000")" \
    || refuse_stack "the model list request failed"
grep -q "\"models/${MODEL}\"" <<< "${MODELS}" || refuse_stack "the provider does not list ${MODEL}"

STACK_STARTED=1
compose up -d --wait --wait-timeout 300 api otlp-sink >&2 || {
    FINAL_RC=1
    exit 1
}
wait_ready || {
    FINAL_RC=1
    exit 1
}

export BASE_URL
export LIVE_STAGING="${STAGING}"
export LIVE_OTLP_SINK_URL="http://127.0.0.1:${OTLP_SINK_HOST_PORT}"
export E2E_DATABASE_URL="postgresql://research:research123@127.0.0.1:${POSTGRES_HOST_PORT}/research_db"
export E2E_NEEDLES_DIR="${STAGING}/needles"
export CEREBRO_DISABLE_DOTENV=true

LIVE_RC=0
(
    if [[ -n "${JUDGE_API_KEY}" ]]; then
        export LIVE_JUDGE_API_KEY="${JUDGE_API_KEY}"
    fi
    python3 "${SCRIPT_DIR}/e2e_deadline.py" -k 15 "${LIVE_SMOKE_TIMEOUT:-1200}" \
        env -u GEMINI_API_KEY "${PYTEST_CMD[@]}" -m live_eval \
        "${REPO_ROOT}/tests/e2e/live/test_live_smoke.py" --no-cov -p no:cacheprovider \
        --junit-xml="${STAGING}/junit/python-e2e.xml" -v >&2
) || LIVE_RC=$?
printf '%s\n' "${LIVE_RC}" > "${STAGING}/exit/live_smoke.code"
compose logs --no-color > "${STAGING}/logs/docker-compose.log" 2>&1 || true

FINALIZE_RC=0
"${PYTHON_CMD[@]}" "${SCRIPT_DIR}/proof_bundle.py" finalize \
    --staging "${STAGING}" --publish "${PUBLISH_DIR}" --tier "${TIER}" >&2 || FINALIZE_RC=$?

# A failed bundle is a budget outcome, not a smoke failure, when the cap refused
# a call or spend/judge accounting failed.
spend_receipt_failed() {
    local manifest="${PUBLISH_DIR}/bundle/verification-manifest.json"
    [[ -f "${manifest}" ]] || return 1
    "${PYTHON_CMD[@]}" -c '
import json, sys
receipts = json.load(open(sys.argv[1])).get("receipts", {})
if receipts.get("live_spend", {}).get("status") != "pass":
    sys.exit(0)
judge = receipts.get("live_judge")
if isinstance(judge, dict) and judge.get("status") == "fail":
    detail = str(judge.get("detail", ""))
    accounting_keys = (
        "unknown_calls",
        "open_calls",
        "unknown_cost_usd",
        "cost_usd",
        "max_usd",
        "budget_exceeded",
        "combined caps",
        "combined spend",
        "judge_cap_usd",
    )
    if any(k in detail for k in accounting_keys):
        sys.exit(0)
sys.exit(1)
' "${manifest}"
}

case "${FINALIZE_RC}" in
    0)
        if [[ "${LIVE_RC}" -eq 0 ]]; then
            FINAL_RC=0
        else
            FINAL_RC=1
        fi
        ;;
    4) FINAL_RC=4 ;;
    *)
        if [[ -f "${STAGING}/live/budget_refusal.json" ]] || spend_receipt_failed; then
            FINAL_RC=3
        else
            FINAL_RC=1
        fi
        ;;
esac
exit "${FINAL_RC}"
