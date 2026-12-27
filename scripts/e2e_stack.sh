#!/usr/bin/env bash
# Serialized, isolated local e2e stack lifecycle manager (up, down, env, recover, gate).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${E2E_WORKTREE:-}" ]]; then
    WORKTREE="${E2E_WORKTREE}"
elif [[ -f "${PWD}/docker-compose.yml" ]]; then
    WORKTREE="${PWD}"
else
    WORKTREE="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

LOCK_DIR="${E2E_STACK_LOCK_DIR:-${TMPDIR:-/tmp}/cerebro-e2e-stack.lock}"
MUTEX_FILE="${E2E_STACK_MUTEX:-${TMPDIR:-/tmp}/cerebro-e2e-stack.mutex}"
E2E_COMPOSE_RAW="${E2E_COMPOSE:-docker compose}"
PROBE_TIMEOUT="${E2E_PROBE_TIMEOUT_SECONDS:-20}"
READY_TIMEOUT="${E2E_READY_TIMEOUT_SECONDS:-180}"
GATE_TIMEOUT="${E2E_GATE_TIMEOUT_SECONDS:-15}"
WAIT_POLL="${E2E_WAIT_POLL_SECONDS:-2}"

API_PORT=18000
POSTGRES_PORT=15432
REDIS_PORT=16379
QDRANT_PORT=16333
OTLP_SINK_PORT=14319
VITE_PORT=15173

COMPOSE_FILE_BASE="${WORKTREE}/docker-compose.yml"
COMPOSE_FILE_E2E="${WORKTREE}/docker-compose.e2e.yml"
COMPOSE_FILES_STR="$(python3 -c 'import shlex, sys; print(f"-f {shlex.quote(sys.argv[1])} -f {shlex.quote(sys.argv[2])}")' "${COMPOSE_FILE_BASE}" "${COMPOSE_FILE_E2E}")"

lock_mutex() {
    mkdir -p "$(dirname "${MUTEX_FILE}")"
    exec 9>"${MUTEX_FILE}"
    python3 -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'
}

unlock_mutex() {
    exec 9>&-
}

run_compose() {
    local compose_cmd_str="$1"
    shift
    local -a cmd_words=()
    read -r -a cmd_words <<< "${compose_cmd_str}"
    "${cmd_words[@]}" "$@"
}

project_has_containers() {
    local proj="$1"
    local out rc=0
    out="$(python3 "${SCRIPT_DIR}/e2e_deadline.py" -k 5 "${PROBE_TIMEOUT}" docker ps -aq --filter "label=com.docker.compose.project=${proj}" 2>/dev/null)" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        return 0
    fi
    [[ -n "${out}" ]]
}

read_owner_field() {
    local owner_path="$1"
    local field="$2"
    python3 - "${owner_path}" "${field}" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
key = sys.argv[2]
if not path.is_file():
    sys.exit(1)
try:
    text = path.read_text(encoding="utf-8")
except OSError:
    sys.exit(1)
for line in text.splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        if k.strip() == key:
            print(v.strip())
            sys.exit(0)
sys.exit(1)
PY
}

write_lock_owner() {
    local state="$1"
    local pid="$2"
    local project="$3"
    local worktree="$4"
    local nonce="$5"
    local compose_cmd="$6"
    local compose_files="$7"
    local file_base="${8:-${COMPOSE_FILE_BASE}}"
    local file_e2e="${9:-${COMPOSE_FILE_E2E}}"
    python3 - "${LOCK_DIR}/owner" "${state}" "${pid}" "${project}" "${worktree}" "${nonce}" "${compose_cmd}" "${compose_files}" "${file_base}" "${file_e2e}" <<'PY'
import os, sys, tempfile
from pathlib import Path

target = Path(sys.argv[1])
fields = [
    ("state", sys.argv[2]),
    ("pid", sys.argv[3]),
    ("project", sys.argv[4]),
    ("worktree", sys.argv[5]),
    ("nonce", sys.argv[6]),
    ("compose", sys.argv[7]),
    ("compose_files", sys.argv[8]),
    ("compose_file_base", sys.argv[9]),
    ("compose_file_e2e", sys.argv[10]),
]
content = "".join(f"{k}={v}\n" for k, v in fields)
fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".owner.")
try:
    os.fchmod(fd, 0o600)
    os.write(fd, content.encode("utf-8"))
    os.close(fd)
    os.replace(tmp_name, target)
except BaseException:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
PY
}

write_owner_record() {
    local record_path="$1"
    local project="$2"
    local compose_cmd="$3"
    local compose_files="$4"
    local nonce="$5"
    local token="$6"
    local file_base="$7"
    local file_e2e="$8"
    python3 - "${record_path}" "${project}" "${compose_cmd}" "${compose_files}" "${nonce}" "${token}" \
        "${file_base}" "${file_e2e}" \
        "${API_PORT}" "${POSTGRES_PORT}" "${REDIS_PORT}" "${QDRANT_PORT}" "${OTLP_SINK_PORT}" "${VITE_PORT}" <<'PY'
import os, shlex, sys, tempfile
from pathlib import Path

target = Path(sys.argv[1])
project, compose_cmd, compose_files, nonce, token, file_base, file_e2e = sys.argv[2:9]
api_p, pg_p, redis_p, qdrant_p, otlp_p, vite_p = sys.argv[9:15]
target.parent.mkdir(parents=True, exist_ok=True)

entries = [
    ("COMPOSE_PROJECT_NAME", project),
    ("E2E_COMPOSE", compose_cmd),
    ("E2E_COMPOSE_FILES", compose_files),
    ("E2E_COMPOSE_FILE_BASE", file_base),
    ("E2E_COMPOSE_FILE_E2E", file_e2e),
    ("E2E_STACK_NONCE", nonce),
    ("BASE_URL", f"http://127.0.0.1:{api_p}"),
    ("E2E_DATABASE_URL", f"postgresql://research:research123@127.0.0.1:{pg_p}/research_db"),
    ("E2E_APP_DATABASE_URL", f"postgresql://cerebro_app:app-dev-only@127.0.0.1:{pg_p}/research_db"),
    ("E2E_REDIS_URL", f"redis://127.0.0.1:{redis_p}/0"),
    ("E2E_QDRANT_URL", f"http://127.0.0.1:{qdrant_p}"),
    ("E2E_OTLP_SINK_URL", f"http://127.0.0.1:{otlp_p}"),
    ("E2E_CONTROL_TOKEN", token),
    ("E2E_STACK_ID", project),
    ("PLAYWRIGHT_BACKEND_URL", f"http://127.0.0.1:{api_p}"),
    ("VITE_API_URL", f"http://127.0.0.1:{api_p}"),
    ("PLAYWRIGHT_PORT", vite_p),
    ("PLAYWRIGHT_ISOLATED", "1"),
]
content = "".join(f"{k}={shlex.quote(v)}\n" for k, v in entries)
fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".record.")
try:
    os.fchmod(fd, 0o600)
    os.write(fd, content.encode("utf-8"))
    os.close(fd)
    os.replace(tmp_name, target)
except BaseException:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
PY
}

read_record_kv() {
    local record_path="$1"
    local key="$2"
    python3 - "${record_path}" "${key}" <<'PY'
import shlex, sys
from pathlib import Path

path = Path(sys.argv[1])
wanted = sys.argv[2]
for line in path.read_text(encoding="utf-8").splitlines():
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1)
        if k.strip() == wanted:
            parts = shlex.split(v)
            print(parts[0] if len(parts) == 1 else v.strip())
            sys.exit(0)
sys.exit(1)
PY
}

check_compose_behaviour_gate() {
    local -a cmd_words=()
    read -r -a cmd_words <<< "${E2E_COMPOSE_RAW}"
    if ! "${cmd_words[@]}" -f "${COMPOSE_FILE_BASE}" -f "${COMPOSE_FILE_E2E}" config --format json 2>/dev/null \
        | python3 -c '
import json, sys

compose_cmd = sys.argv[1]
try:
    cfg = json.load(sys.stdin)
except Exception as exc:
    print(
        f"e2e_stack: behaviour gate failed for {compose_cmd!r}: could not parse rendered compose config ({exc.__class__.__name__})",
        file=sys.stderr,
    )
    sys.exit(78)

api = (cfg.get("services") or {}).get("api") or {}
raw_networks = api.get("networks")
if isinstance(raw_networks, dict):
    networks = set(raw_networks.keys())
elif isinstance(raw_networks, list):
    networks = set(raw_networks)
else:
    networks = set()

ports = api.get("ports") or []
net_defs = cfg.get("networks") or {}
e2e_net = net_defs.get("e2e-internal") if isinstance(net_defs, dict) else None
is_internal = isinstance(e2e_net, dict) and e2e_net.get("internal") is True
if networks != {"e2e-internal"} or len(ports) != 0 or not is_internal:
    print(
        f"e2e_stack: behaviour gate refused {compose_cmd!r}: "
        f"api.networks={sorted(networks)} api.ports_count={len(ports)} e2e_internal={is_internal} "
        "(expected networks=[\x27e2e-internal\x27] with internal=true and no published ports; Compose must honour !override)",
        file=sys.stderr,
    )
    sys.exit(78)
' "${E2E_COMPOSE_RAW}"
    then
        exit 78
    fi
}

remove_lock_dir() {
    rm -f "${LOCK_DIR}/owner" "${LOCK_DIR}"/.owner.* 2>/dev/null || true
    rmdir "${LOCK_DIR}" 2>/dev/null || true
}

# Script-scoped rollback state: Bash 5 unwinds cmd_up locals before running the EXIT trap on set -e.
UP_NONCE=""
UP_PROJECT=""
UP_OWNER_FILE=""
UP_OWNER_WRITTEN=0
UP_HANDED_OFF=0
UP_ROLLBACK_DONE=0
UP_CHILD_PID=""

up_rollback() {
    local exit_code=$?
    if [[ "${UP_HANDED_OFF}" -eq 1 || "${UP_ROLLBACK_DONE}" -eq 1 ]]; then
        return 0
    fi
    UP_ROLLBACK_DONE=1
    trap - EXIT INT TERM
    if [[ -n "${UP_CHILD_PID}" ]]; then
        kill "${UP_CHILD_PID}" 2>/dev/null || true
        wait "${UP_CHILD_PID}" 2>/dev/null || true
    fi
    local down_rc=0
    run_compose "${E2E_COMPOSE_RAW}" -p "${UP_PROJECT}" -f "${COMPOSE_FILE_BASE}" -f "${COMPOSE_FILE_E2E}" down -v >&2 || down_rc=$?
    if [[ "${UP_OWNER_WRITTEN}" -eq 1 ]]; then
        rm -f "${UP_OWNER_FILE}" 2>/dev/null || true
    fi
    if [[ "${down_rc}" -eq 0 ]]; then
        lock_mutex
        local cur_nonce=""
        cur_nonce="$(read_owner_field "${LOCK_DIR}/owner" nonce || true)"
        if [[ "${cur_nonce}" == "${UP_NONCE}" ]] && ! project_has_containers "${UP_PROJECT}"; then
            remove_lock_dir
        fi
        unlock_mutex
    fi
    if [[ "${exit_code}" -eq 0 ]]; then
        exit_code=1
    fi
    exit "${exit_code}"
}

up_on_signal() {
    up_rollback
}

cmd_up() {
    local owner_file=""
    local wait_seconds=1800
    local no_wait=0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --owner-file)
                [[ $# -ge 2 ]] || { echo "e2e_stack: --owner-file requires a value" >&2; exit 64; }
                owner_file="$2"
                shift 2
                ;;
            --wait-seconds)
                [[ $# -ge 2 ]] || { echo "e2e_stack: --wait-seconds requires a value" >&2; exit 64; }
                wait_seconds="$2"
                shift 2
                ;;
            --no-wait)
                no_wait=1
                shift
                ;;
            *)
                echo "e2e_stack: unknown argument to up: $1" >&2
                exit 64
                ;;
        esac
    done

    if [[ -n "${owner_file}" && -e "${owner_file}" ]]; then
        echo "e2e_stack: owner file already exists: ${owner_file}" >&2
        exit 64
    fi

    # Behaviour gate runs before nonce, lock, or any file creation.
    check_compose_behaviour_gate

    local nonce
    nonce="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
    local project="cerebro-e2e-$$"
    local deadline_ts
    deadline_ts="$(python3 -c "import time; print(time.monotonic() + float('${wait_seconds}'))")"

    local acquired=0
    while [[ "${acquired}" -eq 0 ]]; do
        local decision="wait"
        local holder_project="" holder_worktree="" holder_state="" holder_nonce=""
        local recovered_stale=0

        lock_mutex
        if [[ ! -d "${LOCK_DIR}" ]]; then
            mkdir -p "${LOCK_DIR}"
            write_lock_owner "starting" "$$" "${project}" "${WORKTREE}" "${nonce}" "${E2E_COMPOSE_RAW}" "${COMPOSE_FILES_STR}"
            decision="acquired"
        elif [[ ! -f "${LOCK_DIR}/owner" ]] \
            || ! holder_state="$(read_owner_field "${LOCK_DIR}/owner" state)" \
            || ! holder_project="$(read_owner_field "${LOCK_DIR}/owner" project)" \
            || ! holder_nonce="$(read_owner_field "${LOCK_DIR}/owner" nonce)"; then
            recovered_stale=1
            remove_lock_dir
            mkdir -p "${LOCK_DIR}"
            write_lock_owner "starting" "$$" "${project}" "${WORKTREE}" "${nonce}" "${E2E_COMPOSE_RAW}" "${COMPOSE_FILES_STR}"
            decision="acquired"
        else
            holder_worktree="$(read_owner_field "${LOCK_DIR}/owner" worktree || echo unknown)"
            local holder_pid
            holder_pid="$(read_owner_field "${LOCK_DIR}/owner" pid || echo 0)"
            if [[ "${holder_state}" == "ready" ]]; then
                if project_has_containers "${holder_project}"; then
                    decision="held"
                else
                    recovered_stale=1
                    remove_lock_dir
                    mkdir -p "${LOCK_DIR}"
                    write_lock_owner "starting" "$$" "${project}" "${WORKTREE}" "${nonce}" "${E2E_COMPOSE_RAW}" "${COMPOSE_FILES_STR}"
                    decision="acquired"
                fi
            elif [[ "${holder_state}" == "starting" || "${holder_state}" == "stopping" ]]; then
                if [[ -n "${holder_pid}" && "${holder_pid}" =~ ^[0-9]+$ ]] && kill -0 "${holder_pid}" 2>/dev/null; then
                    decision="held"
                elif project_has_containers "${holder_project}"; then
                    decision="interrupted"
                else
                    recovered_stale=1
                    remove_lock_dir
                    mkdir -p "${LOCK_DIR}"
                    write_lock_owner "starting" "$$" "${project}" "${WORKTREE}" "${nonce}" "${E2E_COMPOSE_RAW}" "${COMPOSE_FILES_STR}"
                    decision="acquired"
                fi
            else
                recovered_stale=1
                remove_lock_dir
                mkdir -p "${LOCK_DIR}"
                write_lock_owner "starting" "$$" "${project}" "${WORKTREE}" "${nonce}" "${E2E_COMPOSE_RAW}" "${COMPOSE_FILES_STR}"
                decision="acquired"
            fi
        fi
        unlock_mutex

        if [[ "${decision}" == "acquired" ]]; then
            if [[ "${recovered_stale}" -eq 1 ]]; then
                echo "e2e_stack: recovered stale lock" >&2
            fi
            acquired=1
        elif [[ "${decision}" == "interrupted" ]]; then
            echo "e2e_stack: interrupted start for project=${holder_project} worktree=${holder_worktree}; recover with:" >&2
            echo "scripts/e2e_stack.sh recover --nonce ${holder_nonce}" >&2
            exit 76
        else
            local expired
            expired="$(python3 -c "import time; print(1 if time.monotonic() >= float('${deadline_ts}') else 0)")"
            if [[ "${no_wait}" -eq 1 || "${expired}" -eq 1 ]]; then
                echo "e2e_stack: lock held by project=${holder_project} worktree=${holder_worktree} state=${holder_state}" >&2
                exit 75
            fi
            sleep "${WAIT_POLL}"
        fi
    done

    UP_NONCE="${nonce}"
    UP_PROJECT="${project}"
    UP_OWNER_FILE="${owner_file:-${WORKTREE}/test-results/e2e-stack/${nonce}.env}"
    UP_OWNER_WRITTEN=0
    UP_HANDED_OFF=0
    UP_ROLLBACK_DONE=0
    UP_CHILD_PID=""

    trap up_rollback EXIT
    trap up_on_signal INT TERM

    local control_token
    control_token="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"

    export E2E_CONTROL_TOKEN="${control_token}"
    export E2E_STACK_ID="${project}"
    export API_HOST_PORT="${API_PORT}"
    export POSTGRES_HOST_PORT="${POSTGRES_PORT}"
    export REDIS_HOST_PORT="${REDIS_PORT}"
    export QDRANT_HOST_PORT="${QDRANT_PORT}"
    export OTLP_SINK_HOST_PORT="${OTLP_SINK_PORT}"
    export PLAYWRIGHT_PORT="${VITE_PORT}"
    export MAX_REQUESTS_PER_MINUTE="${MAX_REQUESTS_PER_MINUTE:-1000}"

    run_compose "${E2E_COMPOSE_RAW}" -p "${project}" -f "${COMPOSE_FILE_BASE}" -f "${COMPOSE_FILE_E2E}" up -d api-edge otlp-sink >&2

    # Wait for /ready
    local ready_deadline
    ready_deadline="$(python3 -c "import time; print(time.monotonic() + float('${READY_TIMEOUT}'))")"
    local is_ready=0
    while [[ "${is_ready}" -eq 0 ]]; do
        local remaining_s
        remaining_s="$(python3 -c "import math, time; rem = float('${ready_deadline}') - time.monotonic(); print(0 if rem <= 0 else min(5, max(1, math.ceil(rem))))")"
        if [[ "${remaining_s}" -le 0 ]]; then
            echo "e2e_stack: timed out waiting for /ready on port ${API_PORT}" >&2
            exit 1
        fi
        local deadline_s=$((remaining_s + 2))
        local curl_rc=0
        python3 "${SCRIPT_DIR}/e2e_deadline.py" -k 2 "${deadline_s}" \
            curl --connect-timeout 2 --max-time "${remaining_s}" -fsS "http://127.0.0.1:${API_PORT}/ready" >/dev/null 2>&1 &
        UP_CHILD_PID=$!
        wait "${UP_CHILD_PID}" || curl_rc=$?
        UP_CHILD_PID=""
        if [[ "${curl_rc}" -eq 0 ]]; then
            is_ready=1
            break
        fi
        local timed_out
        timed_out="$(python3 -c "import time; print(1 if time.monotonic() >= float('${ready_deadline}') else 0)")"
        if [[ "${timed_out}" -eq 1 ]]; then
            echo "e2e_stack: timed out waiting for /ready on port ${API_PORT}" >&2
            exit 1
        fi
        sleep 0.5 &
        UP_CHILD_PID=$!
        wait "${UP_CHILD_PID}" || true
        UP_CHILD_PID=""
    done

    local gate_deadline=$((GATE_TIMEOUT + 2))

    # Gate (a): /__e2e__/stack-id equals project
    local stack_id_body
    stack_id_body="$(python3 "${SCRIPT_DIR}/e2e_deadline.py" -k 2 "${gate_deadline}" \
        curl --connect-timeout 5 --max-time "${GATE_TIMEOUT}" -fsS -H "X-E2E-Control-Token: ${control_token}" "http://127.0.0.1:${API_PORT}/__e2e__/stack-id")"
    python3 -c '
import json, sys
expected = sys.argv[1]
body = json.load(sys.stdin)
actual = body.get("stack_id")
if actual != expected:
    print(f"e2e_stack: stack-id gate failed: expected {expected!r}, got {actual!r}", file=sys.stderr)
    sys.exit(1)
' "${project}" <<<"${stack_id_body}"

    # Gate (b): /__e2e__/egress-probe reports all five expected targets with required reachability
    local egress_body
    egress_body="$(python3 "${SCRIPT_DIR}/e2e_deadline.py" -k 2 "${gate_deadline}" \
        curl --connect-timeout 5 --max-time "${GATE_TIMEOUT}" -fsS -H "X-E2E-Control-Token: ${control_token}" "http://127.0.0.1:${API_PORT}/__e2e__/egress-probe")"
    python3 -c '
import json, sys
expected_ext = {
    ("1.1.1.1", 443),
    ("example.com", 443),
    ("generativelanguage.googleapis.com", 443),
}
expected_int = {
    ("languagetool-e2e", 8010),
    ("otlp-sink", 4318),
}
body = json.load(sys.stdin)
targets = body.get("targets") or []
by_pair = {}
for t in targets:
    host = t.get("host")
    port = t.get("port")
    if isinstance(host, str) and isinstance(port, int):
        by_pair[(host, port)] = t
missing_ext = sorted(expected_ext - set(by_pair))
missing_int = sorted(expected_int - set(by_pair))
bad_ext = [by_pair[p] for p in sorted(expected_ext & set(by_pair)) if by_pair[p].get("reachable") is not False]
bad_int = [by_pair[p] for p in sorted(expected_int & set(by_pair)) if by_pair[p].get("reachable") is not True]
extra_reachable_ext = [
    t for pair, t in by_pair.items()
    if pair not in expected_int and t.get("reachable") is not False
]
if missing_ext or missing_int or bad_ext or bad_int or extra_reachable_ext:
    print(
        f"e2e_stack: egress-probe gate failed: missing_ext={missing_ext} missing_int={missing_int} "
        f"bad_ext={bad_ext} bad_int={bad_int} extra_reachable_ext={extra_reachable_ext}",
        file=sys.stderr,
    )
    sys.exit(1)
' <<<"${egress_body}"

    write_owner_record "${UP_OWNER_FILE}" "${project}" "${E2E_COMPOSE_RAW}" "${COMPOSE_FILES_STR}" "${nonce}" "${control_token}" "${COMPOSE_FILE_BASE}" "${COMPOSE_FILE_E2E}"
    UP_OWNER_WRITTEN=1

    # Record handoff (state=ready)
    lock_mutex
    local cur_nonce=""
    cur_nonce="$(read_owner_field "${LOCK_DIR}/owner" nonce || true)"
    if [[ "${cur_nonce}" != "${nonce}" ]]; then
        unlock_mutex
        echo "e2e_stack: lost lock before handoff" >&2
        exit 1
    fi
    write_lock_owner "ready" "$$" "${project}" "${WORKTREE}" "${nonce}" "${E2E_COMPOSE_RAW}" "${COMPOSE_FILES_STR}"
    unlock_mutex

    UP_HANDED_OFF=1
    trap - EXIT INT TERM
    printf '%s\n' "${UP_OWNER_FILE}"
}

cmd_down() {
    local owner_file=""
    local has_flag=0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --owner-file)
                has_flag=1
                [[ $# -ge 2 ]] || { echo "e2e_stack: --owner-file requires a value" >&2; exit 64; }
                owner_file="$2"
                shift 2
                ;;
            *)
                echo "e2e_stack: unknown argument to down: $1" >&2
                exit 64
                ;;
        esac
    done

    if [[ "${has_flag}" -eq 0 ]]; then
        echo "e2e_stack: down requires --owner-file PATH" >&2
        exit 64
    fi

    if [[ -z "${owner_file}" || ! -f "${owner_file}" ]]; then
        echo "e2e_stack: no owner record found; nothing to tear down" >&2
        exit 0
    fi

    local rec_nonce rec_project rec_compose rec_files rec_file_base rec_file_e2e
    rec_nonce="$(read_record_kv "${owner_file}" E2E_STACK_NONCE || true)"
    rec_project="$(read_record_kv "${owner_file}" COMPOSE_PROJECT_NAME || true)"
    rec_compose="$(read_record_kv "${owner_file}" E2E_COMPOSE || true)"
    rec_files="$(read_record_kv "${owner_file}" E2E_COMPOSE_FILES || true)"
    rec_file_base="$(read_record_kv "${owner_file}" E2E_COMPOSE_FILE_BASE || true)"
    rec_file_e2e="$(read_record_kv "${owner_file}" E2E_COMPOSE_FILE_E2E || true)"
    if [[ -z "${rec_nonce}" || -z "${rec_project}" || -z "${rec_compose}" ]] || { [[ -z "${rec_file_base}" || -z "${rec_file_e2e}" ]] && [[ -z "${rec_files}" ]]; }; then
        echo "e2e_stack: malformed owner record; nothing to tear down" >&2
        exit 0
    fi

    local matches=0
    local teardown_active=0
    lock_mutex
    if [[ -f "${LOCK_DIR}/owner" ]]; then
        local lock_nonce lock_project lock_state lock_pid lock_worktree lock_compose lock_files lock_file_base lock_file_e2e
        lock_nonce="$(read_owner_field "${LOCK_DIR}/owner" nonce || true)"
        lock_project="$(read_owner_field "${LOCK_DIR}/owner" project || true)"
        lock_state="$(read_owner_field "${LOCK_DIR}/owner" state || true)"
        lock_pid="$(read_owner_field "${LOCK_DIR}/owner" pid || true)"
        if [[ "${lock_nonce}" == "${rec_nonce}" && "${lock_project}" == "${rec_project}" ]]; then
            if [[ "${lock_state}" == "stopping" && -n "${lock_pid}" && "${lock_pid}" =~ ^[0-9]+$ ]] && kill -0 "${lock_pid}" 2>/dev/null; then
                teardown_active=1
            elif [[ "${lock_state}" == "ready" || "${lock_state}" == "stopping" ]]; then
                lock_worktree="$(read_owner_field "${LOCK_DIR}/owner" worktree || echo "${WORKTREE}")"
                lock_compose="$(read_owner_field "${LOCK_DIR}/owner" compose || echo "${rec_compose}")"
                lock_files="$(read_owner_field "${LOCK_DIR}/owner" compose_files || echo "${rec_files}")"
                lock_file_base="$(read_owner_field "${LOCK_DIR}/owner" compose_file_base || echo "${rec_file_base}")"
                lock_file_e2e="$(read_owner_field "${LOCK_DIR}/owner" compose_file_e2e || echo "${rec_file_e2e}")"
                write_lock_owner "stopping" "$$" "${rec_project}" "${lock_worktree}" "${rec_nonce}" "${lock_compose}" "${lock_files}" "${lock_file_base}" "${lock_file_e2e}"
                matches=1
            fi
        fi
    fi
    unlock_mutex

    if [[ "${teardown_active}" -eq 1 ]]; then
        echo "e2e_stack: teardown already in progress for ${owner_file}; skipping" >&2
        exit 0
    fi

    if [[ "${matches}" -eq 0 ]]; then
        echo "e2e_stack: lock is not owned by ${owner_file}; nothing to tear down" >&2
        exit 0
    fi

    if [[ -n "${rec_file_base}" && -n "${rec_file_e2e}" ]]; then
        run_compose "${rec_compose}" -p "${rec_project}" -f "${rec_file_base}" -f "${rec_file_e2e}" down -v >&2
    else
        local -a file_args=()
        read -r -a file_args <<< "${rec_files}"
        run_compose "${rec_compose}" -p "${rec_project}" "${file_args[@]}" down -v >&2
    fi

    lock_mutex
    if [[ -f "${LOCK_DIR}/owner" ]]; then
        local lock_nonce2 lock_project2 lock_state2 lock_pid2
        lock_nonce2="$(read_owner_field "${LOCK_DIR}/owner" nonce || true)"
        lock_project2="$(read_owner_field "${LOCK_DIR}/owner" project || true)"
        lock_state2="$(read_owner_field "${LOCK_DIR}/owner" state || true)"
        lock_pid2="$(read_owner_field "${LOCK_DIR}/owner" pid || true)"
        if [[ "${lock_nonce2}" == "${rec_nonce}" && "${lock_project2}" == "${rec_project}" && "${lock_state2}" == "stopping" && "${lock_pid2}" == "$$" ]]; then
            remove_lock_dir
        fi
    fi
    unlock_mutex

    rm -f "${owner_file}"
}

cmd_recover() {
    local target_nonce=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --nonce)
                [[ $# -ge 2 ]] || { echo "e2e_stack: --nonce requires a value" >&2; exit 64; }
                target_nonce="$2"
                shift 2
                ;;
            *)
                echo "e2e_stack: unknown argument to recover: $1" >&2
                exit 64
                ;;
        esac
    done

    if [[ -z "${target_nonce}" ]]; then
        echo "e2e_stack: recover requires --nonce NONCE" >&2
        exit 64
    fi

    local can_recover=0
    local lock_project="" lock_compose="" lock_files="" lock_file_base="" lock_file_e2e=""
    lock_mutex
    if [[ -f "${LOCK_DIR}/owner" ]]; then
        local lock_nonce lock_state lock_pid lock_worktree
        lock_nonce="$(read_owner_field "${LOCK_DIR}/owner" nonce || true)"
        lock_state="$(read_owner_field "${LOCK_DIR}/owner" state || true)"
        lock_pid="$(read_owner_field "${LOCK_DIR}/owner" pid || true)"
        if [[ "${lock_nonce}" == "${target_nonce}" && ( "${lock_state}" == "starting" || "${lock_state}" == "stopping" ) ]]; then
            if [[ -z "${lock_pid}" || ! "${lock_pid}" =~ ^[0-9]+$ ]] || ! kill -0 "${lock_pid}" 2>/dev/null; then
                lock_project="$(read_owner_field "${LOCK_DIR}/owner" project || true)"
                lock_worktree="$(read_owner_field "${LOCK_DIR}/owner" worktree || echo "${WORKTREE}")"
                lock_compose="$(read_owner_field "${LOCK_DIR}/owner" compose || true)"
                lock_files="$(read_owner_field "${LOCK_DIR}/owner" compose_files || true)"
                lock_file_base="$(read_owner_field "${LOCK_DIR}/owner" compose_file_base || true)"
                lock_file_e2e="$(read_owner_field "${LOCK_DIR}/owner" compose_file_e2e || true)"
                write_lock_owner "stopping" "$$" "${lock_project}" "${lock_worktree}" "${target_nonce}" "${lock_compose}" "${lock_files}" "${lock_file_base}" "${lock_file_e2e}"
                can_recover=1
            fi
        fi
    fi
    unlock_mutex

    if [[ "${can_recover}" -eq 0 ]]; then
        echo "e2e_stack: lock does not match interrupted start for nonce ${target_nonce}; nothing to recover" >&2
        exit 0
    fi

    if [[ -n "${lock_file_base}" && -n "${lock_file_e2e}" ]]; then
        run_compose "${lock_compose}" -p "${lock_project}" -f "${lock_file_base}" -f "${lock_file_e2e}" down -v >&2
    else
        local -a file_args=()
        read -r -a file_args <<< "${lock_files}"
        run_compose "${lock_compose}" -p "${lock_project}" "${file_args[@]}" down -v >&2
    fi

    lock_mutex
    if [[ -f "${LOCK_DIR}/owner" ]]; then
        local cur_nonce cur_state cur_pid
        cur_nonce="$(read_owner_field "${LOCK_DIR}/owner" nonce || true)"
        cur_state="$(read_owner_field "${LOCK_DIR}/owner" state || true)"
        cur_pid="$(read_owner_field "${LOCK_DIR}/owner" pid || true)"
        if [[ "${cur_nonce}" == "${target_nonce}" && "${cur_state}" == "stopping" && "${cur_pid}" == "$$" ]]; then
            remove_lock_dir
        fi
    fi
    unlock_mutex
}

cmd_env() {
    local owner_file=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --owner-file)
                [[ $# -ge 2 ]] || { echo "e2e_stack: --owner-file requires a value" >&2; exit 64; }
                owner_file="$2"
                shift 2
                ;;
            *)
                echo "e2e_stack: unknown argument to env: $1" >&2
                exit 64
                ;;
        esac
    done

    if [[ -z "${owner_file}" || ! -f "${owner_file}" ]]; then
        echo "e2e_stack: env requires an existing --owner-file PATH" >&2
        exit 64
    fi
    cat "${owner_file}"
}

cmd_gate() {
    if [[ $# -gt 0 ]]; then
        echo "e2e_stack: unknown argument to gate: $1" >&2
        exit 64
    fi
    check_compose_behaviour_gate
}

subcommand="${1:-}"
if [[ -z "${subcommand}" ]]; then
    echo "usage: scripts/e2e_stack.sh <up|down|env|recover|gate> [options]" >&2
    exit 64
fi
shift

case "${subcommand}" in
    up) cmd_up "$@" ;;
    down) cmd_down "$@" ;;
    env) cmd_env "$@" ;;
    recover) cmd_recover "$@" ;;
    gate) cmd_gate "$@" ;;
    *)
        echo "e2e_stack: unknown subcommand: ${subcommand}" >&2
        exit 64
        ;;
esac
