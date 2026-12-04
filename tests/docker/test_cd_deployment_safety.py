"""Executable safety tests for N13 CD gates, ExternalSecrets, rollback, and Alembic compatibility."""

from __future__ import annotations

import base64
import json
import os
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CD_PATH = REPO_ROOT / ".github" / "workflows" / "cd.yml"
GUIDE_PATH = REPO_ROOT / "docs" / "deployment-monitoring-guide.md"
K8S_DIR = REPO_ROOT / "k8s"
ENTRYPOINT_PATH = REPO_ROOT / "docker" / "entrypoint.sh"


def _load_cd() -> dict[Any, Any]:
    loaded = yaml.safe_load(CD_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _step_by_name(cd: dict[Any, Any], job_name: str, substring: str) -> dict[str, Any]:
    matches = [
        step
        for step in cd["jobs"][job_name]["steps"]
        if substring.lower() in step.get("name", "").lower()
    ]
    assert len(matches) == 1, (
        f"Expected 1 step matching {substring!r} in job {job_name!r}, found {len(matches)}: "
        f"{[s.get('name') for s in cd['jobs'][job_name]['steps']]}"
    )
    step = matches[0]
    assert isinstance(step, dict)
    return step


def _render_k8s_manifest(tmp_path: Path, namespace: str) -> Path:
    """Render a realistic k8s overlay using real kustomize (or YAML fallback if absent)."""
    k8s_copy = tmp_path / f"k8s-{namespace}"
    shutil.copytree(K8S_DIR, k8s_copy)
    digest = "sha256:" + "a" * 64
    if shutil.which("kustomize"):
        subprocess.run(
            [
                "kustomize",
                "edit",
                "set",
                "image",
                f"gcr.io/PROJECT_ID/research-platform-api=gcr.io/test-proj/research-platform-api@{digest}",
            ],
            cwd=k8s_copy,
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["kustomize", "edit", "set", "namespace", namespace],
            cwd=k8s_copy,
            check=True,
            capture_output=True,
            text=True,
        )
        built = subprocess.run(
            ["kustomize", "build", "."],
            cwd=k8s_copy,
            check=True,
            capture_output=True,
            text=True,
        )
        out = tmp_path / f"rendered-{namespace}.yaml"
        out.write_text(built.stdout, encoding="utf-8")
        return out

    pytest.fail("kustomize binary is required to render real k8s manifests")


def _b64(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _make_external_secret(
    name: str,
    namespace: str,
    *,
    store_kind: str = "ClusterSecretStore",
    store_name: str = "research-platform-secret-store",
    key_prefix: str = "research-platform",
    ready_status: str = "True",
    ready_reason: str = "SecretSynced",
    refresh_time: str = "2026-12-03T10:00:00Z",
    generation: int = 1,
    observed_generation: int = 1,
    annotations: dict[str, str] | None = None,
) -> dict[str, Any]:
    if name == "research-platform-secrets":
        data_items = [
            {
                "secretKey": "GEMINI_API_KEY",
                "remoteRef": {"key": f"{key_prefix}/gemini-api-key"},
            },
            {
                "secretKey": "SECRET_KEY",
                "remoteRef": {"key": f"{key_prefix}/secret-key"},
            },
            {
                "secretKey": "DATABASE_URL",
                "remoteRef": {"key": f"{key_prefix}/database-url"},
            },
            {"secretKey": "REDIS_URL", "remoteRef": {"key": f"{key_prefix}/redis-url"}},
            {
                "secretKey": "MEMORY_ENCRYPTION_KEY",
                "remoteRef": {"key": f"{key_prefix}/memory-encryption-key"},
            },
            {
                "secretKey": "TOOL_BOUNDARY_REPLAY_HMAC_KEY",
                "remoteRef": {"key": f"{key_prefix}/tool-boundary-replay-hmac-key"},
            },
            {
                "secretKey": "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS",
                "remoteRef": {
                    "key": f"{key_prefix}/tool-boundary-replay-hmac-previous-keys"
                },
            },
        ]
    elif name == "research-platform-jwt-keys":
        data_items = [
            {
                "secretKey": "jwt_private.pem",
                "remoteRef": {"key": f"{key_prefix}/jwt-private-key"},
            },
            {
                "secretKey": "jwt_public.pem",
                "remoteRef": {"key": f"{key_prefix}/jwt-public-key"},
            },
        ]
    else:
        data_items = [
            {"secretKey": "token", "remoteRef": {"key": f"{key_prefix}/metrics-token"}},
        ]

    meta: dict[str, Any] = {
        "name": name,
        "namespace": namespace,
        "generation": generation,
    }
    if annotations:
        meta["annotations"] = dict(annotations)

    return {
        "apiVersion": "external-secrets.io/v1beta1",
        "kind": "ExternalSecret",
        "metadata": meta,
        "spec": {
            "secretStoreRef": {"kind": store_kind, "name": store_name},
            "target": {"name": name},
            "data": data_items,
        },
        "status": {
            "observedGeneration": observed_generation,
            "refreshTime": refresh_time,
            "conditions": [
                {
                    "type": "Ready",
                    "status": ready_status,
                    "reason": ready_reason,
                }
            ],
        },
    }


def _make_deployment(
    namespace: str,
    *,
    replicas: int | None = 0,
    include_replicas_field: bool = True,
    status_replicas: int = 0,
    extra_env: list[dict[str, Any]] | None = None,
    strategy_type: str = "Recreate",
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "strategy": {"type": strategy_type},
        "template": {
            "metadata": {"labels": {"app": "research-api"}},
            "spec": {
                "containers": [
                    {
                        "name": "api",
                        "env": extra_env or [],
                    }
                ]
            },
        },
    }
    if include_replicas_field:
        spec["replicas"] = replicas
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "research-api", "namespace": namespace},
        "spec": spec,
        "status": {
            "replicas": status_replicas,
            "readyReplicas": status_replicas,
            "availableReplicas": status_replicas,
            "updatedReplicas": status_replicas,
        },
    }


def _make_hpa(
    namespace: str,
    *,
    name: str = "research-api-hpa",
    target_name: str = "research-api",
) -> dict[str, Any]:
    return {
        "apiVersion": "autoscaling/v2",
        "kind": "HorizontalPodAutoscaler",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {
            "scaleTargetRef": {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "name": target_name,
            }
        },
    }


def _make_pod(namespace: str, name: str = "research-api-abc") -> dict[str, Any]:
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {"app": "research-api"},
        },
    }


def _make_secret(namespace: str, name: str, data: dict[str, str]) -> dict[str, Any]:
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": name, "namespace": namespace},
        "data": {k: _b64(v) for k, v in data.items()},
    }


def _default_secrets_bundle(
    namespace: str,
    *,
    db_url: str = "postgresql+asyncpg://u:p@prod-db:5432/research",
    redis_url: str = "redis://:pass@prod-redis:6379/0",
    secret_key: str = "s" * 32,
    hmac_key: str = "h" * 32,
    prev_keys: str = "[]",
    omit_keys: set[str] | None = None,
) -> list[dict[str, Any]]:
    app_data = {
        "DATABASE_URL": db_url,
        "REDIS_URL": redis_url,
        "SECRET_KEY": secret_key,
        "TOOL_BOUNDARY_REPLAY_HMAC_KEY": hmac_key,
        "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS": prev_keys,
    }
    for key in omit_keys or set():
        app_data.pop(key, None)
    return [
        _make_secret(namespace, "research-platform-secrets", app_data),
        _make_secret(
            namespace,
            "research-platform-jwt-keys",
            {"jwt_private.pem": "PRIVATE", "jwt_public.pem": "PUBLIC"},
        ),
        _make_secret(
            namespace,
            "research-platform-metrics-token",
            {"token": "metrics-token-value"},
        ),
    ]


def _default_external_secrets_bundle(
    namespace: str,
    *,
    store_kind: str = "ClusterSecretStore",
    store_name: str = "research-platform-secret-store",
    key_prefix: str = "research-platform",
    refresh_time: str = "2026-12-03T10:00:00Z",
    ready_status: str = "True",
    ready_reason: str = "SecretSynced",
) -> list[dict[str, Any]]:
    return [
        _make_external_secret(
            name,
            namespace,
            store_kind=store_kind,
            store_name=store_name,
            key_prefix=key_prefix,
            refresh_time=refresh_time,
            ready_status=ready_status,
            ready_reason=ready_reason,
        )
        for name in (
            "research-platform-secrets",
            "research-platform-jwt-keys",
            "research-platform-metrics-token",
        )
    ]


def _write_stub_kubectl(
    tmp_path: Path, state: dict[str, Any]
) -> tuple[Path, Path, Path]:
    """Create a stateful stub kubectl executable on disk and return (bin_dir, state_file, log_file)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    state_file = tmp_path / "kubectl_state.json"
    log_file = tmp_path / "kubectl_calls.jsonl"
    state_file.write_text(json.dumps(state), encoding="utf-8")
    log_file.write_text("", encoding="utf-8")

    stub_script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import sys
        from pathlib import Path
        import yaml

        STATE_FILE = Path({str(state_file)!r})
        LOG_FILE = Path({str(log_file)!r})


        def load_state():
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))


        def save_state(st):
            STATE_FILE.write_text(json.dumps(st), encoding="utf-8")


        def record(entry):
            with LOG_FILE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\\n")


        def normalize_kind(raw):
            mapping = {{
                "deployment": "deployments",
                "deployments": "deployments",
                "deploy": "deployments",
                "pod": "pods",
                "pods": "pods",
                "hpa": "hpas",
                "hpas": "hpas",
                "horizontalpodautoscaler": "hpas",
                "horizontalpodautoscalers": "hpas",
                "externalsecret": "externalsecrets",
                "externalsecrets": "externalsecrets",
                "secret": "secrets",
                "secrets": "secrets",
                "namespace": "namespaces",
                "namespaces": "namespaces",
            }}
            return mapping.get(raw.lower(), raw.lower())


        def parse_flags(args):
            ns = None
            all_ns = False
            output = None
            label = None
            file_arg = None
            ignore_not_found = False
            pos = []
            i = 0
            while i < len(args):
                a = args[i]
                if a in ("-n", "--namespace"):
                    ns = args[i + 1]
                    i += 2
                elif a in ("-A", "--all-namespaces"):
                    all_ns = True
                    i += 1
                elif a in ("-o", "--output"):
                    output = args[i + 1]
                    i += 2
                elif a.startswith("-o="):
                    output = a.split("=", 1)[1]
                    i += 1
                elif a in ("-l", "--selector"):
                    label = args[i + 1]
                    i += 2
                elif a in ("-f", "--filename"):
                    file_arg = args[i + 1]
                    i += 2
                elif a == "--ignore-not-found":
                    ignore_not_found = True
                    i += 1
                elif a.startswith("--"):
                    if "=" not in a and i + 1 < len(args) and a in ("--for", "--timeout", "--replicas"):
                        i += 2
                    else:
                        i += 1
                else:
                    pos.append(a)
                    i += 1
            return pos, ns, all_ns, output, label, file_arg, ignore_not_found


        def main():
            argv = sys.argv[1:]
            st = load_state()
            cmd = argv[0] if argv else ""
            pos, ns, all_ns, output, label, file_arg, ignore_not_found = parse_flags(argv[1:])

            log_entry = {{"argv": argv, "cmd": cmd, "ns": ns, "all_ns": all_ns}}

            # Allow injecting deterministic errors on matching substrings.
            for rule in st.get("fail_rules", []):
                match_sub = rule["match"]
                if match_sub in " ".join(argv):
                    record({{**log_entry, "error": rule.get("stderr", "Forbidden")}})
                    sys.stderr.write(rule.get("stderr", "Error from server (Forbidden)") + "\\n")
                    sys.exit(rule.get("code", 1))

            if cmd == "apply":
                raw_text = sys.stdin.read() if file_arg == "-" else Path(file_arg).read_text(encoding="utf-8")
                docs = [d for d in yaml.safe_load_all(raw_text) if d]
                kinds = [d.get("kind") for d in docs]
                record({{**log_entry, "file": file_arg, "kinds": kinds}})
                for doc in docs:
                    kind = doc.get("kind")
                    if kind == "Namespace":
                        ns_name = doc["metadata"]["name"]
                        if ns_name not in st.setdefault("namespaces", []):
                            st["namespaces"].append(ns_name)
                    elif kind == "ExternalSecret":
                        es_ns = doc["metadata"].get("namespace") or ns
                        if st.get("require_namespace_before_es", True) and es_ns not in st.get("namespaces", []):
                            sys.stderr.write(f'Error from server (NotFound): namespaces "{{es_ns}}" not found\\n')
                            sys.exit(1)
                        existing = [
                            e for e in st.setdefault("externalsecrets", [])
                            if not (e["metadata"]["name"] == doc["metadata"]["name"] and e["metadata"].get("namespace") == es_ns)
                        ]
                        prev = next(
                            (
                                e for e in st.get("externalsecrets", [])
                                if e["metadata"]["name"] == doc["metadata"]["name"] and e["metadata"].get("namespace") == es_ns
                            ),
                            None,
                        )
                        merged = dict(doc)
                        merged["metadata"] = dict(doc["metadata"])
                        merged["metadata"]["namespace"] = es_ns
                        if prev:
                            merged["metadata"]["generation"] = prev["metadata"].get("generation", 1)
                            merged["status"] = prev.get("status", {{}})
                            if "annotations" in prev["metadata"]:
                                merged["metadata"].setdefault("annotations", dict(prev["metadata"]["annotations"]))
                        else:
                            merged["metadata"]["generation"] = 1
                            merged["status"] = {{
                                "observedGeneration": 1,
                                "refreshTime": "",
                                "conditions": [],
                            }}
                        existing.append(merged)
                        st["externalsecrets"] = existing
                save_state(st)
                sys.exit(0)

            if cmd == "annotate":
                record(log_entry)
                target = pos[0]
                ann_pair = pos[1]
                k, v = ann_pair.split("=", 1)
                _, name = target.split("/", 1)
                es_list = st.setdefault("externalsecrets", [])
                for es in es_list:
                    if es["metadata"]["name"] == name and es["metadata"].get("namespace") == ns:
                        es["metadata"].setdefault("annotations", {{}})[k] = v
                        behavior = st.get("refresh_behavior", "advance")
                        if behavior == "advance":
                            es.setdefault("status", {{}})["refreshTime"] = st.get(
                                "refreshed_time", "2026-12-03T12:00:00Z"
                            )
                            es["status"]["observedGeneration"] = es["metadata"].get("generation", 1)
                            es["status"]["conditions"] = [
                                {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                            ]
                        elif behavior == "stale":
                            # Keep Ready=True with old refreshTime unchanged.
                            pass
                        elif behavior == "error":
                            es.setdefault("status", {{}})["refreshTime"] = st.get(
                                "refreshed_time", "2026-12-03T12:00:00Z"
                            )
                            es["status"]["conditions"] = [
                                {{"type": "Ready", "status": "False", "reason": "SecretSyncedError"}}
                            ]
                # Optionally mutate cluster AFTER ExternalSecret refresh (to test stale pre-apply check!).
                post_refresh = st.get("inject_after_refresh")
                if post_refresh:
                    if post_refresh.get("pods"):
                        st.setdefault("pods", []).extend(post_refresh["pods"])
                    if post_refresh.get("hpas"):
                        st.setdefault("hpas", []).extend(post_refresh["hpas"])
                    if post_refresh.get("deployments"):
                        st["deployments"] = post_refresh["deployments"]
                    st["inject_after_refresh"] = None
                save_state(st)
                sys.exit(0)

            if cmd == "get":
                record(log_entry)
                if not pos:
                    sys.stderr.write("missing resource type\\n")
                    sys.exit(1)
                first = pos[0]
                name = pos[1] if len(pos) > 1 else None
                if "/" in first:
                    raw_kind, name = first.split("/", 1)
                else:
                    raw_kind = first
                kind_key = normalize_kind(raw_kind)

                if st.get("malformed_json_for") == kind_key:
                    sys.stdout.write("not-json")
                    sys.exit(0)

                items = list(st.get(kind_key, []))
                if not all_ns and ns is not None:
                    items = [item for item in items if item.get("metadata", {{}}).get("namespace") == ns]
                if label:
                    lk, lv = label.split("=", 1)
                    items = [
                        item for item in items
                        if item.get("metadata", {{}}).get("labels", {{}}).get(lk) == lv
                    ]
                if name is not None:
                    matched = [item for item in items if item.get("metadata", {{}}).get("name") == name]
                    if not matched:
                        if ignore_not_found:
                            sys.exit(0)
                        sys.stderr.write(f'Error from server (NotFound): {{raw_kind}} "{{name}}" not found\\n')
                        sys.exit(1)
                    if output == "json":
                        sys.stdout.write(json.dumps(matched[0]))
                    elif output == "jsonpath={{.spec.replicas}}":
                        val = matched[0].get("spec", {{}}).get("replicas")
                        if val is not None:
                            sys.stdout.write(str(val))
                    else:
                        sys.stdout.write(name + "\\n")
                    sys.exit(0)

                if output == "json":
                    sys.stdout.write(json.dumps({{"apiVersion": "v1", "kind": "List", "items": items}}))
                elif output == "name":
                    for item in items:
                        sys.stdout.write(f"{{raw_kind}}/{{item['metadata']['name']}}\\n")
                else:
                    sys.stdout.write(json.dumps(items))
                sys.exit(0)

            if cmd == "delete":
                record(log_entry)
                first = pos[0]
                if "/" in first:
                    raw_kind, name = first.split("/", 1)
                else:
                    raw_kind, name = first, pos[1]
                kind_key = normalize_kind(raw_kind)
                items = st.get(kind_key, [])
                remaining = [
                    item for item in items
                    if not (
                        item.get("metadata", {{}}).get("name") == name
                        and (ns is None or item.get("metadata", {{}}).get("namespace") == ns)
                    )
                ]
                if len(remaining) == len(items) and not ignore_not_found:
                    sys.stderr.write(f'Error from server (NotFound): {{raw_kind}} "{{name}}" not found\\n')
                    sys.exit(1)
                st[kind_key] = remaining
                save_state(st)
                sys.exit(0)

            if cmd == "scale":
                record(log_entry)
                first = pos[0]
                _, name = first.split("/", 1) if "/" in first else (first, pos[1])
                replicas_val = 0
                for a in argv:
                    if a.startswith("--replicas="):
                        replicas_val = int(a.split("=", 1)[1])
                for dep in st.get("deployments", []):
                    if dep["metadata"]["name"] == name and dep["metadata"].get("namespace") == ns:
                        dep["spec"]["replicas"] = replicas_val
                        dep.setdefault("status", {{}})["replicas"] = replicas_val
                save_state(st)
                sys.exit(0)

            if cmd == "wait":
                record(log_entry)
                if any(a == "--for=delete" for a in argv) and label:
                    lk, lv = label.split("=", 1)
                    if not st.get("keep_pods_after_wait", False):
                        st["pods"] = [
                            p for p in st.get("pods", [])
                            if not (
                                p.get("metadata", {{}}).get("namespace") == ns
                                and p.get("metadata", {{}}).get("labels", {{}}).get(lk) == lv
                            )
                        ]
                        save_state(st)
                sys.exit(0)

            if cmd == "rollout":
                record(log_entry)
                sys.exit(0)

            if cmd == "create":
                record(log_entry)
                if pos[:1] == ["namespace"]:
                    ns_name = pos[1]
                    sys.stdout.write(
                        yaml.safe_dump({{"apiVersion": "v1", "kind": "Namespace", "metadata": {{"name": ns_name}}}})
                    )
                sys.exit(0)

            record({{**log_entry, "unhandled": True}})
            sys.stderr.write(f"stub kubectl: unsupported command {{argv}}\\n")
            sys.exit(1)


        if __name__ == "__main__":
            main()
        """
    )

    kubectl_path = bin_dir / "kubectl"
    kubectl_path.write_text(stub_script, encoding="utf-8")
    kubectl_path.chmod(
        kubectl_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )
    return bin_dir, state_file, log_file


def _run_bash_step(
    script: str,
    bin_dir: Path,
    tmp_path: Path,
    extra_env: dict[str, str],
) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    gh_out = tmp_path / "github_output.txt"
    gh_out.write_text("", encoding="utf-8")
    venv_bin = str(Path(sys.executable).parent)
    env = {
        "PATH": f"{bin_dir}:{venv_bin}:{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path),
        "GITHUB_OUTPUT": str(gh_out),
        "GITHUB_RUN_ID": "99999",
        "GITHUB_RUN_ATTEMPT": "1",
        "EXTERNAL_SECRET_SYNC_TIMEOUT_SECONDS": "1",
        "EXTERNAL_SECRET_POLL_INTERVAL_SECONDS": "0.05",
        **extra_env,
    }
    proc = subprocess.run(
        ["bash", "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    outputs: dict[str, str] = {}
    for line in gh_out.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            outputs[k] = v
    return proc, outputs


def _read_calls(log_file: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# Finding 1 (HIGH): Legacy-image rollback after N13 Alembic migration
# ---------------------------------------------------------------------------


def test_legacy_entrypoint_fails_on_n13_revision_unless_skip_migrations_or_fenced_downgrade(
    tmp_path: Path,
) -> None:
    """Prove legacy entrypoint fails on unknown N13 revision b2c3d4e5f6a7 unless SKIP_MIGRATIONS=1 or fenced downgrade."""
    db_file = tmp_path / "rollback_test.db"
    db_url = f"sqlite:///{db_file}"

    def _setup_alembic_dir(name: str, include_n13: bool) -> Path:
        root = tmp_path / name
        versions = root / "migrations" / "versions"
        versions.mkdir(parents=True)
        (root / "alembic.ini").write_text(
            textwrap.dedent(
                f"""\
                [alembic]
                script_location = {root / "migrations"}
                sqlalchemy.url = {db_url}
                """
            ),
            encoding="utf-8",
        )
        (root / "migrations" / "env.py").write_text(
            textwrap.dedent(
                """\
                from alembic import context
                from sqlalchemy import engine_from_config, pool

                config = context.config
                connectable = engine_from_config(
                    config.get_section(config.config_ini_section, {}),
                    prefix="sqlalchemy.",
                    poolclass=pool.NullPool,
                )
                with connectable.connect() as connection:
                    context.configure(connection=connection, target_metadata=None)
                    with context.begin_transaction():
                        context.run_migrations()
                """
            ),
            encoding="utf-8",
        )
        (versions / "a1f4c8e2d9b7_legacy_head.py").write_text(
            textwrap.dedent(
                """\
                import sqlalchemy as sa
                from alembic import op

                revision = "a1f4c8e2d9b7"
                down_revision = None
                branch_labels = None
                depends_on = None

                def upgrade():
                    op.create_table(
                        "agent_tool_invocations",
                        sa.Column("tool_invocation_id", sa.String(64), primary_key=True),
                    )

                def downgrade():
                    op.drop_table("agent_tool_invocations")
                """
            ),
            encoding="utf-8",
        )
        if include_n13:
            (versions / "b2c3d4e5f6a7_add_replay_scope_tag.py").write_text(
                textwrap.dedent(
                    """\
                    import sqlalchemy as sa
                    from alembic import op

                    revision = "b2c3d4e5f6a7"
                    down_revision = "a1f4c8e2d9b7"
                    branch_labels = None
                    depends_on = None

                    def upgrade():
                        op.add_column(
                            "agent_tool_invocations",
                            sa.Column("replay_scope_tag", sa.String(128), nullable=True),
                        )

                    def downgrade():
                        with op.batch_alter_table("agent_tool_invocations") as batch_op:
                            batch_op.drop_column("replay_scope_tag")
                    """
                ),
                encoding="utf-8",
            )
        return root

    n13_dir = _setup_alembic_dir("n13_image", include_n13=True)
    legacy_dir = _setup_alembic_dir("legacy_image", include_n13=False)
    venv_bin = str(Path(sys.executable).parent)
    base_env = {"PATH": f"{venv_bin}:{os.environ.get('PATH', '')}"}

    # 1. N13 image migrates database to b2c3d4e5f6a7.
    up = subprocess.run(
        ["sh", str(ENTRYPOINT_PATH), "true"],
        cwd=n13_dir,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert up.returncode == 0, up.stderr

    # 2. Naive rollback to legacy image fails at entrypoint on unknown revision b2c3d4e5f6a7.
    naive_rollback = subprocess.run(
        ["sh", str(ENTRYPOINT_PATH), "true"],
        cwd=legacy_dir,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert naive_rollback.returncode != 0
    assert "b2c3d4e5f6a7" in (naive_rollback.stdout + naive_rollback.stderr)

    # 3. Additive-schema rollback with SKIP_MIGRATIONS=1 starts cleanly.
    skip_rollback = subprocess.run(
        ["sh", str(ENTRYPOINT_PATH), "true"],
        cwd=legacy_dir,
        env={**base_env, "SKIP_MIGRATIONS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert skip_rollback.returncode == 0, skip_rollback.stderr

    # 4. Controlled fenced downgrade using N13 image allows legacy image to boot without SKIP_MIGRATIONS=1.
    downgrade = subprocess.run(
        [str(Path(venv_bin) / "alembic"), "downgrade", "a1f4c8e2d9b7"],
        cwd=n13_dir,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert downgrade.returncode == 0, downgrade.stderr

    post_downgrade = subprocess.run(
        ["sh", str(ENTRYPOINT_PATH), "true"],
        cwd=legacy_dir,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert post_downgrade.returncode == 0, post_downgrade.stderr


def test_rollback_docs_and_cd_gate_legacy_alembic_rollback(tmp_path: Path) -> None:
    """Docs and CD must gate/document additive-schema SKIP_MIGRATIONS=1 verification and controlled downgrade."""
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    assert "b2c3d4e5f6a7" in guide
    assert "a1f4c8e2d9b7" in guide
    assert "SKIP_MIGRATIONS=1" in guide
    assert "alembic downgrade a1f4c8e2d9b7" in guide
    assert "alembic_version" in guide

    cd = _load_cd()
    notify_step = _step_by_name(cd, "rollback", "Notify manual rollback")
    notify_script = notify_step["with"]["script"]
    assert "b2c3d4e5f6a7" in notify_script
    assert "SKIP_MIGRATIONS=1" in notify_script
    assert "alembic downgrade a1f4c8e2d9b7" in notify_script

    # Executable gate test: a lingering SKIP_MIGRATIONS=1 on live deployment/research-api
    # (left over from an additive-schema rollback) must fail closed before deploying N13.
    rendered = _render_k8s_manifest(tmp_path, "production")
    state = {
        "namespaces": ["production"],
        "deployments": [
            _make_deployment(
                "production",
                replicas=0,
                extra_env=[{"name": "SKIP_MIGRATIONS", "value": "1"}],
            )
        ],
        "pods": [],
        "hpas": [],
        "externalsecrets": _default_external_secrets_bundle("production"),
        "secrets": _default_secrets_bundle("production"),
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path, state)
    gate_step = _step_by_name(cd, "deploy-production", "Fail-closed cutover gate")
    proc, _ = _run_bash_step(
        gate_step["run"],
        bin_dir,
        tmp_path,
        {
            "TARGET_NAMESPACE": "production",
            "RENDERED_MANIFEST": str(rendered),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
            "REQUIRE_SECRET_DIGEST_PROOF": "0",
        },
    )
    assert proc.returncode != 0, (
        "Gate must fail closed when live deployment still has SKIP_MIGRATIONS=1 from a prior rollback"
    )
    assert "SKIP_MIGRATIONS" in (proc.stdout + proc.stderr)


# ---------------------------------------------------------------------------
# Finding 2 (HIGH): Staging cutover and shared-backend isolation/fencing
# ---------------------------------------------------------------------------


def test_staging_cutover_gate_fails_closed_without_confirmations_or_isolation_proof(
    tmp_path: Path,
) -> None:
    """Staging must enforce cutover gate and either prove backend isolation or fence every sharing namespace."""
    cd = _load_cd()
    triggers = cd.get("on") if "on" in cd else cd[True]
    assert isinstance(triggers, dict)
    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
    assert "confirm_staging_isolation_or_shared_fence" in dispatch_inputs
    assert (
        dispatch_inputs["confirm_staging_isolation_or_shared_fence"]["type"]
        == "boolean"
    )
    assert (
        dispatch_inputs["confirm_staging_isolation_or_shared_fence"]["default"] is False
    )

    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    base_state = {
        "namespaces": ["staging", "production"],
        "deployments": [_make_deployment("staging", replicas=0)],
        "pods": [],
        "hpas": [],
        "externalsecrets": _default_external_secrets_bundle("staging"),
        "secrets": _default_secrets_bundle("staging"),
    }

    # 1. Missing confirm_drained_cutover (e.g. automatic develop push) -> fail closed.
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "case1", base_state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        tmp_path / "case1",
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "0",
        },
    )
    assert proc.returncode != 0

    # 2. Missing confirm_staging_isolation_or_shared_fence -> fail closed.
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "case2", base_state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        tmp_path / "case2",
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "false",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "0",
        },
    )
    assert proc.returncode != 0

    # 3. Production shares the ClusterSecretStore/remoteRef path and is STILL running -> fail closed!
    shared_running_state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            _make_deployment("production", replicas=3, status_replicas=3),
        ],
        "pods": [_make_pod("production", "research-api-prod-1")],
        "hpas": [_make_hpa("production")],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle("production")
        ),
        "secrets": (
            _default_secrets_bundle("staging") + _default_secrets_bundle("production")
        ),
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "case3", shared_running_state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        tmp_path / "case3",
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode != 0
    assert "production" in (proc.stdout + proc.stderr)

    # 4. Different remoteRef path names, BUT same materialized DATABASE_URL -> STILL fail closed!
    same_db_digest_state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            _make_deployment("production", replicas=3, status_replicas=3),
        ],
        "pods": [_make_pod("production", "research-api-prod-1")],
        "hpas": [],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle(
                "production",
                store_name="prod-secret-store",
                key_prefix="prod-only",
            )
        ),
        "secrets": (
            _default_secrets_bundle(
                "staging", db_url="postgresql+asyncpg://u:p@shared-db:5432/db"
            )
            + _default_secrets_bundle(
                "production", db_url="postgresql+asyncpg://u:p@shared-db:5432/db"
            )
        ),
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "case4", same_db_digest_state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        tmp_path / "case4",
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode != 0
    assert "production" in (proc.stdout + proc.stderr)

    # 5. Cluster-wide (-A) read forbidden -> fail closed!
    forbidden_all_state = {
        **base_state,
        "fail_rules": [
            {"match": "-A", "stderr": "Error from server (Forbidden)", "code": 1}
        ],
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "case5", forbidden_all_state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        tmp_path / "case5",
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "0",
        },
    )
    assert proc.returncode != 0

    # 6. Production shares backend AND production IS ALSO fenced (no HPA, replicas=0, 0 pods) -> PASSES!
    shared_both_fenced_state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            _make_deployment("production", replicas=0),
        ],
        "pods": [],
        "hpas": [],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle("production")
        ),
        "secrets": (
            _default_secrets_bundle("staging") + _default_secrets_bundle("production")
        ),
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "case6", shared_both_fenced_state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        tmp_path / "case6",
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode == 0, proc.stderr

    # 7. Production is PROVEN isolated (distinct secretStore/remoteRef AND distinct DB & Redis URLs) -> PASSES!
    proven_isolated_state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            _make_deployment("production", replicas=3, status_replicas=3),
        ],
        "pods": [_make_pod("production", "research-api-prod-1")],
        "hpas": [_make_hpa("production")],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle(
                "production",
                store_name="prod-secret-store",
                key_prefix="prod-only",
            )
        ),
        "secrets": (
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://u:p@staging-db:5432/staging",
                redis_url="redis://:pass@staging-redis:6379/0",
            )
            + _default_secrets_bundle(
                "production",
                db_url="postgresql+asyncpg://u:p@prod-db:5432/prod",
                redis_url="redis://:pass@prod-redis:6379/0",
            )
        ),
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "case7", proven_isolated_state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        tmp_path / "case7",
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode == 0, proc.stderr


def test_production_gate_also_fences_shared_staging_namespace(tmp_path: Path) -> None:
    """Production cutover must fail closed if staging shares the backend and still has live pods/HPA."""
    cd = _load_cd()
    prod_gate = _step_by_name(cd, "deploy-production", "Fail-closed cutover gate")
    rendered_prod = _render_k8s_manifest(tmp_path, "production")

    state = {
        "namespaces": ["production", "staging"],
        "deployments": [
            _make_deployment("production", replicas=0),
            _make_deployment("staging", replicas=1, status_replicas=1),
        ],
        "pods": [_make_pod("staging", "research-api-stg-1")],
        "hpas": [],
        "externalsecrets": (
            _default_external_secrets_bundle("production")
            + _default_external_secrets_bundle("staging")
        ),
        "secrets": (
            _default_secrets_bundle("production") + _default_secrets_bundle("staging")
        ),
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path, state)
    proc, _ = _run_bash_step(
        prod_gate["run"],
        bin_dir,
        tmp_path,
        {
            "TARGET_NAMESPACE": "production",
            "RENDERED_MANIFEST": str(rendered_prod),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode != 0
    assert "staging" in (proc.stdout + proc.stderr)


# ---------------------------------------------------------------------------
# Finding 3 (HIGH): Executable fail-closed gate, HPA, pre-apply recheck, concurrency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "state_override"),
    [
        (
            "forbidden_deployment_read",
            {
                "fail_rules": [
                    {
                        "match": "get deployments",
                        "stderr": "Error from server (Forbidden)",
                        "code": 1,
                    }
                ]
            },
        ),
        (
            "omitted_spec_replicas",
            {
                "deployments": [
                    _make_deployment(
                        "production", include_replicas_field=False, status_replicas=0
                    )
                ]
            },
        ),
        (
            "nonzero_spec_replicas",
            {
                "deployments": [
                    _make_deployment("production", replicas=2, status_replicas=0)
                ]
            },
        ),
        (
            "nonzero_status_replicas",
            {
                "deployments": [
                    _make_deployment("production", replicas=0, status_replicas=1)
                ]
            },
        ),
        (
            "hpa_present_named",
            {"hpas": [_make_hpa("production", name="research-api-hpa")]},
        ),
        (
            "hpa_present_targeting_api",
            {
                "hpas": [
                    _make_hpa(
                        "production",
                        name="custom-api-autoscaler",
                        target_name="research-api",
                    )
                ]
            },
        ),
        (
            "forbidden_hpa_read",
            {
                "fail_rules": [
                    {
                        "match": "get hpa",
                        "stderr": "Error from server (Forbidden)",
                        "code": 1,
                    }
                ]
            },
        ),
        (
            "live_pod_present",
            {"pods": [_make_pod("production", "research-api-still-terminating")]},
        ),
        (
            "forbidden_pod_read",
            {
                "fail_rules": [
                    {
                        "match": "get pods",
                        "stderr": "Error from server (Forbidden)",
                        "code": 1,
                    }
                ]
            },
        ),
        (
            "malformed_deployment_json",
            {"malformed_json_for": "deployments"},
        ),
    ],
)
def test_production_gate_fails_closed_under_stub_kubectl(
    tmp_path: Path, label: str, state_override: dict[str, Any]
) -> None:
    """Every forbidden/empty/active-workload failure mode must exit non-zero under executable stub kubectl."""
    cd = _load_cd()
    prod_gate = _step_by_name(cd, "deploy-production", "Fail-closed cutover gate")
    rendered_prod = _render_k8s_manifest(tmp_path, "production")

    base_state: dict[str, Any] = {
        "namespaces": ["production"],
        "deployments": [_make_deployment("production", replicas=0)],
        "pods": [],
        "hpas": [],
        "externalsecrets": _default_external_secrets_bundle("production"),
        "secrets": _default_secrets_bundle("production"),
    }
    base_state.update(state_override)
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / label, base_state)

    proc, _ = _run_bash_step(
        prod_gate["run"],
        bin_dir,
        tmp_path / label,
        {
            "TARGET_NAMESPACE": "production",
            "RENDERED_MANIFEST": str(rendered_prod),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
            "REQUIRE_SECRET_DIGEST_PROOF": "0",
        },
    )
    assert proc.returncode != 0, (
        f"Production gate MUST fail closed for {label!r}; got exit 0.\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


def test_production_gate_passes_when_fenced_and_confirmed_and_rejects_unconfirmed(
    tmp_path: Path,
) -> None:
    """Positive control + missing-confirmation check so syntax-error and bypassed-exit mutants both fail."""
    cd = _load_cd()
    prod_gate = _step_by_name(cd, "deploy-production", "Fail-closed cutover gate")
    rendered_prod = _render_k8s_manifest(tmp_path, "production")

    clean_state: dict[str, Any] = {
        "namespaces": ["production"],
        "deployments": [_make_deployment("production", replicas=0)],
        "pods": [],
        "hpas": [],
        "externalsecrets": _default_external_secrets_bundle("production"),
        "secrets": _default_secrets_bundle("production"),
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "clean", clean_state)

    # Positive control: cleanly fenced cluster + confirmation -> MUST exit 0.
    ok_proc, _ = _run_bash_step(
        prod_gate["run"],
        bin_dir,
        tmp_path / "clean",
        {
            "TARGET_NAMESPACE": "production",
            "RENDERED_MANIFEST": str(rendered_prod),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
            "REQUIRE_SECRET_DIGEST_PROOF": "0",
        },
    )
    assert ok_proc.returncode == 0, (
        f"Clean fenced production gate should exit 0.\nstdout={ok_proc.stdout}\nstderr={ok_proc.stderr}"
    )

    # Unconfirmed automatic tag push -> MUST exit non-zero.
    unconfirmed_proc, _ = _run_bash_step(
        prod_gate["run"],
        bin_dir,
        tmp_path / "unconfirmed",
        {
            "TARGET_NAMESPACE": "production",
            "RENDERED_MANIFEST": str(rendered_prod),
            "CONFIRM_DRAINED_CUTOVER": "",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
            "REQUIRE_SECRET_DIGEST_PROOF": "0",
        },
    )
    assert unconfirmed_proc.returncode != 0


@pytest.mark.parametrize(
    ("race_label", "injection"),
    [
        (
            "pod_appears_during_secret_wait",
            {"pods": [_make_pod("production", "research-api-raced")]},
        ),
        ("hpa_appears_during_secret_wait", {"hpas": [_make_hpa("production")]}),
        (
            "replicas_scaled_up_during_secret_wait",
            {
                "deployments": [
                    _make_deployment("production", replicas=1, status_replicas=1)
                ]
            },
        ),
    ],
)
def test_deploy_rechecks_fence_immediately_before_apply(
    tmp_path: Path, race_label: str, injection: dict[str, Any]
) -> None:
    """If a pod, HPA, or non-zero replica appears during ExternalSecret wait, deploy MUST fail before kubectl apply."""
    cd = _load_cd()
    deploy_step = _step_by_name(cd, "deploy-production", "Deploy new version")
    rendered_prod = _render_k8s_manifest(tmp_path, "production")

    state = {
        "namespaces": ["production"],
        "deployments": [_make_deployment("production", replicas=0)],
        "pods": [],
        "hpas": [],
        "externalsecrets": _default_external_secrets_bundle("production"),
        "secrets": _default_secrets_bundle("production"),
        "refresh_behavior": "advance",
        "inject_after_refresh": injection,
    }
    bin_dir, _, log_file = _write_stub_kubectl(tmp_path / race_label, state)
    proc, outputs = _run_bash_step(
        deploy_step["run"],
        bin_dir,
        tmp_path / race_label,
        {
            "TARGET_NAMESPACE": "production",
            "RENDERED_MANIFEST": str(rendered_prod),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
        },
    )
    assert proc.returncode != 0, f"Deploy must fail closed on {race_label}"
    assert outputs.get("deployment_applied") != "true"
    calls = _read_calls(log_file)
    assert any(
        c["cmd"] == "annotate" and any("force-sync=" in a for a in c["argv"])
        for c in calls
    ), (
        f"Deploy must have reached ExternalSecret force-sync before recheck failed on {race_label}"
    )
    applied_full = [
        c for c in calls if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    ]
    assert not applied_full, (
        f"Deployment must NEVER be applied when {race_label} triggers"
    )


def test_cd_workflow_serializes_deploy_and_rollback_with_shared_concurrency_fence() -> (
    None
):
    """Workflow-level concurrency with cancel-in-progress=false must serialize staging, production, and rollback."""
    cd = _load_cd()
    concurrency = cd.get("concurrency")
    assert isinstance(concurrency, dict), "cd.yml must define top-level concurrency"
    assert concurrency.get("group"), "concurrency.group must be non-empty"
    assert concurrency.get("cancel-in-progress") is False, (
        "cancel-in-progress must be false so deploy/rollback is never interrupted mid-apply"
    )


def test_rollback_halt_fails_closed_on_forbidden_kubectl_and_halts_on_healthy_cluster(
    tmp_path: Path,
) -> None:
    """Rollback halt must never swallow forbidden kubectl reads and must scale to 0 + delete HPA + wait for pods."""
    cd = _load_cd()
    halt_step = _step_by_name(cd, "rollback", "Halt production API")

    # 1. Forbidden deployment read -> fail closed (never silently succeed!).
    forbidden_state = {
        "namespaces": ["production"],
        "deployments": [_make_deployment("production", replicas=3, status_replicas=3)],
        "pods": [_make_pod("production")],
        "hpas": [_make_hpa("production")],
        "fail_rules": [
            {
                "match": "get deployments",
                "stderr": "Error from server (Forbidden)",
                "code": 1,
            }
        ],
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "forbidden", forbidden_state)
    proc, _ = _run_bash_step(halt_step["run"], bin_dir, tmp_path / "forbidden", {})
    assert proc.returncode != 0

    # 2. Normal halt: removes HPA, scales Deployment to 0, waits for pod deletion, verifies 0 pods.
    active_state = {
        "namespaces": ["production"],
        "deployments": [_make_deployment("production", replicas=3, status_replicas=3)],
        "pods": [_make_pod("production")],
        "hpas": [_make_hpa("production")],
    }
    bin_dir, state_file, log_file = _write_stub_kubectl(
        tmp_path / "normal", active_state
    )
    proc, _ = _run_bash_step(halt_step["run"], bin_dir, tmp_path / "normal", {})
    assert proc.returncode == 0, proc.stderr
    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert final_state["hpas"] == []
    assert final_state["deployments"][0]["spec"]["replicas"] == 0
    assert final_state["pods"] == []
    calls = _read_calls(log_file)
    assert any(c["cmd"] == "scale" for c in calls)
    assert any(c["cmd"] == "wait" for c in calls)


# ---------------------------------------------------------------------------
# Finding 4 (MEDIUM): Namespace before ExternalSecret, fresh sync, presence-only, no value dump
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job_name", "step_match", "namespace"),
    [
        ("deploy-staging", "Deploy to staging", "staging"),
        ("deploy-production", "Deploy new version", "production"),
    ],
)
def test_deploy_applies_namespace_first_forces_fresh_externalsecret_sync_and_never_leaks_values(
    tmp_path: Path, job_name: str, step_match: str, namespace: str
) -> None:
    """Both staging and production must apply Namespace before ExternalSecret, force refresh, reject stale Ready, and keep checks presence-only."""
    cd = _load_cd()
    deploy_step = _step_by_name(cd, job_name, step_match)
    rendered = _render_k8s_manifest(tmp_path, namespace)

    canary_db = "postgresql+asyncpg://u:CANARY_DB_SECRET_999@db:5432/app"
    canary_hmac = "CANARY_HMAC_SECRET_KEY_VALUE_1234567890"
    canary_prev = '["CANARY_PREV_KEY_VALUE_123456789012"]'

    common_env = {
        "TARGET_NAMESPACE": namespace,
        "RENDERED_MANIFEST": str(rendered),
        "CONFIRM_DRAINED_CUTOVER": "true",
        "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
        "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true"
        if namespace == "staging"
        else "false",
    }

    # 1. Brand-new namespace (not yet in cluster): Namespace MUST be applied before ExternalSecret!
    fresh_state = {
        "namespaces": [],  # Missing namespace! Stub rejects ExternalSecret apply if Namespace not applied first.
        "require_namespace_before_es": True,
        "deployments": [],
        "pods": [],
        "hpas": [],
        "externalsecrets": [],
        "secrets": _default_secrets_bundle(
            namespace, db_url=canary_db, hmac_key=canary_hmac, prev_keys=canary_prev
        ),
        "refresh_behavior": "advance",
    }
    bin_dir, _, log_file = _write_stub_kubectl(
        tmp_path / f"{namespace}-fresh", fresh_state
    )
    proc, outputs = _run_bash_step(
        deploy_step["run"], bin_dir, tmp_path / f"{namespace}-fresh", common_env
    )
    assert proc.returncode == 0, (
        f"{job_name} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    if job_name == "deploy-production":
        assert outputs.get("deployment_applied") == "true"

    calls = _read_calls(log_file)
    ns_apply_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "apply" and "Namespace" in c.get("kinds", [])
    )
    es_apply_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "apply" and "ExternalSecret" in c.get("kinds", [])
    )
    annotate_indices = [
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "annotate" and any("force-sync=" in a for a in c["argv"])
    ]
    dep_apply_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    )
    assert ns_apply_idx < es_apply_idx, (
        f"{job_name} must apply Namespace before ExternalSecret"
    )
    assert len(annotate_indices) >= 3, (
        f"{job_name} must force-sync all 3 ExternalSecrets"
    )
    assert max(annotate_indices) < dep_apply_idx

    # Verify zero secret value leakage (plaintext or base64) in stdout/stderr!
    combined = proc.stdout + proc.stderr
    for secret_val in (canary_db, canary_hmac, canary_prev):
        assert secret_val not in combined
        assert _b64(secret_val) not in combined

    # 2. Stale Ready=True (refreshTime never advances after force-sync) -> MUST FAIL CLOSED!
    stale_state = {
        "namespaces": [namespace],
        "deployments": [_make_deployment(namespace, replicas=0)],
        "pods": [],
        "hpas": [],
        "externalsecrets": _default_external_secrets_bundle(
            namespace, refresh_time="2026-12-03T10:00:00Z", ready_status="True"
        ),
        "secrets": _default_secrets_bundle(namespace),
        "refresh_behavior": "stale",
    }
    bin_dir, _, stale_log = _write_stub_kubectl(
        tmp_path / f"{namespace}-stale", stale_state
    )
    proc_stale, out_stale = _run_bash_step(
        deploy_step["run"], bin_dir, tmp_path / f"{namespace}-stale", common_env
    )
    assert proc_stale.returncode != 0, (
        f"{job_name} must reject stale Ready=True ExternalSecret"
    )
    assert out_stale.get("deployment_applied") != "true"
    assert not [
        c
        for c in _read_calls(stale_log)
        if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    ]

    # 3. Failed refresh (Ready=False / SecretSyncedError) -> MUST FAIL CLOSED!
    err_state = {
        "namespaces": [namespace],
        "deployments": [_make_deployment(namespace, replicas=0)],
        "pods": [],
        "hpas": [],
        "externalsecrets": _default_external_secrets_bundle(
            namespace, refresh_time="2026-12-03T10:00:00Z", ready_status="True"
        ),
        "secrets": _default_secrets_bundle(namespace),
        "refresh_behavior": "error",
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / f"{namespace}-err", err_state)
    proc_err, _ = _run_bash_step(
        deploy_step["run"], bin_dir, tmp_path / f"{namespace}-err", common_env
    )
    assert proc_err.returncode != 0

    # 4. Missing required key in materialized Secret -> MUST FAIL CLOSED!
    missing_key_state = {
        "namespaces": [namespace],
        "deployments": [_make_deployment(namespace, replicas=0)],
        "pods": [],
        "hpas": [],
        "externalsecrets": _default_external_secrets_bundle(namespace),
        "secrets": _default_secrets_bundle(
            namespace, omit_keys={"TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS"}
        ),
        "refresh_behavior": "advance",
    }
    bin_dir, _, _ = _write_stub_kubectl(
        tmp_path / f"{namespace}-missing-key", missing_key_state
    )
    proc_missing, _ = _run_bash_step(
        deploy_step["run"], bin_dir, tmp_path / f"{namespace}-missing-key", common_env
    )
    assert proc_missing.returncode != 0


def test_deployment_guide_uses_presence_only_secret_check_without_base64_dump() -> None:
    """Runbook must never dump base64 secret values and must document forced refresh + presence-only check."""
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    assert ".data.TOOL_BOUNDARY_REPLAY_HMAC_KEY" not in guide
    assert ".data.TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS" not in guide
    assert "force-sync" in guide
    assert "refreshTime" in guide


# ---------------------------------------------------------------------------
# Finding 5 (MEDIUM): Idempotent decoupled GitHub Release + same-generation tag behavior
# ---------------------------------------------------------------------------


def test_github_release_is_decoupled_idempotent_and_cannot_trigger_rollback(
    tmp_path: Path,
) -> None:
    """GitHub Release failure after a healthy deploy must never scale production to zero, and publication must be idempotent."""
    cd = _load_cd()
    prod_job = cd["jobs"]["deploy-production"]
    rollback_job = cd["jobs"]["rollback"]

    # 1. deploy-production must NOT publish the GitHub Release directly.
    prod_step_scripts = "\n".join(
        str(s.get("run", "")) + "\n" + str(s.get("with", {}).get("script", ""))
        for s in prod_job["steps"]
    )
    assert "createRelease" not in prod_step_scripts

    # 2. deploy-production must export health_verified; rollback must guard on health_verified != 'true'.
    assert "health_verified" in prod_job.get("outputs", {})
    rollback_if = str(rollback_job["if"])
    assert "deployment_applied == 'true'" in rollback_if
    assert "health_verified != 'true'" in rollback_if
    assert rollback_job["needs"] == "deploy-production" or rollback_job["needs"] == [
        "deploy-production"
    ]

    # 3. Separate publish-release job depends on deploy-production and runs idempotently.
    assert "publish-release" in cd["jobs"]
    pub_job = cd["jobs"]["publish-release"]
    assert (
        pub_job["needs"] == "deploy-production"
        or "deploy-production" in pub_job["needs"]
    )
    assert pub_job.get("permissions", {}).get("contents") == "write"
    pub_step = _step_by_name(cd, "publish-release", "Release")
    js_script = pub_step["with"]["script"]

    # Execute the actual JS script from cd.yml under Node across 4 scenarios!
    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to execute publish-release JS script"

    def _run_release_js(mode: str) -> subprocess.CompletedProcess[str]:
        harness = textwrap.dedent(
            f"""\
            const mode = {mode!r};
            let createCalls = 0;
            let getCalls = 0;
            const context = {{ repo: {{ owner: 'acme', repo: 'cerebro' }} }};
            const github = {{
              rest: {{
                repos: {{
                  async getReleaseByTag({{ tag }}) {{
                    getCalls += 1;
                    if (mode === 'existing') {{
                      return {{ data: {{ html_url: 'https://example.test/releases/' + tag }} }};
                    }}
                    if (mode === 'race422' && getCalls >= 2) {{
                      return {{ data: {{ html_url: 'https://example.test/releases/' + tag }} }};
                    }}
                    const err = new Error('Not Found');
                    err.status = 404;
                    throw err;
                  }},
                  async createRelease({{ tag_name }}) {{
                    createCalls += 1;
                    if (mode === 'create') {{
                      return {{ data: {{ html_url: 'https://example.test/releases/' + tag_name }} }};
                    }}
                    if (mode === 'race422') {{
                      const err = new Error('Validation Failed');
                      err.status = 422;
                      err.response = {{ data: {{ errors: [{{ code: 'already_exists' }}] }} }};
                      throw err;
                    }}
                    const err = new Error('Internal Server Error');
                    err.status = 500;
                    throw err;
                  }},
                }},
              }},
            }};
            (async () => {{
              await (async () => {{
                {js_script}
              }})();
              console.log(JSON.stringify({{ getCalls, createCalls }}));
            }})().catch((e) => {{
              console.error(e.message || e);
              process.exit(1);
            }});
            """
        )
        return subprocess.run(
            [node_bin, "-e", harness],
            env={**os.environ, "RELEASE_TAG": "v1.2.3"},
            capture_output=True,
            text=True,
            check=False,
        )

    # Case A: Release already exists (e.g. created by release.yml) -> succeeds without createRelease.
    res_existing = _run_release_js("existing")
    assert res_existing.returncode == 0, res_existing.stderr
    assert '"createCalls":0' in res_existing.stdout

    # Case B: Release does not exist -> creates it.
    res_create = _run_release_js("create")
    assert res_create.returncode == 0, res_create.stderr
    assert '"createCalls":1' in res_create.stdout

    # Case C: Concurrent release.yml race returns 422 already_exists -> re-fetches and succeeds.
    res_race = _run_release_js("race422")
    assert res_race.returncode == 0, res_race.stderr
    assert '"getCalls":2' in res_race.stdout

    # Case D: Unexpected 500 error -> fails loudly (does not swallow errors).
    res_500 = _run_release_js("err500")
    assert res_500.returncode != 0


def test_same_generation_tag_behavior_and_staging_isolation_documented() -> None:
    """Docs and workflow must explicitly state same-generation v* tag behavior and staging isolation."""
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    assert "same-generation" in guide.lower()
    assert "confirm_staging_isolation_or_shared_fence" in guide
    assert "publish-release" in guide

    cd_text = CD_PATH.read_text(encoding="utf-8")
    assert "same-generation" in cd_text.lower()
