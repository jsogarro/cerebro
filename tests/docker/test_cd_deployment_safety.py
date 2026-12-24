"""Executable safety tests for N13 CD gates, ExternalSecrets, rollback, and Alembic compatibility."""

from __future__ import annotations

import base64
import contextlib
import fnmatch
import http.server
import json
import os
import re
import shutil
import ssl
import stat
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator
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
    synced_resource_version: str | None = None,
    sync_marker: str = "prior-sync-token",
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
    elif name == "research-platform-migration-secrets":
        data_items = [
            {
                "secretKey": "MIGRATION_DATABASE_URL",
                "remoteRef": {"key": f"{key_prefix}/migration-database-url"},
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

    srv = (
        synced_resource_version
        if synced_resource_version is not None
        else f"{generation}-priorhash"
    )
    return {
        "apiVersion": "external-secrets.io/v1beta1",
        "kind": "ExternalSecret",
        "metadata": meta,
        "spec": {
            "secretStoreRef": {"kind": store_kind, "name": store_name},
            "target": {
                "name": name,
                "creationPolicy": "Owner",
                "template": {
                    "engineVersion": "v2",
                    "mergePolicy": "Replace",
                    "metadata": {
                        "annotations": {
                            "cerebro.research-platform.io/sync-token": sync_marker,
                        }
                    },
                },
            },
            "data": data_items,
        },
        "status": {
            "syncedResourceVersion": srv,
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
    generation: int = 1,
    observed_generation: int = 1,
    template_annotations: dict[str, str] | None = None,
) -> dict[str, Any]:
    template_meta: dict[str, Any] = {"labels": {"app": "research-api"}}
    if template_annotations:
        template_meta["annotations"] = dict(template_annotations)
    spec: dict[str, Any] = {
        "strategy": {"type": strategy_type},
        "template": {
            "metadata": template_meta,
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
        "metadata": {
            "name": "research-api",
            "namespace": namespace,
            "generation": generation,
        },
        "spec": spec,
        "status": {
            "observedGeneration": observed_generation,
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


def _make_pod(
    namespace: str,
    name: str = "research-api-abc",
    *,
    annotations: dict[str, str] | None = None,
    creation_timestamp: str = "2026-12-03T10:05:00Z",
    labels: dict[str, str] | None = None,
    phase: str | None = None,
    containers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "name": name,
        "namespace": namespace,
        "labels": dict(labels) if labels is not None else {"app": "research-api"},
        "creationTimestamp": creation_timestamp,
    }
    if annotations:
        meta["annotations"] = dict(annotations)
    pod: dict[str, Any] = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": meta,
    }
    if containers is not None:
        pod["spec"] = {"containers": containers}
    if phase is not None:
        pod["status"] = {"phase": phase}
    return pod


def _make_service(
    namespace: str,
    name: str,
    *,
    selector: dict[str, str] | None = None,
    port: int = 5432,
    target_port: int | str | None = None,
    port_name: str | None = None,
    cluster_ip: str = "10.96.0.10",
    service_type: str = "ClusterIP",
    external_name: str | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {"type": service_type}
    if service_type == "ExternalName":
        if external_name is not None:
            spec["externalName"] = external_name
    else:
        if selector is not None:
            spec["selector"] = dict(selector)
        spec["clusterIP"] = cluster_ip
        spec["clusterIPs"] = [cluster_ip] if cluster_ip and cluster_ip != "None" else []
        port_entry: dict[str, Any] = {
            "port": port,
            "targetPort": target_port if target_port is not None else port,
        }
        if port_name is not None:
            port_entry["name"] = port_name
        spec["ports"] = [port_entry]
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": name, "namespace": namespace},
        "spec": spec,
    }


def _make_endpoints(
    namespace: str,
    name: str,
    *,
    addresses: list[dict[str, Any]] | None = None,
    not_ready_addresses: list[dict[str, Any]] | None = None,
    ports: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    subset: dict[str, Any] = {}
    if addresses:
        subset["addresses"] = list(addresses)
    if not_ready_addresses:
        subset["notReadyAddresses"] = list(not_ready_addresses)
    if ports is not None:
        subset["ports"] = list(ports)
    return {
        "apiVersion": "v1",
        "kind": "Endpoints",
        "metadata": {"name": name, "namespace": namespace},
        "subsets": [subset] if subset else [],
    }


def _make_endpoint_slice(
    namespace: str,
    name: str,
    service_name: str,
    *,
    endpoints: list[dict[str, Any]] | None = None,
    ports: list[dict[str, Any]] | None = None,
    address_type: str = "IPv4",
) -> dict[str, Any]:
    return {
        "apiVersion": "discovery.k8s.io/v1",
        "kind": "EndpointSlice",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {"kubernetes.io/service-name": service_name},
        },
        "addressType": address_type,
        "endpoints": list(endpoints or []),
        "ports": list(ports or []),
    }


def _make_secret(
    namespace: str,
    name: str,
    data: dict[str, str],
    *,
    resource_version: str = "100",
    annotations: dict[str, str] | None = None,
    creation_timestamp: str | None = None,
    managed_fields: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "name": name,
        "namespace": namespace,
        "resourceVersion": resource_version,
    }
    if annotations:
        meta["annotations"] = dict(annotations)
    if creation_timestamp is not None:
        meta["creationTimestamp"] = creation_timestamp
    if managed_fields is not None:
        meta["managedFields"] = [dict(entry) for entry in managed_fields]
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": meta,
        "data": {k: _b64(v) for k, v in data.items()},
    }


def _default_secrets_bundle(
    namespace: str,
    *,
    db_url: str = "postgresql+asyncpg://u:p@prod-db:5432/research",
    migrator_db_url: str | None = None,
    redis_url: str = "redis://:pass@prod-redis:6379/0",
    secret_key: str = "s" * 32,
    hmac_key: str = "h" * 32,
    prev_keys: str = "[]",
    omit_keys: set[str] | None = None,
    resource_version: str = "100",
    sync_marker: str = "prior-sync-token",
    creation_timestamp: str | None = None,
    managed_fields: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    app_data = {
        "DATABASE_URL": db_url,
        "REDIS_URL": redis_url,
        "SECRET_KEY": secret_key,
        "TOOL_BOUNDARY_REPLAY_HMAC_KEY": hmac_key,
        "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS": prev_keys,
    }
    mig_data = {
        "MIGRATION_DATABASE_URL": migrator_db_url
        if migrator_db_url is not None
        else db_url,
    }
    for key in omit_keys or set():
        app_data.pop(key, None)
        mig_data.pop(key, None)
    ann = (
        {"cerebro.research-platform.io/sync-token": sync_marker}
        if sync_marker
        else None
    )
    return [
        _make_secret(
            namespace,
            "research-platform-secrets",
            app_data,
            resource_version=resource_version,
            annotations=ann,
            creation_timestamp=creation_timestamp,
            managed_fields=managed_fields,
        ),
        _make_secret(
            namespace,
            "research-platform-migration-secrets",
            mig_data,
            resource_version=resource_version,
            annotations=ann,
            creation_timestamp=creation_timestamp,
            managed_fields=managed_fields,
        ),
        _make_secret(
            namespace,
            "research-platform-jwt-keys",
            {"jwt_private.pem": "PRIVATE", "jwt_public.pem": "PUBLIC"},
            resource_version=resource_version,
            annotations=ann,
            creation_timestamp=creation_timestamp,
            managed_fields=managed_fields,
        ),
        _make_secret(
            namespace,
            "research-platform-metrics-token",
            {"token": "metrics-token-value"},
            resource_version=resource_version,
            annotations=ann,
            creation_timestamp=creation_timestamp,
            managed_fields=managed_fields,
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
            "research-platform-migration-secrets",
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
                "job": "jobs",
                "jobs": "jobs",
                "ingress": "ingresses",
                "ingresses": "ingresses",
                "ing": "ingresses",
                "service": "services",
                "services": "services",
                "svc": "services",
                "endpoint": "endpoints",
                "endpoints": "endpoints",
                "ep": "endpoints",
                "endpointslice": "endpointslices",
                "endpointslices": "endpointslices",
                "configmap": "configmaps",
                "configmaps": "configmaps",
                "cm": "configmaps",
            }}
            return mapping.get(raw.lower(), raw.lower())


        def parse_flags(args):
            ns = None
            all_ns = False
            output = None
            label = None
            file_arg = None
            ignore_not_found = False
            show_managed_fields = False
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
                elif a == "--show-managed-fields":
                    show_managed_fields = True
                    i += 1
                elif a.startswith("--show-managed-fields="):
                    show_managed_fields = a.split("=", 1)[1].lower() == "true"
                    i += 1
                elif a.startswith("--"):
                    if "=" not in a and i + 1 < len(args) and a in ("--for", "--timeout", "--replicas"):
                        i += 2
                    else:
                        i += 1
                else:
                    pos.append(a)
                    i += 1
            return pos, ns, all_ns, output, label, file_arg, ignore_not_found, show_managed_fields


        def strip_managed_fields(obj, keep):
            if keep or not isinstance(obj, dict):
                return obj
            meta = obj.get("metadata")
            if isinstance(meta, dict) and "managedFields" in meta:
                cleaned = dict(obj)
                cleaned_meta = dict(meta)
                cleaned_meta.pop("managedFields", None)
                cleaned["metadata"] = cleaned_meta
                return cleaned
            return obj


        def main():
            argv = sys.argv[1:]
            st = load_state()
            cmd = argv[0] if argv else ""
            pos, ns, all_ns, output, label, file_arg, ignore_not_found, show_managed_fields = parse_flags(argv[1:])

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
                applied_template_annotations = {{
                    f"{{d.get('kind')}}/{{(d.get('metadata') or {{}}).get('name')}}": (
                        ((d.get("spec") or {{}}).get("template") or {{}})
                        .get("metadata", {{}})
                        .get("annotations", {{}})
                    )
                    for d in docs
                    if d.get("kind") in ("Deployment", "Job")
                }}
                record({{
                    **log_entry,
                    "file": file_arg,
                    "kinds": kinds,
                    "template_annotations": applied_template_annotations,
                }})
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
                            prev_gen = prev["metadata"].get("generation", 1)
                            spec_changed = prev.get("spec") != doc.get("spec")
                            bump = st.get("bump_generation_on_apply", False) or spec_changed
                            merged["metadata"]["generation"] = (
                                prev_gen + 1 if bump else prev_gen
                            )
                            merged["status"] = prev.get("status", {{}})
                            if "annotations" in prev["metadata"]:
                                merged["metadata"].setdefault("annotations", dict(prev["metadata"]["annotations"]))
                        else:
                            merged["metadata"]["generation"] = 1
                            merged["status"] = {{
                                "syncedResourceVersion": "",
                                "refreshTime": "",
                                "conditions": [],
                            }}
                        existing.append(merged)
                        st["externalsecrets"] = existing
                    elif kind == "Job":
                        job_ns = doc["metadata"].get("namespace") or ns
                        job_name = doc["metadata"]["name"]
                        existing_jobs = [
                            j for j in st.setdefault("jobs", [])
                            if not (j["metadata"]["name"] == job_name and j["metadata"].get("namespace") == job_ns)
                        ]
                        job_obj = dict(doc)
                        job_obj["metadata"] = dict(doc["metadata"])
                        job_obj["metadata"]["namespace"] = job_ns
                        job_behavior = st.get("job_behavior", "complete")
                        if job_behavior == "complete":
                            job_obj["status"] = {{"succeeded": 1, "active": 0, "failed": 0}}
                            if st.get("create_completed_migration_pod", False):
                                st.setdefault("pods", []).append(
                                    {{
                                        "apiVersion": "v1",
                                        "kind": "Pod",
                                        "metadata": {{
                                            "name": f"{{job_name}}-done-pod",
                                            "namespace": job_ns,
                                            "labels": {{
                                                "app": "research-db-migrate",
                                                "job-name": job_name,
                                            }},
                                            "creationTimestamp": "2026-12-03T12:01:00Z",
                                        }},
                                        "status": {{
                                            "phase": "Succeeded",
                                            "containerStatuses": [
                                                {{"state": {{"terminated": {{"exitCode": 0}}}}}}
                                            ],
                                        }},
                                    }}
                                )
                        elif job_behavior == "fail":
                            job_obj["status"] = {{"succeeded": 0, "active": 0, "failed": 1}}
                        elif job_behavior == "active":
                            job_obj["status"] = {{"succeeded": 0, "active": 1, "failed": 0}}
                        existing_jobs.append(job_obj)
                        st["jobs"] = existing_jobs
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
                        gen = es["metadata"].get("generation", 1)
                        tpl_ann = (
                            ((es.get("spec") or {{}}).get("target") or {{}})
                            .get("template", {{}})
                            .get("metadata", {{}})
                            .get("annotations", {{}})
                        )
                        sync_tok = tpl_ann.get("cerebro.research-platform.io/sync-token", v)
                        def _update_target_secret(update_ann=True, bump_rv=True):
                            for sec in st.get("secrets", []):
                                if sec["metadata"]["name"] == name and sec["metadata"].get("namespace") == ns:
                                    if update_ann:
                                        sec["metadata"].setdefault("annotations", {{}})[
                                            "cerebro.research-platform.io/sync-token"
                                        ] = sync_tok
                                    if bump_rv:
                                        cur_rv = str(sec["metadata"].get("resourceVersion", "100"))
                                        sec["metadata"]["resourceVersion"] = (
                                            str(int(cur_rv) + 1) if cur_rv.isdigit() else cur_rv + "-new"
                                        )
                        if behavior == "advance":
                            es.setdefault("status", {{}})["refreshTime"] = st.get(
                                "refreshed_time", "2026-12-03T12:00:00Z"
                            )
                            es["status"].pop("observedGeneration", None)
                            es["status"]["syncedResourceVersion"] = f"{{gen}}-synced-{{v[-8:]}}"
                            es["status"]["conditions"] = [
                                {{
                                    "type": "Ready",
                                    "status": "True",
                                    "reason": "SecretSynced",
                                }}
                            ]
                            _update_target_secret(update_ann=True, bump_rv=True)
                        elif behavior == "stale_synced_resource_version":
                            es.setdefault("status", {{}})["refreshTime"] = st.get(
                                "refreshed_time", "2026-12-03T12:00:00Z"
                            )
                            es["status"].pop("observedGeneration", None)
                            es["status"]["syncedResourceVersion"] = f"{{max(1, gen - 1)}}-stalehash"
                            es["status"]["conditions"] = [
                                {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                            ]
                            _update_target_secret(update_ann=True, bump_rv=True)
                        elif behavior == "missing_synced_resource_version":
                            es.setdefault("status", {{}})["refreshTime"] = st.get(
                                "refreshed_time", "2026-12-03T12:00:00Z"
                            )
                            es["status"].pop("observedGeneration", None)
                            es["status"].pop("syncedResourceVersion", None)
                            es["status"]["conditions"] = [
                                {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                            ]
                            _update_target_secret(update_ann=True, bump_rv=True)
                        elif behavior == "stale_target_secret_annotation":
                            es.setdefault("status", {{}})["refreshTime"] = st.get(
                                "refreshed_time", "2026-12-03T12:00:00Z"
                            )
                            es["status"].pop("observedGeneration", None)
                            es["status"]["syncedResourceVersion"] = f"{{gen}}-synced-{{v[-8:]}}"
                            es["status"]["conditions"] = [
                                {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                            ]
                            _update_target_secret(update_ann=False, bump_rv=True)
                        elif behavior == "stale_target_secret_rv":
                            es.setdefault("status", {{}})["refreshTime"] = st.get(
                                "refreshed_time", "2026-12-03T12:00:00Z"
                            )
                            es["status"].pop("observedGeneration", None)
                            es["status"]["syncedResourceVersion"] = f"{{gen}}-synced-{{v[-8:]}}"
                            es["status"]["conditions"] = [
                                {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                            ]
                            _update_target_secret(update_ann=True, bump_rv=False)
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

                items = [strip_managed_fields(item, show_managed_fields) for item in st.get(kind_key, [])]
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
                        if (
                            kind_key == "secrets"
                            and name == "research-platform-metrics-token"
                            and not show_managed_fields
                            and not ignore_not_found
                            and st.get("inject_after_secret_sync_complete")
                        ):
                            post_sync = st["inject_after_secret_sync_complete"]
                            if post_sync.get("pods"):
                                st.setdefault("pods", []).extend(post_sync["pods"])
                            if post_sync.get("hpas"):
                                st.setdefault("hpas", []).extend(post_sync["hpas"])
                            if post_sync.get("deployments"):
                                st.setdefault("deployments", []).extend(post_sync["deployments"])
                            if post_sync.get("secrets"):
                                st["secrets"] = post_sync["secrets"]
                            if post_sync.get("bump_secret_rv"):
                                for sec in st.get("secrets", []):
                                    if sec["metadata"]["name"] == post_sync["bump_secret_rv"] and sec["metadata"].get("namespace") == ns:
                                        sec["metadata"]["resourceVersion"] = str(sec["metadata"].get("resourceVersion", "100")) + "-drifted"
                            st["inject_after_secret_sync_complete"] = None
                            save_state(st)
                    elif output == "jsonpath={{.spec.replicas}}":
                        val = matched[0].get("spec", {{}}).get("replicas")
                        if val is not None:
                            sys.stdout.write(str(val))
                    elif output == "jsonpath={{.status.loadBalancer.ingress[0].ip}}":
                        ing_list = (matched[0].get("status") or {{}}).get("loadBalancer", {{}}).get("ingress") or []
                        if ing_list and ing_list[0].get("ip"):
                            sys.stdout.write(str(ing_list[0]["ip"]))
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
                elif any(a == "--for=condition=complete" for a in argv):
                    if st.get("job_behavior", "complete") != "complete":
                        sys.stderr.write("error: timed out waiting for the condition on jobs/research-db-migrate\\n")
                        sys.exit(1)
                    post_mig = st.get("inject_after_migration_wait")
                    if post_mig:
                        if post_mig.get("pods"):
                            st.setdefault("pods", []).extend(post_mig["pods"])
                        if post_mig.get("hpas"):
                            st.setdefault("hpas", []).extend(post_mig["hpas"])
                        if post_mig.get("deployments"):
                            st["deployments"] = post_mig["deployments"]
                        if post_mig.get("secrets"):
                            st["secrets"] = post_mig["secrets"]
                        if post_mig.get("bump_secret_rv"):
                            for sec in st.get("secrets", []):
                                if sec["metadata"]["name"] == post_mig["bump_secret_rv"] and sec["metadata"].get("namespace") == ns:
                                    sec["metadata"]["resourceVersion"] = str(sec["metadata"].get("resourceVersion", "100")) + "-drifted"
                        if post_mig.get("mutate_secret_data"):
                            for sec_name, overrides in post_mig["mutate_secret_data"].items():
                                for sec in st.get("secrets", []):
                                    if sec["metadata"]["name"] == sec_name and sec["metadata"].get("namespace") == ns:
                                        sec.setdefault("data", {{}}).update(overrides)
                        st["inject_after_migration_wait"] = None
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
    with contextlib.ExitStack() as stack:
        default_api_url = extra_env.get("GITHUB_API_URL")
        if default_api_url is None:
            default_api_url = stack.enter_context(
                _github_actions_mock(
                    {"in_progress": [{"id": 99999, "status": "in_progress"}]}
                )
            )
        env = {
            "PATH": f"{bin_dir}:{venv_bin}:{os.environ.get('PATH', '')}",
            "HOME": str(tmp_path),
            "GITHUB_OUTPUT": str(gh_out),
            "GITHUB_RUN_ID": "99999",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_REPOSITORY": "acme/cerebro",
            "GITHUB_API_URL": default_api_url,
            "GH_TOKEN": "test-gh-token",
            "LEGACY_GCP_SA_KEY_PRESENT": "false",
            "FENCED_DEPLOY_KEY_PRESENT": "true",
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

    # Reconciled contract (Astra HIGH 3): Deployment/research-api runs as cerebro_app with
    # SKIP_MIGRATIONS=1 while Job/research-db-migrate runs migrations as cerebro_migrator.
    # Therefore, a fenced live Deployment/research-api with SKIP_MIGRATIONS=1 MUST PASS the gate,
    # while rendered manifests without SKIP_MIGRATIONS=1 on Deployment/research-api MUST be rejected.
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
        "jobs": [],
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
    assert proc.returncode == 0, (
        "Gate must accept fenced Deployment/research-api carrying SKIP_MIGRATIONS=1 "
        f"(migrations run in Job/research-db-migrate).\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )

    update_step = _step_by_name(cd, "deploy-production", "Update Kubernetes manifests")
    assert 'api_env.get("SKIP_MIGRATIONS") != "1"' in update_step["run"]
    assert "research-db-migrate" in update_step["run"]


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

    # 7. Production is PROVEN isolated (distinct secretStore/remoteRef, verified K8s Services,
    #    distinct DB & Redis identities, AND running pod matches current Secret generation) -> PASSES!
    prod_pod_gen_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "100",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    prod_isolated_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=prod_pod_gen_ann,
    )
    prod_isolated_dep["spec"]["template"]["spec"]["containers"] = (
        _valid_api_containers()
    )
    proven_isolated_state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_isolated_dep,
        ],
        "pods": [
            _make_pod(
                "production",
                "research-api-prod-1",
                annotations=prod_pod_gen_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_api_containers(),
            )
        ],
        "hpas": [_make_hpa("production")],
        "services": [
            _make_service(
                "staging",
                "staging-db",
                selector={"app": "staging-postgres"},
                port=5432,
                cluster_ip="10.96.1.10",
            ),
            _make_service(
                "staging",
                "staging-redis",
                selector={"app": "staging-redis"},
                port=6379,
                cluster_ip="10.96.1.11",
            ),
            _make_service(
                "production",
                "prod-db",
                selector={"app": "prod-postgres"},
                port=5432,
                cluster_ip="10.96.2.10",
            ),
            _make_service(
                "production",
                "prod-redis",
                selector={"app": "prod-redis"},
                port=6379,
                cluster_ip="10.96.2.11",
            ),
        ],
        "endpoints": [
            _make_endpoints(
                "staging",
                "staging-db",
                addresses=[
                    {
                        "ip": "10.244.1.10",
                        "targetRef": {
                            "kind": "Pod",
                            "namespace": "staging",
                            "name": "staging-postgres-0",
                        },
                    }
                ],
                ports=[{"port": 5432, "protocol": "TCP"}],
            ),
            _make_endpoints(
                "staging",
                "staging-redis",
                addresses=[
                    {
                        "ip": "10.244.1.11",
                        "targetRef": {
                            "kind": "Pod",
                            "namespace": "staging",
                            "name": "staging-redis-0",
                        },
                    }
                ],
                ports=[{"port": 6379, "protocol": "TCP"}],
            ),
            _make_endpoints(
                "production",
                "prod-db",
                addresses=[
                    {
                        "ip": "10.244.2.10",
                        "targetRef": {
                            "kind": "Pod",
                            "namespace": "production",
                            "name": "prod-postgres-0",
                        },
                    }
                ],
                ports=[{"port": 5432, "protocol": "TCP"}],
            ),
            _make_endpoints(
                "production",
                "prod-redis",
                addresses=[
                    {
                        "ip": "10.244.2.11",
                        "targetRef": {
                            "kind": "Pod",
                            "namespace": "production",
                            "name": "prod-redis-0",
                        },
                    }
                ],
                ports=[{"port": 6379, "protocol": "TCP"}],
            ),
        ],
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
    """Rollback must check out before Google auth, never swallow forbidden kubectl reads, and scale to 0 + delete HPA + wait for pods."""
    cd = _load_cd()
    rollback_steps = cd["jobs"]["rollback"]["steps"]
    checkout_indices = [
        i
        for i, step in enumerate(rollback_steps)
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    auth_indices = [
        i
        for i, step in enumerate(rollback_steps)
        if str(step.get("uses", "")).startswith("google-github-actions/auth@")
    ]
    assert checkout_indices, (
        "rollback job must run actions/checkout before google-github-actions/auth"
    )
    assert auth_indices, "rollback job must authenticate to Google Cloud"
    assert checkout_indices[0] < auth_indices[0], (
        f"rollback must check out before Google auth "
        f"(checkout={checkout_indices}, auth={auth_indices})"
    )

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
    assert len(annotate_indices) >= 4, (
        f"{job_name} must force-sync all 4 ExternalSecrets"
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


def _write_operator_es_stub_kubectl(
    tmp_path: Path,
    state: dict[str, Any],
) -> tuple[Path, Path]:
    """Create a minimal stateful kubectl stub supporting get/patch and delayed reconciliation."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    state_file = tmp_path / "state.json"
    log_file = tmp_path / "calls.jsonl"
    state_file.write_text(json.dumps(state), encoding="utf-8")
    log_file.write_text("", encoding="utf-8")

    stub_script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import sys
        from pathlib import Path

        STATE_FILE = Path({str(state_file)!r})
        LOG_FILE = Path({str(log_file)!r})


        def deep_merge(dst, src):
            for k, v in src.items():
                if isinstance(v, dict) and isinstance(dst.get(k), dict):
                    deep_merge(dst[k], v)
                else:
                    dst[k] = v


        def parse_args(argv):
            ns = None
            output = None
            patch_data = None
            ignore_not_found = False
            pos = []
            i = 0
            while i < len(argv):
                a = argv[i]
                if a in ("-n", "--namespace"):
                    ns = argv[i + 1]
                    i += 2
                elif a in ("-o", "--output"):
                    output = argv[i + 1]
                    i += 2
                elif a.startswith("-o="):
                    output = a.split("=", 1)[1]
                    i += 1
                elif a in ("-p", "--patch"):
                    patch_data = argv[i + 1]
                    i += 2
                elif a.startswith("-p="):
                    patch_data = a.split("=", 1)[1]
                    i += 1
                elif a == "--ignore-not-found":
                    ignore_not_found = True
                    i += 1
                elif a.startswith("--type="):
                    i += 1
                elif a == "--type":
                    i += 2
                else:
                    pos.append(a)
                    i += 1
            return pos, ns, output, patch_data, ignore_not_found


        def reconcile_if_ready(st, name):
            if name not in st.get("patched", {{}}):
                return
            if name in st.get("reconciled", []):
                return
            polls = st.setdefault("post_patch_polls", {{}})
            polls[name] = polls.get(name, 0) + 1
            delay = st.get("delay_polls", {{}}).get(name, 0)
            if polls[name] <= delay:
                return

            mode = st.get("reconcile_mode", {{}}).get(name, "advance")
            es = st["es"][name]
            sec = st["secrets"].get(name)
            gen = es["metadata"]["generation"]
            token = st["patched"][name]
            refreshed = st.get("refreshed_time", "2026-12-24T01:35:00Z")

            def bump_secret(update_token=True, bump_rv=True):
                if sec is None:
                    return
                if update_token:
                    sec["metadata"].setdefault("annotations", {{}})[
                        "cerebro.research-platform.io/sync-token"
                    ] = token
                if bump_rv:
                    rv = str(sec["metadata"].get("resourceVersion", "100"))
                    sec["metadata"]["resourceVersion"] = (
                        str(int(rv) + 1) if rv.isdigit() else f"{{rv}}-new"
                    )

            if mode == "advance":
                es["status"]["syncedResourceVersion"] = f"{{gen}}-synced-{{token[-8:]}}"
                es["status"]["refreshTime"] = refreshed
                es["status"]["conditions"] = [
                    {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                ]
                bump_secret(update_token=True, bump_rv=True)
            elif mode == "ready_false":
                es["status"]["syncedResourceVersion"] = f"{{gen}}-synced-{{token[-8:]}}"
                es["status"]["refreshTime"] = refreshed
                es["status"]["conditions"] = [
                    {{"type": "Ready", "status": "False", "reason": "SecretSyncedError"}}
                ]
                bump_secret(update_token=True, bump_rv=True)
            elif mode == "unchanged_srv":
                es["status"]["refreshTime"] = refreshed
                es["status"]["conditions"] = [
                    {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                ]
                bump_secret(update_token=True, bump_rv=True)
            elif mode == "stale_srv_gen":
                es["status"]["syncedResourceVersion"] = f"{{max(1, gen - 1)}}-stalehash"
                es["status"]["refreshTime"] = refreshed
                es["status"]["conditions"] = [
                    {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                ]
                bump_secret(update_token=True, bump_rv=True)
            elif mode == "stale_refresh_time":
                es["status"]["syncedResourceVersion"] = f"{{gen}}-synced-{{token[-8:]}}"
                es["status"]["conditions"] = [
                    {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                ]
                bump_secret(update_token=True, bump_rv=True)
            elif mode == "unchanged_secret_rv":
                es["status"]["syncedResourceVersion"] = f"{{gen}}-synced-{{token[-8:]}}"
                es["status"]["refreshTime"] = refreshed
                es["status"]["conditions"] = [
                    {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                ]
                bump_secret(update_token=True, bump_rv=False)
            elif mode == "stale_secret_token":
                es["status"]["syncedResourceVersion"] = f"{{gen}}-synced-{{token[-8:]}}"
                es["status"]["refreshTime"] = refreshed
                es["status"]["conditions"] = [
                    {{"type": "Ready", "status": "True", "reason": "SecretSynced"}}
                ]
                bump_secret(update_token=False, bump_rv=True)

            st.setdefault("reconciled", []).append(name)


        def main():
            argv = sys.argv[1:]
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            cmd = argv[0] if argv else ""
            pos, ns, output, patch_data, ignore_not_found = parse_args(argv[1:])
            with LOG_FILE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({{"cmd": cmd, "pos": pos, "ns": ns}}) + "\\n")

            if cmd == "patch":
                raw = pos[0]
                kind, name = raw.split("/", 1) if "/" in raw else (raw, pos[1])
                if kind.lower() not in ("externalsecret", "externalsecrets"):
                    sys.stderr.write(f"unsupported patch kind: {{kind}}\\n")
                    sys.exit(1)
                if name in st.get("fail_patch", []):
                    sys.stderr.write(
                        f'Error from server (Forbidden): externalsecrets.external-secrets.io "{{name}}" is forbidden\\n'
                    )
                    sys.exit(1)
                es = st["es"][name]
                patch_obj = json.loads(patch_data or "{{}}")
                prev_spec = json.dumps(es.get("spec"), sort_keys=True)
                deep_merge(es, patch_obj)
                if json.dumps(es.get("spec"), sort_keys=True) != prev_spec:
                    es["metadata"]["generation"] = es["metadata"].get("generation", 1) + 1
                token = (
                    (es.get("metadata") or {{}}).get("annotations") or {{}}
                ).get("force-sync", "")
                st.setdefault("patched", {{}})[name] = token
                if st.get("delay_polls", {{}}).get(name, 0) == 0:
                    reconcile_if_ready(st, name)
                STATE_FILE.write_text(json.dumps(st), encoding="utf-8")
                if output == "json":
                    sys.stdout.write(json.dumps(es))
                else:
                    sys.stdout.write(f"externalsecret.external-secrets.io/{{name}} patched\\n")
                sys.exit(0)

            if cmd == "get":
                if not pos:
                    sys.exit(1)
                if len(pos) >= 2 and "/" in pos[0] and "/" in pos[1]:
                    for item in pos:
                        _, name = item.split("/", 1)
                        reconcile_if_ready(st, name)
                    STATE_FILE.write_text(json.dumps(st), encoding="utf-8")
                    if output == "json":
                        items = [st["es"][p.split("/", 1)[1]] for p in pos]
                        sys.stdout.write(json.dumps({{"items": items}}))
                    else:
                        for item in pos:
                            _, name = item.split("/", 1)
                            es = st["es"][name]
                            cond = (es.get("status") or {{}}).get("conditions", [{{}}])[0]
                            sys.stdout.write(
                                f"{{name}} gen={{es['metadata'].get('generation')}} "
                                f"syncedRV={{(es.get('status') or {{}}).get('syncedResourceVersion', '')}} "
                                f"refresh={{(es.get('status') or {{}}).get('refreshTime', '')}} "
                                f"ready={{cond.get('status', '')}}/{{cond.get('reason', '')}}\\n"
                            )
                    sys.exit(0)

                raw = pos[0]
                kind, name = raw.split("/", 1) if "/" in raw else (raw, pos[1] if len(pos) > 1 else None)
                kind_l = kind.lower()
                if kind_l in ("externalsecret", "externalsecrets"):
                    if name not in st["es"]:
                        if ignore_not_found:
                            sys.exit(0)
                        sys.stderr.write(f'Error from server (NotFound): externalsecret "{{name}}" not found\\n')
                        sys.exit(1)
                    reconcile_if_ready(st, name)
                    STATE_FILE.write_text(json.dumps(st), encoding="utf-8")
                    sys.stdout.write(json.dumps(st["es"][name]))
                    sys.exit(0)
                if kind_l in ("secret", "secrets"):
                    if name not in st["secrets"] or st["secrets"][name] is None:
                        if ignore_not_found:
                            sys.exit(0)
                        sys.stderr.write(f'Error from server (NotFound): secret "{{name}}" not found\\n')
                        sys.exit(1)
                    sys.stdout.write(json.dumps(st["secrets"][name]))
                    sys.exit(0)

            sys.stderr.write(f"unsupported kubectl invocation: {{argv}}\\n")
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
    return bin_dir, log_file


def test_deployment_guide_externalsecret_command_and_walkthroughs_match_eso_v1beta1_gate(
    tmp_path: Path,
) -> None:
    """Operator command and staging/production walkthroughs must enforce ESO v1beta1 + target Secret freshness for both app and migration ExternalSecrets."""
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    assert "observedGeneration" not in guide, (
        "ESO v1beta1 does not expose observedGeneration; guide must reference status.syncedResourceVersion instead"
    )

    es_blocks = [
        textwrap.dedent(block).strip()
        for block in re.findall(r"```bash\n(.*?)\n\s*```", guide, re.DOTALL)
        if "force-sync" in block and "research-platform-secrets" in block
    ]
    assert len(es_blocks) == 1, (
        f"Expected 1 ExternalSecret operator bash block, found {len(es_blocks)}"
    )
    op_cmd = es_blocks[0]
    for token_str in (
        "syncedResourceVersion",
        "refreshTime",
        "cerebro.research-platform.io/sync-token",
        "resourceVersion",
        "research-platform-migration-secrets",
        "MIGRATION_DATABASE_URL",
    ):
        assert token_str in op_cmd, (
            f"Operator bash block missing required check/reference {token_str!r}"
        )

    canary_hmac = "CANARY_GUIDE_HMAC_VALUE_1234567890"
    canary_prev = '["CANARY_GUIDE_PREV_VALUE_1234567890"]'
    canary_mig_url = (
        "postgresql+asyncpg://cerebro_migrator:CANARY_MIG_PW_9876@db:5432/cerebro"
    )
    canary_db_url = (
        "postgresql+asyncpg://cerebro_app:CANARY_APP_PW_5432@db:5432/cerebro"
    )
    canary_secret_key = "CANARY_SECRET_KEY_VALUE_32_CHARS_MINIMUM"
    canary_redis_url = "redis://:CANARY_REDIS_PW_1111@redis:6379/0"

    def _base_state(
        *,
        fail_patch: list[str] | None = None,
        reconcile_mode: dict[str, str] | None = None,
        delay_polls: dict[str, int] | None = None,
        app_omit_keys: set[str] | None = None,
        mig_omit_keys: set[str] | None = None,
        mig_ready_status: str = "True",
        mig_ready_reason: str = "SecretSynced",
    ) -> dict[str, Any]:
        app_data = {
            "DATABASE_URL": canary_db_url,
            "REDIS_URL": canary_redis_url,
            "SECRET_KEY": canary_secret_key,
            "TOOL_BOUNDARY_REPLAY_HMAC_KEY": canary_hmac,
            "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS": canary_prev,
        }
        for key in app_omit_keys or set():
            app_data.pop(key, None)
        mig_data = {"MIGRATION_DATABASE_URL": canary_mig_url}
        for key in mig_omit_keys or set():
            mig_data.pop(key, None)
        return {
            "fail_patch": list(fail_patch or []),
            "reconcile_mode": dict(
                reconcile_mode
                or {
                    "research-platform-secrets": "advance",
                    "research-platform-migration-secrets": "advance",
                }
            ),
            "delay_polls": dict(delay_polls or {}),
            "refreshed_time": "2026-12-24T01:35:00Z",
            "es": {
                "research-platform-secrets": _make_external_secret(
                    "research-platform-secrets",
                    "production",
                    generation=4,
                    synced_resource_version="4-priorapp",
                    refresh_time="2026-12-24T01:29:00Z",
                    sync_marker="stale-token",
                ),
                "research-platform-migration-secrets": _make_external_secret(
                    "research-platform-migration-secrets",
                    "production",
                    generation=4,
                    synced_resource_version="4-priormig",
                    refresh_time="2026-12-24T01:29:00Z",
                    ready_status=mig_ready_status,
                    ready_reason=mig_ready_reason,
                    sync_marker="stale-token",
                ),
            },
            "secrets": {
                "research-platform-secrets": _make_secret(
                    "production",
                    "research-platform-secrets",
                    app_data,
                    resource_version="4241",
                    annotations={
                        "cerebro.research-platform.io/sync-token": "stale-token"
                    },
                ),
                "research-platform-migration-secrets": _make_secret(
                    "production",
                    "research-platform-migration-secrets",
                    mig_data,
                    resource_version="5251",
                    annotations={
                        "cerebro.research-platform.io/sync-token": "stale-token"
                    },
                ),
            },
        }

    def _run_op_cmd(
        case_name: str,
        state: dict[str, Any],
        *,
        timeout_s: str = "0.4",
    ) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
        case_dir = tmp_path / case_name
        bin_dir, log_file = _write_operator_es_stub_kubectl(case_dir, state)
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
            "SYNC_TIMEOUT_SECONDS": timeout_s,
            "SYNC_POLL_INTERVAL": "0.05",
        }
        proc = subprocess.run(
            ["bash", "-c", op_cmd.replace("<namespace>", "production")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        calls = [
            json.loads(line)
            for line in log_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return proc, calls

    # 1. Happy path: both app and migration ExternalSecrets reconcile cleanly without leaking secret values.
    ok_proc, ok_calls = _run_op_cmd("happy", _base_state(), timeout_s="5")
    assert ok_proc.returncode == 0, (
        f"Expected happy path to succeed:\n{ok_proc.stdout}\n{ok_proc.stderr}"
    )
    combined_out = ok_proc.stdout + ok_proc.stderr
    for secret_val in (
        canary_hmac,
        canary_prev,
        canary_mig_url,
        canary_db_url,
        canary_secret_key,
        canary_redis_url,
    ):
        assert secret_val not in combined_out
        assert _b64(secret_val) not in combined_out
    assert "Synced Secret research-platform-secrets" in ok_proc.stdout
    assert "Synced Secret research-platform-migration-secrets" in ok_proc.stdout
    patched_targets = [c["pos"][0] for c in ok_calls if c["cmd"] == "patch"]
    assert "externalsecret/research-platform-secrets" in patched_targets
    assert "externalsecret/research-platform-migration-secrets" in patched_targets

    # 2. Failed patch on migration ExternalSecret + Ready=False (Astra repro): must exit non-zero and never claim Synced Secret.
    forbidden_proc, _ = _run_op_cmd(
        "forbidden-migration-patch",
        _base_state(
            fail_patch=["research-platform-migration-secrets"],
            mig_ready_status="False",
            mig_ready_reason="SecretSyncedError",
        ),
    )
    assert forbidden_proc.returncode != 0, (
        f"Forbidden migration ExternalSecret patch must fail closed:\n{forbidden_proc.stdout}\n{forbidden_proc.stderr}"
    )
    assert "Synced Secret" not in forbidden_proc.stdout

    # 3. Migration ExternalSecret reports Ready=False after patch succeeds -> must fail closed on timeout.
    ready_false_proc, _ = _run_op_cmd(
        "migration-ready-false",
        _base_state(
            reconcile_mode={
                "research-platform-secrets": "advance",
                "research-platform-migration-secrets": "ready_false",
            }
        ),
    )
    assert ready_false_proc.returncode != 0, (
        f"Ready=False on migration ExternalSecret must fail closed:\n{ready_false_proc.stdout}\n{ready_false_proc.stderr}"
    )
    assert (
        "Synced Secret research-platform-migration-secrets"
        not in ready_false_proc.stdout
    )
    assert "Ready condition not synced" in ready_false_proc.stderr

    # 4. Delayed reconciliation: first 2 polls stay stale, 3rd poll reconciles both -> must poll and succeed.
    delayed_proc, delayed_calls = _run_op_cmd(
        "delayed-reconciliation",
        _base_state(
            delay_polls={
                "research-platform-secrets": 2,
                "research-platform-migration-secrets": 2,
            }
        ),
        timeout_s="5",
    )
    assert delayed_proc.returncode == 0, (
        f"Delayed reconciliation must wait and succeed once both secrets reconcile:\n"
        f"{delayed_proc.stdout}\n{delayed_proc.stderr}"
    )
    app_es_gets = [
        c
        for c in delayed_calls
        if c["cmd"] == "get"
        and "externalsecret/research-platform-secrets" in " ".join(c["pos"])
    ]
    mig_es_gets = [
        c
        for c in delayed_calls
        if c["cmd"] == "get"
        and "externalsecret/research-platform-migration-secrets" in " ".join(c["pos"])
    ]
    # 1 prior get + at least 3 polling gets (2 stale + 1 reconciled)
    assert len(app_es_gets) >= 4, (
        f"Expected polling retries for app ES, got {len(app_es_gets)}"
    )
    assert len(mig_es_gets) >= 4, (
        f"Expected polling retries for migration ES, got {len(mig_es_gets)}"
    )

    # 5. Stale prior versions / missing keys must all fail closed.
    for case_name, bad_state in (
        (
            "unchanged-srv",
            _base_state(
                reconcile_mode={
                    "research-platform-secrets": "advance",
                    "research-platform-migration-secrets": "unchanged_srv",
                }
            ),
        ),
        (
            "stale-srv-gen",
            _base_state(
                reconcile_mode={
                    "research-platform-secrets": "advance",
                    "research-platform-migration-secrets": "stale_srv_gen",
                }
            ),
        ),
        (
            "stale-refresh-time",
            _base_state(
                reconcile_mode={
                    "research-platform-secrets": "advance",
                    "research-platform-migration-secrets": "stale_refresh_time",
                }
            ),
        ),
        (
            "unchanged-secret-rv",
            _base_state(
                reconcile_mode={
                    "research-platform-secrets": "unchanged_secret_rv",
                    "research-platform-migration-secrets": "advance",
                }
            ),
        ),
        (
            "stale-secret-token",
            _base_state(
                reconcile_mode={
                    "research-platform-secrets": "stale_secret_token",
                    "research-platform-migration-secrets": "advance",
                }
            ),
        ),
        (
            "missing-migration-key",
            _base_state(mig_omit_keys={"MIGRATION_DATABASE_URL"}),
        ),
        (
            "missing-app-hmac-key",
            _base_state(app_omit_keys={"TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS"}),
        ),
    ):
        bad_proc, _ = _run_op_cmd(case_name, bad_state)
        assert bad_proc.returncode != 0, (
            f"Case {case_name} must fail closed:\n{bad_proc.stdout}\n{bad_proc.stderr}"
        )

    staging_line = next(
        (line for line in guide.splitlines() if line.startswith("3. `deploy-staging`")),
        "",
    )
    production_line = next(
        (
            line
            for line in guide.splitlines()
            if line.startswith("4. `deploy-production`")
        ),
        "",
    )
    assert staging_line and production_line, (
        "Expected both staging and production walkthrough entries in deployment guide"
    )
    for env_name, walkthrough in (
        ("deploy-staging", staging_line),
        ("deploy-production", production_line),
    ):
        assert "observedGeneration" not in walkthrough, (
            f"{env_name} walkthrough must not reference observedGeneration"
        )
        for token_str in (
            "status.syncedResourceVersion",
            "status.refreshTime",
            "SecretSynced",
            "cerebro.research-platform.io/sync-token",
            "resourceVersion",
        ):
            assert token_str in walkthrough, (
                f"{env_name} walkthrough missing {token_str!r}"
            )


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


# ---------------------------------------------------------------------------
# Wave 2 (Astra at c877bfde): Helpers for TLS health checks, Actions API, and SQL extraction
# ---------------------------------------------------------------------------


def _make_ingress(
    namespace: str,
    *,
    host: str | None = "api.research-platform.example.com",
    ip: str | None = "127.0.0.1",
) -> dict[str, Any]:
    rules = [{"host": host}] if host is not None else []
    lb_ingress = [{"ip": ip}] if ip is not None else []
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "Ingress",
        "metadata": {"name": "research-platform-ingress", "namespace": namespace},
        "spec": {"rules": rules},
        "status": {"loadBalancer": {"ingress": lb_ingress}},
    }


def _make_job(
    namespace: str,
    *,
    name: str = "research-db-migrate",
    active: int = 0,
    succeeded: int = 0,
    failed: int = 0,
) -> dict[str, Any]:
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {"app": "research-db-migrate"},
        },
        "status": {"active": active, "succeeded": succeeded, "failed": failed},
    }


@contextlib.contextmanager
def _github_actions_mock(
    runs_by_status: dict[str, list[dict[str, Any]]] | None = None,
    *,
    status_code: int = 200,
    expected_auth: str = "Bearer test-gh-token",
) -> Iterator[str]:
    """Run a local HTTP server emulating GitHub Actions workflow runs API."""
    mapping = runs_by_status or {}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            auth = self.headers.get("Authorization", "")
            if auth != expected_auth:
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"message":"Bad credentials"}')
                return
            if status_code != 200:
                self.send_response(status_code)
                self.end_headers()
                self.wfile.write(b'{"message":"error"}')
                return
            from urllib.parse import parse_qs, urlsplit

            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            st = (qs.get("status") or [""])[0]
            runs = list(mapping.get(st, []))
            body = json.dumps({"total_count": len(runs), "workflow_runs": runs}).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextlib.contextmanager
def _tls_health_server(
    tmp_path: Path,
    expected_host: str,
    responses: dict[str, tuple[int, dict[str, str], bytes]],
) -> Iterator[tuple[int, Path, list[dict[str, Any]]]]:
    """Run a real local TLS server verifying SNI + Host header for curl --resolve tests."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    cert_path = tmp_path / "server.crt"
    key_path = tmp_path / "server.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-nodes",
            "-subj",
            f"/CN={expected_host}",
            "-addext",
            f"subjectAltName=DNS:{expected_host}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    requests_seen: list[dict[str, Any]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            raw_host = (self.headers.get("Host") or "").split(":", 1)[0]
            requests_seen.append({"path": self.path, "host": raw_host})
            if raw_host != expected_host:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"unknown host")
                return
            code, hdrs, payload = responses.get(self.path, (404, {}, b"not found"))
            self.send_response(code)
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, _fmt: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, cert_path, requests_seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _extract_guide_sql_blocks() -> tuple[str, str]:
    """Extract the upgrade drain SQL block and rollback drain SQL block from the deployment guide."""
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    blocks = re.findall(r"```sql\n(.*?)```", guide, flags=re.DOTALL)
    upgrade_block = next(
        (
            b
            for b in blocks
            if "FROM agent_runs" in b and "FROM agent_task_attempts" in b
        ),
        "",
    )
    rollback_block = next(
        (
            b
            for b in blocks
            if "LEFT JOIN agent_tool_invocations" in b and "replay_scope_tag" in b
        ),
        "",
    )
    assert upgrade_block, "Could not locate upgrade drain SQL block in guide"
    assert rollback_block, "Could not locate rollback drain SQL block in guide"
    return upgrade_block, rollback_block


def _split_sql_statements(sql_block: str) -> list[str]:
    """Split a PostgreSQL script containing DO $$ ... $$; blocks into individual statements."""
    stmts: list[str] = []
    buf: list[str] = []
    in_dollar = False
    i = 0
    while i < len(sql_block):
        if sql_block[i : i + 2] == "$$":
            in_dollar = not in_dollar
            buf.append("$$")
            i += 2
            continue
        ch = sql_block[i]
        if ch == ";" and not in_dollar:
            candidate = "".join(buf).strip()
            if candidate:
                stmts.append(candidate)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


# ---------------------------------------------------------------------------
# Astra HIGH 1: RLS-hidden active work across tenants in drain/rollback queries
# ---------------------------------------------------------------------------


def test_drain_and_rollback_sql_require_bypassrls_migrator_role() -> None:
    """Drain and rollback SQL in the deployment guide must fail closed for cerebro_app and require cerebro_migrator (BYPASSRLS)."""
    upgrade_sql, rollback_sql = _extract_guide_sql_blocks()
    guide = GUIDE_PATH.read_text(encoding="utf-8")

    assert "cerebro_migrator" in guide
    assert "MIGRATION_DATABASE_URL" in guide
    assert "BYPASSRLS" in guide
    for label, block in (
        ("upgrade drain", upgrade_sql),
        ("rollback drain", rollback_sql),
    ):
        assert "pg_roles" in block, f"{label} SQL must verify pg_roles privileges"
        assert "rolbypassrls" in block, f"{label} SQL must require rolbypassrls"
        assert "row_security = off" in block, (
            f"{label} SQL must set row_security = off so RLS cannot silently hide rows"
        )
        assert "RAISE EXCEPTION" in block, (
            f"{label} SQL must raise an exception if run as cerebro_app"
        )

    cd = _load_cd()
    notify_script = _step_by_name(cd, "rollback", "Notify manual rollback")["with"][
        "script"
    ]
    assert "cerebro_migrator" in notify_script
    assert "BYPASSRLS" in notify_script


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.asyncio
async def test_drain_and_rollback_queries_under_forced_rls_cerebro_app_vs_migrator() -> (
    None
):
    """On gated PostgreSQL with FORCE RLS across 2 tenants, bare queries as cerebro_app hide rows, guarded guide SQL fails closed for cerebro_app/cerebro_maint and sees both tenants as cerebro_migrator, and only cerebro_migrator can run Alembic."""
    import uuid
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from src.core.contracts.capabilities import CapabilityGrant, SensitivityClass
    from src.core.contracts.trust import TrustClassification
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
    from src.models.db.tool_invocation import AgentToolInvocation
    from src.repositories.capability_repository import CapabilityRepository
    from tests.integration.container_lifecycle import managed_postgres_container
    from tests.integration.test_rls_roles import ALEMBIC, _apply_roles, _role_url, _run

    upgrade_sql, rollback_sql = _extract_guide_sql_blocks()
    upgrade_stmts = _split_sql_statements(upgrade_sql)
    rollback_stmts = _split_sql_statements(rollback_sql)

    org_a = uuid.UUID("00000000-0000-0000-0000-0000000000a1")
    org_b = uuid.UUID("00000000-0000-0000-0000-0000000000b2")

    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(5432)
        admin_url = (
            f"postgresql://{container.username}:{container.password}"
            f"@{host}:{port}/{container.dbname}"
        )
        _apply_roles(admin_url)
        migrator_sync_url = _role_url(admin_url, "cerebro_migrator").replace(
            "+asyncpg", ""
        )
        app_sync_url = _role_url(admin_url, "cerebro_app").replace("+asyncpg", "")
        _run(
            [str(ALEMBIC), "upgrade", "head"],
            admin_url,
            MIGRATION_DATABASE_URL=migrator_sync_url,
        )
        _apply_roles(admin_url)

        # Finding 3 PG proof: cerebro_app cannot touch alembic_version; cerebro_migrator can downgrade/upgrade.
        app_alembic = subprocess.run(
            [str(ALEMBIC), "current"],
            cwd=REPO_ROOT,
            env={
                **os.environ,
                "DATABASE_URL": app_sync_url,
                "MIGRATION_DATABASE_URL": "",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert app_alembic.returncode != 0, (
            "cerebro_app must fail Alembic access to alembic_version"
        )
        _run(
            [str(ALEMBIC), "downgrade", "a1f4c8e2d9b7"],
            app_sync_url,
            MIGRATION_DATABASE_URL=migrator_sync_url,
        )
        _run(
            [str(ALEMBIC), "upgrade", "head"],
            app_sync_url,
            MIGRATION_DATABASE_URL=migrator_sync_url,
        )

        admin_eng = create_async_engine(
            admin_url.replace("postgresql://", "postgresql+asyncpg://")
        )
        app_eng = create_async_engine(_role_url(admin_url, "cerebro_app"))
        maint_eng = create_async_engine(_role_url(admin_url, "cerebro_maint"))
        migrator_eng = create_async_engine(_role_url(admin_url, "cerebro_migrator"))
        try:
            now = datetime.now(UTC)
            async with (
                admin_eng.begin() as conn,
                AsyncSession(bind=conn, expire_on_commit=False) as session,
            ):
                for tag, org in (("a", org_a), ("b", org_b)):
                    run_id = f"run-rls-{tag}"
                    task_id = f"task-rls-{tag}"
                    att_id = f"att-rls-{tag}"
                    session.add(
                        AgentRun(
                            run_id=run_id,
                            tenant_id=str(org),
                            organization_id=org,
                            workflow_definition_id="wf",
                            workflow_definition_version="1",
                            routing_policy_id="rp",
                            routing_policy_version="1",
                            idempotency_key=run_id,
                            requested_by="tester",
                            status="running",
                            created_at=now,
                            updated_at=now,
                        )
                    )
                    await session.flush()
                    session.add(
                        AgentRunTask(
                            task_id=task_id,
                            run_id=run_id,
                            organization_id=org,
                            task_key=f"step-{tag}",
                            task_type="literature_review",
                            objective=f"Verify drain {tag}",
                            idempotency_key=f"task-idem-{tag}",
                            status="running",
                            created_at=now,
                            updated_at=now,
                        )
                    )
                    await session.flush()
                    session.add(
                        AgentTaskAttempt(
                            attempt_id=att_id,
                            task_id=task_id,
                            run_id=run_id,
                            organization_id=org,
                            ordinal=1,
                            idempotency_key=f"att-idem-{tag}",
                            status="running",
                            created_at=now,
                            updated_at=now,
                        )
                    )
                    await session.flush()
                    grant_id = f"grant-rls-{tag}"
                    await CapabilityRepository(session).create_grant(
                        CapabilityGrant(
                            grant_id=grant_id,
                            run_id=run_id,
                            task_id=task_id,
                            capability_scope="literature.read",
                            tool_name="crossref_lookup",
                            tool_versions=("1.0.0",),
                            sensitivity=SensitivityClass.READ_ONLY,
                            max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
                            requires_approval=False,
                            expires_at=now + timedelta(hours=1),
                            issued_at=now,
                        ),
                        organization_id=org,
                    )
                    await session.flush()
                    session.add(
                        AgentToolInvocation(
                            tool_invocation_id=f"inv-pend-{tag}",
                            run_id=run_id,
                            task_id=task_id,
                            attempt_id=att_id,
                            organization_id=org,
                            tool_name="crossref_lookup",
                            tool_version="1.0.0",
                            capability_scope="literature.read",
                            capability_decision_effect="allow",
                            capability_grant_id=grant_id,
                            request_fingerprint="a" * 64,
                            idempotency_key=f"idem-pend-{tag}",
                            status="requested",
                            producer_kind="system",
                            input_trust="user_supplied",
                            input_sha256="1" * 64,
                            input={"doi": f"10.1234/{tag}"},
                            replay_scope_tag="v1:tag-pend",
                            requested_at=now,
                        )
                    )
                    session.add(
                        AgentToolInvocation(
                            tool_invocation_id=f"inv-done-{tag}",
                            run_id=run_id,
                            task_id=task_id,
                            attempt_id=att_id,
                            organization_id=org,
                            tool_name="crossref_lookup",
                            tool_version="1.0.0",
                            capability_scope="literature.read",
                            capability_decision_effect="allow",
                            capability_grant_id=grant_id,
                            request_fingerprint="b" * 64,
                            idempotency_key=f"idem-done-{tag}",
                            status="succeeded",
                            producer_kind="system",
                            input_trust="user_supplied",
                            input_sha256="2" * 64,
                            input={"doi": f"10.1234/{tag}-done"},
                            replay_scope_tag="v1:tag-done",
                            requested_at=now,
                            completed_at=now,
                        )
                    )
                await session.flush()

            # 1. Reproduce the bug: bare queries as cerebro_app silently report 0 (no tenant) or 1 (single tenant).
            async with app_eng.connect() as conn:
                bare_no_tenant = await conn.scalar(
                    text(
                        "SELECT count(*) FROM agent_runs "
                        "WHERE status IN ('created', 'queued', 'running', 'cancelling')"
                    )
                )
                assert bare_no_tenant == 0
            async with app_eng.begin() as conn:
                await conn.execute(
                    text("SELECT set_config('app.current_org_id', :o, true)"),
                    {"o": str(org_a)},
                )
                bare_one_tenant = await conn.scalar(
                    text(
                        "SELECT count(*) FROM agent_runs "
                        "WHERE status IN ('created', 'queued', 'running', 'cancelling')"
                    )
                )
                assert bare_one_tenant == 1

            # 2. Guarded runbook SQL MUST FAIL CLOSED for cerebro_app (with or without tenant) and cerebro_maint.
            async def _exec_block(
                engine: Any, stmts: list[str], *, tenant: uuid.UUID | None = None
            ) -> list[list[tuple[Any, ...]]]:
                results: list[list[tuple[Any, ...]]] = []
                async with engine.begin() as conn:
                    if tenant is not None:
                        await conn.execute(
                            text("SELECT set_config('app.current_org_id', :o, true)"),
                            {"o": str(tenant)},
                        )
                    for stmt in stmts:
                        upper = stmt.strip().upper()
                        if upper in ("BEGIN", "BEGIN READ ONLY", "COMMIT"):
                            continue
                        res = await conn.execute(text(stmt))
                        if res.returns_rows:
                            results.append([tuple(r) for r in res.fetchall()])
                return results

            for role_engine, tenant in (
                (app_eng, None),
                (app_eng, org_a),
                (maint_eng, None),
            ):
                with pytest.raises(DBAPIError):
                    await _exec_block(role_engine, upgrade_stmts, tenant=tenant)
                with pytest.raises(DBAPIError):
                    await _exec_block(role_engine, rollback_stmts, tenant=tenant)

            # 3. Guarded runbook SQL SUCCEEDS as cerebro_migrator and sees BOTH tenants' active work!
            up_results = await _exec_block(migrator_eng, upgrade_stmts)
            counts = [rows[0][0] for rows in up_results if rows]
            assert counts == [2, 2, 2], (
                f"Expected [2, 2, 2] across 2 tenants, got {counts}"
            )

            rb_results = await _exec_block(migrator_eng, rollback_stmts)
            assert len(rb_results) == 1
            rb_rows = rb_results[0]
            assert len(rb_rows) == 2
            assert {r[0] for r in rb_rows} == {org_a, org_b}
            assert all(int(r[-1]) == 2 for r in rb_rows), (
                f"Each tenant attempt has 2 N13-tagged invocations; got {rb_rows}"
            )

            # 4. After terminalizing both tenants, cerebro_migrator reports 0 across all checks.
            async with admin_eng.begin() as conn:
                await conn.execute(
                    text("UPDATE agent_tool_invocations SET status = 'succeeded'")
                )
                await conn.execute(
                    text("UPDATE agent_task_attempts SET status = 'succeeded'")
                )
                await conn.execute(text("UPDATE agent_runs SET status = 'succeeded'"))

            up_zero = await _exec_block(migrator_eng, upgrade_stmts)
            assert [rows[0][0] for rows in up_zero if rows] == [0, 0, 0]
            rb_zero = await _exec_block(migrator_eng, rollback_stmts)
            assert rb_zero == [[]]
        finally:
            await admin_eng.dispose()
            await app_eng.dispose()
            await maint_eng.dispose()
            await migrator_eng.dispose()


# ---------------------------------------------------------------------------
# Astra HIGH 2: Credential-free verified backend resource identity (DB + Redis)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_name", "urls"),
    [
        (
            "same_pg_different_credentials",
            {
                "staging_db": "postgresql+asyncpg://staging_app:pw1@shared-db.internal:5432/research_db",
                "prod_db": "postgresql+asyncpg://cerebro_app:pw2@shared-db.internal:5432/research_db",
                "staging_redis": "redis://:p1@staging-redis.internal:6379/0",
                "prod_redis": "redis://:p2@prod-redis.internal:6379/0",
                "staging_mig_db": "postgresql+asyncpg://staging_mig:pw3@staging-db-only.internal:5432/staging",
            },
        ),
        (
            "same_pg_different_driver_case_port_query",
            {
                "staging_db": "postgresql://u1:p1@SHARED-DB.INTERNAL./research_db?sslmode=require",
                "prod_db": "postgresql+asyncpg://u2:p2@shared-db.internal:5432/research_db",
                "staging_redis": "redis://:p1@staging-redis.internal:6379/0",
                "prod_redis": "redis://:p2@prod-redis.internal:6379/0",
                "staging_mig_db": "postgresql+asyncpg://staging_mig:pw3@staging-db-only.internal:5432/staging",
            },
        ),
        (
            "same_pg_cloudsql_socket_different_credentials",
            {
                "staging_db": "postgresql+asyncpg://u1:p1@/research_db?host=/cloudsql/proj:us-central1:inst",
                "prod_db": "postgresql+asyncpg://u2:p2@/research_db?host=/cloudsql/proj:us-central1:inst",
                "staging_redis": "redis://:p1@staging-redis.internal:6379/0",
                "prod_redis": "redis://:p2@prod-redis.internal:6379/0",
                "staging_mig_db": "postgresql+asyncpg://staging_mig:pw3@staging-db-only.internal:5432/staging",
            },
        ),
        (
            "same_redis_different_password_and_tls_and_db",
            {
                "staging_db": "postgresql+asyncpg://u1:p1@staging-db.internal:5432/staging",
                "prod_db": "postgresql+asyncpg://u2:p2@prod-db.internal:5432/prod",
                "staging_redis": "redis://:pw1@shared-redis.internal:6379/0",
                "prod_redis": "rediss://produser:pw2@shared-redis.internal:6379/1",
                "staging_mig_db": "postgresql+asyncpg://staging_mig:pw3@staging-db.internal:5432/staging",
            },
        ),
        (
            "unverifiable_loopback_proxy_endpoint",
            {
                "staging_db": "postgresql+asyncpg://u1:p1@127.0.0.1:5432/research_db",
                "prod_db": "postgresql+asyncpg://u2:p2@prod-db.internal:5432/prod",
                "staging_redis": "redis://:p1@staging-redis.internal:6379/0",
                "prod_redis": "redis://:p2@prod-redis.internal:6379/0",
                "staging_mig_db": "postgresql+asyncpg://staging_mig:pw3@staging-db.internal:5432/staging",
            },
        ),
        (
            "staging_migrator_db_matches_prod_app_db",
            {
                "staging_db": "postgresql+asyncpg://u1:p1@staging-db.internal:5432/staging",
                "prod_db": "postgresql+asyncpg://cerebro_app:p2@prod-db.internal:5432/prod",
                "staging_redis": "redis://:p1@staging-redis.internal:6379/0",
                "prod_redis": "redis://:p2@prod-redis.internal:6379/0",
                "staging_mig_db": "postgresql+asyncpg://cerebro_migrator:p3@prod-db.internal:5432/prod",
            },
        ),
    ],
)
def test_backend_isolation_fails_closed_when_endpoint_shared_with_different_credentials_or_unverifiable(
    tmp_path: Path,
    case_name: str,
    urls: dict[str, str],
) -> None:
    """Different credentials/drivers/queries on the same DB or Redis endpoint (or loopback proxy) must NEVER pass isolation."""
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            _make_deployment("production", replicas=3, status_replicas=3),
        ],
        "pods": [_make_pod("production", "research-api-prod-1")],
        "hpas": [_make_hpa("production")],
        "jobs": [],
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
                db_url=urls["staging_db"],
                migrator_db_url=urls["staging_mig_db"],
                redis_url=urls["staging_redis"],
            )
            + _default_secrets_bundle(
                "production",
                db_url=urls["prod_db"],
                migrator_db_url=urls["prod_db"],
                redis_url=urls["prod_redis"],
            )
        ),
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / case_name, state)
    with _github_actions_mock(
        {"in_progress": [{"id": 99999, "status": "in_progress"}]}
    ) as api_url:
        proc, _ = _run_bash_step(
            staging_gate["run"],
            bin_dir,
            tmp_path / case_name,
            {
                "TARGET_NAMESPACE": "staging",
                "RENDERED_MANIFEST": str(rendered_staging),
                "CONFIRM_DRAINED_CUTOVER": "true",
                "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
                "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
                "REQUIRE_SECRET_DIGEST_PROOF": "1",
                "LEGACY_GCP_SA_KEY_PRESENT": "false",
                "FENCED_DEPLOY_KEY_PRESENT": "true",
                "GH_TOKEN": "test-gh-token",
                "GITHUB_REPOSITORY": "acme/cerebro",
                "GITHUB_API_URL": api_url,
            },
        )
    assert proc.returncode != 0, (
        f"Gate MUST fail closed on {case_name}; got exit 0.\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    combined = (proc.stdout + proc.stderr).lower()
    if "loopback" in case_name:
        assert "cannot verify" in combined, (
            f"Expected unverifiable error, got: {combined}"
        )
    else:
        assert "shares verified" in combined, (
            f"Expected shared verified endpoint error for {case_name}, got: {combined}"
        )


# ---------------------------------------------------------------------------
# Astra HIGH 3: Single fenced migrator Job + API SKIP_MIGRATIONS=1 + rollback reconciliation
# ---------------------------------------------------------------------------


def test_cd_runs_single_fenced_migration_job_before_api_deployment_and_reconciles_skip_migrations(
    tmp_path: Path,
) -> None:
    """CD must allow SKIP_MIGRATIONS=1 on Deployment/research-api, fence active migration Jobs, and run Job/research-db-migrate to completion BEFORE applying Deployment."""
    cd = _load_cd()
    prod_gate = _step_by_name(cd, "deploy-production", "Fail-closed cutover gate")
    prod_deploy = _step_by_name(cd, "deploy-production", "Deploy new version")
    rendered_prod = _render_k8s_manifest(tmp_path, "production")

    with _github_actions_mock(
        {"in_progress": [{"id": 99999, "status": "in_progress"}]}
    ) as api_url:
        base_env = {
            "TARGET_NAMESPACE": "production",
            "RENDERED_MANIFEST": str(rendered_prod),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
            "REQUIRE_SECRET_DIGEST_PROOF": "0",
            "LEGACY_GCP_SA_KEY_PRESENT": "false",
            "FENCED_DEPLOY_KEY_PRESENT": "true",
            "GH_TOKEN": "test-gh-token",
            "GITHUB_REPOSITORY": "acme/cerebro",
            "GITHUB_API_URL": api_url,
        }

        # 1. Live Deployment/research-api with SKIP_MIGRATIONS=1 at replicas=0 MUST PASS the cutover gate!
        skip_state = {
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
            "jobs": [],
            "externalsecrets": _default_external_secrets_bundle("production"),
            "secrets": _default_secrets_bundle("production"),
        }
        bin_dir, _, _ = _write_stub_kubectl(tmp_path / "skip_ok", skip_state)
        proc_ok, _ = _run_bash_step(
            prod_gate["run"], bin_dir, tmp_path / "skip_ok", base_env
        )
        assert proc_ok.returncode == 0, (
            f"Gate must accept SKIP_MIGRATIONS=1 on fenced API Deployment:\n"
            f"stdout={proc_ok.stdout}\nstderr={proc_ok.stderr}"
        )

        # 2. Active migration Job in cluster MUST FAIL CLOSED at the cutover gate!
        active_job_state = {
            **skip_state,
            "jobs": [_make_job("production", active=1)],
        }
        bin_dir, _, _ = _write_stub_kubectl(tmp_path / "active_job", active_job_state)
        proc_active_job, _ = _run_bash_step(
            prod_gate["run"], bin_dir, tmp_path / "active_job", base_env
        )
        assert proc_active_job.returncode != 0, (
            "Gate must fail closed when a migration Job is active"
        )

        # 3. Deploy runs Job/research-db-migrate, waits for completion, and ONLY THEN applies Deployment!
        deploy_state = {
            **skip_state,
            "refresh_behavior": "advance",
            "job_behavior": "complete",
        }
        bin_dir, _, log_file = _write_stub_kubectl(tmp_path / "deploy_ok", deploy_state)
        proc_dep, outputs = _run_bash_step(
            prod_deploy["run"], bin_dir, tmp_path / "deploy_ok", base_env
        )
        assert proc_dep.returncode == 0, (
            f"Deploy failed:\nstdout={proc_dep.stdout}\nstderr={proc_dep.stderr}"
        )
        assert outputs.get("deployment_applied") == "true"
        calls = _read_calls(log_file)
        job_apply_idx = next(
            (
                i
                for i, c in enumerate(calls)
                if c["cmd"] == "apply" and "Job" in c.get("kinds", [])
            ),
            None,
        )
        job_wait_idx = next(
            (
                i
                for i, c in enumerate(calls)
                if c["cmd"] == "wait"
                and any("--for=condition=complete" in a for a in c["argv"])
            ),
            None,
        )
        dep_apply_idx = next(
            (
                i
                for i, c in enumerate(calls)
                if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
            ),
            None,
        )
        assert job_apply_idx is not None, "Deploy must apply Job/research-db-migrate"
        assert job_wait_idx is not None, (
            "Deploy must wait for Job/research-db-migrate completion"
        )
        assert dep_apply_idx is not None, "Deploy must apply Deployment/research-api"
        assert job_apply_idx < job_wait_idx < dep_apply_idx, (
            "Migration Job must run and complete BEFORE Deployment/research-api is applied"
        )
        # Remaining manifest apply must NOT re-apply immutable Job!
        assert "Job" not in calls[dep_apply_idx].get("kinds", [])

        # 4. Failed migration Job MUST FAIL CLOSED and NEVER apply Deployment/research-api!
        fail_job_state = {
            **skip_state,
            "refresh_behavior": "advance",
            "job_behavior": "fail",
        }
        bin_dir, _, fail_log = _write_stub_kubectl(
            tmp_path / "deploy_fail", fail_job_state
        )
        proc_fail, fail_outputs = _run_bash_step(
            prod_deploy["run"], bin_dir, tmp_path / "deploy_fail", base_env
        )
        assert proc_fail.returncode != 0
        assert fail_outputs.get("deployment_applied") != "true"
        assert not [
            c
            for c in _read_calls(fail_log)
            if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
        ]


# ---------------------------------------------------------------------------
# Astra HIGH 4: Hostname-correct health checks with --resolve and exact 200, no redirects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job_name", "step_match", "namespace"),
    [
        ("deploy-staging", "Run smoke tests", "staging"),
        ("deploy-production", "Verify production deployment", "production"),
    ],
)
def test_health_checks_use_ingress_hostname_with_resolve_and_require_exact_200_no_redirects(
    tmp_path: Path, job_name: str, step_match: str, namespace: str
) -> None:
    """Health verification must send Ingress Host+SNI via curl --resolve and accept ONLY exact 200 (never 301/308/204/503)."""
    cd = _load_cd()
    step = _step_by_name(cd, job_name, step_match)
    host = "api.research-platform.example.com"

    # Case 1: Happy path — TLS + Host=api.research-platform.example.com + exact 200 on /health & /ready.
    with _tls_health_server(
        tmp_path / f"{namespace}-ok",
        host,
        {
            "/health": (200, {"Content-Type": "application/json"}, b'{"status":"ok"}'),
            "/ready": (
                200,
                {"Content-Type": "application/json"},
                b'{"status":"ready"}',
            ),
        },
    ) as (port, cert_path, seen):
        state = {"ingresses": [_make_ingress(namespace, host=host, ip="127.0.0.1")]}
        bin_dir, _, _ = _write_stub_kubectl(tmp_path / f"{namespace}-ok-k", state)
        proc, outputs = _run_bash_step(
            step["run"],
            bin_dir,
            tmp_path / f"{namespace}-ok-k",
            {
                "HEALTHCHECK_PORT": str(port),
                "CURL_CA_BUNDLE": str(cert_path),
                "HEALTHCHECK_MAX_ATTEMPTS": "2",
                "HEALTHCHECK_SLEEP_SECONDS": "0.05",
            },
        )
        assert proc.returncode == 0, (
            f"{job_name} health check failed on valid 200 TLS Ingress:\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
        assert {"path": "/health", "host": host} in seen
        assert {"path": "/ready", "host": host} in seen
        if job_name == "deploy-production":
            assert outputs.get("health_verified") == "true"

    # Case 2: 301 redirect on /health -> MUST FAIL CLOSED (even though Location targets a 200 endpoint!).
    with _tls_health_server(
        tmp_path / f"{namespace}-301",
        host,
        {
            "/health": (301, {"Location": f"https://{host}/ok"}, b""),
            "/ok": (200, {}, b"ok"),
            "/ready": (200, {}, b"ready"),
        },
    ) as (port, cert_path, _seen):
        state = {"ingresses": [_make_ingress(namespace, host=host, ip="127.0.0.1")]}
        bin_dir, _, _ = _write_stub_kubectl(tmp_path / f"{namespace}-301-k", state)
        proc, outputs = _run_bash_step(
            step["run"],
            bin_dir,
            tmp_path / f"{namespace}-301-k",
            {
                "HEALTHCHECK_PORT": str(port),
                "CURL_CA_BUNDLE": str(cert_path),
                "HEALTHCHECK_MAX_ATTEMPTS": "1",
                "HEALTHCHECK_SLEEP_SECONDS": "0.05",
            },
        )
        assert proc.returncode != 0, f"{job_name} must reject 301 redirect on /health"
        assert outputs.get("health_verified") != "true"

    # Case 3: 308 redirect on /ready -> MUST FAIL CLOSED.
    with _tls_health_server(
        tmp_path / f"{namespace}-308",
        host,
        {
            "/health": (200, {}, b"ok"),
            "/ready": (308, {"Location": f"https://{host}/ok"}, b""),
            "/ok": (200, {}, b"ok"),
        },
    ) as (port, cert_path, _seen):
        state = {"ingresses": [_make_ingress(namespace, host=host, ip="127.0.0.1")]}
        bin_dir, _, _ = _write_stub_kubectl(tmp_path / f"{namespace}-308-k", state)
        proc, outputs = _run_bash_step(
            step["run"],
            bin_dir,
            tmp_path / f"{namespace}-308-k",
            {
                "HEALTHCHECK_PORT": str(port),
                "CURL_CA_BUNDLE": str(cert_path),
                "HEALTHCHECK_MAX_ATTEMPTS": "1",
                "HEALTHCHECK_SLEEP_SECONDS": "0.05",
            },
        )
        assert proc.returncode != 0, f"{job_name} must reject 308 redirect on /ready"
        assert outputs.get("health_verified") != "true"

    # Case 4: Non-200 2xx (204) on /ready -> MUST FAIL CLOSED.
    with _tls_health_server(
        tmp_path / f"{namespace}-204",
        host,
        {"/health": (200, {}, b"ok"), "/ready": (204, {}, b"")},
    ) as (port, cert_path, _seen):
        state = {"ingresses": [_make_ingress(namespace, host=host, ip="127.0.0.1")]}
        bin_dir, _, _ = _write_stub_kubectl(tmp_path / f"{namespace}-204-k", state)
        proc, _ = _run_bash_step(
            step["run"],
            bin_dir,
            tmp_path / f"{namespace}-204-k",
            {
                "HEALTHCHECK_PORT": str(port),
                "CURL_CA_BUNDLE": str(cert_path),
                "HEALTHCHECK_MAX_ATTEMPTS": "1",
                "HEALTHCHECK_SLEEP_SECONDS": "0.05",
            },
        )
        assert proc.returncode != 0, f"{job_name} must reject non-200 status 204"

    # Case 5: Missing Ingress host -> MUST FAIL CLOSED.
    state_no_host = {"ingresses": [_make_ingress(namespace, host=None, ip="127.0.0.1")]}
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / f"{namespace}-nohost", state_no_host)
    proc_nohost, _ = _run_bash_step(
        step["run"],
        bin_dir,
        tmp_path / f"{namespace}-nohost",
        {"HEALTHCHECK_MAX_ATTEMPTS": "1", "HEALTHCHECK_SLEEP_SECONDS": "0.05"},
    )
    assert proc_nohost.returncode != 0


# ---------------------------------------------------------------------------
# Astra HIGH 5: Legacy workflow drain & credential fence + old-tag rerun test
# ---------------------------------------------------------------------------


# Committed snapshot of the pre-N13 cd.yml workflow shape (no concurrency group,
# single shared GCP_SA_KEY across build/deploy/rollback) so the old-tag rerun
# regression test stays self-contained in shallow CI checkouts and after merge.
_LEGACY_PRE_N13_CD_YAML = """
name: CD Pipeline
on:
  push:
    tags:
      - 'v*'
jobs:
  build-image:
    runs-on: ubuntu-latest
    steps:
      - name: Authenticate to Google Cloud
        uses: google-github-actions/auth@v3
        with:
          credentials_json: ${{ secrets.GCP_SA_KEY }}
  deploy-staging:
    runs-on: ubuntu-latest
    steps:
      - name: Authenticate to Google Cloud
        uses: google-github-actions/auth@v3
        with:
          credentials_json: ${{ secrets.GCP_SA_KEY }}
      - name: Deploy to staging
        run: kustomize build k8s/ | kubectl apply -f -
  deploy-production:
    runs-on: ubuntu-latest
    steps:
      - name: Authenticate to Google Cloud
        uses: google-github-actions/auth@v3
        with:
          credentials_json: ${{ secrets.GCP_SA_KEY }}
      - name: Deploy new version
        run: kustomize build . | kubectl apply -f -
  rollback:
    runs-on: ubuntu-latest
    steps:
      - name: Authenticate to Google Cloud
        uses: google-github-actions/auth@v3
        with:
          credentials_json: ${{ secrets.GCP_SA_KEY }}
"""


def test_legacy_workflow_credential_and_inflight_run_fence_blocks_old_tag_rerun(
    tmp_path: Path,
) -> None:
    """First cutover must drain in-flight legacy cd.yml runs, switch to GCP_FENCED_DEPLOY_SA_KEY, and revoke legacy GCP_SA_KEY so old-tag reruns cannot mutate the cluster."""
    legacy_cd = yaml.safe_load(_LEGACY_PRE_N13_CD_YAML)
    assert "concurrency" not in legacy_cd, (
        "Legacy origin/main cd.yml has no concurrency group and runs outside N13's fence"
    )
    legacy_auth_secrets = {
        step.get("with", {}).get("credentials_json")
        for job in legacy_cd["jobs"].values()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith("google-github-actions/auth")
    }
    assert legacy_auth_secrets == {"${{ secrets.GCP_SA_KEY }}"}

    cd = _load_cd()
    deploy_job_names = {"deploy-staging", "deploy-production", "rollback"}
    for jname, job in cd["jobs"].items():
        auth_secrets = {
            step.get("with", {}).get("credentials_json")
            for step in job.get("steps", [])
            if str(step.get("uses", "")).startswith("google-github-actions/auth")
        }
        assert "${{ secrets.GCP_SA_KEY }}" not in auth_secrets, (
            f"Job {jname} must never authenticate with legacy GCP_SA_KEY"
        )
        if jname in deploy_job_names:
            assert auth_secrets == {"${{ secrets.GCP_FENCED_DEPLOY_SA_KEY }}"}, (
                f"Cluster-mutating job {jname} must use GCP_FENCED_DEPLOY_SA_KEY; got {auth_secrets}"
            )
            assert job.get("environment") in ("staging", "production"), (
                f"Cluster-mutating job {jname} must run inside a protected GitHub environment"
            )
        elif auth_secrets:
            assert auth_secrets == {"${{ secrets.GCP_IMAGE_PUSH_SA_KEY }}"}, (
                f"Non-deploy job {jname} outside protected environments must use registry-only "
                f"GCP_IMAGE_PUSH_SA_KEY, never cluster-capable GCP_FENCED_DEPLOY_SA_KEY; got {auth_secrets}"
            )

    prod_gate = _step_by_name(cd, "deploy-production", "Fail-closed cutover gate")
    rendered_prod = _render_k8s_manifest(tmp_path, "production")
    clean_state = {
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
        "jobs": [],
        "externalsecrets": _default_external_secrets_bundle("production"),
        "secrets": _default_secrets_bundle("production"),
    }

    # 1. Legacy GCP_SA_KEY still present -> N13 cutover gate MUST FAIL CLOSED!
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "legacy_key_present", clean_state)
    with _github_actions_mock(
        {"in_progress": [{"id": 99999, "status": "in_progress"}]}
    ) as api_url:
        proc_legacy_key, _ = _run_bash_step(
            prod_gate["run"],
            bin_dir,
            tmp_path / "legacy_key_present",
            {
                "TARGET_NAMESPACE": "production",
                "RENDERED_MANIFEST": str(rendered_prod),
                "CONFIRM_DRAINED_CUTOVER": "true",
                "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
                "REQUIRE_SECRET_DIGEST_PROOF": "0",
                "LEGACY_GCP_SA_KEY_PRESENT": "true",
                "FENCED_DEPLOY_KEY_PRESENT": "true",
                "GH_TOKEN": "test-gh-token",
                "GITHUB_REPOSITORY": "acme/cerebro",
                "GITHUB_API_URL": api_url,
            },
        )
    assert proc_legacy_key.returncode != 0, (
        "Cutover gate must fail closed while legacy GCP_SA_KEY is still present"
    )
    assert "GCP_SA_KEY" in (proc_legacy_key.stdout + proc_legacy_key.stderr)

    # 2. In-flight other cd.yml workflow run (e.g., legacy tag run outside concurrency group) -> FAIL CLOSED!
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "inflight_legacy", clean_state)
    with _github_actions_mock(
        {
            "in_progress": [
                {"id": 99999, "status": "in_progress"},
                {"id": 77777, "status": "in_progress", "head_branch": "v1.0.0"},
            ]
        }
    ) as api_url:
        proc_inflight, _ = _run_bash_step(
            prod_gate["run"],
            bin_dir,
            tmp_path / "inflight_legacy",
            {
                "TARGET_NAMESPACE": "production",
                "RENDERED_MANIFEST": str(rendered_prod),
                "CONFIRM_DRAINED_CUTOVER": "true",
                "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
                "REQUIRE_SECRET_DIGEST_PROOF": "0",
                "LEGACY_GCP_SA_KEY_PRESENT": "false",
                "FENCED_DEPLOY_KEY_PRESENT": "true",
                "GH_TOKEN": "test-gh-token",
                "GITHUB_REPOSITORY": "acme/cerebro",
                "GITHUB_API_URL": api_url,
            },
        )
    assert proc_inflight.returncode != 0, (
        "Cutover gate must fail closed when another cd.yml run is in_progress"
    )
    assert "77777" in (proc_inflight.stdout + proc_inflight.stderr)

    # 3. GitHub Actions API error (403) -> FAIL CLOSED!
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "api_err", clean_state)
    with _github_actions_mock(status_code=403) as api_url:
        proc_api_err, _ = _run_bash_step(
            prod_gate["run"],
            bin_dir,
            tmp_path / "api_err",
            {
                "TARGET_NAMESPACE": "production",
                "RENDERED_MANIFEST": str(rendered_prod),
                "CONFIRM_DRAINED_CUTOVER": "true",
                "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
                "REQUIRE_SECRET_DIGEST_PROOF": "0",
                "LEGACY_GCP_SA_KEY_PRESENT": "false",
                "FENCED_DEPLOY_KEY_PRESENT": "true",
                "GH_TOKEN": "test-gh-token",
                "GITHUB_REPOSITORY": "acme/cerebro",
                "GITHUB_API_URL": api_url,
            },
        )
    assert proc_api_err.returncode != 0
    assert "403" in (proc_api_err.stdout + proc_api_err.stderr)

    # 3b. Positive control: legacy GCP_SA_KEY removed, fenced key present, only current run active -> PASSES!
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "fenced_ok", clean_state)
    with _github_actions_mock(
        {"in_progress": [{"id": 99999, "status": "in_progress"}]}
    ) as api_url:
        proc_fenced_ok, _ = _run_bash_step(
            prod_gate["run"],
            bin_dir,
            tmp_path / "fenced_ok",
            {
                "TARGET_NAMESPACE": "production",
                "RENDERED_MANIFEST": str(rendered_prod),
                "CONFIRM_DRAINED_CUTOVER": "true",
                "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "false",
                "REQUIRE_SECRET_DIGEST_PROOF": "0",
                "LEGACY_GCP_SA_KEY_PRESENT": "false",
                "FENCED_DEPLOY_KEY_PRESENT": "true",
                "GH_TOKEN": "test-gh-token",
                "GITHUB_REPOSITORY": "acme/cerebro",
                "GITHUB_API_URL": api_url,
            },
        )
    assert proc_fenced_ok.returncode == 0, (
        f"Fenced cutover gate must pass when legacy key is removed and no other cd.yml run is active:\n"
        f"stdout={proc_fenced_ok.stdout}\nstderr={proc_fenced_ok.stderr}"
    )

    # 4. Old-tag rerun simulation: legacy origin/main deploy-production mutates cluster if GCP_SA_KEY is active,
    #    and is blocked with zero kubectl mutations once legacy GCP_SA_KEY is revoked/removed.
    def _simulate_old_tag_rerun(
        run_dir: Path, secrets_store: dict[str, str]
    ) -> tuple[int, list[dict[str, Any]]]:
        bin_d, _, log_f = _write_stub_kubectl(run_dir, clean_state)
        auth_step = next(
            s
            for s in legacy_cd["jobs"]["deploy-production"]["steps"]
            if str(s.get("uses", "")).startswith("google-github-actions/auth")
        )
        secret_expr = auth_step["with"]["credentials_json"]
        secret_name = re.search(r"secrets\.([A-Z0-9_]+)", secret_expr)
        assert secret_name is not None
        cred_val = secrets_store.get(secret_name.group(1), "")
        if not cred_val:
            return 1, _read_calls(log_f)
        # Authenticated legacy workflow runs un-gated kubectl apply (from origin/main deploy step).
        proc = subprocess.run(
            ["kubectl", "apply", "-f", str(rendered_prod)],
            env={**os.environ, "PATH": f"{bin_d}:{os.environ.get('PATH', '')}"},
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, _read_calls(log_f)

    # Pre-fence: legacy GCP_SA_KEY active -> old tag rerun mutates the cluster!
    rc_before, calls_before = _simulate_old_tag_rerun(
        tmp_path / "old_tag_before", {"GCP_SA_KEY": '{"type":"service_account"}'}
    )
    assert rc_before == 0 and any(c["cmd"] == "apply" for c in calls_before)

    # Post-fence: legacy GCP_SA_KEY deleted/revoked, GCP_FENCED_DEPLOY_SA_KEY active -> old tag rerun cannot mutate!
    rc_after, calls_after = _simulate_old_tag_rerun(
        tmp_path / "old_tag_after",
        {"GCP_SA_KEY": "", "GCP_FENCED_DEPLOY_SA_KEY": '{"type":"service_account"}'},
    )
    assert rc_after != 0
    assert calls_after == [], (
        "Revoked legacy GCP_SA_KEY must prevent any cluster mutation"
    )

    guide = GUIDE_PATH.read_text(encoding="utf-8")
    assert "GCP_FENCED_DEPLOY_SA_KEY" in guide
    assert "GCP_SA_KEY" in guide


# ---------------------------------------------------------------------------
# Wave 3 (Astra at bf159a2d): Five cutover correctness findings
# ---------------------------------------------------------------------------
# Finding 1: ESO v1beta1 schema-valid sync (NO observedGeneration) + target Secret proof
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job_name", "step_match", "namespace"),
    [
        ("deploy-staging", "Deploy to staging", "staging"),
        ("deploy-production", "Deploy new version", "production"),
    ],
)
def test_externalsecret_v1beta1_schema_valid_without_observed_generation_succeeds_and_stamps_workloads(
    tmp_path: Path,
    job_name: str,
    step_match: str,
    namespace: str,
) -> None:
    """Schema-valid ESO v1beta1 (no observedGeneration) with syncedResourceVersion + target Secret sync-token MUST succeed and stamp pod templates."""
    cd = _load_cd()
    deploy_step = _step_by_name(cd, job_name, step_match)
    rendered = _render_k8s_manifest(tmp_path, namespace)

    es_bundle = _default_external_secrets_bundle(
        namespace, refresh_time="2026-12-03T10:00:00Z"
    )
    for es in es_bundle:
        assert "observedGeneration" not in es["status"]
        assert all("observedGeneration" not in c for c in es["status"]["conditions"])

    state = {
        "namespaces": [namespace],
        "deployments": [
            _make_deployment(
                namespace,
                replicas=0,
                extra_env=[{"name": "SKIP_MIGRATIONS", "value": "1"}],
            )
        ],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "externalsecrets": es_bundle,
        "secrets": _default_secrets_bundle(namespace, resource_version="100"),
        "bump_generation_on_apply": True,
        "refresh_behavior": "advance",
    }
    case_dir = tmp_path / f"{namespace}-schema-valid"
    bin_dir, state_file, log_file = _write_stub_kubectl(case_dir, state)
    with _github_actions_mock(
        {"in_progress": [{"id": 99999, "status": "in_progress"}]}
    ) as api_url:
        proc, outputs = _run_bash_step(
            deploy_step["run"],
            bin_dir,
            case_dir,
            {
                "TARGET_NAMESPACE": namespace,
                "RENDERED_MANIFEST": str(rendered),
                "CONFIRM_DRAINED_CUTOVER": "true",
                "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
                "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true"
                if namespace == "staging"
                else "false",
                "LEGACY_GCP_SA_KEY_PRESENT": "false",
                "FENCED_DEPLOY_KEY_PRESENT": "true",
                "GH_TOKEN": "test-gh-token",
                "GITHUB_REPOSITORY": "acme/cerebro",
                "GITHUB_API_URL": api_url,
            },
        )
    assert proc.returncode == 0, (
        f"{job_name} MUST succeed on schema-valid ESO v1beta1 without observedGeneration!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    if job_name == "deploy-production":
        assert outputs.get("deployment_applied") == "true"

    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    for es in final_state["externalsecrets"]:
        assert "observedGeneration" not in (es.get("status") or {})
        assert all(
            "observedGeneration" not in c
            for c in ((es.get("status") or {}).get("conditions") or [])
        )

    calls = _read_calls(log_file)
    job_apply = next(
        c for c in calls if c["cmd"] == "apply" and "Job" in c.get("kinds", [])
    )
    dep_apply = next(
        c for c in calls if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    )
    # Step 7 must NOT re-apply ExternalSecret and clobber the stamped sync-token.
    assert "ExternalSecret" not in dep_apply.get("kinds", [])

    # Both Job and Deployment templates must carry the freshly reconciled Secret RV + sync-token.
    mig_ann = job_apply["template_annotations"]["Job/research-db-migrate"]
    assert (
        mig_ann.get("cerebro.research-platform.io/migration-secrets-resource-version")
        == "101"
    )
    assert mig_ann.get("cerebro.research-platform.io/migration-secrets-sync-token")
    api_ann = dep_apply["template_annotations"]["Deployment/research-api"]
    assert api_ann.get("cerebro.research-platform.io/secrets-resource-version") == "101"
    assert api_ann.get("cerebro.research-platform.io/secrets-sync-token")


@pytest.mark.parametrize(
    ("job_name", "step_match", "namespace"),
    [
        ("deploy-staging", "Deploy to staging", "staging"),
        ("deploy-production", "Deploy new version", "production"),
    ],
)
@pytest.mark.parametrize(
    "bad_behavior",
    [
        "stale_synced_resource_version",
        "missing_synced_resource_version",
        "stale_target_secret_annotation",
        "stale_target_secret_rv",
    ],
)
def test_externalsecret_sync_rejects_stale_synced_resource_version_or_stale_target_secret(
    tmp_path: Path,
    job_name: str,
    step_match: str,
    namespace: str,
    bad_behavior: str,
) -> None:
    """Advancing refreshTime with stale/missing syncedResourceVersion or stale target Secret annotation/RV MUST fail closed before workloads."""
    cd = _load_cd()
    deploy_step = _step_by_name(cd, job_name, step_match)
    rendered = _render_k8s_manifest(tmp_path, namespace)

    state = {
        "namespaces": [namespace],
        "deployments": [
            _make_deployment(
                namespace,
                replicas=0,
                extra_env=[{"name": "SKIP_MIGRATIONS", "value": "1"}],
            )
        ],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "externalsecrets": _default_external_secrets_bundle(
            namespace, refresh_time="2026-12-03T10:00:00Z"
        ),
        "secrets": _default_secrets_bundle(namespace, resource_version="100"),
        "bump_generation_on_apply": True,
        "refresh_behavior": bad_behavior,
    }
    case_dir = tmp_path / f"{namespace}-{bad_behavior}"
    bin_dir, _, log_file = _write_stub_kubectl(case_dir, state)
    with _github_actions_mock(
        {"in_progress": [{"id": 99999, "status": "in_progress"}]}
    ) as api_url:
        proc, outputs = _run_bash_step(
            deploy_step["run"],
            bin_dir,
            case_dir,
            {
                "TARGET_NAMESPACE": namespace,
                "RENDERED_MANIFEST": str(rendered),
                "CONFIRM_DRAINED_CUTOVER": "true",
                "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
                "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true"
                if namespace == "staging"
                else "false",
                "LEGACY_GCP_SA_KEY_PRESENT": "false",
                "FENCED_DEPLOY_KEY_PRESENT": "true",
                "GH_TOKEN": "test-gh-token",
                "GITHUB_REPOSITORY": "acme/cerebro",
                "GITHUB_API_URL": api_url,
            },
        )
    assert proc.returncode != 0, (
        f"{job_name} MUST fail closed on {bad_behavior} even when refreshTime advances!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    combined = (proc.stdout + proc.stderr).lower()
    assert "failed fresh sync verification" in combined, (
        f"{job_name} must fail inside ExternalSecret fresh sync verification for {bad_behavior}; "
        f"got:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    if "synced_resource_version" in bad_behavior:
        assert "syncedresourceversion" in combined, (
            f"{job_name} must fail specifically on syncedResourceVersion for {bad_behavior}; "
            f"got:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )
    else:
        assert "target secret" in combined and (
            "sync-token" in combined or "resourceversion" in combined
        ), (
            f"{job_name} must fail specifically on stale target Secret proof for {bad_behavior}; "
            f"got:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )
    assert outputs.get("deployment_applied") != "true"
    calls = _read_calls(log_file)
    assert not [c for c in calls if c["cmd"] == "get" and c.get("all_ns") is True], (
        f"{job_name} must stop in Step 3 fresh sync verification before Step 5 cluster-wide recheck on {bad_behavior}"
    )
    assert not [
        c for c in calls if c["cmd"] == "apply" and "Job" in c.get("kinds", [])
    ], f"{job_name} must stop before migration Job on {bad_behavior}"
    assert not [
        c for c in calls if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    ], f"{job_name} must stop before Deployment on {bad_behavior}"


# ---------------------------------------------------------------------------
# Finding 2: Equivalent IPv6 and Kubernetes Service aliases + unprovable identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        (
            "compressed_vs_expanded_ipv6_pg",
            "postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/research",
            "postgresql+asyncpg://u2:p2@[2001:0db8:0000:0000:0000:0000:0000:0001]:5432/research",
            "redis://:p1@[2001:db8::11]:6379/0",
            "redis://:p2@[2001:db8::12]:6379/0",
            [],
            True,
        ),
        (
            "ipv4_mapped_ipv6_vs_ipv4_pg",
            "postgresql+asyncpg://u1:p1@[::ffff:10.20.30.40]:5432/research",
            "postgresql+asyncpg://u2:p2@10.20.30.40:5432/research",
            "redis://:p1@10.20.30.51:6379/0",
            "redis://:p2@10.20.30.52:6379/0",
            [],
            True,
        ),
        (
            "compressed_vs_expanded_ipv6_redis",
            "postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
            "postgresql+asyncpg://u2:p2@[2001:db8::2]:5432/prod",
            "redis://:p1@[2001:db8::a]:6379/0",
            "rediss://:p2@[2001:0db8:0:0:0:0:0:000a]:6379/1",
            [],
            True,
        ),
        (
            "k8s_service_short_vs_fqdn_pg",
            "postgresql+asyncpg://u1:p1@postgres.production.svc.cluster.local:5432/research",
            "postgresql+asyncpg://u2:p2@postgres:5432/research",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "production",
                    "postgres",
                    selector={"app": "postgres"},
                    port=5432,
                    cluster_ip="10.96.0.10",
                ),
                _make_service(
                    "staging",
                    "staging-redis",
                    selector={"app": "stg-redis"},
                    port=6379,
                    cluster_ip="10.96.1.11",
                ),
                _make_service(
                    "production",
                    "prod-redis",
                    selector={"app": "prod-redis"},
                    port=6379,
                    cluster_ip="10.96.2.11",
                ),
            ],
            True,
        ),
        (
            "k8s_service_short_vs_svc_alias_pg",
            "postgresql+asyncpg://u1:p1@postgres.production.svc:5432/research",
            "postgresql+asyncpg://u2:p2@postgres:5432/research",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "production",
                    "postgres",
                    selector={"app": "postgres"},
                    port=5432,
                    cluster_ip="10.96.0.10",
                ),
                _make_service(
                    "staging",
                    "staging-redis",
                    selector={"app": "stg-redis"},
                    port=6379,
                    cluster_ip="10.96.1.11",
                ),
                _make_service(
                    "production",
                    "prod-redis",
                    selector={"app": "prod-redis"},
                    port=6379,
                    cluster_ip="10.96.2.11",
                ),
            ],
            True,
        ),
        (
            "k8s_service_short_vs_two_label_ns_alias_pg",
            "postgresql+asyncpg://u1:p1@postgres.production:5432/research",
            "postgresql+asyncpg://u2:p2@postgres:5432/research",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "production",
                    "postgres",
                    selector={"app": "postgres"},
                    port=5432,
                    cluster_ip="10.96.0.10",
                ),
                _make_service(
                    "staging",
                    "staging-redis",
                    selector={"app": "stg-redis"},
                    port=6379,
                    cluster_ip="10.96.1.11",
                ),
                _make_service(
                    "production",
                    "prod-redis",
                    selector={"app": "prod-redis"},
                    port=6379,
                    cluster_ip="10.96.2.11",
                ),
            ],
            True,
        ),
        (
            "k8s_statefulset_pod_dns_vs_service_short",
            "postgresql+asyncpg://u1:p1@postgres-0.postgres.production.svc.cluster.local:5432/research",
            "postgresql+asyncpg://u2:p2@postgres:5432/research",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "production",
                    "postgres",
                    selector={"app": "postgres"},
                    port=5432,
                    cluster_ip="10.96.0.10",
                ),
                _make_service(
                    "staging",
                    "staging-redis",
                    selector={"app": "stg-redis"},
                    port=6379,
                    cluster_ip="10.96.1.11",
                ),
                _make_service(
                    "production",
                    "prod-redis",
                    selector={"app": "prod-redis"},
                    port=6379,
                    cluster_ip="10.96.2.11",
                ),
            ],
            True,
        ),
        (
            "k8s_externalname_service_alias_to_prod",
            "postgresql+asyncpg://u1:p1@staging-db:5432/research",
            "postgresql+asyncpg://u2:p2@postgres:5432/research",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "staging",
                    "staging-db",
                    service_type="ExternalName",
                    external_name="postgres.production.svc.cluster.local",
                ),
                _make_service(
                    "production",
                    "postgres",
                    selector={"app": "postgres"},
                    port=5432,
                    cluster_ip="10.96.0.10",
                ),
                _make_service(
                    "staging",
                    "staging-redis",
                    selector={"app": "stg-redis"},
                    port=6379,
                    cluster_ip="10.96.1.11",
                ),
                _make_service(
                    "production",
                    "prod-redis",
                    selector={"app": "prod-redis"},
                    port=6379,
                    cluster_ip="10.96.2.11",
                ),
            ],
            True,
        ),
        (
            "k8s_clusterip_vs_service_name_alias",
            "postgresql+asyncpg://u1:p1@10.96.0.10:5432/research",
            "postgresql+asyncpg://u2:p2@postgres:5432/research",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "production",
                    "postgres",
                    selector={"app": "postgres"},
                    port=5432,
                    cluster_ip="10.96.0.10",
                ),
                _make_service(
                    "staging",
                    "staging-redis",
                    selector={"app": "stg-redis"},
                    port=6379,
                    cluster_ip="10.96.1.11",
                ),
                _make_service(
                    "production",
                    "prod-redis",
                    selector={"app": "prod-redis"},
                    port=6379,
                    cluster_ip="10.96.2.11",
                ),
            ],
            True,
        ),
        (
            "k8s_selectorless_service_unprovable",
            "postgresql+asyncpg://u1:p1@staging-db:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-db:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "staging",
                    "staging-db",
                    selector=None,
                    port=5432,
                    cluster_ip="10.96.1.10",
                ),
                _make_service(
                    "production",
                    "prod-db",
                    selector={"app": "prod-pg"},
                    port=5432,
                    cluster_ip="10.96.2.10",
                ),
                _make_service(
                    "staging",
                    "staging-redis",
                    selector={"app": "stg-redis"},
                    port=6379,
                    cluster_ip="10.96.1.11",
                ),
                _make_service(
                    "production",
                    "prod-redis",
                    selector={"app": "prod-redis"},
                    port=6379,
                    cluster_ip="10.96.2.11",
                ),
            ],
            False,
        ),
        (
            "ip_vs_unresolved_external_dns_unprovable",
            "postgresql+asyncpg://u1:p1@10.20.30.40:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-db.example.com:5432/prod",
            "redis://:p1@10.20.30.51:6379/0",
            "redis://:p2@10.20.30.52:6379/0",
            [],
            False,
        ),
        (
            "cloudsql_socket_vs_tcp_ip_unprovable",
            "postgresql+asyncpg://u1:p1@/staging?host=/cloudsql/proj:us-central1:stg",
            "postgresql+asyncpg://u2:p2@10.20.30.40:5432/prod",
            "redis://:p1@10.20.30.51:6379/0",
            "redis://:p2@10.20.30.52:6379/0",
            [],
            False,
        ),
        (
            "distinct_external_dns_aliases_unprovable",
            "postgresql+asyncpg://u1:p1@staging-db.example.com:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-db.example.com:5432/prod",
            "redis://:p1@10.20.30.51:6379/0",
            "redis://:p2@10.20.30.52:6379/0",
            [],
            False,
        ),
    ],
)
def test_backend_isolation_rejects_ipv6_and_k8s_service_aliases_and_unprovable_identities(
    tmp_path: Path,
    case: tuple[str, str, str, str, str, list[dict[str, Any]], bool],
) -> None:
    """Equivalent IPv6/Service aliases and unprovable endpoints must NEVER prove isolation against an active peer."""
    (
        case_name,
        staging_db,
        prod_db,
        staging_redis,
        prod_redis,
        services,
        expect_shared,
    ) = case
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    prod_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "100",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    prod_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=prod_ann,
    )
    prod_dep["spec"]["template"]["spec"]["containers"] = _valid_api_containers()
    state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_dep,
        ],
        "pods": [
            _make_pod(
                "production",
                "research-api-prod-1",
                annotations=prod_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_api_containers(),
            )
        ],
        "hpas": [_make_hpa("production")],
        "jobs": [],
        "services": services,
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
                db_url=staging_db,
                migrator_db_url=staging_db,
                redis_url=staging_redis,
            )
            + _default_secrets_bundle(
                "production",
                db_url=prod_db,
                migrator_db_url=prod_db,
                redis_url=prod_redis,
            )
        ),
    }
    case_dir = tmp_path / case_name
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode != 0, (
        f"Gate MUST fail closed on {case_name}; got exit 0.\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    combined = (proc.stdout + proc.stderr).lower()
    if expect_shared:
        assert "shares verified" in combined, (
            f"Expected shared verified endpoint error for {case_name}, got: {combined}"
        )
    else:
        assert "cannot verify" in combined or "cannot prove" in combined, (
            f"Expected unprovable identity error for {case_name}, got: {combined}"
        )


def test_backend_isolation_passes_for_distinct_canonical_ipv6_with_pod_generation_proof(
    tmp_path: Path,
) -> None:
    """Positive control: distinct canonical IPv6 backends + valid pod-generation proof MUST pass."""
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    prod_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "100",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    prod_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=prod_ann,
    )
    prod_dep["spec"]["template"]["spec"]["containers"] = _valid_api_containers()
    state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_dep,
        ],
        "pods": [
            _make_pod(
                "production",
                "research-api-prod-1",
                annotations=prod_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_api_containers(),
            )
        ],
        "hpas": [_make_hpa("production")],
        "jobs": [],
        "services": [],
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
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
            + _default_secrets_bundle(
                "production",
                db_url="postgresql+asyncpg://u2:p2@[2001:db8::2]:5432/prod",
                redis_url="redis://:p2@[2001:db8::12]:6379/0",
            )
        ),
    }
    bin_dir, _, _ = _write_stub_kubectl(tmp_path / "distinct_ipv6", state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        tmp_path / "distinct_ipv6",
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode == 0, (
        f"Distinct canonical IPv6 + fresh pod generation should pass:\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


# ---------------------------------------------------------------------------
# Finding 3: Peer Secret freshness does not prove running pods' envFrom values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        (
            "missing_pod_secret_rv_annotation",
            {},
            {"annotations": None},
            "200",
            [],
            [],
        ),
        (
            "stale_pod_secret_rv_after_secret_refresh",
            {},
            {
                "annotations": {
                    "cerebro.research-platform.io/secrets-resource-version": "199",
                    "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
                }
            },
            "200",
            [],
            [],
        ),
        (
            "pod_created_before_es_refresh_time",
            {},
            {"creation_timestamp": "2026-12-03T09:55:00Z"},
            "200",
            [],
            [],
        ),
        (
            "stale_deployment_template_secret_rv",
            {
                "template_annotations": {
                    "cerebro.research-platform.io/secrets-resource-version": "199",
                    "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
                }
            },
            {},
            "200",
            [],
            [],
        ),
        (
            "deployment_observed_generation_lags_generation",
            {"generation": 3, "observed_generation": 2},
            {},
            "200",
            [],
            [],
        ),
        (
            "peer_pod_overrides_database_url_inline",
            {},
            {
                "containers": [
                    {
                        "name": "api",
                        "env": [
                            {
                                "name": "DATABASE_URL",
                                "value": "postgresql+asyncpg://u:p@[2001:db8::1]:5432/staging",
                            }
                        ],
                    }
                ]
            },
            "200",
            [],
            [],
        ),
        (
            "peer_active_migration_job_lacks_mig_secret_rv",
            {},
            {},
            "200",
            [_make_job("production", active=1)],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-old",
                    labels={"app": "research-db-migrate"},
                    annotations=None,
                )
            ],
        ),
    ],
)
def test_peer_isolation_fails_closed_when_running_pods_lack_current_secret_generation_evidence(
    tmp_path: Path,
    case: tuple[
        str,
        dict[str, Any],
        dict[str, Any],
        str,
        list[dict[str, Any]],
        list[dict[str, Any]],
    ],
) -> None:
    """A refreshed peer Secret never proves running pods' envFrom values without matching pod-generation evidence."""
    case_name, dep_override, pod_override, secret_rv, extra_jobs, extra_pods = case
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    matching_ann = {
        "cerebro.research-platform.io/secrets-resource-version": secret_rv,
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    dep_kwargs: dict[str, Any] = {
        "replicas": 3,
        "status_replicas": 3,
        "template_annotations": matching_ann,
        **dep_override,
    }
    pod_kwargs: dict[str, Any] = {
        "annotations": matching_ann,
        "creation_timestamp": "2026-12-03T10:05:00Z",
        **pod_override,
    }
    state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            _make_deployment("production", **dep_kwargs),
        ],
        "pods": [
            _make_pod("production", "research-api-prod-1", **pod_kwargs),
            *extra_pods,
        ],
        "hpas": [_make_hpa("production")],
        "jobs": extra_jobs,
        "services": [],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle(
                "production",
                store_name="prod-secret-store",
                key_prefix="prod-only",
                refresh_time="2026-12-03T10:00:00Z",
            )
        ),
        "secrets": (
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
            + _default_secrets_bundle(
                "production",
                db_url="postgresql+asyncpg://u2:p2@[2001:db8::2]:5432/prod",
                redis_url="redis://:p2@[2001:db8::12]:6379/0",
                resource_version=secret_rv,
            )
        ),
    }
    case_dir = tmp_path / case_name
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode != 0, (
        f"Gate MUST fail closed on {case_name} when peer running pods lack fresh Secret generation proof!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


# ---------------------------------------------------------------------------
# Finding 4: Runtime DATABASE_URL and MIGRATION_DATABASE_URL must point to same actual DB
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target_spec",
    [
        ("deploy-staging", "Deploy to staging", "staging"),
        ("deploy-production", "Deploy new version", "production"),
    ],
)
@pytest.mark.parametrize(
    "db_case",
    [
        (
            "same_host_different_database_name",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research_app",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research_other",
            False,
        ),
        (
            "same_host_different_database_case",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/Research",
            False,
        ),
        (
            "different_host_same_database_name",
            "postgresql+asyncpg://cerebro_app:p1@prod-db-1:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db-2:5432/research",
            False,
        ),
        (
            "conflicting_path_and_dbname_query_param",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?dbname=other",
            False,
        ),
        (
            "same_cloudsql_socket_different_database",
            "postgresql+asyncpg://cerebro_app:p1@/research_a?host=/cloudsql/proj:us-central1:inst",
            "postgresql://cerebro_migrator:p2@/research_b?host=/cloudsql/proj:us-central1:inst",
            False,
        ),
        (
            "same_db_via_k8s_service_alias_and_different_driver",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db.{ns}.svc.cluster.local:5432/research?sslmode=require",
            True,
        ),
        (
            "same_db_via_compressed_vs_expanded_ipv6",
            "postgresql+asyncpg://cerebro_app:p1@[2001:db8::1]:5432/research",
            "postgresql://cerebro_migrator:p2@[2001:0db8:0000:0000:0000:0000:0000:0001]:5432/?dbname=research",
            True,
        ),
    ],
)
def test_migrator_gate_requires_runtime_and_migration_urls_to_match_exact_database(
    tmp_path: Path,
    target_spec: tuple[str, str, str],
    db_case: tuple[str, str, str, bool],
) -> None:
    """DATABASE_URL and MIGRATION_DATABASE_URL must resolve to the same PostgreSQL server AND exact same database name before running migrations."""
    job_name, step_match, namespace = target_spec
    case_name, app_db, mig_db, should_pass = db_case
    cd = _load_cd()
    deploy_step = _step_by_name(cd, job_name, step_match)
    rendered = _render_k8s_manifest(tmp_path, namespace)

    state = {
        "namespaces": [namespace],
        "deployments": [
            _make_deployment(
                namespace,
                replicas=0,
                extra_env=[{"name": "SKIP_MIGRATIONS", "value": "1"}],
            )
        ],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "services": [],
        "externalsecrets": _default_external_secrets_bundle(
            namespace, refresh_time="2026-12-03T10:00:00Z"
        ),
        "secrets": _default_secrets_bundle(
            namespace,
            db_url=app_db.format(ns=namespace),
            migrator_db_url=mig_db.format(ns=namespace),
        ),
        "refresh_behavior": "advance",
        "job_behavior": "complete",
    }
    case_dir = tmp_path / f"{namespace}-{case_name}"
    bin_dir, _, log_file = _write_stub_kubectl(case_dir, state)
    proc, outputs = _run_bash_step(
        deploy_step["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": namespace,
            "RENDERED_MANIFEST": str(rendered),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true"
            if namespace == "staging"
            else "false",
        },
    )
    calls = _read_calls(log_file)
    if should_pass:
        assert proc.returncode == 0, (
            f"{job_name} should pass for matching runtime/migrator DB ({case_name}):\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    else:
        assert proc.returncode != 0, (
            f"{job_name} MUST fail closed when DATABASE_URL and MIGRATION_DATABASE_URL differ ({case_name})!\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
        combined = (proc.stdout + proc.stderr).lower()
        assert "migration_database_url" in combined or "database_url" in combined, (
            f"{job_name} must fail specifically on DATABASE_URL vs MIGRATION_DATABASE_URL parity "
            f"for {case_name}; got:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )
        assert outputs.get("deployment_applied") != "true"
        assert not [
            c for c in calls if c["cmd"] == "apply" and "Job" in c.get("kinds", [])
        ], f"{job_name} must NOT run Job/research-db-migrate on {case_name}"
        assert not [
            c
            for c in calls
            if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
        ], f"{job_name} must NOT apply Deployment/research-api on {case_name}"


# ---------------------------------------------------------------------------
# Finding 5: Recheck peer and target fence after migration wait immediately before API apply
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target_spec",
    [
        ("deploy-staging", "Deploy to staging", "staging", "production"),
        ("deploy-production", "Deploy new version", "production", "staging"),
    ],
)
@pytest.mark.parametrize(
    ("race_label", "injection_builder"),
    [
        (
            "peer_pod_scales_up_during_migration_wait",
            lambda _t, p: {"pods": [_make_pod(p, f"research-api-{p}-raced")]},
        ),
        (
            "peer_hpa_added_during_migration_wait",
            lambda _t, p: {"hpas": [_make_hpa(p)]},
        ),
        (
            "target_pod_appears_during_migration_wait",
            lambda t, _p: {"pods": [_make_pod(t, f"research-api-{t}-raced")]},
        ),
    ],
)
def test_deploy_rechecks_peer_and_target_fence_after_migration_wait_before_api_apply(
    tmp_path: Path,
    target_spec: tuple[str, str, str, str],
    race_label: str,
    injection_builder: Any,
) -> None:
    """If a peer namespace sharing the backend or target namespace breaks fence during migration wait, API apply MUST fail closed."""
    job_name, step_match, target_ns, peer_ns = target_spec
    cd = _load_cd()
    deploy_step = _step_by_name(cd, job_name, step_match)
    rendered = _render_k8s_manifest(tmp_path, target_ns)

    state = {
        "namespaces": [target_ns, peer_ns],
        "deployments": [
            _make_deployment(
                target_ns,
                replicas=0,
                extra_env=[{"name": "SKIP_MIGRATIONS", "value": "1"}],
            ),
            _make_deployment(peer_ns, replicas=0),
        ],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "services": [],
        "externalsecrets": (
            _default_external_secrets_bundle(target_ns)
            + _default_external_secrets_bundle(peer_ns)
        ),
        "secrets": (
            _default_secrets_bundle(target_ns) + _default_secrets_bundle(peer_ns)
        ),
        "refresh_behavior": "advance",
        "job_behavior": "complete",
        "inject_after_migration_wait": injection_builder(target_ns, peer_ns),
    }
    case_dir = tmp_path / f"{target_ns}-{race_label}"
    bin_dir, _, log_file = _write_stub_kubectl(case_dir, state)
    proc, outputs = _run_bash_step(
        deploy_step["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": target_ns,
            "RENDERED_MANIFEST": str(rendered),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true"
            if target_ns == "staging"
            else "false",
        },
    )
    assert proc.returncode != 0, (
        f"{job_name} MUST fail closed when {race_label} occurs during migration wait!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert outputs.get("deployment_applied") != "true"
    calls = _read_calls(log_file)
    assert any(
        c["cmd"] == "wait" and any("--for=condition=complete" in a for a in c["argv"])
        for c in calls
    ), "Migration wait must have run before post-migration recheck triggered"
    assert not [
        c for c in calls if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    ], f"{job_name} must NEVER apply Deployment/research-api when {race_label} occurs"


@pytest.mark.parametrize(
    ("job_name", "step_match", "target_ns", "peer_ns"),
    [
        ("deploy-staging", "Deploy to staging", "staging", "production"),
        ("deploy-production", "Deploy new version", "production", "staging"),
    ],
)
def test_post_migration_recheck_allows_completed_target_migration_pod_when_peer_stays_fenced(
    tmp_path: Path,
    job_name: str,
    step_match: str,
    target_ns: str,
    peer_ns: str,
) -> None:
    """Positive control: completed Succeeded Job/research-db-migrate pod in target_ns must NOT trip post-migration recheck."""
    cd = _load_cd()
    deploy_step = _step_by_name(cd, job_name, step_match)
    rendered = _render_k8s_manifest(tmp_path, target_ns)

    state = {
        "namespaces": [target_ns, peer_ns],
        "deployments": [
            _make_deployment(
                target_ns,
                replicas=0,
                extra_env=[{"name": "SKIP_MIGRATIONS", "value": "1"}],
            ),
            _make_deployment(peer_ns, replicas=0),
        ],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "services": [],
        "externalsecrets": (
            _default_external_secrets_bundle(target_ns)
            + _default_external_secrets_bundle(peer_ns)
        ),
        "secrets": (
            _default_secrets_bundle(target_ns) + _default_secrets_bundle(peer_ns)
        ),
        "refresh_behavior": "advance",
        "job_behavior": "complete",
        "create_completed_migration_pod": True,
    }
    case_dir = tmp_path / f"{target_ns}-post-mig-ok"
    bin_dir, _, log_file = _write_stub_kubectl(case_dir, state)
    proc, outputs = _run_bash_step(
        deploy_step["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": target_ns,
            "RENDERED_MANIFEST": str(rendered),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true"
            if target_ns == "staging"
            else "false",
        },
    )
    assert proc.returncode == 0, (
        f"{job_name} should pass post-migration recheck with completed Succeeded migration pod:\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    if job_name == "deploy-production":
        assert outputs.get("deployment_applied") == "true"
    calls = _read_calls(log_file)
    wait_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "wait"
        and any("--for=condition=complete" in a for a in c["argv"])
    )
    dep_apply_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    )
    # Prove a cluster-wide peer check actually ran AFTER migration wait and BEFORE Deployment apply!
    post_wait_peer_checks = [
        i
        for i, c in enumerate(calls)
        if wait_idx < i < dep_apply_idx
        and c["cmd"] == "get"
        and c.get("all_ns") is True
    ]
    assert post_wait_peer_checks, (
        f"{job_name} must re-query cluster-wide peer resources AFTER migration wait and BEFORE API Deployment apply"
    )


# ---------------------------------------------------------------------------
# Wave A (N13 deployment remediation):
# 1. GitHub Actions 21,000-char per-step `run` limit & checked-in script entrypoints
# 2. SQLAlchemy asyncpg `?database=` / routing query key parity rejection
# ---------------------------------------------------------------------------

GITHUB_ACTIONS_MAX_STEP_RUN_CHARS = 21_000
GATE_SCRIPT_PATH = REPO_ROOT / "scripts" / "cd_cutover_gate.py"
DEPLOY_SCRIPT_PATH = REPO_ROOT / "scripts" / "cd_deploy.py"


def test_cd_workflow_run_steps_stay_within_github_actions_21000_char_limit() -> None:
    """Every GitHub Actions `run` block in cd.yml must stay within the documented 21,000-character per-step limit and delegate gate/deploy logic to checked-in scripts."""
    cd = _load_cd()
    oversized: list[tuple[str, str, int]] = []
    for job_id, job in cd.get("jobs", {}).items():
        for idx, step in enumerate(job.get("steps", [])):
            run_block = step.get("run")
            if (
                isinstance(run_block, str)
                and len(run_block) > GITHUB_ACTIONS_MAX_STEP_RUN_CHARS
            ):
                oversized.append(
                    (job_id, str(step.get("name", f"step[{idx}]")), len(run_block))
                )
    assert not oversized, (
        f"GitHub Actions run steps exceed {GITHUB_ACTIONS_MAX_STEP_RUN_CHARS} chars: {oversized}"
    )

    assert GATE_SCRIPT_PATH.is_file(), (
        "Shared cutover gate script scripts/cd_cutover_gate.py must be checked in"
    )
    assert DEPLOY_SCRIPT_PATH.is_file(), (
        "Shared deployment script scripts/cd_deploy.py must be checked in"
    )

    for job_id, gate_sub, deploy_sub, expected_timeout, expect_applied_flag in (
        (
            "deploy-staging",
            "Fail-closed staging cutover",
            "Deploy to staging",
            "5m",
            False,
        ),
        (
            "deploy-production",
            "Fail-closed cutover gate",
            "Deploy new version",
            "10m",
            True,
        ),
    ):
        gate_run = _step_by_name(cd, job_id, gate_sub)["run"]
        deploy_run = _step_by_name(cd, job_id, deploy_sub)["run"]
        assert "scripts/cd_cutover_gate.py" in gate_run
        assert "scripts/cd_deploy.py" in deploy_run
        assert f"--rollout-timeout {expected_timeout}" in deploy_run
        if expect_applied_flag:
            assert "--emit-deployment-applied" in deploy_run
        else:
            assert "--emit-deployment-applied" not in deploy_run


@pytest.mark.parametrize(
    ("namespace", "rollout_timeout", "emit_applied"),
    [
        ("staging", "5m", False),
        ("production", "10m", True),
    ],
)
def test_checked_in_cd_script_entrypoints_work_directly_for_staging_and_production(
    tmp_path: Path,
    namespace: str,
    rollout_timeout: str,
    emit_applied: bool,
) -> None:
    """Checked-in scripts/cd_cutover_gate.py and scripts/cd_deploy.py must work when invoked directly as CLI entrypoints."""
    assert GATE_SCRIPT_PATH.is_file()
    assert DEPLOY_SCRIPT_PATH.is_file()

    rendered = _render_k8s_manifest(tmp_path, namespace)
    state = {
        "namespaces": [namespace],
        "deployments": [
            _make_deployment(
                namespace,
                replicas=0,
                extra_env=[{"name": "SKIP_MIGRATIONS", "value": "1"}],
            )
        ],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "services": [],
        "externalsecrets": _default_external_secrets_bundle(
            namespace, refresh_time="2026-12-03T10:00:00Z"
        ),
        "secrets": _default_secrets_bundle(namespace),
        "refresh_behavior": "advance",
        "job_behavior": "complete",
    }

    base_env = {
        "TARGET_NAMESPACE": namespace,
        "RENDERED_MANIFEST": str(rendered),
        "CONFIRM_DRAINED_CUTOVER": "true",
        "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
        "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true"
        if namespace == "staging"
        else "false",
        "REQUIRE_SECRET_DIGEST_PROOF": "0",
    }

    # 1. Direct gate entrypoint fails closed when confirm_drained_cutover != true.
    gate_fail_dir = tmp_path / f"{namespace}-gate-fail"
    bin_dir, _, _ = _write_stub_kubectl(gate_fail_dir, state)
    proc_fail, _ = _run_bash_step(
        "python3 scripts/cd_cutover_gate.py",
        bin_dir,
        gate_fail_dir,
        {**base_env, "CONFIRM_DRAINED_CUTOVER": "false"},
    )
    assert proc_fail.returncode != 0
    assert "confirm_drained_cutover" in (proc_fail.stdout + proc_fail.stderr).lower()

    # 2. Direct gate entrypoint passes when fenced and confirmed.
    gate_ok_dir = tmp_path / f"{namespace}-gate-ok"
    bin_dir, _, _ = _write_stub_kubectl(gate_ok_dir, state)
    proc_ok, _ = _run_bash_step(
        "python3 scripts/cd_cutover_gate.py",
        bin_dir,
        gate_ok_dir,
        base_env,
    )
    assert proc_ok.returncode == 0, (
        f"Direct gate script failed for {namespace}:\nstdout={proc_ok.stdout}\nstderr={proc_ok.stderr}"
    )

    # 3. Direct deploy entrypoint enforces ordering, rollout timeout, and deployment_applied output flag.
    deploy_dir = tmp_path / f"{namespace}-deploy-ok"
    bin_dir, _, log_file = _write_stub_kubectl(deploy_dir, state)
    deploy_cmd = f"python3 scripts/cd_deploy.py --rollout-timeout {rollout_timeout}"
    if emit_applied:
        deploy_cmd += " --emit-deployment-applied"
    proc_dep, outputs = _run_bash_step(
        deploy_cmd,
        bin_dir,
        deploy_dir,
        base_env,
    )
    assert proc_dep.returncode == 0, (
        f"Direct deploy script failed for {namespace}:\nstdout={proc_dep.stdout}\nstderr={proc_dep.stderr}"
    )
    if emit_applied:
        assert outputs.get("deployment_applied") == "true"
    else:
        assert "deployment_applied" not in outputs

    calls = _read_calls(log_file)
    rollout_calls = [c for c in calls if c["cmd"] == "rollout"]
    assert len(rollout_calls) == 1
    assert f"--timeout={rollout_timeout}" in rollout_calls[0]["argv"]


def test_sqlalchemy_asyncpg_driver_targets_query_database_override() -> None:
    """Prove via real SQLAlchemy PGDialect_asyncpg that /research vs /research?database=archive targets different databases."""
    from sqlalchemy.dialects.postgresql import asyncpg as sa_asyncpg
    from sqlalchemy.engine import make_url

    runtime_raw = "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research"
    migration_raw = (
        "postgresql://cerebro_migrator:p2@prod-db:5432/research?database=archive"
    )
    # Match alembic/env.py normalization of postgresql:// -> postgresql+asyncpg://.
    migration_effective = migration_raw.replace(
        "postgresql://", "postgresql+asyncpg://", 1
    )

    dialect = sa_asyncpg.PGDialect_asyncpg()
    _, runtime_params = dialect.create_connect_args(make_url(runtime_raw))
    _, migration_params = dialect.create_connect_args(make_url(migration_effective))
    assert runtime_params["database"] == "research"
    assert migration_params["database"] == "archive"
    assert runtime_params["database"] != migration_params["database"]


@pytest.mark.parametrize(
    "target_spec",
    [
        (
            "deploy-staging",
            "Deploy to staging",
            "Fail-closed staging cutover",
            "staging",
        ),
        (
            "deploy-production",
            "Deploy new version",
            "Fail-closed cutover gate",
            "production",
        ),
    ],
)
@pytest.mark.parametrize(
    ("case_name", "app_db", "mig_db"),
    [
        (
            "migration_query_database_override",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?database=archive",
        ),
        (
            "migration_asyncpg_query_database_override",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql+asyncpg://cerebro_migrator:p2@prod-db:5432/research?database=archive",
        ),
        (
            "runtime_query_database_override",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research?database=archive",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research",
        ),
        (
            "migration_query_database_same_name_ambiguous_across_drivers",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?database=research",
        ),
        (
            "migration_query_database_uppercase_key",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?DATABASE=archive",
        ),
        (
            "migration_query_dsn_override",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?dsn=postgresql://u:p@other-db:5432/archive",
        ),
        (
            "migration_query_service_override",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?service=archive_pg",
        ),
        (
            "migration_query_servicefile_override",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?servicefile=/etc/pg_service.conf",
        ),
        (
            "migration_query_port_override_with_netloc",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?port=6432",
        ),
        (
            "migration_query_host_override_with_netloc",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?host=prod-db",
        ),
        (
            "migration_query_server_settings_override",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?server_settings=search_path=archive",
        ),
        (
            "migration_query_target_session_attrs",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research?target_session_attrs=read-only",
        ),
        (
            "migration_duplicate_dbname_query_param",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/?dbname=research&dbname=archive",
        ),
        (
            "migration_duplicate_dbname_query_param_last_matches",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/?dbname=archive&dbname=research",
        ),
        (
            "migration_url_fragment_rejected",
            "postgresql+asyncpg://cerebro_app:p1@prod-db:5432/research",
            "postgresql://cerebro_migrator:p2@prod-db:5432/research#archive",
        ),
    ],
)
def test_migrator_parity_gate_rejects_asyncpg_database_override_and_routing_query_keys(
    tmp_path: Path,
    target_spec: tuple[str, str, str, str],
    case_name: str,
    app_db: str,
    mig_db: str,
) -> None:
    """Parity gate must reject ?database= overrides and unsafe driver routing query keys before Job/research-db-migrate applies."""
    job_name, deploy_sub, gate_sub, namespace = target_spec
    cd = _load_cd()
    deploy_step = _step_by_name(cd, job_name, deploy_sub)
    gate_step = _step_by_name(cd, job_name, gate_sub)
    rendered = _render_k8s_manifest(tmp_path, namespace)

    state = {
        "namespaces": [namespace],
        "deployments": [
            _make_deployment(
                namespace,
                replicas=0,
                extra_env=[{"name": "SKIP_MIGRATIONS", "value": "1"}],
            )
        ],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "services": [],
        "externalsecrets": _default_external_secrets_bundle(
            namespace, refresh_time="2026-12-03T10:00:00Z"
        ),
        "secrets": _default_secrets_bundle(
            namespace,
            db_url=app_db,
            migrator_db_url=mig_db,
        ),
        "refresh_behavior": "advance",
        "job_behavior": "complete",
    }
    step_env = {
        "TARGET_NAMESPACE": namespace,
        "RENDERED_MANIFEST": str(rendered),
        "CONFIRM_DRAINED_CUTOVER": "true",
        "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
        "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true"
        if namespace == "staging"
        else "false",
    }

    # 1. Deploy step MUST fail closed before migration Job or API Deployment applies.
    deploy_dir = tmp_path / f"{namespace}-{case_name}-deploy"
    bin_dir, _, log_file = _write_stub_kubectl(deploy_dir, state)
    proc, outputs = _run_bash_step(deploy_step["run"], bin_dir, deploy_dir, step_env)
    assert proc.returncode != 0, (
        f"{job_name} deploy step MUST fail closed on {case_name}!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    combined = (proc.stdout + proc.stderr).lower()
    assert "migration_database_url" in combined or "database_url" in combined, (
        f"Expected DATABASE_URL/MIGRATION_DATABASE_URL error for {case_name}; got:\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert outputs.get("deployment_applied") != "true"
    calls = _read_calls(log_file)
    assert not [
        c for c in calls if c["cmd"] == "apply" and "Job" in c.get("kinds", [])
    ], f"{job_name} must NOT apply Job/research-db-migrate on {case_name}"
    assert not [
        c for c in calls if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    ], f"{job_name} must NOT apply Deployment/research-api on {case_name}"

    # 2. Pre-deploy gate step MUST also fail closed when target secrets are already present with an unsafe URL.
    gate_dir = tmp_path / f"{namespace}-{case_name}-gate"
    bin_dir_g, _, _ = _write_stub_kubectl(gate_dir, state)
    proc_gate, _ = _run_bash_step(
        gate_step["run"],
        bin_dir_g,
        gate_dir,
        {**step_env, "REQUIRE_SECRET_DIGEST_PROOF": "0"},
    )
    assert proc_gate.returncode != 0, (
        f"{job_name} pre-deploy gate MUST also fail closed on {case_name} when secrets exist!\n"
        f"stdout={proc_gate.stdout}\nstderr={proc_gate.stderr}"
    )


def test_parse_pg_target_unit_accepts_clean_urls_and_rejects_routing_overrides() -> (
    None
):
    """Direct unit checks on scripts/cd_cutover_gate.parse_pg_target edge cases."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "cd_cutover_gate_unit", GATE_SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cd_cutover_gate_unit"] = mod
    try:
        spec.loader.exec_module(mod)
        cluster = mod.ClusterIndex(
            known_namespaces=frozenset({"production"}),
            services_by_key={},
            services_by_ip={},
        )

        # Valid canonical forms.
        ok_netloc = mod.parse_pg_target(
            "postgresql+asyncpg://u:p@10.0.0.5:5432/research?sslmode=require",
            "production",
            cluster,
        )
        assert ok_netloc is not None and ok_netloc["dbname"] == "research"

        ok_cloudsql = mod.parse_pg_target(
            "postgresql+asyncpg://u:p@/research?host=/cloudsql/proj:us-central1:inst",
            "production",
            cluster,
        )
        assert ok_cloudsql is not None and ok_cloudsql["dbname"] == "research"

        ok_query_host_port = mod.parse_pg_target(
            "postgresql://u:p@/research?host=10.0.0.5&port=5432",
            "production",
            cluster,
        )
        assert ok_query_host_port is not None
        assert ok_query_host_port["primary"] == ok_netloc["primary"]

        # Disallowed routing/override/malformed forms must all return None.
        rejected_urls = [
            "postgresql+asyncpg://u:p@10.0.0.5:5432/research?database=archive",
            "postgresql://u:p@10.0.0.5:5432/research?database=research",
            "postgresql://u:p@10.0.0.5:5432/research?dsn=postgresql://u:p@10.0.0.9:5432/archive",
            "postgresql://u:p@10.0.0.5:5432/research?service=archive",
            "postgresql://u:p@10.0.0.5:5432/research?servicefile=/etc/pg_service.conf",
            "postgresql://u:p@10.0.0.5:5432/research?target_session_attrs=read-only",
            "postgresql://u:p@10.0.0.5:5432/research?server_settings=search_path=other",
            "postgresql://u:p@10.0.0.5:5432/research?load_balance_hosts=random",
            "postgresql://u:p@10.0.0.5:5432/research?port=6432",
            "postgresql://u:p@10.0.0.5:5432/research?host=10.0.0.5",
            "postgresql://u:p@10.0.0.5:5432/research?hostaddr=10.0.0.5",
            "postgresql://u:p@/research?host=10.0.0.5&port=abc",
            "postgresql://u:p@/research?host=10.0.0.5&port=5432,6432",
            "postgresql://u:p@10.0.0.5:5432/?dbname=",
            "postgresql://u:p@10.0.0.5:5432/?dbname=archive&dbname=research",
            "postgresql://u:p@10.0.0.5:5432/research?currentSchema=app&currentschema=other",
            "postgresql://u:p@10.0.0.5:5432/research#archive",
        ]
        for bad_url in rejected_urls:
            assert mod.parse_pg_target(bad_url, "production", cluster) is None, (
                f"parse_pg_target must reject {bad_url!r}"
            )
    finally:
        sys.modules.pop("cd_cutover_gate_unit", None)


# ---------------------------------------------------------------------------
# Wave B (N13 deployment remediation):
# 1. Service selector overlap, resolved Endpoints/EndpointSlices, named vs numeric targetPort
# 2. Effective env-source precedence for DATABASE_URL / REDIS_URL / MIGRATION_DATABASE_URL
# ---------------------------------------------------------------------------


def _valid_api_containers() -> list[dict[str, Any]]:
    return [
        {
            "name": "api",
            "env": [{"name": "SKIP_MIGRATIONS", "value": "1"}],
            "envFrom": [
                {"configMapRef": {"name": "research-platform-config"}},
                {"secretRef": {"name": "research-platform-secrets"}},
            ],
        }
    ]


def _valid_mig_containers() -> list[dict[str, Any]]:
    return [
        {
            "name": "migrate",
            "envFrom": [
                {"secretRef": {"name": "research-platform-migration-secrets"}},
            ],
        }
    ]


def _make_backend_pod(
    namespace: str,
    name: str,
    *,
    labels: dict[str, str],
    pod_ip: str,
    ports: list[dict[str, Any]] | None = None,
    uid: str | None = None,
    phase: str = "Running",
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "name": name,
        "namespace": namespace,
        "labels": dict(labels),
    }
    if uid is not None:
        meta["uid"] = uid
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": meta,
        "spec": {
            "containers": [
                {
                    "name": "db",
                    "ports": list(ports or []),
                }
            ]
        },
        "status": {
            "phase": phase,
            "podIP": pod_ip,
            "podIPs": [{"ip": pod_ip}],
        },
    }


def _make_job_with_template(
    namespace: str,
    *,
    name: str = "research-db-migrate",
    active: int = 1,
    template_annotations: dict[str, str] | None = None,
    containers: list[dict[str, Any]] | None = None,
    init_containers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tpl_meta: dict[str, Any] = {"labels": {"app": "research-db-migrate"}}
    if template_annotations is not None:
        tpl_meta["annotations"] = dict(template_annotations)
    tpl_spec: dict[str, Any] = {}
    if containers is not None:
        tpl_spec["containers"] = containers
    if init_containers is not None:
        tpl_spec["initContainers"] = init_containers
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {"app": "research-db-migrate"},
        },
        "spec": {
            "template": {
                "metadata": tpl_meta,
                "spec": tpl_spec,
            }
        },
        "status": {"active": active, "succeeded": 0, "failed": 0},
    }


def _isolated_redis_services_and_endpoints() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]]
]:
    services = [
        _make_service(
            "staging",
            "staging-redis",
            selector={"app": "staging-redis"},
            port=6379,
            cluster_ip="10.96.1.11",
        ),
        _make_service(
            "production",
            "prod-redis",
            selector={"app": "prod-redis"},
            port=6379,
            cluster_ip="10.96.2.11",
        ),
    ]
    endpoints = [
        _make_endpoints(
            "staging",
            "staging-redis",
            addresses=[
                {
                    "ip": "10.244.1.11",
                    "targetRef": {
                        "kind": "Pod",
                        "namespace": "staging",
                        "name": "staging-redis-0",
                    },
                }
            ],
            ports=[{"port": 6379, "protocol": "TCP"}],
        ),
        _make_endpoints(
            "production",
            "prod-redis",
            addresses=[
                {
                    "ip": "10.244.2.11",
                    "targetRef": {
                        "kind": "Pod",
                        "namespace": "production",
                        "name": "prod-redis-0",
                    },
                }
            ],
            ports=[{"port": 6379, "protocol": "TCP"}],
        ),
    ]
    return services, endpoints


@pytest.mark.parametrize(
    "case",
    [
        (
            "same_ns_subset_selectors_overlapping_pod_via_endpoints",
            "postgresql+asyncpg://u1:p1@stg-pg.data.svc.cluster.local:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-pg.data.svc.cluster.local:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "data",
                    "stg-pg",
                    selector={"app": "postgres"},
                    port=5432,
                    cluster_ip="10.96.10.1",
                ),
                _make_service(
                    "data",
                    "prod-pg",
                    selector={"app": "postgres", "role": "primary"},
                    port=5432,
                    cluster_ip="10.96.10.2",
                ),
            ],
            [
                _make_endpoints(
                    "data",
                    "stg-pg",
                    addresses=[
                        {
                            "ip": "10.244.0.10",
                            "targetRef": {
                                "kind": "Pod",
                                "namespace": "data",
                                "name": "postgres-0",
                                "uid": "uid-pg-0",
                            },
                        }
                    ],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
                _make_endpoints(
                    "data",
                    "prod-pg",
                    addresses=[
                        {
                            "ip": "10.244.0.10",
                            "targetRef": {
                                "kind": "Pod",
                                "namespace": "data",
                                "name": "postgres-0",
                                "uid": "uid-pg-0",
                            },
                        }
                    ],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
            ],
            [],
            [
                _make_backend_pod(
                    "data",
                    "postgres-0",
                    labels={"app": "postgres", "role": "primary"},
                    pod_ip="10.244.0.10",
                    ports=[{"name": "pg", "containerPort": 5432, "protocol": "TCP"}],
                    uid="uid-pg-0",
                )
            ],
            True,
        ),
        (
            "same_ns_orthogonal_selectors_overlapping_live_pod",
            "postgresql+asyncpg://u1:p1@stg-pg.data.svc.cluster.local:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-pg.data.svc.cluster.local:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "data",
                    "stg-pg",
                    selector={"app": "postgres"},
                    port=5432,
                    cluster_ip="10.96.10.1",
                ),
                _make_service(
                    "data",
                    "prod-pg",
                    selector={"tier": "db"},
                    port=5432,
                    cluster_ip="10.96.10.2",
                ),
            ],
            [],
            [],
            [
                _make_backend_pod(
                    "data",
                    "postgres-0",
                    labels={"app": "postgres", "tier": "db"},
                    pod_ip="10.244.0.10",
                    ports=[{"name": "pg", "containerPort": 5432, "protocol": "TCP"}],
                )
            ],
            True,
        ),
        (
            "same_ns_overlapping_selectors_disjoint_current_endpoints",
            "postgresql+asyncpg://u1:p1@stg-pg.data.svc.cluster.local:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-pg.data.svc.cluster.local:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "data",
                    "stg-pg",
                    selector={"app": "postgres"},
                    port=5432,
                    cluster_ip="10.96.10.1",
                ),
                _make_service(
                    "data",
                    "prod-pg",
                    selector={"tier": "db"},
                    port=5432,
                    cluster_ip="10.96.10.2",
                ),
            ],
            [
                _make_endpoints(
                    "data",
                    "stg-pg",
                    addresses=[
                        {
                            "ip": "10.244.0.10",
                            "targetRef": {
                                "kind": "Pod",
                                "namespace": "data",
                                "name": "postgres-a",
                            },
                        }
                    ],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
                _make_endpoints(
                    "data",
                    "prod-pg",
                    addresses=[
                        {
                            "ip": "10.244.0.11",
                            "targetRef": {
                                "kind": "Pod",
                                "namespace": "data",
                                "name": "postgres-b",
                            },
                        }
                    ],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
            ],
            [],
            [],
            False,
        ),
        (
            "same_ns_named_vs_numeric_target_port_same_pod",
            "postgresql+asyncpg://u1:p1@stg-pg.data.svc.cluster.local:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-pg.data.svc.cluster.local:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "data",
                    "stg-pg",
                    selector={"app": "postgres"},
                    port=5432,
                    target_port="pg",
                    port_name="postgres",
                    cluster_ip="10.96.10.1",
                ),
                _make_service(
                    "data",
                    "prod-pg",
                    selector={"app": "postgres"},
                    port=5432,
                    target_port=5432,
                    port_name="postgres",
                    cluster_ip="10.96.10.2",
                ),
            ],
            [
                _make_endpoints(
                    "data",
                    "stg-pg",
                    addresses=[
                        {
                            "ip": "10.244.0.10",
                            "targetRef": {
                                "kind": "Pod",
                                "namespace": "data",
                                "name": "postgres-0",
                            },
                        }
                    ],
                    ports=[{"name": "postgres", "port": 5432, "protocol": "TCP"}],
                ),
                _make_endpoints(
                    "data",
                    "prod-pg",
                    addresses=[
                        {
                            "ip": "10.244.0.10",
                            "targetRef": {
                                "kind": "Pod",
                                "namespace": "data",
                                "name": "postgres-0",
                            },
                        }
                    ],
                    ports=[{"name": "postgres", "port": 5432, "protocol": "TCP"}],
                ),
            ],
            [],
            [],
            True,
        ),
        (
            "same_ns_named_target_port_without_endpoints_unprovable",
            "postgresql+asyncpg://u1:p1@stg-pg.data.svc.cluster.local:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-pg.data.svc.cluster.local:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "data",
                    "stg-pg",
                    selector={"app": "stg-postgres"},
                    port=5432,
                    target_port="pg",
                    cluster_ip="10.96.10.1",
                ),
                _make_service(
                    "data",
                    "prod-pg",
                    selector={"app": "prod-postgres"},
                    port=5432,
                    target_port=5432,
                    cluster_ip="10.96.10.2",
                ),
            ],
            [
                _make_endpoints(
                    "data",
                    "prod-pg",
                    addresses=[
                        {
                            "ip": "10.244.0.11",
                            "targetRef": {
                                "kind": "Pod",
                                "namespace": "data",
                                "name": "prod-postgres-0",
                            },
                        }
                    ],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
            ],
            [],
            [],
            False,
        ),
        (
            "cross_ns_missing_endpoints_unprovable",
            "postgresql+asyncpg://u1:p1@staging-db:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-db:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "staging",
                    "staging-db",
                    selector={"app": "staging-postgres"},
                    port=5432,
                    cluster_ip="10.96.1.10",
                ),
                _make_service(
                    "production",
                    "prod-db",
                    selector={"app": "prod-postgres"},
                    port=5432,
                    cluster_ip="10.96.2.10",
                ),
            ],
            [],
            [],
            [],
            False,
        ),
        (
            "cross_ns_services_sharing_endpointslice_backend_ip",
            "postgresql+asyncpg://u1:p1@staging-db:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-db:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "staging",
                    "staging-db",
                    selector={"app": "staging-postgres"},
                    port=5432,
                    cluster_ip="10.96.1.10",
                ),
                _make_service(
                    "production",
                    "prod-db",
                    selector={"app": "prod-postgres"},
                    port=5432,
                    cluster_ip="10.96.2.10",
                ),
            ],
            [],
            [
                _make_endpoint_slice(
                    "staging",
                    "staging-db-slice",
                    "staging-db",
                    endpoints=[
                        {"addresses": ["10.244.9.5"], "conditions": {"ready": True}}
                    ],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
                _make_endpoint_slice(
                    "production",
                    "prod-db-slice",
                    "prod-db",
                    endpoints=[
                        {"addresses": ["10.244.9.5"], "conditions": {"ready": True}}
                    ],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
            ],
            [],
            True,
        ),
        (
            "cross_ns_services_sharing_not_ready_endpoint_address",
            "postgresql+asyncpg://u1:p1@staging-db:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-db:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "staging",
                    "staging-db",
                    selector={"app": "staging-postgres"},
                    port=5432,
                    cluster_ip="10.96.1.10",
                ),
                _make_service(
                    "production",
                    "prod-db",
                    selector={"app": "prod-postgres"},
                    port=5432,
                    cluster_ip="10.96.2.10",
                ),
            ],
            [
                _make_endpoints(
                    "staging",
                    "staging-db",
                    not_ready_addresses=[{"ip": "10.244.9.5"}],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
                _make_endpoints(
                    "production",
                    "prod-db",
                    addresses=[{"ip": "10.244.9.5"}],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
            ],
            [],
            [],
            True,
        ),
        (
            "same_backend_pod_different_ports_sidecar_pgbouncer",
            "postgresql+asyncpg://u1:p1@stg-pg.data.svc.cluster.local:6432/staging",
            "postgresql+asyncpg://u2:p2@prod-pg.data.svc.cluster.local:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "data",
                    "stg-pg",
                    selector={"app": "stg-pg"},
                    port=6432,
                    cluster_ip="10.96.10.1",
                ),
                _make_service(
                    "data",
                    "prod-pg",
                    selector={"app": "prod-pg"},
                    port=5432,
                    cluster_ip="10.96.10.2",
                ),
            ],
            [
                _make_endpoints(
                    "data",
                    "stg-pg",
                    addresses=[
                        {
                            "ip": "10.244.0.10",
                            "targetRef": {
                                "kind": "Pod",
                                "namespace": "data",
                                "name": "postgres-0",
                            },
                        }
                    ],
                    ports=[{"port": 6432, "protocol": "TCP"}],
                ),
                _make_endpoints(
                    "data",
                    "prod-pg",
                    addresses=[
                        {
                            "ip": "10.244.0.10",
                            "targetRef": {
                                "kind": "Pod",
                                "namespace": "data",
                                "name": "postgres-0",
                            },
                        }
                    ],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
            ],
            [],
            [],
            False,
        ),
        (
            "direct_pod_ip_vs_service_resolved_endpoint_ip",
            "postgresql+asyncpg://u1:p1@10.244.9.5:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-db:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "production",
                    "prod-db",
                    selector={"app": "prod-postgres"},
                    port=5432,
                    cluster_ip="10.96.2.10",
                ),
            ],
            [
                _make_endpoints(
                    "production",
                    "prod-db",
                    addresses=[{"ip": "10.244.9.5"}],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
            ],
            [],
            [],
            True,
        ),
        (
            "endpointslice_wildcard_null_port_unprovable",
            "postgresql+asyncpg://u1:p1@staging-db:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-db:5432/prod",
            "redis://:p1@staging-redis:6379/0",
            "redis://:p2@prod-redis:6379/0",
            [
                _make_service(
                    "staging",
                    "staging-db",
                    selector={"app": "staging-postgres"},
                    port=5432,
                    cluster_ip="10.96.1.10",
                ),
                _make_service(
                    "production",
                    "prod-db",
                    selector={"app": "prod-postgres"},
                    port=5432,
                    cluster_ip="10.96.2.10",
                ),
            ],
            [],
            [
                _make_endpoint_slice(
                    "staging",
                    "staging-db-slice",
                    "staging-db",
                    endpoints=[
                        {"addresses": ["10.244.1.10"], "conditions": {"ready": True}}
                    ],
                    ports=[{"port": None, "protocol": "TCP"}],
                ),
                _make_endpoint_slice(
                    "production",
                    "prod-db-slice",
                    "prod-db",
                    endpoints=[
                        {"addresses": ["10.244.2.10"], "conditions": {"ready": True}}
                    ],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
            ],
            [],
            False,
        ),
        (
            "redis_overlapping_service_selectors_rejected",
            "postgresql+asyncpg://u1:p1@staging-db:5432/staging",
            "postgresql+asyncpg://u2:p2@prod-db:5432/prod",
            "redis://:p1@stg-redis.data.svc.cluster.local:6379/0",
            "redis://:p2@prod-redis.data.svc.cluster.local:6379/0",
            [
                _make_service(
                    "staging",
                    "staging-db",
                    selector={"app": "staging-postgres"},
                    port=5432,
                    cluster_ip="10.96.1.10",
                ),
                _make_service(
                    "production",
                    "prod-db",
                    selector={"app": "prod-postgres"},
                    port=5432,
                    cluster_ip="10.96.2.10",
                ),
                _make_service(
                    "data",
                    "stg-redis",
                    selector={"app": "redis"},
                    port=6379,
                    cluster_ip="10.96.10.11",
                ),
                _make_service(
                    "data",
                    "prod-redis",
                    selector={"app": "redis", "role": "primary"},
                    port=6379,
                    cluster_ip="10.96.10.12",
                ),
            ],
            [
                _make_endpoints(
                    "staging",
                    "staging-db",
                    addresses=[{"ip": "10.244.1.10"}],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
                _make_endpoints(
                    "production",
                    "prod-db",
                    addresses=[{"ip": "10.244.2.10"}],
                    ports=[{"port": 5432, "protocol": "TCP"}],
                ),
                _make_endpoints(
                    "data",
                    "stg-redis",
                    addresses=[{"ip": "10.244.0.20"}],
                    ports=[{"port": 6379, "protocol": "TCP"}],
                ),
                _make_endpoints(
                    "data",
                    "prod-redis",
                    addresses=[{"ip": "10.244.0.20"}],
                    ports=[{"port": 6379, "protocol": "TCP"}],
                ),
            ],
            [],
            [],
            True,
        ),
    ],
)
def test_backend_isolation_rejects_overlapping_services_selectors_endpoints_and_target_ports(
    tmp_path: Path,
    case: tuple[
        str,
        str,
        str,
        str,
        str,
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        bool,
    ],
) -> None:
    """Two Services with distinct ClusterIPs/selectors must fail closed on selector overlap, resolved endpoint overlap, named/numeric port ambiguity, or unprovable endpoints."""
    (
        case_name,
        staging_db,
        prod_db,
        staging_redis,
        prod_redis,
        services,
        endpoints,
        endpointslices,
        backend_pods,
        expect_shared,
    ) = case
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    redis_svcs, redis_eps = _isolated_redis_services_and_endpoints()
    all_services = [*services, *redis_svcs]
    all_endpoints = [*endpoints, *redis_eps]

    prod_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "100",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    prod_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=prod_ann,
    )
    prod_dep["spec"]["template"]["spec"]["containers"] = _valid_api_containers()
    state = {
        "namespaces": ["staging", "production", "data"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_dep,
        ],
        "pods": [
            _make_pod(
                "production",
                "research-api-prod-1",
                annotations=prod_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_api_containers(),
            ),
            *backend_pods,
        ],
        "hpas": [_make_hpa("production")],
        "jobs": [],
        "services": all_services,
        "endpoints": all_endpoints,
        "endpointslices": endpointslices,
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
                db_url=staging_db,
                migrator_db_url=staging_db,
                redis_url=staging_redis,
            )
            + _default_secrets_bundle(
                "production",
                db_url=prod_db,
                migrator_db_url=prod_db,
                redis_url=prod_redis,
            )
        ),
    }
    case_dir = tmp_path / case_name
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode != 0, (
        f"Gate MUST fail closed on {case_name}; got exit 0.\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    combined = (proc.stdout + proc.stderr).lower()
    if expect_shared:
        assert "shares verified" in combined, (
            f"Expected shared verified endpoint error for {case_name}, got: {combined}"
        )
    else:
        assert "cannot prove" in combined or "cannot verify" in combined, (
            f"Expected unprovable backend isolation error for {case_name}, got: {combined}"
        )


def test_backend_isolation_passes_for_disjoint_services_with_resolved_endpoints_and_named_target_port(
    tmp_path: Path,
) -> None:
    """Positive control: same-namespace Services with conflicting selectors, resolved disjoint endpoints, and resolved named targetPort MUST pass."""
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    redis_svcs, redis_eps = _isolated_redis_services_and_endpoints()
    prod_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "100",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    prod_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=prod_ann,
    )
    prod_dep["spec"]["template"]["spec"]["containers"] = _valid_api_containers()
    state = {
        "namespaces": ["staging", "production", "data"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_dep,
        ],
        "pods": [
            _make_pod(
                "production",
                "research-api-prod-1",
                annotations=prod_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_api_containers(),
            ),
            _make_backend_pod(
                "data",
                "stg-pg-0",
                labels={"app": "postgres", "env": "staging"},
                pod_ip="10.244.1.10",
                ports=[{"name": "pg", "containerPort": 5432, "protocol": "TCP"}],
                uid="uid-stg-pg",
            ),
            _make_backend_pod(
                "data",
                "prod-pg-0",
                labels={"app": "postgres", "env": "production"},
                pod_ip="10.244.2.10",
                ports=[{"name": "pg", "containerPort": 5432, "protocol": "TCP"}],
                uid="uid-prod-pg",
            ),
        ],
        "hpas": [_make_hpa("production")],
        "jobs": [],
        "services": [
            _make_service(
                "data",
                "stg-pg",
                selector={"app": "postgres", "env": "staging"},
                port=5432,
                target_port="pg",
                port_name="postgres",
                cluster_ip="10.96.10.1",
            ),
            _make_service(
                "data",
                "prod-pg",
                selector={"app": "postgres", "env": "production"},
                port=5432,
                target_port=5432,
                port_name="postgres",
                cluster_ip="10.96.10.2",
            ),
            *redis_svcs,
        ],
        "endpoints": [
            _make_endpoints(
                "data",
                "stg-pg",
                addresses=[
                    {
                        "ip": "10.244.1.10",
                        "targetRef": {
                            "kind": "Pod",
                            "namespace": "data",
                            "name": "stg-pg-0",
                            "uid": "uid-stg-pg",
                        },
                    }
                ],
                ports=[{"name": "postgres", "port": 5432, "protocol": "TCP"}],
            ),
            _make_endpoints(
                "data",
                "prod-pg",
                addresses=[
                    {
                        "ip": "10.244.2.10",
                        "targetRef": {
                            "kind": "Pod",
                            "namespace": "data",
                            "name": "prod-pg-0",
                            "uid": "uid-prod-pg",
                        },
                    }
                ],
                ports=[{"name": "postgres", "port": 5432, "protocol": "TCP"}],
            ),
            *redis_eps,
        ],
        "endpointslices": [],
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
                db_url="postgresql+asyncpg://u1:p1@stg-pg.data.svc.cluster.local:5432/staging",
                redis_url="redis://:p1@staging-redis:6379/0",
            )
            + _default_secrets_bundle(
                "production",
                db_url="postgresql+asyncpg://u2:p2@prod-pg.data.svc.cluster.local:5432/prod",
                redis_url="redis://:p2@prod-redis:6379/0",
            )
        ),
    }
    case_dir = tmp_path / "disjoint_services_ok"
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode == 0, (
        f"Disjoint conflicting selectors with resolved Endpoints and named targetPort should pass:\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


@pytest.mark.parametrize(
    "case",
    [
        (
            "api_pod_secret_then_configmap_overrides_database_url",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"secretRef": {"name": "research-platform-secrets"}},
                        {"configMapRef": {"name": "research-platform-config"}},
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_deployment_template_secret_then_configmap",
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"secretRef": {"name": "research-platform-secrets"}},
                        {"configMapRef": {"name": "research-platform-config"}},
                    ],
                }
            ],
            _valid_api_containers(),
            None,
            [],
            [],
        ),
        (
            "api_pod_later_configmap_with_matching_prefix_DATA",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"secretRef": {"name": "research-platform-secrets"}},
                        {
                            "configMapRef": {"name": "override-cm"},
                            "prefix": "DATA",
                        },
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_pod_later_configmap_with_matching_prefix_REDIS",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"secretRef": {"name": "research-platform-secrets"}},
                        {
                            "configMapRef": {"name": "override-cm"},
                            "prefix": "REDIS_",
                        },
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_pod_expected_secret_with_prefix_hides_database_url",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "envFrom": [
                        {
                            "secretRef": {"name": "research-platform-secrets"},
                            "prefix": "APP_",
                        }
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_pod_expected_secret_optional_true",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"configMapRef": {"name": "research-platform-config"}},
                        {
                            "secretRef": {
                                "name": "research-platform-secrets",
                                "optional": True,
                            }
                        },
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_pod_missing_expected_secret_in_envfrom_and_env",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"configMapRef": {"name": "research-platform-config"}},
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_pod_missing_spec_containers",
            _valid_api_containers(),
            None,
            None,
            [],
            [],
        ),
        (
            "api_pod_explicit_env_configmap_key_ref_overrides_database_url",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"configMapRef": {"name": "research-platform-config"}},
                        {"secretRef": {"name": "research-platform-secrets"}},
                    ],
                    "env": [
                        {
                            "name": "DATABASE_URL",
                            "valueFrom": {
                                "configMapKeyRef": {
                                    "name": "research-platform-config",
                                    "key": "DATABASE_URL",
                                }
                            },
                        }
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_pod_explicit_env_wrong_secret_key_ref_overrides_redis_url",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"configMapRef": {"name": "research-platform-config"}},
                        {"secretRef": {"name": "research-platform-secrets"}},
                    ],
                    "env": [
                        {
                            "name": "REDIS_URL",
                            "valueFrom": {
                                "secretKeyRef": {
                                    "name": "research-platform-secrets",
                                    "key": "OTHER_REDIS_URL",
                                }
                            },
                        }
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_pod_explicit_env_optional_secret_key_ref",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "env": [
                        {
                            "name": "DATABASE_URL",
                            "valueFrom": {
                                "secretKeyRef": {
                                    "name": "research-platform-secrets",
                                    "key": "DATABASE_URL",
                                    "optional": True,
                                }
                            },
                        },
                        {
                            "name": "REDIS_URL",
                            "valueFrom": {
                                "secretKeyRef": {
                                    "name": "research-platform-secrets",
                                    "key": "REDIS_URL",
                                }
                            },
                        },
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_pod_explicit_env_duplicate_database_url_ambiguous",
            _valid_api_containers(),
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"secretRef": {"name": "research-platform-secrets"}},
                    ],
                    "env": [
                        {
                            "name": "DATABASE_URL",
                            "value": "postgresql+asyncpg://u:p@[2001:db8::1]:5432/staging",
                        },
                        {
                            "name": "DATABASE_URL",
                            "valueFrom": {
                                "secretKeyRef": {
                                    "name": "research-platform-secrets",
                                    "key": "DATABASE_URL",
                                }
                            },
                        },
                    ],
                }
            ],
            None,
            [],
            [],
        ),
        (
            "api_pod_init_container_overrides_database_url",
            _valid_api_containers(),
            _valid_api_containers(),
            [
                {
                    "name": "db-init",
                    "envFrom": [
                        {"configMapRef": {"name": "research-platform-config"}},
                    ],
                }
            ],
            [],
            [],
        ),
        (
            "mig_pod_secret_then_configmap_overrides_migration_url",
            _valid_api_containers(),
            _valid_api_containers(),
            None,
            [
                _make_job_with_template(
                    "production",
                    active=1,
                    template_annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    containers=_valid_mig_containers(),
                )
            ],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-1",
                    labels={"app": "research-db-migrate"},
                    annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    creation_timestamp="2026-12-03T10:05:00Z",
                    containers=[
                        {
                            "name": "migrate",
                            "envFrom": [
                                {
                                    "secretRef": {
                                        "name": "research-platform-migration-secrets"
                                    }
                                },
                                {"configMapRef": {"name": "research-platform-config"}},
                            ],
                        }
                    ],
                )
            ],
        ),
        (
            "mig_job_template_secret_then_configmap",
            _valid_api_containers(),
            _valid_api_containers(),
            None,
            [
                _make_job_with_template(
                    "production",
                    active=1,
                    template_annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    containers=[
                        {
                            "name": "migrate",
                            "envFrom": [
                                {
                                    "secretRef": {
                                        "name": "research-platform-migration-secrets"
                                    }
                                },
                                {"configMapRef": {"name": "research-platform-config"}},
                            ],
                        }
                    ],
                )
            ],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-1",
                    labels={"app": "research-db-migrate"},
                    annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    creation_timestamp="2026-12-03T10:05:00Z",
                    containers=_valid_mig_containers(),
                )
            ],
        ),
        (
            "mig_pod_configmap_before_secret_exposes_database_url",
            _valid_api_containers(),
            _valid_api_containers(),
            None,
            [
                _make_job_with_template(
                    "production",
                    active=1,
                    template_annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    containers=_valid_mig_containers(),
                )
            ],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-1",
                    labels={"app": "research-db-migrate"},
                    annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    creation_timestamp="2026-12-03T10:05:00Z",
                    containers=[
                        {
                            "name": "migrate",
                            "envFrom": [
                                {"configMapRef": {"name": "research-platform-config"}},
                                {
                                    "secretRef": {
                                        "name": "research-platform-migration-secrets"
                                    }
                                },
                            ],
                        }
                    ],
                )
            ],
        ),
        (
            "mig_pod_later_configmap_with_prefix_MIGRATION",
            _valid_api_containers(),
            _valid_api_containers(),
            None,
            [],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-1",
                    labels={"app": "research-db-migrate"},
                    annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    creation_timestamp="2026-12-03T10:05:00Z",
                    containers=[
                        {
                            "name": "migrate",
                            "envFrom": [
                                {
                                    "secretRef": {
                                        "name": "research-platform-migration-secrets"
                                    }
                                },
                                {
                                    "configMapRef": {"name": "override-cm"},
                                    "prefix": "MIGRATION_",
                                },
                            ],
                        }
                    ],
                )
            ],
        ),
        (
            "mig_pod_expected_secret_with_prefix",
            _valid_api_containers(),
            _valid_api_containers(),
            None,
            [],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-1",
                    labels={"app": "research-db-migrate"},
                    annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    creation_timestamp="2026-12-03T10:05:00Z",
                    containers=[
                        {
                            "name": "migrate",
                            "envFrom": [
                                {
                                    "secretRef": {
                                        "name": "research-platform-migration-secrets"
                                    },
                                    "prefix": "DB_",
                                },
                            ],
                        }
                    ],
                )
            ],
        ),
        (
            "mig_pod_explicit_env_inline_migration_database_url",
            _valid_api_containers(),
            _valid_api_containers(),
            None,
            [],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-1",
                    labels={"app": "research-db-migrate"},
                    annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    creation_timestamp="2026-12-03T10:05:00Z",
                    containers=[
                        {
                            "name": "migrate",
                            "envFrom": [
                                {
                                    "secretRef": {
                                        "name": "research-platform-migration-secrets"
                                    }
                                }
                            ],
                            "env": [
                                {
                                    "name": "MIGRATION_DATABASE_URL",
                                    "value": "postgresql://u:p@[2001:db8::1]:5432/staging",
                                }
                            ],
                        }
                    ],
                )
            ],
        ),
        (
            "mig_pod_explicit_env_inline_database_url",
            _valid_api_containers(),
            _valid_api_containers(),
            None,
            [],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-1",
                    labels={"app": "research-db-migrate"},
                    annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    creation_timestamp="2026-12-03T10:05:00Z",
                    containers=[
                        {
                            "name": "migrate",
                            "envFrom": [
                                {
                                    "secretRef": {
                                        "name": "research-platform-migration-secrets"
                                    }
                                }
                            ],
                            "env": [
                                {
                                    "name": "DATABASE_URL",
                                    "value": "postgresql://u:p@[2001:db8::1]:5432/staging",
                                }
                            ],
                        }
                    ],
                )
            ],
        ),
        (
            "mig_pod_missing_containers_spec",
            _valid_api_containers(),
            _valid_api_containers(),
            None,
            [],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-1",
                    labels={"app": "research-db-migrate"},
                    annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    creation_timestamp="2026-12-03T10:05:00Z",
                    containers=None,
                )
            ],
        ),
    ],
)
def test_peer_env_source_precedence_rejects_configmap_override_prefixes_and_template_drift(
    tmp_path: Path,
    case: tuple[
        str,
        list[dict[str, Any]],
        list[dict[str, Any]] | None,
        list[dict[str, Any]] | None,
        list[dict[str, Any]],
        list[dict[str, Any]],
    ],
) -> None:
    """Peer API and migration templates/pods with matching Secret/token stamps MUST fail closed whenever DATABASE_URL/REDIS_URL/MIGRATION_DATABASE_URL precedence is overridden or unprovable."""
    (
        case_name,
        dep_containers,
        pod_containers,
        pod_init_containers,
        extra_jobs,
        extra_mig_pods,
    ) = case
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    matching_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "200",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    prod_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=matching_ann,
    )
    prod_dep["spec"]["template"]["spec"]["containers"] = dep_containers
    api_pod = _make_pod(
        "production",
        "research-api-prod-1",
        annotations=matching_ann,
        creation_timestamp="2026-12-03T10:05:00Z",
        containers=pod_containers,
    )
    if pod_init_containers is not None:
        api_pod.setdefault("spec", {})["initContainers"] = pod_init_containers

    state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_dep,
        ],
        "pods": [api_pod, *extra_mig_pods],
        "hpas": [_make_hpa("production")],
        "jobs": extra_jobs,
        "services": [],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle(
                "production",
                store_name="prod-secret-store",
                key_prefix="prod-only",
                refresh_time="2026-12-03T10:00:00Z",
            )
        ),
        "secrets": (
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
            + _default_secrets_bundle(
                "production",
                db_url="postgresql+asyncpg://u2:p2@[2001:db8::2]:5432/prod",
                redis_url="redis://:p2@[2001:db8::12]:6379/0",
                resource_version="200",
            )
        ),
    }
    case_dir = tmp_path / case_name
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode != 0, (
        f"Gate MUST fail closed on {case_name} when effective env source is overridden or unprovable!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


@pytest.mark.parametrize(
    ("case_name", "api_containers", "mig_jobs", "mig_pods"),
    [
        (
            "configmap_before_secret_plus_disjoint_prefixed_later_configmap",
            [
                {
                    "name": "api",
                    "env": [{"name": "SKIP_MIGRATIONS", "value": "1"}],
                    "envFrom": [
                        {"configMapRef": {"name": "research-platform-config"}},
                        {"secretRef": {"name": "research-platform-secrets"}},
                        {
                            "configMapRef": {"name": "feature-flags"},
                            "prefix": "FEATURE_",
                        },
                    ],
                }
            ],
            [],
            [],
        ),
        (
            "secret_then_configmap_restored_by_explicit_non_optional_secret_key_refs",
            [
                {
                    "name": "api",
                    "envFrom": [
                        {"secretRef": {"name": "research-platform-secrets"}},
                        {"configMapRef": {"name": "research-platform-config"}},
                    ],
                    "env": [
                        {
                            "name": "DATABASE_URL",
                            "valueFrom": {
                                "secretKeyRef": {
                                    "name": "research-platform-secrets",
                                    "key": "DATABASE_URL",
                                }
                            },
                        },
                        {
                            "name": "REDIS_URL",
                            "valueFrom": {
                                "secretKeyRef": {
                                    "name": "research-platform-secrets",
                                    "key": "REDIS_URL",
                                }
                            },
                        },
                    ],
                }
            ],
            [],
            [],
        ),
        (
            "clean_active_peer_migration_job_and_pod",
            _valid_api_containers(),
            [
                _make_job_with_template(
                    "production",
                    active=1,
                    template_annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    containers=_valid_mig_containers(),
                )
            ],
            [
                _make_pod(
                    "production",
                    "research-db-migrate-1",
                    labels={"app": "research-db-migrate"},
                    annotations={
                        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
                        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
                    },
                    creation_timestamp="2026-12-03T10:05:00Z",
                    containers=_valid_mig_containers(),
                )
            ],
        ),
    ],
)
def test_peer_env_source_precedence_allows_provable_safe_configurations(
    tmp_path: Path,
    case_name: str,
    api_containers: list[dict[str, Any]],
    mig_jobs: list[dict[str, Any]],
    mig_pods: list[dict[str, Any]],
) -> None:
    """Positive control: provably safe Secret precedence configurations on peer API and migration workloads MUST pass."""
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    matching_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "200",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    prod_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=matching_ann,
    )
    prod_dep["spec"]["template"]["spec"]["containers"] = api_containers
    state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_dep,
        ],
        "pods": [
            _make_pod(
                "production",
                "research-api-prod-1",
                annotations=matching_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=api_containers,
            ),
            *mig_pods,
        ],
        "hpas": [_make_hpa("production")],
        "jobs": mig_jobs,
        "services": [],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle(
                "production",
                store_name="prod-secret-store",
                key_prefix="prod-only",
                refresh_time="2026-12-03T10:00:00Z",
            )
        ),
        "secrets": (
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
            + _default_secrets_bundle(
                "production",
                db_url="postgresql+asyncpg://u2:p2@[2001:db8::2]:5432/prod",
                redis_url="redis://:p2@[2001:db8::12]:6379/0",
                resource_version="200",
            )
        ),
    }
    case_dir = tmp_path / case_name
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode == 0, (
        f"Provably safe env-source configuration ({case_name}) should pass:\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


@pytest.mark.parametrize(
    "mutation_kind",
    [
        "flip_api_envfrom_secret_before_configmap",
        "add_configmap_after_mig_secret",
    ],
)
def test_rendered_target_manifest_rejects_unprovable_env_source_precedence(
    tmp_path: Path,
    mutation_kind: str,
) -> None:
    """Target rendered Deployment/research-api and Job/research-db-migrate must also satisfy Secret precedence."""
    rendered = _render_k8s_manifest(tmp_path, "staging")
    docs = [d for d in yaml.safe_load_all(rendered.read_text(encoding="utf-8")) if d]
    for doc in docs:
        if (
            mutation_kind == "flip_api_envfrom_secret_before_configmap"
            and doc.get("kind") == "Deployment"
            and (doc.get("metadata") or {}).get("name") == "research-api"
        ):
            doc["spec"]["template"]["spec"]["containers"][0]["envFrom"] = [
                {"secretRef": {"name": "research-platform-secrets"}},
                {"configMapRef": {"name": "research-platform-config"}},
            ]
        elif (
            mutation_kind == "add_configmap_after_mig_secret"
            and doc.get("kind") == "Job"
            and (doc.get("metadata") or {}).get("name") == "research-db-migrate"
        ):
            doc["spec"]["template"]["spec"]["containers"][0]["envFrom"] = [
                {"secretRef": {"name": "research-platform-migration-secrets"}},
                {"configMapRef": {"name": "research-platform-config"}},
            ]
    mutated = tmp_path / f"mutated-{mutation_kind}.yaml"
    mutated.write_text(yaml.safe_dump_all(docs), encoding="utf-8")

    state = {
        "namespaces": ["staging"],
        "deployments": [_make_deployment("staging", replicas=0)],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "services": [],
        "externalsecrets": _default_external_secrets_bundle("staging"),
        "secrets": _default_secrets_bundle("staging"),
    }
    case_dir = tmp_path / mutation_kind
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        "python3 scripts/cd_cutover_gate.py",
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(mutated),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "0",
        },
    )
    assert proc.returncode != 0, (
        f"Gate MUST reject mutated rendered manifest ({mutation_kind}); got exit 0.\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


def test_cd_cutover_gate_service_and_env_precedence_unit_edge_cases() -> None:
    """Direct unit checks for selector disjointness, ClusterIP Service overlap, FQDN EndpointSlices, and env precedence edge cases."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "cd_cutover_gate_wave_b", GATE_SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cd_cutover_gate_wave_b"] = mod
    try:
        spec.loader.exec_module(mod)

        # 1. Selector disjointness semantics.
        assert not mod._selectors_provably_disjoint(
            (("app", "postgres"),),
            (("app", "postgres"), ("role", "primary")),
        )
        assert not mod._selectors_provably_disjoint(
            (("app", "postgres"),),
            (("tier", "db"),),
        )
        assert not mod._selectors_provably_disjoint((), (("app", "postgres"),))
        assert mod._selectors_provably_disjoint(
            (("app", "postgres"), ("env", "staging")),
            (("app", "postgres"), ("env", "production")),
        )

        # 2. ClusterIP-only URLs pointing to two overlapping same-ns Services still trigger pairwise check.
        svc_a = _make_service(
            "data",
            "stg-pg",
            selector={"app": "postgres"},
            port=5432,
            cluster_ip="10.96.10.1",
        )
        svc_b = _make_service(
            "data",
            "prod-pg",
            selector={"tier": "db"},
            port=5432,
            cluster_ip="10.96.10.2",
        )
        ep_a = _make_endpoints(
            "data", "stg-pg", addresses=[{"ip": "10.244.1.1"}], ports=[{"port": 5432}]
        )
        ep_b = _make_endpoints(
            "data", "prod-pg", addresses=[{"ip": "10.244.1.2"}], ports=[{"port": 5432}]
        )
        idx = mod._build_cluster_index(
            "staging",
            [svc_a, svc_b],
            all_endpoints=[ep_a, ep_b],
        )
        t_pg = mod.parse_pg_target(
            "postgresql+asyncpg://u:p@10.96.10.1:5432/stg", "staging", idx
        )
        o_pg = mod.parse_pg_target(
            "postgresql+asyncpg://u:p@10.96.10.2:5432/prod", "production", idx
        )
        assert t_pg is not None and o_pg is not None
        ok_redis = {
            "ids": {("ip", "10.244.9.1", 6379)},
            "primary": {("ip", "10.244.9.1", 6379)},
            "families": {"ip"},
            "provable": True,
            "services": (),
        }
        other_redis = {
            "ids": {("ip", "10.244.9.2", 6379)},
            "primary": {("ip", "10.244.9.2", 6379)},
            "families": {"ip"},
            "provable": True,
            "services": (),
        }
        with pytest.raises(SystemExit, match="overlapping Service selectors"):
            mod._verify_peer_backend_isolation(
                "production",
                {"pg": t_pg, "redis": ok_redis},
                {"pg": o_pg, "redis": other_redis},
                ["active"],
                "staging",
            )

        # 3. FQDN EndpointSlice must fail closed (provable=False).
        fqdn_slice = _make_endpoint_slice(
            "data",
            "stg-pg-fqdn",
            "stg-pg",
            endpoints=[{"addresses": ["pg.internal.example"]}],
            ports=[{"port": 5432, "protocol": "TCP"}],
            address_type="FQDN",
        )
        idx_fqdn = mod._build_cluster_index(
            "staging",
            [svc_a],
            all_endpointslices=[fqdn_slice],
        )
        res_fqdn = mod.resolve_service(svc_a, 5432, idx_fqdn, 0)
        assert res_fqdn is not None and res_fqdn["provable"] is False

        # 4. Env precedence edge cases: ephemeralContainers override, unknown envFrom key, non-string prefix.
        api_policy = mod.EnvSourcePolicy(
            expected_ref_name="research-platform-secrets",
            primary_container_name="api",
            required_vars=("DATABASE_URL", "REDIS_URL"),
            forbidden_env_vars=("MIGRATION_DATABASE_URL", "ROLES_ADMIN_DATABASE_URL"),
            disallow_unverified_vars=("DATABASE_URL", "REDIS_URL"),
            verified_secret_keys=frozenset({"DATABASE_URL", "REDIS_URL"}),
            live_secret_keys=frozenset({"DATABASE_URL", "REDIS_URL"}),
        )
        with pytest.raises(SystemExit, match="overridden or unprovable"):
            mod.verify_workload_env_sources(
                "production",
                "Pod/api-1",
                {
                    "containers": _valid_api_containers(),
                    "ephemeralContainers": [
                        {
                            "name": "debug",
                            "env": [
                                {"name": "DATABASE_URL", "value": "postgresql://bad/db"}
                            ],
                        }
                    ],
                },
                api_policy,
            )
        with pytest.raises(SystemExit, match="unsupported envFrom fields"):
            mod.verify_workload_env_sources(
                "production",
                "Pod/api-1",
                {
                    "containers": [
                        {
                            "name": "api",
                            "envFrom": [
                                {
                                    "secretRef": {"name": "research-platform-secrets"},
                                    "unexpectedField": True,
                                }
                            ],
                        }
                    ]
                },
                api_policy,
            )
        with pytest.raises(SystemExit, match="non-string envFrom prefix"):
            mod.verify_workload_env_sources(
                "production",
                "Pod/api-1",
                {
                    "containers": [
                        {
                            "name": "api",
                            "envFrom": [
                                {
                                    "secretRef": {"name": "research-platform-secrets"},
                                    "prefix": 123,
                                }
                            ],
                        }
                    ]
                },
                api_policy,
            )
    finally:
        sys.modules.pop("cd_cutover_gate_wave_b", None)


# ---------------------------------------------------------------------------
# Wave B Step 3:
# 1. Statusless / unsuspended / non-terminal peer and target migration Jobs
# 2. Routine ESO refresh attestation (unchanged Secret content vs real Secret mutation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        (
            "peer_statusless_job_empty_status_sharing_backend",
            [],
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "research-db-migrate",
                        "namespace": "production",
                        "labels": {"app": "research-db-migrate"},
                    },
                    "spec": {
                        "completions": 1,
                        "parallelism": 1,
                        "backoffLimit": 0,
                        "template": {
                            "metadata": {"labels": {"app": "research-db-migrate"}},
                            "spec": {"containers": _valid_mig_containers()},
                        },
                    },
                    "status": {},
                }
            ],
            False,
            False,
        ),
        (
            "peer_statusless_job_missing_status_field_sharing_backend",
            [],
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "research-db-migrate",
                        "namespace": "production",
                        "labels": {"app": "research-db-migrate"},
                    },
                    "spec": {
                        "completions": 1,
                        "parallelism": 1,
                        "backoffLimit": 0,
                        "template": {
                            "metadata": {"labels": {"app": "research-db-migrate"}},
                            "spec": {"containers": _valid_mig_containers()},
                        },
                    },
                }
            ],
            False,
            False,
        ),
        (
            "peer_zero_counters_nonterminal_unsuspended_job",
            [],
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "research-db-migrate",
                        "namespace": "production",
                        "labels": {"app": "research-db-migrate"},
                    },
                    "spec": {
                        "completions": 1,
                        "parallelism": 1,
                        "backoffLimit": 0,
                        "template": {
                            "metadata": {"labels": {"app": "research-db-migrate"}},
                            "spec": {"containers": _valid_mig_containers()},
                        },
                    },
                    "status": {"active": 0, "succeeded": 0, "failed": 0},
                }
            ],
            False,
            False,
        ),
        (
            "peer_terminating_migration_job_pods",
            [],
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "research-db-migrate",
                        "namespace": "production",
                        "labels": {"app": "research-db-migrate"},
                    },
                    "spec": {"completions": 1, "parallelism": 1, "backoffLimit": 0},
                    "status": {
                        "active": 0,
                        "terminating": 1,
                        "succeeded": 1,
                        "conditions": [{"type": "Complete", "status": "True"}],
                    },
                }
            ],
            False,
            False,
        ),
        (
            "peer_partial_completions_job_can_still_spawn",
            [],
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "research-db-migrate",
                        "namespace": "production",
                        "labels": {"app": "research-db-migrate"},
                    },
                    "spec": {"completions": 2, "parallelism": 1, "backoffLimit": 0},
                    "status": {"active": 0, "succeeded": 1, "failed": 0},
                }
            ],
            False,
            False,
        ),
        (
            "peer_failed_job_with_remaining_backoff_retries",
            [],
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "research-db-migrate",
                        "namespace": "production",
                        "labels": {"app": "research-db-migrate"},
                    },
                    "spec": {"completions": 1, "parallelism": 1, "backoffLimit": 3},
                    "status": {"active": 0, "succeeded": 0, "failed": 1},
                }
            ],
            False,
            False,
        ),
        (
            "peer_template_labeled_custom_job_name_statusless",
            [],
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "custom-migrate-2026",
                        "namespace": "production",
                    },
                    "spec": {
                        "completions": 1,
                        "parallelism": 1,
                        "template": {
                            "metadata": {"labels": {"app": "research-db-migrate"}},
                            "spec": {"containers": _valid_mig_containers()},
                        },
                    },
                    "status": {},
                }
            ],
            False,
            False,
        ),
        (
            "peer_suspended_job_with_active_pod_still_rejected",
            [],
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "research-db-migrate",
                        "namespace": "production",
                        "labels": {"app": "research-db-migrate"},
                    },
                    "spec": {"suspend": True, "completions": 1, "parallelism": 1},
                    "status": {"active": 1, "succeeded": 0, "failed": 0},
                }
            ],
            False,
            False,
        ),
        (
            "isolated_peer_statusless_job_missing_mig_secret_stamp",
            [],
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "research-db-migrate",
                        "namespace": "production",
                        "labels": {"app": "research-db-migrate"},
                    },
                    "spec": {
                        "completions": 1,
                        "parallelism": 1,
                        "backoffLimit": 0,
                        "template": {
                            "metadata": {"labels": {"app": "research-db-migrate"}},
                            "spec": {"containers": _valid_mig_containers()},
                        },
                    },
                    "status": {},
                }
            ],
            True,
            True,
        ),
        (
            "target_ns_statusless_unsuspended_migration_job_rejected",
            [
                {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "research-db-migrate",
                        "namespace": "staging",
                        "labels": {"app": "research-db-migrate"},
                    },
                    "spec": {
                        "completions": 1,
                        "parallelism": 1,
                        "backoffLimit": 0,
                        "template": {
                            "metadata": {"labels": {"app": "research-db-migrate"}},
                            "spec": {"containers": _valid_mig_containers()},
                        },
                    },
                    "status": {},
                }
            ],
            [],
            True,
            False,
        ),
    ],
)
def test_statusless_or_nonterminal_migration_jobs_fail_closed(
    tmp_path: Path,
    case: tuple[str, list[dict[str, Any]], list[dict[str, Any]], bool, bool],
) -> None:
    """Statusless, unsuspended, or non-terminal migration Jobs MUST NOT be treated as fenced."""
    case_name, target_jobs, peer_jobs, peer_isolated, peer_has_api = case
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    matching_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "200",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    deployments = [_make_deployment("staging", replicas=0)]
    pods: list[dict[str, Any]] = []
    if peer_has_api:
        prod_dep = _make_deployment(
            "production",
            replicas=3,
            status_replicas=3,
            template_annotations=matching_ann,
        )
        prod_dep["spec"]["template"]["spec"]["containers"] = _valid_api_containers()
        deployments.append(prod_dep)
        pods.append(
            _make_pod(
                "production",
                "research-api-prod-1",
                annotations=matching_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_api_containers(),
            )
        )
    else:
        deployments.append(_make_deployment("production", replicas=0))

    if peer_isolated:
        prod_es = _default_external_secrets_bundle(
            "production",
            store_name="prod-secret-store",
            key_prefix="prod-only",
            refresh_time="2026-12-03T10:00:00Z",
        )
        prod_sec = _default_secrets_bundle(
            "production",
            db_url="postgresql+asyncpg://u2:p2@[2001:db8::2]:5432/prod",
            redis_url="redis://:p2@[2001:db8::12]:6379/0",
            resource_version="200",
        )
    else:
        prod_es = _default_external_secrets_bundle(
            "production",
            refresh_time="2026-12-03T10:00:00Z",
        )
        prod_sec = _default_secrets_bundle(
            "production",
            db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
            redis_url="redis://:p1@[2001:db8::11]:6379/0",
            resource_version="200",
        )

    state = {
        "namespaces": ["staging", "production"],
        "deployments": deployments,
        "pods": pods,
        "hpas": [],
        "jobs": [*target_jobs, *peer_jobs],
        "services": [],
        "externalsecrets": _default_external_secrets_bundle("staging") + prod_es,
        "secrets": (
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
            + prod_sec
        ),
    }
    case_dir = tmp_path / case_name
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode != 0, (
        f"Gate MUST fail closed on {case_name}!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert "does not provably source" not in proc.stderr, (
        f"Unexpected env-source fixture error in {case_name}: {proc.stderr}"
    )


@pytest.mark.parametrize(
    ("case_name", "peer_job"),
    [
        (
            "peer_suspended_job_with_zero_pods",
            {
                "apiVersion": "batch/v1",
                "kind": "Job",
                "metadata": {
                    "name": "research-db-migrate",
                    "namespace": "production",
                    "labels": {"app": "research-db-migrate"},
                },
                "spec": {"suspend": True, "completions": 1, "parallelism": 1},
                "status": {},
            },
        ),
        (
            "peer_complete_condition_job",
            {
                "apiVersion": "batch/v1",
                "kind": "Job",
                "metadata": {
                    "name": "research-db-migrate",
                    "namespace": "production",
                    "labels": {"app": "research-db-migrate"},
                },
                "spec": {"completions": 1, "parallelism": 1, "backoffLimit": 0},
                "status": {
                    "active": 0,
                    "succeeded": 1,
                    "failed": 0,
                    "conditions": [{"type": "Complete", "status": "True"}],
                },
            },
        ),
        (
            "peer_failed_condition_job",
            {
                "apiVersion": "batch/v1",
                "kind": "Job",
                "metadata": {
                    "name": "research-db-migrate",
                    "namespace": "production",
                    "labels": {"app": "research-db-migrate"},
                },
                "spec": {"completions": 1, "parallelism": 1, "backoffLimit": 0},
                "status": {
                    "active": 0,
                    "succeeded": 0,
                    "failed": 1,
                    "conditions": [{"type": "Failed", "status": "True"}],
                },
            },
        ),
    ],
)
def test_provably_suspended_or_terminal_peer_migration_jobs_are_treated_as_fenced(
    tmp_path: Path,
    case_name: str,
    peer_job: dict[str, Any],
) -> None:
    """Explicitly suspended (with zero pods) or terminal (Complete/Failed) peer Jobs are fenced."""
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            _make_deployment("production", replicas=0),
        ],
        "pods": [],
        "hpas": [],
        "jobs": [peer_job],
        "services": [],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle("production")
        ),
        "secrets": (
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
            + _default_secrets_bundle(
                "production",
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
        ),
    }
    case_dir = tmp_path / case_name
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode == 0, (
        f"Provably suspended/terminal peer Job ({case_name}) should be treated as fenced!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


def test_healthy_peer_attestation_passes_after_routine_eso_refresh_without_secret_change(
    tmp_path: Path,
) -> None:
    """Routine 1h ESO refresh advancing refreshTime without mutating Secret content MUST NOT break healthy peer API or migration pod attestations."""
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    matching_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "200",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    mig_ann = {
        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
    }
    unchanged_mf = [
        {
            "manager": "external-secrets",
            "operation": "Update",
            "time": "2026-12-03T10:00:00Z",
        }
    ]
    prod_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=matching_ann,
    )
    prod_dep["spec"]["template"]["spec"]["containers"] = _valid_api_containers()
    state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_dep,
        ],
        "pods": [
            _make_pod(
                "production",
                "research-api-prod-1",
                annotations=matching_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_api_containers(),
            ),
            _make_pod(
                "production",
                "research-db-migrate-1",
                labels={"app": "research-db-migrate"},
                annotations=mig_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_mig_containers(),
            ),
        ],
        "hpas": [_make_hpa("production")],
        "jobs": [
            _make_job_with_template(
                "production",
                active=1,
                template_annotations=mig_ann,
                containers=_valid_mig_containers(),
            )
        ],
        "services": [],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle(
                "production",
                store_name="prod-secret-store",
                key_prefix="prod-only",
                # Routine 1h ESO poll advanced refreshTime to 11:00Z while Secret remained untouched at 10:00Z.
                refresh_time="2026-12-03T11:00:00Z",
            )
        ),
        "secrets": (
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
            + _default_secrets_bundle(
                "production",
                db_url="postgresql+asyncpg://u2:p2@[2001:db8::2]:5432/prod",
                redis_url="redis://:p2@[2001:db8::12]:6379/0",
                resource_version="200",
                creation_timestamp="2026-12-03T10:00:00Z",
                managed_fields=unchanged_mf,
            )
        ),
    }
    case_dir = tmp_path / "routine-eso-refresh-unchanged"
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode == 0, (
        "Healthy peer attestation MUST pass after routine ESO refresh with unchanged Secret content!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )


@pytest.mark.parametrize(
    "case",
    [
        (
            "secret_mutated_via_managed_fields_after_pod_start",
            "2026-12-03T11:00:00Z",
            "True",
            "SecretSynced",
            1,
            "1-priorhash",
            "2026-12-03T10:00:00Z",
            [
                {
                    "manager": "external-secrets",
                    "operation": "Update",
                    "time": "2026-12-03T11:00:00Z",
                }
            ],
            None,
            False,
        ),
        (
            "manual_secret_edit_newer_than_pod_even_when_es_refresh_older",
            "2026-12-03T10:00:00Z",
            "True",
            "SecretSynced",
            1,
            "1-priorhash",
            "2026-12-03T10:00:00Z",
            [
                {
                    "manager": "external-secrets",
                    "operation": "Update",
                    "time": "2026-12-03T10:00:00Z",
                },
                {
                    "manager": "kubectl-edit",
                    "operation": "Update",
                    "time": "2026-12-03T10:08:00Z",
                },
            ],
            None,
            False,
        ),
        (
            "secret_creation_timestamp_newer_than_pod",
            "2026-12-03T11:00:00Z",
            "True",
            "SecretSynced",
            1,
            "1-priorhash",
            "2026-12-03T10:10:00Z",
            [
                {
                    "manager": "external-secrets",
                    "operation": "Update",
                    "time": "2026-12-03T10:00:00Z",
                }
            ],
            None,
            False,
        ),
        (
            "malformed_managed_fields_entry_missing_time_falls_back_fail_closed",
            "2026-12-03T11:00:00Z",
            "True",
            "SecretSynced",
            1,
            "1-priorhash",
            "2026-12-03T10:00:00Z",
            [{"manager": "external-secrets", "operation": "Update"}],
            None,
            False,
        ),
        (
            "peer_es_not_ready_during_routine_refresh",
            "2026-12-03T11:00:00Z",
            "False",
            "SecretSyncedError",
            1,
            "1-priorhash",
            "2026-12-03T10:00:00Z",
            [
                {
                    "manager": "external-secrets",
                    "operation": "Update",
                    "time": "2026-12-03T10:00:00Z",
                }
            ],
            None,
            False,
        ),
        (
            "peer_es_stale_synced_rv_generation",
            "2026-12-03T11:00:00Z",
            "True",
            "SecretSynced",
            2,
            "1-priorhash",
            "2026-12-03T10:00:00Z",
            [
                {
                    "manager": "external-secrets",
                    "operation": "Update",
                    "time": "2026-12-03T10:00:00Z",
                }
            ],
            None,
            False,
        ),
        (
            "mig_secret_mutated_via_managed_fields_after_mig_pod_start",
            "2026-12-03T11:00:00Z",
            "True",
            "SecretSynced",
            1,
            "1-priorhash",
            "2026-12-03T10:00:00Z",
            [
                {
                    "manager": "external-secrets",
                    "operation": "Update",
                    "time": "2026-12-03T10:00:00Z",
                }
            ],
            [
                {
                    "manager": "external-secrets",
                    "operation": "Update",
                    "time": "2026-12-03T11:00:00Z",
                }
            ],
            True,
        ),
    ],
)
def test_peer_secret_mutation_or_unhealthy_es_still_fails_closed(
    tmp_path: Path,
    case: tuple[
        str,
        str,
        str,
        str,
        int,
        str,
        str | None,
        list[dict[str, Any]] | None,
        list[dict[str, Any]] | None,
        bool,
    ],
) -> None:
    """Peer Secret mutation after pod start, malformed managedFields, or unhealthy/stale ExternalSecret MUST still fail closed."""
    (
        case_name,
        es_refresh_time,
        es_ready_status,
        es_ready_reason,
        es_generation,
        es_synced_rv,
        secret_creation_ts,
        secret_managed_fields,
        mig_managed_fields,
        include_mig_pod,
    ) = case
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    matching_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "200",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    mig_ann = {
        "cerebro.research-platform.io/migration-secrets-resource-version": "200",
        "cerebro.research-platform.io/migration-secrets-sync-token": "prior-sync-token",
    }
    prod_es = [
        _make_external_secret(
            name,
            "production",
            store_name="prod-secret-store",
            key_prefix="prod-only",
            refresh_time=es_refresh_time,
            ready_status=es_ready_status,
            ready_reason=es_ready_reason,
            generation=es_generation,
            synced_resource_version=es_synced_rv,
        )
        for name in (
            "research-platform-secrets",
            "research-platform-migration-secrets",
            "research-platform-jwt-keys",
            "research-platform-metrics-token",
        )
    ]
    prod_secrets = _default_secrets_bundle(
        "production",
        db_url="postgresql+asyncpg://u2:p2@[2001:db8::2]:5432/prod",
        redis_url="redis://:p2@[2001:db8::12]:6379/0",
        resource_version="200",
        creation_timestamp=secret_creation_ts,
        managed_fields=secret_managed_fields,
    )
    if mig_managed_fields is not None:
        for sec in prod_secrets:
            if sec["metadata"]["name"] == "research-platform-migration-secrets":
                sec["metadata"]["managedFields"] = mig_managed_fields

    pods = [
        _make_pod(
            "production",
            "research-api-prod-1",
            annotations=matching_ann,
            creation_timestamp="2026-12-03T10:05:00Z",
            containers=_valid_api_containers(),
        )
    ]
    jobs: list[dict[str, Any]] = []
    if include_mig_pod:
        jobs.append(
            _make_job_with_template(
                "production",
                active=1,
                template_annotations=mig_ann,
                containers=_valid_mig_containers(),
            )
        )
        pods.append(
            _make_pod(
                "production",
                "research-db-migrate-1",
                labels={"app": "research-db-migrate"},
                annotations=mig_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_mig_containers(),
            )
        )

    prod_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=matching_ann,
    )
    prod_dep["spec"]["template"]["spec"]["containers"] = _valid_api_containers()
    state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_dep,
        ],
        "pods": pods,
        "hpas": [_make_hpa("production")],
        "jobs": jobs,
        "services": [],
        "externalsecrets": _default_external_secrets_bundle("staging") + prod_es,
        "secrets": (
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
            + prod_secrets
        ),
    }
    case_dir = tmp_path / case_name
    bin_dir, _, _ = _write_stub_kubectl(case_dir, state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        case_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode != 0, (
        f"Gate MUST fail closed on {case_name}!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert "does not provably source" not in proc.stderr, (
        f"Unexpected env-source fixture error in {case_name}: {proc.stderr}"
    )


# ---------------------------------------------------------------------------
# Wave B Step 4A: Ordered manual `make k8s-deploy` (scripts/k8s_deploy.py)
# ---------------------------------------------------------------------------


def _prepare_pinned_k8s_dir(tmp_path: Path) -> Path:
    import shutil

    dest = tmp_path / "k8s_pinned"
    shutil.copytree(REPO_ROOT / "k8s", dest)
    kust = dest / "kustomization.yaml"
    real_digest = "sha256:" + "a" * 64
    kust.write_text(
        kust.read_text(encoding="utf-8").replace(
            "sha256:" + "0" * 64,
            real_digest,
        ),
        encoding="utf-8",
    )
    return dest


def test_make_k8s_deploy_orders_namespace_es_migration_before_api_and_hpa(
    tmp_path: Path,
) -> None:
    """make k8s-deploy must apply Namespace -> ExternalSecrets -> Migration Job (wait complete) -> Deployment/HPA in strict order."""
    pinned_dir = _prepare_pinned_k8s_dir(tmp_path)
    state = {
        "namespaces": [],
        "deployments": [],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "services": [],
        "externalsecrets": [],
        "secrets": _default_secrets_bundle("research-platform"),
        "refresh_behavior": "advance",
        "job_behavior": "complete",
    }
    case_dir = tmp_path / "make-k8s-deploy-ordered"
    bin_dir, _, log_file = _write_stub_kubectl(case_dir, state)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "EXTERNAL_SECRET_SYNC_TIMEOUT_SECONDS": "10",
        "EXTERNAL_SECRET_POLL_INTERVAL_SECONDS": "0.05",
    }
    proc = subprocess.run(
        [
            "make",
            "-f",
            str(REPO_ROOT / "Makefile"),
            "k8s-deploy",
            f"K8S_DIR={pinned_dir}",
            f"PYTHON={sys.executable}",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"make k8s-deploy failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )

    calls = _read_calls(log_file)
    ns_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "apply" and "Namespace" in c.get("kinds", [])
    )
    es_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "apply" and "ExternalSecret" in c.get("kinds", [])
    )
    job_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "apply" and "Job" in c.get("kinds", [])
    )
    wait_job_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "wait" and "job/research-db-migrate" in c.get("argv", [])
    )
    dep_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    )
    hpa_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "apply" and "HorizontalPodAutoscaler" in c.get("kinds", [])
    )
    rollout_idx = next(
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "rollout" and "status" in c.get("argv", [])
    )
    assert (
        ns_idx < es_idx < job_idx < wait_job_idx < dep_idx <= hpa_idx < rollout_idx
    ), (
        f"Expected strict Namespace -> ExternalSecret -> Job -> wait -> Deployment/HPA -> rollout ordering, "
        f"got indices ns={ns_idx}, es={es_idx}, job={job_idx}, wait={wait_job_idx}, dep={dep_idx}, hpa={hpa_idx}, rollout={rollout_idx}"
    )


@pytest.mark.parametrize(
    "case_name",
    [
        "placeholder_digest_rejected_before_apply",
        "failed_migration_job_blocks_api_and_hpa_apply",
        "unfenced_running_api_or_hpa_blocks_manual_deploy",
    ],
)
def test_make_k8s_deploy_fails_closed_on_placeholder_failed_migration_or_unfenced_cluster(
    tmp_path: Path,
    case_name: str,
) -> None:
    """scripts/k8s_deploy.py must refuse placeholder digests, failed migrations, and unfenced target workloads."""
    k8s_dir = (
        REPO_ROOT / "k8s"
        if case_name == "placeholder_digest_rejected_before_apply"
        else _prepare_pinned_k8s_dir(tmp_path)
    )
    state: dict[str, Any] = {
        "namespaces": ["research-platform"],
        "deployments": (
            [_make_deployment("research-platform", replicas=3, status_replicas=3)]
            if case_name == "unfenced_running_api_or_hpa_blocks_manual_deploy"
            else []
        ),
        "pods": [],
        "hpas": (
            [_make_hpa("research-platform")]
            if case_name == "unfenced_running_api_or_hpa_blocks_manual_deploy"
            else []
        ),
        "jobs": [],
        "services": [],
        "externalsecrets": [],
        "secrets": _default_secrets_bundle("research-platform"),
        "refresh_behavior": "advance",
        "job_behavior": "fail"
        if case_name == "failed_migration_job_blocks_api_and_hpa_apply"
        else "complete",
    }
    case_dir = tmp_path / case_name
    bin_dir, _, log_file = _write_stub_kubectl(case_dir, state)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "EXTERNAL_SECRET_SYNC_TIMEOUT_SECONDS": "10",
        "EXTERNAL_SECRET_POLL_INTERVAL_SECONDS": "0.05",
    }
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "k8s_deploy.py"), str(k8s_dir)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, (
        f"scripts/k8s_deploy.py MUST fail closed on {case_name}!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    expected_err = {
        "placeholder_digest_rejected_before_apply": "placeholder digest",
        "failed_migration_job_blocks_api_and_hpa_apply": "research-db-migrate",
        "unfenced_running_api_or_hpa_blocks_manual_deploy": "not fenced",
    }[case_name]
    assert expected_err in proc.stderr.lower(), (
        f"Expected {expected_err!r} in stderr for {case_name}; got: {proc.stderr!r}"
    )
    calls = _read_calls(log_file)
    assert not [
        c for c in calls if c["cmd"] == "apply" and "Deployment" in c.get("kinds", [])
    ], f"Deployment/research-api must never be applied on {case_name}"
    assert not [
        c
        for c in calls
        if c["cmd"] == "apply" and "HorizontalPodAutoscaler" in c.get("kinds", [])
    ], f"HPA must never be applied on {case_name}"
    if case_name != "failed_migration_job_blocks_api_and_hpa_apply":
        assert not [
            c for c in calls if c["cmd"] == "apply" and "Job" in c.get("kinds", [])
        ], f"Job/research-db-migrate must never be applied on {case_name}"
        assert not [
            c
            for c in calls
            if c["cmd"] == "apply" and "ExternalSecret" in c.get("kinds", [])
        ], f"ExternalSecret must never be applied on {case_name}"


@pytest.mark.parametrize(
    ("case_name", "expected_err", "expect_job_applied"),
    [
        ("pre_migration_peer_shared_es_blocks_job", "shares externalsecret", False),
        ("pre_migration_peer_shared_db_blocks_job", "shares verified", False),
        (
            "pre_migration_db_identity_mismatch_blocks_job",
            "does not match runtime database_url",
            False,
        ),
        (
            "pre_migration_secret_drift_blocks_job",
            "drifted during pre-migration",
            False,
        ),
        ("post_migration_peer_shared_db_blocks_api", "shares verified", True),
        (
            "post_migration_db_identity_mismatch_blocks_api",
            "does not match runtime database_url",
            True,
        ),
        (
            "post_migration_secret_drift_blocks_api",
            "drifted during post-migration",
            True,
        ),
    ],
)
def test_make_k8s_deploy_reuses_cd_pre_and_post_migration_safety_checks(
    tmp_path: Path,
    case_name: str,
    expected_err: str,
    expect_job_applied: bool,
) -> None:
    """Manual k8s_deploy.py must enforce CD pre/post-migration peer isolation, DB identity parity, and Secret drift checks."""
    pinned_dir = _prepare_pinned_k8s_dir(tmp_path)
    target_db = "postgresql+asyncpg://app:p@[2001:db8::1]:5432/research_db"
    target_redis = "redis://:p@[2001:db8::11]:6379/0"
    peer_redis = "redis://:p@[2001:db8::22]:6379/0"

    peer_matching_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "200",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    peer_dep = _make_deployment(
        "staging",
        replicas=2,
        status_replicas=2,
        template_annotations=peer_matching_ann,
    )
    peer_dep["spec"]["template"]["spec"]["containers"] = _valid_api_containers()
    peer_pod = _make_pod(
        "staging",
        "research-api-staging-1",
        annotations=peer_matching_ann,
        creation_timestamp="2026-12-03T10:05:00Z",
        containers=_valid_api_containers(),
    )

    state: dict[str, Any] = {
        "namespaces": ["research-platform", "staging"],
        "deployments": [],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "services": [],
        "externalsecrets": [],
        "secrets": _default_secrets_bundle(
            "research-platform",
            db_url=target_db,
            migrator_db_url=(
                "postgresql+asyncpg://migrator:p@[2001:db8::1]:5432/other_db"
                if case_name == "pre_migration_db_identity_mismatch_blocks_job"
                else target_db
            ),
            redis_url=target_redis,
        ),
        "refresh_behavior": "advance",
        "job_behavior": "complete",
    }

    if case_name == "pre_migration_peer_shared_es_blocks_job":
        state["deployments"] = [peer_dep]
        state["pods"] = [peer_pod]
        state["externalsecrets"] = _default_external_secrets_bundle("staging")
        state["secrets"].extend(
            _default_secrets_bundle(
                "staging",
                db_url=target_db,
                redis_url=peer_redis,
                resource_version="200",
            )
        )
    elif case_name == "pre_migration_peer_shared_db_blocks_job":
        state["deployments"] = [peer_dep]
        state["pods"] = [peer_pod]
        state["externalsecrets"] = _default_external_secrets_bundle(
            "staging",
            store_name="staging-secret-store",
            key_prefix="staging-only",
        )
        state["secrets"].extend(
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://staging_u:staging_p@[2001:db8::1]:5432/research_db",
                redis_url=peer_redis,
                resource_version="200",
            )
        )
    elif case_name == "pre_migration_secret_drift_blocks_job":
        state["inject_after_secret_sync_complete"] = {
            "bump_secret_rv": "research-platform-migration-secrets",
        }
    elif case_name == "post_migration_peer_shared_db_blocks_api":
        state["externalsecrets"] = _default_external_secrets_bundle(
            "staging",
            store_name="staging-secret-store",
            key_prefix="staging-only",
        )
        state["secrets"].extend(
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://staging_u:staging_p@[2001:db8::1]:5432/research_db",
                redis_url=peer_redis,
                resource_version="200",
            )
        )
        state["inject_after_migration_wait"] = {
            "deployments": [peer_dep],
            "pods": [peer_pod],
        }
    elif case_name == "post_migration_db_identity_mismatch_blocks_api":
        state["inject_after_migration_wait"] = {
            "mutate_secret_data": {
                "research-platform-secrets": {
                    "DATABASE_URL": _b64(
                        "postgresql+asyncpg://app:p@[2001:db8::1]:5432/different_db"
                    )
                }
            }
        }
    elif case_name == "post_migration_secret_drift_blocks_api":
        state["inject_after_migration_wait"] = {
            "bump_secret_rv": "research-platform-secrets",
        }

    case_dir = tmp_path / case_name
    bin_dir, _, log_file = _write_stub_kubectl(case_dir, state)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "EXTERNAL_SECRET_SYNC_TIMEOUT_SECONDS": "10",
        "EXTERNAL_SECRET_POLL_INTERVAL_SECONDS": "0.05",
    }
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "k8s_deploy.py"), str(pinned_dir)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, (
        f"scripts/k8s_deploy.py MUST fail closed on {case_name}!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert expected_err in proc.stderr.lower(), (
        f"Expected {expected_err!r} in stderr for {case_name}; got: {proc.stderr!r}"
    )
    calls = _read_calls(log_file)
    job_applied = any(
        c["cmd"] == "apply" and "Job" in c.get("kinds", []) for c in calls
    )
    assert job_applied is expect_job_applied, (
        f"Expected Job applied={expect_job_applied} for {case_name}, got {job_applied}"
    )
    assert not any(
        c["cmd"] == "apply" and "Deployment" in c.get("kinds", []) for c in calls
    ), f"Deployment/research-api must never be applied on {case_name}"
    assert not any(
        c["cmd"] == "apply" and "HorizontalPodAutoscaler" in c.get("kinds", [])
        for c in calls
    ), f"HPA must never be applied on {case_name}"


@pytest.mark.parametrize(
    ("case_name", "job_image", "expected_err"),
    [
        (
            "migration_job_mutable_tag",
            "gcr.io/PROJECT_ID/research-platform-api:latest",
            "not pinned by digest",
        ),
        (
            "migration_job_different_valid_digest",
            f"gcr.io/PROJECT_ID/research-platform-api@sha256:{'b' * 64}",
            "does not match",
        ),
    ],
)
def test_make_k8s_deploy_rejects_unpinned_or_mismatched_migration_job_image_before_apply(
    tmp_path: Path,
    case_name: str,
    job_image: str,
    expected_err: str,
) -> None:
    """Manual k8s_deploy.py and both validators must require Job/research-db-migrate and Deployment/research-api to share the same non-placeholder digest before applying anything."""
    import importlib.util

    pinned_dir = _prepare_pinned_k8s_dir(tmp_path)
    # Pin Deployment/research-api directly to sha256:aaaa... while setting Job/research-db-migrate
    # to the test's unpinned or mismatched image, removing the shared image transformer.
    kust_path = pinned_dir / "kustomization.yaml"
    kust_doc = yaml.safe_load(kust_path.read_text(encoding="utf-8"))
    kust_doc["images"] = [
        img
        for img in kust_doc.get("images", [])
        if img.get("name") != "gcr.io/PROJECT_ID/research-platform-api"
    ]
    kust_path.write_text(yaml.safe_dump(kust_doc), encoding="utf-8")

    dep_path = pinned_dir / "deployment-api.yaml"
    dep_doc = yaml.safe_load(dep_path.read_text(encoding="utf-8"))
    dep_doc["spec"]["template"]["spec"]["containers"][0]["image"] = (
        f"gcr.io/PROJECT_ID/research-platform-api@sha256:{'a' * 64}"
    )
    dep_path.write_text(yaml.safe_dump(dep_doc), encoding="utf-8")

    job_path = pinned_dir / "job-migrate.yaml"
    job_doc = yaml.safe_load(job_path.read_text(encoding="utf-8"))
    job_doc["spec"]["template"]["spec"]["containers"][0]["image"] = job_image
    job_path.write_text(yaml.safe_dump(job_doc), encoding="utf-8")

    # 1. Verify cd_cutover_gate._verify_rendered_target_workloads independently rejects it.
    built = subprocess.run(
        ["kustomize", "build", str(pinned_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    rendered_docs = [d for d in yaml.safe_load_all(built.stdout) if d]
    gate_spec = importlib.util.spec_from_file_location(
        "cd_cutover_gate_job_image_test",
        REPO_ROOT / "scripts" / "cd_cutover_gate.py",
    )
    assert gate_spec is not None and gate_spec.loader is not None
    gate_mod = importlib.util.module_from_spec(gate_spec)
    sys.modules["cd_cutover_gate_job_image_test"] = gate_mod
    try:
        gate_spec.loader.exec_module(gate_mod)
        with pytest.raises(SystemExit) as exc_info:
            gate_mod._verify_rendered_target_workloads(
                rendered_docs, "research-platform"
            )
        assert expected_err in str(exc_info.value).lower()
    finally:
        sys.modules.pop("cd_cutover_gate_job_image_test", None)

    # 2. Verify scripts/k8s_deploy.py rejects it before any kubectl call (not even Namespace apply).
    state = {
        "namespaces": [],
        "deployments": [],
        "pods": [],
        "hpas": [],
        "jobs": [],
        "services": [],
        "externalsecrets": [],
        "secrets": _default_secrets_bundle("research-platform"),
        "refresh_behavior": "advance",
        "job_behavior": "complete",
    }
    case_dir = tmp_path / case_name
    bin_dir, _, log_file = _write_stub_kubectl(case_dir, state)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "EXTERNAL_SECRET_SYNC_TIMEOUT_SECONDS": "10",
        "EXTERNAL_SECRET_POLL_INTERVAL_SECONDS": "0.05",
    }
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "k8s_deploy.py"), str(pinned_dir)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, (
        f"scripts/k8s_deploy.py MUST reject {case_name} before applying anything!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert expected_err in proc.stderr.lower(), (
        f"Expected {expected_err!r} in stderr for {case_name}; got: {proc.stderr!r}"
    )
    assert _read_calls(log_file) == [], (
        f"No kubectl calls (not even Namespace apply) may run on {case_name}: {_read_calls(log_file)}"
    )


# ---------------------------------------------------------------------------
# Wave B Step 4B: Build-job cluster credential scope
# ---------------------------------------------------------------------------


def test_build_image_job_uses_registry_only_credential_never_cluster_deploy_secret() -> (
    None
):
    """build-image runs outside protected environments and must consume only registry-scoped GCP_IMAGE_PUSH_SA_KEY, never cluster-capable GCP_FENCED_DEPLOY_SA_KEY."""
    cd = _load_cd()
    build_job = cd["jobs"]["build-image"]
    build_dump = yaml.safe_dump(build_job)
    assert "GCP_FENCED_DEPLOY_SA_KEY" not in build_dump, (
        "build-image must never reference cluster-capable GCP_FENCED_DEPLOY_SA_KEY outside protected environments"
    )
    assert "GCP_SA_KEY" not in build_dump, (
        "build-image must never reference legacy GCP_SA_KEY"
    )
    assert "GKE_CLUSTER_NAME" not in build_dump and "get-credentials" not in build_dump
    auth_steps = [
        step
        for step in build_job.get("steps", [])
        if str(step.get("uses", "")).startswith("google-github-actions/auth")
    ]
    assert len(auth_steps) == 1
    assert (
        auth_steps[0]["with"]["credentials_json"]
        == "${{ secrets.GCP_IMAGE_PUSH_SA_KEY }}"
    )

    for jname, job in cd["jobs"].items():
        if "GCP_FENCED_DEPLOY_SA_KEY" in yaml.safe_dump(job):
            assert job.get("environment") in ("staging", "production"), (
                f"Job {jname} references GCP_FENCED_DEPLOY_SA_KEY outside a protected environment"
            )

    guide = (REPO_ROOT / "docs" / "deployment-monitoring-guide.md").read_text(
        encoding="utf-8"
    )
    assert "GCP_IMAGE_PUSH_SA_KEY" in guide
    assert "build-image` authenticates with `GCP_FENCED_DEPLOY_SA_KEY`" not in guide

    # google-github-actions/auth writes gha-creds-*.json into the workspace before Docker build.
    dockerignore_lines = [
        line.strip()
        for line in (REPO_ROOT / ".dockerignore")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert "gha-creds-*.json" in dockerignore_lines, (
        ".dockerignore must exclude google-github-actions/auth credential files (gha-creds-*.json)"
    )
    sample_cred = "gha-creds-0123456789abcdef.json"
    excluded = False
    for pattern in dockerignore_lines:
        if pattern.startswith("!"):
            if fnmatch.fnmatchcase(sample_cred, pattern[1:]):
                excluded = False
        elif fnmatch.fnmatchcase(sample_cred, pattern):
            excluded = True
    assert excluded, (
        f".dockerignore must exclude {sample_cred!r} without re-including it via a later negation rule"
    )


# ---------------------------------------------------------------------------
# Wave B Step 4C: PostgreSQL runbook URI compatibility (`postgresql+asyncpg://` -> libpq)
# ---------------------------------------------------------------------------


def test_postgres_runbook_converts_sqlalchemy_uri_to_libpq_for_psql(
    tmp_path: Path,
) -> None:
    """Upgrade and rollback runbooks must convert SQLAlchemy postgresql+<driver>:// URLs to libpq URIs and chain psql on successful conversion."""
    guide = (REPO_ROOT / "docs" / "deployment-monitoring-guide.md").read_text(
        encoding="utf-8"
    )
    assert 'psql "$MIGRATION_DATABASE_URL"' not in guide, (
        "Runbook must not pass raw SQLAlchemy MIGRATION_DATABASE_URL (e.g. postgresql+asyncpg://) directly to psql"
    )
    assert guide.count('psql "$PSQL_MIGRATION_URL" -v ON_ERROR_STOP=1') >= 2, (
        "Both upgrade and rollback drain checks must invoke psql with the converted PSQL_MIGRATION_URL"
    )

    bash_blocks = [
        textwrap.dedent(block).strip()
        for block in re.findall(r"```bash\n(.*?)\n\s*```", guide, re.DOTALL)
        if "PSQL_MIGRATION_URL" in block
    ]
    assert len(bash_blocks) == 2, (
        f"Expected 2 executable drain-check bash blocks (upgrade and rollback), found {len(bash_blocks)}"
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    log_path = tmp_path / "psql_calls.jsonl"
    psql_stub = bin_dir / "psql"
    psql_stub.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"with open({str(log_path)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )
    psql_stub.chmod(
        psql_stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )

    base_env = {k: v for k, v in os.environ.items() if k != "MIGRATION_DATABASE_URL"}
    base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '')}"

    valid_cases = [
        (
            "postgresql+asyncpg://cerebro_migrator:s3cr3t@10.0.0.5:5432/research_db?sslmode=require",
            "postgresql://cerebro_migrator:s3cr3t@10.0.0.5:5432/research_db?sslmode=require",
        ),
        (
            "postgresql+asyncpg://cerebro_migrator:s3cr3t@/research_db?host=/cloudsql/proj:us-central1:inst",
            "postgresql://cerebro_migrator:s3cr3t@/research_db?host=/cloudsql/proj:us-central1:inst",
        ),
        (
            "postgresql+psycopg://cerebro_migrator:p@db.internal:5432/research",
            "postgresql://cerebro_migrator:p@db.internal:5432/research",
        ),
        (
            "POSTGRESQL+ASYNCPG://cerebro_migrator:p@[2001:db8::1]:5432/research",
            "postgresql://cerebro_migrator:p@[2001:db8::1]:5432/research",
        ),
        (
            "postgresql://cerebro_migrator:p@10.0.0.5:5432/research",
            "postgresql://cerebro_migrator:p@10.0.0.5:5432/research",
        ),
        (
            "postgres://cerebro_migrator:p@10.0.0.5:5432/research",
            "postgres://cerebro_migrator:p@10.0.0.5:5432/research",
        ),
    ]
    for block_idx, block in enumerate(bash_blocks):
        for raw_url, expected in valid_cases:
            log_path.write_text("", encoding="utf-8")
            proc = subprocess.run(
                ["bash", "-c", block],
                env={**base_env, "MIGRATION_DATABASE_URL": raw_url},
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, (
                f"Block {block_idx} failed for valid URL {raw_url!r}: {proc.stderr}"
            )
            calls = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            assert calls == [[expected, "-v", "ON_ERROR_STOP=1"]], (
                f"Block {block_idx} passed unexpected psql args for {raw_url!r}: {calls}"
            )
            assert "+" not in calls[0][0].split("://", 1)[0]

        # Run WITHOUT set -e (matching interactive operator shells): unset and malformed URLs
        # must fail non-zero and NEVER invoke psql.
        for bad_label, bad_env in (
            ("unset", base_env),
            ("empty", {**base_env, "MIGRATION_DATABASE_URL": ""}),
            ("mysql", {**base_env, "MIGRATION_DATABASE_URL": "mysql://u:p@host/db"}),
            ("http", {**base_env, "MIGRATION_DATABASE_URL": "http://host/db"}),
        ):
            log_path.write_text("", encoding="utf-8")
            proc = subprocess.run(
                ["bash", "-c", block],
                env=bad_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0, (
                f"Block {block_idx} MUST exit non-zero for {bad_label} MIGRATION_DATABASE_URL"
            )
            calls = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            assert calls == [], (
                f"Block {block_idx} MUST NOT invoke psql when URL conversion fails ({bad_label}); got {calls}"
            )


# ---------------------------------------------------------------------------
# Wave B Step 4D: Release idempotency, staging notification safety, named Secret privacy
# ---------------------------------------------------------------------------


def _run_github_script_js(
    script_body: str,
    harness_prefix: str,
    cwd: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    wrapped = (
        f"{harness_prefix}\n"
        "(async () => {\n"
        f"{script_body}\n"
        "})().then(() => {\n"
        "  console.log('__HARNESS_RESULT__=' + JSON.stringify(__calls));\n"
        "}).catch((err) => {\n"
        "  console.error(err && err.stack ? err.stack : String(err));\n"
        "  process.exit(1);\n"
        "});\n"
    )
    return subprocess.run(
        ["node", "-e", wrapped],
        cwd=cwd,
        env={**os.environ, **(extra_env or {})},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "cd_created_release_first",
        "concurrent_422_already_exists_race",
        "fresh_release_creation",
        "retry_existing_complete_assets",
    ],
)
def test_release_workflow_create_release_handles_cd_first_existing_release_and_assets(
    tmp_path: Path,
    scenario: str,
) -> None:
    """release.yml must build Python distributions once, retain both OS CLI binaries, and upload the complete two-OS asset set idempotently on first publication and retry."""
    release_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(
            encoding="utf-8"
        )
    )
    build_job = release_wf["jobs"]["build-release-artifacts"]
    matrix_oses = build_job["strategy"]["matrix"]["os"]
    assert "ubuntu-latest" in matrix_oses and "macos-latest" in matrix_oses

    dist_step = next(
        s for s in build_job["steps"] if s.get("name") == "Build wheel and sdist"
    )
    cli_step = next(
        s for s in build_job["steps"] if s.get("name") == "Build CLI binary"
    )
    assert "if" not in cli_step, (
        "CLI binary must still be built on both Linux and macOS"
    )

    dist_if = str(dist_step.get("if", "")).strip()
    builds_dist_on_linux = (
        not dist_if
        or "runner.os == 'Linux'" in dist_if
        or 'runner.os == "Linux"' in dist_if
        or "matrix.os == 'ubuntu-latest'" in dist_if
    )
    builds_dist_on_macos = (
        not dist_if
        or "runner.os == 'macOS'" in dist_if
        or 'runner.os == "macOS"' in dist_if
        or "matrix.os == 'macos-latest'" in dist_if
    )
    assert builds_dist_on_linux and not builds_dist_on_macos, (
        f"Build wheel and sdist must run on only one OS to avoid duplicate sdist/wheel uploads; got if={dist_if!r}"
    )

    step = next(
        s
        for s in release_wf["jobs"]["create-release"]["steps"]
        if s.get("name") == "Create release"
    )
    script = str(step["with"]["script"])
    script = script.replace("${{ needs.validate-version.outputs.version }}", "v1.2.3")
    script = script.replace(
        "${{ needs.validate-version.outputs.is_prerelease }}", "false"
    )

    # Populate a realistic two-OS artifact layout matching build-release-artifacts.
    work = tmp_path / scenario
    (work / "artifacts" / "changelog").mkdir(parents=True)
    (work / "artifacts" / "changelog" / "changelog.md").write_text(
        "## What's Changed\n- feat: release\n", encoding="utf-8"
    )
    linux_dir = work / "artifacts" / "release-artifacts-Linux"
    (linux_dir / "dist").mkdir(parents=True)
    if builds_dist_on_linux:
        (linux_dir / "dist" / "research_platform-1.2.3-py3-none-any.whl").write_bytes(
            b"wheel"
        )
        (linux_dir / "dist" / "research_platform-1.2.3.tar.gz").write_bytes(b"sdist")
    (linux_dir / "dist" / "research-cli-Linux").write_bytes(b"cli-linux")

    macos_dir = work / "artifacts" / "release-artifacts-macOS"
    (macos_dir / "dist").mkdir(parents=True)
    if builds_dist_on_macos:
        (macos_dir / "dist" / "research_platform-1.2.3-py3-none-any.whl").write_bytes(
            b"wheel"
        )
        (macos_dir / "dist" / "research_platform-1.2.3.tar.gz").write_bytes(b"sdist")
    (macos_dir / "dist" / "research-cli-macOS").write_bytes(b"cli-macos")

    expected_assets = {
        "research_platform-1.2.3-py3-none-any.whl",
        "research_platform-1.2.3.tar.gz",
        "research-cli-Linux",
        "research-cli-macOS",
    }
    initial_assets_by_scenario: dict[str, list[dict[str, Any]]] = {
        "cd_created_release_first": [{"id": 99, "name": "research-cli-Linux"}],
        "retry_existing_complete_assets": [
            {"id": 101, "name": "research_platform-1.2.3-py3-none-any.whl"},
            {"id": 102, "name": "research_platform-1.2.3.tar.gz"},
            {"id": 103, "name": "research-cli-Linux"},
            {"id": 104, "name": "research-cli-macOS"},
        ],
        "concurrent_422_already_exists_race": [],
        "fresh_release_creation": [],
    }

    harness = f"""
const __scenario = {json.dumps(scenario)};
const __calls = [];
let __getCount = 0;
let __nextAssetId = 500;
const __liveAssets = new Map({json.dumps(initial_assets_by_scenario[scenario])}.map((a) => [a.name, a.id]));
const context = {{
  repo: {{ owner: 'acme', repo: 'cerebro' }},
  ref: 'refs/tags/v1.2.3',
  sha: 'abcdef123456',
}};
const github = {{
  rest: {{
    repos: {{
      async getReleaseByTag(params) {{
        __calls.push({{ fn: 'getReleaseByTag', params }});
        __getCount += 1;
        if (__scenario === 'cd_created_release_first' || __scenario === 'retry_existing_complete_assets') {{
          return {{
            data: {{
              id: 42,
              html_url: 'https://github.com/acme/cerebro/releases/tag/v1.2.3',
              assets: Array.from(__liveAssets.entries()).map(([name, id]) => ({{ id, name }})),
            }},
          }};
        }}
        if (__scenario === 'concurrent_422_already_exists_race' && __getCount >= 2) {{
          return {{
            data: {{
              id: 77,
              html_url: 'https://github.com/acme/cerebro/releases/tag/v1.2.3',
              assets: [],
            }},
          }};
        }}
        const e = new Error('Not Found');
        e.status = 404;
        throw e;
      }},
      async createRelease(params) {{
        __calls.push({{ fn: 'createRelease', params }});
        if (
          __scenario === 'cd_created_release_first' ||
          __scenario === 'retry_existing_complete_assets' ||
          __scenario === 'concurrent_422_already_exists_race'
        ) {{
          const e = new Error('Validation Failed');
          e.status = 422;
          e.response = {{ data: {{ errors: [{{ code: 'already_exists' }}] }} }};
          throw e;
        }}
        return {{
          data: {{
            id: 88,
            html_url: 'https://github.com/acme/cerebro/releases/tag/v1.2.3',
            assets: [],
          }},
        }};
      }},
      async updateRelease(params) {{
        __calls.push({{ fn: 'updateRelease', params }});
        return {{
          data: {{
            id: params.release_id,
            html_url: 'https://github.com/acme/cerebro/releases/tag/v1.2.3',
            assets: Array.from(__liveAssets.entries()).map(([name, id]) => ({{ id, name }})),
          }},
        }};
      }},
      async listReleaseAssets(params) {{
        __calls.push({{ fn: 'listReleaseAssets', params }});
        return {{
          data: Array.from(__liveAssets.entries()).map(([name, id]) => ({{ id, name }})),
        }};
      }},
      async deleteReleaseAsset(params) {{
        __calls.push({{ fn: 'deleteReleaseAsset', params }});
        for (const [name, id] of __liveAssets.entries()) {{
          if (id === params.asset_id) {{
            __liveAssets.delete(name);
          }}
        }}
        return {{}};
      }},
      async uploadReleaseAsset(params) {{
        if (__liveAssets.has(params.name)) {{
          const e = new Error(`Validation Failed: asset ${{params.name}} already_exists`);
          e.status = 422;
          e.response = {{ data: {{ errors: [{{ code: 'already_exists', field: 'name' }}] }} }};
          throw e;
        }}
        const id = ++__nextAssetId;
        __liveAssets.set(params.name, id);
        __calls.push({{ fn: 'uploadReleaseAsset', release_id: params.release_id, name: params.name, id }});
        return {{ data: {{ id, name: params.name }} }};
      }},
    }},
  }},
}};
"""
    proc = _run_github_script_js(
        script,
        harness,
        work,
        extra_env={"RELEASE_VERSION": "v1.2.3", "IS_PRERELEASE": "false"},
    )
    assert proc.returncode == 0, (
        f"release.yml Create release failed on {scenario}!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    result_line = next(
        line
        for line in proc.stdout.splitlines()
        if line.startswith("__HARNESS_RESULT__=")
    )
    calls = json.loads(result_line.split("=", 1)[1])
    uploaded = [c["name"] for c in calls if c["fn"] == "uploadReleaseAsset"]
    assert len(uploaded) == len(expected_assets), (
        f"Each asset must be uploaded exactly once without duplicates; got {uploaded}"
    )
    assert set(uploaded) == expected_assets, (
        f"Expected complete two-OS asset set {sorted(expected_assets)}; got {sorted(uploaded)}"
    )
    if scenario == "cd_created_release_first":
        assert not any(c["fn"] == "createRelease" for c in calls)
        assert any(
            c["fn"] == "updateRelease" and c["params"]["release_id"] == 42
            for c in calls
        )
        assert any(
            c["fn"] == "deleteReleaseAsset" and c["params"]["asset_id"] == 99
            for c in calls
        )
    elif scenario == "retry_existing_complete_assets":
        assert not any(c["fn"] == "createRelease" for c in calls)
        deleted_ids = {
            c["params"]["asset_id"] for c in calls if c["fn"] == "deleteReleaseAsset"
        }
        assert deleted_ids == {101, 102, 103, 104}
    elif scenario == "concurrent_422_already_exists_race":
        assert any(
            c["fn"] == "updateRelease" and c["params"]["release_id"] == 77
            for c in calls
        )


def test_release_workflow_rejects_duplicate_asset_basenames_and_passes_actionlint(
    tmp_path: Path,
) -> None:
    """create-release must fail fast on duplicate artifact basenames across OS trees, and release.yml must pass actionlint/ShellCheck cleanly."""
    release_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(
            encoding="utf-8"
        )
    )
    step = next(
        s
        for s in release_wf["jobs"]["create-release"]["steps"]
        if s.get("name") == "Create release"
    )
    script = str(step["with"]["script"])
    script = script.replace("${{ needs.validate-version.outputs.version }}", "v1.2.3")
    script = script.replace(
        "${{ needs.validate-version.outputs.is_prerelease }}", "false"
    )

    work = tmp_path / "dup-basename"
    (work / "artifacts" / "changelog").mkdir(parents=True)
    (work / "artifacts" / "changelog" / "changelog.md").write_text(
        "notes\n", encoding="utf-8"
    )
    for os_name in ("Linux", "macOS"):
        d = work / "artifacts" / f"release-artifacts-{os_name}" / "dist"
        d.mkdir(parents=True)
        (d / "research_platform-1.2.3.tar.gz").write_bytes(b"sdist")

    harness = """
const __calls = [];
const context = { repo: { owner: 'acme', repo: 'cerebro' } };
const github = {
  rest: {
    repos: {
      async getReleaseByTag() { const e = new Error('Not Found'); e.status = 404; throw e; },
      async createRelease() { return { data: { id: 88, html_url: 'https://example/r' } }; },
      async listReleaseAssets() { return { data: [] }; },
      async deleteReleaseAsset() { return {}; },
      async uploadReleaseAsset(params) {
        __calls.push({ fn: 'uploadReleaseAsset', name: params.name });
        return { data: { id: 1, name: params.name } };
      },
    },
  },
};
"""
    proc = _run_github_script_js(
        script,
        harness,
        work,
        extra_env={"RELEASE_VERSION": "v1.2.3", "IS_PRERELEASE": "false"},
    )
    assert proc.returncode != 0, (
        f"create-release MUST reject duplicate asset basenames across artifact directories!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert "duplicate" in proc.stderr.lower(), (
        f"Expected duplicate asset error message; got stderr={proc.stderr!r}"
    )

    if shutil.which("actionlint") is not None:
        lint = subprocess.run(
            ["actionlint", str(REPO_ROOT / ".github" / "workflows" / "release.yml")],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert lint.returncode == 0, (
            f"actionlint reported issues in .github/workflows/release.yml:\n"
            f"stdout={lint.stdout}\nstderr={lint.stderr}"
        )


def test_release_validate_version_uses_env_vars_read_only_perms_and_blocks_injection(
    tmp_path: Path,
) -> None:
    """validate-version must restrict permissions to contents: read, pass dispatch/tag values via env vars, and reject injection-shaped versions without executing shell payloads."""
    release_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(
            encoding="utf-8"
        )
    )
    validate_job = release_wf["jobs"]["validate-version"]
    assert validate_job.get("permissions") == {"contents": "read"}, (
        "validate-version must explicitly restrict permissions to contents: read "
        f"(got {validate_job.get('permissions')!r})"
    )

    step = next(
        s for s in validate_job["steps"] if s.get("name") == "Determine version"
    )
    run_script = str(step["run"])
    assert "${{" not in run_script, (
        "Determine version must not interpolate GitHub expressions directly into shell source"
    )

    step_env = step.get("env")
    assert isinstance(step_env, dict), "Determine version must pass inputs via step env"
    expr_to_var = {str(v).strip(): k for k, v in step_env.items()}
    event_var = expr_to_var.get("${{ github.event_name }}")
    input_var = expr_to_var.get("${{ github.event.inputs.version }}")
    ref_var = expr_to_var.get("${{ github.ref_name }}")
    assert event_var and input_var and ref_var, (
        "Determine version env must map github.event_name, github.event.inputs.version, "
        f"and github.ref_name; got {step_env!r}"
    )

    def _run_validate(
        event_name: str, input_version: str, ref_name: str, label: str
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
        out_file = tmp_path / f"{label}.out"
        out_file.write_text("", encoding="utf-8")
        proc = subprocess.run(
            ["bash", "-c", run_script],
            env={
                "PATH": os.environ.get("PATH", ""),
                "GITHUB_OUTPUT": str(out_file),
                event_var: event_name,
                input_var: input_version,
                ref_var: ref_name,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        outputs: dict[str, str] = {}
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                outputs[k] = v
        return proc, outputs

    canary = tmp_path / "pwned-canary"
    injection_payloads = [
        f'v1.0.0$(touch "{canary}")',
        f'v1.0.0"; touch "{canary}"; #',
        f"`touch {canary}`",
    ]
    for idx, payload in enumerate(injection_payloads):
        proc_dispatch, out_dispatch = _run_validate(
            "workflow_dispatch", payload, "main", f"dispatch-inj-{idx}"
        )
        assert proc_dispatch.returncode != 0, (
            f"Injection-shaped dispatch version {payload!r} must be rejected"
        )
        assert out_dispatch == {}
        assert not canary.exists(), (
            f"Shell injection executed for dispatch payload {payload!r}"
        )

        proc_tag, out_tag = _run_validate("push", "", payload, f"tag-inj-{idx}")
        assert proc_tag.returncode != 0, (
            f"Injection-shaped tag {payload!r} must be rejected"
        )
        assert out_tag == {}
        assert not canary.exists(), (
            f"Shell injection executed for tag payload {payload!r}"
        )

    proc_rel, out_rel = _run_validate(
        "workflow_dispatch", "v1.2.3", "main", "valid-rel"
    )
    assert proc_rel.returncode == 0, proc_rel.stderr
    assert out_rel == {"version": "v1.2.3", "is_prerelease": "false"}

    proc_pre, out_pre = _run_validate("push", "", "v2.0.0-rc1", "valid-pre")
    assert proc_pre.returncode == 0, proc_pre.stderr
    assert out_pre == {"version": "v2.0.0-rc1", "is_prerelease": "true"}


@pytest.mark.parametrize(
    ("scenario", "payload"),
    [
        ("workflow_dispatch_missing_deployment_payload", {}),
        ("deployment_event_payload_present", {"deployment": {"id": 555}}),
    ],
)
def test_staging_deploy_notification_handles_missing_deployment_payload(
    tmp_path: Path,
    scenario: str,
    payload: dict[str, Any],
) -> None:
    """deploy-staging Notify deployment success must not crash when context.payload.deployment is absent (workflow_dispatch/push) and must use HTTPS when present."""
    cd = _load_cd()
    step = _step_by_name(cd, "deploy-staging", "Notify deployment success")
    script = str(step["with"]["script"])
    harness = f"""
const __calls = [];
const context = {{
  repo: {{ owner: 'acme', repo: 'cerebro' }},
  ref: 'refs/heads/develop',
  sha: '1234567890ab',
  payload: {json.dumps(payload)},
}};
const core = {{
  notice(msg) {{ __calls.push({{ fn: 'notice', msg }}); }},
  info(msg) {{ __calls.push({{ fn: 'info', msg }}); }},
}};
const github = {{
  rest: {{
    repos: {{
      async createDeploymentStatus(params) {{
        __calls.push({{ fn: 'createDeploymentStatus', params }});
        return {{}};
      }},
    }},
  }},
}};
"""
    proc = _run_github_script_js(script, harness, tmp_path)
    assert proc.returncode == 0, (
        f"deploy-staging Notify deployment success failed on {scenario}!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    result_line = next(
        line
        for line in proc.stdout.splitlines()
        if line.startswith("__HARNESS_RESULT__=")
    )
    calls = json.loads(result_line.split("=", 1)[1])
    if scenario == "workflow_dispatch_missing_deployment_payload":
        assert not [c for c in calls if c["fn"] == "createDeploymentStatus"]
        assert [c for c in calls if c["fn"] in ("notice", "info")]
    else:
        status_calls = [c for c in calls if c["fn"] == "createDeploymentStatus"]
        assert len(status_calls) == 1
        assert status_calls[0]["params"]["deployment_id"] == 555
        assert status_calls[0]["params"]["environment_url"].startswith("https://")


def test_cutover_gate_reads_only_named_secrets_never_lists_namespace_secrets(
    tmp_path: Path,
) -> None:
    """Cutover gate must fetch only named research-platform-secrets and research-platform-migration-secrets, never listing all Secrets in target or peer namespaces, and must fail closed on Forbidden."""
    cd = _load_cd()
    staging_gate = _step_by_name(cd, "deploy-staging", "Fail-closed staging cutover")
    rendered_staging = _render_k8s_manifest(tmp_path, "staging")

    matching_ann = {
        "cerebro.research-platform.io/secrets-resource-version": "200",
        "cerebro.research-platform.io/secrets-sync-token": "prior-sync-token",
    }
    prod_dep = _make_deployment(
        "production",
        replicas=3,
        status_replicas=3,
        template_annotations=matching_ann,
    )
    prod_dep["spec"]["template"]["spec"]["containers"] = _valid_api_containers()
    base_state = {
        "namespaces": ["staging", "production"],
        "deployments": [
            _make_deployment("staging", replicas=0),
            prod_dep,
        ],
        "pods": [
            _make_pod(
                "production",
                "research-api-prod-1",
                annotations=matching_ann,
                creation_timestamp="2026-12-03T10:05:00Z",
                containers=_valid_api_containers(),
            )
        ],
        "hpas": [_make_hpa("production")],
        "jobs": [],
        "services": [],
        "externalsecrets": (
            _default_external_secrets_bundle("staging")
            + _default_external_secrets_bundle(
                "production",
                store_name="prod-secret-store",
                key_prefix="prod-only",
                refresh_time="2026-12-03T10:00:00Z",
            )
        ),
        "secrets": (
            _default_secrets_bundle(
                "staging",
                db_url="postgresql+asyncpg://u1:p1@[2001:db8::1]:5432/staging",
                redis_url="redis://:p1@[2001:db8::11]:6379/0",
            )
            + _default_secrets_bundle(
                "production",
                db_url="postgresql+asyncpg://u2:p2@[2001:db8::2]:5432/prod",
                redis_url="redis://:p2@[2001:db8::12]:6379/0",
                resource_version="200",
            )
            + [
                _make_secret(
                    "production",
                    "unrelated-third-party-tls",
                    {"tls.key": "PRIVATE-UNRELATED-SECRET"},
                )
            ]
        ),
    }

    # 1. Listing all secrets (`get secrets`) is explicitly forbidden; named `get secret <name>` succeeds.
    named_only_state = {
        **base_state,
        "fail_rules": [
            {
                "match": "get secrets",
                "stderr": "Error from server (Forbidden): secrets is forbidden: cannot list resource",
                "code": 1,
            }
        ],
    }
    ok_dir = tmp_path / "named-secrets-only"
    bin_dir, _, log_file = _write_stub_kubectl(ok_dir, named_only_state)
    proc, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir,
        ok_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc.returncode == 0, (
        "Cutover gate MUST read only named secrets without listing all namespace secrets!\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    calls = _read_calls(log_file)
    secret_gets = [
        c["argv"]
        for c in calls
        if c["cmd"] == "get"
        and any(
            tok in ("secret", "secrets") or tok.startswith("secret/")
            for tok in c["argv"]
        )
    ]
    assert secret_gets, "Expected named secret get calls"
    allowed_names = {"research-platform-secrets", "research-platform-migration-secrets"}
    for argv in secret_gets:
        assert "secrets" not in argv, f"Must never list all secrets: {argv}"
        assert any(
            name in argv or f"secret/{name}" in argv for name in allowed_names
        ), f"Unexpected secret get argv: {argv}"

    # 2. Forbidden error on a named peer secret read (even optional migration secret) MUST fail closed.
    forbidden_named_state = {
        **base_state,
        "fail_rules": [
            {
                "match": "secret research-platform-migration-secrets -n production",
                "stderr": "Error from server (Forbidden): cannot get migration secret",
                "code": 1,
            }
        ],
    }
    bad_dir = tmp_path / "forbidden-named-secret"
    bin_dir_b, _, _ = _write_stub_kubectl(bad_dir, forbidden_named_state)
    proc_b, _ = _run_bash_step(
        staging_gate["run"],
        bin_dir_b,
        bad_dir,
        {
            "TARGET_NAMESPACE": "staging",
            "RENDERED_MANIFEST": str(rendered_staging),
            "CONFIRM_DRAINED_CUTOVER": "true",
            "CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE": "true",
            "REQUIRE_STAGING_ISOLATION_CONFIRMATION": "true",
            "REQUIRE_SECRET_DIGEST_PROOF": "1",
        },
    )
    assert proc_b.returncode != 0, "Forbidden named secret read MUST fail closed!"
    assert "forbidden" in proc_b.stderr.lower(), (
        f"Expected Forbidden failure on optional peer migration secret read; got: {proc_b.stderr!r}"
    )
