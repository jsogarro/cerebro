#!/usr/bin/env python3
"""Fail-closed cutover gate and pre/post-migration recheck for CD deployments."""

from __future__ import annotations

import base64
import binascii
import datetime
import http.client
import ipaddress
import json
import os
import posixpath
import re
import subprocess  # nosec B404 - invokes pinned kubectl CLI only
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

import yaml

BACKEND_KEYS: tuple[str, ...] = (
    "DATABASE_URL",
    "REDIS_URL",
    "SECRET_KEY",
    "TOOL_BOUNDARY_REPLAY_HMAC_KEY",
    "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS",
)

# Query keys that redirect PostgreSQL connections or change the effective target
# database/schema across SQLAlchemy asyncpg vs libpq drivers.
DISALLOWED_PG_ROUTING_KEYS: frozenset[str] = frozenset(
    {
        "database",
        "dsn",
        "service",
        "servicefile",
        "target_session_attrs",
        "server_settings",
        "load_balance_hosts",
    }
)

SINGLE_VALUE_PG_KEYS: frozenset[str] = frozenset(
    {
        "dbname",
        "host",
        "hostaddr",
        "port",
        "currentschema",
        "options",
    }
)

_HOST_LABEL_RE = re.compile(
    r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*"
)
_NUMERIC_LABEL_RE = re.compile(r"(?:0x[0-9a-f]+|[0-9]+)")
_CLOUDSQL_SOCKET_RE = re.compile(
    r"/cloudsql/([a-z0-9-]+:[a-z0-9-]+:[a-z0-9-]+)(?:/\.s\.PGSQL\.\d+)?"
)
_DEPLOYMENT_STATUS_FIELDS: tuple[str, ...] = (
    "replicas",
    "readyReplicas",
    "availableReplicas",
    "updatedReplicas",
    "unavailableReplicas",
)
_SENSITIVE_ENV_OVERRIDES: frozenset[str] = frozenset(
    {"DATABASE_URL", "REDIS_URL", "MIGRATION_DATABASE_URL"}
)


@dataclass(frozen=True)
class ClusterIndex:
    """Lookup tables built from a cluster-wide Kubernetes snapshot."""

    known_namespaces: frozenset[str]
    services_by_key: Mapping[tuple[str, str], dict[str, Any]]
    services_by_ip: Mapping[str, list[dict[str, Any]]]


@dataclass(frozen=True)
class WorkloadResources:
    """Namespace or cluster-wide workload resources checked for cutover fencing."""

    deps: list[dict[str, Any]]
    pods: list[dict[str, Any]]
    hpas: list[dict[str, Any]]
    jobs: list[dict[str, Any]]
    mig_pods: list[dict[str, Any]]


@dataclass(frozen=True)
class ClusterSnapshot:
    """Cluster-wide Kubernetes resources and derived Service/namespace index."""

    workloads: WorkloadResources
    external_secrets: list[dict[str, Any]]
    services: list[dict[str, Any]]
    index: ClusterIndex


@dataclass(frozen=True)
class PeerIsolationContext:
    """Target namespace identity and policy used while validating peer namespaces."""

    target_ns: str
    target_refs: Mapping[str, tuple[str, str, str]]
    target_mig_refs: Mapping[str, tuple[str, str, str]]
    target_info: dict[str, Any] | None
    require_digest_proof: bool
    recheck_phase: str | None


def kubectl_json(*args: str) -> dict[str, Any]:
    """Run ``kubectl <args> -o json`` and require a JSON list payload."""
    proc = subprocess.run(  # nosec B603
        ["kubectl", *args, "-o", "json"],  # nosec B607
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"ERROR: kubectl {' '.join(args)} failed (exit {proc.returncode}): "
            f"{proc.stderr.strip()}"
        )
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"ERROR: kubectl {' '.join(args)} returned malformed JSON: {exc}"
        ) from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
        raise SystemExit(
            f"ERROR: kubectl {' '.join(args)} returned unexpected JSON shape"
        )
    return parsed


def parse_ts(raw: object) -> datetime.datetime | None:
    """Parse an RFC 3339 / ISO-8601 timezone-aware timestamp."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else None


def is_pos_int(val: object) -> TypeGuard[int]:
    """Return True only for positive integers (excluding bools)."""
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _verify_confirmations(
    env: Mapping[str, str],
    target_ns: str,
    *,
    require_staging_confirm: bool,
) -> None:
    if env.get("CONFIRM_DRAINED_CUTOVER") != "true":
        raise SystemExit(
            f"ERROR: {target_ns} cutover requires workflow_dispatch with "
            "confirm_drained_cutover=true after draining/fencing active attempts, "
            "removing HPA, and scaling deployment/research-api to 0. "
            "See docs/deployment-monitoring-guide.md."
        )
    if (
        require_staging_confirm
        and env.get("CONFIRM_STAGING_ISOLATION_OR_SHARED_FENCE") != "true"
    ):
        raise SystemExit(
            "ERROR: Staging deployment requires confirm_staging_isolation_or_shared_fence=true "
            "to confirm an isolated DB/Redis/secret path or that every namespace sharing the "
            "backend (including production) is drained and fenced. "
            "See docs/deployment-monitoring-guide.md."
        )
    if env.get("FENCED_DEPLOY_KEY_PRESENT") != "true":
        raise SystemExit(
            "ERROR: GCP_FENCED_DEPLOY_SA_KEY must be configured for fenced N13+ deployments."
        )
    if env.get("LEGACY_GCP_SA_KEY_PRESENT") != "false":
        raise SystemExit(
            "ERROR: Legacy GCP_SA_KEY is still present (or unset flag invalid); revoke/delete "
            "legacy GCP_SA_KEY in GCP IAM and GitHub Secrets before cutover so legacy workflow "
            "runs outside cd-deployment-fence cannot mutate the cluster. "
            "See docs/deployment-monitoring-guide.md."
        )


def _fetch_github_workflow_runs(
    parsed_api: urllib.parse.SplitResult,
    host: str,
    gh_repo: str,
    gh_token: str,
    status_name: str,
) -> dict[str, Any]:
    base_path = parsed_api.path.rstrip("/")
    req_path = (
        f"{base_path}/repos/{gh_repo}/actions/workflows/cd.yml/runs"
        f"?status={status_name}&per_page=100"
    )
    conn: http.client.HTTPConnection
    if parsed_api.scheme == "https":
        conn = http.client.HTTPSConnection(host, parsed_api.port or 443, timeout=15)
    else:
        conn = http.client.HTTPConnection(host, parsed_api.port or 80, timeout=15)
    try:
        conn.request(
            "GET",
            req_path,
            headers={
                "Authorization": f"Bearer {gh_token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        if resp.status != 200:
            raise SystemExit(
                f"ERROR: GitHub Actions runs API returned HTTP {resp.status}"
            )
        parsed = json.loads(body)
        if not isinstance(parsed, dict):
            raise SystemExit("ERROR: Unexpected GitHub Actions workflow runs JSON shape")
    except (http.client.HTTPException, OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(
            f"ERROR: Failed querying active cd.yml workflow runs ({status_name}): {exc}"
        ) from exc
    else:
        return parsed
    finally:
        conn.close()


def verify_no_other_active_cd_runs(
    env: Mapping[str, str],
    *,
    recheck_phase: str | None = None,
) -> None:
    """Fail closed if any other cd.yml workflow run is active or cannot be checked."""
    gh_token = env.get("GH_TOKEN", "")
    gh_repo = env.get("GITHUB_REPOSITORY", "")
    gh_api = env.get("GITHUB_API_URL", "").rstrip("/")
    raw_run_id = env.get("GITHUB_RUN_ID", "")
    if not (gh_token and gh_repo and gh_api and raw_run_id.isdigit()):
        label = f"{recheck_phase} run fence" if recheck_phase else "active cd.yml runs check"
        raise SystemExit(
            "ERROR: Missing GitHub Actions context "
            f"(GH_TOKEN/GITHUB_REPOSITORY/GITHUB_API_URL/GITHUB_RUN_ID) required for {label}."
        )
    parsed_api = urllib.parse.urlsplit(gh_api)
    api_host = parsed_api.hostname
    if parsed_api.scheme not in ("http", "https") or not api_host:
        raise SystemExit(f"ERROR: Invalid GITHUB_API_URL scheme or host: {gh_api!r}")

    current_run_id = int(raw_run_id)
    for status_name in ("in_progress", "queued", "waiting", "requested", "pending"):
        payload = _fetch_github_workflow_runs(
            parsed_api, api_host, gh_repo, gh_token, status_name
        )
        runs = payload.get("workflow_runs")
        total_count = payload.get("total_count")
        if not isinstance(runs, list) or not isinstance(total_count, int):
            raise SystemExit("ERROR: Unexpected GitHub Actions workflow runs JSON shape")
        if total_count > len(runs):
            raise SystemExit(
                f"ERROR: Truncated active cd.yml workflow run list for status={status_name} "
                f"({len(runs)}/{total_count}); drain active runs before cutover"
            )
        others = [r.get("id") for r in runs if r.get("id") != current_run_id]
        if others:
            raise SystemExit(
                f"ERROR: Other cd.yml workflow runs are {status_name}: {others}. "
                "Drain/cancel legacy workflow runs before cutover."
            )


def is_completed_target_migration_pod(pod: dict[str, Any]) -> bool:
    """Return True only for a cleanly Succeeded Job/research-db-migrate pod."""
    pmeta = pod.get("metadata") or {}
    plabels = pmeta.get("labels") or {}
    pstatus = pod.get("status") or {}
    if pstatus.get("phase") != "Succeeded" or plabels.get("job-name") != "research-db-migrate":
        return False
    cstatuses = pstatus.get("containerStatuses")
    if isinstance(cstatuses, list) and cstatuses:
        for cs in cstatuses:
            term = ((cs or {}).get("state") or {}).get("terminated") or {}
            if term.get("exitCode") != 0:
                return False
    return True


def _is_research_api_hpa(hpa: dict[str, Any], ns: str) -> bool:
    meta = hpa.get("metadata") or {}
    if meta.get("namespace") != ns:
        return False
    ref = (hpa.get("spec") or {}).get("scaleTargetRef") or {}
    return bool(
        meta.get("name") == "research-api-hpa"
        or (ref.get("kind") == "Deployment" and ref.get("name") == "research-api")
    )


def _deployment_fence_violations(ns: str, deps: list[dict[str, Any]]) -> list[str]:
    violations: list[str] = []
    for dep in deps:
        meta = dep.get("metadata") or {}
        if meta.get("namespace") != ns or meta.get("name") != "research-api":
            continue
        spec = dep.get("spec") or {}
        if "replicas" not in spec or type(spec["replicas"]) is not int or spec["replicas"] != 0:
            violations.append(
                f"Deployment/research-api in namespace {ns} has "
                f"spec.replicas={spec.get('replicas')!r} (must be explicit 0)"
            )
        status = dep.get("status") or {}
        for field in _DEPLOYMENT_STATUS_FIELDS:
            val = status.get(field)
            if val not in (None, 0):
                violations.append(
                    f"Deployment/research-api in namespace {ns} has "
                    f"status.{field}={val!r} (must be 0)"
                )
    return violations


def _migration_fence_violations(
    ns: str,
    jobs: list[dict[str, Any]],
    mig_pods: list[dict[str, Any]],
    *,
    allow_completed_mig_pod: bool,
) -> list[str]:
    violations: list[str] = []
    for job in jobs:
        meta = job.get("metadata") or {}
        if meta.get("namespace") != ns:
            continue
        labels = meta.get("labels") or {}
        if meta.get("name") == "research-db-migrate" or labels.get("app") == "research-db-migrate":
            active = (job.get("status") or {}).get("active")
            if active not in (None, 0):
                violations.append(
                    f"Job/{meta.get('name')} in namespace {ns} still active (status.active={active!r})"
                )
    live_mig_pods = [
        (p.get("metadata") or {}).get("name", "<unnamed>")
        for p in mig_pods
        if (p.get("metadata") or {}).get("namespace") == ns
        and not (allow_completed_mig_pod and is_completed_target_migration_pod(p))
    ]
    if live_mig_pods:
        violations.append(
            f"research-db-migrate pods still present in namespace {ns}: {live_mig_pods}"
        )
    return violations


def find_fence_violations(
    ns: str,
    workloads: WorkloadResources,
    *,
    allow_completed_mig_pod: bool = False,
) -> list[str]:
    """Return all active workload or HPA fence violations in ``ns``."""
    violations = [
        f"HPA/{(h.get('metadata') or {}).get('name')} still present in namespace {ns}"
        for h in workloads.hpas
        if _is_research_api_hpa(h, ns)
    ]
    violations.extend(_deployment_fence_violations(ns, workloads.deps))
    live_pods = [
        (p.get("metadata") or {}).get("name", "<unnamed>")
        for p in workloads.pods
        if (p.get("metadata") or {}).get("namespace") == ns
    ]
    if live_pods:
        violations.append(f"research-api pods still present in namespace {ns}: {live_pods}")
    violations.extend(
        _migration_fence_violations(
            ns,
            workloads.jobs,
            workloads.mig_pods,
            allow_completed_mig_pod=allow_completed_mig_pod,
        )
    )
    return violations


def es_refs(es_doc: dict[str, Any]) -> dict[str, tuple[str, str, str]]:
    """Map secretKey -> (store_kind, store_name, remote_key) for an ExternalSecret."""
    spec = es_doc.get("spec") or {}
    store = spec.get("secretStoreRef") or {}
    store_kind = str(store.get("kind") or "")
    store_name = str(store.get("name") or "")
    return {
        str(e["secretKey"]): (store_kind, store_name, str(e["remoteRef"]["key"]))
        for e in (spec.get("data") or [])
        if e.get("secretKey") and (e.get("remoteRef") or {}).get("key")
    }


def _normalize_ip(raw_ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip_obj = ipaddress.ip_address(raw_ip.strip())
    except ValueError:
        return None
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return ip_obj.ipv4_mapped
    return ip_obj


def _build_cluster_index(
    target_ns: str,
    all_services: list[dict[str, Any]],
    *resource_lists: list[dict[str, Any]],
) -> ClusterIndex:
    known_namespaces: set[str] = {target_ns}
    for items in (*resource_lists, all_services):
        for item in items:
            ns_name = (item.get("metadata") or {}).get("namespace")
            if ns_name:
                known_namespaces.add(str(ns_name))

    services_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    services_by_ip: dict[str, list[dict[str, Any]]] = {}
    for svc in all_services:
        smeta = svc.get("metadata") or {}
        sns = str(smeta.get("namespace") or "").lower()
        sname = str(smeta.get("name") or "").lower()
        if sns and sname:
            services_by_key[(sns, sname)] = svc
        sspec = svc.get("spec") or {}
        for cip in (sspec.get("clusterIP"), *(sspec.get("clusterIPs") or [])):
            if isinstance(cip, str) and cip and cip != "None":
                ip_obj = _normalize_ip(cip)
                if ip_obj is not None:
                    services_by_ip.setdefault(ip_obj.compressed, []).append(svc)
    return ClusterIndex(
        known_namespaces=frozenset(known_namespaces),
        services_by_key=services_by_key,
        services_by_ip=services_by_ip,
    )


def resolve_service(
    svc: dict[str, Any],
    port: int,
    cluster: ClusterIndex,
    depth: int,
) -> dict[str, Any] | None:
    """Resolve a Kubernetes Service to canonical endpoint identities."""
    if depth > 5:
        return None
    smeta = svc.get("metadata") or {}
    sns = str(smeta.get("namespace") or "").lower()
    sname = str(smeta.get("name") or "").lower()
    sspec = svc.get("spec") or {}
    if str(sspec.get("type") or "ClusterIP") == "ExternalName":
        ext = str(sspec.get("externalName") or "").strip()
        return canonicalize_host(ext, port, sns, cluster, depth + 1) if ext else None
    selector = sspec.get("selector") or {}
    if not isinstance(selector, dict) or not selector:
        return None
    target_port = str(port)
    for p in sspec.get("ports") or []:
        if isinstance(p, dict) and p.get("port") == port and p.get("targetPort") is not None:
            target_port = str(p["targetPort"])
            break
    sel_key = tuple(sorted((str(k), str(v)) for k, v in selector.items()))
    svc_ep = ("k8s-svc", sns, sname, port)
    sel_ep = ("k8s-selector", sns, sel_key, target_port)
    ids: set[tuple[Any, ...]] = {svc_ep, sel_ep}
    for cip in (sspec.get("clusterIP"), *(sspec.get("clusterIPs") or [])):
        if isinstance(cip, str) and cip and cip != "None":
            ip_obj = _normalize_ip(cip)
            if ip_obj is None:
                return None
            ids.add(("ip", ip_obj.compressed, port))
    return {"ids": ids, "primary": {svc_ep, sel_ep}, "families": {"k8s-svc"}, "provable": True}


def _canonicalize_ip_endpoint(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    port: int,
    cluster: ClusterIndex,
    depth: int,
) -> dict[str, Any] | None:
    if (
        ip_obj.is_loopback
        or ip_obj.is_unspecified
        or ip_obj.is_link_local
        or ip_obj.is_multicast
    ):
        return None
    canon_ip = ip_obj.compressed
    ip_ep = ("ip", canon_ip, port)
    ids: set[tuple[Any, ...]] = {ip_ep}
    provable = True
    for svc in cluster.services_by_ip.get(canon_ip, []):
        sres = resolve_service(svc, port, cluster, depth + 1)
        if sres is None:
            return None
        ids |= sres["ids"]
        provable = provable and bool(sres["provable"])
    return {"ids": ids, "primary": {ip_ep}, "families": {"ip"}, "provable": provable}


def _classify_hostname_service(
    labels: list[str],
    ns: str,
    cluster: ClusterIndex,
) -> tuple[tuple[str, str] | None, bool]:
    if len(labels) == 1:
        return (ns.lower(), labels[0]), False
    if "svc" in labels and labels.index("svc") >= 2:
        idx = labels.index("svc")
        return (labels[idx - 1], labels[idx - 2]), False
    if len(labels) == 2:
        if (labels[1], labels[0]) in cluster.services_by_key or labels[1] in cluster.known_namespaces:
            return (labels[1], labels[0]), False
        return None, True
    return None, False


def _canonicalize_dns_or_service(
    h: str,
    port: int,
    ns: str,
    cluster: ClusterIndex,
    depth: int,
) -> dict[str, Any] | None:
    if not _HOST_LABEL_RE.fullmatch(h):
        return None
    labels = h.split(".")
    if all(_NUMERIC_LABEL_RE.fullmatch(lbl) for lbl in labels):
        return None
    svc_ref, ambiguous_two = _classify_hostname_service(labels, ns, cluster)
    if svc_ref is not None:
        matched_svc = cluster.services_by_key.get(svc_ref)
        if matched_svc is not None:
            return resolve_service(matched_svc, port, cluster, depth + 1)
        ep = ("k8s-svc", svc_ref[0], svc_ref[1], port)
        return {"ids": {ep}, "primary": {ep}, "families": {"k8s-svc"}, "provable": False}
    dns_ep = ("dns", h, port)
    ids: set[tuple[Any, ...]] = {dns_ep}
    if ambiguous_two:
        ids.add(("k8s-svc", labels[1], labels[0], port))
    return {"ids": ids, "primary": {dns_ep}, "families": {"dns"}, "provable": False}


def canonicalize_host(
    host: str,
    port: int,
    ns: str,
    cluster: ClusterIndex,
    depth: int = 0,
) -> dict[str, Any] | None:
    """Canonicalize an IP literal, Kubernetes Service alias, or DNS hostname."""
    if depth > 5 or not host or any(ord(c) <= 32 or ord(c) >= 127 for c in host) or "%" in host:
        return None
    h = host.strip().lower().rstrip(".")
    if not h or h in ("localhost", "localhost.localdomain") or h.endswith(".localhost"):
        return None
    ip_obj = _normalize_ip(h)
    if ip_obj is not None:
        return _canonicalize_ip_endpoint(ip_obj, port, cluster, depth)
    return _canonicalize_dns_or_service(h, port, ns, cluster, depth)


def canonicalize_socket(raw_path: str) -> dict[str, Any] | None:
    """Canonicalize a Unix socket or Cloud SQL proxy path."""
    p = posixpath.normpath(raw_path.strip())
    if not p.startswith("/") or p == "/":
        return None
    m = _CLOUDSQL_SOCKET_RE.fullmatch(p)
    if m:
        ep = ("cloudsql", m.group(1), None)
        return {"ids": {ep}, "primary": {ep}, "families": {"cloudsql"}, "provable": True}
    ep = ("socket", p, None)
    return {"ids": {ep}, "primary": {ep}, "families": {"socket"}, "provable": False}


def _split_bracketed_ipv6(item: str, default_port: int) -> tuple[str, int] | None:
    end = item.find("]")
    if end == -1:
        return None
    host, rest = item[1:end], item[end + 1 :]
    try:
        ipaddress.IPv6Address(host)
    except ValueError:
        return None
    if not rest:
        port = default_port
    elif rest.startswith(":") and rest[1:].isdigit():
        port = int(rest[1:])
    else:
        return None
    return (host, port) if 1 <= port <= 65535 else None


def _split_host_and_port(item: str, default_port: int) -> tuple[str, int] | None:
    if item.startswith("["):
        return _split_bracketed_ipv6(item, default_port)
    if item.count(":") > 1:
        return None
    if ":" in item:
        host, port_s = item.rsplit(":", 1)
        if not port_s.isdigit():
            return None
        port = int(port_s)
    else:
        host, port = item, default_port
    return (host, port) if 1 <= port <= 65535 else None


def parse_host_port(
    entry: str,
    default_port: int,
    ns: str,
    cluster: ClusterIndex,
) -> dict[str, Any] | None:
    """Parse one ``host[:port]``, ``[ipv6][:port]``, or socket path entry."""
    item = entry.strip()
    if not item:
        return None
    if item.startswith("/"):
        return canonicalize_socket(item)
    split = _split_host_and_port(item, default_port)
    if split is None:
        return None
    host, port = split
    return canonicalize_host(host, port, ns, cluster)


def merge_endpoint_infos(infos: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Combine endpoint identity dicts into one union identity."""
    if not infos:
        return None
    ids: set[tuple[Any, ...]] = set()
    primary: set[tuple[Any, ...]] = set()
    families: set[str] = set()
    provable = True
    for info in infos:
        ids |= info["ids"]
        primary |= info["primary"]
        families |= info["families"]
        provable = provable and bool(info["provable"])
    return {"ids": ids, "primary": primary, "families": families, "provable": provable}


def _parse_pg_query_params(raw_query: str) -> dict[str, str] | None:
    """Parse PostgreSQL query parameters and reject unsafe or duplicate routing keys."""
    qs_by_lower: dict[str, list[str]] = {}
    for raw_k, raw_v in urllib.parse.parse_qsl(raw_query, keep_blank_values=True):
        key = raw_k.lower()
        if key in DISALLOWED_PG_ROUTING_KEYS:
            return None
        qs_by_lower.setdefault(key, []).append(raw_v)
    if any(len(qs_by_lower.get(k, [])) > 1 for k in SINGLE_VALUE_PG_KEYS):
        return None
    return {k: vals[-1] for k, vals in qs_by_lower.items()}


def _parse_query_ports(raw_port: str | None) -> list[int] | None:
    """Parse comma-separated query ports, rejecting blank or non-integer entries."""
    if raw_port is None:
        return []
    tokens = [p.strip() for p in raw_port.split(",")]
    if not tokens or any(not tok.isdigit() for tok in tokens):
        return None
    ports = [int(tok) for tok in tokens]
    return None if any(not (1 <= port <= 65535) for port in ports) else ports


def _extract_pg_dbname(raw_path_full: str, qs: Mapping[str, str]) -> str | None:
    raw_path = raw_path_full[1:] if raw_path_full.startswith("/") else raw_path_full
    if "/" in raw_path:
        return None
    path_db = urllib.parse.unquote(raw_path) if raw_path else ""
    query_db = qs.get("dbname")
    if query_db is not None and (not query_db or (path_db and path_db != query_db)):
        return None
    dbname = path_db or (query_db or "")
    if not dbname or dbname != dbname.strip() or any(ord(c) <= 32 for c in dbname):
        return None
    return dbname


def _parse_pg_query_endpoints(
    qs: Mapping[str, str],
    ns: str,
    cluster: ClusterIndex,
) -> list[dict[str, Any]] | None:
    q_ports = _parse_query_ports(qs.get("port"))
    if q_ports is None:
        return None
    default_q_port = q_ports[0] if q_ports else 5432
    infos: list[dict[str, Any]] = []
    for qk in ("host", "hostaddr"):
        if qk not in qs:
            continue
        raw_q = qs[qk]
        if not raw_q.strip():
            return None
        tokens = [tok.strip() for tok in raw_q.split(",")]
        if any(not tok for tok in tokens) or len(q_ports) > len(tokens):
            return None
        for idx, token in enumerate(tokens):
            p_idx = q_ports[idx] if idx < len(q_ports) else default_q_port
            if token.startswith("/"):
                q_ep = canonicalize_socket(token)
            elif token.startswith("["):
                q_ep = parse_host_port(token, p_idx, ns, cluster)
            else:
                q_ep = canonicalize_host(token, p_idx, ns, cluster)
            if q_ep is None:
                return None
            infos.append(q_ep)
    return infos


def _parse_pg_endpoints(
    parsed: urllib.parse.SplitResult,
    qs: Mapping[str, str],
    ns: str,
    cluster: ClusterIndex,
) -> list[dict[str, Any]] | None:
    hp = parsed.netloc.rsplit("@", 1)[-1]
    # Reject query host/port overrides when netloc already supplies an endpoint,
    # because asyncpg overlays url.query onto connect kwargs and silently discards netloc.
    if hp and ("host" in qs or "hostaddr" in qs or "port" in qs):
        return None
    infos: list[dict[str, Any]] = []
    if hp:
        for token in hp.split(","):
            ep = parse_host_port(token, 5432, ns, cluster)
            if ep is None:
                return None
            infos.append(ep)
    q_infos = _parse_pg_query_endpoints(qs, ns, cluster)
    if q_infos is None:
        return None
    infos.extend(q_infos)
    return infos


def parse_pg_target(
    raw_url: str,
    ns: str,
    cluster: ClusterIndex,
) -> dict[str, Any] | None:
    """Parse a PostgreSQL URL into a canonical server + effective database identity."""
    text = raw_url.strip()
    parsed = urllib.parse.urlsplit(text) if text else None
    if parsed is None or parsed.fragment:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in ("postgres", "postgresql") and not scheme.startswith("postgresql+"):
        return None
    qs = _parse_pg_query_params(parsed.query)
    if qs is None:
        return None
    dbname = _extract_pg_dbname(parsed.path, qs)
    infos = _parse_pg_endpoints(parsed, qs, ns, cluster) if dbname is not None else None
    merged = merge_endpoint_infos(infos) if infos is not None else None
    if merged is None or dbname is None:
        return None
    merged["dbname"] = dbname
    merged["schema_opts"] = (
        qs.get("currentschema", "").strip(),
        qs.get("options", "").strip(),
    )
    return merged


def parse_redis_target(
    raw_url: str,
    ns: str,
    cluster: ClusterIndex,
) -> dict[str, Any] | None:
    """Parse a Redis URL into a canonical endpoint identity."""
    text = raw_url.strip()
    if not text:
        return None
    parsed = urllib.parse.urlsplit(text)
    scheme = parsed.scheme.lower()
    if scheme == "unix":
        return canonicalize_socket(parsed.path.strip()) if parsed.path.strip() else None
    if scheme not in ("redis", "rediss"):
        return None
    return parse_host_port(parsed.netloc.rsplit("@", 1)[-1], 6379, ns, cluster)


def decode_secret_str(sec: dict[str, Any] | None, key: str) -> str | None:
    """Base64-decode a UTF-8 Secret data value without logging or raising."""
    if sec is None:
        return None
    raw_b64 = (sec.get("data") or {}).get(key)
    if not isinstance(raw_b64, str) or not raw_b64:
        return None
    try:
        return base64.b64decode(raw_b64, validate=True).decode("utf-8")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None


def _parse_present_pg_or_fail(
    raw_url: str,
    label: str,
    ns: str,
    cluster: ClusterIndex,
    *,
    fail_on_invalid: bool,
) -> dict[str, Any] | None:
    parsed = parse_pg_target(raw_url, ns, cluster)
    if parsed is None and fail_on_invalid:
        raise SystemExit(
            f"ERROR: Cannot verify {label} in {ns} "
            "(invalid target or disallowed routing query parameter)"
        )
    return parsed


def namespace_secrets_and_identities(
    ns: str,
    cluster: ClusterIndex,
    *,
    require_migration_secret: bool,
    fail_on_invalid_present_urls: bool = False,
) -> dict[str, Any] | None:
    """Read target Secrets in ``ns`` and canonicalize PG/Redis identities."""
    secrets = kubectl_json("get", "secrets", "-n", ns)["items"]
    app_sec = next(
        (s for s in secrets if (s.get("metadata") or {}).get("name") == "research-platform-secrets"),
        None,
    )
    mig_sec = next(
        (
            s
            for s in secrets
            if (s.get("metadata") or {}).get("name") == "research-platform-migration-secrets"
        ),
        None,
    )
    db_url = decode_secret_str(app_sec, "DATABASE_URL")
    redis_url = decode_secret_str(app_sec, "REDIS_URL")
    mig_url = decode_secret_str(mig_sec, "MIGRATION_DATABASE_URL")

    if db_url is None or redis_url is None:
        if mig_url is not None:
            _parse_present_pg_or_fail(
                mig_url,
                "MIGRATION_DATABASE_URL",
                ns,
                cluster,
                fail_on_invalid=fail_on_invalid_present_urls,
            )
        return None

    app_pg = _parse_present_pg_or_fail(
        db_url,
        "runtime DATABASE_URL",
        ns,
        cluster,
        fail_on_invalid=fail_on_invalid_present_urls,
    )
    redis_info = parse_redis_target(redis_url, ns, cluster)
    if app_pg is None or redis_info is None:
        return None

    mig_pg: dict[str, Any] | None = None
    pg_combined: dict[str, Any] | None = app_pg
    if mig_url is not None:
        mig_pg = _parse_present_pg_or_fail(
            mig_url,
            "MIGRATION_DATABASE_URL",
            ns,
            cluster,
            fail_on_invalid=fail_on_invalid_present_urls,
        )
        pg_combined = merge_endpoint_infos([app_pg, mig_pg]) if mig_pg is not None else None
    elif require_migration_secret:
        pg_combined = None
    if pg_combined is None:
        return None

    return {
        "pg": pg_combined,
        "app_pg": app_pg,
        "mig_pg": mig_pg,
        "redis": redis_info,
        "app_sec": app_sec,
        "mig_sec": mig_sec,
    }


def _verify_peer_deployments(
    other_ns: str,
    sec_rv: str,
    sec_sync_tok: str | None,
    workloads: WorkloadResources,
) -> None:
    has_peer_hpa = any(_is_research_api_hpa(h, other_ns) for h in workloads.hpas)
    for dep in workloads.deps:
        dmeta = dep.get("metadata") or {}
        if dmeta.get("namespace") != other_ns or dmeta.get("name") != "research-api":
            continue
        dspec = dep.get("spec") or {}
        dstatus = dep.get("status") or {}
        dep_active = (
            dspec.get("replicas") != 0
            or has_peer_hpa
            or any(dstatus.get(f) not in (None, 0) for f in _DEPLOYMENT_STATUS_FIELDS)
        )
        if not dep_active:
            continue
        dgen = dmeta.get("generation")
        dobs = dstatus.get("observedGeneration")
        if not is_pos_int(dgen) or dobs != dgen:
            raise SystemExit(
                f"ERROR: Active peer Deployment/research-api in {other_ns} has unrolled generation "
                f"(observedGeneration={dobs!r} != generation={dgen!r}); drain/fence {other_ns} first"
            )
        tpl_ann = ((dspec.get("template") or {}).get("metadata") or {}).get("annotations") or {}
        if tpl_ann.get("cerebro.research-platform.io/secrets-resource-version") != sec_rv:
            raise SystemExit(
                f"ERROR: Active peer Deployment/research-api in {other_ns} lacks matching "
                f"secrets-resource-version ({tpl_ann.get('cerebro.research-platform.io/secrets-resource-version')!r} != {sec_rv!r}); "
                f"drain/fence {other_ns} first"
            )
        if (
            sec_sync_tok
            and tpl_ann.get("cerebro.research-platform.io/secrets-sync-token") != sec_sync_tok
        ):
            raise SystemExit(
                f"ERROR: Active peer Deployment/research-api in {other_ns} lacks matching "
                f"secrets-sync-token; drain/fence {other_ns} first"
            )


def _verify_peer_pod_containers(other_ns: str, pname: str, pod: dict[str, Any]) -> None:
    for cont in (pod.get("spec") or {}).get("containers") or []:
        for ev in cont.get("env") or []:
            if isinstance(ev, dict) and ev.get("name") in _SENSITIVE_ENV_OVERRIDES:
                raise SystemExit(
                    f"ERROR: Running peer Pod/{pname} in {other_ns} overrides "
                    f"{ev.get('name')} inline; drain/fence {other_ns} first"
                )
        for ef in cont.get("envFrom") or []:
            if isinstance(ef, dict) and "secretRef" in ef:
                sref = (ef.get("secretRef") or {}).get("name")
                if sref != "research-platform-secrets":
                    raise SystemExit(
                        f"ERROR: Running peer Pod/{pname} in {other_ns} mounts unexpected "
                        f"secretRef {sref!r}; drain/fence {other_ns} first"
                    )


def _verify_peer_api_pods(
    other_ns: str,
    sec_rv: str,
    sec_sync_tok: str | None,
    es_refresh_dt: datetime.datetime,
    pods: list[dict[str, Any]],
) -> None:
    for pod in pods:
        pmeta = pod.get("metadata") or {}
        if pmeta.get("namespace") != other_ns:
            continue
        pname = str(pmeta.get("name", "<unnamed>"))
        pann = pmeta.get("annotations") or {}
        if pann.get("cerebro.research-platform.io/secrets-resource-version") != sec_rv:
            raise SystemExit(
                f"ERROR: Running peer Pod/{pname} in {other_ns} lacks matching "
                f"secrets-resource-version ({pann.get('cerebro.research-platform.io/secrets-resource-version')!r} != {sec_rv!r}); "
                f"envFrom values may be stale — drain/fence {other_ns} first"
            )
        if (
            sec_sync_tok
            and pann.get("cerebro.research-platform.io/secrets-sync-token") != sec_sync_tok
        ):
            raise SystemExit(
                f"ERROR: Running peer Pod/{pname} in {other_ns} lacks matching "
                f"secrets-sync-token; drain/fence {other_ns} first"
            )
        pcreated = parse_ts(pmeta.get("creationTimestamp", ""))
        if pcreated is None or pcreated < es_refresh_dt:
            raise SystemExit(
                f"ERROR: Running peer Pod/{pname} in {other_ns} creationTimestamp "
                f"({pmeta.get('creationTimestamp')!r}) predates ExternalSecret refreshTime "
                f"({es_refresh_dt.isoformat()}); drain/fence {other_ns} first"
            )
        _verify_peer_pod_containers(other_ns, pname, pod)


def _verify_peer_migrations(
    other_ns: str,
    other_mig_es: dict[str, Any] | None,
    other_info: dict[str, Any],
    workloads: WorkloadResources,
) -> None:
    active_jobs = [
        j
        for j in workloads.jobs
        if (j.get("metadata") or {}).get("namespace") == other_ns
        and (
            (j.get("metadata") or {}).get("name") == "research-db-migrate"
            or ((j.get("metadata") or {}).get("labels") or {}).get("app") == "research-db-migrate"
        )
        and (j.get("status") or {}).get("active") not in (None, 0)
    ]
    live_pods = [
        p for p in workloads.mig_pods if (p.get("metadata") or {}).get("namespace") == other_ns
    ]
    if not active_jobs and not live_pods:
        return
    mig_meta = (other_info["mig_sec"] or {}).get("metadata") or {}
    mig_rv = mig_meta.get("resourceVersion")
    mig_sync_tok = (mig_meta.get("annotations") or {}).get(
        "cerebro.research-platform.io/sync-token"
    )
    mig_refresh_dt = parse_ts(((other_mig_es or {}).get("status") or {}).get("refreshTime", ""))
    if not isinstance(mig_rv, str) or not mig_rv.strip() or mig_refresh_dt is None:
        raise SystemExit(
            f"ERROR: Active peer migration workload in {other_ns} lacks verifiable "
            f"migration Secret/ExternalSecret generation; drain/fence {other_ns} first"
        )
    for j in active_jobs:
        jtpl = (
            (((j.get("spec") or {}).get("template") or {}).get("metadata") or {}).get("annotations")
            or {}
        )
        if jtpl.get("cerebro.research-platform.io/migration-secrets-resource-version") != mig_rv:
            raise SystemExit(
                f"ERROR: Active peer Job in {other_ns} lacks matching "
                f"migration-secrets-resource-version; drain/fence {other_ns} first"
            )
        if (
            mig_sync_tok
            and jtpl.get("cerebro.research-platform.io/migration-secrets-sync-token") != mig_sync_tok
        ):
            raise SystemExit(
                f"ERROR: Active peer Job in {other_ns} lacks matching "
                f"migration-secrets-sync-token; drain/fence {other_ns} first"
            )
    for mp in live_pods:
        mpmeta = mp.get("metadata") or {}
        mpann = mpmeta.get("annotations") or {}
        if mpann.get("cerebro.research-platform.io/migration-secrets-resource-version") != mig_rv:
            raise SystemExit(
                f"ERROR: Active peer migration Pod/{mpmeta.get('name')} in {other_ns} "
                f"lacks matching migration-secrets-resource-version; drain/fence {other_ns} first"
            )
        if (
            mig_sync_tok
            and mpann.get("cerebro.research-platform.io/migration-secrets-sync-token") != mig_sync_tok
        ):
            raise SystemExit(
                f"ERROR: Active peer migration Pod/{mpmeta.get('name')} in {other_ns} "
                f"lacks matching migration-secrets-sync-token; drain/fence {other_ns} first"
            )
        mpcreated = parse_ts(mpmeta.get("creationTimestamp", ""))
        if mpcreated is None or mpcreated < mig_refresh_dt:
            raise SystemExit(
                f"ERROR: Active peer migration Pod/{mpmeta.get('name')} in {other_ns} "
                f"predates migration ExternalSecret refreshTime; drain/fence {other_ns} first"
            )


def verify_peer_pod_generation(
    other_ns: str,
    other_es: dict[str, Any],
    other_mig_es: dict[str, Any] | None,
    other_info: dict[str, Any],
    workloads: WorkloadResources,
) -> None:
    """Require active peer pods/deployments/jobs to attest current Secret generation."""
    es_refresh_dt = parse_ts((other_es.get("status") or {}).get("refreshTime", ""))
    if es_refresh_dt is None:
        raise SystemExit(
            f"ERROR: Active peer namespace {other_ns} ExternalSecret/research-platform-secrets "
            f"missing valid refreshTime; drain/fence {other_ns} first"
        )
    sec_meta = (other_info["app_sec"] or {}).get("metadata") or {}
    sec_rv = sec_meta.get("resourceVersion")
    if not isinstance(sec_rv, str) or not sec_rv.strip():
        raise SystemExit(
            f"ERROR: Active peer namespace {other_ns} Secret/research-platform-secrets "
            f"missing resourceVersion; drain/fence {other_ns} first"
        )
    sec_sync_tok = (sec_meta.get("annotations") or {}).get(
        "cerebro.research-platform.io/sync-token"
    )
    _verify_peer_deployments(other_ns, sec_rv, sec_sync_tok, workloads)
    _verify_peer_api_pods(other_ns, sec_rv, sec_sync_tok, es_refresh_dt, workloads.pods)
    _verify_peer_migrations(other_ns, other_mig_es, other_info, workloads)


def _verify_runtime_migration_parity(
    target_ns: str,
    target_info: dict[str, Any] | None,
    *,
    require_digest_proof: bool,
) -> None:
    if target_info is not None and target_info["mig_pg"] is not None:
        app_pg = target_info["app_pg"]
        mig_pg = target_info["mig_pg"]
        if app_pg["dbname"] != mig_pg["dbname"]:
            raise SystemExit(
                f"ERROR: MIGRATION_DATABASE_URL database {mig_pg['dbname']!r} does not match "
                f"runtime DATABASE_URL database {app_pg['dbname']!r} in {target_ns}"
            )
        if app_pg["schema_opts"] != mig_pg["schema_opts"]:
            raise SystemExit(
                f"ERROR: MIGRATION_DATABASE_URL schema options do not match "
                f"runtime DATABASE_URL in {target_ns}"
            )
        if app_pg["primary"] != mig_pg["primary"]:
            raise SystemExit(
                f"ERROR: MIGRATION_DATABASE_URL server endpoint does not match "
                f"runtime DATABASE_URL server endpoint in {target_ns}"
            )
    elif require_digest_proof:
        raise SystemExit(
            f"ERROR: Cannot verify runtime DATABASE_URL and MIGRATION_DATABASE_URL parity in {target_ns}"
        )


def _verify_target_secret_drift(
    target_ns: str,
    recheck_phase: str,
    target_info: dict[str, Any],
    reconciled_rvs: Mapping[str, str],
    expected_sync_token: str,
) -> None:
    for sec_key, sec_obj in (
        ("research-platform-secrets", target_info["app_sec"]),
        ("research-platform-migration-secrets", target_info["mig_sec"]),
    ):
        smeta = (sec_obj or {}).get("metadata") or {}
        cur_rv = str(smeta.get("resourceVersion") or "")
        cur_tok = (smeta.get("annotations") or {}).get("cerebro.research-platform.io/sync-token")
        if cur_rv != reconciled_rvs.get(sec_key) or cur_tok != expected_sync_token:
            raise SystemExit(
                f"ERROR: Target Secret/{sec_key} in {target_ns} drifted during {recheck_phase} "
                f"(rv={cur_rv!r} vs {reconciled_rvs.get(sec_key)!r}, token={cur_tok!r})"
            )


def _find_external_secret(
    all_es: list[dict[str, Any]],
    namespace: str,
    name: str,
) -> dict[str, Any] | None:
    return next(
        (
            e
            for e in all_es
            if (e.get("metadata") or {}).get("namespace") == namespace
            and (e.get("metadata") or {}).get("name") == name
        ),
        None,
    )


def _verify_peer_backend_isolation(
    other_ns: str,
    target_info: dict[str, Any],
    other_info: dict[str, Any],
    other_violations: list[str],
    target_ns: str,
) -> None:
    shared_backends = [
        kind
        for kind in ("pg", "redis")
        if (target_info[kind]["ids"] & other_info[kind]["ids"])
    ]
    if shared_backends:
        raise SystemExit(
            f"ERROR: Namespace {other_ns} shares verified {shared_backends} backend endpoint "
            f"with {target_ns} (regardless of credentials) and is not fenced: {other_violations}"
        )
    for kind in ("pg", "redis"):
        t_ep = target_info[kind]
        o_ep = other_info[kind]
        if not (t_ep["provable"] and o_ep["provable"]):
            raise SystemExit(
                f"ERROR: Cannot prove isolated {kind} backend resource identity between "
                f"{target_ns} and {other_ns} (unprovable DNS/Service/socket endpoint); "
                f"fence {other_ns} first: {other_violations}"
            )
        if t_ep["families"] != o_ep["families"] or len(t_ep["families"]) != 1:
            raise SystemExit(
                f"ERROR: Cannot prove isolated {kind} backend resource identity across "
                f"endpoint families ({sorted(t_ep['families'])} vs {sorted(o_ep['families'])}) "
                f"between {target_ns} and {other_ns}; fence {other_ns} first: {other_violations}"
            )


def _verify_one_peer_namespace(
    other_ns: str,
    snapshot: ClusterSnapshot,
    ctx: PeerIsolationContext,
) -> None:
    other_violations = find_fence_violations(other_ns, snapshot.workloads)
    if not other_violations:
        return
    phase_suffix = f" during {ctx.recheck_phase}" if ctx.recheck_phase else ""
    other_es = _find_external_secret(
        snapshot.external_secrets, other_ns, "research-platform-secrets"
    )
    if other_es is None:
        raise SystemExit(
            f"ERROR: Namespace {other_ns} has active research-api resources without verifiable "
            f"ExternalSecret isolation from {ctx.target_ns}{phase_suffix}: {other_violations}"
        )
    other_refs = es_refs(other_es)
    shared_keys = [
        k for k in BACKEND_KEYS if k not in other_refs or other_refs[k] == ctx.target_refs.get(k)
    ]
    if shared_keys:
        raise SystemExit(
            f"ERROR: Namespace {other_ns} shares ExternalSecret store/path with {ctx.target_ns} "
            f"for keys {shared_keys} and is not fenced: {other_violations}"
        )
    other_mig_es = _find_external_secret(
        snapshot.external_secrets, other_ns, "research-platform-migration-secrets"
    )
    if other_mig_es is not None and es_refs(other_mig_es).get(
        "MIGRATION_DATABASE_URL"
    ) == ctx.target_mig_refs.get("MIGRATION_DATABASE_URL"):
        raise SystemExit(
            f"ERROR: Namespace {other_ns} shares migration ExternalSecret path with "
            f"{ctx.target_ns} and is not fenced: {other_violations}"
        )
    other_info = namespace_secrets_and_identities(
        other_ns, snapshot.index, require_migration_secret=False
    )
    if other_info is None:
        raise SystemExit(
            f"ERROR: Cannot verify credential-free DATABASE_URL/REDIS_URL resource identity "
            f"for active namespace {other_ns}; fence {other_ns} first: {other_violations}"
        )
    if ctx.target_info is None:
        if ctx.require_digest_proof:
            raise SystemExit(
                f"ERROR: Cannot verify credential-free DATABASE_URL/MIGRATION_DATABASE_URL/REDIS_URL "
                f"resource identity in {ctx.target_ns} against active namespace {other_ns}; "
                f"fence {other_ns} first"
            )
        return
    _verify_peer_backend_isolation(
        other_ns, ctx.target_info, other_info, other_violations, ctx.target_ns
    )
    verify_peer_pod_generation(other_ns, other_es, other_mig_es, other_info, snapshot.workloads)


def _snapshot_cluster(target_ns: str) -> ClusterSnapshot:
    all_deps = kubectl_json("get", "deployments", "-A")["items"]
    all_pods = kubectl_json("get", "pods", "-A", "-l", "app=research-api")["items"]
    all_hpas = kubectl_json("get", "hpa", "-A")["items"]
    all_jobs = kubectl_json("get", "jobs", "-A")["items"]
    all_mig_pods = kubectl_json("get", "pods", "-A", "-l", "app=research-db-migrate")["items"]
    all_es = kubectl_json("get", "externalsecrets", "-A")["items"]
    all_services = kubectl_json("get", "services", "-A")["items"]
    index = _build_cluster_index(
        target_ns,
        all_services,
        all_deps,
        all_pods,
        all_hpas,
        all_jobs,
        all_mig_pods,
        all_es,
    )
    return ClusterSnapshot(
        workloads=WorkloadResources(
            deps=all_deps,
            pods=all_pods,
            hpas=all_hpas,
            jobs=all_jobs,
            mig_pods=all_mig_pods,
        ),
        external_secrets=all_es,
        services=all_services,
        index=index,
    )


def _load_target_external_secret_refs(
    manifest_path: str,
) -> tuple[dict[str, tuple[str, str, str]], dict[str, tuple[str, str, str]]]:
    with Path(manifest_path).open(encoding="utf-8") as fh:
        rendered_docs = [d for d in yaml.safe_load_all(fh) if d]
    rendered_es = next(
        (
            d
            for d in rendered_docs
            if d.get("kind") == "ExternalSecret"
            and (d.get("metadata") or {}).get("name") == "research-platform-secrets"
        ),
        None,
    )
    rendered_mig_es = next(
        (
            d
            for d in rendered_docs
            if d.get("kind") == "ExternalSecret"
            and (d.get("metadata") or {}).get("name") == "research-platform-migration-secrets"
        ),
        None,
    )
    if rendered_es is None or rendered_mig_es is None:
        raise SystemExit(
            "ERROR: Rendered manifest missing ExternalSecret/research-platform-secrets "
            "or research-platform-migration-secrets"
        )
    target_refs = es_refs(rendered_es)
    target_mig_refs = es_refs(rendered_mig_es)
    if not all(k in target_refs for k in BACKEND_KEYS) or "MIGRATION_DATABASE_URL" not in target_mig_refs:
        raise SystemExit(
            "ERROR: Rendered ExternalSecrets missing required backend/replay/migration keys"
        )
    return target_refs, target_mig_refs


def run_cutover_gate(
    env: Mapping[str, str] | None = None,
    *,
    recheck_phase: str | None = None,
    expected_sync_token: str | None = None,
    reconciled_rvs: Mapping[str, str] | None = None,
    require_digest_proof_override: bool | None = None,
) -> None:
    """Execute the fail-closed cutover gate or pre/post-migration recheck."""
    active_env = os.environ if env is None else env
    target_ns = active_env["TARGET_NAMESPACE"]
    manifest_path = active_env["RENDERED_MANIFEST"]
    require_staging_confirm = active_env.get("REQUIRE_STAGING_ISOLATION_CONFIRMATION") == "true"
    if require_digest_proof_override is not None:
        require_digest_proof = require_digest_proof_override
    else:
        require_digest_proof = (
            recheck_phase is not None or active_env.get("REQUIRE_SECRET_DIGEST_PROOF") == "1"
        )

    _verify_confirmations(
        active_env,
        target_ns,
        require_staging_confirm=require_staging_confirm,
    )
    verify_no_other_active_cd_runs(active_env, recheck_phase=recheck_phase)

    target_workloads = WorkloadResources(
        deps=kubectl_json("get", "deployments", "-n", target_ns)["items"],
        pods=kubectl_json("get", "pods", "-n", target_ns, "-l", "app=research-api")["items"],
        hpas=kubectl_json("get", "hpa", "-n", target_ns)["items"],
        jobs=kubectl_json("get", "jobs", "-n", target_ns)["items"],
        mig_pods=kubectl_json("get", "pods", "-n", target_ns, "-l", "app=research-db-migrate")["items"],
    )
    target_violations = find_fence_violations(
        target_ns,
        target_workloads,
        allow_completed_mig_pod=(recheck_phase == "post-migration"),
    )
    if target_violations:
        prefix = (
            f"ERROR: {recheck_phase} recheck failed"
            if recheck_phase
            else "ERROR: Target namespace not fenced"
        )
        raise SystemExit(f"{prefix}:\n- " + "\n- ".join(target_violations))

    target_refs, target_mig_refs = _load_target_external_secret_refs(manifest_path)
    snapshot = _snapshot_cluster(target_ns)

    target_info = namespace_secrets_and_identities(
        target_ns,
        snapshot.index,
        require_migration_secret=require_digest_proof,
        fail_on_invalid_present_urls=True,
    )

    if recheck_phase is not None:
        if target_info is None or target_info["mig_pg"] is None:
            raise SystemExit(
                f"ERROR: Cannot verify runtime DATABASE_URL and MIGRATION_DATABASE_URL "
                f"in {target_ns} during {recheck_phase}"
            )
        if expected_sync_token is None or reconciled_rvs is None:
            raise SystemExit(
                f"ERROR: Missing reconciled Secret sync proof for {recheck_phase} recheck"
            )
        _verify_target_secret_drift(
            target_ns,
            recheck_phase,
            target_info,
            reconciled_rvs,
            expected_sync_token,
        )

    peer_ctx = PeerIsolationContext(
        target_ns=target_ns,
        target_refs=target_refs,
        target_mig_refs=target_mig_refs,
        target_info=target_info,
        require_digest_proof=require_digest_proof,
        recheck_phase=recheck_phase,
    )
    for other_ns in sorted(snapshot.index.known_namespaces - {target_ns}):
        _verify_one_peer_namespace(other_ns, snapshot, peer_ctx)

    _verify_runtime_migration_parity(
        target_ns,
        target_info,
        require_digest_proof=require_digest_proof,
    )


def main() -> None:
    run_cutover_gate()


if __name__ == "__main__":
    main()
