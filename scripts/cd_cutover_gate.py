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
from dataclasses import field as dataclass_field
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
    {"DATABASE_URL", "REDIS_URL", "MIGRATION_DATABASE_URL", "ROLES_ADMIN_DATABASE_URL"}
)
_API_REQUIRED_ENV_VARS: tuple[str, ...] = ("DATABASE_URL", "REDIS_URL")
_API_FORBIDDEN_ENV_VARS: tuple[str, ...] = (
    "MIGRATION_DATABASE_URL",
    "ROLES_ADMIN_DATABASE_URL",
)
_MIG_REQUIRED_ENV_VARS: tuple[str, ...] = ("MIGRATION_DATABASE_URL",)
_MIG_FORBIDDEN_ENV_VARS: tuple[str, ...] = (
    "DATABASE_URL",
    "REDIS_URL",
    "ROLES_ADMIN_DATABASE_URL",
)
_ENV_FROM_ALLOWED_KEYS: frozenset[str] = frozenset(
    {"prefix", "configMapRef", "secretRef"}
)
_IMAGE_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
_PLACEHOLDER_DIGEST = "@sha256:" + "0" * 64


@dataclass(frozen=True)
class ResolvedServiceInfo:
    """Resolved selector, port, and backend endpoint identity for one Kubernetes Service."""

    namespace: str
    name: str
    port: int
    selector: tuple[tuple[str, str], ...]
    target_port_num: int | None
    target_port_name: str | None
    resolved_ports: frozenset[int]
    backend_pods: frozenset[tuple[str, str]]
    backend_pod_uids: frozenset[str]
    backend_ips: frozenset[str]
    has_endpoint_proof: bool
    endpoints_ambiguous: bool


@dataclass(frozen=True)
class ClusterIndex:
    """Lookup tables built from a cluster-wide Kubernetes snapshot."""

    known_namespaces: frozenset[str]
    services_by_key: Mapping[tuple[str, str], dict[str, Any]]
    services_by_ip: Mapping[str, list[dict[str, Any]]]
    endpoints_by_key: Mapping[tuple[str, str], dict[str, Any]] = dataclass_field(
        default_factory=dict
    )
    endpointslices_by_service: Mapping[tuple[str, str], list[dict[str, Any]]] = (
        dataclass_field(default_factory=dict)
    )
    pods_by_namespace: Mapping[str, list[dict[str, Any]]] = dataclass_field(
        default_factory=dict
    )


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


def _is_nonneg_int(val: object) -> TypeGuard[int]:
    """Return True only for non-negative integers (excluding bools)."""
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_migration_job(job: Mapping[str, Any], ns: str) -> bool:
    meta = job.get("metadata") or {}
    if not isinstance(meta, dict) or meta.get("namespace") != ns:
        return False
    labels = meta.get("labels") or {}
    tpl_labels = (
        ((job.get("spec") or {}).get("template") or {}).get("metadata") or {}
    ).get("labels") or {}
    return bool(
        meta.get("name") == "research-db-migrate"
        or (isinstance(labels, dict) and labels.get("app") == "research-db-migrate")
        or (
            isinstance(tpl_labels, dict)
            and tpl_labels.get("app") == "research-db-migrate"
        )
    )


def _job_has_terminal_condition(status: Mapping[str, Any]) -> bool:
    conditions = status.get("conditions")
    if not isinstance(conditions, list):
        return False
    return any(
        isinstance(c, dict)
        and c.get("type") in ("Complete", "Failed")
        and c.get("status") == "True"
        for c in conditions
    )


def is_job_potentially_active(job: Mapping[str, Any]) -> bool:
    """Return True unless a batch/v1 Job is provably suspended or terminal with zero live pods."""
    raw_spec = job.get("spec")
    raw_status = job.get("status")
    spec = {} if raw_spec is None else raw_spec
    status = {} if raw_status is None else raw_status
    if not isinstance(spec, dict) or not isinstance(status, dict):
        return True
    for field in ("active", "terminating", "ready"):
        val = status.get(field)
        if val is not None and (not _is_nonneg_int(val) or val != 0):
            return True
    if spec.get("suspend") is True:
        return False
    if _job_has_terminal_condition(status):
        return False
    if "completions" in spec:
        req_completions = (
            spec["completions"] if is_pos_int(spec["completions"]) else None
        )
    else:
        req_completions = 1 if spec.get("parallelism") in (None, 1) else None
    succeeded = status.get("succeeded")
    if (
        req_completions is not None
        and _is_nonneg_int(succeeded)
        and succeeded >= req_completions
    ):
        return False
    backoff_limit = spec.get("backoffLimit")
    failed = status.get("failed")
    return not (
        _is_nonneg_int(backoff_limit)
        and _is_nonneg_int(failed)
        and failed > backoff_limit
    )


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
            raise SystemExit(
                "ERROR: Unexpected GitHub Actions workflow runs JSON shape"
            )
    except (
        http.client.HTTPException,
        OSError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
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
        label = (
            f"{recheck_phase} run fence"
            if recheck_phase
            else "active cd.yml runs check"
        )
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
            raise SystemExit(
                "ERROR: Unexpected GitHub Actions workflow runs JSON shape"
            )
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
    if (
        pstatus.get("phase") != "Succeeded"
        or plabels.get("job-name") != "research-db-migrate"
    ):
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
        if (
            "replicas" not in spec
            or type(spec["replicas"]) is not int
            or spec["replicas"] != 0
        ):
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
        if not _is_migration_job(job, ns):
            continue
        if is_job_potentially_active(job):
            meta = job.get("metadata") or {}
            violations.append(
                f"Job/{meta.get('name')} in namespace {ns} is active or non-terminal/unsuspended "
                f"(status={job.get('status')!r})"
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
        violations.append(
            f"research-api pods still present in namespace {ns}: {live_pods}"
        )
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


def _collect_known_namespaces(
    target_ns: str,
    resource_groups: tuple[list[dict[str, Any]], ...],
) -> frozenset[str]:
    known_namespaces: set[str] = {target_ns}
    for items in resource_groups:
        for item in items:
            ns_name = (item.get("metadata") or {}).get("namespace")
            if ns_name:
                known_namespaces.add(str(ns_name))
    return frozenset(known_namespaces)


def _index_services(
    all_services: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, list[dict[str, Any]]]]:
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
    return services_by_key, services_by_ip


def _index_service_backends(
    endpoints_list: list[dict[str, Any]],
    slices_list: list[dict[str, Any]],
    pods_list: list[dict[str, Any]],
) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    endpoints_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for ep in endpoints_list:
        emeta = ep.get("metadata") or {}
        ens = str(emeta.get("namespace") or "").lower()
        ename = str(emeta.get("name") or "").lower()
        if ens and ename:
            endpoints_by_key[(ens, ename)] = ep

    endpointslices_by_service: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for eslice in slices_list:
        smeta = eslice.get("metadata") or {}
        ens = str(smeta.get("namespace") or "").lower()
        svc_label = str(
            (smeta.get("labels") or {}).get("kubernetes.io/service-name") or ""
        ).lower()
        if ens and svc_label:
            endpointslices_by_service.setdefault((ens, svc_label), []).append(eslice)

    pods_by_namespace: dict[str, list[dict[str, Any]]] = {}
    for pod in pods_list:
        pns = str((pod.get("metadata") or {}).get("namespace") or "").lower()
        if pns:
            pods_by_namespace.setdefault(pns, []).append(pod)

    return endpoints_by_key, endpointslices_by_service, pods_by_namespace


def _build_cluster_index(
    target_ns: str,
    all_services: list[dict[str, Any]],
    *resource_lists: list[dict[str, Any]],
    all_endpoints: list[dict[str, Any]] | None = None,
    all_endpointslices: list[dict[str, Any]] | None = None,
    all_cluster_pods: list[dict[str, Any]] | None = None,
) -> ClusterIndex:
    endpoints_list = all_endpoints or []
    slices_list = all_endpointslices or []
    pods_list = all_cluster_pods or []
    services_by_key, services_by_ip = _index_services(all_services)
    endpoints_by_key, endpointslices_by_service, pods_by_namespace = (
        _index_service_backends(endpoints_list, slices_list, pods_list)
    )
    return ClusterIndex(
        known_namespaces=_collect_known_namespaces(
            target_ns,
            (*resource_lists, all_services, endpoints_list, slices_list, pods_list),
        ),
        services_by_key=services_by_key,
        services_by_ip=services_by_ip,
        endpoints_by_key=endpoints_by_key,
        endpointslices_by_service=endpointslices_by_service,
        pods_by_namespace=pods_by_namespace,
    )


@dataclass
class _EndpointAccumulator:
    """Mutable collector for resolved backend endpoints of one Kubernetes Service."""

    resolved_ports: set[int] = dataclass_field(default_factory=set)
    backend_pods: set[tuple[str, str]] = dataclass_field(default_factory=set)
    backend_pod_uids: set[str] = dataclass_field(default_factory=set)
    backend_ips: set[str] = dataclass_field(default_factory=set)
    ids: set[tuple[Any, ...]] = dataclass_field(default_factory=set)


@dataclass(frozen=True)
class _ServicePortSpec:
    """Parsed TCP port target of a Kubernetes Service."""

    known: bool
    name: str
    target_num: int | None
    target_name: str | None


def _is_valid_port(val: object) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 65535


def _parse_target_port_value(
    raw_tp: object, default_port: int
) -> tuple[bool, int | None, str | None]:
    if raw_tp is None:
        return True, default_port, None
    if _is_valid_port(raw_tp):
        return True, raw_tp, None
    if isinstance(raw_tp, str) and raw_tp.strip():
        stripped = raw_tp.strip()
        if stripped.isdigit():
            num = int(stripped)
            return (True, num, None) if 1 <= num <= 65535 else (False, None, None)
        return True, None, stripped
    return False, None, None


def _parse_service_port(sspec: Mapping[str, Any], port: int) -> _ServicePortSpec:
    """Parse ``spec.ports`` for TCP ``port`` into numeric or named ``targetPort``."""
    raw_ports = sspec.get("ports") or []
    if not raw_ports:
        if sspec.get("clusterIP") == "None":
            return _ServicePortSpec(
                known=True, name="", target_num=port, target_name=None
            )
        return _ServicePortSpec(known=False, name="", target_num=None, target_name=None)
    matches = [
        p
        for p in raw_ports
        if isinstance(p, dict)
        and p.get("port") == port
        and str(p.get("protocol") or "TCP").upper() == "TCP"
    ]
    if len(matches) != 1:
        return _ServicePortSpec(known=False, name="", target_num=None, target_name=None)
    matched = matches[0]
    known, target_num, target_name = _parse_target_port_value(
        matched.get("targetPort"), port
    )
    return _ServicePortSpec(
        known=known,
        name=str(matched.get("name") or "") if known else "",
        target_num=target_num,
        target_name=target_name,
    )


def _match_endpoint_ports(
    raw_ports: list[Any],
    port_spec: _ServicePortSpec,
) -> tuple[list[int], bool]:
    """Match TCP port entries from Endpoints or EndpointSlice to a Service port."""
    tcp_ports = [
        p
        for p in raw_ports
        if isinstance(p, dict) and str(p.get("protocol") or "TCP").upper() == "TCP"
    ]
    if port_spec.name:
        matched = [p for p in tcp_ports if str(p.get("name") or "") == port_spec.name]
    else:
        matched = [p for p in tcp_ports if str(p.get("name") or "") == ""]
        if not matched and port_spec.target_num is not None:
            matched = [p for p in tcp_ports if p.get("port") == port_spec.target_num]
    if not matched:
        return [], True
    nums: list[int] = []
    for p in matched:
        pnum = p.get("port")
        if not _is_valid_port(pnum):
            return [], True
        nums.append(pnum)
    return nums, False


def _record_target_ref(
    target_ref: object,
    default_ns: str,
    ports: list[int],
    acc: _EndpointAccumulator,
) -> bool:
    if not isinstance(target_ref, dict) or target_ref.get("kind") != "Pod":
        return False
    pname = str(target_ref.get("name") or "").lower()
    if not pname:
        return False
    pns = str(target_ref.get("namespace") or default_ns).lower()
    puid = str(target_ref.get("uid") or "")
    acc.backend_pods.add((pns, pname))
    if puid:
        acc.backend_pod_uids.add(puid)
    for bport in ports:
        acc.ids.add(("k8s-pod", pns, pname, bport))
        if puid:
            acc.ids.add(("k8s-pod-uid", puid, bport))
    return bool(ports)


def _record_endpoint_ip(
    raw_ip: object,
    ports: list[int],
    acc: _EndpointAccumulator,
) -> tuple[bool, bool]:
    """Record one endpoint IP; return ``(recorded_with_port, invalid)``."""
    ip_obj = _normalize_ip(raw_ip) if isinstance(raw_ip, str) else None
    if ip_obj is None:
        return False, True
    acc.backend_ips.add(ip_obj.compressed)
    for bport in ports:
        acc.ids.add(("ip", ip_obj.compressed, bport))
    return bool(ports), False


def _collect_v1_endpoints(
    ep_obj: dict[str, Any] | None,
    sns: str,
    port_spec: _ServicePortSpec,
    acc: _EndpointAccumulator,
) -> tuple[bool, bool]:
    """Collect backend endpoints from ``v1/Endpoints``; return ``(found_any, ambiguous)``."""
    if ep_obj is None:
        return False, False
    found_any = False
    ambiguous = False
    for subset in ep_obj.get("subsets") or []:
        if not isinstance(subset, dict):
            ambiguous = True
            continue
        addrs = [
            *(subset.get("addresses") or []),
            *(subset.get("notReadyAddresses") or []),
        ]
        if not addrs:
            continue
        ports, port_ambiguous = _match_endpoint_ports(
            subset.get("ports") or [], port_spec
        )
        ambiguous = ambiguous or port_ambiguous
        acc.resolved_ports.update(ports)
        for addr in addrs:
            if not isinstance(addr, dict):
                ambiguous = True
                continue
            ip_ok, ip_bad = _record_endpoint_ip(addr.get("ip"), ports, acc)
            ref_ok = _record_target_ref(addr.get("targetRef"), sns, ports, acc)
            found_any = found_any or ip_ok or ref_ok
            ambiguous = ambiguous or ip_bad
    return found_any, ambiguous


def _collect_endpointslices(
    slices: list[dict[str, Any]],
    sns: str,
    port_spec: _ServicePortSpec,
    acc: _EndpointAccumulator,
) -> tuple[bool, bool]:
    """Collect backend endpoints from ``EndpointSlice``s; return ``(found_any, ambiguous)``."""
    found_any = False
    ambiguous = False
    for eslice in slices:
        slice_endpoints = eslice.get("endpoints") or []
        if not slice_endpoints:
            continue
        if str(eslice.get("addressType") or "") not in ("IPv4", "IPv6"):
            ambiguous = True
            continue
        ports, port_ambiguous = _match_endpoint_ports(
            eslice.get("ports") or [], port_spec
        )
        ambiguous = ambiguous or port_ambiguous
        acc.resolved_ports.update(ports)
        for ep_entry in slice_endpoints:
            if not isinstance(ep_entry, dict):
                ambiguous = True
                continue
            for raw_addr in ep_entry.get("addresses") or []:
                ip_ok, ip_bad = _record_endpoint_ip(raw_addr, ports, acc)
                found_any = found_any or ip_ok
                ambiguous = ambiguous or ip_bad
            if _record_target_ref(ep_entry.get("targetRef"), sns, ports, acc):
                found_any = True
    return found_any, ambiguous


def _pod_named_ports(pod: dict[str, Any], target_port_name: str) -> list[int]:
    return [
        cp["containerPort"]
        for cont in (pod.get("spec") or {}).get("containers") or []
        if isinstance(cont, dict)
        for cp in cont.get("ports") or []
        if isinstance(cp, dict)
        and cp.get("name") == target_port_name
        and str(cp.get("protocol") or "TCP").upper() == "TCP"
        and _is_valid_port(cp.get("containerPort"))
    ]


def _resolve_pod_ports(
    pod: dict[str, Any], port_spec: _ServicePortSpec
) -> tuple[list[int], bool]:
    if port_spec.target_num is not None:
        return [port_spec.target_num], False
    if port_spec.target_name is not None:
        named = _pod_named_ports(pod, port_spec.target_name)
        return named, not named
    return [], True


def _record_selected_pod(
    pod: dict[str, Any],
    sns: str,
    port_spec: _ServicePortSpec,
    acc: _EndpointAccumulator,
) -> bool:
    pmeta = pod.get("metadata") or {}
    pstatus = pod.get("status") or {}
    pname = str(pmeta.get("name") or "").lower()
    puid = str(pmeta.get("uid") or "")
    if pname:
        acc.backend_pods.add((sns, pname))
    if puid:
        acc.backend_pod_uids.add(puid)
    pod_ports, port_ambig = _resolve_pod_ports(pod, port_spec)
    acc.resolved_ports.update(pod_ports)
    for bport in pod_ports:
        if pname:
            acc.ids.add(("k8s-pod", sns, pname, bport))
        if puid:
            acc.ids.add(("k8s-pod-uid", puid, bport))
    raw_ips = [pstatus.get("podIP")] + [
        item.get("ip")
        for item in (pstatus.get("podIPs") or [])
        if isinstance(item, dict)
    ]
    for raw_ip in raw_ips:
        if isinstance(raw_ip, str) and raw_ip.strip():
            _record_endpoint_ip(raw_ip, pod_ports, acc)
    return port_ambig


def _collect_selected_pods(
    pods: list[dict[str, Any]],
    sns: str,
    sel_dict: Mapping[str, str],
    port_spec: _ServicePortSpec,
    acc: _EndpointAccumulator,
) -> bool:
    """Match live pods in ``sns`` to ``sel_dict``; return ``ambiguous``."""
    ambiguous = False
    for pod in pods:
        if (pod.get("status") or {}).get("phase") in ("Succeeded", "Failed"):
            continue
        plabels = (pod.get("metadata") or {}).get("labels") or {}
        if all(plabels.get(k) == v for k, v in sel_dict.items()):
            ambiguous = _record_selected_pod(pod, sns, port_spec, acc) or ambiguous
    return ambiguous


def _parse_service_selector(
    raw_sel: object,
) -> tuple[bool, tuple[tuple[str, str], ...]]:
    if (
        isinstance(raw_sel, dict)
        and bool(raw_sel)
        and all(
            isinstance(k, str) and k and isinstance(v, str) for k, v in raw_sel.items()
        )
    ):
        return True, tuple(sorted((str(k), str(v)) for k, v in raw_sel.items()))
    return False, ()


def _record_cluster_ip_endpoints(
    sspec: Mapping[str, Any],
    port: int,
    acc: _EndpointAccumulator,
) -> bool:
    for cip in (sspec.get("clusterIP"), *(sspec.get("clusterIPs") or [])):
        if isinstance(cip, str) and cip and cip != "None":
            ip_obj = _normalize_ip(cip)
            if ip_obj is None:
                return False
            acc.ids.add(("ip", ip_obj.compressed, port))
    return True


def _record_selector_endpoints(
    sns: str,
    sel_key: tuple[tuple[str, str], ...],
    port_spec: _ServicePortSpec,
    acc: _EndpointAccumulator,
    primary: set[tuple[Any, ...]],
) -> None:
    if port_spec.target_num is not None:
        sel_ep = ("k8s-selector", sns, sel_key, port_spec.target_num)
        acc.ids.add(sel_ep)
        primary.add(sel_ep)
    elif port_spec.target_name is not None:
        named_ep = ("k8s-selector-named", sns, sel_key, port_spec.target_name)
        acc.ids.add(named_ep)
        primary.add(named_ep)
        for bport in acc.resolved_ports:
            acc.ids.add(("k8s-selector", sns, sel_key, bport))


def resolve_service(
    svc: dict[str, Any],
    port: int,
    cluster: ClusterIndex,
    depth: int,
) -> dict[str, Any] | None:
    """Resolve a Kubernetes Service to canonical selector and backend endpoint identities."""
    if depth > 5:
        return None
    smeta = svc.get("metadata") or {}
    sns = str(smeta.get("namespace") or "").lower()
    sname = str(smeta.get("name") or "").lower()
    sspec = svc.get("spec") or {}
    if str(sspec.get("type") or "ClusterIP") == "ExternalName":
        ext = str(sspec.get("externalName") or "").strip()
        return canonicalize_host(ext, port, sns, cluster, depth + 1) if ext else None

    sel_valid, sel_key = _parse_service_selector(sspec.get("selector"))
    port_spec = _parse_service_port(sspec, port)

    svc_ep = ("k8s-svc", sns, sname, port)
    acc = _EndpointAccumulator(ids={svc_ep})
    primary: set[tuple[Any, ...]] = {svc_ep}
    if not _record_cluster_ip_endpoints(sspec, port, acc):
        return None

    ep_found, ep_ambig = _collect_v1_endpoints(
        cluster.endpoints_by_key.get((sns, sname)), sns, port_spec, acc
    )
    sl_found, sl_ambig = _collect_endpointslices(
        cluster.endpointslices_by_service.get((sns, sname), []), sns, port_spec, acc
    )
    pod_ambig = (
        _collect_selected_pods(
            cluster.pods_by_namespace.get(sns, []), sns, dict(sel_key), port_spec, acc
        )
        if sel_valid
        else False
    )
    endpoints_ambiguous = ep_ambig or sl_ambig or pod_ambig
    has_endpoint_proof = (
        (ep_found or sl_found) and bool(acc.resolved_ports) and not endpoints_ambiguous
    )

    if sel_valid:
        _record_selector_endpoints(sns, sel_key, port_spec, acc, primary)

    svc_info = ResolvedServiceInfo(
        namespace=sns,
        name=sname,
        port=port,
        selector=sel_key,
        target_port_num=port_spec.target_num,
        target_port_name=port_spec.target_name,
        resolved_ports=frozenset(acc.resolved_ports),
        backend_pods=frozenset(acc.backend_pods),
        backend_pod_uids=frozenset(acc.backend_pod_uids),
        backend_ips=frozenset(acc.backend_ips),
        has_endpoint_proof=has_endpoint_proof,
        endpoints_ambiguous=endpoints_ambiguous,
    )
    provable = (
        sel_valid
        and port_spec.known
        and has_endpoint_proof
        and not endpoints_ambiguous
        and (port_spec.target_name is None or bool(acc.resolved_ports))
    )
    return {
        "ids": acc.ids,
        "primary": primary,
        "families": {"k8s-svc"},
        "provable": provable,
        "services": (svc_info,),
    }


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
    services: list[ResolvedServiceInfo] = []
    provable = True
    for svc in cluster.services_by_ip.get(canon_ip, []):
        sres = resolve_service(svc, port, cluster, depth + 1)
        if sres is None:
            return None
        ids |= sres["ids"]
        services.extend(sres.get("services") or ())
        provable = provable and bool(sres["provable"])
    return {
        "ids": ids,
        "primary": {ip_ep},
        "families": {"ip"},
        "provable": provable,
        "services": tuple(services),
    }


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
        if (labels[1], labels[0]) in cluster.services_by_key or labels[
            1
        ] in cluster.known_namespaces:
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
        return {
            "ids": {ep},
            "primary": {ep},
            "families": {"k8s-svc"},
            "provable": False,
        }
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
    if (
        depth > 5
        or not host
        or any(ord(c) <= 32 or ord(c) >= 127 for c in host)
        or "%" in host
    ):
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
        return {
            "ids": {ep},
            "primary": {ep},
            "families": {"cloudsql"},
            "provable": True,
        }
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
    services: list[ResolvedServiceInfo] = []
    provable = True
    for info in infos:
        ids |= info["ids"]
        primary |= info["primary"]
        families |= info["families"]
        services.extend(info.get("services") or ())
        provable = provable and bool(info["provable"])
    return {
        "ids": ids,
        "primary": primary,
        "families": families,
        "provable": provable,
        "services": tuple(services),
    }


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
    if scheme not in ("postgres", "postgresql") and not scheme.startswith(
        "postgresql+"
    ):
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


def kubectl_get_optional_secret(ns: str, name: str) -> dict[str, Any] | None:
    """Read one named Secret with managedFields; fail closed on errors, return None only if absent."""
    proc = subprocess.run(  # nosec B603
        [
            "kubectl",
            "get",
            "secret",
            name,
            "-n",
            ns,
            "--show-managed-fields",
            "-o",
            "json",
            "--ignore-not-found",
        ],  # nosec B607
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"ERROR: kubectl get secret {name} -n {ns} failed (exit {proc.returncode}): "
            f"{proc.stderr.strip()}"
        )
    raw = proc.stdout.strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"ERROR: kubectl get secret {name} -n {ns} returned malformed JSON: {exc}"
        ) from exc
    if (
        not isinstance(parsed, dict)
        or parsed.get("kind") != "Secret"
        or (parsed.get("metadata") or {}).get("name") != name
    ):
        raise SystemExit(
            f"ERROR: kubectl get secret {name} -n {ns} returned unexpected JSON shape"
        )
    return parsed


def namespace_secrets_and_identities(
    ns: str,
    cluster: ClusterIndex,
    *,
    require_migration_secret: bool,
    fail_on_invalid_present_urls: bool = False,
) -> dict[str, Any] | None:
    """Read only the two named target Secrets in ``ns`` and canonicalize PG/Redis identities."""
    app_sec = kubectl_get_optional_secret(ns, "research-platform-secrets")
    mig_sec = kubectl_get_optional_secret(ns, "research-platform-migration-secrets")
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
        pg_combined = (
            merge_endpoint_infos([app_pg, mig_pg]) if mig_pg is not None else None
        )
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


@dataclass(frozen=True)
class EnvSourcePolicy:
    """Expected Secret provenance policy for a workload container spec."""

    expected_ref_name: str
    primary_container_name: str
    required_vars: tuple[str, ...]
    forbidden_env_vars: tuple[str, ...]
    disallow_unverified_vars: tuple[str, ...]
    verified_secret_keys: frozenset[str]
    live_secret_keys: frozenset[str]


def _secret_data_keys(sec: dict[str, Any] | None) -> frozenset[str]:
    if not isinstance(sec, dict):
        return frozenset()
    data = sec.get("data")
    if not isinstance(data, dict):
        return frozenset()
    return frozenset(str(k) for k in data)


def _apply_env_from_secret_ref(
    sref: object,
    prefix: str,
    state: dict[str, str],
    policy: EnvSourcePolicy,
    ctx_label: str,
) -> None:
    if (
        not isinstance(sref, dict)
        or not isinstance(sref.get("name"), str)
        or not sref["name"].strip()
    ):
        raise SystemExit(f"ERROR: {ctx_label} has malformed envFrom secretRef")
    opt = sref.get("optional", False)
    if not isinstance(opt, bool):
        raise SystemExit(f"ERROR: {ctx_label} has malformed secretRef.optional")
    sname = sref["name"].strip()
    if sname != policy.expected_ref_name:
        raise SystemExit(f"ERROR: {ctx_label} mounts unexpected secretRef {sname!r}")
    if prefix == "" and not opt:
        for var in state:
            if var in policy.verified_secret_keys:
                state[var] = "verified_secret"
            elif var in policy.live_secret_keys and var in policy.forbidden_env_vars:
                state[var] = "unverified"
        return
    for var in state:
        if var.startswith(prefix):
            state[var] = "unverified"


def _apply_env_from_configmap_ref(
    cmref: object,
    prefix: str,
    state: dict[str, str],
    ctx_label: str,
) -> None:
    if (
        not isinstance(cmref, dict)
        or not isinstance(cmref.get("name"), str)
        or not cmref["name"].strip()
    ):
        raise SystemExit(f"ERROR: {ctx_label} has malformed envFrom configMapRef")
    for var in state:
        if var.startswith(prefix):
            state[var] = "unverified"


def _apply_env_from_entry(
    ef: object,
    state: dict[str, str],
    policy: EnvSourcePolicy,
    ctx_label: str,
) -> None:
    if not isinstance(ef, dict):
        raise SystemExit(f"ERROR: {ctx_label} has malformed envFrom entry")
    unknown = set(ef.keys()) - _ENV_FROM_ALLOWED_KEYS
    if unknown:
        raise SystemExit(
            f"ERROR: {ctx_label} has unsupported envFrom fields {sorted(unknown)}"
        )
    raw_prefix = ef.get("prefix")
    if raw_prefix is not None and not isinstance(raw_prefix, str):
        raise SystemExit(f"ERROR: {ctx_label} has non-string envFrom prefix")
    prefix = "" if raw_prefix is None else raw_prefix
    has_secret = "secretRef" in ef
    if has_secret == ("configMapRef" in ef):
        raise SystemExit(f"ERROR: {ctx_label} has ambiguous envFrom source")
    if has_secret:
        _apply_env_from_secret_ref(ef["secretRef"], prefix, state, policy, ctx_label)
    else:
        _apply_env_from_configmap_ref(ef["configMapRef"], prefix, state, ctx_label)


def _apply_env_entry(
    ev: object,
    state: dict[str, str],
    seen_watched: set[str],
    policy: EnvSourcePolicy,
    ctx_label: str,
) -> None:
    if not isinstance(ev, dict):
        raise SystemExit(f"ERROR: {ctx_label} has malformed env entry")
    ename = ev.get("name")
    if not isinstance(ename, str) or not ename:
        raise SystemExit(f"ERROR: {ctx_label} has env entry missing name")
    if ename not in state:
        return
    if ename in seen_watched:
        raise SystemExit(f"ERROR: {ctx_label} defines duplicate env entry for {ename}")
    seen_watched.add(ename)
    if ename in policy.forbidden_env_vars:
        raise SystemExit(f"ERROR: {ctx_label} overrides {ename} inline")
    vf = ev.get("valueFrom")
    if (
        "value" not in ev
        and isinstance(vf, dict)
        and set(vf.keys()) == {"secretKeyRef"}
        and isinstance(vf["secretKeyRef"], dict)
    ):
        skr = vf["secretKeyRef"]
        opt = skr.get("optional", False)
        if (
            isinstance(opt, bool)
            and not opt
            and skr.get("name") == policy.expected_ref_name
            and skr.get("key") == ename
            and ename in policy.verified_secret_keys
        ):
            state[ename] = "verified_secret"
            return
    state[ename] = "unverified"


def _evaluate_container_env_sources(
    cont: object,
    policy: EnvSourcePolicy,
    *,
    ns: str,
    workload_label: str,
) -> tuple[str, dict[str, str]]:
    if not isinstance(cont, dict):
        raise SystemExit(
            f"ERROR: {workload_label} in {ns} has malformed container spec; drain/fence {ns} first"
        )
    cname = str(cont.get("name") or "<unnamed>")
    ctx_label = f"{workload_label} container {cname!r} in {ns} (drain/fence {ns} first)"
    watched = tuple(
        dict.fromkeys(
            (
                *policy.required_vars,
                *policy.disallow_unverified_vars,
                *policy.forbidden_env_vars,
            )
        )
    )
    state: dict[str, str] = dict.fromkeys(watched, "unset")
    raw_env_from = cont.get("envFrom")
    if raw_env_from is not None:
        if not isinstance(raw_env_from, list):
            raise SystemExit(f"ERROR: {ctx_label} has non-list envFrom")
        for ef in raw_env_from:
            _apply_env_from_entry(ef, state, policy, ctx_label)
    raw_env = cont.get("env")
    seen_watched: set[str] = set()
    if raw_env is not None:
        if not isinstance(raw_env, list):
            raise SystemExit(f"ERROR: {ctx_label} has non-list env")
        for ev in raw_env:
            _apply_env_entry(ev, state, seen_watched, policy, ctx_label)
    for var in policy.disallow_unverified_vars:
        if state[var] == "unverified":
            raise SystemExit(
                f"ERROR: {workload_label} container {cname!r} in {ns} has overridden or "
                f"unprovable effective source for {var}; drain/fence {ns} first"
            )
    return cname, state


def verify_workload_env_sources(
    ns: str,
    workload_label: str,
    pod_spec: object,
    policy: EnvSourcePolicy,
) -> None:
    """Verify effective Secret precedence for DB/Redis env vars in a Pod or template spec."""
    if not isinstance(pod_spec, dict):
        raise SystemExit(
            f"ERROR: {workload_label} in {ns} lacks verifiable pod spec; drain/fence {ns} first"
        )
    containers = pod_spec.get("containers")
    if not isinstance(containers, list) or not containers:
        raise SystemExit(
            f"ERROR: {workload_label} in {ns} lacks verifiable containers spec; "
            f"drain/fence {ns} first"
        )
    for extra_key in ("initContainers", "ephemeralContainers"):
        extra_list = pod_spec.get(extra_key)
        if extra_list is not None:
            if not isinstance(extra_list, list):
                raise SystemExit(
                    f"ERROR: {workload_label} in {ns} has malformed {extra_key}; "
                    f"drain/fence {ns} first"
                )
            for cont in extra_list:
                _evaluate_container_env_sources(
                    cont,
                    policy,
                    ns=ns,
                    workload_label=f"{workload_label} ({extra_key})",
                )

    evaluated = [
        _evaluate_container_env_sources(
            cont, policy, ns=ns, workload_label=workload_label
        )
        for cont in containers
    ]
    primary_matches = [
        st for cname, st in evaluated if cname == policy.primary_container_name
    ]
    target_states = primary_matches if primary_matches else [st for _, st in evaluated]
    if not any(
        all(st[var] == "verified_secret" for var in policy.required_vars)
        for st in target_states
    ):
        raise SystemExit(
            f"ERROR: {workload_label} in {ns} does not provably source "
            f"{list(policy.required_vars)} from Secret/{policy.expected_ref_name}; "
            f"drain/fence {ns} first"
        )


def _api_env_policy(app_sec: dict[str, Any] | None) -> EnvSourcePolicy:
    live_keys = _secret_data_keys(app_sec)
    verified = frozenset(
        k for k in _API_REQUIRED_ENV_VARS if decode_secret_str(app_sec, k) is not None
    )
    return EnvSourcePolicy(
        expected_ref_name="research-platform-secrets",
        primary_container_name="api",
        required_vars=_API_REQUIRED_ENV_VARS,
        forbidden_env_vars=_API_FORBIDDEN_ENV_VARS,
        disallow_unverified_vars=_API_REQUIRED_ENV_VARS,
        verified_secret_keys=verified,
        live_secret_keys=live_keys,
    )


def _mig_env_policy(mig_sec: dict[str, Any] | None) -> EnvSourcePolicy:
    live_keys = _secret_data_keys(mig_sec)
    verified = frozenset(
        k for k in _MIG_REQUIRED_ENV_VARS if decode_secret_str(mig_sec, k) is not None
    )
    return EnvSourcePolicy(
        expected_ref_name="research-platform-migration-secrets",
        primary_container_name="migrate",
        required_vars=_MIG_REQUIRED_ENV_VARS,
        forbidden_env_vars=_MIG_FORBIDDEN_ENV_VARS,
        disallow_unverified_vars=(*_MIG_REQUIRED_ENV_VARS, *_MIG_FORBIDDEN_ENV_VARS),
        verified_secret_keys=verified,
        live_secret_keys=live_keys,
    )


def _verify_peer_deployments(
    other_ns: str,
    sec_rv: str,
    sec_sync_tok: str | None,
    workloads: WorkloadResources,
    api_policy: EnvSourcePolicy,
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
        tpl = dspec.get("template") or {}
        tpl_ann = (tpl.get("metadata") or {}).get("annotations") or {}
        if (
            tpl_ann.get("cerebro.research-platform.io/secrets-resource-version")
            != sec_rv
        ):
            raise SystemExit(
                f"ERROR: Active peer Deployment/research-api in {other_ns} lacks matching "
                f"secrets-resource-version ({tpl_ann.get('cerebro.research-platform.io/secrets-resource-version')!r} != {sec_rv!r}); "
                f"drain/fence {other_ns} first"
            )
        if (
            sec_sync_tok
            and tpl_ann.get("cerebro.research-platform.io/secrets-sync-token")
            != sec_sync_tok
        ):
            raise SystemExit(
                f"ERROR: Active peer Deployment/research-api in {other_ns} lacks matching "
                f"secrets-sync-token; drain/fence {other_ns} first"
            )
        verify_workload_env_sources(
            other_ns,
            "Active peer Deployment/research-api template",
            tpl.get("spec"),
            api_policy,
        )


def _parse_synced_rv(srv: object) -> tuple[int | None, str]:
    if isinstance(srv, str) and "-" in srv:
        p0, p1 = srv.split("-", 1)
        if p0.isdigit() and p1.strip():
            return int(p0), p1.strip()
    return None, ""


def _verify_peer_external_secret_synced(
    other_ns: str,
    es_name: str,
    es_obj: Mapping[str, Any] | None,
) -> datetime.datetime:
    """Verify peer ExternalSecret is Ready=True/SecretSynced for its current generation."""
    if not isinstance(es_obj, dict):
        raise SystemExit(
            f"ERROR: Active peer namespace {other_ns} ExternalSecret/{es_name} "
            f"missing; drain/fence {other_ns} first"
        )
    meta = es_obj.get("metadata") or {}
    status = es_obj.get("status") or {}
    refresh_dt = parse_ts(status.get("refreshTime", ""))
    if refresh_dt is None:
        raise SystemExit(
            f"ERROR: Active peer namespace {other_ns} ExternalSecret/{es_name} "
            f"missing valid refreshTime; drain/fence {other_ns} first"
        )
    ready_cond = next(
        (
            c
            for c in (status.get("conditions") or [])
            if isinstance(c, dict) and c.get("type") == "Ready"
        ),
        None,
    )
    if (
        ready_cond is None
        or ready_cond.get("status") != "True"
        or ready_cond.get("reason") != "SecretSynced"
    ):
        raise SystemExit(
            f"ERROR: Active peer namespace {other_ns} ExternalSecret/{es_name} "
            f"is not Ready/SecretSynced ({ready_cond!r}); drain/fence {other_ns} first"
        )
    gen = meta.get("generation")
    srv = status.get("syncedResourceVersion")
    srv_gen, srv_hash = _parse_synced_rv(srv)
    if not is_pos_int(gen) or srv_gen is None or not srv_hash or srv_gen != gen:
        raise SystemExit(
            f"ERROR: Active peer namespace {other_ns} ExternalSecret/{es_name} "
            f"has stale or invalid syncedResourceVersion ({srv!r} vs generation={gen!r}); "
            f"drain/fence {other_ns} first"
        )
    return refresh_dt


def _secret_last_mutated_at(
    other_ns: str,
    sec_name: str,
    sec_obj: Mapping[str, Any] | None,
    es_refresh_dt: datetime.datetime,
) -> datetime.datetime:
    """Return authoritative Secret last-mutation time, falling back to es_refresh_dt if unprovable."""
    meta = (sec_obj or {}).get("metadata") or {}
    raw_created = meta.get("creationTimestamp")
    creation_dt: datetime.datetime | None = None
    if raw_created is not None:
        creation_dt = parse_ts(raw_created)
        if creation_dt is None:
            raise SystemExit(
                f"ERROR: Active peer namespace {other_ns} Secret/{sec_name} has invalid "
                f"creationTimestamp ({raw_created!r}); drain/fence {other_ns} first"
            )
    managed_fields = meta.get("managedFields")
    if isinstance(managed_fields, list) and managed_fields:
        mf_times: list[datetime.datetime] = []
        valid_all = True
        for entry in managed_fields:
            t = parse_ts(entry.get("time")) if isinstance(entry, dict) else None
            if t is None:
                valid_all = False
                break
            mf_times.append(t)
        if valid_all:
            latest_mf = max(mf_times)
            return max(latest_mf, creation_dt) if creation_dt is not None else latest_mf
    return max(es_refresh_dt, creation_dt) if creation_dt is not None else es_refresh_dt


@dataclass(frozen=True)
class _SecretAttestation:
    """Attested resourceVersion, sync token, and last-mutation timestamp for a peer Secret."""

    resource_version: str
    sync_token: str | None
    last_mutated_at: datetime.datetime


def _verify_peer_api_pods(
    other_ns: str,
    attestation: _SecretAttestation,
    pods: list[dict[str, Any]],
    api_policy: EnvSourcePolicy,
) -> None:
    for pod in pods:
        pmeta = pod.get("metadata") or {}
        if pmeta.get("namespace") != other_ns:
            continue
        pname = str(pmeta.get("name", "<unnamed>"))
        pann = pmeta.get("annotations") or {}
        if (
            pann.get("cerebro.research-platform.io/secrets-resource-version")
            != attestation.resource_version
        ):
            raise SystemExit(
                f"ERROR: Running peer Pod/{pname} in {other_ns} lacks matching "
                f"secrets-resource-version ({pann.get('cerebro.research-platform.io/secrets-resource-version')!r} != {attestation.resource_version!r}); "
                f"envFrom values may be stale — drain/fence {other_ns} first"
            )
        if (
            attestation.sync_token
            and pann.get("cerebro.research-platform.io/secrets-sync-token")
            != attestation.sync_token
        ):
            raise SystemExit(
                f"ERROR: Running peer Pod/{pname} in {other_ns} lacks matching "
                f"secrets-sync-token; drain/fence {other_ns} first"
            )
        pcreated = parse_ts(pmeta.get("creationTimestamp", ""))
        if pcreated is None or pcreated < attestation.last_mutated_at:
            raise SystemExit(
                f"ERROR: Running peer Pod/{pname} in {other_ns} creationTimestamp "
                f"({pmeta.get('creationTimestamp')!r}) predates Secret last modification time "
                f"({attestation.last_mutated_at.isoformat()}); drain/fence {other_ns} first"
            )
        verify_workload_env_sources(
            other_ns,
            f"Running peer Pod/{pname}",
            pod.get("spec"),
            api_policy,
        )


def _verify_peer_migrations(
    other_ns: str,
    other_mig_es: dict[str, Any] | None,
    other_info: dict[str, Any],
    workloads: WorkloadResources,
) -> None:
    active_jobs = [
        j
        for j in workloads.jobs
        if _is_migration_job(j, other_ns) and is_job_potentially_active(j)
    ]
    live_pods = [
        p
        for p in workloads.mig_pods
        if (p.get("metadata") or {}).get("namespace") == other_ns
    ]
    if not active_jobs and not live_pods:
        return
    mig_meta = (other_info["mig_sec"] or {}).get("metadata") or {}
    mig_rv = mig_meta.get("resourceVersion")
    mig_sync_tok = (mig_meta.get("annotations") or {}).get(
        "cerebro.research-platform.io/sync-token"
    )
    if (
        not isinstance(mig_rv, str)
        or not mig_rv.strip()
        or other_info["mig_pg"] is None
    ):
        raise SystemExit(
            f"ERROR: Active peer migration workload in {other_ns} lacks verifiable "
            f"migration Secret/ExternalSecret generation; drain/fence {other_ns} first"
        )
    mig_refresh_dt = _verify_peer_external_secret_synced(
        other_ns, "research-platform-migration-secrets", other_mig_es
    )
    mig_secret_mtime = _secret_last_mutated_at(
        other_ns,
        "research-platform-migration-secrets",
        other_info["mig_sec"],
        mig_refresh_dt,
    )
    mig_policy = _mig_env_policy(other_info["mig_sec"])
    for j in active_jobs:
        jname = str((j.get("metadata") or {}).get("name", "<unnamed>"))
        jtpl_obj = (j.get("spec") or {}).get("template") or {}
        jtpl = (jtpl_obj.get("metadata") or {}).get("annotations") or {}
        if (
            jtpl.get("cerebro.research-platform.io/migration-secrets-resource-version")
            != mig_rv
        ):
            raise SystemExit(
                f"ERROR: Active peer Job in {other_ns} lacks matching "
                f"migration-secrets-resource-version; drain/fence {other_ns} first"
            )
        if (
            mig_sync_tok
            and jtpl.get("cerebro.research-platform.io/migration-secrets-sync-token")
            != mig_sync_tok
        ):
            raise SystemExit(
                f"ERROR: Active peer Job in {other_ns} lacks matching "
                f"migration-secrets-sync-token; drain/fence {other_ns} first"
            )
        verify_workload_env_sources(
            other_ns,
            f"Active peer Job/{jname} template",
            jtpl_obj.get("spec"),
            mig_policy,
        )
    for mp in live_pods:
        mpmeta = mp.get("metadata") or {}
        mpname = str(mpmeta.get("name", "<unnamed>"))
        mpann = mpmeta.get("annotations") or {}
        if (
            mpann.get("cerebro.research-platform.io/migration-secrets-resource-version")
            != mig_rv
        ):
            raise SystemExit(
                f"ERROR: Active peer migration Pod/{mpname} in {other_ns} "
                f"lacks matching migration-secrets-resource-version; drain/fence {other_ns} first"
            )
        if (
            mig_sync_tok
            and mpann.get("cerebro.research-platform.io/migration-secrets-sync-token")
            != mig_sync_tok
        ):
            raise SystemExit(
                f"ERROR: Active peer migration Pod/{mpname} in {other_ns} "
                f"lacks matching migration-secrets-sync-token; drain/fence {other_ns} first"
            )
        mpcreated = parse_ts(mpmeta.get("creationTimestamp", ""))
        if mpcreated is None or mpcreated < mig_secret_mtime:
            raise SystemExit(
                f"ERROR: Active peer migration Pod/{mpname} in {other_ns} "
                f"predates migration Secret last modification time "
                f"({mig_secret_mtime.isoformat()}); drain/fence {other_ns} first"
            )
        verify_workload_env_sources(
            other_ns,
            f"Active peer migration Pod/{mpname}",
            mp.get("spec"),
            mig_policy,
        )


def verify_peer_pod_generation(
    other_ns: str,
    other_es: dict[str, Any],
    other_mig_es: dict[str, Any] | None,
    other_info: dict[str, Any],
    workloads: WorkloadResources,
) -> None:
    """Require active peer pods/deployments/jobs to attest current Secret generation."""
    es_refresh_dt = _verify_peer_external_secret_synced(
        other_ns, "research-platform-secrets", other_es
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
    secret_mtime = _secret_last_mutated_at(
        other_ns, "research-platform-secrets", other_info["app_sec"], es_refresh_dt
    )
    api_policy = _api_env_policy(other_info["app_sec"])
    _verify_peer_deployments(other_ns, sec_rv, sec_sync_tok, workloads, api_policy)
    _verify_peer_api_pods(
        other_ns,
        _SecretAttestation(
            resource_version=sec_rv,
            sync_token=sec_sync_tok,
            last_mutated_at=secret_mtime,
        ),
        workloads.pods,
        api_policy,
    )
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
        cur_tok = (smeta.get("annotations") or {}).get(
            "cerebro.research-platform.io/sync-token"
        )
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


def _selectors_provably_disjoint(
    sel_a: tuple[tuple[str, str], ...],
    sel_b: tuple[tuple[str, str], ...],
) -> bool:
    """Return True only when two Service selectors conflict on at least one label key."""
    if not sel_a or not sel_b:
        return False
    map_b = dict(sel_b)
    return any(k in map_b and map_b[k] != v for k, v in sel_a)


def _verify_service_pair_isolation(
    kind: str,
    t_svc: ResolvedServiceInfo,
    o_svc: ResolvedServiceInfo,
    ns_pair: tuple[str, str],
    other_violations: list[str],
) -> None:
    target_ns, other_ns = ns_pair
    if (
        (t_svc.backend_pods & o_svc.backend_pods)
        or (t_svc.backend_pod_uids & o_svc.backend_pod_uids)
        or (t_svc.backend_ips & o_svc.backend_ips)
    ):
        ports_overlap = bool(t_svc.resolved_ports & o_svc.resolved_ports)
        if ports_overlap or not t_svc.resolved_ports or not o_svc.resolved_ports:
            raise SystemExit(
                f"ERROR: Namespace {other_ns} shares verified [{kind!r}] backend endpoint "
                f"pod/IP between Service/{t_svc.namespace}/{t_svc.name} and "
                f"Service/{o_svc.namespace}/{o_svc.name} with {target_ns} "
                f"and is not fenced: {other_violations}"
            )
        raise SystemExit(
            f"ERROR: Cannot prove isolated {kind} backend resource identity between "
            f"{target_ns} and {other_ns} (Services {t_svc.namespace}/{t_svc.name} and "
            f"{o_svc.namespace}/{o_svc.name} route to overlapping backend pod/IP across ports); "
            f"fence {other_ns} first: {other_violations}"
        )
    if t_svc.namespace == o_svc.namespace and not _selectors_provably_disjoint(
        t_svc.selector, o_svc.selector
    ):
        raise SystemExit(
            f"ERROR: Cannot prove isolated {kind} backend resource identity between "
            f"{target_ns} and {other_ns} (overlapping Service selectors between "
            f"{t_svc.namespace}/{t_svc.name} and {o_svc.namespace}/{o_svc.name}); "
            f"fence {other_ns} first: {other_violations}"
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
        for t_svc in t_ep.get("services") or ():
            for o_svc in o_ep.get("services") or ():
                _verify_service_pair_isolation(
                    kind,
                    t_svc,
                    o_svc,
                    (target_ns, other_ns),
                    other_violations,
                )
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
        k
        for k in BACKEND_KEYS
        if k not in other_refs or other_refs[k] == ctx.target_refs.get(k)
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
    verify_peer_pod_generation(
        other_ns, other_es, other_mig_es, other_info, snapshot.workloads
    )


def _snapshot_cluster(target_ns: str) -> ClusterSnapshot:
    all_deps = kubectl_json("get", "deployments", "-A")["items"]
    all_pods = kubectl_json("get", "pods", "-A", "-l", "app=research-api")["items"]
    all_hpas = kubectl_json("get", "hpa", "-A")["items"]
    all_jobs = kubectl_json("get", "jobs", "-A")["items"]
    all_mig_pods = kubectl_json("get", "pods", "-A", "-l", "app=research-db-migrate")[
        "items"
    ]
    all_es = kubectl_json("get", "externalsecrets", "-A")["items"]
    all_services = kubectl_json("get", "services", "-A")["items"]
    all_endpoints = kubectl_json("get", "endpoints", "-A")["items"]
    all_endpointslices = kubectl_json("get", "endpointslices", "-A")["items"]
    all_cluster_pods = kubectl_json("get", "pods", "-A")["items"]
    index = _build_cluster_index(
        target_ns,
        all_services,
        all_deps,
        all_pods,
        all_hpas,
        all_jobs,
        all_mig_pods,
        all_es,
        all_endpoints=all_endpoints,
        all_endpointslices=all_endpointslices,
        all_cluster_pods=all_cluster_pods,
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


def _verified_workload_image_digest(workload_label: str, pod_spec: object) -> str:
    if not isinstance(pod_spec, dict):
        raise SystemExit(f"ERROR: {workload_label} lacks verifiable pod spec")
    containers = pod_spec.get("containers")
    if not isinstance(containers, list) or not containers:
        raise SystemExit(f"ERROR: {workload_label} lacks verifiable containers spec")
    init_containers = pod_spec.get("initContainers") or []
    if not isinstance(init_containers, list):
        raise SystemExit(f"ERROR: {workload_label} has malformed initContainers")
    digests: set[str] = set()
    for cont in (*init_containers, *containers):
        image = cont.get("image") if isinstance(cont, dict) else None
        match = _IMAGE_DIGEST_RE.search(image) if isinstance(image, str) else None
        if match is None:
            raise SystemExit(
                f"ERROR: {workload_label} image {image!r} is not pinned by digest"
            )
        digest = match.group(0)
        if digest == _PLACEHOLDER_DIGEST:
            raise SystemExit(
                f"ERROR: {workload_label} image {image!r} carries the placeholder digest"
            )
        digests.add(digest)
    if len(digests) != 1:
        raise SystemExit(
            f"ERROR: {workload_label} containers use mismatched image digests"
        )
    return next(iter(digests))


def _verify_rendered_target_workloads(
    rendered_docs: list[dict[str, Any]],
    target_ns: str,
) -> None:
    rendered_dep = next(
        (
            d
            for d in rendered_docs
            if d.get("kind") == "Deployment"
            and (d.get("metadata") or {}).get("name") == "research-api"
        ),
        None,
    )
    if rendered_dep is None:
        raise SystemExit("ERROR: Rendered manifest missing Deployment/research-api")
    dep_pod_spec = ((rendered_dep.get("spec") or {}).get("template") or {}).get("spec")
    verify_workload_env_sources(
        target_ns,
        "Rendered Deployment/research-api template",
        dep_pod_spec,
        EnvSourcePolicy(
            expected_ref_name="research-platform-secrets",
            primary_container_name="api",
            required_vars=_API_REQUIRED_ENV_VARS,
            forbidden_env_vars=_API_FORBIDDEN_ENV_VARS,
            disallow_unverified_vars=_API_REQUIRED_ENV_VARS,
            verified_secret_keys=frozenset(_API_REQUIRED_ENV_VARS),
            live_secret_keys=frozenset(_API_REQUIRED_ENV_VARS),
        ),
    )
    rendered_job = next(
        (
            d
            for d in rendered_docs
            if d.get("kind") == "Job"
            and (d.get("metadata") or {}).get("name") == "research-db-migrate"
        ),
        None,
    )
    if rendered_job is None:
        raise SystemExit("ERROR: Rendered manifest missing Job/research-db-migrate")
    job_pod_spec = ((rendered_job.get("spec") or {}).get("template") or {}).get("spec")
    verify_workload_env_sources(
        target_ns,
        "Rendered Job/research-db-migrate template",
        job_pod_spec,
        EnvSourcePolicy(
            expected_ref_name="research-platform-migration-secrets",
            primary_container_name="migrate",
            required_vars=_MIG_REQUIRED_ENV_VARS,
            forbidden_env_vars=_MIG_FORBIDDEN_ENV_VARS,
            disallow_unverified_vars=(
                *_MIG_REQUIRED_ENV_VARS,
                *_MIG_FORBIDDEN_ENV_VARS,
            ),
            verified_secret_keys=frozenset(_MIG_REQUIRED_ENV_VARS),
            live_secret_keys=frozenset(_MIG_REQUIRED_ENV_VARS),
        ),
    )
    api_digest = _verified_workload_image_digest(
        "Deployment/research-api", dep_pod_spec
    )
    mig_digest = _verified_workload_image_digest(
        "Job/research-db-migrate", job_pod_spec
    )
    if mig_digest != api_digest:
        raise SystemExit(
            f"ERROR: Job/research-db-migrate image digest {mig_digest!r} does not match "
            f"Deployment/research-api digest {api_digest!r}"
        )


def _extract_target_external_secret_refs(
    rendered_docs: list[dict[str, Any]],
    target_ns: str,
) -> tuple[dict[str, tuple[str, str, str]], dict[str, tuple[str, str, str]]]:
    _verify_rendered_target_workloads(rendered_docs, target_ns)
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
            and (d.get("metadata") or {}).get("name")
            == "research-platform-migration-secrets"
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
    if (
        not all(k in target_refs for k in BACKEND_KEYS)
        or "MIGRATION_DATABASE_URL" not in target_mig_refs
    ):
        raise SystemExit(
            "ERROR: Rendered ExternalSecrets missing required backend/replay/migration keys"
        )
    return target_refs, target_mig_refs


@dataclass(frozen=True)
class CutoverRecheckContext:
    """Parameters governing pre/post-migration recheck and Secret drift verification."""

    recheck_phase: str | None = None
    expected_sync_token: str | None = None
    reconciled_rvs: Mapping[str, str] | None = None
    require_digest_proof: bool = False


def verify_cluster_cutover_safety(
    rendered_docs: list[dict[str, Any]],
    target_ns: str,
    recheck: CutoverRecheckContext | None = None,
) -> None:
    """Enforce target fence, peer isolation, database identity parity, and Secret drift checks."""
    ctx = recheck or CutoverRecheckContext()
    recheck_phase = ctx.recheck_phase
    expected_sync_token = ctx.expected_sync_token
    reconciled_rvs = ctx.reconciled_rvs
    require_digest_proof = ctx.require_digest_proof
    target_workloads = WorkloadResources(
        deps=kubectl_json("get", "deployments", "-n", target_ns)["items"],
        pods=kubectl_json("get", "pods", "-n", target_ns, "-l", "app=research-api")[
            "items"
        ],
        hpas=kubectl_json("get", "hpa", "-n", target_ns)["items"],
        jobs=kubectl_json("get", "jobs", "-n", target_ns)["items"],
        mig_pods=kubectl_json(
            "get", "pods", "-n", target_ns, "-l", "app=research-db-migrate"
        )["items"],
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

    target_refs, target_mig_refs = _extract_target_external_secret_refs(
        rendered_docs, target_ns
    )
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
    require_staging_confirm = (
        active_env.get("REQUIRE_STAGING_ISOLATION_CONFIRMATION") == "true"
    )
    if require_digest_proof_override is not None:
        require_digest_proof = require_digest_proof_override
    else:
        require_digest_proof = (
            recheck_phase is not None
            or active_env.get("REQUIRE_SECRET_DIGEST_PROOF") == "1"
        )

    _verify_confirmations(
        active_env,
        target_ns,
        require_staging_confirm=require_staging_confirm,
    )
    verify_no_other_active_cd_runs(active_env, recheck_phase=recheck_phase)

    with Path(manifest_path).open(encoding="utf-8") as fh:
        rendered_docs = [d for d in yaml.safe_load_all(fh) if d]

    verify_cluster_cutover_safety(
        rendered_docs,
        target_ns,
        CutoverRecheckContext(
            recheck_phase=recheck_phase,
            expected_sync_token=expected_sync_token,
            reconciled_rvs=reconciled_rvs,
            require_digest_proof=require_digest_proof,
        ),
    )


def main() -> None:
    run_cutover_gate()


if __name__ == "__main__":
    main()
