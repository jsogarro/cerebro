#!/usr/bin/env python3
"""Fenced CD deployment orchestrator shared by staging and production jobs."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess  # nosec B404 - invokes pinned kubectl CLI only
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Allow execution both as `python3 scripts/cd_deploy.py` and `import scripts.cd_deploy`.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import cd_cutover_gate  # noqa: E402

MANAGED_EXTERNAL_SECRETS: tuple[str, ...] = (
    "research-platform-secrets",
    "research-platform-migration-secrets",
    "research-platform-jwt-keys",
    "research-platform-metrics-token",
)

EXPECTED_SECRET_KEYS: Mapping[str, tuple[str, ...]] = {
    "research-platform-secrets": (
        "DATABASE_URL",
        "REDIS_URL",
        "SECRET_KEY",
        "TOOL_BOUNDARY_REPLAY_HMAC_KEY",
        "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS",
    ),
    "research-platform-migration-secrets": ("MIGRATION_DATABASE_URL",),
    "research-platform-jwt-keys": ("jwt_private.pem", "jwt_public.pem"),
    "research-platform-metrics-token": ("token",),
}


@dataclass(frozen=True)
class ExternalSecretSyncContext:
    """Captured pre-apply state and polling parameters for ESO v1beta1 sync proof."""

    target_ns: str
    force_sync_token: str
    prior_es_map: Mapping[str, Mapping[str, str]]
    prior_sec_map: Mapping[str, Mapping[str, str]]
    applied_gen_map: Mapping[str, int]
    timeout_s: float
    poll_s: float


@dataclass(frozen=True)
class RolloutConfig:
    """Parameters governing Deployment manifest stamping and rollout wait."""

    target_ns: str
    force_sync_token: str
    reconciled_rvs: Mapping[str, str]
    rollout_timeout: str
    emit_deployment_applied: bool
    env: Mapping[str, str]


def _kubectl_run(
    args: Sequence[str],
    *,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(  # nosec B603
        ["kubectl", *args],  # nosec B607
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"ERROR: kubectl {' '.join(args)} failed (exit {proc.returncode}): "
            f"{proc.stderr.strip()}"
        )
    return proc


def _kubectl_apply_docs(docs: list[dict[str, Any]]) -> None:
    _kubectl_run(["apply", "-f", "-"], stdin_text=yaml.safe_dump_all(docs))


def _load_manifest_docs(manifest_path: str) -> list[dict[str, Any]]:
    with Path(manifest_path).open(encoding="utf-8") as fh:
        return [d for d in yaml.safe_load_all(fh) if d]


def _apply_namespace(docs: list[dict[str, Any]]) -> None:
    ns_docs = [d for d in docs if d.get("kind") == "Namespace"]
    if not ns_docs:
        raise SystemExit("ERROR: Rendered manifest missing Namespace resource")
    _kubectl_apply_docs(ns_docs)


def _record_prior_external_secrets(target_ns: str) -> dict[str, dict[str, str]]:
    doc = cd_cutover_gate.kubectl_json("get", "externalsecrets", "-n", target_ns)
    return {
        str((item.get("metadata") or {}).get("name", "")): {
            "refreshTime": str((item.get("status") or {}).get("refreshTime", "")),
            "syncedResourceVersion": str(
                (item.get("status") or {}).get("syncedResourceVersion", "")
            ),
        }
        for item in doc["items"]
    }


def _record_prior_secrets(target_ns: str) -> dict[str, dict[str, str]]:
    prior: dict[str, dict[str, str]] = {}
    for name in MANAGED_EXTERNAL_SECRETS:
        proc = subprocess.run(  # nosec B603
            [
                "kubectl",
                "get",
                "secret",
                name,
                "-n",
                target_ns,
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
                f"ERROR: kubectl get secret/{name} -n {target_ns} failed "
                f"(exit {proc.returncode}): {proc.stderr.strip()}"
            )
        if proc.stdout.strip():
            obj = json.loads(proc.stdout)
            meta = obj.get("metadata") or {}
            prior[name] = {
                "resourceVersion": str(meta.get("resourceVersion") or ""),
                "syncToken": str(
                    (meta.get("annotations") or {}).get(
                        "cerebro.research-platform.io/sync-token"
                    )
                    or ""
                ),
            }
    return prior


def _apply_and_force_sync_external_secrets(
    docs: list[dict[str, Any]],
    target_ns: str,
    force_sync_token: str,
) -> dict[str, int]:
    es_docs = [dict(d) for d in docs if d.get("kind") == "ExternalSecret"]
    names = {(d.get("metadata") or {}).get("name") for d in es_docs}
    expected = set(MANAGED_EXTERNAL_SECRETS)
    if not expected.issubset(names):
        raise SystemExit(
            f"ERROR: Rendered manifest missing ExternalSecrets: {sorted(expected - names)}"
        )
    for d in es_docs:
        if (d.get("metadata") or {}).get("name") not in expected:
            continue
        target = d.setdefault("spec", {}).setdefault("target", {})
        tpl = target.setdefault("template", {})
        tpl.setdefault("engineVersion", "v2")
        tpl.setdefault("mergePolicy", "Replace")
        tpl_meta = tpl.setdefault("metadata", {})
        tpl_ann = tpl_meta.setdefault("annotations", {})
        tpl_ann["cerebro.research-platform.io/sync-token"] = force_sync_token
    _kubectl_apply_docs(es_docs)

    post_es = cd_cutover_gate.kubectl_json("get", "externalsecrets", "-n", target_ns)
    applied_gen: dict[str, int] = {}
    for item in post_es["items"]:
        meta = item.get("metadata") or {}
        name = meta.get("name", "")
        gen = meta.get("generation")
        if name and cd_cutover_gate.is_pos_int(gen):
            applied_gen[str(name)] = gen

    for es in MANAGED_EXTERNAL_SECRETS:
        _kubectl_run(
            [
                "annotate",
                f"externalsecret/{es}",
                "-n",
                target_ns,
                f"force-sync={force_sync_token}",
                "--overwrite",
            ]
        )
    return applied_gen


def _parse_synced_rv(srv: object) -> tuple[int | None, str]:
    if isinstance(srv, str) and "-" in srv:
        p0, p1 = srv.split("-", 1)
        if p0.isdigit() and p1.strip():
            return int(p0), p1.strip()
    return None, ""


def _check_es_status_ready(
    obj: dict[str, Any],
    *,
    force_sync_token: str,
    applied_gen: int,
    prior_es: Mapping[str, str],
) -> str | None:
    """Return None when ExternalSecret status proves fresh sync, else reason string."""
    meta = obj.get("metadata") or {}
    spec = obj.get("spec") or {}
    status = obj.get("status") or {}
    ann_token = (meta.get("annotations") or {}).get("force-sync")
    tpl_token = (
        ((spec.get("target") or {}).get("template") or {})
        .get("metadata", {})
        .get("annotations", {})
        .get("cerebro.research-platform.io/sync-token")
    )
    gen = meta.get("generation")
    srv = status.get("syncedResourceVersion")
    ready_cond = next(
        (c for c in (status.get("conditions") or []) if c.get("type") == "Ready"),
        None,
    )
    refresh_dt = cd_cutover_gate.parse_ts(status.get("refreshTime", ""))
    prior_dt = cd_cutover_gate.parse_ts(prior_es.get("refreshTime", ""))
    prior_srv = str(prior_es.get("syncedResourceVersion") or "")
    srv_gen, srv_hash = _parse_synced_rv(srv)

    checks: list[tuple[bool, str]] = [
        (
            ann_token != force_sync_token,
            f"force-sync annotation not observed ({ann_token!r} != {force_sync_token!r})",
        ),
        (
            tpl_token != force_sync_token,
            f"spec.target.template sync-token not observed ({tpl_token!r} != {force_sync_token!r})",
        ),
        (
            not cd_cutover_gate.is_pos_int(gen) or gen < applied_gen,
            f"invalid or regressed metadata.generation ({gen!r} < applied {applied_gen})",
        ),
        (
            ready_cond is None
            or ready_cond.get("status") != "True"
            or ready_cond.get("reason") != "SecretSynced",
            f"Ready condition not synced: {ready_cond!r}",
        ),
        (
            srv_gen is None or not srv_hash,
            f"missing or invalid ESO v1beta1 status.syncedResourceVersion ({srv!r}) for generation {gen}",
        ),
        (
            srv_gen != gen,
            f"stale status.syncedResourceVersion ({srv!r}) does not match generation {gen}",
        ),
        (
            bool(prior_srv) and srv == prior_srv,
            f"unchanged status.syncedResourceVersion ({srv!r})",
        ),
        (
            refresh_dt is None,
            f"missing or invalid status.refreshTime ({status.get('refreshTime')!r})",
        ),
        (
            prior_dt is not None and refresh_dt is not None and refresh_dt <= prior_dt,
            f"stale status.refreshTime ({refresh_dt.isoformat() if refresh_dt else None} <= prior {prior_dt.isoformat() if prior_dt else None})",
        ),
    ]
    for failed, reason in checks:
        if failed:
            return reason
    return None


def _check_target_secret_ready(
    es: str,
    keys: tuple[str, ...],
    sync_ctx: ExternalSecretSyncContext,
) -> tuple[str | None, str]:
    """Return ``(reconciled_rv, "")`` on fresh Secret proof, else ``(None, reason)``."""
    prior_sec_rv = str(
        (sync_ctx.prior_sec_map.get(es) or {}).get("resourceVersion") or ""
    )
    sec_proc = subprocess.run(  # nosec B603
        ["kubectl", "get", "secret", es, "-n", sync_ctx.target_ns, "-o", "json"],  # nosec B607
        capture_output=True,
        text=True,
        check=False,
    )
    if sec_proc.returncode != 0:
        return (
            None,
            f"target Secret/{es} unreadable (exit {sec_proc.returncode}): {sec_proc.stderr.strip()}",
        )
    sec_obj = json.loads(sec_proc.stdout)
    sec_meta = sec_obj.get("metadata") or {}
    sec_tok = (sec_meta.get("annotations") or {}).get(
        "cerebro.research-platform.io/sync-token"
    )
    sec_rv = str(sec_meta.get("resourceVersion") or "")
    sec_data = sec_obj.get("data") or {}
    missing = [k for k in keys if k not in sec_data]
    if sec_tok != sync_ctx.force_sync_token:
        return (
            None,
            f"target Secret/{es} stale or missing sync-token annotation ({sec_tok!r} != {sync_ctx.force_sync_token!r})",
        )
    if not sec_rv:
        return None, f"target Secret/{es} missing metadata.resourceVersion"
    if prior_sec_rv and sec_rv == prior_sec_rv:
        return (
            None,
            f"target Secret/{es} stale metadata.resourceVersion ({sec_rv!r} unchanged from prior)",
        )
    if missing:
        return None, f"target Secret/{es} missing reconciled keys: {missing}"
    return sec_rv, ""


def _poll_one_external_secret(
    es: str,
    keys: tuple[str, ...],
    sync_ctx: ExternalSecretSyncContext,
    deadline: float,
) -> str:
    applied_gen = sync_ctx.applied_gen_map.get(es)
    if not cd_cutover_gate.is_pos_int(applied_gen):
        raise SystemExit(
            f"ERROR: ExternalSecret/{es} in {sync_ctx.target_ns} missing valid post-apply "
            f"metadata.generation ({applied_gen!r})"
        )
    prior_es = sync_ctx.prior_es_map.get(es) or {}
    while True:
        proc = subprocess.run(  # nosec B603
            [
                "kubectl",
                "get",
                "externalsecret",
                es,
                "-n",
                sync_ctx.target_ns,
                "-o",
                "json",
            ],  # nosec B607
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(
                f"ERROR: kubectl get externalsecret/{es} -n {sync_ctx.target_ns} failed "
                f"(exit {proc.returncode}): {proc.stderr.strip()}"
            )
        try:
            obj = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise SystemExit(
                f"ERROR: malformed JSON for externalsecret/{es}: {exc}"
            ) from exc

        es_reason = _check_es_status_ready(
            obj,
            force_sync_token=sync_ctx.force_sync_token,
            applied_gen=applied_gen,
            prior_es=prior_es,
        )
        if es_reason is None:
            sec_rv, sec_reason = _check_target_secret_ready(es, keys, sync_ctx)
            if sec_rv is not None:
                return sec_rv
            last_reason = sec_reason
        else:
            last_reason = es_reason

        if time.monotonic() >= deadline:
            raise SystemExit(
                f"ERROR: ExternalSecret/{es} in {sync_ctx.target_ns} failed fresh sync "
                f"verification: {last_reason}"
            )
        time.sleep(sync_ctx.poll_s)


def _wait_for_fresh_external_secret_sync(
    sync_ctx: ExternalSecretSyncContext,
) -> dict[str, str]:
    deadline = time.monotonic() + sync_ctx.timeout_s
    return {
        es: _poll_one_external_secret(es, keys, sync_ctx, deadline)
        for es, keys in EXPECTED_SECRET_KEYS.items()
    }


def _run_migration_job(
    docs: list[dict[str, Any]],
    target_ns: str,
    force_sync_token: str,
    reconciled_rvs: Mapping[str, str],
) -> None:
    prereq_docs = [
        d
        for d in docs
        if d.get("kind") in ("ServiceAccount", "Role", "RoleBinding", "NetworkPolicy")
    ]
    if prereq_docs:
        _kubectl_apply_docs(prereq_docs)

    _kubectl_run(
        ["delete", "job/research-db-migrate", "-n", target_ns, "--ignore-not-found"]
    )

    mig_rv = reconciled_rvs.get("research-platform-migration-secrets", "")
    if not mig_rv:
        raise SystemExit(
            "ERROR: Missing reconciled resourceVersion for research-platform-migration-secrets"
        )
    job_docs = [
        d
        for d in docs
        if d.get("kind") == "Job"
        and (d.get("metadata") or {}).get("name") == "research-db-migrate"
    ]
    if len(job_docs) != 1:
        raise SystemExit(
            "ERROR: Rendered manifest must contain exactly one Job/research-db-migrate"
        )
    tpl_meta = (
        job_docs[0]
        .setdefault("spec", {})
        .setdefault("template", {})
        .setdefault("metadata", {})
    )
    tpl_ann = tpl_meta.setdefault("annotations", {})
    tpl_ann["cerebro.research-platform.io/migration-secrets-resource-version"] = mig_rv
    tpl_ann["cerebro.research-platform.io/migration-secrets-sync-token"] = (
        force_sync_token
    )
    _kubectl_apply_docs(job_docs)

    _kubectl_run(
        [
            "wait",
            "--for=condition=complete",
            "job/research-db-migrate",
            "-n",
            target_ns,
            "--timeout=5m",
        ]
    )
    job_proc = _kubectl_run(
        ["get", "job/research-db-migrate", "-n", target_ns, "-o", "json"]
    )
    job = json.loads(job_proc.stdout)
    status = job.get("status") or {}
    if (
        status.get("succeeded") != 1
        or status.get("active") not in (None, 0)
        or status.get("failed") not in (None, 0)
    ):
        raise SystemExit(
            f"ERROR: Job/research-db-migrate did not complete cleanly: {status!r}"
        )


def _apply_remaining_manifests_and_wait_rollout(
    docs: list[dict[str, Any]],
    cfg: RolloutConfig,
) -> None:
    if cfg.emit_deployment_applied:
        gh_output = cfg.env.get("GITHUB_OUTPUT")
        if not gh_output:
            raise SystemExit(
                "ERROR: GITHUB_OUTPUT is required when --emit-deployment-applied is set"
            )
        with Path(gh_output).open("a", encoding="utf-8") as fh:
            fh.write("deployment_applied=true\n")

    app_rv = cfg.reconciled_rvs.get("research-platform-secrets", "")
    if not app_rv:
        raise SystemExit(
            "ERROR: Missing reconciled resourceVersion for research-platform-secrets"
        )
    remaining_docs = [d for d in docs if d.get("kind") not in ("Job", "ExternalSecret")]
    for d in remaining_docs:
        if (
            d.get("kind") == "Deployment"
            and (d.get("metadata") or {}).get("name") == "research-api"
        ):
            tpl_meta = (
                d.setdefault("spec", {})
                .setdefault("template", {})
                .setdefault("metadata", {})
            )
            tpl_ann = tpl_meta.setdefault("annotations", {})
            tpl_ann["cerebro.research-platform.io/secrets-resource-version"] = app_rv
            tpl_ann["cerebro.research-platform.io/secrets-sync-token"] = (
                cfg.force_sync_token
            )
    _kubectl_apply_docs(remaining_docs)
    _kubectl_run(
        [
            "rollout",
            "status",
            "deployment/research-api",
            "-n",
            cfg.target_ns,
            f"--timeout={cfg.rollout_timeout}",
        ]
    )


def run_deploy(
    *,
    rollout_timeout: str,
    emit_deployment_applied: bool,
    env: Mapping[str, str] | None = None,
) -> None:
    """Execute the fenced Namespace -> ExternalSecret -> Migration -> Deployment rollout."""
    active_env = os.environ if env is None else env
    target_ns = active_env["TARGET_NAMESPACE"]
    manifest_path = active_env["RENDERED_MANIFEST"]
    timeout_s = float(active_env.get("EXTERNAL_SECRET_SYNC_TIMEOUT_SECONDS", "120"))
    poll_s = float(active_env.get("EXTERNAL_SECRET_POLL_INTERVAL_SECONDS", "2"))

    force_sync_token = active_env.get("FORCE_SYNC_TOKEN")
    if not force_sync_token:
        now_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        run_id = active_env.get("GITHUB_RUN_ID") or "local"
        run_attempt = active_env.get("GITHUB_RUN_ATTEMPT") or "1"
        force_sync_token = f"{now_utc}-{run_id}-{run_attempt}"

    # 1. Apply Namespace first so ExternalSecrets never fail on a missing namespace.
    _apply_namespace(_load_manifest_docs(manifest_path))

    # 2. Record prior ExternalSecret and target Secret state before apply.
    prior_es_map = _record_prior_external_secrets(target_ns)
    prior_sec_map = _record_prior_secrets(target_ns)

    # 3. Stamp per-run sync-token, apply ExternalSecrets, force-sync, and verify ESO v1beta1 + target Secret proof.
    applied_gen_map = _apply_and_force_sync_external_secrets(
        _load_manifest_docs(manifest_path),
        target_ns,
        force_sync_token,
    )
    reconciled_rvs = _wait_for_fresh_external_secret_sync(
        ExternalSecretSyncContext(
            target_ns=target_ns,
            force_sync_token=force_sync_token,
            prior_es_map=prior_es_map,
            prior_sec_map=prior_sec_map,
            applied_gen_map=applied_gen_map,
            timeout_s=timeout_s,
            poll_s=poll_s,
        )
    )

    # 5. Recheck fence, credential/run fence, peer pod-generation isolation, and runtime/migrator DB parity BEFORE migration Job.
    cd_cutover_gate.run_cutover_gate(
        active_env,
        recheck_phase="pre-migration",
        expected_sync_token=force_sync_token,
        reconciled_rvs=reconciled_rvs,
        require_digest_proof_override=True,
    )

    # 6. Apply RBAC/NetworkPolicy prerequisites and run single fenced migration Job.
    _run_migration_job(
        _load_manifest_docs(manifest_path),
        target_ns,
        force_sync_token,
        reconciled_rvs,
    )

    # 6.5. Recheck peer and target fence IMMEDIATELY after migration wait and BEFORE applying Deployment/research-api.
    cd_cutover_gate.run_cutover_gate(
        active_env,
        recheck_phase="post-migration",
        expected_sync_token=force_sync_token,
        reconciled_rvs=reconciled_rvs,
        require_digest_proof_override=True,
    )

    # 7. Apply remaining non-Job/non-ExternalSecret manifests (stamping verified Secret RV onto Deployment/research-api).
    _apply_remaining_manifests_and_wait_rollout(
        _load_manifest_docs(manifest_path),
        RolloutConfig(
            target_ns=target_ns,
            force_sync_token=force_sync_token,
            reconciled_rvs=reconciled_rvs,
            rollout_timeout=rollout_timeout,
            emit_deployment_applied=emit_deployment_applied,
            env=active_env,
        ),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fenced CD deployment (Namespace, ExternalSecrets, migration Job, Deployment)."
    )
    parser.add_argument(
        "--rollout-timeout",
        default="5m",
        help="kubectl rollout status timeout (e.g. 5m for staging, 10m for production).",
    )
    parser.add_argument(
        "--emit-deployment-applied",
        action="store_true",
        help="Write deployment_applied=true to GITHUB_OUTPUT immediately before applying Deployment.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run_deploy(
        rollout_timeout=args.rollout_timeout,
        emit_deployment_applied=args.emit_deployment_applied,
    )


if __name__ == "__main__":
    main()
