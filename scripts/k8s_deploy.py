#!/usr/bin/env python3
"""Ordered manual Kubernetes deployment (Namespace -> ExternalSecrets -> Migration Job -> API/HPA)."""

from __future__ import annotations

import argparse
import copy
import datetime
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import cd_cutover_gate  # noqa: E402
import cd_deploy  # noqa: E402
import verify_deployment_assets  # noqa: E402


def _target_namespace(docs: list[dict[str, object]]) -> str:
    ns_docs = [d for d in docs if d.get("kind") == "Namespace"]
    if len(ns_docs) != 1:
        raise SystemExit(
            f"ERROR: Rendered manifest must contain exactly one Namespace (found {len(ns_docs)})"
        )
    meta = ns_docs[0].get("metadata")
    name = meta.get("name") if isinstance(meta, dict) else None
    if not isinstance(name, str) or not name.strip():
        raise SystemExit("ERROR: Rendered Namespace missing metadata.name")
    return name.strip()


def _verify_target_fenced(target_ns: str, *, allow_completed_mig_pod: bool) -> None:
    target_workloads = cd_cutover_gate.WorkloadResources(
        deps=cd_cutover_gate.kubectl_json("get", "deployments", "-n", target_ns)["items"],
        pods=cd_cutover_gate.kubectl_json(
            "get", "pods", "-n", target_ns, "-l", "app=research-api"
        )["items"],
        hpas=cd_cutover_gate.kubectl_json("get", "hpa", "-n", target_ns)["items"],
        jobs=cd_cutover_gate.kubectl_json("get", "jobs", "-n", target_ns)["items"],
        mig_pods=cd_cutover_gate.kubectl_json(
            "get", "pods", "-n", target_ns, "-l", "app=research-db-migrate"
        )["items"],
    )
    violations = cd_cutover_gate.find_fence_violations(
        target_ns,
        target_workloads,
        allow_completed_mig_pod=allow_completed_mig_pod,
    )
    if violations:
        raise SystemExit(
            f"ERROR: Target namespace {target_ns} is not fenced before manual k8s-deploy "
            "(halt HPA and scale deployment/research-api to 0 first):\n- "
            + "\n- ".join(violations)
        )


def run_manual_deploy(
    k8s_dir: Path,
    *,
    rollout_timeout: str = "5m",
    env: Mapping[str, str] | None = None,
) -> None:
    """Validate manifests and deploy in strict Namespace -> ESO -> Migration -> API/HPA order."""
    active_env = os.environ if env is None else env
    docs = verify_deployment_assets.render(k8s_dir)
    problems = verify_deployment_assets.validate(docs, allow_placeholder_digest=False)
    if problems:
        raise SystemExit(
            "ERROR: Manifest validation failed (placeholder digest or invalid references):\n- "
            + "\n- ".join(problems)
        )

    target_ns = _target_namespace(docs)
    cd_cutover_gate._verify_rendered_target_workloads(docs, target_ns)

    timeout_s = float(active_env.get("EXTERNAL_SECRET_SYNC_TIMEOUT_SECONDS", "120"))
    poll_s = float(active_env.get("EXTERNAL_SECRET_POLL_INTERVAL_SECONDS", "2"))
    force_sync_token = active_env.get("FORCE_SYNC_TOKEN") or (
        datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ") + "-manual"
    )

    # 1. Apply Namespace first so subsequent namespaced checks and ExternalSecrets succeed.
    cd_deploy._apply_namespace(copy.deepcopy(docs))

    # 2. Refuse to proceed if active API pods, HPA, or migration Jobs are unfenced.
    _verify_target_fenced(target_ns, allow_completed_mig_pod=False)

    # 3. Sync ExternalSecrets and verify fresh ESO v1beta1 + target Secret proof.
    prior_es_map = cd_deploy._record_prior_external_secrets(target_ns)
    prior_sec_map = cd_deploy._record_prior_secrets(target_ns)
    applied_gen_map = cd_deploy._apply_and_force_sync_external_secrets(
        copy.deepcopy(docs),
        target_ns,
        force_sync_token,
    )
    reconciled_rvs = cd_deploy._wait_for_fresh_external_secret_sync(
        cd_deploy.ExternalSecretSyncContext(
            target_ns=target_ns,
            force_sync_token=force_sync_token,
            prior_es_map=prior_es_map,
            prior_sec_map=prior_sec_map,
            applied_gen_map=applied_gen_map,
            timeout_s=timeout_s,
            poll_s=poll_s,
        )
    )

    # 4. Recheck fence and run the single fenced migration Job to completion before API/HPA.
    _verify_target_fenced(target_ns, allow_completed_mig_pod=False)
    cd_deploy._run_migration_job(
        copy.deepcopy(docs),
        target_ns,
        force_sync_token,
        reconciled_rvs,
    )

    # 5. Recheck fence after migration wait, then apply Deployment/research-api, HPA, and remaining objects.
    _verify_target_fenced(target_ns, allow_completed_mig_pod=True)
    cd_deploy._apply_remaining_manifests_and_wait_rollout(
        copy.deepcopy(docs),
        cd_deploy.RolloutConfig(
            target_ns=target_ns,
            force_sync_token=force_sync_token,
            reconciled_rvs=reconciled_rvs,
            rollout_timeout=rollout_timeout,
            emit_deployment_applied=False,
            env=active_env,
        ),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ordered manual Kubernetes deploy (Namespace -> ExternalSecrets -> Migration Job -> API/HPA)."
    )
    parser.add_argument(
        "k8s_dir",
        nargs="?",
        default="k8s",
        help="Path to the Kustomize directory (default: k8s).",
    )
    parser.add_argument(
        "--rollout-timeout",
        default="5m",
        help="kubectl rollout status timeout (default: 5m).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run_manual_deploy(Path(args.k8s_dir), rollout_timeout=args.rollout_timeout)


if __name__ == "__main__":
    main()
