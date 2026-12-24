"""The Kubernetes manifests must be able to run the current app."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from src.core.config import settings

REPO_ROOT = Path(__file__).resolve().parents[2]
K8S = REPO_ROOT / "k8s"
JWT_SECRET_NAME = "research-platform-jwt-keys"


def _docs(path: Path) -> list[dict]:
    return [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]


def test_api_mounts_the_jwt_keys_where_config_expects_them() -> None:
    (deployment,) = _docs(K8S / "deployment-api.yaml")
    spec = deployment["spec"]["template"]["spec"]
    mounts = {m["mountPath"]: m for m in spec["containers"][0]["volumeMounts"]}
    private_dir = str(Path(settings.JWT_PRIVATE_KEY_PATH).parent)
    public_dir = str(Path(settings.JWT_PUBLIC_KEY_PATH).parent)

    assert private_dir == public_dir
    mount = mounts[private_dir]
    assert mount["readOnly"] is True

    volume = next(v for v in spec["volumes"] if v["name"] == mount["name"])
    assert volume["secret"]["secretName"] == JWT_SECRET_NAME
    assert volume["secret"]["defaultMode"] == 0o400


def test_jwt_secret_provides_the_files_config_names_without_real_keys() -> None:
    (external,) = [
        d
        for d in _docs(K8S / "external-secrets.yaml")
        if d["metadata"]["name"] == JWT_SECRET_NAME
    ]
    keys = {item["secretKey"] for item in external["spec"]["data"]}

    assert keys == {
        Path(settings.JWT_PRIVATE_KEY_PATH).name,
        Path(settings.JWT_PUBLIC_KEY_PATH).name,
    }
    assert "BEGIN" not in (K8S / "external-secrets.yaml").read_text(encoding="utf-8")


def test_no_manifest_references_a_missing_dockerfile_or_image() -> None:
    kustomization = yaml.safe_load((K8S / "kustomization.yaml").read_text())
    workload_manifests = [
        *K8S.glob("deployment-*.yaml"),
        *K8S.glob("statefulset-*.yaml"),
    ]
    deployed_images = {
        c["image"].rsplit(":", 1)[0]
        for path in workload_manifests
        for d in _docs(path)
        for c in d["spec"]["template"]["spec"]["containers"]
    }
    for override in kustomization["images"]:
        assert override["name"] in deployed_images, override
    for resource in kustomization["resources"]:
        assert (K8S / resource).is_file(), resource

    compose = yaml.safe_load(
        (REPO_ROOT / "docker-compose.production.yml").read_text(encoding="utf-8")
    )
    for name, service in compose["services"].items():
        build = service.get("build")
        if build:
            dockerfile = REPO_ROOT / build.get("context", ".") / build["dockerfile"]
            assert dockerfile.is_file(), f"{name}: {build['dockerfile']} is missing"


def test_no_manifest_targets_the_removed_worker() -> None:
    text = "\n".join(p.read_text() for p in K8S.glob("*.yaml"))
    assert "research-worker" not in text
    assert "research-platform-worker" not in text


def test_configmap_leaves_its_namespace_to_the_kustomization() -> None:
    # configMapGenerator(behavior: merge) matches the base ConfigMap by
    # name and namespace; an explicit namespace here makes it unmatchable.
    (configmap,) = _docs(K8S / "configmap.yaml")
    assert "namespace" not in configmap["metadata"]


def test_procedural_memory_storage_path_uses_writable_mount() -> None:
    (configmap,) = _docs(K8S / "configmap.yaml")
    (deployment,) = _docs(K8S / "deployment-api.yaml")
    storage_path = Path(configmap["data"]["PROCEDURAL_MEMORY_STORAGE_PATH"])
    mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    writable_mounts = [
        Path(m["mountPath"]) for m in mounts if not m.get("readOnly", False)
    ]
    assert any(storage_path.is_relative_to(mount) for mount in writable_mounts), (
        storage_path,
        writable_mounts,
    )


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl not installed")
def test_kustomization_builds() -> None:
    result = subprocess.run(
        ["kubectl", "kustomize", str(K8S)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    rendered = list(yaml.safe_load_all(result.stdout))
    config = next(d for d in rendered if d and d["kind"] == "ConfigMap")
    assert config["metadata"]["namespace"] == "research-platform"
    assert config["data"]["ENVIRONMENT"] == "production"


def test_languagetool_k8s_manifests_contract() -> None:
    """LanguageTool is non-root, digest-pinned, and network-isolated to research-api."""
    (deployment,) = _docs(K8S / "deployment-languagetool.yaml")
    assert deployment["metadata"]["name"] == "languagetool"
    pod_spec = deployment["spec"]["template"]["spec"]
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert pod_spec["automountServiceAccountToken"] is False

    (container,) = pod_spec["containers"]
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["capabilities"] == {"drop": ["ALL"]}
    tmp_mount = next(m for m in container["volumeMounts"] if m["mountPath"] == "/tmp")
    tmp_vol = next(v for v in pod_spec["volumes"] if v["name"] == tmp_mount["name"])
    assert "emptyDir" in tmp_vol
    assert container["resources"]["requests"] == {"cpu": "250m", "memory": "768Mi"}
    assert container["resources"]["limits"] == {"cpu": "1", "memory": "1536Mi"}
    for probe_name in ("livenessProbe", "readinessProbe"):
        probe = container[probe_name]
        assert probe["httpGet"] == {"path": "/v2/languages", "port": 8010}
        assert probe["initialDelaySeconds"] == 60

    services = {d["metadata"]["name"]: d for d in _docs(K8S / "service.yaml")}
    assert "languagetool" in services
    assert services["languagetool"]["spec"]["selector"] == {"app": "languagetool"}
    assert services["languagetool"]["spec"]["ports"][0]["port"] == 8010
    assert services["languagetool"]["spec"]["ports"][0]["targetPort"] == 8010

    netpols = {d["metadata"]["name"]: d for d in _docs(K8S / "networkpolicy.yaml")}
    lt_netpol = netpols["languagetool-netpol"]["spec"]
    assert lt_netpol["podSelector"] == {"matchLabels": {"app": "languagetool"}}
    assert lt_netpol["policyTypes"] == ["Ingress", "Egress"]
    assert lt_netpol["egress"] == []
    assert lt_netpol["ingress"] == [
        {
            "from": [{"podSelector": {"matchLabels": {"app": "research-api"}}}],
            "ports": [{"protocol": "TCP", "port": 8010}],
        }
    ]

    api_egress = netpols["research-platform-netpol"]["spec"]["egress"]
    assert any(
        rule.get("to") == [{"podSelector": {"matchLabels": {"app": "languagetool"}}}]
        and rule.get("ports") == [{"protocol": "TCP", "port": 8010}]
        for rule in api_egress
    )

    (configmap,) = _docs(K8S / "configmap.yaml")
    assert configmap["data"]["GRAMMAR_CHECK_URL"] == "http://languagetool:8010"

    kustomization = yaml.safe_load((K8S / "kustomization.yaml").read_text())
    assert "deployment-languagetool.yaml" in kustomization["resources"]
    lt_image = next(
        img for img in kustomization["images"] if img["name"] == "erikvl87/languagetool"
    )
    assert lt_image["digest"].startswith("sha256:")
    assert lt_image["digest"] != "sha256:" + "0" * 64


@pytest.mark.asyncio
async def test_k8s_api_secret_wires_replay_hmac_keys_through_secret_key_rotation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Kubernetes ExternalSecret + Deployment must inject replay HMAC keys so pinning survives SECRET_KEY rotation."""

    import base64
    import json
    import uuid
    from datetime import UTC, datetime, timedelta

    from pydantic import BaseModel
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

    import src.core.config as config_mod
    from src.agents.tools.durable_audit import SessionToolAuditStore
    from src.core.config import Settings
    from src.core.contracts.capabilities import CapabilityGrant, SensitivityClass
    from src.core.contracts.trust import TrustClassification
    from src.core.tools import (
        NullEventPublisher,
        NullSecretProvider,
        ToolBoundary,
        ToolCallContext,
        ToolSpec,
    )
    from src.models.db.base import Base
    from src.repositories.capability_repository import CapabilityRepository
    from tests.integration.wave4_helpers import seed_run_task_attempt

    class _QueryInput(BaseModel):
        query: str

    class _QueryOutput(BaseModel):
        echoed: str

    (deployment,) = _docs(K8S / "deployment-api.yaml")
    (configmap,) = _docs(K8S / "configmap.yaml")
    (app_external,) = [
        d
        for d in _docs(K8S / "external-secrets.yaml")
        if d["metadata"]["name"] == "research-platform-secrets"
    ]

    api_container = deployment["spec"]["template"]["spec"]["containers"][0]
    secret_refs = [
        entry["secretRef"]["name"]
        for entry in api_container.get("envFrom", [])
        if "secretRef" in entry
    ]
    assert app_external["spec"]["target"]["name"] == "research-platform-secrets"
    assert "research-platform-secrets" in secret_refs

    remote_by_key = {
        item["secretKey"]: item["remoteRef"]["key"]
        for item in app_external["spec"]["data"]
    }
    assert (
        remote_by_key["TOOL_BOUNDARY_REPLAY_HMAC_KEY"]
        == "research-platform/tool-boundary-replay-hmac-key"
    )
    assert (
        remote_by_key["TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS"]
        == "research-platform/tool-boundary-replay-hmac-previous-keys"
    )

    def _project_k8s_env(secret_values: dict[str, str]) -> dict[str, str]:
        projected = dict(configmap["data"])
        for secret_key in remote_by_key:
            if secret_key in secret_values:
                projected[secret_key] = secret_values[secret_key]
        return projected

    secret_v1 = "k" * 31 + " "
    secret_v2 = "m" * 32
    prior_v0 = "z" * 32
    base_secrets = {
        "GEMINI_API_KEY": "",
        "DATABASE_URL": "postgresql+asyncpg://cerebro_app:securepass@postgres:5432/research_db",
        "REDIS_URL": "redis://:redispass@redis:6379/0",
        "MEMORY_ENCRYPTION_KEY": base64.urlsafe_b64encode(b"0" * 32).decode("ascii"),
    }

    # Empty projected replay secret keys must boot Settings cleanly without SettingsError.
    empty_env = _project_k8s_env(
        {
            **base_secrets,
            "SECRET_KEY": secret_v1,
            "TOOL_BOUNDARY_REPLAY_HMAC_KEY": "",
            "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS": "",
        }
    )
    with monkeypatch.context() as mp:
        mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
        mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
        for key, value in empty_env.items():
            mp.setenv(key, value)
        loaded_empty = Settings(_env_file=None)
        assert loaded_empty.TOOL_BOUNDARY_REPLAY_HMAC_KEY is None
        assert loaded_empty.TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS == []

    pre_env = _project_k8s_env(
        {
            **base_secrets,
            "SECRET_KEY": secret_v1,
            "TOOL_BOUNDARY_REPLAY_HMAC_KEY": secret_v1,
            "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS": json.dumps([prior_v0]),
        }
    )
    post_env = _project_k8s_env(
        {
            **base_secrets,
            "SECRET_KEY": secret_v2,
            "TOOL_BOUNDARY_REPLAY_HMAC_KEY": secret_v1,
            "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS": json.dumps([prior_v0]),
        }
    )

    now = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC)
    org_id = uuid.UUID("00000000-0000-0000-0000-000000000982")
    run_id = "run-k8s-rot"
    task_id = "task-k8s-rot"
    attempt_id = "att-k8s-rot"
    grant = CapabilityGrant(
        grant_id="grant-k8s-rot",
        run_id=run_id,
        task_id=task_id,
        capability_scope="scope-k8s",
        tool_name="echo",
        tool_versions=("1.0.0",),
        sensitivity=SensitivityClass.READ_ONLY,
        max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        requires_approval=False,
        expires_at=now + timedelta(hours=1),
        issued_at=now,
    )
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'k8s_replay.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        session_factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )
        async with session_factory() as session:
            await seed_run_task_attempt(
                session,
                organization_id=org_id,
                run_id=run_id,
                task_id=task_id,
                attempt_id=attempt_id,
            )
            await CapabilityRepository(session).create_grant(
                grant, organization_id=org_id
            )
            await session.commit()

        runs: list[str] = []

        async def _handler(args: _QueryInput, _ctx: ToolCallContext) -> dict[str, str]:
            runs.append(args.query)
            return {"echoed": args.query}

        def _make_boundary() -> ToolBoundary:
            boundary = ToolBoundary(
                secret_provider=NullSecretProvider(),
                audit_store=SessionToolAuditStore(session_factory, clock=lambda: now),
                event_publisher=NullEventPublisher(),
                clock=lambda: now,
            )
            boundary.register(
                ToolSpec(
                    name="echo",
                    version="1.0.0",
                    sensitivity=SensitivityClass.READ_ONLY,
                    input_model=_QueryInput,
                    output_model=_QueryOutput,
                    timeout_seconds=5.0,
                    handler=_handler,
                )
            )
            return boundary

        invoke_args = {
            "tool_name": "echo",
            "capability_scope": "scope-k8s",
            "arguments": {"query": "doi:sk-k8sA11111"},
            "input_trust": TrustClassification.USER_SUPPLIED,
            "run_id": run_id,
            "task_id": task_id,
            "attempt_id": attempt_id,
            "organization_id": str(org_id),
            "worker_scope": "w-k8s",
            "grants": [grant],
        }

        with monkeypatch.context() as mp:
            mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
            mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
            for key, value in pre_env.items():
                mp.setenv(key, value)
            cfg_pre = Settings(_env_file=None)
            mp.setattr(config_mod, "settings", cfg_pre)
            first = await _make_boundary().invoke(**invoke_args)

        with monkeypatch.context() as mp:
            mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
            mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
            for key, value in post_env.items():
                mp.setenv(key, value)
            cfg_post = Settings(_env_file=None)
            assert secret_v2 == cfg_post.SECRET_KEY
            assert secret_v1 == cfg_post.TOOL_BOUNDARY_REPLAY_HMAC_KEY
            assert [prior_v0] == cfg_post.TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS
            mp.setattr(config_mod, "settings", cfg_post)
            second = await _make_boundary().invoke(**invoke_args)

        assert first.succeeded and second.succeeded
        assert runs == ["doi:sk-k8sA11111"]
        assert (
            second.invocation.tool_invocation_id == first.invocation.tool_invocation_id
        )
    finally:
        await engine.dispose()


def _cd_workflow() -> dict:
    return yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8")
    )


def _expand_step_run(run_text: str) -> str:
    """Expand checked-in scripts/cd_*.py invoked by a workflow step run block."""
    parts = [run_text]
    for match in re.finditer(r"scripts/(cd_[a-z0-9_]+\.py)", run_text):
        script_path = REPO_ROOT / "scripts" / match.group(1)
        assert script_path.is_file(), f"Referenced CD script missing: {script_path}"
        parts.append(script_path.read_text(encoding="utf-8"))
    return "\n".join(parts)


def _job_run_scripts(cd: dict, job_name: str) -> str:
    return "\n".join(
        _expand_step_run(step.get("run", ""))
        for step in cd["jobs"][job_name]["steps"]
        if "run" in step
    )


def test_external_secret_remote_ref_paths_documented_and_gated_before_rollout() -> None:
    """Both replay HMAC ExternalSecret remoteRef paths must be exact, documented, and reconciled before rollout."""
    (app_external,) = [
        d
        for d in _docs(K8S / "external-secrets.yaml")
        if d["metadata"]["name"] == "research-platform-secrets"
    ]
    remote_by_key = {
        item["secretKey"]: item["remoteRef"]["key"]
        for item in app_external["spec"]["data"]
    }
    expected_paths = {
        "TOOL_BOUNDARY_REPLAY_HMAC_KEY": "research-platform/tool-boundary-replay-hmac-key",
        "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS": (
            "research-platform/tool-boundary-replay-hmac-previous-keys"
        ),
    }
    for secret_key, expected_remote_path in expected_paths.items():
        assert remote_by_key[secret_key] == expected_remote_path

    guide = (REPO_ROOT / "docs" / "deployment-monitoring-guide.md").read_text(
        encoding="utf-8"
    )
    for secret_key, expected_remote_path in expected_paths.items():
        assert secret_key in guide
        assert expected_remote_path in guide
    assert "externalsecret/research-platform-secrets" in guide
    assert "force-sync" in guide
    assert "refreshTime" in guide
    assert ".data.TOOL_BOUNDARY_REPLAY_HMAC_KEY" not in guide

    cd = _cd_workflow()
    for job_name, deploy_step_prefix in (
        ("deploy-staging", "Deploy to staging"),
        ("deploy-production", "Deploy new version"),
    ):
        deploy_step = next(
            step
            for step in cd["jobs"][job_name]["steps"]
            if step.get("name") == deploy_step_prefix
        )
        assert "scripts/cd_deploy.py" in deploy_step["run"], (
            f"{job_name} deploy step must invoke checked-in scripts/cd_deploy.py"
        )
        script = _expand_step_run(deploy_step["run"])
        ns_apply_idx = script.find('d.get("kind") == "Namespace"')
        es_apply_idx = script.find('d.get("kind") == "ExternalSecret"')
        refresh_idx = script.find("force-sync=")
        key_check_idx = script.find("TOOL_BOUNDARY_REPLAY_HMAC_KEY")
        prev_check_idx = script.find("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS")
        rollout_idx = script.find('"deployment/research-api"')
        assert ns_apply_idx != -1 and es_apply_idx != -1, (
            f"{job_name} must apply Namespace before ExternalSecret"
        )
        assert ns_apply_idx < es_apply_idx
        assert refresh_idx != -1, (
            f"{job_name} must force ExternalSecret refresh and verify newer sync"
        )
        assert key_check_idx != -1 and prev_check_idx != -1, (
            f"{job_name} must verify both replay HMAC keys in materialized Secret"
        )
        assert rollout_idx != -1
        assert es_apply_idx < refresh_idx < rollout_idx
        assert key_check_idx < rollout_idx
        assert prev_check_idx < rollout_idx
        # ExternalSecret fresh sync must happen BEFORE applying the full workload manifest.
        run_deploy_idx = script.find("def run_deploy(")
        assert run_deploy_idx != -1
        run_deploy_body = script[run_deploy_idx:]
        ns_call_idx = run_deploy_body.find("_apply_namespace(")
        es_call_idx = run_deploy_body.find("_apply_and_force_sync_external_secrets(")
        wait_es_idx = run_deploy_body.find("_wait_for_fresh_external_secret_sync(")
        pre_mig_idx = run_deploy_body.find('recheck_phase="pre-migration"')
        mig_job_idx = run_deploy_body.find("_run_migration_job(")
        post_mig_idx = run_deploy_body.find('recheck_phase="post-migration"')
        apply_all_idx = run_deploy_body.find(
            "_apply_remaining_manifests_and_wait_rollout("
        )
        assert (
            -1
            < ns_call_idx
            < es_call_idx
            < wait_es_idx
            < pre_mig_idx
            < mig_job_idx
            < post_mig_idx
            < apply_all_idx
        ), f"{job_name} deploy pipeline ordering violated in scripts/cd_deploy.py"


def test_production_deployment_and_rollback_require_non_overlapping_drained_cutover() -> (
    None
):
    """Initial origin/main->N13 upgrade and rollback must enforce non-overlap and fail-closed drain/fence gate."""
    (deployment,) = _docs(K8S / "deployment-api.yaml")
    assert deployment["spec"].get("strategy") == {"type": "Recreate"}, (
        "deployment-api.yaml must set strategy.type=Recreate so old and new pods never overlap"
    )

    cd = _cd_workflow()
    # PyYAML 1.1 loads bare `on:` as boolean True.
    triggers = cd.get("on", cd.get(True))
    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
    assert "confirm_drained_cutover" in dispatch_inputs
    assert dispatch_inputs["confirm_drained_cutover"]["type"] == "boolean"
    assert dispatch_inputs["confirm_drained_cutover"]["default"] is False

    prod_steps = cd["jobs"]["deploy-production"]["steps"]
    prod_script = _job_run_scripts(cd, "deploy-production")
    assert "rolls pods gradually" not in prod_script
    assert "CONFIRM_DRAINED_CUTOVER" in prod_script
    assert any(
        "confirm_drained_cutover" in str(step.get("env", {})) for step in prod_steps
    ), (
        "deploy-production must wire workflow_dispatch confirm_drained_cutover into the gate"
    )

    # Must fail closed if existing deployment replicas != 0, HPA exists, or any research-api pod is still present.
    gate_idx = prod_script.find("CONFIRM_DRAINED_CUTOVER")
    pods_check_idx = prod_script.find(
        '"pods", "-n", target_ns, "-l", "app=research-api"'
    )
    recheck_idx = prod_script.find('recheck_phase="post-migration"')
    recreate_check_idx = prod_script.find("Recreate")
    apply_all_idx = prod_script.rfind("_apply_remaining_manifests_and_wait_rollout(")
    assert gate_idx != -1 and pods_check_idx != -1 and recreate_check_idx != -1
    assert gate_idx < apply_all_idx
    assert pods_check_idx < recheck_idx < apply_all_idx
    assert recreate_check_idx < apply_all_idx

    # Rollback must NEVER run automatic `kubectl rollout undo`; it must halt at 0 replicas fail-closed
    # and only trigger when deploy-production actually applied the Deployment and did not verify health.
    rollback_job = cd["jobs"]["rollback"]
    assert "deployment_applied == 'true'" in str(rollback_job["if"])
    assert "health_verified != 'true'" in str(rollback_job["if"])
    assert "deployment_applied=true" in prod_script
    assert "--emit-deployment-applied" in prod_script
    rollback_script = _job_run_scripts(cd, "rollback")
    assert "rollout undo" not in rollback_script
    assert (
        '"scale", "deployment/research-api", "-n", "production", "--replicas=0"'
        in rollback_script
    )
    assert "hpa/research-api-hpa" in rollback_script
    assert (
        '"wait", "--for=delete", "pod", "-l", "app=research-api", "-n", "production"'
        in rollback_script
    )

    guide = (REPO_ROOT / "docs" / "deployment-monitoring-guide.md").read_text(
        encoding="utf-8"
    )
    assert "Recreate" in guide
    assert "confirm_drained_cutover" in guide
    assert "agent_runs" in guide
    assert "agent_task_attempts" in guide
    assert "agent_tool_invocations" in guide
    assert "replay_scope_tag" in guide
    assert (
        "not safe" in guide.lower()
        or "never safe" in guide.lower()
        or "unsafe" in guide.lower()
    )


def test_tool_boundary_reference_documents_explicit_key_replay_scope_tag_and_null_tag_fail_closed() -> (
    None
):
    """Tool boundary reference must accurately describe replay_scope_tag for explicit keys and historical NULL-tag rules."""
    doc = (
        REPO_ROOT / "docs" / "reference" / "09-tool-boundary-and-evidence.md"
    ).read_text(encoding="utf-8")
    assert (
        "A caller-supplied `idempotency_key` bypasses derivation and carries no scope."
        not in doc
    )
    assert "The scope is persisted only through the idempotency key digest" not in doc
    assert "replay_scope_tag" in doc
    assert "NULL" in doc
    assert (
        "legacy_derived_idempotency_key" in doc or "legacy derived key" in doc.lower()
    )
    assert "IdempotencyConflictError" in doc


def test_api_uses_skip_migrations_and_migrator_runs_in_isolated_job() -> None:
    """API pods must run as cerebro_app with SKIP_MIGRATIONS=1 while a single fenced Job runs migrations as cerebro_migrator."""
    (deployment,) = _docs(K8S / "deployment-api.yaml")
    api_container = deployment["spec"]["template"]["spec"]["containers"][0]
    api_env = {item["name"]: item.get("value") for item in api_container.get("env", [])}
    assert str(api_env.get("SKIP_MIGRATIONS")) == "1", (
        "Deployment/research-api must set SKIP_MIGRATIONS=1 because cerebro_app has no alembic_version privileges"
    )
    assert "MIGRATION_DATABASE_URL" not in api_env
    assert "ROLES_ADMIN_DATABASE_URL" not in api_env
    api_secret_refs = {
        entry["secretRef"]["name"]
        for entry in api_container.get("envFrom", [])
        if "secretRef" in entry
    }
    assert "research-platform-migration-secrets" not in api_secret_refs

    es_docs = {d["metadata"]["name"]: d for d in _docs(K8S / "external-secrets.yaml")}
    app_secret_keys = {
        item["secretKey"]
        for item in es_docs["research-platform-secrets"]["spec"]["data"]
    }
    assert "MIGRATION_DATABASE_URL" not in app_secret_keys
    assert "ROLES_ADMIN_DATABASE_URL" not in app_secret_keys

    assert "research-platform-migration-secrets" in es_docs
    mig_es = es_docs["research-platform-migration-secrets"]
    assert mig_es["spec"]["target"]["name"] == "research-platform-migration-secrets"
    mig_refs = {
        item["secretKey"]: item["remoteRef"]["key"] for item in mig_es["spec"]["data"]
    }
    assert mig_refs == {
        "MIGRATION_DATABASE_URL": "research-platform/migration-database-url"
    }

    job_path = K8S / "job-migrate.yaml"
    assert job_path.is_file(), (
        "k8s/job-migrate.yaml must define the fenced migration Job"
    )
    kustomization = yaml.safe_load(
        (K8S / "kustomization.yaml").read_text(encoding="utf-8")
    )
    assert "job-migrate.yaml" in kustomization["resources"]

    (job,) = _docs(job_path)
    assert job["apiVersion"] == "batch/v1"
    assert job["kind"] == "Job"
    assert job["metadata"]["name"] == "research-db-migrate"
    assert job["spec"]["parallelism"] == 1
    assert job["spec"]["completions"] == 1
    assert job["spec"]["backoffLimit"] == 0

    pod_meta = job["spec"]["template"]["metadata"]
    assert pod_meta["labels"]["app"] == "research-db-migrate"
    assert pod_meta["labels"]["app"] != "research-api"

    pod_spec = job["spec"]["template"]["spec"]
    assert pod_spec["restartPolicy"] == "Never"
    assert pod_spec["serviceAccountName"] == "research-platform-sa"
    assert pod_spec["automountServiceAccountToken"] is False
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}

    (mig_container,) = pod_spec["containers"]
    assert mig_container["image"] == "gcr.io/PROJECT_ID/research-platform-api"
    assert mig_container["command"] == ["alembic"]
    assert mig_container["args"] == ["upgrade", "head"]
    assert mig_container["securityContext"]["allowPrivilegeEscalation"] is False
    assert mig_container["securityContext"]["readOnlyRootFilesystem"] is True
    assert mig_container["securityContext"]["capabilities"] == {"drop": ["ALL"]}
    assert "requests" in mig_container["resources"]
    assert "limits" in mig_container["resources"]

    mig_secret_refs = {
        entry["secretRef"]["name"]
        for entry in mig_container.get("envFrom", [])
        if "secretRef" in entry
    }
    mig_env_secret_refs = {
        item["valueFrom"]["secretKeyRef"]["name"]
        for item in mig_container.get("env", [])
        if "valueFrom" in item and "secretKeyRef" in item["valueFrom"]
    }
    all_mig_secrets = mig_secret_refs | mig_env_secret_refs
    assert "research-platform-migration-secrets" in all_mig_secrets
    assert "research-platform-secrets" not in all_mig_secrets
    assert "research-platform-jwt-keys" not in all_mig_secrets

    netpols = {d["metadata"]["name"]: d for d in _docs(K8S / "networkpolicy.yaml")}
    assert "research-migrate-netpol" in netpols
    mig_netpol = netpols["research-migrate-netpol"]["spec"]
    assert mig_netpol["podSelector"] == {"matchLabels": {"app": "research-db-migrate"}}
    assert mig_netpol["policyTypes"] == ["Ingress", "Egress"]
    assert mig_netpol["ingress"] == []
    egress_ports = {
        (p["protocol"], p["port"])
        for rule in mig_netpol["egress"]
        for p in rule.get("ports", [])
    }
    assert egress_ports == {("TCP", 5432), ("UDP", 53)}


def test_external_secrets_declare_v1beta1_target_template_sync_token_annotation() -> (
    None
):
    """All four ESO v1beta1 ExternalSecrets must declare a target template sync-token annotation without overriding spec.data."""
    es_docs = {d["metadata"]["name"]: d for d in _docs(K8S / "external-secrets.yaml")}
    expected_names = {
        "research-platform-secrets",
        "research-platform-migration-secrets",
        "research-platform-jwt-keys",
        "research-platform-metrics-token",
    }
    assert set(es_docs) == expected_names
    for name, doc in es_docs.items():
        assert doc["apiVersion"] == "external-secrets.io/v1beta1"
        target = doc["spec"]["target"]
        assert target["name"] == name
        assert target["creationPolicy"] == "Owner"
        template = target.get("template")
        assert isinstance(template, dict), (
            f"ExternalSecret/{name} must declare spec.target.template for controller-supported target Secret sync proof"
        )
        assert "data" not in template, (
            f"ExternalSecret/{name} spec.target.template must not override spec.data keys"
        )
        annotations = (template.get("metadata") or {}).get("annotations") or {}
        sync_token = annotations.get("cerebro.research-platform.io/sync-token")
        assert isinstance(sync_token, str) and sync_token.strip(), (
            f"ExternalSecret/{name} must declare spec.target.template.metadata.annotations['cerebro.research-platform.io/sync-token']"
        )


def test_k8s_workloads_source_database_and_redis_urls_with_provable_secret_precedence() -> (
    None
):
    """Checked-in Deployment/research-api and Job/research-db-migrate must provably source DB/Redis URLs from their expected Secrets."""
    import importlib.util
    import sys

    gate_path = REPO_ROOT / "scripts" / "cd_cutover_gate.py"
    spec = importlib.util.spec_from_file_location("cd_cutover_gate_contract", gate_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cd_cutover_gate_contract"] = mod
    try:
        spec.loader.exec_module(mod)
        (deployment,) = _docs(K8S / "deployment-api.yaml")
        (job,) = _docs(K8S / "job-migrate.yaml")

        mod.verify_workload_env_sources(
            "research-platform",
            "Deployment/research-api",
            deployment["spec"]["template"]["spec"],
            mod.EnvSourcePolicy(
                expected_ref_name="research-platform-secrets",
                primary_container_name="api",
                required_vars=("DATABASE_URL", "REDIS_URL"),
                forbidden_env_vars=(
                    "MIGRATION_DATABASE_URL",
                    "ROLES_ADMIN_DATABASE_URL",
                ),
                disallow_unverified_vars=("DATABASE_URL", "REDIS_URL"),
                verified_secret_keys=frozenset({"DATABASE_URL", "REDIS_URL"}),
                live_secret_keys=frozenset({"DATABASE_URL", "REDIS_URL"}),
            ),
        )
        mod.verify_workload_env_sources(
            "research-platform",
            "Job/research-db-migrate",
            job["spec"]["template"]["spec"],
            mod.EnvSourcePolicy(
                expected_ref_name="research-platform-migration-secrets",
                primary_container_name="migrate",
                required_vars=("MIGRATION_DATABASE_URL",),
                forbidden_env_vars=(
                    "DATABASE_URL",
                    "REDIS_URL",
                    "ROLES_ADMIN_DATABASE_URL",
                ),
                disallow_unverified_vars=(
                    "MIGRATION_DATABASE_URL",
                    "DATABASE_URL",
                    "REDIS_URL",
                    "ROLES_ADMIN_DATABASE_URL",
                ),
                verified_secret_keys=frozenset({"MIGRATION_DATABASE_URL"}),
                live_secret_keys=frozenset({"MIGRATION_DATABASE_URL"}),
            ),
        )
    finally:
        sys.modules.pop("cd_cutover_gate_contract", None)
