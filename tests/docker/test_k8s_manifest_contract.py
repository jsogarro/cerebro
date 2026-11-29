"""The Kubernetes manifests must be able to run the current app."""

from __future__ import annotations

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
