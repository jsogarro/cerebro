"""Deployment hardening invariants for Kubernetes and production Docker Compose."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
K8S_API_DEPLOYMENT = REPO_ROOT / "k8s" / "deployment-api.yaml"
PROD_COMPOSE = REPO_ROOT / "docker-compose.production.yml"

_K8S_SIZE_RE = re.compile(r"^[1-9]\d*(?:k|[MGTPE]|[KMGTPE]i)?$")
_COMPOSE_SIZE_OPT_RE = re.compile(r"^size=[1-9]\d*[kmgKMG]?$")


def _load_api_deployment() -> dict[str, Any]:
    docs = [
        doc
        for doc in yaml.safe_load_all(K8S_API_DEPLOYMENT.read_text(encoding="utf-8"))
        if doc
    ]
    return next(doc for doc in docs if doc.get("kind") == "Deployment")


def _load_prod_compose() -> dict[str, Any]:
    data = yaml.safe_load(PROD_COMPOSE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _api_pod_spec() -> dict[str, Any]:
    return _load_api_deployment()["spec"]["template"]["spec"]


def test_k8s_api_pod_security_context_is_hardened() -> None:
    sc = _api_pod_spec().get("securityContext") or {}

    assert sc.get("runAsNonRoot") is True
    assert (sc.get("seccompProfile") or {}).get("type") == "RuntimeDefault"


def test_k8s_api_container_security_context_is_hardened() -> None:
    pod_spec = _api_pod_spec()
    pod_sc = pod_spec.get("securityContext") or {}
    containers = pod_spec.get("containers") or []
    init_containers = pod_spec.get("initContainers") or []

    assert any(c.get("name") == "api" for c in containers)

    for container in [*init_containers, *containers]:
        name = container.get("name")
        sc = container.get("securityContext") or {}

        run_as_non_root = (
            sc["runAsNonRoot"]
            if sc.get("runAsNonRoot") is not None
            else pod_sc.get("runAsNonRoot")
        )
        assert run_as_non_root is True, f"{name}: effective runAsNonRoot must be True"

        run_as_user = (
            sc["runAsUser"]
            if sc.get("runAsUser") is not None
            else pod_sc.get("runAsUser")
        )
        if run_as_user is not None:
            assert type(run_as_user) is int and run_as_user > 0, (
                f"{name}: effective runAsUser must be non-zero, got {run_as_user!r}"
            )

        seccomp = (
            sc["seccompProfile"]
            if sc.get("seccompProfile") is not None
            else pod_sc.get("seccompProfile")
        )
        assert isinstance(seccomp, dict) and seccomp.get("type") == "RuntimeDefault", (
            f"{name}: effective seccompProfile.type must be RuntimeDefault, got {seccomp!r}"
        )

        assert sc.get("allowPrivilegeEscalation") is False, (
            f"{name}: allowPrivilegeEscalation must be False"
        )
        assert sc.get("privileged") in (None, False), (
            f"{name}: privileged must not be enabled"
        )
        assert sc.get("readOnlyRootFilesystem") is True, (
            f"{name}: readOnlyRootFilesystem must be True"
        )

        caps = sc.get("capabilities") or {}
        assert caps.get("drop") == ["ALL"], (
            f"{name}: capabilities.drop must be ['ALL'], got {caps.get('drop')!r}"
        )
        assert not caps.get("add"), (
            f"{name}: capabilities.add must be empty, got {caps.get('add')!r}"
        )


def test_k8s_api_emptydir_volumes_have_size_limits() -> None:
    pod_spec = _api_pod_spec()
    api = next(c for c in pod_spec["containers"] if c.get("name") == "api")
    volumes = pod_spec.get("volumes") or []
    volumes_by_name = {v["name"]: v for v in volumes}

    empty_dirs = [v for v in volumes if "emptyDir" in v]
    assert empty_dirs, "expected emptyDir volumes in api pod spec"

    for volume in empty_dirs:
        empty_dir = volume.get("emptyDir")
        assert isinstance(empty_dir, dict), (
            f"emptyDir volume {volume.get('name')!r} must be a mapping"
        )
        size_limit = empty_dir.get("sizeLimit")
        assert isinstance(size_limit, str) and _K8S_SIZE_RE.fullmatch(size_limit), (
            f"expected positive Kubernetes quantity for {volume.get('name')!r} "
            f"sizeLimit, got {size_limit!r}"
        )

    tmp_mount = next(
        m for m in api.get("volumeMounts", []) if m.get("mountPath") == "/tmp"
    )
    assert volumes_by_name[tmp_mount["name"]]["emptyDir"]["sizeLimit"] == "256Mi"
    assert volumes_by_name["procedural-memory"]["emptyDir"]["sizeLimit"] == "64Mi"


def test_prod_compose_api_has_pids_limit() -> None:
    # masr-router was removed when MASR moved in-process into api (#315).
    api = _load_prod_compose()["services"]["api"]
    pids_limit = api.get("pids_limit")

    assert type(pids_limit) is int and pids_limit == 256, (
        f"expected pids_limit == 256 on api, got {pids_limit!r}"
    )


def test_prod_compose_api_security_options_are_hardened() -> None:
    api = _load_prod_compose()["services"]["api"]

    assert api.get("security_opt") == ["no-new-privileges:true"]
    assert api.get("privileged") in (None, False)
    assert not api.get("cap_add")

    user = api.get("user")
    if user is not None:
        assert isinstance(user, (str, int)) and not isinstance(user, bool)
        uid = str(user).split(":", 1)[0].strip()
        assert (
            uid and uid.lower() != "root" and not (uid.isdigit() and int(uid) == 0)
        ), f"api must not run as root user, got {user!r}"


def test_prod_compose_api_has_readonly_root_and_sized_tmpfs() -> None:
    api = _load_prod_compose()["services"]["api"]

    assert api.get("read_only") is True

    tmpfs_entries = api.get("tmpfs") or []
    assert isinstance(tmpfs_entries, list) and tmpfs_entries

    tmp_entries: list[list[str]] = []
    for entry in tmpfs_entries:
        assert isinstance(entry, str), f"expected string tmpfs entry, got {entry!r}"
        mount_path, _, raw_opts = entry.partition(":")
        opts = [opt.strip() for opt in raw_opts.split(",") if opt.strip()]
        size_opts = [opt for opt in opts if opt.split("=", 1)[0].strip() == "size"]
        assert len(size_opts) == 1 and _COMPOSE_SIZE_OPT_RE.fullmatch(size_opts[0]), (
            f"tmpfs entry must declare exactly one positive size= option, got {entry!r}"
        )
        if mount_path == "/tmp":
            tmp_entries.append(opts)

    assert len(tmp_entries) == 1, (
        f"expected single /tmp tmpfs entry, got {len(tmp_entries)}"
    )
    tmp_opts = tmp_entries[0]
    size_opts = [opt for opt in tmp_opts if opt.split("=", 1)[0].strip() == "size"]
    mode_opts = [opt for opt in tmp_opts if opt.split("=", 1)[0].strip() == "mode"]
    assert size_opts == ["size=256m"], f"expected /tmp size=256m, got {size_opts!r}"
    assert mode_opts == ["mode=1777"], f"expected /tmp mode=1777, got {mode_opts!r}"


def test_prod_compose_has_no_mcp_server_service() -> None:
    services = _load_prod_compose()["services"]
    assert "mcp-server" not in services


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("256Mi", True),
        ("1Gi", True),
        ("500k", True),
        ("2G", True),
        ("100Ki", True),
        ("100K", False),
        ("0", False),
        ("256mi", False),
        ("-1", False),
        ("256Mi\n", False),
    ],
)
def test_k8s_size_regex(value: str, expected: bool) -> None:
    assert bool(_K8S_SIZE_RE.fullmatch(value)) is expected
