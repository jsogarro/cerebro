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


def _api_pod_and_container() -> tuple[dict[str, Any], dict[str, Any]]:
    pod_spec = _load_api_deployment()["spec"]["template"]["spec"]
    container = next(c for c in pod_spec["containers"] if c.get("name") == "api")
    return pod_spec, container


def test_k8s_api_pod_security_context_is_hardened() -> None:
    pod_spec, _ = _api_pod_and_container()
    sc = pod_spec.get("securityContext") or {}

    assert sc.get("runAsNonRoot") is True
    assert (sc.get("seccompProfile") or {}).get("type") == "RuntimeDefault"


def test_k8s_api_container_security_context_is_hardened() -> None:
    _, container = _api_pod_and_container()
    sc = container.get("securityContext") or {}

    assert sc.get("allowPrivilegeEscalation") is False
    assert sc.get("readOnlyRootFilesystem") is True
    assert "ALL" in ((sc.get("capabilities") or {}).get("drop") or [])


def test_k8s_api_tmp_emptydir_has_size_limit() -> None:
    pod_spec, container = _api_pod_and_container()
    tmp_mount = next(
        m for m in container.get("volumeMounts", []) if m.get("mountPath") == "/tmp"
    )
    tmp_volume = next(
        v for v in pod_spec.get("volumes", []) if v.get("name") == tmp_mount["name"]
    )
    empty_dir = tmp_volume.get("emptyDir")

    assert isinstance(empty_dir, dict)
    size_limit = empty_dir.get("sizeLimit")
    assert isinstance(size_limit, str) and _K8S_SIZE_RE.fullmatch(size_limit), (
        f"expected positive Kubernetes quantity for /tmp sizeLimit, got {size_limit!r}"
    )


def test_prod_compose_api_has_pids_limit_and_no_new_privileges() -> None:
    # masr-router was removed when MASR moved in-process into api (#315).
    api = _load_prod_compose()["services"]["api"]
    pids_limit = api.get("pids_limit")

    assert (
        isinstance(pids_limit, int)
        and not isinstance(pids_limit, bool)
        and pids_limit > 0
    ), f"expected positive integer pids_limit on api, got {pids_limit!r}"
    assert "no-new-privileges:true" in (api.get("security_opt") or [])


def test_prod_compose_api_has_readonly_root_and_sized_tmpfs() -> None:
    api = _load_prod_compose()["services"]["api"]

    assert api.get("read_only") is True

    tmpfs_entries = api.get("tmpfs") or []
    assert isinstance(tmpfs_entries, list)
    assert not any(
        isinstance(entry, str) and entry.split(":", 1)[0] == "/var/cache/nginx"
        for entry in tmpfs_entries
    ), f"unexpected /var/cache/nginx tmpfs on api: {tmpfs_entries!r}"

    tmp_entries = [
        entry
        for entry in tmpfs_entries
        if isinstance(entry, str) and entry.split(":", 1)[0] == "/tmp"
    ]
    assert len(tmp_entries) == 1, (
        f"expected single /tmp tmpfs entry, got {tmp_entries!r}"
    )
    _, _, raw_opts = tmp_entries[0].partition(":")
    opts = [opt.strip() for opt in raw_opts.split(",") if opt.strip()]
    assert any(_COMPOSE_SIZE_OPT_RE.fullmatch(opt) for opt in opts), (
        f"/tmp tmpfs must declare a positive size= option, got {tmp_entries[0]!r}"
    )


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
