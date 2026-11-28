"""Contracts for the default local five-service Compose stack.

These tests deliberately inspect the repository entrypoints that developers
run. A rendered service list alone is not enough: a container can be declared,
exit successfully without serving anything, or prevent nginx from loading its
configuration before a request reaches it.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"
ENTRYPOINT_PATH = REPO_ROOT / "docker" / "entrypoint.sh"
NGINX_PATH = REPO_ROOT / "docker" / "nginx" / "nginx.conf"

# The two one-shots hold the admin and schema-owner credentials so the API does not.
ONE_SHOT_SERVICES = {"db-roles", "migrate"}
EXPECTED_DEFAULT_SERVICES = {
    "postgres",
    "redis",
    "qdrant",
    "api",
    "web",
    "nginx",
} | ONE_SHOT_SERVICES


def _compose_services() -> dict[str, dict]:
    compose = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    return compose["services"]


def _default_services() -> dict[str, dict]:
    return {
        name: service
        for name, service in _compose_services().items()
        if not service.get("profiles")
    }


def _command_text(command: object) -> str:
    if isinstance(command, list):
        return " ".join(str(part) for part in command)
    return str(command)


def _nginx_upstream_targets() -> dict[str, list[tuple[str, int]]]:
    upstream_block = re.compile(r"upstream\s+(\w+)\s*\{(.*?)\}", re.DOTALL)
    upstream_server = re.compile(r"^\s*server\s+([A-Za-z0-9_.-]+):(\d+)", re.MULTILINE)
    content = NGINX_PATH.read_text(encoding="utf-8")
    return {
        name: [(host, int(port)) for host, port in upstream_server.findall(body)]
        for name, body in upstream_block.findall(content)
    }


def test_default_topology_is_the_stack_and_its_two_one_shots() -> None:
    """The default profile must be the complete local application stack."""

    assert set(_default_services()) == EXPECTED_DEFAULT_SERVICES


def test_the_api_holds_no_admin_or_schema_owner_credential() -> None:
    for path in (COMPOSE_PATH, REPO_ROOT / "docker-compose.production.yml"):
        compose = yaml.safe_load(path.read_text(encoding="utf-8"))
        api = compose["services"]["api"]
        environment = "\n".join(api["environment"])

        assert "SKIP_MIGRATIONS=1" in environment, path.name
        assert "ROLES_ADMIN_DATABASE_URL" not in environment, path.name
        assert "MIGRATION_DATABASE_URL" not in environment, path.name
        assert "cerebro_migrator" not in environment, path.name
        assert "migrate" in api["depends_on"], path.name
        for one_shot in ONE_SHOT_SERVICES:
            assert compose["services"][one_shot]["restart"] == "no", path.name


def test_compose_resources_are_project_scoped_for_parallel_checkouts() -> None:
    """Separate worktrees must not collide with another Compose project."""

    compose = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))

    for service_name, service in compose["services"].items():
        assert "container_name" not in service, (
            f"{service_name} fixes container_name and can collide with another "
            "Cerebro checkout"
        )

    assert "name" not in compose["networks"]["research-network"]
    for volume in compose["volumes"].values():
        assert "name" not in (volume or {})


def test_default_services_have_real_process_or_endpoint_healthchecks() -> None:
    """Every default service must prove the process it claims to represent."""

    services = _default_services()
    expected_checks = {
        "postgres": ("pg_isready", "research_db"),
        "redis": ("redis-cli", "ping"),
        "qdrant": ("/readyz", "6333"),
        "api": ("curl", "http://localhost:8000/ready"),
        "web": ("wget", "http://127.0.0.1:8080/"),
        "nginx": ("wget", "http://localhost/health"),
    }

    for service_name, expected_fragments in expected_checks.items():
        healthcheck = services[service_name].get("healthcheck")
        assert healthcheck, f"{service_name} has no healthcheck"
        check_text = _command_text(healthcheck["test"])
        assert check_text != "exit 0", f"{service_name} has a fake healthcheck"
        for fragment in expected_fragments:
            assert fragment in check_text, (
                f"{service_name} healthcheck {check_text!r} does not prove {fragment!r}"
            )


def test_production_api_healthcheck_targets_readiness() -> None:
    compose = yaml.safe_load(
        (REPO_ROOT / "docker-compose.production.yml").read_text(encoding="utf-8")
    )
    check = _command_text(compose["services"]["api"]["healthcheck"]["test"])
    assert "http://localhost:8000/ready" in check


def test_qdrant_binds_loopback_only_in_compose() -> None:
    ports = _compose_services()["qdrant"]["ports"]
    assert ports
    assert all(str(binding).startswith("127.0.0.1:") for binding in ports), ports


def test_nginx_proxies_health_and_ready_to_the_api() -> None:
    """The CLI talks to nginx; a static or SPA-fallback answer hides API state."""

    content = NGINX_PATH.read_text(encoding="utf-8")
    for path in ("/health", "/ready"):
        block = re.search(rf"location\s+=?\s*{path}\s*\{{(.*?)\}}", content, re.DOTALL)
        assert block, f"nginx has no {path} location"
        assert "proxy_pass http://research_api" in block.group(1)
        assert "return" not in block.group(1)


def test_api_uses_the_migration_entrypoint_and_explicit_uvicorn_command() -> None:
    """The API container must run migrations before its real ASGI process."""

    api = _compose_services()["api"]

    assert api["entrypoint"] == ["/entrypoint.sh"]
    assert api["command"] == [
        "uvicorn",
        "src.api.main:app",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]


def test_api_publishes_port_on_loopback_only() -> None:
    """Local Compose must bind the API (and /mcp) to loopback, not 0.0.0.0."""

    api = _compose_services()["api"]
    ports = api.get("ports") or []

    assert ports, "api service must publish a host port"
    for entry in ports:
        if isinstance(entry, dict):
            assert entry.get("host_ip") == "127.0.0.1"
        else:
            assert str(entry).startswith("127.0.0.1:"), (
                f"api port mapping {entry!r} must bind to 127.0.0.1"
            )


def test_development_image_installs_the_mcp_extra_at_build_time() -> None:
    """The development image supplies MCP dependencies before container start."""

    dockerfile = DOCKERFILE_PATH.read_text(encoding="utf-8")

    assert "RUN scripts/install-locked.sh --extra dev --extra mcp" in dockerfile


def test_nginx_does_not_expose_mcp_or_define_an_mcp_upstream() -> None:
    """nginx must not provide a public MCP route or upstream."""

    targets = _nginx_upstream_targets()
    expected_targets = {
        ("api", 8000),
        ("web", 8080),
    }
    actual_targets = {
        target for upstream_targets in targets.values() for target in upstream_targets
    }

    assert actual_targets == expected_targets
    assert "temporal-ui" not in NGINX_PATH.read_text(encoding="utf-8")

    nginx = NGINX_PATH.read_text(encoding="utf-8")
    assert "mcp_server" not in targets
    assert not re.search(r"location\s+/mcp(?:/|\s|\{)", nginx)
    assert "proxy_pass http://mcp_server" not in nginx


def _run_entrypoint(
    tmp_path: Path, *, migration_exit_code: int = 0
) -> subprocess.CompletedProcess[str]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    events_path = tmp_path / "events"

    (fake_bin / "alembic").write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' migration >> '{events_path}'\n"
        f"exit {migration_exit_code}\n",
        encoding="utf-8",
    )
    (fake_bin / "server").write_text(
        f"#!/bin/sh\nprintf '%s\\n' server >> '{events_path}'\n",
        encoding="utf-8",
    )
    for executable in (fake_bin / "alembic", fake_bin / "server"):
        executable.chmod(0o755)

    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}{os.pathsep}{environment['PATH']}"
    return subprocess.run(
        ["sh", str(ENTRYPOINT_PATH), "server"],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


def test_migration_entrypoint_reports_failure_and_never_starts_application(
    tmp_path: Path,
) -> None:
    """A failed migration must retain its status and block application start."""

    result = _run_entrypoint(tmp_path, migration_exit_code=19)
    events = (tmp_path / "events").read_text(encoding="utf-8").splitlines()

    assert result.returncode == 19
    assert events == ["migration"]
    assert "Database migrations failed" in result.stderr


def test_migration_entrypoint_logs_completion_before_starting_application(
    tmp_path: Path,
) -> None:
    """Successful migrations must be observable before the exec handoff."""

    result = _run_entrypoint(tmp_path)
    events = (tmp_path / "events").read_text(encoding="utf-8").splitlines()

    assert result.returncode == 0
    assert events == ["migration", "server"]
    assert "Database migrations completed" in result.stdout
    assert "Starting application" in result.stdout


def test_languagetool_compose_service_contract() -> None:
    """LanguageTool is an opt-in digest-pinned internal sidecar with no host ports."""
    digest_re = re.compile(r"@sha256:[0-9a-f]{64}$")
    placeholder = "@sha256:" + "0" * 64

    for name in ("docker-compose.yml", "docker-compose.production.yml"):
        compose = yaml.safe_load((REPO_ROOT / name).read_text(encoding="utf-8"))
        services = compose["services"]
        assert "languagetool" in services, name
        lt = services["languagetool"]

        image = lt["image"]
        assert digest_re.search(image), f"{name}: {image!r} must be pinned by digest"
        assert not image.endswith(placeholder), f"{name}: placeholder digest forbidden"
        assert lt.get("profiles") == ["grammar"], name
        assert not lt.get("ports"), f"{name}: languagetool must publish no host ports"
        assert lt.get("networks") == ["grammar-net"], name

        lt_env = "\n".join(lt.get("environment") or [])
        assert "Java_Xms=256m" in lt_env, name
        assert "Java_Xmx=1g" in lt_env, name

        healthcheck = lt.get("healthcheck")
        assert healthcheck, name
        hc_text = _command_text(healthcheck["test"])
        assert "8010" in hc_text and "/v2/languages" in hc_text, name

        grammar_net = compose["networks"]["grammar-net"]
        assert grammar_net.get("internal") is True, name

        api = services["api"]
        assert "grammar-net" in api.get("networks", []), name
        api_env = "\n".join(api.get("environment") or [])
        assert "GRAMMAR_CHECK_URL=${GRAMMAR_CHECK_URL:-}" in api_env, name

    prod = yaml.safe_load(
        (REPO_ROOT / "docker-compose.production.yml").read_text(encoding="utf-8")
    )
    limits = prod["services"]["languagetool"]["deploy"]["resources"]["limits"]
    assert limits["memory"] == "1536M"
    assert str(limits["cpus"]) == "1.0"
