"""Contract tests for the development-only Docker Compose wrapper."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from src.core.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]
WRAPPER = REPO_ROOT / "scripts" / "compose.sh"


@pytest.fixture
def fake_compose_project(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
    project = tmp_path / "fake-project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    wrapper = scripts / "compose.sh"
    shutil.copy2(WRAPPER, wrapper)
    wrapper.chmod(0o755)

    fake_home = tmp_path / "fake-home"
    fake_home.mkdir()

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_docker = fake_bin / "docker"
    fake_docker.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -eu",
                'printf "%s\\0" "$@" > "$FAKE_DOCKER_ARGS_PATH"',
                'exit "${FAKE_DOCKER_EXIT_CODE:-0}"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)

    args_path = tmp_path / "docker-args"
    env = {
        "PATH": f"{fake_bin}{os.pathsep}{os.defpath}",
        "HOME": str(fake_home),
        "FAKE_DOCKER_ARGS_PATH": str(args_path),
        "FAKE_DOCKER_EXIT_CODE": "0",
    }
    return project, fake_home, args_path, env


def _run_wrapper(
    wrapper: Path, args_path: Path, env: dict[str, str], *arguments: str
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    result = subprocess.run(
        [str(wrapper), *arguments],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    raw_args = args_path.read_bytes() if args_path.exists() else b""
    docker_args = [value.decode("utf-8") for value in raw_args.split(b"\0") if value]
    return result, docker_args


def test_wrapper_passes_absolute_project_then_home_env_files(
    fake_compose_project: tuple[Path, Path, Path, dict[str, str]],
) -> None:
    project, fake_home, args_path, env = fake_compose_project
    (project / ".env").write_text("PROJECT_ONLY=fake-project-value\n")
    (fake_home / ".env").write_text("HOME_ONLY=fake-home-value\n")

    result, docker_args = _run_wrapper(
        project / "scripts" / "compose.sh",
        args_path,
        env,
        "up",
        "--detach",
    )

    assert result.returncode == 0
    assert docker_args == [
        "compose",
        "--project-directory",
        str(project),
        "--env-file",
        str(project / ".env"),
        "--env-file",
        str(fake_home / ".env"),
        "up",
        "--detach",
    ]


def test_wrapper_conditionally_omits_missing_env_files_and_preserves_arguments(
    fake_compose_project: tuple[Path, Path, Path, dict[str, str]],
) -> None:
    project, _, args_path, env = fake_compose_project

    result, docker_args = _run_wrapper(
        project / "scripts" / "compose.sh",
        args_path,
        env,
        "run",
        "--rm",
        "api",
        "argument with spaces",
    )

    assert result.returncode == 0
    assert docker_args == [
        "compose",
        "--project-directory",
        str(project),
        "run",
        "--rm",
        "api",
        "argument with spaces",
    ]


def test_wrapper_preserves_docker_exit_status(
    fake_compose_project: tuple[Path, Path, Path, dict[str, str]],
) -> None:
    project, _, args_path, env = fake_compose_project
    env["FAKE_DOCKER_EXIT_CODE"] = "37"

    result, docker_args = _run_wrapper(
        project / "scripts" / "compose.sh", args_path, env, "ps"
    )

    assert result.returncode == 37
    assert docker_args[-1] == "ps"


def test_wrapper_has_no_secret_file_execution_or_merge_logic() -> None:
    content = WRAPPER.read_text(encoding="utf-8")

    for forbidden in ("source ", "eval ", "set -x", "cp ", "mount ", "mktemp "):
        assert forbidden not in content


def test_default_rendered_api_environment_constructs_primary_settings() -> None:
    """The synthetic credential-free Compose defaults must boot Settings."""

    render_environment = os.environ.copy()
    for name in (
        "SECRET_KEY",
        "JWT_SECRET_KEY",
        "GEMINI_API_KEY",
        "ADAPTIVE_ROUTING_ENABLED",
        "MEMORY_INFORMED_ROUTING_ENABLED",
    ):
        render_environment.pop(name, None)
    render_environment["CEREBRO_DISABLE_DOTENV"] = "true"

    try:
        result = subprocess.run(
            [
                "docker",
                "compose",
                "--env-file",
                "/dev/null",
                "-f",
                str(REPO_ROOT / "docker-compose.yml"),
                "config",
            ],
            cwd=REPO_ROOT,
            env=render_environment,
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        pytest.skip("Docker Compose is unavailable")

    assert result.returncode == 0, result.stderr
    rendered = yaml.safe_load(result.stdout)
    api_environment = rendered["services"]["api"]["environment"]

    loaded = Settings(_env_file=None, **api_environment)

    assert "JWT_SECRET_KEY" not in api_environment
    assert loaded.ENVIRONMENT == "development"
    assert len(loaded.SECRET_KEY) >= 32
    assert loaded.GEMINI_API_KEY in (None, "")


def test_compose_contracts_do_not_advertise_ignored_jwt_secret() -> None:
    for compose_name in ("docker-compose.yml", "docker-compose.production.yml"):
        content = (REPO_ROOT / compose_name).read_text(encoding="utf-8")
        assert "JWT_SECRET_KEY" not in content


@pytest.mark.asyncio
async def test_production_compose_wires_replay_hmac_keys_through_secret_key_rotation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Production Compose must forward replay HMAC env vars so pinning survives SECRET_KEY rotation."""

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

    def _render_prod_api_env(overrides: dict[str, str]) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "HOME": os.environ.get("HOME", str(tmp_path)),
            "CEREBRO_DISABLE_DOTENV": "true",
            "CEREBRO_MIGRATOR_PASSWORD": "migrator-prod-pass",
            "CEREBRO_APP_PASSWORD": "app-prod-pass",
            "CEREBRO_MAINT_PASSWORD": "maint-prod-pass",
            "DB_PASSWORD": "db-prod-pass",
            "REDIS_PASSWORD": "redis-prod-pass",
            "MEMORY_ENCRYPTION_KEY": base64.urlsafe_b64encode(b"0" * 32).decode(
                "ascii"
            ),
            "CORS_ORIGINS": '["https://app.example.com"]',
            "GRAFANA_PASSWORD": "grafana-prod-pass",
            "JWT_PRIVATE_KEY_FILE": str(tmp_path / "jwt_private.pem"),
            "JWT_PUBLIC_KEY_FILE": str(tmp_path / "jwt_public.pem"),
            **overrides,
        }
        result = subprocess.run(
            [
                "docker",
                "compose",
                "--env-file",
                "/dev/null",
                "-f",
                str(REPO_ROOT / "docker-compose.production.yml"),
                "config",
            ],
            cwd=REPO_ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        rendered = yaml.safe_load(result.stdout)
        return {
            k: str(v) for k, v in rendered["services"]["api"]["environment"].items()
        }

    secret_v1 = "a" * 31 + " "
    secret_v2 = "b" * 32
    prior_v0 = "p" * 32

    # 1. Default render with replay vars unset must boot production Settings cleanly.
    unpinned_env = _render_prod_api_env({"SECRET_KEY": secret_v1})
    assert "TOOL_BOUNDARY_REPLAY_HMAC_KEY" in unpinned_env
    assert "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS" in unpinned_env
    with monkeypatch.context() as mp:
        mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
        mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
        for key, value in unpinned_env.items():
            mp.setenv(key, value)
        loaded_unpinned = Settings(_env_file=None)
        assert loaded_unpinned.ENVIRONMENT == "production"
        assert loaded_unpinned.TOOL_BOUNDARY_REPLAY_HMAC_KEY is None
        assert loaded_unpinned.TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS == []

    # 2. Pinned render across SECRET_KEY rotation must prevent double redacted dispatch.
    pre_rot_env = _render_prod_api_env(
        {
            "SECRET_KEY": secret_v1,
            "TOOL_BOUNDARY_REPLAY_HMAC_KEY": secret_v1,
            "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS": json.dumps([prior_v0]),
        }
    )
    post_rot_env = _render_prod_api_env(
        {
            "SECRET_KEY": secret_v2,
            "TOOL_BOUNDARY_REPLAY_HMAC_KEY": secret_v1,
            "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS": json.dumps([prior_v0]),
        }
    )
    assert pre_rot_env["TOOL_BOUNDARY_REPLAY_HMAC_KEY"] == secret_v1
    assert post_rot_env["TOOL_BOUNDARY_REPLAY_HMAC_KEY"] == secret_v1
    assert post_rot_env["TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS"] == json.dumps(
        [prior_v0]
    )

    now = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC)
    org_id = uuid.UUID("00000000-0000-0000-0000-000000000981")
    run_id = "run-compose-rot"
    task_id = "task-compose-rot"
    attempt_id = "att-compose-rot"
    grant = CapabilityGrant(
        grant_id="grant-compose-rot",
        run_id=run_id,
        task_id=task_id,
        capability_scope="scope-compose",
        tool_name="echo",
        tool_versions=("1.0.0",),
        sensitivity=SensitivityClass.READ_ONLY,
        max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        requires_approval=False,
        expires_at=now + timedelta(hours=1),
        issued_at=now,
    )
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'compose_replay.db'}"
    )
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
            "capability_scope": "scope-compose",
            "arguments": {"query": "doi:sk-composeA11111"},
            "input_trust": TrustClassification.USER_SUPPLIED,
            "run_id": run_id,
            "task_id": task_id,
            "attempt_id": attempt_id,
            "organization_id": str(org_id),
            "worker_scope": "w-compose",
            "grants": [grant],
        }

        with monkeypatch.context() as mp:
            mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
            mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
            for key, value in pre_rot_env.items():
                mp.setenv(key, value)
            cfg_pre = Settings(_env_file=None)
            mp.setattr(config_mod, "settings", cfg_pre)
            first = await _make_boundary().invoke(**invoke_args)

        with monkeypatch.context() as mp:
            mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
            mp.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
            for key, value in post_rot_env.items():
                mp.setenv(key, value)
            cfg_post = Settings(_env_file=None)
            assert secret_v2 == cfg_post.SECRET_KEY
            assert secret_v1 == cfg_post.TOOL_BOUNDARY_REPLAY_HMAC_KEY
            assert [prior_v0] == cfg_post.TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS
            mp.setattr(config_mod, "settings", cfg_post)
            second = await _make_boundary().invoke(**invoke_args)

        assert first.succeeded and second.succeeded
        assert runs == ["doi:sk-composeA11111"]
        assert (
            second.invocation.tool_invocation_id == first.invocation.tool_invocation_id
        )
    finally:
        await engine.dispose()
