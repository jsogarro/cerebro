"""Verify SQLite test client fixtures use unique per-run database paths."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url

from src.core import config as config_mod
from src.models.db import session as db_session_mod
from src.models.db.base import Base
from tests.conftest import async_client as async_client_fixture
from tests.test_e2e_research_flow import client as e2e_client_fixture

REPO_ROOT = Path(__file__).resolve().parents[1]
_CHILD_TIMEOUT_SECONDS = 50
_STRIPPED_ENV_KEYS = frozenset(
    {
        "CI",
        "CEREBRO_REQUIRED_LINUX_MODULES",
        "DATABASE_URL",
        "ENVIRONMENT",
        "PYTEST_ADDOPTS",
        "PYTEST_CURRENT_TEST",
        "SECRET_KEY",
    }
)

_PROBE_SCRIPT = """
import json
import os
import uuid
from pathlib import Path

import pytest
from sqlalchemy import text

from src.core import config as config_mod
from src.models.db import session as db_session_mod
from src.models.db.research_project import ResearchProject
from tests.test_e2e_research_flow import client  # noqa: F401

_SHARED_PROJECT_ID = uuid.UUID("00000000-0000-4000-8000-000000000001")
_SHARED_USER_ID = uuid.UUID("00000000-0000-4000-8000-000000000002")


async def _actual_sqlite_path() -> str:
    assert db_session_mod._engine is not None
    async with db_session_mod._engine.connect() as conn:
        rows = (await conn.execute(text("PRAGMA database_list"))).all()
    for row in rows:
        if row[1] == "main":
            return str(row[2])
    raise AssertionError(f"main SQLite database not found in {rows!r}")


async def _write_shared_pk_row() -> None:
    factory = db_session_mod.get_session_factory()
    async with factory() as session:
        session.add(
            ResearchProject(
                id=_SHARED_PROJECT_ID,
                user_id=_SHARED_USER_ID,
                title="isolation probe",
                query="isolation probe",
            )
        )
        await session.commit()


def _record(fixture_name: str, db_path: str, tmp_path: Path) -> None:
    out_file = Path(os.environ["PROBE_DB_OUT"])
    data = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    data[fixture_name] = {
        "db_path": db_path,
        "tmp_path": str(tmp_path),
        "database_url": os.environ.get("DATABASE_URL", ""),
        "settings_database_url": config_mod.settings.DATABASE_URL,
        "session_database_url": db_session_mod.get_database_url(),
    }
    out_file.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.asyncio
async def test_1_probe_async_client(async_client, tmp_path: Path):
    db_path = await _actual_sqlite_path()
    assert db_path and Path(db_path).exists(), f"Expected SQLite file at {db_path!r}"
    await _write_shared_pk_row()
    _record("async_client", db_path, tmp_path)


@pytest.mark.asyncio
async def test_2_probe_e2e_client(client, tmp_path: Path):
    db_path = await _actual_sqlite_path()
    assert db_path and Path(db_path).exists(), f"Expected SQLite file at {db_path!r}"
    await _write_shared_pk_row()
    _record("client", db_path, tmp_path)


def test_3_probe_teardown_restored_state():
    assert db_session_mod._engine is None
    assert db_session_mod._async_session_factory is None
    assert os.environ["DATABASE_URL"] == "sqlite+aiosqlite:///:memory:"
    assert config_mod.settings.DATABASE_URL == "sqlite+aiosqlite:///:memory:"
    assert db_session_mod.get_database_url() == "sqlite+aiosqlite:///:memory:"
"""


def _probe_env(out_file: Path) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _STRIPPED_ENV_KEYS and not key.startswith("PYTEST_XDIST_")
    }
    env["CEREBRO_DISABLE_DOTENV"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PROBE_DB_OUT"] = str(out_file)
    return env


def _run_fixture_probe(probe_file: Path, out_file: Path) -> dict[str, dict[str, str]]:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(REPO_ROOT / "pyproject.toml"),
            "--noconftest",
            "-p",
            "no:cacheprovider",
            "-p",
            "asyncio",
            "-p",
            "tests.conftest",
            "-o",
            "addopts=",
            "-q",
            str(probe_file),
        ],
        cwd=REPO_ROOT,
        env=_probe_env(out_file),
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_SECONDS,
        check=False,
    )
    assert result.returncode == 0, (
        f"Fixture probe failed (rc={result.returncode}):\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return json.loads(out_file.read_text(encoding="utf-8"))


async def _opened_sqlite_path() -> str:
    assert db_session_mod._engine is not None
    async with db_session_mod._engine.connect() as conn:
        rows = (await conn.execute(text("PRAGMA database_list"))).all()
    for row in rows:
        if row[1] == "main":
            return str(row[2])
    raise AssertionError(f"main SQLite database not found in {rows!r}")


def _raw_fixture_fn(fixture_name: str) -> Any:
    fixture_obj = (
        async_client_fixture if fixture_name == "async_client" else e2e_client_fixture
    )
    return fixture_obj.__wrapped__


def test_fixtures_use_unique_per_session_sqlite_paths(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    probe_dir = tmp_path_factory.mktemp("db_path_probe")
    probe_file = probe_dir / "test_db_path_probe.py"
    probe_file.write_text(_PROBE_SCRIPT, encoding="utf-8")

    with ThreadPoolExecutor(max_workers=2) as pool:
        future_one = pool.submit(
            _run_fixture_probe, probe_file, probe_dir / "run1.json"
        )
        future_two = pool.submit(
            _run_fixture_probe, probe_file, probe_dir / "run2.json"
        )
        run_one = future_one.result()
        run_two = future_two.result()

    shared_tmp_dirs = {
        Path(os.sep, "tmp").resolve(),
        Path(tempfile.gettempdir()).resolve(),
    }
    for fixture_name in ("async_client", "client"):
        entry_one = run_one[fixture_name]
        entry_two = run_two[fixture_name]
        path_one = entry_one["db_path"]
        path_two = entry_two["db_path"]

        assert path_one != path_two, (
            f"Two concurrent pytest sessions shared the same SQLite path for "
            f"{fixture_name}: {path_one!r}"
        )

        for entry in (entry_one, entry_two):
            resolved_db = Path(entry["db_path"]).resolve()
            resolved_tmp = Path(entry["tmp_path"]).resolve()

            assert resolved_db.parent not in shared_tmp_dirs, (
                f"{fixture_name} placed its database directly in a shared temp dir: "
                f"{entry['db_path']!r}"
            )
            assert resolved_db.is_relative_to(resolved_tmp), (
                f"{fixture_name} database {entry['db_path']!r} is outside pytest "
                f"tmp_path {resolved_tmp!r}"
            )
            assert (
                Path(str(make_url(entry["database_url"]).database)).resolve()
                == resolved_db
            )
            assert (
                Path(str(make_url(entry["settings_database_url"]).database)).resolve()
                == resolved_db
            )
            assert (
                Path(str(make_url(entry["session_database_url"]).database)).resolve()
                == resolved_db
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture_name", ["async_client", "client"])
async def test_fixtures_handle_url_special_chars_in_tmp_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fixture_name: str,
) -> None:
    special_tmp = tmp_path / "run?label%2Fprobe"
    special_tmp.mkdir()
    gen = _raw_fixture_fn(fixture_name)(monkeypatch=monkeypatch, tmp_path=special_tmp)
    try:
        await anext(gen)
        actual_path = await _opened_sqlite_path()
        resolved_actual = Path(actual_path).resolve()

        assert resolved_actual.is_relative_to(special_tmp.resolve()), (
            f"{fixture_name} opened {actual_path!r} outside {special_tmp!r}"
        )
        assert resolved_actual.exists()
        assert (
            Path(str(make_url(os.environ["DATABASE_URL"]).database)).resolve()
            == resolved_actual
        )
        assert (
            Path(str(make_url(config_mod.settings.DATABASE_URL).database)).resolve()
            == resolved_actual
        )
        assert (
            Path(str(make_url(db_session_mod.get_database_url()).database)).resolve()
            == resolved_actual
        )
    finally:
        await gen.aclose()

    assert db_session_mod._engine is None
    assert db_session_mod._async_session_factory is None


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture_name", ["async_client", "client"])
async def test_fixtures_close_db_when_schema_setup_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fixture_name: str,
) -> None:
    def _fail_create_all(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(Base.metadata, "create_all", _fail_create_all)
    gen = _raw_fixture_fn(fixture_name)(monkeypatch=monkeypatch, tmp_path=tmp_path)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            await anext(gen)

        assert db_session_mod._engine is None
        assert db_session_mod._async_session_factory is None
    finally:
        await gen.aclose()
        await db_session_mod.close_db()
