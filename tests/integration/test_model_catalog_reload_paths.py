"""Integration tests for model-catalog reload propagation paths and control routes."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
import pytest_asyncio
import yaml  # type: ignore[import-untyped]
from fastapi import FastAPI
from structlog import get_logger

from src.ai_brain.config import model_config_manager
from src.ai_brain.config.integration_service import ConfigurationIntegrationService
from src.ai_brain.router.masr import MASRouter
from tests.e2e.stack_fixtures.control import build_dispatcher, maybe_build_control_app

_TARGET_MODEL = "deepseek-v3"
_LOGGER = get_logger()


@pytest_asyncio.fixture(autouse=True)
async def cleanup_database() -> AsyncIterator[None]:
    yield


@pytest_asyncio.fixture(autouse=True)
async def cleanup_redis() -> AsyncIterator[None]:
    yield


def _copy_catalog(tmp_path: Path) -> Path:
    dest = tmp_path / "models"
    shutil.copytree(model_config_manager.DEFAULT_MODEL_CONFIG_DIR, dest)
    return dest


def _double_model_rate(
    catalog_dir: Path, model_name: str = _TARGET_MODEL
) -> tuple[float, float]:
    dev_path = catalog_dir / "development.yaml"
    data = yaml.safe_load(dev_path.read_text(encoding="utf-8"))
    old_rate = float(data["models"][model_name]["cost_per_1k_tokens"])
    new_rate = round(old_rate * 2.0, 10)
    data["models"][model_name]["cost_per_1k_tokens"] = new_rate
    dev_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return old_rate, new_rate


async def _build_service(
    catalog_dir: Path,
) -> tuple[ConfigurationIntegrationService, MASRouter]:
    router = MASRouter(config={"enable_caching": True})
    service = ConfigurationIntegrationService(
        {
            "model_config_manager": {
                "config_dir": str(catalog_dir),
                "environment": "development",
                "enable_hot_reload": False,
            },
            "create_default_components": False,
        },
        masr_router=router,
    )
    await service.initialize()
    return service, router


async def test_listener_alone_propagates_a_reload_to_the_router(
    tmp_path: Path,
) -> None:
    catalog_dir = _copy_catalog(tmp_path)
    service, router = await _build_service(catalog_dir)
    try:
        assert service.model_config_manager is not None
        old_hash = router.get_catalog_snapshot().catalog_hash
        assert old_hash == service.model_config_manager.catalog_hash

        _, new_rate = _double_model_rate(catalog_dir)
        new_snapshot = await service.model_config_manager.reload_configuration()

        assert new_snapshot.catalog_hash != old_hash
        assert router.get_catalog_snapshot().catalog_hash == new_snapshot.catalog_hash
        assert (
            router.get_catalog_snapshot().models[_TARGET_MODEL].cost_per_1k_tokens
            == new_rate
        )
    finally:
        await service.close()
        await router.close()


async def test_fallback_alone_repairs_a_router_the_listener_missed(
    tmp_path: Path,
) -> None:
    catalog_dir = _copy_catalog(tmp_path)
    service, router = await _build_service(catalog_dir)
    try:
        assert service.model_config_manager is not None
        old_hash = router.get_catalog_snapshot().catalog_hash
        service.model_config_manager.remove_change_listener(
            service._on_configuration_change
        )

        _, new_rate = _double_model_rate(catalog_dir)
        new_snapshot = await service.reload_configuration()

        assert new_snapshot.catalog_hash != old_hash
        assert router.get_catalog_snapshot().catalog_hash == new_snapshot.catalog_hash
        assert (
            router.get_catalog_snapshot().models[_TARGET_MODEL].cost_per_1k_tokens
            == new_rate
        )
    finally:
        await service.close()
        await router.close()


async def test_a_reader_scheduled_at_every_yield_of_a_reload_sees_one_catalogue(
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    catalog_dir = _copy_catalog(tmp_path)
    service, router = await _build_service(catalog_dir)
    try:
        h0 = router.get_catalog_snapshot().catalog_hash
        r0 = router.cost_optimizer.models[_TARGET_MODEL].cost_per_1k_tokens

        old_rate, r1 = _double_model_rate(catalog_dir)
        assert r0 == old_rate

        def _sample() -> tuple[str, float]:
            return (
                router.get_catalog_snapshot().catalog_hash,
                router.cost_optimizer.models[_TARGET_MODEL].cost_per_1k_tokens,
            )

        reader_started = asyncio.Event()
        reload_task: asyncio.Task[Any] | None = None
        samples: list[tuple[str, float]] = []

        async def _reader() -> None:
            samples.append(_sample())
            reader_started.set()
            await asyncio.sleep(0)
            while reload_task is None or not reload_task.done():
                samples.append(_sample())
                await asyncio.sleep(0)
            samples.append(_sample())

        reader_task = asyncio.create_task(_reader())
        await reader_started.wait()
        reload_task = asyncio.create_task(service.reload_configuration())

        new_snapshot, _ = await asyncio.gather(reload_task, reader_task)
        h1 = new_snapshot.catalog_hash
        assert h1 != h0
        assert r1 != r0

        valid_pairs = {(h0, r0), (h1, r1)}
        record_property("reload_reader_samples", len(samples))
        _LOGGER.info("reload_reader_samples", count=len(samples))
        assert len(samples) >= 2
        assert samples[0] == (h0, r0)
        assert samples[-1] == (h1, r1)
        mixed = [pair for pair in samples if pair not in valid_pairs]
        assert not mixed, (
            f"reader observed mixed catalog state(s) {mixed} across "
            f"{len(samples)} samples; expected only {(h0, r0)} or {(h1, r1)}"
        )
    finally:
        await service.close()
        await router.close()


async def test_model_catalog_control_routes_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e.stack_fixtures import model_catalog_control

    token = "c" * 48
    monkeypatch.setenv("E2E_CONTROL", "1")
    monkeypatch.setenv("E2E_CONTROL_TOKEN", token)
    original_default_dir = model_config_manager.DEFAULT_MODEL_CONFIG_DIR
    repo_dev_text = (original_default_dir / "development.yaml").read_text(
        encoding="utf-8"
    )

    product = FastAPI()
    control = maybe_build_control_app(product)
    assert control is not None

    router: MASRouter | None = None
    service: ConfigurationIntegrationService | None = None
    temp_dir: Path | None = None
    try:
        model_catalog_control.install(product, control)
        temp_dir = model_config_manager.DEFAULT_MODEL_CONFIG_DIR
        assert temp_dir != original_default_dir
        assert (temp_dir / "base.yaml").is_file()
        assert (temp_dir / "development.yaml").is_file()

        router = MASRouter(config={"enable_caching": True})
        service = ConfigurationIntegrationService(
            {
                "model_config_manager": {
                    "environment": "development",
                    "enable_hot_reload": False,
                },
                "create_default_components": False,
            },
            masr_router=router,
        )
        await service.initialize()
        product.state.model_config_service = service

        dispatcher = build_dispatcher(cast(Any, product), cast(Any, control))
        headers = {"X-E2E-Control-Token": token}

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=cast(Any, dispatcher)),
            base_url="http://test",
        ) as client:
            # Unauthorized mutation routes return 404.
            assert (
                await client.put(
                    "/__e2e__/model-catalog/files/development.yaml",
                    json={"content": "models: [broken"},
                )
            ).status_code == 404
            assert (
                await client.post("/__e2e__/model-catalog/reload")
            ).status_code == 404

            # Read current state.
            state_resp = await client.get("/__e2e__/model-catalog", headers=headers)
            assert state_resp.status_code == 200, state_resp.text
            state = state_resp.json()
            h0 = state["manager_hash"]
            assert state["router_hash"] == h0
            assert "base.yaml" in state["files"]
            assert "development.yaml" in state["files"]

            # Reject invalid filenames.
            assert (
                await client.get(
                    "/__e2e__/model-catalog/files/base.yml", headers=headers
                )
            ).status_code == 400
            assert (
                await client.put(
                    "/__e2e__/model-catalog/files/BAD.yaml",
                    headers=headers,
                    json={"content": "x: 1"},
                )
            ).status_code == 400

            # Read, double rate, and reload.
            file_resp = await client.get(
                "/__e2e__/model-catalog/files/development.yaml", headers=headers
            )
            assert file_resp.status_code == 200, file_resp.text
            orig_content = file_resp.json()["content"]
            parsed = yaml.safe_load(orig_content)
            r0 = float(parsed["models"][_TARGET_MODEL]["cost_per_1k_tokens"])
            parsed["models"][_TARGET_MODEL]["cost_per_1k_tokens"] = r0 * 2
            updated_content = yaml.safe_dump(parsed, sort_keys=False)

            put_resp = await client.put(
                "/__e2e__/model-catalog/files/development.yaml",
                headers=headers,
                json={"content": updated_content},
            )
            assert put_resp.status_code == 200, put_resp.text
            assert (original_default_dir / "development.yaml").read_text(
                encoding="utf-8"
            ) == repo_dev_text

            reload_resp = await client.post(
                "/__e2e__/model-catalog/reload", headers=headers
            )
            assert reload_resp.status_code == 200, reload_resp.text
            reloaded = reload_resp.json()
            h1 = reloaded["manager_hash"]
            assert h1 != h0
            assert reloaded["router_hash"] == h1

            # Invalid YAML is rejected with 409 reload_rejected and unchanged hashes.
            bad_put = await client.put(
                "/__e2e__/model-catalog/files/development.yaml",
                headers=headers,
                json={"content": "models: [unterminated"},
            )
            assert bad_put.status_code == 200
            bad_reload = await client.post(
                "/__e2e__/model-catalog/reload", headers=headers
            )
            assert bad_reload.status_code == 409, bad_reload.text
            bad_body = bad_reload.json()
            assert bad_body["error"] == "reload_rejected"
            assert bad_body["manager_hash"] == h1
            assert bad_body["router_hash"] == h1

            # Syntactically valid catalog with every model disabled is also rejected.
            base_resp = await client.get(
                "/__e2e__/model-catalog/files/base.yaml", headers=headers
            )
            assert base_resp.status_code == 200, base_resp.text
            base_parsed = yaml.safe_load(base_resp.json()["content"]) or {}
            disabled_dev = yaml.safe_load(orig_content) or {}
            disabled_models = dict(disabled_dev.get("models") or {})
            for name in sorted(
                set(base_parsed.get("models") or {}) | set(disabled_models)
            ):
                entry = dict(disabled_models.get(name) or {})
                entry["enabled"] = False
                disabled_models[name] = entry
            disabled_dev["models"] = disabled_models

            disabled_put = await client.put(
                "/__e2e__/model-catalog/files/development.yaml",
                headers=headers,
                json={"content": yaml.safe_dump(disabled_dev, sort_keys=False)},
            )
            assert disabled_put.status_code == 200
            disabled_reload = await client.post(
                "/__e2e__/model-catalog/reload", headers=headers
            )
            assert disabled_reload.status_code == 409, disabled_reload.text
            disabled_body = disabled_reload.json()
            assert disabled_body["error"] == "reload_rejected"
            assert disabled_body["manager_hash"] == h1
            assert disabled_body["router_hash"] == h1

            # Restore original content -> hash returns to H0.
            restore_put = await client.put(
                "/__e2e__/model-catalog/files/development.yaml",
                headers=headers,
                json={"content": orig_content},
            )
            assert restore_put.status_code == 200
            restore_reload = await client.post(
                "/__e2e__/model-catalog/reload", headers=headers
            )
            assert restore_reload.status_code == 200
            assert restore_reload.json()["manager_hash"] == h0
            assert restore_reload.json()["router_hash"] == h0
    finally:
        if service is not None:
            await service.close()
        if router is not None:
            await router.close()
        model_config_manager.DEFAULT_MODEL_CONFIG_DIR = original_default_dir
        if temp_dir is not None and temp_dir != original_default_dir:
            shutil.rmtree(temp_dir.parent, ignore_errors=True)


def test_model_catalog_control_install_noop_when_control_is_none() -> None:
    from tests.e2e.stack_fixtures import model_catalog_control

    before = model_config_manager.DEFAULT_MODEL_CONFIG_DIR
    product = FastAPI()
    model_catalog_control.install(product, None)
    assert before == model_config_manager.DEFAULT_MODEL_CONFIG_DIR
