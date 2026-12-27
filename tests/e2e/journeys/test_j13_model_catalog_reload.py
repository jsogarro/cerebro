"""J13: in-process model-catalogue reload, routing preview pricing, and rejection."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import yaml  # type: ignore[import-untyped]

from src.services.model_invocation import price_digest
from tests.e2e.journeys.harness import Account, control_headers, launch_run

pytestmark = pytest.mark.e2e

_WORKFLOW_ID = "research.single-worker"
_WORKFLOW_VERSION = "1"
_PREVIEW_QUERY = "Summarize recent literature on sleep and memory"
# Matches the invalid-syntax case proven rejected in test_model_config_atomic_reload.py.
_REJECTED_YAML = "models: [unterminated\n"


async def _model_catalog_state(client: httpx.AsyncClient) -> dict[str, Any]:
    response = await client.get("/__e2e__/model-catalog", headers=control_headers())
    assert response.status_code == 200, response.text
    return dict(response.json())


async def _model_hashes(client: httpx.AsyncClient) -> tuple[str, str]:
    state = await _model_catalog_state(client)
    return str(state["manager_hash"]), str(state["router_hash"])


async def _preview(client: httpx.AsyncClient, account: Account) -> dict[str, Any]:
    response = await client.get(
        "/api/v1/query/routing/recommend",
        headers=account.headers,
        params={
            "query": _PREVIEW_QUERY,
            "workflow_id": _WORKFLOW_ID,
            "workflow_version": _WORKFLOW_VERSION,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["eligible"] is True, body
    return dict(body["routing_recommendation"]["pricing_provenance"])


async def _read_file(client: httpx.AsyncClient, name: str) -> str:
    response = await client.get(
        f"/__e2e__/model-catalog/files/{name}",
        headers=control_headers(),
    )
    assert response.status_code == 200, response.text
    return str(response.json()["content"])


async def _write_file(client: httpx.AsyncClient, name: str, content: str) -> None:
    response = await client.put(
        f"/__e2e__/model-catalog/files/{name}",
        headers=control_headers(),
        json={"content": content},
    )
    assert response.status_code == 200, response.text


async def _reload(client: httpx.AsyncClient) -> httpx.Response:
    return await client.post("/__e2e__/model-catalog/reload", headers=control_headers())


async def _find_rate_file(
    client: httpx.AsyncClient, model_name: str
) -> tuple[str, str]:
    state = await _model_catalog_state(client)
    files = list(state["files"])
    # Check development.yaml first because it overrides base.yaml in the e2e stack.
    ordered = [f for f in ("development.yaml", "base.yaml") if f in files] + [
        f for f in files if f not in {"development.yaml", "base.yaml"}
    ]
    for name in ordered:
        raw = await _read_file(client, name)
        parsed = yaml.safe_load(raw) or {}
        model_entry = (parsed.get("models") or {}).get(model_name)
        if (
            isinstance(model_entry, dict)
            and model_entry.get("cost_per_1k_tokens") is not None
        ):
            return name, raw
    raise AssertionError(
        f"no catalog file in {files} defines cost_per_1k_tokens for {model_name!r}"
    )


def _with_rate(raw_yaml: str, model_name: str, new_rate: float) -> str:
    parsed = yaml.safe_load(raw_yaml)
    parsed["models"][model_name]["cost_per_1k_tokens"] = new_rate
    return str(yaml.safe_dump(parsed, sort_keys=False))


def _with_all_models_disabled(base_yaml: str, dev_yaml: str) -> str:
    base_parsed = yaml.safe_load(base_yaml) or {}
    dev_parsed = yaml.safe_load(dev_yaml) or {}
    all_models = sorted(
        set(base_parsed.get("models") or {}) | set(dev_parsed.get("models") or {})
    )
    assert all_models, "expected at least one model in catalog"
    dev_models = dict(dev_parsed.get("models") or {})
    for name in all_models:
        entry = dict(dev_models.get(name) or {})
        entry["enabled"] = False
        dev_models[name] = entry
    dev_parsed["models"] = dev_models
    return str(yaml.safe_dump(dev_parsed, sort_keys=False))


async def _assert_reload_rejected(
    client: httpx.AsyncClient,
    account: Account,
    h0: tuple[str, str],
    r0: float,
) -> None:
    rejected = await _reload(client)
    assert rejected.status_code == 409, rejected.text
    body = rejected.json()
    assert body["error"] == "reload_rejected"
    assert (body["manager_hash"], body["router_hash"]) == h0

    assert await _model_hashes(client) == h0
    p1 = await _preview(client, account)
    assert float(p1["cost_per_1k_tokens_usd"]) == r0

    run_id = await launch_run(client, account)
    assert run_id


@asynccontextmanager
async def _restoring_file(
    client: httpx.AsyncClient, name: str, original_content: str
) -> AsyncIterator[None]:
    try:
        yield
    finally:
        await _write_file(client, name, original_content)
        restored = await _reload(client)
        assert restored.status_code == 200, restored.text


async def test_a_reload_moves_manager_and_router_to_the_same_new_hash(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j13hash")
    h0_mgr, h0_rtr = await _model_hashes(client)
    assert h0_mgr == h0_rtr
    assert len(h0_mgr) == 64

    p0 = await _preview(client, alice)
    model_name = str(p0["model"])
    r0 = float(p0["cost_per_1k_tokens_usd"])
    r1 = round(r0 * 2.0, 10)
    target_file, original = await _find_rate_file(client, model_name)

    async with _restoring_file(client, target_file, original):
        await _write_file(client, target_file, _with_rate(original, model_name, r1))
        reloaded = await _reload(client)
        assert reloaded.status_code == 200, reloaded.text

        h1_mgr, h1_rtr = await _model_hashes(client)
        assert h1_mgr == h1_rtr
        assert h1_mgr != h0_mgr


async def test_the_next_routing_preview_is_priced_from_the_reloaded_catalogue(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j13price")
    p0 = await _preview(client, alice)
    model_name = str(p0["model"])
    r0 = float(p0["cost_per_1k_tokens_usd"])
    r1 = round(r0 * 2.0, 10)
    target_file, original = await _find_rate_file(client, model_name)

    async with _restoring_file(client, target_file, original):
        await _write_file(client, target_file, _with_rate(original, model_name, r1))
        reloaded = await _reload(client)
        assert reloaded.status_code == 200, reloaded.text

        p1 = await _preview(client, alice)
        assert float(p1["cost_per_1k_tokens_usd"]) == r1
        assert p1["price_digest"] == price_digest(p1["provider"], p1["model"], r1)
        assert p1["catalog_hash"] == p0["catalog_hash"]


async def test_a_rejected_reload_keeps_the_last_good_catalogue(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j13reject")
    h0 = await _model_hashes(client)
    assert h0[0] == h0[1]

    p0 = await _preview(client, alice)
    model_name = str(p0["model"])
    r0 = float(p0["cost_per_1k_tokens_usd"])
    target_file, original = await _find_rate_file(client, model_name)

    async with _restoring_file(client, target_file, original):
        await _write_file(client, target_file, _REJECTED_YAML)
        await _assert_reload_rejected(client, alice, h0, r0)

    # Also exercise post-parse validation: valid YAML with every model disabled.
    base_raw = await _read_file(client, "base.yaml")
    dev_raw = await _read_file(client, "development.yaml")
    async with _restoring_file(client, "development.yaml", dev_raw):
        await _write_file(
            client,
            "development.yaml",
            _with_all_models_disabled(base_raw, dev_raw),
        )
        await _assert_reload_rejected(client, alice, h0, r0)


async def test_restoring_the_file_restores_the_hash(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j13restore")
    h0 = await _model_hashes(client)
    assert h0[0] == h0[1]

    p0 = await _preview(client, alice)
    model_name = str(p0["model"])
    r0 = float(p0["cost_per_1k_tokens_usd"])
    r1 = round(r0 * 2.0, 10)
    target_file, original = await _find_rate_file(client, model_name)

    async with _restoring_file(client, target_file, original):
        await _write_file(client, target_file, _with_rate(original, model_name, r1))
        reloaded = await _reload(client)
        assert reloaded.status_code == 200, reloaded.text
        h1 = await _model_hashes(client)
        assert h1[0] == h1[1]
        assert h1 != h0

        await _write_file(client, target_file, original)
        restored = await _reload(client)
        assert restored.status_code == 200, restored.text
        assert await _model_hashes(client) == h0


async def test_the_mutation_routes_refuse_a_caller_without_the_control_token(
    client: httpx.AsyncClient,
) -> None:
    h0 = await _model_hashes(client)

    put_resp = await client.put(
        "/__e2e__/model-catalog/files/development.yaml",
        json={"content": _REJECTED_YAML},
    )
    assert put_resp.status_code == 404, put_resp.text

    reload_resp = await client.post("/__e2e__/model-catalog/reload")
    assert reload_resp.status_code == 404, reload_resp.text

    assert await _model_hashes(client) == h0
