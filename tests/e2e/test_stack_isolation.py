"""E2E tests proving API egress isolation and the control-plane HTTP matrix."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
import pytest

from tests.e2e.journeys.harness import (
    BASE_URL,
    control_headers,
    control_token,
    register,
)

pytestmark = pytest.mark.e2e

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPECTED_EXTERNAL_TARGETS = frozenset(
    {
        ("1.1.1.1", 443),
        ("example.com", 443),
        ("generativelanguage.googleapis.com", 443),
    }
)
_EXPECTED_IN_STACK_TARGETS = frozenset(
    {
        ("languagetool-e2e", 8010),
        ("otlp-sink", 4318),
    }
)


async def _egress_targets() -> list[dict[str, object]]:
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30.0) as client:
        response = await client.get("/__e2e__/egress-probe", headers=control_headers())
    assert response.status_code == 200, response.text
    targets = response.json()["targets"]
    assert isinstance(targets, list) and targets
    return targets


def _index_targets(
    targets: list[dict[str, object]],
) -> dict[tuple[str, int], dict[str, object]]:
    indexed: dict[tuple[str, int], dict[str, object]] = {}
    for target in targets:
        host = target.get("host")
        port = target.get("port")
        if isinstance(host, str) and isinstance(port, int):
            indexed[(host, port)] = target
    return indexed


async def test_the_api_cannot_reach_an_external_host() -> None:
    targets = await _egress_targets()
    by_pair = _index_targets(targets)
    missing = _EXPECTED_EXTERNAL_TARGETS - set(by_pair)
    assert not missing, (
        f"missing external egress targets: {sorted(missing)} in {targets}"
    )
    for pair in sorted(_EXPECTED_EXTERNAL_TARGETS):
        assert by_pair[pair]["reachable"] is False, by_pair[pair]
    for pair, target in by_pair.items():
        if pair not in _EXPECTED_IN_STACK_TARGETS:
            assert target["reachable"] is False, target


async def test_the_probe_can_succeed() -> None:
    targets = await _egress_targets()
    by_pair = _index_targets(targets)
    missing = _EXPECTED_IN_STACK_TARGETS - set(by_pair)
    assert not missing, (
        f"missing in-stack egress targets: {sorted(missing)} in {targets}"
    )
    for pair in sorted(_EXPECTED_IN_STACK_TARGETS):
        assert by_pair[pair]["reachable"] is True, by_pair[pair]


async def test_control_routes_follow_the_http_matrix() -> None:
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30.0) as client:
        account = await register(client, "ctrl")
        valid = control_headers()
        wrong = {"X-E2E-Control-Token": "0" * 48}

        no_headers = await client.get("/__e2e__/stack-id")
        assert no_headers.status_code == 404, no_headers.text

        wrong_only = await client.get("/__e2e__/stack-id", headers=wrong)
        assert wrong_only.status_code == 404, wrong_only.text

        wrong_with_bearer = await client.get(
            "/__e2e__/stack-id", headers={**wrong, **account.headers}
        )
        assert wrong_with_bearer.status_code == 404, wrong_with_bearer.text

        valid_no_bearer = await client.get("/__e2e__/stack-id", headers=valid)
        assert valid_no_bearer.status_code == 200, valid_no_bearer.text
        assert valid_no_bearer.json().get("stack_id")

        valid_with_bearer = await client.get(
            "/__e2e__/stack-id", headers={**valid, **account.headers}
        )
        assert valid_with_bearer.status_code == 200, valid_with_bearer.text


async def test_the_fixture_status_route_still_answers() -> None:
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=10.0) as client:
        response = await client.get("/_e2e/fixture-status")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "fixture_providers": True,
        "provider_mode": "fixture",
    }


async def test_the_control_token_is_not_a_repository_value() -> None:
    token = control_token()
    assert len(token) >= 32
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=10.0) as client:
        resp = await client.get(
            "/__e2e__/stack-id", headers={"X-E2E-Control-Token": token}
        )
    assert resp.status_code == 200, resp.text

    grep = subprocess.run(
        ["git", "grep", "-F", "--", token],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert grep.returncode == 1, f"control token matched repo content:\n{grep.stdout}"
