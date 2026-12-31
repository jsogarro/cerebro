from decimal import Decimal

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes import workflows
from src.api.services.workflow_catalog import DEFAULT_RESEARCH_WORKFLOW_ID
from tests.fixtures.authenticated_caller import allow_authenticated


def _client(*, authenticated: bool = True) -> TestClient:
    app = FastAPI()
    app.include_router(workflows.router, prefix="/api/v1")
    if authenticated:
        allow_authenticated(app)
    return TestClient(app)


def test_listing_serves_the_golden_run_workflow_and_catalog_hash():
    response = _client().get("/api/v1/workflows")
    assert response.status_code == 200
    body = response.json()
    assert len(body["catalog_hash"]) == 64
    (workflow,) = body["workflows"]
    assert workflow["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
    assert workflow["supports_dry_run"] is False
    assert Decimal(str(workflow["max_cost_usd"])) == Decimal("1.00")


def test_listing_requires_an_authenticated_caller():
    assert _client(authenticated=False).get("/api/v1/workflows").status_code in (
        401,
        403,
    )


def test_listing_omits_disabled_entries(monkeypatch):
    from src.api.services.workflow_catalog import (
        ExecutableWorkflowCatalog,
        default_workflow_entries,
    )
    from src.core.kernel.component_keys import AGENT_KEYS

    (entry,) = default_workflow_entries()
    hidden = entry.model_copy(
        update={
            "enabled": False,
            "workflow": entry.workflow.model_copy(update={"workflow_version": "2"}),
        }
    )
    catalog = ExecutableWorkflowCatalog(
        [entry, hidden], registered_workers=tuple(AGENT_KEYS)
    )
    monkeypatch.setattr(workflows, "get_workflow_catalog", lambda: catalog)

    versions = [
        w["workflow_version"]
        for w in _client().get("/api/v1/workflows").json()["workflows"]
    ]
    assert versions == ["1"]


def test_get_single_workflow_returns_enabled_entry():
    response = _client().get(f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}")
    assert response.status_code == 200
    body = response.json()
    assert body["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
    assert body["workflow_version"] == "1"
    assert body["supports_dry_run"] is False
    assert Decimal(str(body["max_cost_usd"])) == Decimal("1.00")


def test_get_single_workflow_returns_404_for_unknown_or_disabled(monkeypatch):
    from src.api.services.workflow_catalog import (
        ExecutableWorkflowCatalog,
        default_workflow_entries,
    )
    from src.core.kernel.component_keys import AGENT_KEYS

    assert _client().get("/api/v1/workflows/does.not.exist").status_code == 404

    (entry,) = default_workflow_entries()
    disabled = entry.model_copy(
        update={
            "enabled": False,
            "workflow": entry.workflow.model_copy(update={"workflow_version": "2"}),
        }
    )
    catalog = ExecutableWorkflowCatalog(
        [entry, disabled], registered_workers=tuple(AGENT_KEYS)
    )
    monkeypatch.setattr(workflows, "get_workflow_catalog", lambda: catalog)

    assert (
        _client()
        .get(f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}?workflow_version=2")
        .status_code
        == 404
    )
    assert (
        _client()
        .get(f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}?workflow_version=1")
        .status_code
        == 200
    )


def test_get_single_workflow_requires_authentication():
    assert _client(authenticated=False).get(
        f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}"
    ).status_code in (401, 403)


def test_workflow_summary_reports_unconfigured_provider_readiness_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings

    monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", False)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 25.5)

    for path in (
        "/api/v1/workflows",
        f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}",
    ):
        response = _client().get(path)
        assert response.status_code == 200
        body = response.json()
        summary = body["workflows"][0] if "workflows" in body else body

        provider_policy = summary["provider_policy"]
        assert provider_policy == {
            "routing_policy_id": "research.single-worker.policy",
            "routing_policy_version": "1",
            "strategy": "balanced",
            "collaboration_mode": "fast_path",
            "fallback_mode": "fail_closed",
            "provider_allowlist": ["deepseek"],
            "model_allowlist": [],
            "default_provider": "deepseek",
            "configured_provider": None,
            "configured_providers": [],
        }

        readiness = summary["readiness"]
        assert readiness == {
            "status": "unconfigured",
            "launchable": False,
            "provider_configured": False,
            "probed": False,
            "blocking_reasons": ["PROVIDER_NOT_CONFIGURED"],
        }

        budget = summary["budget"]
        assert Decimal(str(budget["max_cost_usd"])) == Decimal("1.00")
        assert budget["max_total_tokens"] == 50_000
        assert budget["min_total_tokens"] == 2_000
        assert budget["max_tool_invocations"] == 10
        assert budget["max_parallel_tasks"] == 1
        assert budget["max_attempts_per_task"] == 1
        assert budget["task_timeout_seconds"] == 120
        assert Decimal(str(budget["daily_budget_limit_usd"])) == Decimal("25.5")
        assert budget["can_narrow_only"] is True
        assert budget["overshoot_possible"] is True


def test_workflow_summary_reports_configured_provider_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings

    secret_key = "sk-super-secret-deepseek-key-98765"
    secret_endpoint = "https://private-deepseek.internal/v1"
    monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", True)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", secret_key)
    monkeypatch.setattr(settings, "DEEPSEEK_ENDPOINT", secret_endpoint)
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 100.0)

    response = _client().get(f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}")
    assert response.status_code == 200
    assert secret_key not in response.text
    assert secret_endpoint not in response.text
    assert "api_key" not in response.text
    assert "endpoint" not in response.text

    body = response.json()
    assert body["provider_policy"]["configured_provider"] == "deepseek"
    assert body["provider_policy"]["configured_providers"] == ["deepseek"]
    assert body["readiness"] == {
        "status": "configured",
        "launchable": True,
        "provider_configured": True,
        "probed": False,
        "blocking_reasons": [],
    }


def test_workflow_summary_ignores_configured_providers_outside_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings

    monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", False)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.setattr(settings, "GEMINI_ENABLED", True)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "gem-secret-key")
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 100.0)

    response = _client().get(f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}")
    assert response.status_code == 200
    assert "gem-secret-key" not in response.text

    body = response.json()
    assert body["provider_policy"]["provider_allowlist"] == ["deepseek"]
    assert body["provider_policy"]["configured_provider"] is None
    assert body["provider_policy"]["configured_providers"] == []
    assert body["readiness"]["status"] == "unconfigured"
    assert body["readiness"]["launchable"] is False
    assert body["readiness"]["blocking_reasons"] == ["PROVIDER_NOT_CONFIGURED"]


def test_workflow_summary_picks_first_configured_provider_in_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api.services.workflow_catalog import (
        ExecutableWorkflowCatalog,
        default_workflow_entries,
    )
    from src.core.config import settings
    from src.core.kernel.component_keys import AGENT_KEYS

    (entry,) = default_workflow_entries()
    multi_provider_entry = entry.model_copy(
        update={
            "routing_policy": entry.routing_policy.model_copy(
                update={"provider_allowlist": ("deepseek", "gemini")}
            )
        }
    )
    catalog = ExecutableWorkflowCatalog(
        [multi_provider_entry], registered_workers=tuple(AGENT_KEYS)
    )
    monkeypatch.setattr(workflows, "get_workflow_catalog", lambda: catalog)
    monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", False)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.setattr(settings, "GEMINI_ENABLED", True)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "gem-configured-key")
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 100.0)

    response = _client().get(f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}")
    assert response.status_code == 200
    body = response.json()
    assert body["provider_policy"]["default_provider"] == "deepseek"
    assert body["provider_policy"]["configured_provider"] == "gemini"
    assert body["provider_policy"]["configured_providers"] == ["gemini"]
    assert body["readiness"] == {
        "status": "configured",
        "launchable": True,
        "provider_configured": True,
        "probed": False,
        "blocking_reasons": [],
    }


def test_workflow_summary_blocks_when_daily_spend_cap_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings

    monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", True)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "sk-configured")
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 0.0)

    response = _client().get(f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}")
    assert response.status_code == 200
    body = response.json()
    assert body["readiness"] == {
        "status": "unavailable",
        "launchable": False,
        "provider_configured": True,
        "probed": False,
        "blocking_reasons": ["DAILY_SPEND_CAP_EXCEEDED"],
    }
    assert Decimal(str(body["budget"]["daily_budget_limit_usd"])) == Decimal("0.0")


def test_workflow_summary_blocks_when_token_ceiling_below_worker_minimum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api.services.workflow_catalog import (
        ExecutableWorkflowCatalog,
        default_workflow_entries,
    )
    from src.core.config import settings
    from src.core.kernel.component_keys import AGENT_KEYS

    (entry,) = default_workflow_entries()
    undersized = entry.model_copy(
        update={
            "budget_ceiling": entry.budget_ceiling.model_copy(
                update={"max_total_tokens": 1_000}
            )
        }
    )
    catalog = ExecutableWorkflowCatalog(
        [undersized], registered_workers=tuple(AGENT_KEYS)
    )
    monkeypatch.setattr(workflows, "get_workflow_catalog", lambda: catalog)
    monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", True)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "sk-configured")
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 100.0)

    response = _client().get(f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}")
    assert response.status_code == 200
    body = response.json()
    assert body["readiness"] == {
        "status": "unavailable",
        "launchable": False,
        "provider_configured": True,
        "probed": False,
        "blocking_reasons": ["BUDGET_EXCEEDED"],
    }
    assert body["budget"]["max_total_tokens"] == 1_000
    assert body["budget"]["min_total_tokens"] == 2_000


def test_workflow_summary_reports_all_static_blockers_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings

    monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", False)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 0.0)

    response = _client().get(f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}")
    assert response.status_code == 200
    body = response.json()
    assert body["readiness"] == {
        "status": "unconfigured",
        "launchable": False,
        "provider_configured": False,
        "probed": False,
        "blocking_reasons": ["PROVIDER_NOT_CONFIGURED", "DAILY_SPEND_CAP_EXCEEDED"],
    }
