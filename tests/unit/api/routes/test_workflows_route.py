from decimal import Decimal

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
