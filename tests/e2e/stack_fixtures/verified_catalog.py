"""E2E stack fixture exposing ``research.verified-synthesis`` in the workflow catalogue."""

from __future__ import annotations

from fastapi import FastAPI

from src.api.services import workflow_catalog

_BASE_DEFAULT_WORKFLOW_ENTRIES = workflow_catalog.default_workflow_entries


def _verified_default_workflow_entries() -> tuple[
    workflow_catalog.WorkflowCatalogEntry, ...
]:
    base_entries = _BASE_DEFAULT_WORKFLOW_ENTRIES()
    if any(
        entry.workflow.workflow_definition_id
        == workflow_catalog.TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID
        for entry in base_entries
    ):
        return base_entries
    verified_entries = tuple(
        entry
        for entry in workflow_catalog.test_only_workflow_entries()
        if entry.workflow.workflow_definition_id
        == workflow_catalog.TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID
    )
    if len(verified_entries) != 1:
        raise RuntimeError(
            f"Expected one {workflow_catalog.TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID!r} entry"
        )
    return (*base_entries, verified_entries[0])


def install(product: FastAPI, control: FastAPI | None) -> None:
    """Rebind ``default_workflow_entries`` for the e2e stack only."""
    del product, control
    workflow_catalog.default_workflow_entries = _verified_default_workflow_entries
    workflow_catalog.get_workflow_catalog.cache_clear()
