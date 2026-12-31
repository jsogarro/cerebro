"""Shared fixture helpers for v2 research report claim-support and citation tests."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, TypedDict, Unpack

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.core.claims.research_report import (
    RESEARCH_REPORT_V2_VERSION,
    build_worker_report_findings,
    canonical_json,
    stamp_v2_report_payload,
)
from src.core.contracts import PinnedVersions
from src.models.db.base import Base
from src.services.prompts.agent_prompts import get_report_version_pin


async def create_sqlite_test_db(
    tables: Sequence[Any],
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create an in-memory SQLite async engine and session factory for selected tables."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=list(tables))
    return engine, factory


def make_v2_report_pins(version: str = "v2") -> PinnedVersions:
    """Build literature_review PinnedVersions with the requested report version pin."""
    return PinnedVersions(
        workflow_definition_id="literature_review",
        workflow_definition_version="1.0.0",
        routing_policy_id="default",
        routing_policy_version="1.0.0",
        event_envelope_version="1.0",
        components=(get_report_version_pin(version),),
    )


class V2PassageBindingOptions(TypedDict, total=False):
    """Optional passage binding overrides for a v2 finding entry."""

    token: str
    source_index: int
    passage_index: int
    source_ref: str
    evidence_id: str | None
    snapshot_id: str | None
    locator: str | None
    excerpt_sha256: str | None


_DEFAULT_PASSAGE_BINDING: dict[str, Any] = {
    "token": "S1:P1",
    "source_index": 1,
    "passage_index": 1,
    "source_ref": "S1",
    "evidence_id": "ev-1",
    "snapshot_id": "snap-1",
    "locator": "char:0-50",
    "excerpt_sha256": "a" * 64,
}


def make_v2_finding_entry(
    finding: str,
    **binding_overrides: Unpack[V2PassageBindingOptions],
) -> dict[str, Any]:
    """Build a single worker report_findings entry with one passage binding."""
    unknown = set(binding_overrides) - _DEFAULT_PASSAGE_BINDING.keys()
    if unknown:
        names = ", ".join(sorted(unknown))
        msg = f"Unexpected passage binding keyword argument(s): {names}"
        raise TypeError(msg)
    binding = {**_DEFAULT_PASSAGE_BINDING, **binding_overrides}
    passage_ref = str(binding["token"])
    source_ref = str(binding["source_ref"])
    evidence_id = binding["evidence_id"]
    return {
        "finding": finding,
        "refs": [source_ref],
        "evidence_ids": [str(evidence_id)] if evidence_id is not None else [],
        "passage_tokens": [passage_ref],
        "passage_bindings": [binding],
        "unresolved_refs": [],
    }


def make_v2_literature_review_payload(
    findings: Sequence[str],
    *,
    stamped: bool = True,
    extra_fields: dict[str, Any] | None = None,
    **binding_kwargs: Unpack[V2PassageBindingOptions],
) -> dict[str, Any]:
    """Build a v2 literature_review report payload (stamped by default)."""
    section: dict[str, Any] = {
        "report_version": RESEARCH_REPORT_V2_VERSION,
        "findings": list(findings),
        "report_findings": build_worker_report_findings(
            [make_v2_finding_entry(item, **binding_kwargs) for item in findings]
        ),
    }
    if extra_fields:
        section.update(extra_fields)
    payload: dict[str, Any] = {"literature_review": section}
    return stamp_v2_report_payload(payload) if stamped else payload


def canonical_json_and_sha256(payload: dict[str, Any]) -> tuple[str, str]:
    """Serialize a payload with canonical_json and return (raw_json, sha256_hex)."""
    raw_json = canonical_json(payload)
    digest = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    return raw_json, digest
