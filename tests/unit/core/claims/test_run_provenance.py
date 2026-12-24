"""Unit tests for W3C PROV-JSON run provenance construction."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from src.core.claims import run_provenance
from src.core.claims.run_provenance import (
    MAX_PROVENANCE_NODES,
    PROV_JSON_TOP_LEVEL_KEYS,
    ProvenanceTooLargeError,
    RunProvenanceRecords,
    build_run_provenance,
)
from src.models.db.artifact import AgentArtifact
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.tool_invocation import AgentToolInvocation

ORG_A = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
T0 = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
DIGEST_A = "11" * 32
DIGEST_B = "22" * 32
DIGEST_C = "33" * 32
DIGEST_R1 = "44" * 32
DIGEST_R2 = "55" * 32


def _make_run(run_id: str = "run-1") -> AgentRun:
    return AgentRun(
        run_id=run_id,
        tenant_id=str(ORG_A),
        organization_id=ORG_A,
        workflow_definition_id="research.literature",
        workflow_definition_version="2.1.0",
        routing_policy_id="policy.default",
        routing_policy_version="1.0.0",
        idempotency_key=f"idem-{run_id}",
        requested_by="user-1",
        status="succeeded",
        started_at=T0,
        completed_at=T0 + timedelta(minutes=3),
        created_at=T0,
        updated_at=T0 + timedelta(minutes=3),
    )


def _make_snapshot(run_id: str = "run-1") -> AgentRunConfigSnapshot:
    return AgentRunConfigSnapshot(
        config_snapshot_id=f"cfg-{run_id}",
        run_id=run_id,
        tenant_id=str(ORG_A),
        organization_id=ORG_A,
        authority_id="auth-1",
        authority_version="1.0.0",
        workflow_definition_id="research.literature",
        workflow_definition_version="2.1.0-pinned",
        routing_policy_id="policy.default",
        routing_policy_version="1.0.0",
        pinned_versions={"prompts": {}},
        configuration={"secret_hint": "CONFIG_SENTINEL_NEVER_EMIT"},
        content_sha256=DIGEST_A,
    )


def _make_fixture_records() -> RunProvenanceRecords:
    run = _make_run("run-1")
    config_snapshot = _make_snapshot("run-1")
    task = AgentRunTask(
        task_id="task-1",
        run_id="run-1",
        organization_id=ORG_A,
        task_key="lit",
        task_type="research",
        objective="PROMPT_OBJECTIVE_SENTINEL",
        idempotency_key="task-idem-1",
        assigned_worker_type="literature_review",
        input={"query": "TASK_INPUT_SENTINEL"},
        status="succeeded",
        started_at=T0,
        completed_at=T0 + timedelta(minutes=2),
        created_at=T0,
        updated_at=T0 + timedelta(minutes=2),
    )
    attempt = AgentTaskAttempt(
        attempt_id="att-1",
        task_id="task-1",
        run_id="run-1",
        organization_id=ORG_A,
        ordinal=1,
        idempotency_key="att-idem-1",
        status="succeeded",
        started_at=T0,
        completed_at=T0 + timedelta(minutes=2),
        journaled_result={"raw": "JOURNAL_SENTINEL"},
        created_at=T0,
        updated_at=T0 + timedelta(minutes=2),
    )
    inv_1 = AgentToolInvocation(
        tool_invocation_id="inv-1",
        run_id="run-1",
        task_id="task-1",
        attempt_id="att-1",
        organization_id=ORG_A,
        tool_name="mcp.academic_search",
        tool_version="1.0.0",
        status="succeeded",
        capability_scope="plan-issued:mcp.academic_search",
        idempotency_key="inv-idem-1",
        input={"query": "TOOL_INPUT_SENTINEL", "mentions": "ev-3"},
        input_trust="user_supplied",
        input_sha256=DIGEST_A,
        output={"body": "TOOL_OUTPUT_SENTINEL"},
        output_trust="external_untrusted",
        output_sha256=DIGEST_B,
        capability_decision_effect="allow",
        capability_grant_id="grant-1",
        request_fingerprint=DIGEST_C,
        producer_kind="system",
        requested_at=T0 + timedelta(seconds=5),
        completed_at=T0 + timedelta(seconds=10),
    )
    inv_2 = AgentToolInvocation(
        tool_invocation_id="inv-2",
        run_id="run-1",
        task_id="task-1",
        attempt_id="att-1",
        organization_id=ORG_A,
        tool_name="mcp.format_citations",
        tool_version="1.0.0",
        status="succeeded",
        capability_scope="plan-issued:mcp.format_citations",
        idempotency_key="inv-idem-2",
        input={"evidence_id": "ev-1", "secret": "TOOL_INPUT_2_SENTINEL"},
        input_trust="user_supplied",
        input_sha256=DIGEST_B,
        output={"formatted": "TOOL_OUTPUT_2_SENTINEL"},
        output_trust="external_untrusted",
        output_sha256=DIGEST_C,
        capability_decision_effect="allow",
        capability_grant_id="grant-2",
        request_fingerprint=DIGEST_A,
        producer_kind="system",
        requested_at=T0 + timedelta(seconds=20),
        completed_at=T0 + timedelta(seconds=25),
    )
    snap_1 = AgentArtifact(
        artifact_id="snap-1",
        run_id="run-1",
        task_id="task-1",
        attempt_id="att-1",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="text/plain; charset=utf-8",
        storage_uri="file:///var/lib/cerebro/snapshots/STORAGE_URI_SENTINEL_1",
        content_sha256=DIGEST_A,
        status="final",
        trust="external_untrusted",
        producer="mcp.academic_search",
        producer_kind="system",
        metadata_={"bibliography": {"doi": "10.1000/xyz123", "title": "Paper One"}},
        created_at=T0 + timedelta(seconds=11),
        updated_at=T0 + timedelta(seconds=11),
    )
    snap_2 = AgentArtifact(
        artifact_id="snap-2",
        run_id="run-1",
        task_id="task-1",
        attempt_id="att-1",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="text/plain; charset=utf-8",
        storage_uri="file:///var/lib/cerebro/snapshots/STORAGE_URI_SENTINEL_2",
        content_sha256=DIGEST_B,
        status="final",
        trust="external_untrusted",
        producer="mcp.academic_search",
        producer_kind="system",
        metadata_={},
        created_at=T0 + timedelta(seconds=12),
        updated_at=T0 + timedelta(seconds=12),
    )
    snap_upload = AgentArtifact(
        artifact_id="snap-upload",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="text/plain; charset=utf-8",
        storage_uri="uploaded-document://UPLOAD_STORAGE_SENTINEL_UUID",
        content_sha256=DIGEST_C,
        status="final",
        trust="user_supplied",
        producer="document_upload",
        producer_kind="system",
        metadata_={"source_type": "uploaded_document"},
        created_at=T0 + timedelta(seconds=13),
        updated_at=T0 + timedelta(seconds=13),
    )
    report = AgentArtifact(
        artifact_id="report-1",
        run_id="run-1",
        task_id="task-1",
        attempt_id="att-1",
        organization_id=ORG_A,
        kind="research_report",
        media_type="application/json",
        storage_uri="memory://artifacts/REPORT_STORAGE_SENTINEL",
        content_sha256=DIGEST_R1,
        status="final",
        trust="derived_untrusted",
        producer="direct_execution_service",
        producer_kind="system",
        metadata_={"content": "REPORT_TEXT_SENTINEL"},
        created_at=T0 + timedelta(minutes=2),
        updated_at=T0 + timedelta(minutes=2),
    )
    ev_1 = AgentEvidence(
        evidence_id="ev-1",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        source_type="search_result",
        source_uri="https://alice:USERINFO_SENTINEL@papers.example.org/p1?ref=1",
        snapshot_artifact_id="snap-1",
        content_sha256=DIGEST_A,
        locator="bytes:0-120",
        locator_scheme="bytes",
        locator_start=0,
        locator_end=120,
        trust="external_untrusted",
        producer_kind="system",
        producer_tool_invocation_id="inv-1",
        parent_evidence_ids=[],
        acquired_at=T0 + timedelta(seconds=11),
    )
    ev_2 = AgentEvidence(
        evidence_id="ev-2",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        source_type="search_result",
        source_uri="https://papers.example.org/p2",
        snapshot_artifact_id="snap-2",
        content_sha256=DIGEST_B,
        locator="bytes:0-80",
        locator_scheme="bytes",
        locator_start=0,
        locator_end=80,
        trust="external_untrusted",
        producer_kind="system",
        producer_tool_invocation_id="inv-1",
        parent_evidence_ids=["ev-1"],
        acquired_at=T0 + timedelta(seconds=12),
    )
    ev_3 = AgentEvidence(
        evidence_id="ev-3",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        source_type="uploaded_document",
        source_uri="uploaded-document://UPLOAD_STORAGE_SENTINEL_UUID",
        snapshot_artifact_id="snap-upload",
        content_sha256=DIGEST_C,
        locator="char:0-64",
        locator_scheme="char",
        locator_start=0,
        locator_end=64,
        trust="user_supplied",
        producer_kind="system",
        producer_tool_invocation_id=None,
        parent_evidence_ids=[],
        acquired_at=T0 + timedelta(seconds=13),
    )
    claim_1 = AgentClaimSupport(
        claim_support_id="cs-1",
        run_id="run-1",
        artifact_id="report-1",
        claim_id="char:0-40",
        organization_id=ORG_A,
        claim_text="CLAIM_TEXT_SENTINEL_ONE",
        status="supported",
        evidence_ids=["ev-1", "ev-2"],
        evidence_count=2,
        absent_evidence_reason=None,
        evaluator_id="fixture.claim_support",
        evaluator_version="1.0.0",
        producer_kind="system",
        explanation="EXPLANATION_EXCERPT_SENTINEL",
        evaluated_at=T0 + timedelta(minutes=2, seconds=5),
        recorded_at=T0 + timedelta(minutes=2, seconds=5),
    )
    claim_2 = AgentClaimSupport(
        claim_support_id="cs-2",
        run_id="run-1",
        artifact_id="report-1",
        claim_id="char:45-90",
        organization_id=ORG_A,
        claim_text="CLAIM_TEXT_SENTINEL_TWO",
        status="unsupported",
        evidence_ids=[],
        evidence_count=0,
        absent_evidence_reason="not_attempted",
        evaluator_id="claim-support-resolver",
        evaluator_version="1.0.0",
        producer_kind="system",
        explanation="EXPLANATION_TWO_SENTINEL",
        evaluated_at=T0 + timedelta(minutes=2, seconds=6),
        recorded_at=T0 + timedelta(minutes=2, seconds=6),
    )
    return RunProvenanceRecords(
        run=run,
        config_snapshot=config_snapshot,
        tasks=(task,),
        attempts=(attempt,),
        tool_invocations=(inv_1, inv_2),
        artifacts=(snap_1, snap_2, snap_upload, report),
        evidence=(ev_1, ev_2, ev_3),
        claim_supports=(claim_1, claim_2),
    )


def _assert_no_dangling_references(doc: dict[str, Any]) -> None:
    activities = set(doc.get("activity", {}))
    entities = set(doc.get("entity", {}))
    agents = set(doc.get("agent", {}))
    all_nodes = activities | entities | agents

    for rel in doc.get("wasGeneratedBy", {}).values():
        assert rel["prov:entity"] in entities
        assert rel["prov:activity"] in activities
    for rel in doc.get("wasDerivedFrom", {}).values():
        assert rel["prov:generatedEntity"] in entities
        assert rel["prov:usedEntity"] in entities
    for rel in doc.get("hadMember", {}).values():
        assert rel["prov:collection"] in entities
        assert rel["prov:entity"] in entities
    for rel in doc.get("wasInfluencedBy", {}).values():
        assert rel["prov:influencee"] in entities
        assert rel["prov:influencer"] in entities
    for rel in doc.get("wasAssociatedWith", {}).values():
        assert rel["prov:activity"] in activities
        assert rel["prov:agent"] in agents
        assert rel["prov:activity"] in all_nodes


def test_build_run_provenance_node_and_relation_counts_and_shape() -> None:
    records = _make_fixture_records()
    doc = build_run_provenance(records)

    assert set(doc) <= PROV_JSON_TOP_LEVEL_KEYS
    assert "prefix" in doc and "cerebro" in doc["prefix"]
    assert "used" not in doc
    assert "wasInformedBy" not in doc

    # Activities: 1 run + 1 attempt + 2 invocations = 4
    assert len(doc["activity"]) == 4
    # Entities: 3 snapshots + 1 report + 3 evidence + 2 claims = 9
    assert len(doc["entity"]) == 9
    # Agents: 1 worker type (literature_review)
    assert len(doc["agent"]) == 1

    # Relations:
    # wasGeneratedBy: ev-1 -> inv-1, ev-2 -> inv-1, report-1 -> run-1 (ev-3 has no producer)
    assert len(doc["wasGeneratedBy"]) == 3
    # wasDerivedFrom: ev-1->snap-1, ev-2->snap-2, ev-3->snap-upload, ev-2->ev-1 = 4
    assert len(doc["wasDerivedFrom"]) == 4
    # hadMember: report-1 -> claim-1, report-1 -> claim-2 = 2
    assert len(doc["hadMember"]) == 2
    # wasInfluencedBy: claim-1 -> ev-1, claim-1 -> ev-2 (claim-2 is not_attempted) = 2
    assert len(doc["wasInfluencedBy"]) == 2
    # wasAssociatedWith: att-1 -> literature_review = 1
    assert len(doc["wasAssociatedWith"]) == 1

    _assert_no_dangling_references(doc)
    # Deterministic across two calls.
    assert build_run_provenance(records) == doc


def test_build_run_provenance_edges_are_real_and_no_inferred_used() -> None:
    doc = build_run_provenance(_make_fixture_records())
    entities = doc["entity"]
    activities = doc["activity"]

    ev_ids = {
        attrs["cerebro:evidence_id"]: node_id
        for node_id, attrs in entities.items()
        if attrs.get("cerebro:evidence_id")
    }
    inv_ids = {
        attrs["cerebro:tool_invocation_id"]: node_id
        for node_id, attrs in activities.items()
        if attrs.get("cerebro:tool_invocation_id")
    }
    claim_ids = {
        attrs["cerebro:claim_id"]: node_id
        for node_id, attrs in entities.items()
        if attrs.get("cerebro:claim_id")
    }

    wgb_pairs = {
        (rel["prov:entity"], rel["prov:activity"])
        for rel in doc["wasGeneratedBy"].values()
    }
    assert (ev_ids["ev-1"], inv_ids["inv-1"]) in wgb_pairs
    assert (ev_ids["ev-2"], inv_ids["inv-1"]) in wgb_pairs
    # ev-3 has no producer_tool_invocation_id.
    assert all(entity != ev_ids["ev-3"] for entity, _ in wgb_pairs)
    # inv-2 input JSON mentions ev-1, and inv-1 input mentions ev-3: neither gets a `used` edge.
    assert "used" not in doc
    assert "wasInformedBy" not in doc
    assert all(activity != inv_ids["inv-2"] for _, activity in wgb_pairs)

    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert wib_pairs == {
        (claim_ids["char:0-40"], ev_ids["ev-1"]),
        (claim_ids["char:0-40"], ev_ids["ev-2"]),
    }

    # not_attempted claim carries status + absent_evidence_reason on the claim node itself.
    not_attempted_attrs = entities[claim_ids["char:45-90"]]
    assert not_attempted_attrs["cerebro:support_status"] == "unsupported"
    assert not_attempted_attrs["cerebro:absent_evidence_reason"] == "not_attempted"
    assert all(inf != claim_ids["char:45-90"] for inf, _ in wib_pairs)


def test_build_run_provenance_two_reports_same_claim_id_stay_distinct() -> None:
    base = _make_fixture_records()
    report_2 = AgentArtifact(
        artifact_id="report-2",
        run_id="run-1",
        task_id="task-1",
        attempt_id="att-1",
        organization_id=ORG_A,
        kind="research_report",
        media_type="application/json",
        storage_uri="memory://artifacts/report-2",
        content_sha256=DIGEST_R2,
        status="final",
        trust="derived_untrusted",
        producer="direct_execution_service",
        producer_kind="system",
        metadata_={"content": "REPORT_2_TEXT_SENTINEL"},
        created_at=T0 + timedelta(minutes=3),
        updated_at=T0 + timedelta(minutes=3),
    )
    claim_r2 = AgentClaimSupport(
        claim_support_id="cs-r2-1",
        run_id="run-1",
        artifact_id="report-2",
        claim_id="char:0-40",
        organization_id=ORG_A,
        claim_text="Second report claim text",
        status="disputed",
        evidence_ids=["ev-1"],
        evidence_count=1,
        absent_evidence_reason=None,
        evaluator_id="fixture.claim_support",
        evaluator_version="1.0.0",
        producer_kind="system",
        explanation="Disputed in report 2",
        evaluated_at=T0 + timedelta(minutes=3, seconds=1),
        recorded_at=T0 + timedelta(minutes=3, seconds=1),
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=(*base.artifacts, report_2),
        evidence=base.evidence,
        claim_supports=(*base.claim_supports, claim_r2),
    )
    doc = build_run_provenance(records)

    same_span_claims = [
        (node_id, attrs)
        for node_id, attrs in doc["entity"].items()
        if attrs.get("cerebro:claim_id") == "char:0-40"
    ]
    assert len(same_span_claims) == 2
    by_artifact = {
        attrs["cerebro:artifact_id"]: node_id for node_id, attrs in same_span_claims
    }
    assert set(by_artifact) == {"report-1", "report-2"}

    reports_by_id = {
        attrs["cerebro:artifact_id"]: node_id
        for node_id, attrs in doc["entity"].items()
        if attrs.get("cerebro:artifact_id") in {"report-1", "report-2"}
        and "cerebro:claim_id" not in attrs
    }
    memberships = {
        (rel["prov:collection"], rel["prov:entity"])
        for rel in doc["hadMember"].values()
    }
    assert (reports_by_id["report-1"], by_artifact["report-1"]) in memberships
    assert (reports_by_id["report-2"], by_artifact["report-2"]) in memberships
    assert (reports_by_id["report-1"], by_artifact["report-2"]) not in memberships
    assert (reports_by_id["report-2"], by_artifact["report-1"]) not in memberships
    _assert_no_dangling_references(doc)


def test_build_run_provenance_all_four_statuses_verbatim_and_no_third_party_terms() -> (
    None
):
    base = _make_fixture_records()
    claims = (
        AgentClaimSupport(
            claim_support_id="cs-s",
            run_id="run-1",
            artifact_id="report-1",
            claim_id="char:0-10",
            organization_id=ORG_A,
            claim_text="Supported claim.",
            status="supported",
            evidence_ids=["ev-1"],
            evidence_count=1,
            absent_evidence_reason=None,
            evaluator_id="eval",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="ok",
            evaluated_at=T0,
            recorded_at=T0,
        ),
        AgentClaimSupport(
            claim_support_id="cs-p",
            run_id="run-1",
            artifact_id="report-1",
            claim_id="char:11-20",
            organization_id=ORG_A,
            claim_text="Partially supported claim.",
            status="partially_supported",
            evidence_ids=["ev-1"],
            evidence_count=1,
            absent_evidence_reason=None,
            evaluator_id="eval",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="ok",
            evaluated_at=T0,
            recorded_at=T0,
        ),
        AgentClaimSupport(
            claim_support_id="cs-d",
            run_id="run-1",
            artifact_id="report-1",
            claim_id="char:21-30",
            organization_id=ORG_A,
            claim_text="Disputed claim.",
            status="disputed",
            evidence_ids=["ev-1", "ev-2"],
            evidence_count=2,
            absent_evidence_reason=None,
            evaluator_id="eval",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="ok",
            evaluated_at=T0,
            recorded_at=T0,
        ),
        AgentClaimSupport(
            claim_support_id="cs-u",
            run_id="run-1",
            artifact_id="report-1",
            claim_id="char:31-40",
            organization_id=ORG_A,
            claim_text="Unsupported refuted claim.",
            status="unsupported",
            evidence_ids=["ev-2"],
            evidence_count=1,
            absent_evidence_reason=None,
            evaluator_id="eval",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="refuted",
            evaluated_at=T0,
            recorded_at=T0,
        ),
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=base.evidence,
        claim_supports=claims,
    )
    doc = build_run_provenance(records)
    serialized = json.dumps(doc)
    statuses = {
        attrs["cerebro:support_status"]
        for attrs in doc["entity"].values()
        if "cerebro:support_status" in attrs
    }
    assert statuses == {"supported", "partially_supported", "disputed", "unsupported"}
    assert "cito:" not in serialized.lower()
    assert "contradict" not in serialized.lower()
    assert "disagreeswith" not in serialized.lower()


def test_build_run_provenance_omits_sensitive_fields_and_strips_userinfo() -> None:
    secret_val = "SUPER_SECRET_CONFIGURED_VALUE_987654"
    base = _make_fixture_records()
    ev_with_secret_query = AgentEvidence(
        evidence_id="ev-1",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        source_type="search_result",
        source_uri=(
            f"https://alice:USERINFO_SENTINEL@papers.example.org/p1?key={secret_val}"
        ),
        snapshot_artifact_id="snap-1",
        content_sha256=DIGEST_A,
        locator="bytes:0-120",
        locator_scheme="bytes",
        locator_start=0,
        locator_end=120,
        trust="external_untrusted",
        producer_kind="system",
        producer_tool_invocation_id="inv-1",
        parent_evidence_ids=[],
        acquired_at=T0 + timedelta(seconds=11),
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(ev_with_secret_query, base.evidence[1], base.evidence[2]),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records, known_secret_values=frozenset({secret_val}))
    serialized = json.dumps(doc)

    for sentinel in (
        "PROMPT_OBJECTIVE_SENTINEL",
        "TASK_INPUT_SENTINEL",
        "JOURNAL_SENTINEL",
        "TOOL_INPUT_SENTINEL",
        "TOOL_OUTPUT_SENTINEL",
        "TOOL_INPUT_2_SENTINEL",
        "TOOL_OUTPUT_2_SENTINEL",
        "STORAGE_URI_SENTINEL_1",
        "STORAGE_URI_SENTINEL_2",
        "UPLOAD_STORAGE_SENTINEL_UUID",
        "uploaded-document://",
        "REPORT_STORAGE_SENTINEL",
        "REPORT_TEXT_SENTINEL",
        "USERINFO_SENTINEL",
        "alice:",
        "CLAIM_TEXT_SENTINEL_ONE",
        "CLAIM_TEXT_SENTINEL_TWO",
        "EXPLANATION_EXCERPT_SENTINEL",
        "EXPLANATION_TWO_SENTINEL",
        "CONFIG_SENTINEL_NEVER_EMIT",
        secret_val,
    ):
        assert sentinel not in serialized, f"Leaked sentinel: {sentinel}"

    # External evidence keeps its cleaned host/path and DOI; upload evidence has no source_uri.
    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["ev-1"]["cerebro:doi"] == "10.1000/xyz123"
    assert ev_by_id["ev-1"]["cerebro:source_uri"].startswith(
        "https://papers.example.org/p1?"
    )
    assert "cerebro:source_uri" not in ev_by_id["ev-3"]

    # Run activity states omitted fields inside cerebro:omitted.
    run_attrs = next(
        attrs
        for attrs in doc["activity"].values()
        if attrs.get("cerebro:run_id") == "run-1"
    )
    assert "excerpt_text" in run_attrs["cerebro:omitted"]
    assert "claim_text" in run_attrs["cerebro:omitted"]
    assert "upload_source_uri" in run_attrs["cerebro:omitted"]


def test_build_run_provenance_enforces_node_bound_with_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = _make_fixture_records()
    # Fixture has 4 activities + 9 entities + 1 agent = 14 nodes.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 14)
    doc = build_run_provenance(records)
    assert len(doc["activity"]) + len(doc["entity"]) + len(doc["agent"]) == 14

    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 13)
    with pytest.raises(ProvenanceTooLargeError) as exc_info:
        build_run_provenance(records)
    err = exc_info.value
    assert err.limit == 13
    assert err.total_nodes == 14
    assert err.counts["total"] == 14
    assert err.counts["runs"] == 1
    assert err.counts["tool_invocations"] == 2
    assert err.counts["evidence"] == 3
    assert err.counts["claims"] == 2
    assert MAX_PROVENANCE_NODES == 5_000


def test_build_run_provenance_rejects_cross_run_rows() -> None:
    base = _make_fixture_records()
    foreign_ev = AgentEvidence(
        evidence_id="ev-other-run",
        run_id="run-other",
        task_id="task-other",
        organization_id=ORG_A,
        source_type="search_result",
        source_uri="https://papers.example.org/other",
        snapshot_artifact_id="snap-1",
        content_sha256=DIGEST_A,
        locator="bytes:0-10",
        locator_scheme="bytes",
        locator_start=0,
        locator_end=10,
        trust="external_untrusted",
        producer_kind="system",
        parent_evidence_ids=[],
        acquired_at=T0,
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, foreign_ev),
        claim_supports=base.claim_supports,
    )
    with pytest.raises(ValueError, match="run-other"):
        build_run_provenance(records)


def test_build_run_provenance_deduplicates_append_only_claim_reevaluations() -> None:
    base = _make_fixture_records()
    earlier = AgentClaimSupport(
        claim_support_id="cs-1-old",
        run_id="run-1",
        artifact_id="report-1",
        claim_id="char:0-40",
        organization_id=ORG_A,
        claim_text="Initial pass text",
        status="unsupported",
        evidence_ids=[],
        evidence_count=0,
        absent_evidence_reason="not_attempted",
        evaluator_id="claim-support-resolver",
        evaluator_version="1.0.0",
        producer_kind="system",
        explanation="Initial pass.",
        evaluated_at=T0 + timedelta(minutes=2),
        recorded_at=T0 + timedelta(minutes=2),
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=base.evidence,
        claim_supports=(base.claim_supports[0], earlier, base.claim_supports[1]),
    )
    doc = build_run_provenance(records)
    claims = [
        attrs
        for attrs in doc["entity"].values()
        if attrs.get("cerebro:claim_id") == "char:0-40"
    ]
    assert len(claims) == 1
    assert claims[0]["cerebro:support_status"] == "supported"
    assert "cerebro:absent_evidence_reason" not in claims[0]


def test_build_run_provenance_omits_unused_top_level_keys_for_minimal_run() -> None:
    doc = build_run_provenance(RunProvenanceRecords(run=_make_run("run-empty")))
    assert set(doc) == {"prefix", "activity"}
    assert len(doc["activity"]) == 1


def test_build_run_provenance_uri_sanitization_and_qname_validity() -> None:
    import re

    qname_re = re.compile(r"^cerebro:[a-z]+\.[A-Za-z0-9._-]+$")
    rel_re = re.compile(r"^_:[a-z]+[0-9]+$")

    base = _make_fixture_records()
    snap_ipv6 = AgentArtifact(
        artifact_id="snap:special/id",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="text/plain",
        storage_uri="file:///tmp/snap-ipv6",
        content_sha256=DIGEST_A,
        status="final",
        trust="external_untrusted",
        producer="fetcher",
        producer_kind="system",
        metadata_={"doi": "10.5555/top-level-doi"},
        created_at=T0,
        updated_at=T0,
    )
    ev_cases = (
        AgentEvidence(
            evidence_id="ev-useronly",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri="https://onlyuser@example.org:8443/path",
            snapshot_artifact_id="snap:special/id",
            content_sha256=DIGEST_A,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
        AgentEvidence(
            evidence_id="ev-ipv6",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri="https://u:p@[2001:db8::1]:8443/user@org/doc",
            snapshot_artifact_id="snap:special/id",
            content_sha256=DIGEST_A,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
        AgentEvidence(
            evidence_id="ev-file-scheme",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri="file:///etc/passwd",
            snapshot_artifact_id="snap:special/id",
            content_sha256=DIGEST_A,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
        AgentEvidence(
            evidence_id="ev-empty-host",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri="https://u:p@",
            snapshot_artifact_id="snap:special/id",
            content_sha256=DIGEST_A,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=(*base.artifacts, snap_ipv6),
        evidence=(*base.evidence, *ev_cases),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records)

    for section in ("activity", "entity", "agent"):
        for node_id in doc.get(section, {}):
            assert qname_re.match(node_id), f"Invalid qname: {node_id}"
    for section in (
        "wasGeneratedBy",
        "wasDerivedFrom",
        "hadMember",
        "wasInfluencedBy",
        "wasAssociatedWith",
    ):
        for rel_id in doc.get(section, {}):
            assert rel_re.match(rel_id), f"Invalid relation id: {rel_id}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["ev-useronly"]["cerebro:source_uri"] == (
        "https://example.org:8443/path"
    )
    assert ev_by_id["ev-useronly"]["cerebro:doi"] == "10.5555/top-level-doi"
    assert ev_by_id["ev-ipv6"]["cerebro:source_uri"] == (
        "https://[2001:db8::1]:8443/user@org/doc"
    )
    assert "cerebro:source_uri" not in ev_by_id["ev-file-scheme"]
    assert "cerebro:source_uri" not in ev_by_id["ev-empty-host"]
    _assert_no_dangling_references(doc)

    # W3C PROV-JSON typed QNames use xsd:QName (not legacy prov:QUALIFIED_NAME).
    for section in ("activity", "entity", "agent"):
        for attrs in doc.get(section, {}).values():
            ptype = attrs["prov:type"]
            typed_values = ptype if isinstance(ptype, list) else [ptype]
            for item in typed_values:
                assert item["type"] == "xsd:QName"


def test_build_run_provenance_hardened_uri_doi_secret_and_edge_cases() -> None:
    from urllib.parse import quote

    fernet_1 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
    fernet_2 = "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB+A/="
    secret_media = "MEDIA_TYPE_SECRET_987654321"
    base = _make_fixture_records()

    snap_secret_mt = AgentArtifact(
        artifact_id="snap-mt",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type=f"text/plain; boundary={secret_media}",
        storage_uri="file:///tmp/snap-mt",
        content_sha256=DIGEST_A,
        status="final",
        trust="external_untrusted",
        producer="fetcher",
        producer_kind="system",
        metadata_={"doi": "https://tokuser@h/10.1/x ABSTRACT leaked prose"},
        created_at=T0,
        updated_at=T0,
    )
    attack_uris = [
        ("ev-data", "data:text/plain,SYNTHETIC_BODY_LEAK"),
        ("ev-s3", "s3://private-bucket/secret-key"),
        ("ev-blob", "blob:file:///etc/shadow"),
        ("ev-bare", "/var/lib/cerebro/secret/file"),
        ("ev-noslash", "http:user:PASS_NOSLASH@host/p"),
        ("ev-oneslash", "https:/reader:PASS_1SLASH@example.org/doc"),
        ("ev-threeslash", "https:///user:PASS_3SLASH@host/p"),
        ("ev-backslash", r"https:\\user:PASS_BSLASH@host\p"),
        ("ev-encoded-at", "https://u:PASS_ENCAT%40host/x"),
        ("ev-bare-at", "user:PASS_BARE@host/p"),
        ("ev-upload-https", "https://upload.example.org/should-be-omitted"),
        ("ev-nested", "https://host.example.org/?next=https://NESTED_TOK@inner.org/x"),
        (
            "ev-fernet-enc",
            f"https://host.example.org/p?k={quote(fernet_2, safe='')}&k2={quote(fernet_2, safe='').lower()}",
        ),
        ("ev-doi-uri", "doi:10.1000/Valid.DOI"),
        ("ev-report-derived", "https://host.example.org/from-report"),
    ]
    extra_evidence = []
    for ev_id, uri in attack_uris:
        is_upload = ev_id == "ev-upload-https"
        snap_id = "report-1" if ev_id == "ev-report-derived" else "snap-mt"
        extra_evidence.append(
            AgentEvidence(
                evidence_id=ev_id,
                run_id="run-1",
                task_id="task-1",
                organization_id=ORG_A,
                source_type="uploaded_document" if is_upload else "web_page",
                source_uri=uri,
                snapshot_artifact_id=snap_id,
                content_sha256=DIGEST_R1 if snap_id == "report-1" else DIGEST_A,
                locator="bytes:0-10",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=10,
                trust="user_supplied" if is_upload else "external_untrusted",
                producer_kind="system",
                parent_evidence_ids=[],
                acquired_at=T0,
            )
        )

    # Foreign/orphan claim artifact_id must never be emitted or counted.
    orphan_claim = AgentClaimSupport(
        claim_support_id="cs-foreign-art",
        run_id="run-1",
        artifact_id="foreign-tenant-report-id-9999",
        claim_id="char:0-10",
        organization_id=ORG_A,
        claim_text="Orphan claim",
        status="unsupported",
        evidence_ids=[],
        evidence_count=0,
        absent_evidence_reason="not_attempted",
        evaluator_id="eval",
        evaluator_version="1.0",
        producer_kind="system",
        explanation="orphan",
        evaluated_at=T0,
        recorded_at=T0,
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=(*base.artifacts, snap_secret_mt),
        evidence=(*base.evidence, *extra_evidence),
        claim_supports=(*base.claim_supports, orphan_claim),
    )
    doc = build_run_provenance(
        records, known_secret_values=frozenset({fernet_1, fernet_2, secret_media})
    )
    serialized = json.dumps(doc)

    for forbidden in (
        secret_media,
        fernet_1,
        fernet_2,
        quote(fernet_2, safe=""),
        quote(fernet_2, safe="").lower(),
        "SYNTHETIC_BODY_LEAK",
        "private-bucket",
        "/etc/shadow",
        "/var/lib/cerebro/secret/file",
        "PASS_NOSLASH",
        "PASS_1SLASH",
        "PASS_3SLASH",
        "PASS_BSLASH",
        "PASS_ENCAT",
        "PASS_BARE",
        "should-be-omitted",
        "NESTED_TOK",
        "ABSTRACT leaked prose",
        "tokuser",
        "foreign-tenant-report-id-9999",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["ev-nested"]["cerebro:source_uri"] == (
        "https://host.example.org/?next=https://inner.org/x"
    )
    assert ev_by_id["ev-doi-uri"]["cerebro:source_uri"] == "doi:10.1000/valid.doi"
    assert "cerebro:doi" not in ev_by_id["ev-doi-uri"]
    assert "cerebro:source_uri" not in ev_by_id["ev-upload-https"]

    # Evidence referencing a report artifact retains its wasDerivedFrom edge.
    report_node = next(
        nid
        for nid, attrs in doc["entity"].items()
        if attrs.get("cerebro:artifact_id") == "report-1"
        and "cerebro:claim_id" not in attrs
    )
    ev_rep_node = next(
        nid
        for nid, attrs in doc["entity"].items()
        if attrs.get("cerebro:evidence_id") == "ev-report-derived"
    )
    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    assert (ev_rep_node, report_node) in wdf_pairs
    _assert_no_dangling_references(doc)


def test_build_run_provenance_dedupes_inputs_tiebreaks_by_id_and_caps_edges() -> None:
    base = _make_fixture_records()
    # Passing duplicate evidence rows must not inflate node count or duplicate edges.
    dup_records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=(*base.tasks, base.tasks[0]),
        attempts=(*base.attempts, base.attempts[0]),
        tool_invocations=(*base.tool_invocations, base.tool_invocations[0]),
        artifacts=(*base.artifacts, base.artifacts[0]),
        evidence=(*base.evidence, base.evidence[0]),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(dup_records, max_nodes=14)
    assert len(doc["activity"]) + len(doc["entity"]) + len(doc["agent"]) == 14
    assert len(doc["wasDerivedFrom"]) == 4

    # Edge cap raises ProvenanceTooLargeError with edge count.
    with pytest.raises(ProvenanceTooLargeError) as exc_info:
        build_run_provenance(base, max_edges=5)
    assert exc_info.value.limit == 5
    assert exc_info.value.counts["edges"] == 12

    # Same timestamps: tie breaks by database UUID id (matching ClaimSupportRepository).
    id_low = uuid.UUID("00000000-0000-0000-0000-000000000001")
    id_high = uuid.UUID("ffffffff-ffff-ffff-ffff-ffffffffffff")
    c_low_id = AgentClaimSupport(
        id=id_low,
        claim_support_id="cs-zzz",
        run_id="run-1",
        artifact_id="report-1",
        claim_id="char:0-40",
        organization_id=ORG_A,
        claim_text="a",
        status="unsupported",
        evidence_ids=[],
        evidence_count=0,
        absent_evidence_reason="not_attempted",
        evaluator_id="e",
        evaluator_version="1",
        producer_kind="system",
        explanation="e",
        evaluated_at=T0,
        recorded_at=T0,
    )
    c_high_id = AgentClaimSupport(
        id=id_high,
        claim_support_id="cs-aaa",
        run_id="run-1",
        artifact_id="report-1",
        claim_id="char:0-40",
        organization_id=ORG_A,
        claim_text="a",
        status="supported",
        evidence_ids=["ev-1"],
        evidence_count=1,
        absent_evidence_reason=None,
        evaluator_id="e",
        evaluator_version="1",
        producer_kind="system",
        explanation="e",
        evaluated_at=T0,
        recorded_at=T0,
    )
    tie_records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=base.evidence,
        claim_supports=(c_high_id, c_low_id),
    )
    tie_doc = build_run_provenance(tie_records)
    claim_attrs = next(
        attrs
        for attrs in tie_doc["entity"].values()
        if attrs.get("cerebro:claim_id") == "char:0-40"
    )
    assert claim_attrs["cerebro:support_status"] == "supported"


def test_build_run_provenance_round2_hardening_repros(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from urllib.parse import quote

    base = _make_fixture_records()
    fernet_mixed = "BBBB+CCCC/DDDD=="
    short_secret = "OVERLAP_SECRET"
    long_secret = "OVERLAP_SECRET_SUFFIX_999"
    worker_secret = "WORKER_SECRET_TOKEN_777"

    quad_encoded = fernet_mixed
    for _ in range(4):
        quad_encoded = quote(quad_encoded, safe="")

    snap_bad_doi = AgentArtifact(
        artifact_id="snap-bad-doi",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type=f"text/plain; a={long_secret}; b={quote(fernet_mixed, safe='')}",
        storage_uri="file:///tmp/snap-bad-doi",
        content_sha256=DIGEST_A,
        status="final",
        trust="external_untrusted",
        producer="fetcher",
        producer_kind="system",
        metadata_={"doi": "10.1000/https://tok@h/x"},
        created_at=T0,
        updated_at=T0,
    )
    secret_worker_task = AgentRunTask(
        task_id="task-secret-worker",
        run_id="run-1",
        organization_id=ORG_A,
        task_key="sw",
        task_type="research",
        objective="obj",
        idempotency_key="sw-idem",
        assigned_worker_type=f"worker-{worker_secret}",
        status="succeeded",
        created_at=T0,
        updated_at=T0,
    )
    tricky_uris = [
        ("ev-plus-enc", "https://host.example.org/p?k=BBBB+CCCC%2FDDDD%3D%3D"),
        ("ev-quad-enc", f"https://host.example.org/p?k={quad_encoded}"),
        (
            "ev-amp-pass",
            "https://host.example.org/?next=https%3A%2F%2Fuser%3Ap%26AMP_PASS%40host",
        ),
        (
            "ev-double-nested",
            "https://host.example.org/?next=https%253A%252F%252Fuser%253ADBL_PASS%2540host",
        ),
        ("ev-schemerel", "https://host.example.org/?next=//user:REL_PASS@host/p"),
        (
            "ev-oneslash-path",
            "https://host.example.org/web/2020/https:/user:ONE_PASS@host",
        ),
        ("ev-doi-nested", "doi:10.1000/https://DOI_TOK@h/x"),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=uri,
            snapshot_artifact_id="snap-bad-doi",
            content_sha256=DIGEST_A,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri in tricky_uris
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=(*base.tasks, secret_worker_task),
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=(*base.artifacts, snap_bad_doi),
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(
        records,
        known_secret_values=frozenset(
            {fernet_mixed, short_secret, long_secret, worker_secret}
        ),
    )
    serialized = json.dumps(doc)
    for forbidden in (
        fernet_mixed,
        "BBBB+CCCC",
        "SUFFIX_999",
        short_secret,
        long_secret,
        worker_secret,
        "AMP_PASS",
        "DBL_PASS",
        "REL_PASS",
        "ONE_PASS",
        "DOI_TOK",
        "tok@h",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    # Edge cap must fail BEFORE _build_relations allocates any relation dicts.
    def _fail_if_built(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("_build_relations ran despite exceeding edge cap")

    monkeypatch.setattr(run_provenance, "_build_relations", _fail_if_built)
    with pytest.raises(ProvenanceTooLargeError):
        build_run_provenance(base, max_edges=5)


def test_build_run_provenance_round3_query_creds_nested_links_and_parent_scoping() -> (
    None
):
    base = _make_fixture_records()
    kind_secret = "KIND_SECRET_VALUE_888"
    stype_secret = "STYPE_SECRET_VALUE_777"

    snap_secret_kind = AgentArtifact(
        artifact_id="snap-kind-secret",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        kind=f"kind-{kind_secret}",
        media_type="text/plain",
        storage_uri="file:///tmp/snap-ks",
        content_sha256=DIGEST_A,
        status="final",
        trust="external_untrusted",
        producer="fetcher",
        producer_kind="system",
        metadata_={},
        created_at=T0,
        updated_at=T0,
    )
    orphan_inv = AgentToolInvocation(
        tool_invocation_id="inv-orphan-parent",
        run_id="run-1",
        task_id="FOREIGN_TASK_ID_999",
        attempt_id="FOREIGN_ATTEMPT_ID_999",
        organization_id=ORG_A,
        tool_name="mcp.academic_search",
        tool_version="1.0.0",
        status="succeeded",
        capability_scope="plan-issued:mcp.academic_search",
        idempotency_key="inv-orphan-idem",
        input={},
        input_trust="user_supplied",
        input_sha256=DIGEST_A,
        output={},
        output_trust="external_untrusted",
        output_sha256=DIGEST_B,
        capability_decision_effect="allow",
        capability_grant_id="grant-orphan",
        request_fingerprint=DIGEST_C,
        producer_kind="system",
        requested_at=T0,
        completed_at=T0,
    )
    uri_cases = [
        (
            "ev-bearer-q",
            "https://papers.example.org/p?ref=1&access_token=OPAQUE_BEARER_123&X-Amz-Signature=SIG_XYZ#access_token=FRAG_TOK_999",
        ),
        (
            "ev-nested-signed",
            "https://papers.example.org/r?ref=2&next=https%3A%2F%2Fs3.example.org%2Fobj%3FX-Amz-Signature%3DNESTED_SIG_456",
        ),
        ("ev-triple-slash", "https://h.org/?n=https:///u:PW1@i.org/x"),
        (
            "ev-triple-slash-enc",
            "https://h.org/?n=https%3A%2F%2F%2Fu%3APW2%40i.org%2Fx",
        ),
        ("ev-bslash-nested", "https://h.org/?n=https:%5C%5Cu:PW3@i.org"),
        ("ev-noslash-nested", "https://h.org/?n=https:u:PW4@i.org"),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type=f"type-{stype_secret}",
            source_uri=uri,
            snapshot_artifact_id="snap-kind-secret",
            content_sha256=DIGEST_A,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri in uri_cases
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=(*base.tool_invocations, orphan_inv),
        artifacts=(*base.artifacts, snap_secret_kind),
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(
        records, known_secret_values=frozenset({kind_secret, stype_secret})
    )
    serialized = json.dumps(doc)
    for forbidden in (
        "OPAQUE_BEARER_123",
        "SIG_XYZ",
        "NESTED_SIG_456",
        "FRAG_TOK_999",
        "PW1",
        "PW2",
        "PW3",
        "PW4",
        kind_secret,
        stype_secret,
        "FOREIGN_TASK_ID_999",
        "FOREIGN_ATTEMPT_ID_999",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert "ref=1" in ev_by_id["ev-bearer-q"]["cerebro:source_uri"]
    for dropped in (
        "ev-triple-slash",
        "ev-triple-slash-enc",
        "ev-bslash-nested",
        "ev-noslash-nested",
    ):
        assert "cerebro:source_uri" not in ev_by_id[dropped]


class _FakePgOrderSession:
    def __init__(
        self,
        events: list[str],
        *,
        in_tx: bool,
        isolation: str = "read committed",
        preset_org: str | None = None,
    ) -> None:
        from contextlib import nullcontext

        self._events = events
        self._in_tx = in_tx
        self._isolation = isolation
        self._preset_org = preset_org
        self.no_autoflush = nullcontext()

    def get_bind(self) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

    def in_transaction(self) -> bool:
        return self._in_tx

    async def rollback(self) -> None:
        self._events.append("rollback")
        self._in_tx = False
        self._isolation = "read committed"

    async def connection(
        self, *, execution_options: dict[str, Any] | None = None
    ) -> Any:
        from types import SimpleNamespace

        iso = (execution_options or {}).get("isolation_level")
        if iso is not None:
            self._events.append(f"connection:{iso}")
            self._isolation = str(iso).lower()
        self._in_tx = True
        return SimpleNamespace()

    async def execute(self, stmt: Any, params: Any = None) -> Any:
        from types import SimpleNamespace

        sql = str(stmt)
        if "transaction_isolation" in sql:
            return SimpleNamespace(scalar_one_or_none=lambda: self._isolation)
        if "current_setting" in sql:
            return SimpleNamespace(scalar_one_or_none=lambda: self._preset_org)
        self._events.append(f"execute:{params}")
        self._in_tx = True
        return SimpleNamespace()


@pytest.mark.asyncio
async def test_run_read_service_provenance_postgres_repeatable_read_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api.routes.runs import _provenance_service
    from src.api.services.run_read_service import RunReadService
    from src.core.claims import _provenance_loader
    from src.core.claims._provenance_loader import ProvenanceSnapshotIsolationError
    from src.middleware.tenant_context import TenantContext

    events: list[str] = []

    async def _fake_load(conn: Any, spec: Any) -> RunProvenanceRecords:
        events.append("load")
        return _make_fixture_records()

    monkeypatch.setattr(_provenance_loader, "_load_records_on_connection", _fake_load)

    # Route-owned scope resets the empty get_tenant_context transaction into
    # REPEATABLE READ + RLS, preserves it during the load, and closes it once
    # records are detached.
    route_sess = _FakePgOrderSession(events, in_tx=True)
    route_svc = await _provenance_service(
        tenant_context=TenantContext(user_id="u-1", organization_id=str(ORG_A)),
        session=route_sess,  # type: ignore[arg-type]
    )
    doc = await route_svc.provenance("run-1")
    assert "prefix" in doc
    assert events == [
        "rollback",
        "connection:REPEATABLE READ",
        f"execute:{{'organization_id': '{ORG_A}'}}",
        "load",
        "rollback",
    ]
    assert not route_sess.in_transaction()

    # Direct service call with a clean session opens REPEATABLE READ without
    # installing a tenant GUC (preserving deny-all on unscoped sessions) and
    # ends its loader-owned transaction in finally.
    events.clear()
    clean_sess = _FakePgOrderSession(events, in_tx=False)
    clean_svc = RunReadService(
        clean_sess,
        str(ORG_A),  # type: ignore[arg-type]
    )
    doc_clean = await clean_svc.provenance("run-1")
    assert "prefix" in doc_clean
    assert events == [
        "connection:REPEATABLE READ",
        "load",
        "rollback",
    ]
    assert not clean_sess.in_transaction()

    # Clean session already scoped to ORG_A via after_begin keeps ORG_A (no set_config overwrite)
    # and ends its loader-owned transaction in finally.
    events.clear()
    other_org = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    scoped_sess = _FakePgOrderSession(events, in_tx=False, preset_org=str(ORG_A))
    scoped_svc = RunReadService(
        scoped_sess,
        other_org,  # type: ignore[arg-type]
    )
    await scoped_svc.provenance("run-1")
    assert events == ["connection:REPEATABLE READ", "load", "rollback"]
    assert not scoped_sess.in_transaction()

    # Direct service call with a caller-owned active REPEATABLE READ tx preserves it.
    events.clear()
    active_rr = RunReadService(
        _FakePgOrderSession(events, in_tx=True, isolation="repeatable read"),
        str(ORG_A),  # type: ignore[arg-type]
    )
    doc_active = await active_rr.provenance("run-1")
    assert "prefix" in doc_active
    assert events == ["load"]

    # Direct service call with a caller-owned active READ COMMITTED tx fails closed.
    events.clear()
    active_rc = RunReadService(
        _FakePgOrderSession(events, in_tx=True, isolation="read committed"),
        str(ORG_A),  # type: ignore[arg-type]
    )
    with pytest.raises(ProvenanceSnapshotIsolationError):
        await active_rc.provenance("run-1")
    assert events == []


def test_build_run_provenance_redacts_swift_temp_url_sig_direct_and_nested() -> None:
    base = _make_fixture_records()
    cases = [
        (
            "ev-swift-direct",
            "https://swift.example.org/v1/AUTH_acc/c/obj?temp_url_sig=SWIFT_DIRECT_SIG_111&temp_url_expires=1900000000",
        ),
        (
            "ev-swift-nested",
            "https://proxy.example.org/r?ref=7&next=https%3A%2F%2Fswift.example.org%2Fv1%2FAUTH_acc%2Fc%2Fobj%3Ftemp_url_sig%3DSWIFT_NESTED_SIG_222%26temp_url_expires%3D1900000000",
        ),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri in cases
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records)
    serialized = json.dumps(doc)
    assert "SWIFT_DIRECT_SIG_111" not in serialized
    assert "SWIFT_NESTED_SIG_222" not in serialized

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert (
        "temp_url_expires=1900000000"
        in ev_by_id["ev-swift-direct"]["cerebro:source_uri"]
    )
    assert "ref=7" in ev_by_id["ev-swift-nested"]["cerebro:source_uri"]


def test_build_run_provenance_doi_secret_case_and_semicolon_query_credentials() -> None:
    mixed_secret = "MiXeD_CaSe_SeCrEt_98765"
    base = _make_fixture_records()
    snap_mixed_doi = AgentArtifact(
        artifact_id="snap-mixed-doi",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="text/plain",
        storage_uri="file:///tmp/snap-mixed-doi",
        content_sha256=DIGEST_A,
        status="final",
        trust="external_untrusted",
        producer="fetcher",
        producer_kind="system",
        metadata_={"doi": f"https://doi.org/10.1000/{mixed_secret}"},
        created_at=T0,
        updated_at=T0,
    )
    snap_lower_doi = AgentArtifact(
        artifact_id="snap-lower-doi",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="text/plain",
        storage_uri="file:///tmp/snap-lower-doi",
        content_sha256=DIGEST_B,
        status="final",
        trust="external_untrusted",
        producer="fetcher",
        producer_kind="system",
        metadata_={"bibliography": {"doi": f"10.1000/{mixed_secret.lower()}"}},
        created_at=T0,
        updated_at=T0,
    )
    cases = [
        ("ev-doi-mixed", f"doi:10.1000/{mixed_secret}", "snap-mixed-doi"),
        ("ev-doi-lower", f"doi:10.1000/{mixed_secret.lower()}", "snap-lower-doi"),
        (
            "ev-doi-semicolon-cred",
            "doi:10.1000/paper;access_token=DOI_SEMI_TOK_111",
            "snap-2",
        ),
        (
            "ev-semi-query",
            "https://papers.example.org/p?ref=1;access_token=SEMI_ACCESS_222;temp_url_sig=SEMI_SIG_333",
            "snap-2",
        ),
        (
            "ev-semi-frag",
            "https://papers.example.org/p#ref=1;api_key=SEMI_FRAG_KEY_444",
            "snap-2",
        ),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=uri,
            snapshot_artifact_id=snap_id,
            content_sha256=DIGEST_A,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri, snap_id in cases
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=(*base.artifacts, snap_mixed_doi, snap_lower_doi),
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records, known_secret_values=frozenset({mixed_secret}))
    serialized = json.dumps(doc)
    for forbidden in (
        mixed_secret,
        mixed_secret.lower(),
        "DOI_SEMI_TOK_111",
        "SEMI_ACCESS_222",
        "SEMI_SIG_333",
        "SEMI_FRAG_KEY_444",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert "cerebro:doi" not in ev_by_id["ev-doi-mixed"]
    assert "cerebro:source_uri" not in ev_by_id["ev-doi-mixed"]
    assert "cerebro:doi" not in ev_by_id["ev-doi-lower"]
    assert "cerebro:source_uri" not in ev_by_id["ev-doi-lower"]
    assert "ref=1" in ev_by_id["ev-semi-query"]["cerebro:source_uri"]


def test_build_run_provenance_uri_bypass_cluster_and_fail_closed_decoding() -> None:
    from urllib.parse import quote

    base = _make_fixture_records()
    bearer_tok = "eyJhbGciOiJIUzI1NiJ9.payload_token_123456.signature_part"

    # 2-hop chained signed URL (a -> b -> s3)
    inner_signed = "https://s3.example.org/obj?X-Amz-Signature=CHAINED_AMZ_SIG_111"
    mid_redirect = f"https://b.example.org/r?next={quote(inner_signed, safe='')}"
    chained_uri = f"https://a.example.org/r?ref=1&next={quote(mid_redirect, safe='')}"

    # 3-layer encoded nested signed URL (converges in 3 rounds)
    triple_nested = "https://swift.example.org/obj?temp_url_sig=TRIPLE_SWIFT_SIG_222"
    for _ in range(3):
        triple_nested = quote(triple_nested, safe="")
    triple_uri = f"https://a.example.org/r?ref=2&next={triple_nested}"

    # 4-layer encoded URI (non-converging -> must fail closed even with no known secrets)
    quad_nested = "https://s3.example.org/obj?temp_url_sig=QUAD_NONCONV_SIG_333"
    for _ in range(4):
        quad_nested = quote(quad_nested, safe="")
    nonconv_uri = f"https://a.example.org/r?next={quad_nested}"
    nonconv_path_uri = f"https://a.example.org/p/{quad_nested}"
    nonconv_doi_uri = f"doi:10.1000/{quad_nested}"

    cases = [
        (
            "ev-frag-path-cookie",
            "https://app.example.org/#/cb?cookie=FRAG_COOKIE_111&page=2",
        ),
        (
            "ev-frag-path-sig",
            "https://app.example.org/#/oauth/cb?sig=FRAG_SIG_222&state=ok",
        ),
        (
            "ev-frag-path-enc",
            "https://app.example.org/#/cb%3Fcookie%3DFRAG_ENC_COOKIE_333",
        ),
        ("ev-chained-signed", chained_uri),
        ("ev-triple-signed", triple_uri),
        ("ev-nonconv-query", nonconv_uri),
        ("ev-nonconv-path", nonconv_path_uri),
        ("ev-nonconv-doi", nonconv_doi_uri),
        (
            "ev-enc-kv-val",
            "https://app.example.org/p?ref=3&params=access_token%3DENC_KV_TOK_444",
        ),
        (
            "ev-enc-kv-amp",
            "https://app.example.org/p?ref=4%26api_key%3DENC_AMP_KEY_555",
        ),
        (
            "ev-enc-kv-noeq",
            "https://app.example.org/p?access_token%3DENC_NOEQ_TOK_666",
        ),
        (
            "ev-enc-kv-path",
            "https://app.example.org/p/access_token%3DENC_PATH_TOK_777",
        ),
        (
            "ev-matrix-path",
            "https://app.example.org/api;jsessionid=MATRIX_JSESS_888;v=2/doc",
        ),
        (
            "ev-matrix-enc",
            "https://app.example.org/api%3Btoken%3DMATRIX_ENC_TOK_999/doc",
        ),
        (
            "ev-bearer-pct20",
            f"https://app.example.org/p?ref=5&h=Bearer%20{bearer_tok}",
        ),
        (
            "ev-bearer-plus",
            f"https://app.example.org/p?ref=6&h=Bearer+{bearer_tok}",
        ),
        (
            "ev-bearer-dbl",
            f"https://app.example.org/p?h=Bearer%2520{bearer_tok}",
        ),
        (
            "ev-bearer-path",
            f"https://app.example.org/Bearer%20{bearer_tok}",
        ),
        (
            "ev-bearer-frag",
            f"https://app.example.org/#Bearer%20{bearer_tok}",
        ),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri in cases
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    # No known_secret_values: all protections must still hold and fail closed.
    doc = build_run_provenance(records)
    serialized = json.dumps(doc)

    for forbidden in (
        "FRAG_COOKIE_111",
        "FRAG_SIG_222",
        "FRAG_ENC_COOKIE_333",
        "CHAINED_AMZ_SIG_111",
        "TRIPLE_SWIFT_SIG_222",
        "QUAD_NONCONV_SIG_333",
        "ENC_KV_TOK_444",
        "ENC_AMP_KEY_555",
        "ENC_NOEQ_TOK_666",
        "ENC_PATH_TOK_777",
        "MATRIX_JSESS_888",
        "MATRIX_ENC_TOK_999",
        bearer_tok,
        "payload_token_123456",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    # Non-converging URIs fail closed (omitted completely).
    assert "cerebro:source_uri" not in ev_by_id["ev-nonconv-query"]
    assert "cerebro:source_uri" not in ev_by_id["ev-nonconv-path"]
    assert "cerebro:source_uri" not in ev_by_id["ev-nonconv-doi"]
    assert "cerebro:source_uri" not in ev_by_id["ev-frag-path-enc"]
    assert "cerebro:source_uri" not in ev_by_id["ev-enc-kv-noeq"]
    assert "cerebro:source_uri" not in ev_by_id["ev-enc-kv-path"]
    assert "cerebro:source_uri" not in ev_by_id["ev-matrix-enc"]
    assert "cerebro:source_uri" not in ev_by_id["ev-bearer-path"]
    assert "cerebro:source_uri" not in ev_by_id["ev-bearer-frag"]
    # Benign parts of cleanly redacted URIs survive.
    assert "page=2" in ev_by_id["ev-frag-path-cookie"]["cerebro:source_uri"]
    assert "v=2/doc" in ev_by_id["ev-matrix-path"]["cerebro:source_uri"]
    assert "ref=5" in ev_by_id["ev-bearer-pct20"]["cerebro:source_uri"]


def test_secret_matcher_equal_length_overlapping_secrets_are_hash_seed_deterministic() -> (
    None
):
    import os
    import subprocess
    import sys

    s_a = "AAAA1111BBBB"
    s_b = "1111BBBBCCCC"
    assert len(s_a) == len(s_b)

    from src.core.claims import _provenance_redaction as prov_redaction

    matcher = prov_redaction._SecretMatcher.build(frozenset({s_a, s_b}))
    assert matcher.raw_longest_first == (s_b, s_a)

    script = (
        "from src.core.claims._provenance_redaction import _SecretMatcher\n"
        "m = _SecretMatcher.build(frozenset({'AAAA1111BBBB', '1111BBBBCCCC'}))\n"
        "print(m.raw_longest_first, m.redact_text('pre-AAAA1111BBBBCCCC-post'))\n"
    )
    outputs = set()
    for seed in ("1", "2", "42", "99999"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "CEREBRO_DISABLE_DOTENV": "1"}
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        outputs.add(proc.stdout.strip())
    assert len(outputs) == 1
    out = next(iter(outputs))
    assert out == "('1111BBBBCCCC', 'AAAA1111BBBB') pre-[REDACTED]-post"


def test_build_run_provenance_rejects_too_short_known_secrets() -> None:
    records = _make_fixture_records()
    for bad in (frozenset({""}), frozenset({"a"}), frozenset({"1234567"})):
        with pytest.raises(ValueError, match="too short"):
            build_run_provenance(records, known_secret_values=bad)

    # Exactly 8 characters (MIN_REDACTABLE_SECRET_LENGTH) is accepted.
    doc = build_run_provenance(records, known_secret_values=frozenset({"12345678"}))
    assert "prefix" in doc


def test_build_run_provenance_edge_limit_counts_only_emitted_edges() -> None:
    base = _make_fixture_records()
    ev_2 = base.evidence[1]
    ev_2_unresolved = AgentEvidence(
        evidence_id=ev_2.evidence_id,
        run_id=ev_2.run_id,
        task_id=ev_2.task_id,
        organization_id=ev_2.organization_id,
        source_type=ev_2.source_type,
        source_uri=ev_2.source_uri,
        snapshot_artifact_id=ev_2.snapshot_artifact_id,
        content_sha256=ev_2.content_sha256,
        locator=ev_2.locator,
        locator_scheme=ev_2.locator_scheme,
        locator_start=ev_2.locator_start,
        locator_end=ev_2.locator_end,
        trust=ev_2.trust,
        producer_kind=ev_2.producer_kind,
        producer_tool_invocation_id=ev_2.producer_tool_invocation_id,
        parent_evidence_ids=["ev-1", "ev-1", "ev-2", "missing-parent-id"],
        acquired_at=ev_2.acquired_at,
    )
    claim_1 = base.claim_supports[0]
    claim_1_unresolved = AgentClaimSupport(
        claim_support_id=claim_1.claim_support_id,
        run_id=claim_1.run_id,
        artifact_id=claim_1.artifact_id,
        claim_id=claim_1.claim_id,
        organization_id=claim_1.organization_id,
        claim_text=claim_1.claim_text,
        status=claim_1.status,
        evidence_ids=["ev-1", "ev-1", "ev-2", "missing-evidence-id"],
        evidence_count=4,
        absent_evidence_reason=claim_1.absent_evidence_reason,
        evaluator_id=claim_1.evaluator_id,
        evaluator_version=claim_1.evaluator_version,
        producer_kind=claim_1.producer_kind,
        explanation=claim_1.explanation,
        evaluated_at=claim_1.evaluated_at,
        recorded_at=claim_1.recorded_at,
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(base.evidence[0], ev_2_unresolved, base.evidence[2]),
        claim_supports=(claim_1_unresolved, base.claim_supports[1]),
    )
    doc = build_run_provenance(records, max_edges=12)
    emitted = sum(
        len(doc.get(section, {}))
        for section in (
            "wasGeneratedBy",
            "wasDerivedFrom",
            "hadMember",
            "wasInfluencedBy",
            "wasAssociatedWith",
        )
    )
    assert emitted == 12
    _assert_no_dangling_references(doc)

    with pytest.raises(ProvenanceTooLargeError) as exc_info:
        build_run_provenance(records, max_edges=11)
    assert exc_info.value.counts["edges"] == 12


def test_build_run_provenance_redacts_azure_functions_code_query_param() -> None:
    base = _make_fixture_records()
    cases = [
        (
            "ev-az-direct",
            "https://myfunc.azurewebsites.net/api/fetch?code=AZURE_FUNC_DIRECT_KEY_111&ref=1",
        ),
        (
            "ev-az-upper",
            "https://myfunc.azurewebsites.net/api/fetch?CODE=AZURE_FUNC_UPPER_KEY_222&ref=2",
        ),
        (
            "ev-az-nested",
            "https://proxy.example.org/r?ref=3&next=https%3A%2F%2Fmyfunc.azurewebsites.net%2Fapi%2Ffetch%3Fcode%3DAZURE_FUNC_NESTED_KEY_333",
        ),
        (
            "ev-az-semi-frag",
            "https://myfunc.azurewebsites.net/api/fetch?ref=4;code=AZURE_FUNC_SEMI_KEY_444#/cb?code=AZURE_FUNC_FRAG_KEY_555",
        ),
        (
            "ev-benign-code-suffix",
            "https://papers.example.org/search?country_code=US&status_code=200",
        ),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri in cases
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records)
    serialized = json.dumps(doc)
    for forbidden in (
        "AZURE_FUNC_DIRECT_KEY_111",
        "AZURE_FUNC_UPPER_KEY_222",
        "AZURE_FUNC_NESTED_KEY_333",
        "AZURE_FUNC_SEMI_KEY_444",
        "AZURE_FUNC_FRAG_KEY_555",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["ev-az-direct"]["cerebro:source_uri"] == (
        "https://myfunc.azurewebsites.net/api/fetch?code=[REDACTED]&ref=1"
    )
    assert "ref=3" in ev_by_id["ev-az-nested"]["cerebro:source_uri"]
    assert "ref=4" in ev_by_id["ev-az-semi-frag"]["cerebro:source_uri"]
    assert ev_by_id["ev-benign-code-suffix"]["cerebro:source_uri"] == (
        "https://papers.example.org/search?country_code=US&status_code=200"
    )


def test_build_run_provenance_suppresses_configured_secret_variants_in_doi_resolver_urls() -> (
    None
):
    from urllib.parse import quote

    from src.core.acquisition.search_result import RetrievedSource

    mixed_secret = "MiXeD_CaSe_SeCrEt_98765"
    special_secret = "MiXeD+CaSe/SeCrEt_43210"
    base = _make_fixture_records()

    retrieved_uri = RetrievedSource(doi=f"10.1000/{mixed_secret.lower()}").uri()
    assert retrieved_uri == f"https://doi.org/10.1000/{mixed_secret.lower()}"

    encoded_lower_special = quote(special_secret.lower(), safe="")
    cases = [
        ("ev-doi-https-lower", retrieved_uri),
        ("ev-doi-https-exact", f"https://doi.org/10.1000/{mixed_secret}"),
        ("ev-doi-https-upper", f"https://DOI.ORG/10.1000/{mixed_secret.upper()}"),
        ("ev-doi-http-dx", f"http://dx.doi.org/10.1000/{mixed_secret.lower()}"),
        (
            "ev-doi-https-pct",
            "https://doi.org/10.1000/mixed%5fcase%5fsecret%5f98765",
        ),
        (
            "ev-doi-https-special",
            f"https://doi.org/10.1000/{encoded_lower_special}",
        ),
        (
            "ev-doi-nested-lower",
            f"https://proxy.example.org/r?next={quote(retrieved_uri, safe='')}",
        ),
        ("ev-doi-https-benign", "https://doi.org/10.1000/benign.paper.2026"),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri in cases
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(
        records, known_secret_values=frozenset({mixed_secret, special_secret})
    )
    serialized = json.dumps(doc)
    for forbidden in (
        mixed_secret,
        mixed_secret.lower(),
        mixed_secret.upper(),
        special_secret,
        special_secret.lower(),
        encoded_lower_special,
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    for suppressed in (
        "ev-doi-https-lower",
        "ev-doi-https-exact",
        "ev-doi-https-upper",
        "ev-doi-http-dx",
        "ev-doi-https-pct",
        "ev-doi-https-special",
        "ev-doi-nested-lower",
    ):
        assert "cerebro:source_uri" not in ev_by_id[suppressed]
    assert ev_by_id["ev-doi-https-benign"]["cerebro:source_uri"] == (
        "https://doi.org/10.1000/benign.paper.2026"
    )


def test_build_run_provenance_emits_only_canonical_span_for_uploaded_document_locators() -> (
    None
):
    from src.core.acquisition.resolution import resolve

    base = _make_fixture_records()
    doc_bytes = (
        b"Confidential Restructuring Plan\n"
        b"Executive compensation details and board minutes.\n"
        b"Line three\nLine four\nLine five\n"
    )
    annotated_locator = "char:0-31|heading:Confidential_Restructuring_Plan|page:2"

    extra_ev = [
        AgentEvidence(
            evidence_id="ev-upload-heading",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="uploaded_document",
            source_uri="uploaded-document://11111111-1111-1111-1111-111111111111",
            snapshot_artifact_id="snap-upload",
            content_sha256=DIGEST_C,
            locator=annotated_locator,
            locator_scheme="char",
            locator_start=0,
            locator_end=31,
            trust="user_supplied",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
        AgentEvidence(
            evidence_id="ev-upload-uri-only",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri="uploaded-document://22222222-2222-2222-2222-222222222222",
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:10-40|xpath:/doc/sec[1]|sheet:Executive_Comp",
            locator_scheme="bytes",
            locator_start=10,
            locator_end=40,
            trust="user_supplied",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
        AgentEvidence(
            evidence_id="ev-upload-snap-only",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri="https://internal.example.org/opaque",
            snapshot_artifact_id="snap-upload",
            content_sha256=DIGEST_C,
            locator="line:1-5|css:div.SecretBoardTitle",
            locator_scheme="line",
            locator_start=1,
            locator_end=5,
            trust="user_supplied",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
        AgentEvidence(
            evidence_id="ev-upload-bad-annotation",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="uploaded_document",
            source_uri="uploaded-document://33333333-3333-3333-3333-333333333333",
            snapshot_artifact_id="snap-upload",
            content_sha256=DIGEST_C,
            locator="char:5-20|heading:Secret Heading With Spaces",
            locator_scheme="char",
            locator_start=5,
            locator_end=20,
            trust="user_supplied",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
        AgentEvidence(
            evidence_id="ev-upload-unparseable",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="uploaded_document",
            source_uri="uploaded-document://44444444-4444-4444-4444-444444444444",
            snapshot_artifact_id="snap-upload",
            content_sha256=DIGEST_C,
            locator="corrupt-RAW_DOCUMENT_EXCERPT_LEAK",
            locator_scheme="invalid",
            locator_start=0,
            locator_end=0,
            trust="user_supplied",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
        AgentEvidence(
            evidence_id="ev-external-heading",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri="https://papers.example.org/public-paper",
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="char:0-31|heading:Public_Section",
            locator_scheme="char",
            locator_start=0,
            locator_end=31,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        ),
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records)
    serialized = json.dumps(doc)

    for forbidden in (
        "Confidential_Restructuring_Plan",
        "Executive_Comp",
        "SecretBoardTitle",
        "Secret Heading With Spaces",
        "RAW_DOCUMENT_EXCERPT_LEAK",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["ev-upload-heading"]["cerebro:locator"] == "char:0-31"
    assert resolve(ev_by_id["ev-upload-heading"]["cerebro:locator"], doc_bytes) == (
        resolve(annotated_locator, doc_bytes)
    )
    assert ev_by_id["ev-upload-uri-only"]["cerebro:locator"] == "bytes:10-40"
    assert ev_by_id["ev-upload-snap-only"]["cerebro:locator"] == "line:1-5"
    assert ev_by_id["ev-upload-bad-annotation"]["cerebro:locator"] == "char:5-20"
    assert "cerebro:locator" not in ev_by_id["ev-upload-unparseable"]
    assert (
        ev_by_id["ev-external-heading"]["cerebro:locator"]
        == "char:0-31|heading:Public_Section"
    )


def test_build_run_provenance_redacts_azure_apim_and_functions_key_params() -> None:
    from urllib.parse import quote

    base = _make_fixture_records()
    nested_apim = quote(
        "https://apim.example.org/v1/search?subscription-key=AZ_APIM_NESTED_111",
        safe="",
    )
    nested_ocp = quote(
        "https://apim.example.org/v1/search?Ocp-Apim-Subscription-Key=AZ_OCP_NESTED_222",
        safe="",
    )
    nested_func = quote(
        "https://func.azurewebsites.net/api/run?x-functions-key=AZ_FUNC_NESTED_333",
        safe="",
    )
    dbl_nested_apim = quote(nested_apim, safe="")

    cases = [
        (
            "ev-apim-sub-direct",
            "https://apim.example.org/v1/data?subscription-key=AZ_APIM_SUB_DIRECT_1&ref=1",
        ),
        (
            "ev-apim-sub-upper",
            "https://apim.example.org/v1/data?SUBSCRIPTION-KEY=AZ_APIM_SUB_UPPER_2&ref=2",
        ),
        (
            "ev-apim-ocp-direct",
            "https://apim.example.org/v1/data?Ocp-Apim-Subscription-Key=AZ_APIM_OCP_DIRECT_3&ref=3",
        ),
        (
            "ev-apim-ocp-snake",
            "https://apim.example.org/v1/data?ocp_apim_subscription_key=AZ_APIM_OCP_SNAKE_4&ref=4",
        ),
        (
            "ev-func-xkey-direct",
            "https://func.azurewebsites.net/api/run?x-functions-key=AZ_FUNC_XKEY_DIRECT_5&ref=5",
        ),
        (
            "ev-func-xkey-upper",
            "https://func.azurewebsites.net/api/run?X-Functions-Key=AZ_FUNC_XKEY_UPPER_6&ref=6",
        ),
        (
            "ev-func-singular-key",
            "https://func.azurewebsites.net/api/run?x-function-key=AZ_FUNC_SINGULAR_7&ref=7",
        ),
        (
            "ev-apim-nested",
            f"https://proxy.example.org/r?ref=8&next={nested_apim}",
        ),
        (
            "ev-ocp-nested",
            f"https://proxy.example.org/r?ref=9&next={nested_ocp}",
        ),
        (
            "ev-func-nested",
            f"https://proxy.example.org/r?ref=10&next={nested_func}",
        ),
        (
            "ev-apim-dbl-nested",
            f"https://proxy.example.org/r?ref=11&next={dbl_nested_apim}",
        ),
        (
            "ev-apim-matrix",
            "https://apim.example.org/v1;subscription-key=AZ_APIM_MATRIX_12;v=2/items",
        ),
        (
            "ev-ocp-matrix",
            "https://apim.example.org/v1;Ocp-Apim-Subscription-Key=AZ_OCP_MATRIX_13;v=3/items",
        ),
        (
            "ev-func-matrix",
            "https://func.azurewebsites.net/api;x-functions-key=AZ_FUNC_MATRIX_14;v=4/run",
        ),
        (
            "ev-ocp-enc-matrix",
            "https://apim.example.org/v1%3BOcp-Apim-Subscription-Key%3DAZ_OCP_ENCMATRIX_15/items",
        ),
        (
            "ev-apim-frag",
            "https://apim.example.org/#/cb?Ocp-Apim-Subscription-Key=AZ_OCP_FRAG_16&page=1",
        ),
        (
            "ev-func-frag",
            "https://func.azurewebsites.net/#/cb?x-functions-key=AZ_FUNC_FRAG_17&page=2",
        ),
        (
            "ev-apim-frag-bare",
            "https://apim.example.org/#subscription-key=AZ_SUB_FRAGBARE_18&page=3",
        ),
        (
            "ev-apim-semi",
            "https://apim.example.org/v1?ref=19;subscription-key=AZ_SUB_SEMI_19;x-functions-key=AZ_FUNC_SEMI_20",
        ),
        (
            "ev-enc-keyname",
            "https://apim.example.org/v1?subscription%2Dkey=AZ_SUB_ENCKEY_21&x%2Dfunctions%2Dkey=AZ_FUNC_ENCKEY_22&ref=21",
        ),
        (
            "ev-benign-params",
            "https://apim.example.org/v1/data?subscription_id=sub-123&function_name=fetch&sort_key=asc",
        ),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri in cases
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records)
    serialized = json.dumps(doc)
    for forbidden in (
        "AZ_APIM_NESTED_111",
        "AZ_OCP_NESTED_222",
        "AZ_FUNC_NESTED_333",
        "AZ_APIM_SUB_DIRECT_1",
        "AZ_APIM_SUB_UPPER_2",
        "AZ_APIM_OCP_DIRECT_3",
        "AZ_APIM_OCP_SNAKE_4",
        "AZ_FUNC_XKEY_DIRECT_5",
        "AZ_FUNC_XKEY_UPPER_6",
        "AZ_FUNC_SINGULAR_7",
        "AZ_APIM_MATRIX_12",
        "AZ_OCP_MATRIX_13",
        "AZ_FUNC_MATRIX_14",
        "AZ_OCP_ENCMATRIX_15",
        "AZ_OCP_FRAG_16",
        "AZ_FUNC_FRAG_17",
        "AZ_SUB_FRAGBARE_18",
        "AZ_SUB_SEMI_19",
        "AZ_FUNC_SEMI_20",
        "AZ_SUB_ENCKEY_21",
        "AZ_FUNC_ENCKEY_22",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["ev-apim-sub-direct"]["cerebro:source_uri"] == (
        "https://apim.example.org/v1/data?subscription-key=[REDACTED]&ref=1"
    )
    assert ev_by_id["ev-apim-ocp-direct"]["cerebro:source_uri"] == (
        "https://apim.example.org/v1/data?Ocp-Apim-Subscription-Key=[REDACTED]&ref=3"
    )
    assert ev_by_id["ev-func-xkey-direct"]["cerebro:source_uri"] == (
        "https://func.azurewebsites.net/api/run?x-functions-key=[REDACTED]&ref=5"
    )
    assert "v=2/items" in ev_by_id["ev-apim-matrix"]["cerebro:source_uri"]
    assert "v=4/run" in ev_by_id["ev-func-matrix"]["cerebro:source_uri"]
    assert "page=1" in ev_by_id["ev-apim-frag"]["cerebro:source_uri"]
    assert "page=2" in ev_by_id["ev-func-frag"]["cerebro:source_uri"]
    assert "cerebro:source_uri" not in ev_by_id["ev-ocp-enc-matrix"]
    assert ev_by_id["ev-benign-params"]["cerebro:source_uri"] == (
        "https://apim.example.org/v1/data?subscription_id=sub-123&function_name=fetch&sort_key=asc"
    )


def test_build_run_provenance_normalizes_malformed_json_edge_arrays_like_sql() -> None:
    base = _make_fixture_records()
    # Single-char evidence id catches accidental string character iteration.
    ev_char = AgentEvidence(
        evidence_id="e",
        run_id="run-1",
        task_id="task-1",
        organization_id=ORG_A,
        source_type="search_result",
        source_uri="https://papers.example.org/char-id",
        snapshot_artifact_id="snap-2",
        content_sha256=DIGEST_B,
        locator="bytes:0-10",
        locator_scheme="bytes",
        locator_start=0,
        locator_end=10,
        trust="external_untrusted",
        producer_kind="system",
        parent_evidence_ids=[],
        acquired_at=T0,
    )
    malformed_parents: list[tuple[str, Any]] = [
        ("ev-mal-dict", {"ev-1": True, "e": 1}),
        ("ev-mal-int", 42),
        ("ev-mal-bool", True),
        ("ev-mal-str", "ev-1"),
        ("ev-mal-mixed", ["ev-1", {"bad": 1}, ["nested"], 123, True, None, "ev-1"]),
    ]
    extra_ev = [
        ev_char,
        *[
            AgentEvidence(
                evidence_id=ev_id,
                run_id="run-1",
                task_id="task-1",
                organization_id=ORG_A,
                source_type="search_result",
                source_uri=f"https://papers.example.org/{ev_id}",
                snapshot_artifact_id="snap-2",
                content_sha256=DIGEST_B,
                locator="bytes:0-10",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=10,
                trust="external_untrusted",
                producer_kind="system",
                parent_evidence_ids=raw_parents,
                acquired_at=T0,
            )
            for ev_id, raw_parents in malformed_parents
        ],
    ]
    malformed_claims: list[tuple[str, str, Any]] = [
        ("cs-mal-dict", "char:100-110", {"ev-1": True}),
        ("cs-mal-int", "char:111-120", 99),
        ("cs-mal-str", "char:121-130", "ev-1"),
        (
            "cs-mal-mixed",
            "char:131-140",
            ["ev-1", {"nested": 1}, ["nested"], 7, False, None, "ev-1"],
        ),
    ]
    extra_claims = [
        AgentClaimSupport(
            claim_support_id=cs_id,
            run_id="run-1",
            artifact_id="report-1",
            claim_id=claim_id,
            organization_id=ORG_A,
            claim_text="Malformed claim",
            status="supported",
            evidence_ids=raw_ev_ids,
            evidence_count=1,
            absent_evidence_reason=None,
            evaluator_id="eval",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="ok",
            evaluated_at=T0,
            recorded_at=T0,
        )
        for cs_id, claim_id, raw_ev_ids in malformed_claims
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=(*base.claim_supports, *extra_claims),
    )

    # Base 12 edges + 6 snapshot edges for extra_ev + 1 valid mixed parent edge
    # + 4 hadMember edges for extra_claims + 1 valid mixed claim edge = 24 exact edges.
    doc = build_run_provenance(records, max_edges=24)
    emitted = sum(
        len(doc.get(section, {}))
        for section in (
            "wasGeneratedBy",
            "wasDerivedFrom",
            "hadMember",
            "wasInfluencedBy",
            "wasAssociatedWith",
        )
    )
    assert emitted == 24
    _assert_no_dangling_references(doc)

    entities = doc["entity"]
    ev_nodes = {
        attrs["cerebro:evidence_id"]: node_id
        for node_id, attrs in entities.items()
        if "cerebro:evidence_id" in attrs
    }
    claim_nodes = {
        attrs["cerebro:claim_id"]: node_id
        for node_id, attrs in entities.items()
        if "cerebro:claim_id" in attrs
    }
    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    # Only ev-mal-mixed derives from ev-1; dict/int/bool/str emit zero parent edges.
    assert (ev_nodes["ev-mal-mixed"], ev_nodes["ev-1"]) in wdf_pairs
    for no_parent in ("ev-mal-dict", "ev-mal-int", "ev-mal-bool", "ev-mal-str"):
        assert (ev_nodes[no_parent], ev_nodes["ev-1"]) not in wdf_pairs
        assert (ev_nodes[no_parent], ev_nodes["e"]) not in wdf_pairs

    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert (claim_nodes["char:131-140"], ev_nodes["ev-1"]) in wib_pairs
    for no_ev_claim in ("char:100-110", "char:111-120", "char:121-130"):
        assert all(inf != claim_nodes[no_ev_claim] for inf, _ in wib_pairs)

    with pytest.raises(ProvenanceTooLargeError) as exc_info:
        build_run_provenance(records, max_edges=23)
    assert exc_info.value.counts["edges"] == 24


def test_configured_secret_values_extracts_url_query_and_authority_passwords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.dialects.postgresql import asyncpg as sa_asyncpg
    from sqlalchemy.engine.url import make_url

    from src.core.config import settings
    from src.core.secret_settings import configured_secret_values

    db_url = (
        "postgresql+asyncpg://research@localhost:5432/research_db"
        "?ssl=require&password=Query%2BDb+Pass_111"
    )
    # Prove SQLAlchemy's asyncpg dialect accepts and uses the query password.
    _, connect_kwargs = sa_asyncpg.dialect().create_connect_args(make_url(db_url))
    assert connect_kwargs["password"] == "Query+Db Pass_111"

    monkeypatch.setattr(settings, "DATABASE_URL", db_url)
    monkeypatch.setenv(
        "MAINTENANCE_DATABASE_URL",
        "postgresql+asyncpg://maint:Auth%20Pass_222@localhost:5432/research_db"
        "?password=Maint%2BPass_333",
    )
    monkeypatch.setenv(
        "EVAL_RUN_DATABASE_URL",
        "postgresql+asyncpg://eval@localhost:5432/eval_db?foo=1;PASSWORD=Eval%20Pass_444",
    )
    monkeypatch.setattr(
        settings,
        "REDIS_URL",
        "redis://localhost:6379/0?password=Redis_Query_555&passwd=short7",
    )
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://[::1/bad")

    secrets = configured_secret_values()
    for expected in (
        "Query%2BDb+Pass_111",
        "Query+Db+Pass_111",
        "Query+Db Pass_111",
        "Auth%20Pass_222",
        "Auth Pass_222",
        "Maint%2BPass_333",
        "Maint+Pass_333",
        "Eval%20Pass_444",
        "Eval Pass_444",
        "Redis_Query_555",
    ):
        assert expected in secrets, f"Missing password variant: {expected}"
    assert "short7" not in secrets


def test_configured_secret_values_retains_semicolon_query_and_hash_authority_passwords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.dialects.postgresql import asyncpg as sa_asyncpg
    from sqlalchemy.engine.url import make_url

    from src.core.config import settings
    from src.core.secret_settings import configured_secret_values

    semi_url = (
        "postgresql+asyncpg://research@localhost:5432/research_db"
        "?ssl=require&password=DbSemi;Pass%2B8842+end"
    )
    hash_url = (
        "postgresql+asyncpg://research:DbHash#Pass%2B8842@localhost:5432/research_db"
    )
    qhash_url = (
        "postgresql+asyncpg://research@localhost:5432/research_db"
        "?password=QueryHash#Pass_9911"
    )
    multi_url = (
        "postgresql+asyncpg://research@localhost:5432/research_db"
        "?password=FirstMulti_1111&password=Second;Multi_2222"
    )

    _, semi_kw = sa_asyncpg.dialect().create_connect_args(make_url(semi_url))
    assert semi_kw["password"] == "DbSemi;Pass+8842 end"
    _, hash_kw = sa_asyncpg.dialect().create_connect_args(make_url(hash_url))
    assert hash_kw["password"] == "DbHash#Pass+8842"
    _, qhash_kw = sa_asyncpg.dialect().create_connect_args(make_url(qhash_url))
    assert qhash_kw["password"] == "QueryHash#Pass_9911"

    monkeypatch.setattr(settings, "DATABASE_URL", semi_url)
    monkeypatch.setenv("MAINTENANCE_DATABASE_URL", hash_url)
    monkeypatch.setenv("EVAL_RUN_DATABASE_URL", qhash_url)
    monkeypatch.setattr(settings, "REDIS_URL", multi_url)

    secrets = configured_secret_values()
    for expected in (
        "DbSemi;Pass+8842 end",
        "DbSemi;Pass%2B8842+end",
        "DbSemi;Pass+8842+end",
        "DbHash#Pass+8842",
        "DbHash#Pass%2B8842",
        "QueryHash#Pass_9911",
        "FirstMulti_1111",
        "Second;Multi_2222",
    ):
        assert expected in secrets, f"Missing password variant: {expected}"


def test_configured_secret_values_collects_redis_ssl_password_and_avoids_db_query_hash_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import redis.connection
    from sqlalchemy.dialects.postgresql import asyncpg as sa_asyncpg
    from sqlalchemy.engine.url import make_url

    from src.core.config import settings
    from src.core.secret_settings import configured_secret_values

    redis_tls_url = (
        "rediss://localhost:6379/0?ssl_cert_reqs=required"
        "&ssl_password=RedisTls%2BPass+7741"
    )
    redis_env_url = "rediss://localhost:6379/0?ssl_password=RedisEnvTls_5521#ignored"
    db_qhash_url = (
        "postgresql+asyncpg://research@localhost:5432/research_db"
        "?password=literature#DbSecret_9911"
    )
    maint_qhash_url = (
        "postgresql+asyncpg://maint@localhost:5432/research_db"
        "?ssl=require&password=papers_example#MaintSecret_8822"
    )

    assert redis.connection.parse_url(redis_tls_url)["ssl_password"] == (
        "RedisTls+Pass 7741"
    )
    assert redis.connection.parse_url(redis_env_url)["ssl_password"] == (
        "RedisEnvTls_5521"
    )
    _, db_kw = sa_asyncpg.dialect().create_connect_args(make_url(db_qhash_url))
    assert db_kw["password"] == "literature#DbSecret_9911"

    monkeypatch.setattr(settings, "REDIS_URL", redis_tls_url)
    monkeypatch.setenv("REDIS_URL", redis_env_url)
    monkeypatch.setattr(settings, "DATABASE_URL", db_qhash_url)
    monkeypatch.setenv("MAINTENANCE_DATABASE_URL", maint_qhash_url)

    secrets = configured_secret_values()
    for expected in (
        "RedisTls%2BPass+7741",
        "RedisTls+Pass+7741",
        "RedisTls+Pass 7741",
        "RedisEnvTls_5521",
        "literature#DbSecret_9911",
        "papers_example#MaintSecret_8822",
    ):
        assert expected in secrets, f"Missing expected secret: {expected}"

    for false_positive in ("literature", "papers_example", "RedisEnvTls_5521#ignored"):
        assert false_positive not in secrets, (
            f"False-positive prefix/fragment collected as secret: {false_positive}"
        )


def test_build_run_provenance_redacts_saml_oauth_oidc_cas_params_and_bare_jwts() -> (
    None
):
    import base64
    from urllib.parse import quote

    def _b64u(raw: bytes, *, pad: bool = False) -> str:
        encoded = base64.urlsafe_b64encode(raw).decode("ascii")
        return encoded if pad else encoded.rstrip("=")

    def _jwt(
        header: bytes, payload: bytes, sig: str, *, sep: str = ".", pad: bool = False
    ) -> str:
        return sep.join((_b64u(header, pad=pad), _b64u(payload, pad=pad), sig))

    base = _make_fixture_records()
    jar_payload_b64 = _b64u(b'{"iss":"app1","sub":"JAR_SECRET_10"}')
    jar_jwt = _jwt(
        b'{"alg":"RS256","typ":"JWT"}',
        b'{"iss":"app1","sub":"JAR_SECRET_10"}',
        "JAR_SIG_SECRET_10",
    )
    ws_jwt = _jwt(b'{ "alg": "RS256" }', b'{"sub":"WS_JWT_11"}', "WS_JWT_SIG_11")
    lead_ws_jwt = _jwt(b' {"alg":"HS256"}', b'{"sub":"LEADWS_12"}', "LEADWS_SIG_12")
    dot_prefixed_jwt = _jwt(
        b'{"alg":"HS256"}', b'{"sub":"DOT_JWT_13"}', "DOT_JWT_SIG_13"
    )
    padded_jwt = _jwt(
        b'{"alg":"HS256"}',
        b'{"sub":"PAD_JWT_14"}',
        "PAD_JWT_SIG_14==",
        pad=True,
    )
    encdot_jwt = _jwt(
        b'{"alg":"HS256"}',
        b'{"sub":"ENCDOT_15"}',
        "ENC_DOT_SIG_15",
        sep="%2E",
    )
    path_jwt = _jwt(b'{"alg":"RS256"}', b'{"sub":"PATH_JWT_16"}', "PATH_JWT_SIG_16")
    frag_bare_jwt = _jwt(
        b'{"alg":"RS256"}', b'{"sub":"FRAG_JWT_17"}', "FRAG_JWT_SIG_17"
    )
    noeq_jwt = _jwt(b'{"alg":"RS256"}', b'{"sub":"NOEQ_JWT_18"}', "NOEQ_JWT_SIG_18")
    doi_jwt = _jwt(b'{"alg":"RS256"}', b'{"sub":"DOI_JWT_19"}', "DOI_JWT_SIG_19")
    semi_jwt = _jwt(b'{"alg":"RS256"}', b'{"sub":"SEMI_JWT_20"}', "SEMI_JWT_SIG_20")
    frag_q_jwt = _jwt(b'{"alg":"RS256"}', b'{"sub":"FRAGQUERY_21"}', "FRAGQ_JWT_SIG_21")
    matrix_jwt = _jwt(
        b'{"alg":"RS256"}', b'{"sub":"MATRIX_JWT_22"}', "MATRIX_JWT_SIG_22"
    )
    nested_jar_jwt = _jwt(
        b'{"alg":"RS256"}', b'{"sub":"NESTED_JAR_23"}', "NESTED_JAR_SIG_23"
    )
    unsecured_payload_b64 = _b64u(b'{"sub":"UNSECURED_JWT_24"}')
    unsecured_jwt = _jwt(b'{"alg":"none"}', b'{"sub":"UNSECURED_JWT_24"}', "")
    dir_jwe = ".".join(
        (
            _b64u(b'{"alg":"dir","enc":"A256GCM"}'),
            "",
            "IV_SECRET_25",
            "CIPHER_SECRET_25",
            "TAG_SECRET_25",
        )
    )

    nested_saml = quote(
        "https://sso.example.org/acs?SAMLResponse=SAML_NESTED_1&client_assertion=CA_NESTED_1",
        safe="",
    )
    nested_oidc = quote(
        "https://idp.example.org/logout?id_token_hint=IDHINT_NESTED_2"
        "&access_token_hint=ACCHINT_NESTED_2&assertion=ASSERT_NESTED_2",
        safe="",
    )
    nested_cas_art = quote(
        "https://cas.example.org/cb?ticket=ST_NESTED_3&SAMLart=SAMLART_NESTED_3",
        safe="",
    )
    nested_jar = quote(
        f"https://idp.example.org/authorize?request={nested_jar_jwt}&client_id=app1",
        safe="",
    )
    dbl_nested_saml = quote(
        quote("https://sso.example.org/acs?SAMLResponse=SAML_DBL_4", safe=""),
        safe="",
    )
    dbl_nested_jar = quote(nested_jar, safe="")
    triple_nested_ticket = "https://cas.example.org/cb?ticket=ST_TRIPLE_5"
    for _ in range(3):
        triple_nested_ticket = quote(triple_nested_ticket, safe="")
    quad_nonconv_saml = "https://sso.example.org/acs?SAMLResponse=SAML_QUAD_6"
    for _ in range(4):
        quad_nonconv_saml = quote(quad_nonconv_saml, safe="")

    benign_uri = (
        "https://idp.example.org/authorize"
        "?client_assertion_type=urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
        "&response_type=authorization_flow&login_hint=researcher&search_hint=papers"
        "&request=summary&article=42&start=1&ticket_id=SUP-99&ticket_number=100"
        "&version=1.2.3&file=report.2026.final"
    )

    cases = [
        (
            "ev-client-assertion",
            "https://idp.example.org/token?client_assertion=OAUTH_CA_DIRECT_1&ref=1",
        ),
        (
            "ev-client-assertion-upper",
            "https://idp.example.org/token?CLIENT-ASSERTION=OAUTH_CA_UPPER_2&ref=2",
        ),
        (
            "ev-saml-response",
            "https://sso.example.org/acs?SAMLResponse=SAML_RESP_DIRECT_3&RelayState=home",
        ),
        (
            "ev-saml-response-snake",
            "https://sso.example.org/acs?saml_response=SAML_RESP_SNAKE_4&ref=4",
        ),
        (
            "ev-assertion",
            "https://idp.example.org/token?assertion=BARE_ASSERT_DIRECT_5&ref=5",
        ),
        (
            "ev-id-token-hint",
            "https://idp.example.org/logout?id_token_hint=OIDC_IDHINT_6&state=bye",
        ),
        (
            "ev-access-token-hint",
            "https://idp.example.org/introspect?access_token_hint=OIDC_ACCHINT_7&ref=7",
        ),
        (
            "ev-samlart",
            "https://sso.example.org/acs?SAMLart=SAML_ART_DIRECT_8&RelayState=r8",
        ),
        (
            "ev-cas-ticket",
            "https://cas.example.org/serviceValidate?ticket=ST-CAS-DIRECT-9&service=https://app.example.org/app",
        ),
        (
            "ev-jar-jwt",
            f"https://idp.example.org/authorize?client_id=app1&request={jar_jwt}&scope=openid",
        ),
        (
            "ev-ws-jwt",
            f"https://idp.example.org/authorize?payload={ws_jwt}&ref=11",
        ),
        (
            "ev-lead-ws-jwt",
            f"https://idp.example.org/authorize?payload={lead_ws_jwt}&ref=12",
        ),
        (
            "ev-dot-prefixed-jwt",
            f"https://idp.example.org/authorize?payload=prefix123.{dot_prefixed_jwt}&ref=13",
        ),
        (
            "ev-padded-jwt",
            f"https://idp.example.org/authorize?request={padded_jwt}&ref=14",
        ),
        (
            "ev-encdot-jwt",
            f"https://idp.example.org/authorize?request={encdot_jwt}&ref=15",
        ),
        ("ev-path-jwt", f"https://idp.example.org/auth/{path_jwt}/cb"),
        (
            "ev-unsecured-jwt",
            f"https://idp.example.org/authorize?request={unsecured_jwt}&ref=24",
        ),
        (
            "ev-dir-jwe",
            f"https://idp.example.org/authorize?request={dir_jwe}&ref=25",
        ),
        ("ev-frag-bare-jwt", f"https://idp.example.org/#{frag_bare_jwt}"),
        ("ev-noeq-jwt", f"https://idp.example.org/p?{noeq_jwt}"),
        ("ev-doi-jwt", f"doi:10.1000/{doi_jwt}"),
        ("ev-nested-saml", f"https://proxy.example.org/r?ref=30&next={nested_saml}"),
        ("ev-nested-oidc", f"https://proxy.example.org/r?ref=31&next={nested_oidc}"),
        ("ev-nested-cas", f"https://proxy.example.org/r?ref=32&next={nested_cas_art}"),
        ("ev-nested-jar", f"https://proxy.example.org/r?ref=33&next={nested_jar}"),
        (
            "ev-dbl-nested-saml",
            f"https://proxy.example.org/r?ref=34&next={dbl_nested_saml}",
        ),
        (
            "ev-dbl-nested-jar",
            f"https://proxy.example.org/r?ref=35&next={dbl_nested_jar}",
        ),
        (
            "ev-triple-ticket",
            f"https://proxy.example.org/r?ref=36&next={triple_nested_ticket}",
        ),
        (
            "ev-quad-nonconv-saml",
            f"https://proxy.example.org/r?next={quad_nonconv_saml}",
        ),
        (
            "ev-enc-keys",
            "https://sso.example.org/cb?client%5Fassertion=ENCKEY_CA_40"
            "&SAML%52esponse=ENCKEY_SAML_40&id%5Ftoken%5Fhint=ENCKEY_IDH_40"
            "&SAML%61rt=ENCKEY_ART_40&tick%65t=ENCKEY_TKT_40&ref=40",
        ),
        (
            "ev-semi-sso",
            f"https://sso.example.org/cb?ref=41;client_assertion=SEMI_CA_41;"
            f"SAMLResponse=SEMI_SAML_41;ticket=SEMI_TKT_41;request={semi_jwt}",
        ),
        (
            "ev-frag-query-sso",
            f"https://sso.example.org/#/cb?SAMLart=FRAGQ_ART_42"
            f"&id_token_hint=FRAGQ_IDH_42&request={frag_q_jwt}&page=1",
        ),
        (
            "ev-frag-bare-sso",
            "https://sso.example.org/#assertion=FRAGB_ASSERT_43"
            "&access_token_hint=FRAGB_ACCH_43&tab=2",
        ),
        (
            "ev-matrix-sso",
            f"https://sso.example.org/sso;ticket=MAT_TKT_44;SAMLResponse=MAT_SAML_44;"
            f"request={matrix_jwt};v=3/acs",
        ),
        (
            "ev-enc-matrix-sso",
            "https://sso.example.org/sso%3Bclient_assertion%3DENCMAT_CA_45/acs",
        ),
        (
            "ev-frag-matrix-sso",
            "https://sso.example.org/#/sso;ticket=FRAGMAT_TKT_46;v=4?page=2",
        ),
        ("ev-benign-sso", benign_uri),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri in cases
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records)
    serialized = json.dumps(doc)

    for forbidden in (
        "OAUTH_CA_DIRECT_1",
        "OAUTH_CA_UPPER_2",
        "SAML_RESP_DIRECT_3",
        "SAML_RESP_SNAKE_4",
        "BARE_ASSERT_DIRECT_5",
        "OIDC_IDHINT_6",
        "OIDC_ACCHINT_7",
        "SAML_ART_DIRECT_8",
        "ST-CAS-DIRECT-9",
        "JAR_SIG_SECRET_10",
        jar_payload_b64,
        "WS_JWT_SIG_11",
        "LEADWS_SIG_12",
        "DOT_JWT_SIG_13",
        "PAD_JWT_SIG_14",
        "ENC_DOT_SIG_15",
        "PATH_JWT_SIG_16",
        "FRAG_JWT_SIG_17",
        "NOEQ_JWT_SIG_18",
        "DOI_JWT_SIG_19",
        "SEMI_JWT_SIG_20",
        "FRAGQ_JWT_SIG_21",
        "MATRIX_JWT_SIG_22",
        "NESTED_JAR_SIG_23",
        unsecured_payload_b64,
        "IV_SECRET_25",
        "CIPHER_SECRET_25",
        "TAG_SECRET_25",
        "SAML_NESTED_1",
        "CA_NESTED_1",
        "IDHINT_NESTED_2",
        "ACCHINT_NESTED_2",
        "ASSERT_NESTED_2",
        "ST_NESTED_3",
        "SAMLART_NESTED_3",
        "SAML_DBL_4",
        "ST_TRIPLE_5",
        "SAML_QUAD_6",
        "ENCKEY_CA_40",
        "ENCKEY_SAML_40",
        "ENCKEY_IDH_40",
        "ENCKEY_ART_40",
        "ENCKEY_TKT_40",
        "SEMI_CA_41",
        "SEMI_SAML_41",
        "SEMI_TKT_41",
        "FRAGQ_ART_42",
        "FRAGQ_IDH_42",
        "FRAGB_ASSERT_43",
        "FRAGB_ACCH_43",
        "MAT_TKT_44",
        "MAT_SAML_44",
        "ENCMAT_CA_45",
        "FRAGMAT_TKT_46",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["ev-client-assertion"]["cerebro:source_uri"] == (
        "https://idp.example.org/token?client_assertion=[REDACTED]&ref=1"
    )
    assert ev_by_id["ev-saml-response"]["cerebro:source_uri"] == (
        "https://sso.example.org/acs?SAMLResponse=[REDACTED]&RelayState=home"
    )
    assert ev_by_id["ev-assertion"]["cerebro:source_uri"] == (
        "https://idp.example.org/token?assertion=[REDACTED]&ref=5"
    )
    assert ev_by_id["ev-id-token-hint"]["cerebro:source_uri"] == (
        "https://idp.example.org/logout?id_token_hint=[REDACTED]&state=bye"
    )
    assert ev_by_id["ev-access-token-hint"]["cerebro:source_uri"] == (
        "https://idp.example.org/introspect?access_token_hint=[REDACTED]&ref=7"
    )
    assert ev_by_id["ev-samlart"]["cerebro:source_uri"] == (
        "https://sso.example.org/acs?SAMLart=[REDACTED]&RelayState=r8"
    )
    assert ev_by_id["ev-cas-ticket"]["cerebro:source_uri"] == (
        "https://cas.example.org/serviceValidate?ticket=[REDACTED]&service=https://app.example.org/app"
    )
    assert ev_by_id["ev-jar-jwt"]["cerebro:source_uri"] == (
        "https://idp.example.org/authorize?client_id=app1&request=[REDACTED]&scope=openid"
    )
    assert "ref=11" in ev_by_id["ev-ws-jwt"]["cerebro:source_uri"]
    assert "ref=12" in ev_by_id["ev-lead-ws-jwt"]["cerebro:source_uri"]
    assert "ref=13" in ev_by_id["ev-dot-prefixed-jwt"]["cerebro:source_uri"]
    assert "ref=14" in ev_by_id["ev-padded-jwt"]["cerebro:source_uri"]
    assert "ref=15" in ev_by_id["ev-encdot-jwt"]["cerebro:source_uri"]
    assert ev_by_id["ev-unsecured-jwt"]["cerebro:source_uri"] == (
        "https://idp.example.org/authorize?request=[REDACTED]&ref=24"
    )
    assert ev_by_id["ev-dir-jwe"]["cerebro:source_uri"] == (
        "https://idp.example.org/authorize?request=[REDACTED]&ref=25"
    )
    assert "ref=30" in ev_by_id["ev-nested-saml"]["cerebro:source_uri"]
    assert "ref=33" in ev_by_id["ev-nested-jar"]["cerebro:source_uri"]
    assert "ref=40" in ev_by_id["ev-enc-keys"]["cerebro:source_uri"]
    assert "ref=41" in ev_by_id["ev-semi-sso"]["cerebro:source_uri"]
    assert "page=1" in ev_by_id["ev-frag-query-sso"]["cerebro:source_uri"]
    assert "tab=2" in ev_by_id["ev-frag-bare-sso"]["cerebro:source_uri"]
    assert "v=3/acs" in ev_by_id["ev-matrix-sso"]["cerebro:source_uri"]
    assert "v=4?page=2" in ev_by_id["ev-frag-matrix-sso"]["cerebro:source_uri"]

    for dropped in (
        "ev-path-jwt",
        "ev-frag-bare-jwt",
        "ev-noeq-jwt",
        "ev-doi-jwt",
        "ev-quad-nonconv-saml",
        "ev-enc-matrix-sso",
    ):
        assert "cerebro:source_uri" not in ev_by_id[dropped], (
            f"Expected fail-closed omission for {dropped}"
        )

    assert ev_by_id["ev-benign-sso"]["cerebro:source_uri"] == benign_uri


def test_build_run_provenance_redacts_oauth_device_pkce_and_verifier_params() -> None:
    from urllib.parse import quote

    base = _make_fixture_records()
    nested_device = quote(
        "https://idp.example.org/token?device_code=NESTED_DEV_24&grant_type=device",
        safe="",
    )
    nested_user = quote(
        "https://idp.example.org/device?user_code=NESTED_USR_25&step=1",
        safe="",
    )
    nested_pkce = quote(
        "https://idp.example.org/token?code_verifier=NESTED_CV_26&client_id=app1",
        safe="",
    )
    nested_oauth1 = quote(
        "https://oauth.example.org/cb?oauth_verifier=NESTED_OV_27&oauth_version=1.0",
        safe="",
    )
    dbl_nested_device = quote(
        quote("https://idp.example.org/token?device_code=DBL_DEV_28", safe=""),
        safe="",
    )
    triple_nested_ov = "https://oauth.example.org/cb?oauth_verifier=TRIPLE_OV_29"
    for _ in range(3):
        triple_nested_ov = quote(triple_nested_ov, safe="")
    quad_nonconv_cv = "https://idp.example.org/token?code_verifier=QUAD_CV_30"
    for _ in range(4):
        quad_nonconv_cv = quote(quad_nonconv_cv, safe="")

    benign_oauth_uri = (
        "https://idp.example.org/device"
        "?code_challenge=E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        "&code_challenge_method=S256"
        "&verification_uri=https://idp.example.org/activate"
        "&country_code=US&status_code=200&error_code=none"
        "&device_id=dev-42&device_type=terminal&device_code_expires_in=600"
        "&user_id=u-9&user_code_format=8-char"
        "&oauth_version=1.0&oauth_signature_method=HMAC-SHA1"
        "&oauth_nonce=nonce-123&oauth_timestamp=1700000000"
        "&oauth_callback=https://app.example.org/cb"
        "&verifier=orcid&verifier_method=pkce"
    )

    cases = [
        (
            "ev-device-code",
            "https://idp.example.org/token?device_code=OAUTH_DEVCODE_DIRECT_1&ref=1",
        ),
        (
            "ev-user-code",
            "https://idp.example.org/device?user_code=OAUTH_USERCODE_DIRECT_2&ref=2",
        ),
        (
            "ev-code-verifier",
            "https://idp.example.org/token?code_verifier=PKCE_VERIFIER_DIRECT_3&client_id=app1",
        ),
        (
            "ev-oauth-verifier",
            "https://oauth.example.org/access_token?oauth_verifier=OAUTH1_VERIFIER_DIRECT_4&oauth_version=1.0",
        ),
        (
            "ev-norm-device",
            "https://idp.example.org/token?DEVICE-CODE=NORM_DEV_5&deviceCode=NORM_DEV_6"
            "&x_device_code=NORM_DEV_7&device+code=NORM_DEV_8&ref=5",
        ),
        (
            "ev-norm-user",
            "https://idp.example.org/device?USER-CODE=NORM_USR_9&user.code=NORM_USR_10"
            "&oauth_user_code=NORM_USR_11&user%20code=NORM_USR_12&ref=6",
        ),
        (
            "ev-norm-pkce",
            "https://idp.example.org/token?CODE-VERIFIER=NORM_CV_13&codeVerifier=NORM_CV_14"
            "&pkce_code_verifier=NORM_CV_15&ref=7",
        ),
        (
            "ev-norm-oauth1",
            "https://oauth.example.org/cb?OAUTH-VERIFIER=NORM_OV_16&oauthVerifier=NORM_OV_17"
            "&x-oauth-verifier=NORM_OV_18&ref=8",
        ),
        (
            "ev-enc-oauth-keys",
            "https://idp.example.org/cb?device%5Fcode=ENCKEY_DEV_19"
            "&user%2Dcode=ENCKEY_USR_20&code%5Fverifi%65r=ENCKEY_CV_21"
            "&oauth%255Fverifier=ENCKEY_OV_22&ref=9",
        ),
        (
            "ev-nested-unenc-user",
            "https://proxy.example.org/r"
            "?verification_uri_complete=https://idp.example.org/activate?user_code=NESTED_UNENC_USR_23&ref=10",
        ),
        (
            "ev-nested-device",
            f"https://proxy.example.org/r?ref=11&next={nested_device}",
        ),
        (
            "ev-nested-user",
            f"https://proxy.example.org/r?ref=12&next={nested_user}",
        ),
        (
            "ev-nested-pkce",
            f"https://proxy.example.org/r?ref=13&next={nested_pkce}",
        ),
        (
            "ev-nested-oauth1",
            f"https://proxy.example.org/r?ref=14&next={nested_oauth1}",
        ),
        (
            "ev-dbl-nested-device",
            f"https://proxy.example.org/r?ref=15&next={dbl_nested_device}",
        ),
        (
            "ev-triple-nested-ov",
            f"https://proxy.example.org/r?ref=16&next={triple_nested_ov}",
        ),
        (
            "ev-quad-nonconv-cv",
            f"https://proxy.example.org/r?next={quad_nonconv_cv}",
        ),
        (
            "ev-semi-oauth",
            "https://idp.example.org/cb?ref=20;device_code=SEMI_DEV_31;"
            "user_code=SEMI_USR_32;code_verifier=SEMI_CV_33;oauth_verifier=SEMI_OV_34",
        ),
        (
            "ev-frag-query-oauth",
            "https://idp.example.org/#/cb?device_code=FRAGQ_DEV_35"
            "&user_code=FRAGQ_USR_36&code_verifier=FRAGQ_CV_37"
            "&oauth_verifier=FRAGQ_OV_38&page=1",
        ),
        (
            "ev-frag-bare-oauth",
            "https://idp.example.org/#device_code=FRAGB_DEV_39"
            "&oauth_verifier=FRAGB_OV_40&tab=2",
        ),
        (
            "ev-matrix-oauth",
            "https://idp.example.org/oauth;device_code=MAT_DEV_41;user_code=MAT_USR_42;"
            "code_verifier=MAT_CV_43;oauth_verifier=MAT_OV_44;v=3/cb",
        ),
        (
            "ev-frag-matrix-oauth",
            "https://idp.example.org/#/oauth;code_verifier=FRAGMAT_CV_45;v=4?page=2",
        ),
        (
            "ev-enc-matrix-oauth",
            "https://idp.example.org/oauth%3Bdevice_code%3DENCMAT_DEV_46/cb",
        ),
        (
            "ev-path-oauth",
            "https://idp.example.org/oauth/user_code=PATH_USR_47/activate",
        ),
        (
            "ev-noeq-oauth",
            "https://idp.example.org/p?oauth_verifier%3DNOEQ_OV_48",
        ),
        (
            "ev-doi-oauth",
            "doi:10.1000/paper?code_verifier=DOI_CV_49",
        ),
        ("ev-benign-oauth", benign_oauth_uri),
    ]
    extra_ev = [
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            parent_evidence_ids=[],
            acquired_at=T0,
        )
        for ev_id, uri in cases
    ]
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records)
    serialized = json.dumps(doc)

    for forbidden in (
        "OAUTH_DEVCODE_DIRECT_1",
        "OAUTH_USERCODE_DIRECT_2",
        "PKCE_VERIFIER_DIRECT_3",
        "OAUTH1_VERIFIER_DIRECT_4",
        "NORM_DEV_5",
        "NORM_DEV_6",
        "NORM_DEV_7",
        "NORM_DEV_8",
        "NORM_USR_9",
        "NORM_USR_10",
        "NORM_USR_11",
        "NORM_USR_12",
        "NORM_CV_13",
        "NORM_CV_14",
        "NORM_CV_15",
        "NORM_OV_16",
        "NORM_OV_17",
        "NORM_OV_18",
        "ENCKEY_DEV_19",
        "ENCKEY_USR_20",
        "ENCKEY_CV_21",
        "ENCKEY_OV_22",
        "NESTED_UNENC_USR_23",
        "NESTED_DEV_24",
        "NESTED_USR_25",
        "NESTED_CV_26",
        "NESTED_OV_27",
        "DBL_DEV_28",
        "TRIPLE_OV_29",
        "QUAD_CV_30",
        "SEMI_DEV_31",
        "SEMI_USR_32",
        "SEMI_CV_33",
        "SEMI_OV_34",
        "FRAGQ_DEV_35",
        "FRAGQ_USR_36",
        "FRAGQ_CV_37",
        "FRAGQ_OV_38",
        "FRAGB_DEV_39",
        "FRAGB_OV_40",
        "MAT_DEV_41",
        "MAT_USR_42",
        "MAT_CV_43",
        "MAT_OV_44",
        "FRAGMAT_CV_45",
        "ENCMAT_DEV_46",
        "PATH_USR_47",
        "NOEQ_OV_48",
        "DOI_CV_49",
    ):
        assert forbidden not in serialized, f"Leaked: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    assert ev_by_id["ev-device-code"]["cerebro:source_uri"] == (
        "https://idp.example.org/token?device_code=[REDACTED]&ref=1"
    )
    assert ev_by_id["ev-user-code"]["cerebro:source_uri"] == (
        "https://idp.example.org/device?user_code=[REDACTED]&ref=2"
    )
    assert ev_by_id["ev-code-verifier"]["cerebro:source_uri"] == (
        "https://idp.example.org/token?code_verifier=[REDACTED]&client_id=app1"
    )
    assert ev_by_id["ev-oauth-verifier"]["cerebro:source_uri"] == (
        "https://oauth.example.org/access_token?oauth_verifier=[REDACTED]&oauth_version=1.0"
    )
    assert ev_by_id["ev-nested-unenc-user"]["cerebro:source_uri"] == (
        "https://proxy.example.org/r?verification_uri_complete=[REDACTED]&ref=10"
    )
    assert "ref=5" in ev_by_id["ev-norm-device"]["cerebro:source_uri"]
    assert "ref=6" in ev_by_id["ev-norm-user"]["cerebro:source_uri"]
    assert "ref=7" in ev_by_id["ev-norm-pkce"]["cerebro:source_uri"]
    assert "ref=8" in ev_by_id["ev-norm-oauth1"]["cerebro:source_uri"]
    assert "ref=9" in ev_by_id["ev-enc-oauth-keys"]["cerebro:source_uri"]
    assert "ref=11" in ev_by_id["ev-nested-device"]["cerebro:source_uri"]
    assert "ref=12" in ev_by_id["ev-nested-user"]["cerebro:source_uri"]
    assert "ref=13" in ev_by_id["ev-nested-pkce"]["cerebro:source_uri"]
    assert "ref=14" in ev_by_id["ev-nested-oauth1"]["cerebro:source_uri"]
    assert "ref=15" in ev_by_id["ev-dbl-nested-device"]["cerebro:source_uri"]
    assert "ref=16" in ev_by_id["ev-triple-nested-ov"]["cerebro:source_uri"]
    assert "ref=20" in ev_by_id["ev-semi-oauth"]["cerebro:source_uri"]
    assert "page=1" in ev_by_id["ev-frag-query-oauth"]["cerebro:source_uri"]
    assert "tab=2" in ev_by_id["ev-frag-bare-oauth"]["cerebro:source_uri"]
    assert "v=3/cb" in ev_by_id["ev-matrix-oauth"]["cerebro:source_uri"]
    assert "v=4?page=2" in ev_by_id["ev-frag-matrix-oauth"]["cerebro:source_uri"]

    for dropped in (
        "ev-quad-nonconv-cv",
        "ev-enc-matrix-oauth",
        "ev-path-oauth",
        "ev-noeq-oauth",
        "ev-doi-oauth",
    ):
        assert "cerebro:source_uri" not in ev_by_id[dropped], (
            f"Expected fail-closed omission for {dropped}"
        )

    assert ev_by_id["ev-benign-oauth"]["cerebro:source_uri"] == benign_oauth_uri


def test_build_run_provenance_namespaces_raw_and_redacted_agent_ids_with_full_digest() -> (
    None
):
    import hashlib
    import re

    qname_re = re.compile(r"^cerebro:[a-z]+\.[A-Za-z0-9._-]+$")
    base = _make_fixture_records()
    secret_a = "AGENT_SECRET_ALPHA_987654"
    secret_b = "AGENT_SECRET_BRAVO_123456"
    worker_secret_a = f"worker-{secret_a}"
    worker_secret_b = f"worker-{secret_b}"
    digest_a = hashlib.sha256(worker_secret_a.encode("utf-8")).hexdigest()
    digest_b = hashlib.sha256(worker_secret_b.encode("utf-8")).hexdigest()
    assert len(digest_a) == 64

    extra_worker_names = [
        ("t-secret-a", "att-secret-a", worker_secret_a),
        ("t-secret-b", "att-secret-b", worker_secret_b),
        ("t-lit-old16", "att-lit-old16", f"redacted-{digest_a[:16]}"),
        ("t-lit-full64", "att-lit-full64", f"redacted-{digest_a}"),
        ("t-lit-dot64", "att-lit-dot64", f"redacted.{digest_a}"),
        ("t-lit-raw", "att-lit-raw", "raw.literature_review"),
    ]
    extra_tasks = tuple(
        AgentRunTask(
            task_id=task_id,
            run_id="run-1",
            organization_id=ORG_A,
            task_key=task_id,
            task_type="research",
            objective="obj",
            idempotency_key=f"idem-{task_id}",
            assigned_worker_type=worker_name,
            status="succeeded",
            created_at=T0,
            updated_at=T0,
        )
        for task_id, _, worker_name in extra_worker_names
    )
    extra_attempts = tuple(
        AgentTaskAttempt(
            attempt_id=attempt_id,
            task_id=task_id,
            run_id="run-1",
            organization_id=ORG_A,
            ordinal=1,
            idempotency_key=f"idem-{attempt_id}",
            status="succeeded",
            started_at=T0,
            completed_at=T0 + timedelta(seconds=10),
            created_at=T0,
            updated_at=T0,
        )
        for task_id, attempt_id, _ in extra_worker_names
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=(*base.tasks, *extra_tasks),
        attempts=(*base.attempts, *extra_attempts),
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=base.evidence,
        claim_supports=base.claim_supports,
    )
    # Base 14 nodes + 6 extra attempts + 6 extra distinct agents = 26 exact nodes.
    doc = build_run_provenance(
        records,
        known_secret_values=frozenset({secret_a, secret_b}),
        max_nodes=26,
    )
    serialized = json.dumps(doc)
    assert secret_a not in serialized
    assert secret_b not in serialized

    agents = doc["agent"]
    assert len(agents) == 7
    for node_id in agents:
        assert qname_re.match(node_id), f"Invalid agent qname: {node_id}"

    redacted_a_id = f"cerebro:agent.redacted.{digest_a}"
    redacted_b_id = f"cerebro:agent.redacted.{digest_b}"
    old16_raw_id = f"cerebro:agent.raw.redacted-{digest_a[:16]}"
    full64_raw_id = f"cerebro:agent.raw.redacted-{digest_a}"
    dot64_raw_id = f"cerebro:agent.raw.redacted_2e{digest_a}"
    raw_prefix_id = "cerebro:agent.raw.raw_2eliterature_5freview"
    base_raw_id = "cerebro:agent.raw.literature_5freview"

    assert set(agents) == {
        redacted_a_id,
        redacted_b_id,
        old16_raw_id,
        full64_raw_id,
        dot64_raw_id,
        raw_prefix_id,
        base_raw_id,
    }
    assert agents[redacted_a_id]["cerebro:worker_type"] == "worker-[REDACTED]"
    assert agents[redacted_b_id]["cerebro:worker_type"] == "worker-[REDACTED]"
    assert agents[old16_raw_id]["cerebro:worker_type"] == f"redacted-{digest_a[:16]}"
    assert agents[dot64_raw_id]["cerebro:worker_type"] == f"redacted.{digest_a}"

    # Each attempt must associate with its own distinct agent node.
    attempt_to_agent = {
        rel["prov:activity"]: rel["prov:agent"]
        for rel in doc["wasAssociatedWith"].values()
    }
    assert len(attempt_to_agent) == 7
    assert attempt_to_agent["cerebro:attempt.att-1"] == base_raw_id
    assert attempt_to_agent["cerebro:attempt.att-secret-a"] == redacted_a_id
    assert attempt_to_agent["cerebro:attempt.att-secret-b"] == redacted_b_id
    assert attempt_to_agent["cerebro:attempt.att-lit-old16"] == old16_raw_id
    assert attempt_to_agent["cerebro:attempt.att-lit-full64"] == full64_raw_id
    assert attempt_to_agent["cerebro:attempt.att-lit-dot64"] == dot64_raw_id
    assert attempt_to_agent["cerebro:attempt.att-lit-raw"] == raw_prefix_id
    _assert_no_dangling_references(doc)

    with pytest.raises(ProvenanceTooLargeError) as exc_info:
        build_run_provenance(
            records,
            known_secret_values=frozenset({secret_a, secret_b}),
            max_nodes=25,
        )
    assert exc_info.value.counts["agents"] == 7
    assert exc_info.value.total_nodes == 26


def test_build_run_provenance_encodes_empty_and_nul_node_id_components_distinctly() -> (
    None
):
    import re

    from src.core.claims.run_provenance import _node_id

    qname_re = re.compile(r"^cerebro:[a-z]+\.[A-Za-z0-9._-]+$")

    single_ids = {
        part: _node_id("claim", "report-1", part) for part in ("", "\x00", "_", "_00")
    }
    assert len(set(single_ids.values())) == 4, single_ids
    for node_id in single_ids.values():
        assert qname_re.match(node_id), f"Invalid qname: {node_id}"

    pair_ids = {
        pair: _node_id("claim", *pair)
        for pair in (("", ""), ("", "\x00"), ("\x00", ""), ("\x00", "\x00"))
    }
    assert len(set(pair_ids.values())) == 4, pair_ids
    for node_id in pair_ids.values():
        assert qname_re.match(node_id), f"Invalid qname: {node_id}"

    base = _make_fixture_records()
    extra_claims = (
        AgentClaimSupport(
            claim_support_id="cs-empty",
            run_id="run-1",
            artifact_id="report-1",
            claim_id="",
            organization_id=ORG_A,
            claim_text="Empty claim id text",
            status="supported",
            evidence_ids=["ev-1"],
            absent_evidence_reason=None,
            evaluator_id="eval.claim",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="ok",
            evaluated_at=T0 + timedelta(minutes=3),
            recorded_at=T0 + timedelta(minutes=3),
        ),
        AgentClaimSupport(
            claim_support_id="cs-nul",
            run_id="run-1",
            artifact_id="report-1",
            claim_id="\x00",
            organization_id=ORG_A,
            claim_text="NUL claim id text",
            status="disputed",
            evidence_ids=["ev-2"],
            absent_evidence_reason=None,
            evaluator_id="eval.claim",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="conflict",
            evaluated_at=T0 + timedelta(minutes=3, seconds=1),
            recorded_at=T0 + timedelta(minutes=3, seconds=1),
        ),
        AgentClaimSupport(
            claim_support_id="cs-underscore",
            run_id="run-1",
            artifact_id="report-1",
            claim_id="_",
            organization_id=ORG_A,
            claim_text="Underscore claim id text",
            status="unsupported",
            evidence_ids=[],
            absent_evidence_reason="no_source_found",
            evaluator_id="eval.claim",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="none",
            evaluated_at=T0 + timedelta(minutes=3, seconds=2),
            recorded_at=T0 + timedelta(minutes=3, seconds=2),
        ),
        AgentClaimSupport(
            claim_support_id="cs-lit00",
            run_id="run-1",
            artifact_id="report-1",
            claim_id="_00",
            organization_id=ORG_A,
            claim_text="Literal _00 claim id text",
            status="partially_supported",
            evidence_ids=["ev-1"],
            absent_evidence_reason=None,
            evaluator_id="eval.claim",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="partial",
            evaluated_at=T0 + timedelta(minutes=3, seconds=3),
            recorded_at=T0 + timedelta(minutes=3, seconds=3),
        ),
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=base.evidence,
        claim_supports=(*base.claim_supports, *extra_claims),
    )
    # Base has 14 nodes (2 claims) and 12 edges; adding 4 distinct claims adds
    # 4 claim nodes, 4 hadMember edges, and 3 wasInfluencedBy edges -> 18 nodes, 19 edges.
    doc = build_run_provenance(records, max_nodes=18, max_edges=19)
    _assert_no_dangling_references(doc)

    claim_entities = {
        node_id: attrs
        for node_id, attrs in doc["entity"].items()
        if attrs["prov:type"] == {"$": "cerebro:Claim", "type": "xsd:QName"}
    }
    assert len(claim_entities) == 6
    for node_id in claim_entities:
        assert qname_re.match(node_id), f"Invalid claim qname: {node_id}"

    empty_node = single_ids[""]
    nul_node = single_ids["\x00"]
    underscore_node = single_ids["_"]
    lit00_node = single_ids["_00"]
    assert empty_node != nul_node
    assert {empty_node, nul_node, underscore_node, lit00_node} <= set(claim_entities)
    assert claim_entities[empty_node]["cerebro:claim_id"] == ""
    assert claim_entities[empty_node]["cerebro:support_status"] == "supported"
    assert claim_entities[nul_node]["cerebro:claim_id"] == "\x00"
    assert claim_entities[nul_node]["cerebro:support_status"] == "disputed"
    assert claim_entities[underscore_node]["cerebro:claim_id"] == "_"
    assert claim_entities[lit00_node]["cerebro:claim_id"] == "_00"

    had_member_pairs = [
        (rel["prov:collection"], rel["prov:entity"])
        for rel in doc["hadMember"].values()
    ]
    assert len(had_member_pairs) == 6
    assert len(set(had_member_pairs)) == 6
    assert ("cerebro:report.report-1", empty_node) in had_member_pairs
    assert ("cerebro:report.report-1", nul_node) in had_member_pairs

    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert (empty_node, "cerebro:evidence.ev-1") in wib_pairs
    assert (empty_node, "cerebro:evidence.ev-2") not in wib_pairs
    assert (nul_node, "cerebro:evidence.ev-2") in wib_pairs
    assert (nul_node, "cerebro:evidence.ev-1") not in wib_pairs

    with pytest.raises(ProvenanceTooLargeError):
        build_run_provenance(records, max_nodes=17, max_edges=19)
    with pytest.raises(ProvenanceTooLargeError):
        build_run_provenance(records, max_nodes=18, max_edges=18)


def test_build_run_provenance_redacts_secrets_and_tokens_in_claim_id_without_collisions() -> (
    None
):
    import hashlib
    import re
    from urllib.parse import quote

    qname_re = re.compile(r"^cerebro:[a-z]+\.[A-Za-z0-9._-]+$")
    base = _make_fixture_records()
    secret_a = "CLAIM_ID_SECRET_ALPHA_9988"
    secret_b = "CLAIM_ID_SECRET_BETA_7766"
    secret_enc_raw = "claim/secret?alpha=123456"
    secret_enc = quote(secret_enc_raw, safe="")
    pat_sample = "_".join(("crb", "pat", "claimidpat", "sample1234"))
    api_sample = "-".join(("sk", "live", "claimidsample9988"))

    claim_a = f"claim-{secret_a}-v1"
    claim_b = f"claim-{secret_b}-v1"
    claim_enc = f"claim-{secret_enc}-v1"
    claim_pat = f"claim-{pat_sample}-v1"
    claim_sk = f"claim-{api_sample}-v1"
    digest_a = hashlib.sha256(claim_a.encode("utf-8")).hexdigest()
    digest_b = hashlib.sha256(claim_b.encode("utf-8")).hexdigest()

    second_report = AgentArtifact(
        artifact_id="report-2",
        run_id="run-1",
        task_id="task-1",
        attempt_id="att-1",
        organization_id=ORG_A,
        kind="research_report",
        media_type="application/json",
        content_sha256="b" * 64,
        storage_uri="file:///private/report-2.json",
        status="final",
        trust="derived_untrusted",
        producer="synthesis_worker",
        producer_kind="system",
        created_at=T0 + timedelta(minutes=2, seconds=30),
        updated_at=T0 + timedelta(minutes=2, seconds=30),
    )

    claim_specs = [
        ("cs-sec-a", "report-1", claim_a, ["ev-1"]),
        ("cs-sec-b", "report-1", claim_b, ["ev-2"]),
        ("cs-sec-enc", "report-1", claim_enc, ["ev-1"]),
        ("cs-sec-pat", "report-1", claim_pat, ["ev-1"]),
        ("cs-sec-sk", "report-1", claim_sk, ["ev-2"]),
        ("cs-lit-redacted", "report-1", "claim-[REDACTED]-v1", ["ev-1"]),
        ("cs-lit-dot", "report-1", f"redacted.{digest_a}", ["ev-1"]),
        ("cs-lit-dash", "report-1", f"redacted-{digest_a}", ["ev-2"]),
        ("cs-sec-a-r2", "report-2", claim_a, ["ev-2"]),
    ]
    extra_claims = tuple(
        AgentClaimSupport(
            claim_support_id=cs_id,
            run_id="run-1",
            artifact_id=art_id,
            claim_id=cid,
            organization_id=ORG_A,
            claim_text="Redacted claim body",
            status="supported",
            evidence_ids=ev_ids,
            absent_evidence_reason=None,
            evaluator_id="eval.claim",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="ok",
            evaluated_at=T0 + timedelta(minutes=3, seconds=idx),
            recorded_at=T0 + timedelta(minutes=3, seconds=idx),
        )
        for idx, (cs_id, art_id, cid, ev_ids) in enumerate(claim_specs, start=1)
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=(*base.artifacts, second_report),
        evidence=base.evidence,
        claim_supports=(*base.claim_supports, *extra_claims),
    )
    # Base: 14 nodes, 12 edges. +1 report node (+1 wgb), +9 claim nodes (+9 hm, +9 wib)
    # -> 24 nodes, 31 edges.
    doc = build_run_provenance(
        records,
        known_secret_values=frozenset({secret_a, secret_b, secret_enc_raw}),
        max_nodes=24,
        max_edges=31,
    )
    serialized = json.dumps(doc)
    for forbidden in (
        secret_a,
        secret_b,
        secret_enc_raw,
        secret_enc,
        pat_sample,
        api_sample,
    ):
        assert forbidden not in serialized, f"Leaked in PROV output: {forbidden}"

    claim_entities = {
        node_id: attrs
        for node_id, attrs in doc["entity"].items()
        if attrs["prov:type"] == {"$": "cerebro:Claim", "type": "xsd:QName"}
    }
    assert len(claim_entities) == 11
    for node_id in claim_entities:
        assert qname_re.match(node_id), f"Invalid claim qname: {node_id}"

    redacted_a_r1 = f"cerebro:claim.redacted.report-1.{digest_a}"
    redacted_b_r1 = f"cerebro:claim.redacted.report-1.{digest_b}"
    redacted_a_r2 = f"cerebro:claim.redacted.report-2.{digest_a}"
    assert redacted_a_r1 in claim_entities
    assert redacted_b_r1 in claim_entities
    assert redacted_a_r2 in claim_entities
    assert claim_entities[redacted_a_r1]["cerebro:claim_id"] == "claim-[REDACTED]-v1"
    assert claim_entities[redacted_b_r1]["cerebro:claim_id"] == "claim-[REDACTED]-v1"
    assert claim_entities[redacted_a_r2]["cerebro:claim_id"] == "claim-[REDACTED]-v1"

    had_member_pairs = {
        (rel["prov:collection"], rel["prov:entity"])
        for rel in doc["hadMember"].values()
    }
    assert len(had_member_pairs) == 11
    assert ("cerebro:report.report-1", redacted_a_r1) in had_member_pairs
    assert ("cerebro:report.report-1", redacted_b_r1) in had_member_pairs
    assert ("cerebro:report.report-2", redacted_a_r2) in had_member_pairs

    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert (redacted_a_r1, "cerebro:evidence.ev-1") in wib_pairs
    assert (redacted_b_r1, "cerebro:evidence.ev-2") in wib_pairs
    assert (redacted_a_r2, "cerebro:evidence.ev-2") in wib_pairs
    _assert_no_dangling_references(doc)

    with pytest.raises(ProvenanceTooLargeError):
        build_run_provenance(
            records,
            known_secret_values=frozenset({secret_a, secret_b, secret_enc_raw}),
            max_nodes=23,
            max_edges=31,
        )
    with pytest.raises(ProvenanceTooLargeError):
        build_run_provenance(
            records,
            known_secret_values=frozenset({secret_a, secret_b, secret_enc_raw}),
            max_nodes=24,
            max_edges=30,
        )


def test_build_run_provenance_redacts_cerebro_pat_tokens_in_uri_paths_params_and_fields() -> (
    None
):
    from urllib.parse import quote

    base = _make_fixture_records()
    path_pat = "crb_pat_AbCdEf0123456789_-xyz9876543210_ABCDEFG"
    enc_path_pat = "crb%5Fpat%5FEncPathToken12345678"
    partial_enc_pat_tail = "TailSecret998877"
    partial_enc_pat = f"crb_pat_12345678%5F{partial_enc_pat_tail}"
    dbl_enc_pat = quote(quote("crb_pat_DblEncPath12345678", safe=""), safe="")
    upper_pat = "CRB_PAT_UpperPathToken12345678"
    query_pat = "crb_pat_QueryValToken12345678"
    nested_pat = quote(
        "https://api.example.org/mcp/crb_pat_NestedPathTok12345678/runs",
        safe="",
    )
    frag_bare_pat = "crb_pat_FragBareToken12345678"
    frag_query_pat = "crb_pat_FragQueryTok12345678"
    matrix_pat = "crb_pat_MatrixTok12345678"
    noeq_pat = "crb_pat_NoEqQueryTok12345678"
    doi_pat = "crb_pat_DoiToken12345678"
    field_pat = "crb_pat_WorkerLocatorFieldTok12345678"

    benign_uri = "https://api.example.org/mcp/crb_pattern/runs?ref=ok&short=crb_pat_123"
    cases = [
        ("ev-pat-path", f"https://api.example.org/mcp/{path_pat}/runs"),
        ("ev-pat-enc-path", f"https://api.example.org/mcp/{enc_path_pat}/runs"),
        ("ev-pat-partial-enc", f"https://api.example.org/mcp/{partial_enc_pat}/runs"),
        ("ev-pat-dbl-enc", f"https://api.example.org/mcp/{dbl_enc_pat}/runs"),
        ("ev-pat-upper-path", f"https://api.example.org/mcp/{upper_pat}/runs"),
        ("ev-pat-query", f"https://api.example.org/r?item={query_pat}&page=2"),
        ("ev-pat-nested", f"https://proxy.example.org/r?ref=9&next={nested_pat}"),
        ("ev-pat-frag-bare", f"https://api.example.org/docs#{frag_bare_pat}"),
        (
            "ev-pat-frag-query",
            f"https://api.example.org/#/cb?item={frag_query_pat}&tab=1",
        ),
        ("ev-pat-matrix", f"https://api.example.org/v1;item={matrix_pat}/runs"),
        ("ev-pat-noeq", f"https://api.example.org/p?{noeq_pat}"),
        ("ev-pat-doi", f"doi:10.1000/{doi_pat}"),
        ("ev-pat-benign", benign_uri),
    ]
    extra_evidence = tuple(
        AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=uri,
            snapshot_artifact_id="snap-1",
            content_sha256="c" * 64,
            locator=f"char:0-10|{field_pat}"
            if ev_id == "ev-pat-benign"
            else "char:0-10",
            locator_scheme="char",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=[],
            acquired_at=T0 + timedelta(seconds=30 + idx),
        )
        for idx, (ev_id, uri) in enumerate(cases)
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_evidence),
        claim_supports=base.claim_supports,
    )
    doc = build_run_provenance(records)
    serialized = json.dumps(doc)
    for forbidden in (
        path_pat,
        "AbCdEf0123456789",
        "EncPathToken12345678",
        partial_enc_pat_tail,
        "DblEncPath12345678",
        "UpperPathToken12345678",
        "QueryValToken12345678",
        "NestedPathTok12345678",
        "FragBareToken12345678",
        "FragQueryTok12345678",
        "MatrixTok12345678",
        "NoEqQueryTok12345678",
        "DoiToken12345678",
        "WorkerLocatorFieldTok12345678",
    ):
        assert forbidden not in serialized, f"Leaked PAT material: {forbidden}"

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    for dropped in (
        "ev-pat-path",
        "ev-pat-enc-path",
        "ev-pat-partial-enc",
        "ev-pat-dbl-enc",
        "ev-pat-upper-path",
        "ev-pat-frag-bare",
        "ev-pat-noeq",
        "ev-pat-doi",
    ):
        assert "cerebro:source_uri" not in ev_by_id[dropped], dropped

    assert ev_by_id["ev-pat-query"]["cerebro:source_uri"] == (
        "https://api.example.org/r?item=[REDACTED]&page=2"
    )
    assert ev_by_id["ev-pat-nested"]["cerebro:source_uri"] == (
        "https://proxy.example.org/r?ref=9&next=[REDACTED]"
    )
    assert ev_by_id["ev-pat-frag-query"]["cerebro:source_uri"] == (
        "https://api.example.org/#/cb?item=[REDACTED]&tab=1"
    )
    assert ev_by_id["ev-pat-matrix"]["cerebro:source_uri"] == (
        "https://api.example.org/v1;item=[REDACTED]/runs"
    )
    assert ev_by_id["ev-pat-benign"]["cerebro:source_uri"] == benign_uri
    assert ev_by_id["ev-pat-benign"]["cerebro:locator"] == "char:0-10|[REDACTED]"
    _assert_no_dangling_references(doc)


def test_has_bare_jwt_and_uri_sanitizer_scale_linearly_on_long_benign_paths() -> None:
    import base64
    import time

    from src.core.claims._provenance_redaction import (
        _has_bare_jwt,
        _sanitize_external_source_uri,
        _sanitize_http_uri,
        _SecretMatcher,
    )

    def _b64u(raw: bytes, *, pad: bool = False) -> str:
        encoded = base64.urlsafe_b64encode(raw).decode("ascii")
        return encoded if pad else encoded.rstrip("=")

    matcher = _SecretMatcher.build(frozenset())

    # Edge-case correctness for the linear scanner.
    hdr = _b64u(b'{"alg":"HS256"}')
    pay = _b64u(b'{"sub":"user123"}')
    none_hdr = _b64u(b'{"alg":"none"}')
    dir_hdr = _b64u(b'{"alg":"dir","enc":"A256GCM"}')
    assert _has_bare_jwt(f"request={hdr}==.{pay}==.sig123==") is True
    assert _has_bare_jwt(f"==={hdr}.{pay}.sig123") is True
    assert _has_bare_jwt(f"{hdr}.{pay}.sig123=next") is True
    assert _has_bare_jwt(f"{hdr}.pay=load.sig123") is False
    assert _has_bare_jwt(f"{hdr}===.{pay}.sig123") is False
    assert _has_bare_jwt(f"{none_hdr}.{pay}.") is True
    assert _has_bare_jwt(f"{dir_hdr}..iv1.ct1.tag") is True
    assert _has_bare_jwt(f"{hdr}.{pay}.ab") is False

    # Linear-time scaling on benign long URI paths (formerly quadratic O(n^2)).
    benign_long_uris = [
        "https://example.org/" + ("a" * 32_000),
        "https://example.org/" + ("a" * 16_000) + "." + ("b" * 16_000),
        "https://example.org/" + ("a" * 32_000) + "==",
        "https://example.org/"
        + ("a" * 10_000)
        + "."
        + ("b" * 10_000)
        + "."
        + ("c" * 10_000),
    ]
    t0 = time.perf_counter()
    for uri in benign_long_uris:
        assert _has_bare_jwt(uri) is False
        assert _sanitize_http_uri(uri, matcher=matcher) == uri
        assert _sanitize_external_source_uri(uri, matcher=matcher) is None
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"Benign long URI JWT scan took {elapsed:.3f}s (quadratic?)"


def test_build_run_provenance_redacts_secrets_in_evidence_id_and_all_external_ids_injectively() -> (
    None
):
    import hashlib
    import re
    from urllib.parse import quote

    qname_re = re.compile(r"^cerebro:[a-z]+\.[A-Za-z0-9._-]+$")
    sec_ev_a = "EVIDENCE_ID_SECRET_ALPHA_1122"
    sec_ev_b = "EVIDENCE_ID_SECRET_BETA_3344"
    sec_ev_enc_raw = "ev/secret?token=55667788"
    sec_ev_enc = quote(sec_ev_enc_raw, safe="")
    sec_run = "RUN_ID_SECRET_CANARY_9900"
    sec_task = "TASK_ID_SECRET_CANARY_8811"
    sec_att = "ATTEMPT_ID_SECRET_CANARY_7722"
    sec_inv = "INVOCATION_ID_SECRET_CANARY_6633"
    sec_snap = "SNAPSHOT_ID_SECRET_CANARY_5544"
    sec_rep = "REPORT_ID_SECRET_CANARY_4455"
    sec_claim = "CLAIM_ID_SECRET_CANARY_3366"
    pat_sample = "_".join(("crb", "pat", "evidenceidpat", "sample5678"))
    api_sample = "-".join(("sk", "live", "evidenceidsample99"))

    run_id = f"run-{sec_run}"
    task_id = f"task-{sec_task}"
    att_id = f"att-{sec_att}"
    inv_id = f"inv-{sec_inv}"
    snap_id = f"snap-{sec_snap}"
    rep_secret_id = f"report-{sec_rep}"
    rep_plain_id = "report-plain"
    rep_lit_redacted_art_id = "redacted-artifact"
    rep_lit_redacted_both_id = "redacted-both"

    ev_sec_a = f"ev-{sec_ev_a}-v1"
    ev_sec_b = f"ev-{sec_ev_b}-v1"
    ev_sec_enc = f"ev-{sec_ev_enc}-v1"
    ev_sec_pat = f"ev-{pat_sample}-v1"
    ev_sec_sk = f"ev-{api_sample}-v1"
    ev_lit_redacted = "ev-[REDACTED]-v1"
    ev_digest_a = hashlib.sha256(ev_sec_a.encode("utf-8")).hexdigest()
    ev_digest_b = hashlib.sha256(ev_sec_b.encode("utf-8")).hexdigest()
    ev_lit_dot = f"redacted.{ev_digest_a}"
    ev_lit_dash = f"redacted-{ev_digest_a}"

    run_digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()
    att_digest = hashlib.sha256(att_id.encode("utf-8")).hexdigest()
    inv_digest = hashlib.sha256(inv_id.encode("utf-8")).hexdigest()
    snap_digest = hashlib.sha256(snap_id.encode("utf-8")).hexdigest()
    rep_digest = hashlib.sha256(rep_secret_id.encode("utf-8")).hexdigest()
    claim_sec = f"claim-{sec_claim}"
    claim_digest = hashlib.sha256(claim_sec.encode("utf-8")).hexdigest()

    run = AgentRun(
        run_id=run_id,
        tenant_id=str(ORG_A),
        organization_id=ORG_A,
        workflow_definition_id="wf.id.audit",
        workflow_definition_version="1.0",
        routing_policy_id="rp.id.audit",
        routing_policy_version="1.0",
        idempotency_key="idem-id-audit",
        requested_by="u-1",
        status="succeeded",
        started_at=T0,
        completed_at=T0 + timedelta(minutes=2),
        created_at=T0,
        updated_at=T0,
    )
    task = AgentRunTask(
        task_id=task_id,
        run_id=run_id,
        organization_id=ORG_A,
        task_key="t1",
        task_type="research",
        objective="Check IDs",
        assigned_worker_type="research_worker",
        status="succeeded",
        created_at=T0,
        updated_at=T0,
    )
    attempt = AgentTaskAttempt(
        attempt_id=att_id,
        task_id=task_id,
        run_id=run_id,
        organization_id=ORG_A,
        ordinal=1,
        status="succeeded",
        started_at=T0,
        completed_at=T0 + timedelta(minutes=1),
        created_at=T0,
        updated_at=T0,
    )
    invocation = AgentToolInvocation(
        tool_invocation_id=inv_id,
        run_id=run_id,
        task_id=task_id,
        attempt_id=att_id,
        organization_id=ORG_A,
        tool_name="academic_search",
        tool_version="1.0",
        status="succeeded",
        capability_scope="search",
        idempotency_key="inv-idem",
        input={},
        input_sha256=DIGEST_A,
        input_trust="application",
        output={},
        output_sha256=DIGEST_B,
        output_trust="external_untrusted",
        capability_decision_effect="allow",
        capability_grant_id="grant-1",
        request_fingerprint=DIGEST_C,
        producer_kind="system",
        requested_at=T0,
        completed_at=T0 + timedelta(seconds=10),
    )
    artifacts = (
        AgentArtifact(
            artifact_id=snap_id,
            run_id=run_id,
            task_id=task_id,
            attempt_id=att_id,
            organization_id=ORG_A,
            kind="source_snapshot",
            media_type="text/plain",
            storage_uri="file:///private/snap.txt",
            content_sha256=DIGEST_A,
            status="final",
            trust="external_untrusted",
            producer="fetcher",
            producer_kind="system",
            created_at=T0,
            updated_at=T0,
        ),
        *(
            AgentArtifact(
                artifact_id=rid,
                run_id=run_id,
                task_id=task_id,
                attempt_id=att_id,
                organization_id=ORG_A,
                kind="research_report",
                media_type="application/json",
                storage_uri=f"file:///private/{rid}.json",
                content_sha256=DIGEST_B,
                status="final",
                trust="derived_untrusted",
                producer="synthesis_worker",
                producer_kind="system",
                created_at=T0 + timedelta(minutes=1),
                updated_at=T0 + timedelta(minutes=1),
            )
            for rid in (
                rep_secret_id,
                rep_plain_id,
                rep_lit_redacted_art_id,
                rep_lit_redacted_both_id,
            )
        ),
    )
    ev_specs = [
        (ev_sec_a, []),
        (ev_sec_b, [ev_sec_a]),
        (ev_sec_enc, [ev_sec_a]),
        (ev_sec_pat, []),
        (ev_sec_sk, []),
        (ev_lit_redacted, [ev_sec_a]),
        (ev_lit_dot, []),
        (ev_lit_dash, []),
    ]
    evidence = tuple(
        AgentEvidence(
            evidence_id=eid,
            run_id=run_id,
            task_id=task_id,
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=f"https://papers.example.org/p/{idx}",
            snapshot_artifact_id=snap_id,
            content_sha256=DIGEST_A,
            locator=f"bytes:{idx * 10}-{idx * 10 + 9}",
            locator_scheme="bytes",
            locator_start=idx * 10,
            locator_end=idx * 10 + 9,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id=inv_id,
            parent_evidence_ids=parents,
            acquired_at=T0 + timedelta(seconds=20 + idx),
        )
        for idx, (eid, parents) in enumerate(ev_specs, start=1)
    )
    claim_specs = [
        ("cs-1", rep_secret_id, "claim-plain", [ev_sec_a, ev_sec_b]),
        ("cs-2", rep_secret_id, claim_sec, [ev_sec_a]),
        ("cs-3", rep_plain_id, claim_sec, [ev_lit_redacted]),
        ("cs-4", rep_lit_redacted_art_id, f"{rep_digest}.claim-plain", [ev_sec_a]),
        ("cs-5", rep_lit_redacted_both_id, f"{rep_digest}.{claim_digest}", [ev_sec_b]),
    ]
    claims = tuple(
        AgentClaimSupport(
            claim_support_id=cs_id,
            run_id=run_id,
            artifact_id=art_id,
            claim_id=cid,
            organization_id=ORG_A,
            claim_text="Hidden claim text",
            status="supported",
            evidence_ids=ev_ids,
            absent_evidence_reason=None,
            evaluator_id="eval.claim",
            evaluator_version="1.0",
            producer_kind="system",
            explanation="ok",
            evaluated_at=T0 + timedelta(minutes=2, seconds=idx),
            recorded_at=T0 + timedelta(minutes=2, seconds=idx),
        )
        for idx, (cs_id, art_id, cid, ev_ids) in enumerate(claim_specs, start=1)
    )
    records = RunProvenanceRecords(
        run=run,
        tasks=(task,),
        attempts=(attempt,),
        tool_invocations=(invocation,),
        artifacts=artifacts,
        evidence=evidence,
        claim_supports=claims,
    )
    known_secrets = frozenset(
        {
            sec_ev_a,
            sec_ev_b,
            sec_ev_enc_raw,
            sec_run,
            sec_task,
            sec_att,
            sec_inv,
            sec_snap,
            sec_rep,
            sec_claim,
        }
    )
    # Nodes: 1 run + 1 attempt + 1 invocation + 1 snapshot + 4 reports + 8 evidence
    # + 5 claims + 1 agent = 22 nodes.
    # Edges: 4 report wgb + 8 ev wgb + 8 ev->snap wdf + 3 ev->parent wdf
    # + 5 claim hm + 6 claim->ev wib + 1 attempt waw = 35 edges.
    doc = build_run_provenance(
        records,
        known_secret_values=known_secrets,
        max_nodes=22,
        max_edges=35,
    )
    serialized = json.dumps(doc)
    for forbidden in (
        sec_ev_a,
        sec_ev_b,
        sec_ev_enc_raw,
        sec_ev_enc,
        sec_run,
        sec_task,
        sec_att,
        sec_inv,
        sec_snap,
        sec_rep,
        sec_claim,
        pat_sample,
        api_sample,
    ):
        assert forbidden not in serialized, f"Secret/token leaked in PROV: {forbidden}"

    for section in ("activity", "entity", "agent"):
        for node_id in doc[section]:
            assert qname_re.match(node_id), f"Invalid PROV QName: {node_id}"

    run_node = f"cerebro:run.redacted.{run_digest}"
    att_node = f"cerebro:attempt.redacted.{att_digest}"
    inv_node = f"cerebro:invocation.redacted.{inv_digest}"
    snap_node = f"cerebro:snapshot.redacted.{snap_digest}"
    rep_node = f"cerebro:report.redacted.{rep_digest}"
    ev_node_a = f"cerebro:evidence.redacted.{ev_digest_a}"
    ev_node_b = f"cerebro:evidence.redacted.{ev_digest_b}"
    claim_art_redacted = f"cerebro:claim.redacted-artifact.{rep_digest}.claim-plain"
    claim_both_redacted = f"cerebro:claim.redacted-both.{rep_digest}.{claim_digest}"

    assert run_node in doc["activity"]
    assert doc["activity"][run_node]["cerebro:run_id"] == "run-[REDACTED]"
    assert att_node in doc["activity"]
    assert doc["activity"][att_node]["cerebro:attempt_id"] == "att-[REDACTED]"
    # Span-merged redaction matches contracts.redaction.redact, where "sk-TASK_..."
    # overlaps the secret span inside "task-TASK_...".
    assert doc["activity"][att_node]["cerebro:task_id"] == "ta[REDACTED]"
    assert inv_node in doc["activity"]
    assert doc["activity"][inv_node]["cerebro:tool_invocation_id"] == "inv-[REDACTED]"
    assert doc["activity"][inv_node]["cerebro:attempt_id"] == "att-[REDACTED]"
    assert doc["activity"][inv_node]["cerebro:task_id"] == "ta[REDACTED]"

    assert snap_node in doc["entity"]
    assert doc["entity"][snap_node]["cerebro:artifact_id"] == "snap-[REDACTED]"
    assert rep_node in doc["entity"]
    assert doc["entity"][rep_node]["cerebro:artifact_id"] == "report-[REDACTED]"

    ev_entities = {
        nid: attrs
        for nid, attrs in doc["entity"].items()
        if attrs["prov:type"] == {"$": "cerebro:Evidence", "type": "xsd:QName"}
    }
    assert len(ev_entities) == 8
    assert ev_node_a in ev_entities
    assert ev_node_b in ev_entities
    assert ev_entities[ev_node_a]["cerebro:evidence_id"] == "ev-[REDACTED]-v1"
    assert ev_entities[ev_node_b]["cerebro:evidence_id"] == "ev-[REDACTED]-v1"
    assert "cerebro:evidence.ev-_5bREDACTED_5d-v1" in ev_entities

    claim_entities = {
        nid: attrs
        for nid, attrs in doc["entity"].items()
        if attrs["prov:type"] == {"$": "cerebro:Claim", "type": "xsd:QName"}
    }
    assert len(claim_entities) == 5
    assert claim_art_redacted in claim_entities
    assert claim_both_redacted in claim_entities
    assert (
        claim_entities[claim_art_redacted]["cerebro:artifact_id"] == "report-[REDACTED]"
    )
    assert claim_entities[claim_art_redacted]["cerebro:claim_id"] == "claim-plain"
    assert (
        claim_entities[claim_both_redacted]["cerebro:artifact_id"]
        == "report-[REDACTED]"
    )
    assert claim_entities[claim_both_redacted]["cerebro:claim_id"] == "claim-[REDACTED]"

    wgb_pairs = {
        (rel["prov:entity"], rel["prov:activity"])
        for rel in doc["wasGeneratedBy"].values()
    }
    assert (ev_node_a, inv_node) in wgb_pairs
    assert (rep_node, run_node) in wgb_pairs

    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    assert (ev_node_a, snap_node) in wdf_pairs
    assert (ev_node_b, ev_node_a) in wdf_pairs

    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert (claim_art_redacted, ev_node_a) in wib_pairs
    assert (claim_art_redacted, ev_node_b) in wib_pairs
    assert (claim_both_redacted, ev_node_a) in wib_pairs

    hm_pairs = {
        (rel["prov:collection"], rel["prov:entity"])
        for rel in doc["hadMember"].values()
    }
    assert (rep_node, claim_art_redacted) in hm_pairs
    assert (rep_node, claim_both_redacted) in hm_pairs

    _assert_no_dangling_references(doc)

    with pytest.raises(ProvenanceTooLargeError):
        build_run_provenance(
            records,
            known_secret_values=known_secrets,
            max_nodes=21,
            max_edges=35,
        )
    with pytest.raises(ProvenanceTooLargeError):
        build_run_provenance(
            records,
            known_secret_values=known_secrets,
            max_nodes=22,
            max_edges=34,
        )


def test_build_run_provenance_redacts_bare_jwt_and_jwe_in_external_ids_injectively() -> (
    None
):
    import base64
    import hashlib
    import re
    import time

    def _b64u(raw: bytes, *, pad: bool = False) -> str:
        encoded = base64.urlsafe_b64encode(raw).decode("ascii")
        return encoded if pad else encoded.rstrip("=")

    qname_re = re.compile(r"^cerebro:[a-z]+\.[A-Za-z0-9._-]+$")

    jws_hdr = _b64u(b'{"alg":"HS256","typ":"JWT"}')
    jws_pay_a = _b64u(b'{"sub":"BARE_JWT_EVID_A_101"}')
    jws_sig_a = "BARE_JWT_SIG_A_101"
    jws_a = f"{jws_hdr}.{jws_pay_a}.{jws_sig_a}"

    jws_pay_b = _b64u(b'{"sub":"BARE_JWT_EVID_B_102"}')
    jws_sig_b = "BARE_JWT_SIG_B_102"
    jws_b = f"{jws_hdr}.{jws_pay_b}.{jws_sig_b}"

    jws_pref_pay = _b64u(b'{"sub":"PREF_JWT_EVID_103"}')
    jws_pref_sig = "PREF_JWT_SIG_103"
    jws_pref = f"ev-{jws_hdr}.{jws_pref_pay}.{jws_pref_sig}"

    jws_under_pay = _b64u(b'{"sub":"UNDER_JWT_EVID_104"}')
    jws_under_sig = "UNDER_JWT_SIG_104"
    jws_under = f"ev_{jws_hdr}.{jws_under_pay}.{jws_under_sig}"

    jws_ws_hdr = _b64u(b' {"alg":"HS256"}')
    jws_ws_pay = _b64u(b'{"sub":"WS_JWT_EVID_105"}')
    jws_ws_sig = "WS_JWT_SIG_105"
    jws_ws_pref = f"ev-{jws_ws_hdr}.{jws_ws_pay}.{jws_ws_sig}"

    unsec_hdr = _b64u(b'{"alg":"none"}')
    unsec_pay = _b64u(b'{"sub":"UNSEC_JWT_EVID_106"}')
    unsec_jwt = f"{unsec_hdr}.{unsec_pay}."

    dir_hdr = _b64u(b'{"alg":"dir","enc":"A256GCM"}')
    dir_jwe = f"{dir_hdr}..DIR_JWE_IV_107.DIR_JWE_CT_107.DIR_JWE_TAG_107"

    kw_hdr = _b64u(b'{"alg":"RSA-OAEP-256","enc":"A256GCM"}')
    kw_jwe = f"ev-{kw_hdr}.KW_JWE_EKEY_108.KW_JWE_IV_108.KW_JWE_CT_108.KW_JWE_TAG_108"

    enc_pay = _b64u(b'{"sub":"ENC_JWT_EVID_109"}')
    enc_sig = "ENC_JWT_SIG_109"
    enc_jwt_id = f"ev-{jws_hdr}%2E{enc_pay}%2E{enc_sig}"

    claim_jwt_pay = _b64u(b'{"sub":"CLAIM_JWT_110"}')
    claim_jwt_sig = "CLAIM_JWT_SIG_110"
    claim_jwt_id = f"claim:{jws_hdr}.{claim_jwt_pay}.{claim_jwt_sig}"

    benign_ev_id = "ev-v1.2.3-plain"

    base = _make_fixture_records()
    ev_specs = [
        (jws_a, []),
        (jws_b, [jws_a]),
        (jws_pref, [jws_a]),
        (jws_under, []),
        (jws_ws_pref, []),
        (unsec_jwt, []),
        (dir_jwe, []),
        (kw_jwe, [dir_jwe]),
        (enc_jwt_id, []),
        (benign_ev_id, [jws_a]),
    ]
    extra_ev = tuple(
        AgentEvidence(
            evidence_id=eid,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="web_page",
            source_uri=f"https://papers.example.org/jwt-id/{idx}",
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator=f"bytes:{idx * 10}-{idx * 10 + 9}",
            locator_scheme="bytes",
            locator_start=idx * 10,
            locator_end=idx * 10 + 9,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=parents,
            acquired_at=T0 + timedelta(seconds=50 + idx),
        )
        for idx, (eid, parents) in enumerate(ev_specs, start=1)
    )
    extra_claim = AgentClaimSupport(
        claim_support_id="cs-jwt-id",
        run_id="run-1",
        artifact_id="report-1",
        claim_id=claim_jwt_id,
        organization_id=ORG_A,
        claim_text="Hidden claim text",
        status="supported",
        evidence_ids=[jws_a, kw_jwe, benign_ev_id],
        absent_evidence_reason=None,
        evaluator_id="eval.claim",
        evaluator_version="1.0",
        producer_kind="system",
        explanation="ok",
        evaluated_at=T0 + timedelta(minutes=4),
        recorded_at=T0 + timedelta(minutes=4),
    )
    records = RunProvenanceRecords(
        run=base.run,
        config_snapshot=base.config_snapshot,
        tasks=base.tasks,
        attempts=base.attempts,
        tool_invocations=base.tool_invocations,
        artifacts=base.artifacts,
        evidence=(*base.evidence, *extra_ev),
        claim_supports=(*base.claim_supports, extra_claim),
    )

    # Zero known_secret_values: bare JWT/JWE detection alone must scrub every token.
    # Base: 14 nodes + 10 evidence + 1 claim = 25 nodes.
    # Base: 12 edges + 10 ev wgb + 10 ev->snap wdf + 4 ev->parent wdf + 1 claim hm + 3 claim->ev wib = 40 edges.
    doc = build_run_provenance(records, max_nodes=25, max_edges=40)
    serialized = json.dumps(doc)
    for forbidden in (
        jws_hdr,
        jws_pay_a,
        jws_sig_a,
        jws_pay_b,
        jws_sig_b,
        jws_pref_pay,
        jws_pref_sig,
        jws_under_pay,
        jws_under_sig,
        jws_ws_hdr,
        jws_ws_pay,
        jws_ws_sig,
        unsec_hdr,
        unsec_pay,
        dir_hdr,
        "DIR_JWE_IV_107",
        "DIR_JWE_CT_107",
        "DIR_JWE_TAG_107",
        kw_hdr,
        "KW_JWE_EKEY_108",
        "KW_JWE_IV_108",
        "KW_JWE_CT_108",
        "KW_JWE_TAG_108",
        enc_pay,
        enc_sig,
        claim_jwt_pay,
        claim_jwt_sig,
    ):
        assert forbidden not in serialized, f"JWT/JWE material leaked: {forbidden}"

    for section in ("activity", "entity", "agent"):
        for node_id in doc[section]:
            assert qname_re.match(node_id), f"Invalid PROV QName: {node_id}"

    jws_a_node = (
        f"cerebro:evidence.redacted.{hashlib.sha256(jws_a.encode()).hexdigest()}"
    )
    jws_b_node = (
        f"cerebro:evidence.redacted.{hashlib.sha256(jws_b.encode()).hexdigest()}"
    )
    kw_jwe_node = (
        f"cerebro:evidence.redacted.{hashlib.sha256(kw_jwe.encode()).hexdigest()}"
    )
    dir_jwe_node = (
        f"cerebro:evidence.redacted.{hashlib.sha256(dir_jwe.encode()).hexdigest()}"
    )
    claim_jwt_node = f"cerebro:claim.redacted.report-1.{hashlib.sha256(claim_jwt_id.encode()).hexdigest()}"
    benign_node = "cerebro:evidence.ev-v1_2e2_2e3-plain"

    assert jws_a_node in doc["entity"]
    assert jws_b_node in doc["entity"]
    assert kw_jwe_node in doc["entity"]
    assert doc["entity"][jws_a_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][jws_b_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][kw_jwe_node]["cerebro:evidence_id"] == "ev-[REDACTED]"
    assert doc["entity"][benign_node]["cerebro:evidence_id"] == benign_ev_id
    assert claim_jwt_node in doc["entity"]
    assert doc["entity"][claim_jwt_node]["cerebro:claim_id"] == "claim:[REDACTED]"

    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    assert (jws_b_node, jws_a_node) in wdf_pairs
    assert (kw_jwe_node, dir_jwe_node) in wdf_pairs
    assert (benign_node, jws_a_node) in wdf_pairs

    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert (claim_jwt_node, jws_a_node) in wib_pairs
    assert (claim_jwt_node, kw_jwe_node) in wib_pairs
    assert (claim_jwt_node, benign_node) in wib_pairs
    _assert_no_dangling_references(doc)

    from src.core.claims import _provenance_redaction as prov_redaction

    # Linear-time scaling check on long hyphenated benign strings.
    long_hyphen_benign = ("a-" * 16_000) + ".bbb.ccc"
    t0 = time.perf_counter()
    assert prov_redaction._redact_bare_jwts(long_hyphen_benign) == long_hyphen_benign
    assert prov_redaction._has_bare_jwt(long_hyphen_benign) is False
    assert time.perf_counter() - t0 < 0.5


def test_build_run_provenance_null_run_org_rejects_org_owned_children_but_allows_all_null_legacy() -> (
    None
):
    from dataclasses import replace

    base = _make_fixture_records()

    def _with_org(obj: Any, org: uuid.UUID | None) -> Any:
        # Clone SQLAlchemy model instance with a new organization_id.
        cols = {
            col.name: getattr(obj, col.name)
            for col in obj.__table__.columns
            if col.name in obj.__dict__
        }
        cols["organization_id"] = org
        return type(obj)(**cols)

    null_records = RunProvenanceRecords(
        run=_with_org(base.run, None),
        config_snapshot=(
            _with_org(base.config_snapshot, None)
            if base.config_snapshot is not None
            else None
        ),
        tasks=tuple(_with_org(t, None) for t in base.tasks),
        attempts=tuple(_with_org(a, None) for a in base.attempts),
        tool_invocations=tuple(_with_org(i, None) for i in base.tool_invocations),
        artifacts=tuple(_with_org(a, None) for a in base.artifacts),
        evidence=tuple(_with_org(e, None) for e in base.evidence),
        claim_supports=tuple(_with_org(c, None) for c in base.claim_supports),
    )

    # All-null legacy case remains valid.
    legacy_doc = build_run_provenance(null_records)
    assert "cerebro:run.run-1" in legacy_doc["activity"]
    _assert_no_dangling_references(legacy_doc)

    # Any organization-owned child under a run with organization_id=None must fail.
    mismatched_cases = [
        replace(null_records, config_snapshot=_with_org(base.config_snapshot, ORG_A)),
        replace(null_records, tasks=(_with_org(base.tasks[0], ORG_A),)),
        replace(null_records, attempts=(_with_org(base.attempts[0], ORG_A),)),
        replace(
            null_records,
            tool_invocations=(_with_org(base.tool_invocations[0], ORG_A),),
        ),
        replace(
            null_records,
            artifacts=(
                _with_org(base.artifacts[0], ORG_A),
                *null_records.artifacts[1:],
            ),
        ),
        replace(
            null_records,
            evidence=(_with_org(base.evidence[0], ORG_A), *null_records.evidence[1:]),
        ),
        replace(
            null_records,
            claim_supports=(
                _with_org(base.claim_supports[0], ORG_A),
                *null_records.claim_supports[1:],
            ),
        ),
    ]
    for bad_records in mismatched_cases:
        with pytest.raises(ValueError, match="organization"):
            build_run_provenance(bad_records)

    # Converse: org-owned run with null-org child still fails.
    with pytest.raises(ValueError, match="organization"):
        build_run_provenance(
            replace(
                base, evidence=(_with_org(base.evidence[0], None), *base.evidence[1:])
            )
        )


class _FakeDirectPgConn:
    def __init__(self, *, isolation: str | None) -> None:
        self._isolation = isolation
        self.events: list[tuple[Any, ...]] = []

    @property
    def dialect(self) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(name="postgresql")

    def in_transaction(self) -> bool:
        return True

    async def execute(self, stmt: Any, *_args: Any, **_kwargs: Any) -> Any:
        from types import SimpleNamespace

        if "transaction_isolation" in str(stmt):
            self.events.append(("show_iso",))
            return SimpleNamespace(scalar_one_or_none=lambda: self._isolation)
        raise AssertionError(f"Unexpected conn SQL: {stmt}")


class _FakeDirectPgSession:
    def __init__(
        self,
        *,
        in_tx: bool,
        isolation: str | None = "read committed",
        bind: Any = None,
    ) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace

        self._in_tx = in_tx
        self._isolation = isolation
        self.bind = bind or SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
        self.events: list[tuple[Any, ...]] = []
        self.no_autoflush = nullcontext()

    def get_bind(self) -> Any:
        return self.bind

    def in_transaction(self) -> bool:
        return self._in_tx

    async def rollback(self) -> None:
        self.events.append(("rollback",))
        self._in_tx = False

    async def connection(
        self, *, execution_options: dict[str, Any] | None = None
    ) -> Any:
        from types import SimpleNamespace

        iso = (execution_options or {}).get("isolation_level")
        self.events.append(("connection", iso))
        self._in_tx = True
        return SimpleNamespace()

    async def execute(self, stmt: Any, _params: Any = None) -> Any:
        from types import SimpleNamespace

        if "transaction_isolation" in str(stmt):
            self.events.append(("show_iso",))
            return SimpleNamespace(scalar_one_or_none=lambda: self._isolation)
        raise AssertionError(f"Unexpected session SQL: {stmt}")


@pytest.mark.asyncio
async def test_load_run_provenance_records_direct_rejects_active_pg_read_committed_without_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.ext.asyncio import AsyncConnection

    from src.core.claims import _provenance_loader
    from src.core.claims._provenance_loader import ProvenanceSnapshotIsolationError
    from src.core.claims.run_provenance import load_run_provenance_records

    data_reads: list[str] = []

    async def _fail_on_data_read(conn: Any, spec: Any) -> Any:
        data_reads.append(spec.run_id)
        return _make_fixture_records()

    monkeypatch.setattr(
        _provenance_loader, "_load_records_on_connection", _fail_on_data_read
    )

    class _FakeAsyncPgConn(_FakeDirectPgConn, AsyncConnection):
        pass

    # Active READ COMMITTED / READ UNCOMMITTED / unknown fails closed BEFORE any data read or rollback.
    for bad_iso in ("read committed", "read uncommitted", None):
        sess = _FakeDirectPgSession(in_tx=True, isolation=bad_iso)
        with pytest.raises(ProvenanceSnapshotIsolationError):
            await load_run_provenance_records(
                sess,  # type: ignore[arg-type]
                run_id="run-1",
                organization_id=ORG_A,
            )
        assert sess.in_transaction()
        assert ("rollback",) not in sess.events
        assert data_reads == []

    # Outer AsyncConnection in READ COMMITTED also fails closed without starting session tx or rollback.
    outer_conn = _FakeAsyncPgConn(isolation="read committed")
    outer_sess = _FakeDirectPgSession(in_tx=False, bind=outer_conn)
    with pytest.raises(ProvenanceSnapshotIsolationError):
        await load_run_provenance_records(
            outer_sess,  # type: ignore[arg-type]
            run_id="run-1",
            organization_id=ORG_A,
        )
    assert not outer_sess.in_transaction()
    assert outer_sess.events == []
    assert outer_conn.events == [("show_iso",)]
    assert data_reads == []

    # Active REPEATABLE READ and SERIALIZABLE proceed to data read on caller connection.
    for good_iso in ("repeatable read", "serializable"):
        data_reads.clear()
        sess = _FakeDirectPgSession(in_tx=True, isolation=good_iso)
        loaded = await load_run_provenance_records(
            sess,  # type: ignore[arg-type]
            run_id="run-1",
            organization_id=ORG_A,
        )
        assert loaded is not None
        assert data_reads == ["run-1"]
        assert ("rollback",) not in sess.events

    # Clean PG session opens REPEATABLE READ, proceeds without installing any tenant GUC,
    # and ends its loader-owned transaction in finally so subsequent reads stay fresh.
    data_reads.clear()
    clean_sess = _FakeDirectPgSession(in_tx=False, isolation="read committed")
    loaded_clean = await load_run_provenance_records(
        clean_sess,  # type: ignore[arg-type]
        run_id="run-1",
        organization_id=ORG_A,
    )
    assert loaded_clean is not None
    assert clean_sess.events == [("connection", "REPEATABLE READ"), ("rollback",)]
    assert not clean_sess.in_transaction()
    assert data_reads == ["run-1"]

    # Second load on the same clean PG session opens a fresh REPEATABLE READ tx and ends it.
    data_reads.clear()
    loaded_clean_2 = await load_run_provenance_records(
        clean_sess,  # type: ignore[arg-type]
        run_id="run-1",
        organization_id=ORG_A,
    )
    assert loaded_clean_2 is not None
    assert clean_sess.events == [
        ("connection", "REPEATABLE READ"),
        ("rollback",),
        ("connection", "REPEATABLE READ"),
        ("rollback",),
    ]
    assert not clean_sess.in_transaction()
    assert data_reads == ["run-1"]

    # Clean PG session still ends its loader-owned tx when the load returns None or raises.
    async def _return_none(conn: Any, spec: Any) -> Any:
        return None

    monkeypatch.setattr(_provenance_loader, "_load_records_on_connection", _return_none)
    none_sess = _FakeDirectPgSession(in_tx=False, isolation="read committed")
    assert (
        await load_run_provenance_records(
            none_sess,  # type: ignore[arg-type]
            run_id="run-missing",
            organization_id=ORG_A,
        )
        is None
    )
    assert none_sess.events == [("connection", "REPEATABLE READ"), ("rollback",)]
    assert not none_sess.in_transaction()

    async def _raise_too_large(conn: Any, spec: Any) -> Any:
        raise ProvenanceTooLargeError(limit=1, total_nodes=2, counts={"total": 2})

    monkeypatch.setattr(
        _provenance_loader, "_load_records_on_connection", _raise_too_large
    )
    err_sess = _FakeDirectPgSession(in_tx=False, isolation="read committed")
    with pytest.raises(ProvenanceTooLargeError):
        await load_run_provenance_records(
            err_sess,  # type: ignore[arg-type]
            run_id="run-1",
            organization_id=ORG_A,
        )
    assert err_sess.events == [("connection", "REPEATABLE READ"), ("rollback",)]
    assert not err_sess.in_transaction()


@pytest.mark.asyncio
async def test_run_read_service_provenance_unscoped_pg_session_never_installs_org(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from src.api.services.run_read_service import RunReadService
    from src.core.claims import _provenance_loader

    async def _fake_load_on_conn(conn: Any, spec: Any) -> RunProvenanceRecords:
        return _make_fixture_records()

    monkeypatch.setattr(
        _provenance_loader, "_load_records_on_connection", _fake_load_on_conn
    )

    class _FakeUnscopedPgSession:
        def __init__(self) -> None:
            self._in_tx = False
            self.events: list[tuple[Any, ...]] = []
            self.no_autoflush = nullcontext()

        def get_bind(self) -> Any:
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def in_transaction(self) -> bool:
            return self._in_tx

        async def rollback(self) -> None:
            self.events.append(("rollback",))
            self._in_tx = False

        async def connection(
            self, *, execution_options: dict[str, Any] | None = None
        ) -> Any:
            iso = (execution_options or {}).get("isolation_level")
            self.events.append(("connection", iso))
            self._in_tx = True
            return SimpleNamespace()

        async def execute(self, stmt: Any, params: Any = None) -> Any:
            sql = str(stmt)
            if "current_setting" in sql:
                self.events.append(("current_setting",))
                return SimpleNamespace(scalar_one_or_none=lambda: "")
            if "set_config" in sql:
                self.events.append(("set_config", params))
                return SimpleNamespace()
            raise AssertionError(f"Unexpected SQL: {sql}")

    # Direct service call on an explicitly unscoped session (e.g. tenant_session(factory, None))
    # must open REPEATABLE READ, never install app.current_org_id via set_config,
    # and end its loader-owned transaction on exit.
    unscoped = _FakeUnscopedPgSession()
    await RunReadService(unscoped, str(ORG_A)).provenance("run-1")  # type: ignore[arg-type]
    assert unscoped.events == [("connection", "REPEATABLE READ"), ("rollback",)]
    assert not unscoped.in_transaction()
    assert not any(ev[0] == "set_config" for ev in unscoped.events)


def test_build_run_provenance_redacts_adjacent_prefixed_jwt_in_run_id_and_preserves_linear_scan() -> (
    None
):
    import base64
    import hashlib
    import time
    from dataclasses import replace

    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    # Build a valid 106-character run ID with an adjacent alphabetic prefix before a signed JWT.
    hdr = _b64u(b'{"alg":"HS256","typ":"JWT"}')
    pay = _b64u(b'{"sub":"ADJ_RUN_JWT_USER_42"}')
    sig = "ADJ_RUN_JWT_SIG_42_0123456"
    run_id = f"run{hdr}.{pay}.{sig}"
    assert len(run_id) == 106

    base = _make_fixture_records()
    run_cols = {
        col.name: getattr(base.run, col.name) for col in AgentRun.__table__.columns
    }
    run_cols["run_id"] = run_id
    run_with_jwt = AgentRun(**run_cols)

    def _rebind_run(row: Any) -> Any:
        cols = {col.name: getattr(row, col.name) for col in row.__table__.columns}
        if "run_id" in cols:
            cols["run_id"] = run_id
        return type(row)(**cols)

    records = replace(
        base,
        run=run_with_jwt,
        config_snapshot=(
            _rebind_run(base.config_snapshot)
            if base.config_snapshot is not None
            else None
        ),
        tasks=tuple(_rebind_run(r) for r in base.tasks),
        attempts=tuple(_rebind_run(r) for r in base.attempts),
        tool_invocations=tuple(_rebind_run(r) for r in base.tool_invocations),
        artifacts=tuple(_rebind_run(r) for r in base.artifacts),
        evidence=tuple(_rebind_run(r) for r in base.evidence),
        claim_supports=tuple(_rebind_run(r) for r in base.claim_supports),
    )

    doc = build_run_provenance(records)
    serialized = json.dumps(doc)
    for forbidden in (hdr, pay, sig, run_id):
        assert forbidden not in serialized, f"Adjacent-prefixed JWT leaked: {forbidden}"

    expected_run_node = (
        f"cerebro:run.redacted.{hashlib.sha256(run_id.encode('utf-8')).hexdigest()}"
    )
    assert expected_run_node in doc["activity"]
    assert doc["activity"][expected_run_node]["cerebro:run_id"] == "run[REDACTED]"
    wgb_activities = {
        (rel["prov:entity"], rel["prov:activity"])
        for rel in doc["wasGeneratedBy"].values()
    }
    assert ("cerebro:report.report-1", expected_run_node) in wgb_activities
    _assert_no_dangling_references(doc)

    from src.core.claims import _provenance_redaction as prov_redaction

    # Preserve hyphenated prefix, whitespace-padded adjacent headers, adjacent JWE, and URI fail-closed.
    hyphen_jwt = f"run-{hdr}.{pay}.{sig}"
    assert prov_redaction._redact_bare_jwts(hyphen_jwt) == "run-[REDACTED]"
    assert (
        prov_redaction._redact_bare_jwts(f"run-eyJ1234.{pay}.{sig}") == "run-[REDACTED]"
    )

    ws_after_hdr = _b64u(b'{ "alg":"HS256"}')
    ws_lead1_hdr = _b64u(b' {"alg":"HS256"}')
    ws_lead2_hdr = _b64u(b'  {"alg":"HS256"}')
    ws_tabnl_hdr = _b64u(b'\t\n{"alg":"HS256"}')
    jwe_hdr = _b64u(b'{"alg":"RSA-OAEP-256","enc":"A256GCM"}')
    assert (
        prov_redaction._redact_bare_jwts(f"run{ws_after_hdr}.{pay}.{sig}")
        == "run[REDACTED]"
    )
    assert (
        prov_redaction._redact_bare_jwts(f"run{ws_lead1_hdr}.{pay}.{sig}")
        == "run[REDACTED]"
    )
    assert (
        prov_redaction._redact_bare_jwts(f"runey{ws_lead1_hdr}.{pay}.{sig}")
        == "runey[REDACTED]"
    )
    assert (
        prov_redaction._redact_bare_jwts(f"run{ws_lead2_hdr}.{pay}.{sig}")
        == "run[REDACTED]"
    )
    assert (
        prov_redaction._redact_bare_jwts(f"run{ws_tabnl_hdr}.{pay}.{sig}")
        == "run[REDACTED]"
    )
    assert (
        prov_redaction._redact_bare_jwts(f"run123{jwe_hdr}.EKEY_1.IV_1.CT_1.TAG_1")
        == "run123[REDACTED]"
    )
    assert prov_redaction._redact_bare_jwts(f"run{hdr}%2E{pay}%2E{sig}") == "[REDACTED]"
    matcher = prov_redaction._SecretMatcher.build(frozenset())
    assert matcher.redact_uri(f"https://example.org/runs/{run_id}") is None

    # Benign dotted words containing eyJ/eyA/IHs must not be redacted.
    for benign in (
        "hockeyJersey.v1.pdf",
        "moneyJar123.v1.2",
        "keyAccess.v2.txt",
        "run-v1.2.3-plain",
    ):
        assert prov_redaction._has_bare_jwt(benign) is False
        assert prov_redaction._redact_bare_jwts(benign) == benign

    # Preserve strictly linear scaling on long benign and adversarial repeated-eyJ inputs.
    adversarial_inputs = [
        ("a-" * 16_000) + ".bbb.ccc",
        "a" + ("eyJ" * 10_000) + ".bbb.ccc",
        "a" + ("eyJa" * 10_000) + "fQ.bbb.ccc",
        "a" + ("eyAa" * 10_000) + "fQ.bbb.ccc",
    ]
    t0 = time.perf_counter()
    for sample in adversarial_inputs:
        assert prov_redaction._has_bare_jwt(sample) is False
        assert prov_redaction._redact_bare_jwts(sample) == sample
    assert time.perf_counter() - t0 < 0.25


def test_build_run_provenance_omits_source_uri_on_long_jose_header_and_exhausted_scan_while_retaining_benign_uri() -> (
    None
):
    import base64
    import time
    from dataclasses import replace

    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    # Build a valid JOSE JWS header longer than the 4096-char embedded scan tail (4097+ and 5000+).
    long_jws_hdr = _b64u(
        json.dumps({"alg": "HS256", "typ": "JWT", "x5c": ["A" * 3600]}).encode("utf-8")
    )
    assert len(long_jws_hdr) > 4096

    # Build a header at the exact boundary: 4097 chars (1 char past the 4096-char tail).
    # 3072 raw bytes -> 4096 b64u chars; 3073 raw bytes -> 4098 b64u chars; craft exact 4097+ boundary
    # by testing both 4096 (inside window) and 4098 (first valid unpadded base64url length > 4096).
    prefix_json = '{"alg":"HS256","p":"'
    suffix_json = '"}'
    pad_4096 = 3072 - len(prefix_json) - len(suffix_json)
    exact_4096_hdr = _b64u((prefix_json + ("B" * pad_4096) + suffix_json).encode())
    assert len(exact_4096_hdr) == 4096
    pad_over = 3073 - len(prefix_json) - len(suffix_json)
    just_over_4096_hdr = _b64u((prefix_json + ("C" * pad_over) + suffix_json).encode())
    assert len(just_over_4096_hdr) == 4098

    long_jwe_hdr = _b64u(
        json.dumps({"alg": "RSA-OAEP-256", "enc": "A256GCM", "kid": "K" * 3600}).encode(
            "utf-8"
        )
    )
    assert len(long_jwe_hdr) > 4096

    # Build a valid header <= 4096 chars whose tail contains >16 aligned embedded IHs candidates
    # (exhausting the parse budget before reaching the real header start).
    budget_exhaust_hdr = _b64u(
        json.dumps({"alg": "HS256", "pad": "aa" + (" { " * 24)}).encode("utf-8")
    )
    assert len(budget_exhaust_hdr) < 4096
    from src.core.claims._provenance_redaction import _parse_jwt_header_dict

    assert _parse_jwt_header_dict(budget_exhaust_hdr) is not None

    pay = _b64u(b'{"sub":"LONG_JOSE_URI_LEAK_USER"}')
    sig = "LONG_JOSE_URI_SIG_99887766"
    jwe_ek = "LONG_JWE_EKEY_9988"
    jwe_iv = "LONG_JWE_IV_9988"
    jwe_ct = "LONG_JWE_CT_9988"
    jwe_tag = "LONG_JWE_TAG_9988"

    benign_short_uri = "https://papers.example.org/articles/hockeyJersey.v1.pdf?ref=42"
    benign_long_uri = (
        "https://papers.example.org/archive/" + ("slug-" * 350) + "paper.2026.pdf"
    )
    benign_long_eyj_uri = (
        "https://papers.example.org/archive/"
        + ("hockeyJersey_" * 140)
        + "report.2026.pdf"
    )

    base = _make_fixture_records()

    def _ev(ev_id: str, uri: str, offset_sec: int) -> AgentEvidence:
        return AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=[],
            acquired_at=T0 + timedelta(seconds=offset_sec),
        )

    extra_evidence = (
        _ev(
            "ev-long-jws-path",
            f"https://example.org/runs/tok{long_jws_hdr}.{pay}.{sig}",
            30,
        ),
        _ev(
            "ev-boundary-4096",
            f"https://example.org/runs/tok{exact_4096_hdr}.{pay}.{sig}",
            31,
        ),
        _ev(
            "ev-boundary-over",
            f"https://example.org/runs/a{just_over_4096_hdr}.{pay}.{sig}",
            32,
        ),
        _ev(
            "ev-long-jwe-kw",
            f"https://example.org/runs/tok{long_jwe_hdr}.{jwe_ek}.{jwe_iv}.{jwe_ct}.{jwe_tag}",
            33,
        ),
        _ev(
            "ev-long-jwe-dir",
            f"https://example.org/runs/tok{long_jwe_hdr}..{jwe_iv}.{jwe_ct}.{jwe_tag}",
            34,
        ),
        _ev(
            "ev-long-jws-query",
            f"https://example.org/doc?ref=1&item=tok{long_jws_hdr}.{pay}.{sig}",
            35,
        ),
        _ev(
            "ev-long-jws-pct",
            f"https://example.org/runs/tok{long_jws_hdr}%2E{pay}%2E{sig}",
            36,
        ),
        _ev(
            "ev-budget-exhaust",
            f"https://example.org/runs/tok{budget_exhaust_hdr}.{pay}.{sig}",
            37,
        ),
        _ev("ev-benign-short", benign_short_uri, 38),
        _ev("ev-benign-long", benign_long_uri, 39),
        _ev("ev-benign-long-eyj", benign_long_eyj_uri, 40),
    )
    records = replace(base, evidence=(*base.evidence, *extra_evidence))

    t0 = time.perf_counter()
    doc = build_run_provenance(records)
    assert time.perf_counter() - t0 < 1.0

    serialized = json.dumps(doc)
    for forbidden in (
        long_jws_hdr,
        exact_4096_hdr,
        just_over_4096_hdr,
        long_jwe_hdr,
        budget_exhaust_hdr,
        pay,
        sig,
        jwe_ek,
        jwe_iv,
        jwe_ct,
        jwe_tag,
    ):
        assert forbidden not in serialized, (
            f"Long JOSE token leaked from URI: {forbidden[:40]}"
        )

    ev_by_id = {
        attrs["cerebro:evidence_id"]: attrs
        for attrs in doc["entity"].values()
        if "cerebro:evidence_id" in attrs
    }
    for omitted_id in (
        "ev-long-jws-path",
        "ev-boundary-4096",
        "ev-boundary-over",
        "ev-long-jwe-kw",
        "ev-long-jwe-dir",
        "ev-long-jws-query",
        "ev-long-jws-pct",
        "ev-budget-exhaust",
    ):
        assert "cerebro:source_uri" not in ev_by_id[omitted_id], omitted_id

    assert ev_by_id["ev-benign-short"]["cerebro:source_uri"] == benign_short_uri
    assert ev_by_id["ev-benign-long"]["cerebro:source_uri"] == benign_long_uri
    assert ev_by_id["ev-benign-long-eyj"]["cerebro:source_uri"] == benign_long_eyj_uri
    _assert_no_dangling_references(doc)


def test_build_run_provenance_redacts_doubly_percent_encoded_configured_secret_in_identifiers() -> (
    None
):
    import hashlib
    from dataclasses import replace
    from urllib.parse import quote

    secret_val = "CFG_SEC/RET+VAL=9876"
    single_enc = quote(secret_val, safe="")
    double_enc = quote(single_enc, safe="")
    triple_enc = quote(double_enc, safe="")
    quad_enc = quote(triple_enc, safe="")
    # Non-canonical single encoding of alphanumeric prefix character ('C' -> %43).
    noncanon_enc = "%43" + secret_val[1:]

    ev_dbl_id = f"ev-{double_enc}"
    ev_dbl_2_id = f"ev-alt-{double_enc}"
    ev_triple_id = f"ev-tri-{triple_enc}"
    ev_quad_id = f"ev-quad-{quad_enc}"
    ev_noncanon_id = f"ev-nc-{noncanon_enc}"
    ev_benign_pct_id = "ev-50%25+ok"
    ev_literal_redacted_id = "[REDACTED]"
    claim_dbl_id = f"claim:{double_enc}"
    snap_dbl_id = f"snap-{double_enc}"
    rep_dbl_id = f"rep-{double_enc}"
    inv_dbl_id = f"inv-{double_enc}"
    att_dbl_id = f"att-{double_enc}"
    task_dbl_id = f"task-{double_enc}"
    worker_dbl = f"worker-{double_enc}"

    base = _make_fixture_records()
    task_dbl = AgentRunTask(
        task_id=task_dbl_id,
        run_id="run-1",
        organization_id=ORG_A,
        task_key="dbl_task",
        task_type="research",
        objective="Test doubly-encoded secret redaction",
        idempotency_key="task-dbl-idem",
        assigned_worker_type=worker_dbl,
        input={},
        status="succeeded",
        started_at=T0,
        completed_at=T0 + timedelta(minutes=1),
        created_at=T0,
        updated_at=T0 + timedelta(minutes=1),
    )
    att_dbl = AgentTaskAttempt(
        attempt_id=att_dbl_id,
        task_id=task_dbl_id,
        run_id="run-1",
        organization_id=ORG_A,
        ordinal=1,
        idempotency_key="att-dbl-idem",
        status="succeeded",
        started_at=T0,
        completed_at=T0 + timedelta(minutes=1),
        created_at=T0,
        updated_at=T0 + timedelta(minutes=1),
    )
    inv_dbl = AgentToolInvocation(
        tool_invocation_id=inv_dbl_id,
        run_id="run-1",
        task_id=task_dbl_id,
        attempt_id=att_dbl_id,
        organization_id=ORG_A,
        tool_name="mcp.search",
        tool_version="1.0.0",
        status="succeeded",
        capability_scope="search",
        idempotency_key="inv-dbl-idem",
        input={},
        input_trust="user_supplied",
        input_sha256=DIGEST_A,
        output={},
        output_trust="external_untrusted",
        output_sha256=DIGEST_B,
        capability_decision_effect="allow",
        capability_grant_id="grant-dbl",
        request_fingerprint=DIGEST_C,
        producer_kind="system",
        requested_at=T0 + timedelta(seconds=5),
        completed_at=T0 + timedelta(seconds=10),
    )
    snap_dbl = AgentArtifact(
        artifact_id=snap_dbl_id,
        run_id="run-1",
        task_id=task_dbl_id,
        attempt_id=att_dbl_id,
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="application/ld+json",
        storage_uri="file:///tmp/snap-dbl",
        content_sha256=DIGEST_A,
        status="final",
        trust="external_untrusted",
        producer="mcp.search",
        producer_kind="system",
        metadata_={},
        created_at=T0 + timedelta(seconds=11),
        updated_at=T0 + timedelta(seconds=11),
    )
    rep_dbl = AgentArtifact(
        artifact_id=rep_dbl_id,
        run_id="run-1",
        task_id=task_dbl_id,
        attempt_id=att_dbl_id,
        organization_id=ORG_A,
        kind="research_report",
        media_type="application/json",
        storage_uri="memory://artifacts/rep-dbl",
        content_sha256=DIGEST_R2,
        status="final",
        trust="derived_untrusted",
        producer="direct_execution_service",
        producer_kind="system",
        metadata_={},
        created_at=T0 + timedelta(minutes=2),
        updated_at=T0 + timedelta(minutes=2),
    )

    def _mk_ev(
        ev_id: str,
        *,
        snap_id: str = snap_dbl_id,
        inv_id: str = inv_dbl_id,
        parents: list[str] | None = None,
        sec: int = 15,
    ) -> AgentEvidence:
        return AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id=task_dbl_id,
            organization_id=ORG_A,
            source_type="search_result",
            source_uri="https://papers.example.org/dbl",
            snapshot_artifact_id=snap_id,
            content_sha256=DIGEST_A,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id=inv_id,
            parent_evidence_ids=parents or [],
            acquired_at=T0 + timedelta(seconds=sec),
        )

    claim_dbl = AgentClaimSupport(
        claim_support_id="cs-dbl-1",
        run_id="run-1",
        artifact_id=rep_dbl_id,
        claim_id=claim_dbl_id,
        organization_id=ORG_A,
        claim_text="Hidden claim body",
        status="supported",
        evidence_ids=[ev_dbl_id, ev_dbl_2_id, ev_benign_pct_id, ev_literal_redacted_id],
        evidence_count=4,
        absent_evidence_reason=None,
        evaluator_id="eval.claim",
        evaluator_version="1.0.0",
        producer_kind="system",
        explanation="ok",
        evaluated_at=T0 + timedelta(minutes=2, seconds=5),
        recorded_at=T0 + timedelta(minutes=2, seconds=5),
    )

    records = replace(
        base,
        tasks=(*base.tasks, task_dbl),
        attempts=(*base.attempts, att_dbl),
        tool_invocations=(*base.tool_invocations, inv_dbl),
        artifacts=(*base.artifacts, snap_dbl, rep_dbl),
        evidence=(
            *base.evidence,
            _mk_ev(ev_dbl_id, sec=15),
            _mk_ev(ev_dbl_2_id, parents=[ev_dbl_id], sec=16),
            _mk_ev(ev_triple_id, sec=17),
            _mk_ev(ev_quad_id, sec=18),
            _mk_ev(ev_noncanon_id, sec=19),
            _mk_ev(ev_benign_pct_id, parents=[ev_dbl_id], sec=20),
            _mk_ev(ev_literal_redacted_id, sec=21),
        ),
        claim_supports=(*base.claim_supports, claim_dbl),
    )

    doc = build_run_provenance(records, known_secret_values=frozenset({secret_val}))
    serialized = json.dumps(doc)
    for forbidden in (
        secret_val,
        single_enc,
        double_enc,
        triple_enc,
        quad_enc,
        noncanon_enc,
    ):
        assert forbidden not in serialized, f"Encoded secret leaked: {forbidden}"

    def _sha(raw: str) -> str:
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    ev_dbl_node = f"cerebro:evidence.redacted.{_sha(ev_dbl_id)}"
    ev_dbl_2_node = f"cerebro:evidence.redacted.{_sha(ev_dbl_2_id)}"
    ev_triple_node = f"cerebro:evidence.redacted.{_sha(ev_triple_id)}"
    ev_quad_node = f"cerebro:evidence.redacted.{_sha(ev_quad_id)}"
    ev_noncanon_node = f"cerebro:evidence.redacted.{_sha(ev_noncanon_id)}"
    ev_benign_node = "cerebro:evidence.ev-50_2525_2bok"
    ev_lit_node = "cerebro:evidence._5bREDACTED_5d"
    snap_dbl_node = f"cerebro:snapshot.redacted.{_sha(snap_dbl_id)}"
    rep_dbl_node = f"cerebro:report.redacted.{_sha(rep_dbl_id)}"
    inv_dbl_node = f"cerebro:invocation.redacted.{_sha(inv_dbl_id)}"
    att_dbl_node = f"cerebro:attempt.redacted.{_sha(att_dbl_id)}"
    agent_dbl_node = f"cerebro:agent.redacted.{_sha(worker_dbl)}"
    claim_dbl_node = (
        f"cerebro:claim.redacted-both.{_sha(rep_dbl_id)}.{_sha(claim_dbl_id)}"
    )

    for node in (
        ev_dbl_node,
        ev_dbl_2_node,
        ev_triple_node,
        ev_quad_node,
        ev_noncanon_node,
        ev_benign_node,
        ev_lit_node,
        snap_dbl_node,
        rep_dbl_node,
        claim_dbl_node,
    ):
        assert node in doc["entity"], f"Missing expected entity key: {node}"

    assert doc["entity"][ev_dbl_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][ev_dbl_2_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][ev_triple_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][ev_quad_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][ev_noncanon_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][ev_benign_node]["cerebro:evidence_id"] == ev_benign_pct_id
    assert doc["entity"][ev_lit_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][snap_dbl_node]["cerebro:media_type"] == "application/ld+json"
    assert doc["entity"][claim_dbl_node]["cerebro:artifact_id"] == "[REDACTED]"
    assert doc["entity"][claim_dbl_node]["cerebro:claim_id"] == "[REDACTED]"
    assert inv_dbl_node in doc["activity"]
    assert doc["activity"][inv_dbl_node]["cerebro:task_id"] == "[REDACTED]"
    assert att_dbl_node in doc["activity"]
    assert agent_dbl_node in doc["agent"]
    assert doc["agent"][agent_dbl_node]["cerebro:worker_type"] == "[REDACTED]"

    wgb_pairs = {
        (rel["prov:entity"], rel["prov:activity"])
        for rel in doc["wasGeneratedBy"].values()
    }
    assert (ev_dbl_node, inv_dbl_node) in wgb_pairs
    assert (ev_dbl_2_node, inv_dbl_node) in wgb_pairs

    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    assert (ev_dbl_node, snap_dbl_node) in wdf_pairs
    assert (ev_dbl_2_node, ev_dbl_node) in wdf_pairs
    assert (ev_benign_node, ev_dbl_node) in wdf_pairs

    hm_pairs = {
        (rel["prov:collection"], rel["prov:entity"])
        for rel in doc["hadMember"].values()
    }
    assert (rep_dbl_node, claim_dbl_node) in hm_pairs

    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert (claim_dbl_node, ev_dbl_node) in wib_pairs
    assert (claim_dbl_node, ev_dbl_2_node) in wib_pairs
    assert (claim_dbl_node, ev_benign_node) in wib_pairs
    assert (claim_dbl_node, ev_lit_node) in wib_pairs

    waw_pairs = {
        (rel["prov:activity"], rel["prov:agent"])
        for rel in doc["wasAssociatedWith"].values()
    }
    assert (att_dbl_node, agent_dbl_node) in waw_pairs
    _assert_no_dangling_references(doc)


def test_build_run_provenance_redacts_mixed_form_and_percent_encoded_secrets_in_identifiers_and_uris() -> (
    None
):
    import hashlib
    from dataclasses import replace
    from urllib.parse import quote, quote_plus

    secret_val = "MIXED KEY+SEC/RET=42"
    # Space encoded as '+', literal '+' encoded once (%2B), '/' and '=' double-encoded.
    # Repeated unquote yields "MIXED+KEY+SEC/RET=42" (misses space);
    # repeated unquote_plus yields "MIXED KEY SEC/RET=42" (turns '+' into space).
    # Only mixed unquote_plus -> unquote recovers secret_val.
    mixed_2round = quote_plus(quote(secret_val, safe=" +"))
    mixed_3round = quote(mixed_2round, safe="")
    assert mixed_2round == "MIXED+KEY%2BSEC%252FRET%253D42"

    ev_mixed_id = f"ev-{mixed_2round}"
    ev_mixed_3_id = f"ev-tri-{mixed_3round}"
    ev_benign_3round_id = "ev-50%252520+ok"
    ev_nonconv_4round_id = "ev-50%25252520+ok"
    claim_mixed_id = f"claim:{mixed_2round}"
    snap_mixed_id = f"snap-{mixed_2round}"
    rep_mixed_id = f"rep-{mixed_2round}"
    inv_mixed_id = f"inv-{mixed_2round}"
    att_mixed_id = f"att-{mixed_2round}"
    task_mixed_id = f"task-{mixed_2round}"
    worker_mixed = f"worker-{mixed_2round}"

    base = _make_fixture_records()
    task_mixed = AgentRunTask(
        task_id=task_mixed_id,
        run_id="run-1",
        organization_id=ORG_A,
        task_key="mixed_task",
        task_type="research",
        objective="Test mixed form/percent secret redaction",
        idempotency_key="task-mixed-idem",
        assigned_worker_type=worker_mixed,
        input={},
        status="succeeded",
        started_at=T0,
        completed_at=T0 + timedelta(minutes=1),
        created_at=T0,
        updated_at=T0 + timedelta(minutes=1),
    )
    att_mixed = AgentTaskAttempt(
        attempt_id=att_mixed_id,
        task_id=task_mixed_id,
        run_id="run-1",
        organization_id=ORG_A,
        ordinal=1,
        idempotency_key="att-mixed-idem",
        status="succeeded",
        started_at=T0,
        completed_at=T0 + timedelta(minutes=1),
        created_at=T0,
        updated_at=T0 + timedelta(minutes=1),
    )
    inv_mixed = AgentToolInvocation(
        tool_invocation_id=inv_mixed_id,
        run_id="run-1",
        task_id=task_mixed_id,
        attempt_id=att_mixed_id,
        organization_id=ORG_A,
        tool_name="mcp.search",
        tool_version="1.0.0",
        status="succeeded",
        capability_scope="search",
        idempotency_key="inv-mixed-idem",
        input={},
        input_trust="user_supplied",
        input_sha256=DIGEST_A,
        output={},
        output_trust="external_untrusted",
        output_sha256=DIGEST_B,
        capability_decision_effect="allow",
        capability_grant_id="grant-mixed",
        request_fingerprint=DIGEST_C,
        producer_kind="system",
        requested_at=T0 + timedelta(seconds=5),
        completed_at=T0 + timedelta(seconds=10),
    )
    snap_mixed = AgentArtifact(
        artifact_id=snap_mixed_id,
        run_id="run-1",
        task_id=task_mixed_id,
        attempt_id=att_mixed_id,
        organization_id=ORG_A,
        kind="source_snapshot",
        media_type="application/ld+json",
        storage_uri="file:///tmp/snap-mixed",
        content_sha256=DIGEST_A,
        status="final",
        trust="external_untrusted",
        producer="mcp.search",
        producer_kind="system",
        metadata_={},
        created_at=T0 + timedelta(seconds=11),
        updated_at=T0 + timedelta(seconds=11),
    )
    rep_mixed = AgentArtifact(
        artifact_id=rep_mixed_id,
        run_id="run-1",
        task_id=task_mixed_id,
        attempt_id=att_mixed_id,
        organization_id=ORG_A,
        kind="research_report",
        media_type="application/json",
        storage_uri="memory://artifacts/rep-mixed",
        content_sha256=DIGEST_R2,
        status="final",
        trust="derived_untrusted",
        producer="direct_execution_service",
        producer_kind="system",
        metadata_={},
        created_at=T0 + timedelta(minutes=2),
        updated_at=T0 + timedelta(minutes=2),
    )

    def _mk_ev(
        ev_id: str,
        *,
        uri: str = "https://papers.example.org/mixed",
        parents: list[str] | None = None,
        sec: int = 25,
    ) -> AgentEvidence:
        return AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id=task_mixed_id,
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=uri,
            snapshot_artifact_id=snap_mixed_id,
            content_sha256=DIGEST_A,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id=inv_mixed_id,
            parent_evidence_ids=parents or [],
            acquired_at=T0 + timedelta(seconds=sec),
        )

    claim_mixed = AgentClaimSupport(
        claim_support_id="cs-mixed-1",
        run_id="run-1",
        artifact_id=rep_mixed_id,
        claim_id=claim_mixed_id,
        organization_id=ORG_A,
        claim_text="Hidden claim body",
        status="supported",
        evidence_ids=[ev_mixed_id, ev_mixed_3_id, ev_benign_3round_id],
        evidence_count=3,
        absent_evidence_reason=None,
        evaluator_id="eval.claim",
        evaluator_version="1.0.0",
        producer_kind="system",
        explanation="ok",
        evaluated_at=T0 + timedelta(minutes=2, seconds=5),
        recorded_at=T0 + timedelta(minutes=2, seconds=5),
    )

    records = replace(
        base,
        tasks=(*base.tasks, task_mixed),
        attempts=(*base.attempts, att_mixed),
        tool_invocations=(*base.tool_invocations, inv_mixed),
        artifacts=(*base.artifacts, snap_mixed, rep_mixed),
        evidence=(
            *base.evidence,
            _mk_ev(ev_mixed_id, sec=25),
            _mk_ev(ev_mixed_3_id, parents=[ev_mixed_id], sec=26),
            _mk_ev(
                "ev-mixed-uri",
                uri=f"https://papers.example.org/items/{mixed_2round}",
                parents=[ev_mixed_id],
                sec=27,
            ),
            _mk_ev(ev_benign_3round_id, sec=28),
            _mk_ev(ev_nonconv_4round_id, sec=29),
        ),
        claim_supports=(*base.claim_supports, claim_mixed),
    )

    doc = build_run_provenance(records, known_secret_values=frozenset({secret_val}))
    serialized = json.dumps(doc)
    for forbidden in (secret_val, mixed_2round, mixed_3round):
        assert forbidden not in serialized, f"Mixed-encoded secret leaked: {forbidden}"

    def _sha(raw: str) -> str:
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    ev_mixed_node = f"cerebro:evidence.redacted.{_sha(ev_mixed_id)}"
    ev_mixed_3_node = f"cerebro:evidence.redacted.{_sha(ev_mixed_3_id)}"
    ev_nonconv_node = f"cerebro:evidence.redacted.{_sha(ev_nonconv_4round_id)}"
    ev_benign_node = "cerebro:evidence.ev-50_25252520_2bok"
    snap_mixed_node = f"cerebro:snapshot.redacted.{_sha(snap_mixed_id)}"
    rep_mixed_node = f"cerebro:report.redacted.{_sha(rep_mixed_id)}"
    inv_mixed_node = f"cerebro:invocation.redacted.{_sha(inv_mixed_id)}"
    att_mixed_node = f"cerebro:attempt.redacted.{_sha(att_mixed_id)}"
    agent_mixed_node = f"cerebro:agent.redacted.{_sha(worker_mixed)}"
    claim_mixed_node = (
        f"cerebro:claim.redacted-both.{_sha(rep_mixed_id)}.{_sha(claim_mixed_id)}"
    )

    assert doc["entity"][ev_mixed_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][ev_mixed_3_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][ev_nonconv_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][ev_benign_node]["cerebro:evidence_id"] == ev_benign_3round_id
    assert "cerebro:source_uri" not in doc["entity"]["cerebro:evidence.ev-mixed-uri"]
    assert doc["entity"][snap_mixed_node]["cerebro:artifact_id"] == "[REDACTED]"
    assert doc["entity"][rep_mixed_node]["cerebro:artifact_id"] == "[REDACTED]"
    assert doc["entity"][claim_mixed_node]["cerebro:artifact_id"] == "[REDACTED]"
    assert doc["entity"][claim_mixed_node]["cerebro:claim_id"] == "[REDACTED]"
    assert doc["activity"][inv_mixed_node]["cerebro:tool_invocation_id"] == "[REDACTED]"
    assert doc["activity"][inv_mixed_node]["cerebro:task_id"] == "[REDACTED]"
    assert doc["activity"][att_mixed_node]["cerebro:attempt_id"] == "[REDACTED]"
    assert doc["agent"][agent_mixed_node]["cerebro:worker_type"] == "[REDACTED]"

    wgb_pairs = {
        (rel["prov:entity"], rel["prov:activity"])
        for rel in doc["wasGeneratedBy"].values()
    }
    assert (ev_mixed_node, inv_mixed_node) in wgb_pairs
    assert (ev_mixed_3_node, inv_mixed_node) in wgb_pairs

    wdf_pairs = {
        (rel["prov:generatedEntity"], rel["prov:usedEntity"])
        for rel in doc["wasDerivedFrom"].values()
    }
    assert (ev_mixed_node, snap_mixed_node) in wdf_pairs
    assert (ev_mixed_3_node, ev_mixed_node) in wdf_pairs
    assert ("cerebro:evidence.ev-mixed-uri", ev_mixed_node) in wdf_pairs

    hm_pairs = {
        (rel["prov:collection"], rel["prov:entity"])
        for rel in doc["hadMember"].values()
    }
    assert (rep_mixed_node, claim_mixed_node) in hm_pairs

    wib_pairs = {
        (rel["prov:influencee"], rel["prov:influencer"])
        for rel in doc["wasInfluencedBy"].values()
    }
    assert (claim_mixed_node, ev_mixed_node) in wib_pairs
    assert (claim_mixed_node, ev_mixed_3_node) in wib_pairs
    assert (claim_mixed_node, ev_benign_node) in wib_pairs

    waw_pairs = {
        (rel["prov:activity"], rel["prov:agent"])
        for rel in doc["wasAssociatedWith"].values()
    }
    assert (att_mixed_node, agent_mixed_node) in waw_pairs
    _assert_no_dangling_references(doc)


def test_build_run_provenance_fails_closed_on_deeply_nested_jose_header_recursion_error() -> (
    None
):
    import base64
    import hashlib
    from dataclasses import replace

    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    depth = 10_000
    deep_eyj_raw = b'{"alg":"HS256","a":' + (b"[" * depth) + (b"]" * depth) + b"}"
    deep_ws_raw = b' {"alg":"HS256","a":' + (b"[" * depth) + (b"]" * depth) + b"}"
    deep_pay_raw = b'{"sub":"u","d":' + (b"[" * depth) + (b"]" * depth) + b"}"
    with pytest.raises(RecursionError):
        json.loads(deep_eyj_raw.decode("utf-8"))
    with pytest.raises(RecursionError):
        json.loads(deep_ws_raw.decode("utf-8"))

    deep_eyj_hdr = _b64u(deep_eyj_raw)
    deep_ws_hdr = _b64u(deep_ws_raw)
    deep_pay = _b64u(deep_pay_raw)
    assert deep_eyj_hdr.startswith("eyJ")
    assert deep_ws_hdr.startswith("IHs")

    none_hdr = _b64u(b'{"alg":"none","typ":"JWT"}')
    pay = _b64u(b'{"sub":"DEEP_JOSE_SUB"}')
    sig = "DEEP_JOSE_SIG_554433"
    jwe_iv = "DEEP_JWE_IV_55"
    jwe_ct = "DEEP_JWE_CT_55"
    jwe_tag = "DEEP_JWE_TAG_55"
    benign_uri = "https://papers.example.org/articles/clean.2026.pdf"
    deep_ws_id = f"{deep_ws_hdr}.{pay}.{sig}"
    deep_eyj_sep_id = f"ev-{deep_eyj_hdr}.{pay}.{sig}"

    base = _make_fixture_records()

    def _ev(ev_id: str, uri: str, offset_sec: int) -> AgentEvidence:
        return AgentEvidence(
            evidence_id=ev_id,
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=[],
            acquired_at=T0 + timedelta(seconds=offset_sec),
        )

    extra_evidence = (
        _ev(
            "ev-deep-eyj",
            f"https://example.org/runs/{deep_eyj_hdr}.{pay}.{sig}",
            30,
        ),
        _ev(
            "ev-deep-ws",
            f"https://example.org/runs/{deep_ws_hdr}.{pay}.{sig}",
            31,
        ),
        _ev(
            "ev-deep-prefixed",
            f"https://example.org/runs/tok{deep_eyj_hdr}.{pay}.{sig}",
            32,
        ),
        _ev(
            "ev-deep-jwe",
            f"https://example.org/runs/{deep_ws_hdr}..{jwe_iv}.{jwe_ct}.{jwe_tag}",
            33,
        ),
        _ev(
            "ev-deep-jwe-kw",
            f"https://example.org/runs/{deep_ws_hdr}.ek.{jwe_iv}.ct.{jwe_tag}",
            34,
        ),
        _ev(
            "ev-deep-alg-none",
            f"https://example.org/runs/{none_hdr}.{deep_pay}.",
            35,
        ),
        _ev(deep_ws_id, benign_uri, 36),
        _ev(deep_eyj_sep_id, benign_uri, 37),
        _ev("ev-deep-benign", benign_uri, 38),
    )
    records = replace(base, evidence=(*base.evidence, *extra_evidence))

    doc = build_run_provenance(records)
    serialized = json.dumps(doc)
    for forbidden in (
        deep_eyj_hdr,
        deep_ws_hdr,
        deep_pay,
        pay,
        sig,
        jwe_iv,
        jwe_ct,
        jwe_tag,
    ):
        assert forbidden not in serialized, (
            f"Deeply nested JOSE token leaked: {forbidden[:40]}"
        )

    for ev_id in (
        "ev-deep-eyj",
        "ev-deep-ws",
        "ev-deep-prefixed",
        "ev-deep-jwe",
        "ev-deep-jwe-kw",
        "ev-deep-alg-none",
    ):
        node = f"cerebro:evidence.{ev_id}"
        assert node in doc["entity"], f"Evidence entity dropped: {node}"
        assert doc["entity"][node]["cerebro:evidence_id"] == ev_id
        assert "cerebro:source_uri" not in doc["entity"][node], ev_id

    deep_ws_node = f"cerebro:evidence.redacted.{hashlib.sha256(deep_ws_id.encode('utf-8')).hexdigest()}"
    deep_eyj_sep_node = f"cerebro:evidence.redacted.{hashlib.sha256(deep_eyj_sep_id.encode('utf-8')).hexdigest()}"
    assert doc["entity"][deep_ws_node]["cerebro:evidence_id"] == "[REDACTED]"
    assert doc["entity"][deep_eyj_sep_node]["cerebro:evidence_id"] == "ev-[REDACTED]"
    assert (
        doc["entity"]["cerebro:evidence.ev-deep-benign"]["cerebro:source_uri"]
        == benign_uri
    )
    _assert_no_dangling_references(doc)


@pytest.mark.asyncio
async def test_postgres_autocommit_detection_and_restore_real_async_connection(
    tmp_path: Any,
) -> None:
    from sqlalchemy.ext.asyncio import create_async_engine

    from src.core.claims._provenance_loader import (
        _postgres_connection_is_autocommit,
        _restore_postgres_connection_isolation,
    )

    # 1. Default engine + explicit connection AUTOCOMMIT detects AUTOCOMMIT and restores it.
    default_engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'autocommit_default.db'}"
    )
    try:
        async with default_engine.connect() as conn:
            assert not hasattr(conn, "get_execution_options")
            assert _postgres_connection_is_autocommit(conn) is False

            await conn.execution_options(isolation_level="AUTOCOMMIT")
            assert _postgres_connection_is_autocommit(conn) is True

            await conn.execution_options(isolation_level="SERIALIZABLE")
            assert _postgres_connection_is_autocommit(conn) is False
            await _restore_postgres_connection_isolation(conn, "AUTOCOMMIT")
            assert (
                conn.sync_connection.get_execution_options().get("isolation_level")
                == "AUTOCOMMIT"
            )
            fairy = conn.sync_connection._dbapi_connection
            assert fairy is not None
            assert fairy.dbapi_connection.isolation_level is None
    finally:
        await default_engine.dispose()

    # 2. Engine default AUTOCOMMIT + explicit connection SERIALIZABLE is NOT autocommit.
    ac_engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'autocommit_eng.db'}",
        isolation_level="AUTOCOMMIT",
    )
    try:
        async with ac_engine.connect() as conn:
            assert _postgres_connection_is_autocommit(conn) is True

            await conn.execution_options(isolation_level="SERIALIZABLE")
            assert _postgres_connection_is_autocommit(conn) is False
    finally:
        await ac_engine.dispose()

    # 3. Engine created via execution_options(isolation_level="AUTOCOMMIT") detects
    # AUTOCOMMIT by default and respects per-connection override to SERIALIZABLE.
    base_engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'autocommit_base.db'}"
    )
    try:
        opt_ac_engine = base_engine.execution_options(isolation_level="AUTOCOMMIT")
        async with opt_ac_engine.connect() as conn:
            assert _postgres_connection_is_autocommit(conn) is True
            await conn.execution_options(isolation_level="SERIALIZABLE")
            assert _postgres_connection_is_autocommit(conn) is False
    finally:
        await base_engine.dispose()


class _PgActiveConnStub:
    def __init__(
        self,
        *,
        isolation: str = "repeatable read",
        conn_opt_iso: str | None = None,
        eng_opt_iso: str | None = None,
        on_connect_iso: str | None = None,
        dbapi_autocommit: bool = False,
        dbapi_iso: str | None = None,
        driver_in_tx: bool | None = True,
    ) -> None:
        from types import SimpleNamespace

        self._isolation = isolation
        self._conn_opts = (
            {"isolation_level": conn_opt_iso} if conn_opt_iso is not None else {}
        )
        self._eng_opts = (
            {"isolation_level": eng_opt_iso} if eng_opt_iso is not None else {}
        )
        self.events: list[tuple[Any, ...]] = []
        dbapi_conn = SimpleNamespace(
            autocommit=dbapi_autocommit,
            isolation_level=dbapi_iso,
        )
        driver_conn = (
            SimpleNamespace(is_in_transaction=lambda: driver_in_tx)
            if driver_in_tx is not None
            else None
        )
        engine = SimpleNamespace(
            dialect=SimpleNamespace(
                name="postgresql",
                _on_connect_isolation_level=on_connect_iso,
            ),
            get_execution_options=lambda: dict(self._eng_opts),
        )
        self._sync_connection = SimpleNamespace(
            engine=engine,
            dialect=engine.dialect,
            get_execution_options=lambda: dict(self._conn_opts),
            _dbapi_connection=SimpleNamespace(
                dbapi_connection=dbapi_conn,
                driver_connection=driver_conn,
            ),
        )

    @property
    def dialect(self) -> Any:
        return self._sync_connection.dialect

    @property
    def sync_connection(self) -> Any:
        return self._sync_connection

    def in_transaction(self) -> bool:
        return True

    async def execute(self, stmt: Any, *_args: Any, **_kwargs: Any) -> Any:
        from types import SimpleNamespace

        if "transaction_isolation" in str(stmt):
            self.events.append(("show_iso",))
            return SimpleNamespace(scalar_one_or_none=lambda: self._isolation)
        raise AssertionError(f"Unexpected conn SQL: {stmt}")


class _PgActiveSessionStub:
    def __init__(
        self,
        *,
        conn: _PgActiveConnStub,
        in_tx: bool = True,
        bind: Any = None,
    ) -> None:
        from contextlib import nullcontext

        self._conn = conn
        self._in_tx = in_tx
        self.bind = bind if bind is not None else conn.sync_connection.engine
        self.events: list[tuple[Any, ...]] = []
        self.no_autoflush = nullcontext()

    def get_bind(self) -> Any:
        return self.bind

    def in_transaction(self) -> bool:
        return self._in_tx

    async def rollback(self) -> None:
        self.events.append(("rollback",))
        self._in_tx = False

    async def connection(
        self, *, execution_options: dict[str, Any] | None = None
    ) -> Any:
        self.events.append(("connection", execution_options))
        self._in_tx = True
        return self._conn

    async def execute(self, stmt: Any, _params: Any = None) -> Any:
        from types import SimpleNamespace

        if "transaction_isolation" in str(stmt):
            self.events.append(("show_iso",))
            return SimpleNamespace(scalar_one_or_none=lambda: self._conn._isolation)
        raise AssertionError(f"Unexpected session SQL: {stmt}")


@pytest.mark.asyncio
async def test_load_run_provenance_records_rejects_active_pg_autocommit_even_when_show_isolation_is_repeatable_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.ext.asyncio import AsyncConnection

    from src.core.claims import _provenance_loader
    from src.core.claims._provenance_loader import ProvenanceSnapshotIsolationError
    from src.core.claims.run_provenance import load_run_provenance_records

    data_reads: list[str] = []

    async def _record_data_read(_conn: Any, spec: Any) -> Any:
        data_reads.append(spec.run_id)
        return _make_fixture_records()

    monkeypatch.setattr(
        _provenance_loader, "_load_records_on_connection", _record_data_read
    )

    class _OuterAsyncPgConnStub(_PgActiveConnStub, AsyncConnection):
        pass

    autocommit_cases: list[tuple[str, dict[str, Any]]] = [
        ("explicit_conn_opt", {"conn_opt_iso": "AUTOCOMMIT"}),
        ("engine_on_connect", {"on_connect_iso": "AUTOCOMMIT"}),
        ("engine_exec_opt", {"eng_opt_iso": "AUTOCOMMIT"}),
        ("dbapi_autocommit_flag", {"dbapi_autocommit": True}),
        ("dbapi_isolation_str", {"dbapi_iso": "autocommit"}),
        ("driver_not_in_tx", {"driver_in_tx": False}),
    ]
    for label, kwargs in autocommit_cases:
        data_reads.clear()
        conn = _PgActiveConnStub(isolation="repeatable read", **kwargs)
        sess = _PgActiveSessionStub(conn=conn, in_tx=True)
        with pytest.raises(ProvenanceSnapshotIsolationError):
            await load_run_provenance_records(
                sess,  # type: ignore[arg-type]
                run_id="run-1",
                organization_id=ORG_A,
            )
        assert sess.in_transaction(), label
        assert ("rollback",) not in sess.events, label
        assert data_reads == [], label

    # Outer AsyncConnection in AUTOCOMMIT with role-default REPEATABLE READ fails closed
    # without starting a session transaction or rolling back.
    data_reads.clear()
    outer_conn = _OuterAsyncPgConnStub(
        isolation="repeatable read",
        conn_opt_iso="AUTOCOMMIT",
        dbapi_autocommit=True,
        driver_in_tx=False,
    )
    outer_sess = _PgActiveSessionStub(conn=outer_conn, in_tx=False, bind=outer_conn)
    with pytest.raises(ProvenanceSnapshotIsolationError):
        await load_run_provenance_records(
            outer_sess,  # type: ignore[arg-type]
            run_id="run-1",
            organization_id=ORG_A,
        )
    assert not outer_sess.in_transaction()
    assert outer_sess.events == []
    assert outer_conn.events == [("show_iso",)]
    assert data_reads == []

    # Positive control: engine defaults to AUTOCOMMIT, but caller explicitly overrode
    # connection to REPEATABLE READ (non-autocommit DBAPI, active driver tx).
    data_reads.clear()
    override_conn = _PgActiveConnStub(
        isolation="repeatable read",
        conn_opt_iso="REPEATABLE READ",
        on_connect_iso="AUTOCOMMIT",
        dbapi_autocommit=False,
        dbapi_iso="repeatable_read",
        driver_in_tx=True,
    )
    override_sess = _PgActiveSessionStub(conn=override_conn, in_tx=True)
    loaded = await load_run_provenance_records(
        override_sess,  # type: ignore[arg-type]
        run_id="run-1",
        organization_id=ORG_A,
    )
    assert loaded is not None
    assert data_reads == ["run-1"]


@pytest.mark.asyncio
async def test_begin_postgres_repeatable_read_on_connection_orders_before_existing_after_begin(
    tmp_path: Any,
) -> None:
    from sqlalchemy import event, text
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import Session as SyncSession

    from src.core.claims._provenance_loader import (
        _begin_postgres_repeatable_read_on_connection,
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'rr_order.db'}")
    try:
        async with engine.connect() as conn:
            executed: list[str] = []
            orig_execute = conn.sync_connection.execute
            target_sync_conn = conn.sync_connection

            def _recording_execute(stmt: Any, *args: Any, **kwargs: Any) -> Any:
                sql = str(stmt).strip()
                executed.append(sql)
                if sql.upper() == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ":
                    return orig_execute(text("SELECT 0"))
                return orig_execute(stmt, *args, **kwargs)

            conn.sync_connection.execute = _recording_execute  # type: ignore[method-assign]

            def _class_after_begin(_s: Any, _tx: Any, sync_conn: Any) -> None:
                if sync_conn is target_sync_conn:
                    sync_conn.execute(text("SELECT 1"))

            event.listen(SyncSession, "after_begin", _class_after_begin)
            try:
                for join_mode in ("conditional_savepoint", "create_savepoint"):
                    executed.clear()
                    async with AsyncSession(
                        bind=conn,
                        expire_on_commit=False,
                        join_transaction_mode=join_mode,
                    ) as sess:

                        def _instance_after_begin(
                            _s: Any, _tx: Any, sync_conn: Any
                        ) -> None:
                            sync_conn.execute(text("SELECT 2"))

                        event.listen(
                            sess.sync_session, "after_begin", _instance_after_begin
                        )
                        pg_conn = await _begin_postgres_repeatable_read_on_connection(
                            sess
                        )
                        assert pg_conn is conn
                        expected = (
                            [
                                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ",
                                "SAVEPOINT sa_savepoint_1",
                                "SELECT 1",
                                "SELECT 2",
                            ]
                            if join_mode == "create_savepoint"
                            else [
                                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ",
                                "SELECT 1",
                                "SELECT 2",
                            ]
                        )
                        assert executed == expected
                        assert (
                            "isolation_level"
                            not in conn.sync_connection.get_execution_options()
                        )
                        await sess.rollback()
                        if conn.in_transaction():
                            await conn.rollback()
                        assert not sess.in_transaction()
                        assert not conn.in_transaction()

                        # Subsequent transactions on the same session must not emit SET TRANSACTION.
                        executed.clear()
                        await sess.connection()
                        assert executed == ["SELECT 1", "SELECT 2"]
                        await sess.rollback()
                        if conn.in_transaction():
                            await conn.rollback()
            finally:
                event.remove(SyncSession, "after_begin", _class_after_begin)
    finally:
        await engine.dispose()


def _raise_after_begin(_s: Any, _tx: Any, _sync_conn: Any) -> None:
    raise RuntimeError("boom-after-begin")


async def _reset_session_and_conn(sess: Any, conn: Any) -> None:
    if sess.in_transaction():
        await sess.rollback()
    if conn.in_transaction():
        await conn.rollback()


@pytest.mark.asyncio
@pytest.mark.parametrize("join_mode", ("conditional_savepoint", "create_savepoint"))
async def test_begin_postgres_repeatable_read_on_connection_handles_session_level_isolation_level_and_restores_on_failure(
    join_mode: str,
    tmp_path: Any,
) -> None:
    from sqlalchemy import event, text
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import Session as SyncSession

    from src.core.claims._provenance_loader import (
        _begin_postgres_repeatable_read_on_connection,
    )

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / f'rr_iso_{join_mode}.db'}"
    )
    try:
        async with engine.connect() as conn:
            executed: list[str] = []
            fail_set_tx = False
            orig_execute = conn.sync_connection.execute
            target_sync_conn = conn.sync_connection

            def _recording_execute(stmt: Any, *args: Any, **kwargs: Any) -> Any:
                sql = str(stmt).strip()
                executed.append(sql)
                if sql.upper() == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ":
                    if fail_set_tx:
                        raise RuntimeError("boom-set-tx")
                    return orig_execute(text("SELECT 0"))
                return orig_execute(stmt, *args, **kwargs)

            conn.sync_connection.execute = _recording_execute  # type: ignore[method-assign]

            def _class_after_begin(_s: Any, _tx: Any, sync_conn: Any) -> None:
                if sync_conn is target_sync_conn:
                    sync_conn.execute(text("SELECT 1"))

            event.listen(SyncSession, "after_begin", _class_after_begin)
            try:
                async with AsyncSession(
                    bind=conn,
                    expire_on_commit=False,
                    join_transaction_mode=join_mode,  # type: ignore[arg-type]
                    execution_options={
                        "isolation_level": "SERIALIZABLE",
                        "logging_token": "req-iso",
                    },
                ) as sess:

                    def _instance_after_begin(
                        _s: Any, _tx: Any, sync_conn: Any
                    ) -> None:
                        sync_conn.execute(text("SELECT 2"))

                    event.listen(
                        sess.sync_session, "after_begin", _instance_after_begin
                    )

                    # 1. Success path: no InvalidRequestError, SET TRANSACTION runs
                    # before savepoint and after_begin hooks, connection stays
                    # unpinned, non-transactional option applies, and session
                    # execution_options are preserved.
                    pg_conn = await _begin_postgres_repeatable_read_on_connection(sess)
                    assert pg_conn is conn
                    expected = (
                        [
                            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ",
                            "SAVEPOINT sa_savepoint_1",
                            "SELECT 1",
                            "SELECT 2",
                        ]
                        if join_mode == "create_savepoint"
                        else [
                            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ",
                            "SELECT 1",
                            "SELECT 2",
                        ]
                    )
                    assert executed == expected
                    assert (
                        "isolation_level"
                        not in conn.sync_connection.get_execution_options()
                    )
                    assert (
                        conn.sync_connection.get_execution_options().get(
                            "logging_token"
                        )
                        == "req-iso"
                    )
                    assert dict(sess.sync_session.execution_options) == {
                        "isolation_level": "SERIALIZABLE",
                        "logging_token": "req-iso",
                    }
                    await _reset_session_and_conn(sess, conn)
                    assert not sess.in_transaction()
                    assert not conn.in_transaction()

                    # 2. Failure inside after_begin: session execution_options are
                    # still restored and connection remains unpinned.
                    event.listen(sess.sync_session, "after_begin", _raise_after_begin)
                    try:
                        with pytest.raises(RuntimeError, match="boom-after-begin"):
                            await _begin_postgres_repeatable_read_on_connection(sess)
                    finally:
                        event.remove(
                            sess.sync_session, "after_begin", _raise_after_begin
                        )
                    assert dict(sess.sync_session.execution_options) == {
                        "isolation_level": "SERIALIZABLE",
                        "logging_token": "req-iso",
                    }
                    await _reset_session_and_conn(sess, conn)
                    assert (
                        "isolation_level"
                        not in conn.sync_connection.get_execution_options()
                    )

                    # 3. Failure in SET TRANSACTION before session joins: rolls back
                    # bound_conn and preserves session execution_options.
                    fail_set_tx = True
                    try:
                        with pytest.raises(RuntimeError, match="boom-set-tx"):
                            await _begin_postgres_repeatable_read_on_connection(sess)
                    finally:
                        fail_set_tx = False
                    assert not sess.in_transaction()
                    assert not conn.in_transaction()
                    assert dict(sess.sync_session.execution_options) == {
                        "isolation_level": "SERIALIZABLE",
                        "logging_token": "req-iso",
                    }

                    # 4. Subsequent normal transaction on the same session applies
                    # the session-level isolation_level cleanly.
                    executed.clear()
                    await sess.connection()
                    assert executed == ["SELECT 1", "SELECT 2"]
                    assert (
                        conn.sync_connection.get_execution_options().get(
                            "isolation_level"
                        )
                        == "SERIALIZABLE"
                    )
                    await _reset_session_and_conn(sess, conn)
            finally:
                event.remove(SyncSession, "after_begin", _class_after_begin)
    finally:
        await engine.dispose()


def test_segment_has_credential_param_scans_linearly_in_equals_count_without_suffix_copying() -> (
    None
):
    from dataclasses import replace

    from src.core.claims._provenance_redaction import _segment_has_credential_param

    class _CopyTrackingStr(str):
        copied_chars = 0

        def _track(self, val: str) -> _CopyTrackingStr:
            type(self).copied_chars += len(val)
            return _CopyTrackingStr(val)

        def partition(self, sep: str) -> tuple[str, str, str]:
            head, mid, tail = super().partition(sep)
            return self._track(head), mid, self._track(tail)

        def rpartition(self, sep: str) -> tuple[str, str, str]:
            head, mid, tail = super().rpartition(sep)
            return self._track(head), mid, self._track(tail)

        def split(self, sep: str | None = None, maxsplit: int = -1) -> list[str]:
            parts = super().split(sep, maxsplit)
            return [self._track(p) for p in parts]

        def rsplit(self, sep: str | None = None, maxsplit: int = -1) -> list[str]:
            parts = super().rsplit(sep, maxsplit)
            return [self._track(p) for p in parts]

        def __getitem__(self, key: Any) -> str:
            res = super().__getitem__(key)
            if isinstance(key, slice):
                return self._track(res)
            return res

    counts: dict[int, int] = {}
    for n in (1_000, 4_000):
        _CopyTrackingStr.copied_chars = 0
        seg = _CopyTrackingStr("a=" * n + "x")
        assert _segment_has_credential_param(seg) is False
        counts[n] = _CopyTrackingStr.copied_chars

    assert counts[4_000] <= len("a=" * 4_000 + "x") * 2
    assert counts[4_000] / max(counts[1_000], 1) <= 5.0

    # Behavioral parity across edge cases with many '=' characters.
    assert _segment_has_credential_param("a=" * 2_000 + "token=SECRET_VAL") is True
    assert _segment_has_credential_param("a=" * 2_000 + "token=[REDACTED]") is False
    assert _segment_has_credential_param("a=" * 2_000 + "token=[REDACTED]extra") is True
    assert _segment_has_credential_param("a=" * 2_000 + "token=") is False
    assert _segment_has_credential_param("=" * 4_000 + "api_key=SECRET_VAL") is True
    assert _segment_has_credential_param("=" * 4_000 + "api_key=[REDACTED]") is False
    assert _segment_has_credential_param("foo, api_key = SECRET_VAL") is True

    # End-to-end build_run_provenance preserves benign '='-heavy URI and redacts
    # credential-bearing '='-heavy URI without leaking secret values.
    base = _make_fixture_records()
    benign_uri = "https://papers.example.org/p?k=" + ("a=" * 900) + "x"
    secret_uri = (
        "https://papers.example.org/p?k="
        + ("a=" * 900)
        + "token=EQUALS_SCAN_SECRET_9911"
    )
    extra_evidence = (
        AgentEvidence(
            evidence_id="ev-eq-benign",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=benign_uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=[],
            acquired_at=T0 + timedelta(seconds=40),
        ),
        AgentEvidence(
            evidence_id="ev-eq-secret",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=secret_uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:10-20",
            locator_scheme="bytes",
            locator_start=10,
            locator_end=20,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=[],
            acquired_at=T0 + timedelta(seconds=41),
        ),
    )
    doc = build_run_provenance(
        replace(base, evidence=(*base.evidence, *extra_evidence))
    )
    assert "EQUALS_SCAN_SECRET_9911" not in json.dumps(doc)
    assert (
        doc["entity"]["cerebro:evidence.ev-eq-benign"]["cerebro:source_uri"]
        == benign_uri
    )
    assert (
        doc["entity"]["cerebro:evidence.ev-eq-secret"]["cerebro:source_uri"]
        == "https://papers.example.org/p?k=[REDACTED]"
    )


def test_strip_nested_url_userinfo_and_source_uri_scale_linearly_on_delimiter_runs() -> (
    None
):
    import time
    from dataclasses import replace

    from src.core.claims._provenance_redaction import _strip_nested_url_userinfo

    # Behavioral parity for nested-userinfo detection and stripping across schemes,
    # slash runs, authority delimiters, and percent-encoded variants.
    must_reject = (
        "http:user@host",
        "HTTPS:user@host",
        "http:/user@host",
        "http:///user@host",
        "http:\\user@host",
        "http:@",
        "//user@host",
        "///user@host",
        "\\\\user@host",
        "/\\user@host",
        "///@",
        "foo?http:user@host",
        "foo#//user@host",
        "http:a/https:/user@host",
        "http:http:/user@host",
        "r?next=%2F%2Fuser%40evil.example",
        "https://user@",
    )
    for sample in must_reject:
        assert _strip_nested_url_userinfo(sample) is None, sample

    must_preserve = (
        "/user@host",
        "http:a/b@c",
        "//a/b@c",
        "//a?b@c",
        "//a#b@c",
        "//a b@c",
        "httpss:user@host",
        "path/to/paper?contact=alice@example.org",
    )
    for sample in must_preserve:
        assert _strip_nested_url_userinfo(sample) == sample, sample

    assert (
        _strip_nested_url_userinfo("r?next=https://alice:secret@evil.example/doc")
        == "r?next=https://evil.example/doc"
    )

    # Scaling assertion: 10x input growth on adversarial slash/scheme delimiter runs
    # (both with and without '@' so a fast-path check cannot mask quadratic behavior)
    # must stay linear (< 25x time; quadratic regex blows up by ~100x).
    n_small = 600
    n_large = 6_000
    for label, make_sample in (
        ("slashes_with_at", lambda n: "/" * n + "a" * n + "?@"),
        ("scheme_slashes_with_at", lambda n: "http:" + "/" * n + "a" * n + "?@"),
        ("slashes_no_at", lambda n: "/" * n + "a" * n),
    ):
        small = make_sample(n_small)
        large = make_sample(n_large)

        def _best_time(val: str) -> float:
            best = float("inf")
            for _ in range(3):
                t0 = time.perf_counter()
                out = _strip_nested_url_userinfo(val)
                dt = time.perf_counter() - t0
                assert out == val
                best = min(best, dt)
            return best

        t_small = _best_time(small)
        t_large = _best_time(large)
        ratio = t_large / max(t_small, 1e-6)
        assert ratio < 25.0, (
            f"{label}: expected linear scaling for 10x input, got {ratio:.1f}x "
            f"(small={t_small * 1000:.3f}ms, large={t_large * 1000:.3f}ms)"
        )

    # End-to-end build_run_provenance: preserves benign delimiter-heavy URI and
    # omits nested-userinfo URI / DOI without leaking credentials.
    base = _make_fixture_records()
    benign_uri = "https://papers.example.org/" + ("/" * 900) + ("a" * 900) + "?q=@"
    nested_uri = (
        "https://papers.example.org/"
        + ("/" * 900)
        + "USERINFO_SECRET_7744@evil.example/doc"
    )
    extra_evidence = (
        AgentEvidence(
            evidence_id="ev-slash-benign",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=benign_uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=[],
            acquired_at=T0 + timedelta(seconds=42),
        ),
        AgentEvidence(
            evidence_id="ev-slash-nested-secret",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=nested_uri,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:10-20",
            locator_scheme="bytes",
            locator_start=10,
            locator_end=20,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=[],
            acquired_at=T0 + timedelta(seconds=43),
        ),
    )
    doc = build_run_provenance(
        replace(base, evidence=(*base.evidence, *extra_evidence))
    )
    assert "USERINFO_SECRET_7744" not in json.dumps(doc)
    assert (
        doc["entity"]["cerebro:evidence.ev-slash-benign"]["cerebro:source_uri"]
        == benign_uri
    )
    assert (
        "cerebro:source_uri"
        not in doc["entity"]["cerebro:evidence.ev-slash-nested-secret"]
    )
    # DOI path also uses the single-pass nested-userinfo scanner.
    from src.core.claims._provenance_redaction import _sanitize_doi, _SecretMatcher

    matcher = _SecretMatcher.build(frozenset())
    assert _sanitize_doi("doi:10.1000/http:user@evil.example", matcher=matcher) is None
    assert (
        _sanitize_doi("doi:10.1000/%2F%2Fuser%40evil.example", matcher=matcher) is None
    )


@pytest.mark.asyncio
async def test_run_read_service_provenance_offloads_build_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import threading
    import time

    from src.api.services import run_read_service as svc_mod

    records = _make_fixture_records()
    loop_tid = threading.get_ident()
    build_tids: list[int] = []
    build_started = threading.Event()
    ticks_during_build = 0
    in_build = False

    async def _fake_load(*_args: Any, **_kwargs: Any) -> RunProvenanceRecords:
        return records

    def _slow_build(
        recs: RunProvenanceRecords, *, known_secret_values: frozenset[str] = frozenset()
    ) -> dict[str, Any]:
        nonlocal in_build
        build_tids.append(threading.get_ident())
        in_build = True
        build_started.set()
        try:
            time.sleep(0.12)
            return build_run_provenance(recs, known_secret_values=known_secret_values)
        finally:
            in_build = False

    monkeypatch.setattr(svc_mod, "load_run_provenance_records", _fake_load)
    monkeypatch.setattr(svc_mod, "build_run_provenance", _slow_build)

    stop_ticker = False

    async def _ticker() -> None:
        nonlocal ticks_during_build
        while not stop_ticker:
            if in_build:
                ticks_during_build += 1
            await asyncio.sleep(0.01)

    ticker_task = asyncio.create_task(_ticker())
    try:
        service = svc_mod.RunReadService(session=None, organization_id=str(ORG_A))  # type: ignore[arg-type]
        doc = await service.provenance("run-1")
    finally:
        stop_ticker = True
        await ticker_task

    assert doc["activity"]
    assert build_tids and build_tids[0] != loop_tid, (
        "build_run_provenance ran synchronously on the event-loop thread"
    )
    assert ticks_during_build >= 3, (
        f"Event loop was blocked during build_run_provenance (ticks={ticks_during_build})"
    )


def test_sanitize_external_source_uri_caps_length_at_2048_chars() -> None:
    from dataclasses import replace

    from src.core.claims._provenance_redaction import (
        _sanitize_external_source_uri,
        _SecretMatcher,
    )

    matcher = _SecretMatcher.build(frozenset())
    prefix = "https://papers.example.org/doc?q="
    uri_2048 = prefix + ("a" * (2048 - len(prefix)))
    uri_2049 = prefix + ("a" * (2049 - len(prefix)))
    assert len(uri_2048) == 2048
    assert len(uri_2049) == 2049

    assert _sanitize_external_source_uri(uri_2048, matcher=matcher) == uri_2048
    assert _sanitize_external_source_uri(uri_2049, matcher=matcher) is None

    base = _make_fixture_records()
    extra = (
        AgentEvidence(
            evidence_id="ev-uri-2048",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=uri_2048,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:0-10",
            locator_scheme="bytes",
            locator_start=0,
            locator_end=10,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=[],
            acquired_at=T0 + timedelta(seconds=50),
        ),
        AgentEvidence(
            evidence_id="ev-uri-2049",
            run_id="run-1",
            task_id="task-1",
            organization_id=ORG_A,
            source_type="search_result",
            source_uri=uri_2049,
            snapshot_artifact_id="snap-2",
            content_sha256=DIGEST_B,
            locator="bytes:10-20",
            locator_scheme="bytes",
            locator_start=10,
            locator_end=20,
            trust="external_untrusted",
            producer_kind="system",
            producer_tool_invocation_id="inv-1",
            parent_evidence_ids=[],
            acquired_at=T0 + timedelta(seconds=51),
        ),
    )
    doc = build_run_provenance(replace(base, evidence=(*base.evidence, *extra)))
    assert (
        doc["entity"]["cerebro:evidence.ev-uri-2048"]["cerebro:source_uri"] == uri_2048
    )
    assert "cerebro:source_uri" not in doc["entity"]["cerebro:evidence.ev-uri-2049"]

    # Redaction expansion (`x` -> `[REDACTED]`, +9 chars) must also obey the 2048 cap.
    base_prefix = "https://papers.example.org/"
    token_suffix = "?token=x"
    uri_2048_with_token = (
        base_prefix
        + ("a" * (2048 - len(base_prefix) - len(token_suffix)))
        + token_suffix
    )
    assert len(uri_2048_with_token) == 2048
    assert _sanitize_external_source_uri(uri_2048_with_token, matcher=matcher) is None

    # Exact boundary: after replacing `x` with `[REDACTED]` (+9 chars), final length == 2048 is kept,
    # while final length == 2049 is dropped.
    uri_redacted_2048 = (
        base_prefix
        + ("a" * (2039 - len(base_prefix) - len(token_suffix)))
        + token_suffix
    )
    uri_redacted_2049 = (
        base_prefix
        + ("a" * (2040 - len(base_prefix) - len(token_suffix)))
        + token_suffix
    )
    sanitized_2048 = _sanitize_external_source_uri(uri_redacted_2048, matcher=matcher)
    assert sanitized_2048 is not None
    assert len(sanitized_2048) == 2048
    assert sanitized_2048.endswith("?token=[REDACTED]")
    assert _sanitize_external_source_uri(uri_redacted_2049, matcher=matcher) is None

    # Known secret expansion (+2 chars for 8-char secret -> [REDACTED]) also obeys 2048 cap.
    secret_8 = "Sec8Char"
    secret_matcher = _SecretMatcher.build(frozenset({secret_8}))
    uri_secret_overflow = (
        base_prefix + ("a" * (2047 - len(base_prefix) - len(secret_8))) + secret_8
    )
    assert len(uri_secret_overflow) == 2047
    assert (
        _sanitize_external_source_uri(uri_secret_overflow, matcher=secret_matcher)
        is None
    )


def test_sanitize_doi_and_decode_variants_reject_and_never_cache_oversized_inputs() -> (
    None
):
    from src.core.acquisition.search_result import MAX_SOURCE_URI_LENGTH
    from src.core.claims._provenance_redaction import (
        _decode_variants,
        _decode_variants_cached,
        _sanitize_doi,
        _SecretMatcher,
    )

    matcher = _SecretMatcher.build(frozenset())
    _decode_variants_cached.cache_clear()
    assert _decode_variants_cached.cache_info().currsize == 0

    # Oversized DOI inputs (including percent-encoded characters) must be rejected
    # before decoding and must NOT be retained in _decode_variants_cached.
    oversized_dois = (
        "10.1000/" + ("a%20" * 1024),
        "doi:10.1000/" + ("b%2F" * 1024),
        "https://doi.org/10.1000/" + ("c%20" * 1024),
        "10.1000/" + ("d" * (MAX_SOURCE_URI_LENGTH - 16 - len("10.1000/") + 1)) + "%20",
    )
    for raw_doi in oversized_dois:
        assert _sanitize_doi(raw_doi, matcher=matcher) is None

    assert _decode_variants_cached.cache_info().currsize == 0

    # Even direct _decode_variants calls above the length bound must decode accurately
    # without retaining oversized strings in the global LRU cache.
    oversized_text = "x" * MAX_SOURCE_URI_LENGTH + "%20y"
    variants, converged = _decode_variants(oversized_text)
    assert converged is True
    assert ("x" * MAX_SOURCE_URI_LENGTH + " y") in variants
    assert _decode_variants_cached.cache_info().currsize == 0

    # Valid DOIs at the canonical_doi boundary remain accepted.
    max_bare_doi = "10.1000/" + ("a" * (MAX_SOURCE_URI_LENGTH - 16 - len("10.1000/")))
    assert len(max_bare_doi) == MAX_SOURCE_URI_LENGTH - 16
    assert _sanitize_doi(max_bare_doi, matcher=matcher) == max_bare_doi
    assert (
        _sanitize_doi(f"https://doi.org/{max_bare_doi}", matcher=matcher)
        == max_bare_doi
    )
    assert _sanitize_doi(f"doi:{max_bare_doi}", matcher=matcher) == max_bare_doi


def test_build_run_provenance_scales_with_1kb_percent_encoded_queries() -> None:
    import time
    from dataclasses import replace

    base = _make_fixture_records()
    encoded_pairs = "&".join(f"p{i}=%61%62%63%64%65%66" for i in range(44))
    assert 950 <= len(encoded_pairs) <= 1150
    plain_pairs = "&".join(f"p{i}=abcdefghijklmnop" for i in range(44))
    plain_pairs = plain_pairs[: len(encoded_pairs)]

    def records_with(query: str, tag: str) -> Any:
        evidence_rows = tuple(
            AgentEvidence(
                evidence_id=f"ev-{tag}-{idx}",
                run_id="run-1",
                task_id="task-1",
                organization_id=ORG_A,
                source_type="search_result",
                source_uri=f"https://papers.example.org/search?{query}&idx={idx}",
                snapshot_artifact_id="snap-2",
                content_sha256=DIGEST_B,
                locator="bytes:0-10",
                locator_scheme="bytes",
                locator_start=0,
                locator_end=10,
                trust="external_untrusted",
                producer_kind="system",
                producer_tool_invocation_id="inv-1",
                parent_evidence_ids=[],
                acquired_at=T0 + timedelta(seconds=idx),
            )
            for idx in range(1000)
        )
        return replace(base, evidence=evidence_rows)

    def timed(records: Any) -> tuple[float, dict[str, Any]]:
        t0 = time.perf_counter()
        doc = build_run_provenance(records)
        return time.perf_counter() - t0, doc

    plain_records = records_with(plain_pairs, "plain")
    encoded_records = records_with(encoded_pairs, "enc")
    # Best of three on the same machine: load only ever adds time, so the
    # minimum is the least noisy estimate. Encoded URIs cost about 2.5x plain.
    plain = min(timed(plain_records)[0] for _ in range(3))
    encoded, doc = min((timed(encoded_records) for _ in range(3)), key=lambda r: r[0])
    assert encoded / plain < 6, (
        f"1000 percent-encoded URIs took {encoded:.2f}s vs {plain:.2f}s plain "
        f"({encoded / plain:.1f}x)"
    )
    assert (
        doc["entity"]["cerebro:evidence.ev-enc-0"]["cerebro:source_uri"]
        == encoded_records.evidence[0].source_uri
    )


@pytest.mark.asyncio
async def test_begin_repeatable_read_tenant_transaction_helper() -> None:
    from types import SimpleNamespace

    from src.models.db.session import begin_repeatable_read_tenant_transaction

    # Active PG transaction: rolls back, opens REPEATABLE READ, sets RLS org.
    events: list[str] = []
    pg_active = _FakePgOrderSession(events, in_tx=True)
    assert await begin_repeatable_read_tenant_transaction(pg_active, ORG_A) is True  # type: ignore[arg-type]
    assert events == [
        "rollback",
        "connection:REPEATABLE READ",
        f"execute:{{'organization_id': '{ORG_A}'}}",
    ]

    # Clean PG session: skips rollback, opens REPEATABLE READ, sets RLS org.
    events.clear()
    pg_clean = _FakePgOrderSession(events, in_tx=False)
    assert await begin_repeatable_read_tenant_transaction(pg_clean, str(ORG_A)) is True  # type: ignore[arg-type]
    assert events == [
        "connection:REPEATABLE READ",
        f"execute:{{'organization_id': '{ORG_A}'}}",
    ]

    # Non-PostgreSQL dialect: no-op.
    sqlite_events: list[str] = []

    class _FakeSqliteSession(_FakePgOrderSession):
        def get_bind(self) -> Any:
            return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

    sqlite_sess = _FakeSqliteSession(sqlite_events, in_tx=True)
    assert await begin_repeatable_read_tenant_transaction(sqlite_sess, ORG_A) is False  # type: ignore[arg-type]
    assert sqlite_events == []


@pytest.mark.asyncio
async def test_route_provenance_closes_postgres_snapshot_before_builder_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import threading

    from src.api.routes.runs import _provenance_service
    from src.api.services import run_read_service as svc_mod
    from src.core.claims import _provenance_loader
    from src.middleware.tenant_context import TenantContext

    records = _make_fixture_records()
    events: list[str] = []

    async def _fake_load(conn: Any, spec: Any) -> RunProvenanceRecords:
        events.append("load")
        return records

    monkeypatch.setattr(_provenance_loader, "_load_records_on_connection", _fake_load)

    loop = asyncio.get_running_loop()
    in_builder = asyncio.Event()
    release_builder = threading.Event()

    def _blocked_build(
        recs: RunProvenanceRecords, *, known_secret_values: frozenset[str] = frozenset()
    ) -> dict[str, Any]:
        loop.call_soon_threadsafe(in_builder.set)
        assert release_builder.wait(timeout=5.0), "builder release timed out"
        return build_run_provenance(recs, known_secret_values=known_secret_values)

    monkeypatch.setattr(svc_mod, "build_run_provenance", _blocked_build)

    # 1. Route-owned PostgreSQL snapshot must be closed BEFORE builder starts.
    route_sess = _FakePgOrderSession(events, in_tx=True)
    route_svc = await _provenance_service(
        tenant_context=TenantContext(user_id="u-1", organization_id=str(ORG_A)),
        session=route_sess,  # type: ignore[arg-type]
    )
    task = asyncio.create_task(route_svc.provenance("run-1"))
    await asyncio.wait_for(in_builder.wait(), timeout=5.0)
    try:
        assert not route_sess.in_transaction(), (
            "route-owned PostgreSQL snapshot stayed open while builder ran"
        )
        assert events == [
            "rollback",
            "connection:REPEATABLE READ",
            f"execute:{{'organization_id': '{ORG_A}'}}",
            "load",
            "rollback",
        ]
    finally:
        release_builder.set()
    doc = await task
    assert "prefix" in doc
    assert not route_sess.in_transaction()

    # 2. Direct caller with active REPEATABLE READ tx must remain untouched while
    # builder runs and after provenance() returns.
    events.clear()
    in_builder.clear()
    release_builder.clear()
    direct_sess = _FakePgOrderSession(events, in_tx=True, isolation="repeatable read")
    direct_svc = svc_mod.RunReadService(direct_sess, str(ORG_A))  # type: ignore[arg-type]
    direct_task = asyncio.create_task(direct_svc.provenance("run-1"))
    await asyncio.wait_for(in_builder.wait(), timeout=5.0)
    try:
        assert direct_sess.in_transaction()
        assert events == ["load"]
    finally:
        release_builder.set()
    doc_direct = await direct_task
    assert "prefix" in doc_direct
    assert direct_sess.in_transaction()
    assert events == ["load"]

    # 3. Route-owned snapshot is also closed when the run is not found.
    events.clear()

    async def _fake_load_none(conn: Any, spec: Any) -> None:
        events.append("load_none")

    monkeypatch.setattr(
        _provenance_loader, "_load_records_on_connection", _fake_load_none
    )
    not_found_sess = _FakePgOrderSession(events, in_tx=True)
    not_found_svc = await _provenance_service(
        tenant_context=TenantContext(user_id="u-1", organization_id=str(ORG_A)),
        session=not_found_sess,  # type: ignore[arg-type]
    )
    with pytest.raises(svc_mod.RunNotFoundError):
        await not_found_svc.provenance("missing-run")
    assert not not_found_sess.in_transaction()
    assert events[-2:] == ["load_none", "rollback"]


def test_secret_matcher_merges_overlapping_spans_across_secrets_and_patterns() -> None:
    from src.core.claims._provenance_redaction import (
        _sanitize_external_source_uri,
        _SecretMatcher,
    )

    # 1. Two overlapping configured secrets must merge into one redaction span.
    s1 = "0000_SharedPrefix_1111111111"
    s2 = "1111111111_LiveRotatedSecretKey99"
    overlap_matcher = _SecretMatcher.build(frozenset({s1, s2}))
    overlap_text = "id-0000_SharedPrefix_1111111111_LiveRotatedSecretKey99"
    assert overlap_matcher.redact_text(overlap_text) == "id-[REDACTED]"
    assert (
        _sanitize_external_source_uri(
            f"https://example.org/{overlap_text}", matcher=overlap_matcher
        )
        == "https://example.org/id-[REDACTED]"
    )

    # 2. Configured secret overlapping an OpenAI-style key prefix.
    s_sk = "deployment-tag-sk-proj-1234"
    sk_matcher = _SecretMatcher.build(frozenset({s_sk}))
    sk_text = "deployment-tag-sk-proj-1234567890abcdefghijklmnop"
    assert sk_matcher.redact_text(sk_text) == "[REDACTED]"
    assert (
        _sanitize_external_source_uri(
            f"https://example.org/{sk_text}", matcher=sk_matcher
        )
        == "https://example.org/[REDACTED]"
    )

    # 3. Configured secret overlapping a Cerebro PAT prefix.
    s_pat = "tenant-header-crb_pat_abcd1234"
    pat_matcher = _SecretMatcher.build(frozenset({s_pat}))
    pat_text = "tenant-header-crb_pat_abcd1234_REAL_PAT_TAIL_SECRET_XYZ"
    assert pat_matcher.redact_text(pat_text) == "[REDACTED]"
    assert (
        _sanitize_external_source_uri(
            f"https://example.org/{pat_text}", matcher=pat_matcher
        )
        is None
    )

    # 4. Configured secret overlapping a bare JWT prefix.
    jwt_hdr = "eyJhbGciOiJIUzI1NiJ9"
    jwt_pay = "eyJzdWIiOiJ1c2VyLTEifQ"
    jwt = ".".join((jwt_hdr, jwt_pay, "sig_secret_tail_999"))
    s_jwt = f"tag-{jwt_hdr}"
    jwt_matcher = _SecretMatcher.build(frozenset({s_jwt}))
    assert jwt_matcher.redact_text(f"tag-{jwt}") == "[REDACTED]"
    assert jwt_matcher.redact_text(f"{jwt}={jwt}") == "[REDACTED]=[REDACTED]"

    # 5. Encoded configured secret overlapping a pattern-detected credential.
    s_enc = "prefix/sk-proj-1234"
    enc_matcher = _SecretMatcher.build(frozenset({s_enc}))
    enc_text = "prefix%2Fsk-proj-1234567890abcdefghijklmnop"
    assert enc_matcher.redact_text(enc_text) == "[REDACTED]"

    # 6. Secret matching REDACTION_MARKER interior terminates at fixed point.
    marker_matcher = _SecretMatcher.build(frozenset({"REDACTED"}))
    assert (
        marker_matcher.redact_text("prefix REDACTED suffix")
        == "prefix [REDACTED] suffix"
    )
    assert marker_matcher.redact_text("[REDACTED]") == "[REDACTED]"


class _FakePgConnForTxGuard:
    """Minimal AsyncConnection test double for begin_repeatable_read_tenant_transaction."""

    def __init__(self, *, in_tx: bool) -> None:
        from types import SimpleNamespace

        self._in_tx = in_tx
        self._opts: dict[str, Any] = {}
        self.sync_connection = SimpleNamespace(
            dialect=SimpleNamespace(name="postgresql"),
            get_execution_options=lambda: dict(self._opts),
        )

    @property
    def dialect(self) -> Any:
        return self.sync_connection.dialect

    def in_transaction(self) -> bool:
        return self._in_tx


class _FailingSetConfigSession(_FakePgOrderSession):
    def __init__(
        self,
        ev: list[str],
        *,
        in_tx: bool,
        fail_exc: BaseException,
    ) -> None:
        super().__init__(ev, in_tx=in_tx)
        self._fail_exc = fail_exc

    async def execute(self, stmt: Any, params: Any = None) -> Any:
        if "set_config" in str(stmt):
            raise self._fail_exc
        return await super().execute(stmt, params)


@pytest.mark.asyncio
async def test_begin_repeatable_read_tenant_transaction_lifecycle_guards() -> None:
    import asyncio

    from sqlalchemy.ext.asyncio import AsyncConnection

    from src.models.db.session import begin_repeatable_read_tenant_transaction

    # 1. Invalid organization_id fails closed via normalize_organization_id before touching DB.
    events: list[str] = []
    pg_sess = _FakePgOrderSession(events, in_tx=True)
    for bad_org in ("not-a-uuid", "", None):
        with pytest.raises(ValueError):
            await begin_repeatable_read_tenant_transaction(pg_sess, bad_org)  # type: ignore[arg-type]
    assert events == []

    # 2. Pending ORM state (new / dirty / deleted) is rejected without rolling back.
    for attr in ("new", "dirty", "deleted"):
        events.clear()
        pending_sess = _FakePgOrderSession(events, in_tx=True)
        setattr(pending_sess, attr, {object()})
        with pytest.raises(RuntimeError, match="pending"):
            await begin_repeatable_read_tenant_transaction(pending_sess, ORG_A)  # type: ignore[arg-type]
        assert events == [], f"Unexpected rollback for pending {attr}: {events}"

    # 3. AsyncConnection-bound sessions (active or clean) are rejected without rollback or option mutation.
    class _FakePgConn(_FakePgConnForTxGuard, AsyncConnection):
        pass

    for conn_in_tx in (True, False):
        events.clear()
        fake_conn = _FakePgConn(in_tx=conn_in_tx)
        bound_sess = _FakePgOrderSession(events, in_tx=conn_in_tx)
        bound_sess.bind = fake_conn  # type: ignore[attr-defined]
        with pytest.raises(TypeError, match="AsyncConnection"):
            await begin_repeatable_read_tenant_transaction(bound_sess, ORG_A)  # type: ignore[arg-type]
        assert events == []
        assert fake_conn.sync_connection.get_execution_options() == {}

    # 4. If set_config fails or is cancelled after connection(), rollback closes the opened tx.
    for exc in (RuntimeError("set_config boom"), asyncio.CancelledError()):
        events.clear()
        failing_sess = _FailingSetConfigSession(events, in_tx=False, fail_exc=exc)
        with pytest.raises(type(exc)):
            await begin_repeatable_read_tenant_transaction(failing_sess, ORG_A)  # type: ignore[arg-type]
        assert not failing_sess.in_transaction(), (
            f"REPEATABLE READ tx leaked after {type(exc).__name__} in set_config"
        )
        assert events == ["connection:REPEATABLE READ", "rollback"]


@pytest.mark.asyncio
async def test_run_read_service_provenance_resets_release_flag_and_shields_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from src.api.routes.runs import _provenance_service
    from src.core.claims import _provenance_loader
    from src.middleware.tenant_context import TenantContext

    records = _make_fixture_records()
    events: list[str] = []

    async def _fake_load(conn: Any, spec: Any) -> RunProvenanceRecords:
        events.append("load")
        return records

    monkeypatch.setattr(_provenance_loader, "_load_records_on_connection", _fake_load)

    # 1. Second provenance() call on the same service must NOT roll back a caller tx.
    route_sess = _FakePgOrderSession(events, in_tx=True)
    route_svc = await _provenance_service(
        tenant_context=TenantContext(user_id="u-1", organization_id=str(ORG_A)),
        session=route_sess,  # type: ignore[arg-type]
    )
    await route_svc.provenance("run-1")
    assert not route_sess.in_transaction()

    events.clear()
    route_sess._in_tx = True
    route_sess._isolation = "repeatable read"
    await route_svc.provenance("run-1")
    assert route_sess.in_transaction(), (
        "second provenance() call wrongly rolled back caller transaction"
    )
    assert events == ["load"]

    # 2. Rollback in finally: must be shielded across CancelledError.
    rb_entered = asyncio.Event()
    rb_release = asyncio.Event()
    rb_finished = asyncio.Event()

    class _SlowRollbackSession(_FakePgOrderSession):
        async def rollback(self) -> None:
            rb_entered.set()
            await rb_release.wait()
            rb_finished.set()
            await super().rollback()

    events.clear()
    slow_sess = _SlowRollbackSession(events, in_tx=False)
    slow_svc = await _provenance_service(
        tenant_context=TenantContext(user_id="u-1", organization_id=str(ORG_A)),
        session=slow_sess,  # type: ignore[arg-type]
    )
    task = asyncio.create_task(slow_svc.provenance("run-1"))
    await asyncio.wait_for(rb_entered.wait(), timeout=5.0)
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done(), "provenance() rollback aborted unshielded on cancellation"
    rb_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5.0)
    assert rb_finished.is_set()
    assert not slow_sess.in_transaction()
