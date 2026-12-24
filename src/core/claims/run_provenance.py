"""Read-only W3C PROV-JSON projection of one durable run's provenance."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Final

from sqlalchemy import inspect as sa_inspect
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.acquisition.service import SNAPSHOT_ARTIFACT_KIND
from src.core.acquisition.snapshots import UPLOADED_DOCUMENT_URI_PREFIX
from src.core.acquisition.sources import SourceType
from src.core.claims._provenance_loader import (
    ProvenanceSnapshotIsolationError,
    ProvenanceTooLargeError,
    RunProvenanceRecords,
    load_run_provenance_records_with_limit,
)
from src.core.claims._provenance_redaction import (
    _sanitize_doi,
    _sanitize_external_source_uri,
    _SecretMatcher,
)
from src.core.claims.materiality import DELIVERABLE_ARTIFACT_KINDS
from src.core.contracts.locators import InvalidLocatorError, parse_locator
from src.models.db.artifact import AgentArtifact
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.tool_invocation import AgentToolInvocation

PROV_CEREBRO_NS: Final[str] = "https://cerebro.local/ns/prov#"
# ponytail: no paging; add it when a real run hits the bound.
MAX_PROVENANCE_NODES: Final[int] = 5_000
MAX_PROVENANCE_EDGES: Final[int] = 50_000
OMITTED_PROVENANCE_FIELDS: Final[tuple[str, ...]] = (
    "excerpt_text",
    "claim_text",
    "tool_input_body",
    "tool_output_body",
    "storage_uri",
    "upload_source_uri",
    "prompt_text",
    "secrets",
)
PROV_JSON_TOP_LEVEL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "prefix",
        "activity",
        "entity",
        "agent",
        "wasGeneratedBy",
        "wasDerivedFrom",
        "hadMember",
        "wasInfluencedBy",
        "wasAssociatedWith",
    }
)
_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_ASCII_WHITESPACE: Final[str] = " \t\n\r"
def _encode_id_part(part: str) -> str:
    if not part:
        return "_"
    out: list[str] = []
    for byte in part.encode("utf-8"):
        if 65 <= byte <= 90 or 97 <= byte <= 122 or 48 <= byte <= 57 or byte == 45:
            out.append(chr(byte))
        else:
            out.append(f"_{byte:02x}")
    return "".join(out)


def _node_id(kind: str, *parts: str) -> str:
    return f"cerebro:{kind}." + ".".join(_encode_id_part(part) for part in parts)


def _safe_node_id(
    kind: str, raw_id: str, *, matcher: _SecretMatcher
) -> tuple[str, str]:
    safe_id = matcher.redact_text(raw_id)
    if safe_id == raw_id:
        return _node_id(kind, raw_id), safe_id
    digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()
    return _node_id(kind, "redacted", digest), safe_id


def _safe_claim_node_id(
    artifact_id: str, claim_id: str, *, matcher: _SecretMatcher
) -> tuple[str, str, str]:
    safe_artifact_id = matcher.redact_text(artifact_id)
    safe_claim_id = matcher.redact_text(claim_id)
    art_redacted = safe_artifact_id != artifact_id
    claim_redacted = safe_claim_id != claim_id
    if not art_redacted and not claim_redacted:
        node = _node_id("claim", artifact_id, claim_id)
    elif not art_redacted:
        claim_digest = hashlib.sha256(claim_id.encode("utf-8")).hexdigest()
        node = _node_id("claim", "redacted", artifact_id, claim_digest)
    elif not claim_redacted:
        art_digest = hashlib.sha256(artifact_id.encode("utf-8")).hexdigest()
        node = _node_id("claim", "redacted-artifact", art_digest, claim_id)
    else:
        art_digest = hashlib.sha256(artifact_id.encode("utf-8")).hexdigest()
        claim_digest = hashlib.sha256(claim_id.encode("utf-8")).hexdigest()
        node = _node_id("claim", "redacted-both", art_digest, claim_digest)
    return node, safe_artifact_id, safe_claim_id


def _qname(value: str) -> dict[str, str]:
    return {"$": value, "type": "xsd:QName"}


def _iso_utc(value: datetime) -> str:
    ts = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return ts.isoformat()


def _sort_dt(value: datetime | None) -> datetime:
    if value is None:
        return _EPOCH
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _loaded_metadata(artifact: AgentArtifact | None) -> Mapping[str, Any] | None:
    if artifact is None or "metadata_" in sa_inspect(artifact).unloaded:
        return None
    metadata = artifact.metadata_
    return metadata if isinstance(metadata, Mapping) else None


def _is_upload_evidence(
    evidence: AgentEvidence, snapshot: AgentArtifact | None
) -> bool:
    if evidence.source_type == SourceType.UPLOADED_DOCUMENT.value:
        return True
    if evidence.source_uri.strip().lower().startswith(UPLOADED_DOCUMENT_URI_PREFIX):
        return True
    if snapshot is None:
        return False
    if snapshot.storage_uri.strip().lower().startswith(UPLOADED_DOCUMENT_URI_PREFIX):
        return True
    metadata = _loaded_metadata(snapshot)
    return (
        metadata is not None
        and metadata.get("source_type") == SourceType.UPLOADED_DOCUMENT.value
    )


def _upload_canonical_locator(raw_locator: str) -> str | None:
    if not raw_locator:
        return None
    head = raw_locator.split("|", 1)[0]
    try:
        return str(parse_locator(head).canonical)
    except InvalidLocatorError:
        return None


def _snapshot_doi(
    snapshot: AgentArtifact | None, *, matcher: _SecretMatcher
) -> str | None:
    metadata = _loaded_metadata(snapshot)
    if metadata is None:
        return None
    raw_doi: object = metadata.get("doi")
    if not isinstance(raw_doi, str) or not raw_doi.strip():
        bib = metadata.get("bibliography")
        if isinstance(bib, Mapping):
            raw_doi = bib.get("doi")
    if not isinstance(raw_doi, str):
        return None
    return _sanitize_doi(raw_doi, matcher=matcher)


def _dedupe_by(rows: Sequence[Any], key_attr: str) -> list[Any]:
    seen: dict[str, Any] = {}
    for row in rows:
        key = getattr(row, key_attr)
        if key not in seen:
            seen[key] = row
    return list(seen.values())


def _latest_claim_supports(
    rows: Sequence[AgentClaimSupport],
) -> list[AgentClaimSupport]:
    ordered = sorted(
        rows,
        key=lambda row: (
            row.artifact_id,
            row.claim_id,
            _sort_dt(row.recorded_at),
            _sort_dt(row.evaluated_at),
            str(row.id) if row.id is not None else "",
            row.claim_support_id,
        ),
    )
    return list({(row.artifact_id, row.claim_id): row for row in ordered}.values())


def _check_rows_belong_to_run(
    rows: Iterable[Any], *, run_id: str, org_id: uuid.UUID | None
) -> None:
    for row in rows:
        if row.run_id != run_id:
            raise ValueError(
                f"Provenance record belongs to run {row.run_id!r}, expected {run_id!r}"
            )
        if row.organization_id != org_id:
            raise ValueError("Provenance record organization does not match run")


def _validate_run_scope(records: RunProvenanceRecords) -> None:
    run_id = records.run.run_id
    org_id = records.run.organization_id
    if records.config_snapshot is not None:
        _check_rows_belong_to_run(
            (records.config_snapshot,), run_id=run_id, org_id=org_id
        )
    for collection in (
        records.tasks,
        records.attempts,
        records.tool_invocations,
        records.artifacts,
        records.evidence,
        records.claim_supports,
    ):
        _check_rows_belong_to_run(collection, run_id=run_id, org_id=org_id)


def _classify_artifacts(
    artifacts: Sequence[AgentArtifact],
    *,
    snapshot_ids: set[str],
    claim_artifact_ids: set[str],
) -> tuple[list[AgentArtifact], list[AgentArtifact]]:
    snapshots: list[AgentArtifact] = []
    reports: list[AgentArtifact] = []
    for artifact in sorted(artifacts, key=lambda row: row.artifact_id):
        is_report = artifact.kind in DELIVERABLE_ARTIFACT_KINDS or (
            artifact.kind != SNAPSHOT_ARTIFACT_KIND
            and artifact.artifact_id in claim_artifact_ids
        )
        if is_report:
            reports.append(artifact)
        elif (
            artifact.kind == SNAPSHOT_ARTIFACT_KIND
            or artifact.artifact_id in snapshot_ids
        ):
            snapshots.append(artifact)
    return snapshots, reports


def _build_invocation_activities(
    tool_invocations: Sequence[AgentToolInvocation],
    *,
    attempt_nodes: Mapping[str, str],
    scoped_task_ids: frozenset[str],
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    activities: dict[str, dict[str, Any]] = {}
    invocation_nodes: dict[str, str] = {}
    for inv in sorted(tool_invocations, key=lambda row: row.tool_invocation_id):
        node, safe_inv_id = _safe_node_id(
            "invocation", inv.tool_invocation_id, matcher=matcher
        )
        invocation_nodes[inv.tool_invocation_id] = node
        inv_attrs: dict[str, Any] = {
            "prov:type": _qname("cerebro:ToolInvocation"),
            "prov:startTime": _iso_utc(inv.requested_at),
            "cerebro:tool_invocation_id": safe_inv_id,
            "cerebro:tool_name": matcher.redact_text(inv.tool_name),
            "cerebro:tool_version": matcher.redact_text(inv.tool_version),
            "cerebro:status": inv.status,
            "cerebro:input_sha256": inv.input_sha256,
            "cerebro:input_trust": inv.input_trust,
            "cerebro:producer_kind": inv.producer_kind,
        }
        if inv.attempt_id in attempt_nodes:
            inv_attrs["cerebro:attempt_id"] = matcher.redact_text(inv.attempt_id)
        if inv.task_id in scoped_task_ids:
            inv_attrs["cerebro:task_id"] = matcher.redact_text(inv.task_id)
        if inv.completed_at is not None:
            inv_attrs["prov:endTime"] = _iso_utc(inv.completed_at)
        if inv.output_sha256 is not None:
            inv_attrs["cerebro:output_sha256"] = inv.output_sha256
        if inv.output_trust is not None:
            inv_attrs["cerebro:output_trust"] = inv.output_trust
        activities[node] = inv_attrs
    return activities, invocation_nodes


def _build_activities(
    run: AgentRun,
    attempts: Sequence[AgentTaskAttempt],
    tool_invocations: Sequence[AgentToolInvocation],
    *,
    scoped_task_ids: frozenset[str],
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], str, dict[str, str], dict[str, str]]:
    run_node, safe_run_id = _safe_node_id("run", run.run_id, matcher=matcher)
    run_attrs: dict[str, Any] = {
        "prov:type": _qname("cerebro:Run"),
        "cerebro:run_id": safe_run_id,
        "cerebro:status": run.status,
        "cerebro:workflow_definition_id": matcher.redact_text(
            run.workflow_definition_id
        ),
        "cerebro:workflow_definition_version": matcher.redact_text(
            run.workflow_definition_version
        ),
        "cerebro:routing_policy_id": matcher.redact_text(run.routing_policy_id),
        "cerebro:routing_policy_version": matcher.redact_text(
            run.routing_policy_version
        ),
        "cerebro:omitted": list(OMITTED_PROVENANCE_FIELDS),
    }
    if run.started_at is not None:
        run_attrs["prov:startTime"] = _iso_utc(run.started_at)
    if run.completed_at is not None:
        run_attrs["prov:endTime"] = _iso_utc(run.completed_at)

    activities: dict[str, dict[str, Any]] = {run_node: run_attrs}
    attempt_nodes: dict[str, str] = {}
    for attempt in sorted(attempts, key=lambda row: row.attempt_id):
        node, safe_attempt_id = _safe_node_id(
            "attempt", attempt.attempt_id, matcher=matcher
        )
        attempt_nodes[attempt.attempt_id] = node
        attrs: dict[str, Any] = {
            "prov:type": _qname("cerebro:TaskAttempt"),
            "cerebro:attempt_id": safe_attempt_id,
            "cerebro:ordinal": attempt.ordinal,
            "cerebro:status": attempt.status,
        }
        if attempt.task_id in scoped_task_ids:
            attrs["cerebro:task_id"] = matcher.redact_text(attempt.task_id)
        if attempt.started_at is not None:
            attrs["prov:startTime"] = _iso_utc(attempt.started_at)
        if attempt.completed_at is not None:
            attrs["prov:endTime"] = _iso_utc(attempt.completed_at)
        activities[node] = attrs

    inv_activities, invocation_nodes = _build_invocation_activities(
        tool_invocations,
        attempt_nodes=attempt_nodes,
        scoped_task_ids=scoped_task_ids,
        matcher=matcher,
    )
    activities.update(inv_activities)
    return activities, run_node, attempt_nodes, invocation_nodes


def _build_agents(
    run: AgentRun,
    config_snapshot: AgentRunConfigSnapshot | None,
    tasks: Sequence[AgentRunTask],
    *,
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    workflow_id = matcher.redact_text(
        config_snapshot.workflow_definition_id
        if config_snapshot is not None
        else run.workflow_definition_id
    )
    workflow_version = matcher.redact_text(
        config_snapshot.workflow_definition_version
        if config_snapshot is not None
        else run.workflow_definition_version
    )
    worker_types = sorted(
        {
            task.assigned_worker_type.strip(_ASCII_WHITESPACE)
            for task in tasks
            if task.assigned_worker_type
            and task.assigned_worker_type.strip(_ASCII_WHITESPACE)
        }
    )
    agents: dict[str, dict[str, Any]] = {}
    agent_nodes: dict[str, str] = {}
    for worker_type in worker_types:
        safe_worker = matcher.redact_text(worker_type)
        if safe_worker == worker_type:
            node = _node_id("agent", "raw", worker_type)
        else:
            digest = hashlib.sha256(worker_type.encode("utf-8")).hexdigest()
            node = _node_id("agent", "redacted", digest)
        agent_nodes[worker_type] = node
        agents[node] = {
            "prov:type": _qname("prov:SoftwareAgent"),
            "cerebro:worker_type": safe_worker,
            "cerebro:workflow_definition_id": workflow_id,
            "cerebro:workflow_definition_version": workflow_version,
        }
    return agents, agent_nodes


def _build_artifact_entities(
    snapshots: Sequence[AgentArtifact],
    reports: Sequence[AgentArtifact],
    *,
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, str]]:
    entities: dict[str, dict[str, Any]] = {}
    snapshot_nodes: dict[str, str] = {}
    for snap in snapshots:
        node, safe_artifact_id = _safe_node_id(
            "snapshot", snap.artifact_id, matcher=matcher
        )
        snapshot_nodes[snap.artifact_id] = node
        entities[node] = {
            "prov:type": _qname("cerebro:SnapshotArtifact"),
            "cerebro:artifact_id": safe_artifact_id,
            "cerebro:kind": matcher.redact_text(snap.kind),
            "cerebro:media_type": matcher.redact_text(snap.media_type),
            "cerebro:content_sha256": snap.content_sha256,
            "cerebro:status": snap.status,
            "cerebro:trust": snap.trust,
            "cerebro:producer": matcher.redact_text(snap.producer),
        }

    report_nodes: dict[str, str] = {}
    for report in reports:
        node, safe_artifact_id = _safe_node_id(
            "report", report.artifact_id, matcher=matcher
        )
        report_nodes[report.artifact_id] = node
        entities[node] = {
            "prov:type": [
                _qname("prov:Collection"),
                _qname("cerebro:ReportArtifact"),
            ],
            "cerebro:artifact_id": safe_artifact_id,
            "cerebro:kind": matcher.redact_text(report.kind),
            "cerebro:media_type": matcher.redact_text(report.media_type),
            "cerebro:content_sha256": report.content_sha256,
            "cerebro:status": report.status,
            "cerebro:trust": report.trust,
            "cerebro:producer": matcher.redact_text(report.producer),
        }
    return entities, snapshot_nodes, report_nodes


def _build_evidence_entities(
    evidence_rows: Sequence[AgentEvidence],
    *,
    artifacts_by_id: Mapping[str, AgentArtifact],
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    entities: dict[str, dict[str, Any]] = {}
    evidence_nodes: dict[str, str] = {}
    for ev in sorted(evidence_rows, key=lambda row: row.evidence_id):
        node, safe_evidence_id = _safe_node_id(
            "evidence", ev.evidence_id, matcher=matcher
        )
        evidence_nodes[ev.evidence_id] = node
        snapshot = artifacts_by_id.get(ev.snapshot_artifact_id)
        is_upload = _is_upload_evidence(ev, snapshot)
        locator = (
            _upload_canonical_locator(ev.locator)
            if is_upload
            else matcher.redact_text(ev.locator)
        )
        attrs: dict[str, Any] = {
            "prov:type": _qname("cerebro:Evidence"),
            "cerebro:evidence_id": safe_evidence_id,
            "cerebro:content_sha256": ev.content_sha256,
            "cerebro:trust": ev.trust,
            "cerebro:source_type": matcher.redact_text(ev.source_type),
            "cerebro:producer_kind": ev.producer_kind,
        }
        if locator is not None:
            attrs["cerebro:locator"] = locator
        doi = _snapshot_doi(snapshot, matcher=matcher)
        if doi is not None:
            attrs["cerebro:doi"] = doi
        if not is_upload and (
            snapshot is None or ev.source_uri != snapshot.storage_uri
        ):
            clean_uri = _sanitize_external_source_uri(ev.source_uri, matcher=matcher)
            if clean_uri is not None:
                attrs["cerebro:source_uri"] = clean_uri
        entities[node] = attrs
    return entities, evidence_nodes


def _build_claim_entities(
    claims: Sequence[AgentClaimSupport],
    *,
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], str]]:
    entities: dict[str, dict[str, Any]] = {}
    claim_nodes: dict[tuple[str, str], str] = {}
    for claim in sorted(claims, key=lambda row: (row.artifact_id, row.claim_id)):
        key = (claim.artifact_id, claim.claim_id)
        node, safe_artifact_id, safe_claim_id = _safe_claim_node_id(
            claim.artifact_id, claim.claim_id, matcher=matcher
        )
        claim_nodes[key] = node
        attrs: dict[str, Any] = {
            "prov:type": _qname("cerebro:Claim"),
            "cerebro:artifact_id": safe_artifact_id,
            "cerebro:claim_id": safe_claim_id,
            "cerebro:support_status": claim.status,
            "cerebro:evaluator_id": matcher.redact_text(claim.evaluator_id),
            "cerebro:evaluator_version": matcher.redact_text(claim.evaluator_version),
            "cerebro:producer_kind": claim.producer_kind,
        }
        if claim.absent_evidence_reason is not None:
            attrs["cerebro:absent_evidence_reason"] = claim.absent_evidence_reason
        entities[node] = attrs
    return entities, claim_nodes


def _index_relations(
    prefix: str, items: Sequence[dict[str, str]]
) -> dict[str, dict[str, str]]:
    return {f"_:{prefix}{idx}": rel for idx, rel in enumerate(items, start=1)}


def _json_string_ids(raw: object) -> list[str]:
    if not isinstance(raw, list):
        return []
    return sorted({item for item in raw if isinstance(item, str)})


def _count_relations_bounded(
    *,
    evidence_rows: Sequence[AgentEvidence],
    claims: Sequence[AgentClaimSupport],
    attempts: Sequence[AgentTaskAttempt],
    tasks: Sequence[AgentRunTask],
    node_maps: Mapping[str, Any],
) -> int:
    invocation_nodes: Mapping[str, str] = node_maps["invocations"]
    report_nodes: Mapping[str, str] = node_maps["reports"]
    artifact_nodes = {**node_maps["snapshots"], **report_nodes}
    evidence_nodes: Mapping[str, str] = node_maps["evidence"]
    agent_nodes: Mapping[str, str] = node_maps["agents"]
    tasks_by_id = {task.task_id: task for task in tasks}

    total = len(report_nodes)
    for ev in evidence_rows:
        if (
            ev.producer_tool_invocation_id is not None
            and ev.producer_tool_invocation_id in invocation_nodes
        ):
            total += 1
        if ev.snapshot_artifact_id in artifact_nodes:
            total += 1
        total += sum(
            1
            for parent_id in _json_string_ids(ev.parent_evidence_ids)
            if parent_id != ev.evidence_id and parent_id in evidence_nodes
        )
    for claim in claims:
        if claim.artifact_id in report_nodes:
            total += 1
        total += sum(
            1
            for ev_id in _json_string_ids(claim.evidence_ids)
            if ev_id in evidence_nodes
        )
    for attempt in attempts:
        task = tasks_by_id.get(attempt.task_id)
        worker_type = (
            task.assigned_worker_type.strip(_ASCII_WHITESPACE)
            if task is not None and task.assigned_worker_type
            else ""
        )
        if worker_type and worker_type in agent_nodes:
            total += 1
    return total


def _build_evidence_relations(
    evidence_rows: Sequence[AgentEvidence],
    *,
    evidence_nodes: Mapping[str, str],
    invocation_nodes: Mapping[str, str],
    artifact_nodes: Mapping[str, str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    wgb: list[dict[str, str]] = []
    wdf: list[dict[str, str]] = []
    for ev in sorted(evidence_rows, key=lambda row: row.evidence_id):
        ev_node = evidence_nodes[ev.evidence_id]
        inv_id = ev.producer_tool_invocation_id
        if inv_id is not None and inv_id in invocation_nodes:
            wgb.append(
                {"prov:entity": ev_node, "prov:activity": invocation_nodes[inv_id]}
            )
        source_node = artifact_nodes.get(ev.snapshot_artifact_id)
        if source_node is not None:
            wdf.append(
                {"prov:generatedEntity": ev_node, "prov:usedEntity": source_node}
            )
        wdf.extend(
            {
                "prov:generatedEntity": ev_node,
                "prov:usedEntity": evidence_nodes[parent_id],
            }
            for parent_id in _json_string_ids(ev.parent_evidence_ids)
            if parent_id != ev.evidence_id and parent_id in evidence_nodes
        )
    return wgb, wdf


def _build_claim_relations(
    claims: Sequence[AgentClaimSupport],
    *,
    claim_nodes: Mapping[tuple[str, str], str],
    report_nodes: Mapping[str, str],
    evidence_nodes: Mapping[str, str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    had_member: list[dict[str, str]] = []
    wib: list[dict[str, str]] = []
    for claim in sorted(claims, key=lambda row: (row.artifact_id, row.claim_id)):
        claim_node = claim_nodes[(claim.artifact_id, claim.claim_id)]
        report_node = report_nodes.get(claim.artifact_id)
        if report_node is not None:
            had_member.append(
                {"prov:collection": report_node, "prov:entity": claim_node}
            )
        wib.extend(
            {
                "prov:influencee": claim_node,
                "prov:influencer": evidence_nodes[ev_id],
            }
            for ev_id in _json_string_ids(claim.evidence_ids)
            if ev_id in evidence_nodes
        )
    return had_member, wib


def _build_attempt_relations(
    attempts: Sequence[AgentTaskAttempt],
    tasks: Sequence[AgentRunTask],
    *,
    attempt_nodes: Mapping[str, str],
    agent_nodes: Mapping[str, str],
) -> list[dict[str, str]]:
    tasks_by_id = {task.task_id: task for task in tasks}
    waw: list[dict[str, str]] = []
    for attempt in sorted(attempts, key=lambda row: row.attempt_id):
        task = tasks_by_id.get(attempt.task_id)
        worker_type = (
            task.assigned_worker_type.strip(_ASCII_WHITESPACE)
            if task is not None and task.assigned_worker_type
            else ""
        )
        if worker_type and worker_type in agent_nodes:
            waw.append(
                {
                    "prov:activity": attempt_nodes[attempt.attempt_id],
                    "prov:agent": agent_nodes[worker_type],
                }
            )
    return waw


def _build_relations(
    *,
    evidence_rows: Sequence[AgentEvidence],
    claims: Sequence[AgentClaimSupport],
    attempts: Sequence[AgentTaskAttempt],
    tasks: Sequence[AgentRunTask],
    node_maps: Mapping[str, Any],
) -> dict[str, dict[str, dict[str, str]]]:
    report_nodes: Mapping[str, str] = node_maps["reports"]
    artifact_nodes = {**node_maps["snapshots"], **report_nodes}
    wgb, wdf = _build_evidence_relations(
        evidence_rows,
        evidence_nodes=node_maps["evidence"],
        invocation_nodes=node_maps["invocations"],
        artifact_nodes=artifact_nodes,
    )
    run_node: str = node_maps["run"]
    wgb.extend(
        {"prov:entity": report_nodes[report_id], "prov:activity": run_node}
        for report_id in sorted(report_nodes)
    )
    had_member, wib = _build_claim_relations(
        claims,
        claim_nodes=node_maps["claims"],
        report_nodes=report_nodes,
        evidence_nodes=node_maps["evidence"],
    )
    waw = _build_attempt_relations(
        attempts,
        tasks,
        attempt_nodes=node_maps["attempts"],
        agent_nodes=node_maps["agents"],
    )
    return {
        key: _index_relations(rel_prefix, items)
        for key, rel_prefix, items in (
            ("wasGeneratedBy", "wgb", wgb),
            ("wasDerivedFrom", "wdf", wdf),
            ("hadMember", "hm", had_member),
            ("wasInfluencedBy", "wib", wib),
            ("wasAssociatedWith", "waw", waw),
        )
        if items
    }


def build_run_provenance(
    records: RunProvenanceRecords,
    *,
    known_secret_values: frozenset[str] = frozenset(),
    max_nodes: int | None = None,
    max_edges: int | None = None,
) -> dict[str, Any]:
    """Project loaded rows of one run into a W3C PROV-JSON document.

    Raises:
        ValueError: Any row belongs to another run or organization.
        ProvenanceTooLargeError: The node or edge count exceeds the configured limit.
    """
    _validate_run_scope(records)
    node_limit = MAX_PROVENANCE_NODES if max_nodes is None else max_nodes
    edge_limit = MAX_PROVENANCE_EDGES if max_edges is None else max_edges
    matcher = _SecretMatcher.build(known_secret_values)

    tasks = _dedupe_by(records.tasks, "task_id")
    attempts = _dedupe_by(records.attempts, "attempt_id")
    tool_invocations = _dedupe_by(records.tool_invocations, "tool_invocation_id")
    artifacts = _dedupe_by(records.artifacts, "artifact_id")
    evidence_rows = _dedupe_by(records.evidence, "evidence_id")

    artifacts_by_id = {artifact.artifact_id: artifact for artifact in artifacts}
    scoped_claim_rows = [
        row
        for row in records.claim_supports
        if row.artifact_id in artifacts_by_id
        and artifacts_by_id[row.artifact_id].kind != SNAPSHOT_ARTIFACT_KIND
    ]
    claims = _latest_claim_supports(scoped_claim_rows)

    snapshot_ids = {ev.snapshot_artifact_id for ev in evidence_rows}
    claim_artifact_ids = {claim.artifact_id for claim in claims}
    snapshots, reports = _classify_artifacts(
        artifacts,
        snapshot_ids=snapshot_ids,
        claim_artifact_ids=claim_artifact_ids,
    )
    agents, agent_nodes = _build_agents(
        records.run,
        records.config_snapshot,
        tasks,
        matcher=matcher,
    )

    counts = {
        "runs": 1,
        "attempts": len(attempts),
        "tool_invocations": len(tool_invocations),
        "snapshots": len(snapshots),
        "reports": len(reports),
        "evidence": len(evidence_rows),
        "claims": len(claims),
        "agents": len(agents),
    }
    total_nodes = sum(counts.values())
    counts["total"] = total_nodes
    if total_nodes > node_limit:
        raise ProvenanceTooLargeError(
            limit=node_limit, total_nodes=total_nodes, counts=counts
        )

    scoped_task_ids = frozenset(task.task_id for task in tasks)
    activities, run_node, attempt_nodes, invocation_nodes = _build_activities(
        records.run,
        attempts,
        tool_invocations,
        scoped_task_ids=scoped_task_ids,
        matcher=matcher,
    )
    artifact_entities, snapshot_nodes, report_nodes = _build_artifact_entities(
        snapshots, reports, matcher=matcher
    )
    evidence_entities, evidence_nodes = _build_evidence_entities(
        evidence_rows,
        artifacts_by_id=artifacts_by_id,
        matcher=matcher,
    )
    claim_entities, claim_nodes = _build_claim_entities(claims, matcher=matcher)
    entities = {**artifact_entities, **evidence_entities, **claim_entities}

    node_maps: dict[str, Any] = {
        "run": run_node,
        "attempts": attempt_nodes,
        "invocations": invocation_nodes,
        "snapshots": snapshot_nodes,
        "reports": report_nodes,
        "evidence": evidence_nodes,
        "claims": claim_nodes,
        "agents": agent_nodes,
    }
    total_edges = _count_relations_bounded(
        evidence_rows=evidence_rows,
        claims=claims,
        attempts=attempts,
        tasks=tasks,
        node_maps=node_maps,
    )
    if total_edges > edge_limit:
        edge_counts = {**counts, "edges": total_edges}
        raise ProvenanceTooLargeError(
            limit=edge_limit,
            total_nodes=total_nodes,
            counts=edge_counts,
            message=(
                f"Run provenance exceeds maximum of {edge_limit} edges ({total_edges})"
            ),
        )
    relations = _build_relations(
        evidence_rows=evidence_rows,
        claims=claims,
        attempts=attempts,
        tasks=tasks,
        node_maps=node_maps,
    )

    doc: dict[str, Any] = {"prefix": {"cerebro": PROV_CEREBRO_NS}}
    if activities:
        doc["activity"] = activities
    if entities:
        doc["entity"] = entities
    if agents:
        doc["agent"] = agents
    doc.update(relations)
    return doc


async def load_run_provenance_records(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID | str,
    max_nodes: int | None = None,
    max_edges: int | None = None,
) -> RunProvenanceRecords | None:
    """Load one tenant-scoped run's rows, enforcing node and edge caps first."""
    limit = MAX_PROVENANCE_NODES if max_nodes is None else max_nodes
    edge_limit = MAX_PROVENANCE_EDGES if max_edges is None else max_edges
    return await load_run_provenance_records_with_limit(
        session,
        run_id=run_id,
        organization_id=organization_id,
        limit=limit,
        edge_limit=edge_limit,
    )


__all__ = [
    "MAX_PROVENANCE_EDGES",
    "MAX_PROVENANCE_NODES",
    "OMITTED_PROVENANCE_FIELDS",
    "PROV_CEREBRO_NS",
    "PROV_JSON_TOP_LEVEL_KEYS",
    "ProvenanceSnapshotIsolationError",
    "ProvenanceTooLargeError",
    "RunProvenanceRecords",
    "build_run_provenance",
    "load_run_provenance_records",
]
