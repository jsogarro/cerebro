"""Unit tests for the L4 citation graph owner-check script (offline dry-run, scoring, safety)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "eval_l4_citation_graph.py"


def _load_script() -> Any:
    if not SCRIPT.exists():
        raise FileNotFoundError(f"Missing owner-check script: {SCRIPT}")
    spec = importlib.util.spec_from_file_location("eval_l4_citation_graph", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_offline_dry_run_prints_before_after_tables_and_writes_outside_repo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script()
    out_file = tmp_path / "l4-hand-check.json"

    rc = mod.main(["--json-out", str(out_file)])
    assert rc == 0

    stdout = capsys.readouterr().out
    assert "Part A" in stdout
    assert "Part B" in stdout
    assert "before" in stdout.lower() and "after" in stdout.lower()
    assert "snowball" in stdout
    assert "cross_run" in stdout
    assert "upload" in stdout

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["mode"] == "offline_dry_run"
    part_b = payload["part_b"]
    assert part_b["cross_run_count"] >= 10
    assert part_b["cross_run_recall_after"] >= part_b["cross_run_recall_l3"] - 1e-4
    assert part_b["upload_count"] >= 5
    assert part_b["upload_recall_after"] >= part_b["upload_recall_l3"] - 1e-4
    part_a = payload["part_a"]
    assert part_a["papers_sampled"] >= 10
    assert part_a["edges_sampled"] >= 200
    assert part_a["before"]["edges_stored"] == 0
    assert part_a["after"]["edges_stored"] >= 200
    assert len(part_a["per_paper"]) >= 10
    assert len(part_a["hand_check_edges"]) >= 200
    for edge in part_a["hand_check_edges"][:5]:
        assert set(edge.keys()) >= {
            "citing_doi",
            "cited_doi",
            "source_evidence_id",
            "publisher_url",
            "verified",
        }
        assert edge["verified"] is None


def test_json_out_refuses_in_repo_and_existing_paths(tmp_path: Path) -> None:
    mod = _load_script()
    in_repo = REPO_ROOT / "l4-should-not-write.json"
    assert mod.main(["--json-out", str(in_repo)]) == 2
    assert not in_repo.exists()

    existing = tmp_path / "existing.json"
    existing.write_text("{}", encoding="utf-8")
    assert mod.main(["--json-out", str(existing)]) == 2


def test_score_hand_check_computes_precision_wilson_interval_and_threshold(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script()
    # 196 of 200 verified across 10 papers -> 0.9800, Wilson 95% ~ [0.950, 0.992], PASS.
    edges = [
        {
            "citing_doi": f"10.1000/paper-{i // 20:02d}",
            "cited_doi": f"10.1000/ref-{i:03d}",
            "source_evidence_id": f"ev-{i // 20:02d}",
            "publisher_url": f"https://doi.org/10.1000/paper-{i // 20:02d}",
            "verified": i >= 4,
        }
        for i in range(200)
    ]
    hand_check = tmp_path / "completed_hand_check.json"
    hand_check.write_text(
        json.dumps({"part_a": {"hand_check_edges": edges}}), encoding="utf-8"
    )
    rc = mod.main(["--score-hand-check", str(hand_check)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "196/200" in out
    assert "0.9800" in out
    assert "PASS" in out

    # 195 of 200 -> 0.9750 < 0.98 -> FAIL (exit code 1).
    edges[4]["verified"] = False
    hand_check_fail = tmp_path / "failed_hand_check.json"
    hand_check_fail.write_text(
        json.dumps({"part_a": {"hand_check_edges": edges}}), encoding="utf-8"
    )
    rc_fail = mod.main(["--score-hand-check", str(hand_check_fail)])
    assert rc_fail == 1


@pytest.mark.parametrize("bad_verdict", ["false", "true", 1, 0])
def test_score_hand_check_rejects_non_boolean_verified_values(
    bad_verdict: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script()
    edges = [
        {
            "citing_doi": f"10.1000/paper-{i // 20:02d}",
            "cited_doi": f"10.1000/ref-{i:03d}",
            "source_evidence_id": f"ev-{i // 20:02d}",
            "publisher_url": f"https://doi.org/10.1000/paper-{i // 20:02d}",
            "verified": bad_verdict,
        }
        for i in range(200)
    ]
    hand_check = tmp_path / f"bad_verdict_{type(bad_verdict).__name__}.json"
    hand_check.write_text(
        json.dumps({"part_a": {"hand_check_edges": edges}}), encoding="utf-8"
    )
    rc = mod.main(["--score-hand-check", str(hand_check)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "PASS" not in captured.out
    assert "boolean" in captured.err.lower()


@pytest.mark.parametrize(
    "dropped_field", ["cross_run_recall_after", "upload_recall_after"]
)
def test_part_b_gate_fails_on_cross_run_or_upload_recall_drop(
    dropped_field: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    mod = _load_script()
    real_eval = mod.evaluate_snowball_arms

    def _dropped_eval(*args: Any, **kwargs: Any) -> Any:
        result = real_eval(*args, **kwargs)
        return replace(result, **{dropped_field: 0.0})

    monkeypatch.setattr(mod, "evaluate_snowball_arms", _dropped_eval)
    payload, _table = mod._run_part_b(real_embedder=False)
    assert payload["gate_met"] is False


def test_live_mode_requires_database_url_and_organization_id() -> None:
    mod = _load_script()
    assert mod.main(["--live"]) == 2
    assert mod.main(["--live", "--database-url", "postgresql://u:p@h/db"]) == 2
    assert (
        mod.main(
            [
                "--live",
                "--database-url",
                "postgresql://u:p@h/db",
                "--organization-id",
                "not-a-uuid",
            ]
        )
        == 2
    )


def test_live_part_a_constructs_acquisition_service_with_utc_clock_and_reads_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script()
    db_path = tmp_path / "l4_live.db"
    db_url = f"sqlite+aiosqlite:///{db_path}"
    snapshot_dir = tmp_path / "snapshots"
    org_id = uuid.uuid4()
    citing_doi = "10.1000/live-citing"
    cited_dois = ["10.1000/live-cited-1", "10.1000/live-cited-2"]

    async def _seed_live_db() -> None:
        engine = create_async_engine(db_url)
        async with engine.begin() as conn:
            await conn.run_sync(mod.Base.metadata.create_all)
        factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )
        store = mod.FilesystemSnapshotStore(root=snapshot_dir)
        record = {
            "crossref_doi": citing_doi,
            "requested_doi": citing_doi,
            "title": "Live Path Test Study",
            "reference_dois": cited_dois,
            "references_without_doi": 1,
            "references_invalid_doi": 0,
            "references_dropped_over_limit": 0,
        }
        raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = mod.snapshot_digest(raw)
        storage_uri = store.put(raw)

        try:
            async with factory() as session:
                await mod._seed_offline_run(
                    session,
                    org_id=org_id,
                    run_id="run-l4-live-test",
                    task_id="task-l4-live-test",
                    attempt_id="att-l4-live-test",
                )
                await mod.ArtifactRepository(session).create_artifact(
                    mod.Artifact(
                        artifact_id="art-live-1",
                        run_id="run-l4-live-test",
                        kind="source_snapshot",
                        media_type="application/json",
                        storage_uri=storage_uri,
                        content_sha256=digest,
                        status=mod.ArtifactStatus.FINAL,
                        trust=mod.TrustClassification.EXTERNAL_UNTRUSTED,
                        producer="citation.resolve_doi",
                        producer_kind=mod.ProducerKind.SYSTEM,
                        created_at=mod.NOW,
                    ),
                    organization_id=org_id,
                )
                await mod.EvidenceRepository(session).record_evidence(
                    mod.Evidence(
                        evidence_id="ev-live-1",
                        run_id="run-l4-live-test",
                        task_id="task-l4-live-test",
                        source_type=mod.SourceType.API_RESPONSE.value,
                        source_uri=f"https://doi.org/{citing_doi}",
                        snapshot_artifact_id="art-live-1",
                        content_sha256=digest,
                        locator=f"bytes:0-{len(raw)}",
                        trust=mod.TrustClassification.EXTERNAL_UNTRUSTED,
                        producer_kind=mod.ProducerKind.SYSTEM,
                        acquired_at=mod.NOW,
                    ),
                    organization_id=org_id,
                )
                await mod.ingest_crossref_evidence_citations(
                    session,
                    store=store,
                    evidence_id="ev-live-1",
                    organization_id=org_id,
                    options=mod.CitationIngestionOptions(clock=lambda: mod.NOW),
                )
                await session.commit()
        finally:
            await engine.dispose()

    asyncio.run(_seed_live_db())

    real_service_cls = mod.SourceAcquisitionService
    captured_clocks: list[Any] = []

    def _recording_service(*args: Any, **kwargs: Any) -> Any:
        instance = real_service_cls(*args, **kwargs)
        captured_clocks.append(kwargs.get("clock"))
        return instance

    monkeypatch.setattr(mod, "SourceAcquisitionService", _recording_service)

    cfg = mod._LiveCheckConfig(
        database_url=db_url,
        snapshot_dir=snapshot_dir,
        organization_id=org_id,
        min_papers=1,
        min_edges=2,
    )
    result = asyncio.run(mod._run_live_part_a(cfg))

    assert len(captured_clocks) == 1
    assert callable(captured_clocks[0])
    before = datetime.now(UTC)
    tick = captured_clocks[0]()
    after = datetime.now(UTC)
    assert isinstance(tick, datetime)
    assert tick.tzinfo is UTC
    assert before <= tick <= after

    assert result["papers_sampled"] == 1
    assert result["edges_sampled"] == 2
    assert result["per_paper"][0]["citing_doi"] == citing_doi
    assert result["per_paper"][0]["edges_stored"] == 2
    assert result["per_paper"][0]["references_listed"] == 3
    assert result["per_paper"][0]["coverage"] == round(2 / 3, 4)
    assert {edge["cited_doi"] for edge in result["hand_check_edges"]} == set(cited_dois)
