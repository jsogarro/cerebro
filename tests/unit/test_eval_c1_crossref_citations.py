"""Tests for the C1 Crossref citation evaluation and owner-check script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "eval_c1_crossref_citations.py"


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "", "CEREBRO_DISABLE_DOTENV": "1"},
    )


def test_offline_dry_check_prints_before_after_tables_and_json(tmp_path: Path) -> None:
    out_json = tmp_path / "c1_dry.json"
    proc = _run_script("--json-out", str(out_json))
    assert proc.returncode == 0, proc.stderr
    assert "Deterministic Route Check (Test 0: Before vs After)" in proc.stdout
    assert "Minted Citations for Publisher Page Comparison" in proc.stdout
    assert "Coverage & Lookup Summary" in proc.stdout
    assert "Reports With No Run ID (Before vs After)" in proc.stdout
    assert "10.1000/surface.2024" in proc.stdout

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "offline"
    assert payload["deterministic_route_check"]["before"]["minted"] == 0
    assert payload["deterministic_route_check"]["before"]["metadata_missing"] >= 1
    assert payload["deterministic_route_check"]["after"]["minted"] == 1
    assert payload["deterministic_route_check"]["after"]["metadata_missing"] == 0
    assert len(payload["minted_citations"]) >= 1
    assert payload["minted_citations"][0]["publisher_url"].startswith(
        "https://doi.org/"
    )
    assert payload["no_run_projects"][0]["references_before"] == 4
    assert payload["no_run_projects"][0]["references_after"] == 1
    assert payload["no_run_projects"][0]["gap_reasons"] == {
        "no_doi": 1,
        "title_mismatch": 1,
        "doi_mismatch": 1,
    }


def test_live_mode_requires_database_url() -> None:
    proc = _run_script("--live")
    assert proc.returncode == 2
    assert (
        "database-url" in proc.stderr.lower() or "database_url" in proc.stderr.lower()
    )
