"""Unit tests for the L3 library-search paired evaluation script."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import eval_l3_library_search as eval_mod


def test_offline_dry_run_passes_and_prints_paired_table(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    out_file = tmp_path / "l3-eval-out.json"
    code = eval_mod.main(["--output", str(out_file)])
    assert code == 0

    captured = capsys.readouterr()
    assert "OFFLINE DRY-RUN" in captured.out
    assert "live_only" in captured.out
    assert "live_plus_library" in captured.out
    assert "Gate verdict: **PASS**" in captured.out

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["summary"]["gate_passed"] is True
    assert payload["summary"]["library_sources_shown"] > 0
    assert payload["summary"]["pooled_grounded_rate_after"] >= (
        payload["summary"]["pooled_grounded_rate_before"]
        - eval_mod.MAX_GROUNDED_RATE_DROP
    )
    assert "upload_verbatim_withheld" in payload["summary"]
    assert "mean_latency_delta_s" in payload["summary"]
    assert "mean_tool_invocations_after" in payload["summary"]


def test_live_mode_requires_cost_cap_and_ten_queries(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    assert eval_mod.main(["--live"]) == 2
    assert "--max-cost-usd" in capsys.readouterr().err

    assert eval_mod.main(["--live", "--max-cost-usd", "1.0"]) == 2
    assert "--queries" in capsys.readouterr().err

    short_queries = tmp_path / "short.txt"
    short_queries.write_text("query one\nquery two\n", encoding="utf-8")
    assert (
        eval_mod.main(
            ["--live", "--max-cost-usd", "1.0", "--queries", str(short_queries)]
        )
        == 2
    )
    assert "at least 10 queries" in capsys.readouterr().err
