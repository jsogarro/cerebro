"""Golden research dataset fixture contract and test-only lexical negative controls.

These tests validate the checked-in ``datasets/golden/cases.json``
schema and retain a test-only lexical matcher solely to document its negative
control: lexical token overlap accepts negated insights and therefore cannot
establish agent or evidential quality. End-to-end runtime qualification lives
in ``tests/integration/test_runtime_evaluation.py``.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from src.evals.datasets import (
    ManifestError,
    _read_manifest,
    _read_public_file,
    load_split,
)

DATASET_PATH = Path(__file__).resolve().parents[2] / "datasets/golden/cases.json"


def test_golden_dataset_envelope() -> None:
    manifest = _read_manifest(DATASET_PATH.with_name("manifest.json"))
    file = next(f for f in manifest.files if f.path == DATASET_PATH.name)
    raw = json.loads(_read_public_file(DATASET_PATH.parent, file))
    assert isinstance(raw, dict)
    assert raw.get("version") == "2026-05-03"
    assert isinstance(raw.get("description"), str) and str(raw["description"]).strip()
    assert isinstance(raw.get("cases"), list)


def test_golden_dataset_fixture_has_expected_contract() -> None:
    cases = _load_cases()
    assert len(cases) >= 50

    case_ids: set[str] = set()
    for case_data in cases:
        assert isinstance(case_data, dict)
        case = cast(Mapping[str, object], case_data)
        case_id = case.get("id")

        assert isinstance(case_id, str) and case_id.strip()
        assert case_id not in case_ids
        case_ids.add(case_id)
        assert isinstance(case.get("query"), str) and str(case["query"]).strip()
        assert _non_empty_str_list(case.get("domains"))
        assert _non_empty_list(case.get("expected_citations"))
        assert _non_empty_str_list(case.get("expected_insights"))
        assert _non_empty_list(case.get("trusted_sources"))

        thresholds = case.get("quality_thresholds")
        assert isinstance(thresholds, dict)
        assert isinstance(thresholds.get("min_citations"), int)
        assert isinstance(thresholds.get("min_insights"), int)
        assert thresholds["min_citations"] >= 1
        assert thresholds["min_insights"] >= 1

    first = cast(Mapping[str, object], cases[0])
    assert first["id"] == "golden-001"
    first_thresholds = cast(Mapping[str, object], first["quality_thresholds"])
    assert first_thresholds["min_citations"] == 1
    assert first_thresholds["min_insights"] == 2


def test_golden_dataset_citations_and_sources_have_required_fields() -> None:
    cases = _load_cases()
    for case in cases:
        for citation in cast(list[Mapping[str, object]], case["expected_citations"]):
            assert isinstance(citation.get("title"), str) and citation["title"].strip()
            assert isinstance(citation.get("url"), str) and citation["url"].strip()
            assert (
                isinstance(citation.get("source_type"), str)
                and citation["source_type"].strip()
            )
        for source in cast(list[Mapping[str, object]], case["trusted_sources"]):
            assert isinstance(source.get("title"), str) and source["title"].strip()
            assert isinstance(source.get("url"), str) and source["url"].strip()
            assert isinstance(source.get("snippet"), str) and source["snippet"].strip()
            assert _non_empty_str_list(source.get("supported_claims"))


def test_negated_insight_negative_control_exposes_lexical_scorer_blindness() -> None:
    """Negative control: lexical token overlap accepts negated expected insights.

    This counterexample is retained intentionally without a regex workaround to
    prove why lexical matching is unsuitable as an agent acceptance gate.
    """
    cases = _load_cases()
    first = cases[0]
    insights = cast(list[str], first["expected_insights"])
    negated = " ".join(f"It is false that {insight}" for insight in insights)

    assert all(_lexical_overlap_matches(negated, insight) for insight in insights)
    assert not any(
        _lexical_overlap_matches("Unrelated answer about weather.", insight)
        for insight in insights
    )


def _lexical_overlap_matches(text: str, expected: str) -> bool:
    normalized_text = _normalize(text)
    normalized_expected = _normalize(expected)
    if normalized_expected in normalized_text:
        return True
    expected_tokens = set(normalized_expected.split())
    if not expected_tokens:
        return False
    text_tokens = set(normalized_text.split())
    return len(expected_tokens & text_tokens) / len(expected_tokens) >= 0.85


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()


def _load_cases() -> list[dict[str, Any]]:
    return load_split(DATASET_PATH.with_name("manifest.json"), "all").cases


@pytest.mark.parametrize(
    "reader",
    [
        test_golden_dataset_fixture_has_expected_contract,
        test_golden_dataset_citations_and_sources_have_required_fields,
        test_negated_insight_negative_control_exposes_lexical_scorer_blindness,
    ],
)
def test_golden_readers_refuse_stale_manifest(tmp_path, monkeypatch, reader):
    shutil.copytree(DATASET_PATH.parent, tmp_path, dirs_exist_ok=True)
    path = tmp_path / "cases.json"
    with path.open("ab") as stream:
        stream.write(b" ")
    monkeypatch.setitem(globals(), "DATASET_PATH", path)
    with pytest.raises(ManifestError, match="I1"):
        reader()


def _non_empty_list(value: object) -> bool:
    return isinstance(value, list) and len(value) > 0


def _non_empty_str_list(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(isinstance(item, str) and bool(item.strip()) for item in value)
    )
