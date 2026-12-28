"""The default registry adds the support pass and citation checks only when pinned."""

import hashlib
import json
from pathlib import Path

import pytest

from src.core.config import Settings, settings
from src.core.contracts.base import canonical_sha256
from src.core.evaluation.coverage import ClaimsCoverageEvaluator
from src.core.evaluation.fixture_support import FixtureManifestError
from src.core.evaluation.registry import EvaluatorRegistry, build_default_registry
from src.core.run_pins import collect_run_pins
from tests.integration.crash_fixtures import make_binding


def _pinned(tmp_path: Path, name: str, payload: object) -> tuple[str, str]:
    text = json.dumps(payload)
    path = tmp_path / name
    path.write_text(text)
    return str(path), hashlib.sha256(text.encode()).hexdigest()


def _ids() -> list[str]:
    return [e.evaluator_id for e in build_default_registry().evaluators()]


def test_long_registry_ids_remain_distinct_even_with_the_same_digest(monkeypatch):
    monkeypatch.setattr(
        "src.core.evaluation.registry.canonical_sha256", lambda _: "f" * 64
    )
    registry = EvaluatorRegistry()
    for version in ("1", "2"):
        evaluator = ClaimsCoverageEvaluator()
        evaluator.evaluator_id = "a" * 255
        evaluator.evaluator_version = version
        registry.register(evaluator)
    assert len({p.component_id for p in registry.pins()}) == 2


def test_a_configured_manifest_registers_the_support_pass_before_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, manifest_sha = _pinned(
        tmp_path, "m.json", {"manifest_id": "m", "entries": []}
    )
    corpus, corpus_sha = _pinned(tmp_path, "c.json", [])
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST", manifest)
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256", manifest_sha)
    monkeypatch.setattr(settings, "CITATION_CORPUS", corpus)
    monkeypatch.setattr(settings, "CITATION_CORPUS_SHA256", corpus_sha)

    ids = _ids()

    assert "fixture.claim_support" in ids
    assert {i for i in ids if i.startswith("citation.")} == {
        "citation.reference_resolution",
        "citation.metadata_agreement",
        "citation.retraction_status",
        "citation.version_of_record",
    }
    pins = {
        tuple(json.loads(p.component_id)): p
        for p in collect_run_pins(make_binding("registry"))
        if p.component_id.startswith("[")
    }
    for evaluator in build_default_registry().evaluators():
        pin = pins[evaluator.evaluator_id, evaluator.evaluator_version]
        assert pin.version == evaluator.evaluator_version
        if evaluator.evaluator_id == "fixture.claim_support":
            assert pin.content_sha256 == manifest_sha
        if evaluator.evaluator_id.startswith("citation."):
            assert pin.content_sha256 == canonical_sha256(
                {"corpus": corpus_sha, "manifest": manifest_sha}
            )


def test_a_manifest_that_does_not_match_its_pinned_hash_stops_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, _ = _pinned(tmp_path, "m.json", {"manifest_id": "m", "entries": []})
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST", manifest)
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256", "0" * 64)

    with pytest.raises(FixtureManifestError):
        build_default_registry()


def test_a_pinned_hash_without_its_path_is_a_configuration_error() -> None:
    with pytest.raises(ValueError, match="CLAIM_SUPPORT_FIXTURE_MANIFEST"):
        Settings(CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256="a" * 64)
