"""Executable invariants for run-scoped version pinning."""

import pytest
from pydantic import ValidationError

from src.core.contracts import (
    PinnedComponentKind,
    PinnedComponentVersion,
    PinnedCoreKind,
    PinnedVersions,
)

PROMPT_PIN = PinnedComponentVersion(
    kind=PinnedComponentKind.PROMPT,
    component_id="research.synthesis",
    version="3",
)
EVALUATOR_PIN = PinnedComponentVersion(
    kind=PinnedComponentKind.EVALUATOR,
    component_id="citation-resolution",
    version="2026-07-01",
)
SCHEMA_PIN = PinnedComponentVersion(
    kind=PinnedComponentKind.ARTIFACT_SCHEMA,
    component_id="research-report",
    version="1.4",
)
POLICY_PIN = PinnedComponentVersion(
    kind=PinnedComponentKind.POLICY,
    component_id="tool-permission",
    version="7",
)


def _pinned_versions(**overrides: object) -> PinnedVersions:
    payload: dict[str, object] = {
        "workflow_definition_id": "research",
        "workflow_definition_version": "1",
        "routing_policy_id": "default",
        "routing_policy_version": "1",
        "event_envelope_version": "1.0",
        "components": (PROMPT_PIN, EVALUATOR_PIN, SCHEMA_PIN, POLICY_PIN),
    }
    payload.update(overrides)
    return PinnedVersions.model_validate(payload)


def test_pinned_versions_round_trip_through_canonical_json() -> None:
    pinned = _pinned_versions()

    restored = PinnedVersions.model_validate_json(pinned.canonical_json())

    assert restored == pinned


def test_pinned_versions_is_immutable() -> None:
    pinned = _pinned_versions()

    with pytest.raises(ValidationError):
        pinned.workflow_definition_version = "2"  # type: ignore[misc]


def test_pinned_versions_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        _pinned_versions(prompt_version="9")


@pytest.mark.parametrize(
    "missing_field",
    [
        "workflow_definition_id",
        "workflow_definition_version",
        "routing_policy_id",
        "routing_policy_version",
        "event_envelope_version",
    ],
)
def test_pinned_versions_requires_every_core_pin(missing_field: str) -> None:
    payload = _pinned_versions().model_dump()
    del payload[missing_field]

    with pytest.raises(ValidationError):
        PinnedVersions.model_validate(payload)


def test_pinned_versions_rejects_duplicate_component_pins() -> None:
    duplicate = PinnedComponentVersion(
        kind=PinnedComponentKind.PROMPT,
        component_id=PROMPT_PIN.component_id,
        version="4",
    )

    with pytest.raises(ValidationError):
        _pinned_versions(components=(PROMPT_PIN, duplicate))


def test_same_component_id_may_be_pinned_under_different_kinds() -> None:
    prompt = PinnedComponentVersion(
        kind=PinnedComponentKind.PROMPT,
        component_id="shared",
        version="1",
    )
    evaluator = PinnedComponentVersion(
        kind=PinnedComponentKind.EVALUATOR,
        component_id="shared",
        version="1",
    )

    pinned = _pinned_versions(components=(prompt, evaluator))

    assert len(pinned.components) == 2


def test_version_of_resolves_a_pinned_component() -> None:
    pinned = _pinned_versions()

    assert (
        pinned.version_of(PinnedComponentKind.EVALUATOR, "citation-resolution")
        == "2026-07-01"
    )
    assert pinned.version_of(PinnedComponentKind.EVALUATOR, "unpinned") is None


def test_versions_for_filters_by_kind() -> None:
    pinned = _pinned_versions()

    assert pinned.versions_for(PinnedComponentKind.ARTIFACT_SCHEMA) == {
        "research-report": "1.4"
    }


def test_empty_component_set_is_allowed_and_still_pins_the_core_versions() -> None:
    pinned = _pinned_versions(components=())

    assert pinned.components == ()
    assert pinned.routing_policy_version == "1"
    assert pinned.versions_for(PinnedComponentKind.PROMPT) == {}


def test_a_pin_may_carry_the_content_digest_of_what_it_pinned() -> None:
    """A declared version cannot detect an edit that skipped the version bump.

    Prompts resolve at runtime by agent type, and their declared versions are a
    hand-maintained table. Recording the digest of the pinned content alongside
    the version is what makes drift between admission and execution detectable
    rather than merely unlikely.
    """
    pinned = PinnedComponentVersion(
        kind=PinnedComponentKind.PROMPT,
        component_id="agent.literature_review",
        version="1.0.0",
        content_sha256="b" * 64,
    )

    assert pinned.content_sha256 == "b" * 64


def test_a_pin_without_a_digest_is_still_valid_but_unverifiable() -> None:
    assert PROMPT_PIN.content_sha256 is None


def test_a_malformed_digest_is_rejected() -> None:
    with pytest.raises(ValidationError, match="String should match pattern"):
        PinnedComponentVersion(
            kind=PinnedComponentKind.PROMPT,
            component_id="agent.literature_review",
            version="1.0.0",
            content_sha256="not-a-digest",
        )


def test_the_pinned_digest_is_retrievable_for_drift_comparison() -> None:
    pinned = PinnedVersions(
        workflow_definition_id="workflow.research",
        workflow_definition_version="1.0.0",
        routing_policy_id="routing.default",
        routing_policy_version="1.0.0",
        event_envelope_version="1.0",
        components=(
            PinnedComponentVersion(
                kind=PinnedComponentKind.PROMPT,
                component_id="agent.literature_review",
                version="1.0.0",
                content_sha256="c" * 64,
            ),
        ),
    )

    assert (
        pinned.content_hash_of(PinnedComponentKind.PROMPT, "agent.literature_review")
        == "c" * 64
    )
    assert pinned.content_hash_of(PinnedComponentKind.PROMPT, "absent") is None


def _digest_pin(
    kind: PinnedComponentKind,
    component_id: str,
    *,
    version: str = "1",
    digest: str | None = None,
) -> PinnedComponentVersion:
    return PinnedComponentVersion(
        kind=kind,
        component_id=component_id,
        version=version,
        content_sha256=digest,
    )


def test_model_is_a_pinnable_kind() -> None:
    model_pin = PinnedComponentVersion(
        kind=PinnedComponentKind("model"),
        component_id="route.research",
        version="openai/gpt-5.4-mini",
    )
    pinned = _pinned_versions(components=(model_pin,))

    restored = PinnedVersions.model_validate_json(pinned.canonical_json())

    assert PinnedComponentKind.MODEL.value == "model"
    assert restored == pinned
    assert restored.versions_for(PinnedComponentKind.MODEL) == {
        "route.research": "openai/gpt-5.4-mini"
    }


def test_pins_sha256_ignores_component_order() -> None:
    forward = _pinned_versions(components=(PROMPT_PIN, EVALUATOR_PIN, SCHEMA_PIN))
    reverse = _pinned_versions(components=(SCHEMA_PIN, EVALUATOR_PIN, PROMPT_PIN))

    assert forward.pins_sha256() == reverse.pins_sha256()
    assert len(forward.pins_sha256()) == 64


def test_pins_sha256_changes_when_one_digest_changes() -> None:
    before = _pinned_versions(
        components=(_digest_pin(PinnedComponentKind.PROMPT, "a", digest="a" * 64),)
    )
    after = _pinned_versions(
        components=(_digest_pin(PinnedComponentKind.PROMPT, "a", digest="b" * 64),)
    )

    assert before.pins_sha256() != after.pins_sha256()


def test_diff_reports_added_removed_version_and_content() -> None:
    kept = _digest_pin(PinnedComponentKind.POLICY, "kept", digest="1" * 64)
    baseline = _pinned_versions(
        components=(
            kept,
            _digest_pin(PinnedComponentKind.PROMPT, "gone"),
            _digest_pin(PinnedComponentKind.EVALUATOR, "bumped", version="1"),
            _digest_pin(PinnedComponentKind.TOOL, "edited", digest="a" * 64),
        )
    )
    other = _pinned_versions(
        components=(
            kept,
            _digest_pin(PinnedComponentKind.ARTIFACT_SCHEMA, "new"),
            _digest_pin(PinnedComponentKind.EVALUATOR, "bumped", version="2"),
            _digest_pin(PinnedComponentKind.TOOL, "edited", digest="b" * 64),
        )
    )

    changes = {
        (change.kind, change.component_id): change.change
        for change in baseline.diff(other)
    }

    assert changes == {
        (PinnedComponentKind.ARTIFACT_SCHEMA, "new"): "added",
        (PinnedComponentKind.PROMPT, "gone"): "removed",
        (PinnedComponentKind.EVALUATOR, "bumped"): "version",
        (PinnedComponentKind.TOOL, "edited"): "content",
    }
    assert baseline.diff(baseline) == ()


def test_pins_sha256_is_independent_of_the_order_of_same_kind_pins() -> None:
    first = _digest_pin(PinnedComponentKind.PROMPT, "agent.a", digest="a" * 64)
    second = _digest_pin(PinnedComponentKind.PROMPT, "agent.b", digest="b" * 64)
    other = _digest_pin(PinnedComponentKind.EVALUATOR, "judge", digest="c" * 64)

    forward = _pinned_versions(components=(first, second, other))
    swapped = _pinned_versions(components=(second, other, first))

    assert forward.pins_sha256() == swapped.pins_sha256()


def _prompt_pin(digest: str, *, version: str | None = None) -> PinnedComponentVersion:
    """A prompt pin whose version is derived from its digest (DECISIONS D1)."""
    return _digest_pin(
        PinnedComponentKind.PROMPT,
        "agent.writer",
        version=digest[:12] if version is None else version,
        digest=digest,
    )


def _single_change(
    before: PinnedComponentVersion, after: PinnedComponentVersion
) -> list[str]:
    return [
        change.change
        for change in _pinned_versions(components=(before,)).diff(
            _pinned_versions(components=(after,))
        )
    ]


def test_diff_reports_content_when_digest_and_derived_version_both_change() -> None:
    assert _single_change(_prompt_pin("a" * 64), _prompt_pin("b" * 64)) == ["content"]


def test_diff_reports_content_when_only_the_digest_changes() -> None:
    assert _single_change(
        _prompt_pin("a" * 64, version="1"), _prompt_pin("b" * 64, version="1")
    ) == ["content"]


def test_diff_reports_version_when_only_the_version_changes() -> None:
    assert _single_change(
        _prompt_pin("a" * 64, version="1"), _prompt_pin("a" * 64, version="2")
    ) == ["version"]


def test_diff_reports_version_when_neither_pin_has_a_digest() -> None:
    before = _digest_pin(PinnedComponentKind.TOOL, "t", version="1")
    after = _digest_pin(PinnedComponentKind.TOOL, "t", version="2")

    assert _single_change(before, after) == ["version"]


def test_diff_reports_content_when_a_digest_appears_with_a_version_bump() -> None:
    before = _digest_pin(PinnedComponentKind.TOOL, "t", version="1")
    after = _digest_pin(PinnedComponentKind.TOOL, "t", version="2", digest="a" * 64)

    assert _single_change(before, after) == ["content"]


def test_diff_is_empty_when_version_and_digest_are_both_unchanged() -> None:
    pin = _prompt_pin("a" * 64)

    assert _single_change(pin, pin) == []


@pytest.mark.parametrize(
    ("field", "kind", "component_id"),
    [
        ("workflow_definition_version", PinnedCoreKind.WORKFLOW_DEFINITION, "research"),
        ("routing_policy_version", PinnedCoreKind.ROUTING_POLICY, "default"),
        ("event_envelope_version", PinnedCoreKind.EVENT_ENVELOPE, "event_envelope"),
    ],
)
def test_diff_names_a_changed_core_version_pin(
    field: str, kind: PinnedCoreKind, component_id: str
) -> None:
    baseline = _pinned_versions()
    other = _pinned_versions(**{field: "2"})

    assert baseline.pins_sha256() != other.pins_sha256()
    assert [(c.kind, c.component_id, c.change) for c in baseline.diff(other)] == [
        (kind, component_id, "version")
    ]


@pytest.mark.parametrize(
    ("field", "value", "kind"),
    [
        (
            "workflow_definition_id",
            "other-workflow",
            PinnedCoreKind.WORKFLOW_DEFINITION,
        ),
        ("routing_policy_id", "other-routing", PinnedCoreKind.ROUTING_POLICY),
    ],
)
def test_diff_names_a_replaced_core_identity_as_removed_and_added(
    field: str, value: str, kind: PinnedCoreKind
) -> None:
    baseline = _pinned_versions()
    other = _pinned_versions(**{field: value})

    assert baseline.pins_sha256() != other.pins_sha256()
    assert {(c.kind, c.component_id, c.change) for c in baseline.diff(other)} == {
        (kind, getattr(baseline, field), "removed"),
        (kind, value, "added"),
    }


def test_diff_is_empty_exactly_when_pins_sha256_is_equal() -> None:
    baseline = _pinned_versions()
    reordered = _pinned_versions(
        components=(POLICY_PIN, SCHEMA_PIN, EVALUATOR_PIN, PROMPT_PIN)
    )

    assert baseline.pins_sha256() == reordered.pins_sha256()
    assert baseline.diff(reordered) == ()
