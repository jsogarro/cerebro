"""One canonicalizer backs the snapshot hash and the pins digest."""

from src.core.contracts.pinning import PinnedVersions
from src.repositories import hash_configuration

_LITERAL = "94a786c3662bc7beeb598efa7d8cb58d7bea25d6c275ea9785a0230ff1f8c2ba"
# Digest of _UNICODE_VALUE recorded by running origin/main's hash_configuration.
_UNICODE_VALUE = {"b": 1, "a": [1, 2], "ü": {"y": None, "x": 1.5}}
_UNICODE_LITERAL = "c66e6398abb38934540bf36773c48a80a3a69407e559b6a4aa30a8bef5337bfa"


def test_hash_configuration_digest_is_unchanged() -> None:
    assert hash_configuration({"b": 1, "a": [1, 2]}) == _LITERAL


def test_canonical_sha256_matches_hash_configuration() -> None:
    from src.core.contracts.base import canonical_sha256

    assert canonical_sha256(_UNICODE_VALUE) == hash_configuration(_UNICODE_VALUE)
    assert canonical_sha256({"b": 1, "a": [1, 2]}) == _LITERAL


def test_unicode_snapshot_digests_match_the_pre_refactor_literal() -> None:
    from src.core.contracts.base import canonical_sha256

    assert hash_configuration(_UNICODE_VALUE) == _UNICODE_LITERAL
    assert canonical_sha256(_UNICODE_VALUE) == _UNICODE_LITERAL


def test_snapshot_content_sha256_differs_between_identical_pins() -> None:
    """D2: the snapshot hash covers the run id; the pins digest does not."""
    pins = PinnedVersions(
        workflow_definition_id="research",
        workflow_definition_version="1",
        routing_policy_id="default",
        routing_policy_version="1",
        event_envelope_version="1.0",
    )
    dumped = pins.model_dump(mode="json")
    first = {"run": {"run_id": "run-1"}, "pinned_versions": dumped}
    second = {"run": {"run_id": "run-2"}, "pinned_versions": dumped}

    assert hash_configuration(first) != hash_configuration(second)
    assert (
        PinnedVersions.model_validate(first["pinned_versions"]).pins_sha256()
        == PinnedVersions.model_validate(second["pinned_versions"]).pins_sha256()
    )
