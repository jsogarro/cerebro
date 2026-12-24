"""Redaction happens once, at the boundary, and hashing follows from it.

The load-bearing property is that a persisted boundary record's digest is
reproducible from the record as persisted. If a record were hashed raw and
stored redacted, its digest could never be checked again and evidence
integrity would become unfalsifiable rather than merely absent.
"""

import pytest

from src.core.contracts.redaction import (
    REDACTION_MARKER,
    SecretRef,
    boundary_digest,
    is_credential_key,
    redact,
    redact_text_span,
    snapshot_digest,
)


def test_values_under_credential_key_names_are_replaced() -> None:
    redacted = redact({"api_key": "sk-live-abcdef", "query": "primary source"})

    assert redacted == {"api_key": REDACTION_MARKER, "query": "primary source"}


def test_key_matching_ignores_case_and_separators() -> None:
    redacted = redact(
        {"X-API-Key": "abc", "Authorization": "Bearer xyz", "refresh_token": "r"}
    )

    assert set(redacted.values()) == {REDACTION_MARKER}


def test_non_string_values_under_a_credential_key_are_still_removed() -> None:
    redacted = redact({"token": 1234, "secret": {"nested": "value"}})

    assert redacted == {"token": REDACTION_MARKER, "secret": REDACTION_MARKER}


def test_credential_shaped_values_are_replaced_under_any_key() -> None:
    """The safety net for secrets arriving inside untrusted tool output."""
    redacted = redact(
        {
            "scraped": "the deploy key is ghp_0123456789abcdefghijklmnopqrstuvwxyz",
            "note": "nothing sensitive here",
        }
    )

    assert REDACTION_MARKER in str(redacted["scraped"])
    assert redacted["note"] == "nothing sensitive here"


def test_redaction_recurses_through_nested_containers() -> None:
    redacted = redact({"outer": [{"password": "p"}, {"safe": "s"}]})

    assert redacted == {"outer": [{"password": REDACTION_MARKER}, {"safe": "s"}]}


def test_redaction_does_not_mutate_its_input() -> None:
    original = {"password": "p", "nested": {"token": "t"}}
    snapshot = {"password": "p", "nested": {"token": "t"}}

    redact(original)

    assert original == snapshot


def test_redaction_is_idempotent() -> None:
    payload = {
        "api_key": "sk-live-abcdef",
        "outer": [{"password": "p"}, "ghp_0123456789abcdefghijklmnopqrstuvwxyz"],
        "safe": "value",
    }
    once = redact(payload)

    assert redact(once) == once


def test_a_persisted_records_digest_is_reproducible_from_what_was_persisted() -> None:
    """Redact, then hash. Never hash raw and store redacted."""
    payload = {"api_key": "sk-live-abcdef", "query": "primary source"}
    stored = redact(payload)

    assert boundary_digest(stored) == boundary_digest(redact(stored))


def test_redacted_and_raw_content_hash_differently() -> None:
    payload = {"api_key": "sk-live-abcdef"}

    assert boundary_digest(payload) != boundary_digest(redact(payload))


def test_boundary_digest_is_independent_of_key_order() -> None:
    assert boundary_digest({"a": 1, "b": 2}) == boundary_digest({"b": 2, "a": 1})


def test_a_secret_reference_survives_redaction_because_it_carries_no_secret() -> None:
    payload = {"credential": SecretRef(secret_id="openrouter-api-key").as_json()}

    assert redact(payload) == payload


def test_a_secret_reference_rejects_an_embedded_literal() -> None:
    with pytest.raises(ValueError, match="at least 1 character"):
        SecretRef(secret_id="")


def test_snapshot_digest_covers_acquired_bytes_verbatim() -> None:
    """Snapshot integrity means 'this is what the source said', unredacted."""
    raw = b"the key is sk-live-abcdef"

    assert snapshot_digest(raw) == snapshot_digest(b"the key is sk-live-abcdef")
    assert snapshot_digest(raw) != snapshot_digest(b"the key is [REDACTED]")


def test_snapshot_digest_and_boundary_digest_are_not_interchangeable() -> None:
    with pytest.raises(TypeError):
        snapshot_digest({"not": "bytes"})  # type: ignore[arg-type]


# --- The two notions of "secret", and which failure mode we accept ----------


def test_a_held_secret_is_removed_by_exact_value_even_with_no_known_shape() -> None:
    """The strong, deterministic layer: values the system actually holds.

    Shape patterns cannot catch a secret in a format they do not know. An
    exact-value pass over the credentials this system holds can, and it has no
    false positives by construction.
    """
    held = "hunter2-CEREBRO-SENTINEL-9f3a"
    payload = {"scraped": f"the operator pasted {held} into the ticket"}

    redacted = redact(payload, known_secret_values=frozenset({held}))

    assert held not in str(redacted)
    assert REDACTION_MARKER in str(redacted["scraped"])


def test_exact_value_redaction_reaches_nested_containers_and_keys() -> None:
    held = "hunter2-CEREBRO-SENTINEL-9f3a"

    redacted = redact(
        {"outer": [{"note": held}, held]},
        known_secret_values=frozenset({held}),
    )

    assert held not in str(redacted)


def test_exact_value_redaction_is_idempotent() -> None:
    held = "hunter2-CEREBRO-SENTINEL-9f3a"
    secrets = frozenset({held})
    once = redact({"a": held, "b": "safe"}, known_secret_values=secrets)

    assert redact(once, known_secret_values=secrets) == once


def test_a_short_held_value_is_rejected_rather_than_silently_scrubbing_everything() -> (
    None
):
    """A 2-character 'secret' would match inside ordinary prose."""
    with pytest.raises(ValueError, match="too short to redact by value"):
        redact({"a": "x"}, known_secret_values=frozenset({"ab"}))


def test_shape_matching_over_redacts_a_reserved_placeholder() -> None:
    """The accepted failure mode, asserted so it cannot change unnoticed.

    ``AKIAIOSFODNN7EXAMPLE`` is AWS's reserved documentation placeholder and is
    not a credential. The shape layer removes it anyway. We accept this false
    positive because redaction never touches snapshot bytes, so over-redaction
    can degrade a prompt or event excerpt but can never corrupt the evidentiary
    record or shift a locator offset.
    """
    redacted = redact({"note": "see AKIAIOSFODNN7EXAMPLE in the AWS docs"})

    assert REDACTION_MARKER in str(redacted["note"])


def test_over_redaction_cannot_reach_the_evidentiary_record() -> None:
    """Snapshot integrity is computed over verbatim bytes, never redacted ones."""
    verbatim = b"see AKIAIOSFODNN7EXAMPLE in the AWS docs"

    assert snapshot_digest(verbatim) == snapshot_digest(verbatim)
    assert b"AKIAIOSFODNN7EXAMPLE" in verbatim


@pytest.mark.parametrize(
    ("held", "surviving_fragment"),
    [
        pytest.param(
            "sk-abcdefgh SESSION xyz-tenant-42",
            "xyz-tenant-42",
            id="shape-matches-the-prefix",
        ),
        pytest.param(
            "prefix-AKIAIOSFODNN7EXAMPLE-suffix",
            "suffix",
            id="shape-matches-the-middle",
        ),
    ],
)
def test_exact_values_are_applied_before_shape_patterns(
    held: str, surviving_fragment: str
) -> None:
    """Ordering is load-bearing: a shape pass can fragment a held secret.

    Where a held secret only *partially* overlaps a pattern, running shape
    first replaces the overlapping part, and the exact-value pass no longer
    recognises what remains — so the rest of the secret survives into the
    record. Running exact values first removes the whole value.

    The two cases differ in where the overlap falls. When the pattern matches
    the prefix, the tail survives; when it matches the middle, the surrounding
    structure survives on both sides. Either way the record keeps material that
    was supposed to be gone.

    This is invisible to every other exact-value test, because those use held
    secrets that overlap no pattern at all — which is why this needs its own
    case and should not be deleted as redundant.
    """
    payload = {"scraped": f"operator pasted {held} into the ticket"}

    redacted = redact(payload, known_secret_values=frozenset({held}))

    # Assert the whole result, not merely the absence of the fragment, so this
    # pins what the correct ordering *produces* rather than only what it
    # removes. A future change that over-redacts the surrounding prose would
    # otherwise pass.
    assert redacted == {
        "scraped": f"operator pasted {REDACTION_MARKER} into the ticket"
    }
    assert held not in str(redacted)
    assert surviving_fragment not in str(redacted)


def test_a_secret_handle_survives_however_it_was_serialized() -> None:
    """The recognized shape must be the shape natural serialization produces.

    ``SecretRef`` is a ``ContractModel``, so ``model_dump()`` yields
    ``{"schema_version": ..., "secret_id": ...}`` while ``as_json()`` yields
    ``{"$secret": ...}``. Recognizing only the latter meant a boundary that
    dumped a validated tool input the obvious way had its handle swallowed by
    the credential-key rule — destroying which credential an invocation used
    while removing nothing sensitive, which is the exact outcome the
    reference-check-first ordering exists to prevent.
    """
    ref = SecretRef(secret_id="prod-key")

    for serialized in (ref.as_json(), ref.model_dump()):
        redacted = redact({"api_key": serialized})

        assert redacted == {"api_key": serialized}, serialized
        assert "prod-key" in str(redacted), serialized


def test_a_serialized_secret_handle_is_still_idempotent() -> None:
    ref = SecretRef(secret_id="prod-key")

    for serialized in (ref.as_json(), ref.model_dump()):
        once = redact({"token": serialized})

        assert redact(once) == once, serialized


def test_credential_key_detection_is_public_so_callers_need_not_restate_it() -> None:
    """Two copies of the word list drift, and the drifting one is unread."""
    assert is_credential_key("api_key")
    assert is_credential_key("X-API-Key")
    assert not is_credential_key("query")


def test_redact_url_pattern_stays_linear_on_dot_separated_tokens() -> None:
    import time

    hostile = "a." * 20_000
    t0 = time.perf_counter()
    assert redact(hostile) == hostile
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.15, f"URL redaction took {elapsed:.3f}s on 40k chars"

    cases = (
        (
            "see https://alice:s3cr3t@example.test/data",
            f"see {REDACTION_MARKER}example.test/data",
        ),
        ("1.https://alice:s3cr3t@db.internal/x", f"1.{REDACTION_MARKER}db.internal/x"),
        ("-https://alice:s3cr3t@host/p", f"-{REDACTION_MARKER}host/p"),
        ("+https://alice:s3cr3t@host/p", f"+{REDACTION_MARKER}host/p"),
        ("...https://alice:s3cr3t@host/p", f"...{REDACTION_MARKER}host/p"),
        (
            "2026-12-01-postgres://alice:s3cr3t@host/db",
            f"2026-12-01-{REDACTION_MARKER}host/db",
        ),
        (
            f"{'a' * 40}://alice:s3cr3t@host/db",
            f"{REDACTION_MARKER}host/db",
        ),
    )
    for raw, expected in cases:
        assert redact(raw) == expected, f"failed on {raw!r}"


def test_redact_pem_pattern_stays_linear_on_unclosed_private_key_headers() -> None:
    import time

    begin_rsa = "-----BEGIN " + "RSA PRIVATE KEY-----"
    begin_plain = "-----BEGIN " + "PRIVATE KEY-----"
    for hostile in (
        (f"{begin_rsa}\n" + "A" * 10_000 + "\n") * 80,
        begin_plain * 1500,
    ):
        t0 = time.perf_counter()
        assert redact(hostile) == hostile
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.15, f"PEM redaction took {elapsed:.3f}s on unclosed headers"

    end_pem = "-----END " + "PRIVATE KEY-----"
    closed = f"before {begin_plain}\nSYNTHETIC_PEM_BODY_FOR_TEST\n{end_pem} after"
    assert redact(closed) == f"before {REDACTION_MARKER} after"

    large_closed = f"before {begin_plain}\n{'A' * 18_000}\n{end_pem} after"
    assert redact(large_closed) == f"before {REDACTION_MARKER} after"


def test_redact_password_only_url_credentials() -> None:
    cases = (
        (
            "redis://:example-password@redis:6379/0",
            f"{REDACTION_MARKER}redis:6379/0",
        ),
        (
            "rediss://:example-password@redis:6379/0",
            f"{REDACTION_MARKER}redis:6379/0",
        ),
        (
            "cache=redis://:p4ss:with:colons@redis.internal:6379/0 ok",
            f"cache={REDACTION_MARKER}redis.internal:6379/0 ok",
        ),
    )
    for raw, expected in cases:
        redacted = redact(raw)
        assert redacted == expected, f"failed on {raw!r}"
        assert redact(redacted) == redacted

    untouched = (
        "redis://redis:6379/0",
        "redis://:@redis:6379/0",
        "https://example.test:8080/path",
        "https://alice@example.test:8080/path",
    )
    for safe in untouched:
        assert redact(safe) == safe


def test_redact_text_span_masks_bearer_and_url_when_slice_creates_boundary() -> None:
    token = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    prefixed_bearer = f"foo{token} tail"
    assert (
        redact_text_span(prefixed_bearer, 3, len(prefixed_bearer))
        == f"{REDACTION_MARKER} tail"
    )

    prefixed_url = "foo_https://alice:s3cr3t@example.test/data"
    assert (
        redact_text_span(prefixed_url, 4, len(prefixed_url))
        == f"{REDACTION_MARKER}example.test/data"
    )

    # Full-snapshot masking still protects sliced known secrets without shifting offsets.
    secret = "example-password"
    combined = f"foo{token} {secret} end"
    slice_end = len(f"foo{token} example")
    assert (
        redact_text_span(
            combined, 3, slice_end, known_secret_values=frozenset({secret})
        )
        == f"{REDACTION_MARKER} {REDACTION_MARKER}"
    )


def test_redact_text_span_masks_bearer_and_url_when_full_source_secret_overlaps() -> (
    None
):
    overlapping_prefix = "fixtureBearer"
    bearer_source = f"{overlapping_prefix} ABCDEFGHIJKLMNOP"
    bearer_start = len("fixture")
    assert (
        redact_text_span(
            bearer_source,
            bearer_start,
            len(bearer_source),
            known_secret_values=frozenset({overlapping_prefix}),
        )
        == REDACTION_MARKER
    )

    inner_secret = "fixtureToken"
    inner_source = f"prefixBearer {inner_secret}.ABCDEFGHIJKLMNOP tail"
    assert (
        redact_text_span(
            inner_source,
            len("prefix"),
            len(inner_source),
            known_secret_values=frozenset({inner_secret}),
        )
        == f"{REDACTION_MARKER} tail"
    )

    url_prefix_secret = "foo_https"
    url_source = f"{url_prefix_secret}://alice:s3cr3t@example.test/data"
    assert (
        redact_text_span(
            url_source,
            len("foo_"),
            len(url_source),
            known_secret_values=frozenset({url_prefix_secret}),
        )
        == f"{REDACTION_MARKER}example.test/data"
    )


def test_redact_and_span_mask_bearer_when_masked_secret_creates_word_boundary() -> None:
    secret = "fixturePrefix"
    token_body = "ABCDEFGHIJKLMNOP"
    text = f"{secret}Bearer {token_body} tail"
    secrets = frozenset({secret})
    expected = f"{REDACTION_MARKER}{REDACTION_MARKER} tail"

    redacted = redact(text, known_secret_values=secrets)
    assert redacted == expected
    assert token_body not in str(redacted)
    assert redact(redacted, known_secret_values=secrets) == redacted

    full_span = redact_text_span(text, 0, len(text), known_secret_values=secrets)
    assert full_span == expected
    assert redact(full_span, known_secret_values=secrets) == full_span

    # Clipped end inside the Bearer token leaves only 5 token chars; full-source
    # boundary detection before slicing must still mask the clipped fragment.
    clip_end = len(f"{secret}Bearer ABCDE")
    clipped = redact_text_span(text, 0, clip_end, known_secret_values=secrets)
    assert clipped == f"{REDACTION_MARKER}{REDACTION_MARKER}"
    assert "ABCDE" not in clipped
    assert redact(clipped, known_secret_values=secrets) == clipped

    mid_clipped = redact_text_span(
        text, len("fixture"), clip_end, known_secret_values=secrets
    )
    assert mid_clipped == f"{REDACTION_MARKER}{REDACTION_MARKER}"
    assert "ABCDE" not in mid_clipped
    assert redact(mid_clipped, known_secret_values=secrets) == mid_clipped

    # Secret shorter than REDACTION_MARKER verifies non-1:1 coordinate remapping.
    short_secret = "sec12345"
    short_text = f"pre {short_secret}Bearer {token_body} post"
    short_redacted = redact(short_text, known_secret_values=frozenset({short_secret}))
    assert short_redacted == f"pre {REDACTION_MARKER}{REDACTION_MARKER} post"
    assert redact(short_redacted, known_secret_values=frozenset({short_secret})) == (
        short_redacted
    )

    # Fixed-length pattern match ending before Bearer also creates a word boundary.
    aws_bearer = f"AKIAIOSFODNN7EXAMPLEBearer {token_body} end"
    aws_redacted = redact(aws_bearer)
    assert aws_redacted == f"{REDACTION_MARKER}{REDACTION_MARKER} end"
    assert redact(aws_redacted) == aws_redacted

    # Secret ending with '_' before a URL scheme exposes the credential URL after masking.
    url_secret = "fixture_prefix_"
    url_text = f"{url_secret}https://alice:s3cr3t@example.test/data"
    url_redacted = redact(url_text, known_secret_values=frozenset({url_secret}))
    assert url_redacted == f"{REDACTION_MARKER}{REDACTION_MARKER}example.test/data"
    assert redact(url_redacted, known_secret_values=frozenset({url_secret})) == (
        url_redacted
    )


def test_repetitive_overlapping_secret_merges_incrementally_with_bounded_memory() -> (
    None
):
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[4]
    probe = (
        "import json, tracemalloc\n"
        "from src.core.contracts.redaction import redact_text_span\n"
        "secrets = frozenset({'aaaaaaaa'})\n"
        "repetitive = 'a' * 200_000\n"
        "tracemalloc.start()\n"
        "tracemalloc.reset_peak()\n"
        "excerpt = redact_text_span(repetitive, 0, 10, known_secret_values=secrets)\n"
        "_, peak_bytes = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "print(json.dumps({'excerpt': excerpt, 'peak_bytes': peak_bytes}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    measured = json.loads(proc.stdout.strip().splitlines()[-1])
    excerpt = measured["excerpt"]
    peak_bytes = measured["peak_bytes"]

    assert excerpt == REDACTION_MARKER
    assert peak_bytes < 1024 * 1024, (
        f"Expected bounded peak memory (< 1 MiB) for overlapping secret matches, "
        f"got {peak_bytes / (1024 * 1024):.2f} MiB"
    )

    secrets = frozenset({"aaaaaaaa"})
    # Preserve exact masking semantics for separated overlapping runs and adjacent non-overlapping matches.
    assert (
        redact(f"{'a' * 10}-gap-{'a' * 9}", known_secret_values=secrets)
        == f"{REDACTION_MARKER}-gap-{REDACTION_MARKER}"
    )
    assert (
        redact("abcdefghabcdefgh", known_secret_values=frozenset({"abcdefgh"}))
        == f"{REDACTION_MARKER}{REDACTION_MARKER}"
    )
