"""Resolution of the frozen locator grammar against snapshot bytes.

Packet 4A froze the grammar and left resolution unimplemented, so "stable" was
a property of the spelling rather than a demonstrated round trip. These tests
are the demonstration for the pure half: given a locator string and the bytes
it was minted against, exactly one byte range comes back, every time.

The cases that matter most are the refusals. A locator whose span runs past
the end of the snapshot must **raise**, because Python slicing would silently
return a shorter excerpt — and an evidence pointer that quietly resolves to
less than it claims is worse than one that fails, since nothing downstream can
tell the difference.
"""

import pytest

from src.core.acquisition.resolution import (
    UnresolvableLocatorError,
    locate,
    resolve,
    resolve_redacted_excerpt,
)
from src.core.contracts.locators import InvalidLocatorError
from src.core.contracts.redaction import REDACTION_MARKER, redact

SNAPSHOT = b"alpha\nbeta\ngamma\n"


class TestByteSpans:
    def test_a_byte_span_returns_exactly_its_range(self) -> None:
        assert resolve("bytes:0-5", SNAPSHOT) == b"alpha"

    def test_a_byte_span_is_half_open(self) -> None:
        assert resolve("bytes:6-10", SNAPSHOT) == b"beta"

    def test_a_span_reaching_the_final_byte_resolves(self) -> None:
        assert resolve("bytes:11-16", SNAPSHOT) == b"gamma"

    def test_a_span_past_the_end_is_refused_rather_than_truncated(self) -> None:
        # Python would return b"gamma\n" here. Silently resolving to fewer
        # bytes than the locator claims is the failure this refusal exists for.
        with pytest.raises(UnresolvableLocatorError, match="beyond"):
            resolve("bytes:11-99", SNAPSHOT)

    def test_a_span_starting_past_the_end_is_refused(self) -> None:
        with pytest.raises(UnresolvableLocatorError, match="beyond"):
            resolve("bytes:20-30", SNAPSHOT)

    def test_resolution_is_pure_over_the_bytes_it_is_given(self) -> None:
        # The resolver must consume its bytes argument rather than any cached
        # or stored copy: the same locator over different bytes differs.
        assert resolve("bytes:0-5", SNAPSHOT) != resolve("bytes:0-5", b"omega\n")


class TestCharacterSpans:
    def test_character_offsets_count_code_points_not_bytes(self) -> None:
        snapshot = "héllo wörld".encode()

        assert resolve("char:0-5", snapshot) == "héllo".encode()

    def test_a_character_span_past_the_end_is_refused(self) -> None:
        with pytest.raises(UnresolvableLocatorError, match="beyond"):
            resolve("char:0-99", "héllo".encode())

    def test_a_snapshot_that_is_not_text_refuses_a_character_span(self) -> None:
        with pytest.raises(UnresolvableLocatorError, match="not valid UTF-8"):
            resolve("char:0-2", b"\xff\xfe\x00")

    def test_byte_and_character_spans_disagree_on_multibyte_content(self) -> None:
        # The two schemes are not interchangeable, which is why the grammar
        # makes a locator name which one it means.
        snapshot = "héllo".encode()

        assert resolve("bytes:0-2", snapshot) != resolve("char:0-2", snapshot)


class TestLineSpans:
    def test_line_offsets_are_one_based(self) -> None:
        assert resolve("line:1-2", SNAPSHOT) == b"alpha\n"

    def test_a_line_span_is_half_open_and_includes_terminators(self) -> None:
        assert resolve("line:1-3", SNAPSHOT) == b"alpha\nbeta\n"

    def test_a_final_line_without_a_terminator_resolves_to_what_is_there(
        self,
    ) -> None:
        assert resolve("line:2-3", b"alpha\nbeta") == b"beta"

    def test_carriage_returns_are_content_not_delimiters(self) -> None:
        # Only LF delimits. A CRLF file's lines therefore end in CRLF, which is
        # verbatim: the resolver never normalizes what the source actually said.
        assert resolve("line:1-2", b"alpha\r\nbeta\r\n") == b"alpha\r\n"

    def test_a_line_span_past_the_end_is_refused(self) -> None:
        with pytest.raises(UnresolvableLocatorError, match="beyond"):
            resolve("line:1-99", SNAPSHOT)

    def test_an_empty_snapshot_has_no_first_line_to_resolve(self) -> None:
        # An empty snapshot has zero lines, not one empty one. Resolving here
        # would return b"" — a citation that reads as a successful quotation of
        # nothing at all.
        with pytest.raises(UnresolvableLocatorError, match="beyond"):
            resolve("line:1-2", b"")

    def test_an_empty_snapshot_has_no_bytes_to_resolve(self) -> None:
        with pytest.raises(UnresolvableLocatorError, match="beyond"):
            resolve("bytes:0-1", b"")


class TestAnnotationsAndGrammar:
    def test_annotations_do_not_change_what_resolves(self) -> None:
        # Annotations are explicitly non-authoritative; the canonical span is
        # the whole authority, so adding one cannot move the result.
        assert resolve("bytes:0-5|css:h1", SNAPSHOT) == resolve("bytes:0-5", SNAPSHOT)

    def test_a_malformed_locator_is_rejected_by_the_frozen_grammar(self) -> None:
        with pytest.raises(InvalidLocatorError):
            resolve("bytes:5-5", SNAPSHOT)

    def test_an_annotation_first_is_rejected(self) -> None:
        with pytest.raises(InvalidLocatorError):
            resolve("css:h1|bytes:0-5", SNAPSHOT)


class TestLocate:
    def test_locate_produces_a_locator_that_resolves_to_the_named_span(self) -> None:
        locator = locate("bytes", 6, 10)

        assert locator == "bytes:6-10"
        assert resolve(locator, SNAPSHOT) == b"beta"

    def test_locate_carries_annotations_after_the_canonical_span(self) -> None:
        assert locate("char", 0, 5, annotations=("heading:intro",)) == (
            "char:0-5|heading:intro"
        )

    def test_locate_refuses_a_span_the_grammar_would_reject(self) -> None:
        with pytest.raises(InvalidLocatorError):
            locate("line", 0, 4)

    def test_locate_refuses_an_annotation_scheme_the_grammar_does_not_know(
        self,
    ) -> None:
        with pytest.raises(InvalidLocatorError):
            locate("bytes", 0, 4, annotations=("selector:h1",))


class TestResolveRedactedExcerpt:
    def test_masks_partial_secret_with_multibyte_utf8_prefix(self) -> None:
        secret = "example-password"
        raw = f"café {secret} tail".encode()
        secrets = frozenset({secret})
        # "café " is 6 UTF-8 bytes; secret starts at byte 6 and char 5.
        assert (
            resolve_redacted_excerpt("bytes:0-15", raw, known_secret_values=secrets)
            == f"café {REDACTION_MARKER}"
        )
        assert (
            resolve_redacted_excerpt("bytes:14-27", raw, known_secret_values=secrets)
            == f"{REDACTION_MARKER} tail"
        )
        assert (
            resolve_redacted_excerpt("char:0-12", raw, known_secret_values=secrets)
            == f"café {REDACTION_MARKER}"
        )
        assert (
            resolve_redacted_excerpt("bytes:0-6", raw, known_secret_values=secrets)
            == "café "
        )

    def test_masks_partial_secret_inside_binary_snapshot(self) -> None:
        secret = "example-password"
        raw = b"\xff\xfe" + secret.encode("utf-8") + b"\xff"
        secrets = frozenset({secret})
        assert (
            resolve_redacted_excerpt("bytes:2-11", raw, known_secret_values=secrets)
            == REDACTION_MARKER
        )
        assert (
            resolve_redacted_excerpt("bytes:0-11", raw, known_secret_values=secrets)
            == f"\ufffd\ufffd{REDACTION_MARKER}"
        )

    def test_masks_boundary_created_bearer_and_url_without_shifting_coordinates(
        self,
    ) -> None:
        token = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
        raw = f"foo{token} tail".encode()
        # No full-snapshot span matches "fooBearer ...", yet slicing at offset 3
        # exposes a word boundary before Bearer.
        assert (
            resolve_redacted_excerpt(f"char:3-{len(raw)}", raw)
            == f"{REDACTION_MARKER} tail"
        )
        assert (
            resolve_redacted_excerpt(f"bytes:3-{len(raw)}", raw)
            == f"{REDACTION_MARKER} tail"
        )
        # Coordinates are still anchored to verbatim bytes (offset 0..3 is "foo").
        assert resolve_redacted_excerpt("bytes:0-3", raw) == "foo"

        # Path where full snapshot DOES have another secret elsewhere (char_spans non-empty,
        # byte_spans empty) AND where another secret intersects (byte_spans non-empty).
        other_secret = "other-known-secret"
        with_other = f"{other_secret}\nfoo{token} {other_secret}".encode()
        start_bearer = len(f"{other_secret}\nfoo".encode())
        end_before_second = start_bearer + len(token.encode())
        assert (
            resolve_redacted_excerpt(
                f"bytes:{start_bearer}-{end_before_second}",
                with_other,
                known_secret_values=frozenset({other_secret}),
            )
            == REDACTION_MARKER
        )
        assert (
            resolve_redacted_excerpt(
                f"bytes:{start_bearer}-{len(with_other)}",
                with_other,
                known_secret_values=frozenset({other_secret}),
            )
            == f"{REDACTION_MARKER} {REDACTION_MARKER}"
        )

        # Splitting a multibyte UTF-8 letter right before Bearer produces U+FFFD (\W),
        # creating a word boundary that did not exist in the full snapshot.
        multibyte_raw = f"café{token}".encode()
        assert (
            resolve_redacted_excerpt(f"bytes:4-{len(multibyte_raw)}", multibyte_raw)
            == f"\ufffd{REDACTION_MARKER}"
        )

        # Credential URL preceded by '_' gains a scheme boundary once sliced.
        url_raw = b"foo_https://alice:s3cr3t@example.test/data"
        assert (
            resolve_redacted_excerpt(f"bytes:4-{len(url_raw)}", url_raw)
            == f"{REDACTION_MARKER}example.test/data"
        )

    def test_masks_bearer_credential_when_full_source_secret_overlaps_for_char_and_byte_locators(
        self,
    ) -> None:
        secret = "fixtureBearer"
        raw = f"{secret} ABCDEFGHIJKLMNOP".encode()
        start = len("fixture")
        secrets = frozenset({secret})

        for locator in (f"char:{start}-{len(raw)}", f"bytes:{start}-{len(raw)}"):
            assert (
                resolve_redacted_excerpt(locator, raw, known_secret_values=secrets)
                == REDACTION_MARKER
            )

        multibyte_text = f"café {secret} ABCDEFGHIJKLMNOP tail"
        multibyte_raw = multibyte_text.encode()
        char_start = len("café fixture")
        byte_start = len("café fixture".encode())
        assert (
            resolve_redacted_excerpt(
                f"char:{char_start}-{len(multibyte_text)}",
                multibyte_raw,
                known_secret_values=secrets,
            )
            == f"{REDACTION_MARKER} tail"
        )
        assert (
            resolve_redacted_excerpt(
                f"bytes:{byte_start}-{len(multibyte_raw)}",
                multibyte_raw,
                known_secret_values=secrets,
            )
            == f"{REDACTION_MARKER} tail"
        )

        inner_secret = "fixtureToken"
        inner_raw = f"prefixBearer {inner_secret}.ABCDEFGHIJKLMNOP".encode()
        inner_start = len("prefix")
        for locator in (
            f"char:{inner_start}-{len(inner_raw)}",
            f"bytes:{inner_start}-{len(inner_raw)}",
        ):
            assert (
                resolve_redacted_excerpt(
                    locator, inner_raw, known_secret_values=frozenset({inner_secret})
                )
                == REDACTION_MARKER
            )

        split_secret = "caféBearer"
        split_raw = f"{split_secret} ABCDEFGHIJKLMNOP".encode()
        assert (
            resolve_redacted_excerpt(
                f"bytes:4-{len(split_raw)}",
                split_raw,
                known_secret_values=frozenset({split_secret}),
            )
            == REDACTION_MARKER
        )

        multiline_secret = "foo\nBearer"
        multiline_raw = f"{multiline_secret} ABCDEFGHIJKLMNOP\n".encode()
        assert (
            resolve_redacted_excerpt(
                "line:2-3",
                multiline_raw,
                known_secret_values=frozenset({multiline_secret}),
            )
            == f"{REDACTION_MARKER}\n"
        )

    def test_masks_bearer_after_configured_secret_across_full_clipped_and_capped_locators(
        self,
    ) -> None:
        secret = "fixturePrefix"
        token_body = "ABCDEFGHIJKLMNOP"
        secrets = frozenset({secret})
        line1 = f"café {secret}Bearer {token_body} tail\n"
        line2 = f"next {secret}Bearer {token_body}\n"
        text = line1 + line2
        raw = text.encode("utf-8")

        expected_full = (
            f"café {REDACTION_MARKER}{REDACTION_MARKER} tail\n"
            f"next {REDACTION_MARKER}{REDACTION_MARKER}\n"
        )
        for locator in (f"char:0-{len(text)}", f"bytes:0-{len(raw)}", "line:1-3"):
            resolved = resolve_redacted_excerpt(
                locator, raw, known_secret_values=secrets
            )
            assert resolved == expected_full, locator
            assert token_body not in resolved, locator
            assert redact(resolved, known_secret_values=secrets) == resolved, locator

        line1_resolved = resolve_redacted_excerpt(
            "line:1-2", raw, known_secret_values=secrets
        )
        assert line1_resolved == f"café {REDACTION_MARKER}{REDACTION_MARKER} tail\n"
        assert redact(line1_resolved, known_secret_values=secrets) == line1_resolved

        line2_resolved = resolve_redacted_excerpt(
            "line:2-3", raw, known_secret_values=secrets
        )
        assert line2_resolved == f"next {REDACTION_MARKER}{REDACTION_MARKER}\n"
        assert redact(line2_resolved, known_secret_values=secrets) == line2_resolved

        # Clipped char and byte locators cutting midway through the Bearer token.
        clipped_prefix = f"café {secret}Bearer ABCDE"
        char_clip = resolve_redacted_excerpt(
            f"char:0-{len(clipped_prefix)}", raw, known_secret_values=secrets
        )
        byte_clip = resolve_redacted_excerpt(
            f"bytes:0-{len(clipped_prefix.encode('utf-8'))}",
            raw,
            known_secret_values=secrets,
        )
        for resolved in (char_clip, byte_clip):
            assert resolved == f"café {REDACTION_MARKER}{REDACTION_MARKER}"
            assert "ABCDE" not in resolved
            assert redact(resolved, known_secret_values=secrets) == resolved

        # Clipped locators starting inside the secret and ending inside the Bearer token.
        mid_char_start = len("café fixture")
        mid_byte_start = len("café fixture".encode())
        mid_char = resolve_redacted_excerpt(
            f"char:{mid_char_start}-{len(clipped_prefix)}",
            raw,
            known_secret_values=secrets,
        )
        mid_byte = resolve_redacted_excerpt(
            f"bytes:{mid_byte_start}-{len(clipped_prefix.encode('utf-8'))}",
            raw,
            known_secret_values=secrets,
        )
        for resolved in (mid_char, mid_byte):
            assert resolved == f"{REDACTION_MARKER}{REDACTION_MARKER}"
            assert "ABCDE" not in resolved
            assert redact(resolved, known_secret_values=secrets) == resolved

        # Capped excerpt (mirrors evidence_service MAX_EXCERPT_CHARS truncation).
        cap = 64
        pad = "p" * (cap - len(REDACTION_MARKER) - 8)
        padded_text = f"{pad}{secret}Bearer {token_body} tail"
        padded_raw = padded_text.encode("utf-8")
        for locator in (
            f"char:0-{len(padded_text)}",
            f"bytes:0-{len(padded_raw)}",
            "line:1-2",
        ):
            capped = resolve_redacted_excerpt(
                locator, padded_raw, known_secret_values=secrets
            )[:cap]
            assert capped == f"{pad}{REDACTION_MARKER}{REDACTION_MARKER}"[:cap]
            assert "Bearer" not in capped
            assert token_body[:4] not in capped
            assert redact(capped, known_secret_values=secrets) == capped
