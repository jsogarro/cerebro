"""The redaction contract, and its interaction with content hashing.

**Where.** Redaction is a boundary responsibility, not a call-site one. Every
payload crossing the tool-execution boundary — a tool input, a tool output, an
event payload, an artifact body destined for a prompt — passes through
:func:`redact` in exactly one place. A call site that redacts is a call site
that can forget to; the boundary cannot be bypassed by adding a new tool.

**What — and which notion of "secret".** "Secret" means two different things,
and this contract answers to both, in three layers of decreasing strength. A
reviewer must be able to tell which failure mode each layer accepts, so each
is stated.

*Layer 1 — the boundary: :class:`SecretRef` indirection.* A credential appears
in a tool input as a **handle**, never as a literal. The boundary resolves the
handle to a value inside the tool adapter, downstream of everything that is
hashed, persisted, published, or placed in a prompt. Because the credential is
never in the payload, no classifier has to catch it. *Accepted failure mode:*
none from matching — this layer cannot mismatch. Its weakness is coverage: it
holds only where a tool adapter actually uses it, which the contract layer
cannot force.

*Layer 2 — exact value: ``known_secret_values``.* Values this system actually
holds, matched **exactly** as substrings. Deterministic, with **no false
positives** by construction, and it catches secrets in formats no pattern
knows. *Accepted failure mode:* **under-redaction** — it cannot remove a secret
the system never held in a known variable, such as a third party's key pasted
into a scraped page. Values shorter than
:data:`MIN_REDACTABLE_SECRET_LENGTH` are rejected rather than applied, because
substring-matching a short value would scrub unrelated content.

*Layer 3 — shape: credential key names and value patterns.* The safety net for
secrets arriving from **outside** — a scraped page containing an API key, a
tool echoing an Authorization header. *Accepted failure mode:*
**over-redaction**. This layer removes anything credential-*shaped*, including
content that is not a credential: AWS's reserved documentation placeholder
``AKIAIOSFODNN7EXAMPLE`` is scrubbed even though it is a published example. It
will also miss novel formats, so it under-redacts too.

**We deliberately accept layer 3's over-redaction**, and the reason is
structural rather than a judgement call: redaction never touches snapshot
bytes. A false positive can therefore degrade a prompt or an event excerpt, but
it can never corrupt the evidentiary record, change what a source is recorded
as having said, or shift a byte offset a locator depends on. The cost is
bounded to non-evidentiary surfaces; the cost of the opposite choice — a leaked
credential — is not bounded at all. The residual cost that *is* real: a
persisted ``ToolInvocation.output`` is stored in redacted form, so an
over-redacted tool result is lossy in the audit record. The unredacted source
of truth remains the snapshot artifact.

Per the Wave 4 non-goal, layers 2 and 3 are defenses, **not** an authorization
or security boundary. Layer 1 is the boundary.

**Hashing.** The two digest functions are deliberately not interchangeable,
because they answer different questions:

:func:`boundary_digest`
    Over the **redacted** canonical JSON of a boundary record. Everything
    persisted, published, or hashed at the boundary is the redacted form, so a
    stored record's digest is reproducible from the record as stored. Hashing
    raw and storing redacted would make the digest permanently uncheckable —
    worse than no digest, because it looks like integrity.

:func:`snapshot_digest`
    Over the **verbatim acquired bytes** of an immutable source snapshot,
    unredacted. Evidence integrity means "this is what the source said";
    scrubbing the snapshot would change that, and would shift every byte offset
    a locator depends on.

The rule that reconciles them: **redact after locate, never before.** A
locator resolves against unredacted snapshot bytes so its offsets stay stable;
redaction is applied to the extracted excerpt, on the way into a prompt, an
event, or a user-visible artifact. The snapshot store is therefore a
quarantined zone: unredacted at rest, redacted on every read that leaves it.
"""

import hashlib
import json
import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import JsonValue

from .base import ContentSha256, ContractId, ContractModel

REDACTION_MARKER: Final[str] = "[REDACTED]"
"""The single replacement token. Idempotence depends on it being recognizable."""

_CREDENTIAL_KEY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "accesstoken",
        "apikey",
        "auth",
        "authorization",
        "bearer",
        "clientsecret",
        "cookie",
        "credential",
        "credentials",
        "idtoken",
        "password",
        "passwd",
        "privatekey",
        "pwd",
        "refreshtoken",
        "secret",
        "secretkey",
        "sessionid",
        "setcookie",
        "signature",
        "token",
    }
)

_CREDENTIAL_VALUE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"xox[abposr]-[A-Za-z0-9-]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*"),
)

_PEM_BEGIN_RE: Final[re.Pattern[str]] = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
_PEM_END_RE: Final[re.Pattern[str]] = re.compile(r"-----END [A-Z ]*KEY-----")
_URL_SCHEME_CHARS: Final[frozenset[str]] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+.-"
)
_URL_CREDENTIAL_AUTHORITY_RE: Final[re.Pattern[str]] = re.compile(
    r"[^\s/:@]*+:[^\s/@]++@"
)

_KEY_SEPARATORS: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]")


class SecretRef(ContractModel):
    """A credential referenced by handle rather than by value.

    This is the only legal way a credential appears in a tool input. It is
    safe to serialize, hash, persist, and show to a reviewer, because it
    carries no secret material — only the identity of one.
    """

    secret_id: ContractId

    def as_json(self) -> dict[str, JsonValue]:
        """Return the serialized form embedded in a tool input payload."""

        return {"$secret": self.secret_id}


def _normalize_key(key: str) -> str:
    return _KEY_SEPARATORS.sub("", key.lower())


def is_credential_key(key: str) -> bool:
    """Return whether ``key`` names a field that carries credential material.

    Public because the boundary needs the same judgement at tool-registration
    time — to reject a spec that declares a credential parameter as a bare
    ``str`` instead of a :class:`SecretRef`. A second copy of the word list
    would drift, and the drifting copy is the one nobody reads.

    Used that way this is a lint that forces a structural fix at authoring
    time, not a runtime authorization check. Per the Wave 4 non-goal, a
    name-shaped heuristic must never be what decides whether a call is
    permitted.
    """

    normalized = _normalize_key(key)
    if normalized in _CREDENTIAL_KEY_NAMES:
        return True
    # "x-api-key" normalizes to "xapikey"; strip a leading vendor prefix.
    return normalized.startswith("x") and normalized[1:] in _CREDENTIAL_KEY_NAMES


MIN_REDACTABLE_SECRET_LENGTH: Final[int] = 8
"""Shortest held value that may be matched by substring.

A two-character "secret" occurs inside ordinary prose, and redacting by
substring on it would scrub the whole corpus. Anything shorter than this is a
configuration error and is rejected rather than applied.
"""


def _validate_known_secret_values(known_secret_values: frozenset[str]) -> None:
    short = sorted(
        secret
        for secret in known_secret_values
        if len(secret) < MIN_REDACTABLE_SECRET_LENGTH
    )
    if short:
        raise ValueError(
            f"{len(short)} known secret value(s) are too short to redact by "
            f"value; minimum is {MIN_REDACTABLE_SECRET_LENGTH} characters"
        )


def _pem_private_key_spans(text: str) -> list[tuple[int, int]]:
    if "PRIVATE KEY-----" not in text or "-----END " not in text:
        return []
    ends = list(_PEM_END_RE.finditer(text))
    if not ends:
        return []
    spans: list[tuple[int, int]] = []
    cursor = 0
    end_idx = 0
    for begin in _PEM_BEGIN_RE.finditer(text):
        if begin.start() < cursor:
            continue
        while end_idx < len(ends) and ends[end_idx].start() < begin.end():
            end_idx += 1
        if end_idx >= len(ends):
            break
        end = ends[end_idx]
        spans.append((begin.start(), end.end()))
        cursor = end.end()
        end_idx += 1
    return spans


def _url_credential_spans(text: str) -> list[tuple[int, int]]:
    if "://" not in text:
        return []
    spans: list[tuple[int, int]] = []
    cursor = 0
    pos = 0
    while (sep := text.find("://", pos)) != -1:
        creds = _URL_CREDENTIAL_AUTHORITY_RE.match(text, sep + 3)
        if creds is None:
            pos = sep + 3
            continue
        walk = sep
        scheme_start = -1
        while walk > cursor and text[walk - 1] in _URL_SCHEME_CHARS:
            walk -= 1
            ch = text[walk]
            if (
                ch.isascii()
                and ch.isalpha()
                and (
                    walk == 0 or not (text[walk - 1].isalnum() or text[walk - 1] == "_")
                )
            ):
                scheme_start = walk
        if scheme_start == -1:
            pos = sep + 3
            continue
        spans.append((scheme_start, creds.end()))
        cursor = creds.end()
        pos = cursor
    return spans


def merge_sensitive_spans(
    spans: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return sorted, non-overlapping spans merged from ``spans``."""
    if len(spans) <= 1:
        return list(spans)
    ordered = sorted(spans)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start < prev_end:
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def _find_raw_sensitive_spans(
    text: str, known_secret_values: frozenset[str]
) -> list[tuple[int, int]]:
    if text == REDACTION_MARKER:
        return []
    spans: list[tuple[int, int]] = []
    for secret in known_secret_values:
        length = len(secret)
        step = next(
            (i for i in range(1, length) if secret.startswith(secret[i:])),
            length,
        )
        pos = 0
        run_start = -1
        run_end = -1
        while (idx := text.find(secret, pos)) != -1:
            match_end = idx + length
            if run_end == -1:
                run_start = idx
                run_end = match_end
            elif idx < run_end:
                run_end = match_end
            else:
                spans.append((run_start, run_end))
                run_start = idx
                run_end = match_end
            pos = idx + step
        if run_end != -1:
            spans.append((run_start, run_end))
    for pattern in _CREDENTIAL_VALUE_PATTERNS:
        spans.extend((match.start(), match.end()) for match in pattern.finditer(text))
    spans.extend(_pem_private_key_spans(text))
    spans.extend(_url_credential_spans(text))
    return merge_sensitive_spans(spans)


def _build_masked_text_with_map(
    text: str, spans: Sequence[tuple[int, int]]
) -> tuple[str, list[tuple[int, int, int, int, bool]], list[int]]:
    marker_len = len(REDACTION_MARKER)
    parts: list[str] = []
    segments: list[tuple[int, int, int, int, bool]] = []
    segment_starts: list[int] = []
    cursor = 0
    masked_cursor = 0
    for span_start, span_end in spans:
        if span_start > cursor:
            chunk = text[cursor:span_start]
            parts.append(chunk)
            segments.append(
                (masked_cursor, masked_cursor + len(chunk), cursor, span_start, False)
            )
            segment_starts.append(masked_cursor)
            masked_cursor += len(chunk)
        parts.append(REDACTION_MARKER)
        segments.append(
            (masked_cursor, masked_cursor + marker_len, span_start, span_end, True)
        )
        segment_starts.append(masked_cursor)
        masked_cursor += marker_len
        cursor = span_end
    if cursor < len(text):
        chunk = text[cursor:]
        parts.append(chunk)
        segments.append(
            (masked_cursor, masked_cursor + len(chunk), cursor, len(text), False)
        )
        segment_starts.append(masked_cursor)
    return "".join(parts), segments, segment_starts


def _map_masked_spans(
    masked_spans: Sequence[tuple[int, int]],
    segments: Sequence[tuple[int, int, int, int, bool]],
    segment_starts: Sequence[int],
) -> list[tuple[int, int]]:
    mapped: list[tuple[int, int]] = []
    for m_start, m_end in masked_spans:
        start_seg = segments[bisect_right(segment_starts, m_start) - 1]
        orig_start = (
            start_seg[2] if start_seg[4] else start_seg[2] + (m_start - start_seg[0])
        )
        end_seg = segments[bisect_right(segment_starts, m_end - 1) - 1]
        orig_end = end_seg[3] if end_seg[4] else end_seg[2] + (m_end - end_seg[0])
        mapped.append((orig_start, orig_end))
    return mapped


def _find_sensitive_spans(
    text: str, known_secret_values: frozenset[str]
) -> list[tuple[int, int]]:
    spans = _find_raw_sensitive_spans(text, known_secret_values)
    # Re-scan after applying markers and map newly exposed spans back to source
    # offsets until fixed point so masking a secret cannot create a word boundary
    # that leaves an adjacent Bearer token or URL credential intact.
    while spans:
        masked, segments, segment_starts = _build_masked_text_with_map(text, spans)
        followup = _find_raw_sensitive_spans(masked, known_secret_values)
        if not followup:
            break
        mapped = _map_masked_spans(followup, segments, segment_starts)
        combined = merge_sensitive_spans([*spans, *mapped])
        if combined == spans:
            break
        spans = combined
    return spans


def sensitive_spans(
    text: str, *, known_secret_values: frozenset[str] = frozenset()
) -> list[tuple[int, int]]:
    """Return sorted, non-overlapping sensitive character ranges in ``text``."""
    _validate_known_secret_values(known_secret_values)
    return _find_sensitive_spans(text, known_secret_values)


def _apply_redaction_spans(
    text: str, start: int, end: int, spans: Sequence[tuple[int, int]]
) -> str:
    out: list[str] = []
    cursor = start
    for span_start, span_end in spans:
        if span_end <= start:
            continue
        if span_start >= end:
            break
        cut_start = max(span_start, start)
        cut_end = min(span_end, end)
        if cut_start > cursor:
            out.append(text[cursor:cut_start])
        out.append(REDACTION_MARKER)
        cursor = cut_end
    if not out:
        return text[start:end]
    if cursor < end:
        out.append(text[cursor:end])
    return "".join(out)


def redact_text_spans(
    text: str,
    ranges: Sequence[tuple[int, int]],
    *,
    known_secret_values: frozenset[str] = frozenset(),
) -> list[str]:
    """Return each ``text[start:end]`` in ``ranges`` with overlapping secrets masked.

    Full-text sensitive spans are computed once across ``text`` so secrets split
    across a window boundary are masked without rescanning ``text`` per range,
    while per-slice detection still catches boundary-sensitive patterns.
    """
    if not ranges:
        return []
    full_spans = sensitive_spans(text, known_secret_values=known_secret_values)
    full_ends = [span_end for _, span_end in full_spans]
    text_len = len(text)
    results: list[str] = []
    for raw_start, raw_end in ranges:
        start, end, _ = slice(raw_start, raw_end).indices(text_len)
        if start >= end:
            results.append("")
            continue
        overlapping: list[tuple[int, int]] = []
        idx = bisect_right(full_ends, start)
        while idx < len(full_spans) and full_spans[idx][0] < end:
            overlapping.append(full_spans[idx])
            idx += 1
        if start == 0 and end == text_len:
            spans = overlapping
        else:
            slice_spans = _find_sensitive_spans(text[start:end], known_secret_values)
            spans = (
                merge_sensitive_spans(
                    [*overlapping, *((start + s, start + e) for s, e in slice_spans)]
                )
                if slice_spans
                else overlapping
            )
        results.append(
            _apply_redaction_spans(text, start, end, spans)
            if spans
            else text[start:end]
        )
    return results


def redact_text_span(
    text: str,
    start: int,
    end: int,
    *,
    known_secret_values: frozenset[str] = frozenset(),
) -> str:
    """Return ``text[start:end]`` with any overlapping sensitive ranges masked.

    Sensitive ranges are detected on both the full ``text`` and the raw slice
    and merged in full-text coordinates before replacements are applied.
    Full-text detection prevents a locator boundary inside a secret from
    leaking a fragment, while raw-slice detection catches boundary-sensitive
    patterns (such as ``Bearer`` or URL schemes) before full-text masking can
    erase their prefix.
    """
    return redact_text_spans(
        text, [(start, end)], known_secret_values=known_secret_values
    )[0]


def _redact_text(value: str, known_secret_values: frozenset[str]) -> str:
    if value == REDACTION_MARKER:
        return value
    spans = _find_sensitive_spans(value, known_secret_values)
    if not spans:
        return value
    return _apply_redaction_spans(value, 0, len(value), spans)


def _is_secret_ref(value: Mapping[str, object]) -> bool:
    """Recognize a secret handle in **either** serialization it can arrive as.

    ``as_json()`` produces the compact embedded form ``{"$secret": id}``.
    Pydantic's ``model_dump()`` — what a boundary reaches for when persisting a
    validated tool input — produces ``{"schema_version": ..., "secret_id":
    id}``. Recognizing only the first meant the second fell through to the
    credential-key rule and the whole handle was replaced, destroying which
    credential an invocation used while removing nothing sensitive.

    Both are accepted so no caller has to route through a particular method to
    keep provenance. Neither carries secret material, so widening recognition
    widens nothing that matters.
    """

    keys = set(value)
    if keys == {"$secret"}:
        return isinstance(value.get("$secret"), str)
    if "secret_id" in keys and keys <= {"schema_version", "secret_id"}:
        return isinstance(value.get("secret_id"), str)
    return False


def _redact_member(
    key: str, value: object, known_secret_values: frozenset[str]
) -> object:
    """Redact one mapping member, letting an explicit ``SecretRef`` survive.

    The reference check precedes the key-name check on purpose. A handle under
    a credential-named key — ``{"api_key": {"$secret": "..."}}`` — is the
    correct shape, and scrubbing it would destroy the provenance of *which*
    credential an invocation used while removing nothing sensitive.
    """

    if isinstance(value, Mapping) and _is_secret_ref(value):
        return dict(value)
    if is_credential_key(key):
        return REDACTION_MARKER
    return redact(value, known_secret_values=known_secret_values)


def redact(
    payload: object, *, known_secret_values: frozenset[str] = frozenset()
) -> object:
    """Return ``payload`` with credential material replaced, without mutation.

    Redaction is **idempotent**: ``redact(redact(x)) == redact(x)``. That is
    what lets a persisted record be re-redacted on read without changing its
    digest, and what lets a pipeline stage run twice without corrupting a
    record it already scrubbed.

    Args:
        payload: Any JSON-shaped value. Mappings, sequences, and strings are
            traversed; other scalars are returned unchanged.
        known_secret_values: Credential values this system actually holds. They
            are matched **exactly**, as substrings, so this layer has no false
            positives and catches secrets in formats no pattern knows. Callers
            supply them from the secret store; the contract layer never reads
            the environment itself.

    Returns:
        A new structure of plain ``dict``/``list``/scalars with credential
        material replaced by :data:`REDACTION_MARKER`.

    Raises:
        ValueError: A value in ``known_secret_values`` is shorter than
            :data:`MIN_REDACTABLE_SECRET_LENGTH`. Substring-matching on a short
            value would scrub unrelated content, so it fails loudly instead.
    """

    _validate_known_secret_values(known_secret_values)

    if isinstance(payload, Mapping):
        if _is_secret_ref(payload):
            return dict(payload)
        return {
            str(key): _redact_member(str(key), item, known_secret_values)
            for key, item in payload.items()
        }
    if isinstance(payload, str):
        return _redact_text(payload, known_secret_values)
    if isinstance(payload, Sequence) and not isinstance(payload, bytes | bytearray):
        return [
            redact(item, known_secret_values=known_secret_values) for item in payload
        ]
    return payload


def _canonical_json(payload: Mapping[str, JsonValue]) -> str:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        default=_json_default,
    )


def _json_default(value: object) -> JsonValue:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return list(value)
    raise TypeError(f"{type(value).__name__} is not JSON-serializable")


def boundary_digest(payload: Mapping[str, JsonValue]) -> ContentSha256:
    """Hash a boundary record's canonical JSON.

    Callers must pass the **redacted** form. This function does not redact for
    them: a digest function that silently redacted would make it impossible to
    tell, from a call site, whether the value being hashed is the value being
    stored.

    Args:
        payload: The redacted boundary record.

    Returns:
        The lowercase hex SHA-256 of the canonical JSON serialization, which
        is independent of key order.
    """

    if not isinstance(payload, Mapping):
        raise TypeError("boundary_digest expects a JSON object")
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def snapshot_digest(data: bytes) -> ContentSha256:
    """Hash the verbatim acquired bytes of an immutable source snapshot.

    Args:
        data: The bytes exactly as acquired, before any redaction. Redacting
            here would change what the source is recorded as having said and
            would invalidate every byte offset a locator depends on.

    Returns:
        The lowercase hex SHA-256 of ``data``.

    Raises:
        TypeError: ``data`` is not ``bytes``. The type check is the guard that
            keeps this from being used where :func:`boundary_digest` belongs.
    """

    if not isinstance(data, bytes | bytearray):
        raise TypeError("snapshot_digest expects the acquired bytes of a snapshot")
    return hashlib.sha256(data).hexdigest()


__all__ = [
    "MIN_REDACTABLE_SECRET_LENGTH",
    "REDACTION_MARKER",
    "SecretRef",
    "boundary_digest",
    "is_credential_key",
    "merge_sensitive_spans",
    "redact",
    "redact_text_span",
    "redact_text_spans",
    "sensitive_spans",
    "snapshot_digest",
]
