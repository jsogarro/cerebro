"""URI, JWT, DOI, and credential redaction helpers for run provenance exports."""

from __future__ import annotations

import base64
import json
import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Final
from urllib.parse import (
    quote,
    quote_plus,
    unquote,
    unquote_plus,
    urlsplit,
    urlunsplit,
)

from src.core.acquisition.search_result import MAX_SOURCE_URI_LENGTH, canonical_doi
from src.core.contracts.redaction import (
    MIN_REDACTABLE_SECRET_LENGTH,
    REDACTION_MARKER,
    is_credential_key,
    merge_sensitive_spans,
    redact,
    sensitive_spans,
)

_AUTHORITY_DELIMITERS: Final[str] = "/?#&; \t\r\n"

_MAX_PERCENT_DECODE_ROUNDS: Final[int] = 3

_MAX_EXTERNAL_SOURCE_URI_LEN: Final[int] = MAX_SOURCE_URI_LENGTH

_MAX_DECODE_CACHE_INPUT_LEN: Final[int] = MAX_SOURCE_URI_LENGTH

_QUERY_CREDENTIAL_EXACT: Final[frozenset[str]] = frozenset(
    {"sig", "jwt", "session", "key", "tempurlsig", "code", "ticket"}
)

_QUERY_CREDENTIAL_SUFFIXES: Final[tuple[str, ...]] = (
    "signature",
    "urlsig",
    "credential",
    "credentials",
    "securitytoken",
    "accesstoken",
    "refreshtoken",
    "idtoken",
    "tokenhint",
    "assertion",
    "samlresponse",
    "samlart",
    "devicecode",
    "usercode",
    "codeverifier",
    "oauthverifier",
    "apikey",
    "accesskey",
    "secretkey",
    "signingkey",
    "authkey",
    "subscriptionkey",
    "functionskey",
    "functionkey",
    "token",
    "secret",
    "password",
    "passwd",
    "cookie",
    "sessionid",
    "sessid",
    "auth",
)

_QUERY_CREDENTIAL_TAIL_TOKENS: Final[frozenset[str]] = frozenset(
    {"sig", "jwt", "pwd", "bearer"}
)

_KEY_SEP_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]")

_PARAM_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[?&#;/]")

_QUERY_DELIM_RE: Final[re.Pattern[str]] = re.compile(r"([&;])")

_KEY_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"[\s,]+")

_EMBEDDED_DOI_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:https?://(?:[a-z0-9-]+\.)*doi\.org\.?(?::\d+)?/|doi:)"
)

_JWT_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_.=-]+")

_JWT_PCT_RUN_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_.=%-]+")

_MAX_PREFIX_HEADER_SCAN_LEN: Final[int] = 1024

_MAX_PREFIX_HEADER_SPLITS: Final[int] = 8

_EMBEDDED_JWT_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?=(?:ey[IJAB]|ew[klop01]|IHs|CXs|Cns|DXs|(?:C[Qg]|DQ|IA)[1lp]7|(?:[CD]S|Ci|IC)B7))"
)

_MAX_EMBEDDED_JWT_HEADER_LEN: Final[int] = 4096

_MAX_EMBEDDED_JWT_HEADER_PARSES: Final[int] = 16

_CEREBRO_PAT_RE: Final[re.Pattern[str]] = re.compile(r"(?i)crb_pat_[A-Za-z0-9_-]{8,}")

_CONTROL_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]")


def _apply_spans(text: str, spans: Sequence[tuple[int, int]]) -> str:
    out: list[str] = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            out.append(text[cursor:start])
        out.append(REDACTION_MARKER)
        cursor = end
    if cursor < len(text):
        out.append(text[cursor:])
    return "".join(out)


def _mask_with_offsets(
    text: str, spans: Sequence[tuple[int, int]]
) -> tuple[str, list[tuple[int, int, int, bool]], list[int]]:
    marker_len = len(REDACTION_MARKER)
    pieces: list[str] = []
    # (masked_start, orig_start, orig_end, is_marker)
    segments: list[tuple[int, int, int, bool]] = []
    starts: list[int] = []
    src_pos = 0
    dst_pos = 0
    for span_start, span_end in spans:
        if span_start > src_pos:
            chunk = text[src_pos:span_start]
            pieces.append(chunk)
            segments.append((dst_pos, src_pos, span_start, False))
            starts.append(dst_pos)
            dst_pos += len(chunk)
        pieces.append(REDACTION_MARKER)
        segments.append((dst_pos, span_start, span_end, True))
        starts.append(dst_pos)
        dst_pos += marker_len
        src_pos = span_end
    if src_pos < len(text):
        chunk = text[src_pos:]
        pieces.append(chunk)
        segments.append((dst_pos, src_pos, len(text), False))
        starts.append(dst_pos)
    return "".join(pieces), segments, starts


def _project_spans_to_source(
    masked_spans: Sequence[tuple[int, int]],
    segments: Sequence[tuple[int, int, int, bool]],
    starts: Sequence[int],
) -> list[tuple[int, int]]:
    projected: list[tuple[int, int]] = []
    for m_start, m_end in masked_spans:
        s_dst, s_orig_start, _, s_is_marker = segments[
            bisect_right(starts, m_start) - 1
        ]
        e_dst, e_orig_start, e_orig_end, e_is_marker = segments[
            bisect_right(starts, m_end - 1) - 1
        ]
        orig_start = s_orig_start if s_is_marker else s_orig_start + (m_start - s_dst)
        orig_end = e_orig_end if e_is_marker else e_orig_start + (m_end - e_dst)
        projected.append((orig_start, orig_end))
    return projected


@dataclass(frozen=True, slots=True)
class _SecretMatcher:
    """Pre-sorted, pre-compiled secret matcher built once per provenance export."""

    raw_longest_first: tuple[str, ...]
    lowered_secrets: tuple[str, ...]
    encoded_patterns: tuple[re.Pattern[str], ...]
    raw_secrets: frozenset[str] = frozenset()

    @classmethod
    def build(cls, secrets: frozenset[str]) -> _SecretMatcher:
        short = [
            secret for secret in secrets if len(secret) < MIN_REDACTABLE_SECRET_LENGTH
        ]
        if short:
            raise ValueError(
                f"{len(short)} known secret value(s) are too short to redact by "
                f"value; minimum is {MIN_REDACTABLE_SECRET_LENGTH} characters"
            )
        ordered = tuple(sorted(secrets, key=lambda secret: (-len(secret), secret)))
        encoded_seen: set[str] = set()
        patterns: list[re.Pattern[str]] = []
        for secret in ordered:
            for encoded in (quote(secret, safe=""), quote_plus(secret)):
                lowered = encoded.lower()
                if encoded and encoded != secret and lowered not in encoded_seen:
                    encoded_seen.add(lowered)
                    patterns.append(re.compile(re.escape(encoded), re.IGNORECASE))
        return cls(
            raw_longest_first=ordered,
            lowered_secrets=tuple(secret.lower() for secret in ordered),
            encoded_patterns=tuple(patterns),
            raw_secrets=secrets,
        )

    def _raw_direct_spans(self, text: str) -> list[tuple[int, int]]:
        if text == REDACTION_MARKER:
            return []
        spans = sensitive_spans(text, known_secret_values=self.raw_secrets)
        for pattern in self.encoded_patterns:
            spans.extend((m.start(), m.end()) for m in pattern.finditer(text))
        spans.extend((m.start(), m.end()) for m in _CEREBRO_PAT_RE.finditer(text))
        spans.extend(_bare_jwt_spans(text))
        return merge_sensitive_spans(spans)

    def _redact_direct(self, value: str) -> str:
        if value == REDACTION_MARKER:
            return value
        spans = self._raw_direct_spans(value)
        while spans:
            masked, segments, starts = _mask_with_offsets(value, spans)
            followup = self._raw_direct_spans(masked)
            if not followup:
                break
            projected = _project_spans_to_source(followup, segments, starts)
            combined = merge_sensitive_spans([*spans, *projected])
            if combined == spans:
                break
            spans = combined
        return _apply_spans(value, spans) if spans else value

    def redact_text(self, value: str) -> str:
        cleaned = self._redact_direct(value)
        if "%" not in cleaned and "+" not in cleaned:
            return cleaned
        variants, converged = _decode_variants(cleaned)
        if not converged or any(
            self.has_known_secret(variant)
            or _has_credential_value_pattern(variant, fail_closed_on_exhausted=True)
            for variant in variants
        ):
            return REDACTION_MARKER
        return cleaned

    def has_known_secret(self, text: str, *, case_insensitive: bool = False) -> bool:
        if not self.raw_longest_first:
            return False
        if case_insensitive:
            lowered = text.lower()
            return any(secret in lowered for secret in self.lowered_secrets)
        return any(secret in text for secret in self.raw_longest_first)

    def redact_uri(self, uri: str) -> str | None:
        raw_variants, raw_converged = _decode_variants(uri)
        if not raw_converged or any(
            _CEREBRO_PAT_RE.search(variant)
            or _has_bare_jwt(variant, fail_closed_on_exhausted=True)
            for variant in (uri, *raw_variants)
        ):
            return None
        cleaned = self._redact_direct(uri)
        variants, converged = _decode_variants(cleaned)
        if not converged:
            return None
        for variant in (cleaned, *variants):
            if (
                self.has_known_secret(variant)
                or _has_credential_value_pattern(variant, fail_closed_on_exhausted=True)
                or _text_has_unredacted_credential_param(variant)
            ):
                return None
        return cleaned


def _decode_variants_uncached(text: str) -> tuple[tuple[str, ...], bool]:
    seen: set[str] = {text}
    results: list[str] = []
    frontier: list[str] = [text]
    for _ in range(_MAX_PERCENT_DECODE_ROUNDS):
        next_frontier: list[str] = []
        for cur in frontier:
            for decoder in (unquote, unquote_plus):
                nxt = decoder(cur)
                if nxt not in seen:
                    seen.add(nxt)
                    results.append(nxt)
                    next_frontier.append(nxt)
        if not next_frontier:
            return tuple(results), True
        frontier = next_frontier
    converged = all(
        decoder(cur) in seen for cur in frontier for decoder in (unquote, unquote_plus)
    )
    return tuple(results), converged


@lru_cache(maxsize=4096)
def _decode_variants_cached(text: str) -> tuple[tuple[str, ...], bool]:
    return _decode_variants_uncached(text)


def _decode_variants(text: str) -> tuple[tuple[str, ...], bool]:
    if "%" not in text and "+" not in text:
        return (), True
    if len(text) > _MAX_DECODE_CACHE_INPUT_LEN:
        return _decode_variants_uncached(text)
    return _decode_variants_cached(text)


def _parse_jwt_header(segment: str) -> tuple[dict[str, Any] | None, bool]:
    stripped = segment.rstrip("=")
    if len(stripped) < 8:
        return None, False
    padded = stripped + "=" * (-len(stripped) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        parsed = json.loads(decoded)
    except (ValueError, UnicodeDecodeError):
        return None, False
    except RecursionError:
        return None, True
    return (parsed if isinstance(parsed, dict) and parsed else None), False


def _parse_jwt_header_dict(segment: str) -> dict[str, Any] | None:
    parsed, _ = _parse_jwt_header(segment)
    return parsed


def _is_jwt_header_segment(segment: str) -> bool:
    if segment.startswith("eyJ"):
        return True
    parsed, depth_exceeded = _parse_jwt_header(segment)
    return depth_exceeded or parsed is not None


def _classify_jwt_header_segment(segment: str) -> tuple[bool, bool]:
    if len(segment) < 7:
        return False, False
    parsed, depth_exceeded = _parse_jwt_header(segment)
    if depth_exceeded:
        return True, True
    if parsed is not None:
        return True, isinstance(parsed.get("enc"), str) and bool(parsed["enc"])
    if segment.startswith("eyJ"):
        return True, False
    return False, False


def _has_json_object_b64_tail(body: str, start: int) -> bool:
    length = len(body) - start
    rem = length % 4
    if length < 8 or rem == 1:
        return False
    tail_len = 4 if rem == 0 else rem
    tail = body[len(body) - tail_len :]
    padded = tail + "=" * (-tail_len % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
    except ValueError:
        return False
    stripped = decoded.rstrip(b" \t\r\n")
    return not stripped or stripped.endswith(b"}")


def _find_separator_eyj_header(body: str) -> tuple[int, bool] | None:
    search_pos = 1
    while True:
        idx = body.find("eyJ", search_pos)
        if idx == -1:
            return None
        if body[idx - 1] in "-_" and len(body) - idx >= 7:
            is_sub, sub_jwe = _classify_jwt_header_segment(body[idx:])
            if is_sub:
                return idx, sub_jwe
        search_pos = idx + 3


def _has_any_json_object_b64_tail(body: str) -> bool:
    body_len = len(body)
    return any(
        _has_json_object_b64_tail(body, body_len - tail_len)
        for tail_len in (8, 10, 11)
        if body_len >= tail_len
    )


def _find_embedded_jwt_header(body: str) -> tuple[tuple[int, bool] | None, bool]:
    window_start = max(1, len(body) - _MAX_EMBEDDED_JWT_HEADER_LEN)
    candidates = [
        match.start()
        for match in _EMBEDDED_JWT_HEADER_RE.finditer(body, window_start)
        if len(body) - match.start() >= 8
    ]
    parses = 0
    exhausted = False
    for idx in reversed(candidates):
        if not _has_json_object_b64_tail(body, idx):
            continue
        parses += 1
        if parses > _MAX_EMBEDDED_JWT_HEADER_PARSES:
            exhausted = True
            break
        parsed, depth_exceeded = _parse_jwt_header(body[idx:])
        if depth_exceeded:
            return (idx, True), False
        if parsed is not None:
            is_sub_jwe = isinstance(parsed.get("enc"), str) and bool(parsed["enc"])
            return (idx, is_sub_jwe), False
    if not exhausted and window_start > 1 and _has_any_json_object_b64_tail(body):
        for match in _EMBEDDED_JWT_HEADER_RE.finditer(
            body, 1, min(len(body), window_start + 3)
        ):
            if match.start() >= window_start:
                break
            if _has_json_object_b64_tail(body, match.start()):
                exhausted = True
                break
    return None, exhausted


def _find_prefixed_jwt_header(body: str) -> tuple[tuple[int, bool] | None, bool]:
    found = _find_separator_eyj_header(body)
    if found is not None:
        return found, False
    found, exhausted = _find_embedded_jwt_header(body)
    if found is not None or len(body) > _MAX_PREFIX_HEADER_SCAN_LEN:
        return found, exhausted
    splits = 0
    for pos, ch in enumerate(body):
        if ch not in "-_":
            continue
        splits += 1
        if splits > _MAX_PREFIX_HEADER_SPLITS or len(body) - pos - 1 < 8:
            break
        parsed, depth_exceeded = _parse_jwt_header(body[pos + 1 :])
        if depth_exceeded:
            return (pos + 1, True), False
        if parsed is not None:
            is_sub_jwe = isinstance(parsed.get("enc"), str) and bool(parsed["enc"])
            return (pos + 1, is_sub_jwe), False
    return None, exhausted


def _find_jwt_header_in_segment(
    segment: str,
) -> tuple[tuple[int, bool] | None, bool]:
    stripped = segment.rstrip("=")
    if len(segment) - len(stripped) > 2:
        return None, False
    if "=" in stripped:
        prefix, _, body = stripped.rpartition("=")
        offset = len(prefix) + 1
    else:
        body = stripped
        offset = 0
    if len(body) < 7:
        return None, False
    is_header, is_jwe = _classify_jwt_header_segment(body)
    if is_header:
        return (offset, is_jwe), False
    prefixed, exhausted = _find_prefixed_jwt_header(body)
    if prefixed is not None:
        return (offset + prefixed[0], prefixed[1]), False
    return None, exhausted


def _jwt_middle_body(segment: str) -> str | None:
    stripped = segment.rstrip("=")
    if len(segment) - len(stripped) > 2 or "=" in stripped:
        return None
    return stripped


def _jwt_tail_end(segment: str) -> tuple[int, int]:
    core, sep, rest = segment.partition("=")
    if not sep or not rest or rest == "=":
        return len(core), len(segment)
    return len(core), len(core)


def _match_bare_jwt_at(
    parts: Sequence[str],
    idx: int,
    *,
    fail_closed_on_exhausted: bool = False,
) -> tuple[int, int, int] | None:
    header_match, exhausted = _find_jwt_header_in_segment(parts[idx])
    if header_match is None:
        if not (fail_closed_on_exhausted and exhausted):
            return None
        header_start, is_jwe_header = 0, True
    else:
        header_start, is_jwe_header = header_match
    payload = _jwt_middle_body(parts[idx + 1])
    if payload is None:
        return None
    if (is_jwe_header or not payload) and idx + 4 < len(parts):
        iv = _jwt_middle_body(parts[idx + 2])
        ct = _jwt_middle_body(parts[idx + 3])
        tag_core_len, tag_end = _jwt_tail_end(parts[idx + 4])
        if (
            iv is not None
            and ct is not None
            and len(iv) >= 3
            and (len(ct) >= 3 or is_jwe_header)
            and tag_core_len >= 3
        ):
            return header_start, idx + 4, tag_end
    sig_part = parts[idx + 2]
    sig_core_len, sig_end = _jwt_tail_end(sig_part)
    if len(payload) >= 3 and sig_core_len >= 3:
        return header_start, idx + 2, sig_end
    if len(payload) >= 3 and not sig_part and _is_jwt_header_segment(payload):
        return header_start, idx + 2, 0
    return None


def _has_bare_jwt(text: str, *, fail_closed_on_exhausted: bool = False) -> bool:
    if "." not in text:
        return False
    for match in _JWT_CHARS_RE.finditer(text):
        run = match.group(0)
        if run.count(".") < 2:
            continue
        parts = run.split(".")
        if any(
            _match_bare_jwt_at(
                parts, idx, fail_closed_on_exhausted=fail_closed_on_exhausted
            )
            is not None
            for idx in range(len(parts) - 2)
        ):
            return True
    return False


def _jwt_run_spans(run: str, run_start: int) -> list[tuple[int, int]]:
    if run.count(".") < 2:
        return []
    parts = run.split(".")
    part_starts: list[int] = []
    offset = 0
    for part in parts:
        part_starts.append(offset)
        offset += len(part) + 1
    spans: list[tuple[int, int]] = []
    idx = 0
    while idx < len(parts):
        if idx + 2 < len(parts):
            match = _match_bare_jwt_at(parts, idx)
            if match is not None:
                header_start, end_idx, end_char = match
                spans.append(
                    (
                        run_start + part_starts[idx] + header_start,
                        run_start + part_starts[end_idx] + end_char,
                    )
                )
                suffix = parts[end_idx][end_char:]
                if not suffix:
                    idx = end_idx + 1
                else:
                    parts[end_idx] = suffix
                    part_starts[end_idx] += end_char
                    idx = end_idx
                continue
        idx += 1
    return spans


def _bare_jwt_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if "." in text:
        for match in _JWT_CHARS_RE.finditer(text):
            spans.extend(_jwt_run_spans(match.group(0), match.start()))
    if "%" in text:
        for match in _JWT_PCT_RUN_RE.finditer(text):
            run = match.group(0)
            if "%" not in run:
                continue
            variants, _ = _decode_variants(run)
            if any(_has_bare_jwt(variant) for variant in variants):
                spans.append((match.start(), match.end()))
    return spans


def _redact_bare_jwts(text: str) -> str:
    spans = merge_sensitive_spans(_bare_jwt_spans(text))
    return _apply_spans(text, spans) if spans else text


def _has_credential_value_pattern(
    text: str, *, fail_closed_on_exhausted: bool = False
) -> bool:
    if (
        _has_bare_jwt(text, fail_closed_on_exhausted=fail_closed_on_exhausted)
        or _CEREBRO_PAT_RE.search(text) is not None
    ):
        return True
    redacted = redact(text, known_secret_values=frozenset())
    return isinstance(redacted, str) and redacted != text


def _is_credential_key_name(name: str) -> bool:
    if is_credential_key(name):
        return True
    lowered = name.lower()
    normalized = _KEY_SEP_RE.sub("", lowered)
    if normalized in _QUERY_CREDENTIAL_EXACT or normalized.endswith(
        _QUERY_CREDENTIAL_SUFFIXES
    ):
        return True
    tokens = [tok for tok in _KEY_SEP_RE.split(lowered) if tok]
    return bool(tokens) and tokens[-1] in _QUERY_CREDENTIAL_TAIL_TOKENS


@lru_cache(maxsize=4096)
def _is_credential_query_param(name: str) -> bool:
    if _is_credential_key_name(name):
        return True
    variants, converged = _decode_variants(name)
    return not converged or any(_is_credential_key_name(v) for v in variants)


def _segment_has_credential_param(segment: str) -> bool:
    seg_len = len(segment)
    marker_len = len(REDACTION_MARKER)
    start = 0
    while True:
        eq = segment.find("=", start)
        if eq == -1:
            return False
        val_start = eq + 1
        val_len = seg_len - val_start
        if val_len > 0 and not (
            val_len == marker_len and segment.startswith(REDACTION_MARKER, val_start)
        ):
            stripped = segment[start:eq].strip()
            parts = _KEY_SPACE_RE.split(stripped) if stripped else []
            candidates = (stripped, parts[-1]) if len(parts) > 1 else (stripped,)
            if any(cand and _is_credential_query_param(cand) for cand in candidates):
                return True
        start = val_start


def _text_has_unredacted_credential_param(text: str) -> bool:
    if "=" not in text:
        return False
    return any(
        _segment_has_credential_param(seg)
        for seg in _PARAM_SPLIT_RE.split(text)
        if "=" in seg
    )


@lru_cache(maxsize=4096)
def _value_needs_redaction(raw_val: str) -> bool | None:
    if not raw_val:
        return False
    variants, converged = _decode_variants(raw_val)
    if not converged:
        return None
    return any(
        _has_credential_value_pattern(candidate)
        or _text_has_unredacted_credential_param(candidate)
        for candidate in (raw_val, *variants)
    )


def _sanitize_query_token(token: str) -> str | None:
    if not token:
        return token
    if "=" not in token:
        needs = _value_needs_redaction(token)
        return None if needs is None or needs else token
    raw_key, _, raw_val = token.partition("=")
    key_needs = _value_needs_redaction(raw_key)
    if key_needs is None or key_needs:
        return None
    val_needs = _value_needs_redaction(raw_val)
    if val_needs is None:
        return None
    if _is_credential_query_param(raw_key) or val_needs:
        return f"{raw_key}={REDACTION_MARKER}"
    return token


def _sanitize_query_string(raw: str) -> str | None:
    if not raw:
        return raw
    parts = _QUERY_DELIM_RE.split(raw)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        cleaned = _sanitize_query_token(part)
        if cleaned is None:
            return None
        out.append(cleaned)
    return "".join(out)


def _sanitize_path_matrix_params(path: str) -> str | None:
    if not path or ";" not in path:
        return path
    out: list[str] = []
    for segment in path.split("/"):
        if ";" not in segment:
            out.append(segment)
            continue
        head, _, tail = segment.partition(";")
        cleaned_tail = _sanitize_query_string(tail)
        if cleaned_tail is None:
            return None
        out.append(f"{head};{cleaned_tail}")
    return "/".join(out)


def _sanitize_fragment(fragment: str) -> str | None:
    if not fragment:
        return fragment
    if "?" not in fragment:
        path_cleaned = _sanitize_path_matrix_params(fragment)
        return None if path_cleaned is None else _sanitize_query_string(path_cleaned)
    before_q, _, after_q = fragment.partition("?")
    cleaned_before = _sanitize_path_matrix_params(before_q)
    if cleaned_before is None:
        return None
    if "=" in cleaned_before and "/" not in cleaned_before:
        cleaned_before = _sanitize_query_string(cleaned_before)
        if cleaned_before is None:
            return None
    cleaned_after = _sanitize_query_string(after_q)
    if cleaned_after is None:
        return None
    return f"{cleaned_before}?{cleaned_after}"


def _has_nested_userinfo(text: str) -> bool:
    if "@" not in text:
        return False
    in_authority = False
    accept_slashes = False
    slash_run = 0
    for idx, ch in enumerate(text):
        if ch == "@":
            if in_authority:
                return True
            slash_run = 0
            accept_slashes = False
            continue
        if ch in "/\\":
            slash_run += 1
            if accept_slashes:
                in_authority = True
            elif slash_run >= 2:
                in_authority = True
                accept_slashes = True
            else:
                in_authority = False
            continue
        slash_run = 0
        if ch in "?#" or ch.isspace():
            in_authority = False
            accept_slashes = False
            continue
        if ch == ":" and (
            (idx >= 4 and text[idx - 4 : idx].lower() == "http")
            or (idx >= 5 and text[idx - 5 : idx].lower() == "https")
        ):
            in_authority = True
            accept_slashes = True
            continue
        accept_slashes = False
    return False


def _strip_nested_url_userinfo(text: str) -> str | None:
    if not text:
        return text
    out: list[str] = []
    pos = 0
    while True:
        idx = text.find("://", pos)
        if idx == -1:
            out.append(text[pos:])
            break
        out.append(text[pos : idx + 3])
        auth_start = idx + 3
        auth_end = auth_start
        while auth_end < len(text) and text[auth_end] not in _AUTHORITY_DELIMITERS:
            auth_end += 1
        authority = text[auth_start:auth_end]
        if "@" in authority:
            _, _, hostport = authority.rpartition("@")
            if not hostport:
                return None
            out.append(hostport)
        else:
            out.append(authority)
        pos = auth_end
    result = "".join(out)
    if _has_nested_userinfo(result):
        return None
    variants, converged = _decode_variants(result)
    if not converged or any(_has_nested_userinfo(v) for v in variants):
        return None
    return result


def _is_safe_doi(doi: str) -> bool:
    lowered = doi.lower()
    return not any(tok in lowered for tok in ("@", "://", ":/", "%40"))


def _strip_http_authority_userinfo(scheme: str, netloc: str) -> tuple[str, str] | None:
    hostport = netloc.rpartition("@")[2] if "@" in netloc else netloc
    if not hostport or "@" in hostport or "%40" in hostport.lower():
        return None
    try:
        checked = urlsplit(f"{scheme}://{hostport}")
        if not checked.hostname:
            return None
        _ = checked.port
    except ValueError:
        return None
    return hostport, checked.hostname


def _is_doi_resolver_host(hostname: str) -> bool:
    normalized = hostname.rstrip(".").lower()
    return normalized == "doi.org" or normalized.endswith(".doi.org")


def _has_doi_secret_variant(
    uri: str, *, is_doi_host: bool, matcher: _SecretMatcher
) -> bool:
    if not matcher.raw_longest_first:
        return False
    variants, converged = _decode_variants(uri)
    if not converged:
        return True
    candidates = (uri, *variants)
    if not is_doi_host and not any(
        _EMBEDDED_DOI_RE.search(candidate) for candidate in candidates
    ):
        return False
    return any(
        matcher.has_known_secret(candidate, case_insensitive=True)
        for candidate in candidates
    )


def _parse_http_uri(cleaned: str) -> tuple[str, str, str, str, str, str] | None:
    _, raw_converged = _decode_variants(cleaned)
    if not raw_converged:
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    authority = _strip_http_authority_userinfo(parsed.scheme, parsed.netloc)
    if authority is None:
        return None
    hostport, hostname = authority
    return (
        parsed.scheme,
        hostport,
        hostname,
        parsed.path,
        parsed.query,
        parsed.fragment,
    )


def _sanitize_http_uri(cleaned: str, *, matcher: _SecretMatcher) -> str | None:
    parsed = _parse_http_uri(cleaned)
    if parsed is None:
        return None
    scheme, hostport, hostname, raw_path, raw_query, raw_fragment = parsed
    path = _strip_nested_url_userinfo(raw_path)
    query = _strip_nested_url_userinfo(raw_query)
    fragment = _strip_nested_url_userinfo(raw_fragment)
    if path is None or query is None or fragment is None:
        return None
    path = _sanitize_path_matrix_params(path)
    query = _sanitize_query_string(query)
    fragment = _sanitize_fragment(fragment)
    if path is None or query is None or fragment is None:
        return None
    rebuilt = urlunsplit((scheme, hostport, path, query, fragment))
    if _has_doi_secret_variant(
        rebuilt, is_doi_host=_is_doi_resolver_host(hostname), matcher=matcher
    ):
        return None
    return matcher.redact_uri(rebuilt)


def _has_unsafe_doi_content(text: str, *, matcher: _SecretMatcher) -> bool:
    variants, converged = _decode_variants(text)
    if not converged:
        return True
    return any(
        matcher.has_known_secret(candidate, case_insensitive=True)
        or _has_credential_value_pattern(candidate, fail_closed_on_exhausted=True)
        or _has_nested_userinfo(candidate)
        or _text_has_unredacted_credential_param(candidate)
        for candidate in (text, *variants)
    )


def _sanitize_doi(raw: str, *, matcher: _SecretMatcher) -> str | None:
    cleaned = raw.strip()
    if (
        not cleaned
        or len(cleaned) > _MAX_EXTERNAL_SOURCE_URI_LEN
        or "\\" in cleaned
        or _CONTROL_CHAR_RE.search(cleaned) is not None
    ):
        return None
    doi = canonical_doi(cleaned)
    if doi is None or not _is_safe_doi(doi):
        return None
    if _has_unsafe_doi_content(cleaned, matcher=matcher):
        return None
    if doi != cleaned and _has_unsafe_doi_content(doi, matcher=matcher):
        return None
    return doi


def _sanitize_external_source_uri(uri: str, *, matcher: _SecretMatcher) -> str | None:
    cleaned = uri.strip()
    if (
        not cleaned
        or len(cleaned) > _MAX_EXTERNAL_SOURCE_URI_LEN
        or "\\" in cleaned
        or _CONTROL_CHAR_RE.search(cleaned) is not None
    ):
        return None
    lowered = cleaned.lower()
    if lowered.startswith("doi:"):
        doi = _sanitize_doi(cleaned, matcher=matcher)
        result = f"doi:{doi}" if doi is not None else None
    elif lowered.startswith(("http://", "https://")):
        result = _sanitize_http_uri(cleaned, matcher=matcher)
    else:
        return None
    if result is None or len(result) > _MAX_EXTERNAL_SOURCE_URI_LEN:
        return None
    return result


__all__ = [
    "_SecretMatcher",
    "_sanitize_doi",
    "_sanitize_external_source_uri",
]
