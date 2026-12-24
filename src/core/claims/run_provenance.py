"""Read-only W3C PROV-JSON projection of one durable run's provenance."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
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

from sqlalchemy import inspect as sa_inspect
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.acquisition.search_result import canonical_doi
from src.core.acquisition.service import SNAPSHOT_ARTIFACT_KIND
from src.core.acquisition.snapshots import UPLOADED_DOCUMENT_URI_PREFIX
from src.core.acquisition.sources import SourceType
from src.core.claims._provenance_loader import (
    ProvenanceSnapshotIsolationError,
    ProvenanceTooLargeError,
    RunProvenanceRecords,
    load_run_provenance_records_with_limit,
)
from src.core.claims.materiality import DELIVERABLE_ARTIFACT_KINDS
from src.core.contracts.locators import InvalidLocatorError, parse_locator
from src.core.contracts.redaction import (
    MIN_REDACTABLE_SECRET_LENGTH,
    REDACTION_MARKER,
    is_credential_key,
    redact,
)
from src.models.db.artifact import AgentArtifact
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.tool_invocation import AgentToolInvocation

PROV_CEREBRO_NS: Final[str] = "https://cerebro.local/ns/prov#"
# ponytail: no paging; add it when a real run hits the bound.
MAX_PROVENANCE_NODES: Final[int] = 5_000
MAX_PROVENANCE_EDGES: Final[int] = 50_000
OMITTED_PROVENANCE_FIELDS: Final[tuple[str, ...]] = (
    "excerpt_text",
    "claim_text",
    "tool_input_body",
    "tool_output_body",
    "storage_uri",
    "upload_source_uri",
    "prompt_text",
    "secrets",
)
PROV_JSON_TOP_LEVEL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "prefix",
        "activity",
        "entity",
        "agent",
        "wasGeneratedBy",
        "wasDerivedFrom",
        "hadMember",
        "wasInfluencedBy",
        "wasAssociatedWith",
    }
)
_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_AUTHORITY_DELIMITERS: Final[str] = "/?#&; \t\r\n"
_MAX_PERCENT_DECODE_ROUNDS: Final[int] = 3
_MAX_EXTERNAL_SOURCE_URI_LEN: Final[int] = 2048
_ASCII_WHITESPACE: Final[str] = " \t\n\r"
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


@dataclass(frozen=True, slots=True)
class _SecretMatcher:
    """Pre-sorted, pre-compiled secret matcher built once per provenance export."""

    raw_longest_first: tuple[str, ...]
    lowered_secrets: tuple[str, ...]
    encoded_patterns: tuple[re.Pattern[str], ...]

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
        )

    def _redact_direct(self, value: str) -> str:
        cleaned = value
        for secret in self.raw_longest_first:
            cleaned = cleaned.replace(secret, REDACTION_MARKER)
        for pattern in self.encoded_patterns:
            cleaned = pattern.sub(REDACTION_MARKER, cleaned)
        cleaned = _CEREBRO_PAT_RE.sub(REDACTION_MARKER, cleaned)
        cleaned = _redact_bare_jwts(cleaned)
        redacted = redact(cleaned, known_secret_values=frozenset())
        return redacted if isinstance(redacted, str) else cleaned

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


def _encode_id_part(part: str) -> str:
    if not part:
        return "_"
    out: list[str] = []
    for byte in part.encode("utf-8"):
        if 65 <= byte <= 90 or 97 <= byte <= 122 or 48 <= byte <= 57 or byte == 45:
            out.append(chr(byte))
        else:
            out.append(f"_{byte:02x}")
    return "".join(out)


def _node_id(kind: str, *parts: str) -> str:
    return f"cerebro:{kind}." + ".".join(_encode_id_part(part) for part in parts)


def _safe_node_id(
    kind: str, raw_id: str, *, matcher: _SecretMatcher
) -> tuple[str, str]:
    safe_id = matcher.redact_text(raw_id)
    if safe_id == raw_id:
        return _node_id(kind, raw_id), safe_id
    digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()
    return _node_id(kind, "redacted", digest), safe_id


def _safe_claim_node_id(
    artifact_id: str, claim_id: str, *, matcher: _SecretMatcher
) -> tuple[str, str, str]:
    safe_artifact_id = matcher.redact_text(artifact_id)
    safe_claim_id = matcher.redact_text(claim_id)
    art_redacted = safe_artifact_id != artifact_id
    claim_redacted = safe_claim_id != claim_id
    if not art_redacted and not claim_redacted:
        node = _node_id("claim", artifact_id, claim_id)
    elif not art_redacted:
        claim_digest = hashlib.sha256(claim_id.encode("utf-8")).hexdigest()
        node = _node_id("claim", "redacted", artifact_id, claim_digest)
    elif not claim_redacted:
        art_digest = hashlib.sha256(artifact_id.encode("utf-8")).hexdigest()
        node = _node_id("claim", "redacted-artifact", art_digest, claim_id)
    else:
        art_digest = hashlib.sha256(artifact_id.encode("utf-8")).hexdigest()
        claim_digest = hashlib.sha256(claim_id.encode("utf-8")).hexdigest()
        node = _node_id("claim", "redacted-both", art_digest, claim_digest)
    return node, safe_artifact_id, safe_claim_id


def _qname(value: str) -> dict[str, str]:
    return {"$": value, "type": "xsd:QName"}


def _iso_utc(value: datetime) -> str:
    ts = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return ts.isoformat()


def _sort_dt(value: datetime | None) -> datetime:
    if value is None:
        return _EPOCH
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _loaded_metadata(artifact: AgentArtifact | None) -> Mapping[str, Any] | None:
    if artifact is None or "metadata_" in sa_inspect(artifact).unloaded:
        return None
    metadata = artifact.metadata_
    return metadata if isinstance(metadata, Mapping) else None


@lru_cache(maxsize=4096)
def _decode_variants_cached(text: str) -> tuple[tuple[str, ...], bool]:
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
        decoder(cur) in seen
        for cur in frontier
        for decoder in (unquote, unquote_plus)
    )
    return tuple(results), converged


def _decode_variants(text: str) -> tuple[tuple[str, ...], bool]:
    if "%" not in text and "+" not in text:
        return (), True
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


def _redact_jwt_run(run: str) -> str:
    if run.count(".") < 2:
        return run
    parts = run.split(".")
    out: list[str] = []
    idx = 0
    changed = False
    while idx < len(parts):
        if idx + 2 < len(parts):
            match = _match_bare_jwt_at(parts, idx)
            if match is not None:
                header_start, end_idx, end_char = match
                changed = True
                prefix = parts[idx][:header_start]
                suffix = parts[end_idx][end_char:]
                if not suffix:
                    out.append(f"{prefix}{REDACTION_MARKER}")
                    idx = end_idx + 1
                else:
                    parts[end_idx] = f"{prefix}{REDACTION_MARKER}{suffix}"
                    idx = end_idx
                continue
        out.append(parts[idx])
        idx += 1
    return ".".join(out) if changed else run


def _redact_percent_encoded_jwt_run(match: re.Match[str]) -> str:
    run = match.group(0)
    if "%" not in run:
        return run
    variants, _ = _decode_variants(run)
    if any(_has_bare_jwt(variant) for variant in variants):
        return REDACTION_MARKER
    return run


def _redact_bare_jwts(text: str) -> str:
    if "." in text:
        text = _JWT_CHARS_RE.sub(lambda m: _redact_jwt_run(m.group(0)), text)
    if "%" in text:
        text = _JWT_PCT_RUN_RE.sub(_redact_percent_encoded_jwt_run, text)
    return text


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


def _is_upload_evidence(
    evidence: AgentEvidence, snapshot: AgentArtifact | None
) -> bool:
    if evidence.source_type == SourceType.UPLOADED_DOCUMENT.value:
        return True
    if evidence.source_uri.strip().lower().startswith(UPLOADED_DOCUMENT_URI_PREFIX):
        return True
    if snapshot is None:
        return False
    if snapshot.storage_uri.strip().lower().startswith(UPLOADED_DOCUMENT_URI_PREFIX):
        return True
    metadata = _loaded_metadata(snapshot)
    return (
        metadata is not None
        and metadata.get("source_type") == SourceType.UPLOADED_DOCUMENT.value
    )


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


def _upload_canonical_locator(raw_locator: str) -> str | None:
    if not raw_locator:
        return None
    head = raw_locator.split("|", 1)[0]
    try:
        return str(parse_locator(head).canonical)
    except InvalidLocatorError:
        return None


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
        or "\\" in cleaned
        or _CONTROL_CHAR_RE.search(cleaned) is not None
    ):
        return None
    if _has_unsafe_doi_content(cleaned, matcher=matcher):
        return None
    doi = canonical_doi(cleaned)
    if doi is None or not _is_safe_doi(doi):
        return None
    if _has_unsafe_doi_content(doi, matcher=matcher):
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
        return f"doi:{doi}" if doi is not None else None
    if not lowered.startswith(("http://", "https://")):
        return None
    return _sanitize_http_uri(cleaned, matcher=matcher)


def _snapshot_doi(
    snapshot: AgentArtifact | None, *, matcher: _SecretMatcher
) -> str | None:
    metadata = _loaded_metadata(snapshot)
    if metadata is None:
        return None
    raw_doi: object = metadata.get("doi")
    if not isinstance(raw_doi, str) or not raw_doi.strip():
        bib = metadata.get("bibliography")
        if isinstance(bib, Mapping):
            raw_doi = bib.get("doi")
    if not isinstance(raw_doi, str):
        return None
    return _sanitize_doi(raw_doi, matcher=matcher)


def _dedupe_by(rows: Sequence[Any], key_attr: str) -> list[Any]:
    seen: dict[str, Any] = {}
    for row in rows:
        key = getattr(row, key_attr)
        if key not in seen:
            seen[key] = row
    return list(seen.values())


def _latest_claim_supports(
    rows: Sequence[AgentClaimSupport],
) -> list[AgentClaimSupport]:
    ordered = sorted(
        rows,
        key=lambda row: (
            row.artifact_id,
            row.claim_id,
            _sort_dt(row.recorded_at),
            _sort_dt(row.evaluated_at),
            str(row.id) if row.id is not None else "",
            row.claim_support_id,
        ),
    )
    return list({(row.artifact_id, row.claim_id): row for row in ordered}.values())


def _check_rows_belong_to_run(
    rows: Iterable[Any], *, run_id: str, org_id: uuid.UUID | None
) -> None:
    for row in rows:
        if row.run_id != run_id:
            raise ValueError(
                f"Provenance record belongs to run {row.run_id!r}, expected {run_id!r}"
            )
        if row.organization_id != org_id:
            raise ValueError("Provenance record organization does not match run")


def _validate_run_scope(records: RunProvenanceRecords) -> None:
    run_id = records.run.run_id
    org_id = records.run.organization_id
    if records.config_snapshot is not None:
        _check_rows_belong_to_run(
            (records.config_snapshot,), run_id=run_id, org_id=org_id
        )
    for collection in (
        records.tasks,
        records.attempts,
        records.tool_invocations,
        records.artifacts,
        records.evidence,
        records.claim_supports,
    ):
        _check_rows_belong_to_run(collection, run_id=run_id, org_id=org_id)


def _classify_artifacts(
    artifacts: Sequence[AgentArtifact],
    *,
    snapshot_ids: set[str],
    claim_artifact_ids: set[str],
) -> tuple[list[AgentArtifact], list[AgentArtifact]]:
    snapshots: list[AgentArtifact] = []
    reports: list[AgentArtifact] = []
    for artifact in sorted(artifacts, key=lambda row: row.artifact_id):
        is_report = artifact.kind in DELIVERABLE_ARTIFACT_KINDS or (
            artifact.kind != SNAPSHOT_ARTIFACT_KIND
            and artifact.artifact_id in claim_artifact_ids
        )
        if is_report:
            reports.append(artifact)
        elif (
            artifact.kind == SNAPSHOT_ARTIFACT_KIND
            or artifact.artifact_id in snapshot_ids
        ):
            snapshots.append(artifact)
    return snapshots, reports


def _build_invocation_activities(
    tool_invocations: Sequence[AgentToolInvocation],
    *,
    attempt_nodes: Mapping[str, str],
    scoped_task_ids: frozenset[str],
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    activities: dict[str, dict[str, Any]] = {}
    invocation_nodes: dict[str, str] = {}
    for inv in sorted(tool_invocations, key=lambda row: row.tool_invocation_id):
        node, safe_inv_id = _safe_node_id(
            "invocation", inv.tool_invocation_id, matcher=matcher
        )
        invocation_nodes[inv.tool_invocation_id] = node
        inv_attrs: dict[str, Any] = {
            "prov:type": _qname("cerebro:ToolInvocation"),
            "prov:startTime": _iso_utc(inv.requested_at),
            "cerebro:tool_invocation_id": safe_inv_id,
            "cerebro:tool_name": matcher.redact_text(inv.tool_name),
            "cerebro:tool_version": matcher.redact_text(inv.tool_version),
            "cerebro:status": inv.status,
            "cerebro:input_sha256": inv.input_sha256,
            "cerebro:input_trust": inv.input_trust,
            "cerebro:producer_kind": inv.producer_kind,
        }
        if inv.attempt_id in attempt_nodes:
            inv_attrs["cerebro:attempt_id"] = matcher.redact_text(inv.attempt_id)
        if inv.task_id in scoped_task_ids:
            inv_attrs["cerebro:task_id"] = matcher.redact_text(inv.task_id)
        if inv.completed_at is not None:
            inv_attrs["prov:endTime"] = _iso_utc(inv.completed_at)
        if inv.output_sha256 is not None:
            inv_attrs["cerebro:output_sha256"] = inv.output_sha256
        if inv.output_trust is not None:
            inv_attrs["cerebro:output_trust"] = inv.output_trust
        activities[node] = inv_attrs
    return activities, invocation_nodes


def _build_activities(
    run: AgentRun,
    attempts: Sequence[AgentTaskAttempt],
    tool_invocations: Sequence[AgentToolInvocation],
    *,
    scoped_task_ids: frozenset[str],
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], str, dict[str, str], dict[str, str]]:
    run_node, safe_run_id = _safe_node_id("run", run.run_id, matcher=matcher)
    run_attrs: dict[str, Any] = {
        "prov:type": _qname("cerebro:Run"),
        "cerebro:run_id": safe_run_id,
        "cerebro:status": run.status,
        "cerebro:workflow_definition_id": matcher.redact_text(
            run.workflow_definition_id
        ),
        "cerebro:workflow_definition_version": matcher.redact_text(
            run.workflow_definition_version
        ),
        "cerebro:routing_policy_id": matcher.redact_text(run.routing_policy_id),
        "cerebro:routing_policy_version": matcher.redact_text(
            run.routing_policy_version
        ),
        "cerebro:omitted": list(OMITTED_PROVENANCE_FIELDS),
    }
    if run.started_at is not None:
        run_attrs["prov:startTime"] = _iso_utc(run.started_at)
    if run.completed_at is not None:
        run_attrs["prov:endTime"] = _iso_utc(run.completed_at)

    activities: dict[str, dict[str, Any]] = {run_node: run_attrs}
    attempt_nodes: dict[str, str] = {}
    for attempt in sorted(attempts, key=lambda row: row.attempt_id):
        node, safe_attempt_id = _safe_node_id(
            "attempt", attempt.attempt_id, matcher=matcher
        )
        attempt_nodes[attempt.attempt_id] = node
        attrs: dict[str, Any] = {
            "prov:type": _qname("cerebro:TaskAttempt"),
            "cerebro:attempt_id": safe_attempt_id,
            "cerebro:ordinal": attempt.ordinal,
            "cerebro:status": attempt.status,
        }
        if attempt.task_id in scoped_task_ids:
            attrs["cerebro:task_id"] = matcher.redact_text(attempt.task_id)
        if attempt.started_at is not None:
            attrs["prov:startTime"] = _iso_utc(attempt.started_at)
        if attempt.completed_at is not None:
            attrs["prov:endTime"] = _iso_utc(attempt.completed_at)
        activities[node] = attrs

    inv_activities, invocation_nodes = _build_invocation_activities(
        tool_invocations,
        attempt_nodes=attempt_nodes,
        scoped_task_ids=scoped_task_ids,
        matcher=matcher,
    )
    activities.update(inv_activities)
    return activities, run_node, attempt_nodes, invocation_nodes


def _build_agents(
    run: AgentRun,
    config_snapshot: AgentRunConfigSnapshot | None,
    tasks: Sequence[AgentRunTask],
    *,
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    workflow_id = matcher.redact_text(
        config_snapshot.workflow_definition_id
        if config_snapshot is not None
        else run.workflow_definition_id
    )
    workflow_version = matcher.redact_text(
        config_snapshot.workflow_definition_version
        if config_snapshot is not None
        else run.workflow_definition_version
    )
    worker_types = sorted(
        {
            task.assigned_worker_type.strip(_ASCII_WHITESPACE)
            for task in tasks
            if task.assigned_worker_type
            and task.assigned_worker_type.strip(_ASCII_WHITESPACE)
        }
    )
    agents: dict[str, dict[str, Any]] = {}
    agent_nodes: dict[str, str] = {}
    for worker_type in worker_types:
        safe_worker = matcher.redact_text(worker_type)
        if safe_worker == worker_type:
            node = _node_id("agent", "raw", worker_type)
        else:
            digest = hashlib.sha256(worker_type.encode("utf-8")).hexdigest()
            node = _node_id("agent", "redacted", digest)
        agent_nodes[worker_type] = node
        agents[node] = {
            "prov:type": _qname("prov:SoftwareAgent"),
            "cerebro:worker_type": safe_worker,
            "cerebro:workflow_definition_id": workflow_id,
            "cerebro:workflow_definition_version": workflow_version,
        }
    return agents, agent_nodes


def _build_artifact_entities(
    snapshots: Sequence[AgentArtifact],
    reports: Sequence[AgentArtifact],
    *,
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, str]]:
    entities: dict[str, dict[str, Any]] = {}
    snapshot_nodes: dict[str, str] = {}
    for snap in snapshots:
        node, safe_artifact_id = _safe_node_id(
            "snapshot", snap.artifact_id, matcher=matcher
        )
        snapshot_nodes[snap.artifact_id] = node
        entities[node] = {
            "prov:type": _qname("cerebro:SnapshotArtifact"),
            "cerebro:artifact_id": safe_artifact_id,
            "cerebro:kind": matcher.redact_text(snap.kind),
            "cerebro:media_type": matcher.redact_text(snap.media_type),
            "cerebro:content_sha256": snap.content_sha256,
            "cerebro:status": snap.status,
            "cerebro:trust": snap.trust,
            "cerebro:producer": matcher.redact_text(snap.producer),
        }

    report_nodes: dict[str, str] = {}
    for report in reports:
        node, safe_artifact_id = _safe_node_id(
            "report", report.artifact_id, matcher=matcher
        )
        report_nodes[report.artifact_id] = node
        entities[node] = {
            "prov:type": [
                _qname("prov:Collection"),
                _qname("cerebro:ReportArtifact"),
            ],
            "cerebro:artifact_id": safe_artifact_id,
            "cerebro:kind": matcher.redact_text(report.kind),
            "cerebro:media_type": matcher.redact_text(report.media_type),
            "cerebro:content_sha256": report.content_sha256,
            "cerebro:status": report.status,
            "cerebro:trust": report.trust,
            "cerebro:producer": matcher.redact_text(report.producer),
        }
    return entities, snapshot_nodes, report_nodes


def _build_evidence_entities(
    evidence_rows: Sequence[AgentEvidence],
    *,
    artifacts_by_id: Mapping[str, AgentArtifact],
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    entities: dict[str, dict[str, Any]] = {}
    evidence_nodes: dict[str, str] = {}
    for ev in sorted(evidence_rows, key=lambda row: row.evidence_id):
        node, safe_evidence_id = _safe_node_id(
            "evidence", ev.evidence_id, matcher=matcher
        )
        evidence_nodes[ev.evidence_id] = node
        snapshot = artifacts_by_id.get(ev.snapshot_artifact_id)
        is_upload = _is_upload_evidence(ev, snapshot)
        locator = (
            _upload_canonical_locator(ev.locator)
            if is_upload
            else matcher.redact_text(ev.locator)
        )
        attrs: dict[str, Any] = {
            "prov:type": _qname("cerebro:Evidence"),
            "cerebro:evidence_id": safe_evidence_id,
            "cerebro:content_sha256": ev.content_sha256,
            "cerebro:trust": ev.trust,
            "cerebro:source_type": matcher.redact_text(ev.source_type),
            "cerebro:producer_kind": ev.producer_kind,
        }
        if locator is not None:
            attrs["cerebro:locator"] = locator
        doi = _snapshot_doi(snapshot, matcher=matcher)
        if doi is not None:
            attrs["cerebro:doi"] = doi
        if not is_upload and (
            snapshot is None or ev.source_uri != snapshot.storage_uri
        ):
            clean_uri = _sanitize_external_source_uri(ev.source_uri, matcher=matcher)
            if clean_uri is not None:
                attrs["cerebro:source_uri"] = clean_uri
        entities[node] = attrs
    return entities, evidence_nodes


def _build_claim_entities(
    claims: Sequence[AgentClaimSupport],
    *,
    matcher: _SecretMatcher,
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], str]]:
    entities: dict[str, dict[str, Any]] = {}
    claim_nodes: dict[tuple[str, str], str] = {}
    for claim in sorted(claims, key=lambda row: (row.artifact_id, row.claim_id)):
        key = (claim.artifact_id, claim.claim_id)
        node, safe_artifact_id, safe_claim_id = _safe_claim_node_id(
            claim.artifact_id, claim.claim_id, matcher=matcher
        )
        claim_nodes[key] = node
        attrs: dict[str, Any] = {
            "prov:type": _qname("cerebro:Claim"),
            "cerebro:artifact_id": safe_artifact_id,
            "cerebro:claim_id": safe_claim_id,
            "cerebro:support_status": claim.status,
            "cerebro:evaluator_id": matcher.redact_text(claim.evaluator_id),
            "cerebro:evaluator_version": matcher.redact_text(claim.evaluator_version),
            "cerebro:producer_kind": claim.producer_kind,
        }
        if claim.absent_evidence_reason is not None:
            attrs["cerebro:absent_evidence_reason"] = claim.absent_evidence_reason
        entities[node] = attrs
    return entities, claim_nodes


def _index_relations(
    prefix: str, items: Sequence[dict[str, str]]
) -> dict[str, dict[str, str]]:
    return {f"_:{prefix}{idx}": rel for idx, rel in enumerate(items, start=1)}


def _json_string_ids(raw: object) -> list[str]:
    if not isinstance(raw, list):
        return []
    return sorted({item for item in raw if isinstance(item, str)})


def _count_relations_bounded(
    *,
    evidence_rows: Sequence[AgentEvidence],
    claims: Sequence[AgentClaimSupport],
    attempts: Sequence[AgentTaskAttempt],
    tasks: Sequence[AgentRunTask],
    node_maps: Mapping[str, Any],
) -> int:
    invocation_nodes: Mapping[str, str] = node_maps["invocations"]
    report_nodes: Mapping[str, str] = node_maps["reports"]
    artifact_nodes = {**node_maps["snapshots"], **report_nodes}
    evidence_nodes: Mapping[str, str] = node_maps["evidence"]
    agent_nodes: Mapping[str, str] = node_maps["agents"]
    tasks_by_id = {task.task_id: task for task in tasks}

    total = len(report_nodes)
    for ev in evidence_rows:
        if (
            ev.producer_tool_invocation_id is not None
            and ev.producer_tool_invocation_id in invocation_nodes
        ):
            total += 1
        if ev.snapshot_artifact_id in artifact_nodes:
            total += 1
        total += sum(
            1
            for parent_id in _json_string_ids(ev.parent_evidence_ids)
            if parent_id != ev.evidence_id and parent_id in evidence_nodes
        )
    for claim in claims:
        if claim.artifact_id in report_nodes:
            total += 1
        total += sum(
            1
            for ev_id in _json_string_ids(claim.evidence_ids)
            if ev_id in evidence_nodes
        )
    for attempt in attempts:
        task = tasks_by_id.get(attempt.task_id)
        worker_type = (
            task.assigned_worker_type.strip(_ASCII_WHITESPACE)
            if task is not None and task.assigned_worker_type
            else ""
        )
        if worker_type and worker_type in agent_nodes:
            total += 1
    return total


def _build_evidence_relations(
    evidence_rows: Sequence[AgentEvidence],
    *,
    evidence_nodes: Mapping[str, str],
    invocation_nodes: Mapping[str, str],
    artifact_nodes: Mapping[str, str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    wgb: list[dict[str, str]] = []
    wdf: list[dict[str, str]] = []
    for ev in sorted(evidence_rows, key=lambda row: row.evidence_id):
        ev_node = evidence_nodes[ev.evidence_id]
        inv_id = ev.producer_tool_invocation_id
        if inv_id is not None and inv_id in invocation_nodes:
            wgb.append(
                {"prov:entity": ev_node, "prov:activity": invocation_nodes[inv_id]}
            )
        source_node = artifact_nodes.get(ev.snapshot_artifact_id)
        if source_node is not None:
            wdf.append(
                {"prov:generatedEntity": ev_node, "prov:usedEntity": source_node}
            )
        wdf.extend(
            {
                "prov:generatedEntity": ev_node,
                "prov:usedEntity": evidence_nodes[parent_id],
            }
            for parent_id in _json_string_ids(ev.parent_evidence_ids)
            if parent_id != ev.evidence_id and parent_id in evidence_nodes
        )
    return wgb, wdf


def _build_claim_relations(
    claims: Sequence[AgentClaimSupport],
    *,
    claim_nodes: Mapping[tuple[str, str], str],
    report_nodes: Mapping[str, str],
    evidence_nodes: Mapping[str, str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    had_member: list[dict[str, str]] = []
    wib: list[dict[str, str]] = []
    for claim in sorted(claims, key=lambda row: (row.artifact_id, row.claim_id)):
        claim_node = claim_nodes[(claim.artifact_id, claim.claim_id)]
        report_node = report_nodes.get(claim.artifact_id)
        if report_node is not None:
            had_member.append(
                {"prov:collection": report_node, "prov:entity": claim_node}
            )
        wib.extend(
            {
                "prov:influencee": claim_node,
                "prov:influencer": evidence_nodes[ev_id],
            }
            for ev_id in _json_string_ids(claim.evidence_ids)
            if ev_id in evidence_nodes
        )
    return had_member, wib


def _build_attempt_relations(
    attempts: Sequence[AgentTaskAttempt],
    tasks: Sequence[AgentRunTask],
    *,
    attempt_nodes: Mapping[str, str],
    agent_nodes: Mapping[str, str],
) -> list[dict[str, str]]:
    tasks_by_id = {task.task_id: task for task in tasks}
    waw: list[dict[str, str]] = []
    for attempt in sorted(attempts, key=lambda row: row.attempt_id):
        task = tasks_by_id.get(attempt.task_id)
        worker_type = (
            task.assigned_worker_type.strip(_ASCII_WHITESPACE)
            if task is not None and task.assigned_worker_type
            else ""
        )
        if worker_type and worker_type in agent_nodes:
            waw.append(
                {
                    "prov:activity": attempt_nodes[attempt.attempt_id],
                    "prov:agent": agent_nodes[worker_type],
                }
            )
    return waw


def _build_relations(
    *,
    evidence_rows: Sequence[AgentEvidence],
    claims: Sequence[AgentClaimSupport],
    attempts: Sequence[AgentTaskAttempt],
    tasks: Sequence[AgentRunTask],
    node_maps: Mapping[str, Any],
) -> dict[str, dict[str, dict[str, str]]]:
    report_nodes: Mapping[str, str] = node_maps["reports"]
    artifact_nodes = {**node_maps["snapshots"], **report_nodes}
    wgb, wdf = _build_evidence_relations(
        evidence_rows,
        evidence_nodes=node_maps["evidence"],
        invocation_nodes=node_maps["invocations"],
        artifact_nodes=artifact_nodes,
    )
    run_node: str = node_maps["run"]
    wgb.extend(
        {"prov:entity": report_nodes[report_id], "prov:activity": run_node}
        for report_id in sorted(report_nodes)
    )
    had_member, wib = _build_claim_relations(
        claims,
        claim_nodes=node_maps["claims"],
        report_nodes=report_nodes,
        evidence_nodes=node_maps["evidence"],
    )
    waw = _build_attempt_relations(
        attempts,
        tasks,
        attempt_nodes=node_maps["attempts"],
        agent_nodes=node_maps["agents"],
    )
    return {
        key: _index_relations(rel_prefix, items)
        for key, rel_prefix, items in (
            ("wasGeneratedBy", "wgb", wgb),
            ("wasDerivedFrom", "wdf", wdf),
            ("hadMember", "hm", had_member),
            ("wasInfluencedBy", "wib", wib),
            ("wasAssociatedWith", "waw", waw),
        )
        if items
    }


def build_run_provenance(
    records: RunProvenanceRecords,
    *,
    known_secret_values: frozenset[str] = frozenset(),
    max_nodes: int | None = None,
    max_edges: int | None = None,
) -> dict[str, Any]:
    """Project loaded rows of one run into a W3C PROV-JSON document.

    Raises:
        ValueError: Any row belongs to another run or organization.
        ProvenanceTooLargeError: The node or edge count exceeds the configured limit.
    """
    _validate_run_scope(records)
    node_limit = MAX_PROVENANCE_NODES if max_nodes is None else max_nodes
    edge_limit = MAX_PROVENANCE_EDGES if max_edges is None else max_edges
    matcher = _SecretMatcher.build(known_secret_values)

    tasks = _dedupe_by(records.tasks, "task_id")
    attempts = _dedupe_by(records.attempts, "attempt_id")
    tool_invocations = _dedupe_by(records.tool_invocations, "tool_invocation_id")
    artifacts = _dedupe_by(records.artifacts, "artifact_id")
    evidence_rows = _dedupe_by(records.evidence, "evidence_id")

    artifacts_by_id = {artifact.artifact_id: artifact for artifact in artifacts}
    scoped_claim_rows = [
        row
        for row in records.claim_supports
        if row.artifact_id in artifacts_by_id
        and artifacts_by_id[row.artifact_id].kind != SNAPSHOT_ARTIFACT_KIND
    ]
    claims = _latest_claim_supports(scoped_claim_rows)

    snapshot_ids = {ev.snapshot_artifact_id for ev in evidence_rows}
    claim_artifact_ids = {claim.artifact_id for claim in claims}
    snapshots, reports = _classify_artifacts(
        artifacts,
        snapshot_ids=snapshot_ids,
        claim_artifact_ids=claim_artifact_ids,
    )
    agents, agent_nodes = _build_agents(
        records.run,
        records.config_snapshot,
        tasks,
        matcher=matcher,
    )

    counts = {
        "runs": 1,
        "attempts": len(attempts),
        "tool_invocations": len(tool_invocations),
        "snapshots": len(snapshots),
        "reports": len(reports),
        "evidence": len(evidence_rows),
        "claims": len(claims),
        "agents": len(agents),
    }
    total_nodes = sum(counts.values())
    counts["total"] = total_nodes
    if total_nodes > node_limit:
        raise ProvenanceTooLargeError(
            limit=node_limit, total_nodes=total_nodes, counts=counts
        )

    scoped_task_ids = frozenset(task.task_id for task in tasks)
    activities, run_node, attempt_nodes, invocation_nodes = _build_activities(
        records.run,
        attempts,
        tool_invocations,
        scoped_task_ids=scoped_task_ids,
        matcher=matcher,
    )
    artifact_entities, snapshot_nodes, report_nodes = _build_artifact_entities(
        snapshots, reports, matcher=matcher
    )
    evidence_entities, evidence_nodes = _build_evidence_entities(
        evidence_rows,
        artifacts_by_id=artifacts_by_id,
        matcher=matcher,
    )
    claim_entities, claim_nodes = _build_claim_entities(claims, matcher=matcher)
    entities = {**artifact_entities, **evidence_entities, **claim_entities}

    node_maps: dict[str, Any] = {
        "run": run_node,
        "attempts": attempt_nodes,
        "invocations": invocation_nodes,
        "snapshots": snapshot_nodes,
        "reports": report_nodes,
        "evidence": evidence_nodes,
        "claims": claim_nodes,
        "agents": agent_nodes,
    }
    total_edges = _count_relations_bounded(
        evidence_rows=evidence_rows,
        claims=claims,
        attempts=attempts,
        tasks=tasks,
        node_maps=node_maps,
    )
    if total_edges > edge_limit:
        edge_counts = {**counts, "edges": total_edges}
        raise ProvenanceTooLargeError(
            limit=edge_limit,
            total_nodes=total_nodes,
            counts=edge_counts,
            message=(
                f"Run provenance exceeds maximum of {edge_limit} edges ({total_edges})"
            ),
        )
    relations = _build_relations(
        evidence_rows=evidence_rows,
        claims=claims,
        attempts=attempts,
        tasks=tasks,
        node_maps=node_maps,
    )

    doc: dict[str, Any] = {"prefix": {"cerebro": PROV_CEREBRO_NS}}
    if activities:
        doc["activity"] = activities
    if entities:
        doc["entity"] = entities
    if agents:
        doc["agent"] = agents
    doc.update(relations)
    return doc


async def load_run_provenance_records(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID | str,
    max_nodes: int | None = None,
    max_edges: int | None = None,
) -> RunProvenanceRecords | None:
    """Load one tenant-scoped run's rows, enforcing node and edge caps first."""
    limit = MAX_PROVENANCE_NODES if max_nodes is None else max_nodes
    edge_limit = MAX_PROVENANCE_EDGES if max_edges is None else max_edges
    return await load_run_provenance_records_with_limit(
        session,
        run_id=run_id,
        organization_id=organization_id,
        limit=limit,
        edge_limit=edge_limit,
    )


__all__ = [
    "MAX_PROVENANCE_EDGES",
    "MAX_PROVENANCE_NODES",
    "OMITTED_PROVENANCE_FIELDS",
    "PROV_CEREBRO_NS",
    "PROV_JSON_TOP_LEVEL_KEYS",
    "ProvenanceSnapshotIsolationError",
    "ProvenanceTooLargeError",
    "RunProvenanceRecords",
    "build_run_provenance",
    "load_run_provenance_records",
]
