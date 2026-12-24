"""Shared collector for configured secret values across redaction surfaces."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Final
from urllib.parse import quote, quote_plus, unquote, unquote_plus, urlsplit

from sqlalchemy.engine.url import make_url
from sqlalchemy.exc import ArgumentError

from src.core.contracts.redaction import MIN_REDACTABLE_SECRET_LENGTH

SECRET_SETTING_NAMES: Final[tuple[str, ...]] = (
    "SECRET_KEY",
    "JWT_SECRET_KEY",
    "DOCUMENT_ENCRYPTION_KEY",
    "MEMORY_ENCRYPTION_KEY",
    "DB_PASSWORD",
    "REDIS_PASSWORD",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "TAVILY_API_KEY",
    "PERPLEXITY_API_KEY",
    "OPENALEX_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "TOOL_BOUNDARY_REPLAY_HMAC_KEY",
)

_COMMA_DELIMITED_SECRET_SETTINGS: Final[frozenset[str]] = frozenset(
    {"DOCUMENT_ENCRYPTION_KEY", "MEMORY_ENCRYPTION_KEY"}
)

SECRET_URL_SETTING_NAMES: Final[tuple[str, ...]] = (
    "DATABASE_URL",
    "MAINTENANCE_DATABASE_URL",
    "EVAL_RUN_DATABASE_URL",
    "REDIS_URL",
)

_URL_PASSWORD_QUERY_KEYS: Final[frozenset[str]] = frozenset(
    {"password", "passwd", "pwd", "sslpassword", "ssl_password"}
)

_REDIS_URL_SCHEMES: Final[frozenset[str]] = frozenset({"redis", "rediss", "unix"})


def _is_redactable_password(decoded: str) -> bool:
    return bool(decoded.strip()) and len(decoded) >= MIN_REDACTABLE_SECRET_LENGTH


def _add_password_variants(
    candidates: dict[str, None], decoded: str, *, include_plus: bool = False
) -> None:
    if not _is_redactable_password(decoded):
        return
    candidates[decoded] = None
    candidates[quote(decoded, safe="")] = None
    candidates[quote(decoded, safe=" +")] = None
    if include_plus:
        candidates[quote_plus(decoded, safe="")] = None


def _add_raw_query_value_variants(candidates: dict[str, None], raw_value: str) -> None:
    decoded = unquote(raw_value)
    decoded_plus = unquote_plus(raw_value)
    if _is_redactable_password(decoded) or _is_redactable_password(decoded_plus):
        candidates[raw_value] = None
    _add_password_variants(candidates, decoded, include_plus=True)
    if decoded_plus != decoded:
        _add_password_variants(candidates, decoded_plus, include_plus=True)


def _raw_sqlalchemy_password(raw_url: str, decoded_password: str) -> str | None:
    if "://" not in raw_url:
        return None
    after_scheme = raw_url.split("://", 1)[1]
    colon = after_scheme.find(":")
    slash = after_scheme.find("/")
    if colon == -1 or (slash != -1 and colon > slash):
        return None
    candidate, sep, _ = after_scheme[colon + 1 :].partition("@")
    if not sep:
        return None
    return candidate if unquote(candidate) == decoded_password else None


def _raw_sqlalchemy_query(
    raw_url: str, *, has_userinfo: bool, has_password: bool
) -> str:
    if "://" not in raw_url:
        return ""
    remainder = raw_url.split("://", 1)[1]
    if has_password:
        colon = remainder.find(":")
        if colon != -1:
            remainder = remainder[colon + 1 :].partition("@")[2]
    elif has_userinfo:
        delims = [i for i in (remainder.find("/"), remainder.find("?")) if i != -1]
        authority = remainder[: min(delims)] if delims else remainder
        at_index = authority.rfind("@")
        if at_index != -1:
            remainder = remainder[at_index + 1 :]
    _, sep, query = remainder.partition("?")
    return query if sep else ""


def _add_query_password_values(
    candidates: dict[str, None], query: Mapping[str, str | tuple[str, ...]]
) -> None:
    for key, value in query.items():
        if key.strip().lower() not in _URL_PASSWORD_QUERY_KEYS:
            continue
        items = (value,) if isinstance(value, str) else value
        for item in items:
            if isinstance(item, str):
                _add_password_variants(candidates, item, include_plus=True)


def _add_raw_query_password_candidates(
    candidates: dict[str, None], raw_query: str
) -> None:
    if not raw_query:
        return
    for item in raw_query.split("&"):
        matched_full = False
        if "=" in item:
            raw_key, raw_value = item.split("=", 1)
            if (
                raw_value
                and unquote_plus(raw_key).strip().lower() in _URL_PASSWORD_QUERY_KEYS
            ):
                _add_raw_query_value_variants(candidates, raw_value)
                matched_full = True
        if ";" in item:
            sub_items = item.split(";")[1:] if matched_full else item.split(";")
            for sub in sub_items:
                if "=" not in sub:
                    continue
                sub_key, sub_value = sub.split("=", 1)
                if (
                    sub_value
                    and unquote_plus(sub_key).strip().lower()
                    in _URL_PASSWORD_QUERY_KEYS
                ):
                    _add_raw_query_value_variants(candidates, sub_value)


def _collect_urlsplit_passwords(candidates: dict[str, None], stripped: str) -> None:
    try:
        split_url = urlsplit(stripped)
    except ValueError:
        return
    if split_url.password:
        decoded_pw = unquote(split_url.password)
        if _is_redactable_password(decoded_pw):
            candidates[split_url.password] = None
            _add_password_variants(candidates, decoded_pw)
    _add_raw_query_password_candidates(candidates, split_url.query)


def _collect_sqlalchemy_url_passwords(
    candidates: dict[str, None], stripped: str
) -> bool:
    try:
        sa_url = make_url(stripped)
    except (ArgumentError, ValueError):
        return False
    if sa_url.password and _is_redactable_password(sa_url.password):
        _add_password_variants(candidates, sa_url.password)
        raw_pw = _raw_sqlalchemy_password(stripped, sa_url.password)
        if raw_pw:
            candidates[raw_pw] = None
    _add_query_password_values(candidates, sa_url.query)
    raw_query = _raw_sqlalchemy_query(
        stripped,
        has_userinfo=sa_url.username is not None or sa_url.password is not None,
        has_password=sa_url.password is not None,
    )
    _add_raw_query_password_candidates(candidates, raw_query)
    return True


def _url_password_candidates(raw: str) -> tuple[str, ...]:
    stripped = raw.strip()
    if not stripped or "://" not in stripped:
        return ()
    candidates: dict[str, None] = {}
    scheme = stripped.split("://", 1)[0].lower()
    if scheme in _REDIS_URL_SCHEMES:
        _collect_urlsplit_passwords(candidates, stripped)
        return tuple(candidates)

    if not _collect_sqlalchemy_url_passwords(candidates, stripped):
        _collect_urlsplit_passwords(candidates, stripped)
    return tuple(candidates)


def _resolve_settings(settings_obj: Any | None) -> Any | None:
    if settings_obj is not None:
        return settings_obj
    try:
        from src.core.config import settings
    except (ImportError, ValueError, AttributeError):
        return None
    else:
        return settings


def _add_setting_secrets(secrets: dict[str, str], cfg: Any | None, name: str) -> None:
    comma_delimited = name in _COMMA_DELIMITED_SECRET_SETTINGS
    idx = 0
    cfg_val = getattr(cfg, name, None) if cfg is not None else None
    for raw in (cfg_val, os.getenv(name)):
        if not isinstance(raw, str):
            continue
        parts = raw.split(",") if comma_delimited else (raw,)
        for part in parts:
            candidate = part.strip()
            if len(candidate) >= MIN_REDACTABLE_SECRET_LENGTH:
                secrets[name if idx == 0 else f"{name}:{idx}"] = candidate
                idx += 1


def _add_url_password_secrets(
    secrets: dict[str, str], cfg: Any | None, name: str
) -> None:
    idx = 0
    cfg_val = getattr(cfg, name, None) if cfg is not None else None
    for raw in (cfg_val, os.getenv(name)):
        if not isinstance(raw, str):
            continue
        for candidate in _url_password_candidates(raw):
            if candidate.strip() and len(candidate) >= MIN_REDACTABLE_SECRET_LENGTH:
                key = f"{name}:password" if idx == 0 else f"{name}:password:{idx}"
                secrets[key] = candidate
                idx += 1


def configured_secret_map(settings_obj: Any | None = None) -> dict[str, str]:
    """Collect configured secret values keyed by setting name for redaction."""
    cfg = _resolve_settings(settings_obj)
    secrets: dict[str, str] = {}
    for name in SECRET_SETTING_NAMES:
        _add_setting_secrets(secrets, cfg, name)
    for name in SECRET_URL_SETTING_NAMES:
        _add_url_password_secrets(secrets, cfg, name)
    return secrets


def configured_secret_values(settings_obj: Any | None = None) -> frozenset[str]:
    """Return all configured secret values eligible for value-based redaction."""
    return frozenset(configured_secret_map(settings_obj).values())


__all__ = [
    "SECRET_SETTING_NAMES",
    "SECRET_URL_SETTING_NAMES",
    "configured_secret_map",
    "configured_secret_values",
]
