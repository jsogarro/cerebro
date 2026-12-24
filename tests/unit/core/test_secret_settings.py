"""Tests for the shared configured secret collector."""

from __future__ import annotations

import pytest


def test_every_password_key_secret_token_settings_field_is_covered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import Settings, settings
    from src.core.secret_settings import SECRET_SETTING_NAMES, configured_secret_values

    suffixes = ("_PASSWORD", "_KEY", "_SECRET", "_TOKEN")
    expected_fields = {
        name
        for name in Settings.model_fields
        if any(name.endswith(suffix) for suffix in suffixes)
    }
    assert expected_fields, "Expected Settings to declare secret-like fields"
    missing = expected_fields - set(SECRET_SETTING_NAMES)
    assert not missing, (
        f"Settings secret fields missing from collector: {sorted(missing)}"
    )

    # Verify each field's runtime value is actually returned by configured_secret_values().
    for idx, field_name in enumerate(sorted(expected_fields)):
        sentinel = f"sentinel-{field_name.lower()}-{idx:02d}"
        monkeypatch.setattr(settings, field_name, sentinel)
        monkeypatch.delenv(field_name, raising=False)

    collected = configured_secret_values()
    for idx, field_name in enumerate(sorted(expected_fields)):
        sentinel = f"sentinel-{field_name.lower()}-{idx:02d}"
        assert sentinel in collected, f"Field {field_name} was not collected"


def test_configured_secret_values_includes_db_and_redis_passwords_across_consumers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api.services.evidence_service import _configured_secrets
    from src.core.otel import _default_secret_values
    from src.core.secret_settings import configured_secret_values

    monkeypatch.setenv("DB_PASSWORD", "shared-db-password-9911")
    monkeypatch.setenv("REDIS_PASSWORD", "shared-redis-password-8822")

    shared = configured_secret_values()
    assert "shared-db-password-9911" in shared
    assert "shared-redis-password-8822" in shared

    evidence_vals = set(_configured_secrets().values())
    assert "shared-db-password-9911" in evidence_vals
    assert "shared-redis-password-8822" in evidence_vals

    otel_vals = _default_secret_values()
    assert "shared-db-password-9911" in otel_vals
    assert "shared-redis-password-8822" in otel_vals


def test_url_password_with_boundary_whitespace_is_redacted_across_all_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api.services.evidence_service import _configured_secrets
    from src.core import otel
    from src.core.acquisition.resolution import resolve_redacted_excerpt
    from src.core.claims._provenance_redaction import _SecretMatcher
    from src.core.config import settings
    from src.core.secret_settings import configured_secret_values

    pw_leading = " AbCd123"
    pw_trailing = "ZyXw987 "
    assert len(pw_leading) == 8
    assert len(pw_trailing) == 8

    monkeypatch.setattr(
        settings,
        "DATABASE_URL",
        "postgresql+asyncpg://user:%20AbCd123@db.internal/app",
    )
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(
        settings,
        "REDIS_URL",
        "redis://:ZyXw987%20@redis.internal:6379/0",
    )
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setattr(
        settings,
        "MAINTENANCE_DATABASE_URL",
        "postgresql+asyncpg://user:%20%20%20%20%20%20%20%20@db.internal/app",
    )
    monkeypatch.delenv("MAINTENANCE_DATABASE_URL", raising=False)

    collected = configured_secret_values()
    assert pw_leading in collected
    assert pw_trailing in collected
    assert "        " not in collected
    assert "%20" * 8 not in collected

    # Evidence path
    evidence_secrets = frozenset(_configured_secrets().values())
    assert pw_leading in evidence_secrets
    assert pw_trailing in evidence_secrets
    assert (
        resolve_redacted_excerpt(
            "char:0-8", pw_leading.encode("utf-8"), known_secret_values=evidence_secrets
        )
        == "[REDACTED]"
    )
    assert (
        resolve_redacted_excerpt(
            "char:0-8",
            pw_trailing.encode("utf-8"),
            known_secret_values=evidence_secrets,
        )
        == "[REDACTED]"
    )

    # Provenance path
    matcher = _SecretMatcher.build(collected)
    assert matcher.redact_text(f"char:0-8|v={pw_leading}") == "char:0-8|v=[REDACTED]"
    assert matcher.redact_text(f"char:0-8|v={pw_trailing}") == "char:0-8|v=[REDACTED]"

    # OTel path
    otel_secrets = otel._default_secret_values()
    assert pw_leading in otel_secrets
    assert pw_trailing in otel_secrets
    assert otel._redact_string(pw_leading, otel_secrets) == "[REDACTED]"
    assert otel._redact_string(pw_trailing, otel_secrets) == "[REDACTED]"


def test_encoded_blank_and_short_url_passwords_are_not_admitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from src.core.secret_settings import (
        SECRET_SETTING_NAMES,
        SECRET_URL_SETTING_NAMES,
        configured_secret_map,
    )

    for env_name in (*SECRET_SETTING_NAMES, *SECRET_URL_SETTING_NAMES):
        monkeypatch.delenv(env_name, raising=False)

    # Blank percent-encoded and short (< 8 decoded chars) passwords across
    # SQLAlchemy URLs, Redis URLs, and query parameters must all be rejected.
    rejected_urls = (
        ("DATABASE_URL", "postgresql+asyncpg://user:%20%20%20@db.internal/app"),
        ("DATABASE_URL", "postgresql+asyncpg://user:a/b/@db.internal/app"),
        ("DATABASE_URL", "postgresql+asyncpg://user:a%2Fb%2F@db.internal/app"),
        (
            "DATABASE_URL",
            "postgresql+asyncpg://user@db.internal/app?password=%20%20%20",
        ),
        ("DATABASE_URL", "postgresql+asyncpg://user@db.internal/app?password=a%2Fb%2F"),
        ("REDIS_URL", "redis://:%20%20%20@redis.internal:6379/0"),
        ("REDIS_URL", "redis://:a%2Fb%2F@redis.internal:6379/0"),
        ("REDIS_URL", "redis://redis.internal:6379/0?password=%20%20%20"),
        ("REDIS_URL", "redis://redis.internal:6379/0?password=a%2Fb%2F"),
    )
    for field_name, url in rejected_urls:
        secret_map = configured_secret_map(SimpleNamespace(**{field_name: url}))
        assert secret_map == {}, f"Unexpectedly admitted secret for {url}: {secret_map}"

    # Positive control: >= 8-char decoded password with encoded characters is admitted.
    valid_map = configured_secret_map(
        SimpleNamespace(
            DATABASE_URL="postgresql+asyncpg://user:a%2Fb%2Fc%2Fd%2F@db.internal/app"
        )
    )
    assert "a/b/c/d/" in valid_map.values()
    assert "a%2Fb%2Fc%2Fd%2F" in valid_map.values()
