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
