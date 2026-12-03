"""Encryption helpers for memory data stored at rest."""

from __future__ import annotations

import os
from typing import Any

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

from src.utils.serialization import deserialize, serialize

ENCRYPTED_PAYLOAD_KEY = "__cerebro_encrypted__"
ENCRYPTED_TEXT_PREFIX = "fernet:"


class MemoryEncryption:
    """Fernet-backed encryption for persisted memory payloads."""

    def __init__(
        self, key: str | bytes | None = None, *, env_fallback: bool = True
    ) -> None:
        self._key = key or (
            os.getenv("MEMORY_ENCRYPTION_KEY") if env_fallback else None
        )
        self._fernet: Fernet | MultiFernet | None = None
        if self._key:
            raw = self._key.decode() if isinstance(self._key, bytes) else self._key
            keys = [Fernet(part.strip().encode()) for part in raw.split(",")]
            self._fernet = keys[0] if len(keys) == 1 else MultiFernet(keys)

    @property
    def enabled(self) -> bool:
        """Return whether memory encryption is configured."""

        return self._fernet is not None

    def encrypt_data(self, data: Any) -> dict[str, str] | Any:
        """Encrypt JSON-serializable data, or return it unchanged if disabled."""

        if self._fernet is None:
            return data
        token = self._fernet.encrypt(serialize(data)).decode("utf-8")
        return {ENCRYPTED_PAYLOAD_KEY: token}

    def decrypt_data(self, data: Any) -> Any:
        """Decrypt data produced by encrypt_data, or return plaintext unchanged."""

        if not self._is_encrypted_payload(data):
            return data
        if self._fernet is None:
            raise ValueError("MEMORY_ENCRYPTION_KEY is required to decrypt memory data")
        token = data[ENCRYPTED_PAYLOAD_KEY].encode("utf-8")
        try:
            return deserialize(self._fernet.decrypt(token))
        except InvalidToken as exc:
            raise ValueError("Invalid encrypted memory payload") from exc

    def encrypt_text(self, value: str | None) -> str | None:
        """Encrypt a string value, or return it unchanged if disabled."""

        if value is None or self._fernet is None:
            return value
        token = self._fernet.encrypt(value.encode()).decode("utf-8")
        return f"{ENCRYPTED_TEXT_PREFIX}{token}"

    def decrypt_text(self, value: str | None) -> str | None:
        """Decrypt a string produced by encrypt_text."""

        if value is None or not value.startswith(ENCRYPTED_TEXT_PREFIX):
            return value
        if self._fernet is None:
            raise ValueError("MEMORY_ENCRYPTION_KEY is required to decrypt memory text")
        token = value.removeprefix(ENCRYPTED_TEXT_PREFIX).encode("utf-8")
        try:
            return self._fernet.decrypt(token).decode("utf-8")
        except InvalidToken as exc:
            raise ValueError("Invalid encrypted memory text") from exc

    @staticmethod
    def _is_encrypted_payload(data: Any) -> bool:
        return (
            isinstance(data, dict)
            and set(data) == {ENCRYPTED_PAYLOAD_KEY}
            and isinstance(data[ENCRYPTED_PAYLOAD_KEY], str)
        )


class DocumentEncryptionUnavailable(RuntimeError):  # noqa: N818
    """No usable ``DOCUMENT_ENCRYPTION_KEY``; a disabled cipher would store plaintext."""


class MemoryEncryptionUnavailable(RuntimeError):  # noqa: N818
    """No usable ``MEMORY_ENCRYPTION_KEY``; a disabled cipher would store plaintext."""


def document_cipher() -> MemoryEncryption:
    """Return the cipher for uploaded-document columns, or fail closed."""
    from src.core.config import settings

    raw_key = (settings.DOCUMENT_ENCRYPTION_KEY or "").strip()
    if not raw_key:
        raise DocumentEncryptionUnavailable("DOCUMENT_ENCRYPTION_KEY is not set")
    try:
        cipher = MemoryEncryption(raw_key, env_fallback=False)
    except (TypeError, ValueError) as exc:
        raise DocumentEncryptionUnavailable(
            "DOCUMENT_ENCRYPTION_KEY is not a valid Fernet key"
        ) from exc
    if not cipher.enabled:
        raise DocumentEncryptionUnavailable("DOCUMENT_ENCRYPTION_KEY is not set")
    return cipher


def resolve_memory_encryption_key(config: Any | None = None) -> str:
    """Resolve the configured memory encryption key without inventing one."""
    if config is None:
        from src.core.config import settings

        config = settings
    return (
        getattr(config, "MEMORY_ENCRYPTION_KEY", "").strip()
        or os.getenv("MEMORY_ENCRYPTION_KEY", "").strip()
        or getattr(config, "DOCUMENT_ENCRYPTION_KEY", "").strip()
    )


def memory_cipher(config: Any | None = None) -> MemoryEncryption:
    """Return the fail-closed cipher for persisted memory payloads.

    Refuses to return an unencrypted cipher or invent an ephemeral key.
    """
    raw_key = resolve_memory_encryption_key(config)
    if not raw_key:
        raise MemoryEncryptionUnavailable("MEMORY_ENCRYPTION_KEY is not set")
    try:
        cipher = MemoryEncryption(raw_key, env_fallback=False)
    except (TypeError, ValueError) as exc:
        raise MemoryEncryptionUnavailable(
            "MEMORY_ENCRYPTION_KEY is not a valid Fernet key"
        ) from exc
    if not cipher.enabled:
        raise MemoryEncryptionUnavailable("MEMORY_ENCRYPTION_KEY is not set")
    return cipher


def require_memory_key(
    config: Any,
    *,
    require_encryption: bool | None = None,
) -> MemoryEncryption | None:
    """Validate memory encryption settings when any memory tier is enabled.

    In non-development environments (or when ``require_encryption=True``), a
    missing key raises ``MemoryEncryptionUnavailable`` to fail startup closed.
    An invalid key always fails closed regardless of environment.
    """
    any_enabled = bool(
        getattr(config, "WORKING_MEMORY_ENABLED", False)
        or getattr(config, "EPISODIC_MEMORY_ENABLED", False)
        or getattr(config, "SEMANTIC_MEMORY_ENABLED", False)
        or getattr(config, "PROCEDURAL_MEMORY_ENABLED", False)
    )
    if not any_enabled:
        return None

    raw_key = resolve_memory_encryption_key(config)
    if raw_key:
        return memory_cipher(config)

    must_encrypt = (
        require_encryption
        if require_encryption is not None
        else getattr(config, "ENVIRONMENT", "development")
        not in {"development", "test"}
    )
    if must_encrypt:
        raise MemoryEncryptionUnavailable(
            "MEMORY_ENCRYPTION_KEY (or DOCUMENT_ENCRYPTION_KEY) is required when memory is enabled"
        )
    return None


__all__ = [
    "DocumentEncryptionUnavailable",
    "MemoryEncryption",
    "MemoryEncryptionUnavailable",
    "document_cipher",
    "memory_cipher",
    "require_memory_key",
    "resolve_memory_encryption_key",
]
