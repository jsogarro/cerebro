"""Local offline sentence-transformer embedder for the passage library.

``sentence_transformers`` is imported lazily so the application starts without
the optional ``[vector]`` extra. Runtime embedding always loads strictly from
the local cache with remote code disabled and never falls back to hash vectors;
only :func:`pull_embedding_model` reaches the network.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from typing import Any, Final, Protocol

from src.models.db.library_passage import EMBEDDING_DIMENSIONS

DEFAULT_MODEL_NAME: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_REVISION: Final[str] = "fa97f6e7cb1a59073dff9e6b13e2715cf7475ac9"
DEFAULT_EMBEDDING_SPACE: Final[str] = f"{DEFAULT_MODEL_NAME}@{DEFAULT_MODEL_REVISION}"

_MODEL_LOCK = threading.Lock()
_LOADED_MODELS: dict[tuple[str, str], Any] = {}


class EmbedderUnavailableError(RuntimeError):
    """Raised when the local embedding package or cached model is unavailable."""


class PassageEmbedder(Protocol):
    """Contract for turning passage text batches into unit-length dense vectors."""

    embedding_space: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _normalize_unit_vectors(
    raw_vectors: Sequence[Sequence[float]], *, dimensions: int = EMBEDDING_DIMENSIONS
) -> list[list[float]]:
    normalized: list[list[float]] = []
    for raw in raw_vectors:
        vec = [float(x) for x in raw]
        if len(vec) != dimensions:
            raise EmbedderUnavailableError(
                f"embedder returned {len(vec)} dimensions; expected {dimensions}"
            )
        if not all(math.isfinite(x) for x in vec):
            raise EmbedderUnavailableError("embedder returned non-finite vector values")
        norm = math.sqrt(sum(x * x for x in vec))
        if norm <= 0.0:
            raise EmbedderUnavailableError("embedder returned a zero-norm vector")
        normalized.append([x / norm for x in vec])
    return normalized


def _import_sentence_transformer() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbedderUnavailableError(
            "sentence-transformers is not installed; install the 'vector' extra"
        ) from exc
    return SentenceTransformer


def _load_offline_model(model_name: str, revision: str) -> Any:
    key = (model_name, revision)
    cached = _LOADED_MODELS.get(key)
    if cached is not None:
        return cached
    with _MODEL_LOCK:
        cached = _LOADED_MODELS.get(key)
        if cached is not None:
            return cached
        cls = _import_sentence_transformer()
        try:
            model = cls(
                model_name,
                revision=revision,
                trust_remote_code=False,
                local_files_only=True,
            )
        except Exception as exc:
            raise EmbedderUnavailableError(
                f"cached model {model_name}@{revision} is unavailable offline"
            ) from exc
        _LOADED_MODELS[key] = model
        return model


class LocalSentenceTransformerEmbedder:
    """Offline-only local embedder returning unit-length 384-d vectors."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        revision: str = DEFAULT_MODEL_REVISION,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.embedding_space = f"{model_name}@{revision}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = _load_offline_model(self.model_name, self.revision)
        try:
            encoded = model.encode(
                list(texts),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except EmbedderUnavailableError:
            raise
        except Exception as exc:
            raise EmbedderUnavailableError(
                f"embedding inference failed: {type(exc).__name__}"
            ) from exc
        raw_list = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
        return _normalize_unit_vectors(raw_list, dimensions=EMBEDDING_DIMENSIONS)


def default_embedder() -> LocalSentenceTransformerEmbedder:
    """Return the default offline local embedder."""
    return LocalSentenceTransformerEmbedder()


def pull_embedding_model(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    revision: str = DEFAULT_MODEL_REVISION,
) -> str:
    """Download and cache the pinned model revision locally (owner CLI command only)."""
    cls = _import_sentence_transformer()
    try:
        cls(
            model_name,
            revision=revision,
            trust_remote_code=False,
            local_files_only=False,
        )
    except Exception as exc:
        raise EmbedderUnavailableError(
            f"failed to download model {model_name}@{revision}: {type(exc).__name__}"
        ) from exc
    return f"{model_name}@{revision}"


__all__ = [
    "DEFAULT_EMBEDDING_SPACE",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_MODEL_REVISION",
    "EMBEDDING_DIMENSIONS",
    "EmbedderUnavailableError",
    "LocalSentenceTransformerEmbedder",
    "PassageEmbedder",
    "default_embedder",
    "pull_embedding_model",
]
