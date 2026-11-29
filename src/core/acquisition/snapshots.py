"""The quarantined store holding verbatim acquired bytes.

The redaction contract describes this store precisely: **unredacted at rest,
redacted on every read that leaves it**. It is the one place in the system that
deliberately holds unscrubbed external content, and it holds it because
everything evidential depends on it — ``snapshot_digest`` hashes these bytes,
and every locator's offsets are taken over them. Scrubbing here would change
what a source is recorded as having said *and* silently move every citation.

Three properties, each doing one job:

**Content addressing.** A snapshot's name is its own digest, so the same bytes
always land at the same address and different bytes never can. This is what
makes ``Evidence.content_sha256`` verifiable years later against nothing but
the file's own name.

**Write-once.** A stored snapshot is made read-only, and a second ``put`` of
identical content is a no-op rather than a rewrite. A snapshot that could be
edited in place would let every locator citing it silently come to mean
something else, which is exactly the failure the immutability requirement
exists to prevent.

**A read that refuses to leave the store.** ``storage_uri`` is read back out of
a database row. Opening whatever path that column happens to contain would turn
any write to it into an arbitrary file read, so ``get`` resolves the path and
refuses anything that is not inside this store's own root — and then re-checks
the digest, so tampering that got past the filesystem is caught *before* the
bytes are used as evidence rather than after a locator has resolved against
them.
"""

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Final, Protocol, final, runtime_checkable
from urllib.parse import unquote, urlparse

from src.core.contracts.redaction import snapshot_digest

__all__ = [
    "UPLOADED_DOCUMENT_URI_PREFIX",
    "FilesystemSnapshotStore",
    "SnapshotIntegrityError",
    "SnapshotNotFoundError",
    "SnapshotStorageUnavailableError",
    "SnapshotStore",
    "SourcePurgedError",
    "verify_snapshot_storage",
]

UPLOADED_DOCUMENT_URI_PREFIX: Final[str] = "uploaded-document://"

_READ_ONLY = 0o444
_DIRECTORY = 0o755


class SnapshotStorageUnavailableError(RuntimeError):
    """Raised when snapshot storage is missing, ephemeral in production, or unwritable."""


def _is_temp_path(resolved: Path) -> bool:
    temp_roots = {
        Path("/tmp").resolve(),  # nosec B108 - checking to forbid ephemeral temp storage
        Path("/var/tmp").resolve(),  # nosec B108
        Path(tempfile.gettempdir()).resolve(),
    }
    return any(
        resolved == temp_root or resolved.is_relative_to(temp_root)
        for temp_root in temp_roots
    )


def verify_snapshot_storage(
    root: Path,
    *,
    require_existing: bool = False,
    forbid_temp: bool = False,
) -> Path:
    """Verify ``root`` is a readable, writable, non-ephemeral snapshot directory."""
    resolved = Path(root).expanduser().resolve()
    if forbid_temp and _is_temp_path(resolved):
        raise SnapshotStorageUnavailableError(
            f"snapshot storage {resolved} points to temporary storage; "
            "mount a persistent volume for SOURCE_SNAPSHOT_DIR"
        )
    if require_existing:
        if not resolved.exists() or not resolved.is_dir():
            raise SnapshotStorageUnavailableError(
                f"snapshot storage directory {resolved} does not exist"
            )
    else:
        try:
            resolved.mkdir(parents=True, exist_ok=True, mode=_DIRECTORY)
        except OSError as error:
            raise SnapshotStorageUnavailableError(
                f"snapshot storage directory {resolved} cannot be created: {error}"
            ) from error
        if not resolved.is_dir():
            raise SnapshotStorageUnavailableError(
                f"snapshot storage path {resolved} is not a directory"
            )

    try:
        os.listdir(resolved)
        with tempfile.NamedTemporaryFile(
            dir=resolved, prefix=".probe-", delete=True
        ) as probe:
            probe.flush()
    except OSError as error:
        raise SnapshotStorageUnavailableError(
            f"snapshot storage directory {resolved} is not writable: {error}"
        ) from error
    return resolved


class SnapshotIntegrityError(ValueError):
    """Raised when a snapshot is not the content its address claims.

    Covers both a digest that disagrees with the stored bytes and a
    ``storage_uri`` that does not name a location inside the store. Both mean
    the same thing to a caller: the bytes in hand cannot be trusted to be the
    ones the evidence was taken over, so nothing may be resolved against them.
    """


class SnapshotNotFoundError(LookupError):
    """Raised when no snapshot is stored at a well-formed, in-store address."""


class SourcePurgedError(SnapshotNotFoundError):
    """Raised when an uploaded document backing evidence has been deleted, expired, or erased."""


@runtime_checkable
class SnapshotStore(Protocol):
    """Immutable storage for verbatim acquired bytes."""

    def put(self, data: bytes) -> str:
        """Store ``data`` immutably and return its ``storage_uri``."""
        ...

    def get(self, storage_uri: str) -> bytes:
        """Return the verbatim bytes stored at ``storage_uri``."""
        ...


@final
class FilesystemSnapshotStore:
    """A content-addressed snapshot store over a local directory tree.

    Layout is ``<root>/<first two hex digits>/<full digest>``. The fan-out
    keeps a single directory from accumulating every snapshot a deployment ever
    took; nothing else depends on it, so a different backend can address
    content however it likes.
    """

    __slots__ = ("_root",)

    def __init__(self, *, root: Path) -> None:
        self._root = Path(root).resolve()

    @property
    def root(self) -> Path:
        return self._root

    def verify_ready(
        self,
        *,
        require_existing: bool = False,
        forbid_temp: bool = False,
        expected_uris: Iterable[str] = (),
    ) -> None:
        """Verify storage writability and optional expected snapshot URIs."""
        verify_snapshot_storage(
            self._root,
            require_existing=require_existing,
            forbid_temp=forbid_temp,
        )
        for uri in expected_uris:
            self.get(uri)

    def put(self, data: bytes) -> str:
        """Store ``data`` under its own digest and return its ``storage_uri``.

        Storing identical bytes again is a no-op that returns the same URI:
        content addressing makes a rewrite pointless, and *not* rewriting is
        what keeps an existing snapshot immutable even against a caller that
        re-acquires the same source.

        Raises:
            ValueError: ``data`` is empty. A zero-byte snapshot resolves no
                locator at all, so admitting one only defers the failure to a
                point where it reads as missing evidence rather than as a
                failed acquisition.
            SnapshotIntegrityError: A file already occupies this address with
                different content, which content addressing makes impossible
                and therefore means the store is corrupt.
        """

        if not isinstance(data, bytes | bytearray):
            raise TypeError("a snapshot is stored as the bytes that were acquired")
        if not data:
            raise ValueError(
                "refusing to store an empty snapshot; it can never resolve a "
                "locator, so it is a failed acquisition rather than a source"
            )

        digest = snapshot_digest(bytes(data))
        path = self._path_for(digest)
        if path.exists():
            existing = path.read_bytes()
            if existing != data:
                raise SnapshotIntegrityError(
                    f"snapshot {digest} already exists holding different bytes; "
                    "the store is corrupt and no locator over it can be trusted"
                )
            return _to_uri(path)

        path.parent.mkdir(parents=True, exist_ok=True, mode=_DIRECTORY)
        self._write_once(path, bytes(data))
        return _to_uri(path)

    def get(self, storage_uri: str, *, max_bytes: int | None = None) -> bytes:
        """Return the verbatim bytes at ``storage_uri``, or refuse.

        Raises:
            SnapshotIntegrityError: The URI is not a ``file://`` location
                inside this store, the stored file exceeds ``max_bytes``, or
                the stored bytes do not hash to the address they are stored at.
            SnapshotNotFoundError: Nothing is stored at that address.
        """

        path = self._resolve_uri(storage_uri)
        try:
            if max_bytes is not None and path.stat().st_size > max_bytes:
                raise SnapshotIntegrityError(
                    f"snapshot at {storage_uri!r} exceeds the {max_bytes}-byte "
                    "read limit; refusing to load it into memory"
                )
            data = path.read_bytes()
        except FileNotFoundError as error:
            raise SnapshotNotFoundError(
                f"no snapshot is stored at {storage_uri!r}"
            ) from error
        if max_bytes is not None and len(data) > max_bytes:
            raise SnapshotIntegrityError(
                f"snapshot at {storage_uri!r} exceeds the {max_bytes}-byte "
                "read limit; refusing to resolve it"
            )

        digest = snapshot_digest(data)
        if digest != path.name:
            raise SnapshotIntegrityError(
                f"snapshot at {storage_uri!r} does not hash to the address it is "
                f"stored at ({digest} != {path.name}); refusing to resolve "
                "evidence against content that has changed"
            )
        return data

    def _path_for(self, digest: str) -> Path:
        return self._root / digest[:2] / digest

    def _resolve_uri(self, storage_uri: str) -> Path:
        parsed = urlparse(storage_uri)
        if parsed.scheme != "file":
            raise SnapshotIntegrityError(
                f"{storage_uri!r} does not use the file scheme this store "
                "addresses; a snapshot is never fetched from a URI at read time"
            )
        candidate = Path(unquote(parsed.path)).resolve()
        if not candidate.is_relative_to(self._root):
            raise SnapshotIntegrityError(
                f"{storage_uri!r} resolves outside the snapshot store root "
                f"{self._root}; refusing to read it"
            )
        return candidate

    @staticmethod
    def _write_once(path: Path, data: bytes) -> None:
        """Write ``data`` and make it read-only, atomically.

        Written to a temporary file in the same directory and renamed, so a
        concurrent reader never observes a partial snapshot at an address whose
        name asserts a digest of the whole. ``os.replace`` is atomic within a
        filesystem; the temporary file is in the destination directory
        precisely to keep it one.
        """

        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, _READ_ONLY)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise


def _to_uri(path: Path) -> str:
    return f"file://{path}"
