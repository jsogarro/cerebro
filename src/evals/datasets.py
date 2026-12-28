"""Content-addressed evaluation datasets and local holdout custody."""

import getpass
import hashlib
import json
import os
import stat
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.core.contracts.base import canonical_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
SplitName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
Nonempty = Annotated[str, Field(min_length=1)]
SealedPurpose = Literal["calibration_certification", "release_candidate"]


class ManifestError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"{code}: {detail}")


class HoldoutAccessError(PermissionError):
    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"{code}: {detail}")


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CaseSchema(_Record):
    id: Nonempty
    version: Nonempty


class DatasetFile(_Record):
    path: Annotated[str, Field(pattern=r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$")]
    sha256: Digest
    bytes: int = Field(ge=1)


class DatasetSplit(_Record):
    location: Literal["in_repo", "external"]
    sealed: bool
    case_count: int = Field(ge=1)
    split_sha256: Digest


class DatasetSubset(_Record):
    case_ids: list[Nonempty] = Field(
        min_length=1, json_schema_extra={"uniqueItems": True}
    )

    @field_validator("case_ids")
    @classmethod
    def unique_ids(cls, ids: list[str]) -> list[str]:
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate subset member")
        return ids


class CaseDigest(_Record):
    id: str = Field(min_length=1, max_length=128)
    sha256: Digest
    split: str
    stratum: dict[str, str] = Field(default_factory=dict)


class DatasetManifest(_Record):
    model_config = ConfigDict(
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "urn:cerebro:dataset-manifest:1",
        }
    )
    manifest_version: Literal["1"]
    name: str = Field(pattern=r"^[a-z][a-z0-9_-]{1,63}$")
    kind: Literal["regression_fixture", "gold", "scenario_suite", "canary_set"]
    dataset_version: str = Field(min_length=1, max_length=64)
    parent_version: str | None = Field(default=None, max_length=64)
    content_sha256: Digest
    case_schema: CaseSchema
    files: list[DatasetFile] = Field(min_length=1)
    splits: dict[SplitName, DatasetSplit] = Field(
        min_length=1, json_schema_extra={"additionalProperties": False}
    )
    subsets: dict[SplitName, DatasetSubset] = Field(
        default_factory=dict, json_schema_extra={"additionalProperties": False}
    )
    cases: list[CaseDigest] = Field(min_length=1)
    canary: str = Field(pattern=r"^CEREBRO-EVAL-CANARY-[0-9a-f]{32}$")


class DatasetRef(_Record):
    name: str
    dataset_version: str
    content_sha256: Digest
    split: str

    @property
    def label(self) -> str:
        return f"{self.name}@{self.dataset_version}:{self.content_sha256[:12]}"


class VerifiedDataset(_Record):
    ref: DatasetRef
    cases: list[dict[str, Any]]


def _within(path: Path, directory: Path) -> bool:
    if path.is_relative_to(directory):
        return True
    return directory.exists() and any(
        p.exists() and p.samefile(directory) for p in (path, *path.parents)
    )


def _custody_root() -> Path:
    return (
        Path(os.getenv("CEREBRO_EVAL_HOLDOUT_DIR", "~/.cerebro/holdout"))
        .expanduser()
        .resolve()
    )


def _public_path(path: Path) -> Path:
    resolved = path.resolve()
    if _within(resolved, _custody_root()):
        raise ManifestError("I1", "public input inside custody")
    return resolved


def _open_resolved(path: Path, flags: int) -> int:
    # Pin each resolved directory so a renamed ancestor cannot redirect the open.
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(path.anchor, directory_flags)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, directory_flags, dir_fd=parent)
            os.close(parent)
            parent = child
        return os.open(path.name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)


def _checkout(path: Path) -> Path | None:
    return next((p for p in path.parents if (p / ".git").exists()), None)


def _read_manifest(manifest_path: Path) -> DatasetManifest:
    try:
        with os.fdopen(
            _open_resolved(_public_path(manifest_path), os.O_RDONLY), "rb"
        ) as stream:
            return DatasetManifest.model_validate_json(stream.read())
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        code = "I1" if error["loc"][:1] == ("files",) else "schema"
        raise ManifestError(code, str(error["loc"])) from exc
    except OSError as exc:
        raise ManifestError("I1", str(manifest_path)) from exc


def _case_index(raw: bytes, path: Path) -> dict[str, dict[str, Any]]:
    rows: object
    try:
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in raw.splitlines()]
        else:
            document = json.loads(raw)
            rows = document.get("cases") if isinstance(document, dict) else document
    except ValueError as exc:
        raise ManifestError("I2", f"invalid cases in {path.name}") from exc
    if not isinstance(rows, list):
        raise ManifestError("I2", "expected case list")
    indexed = {}
    for row in rows:
        case_id = row.get("id") if isinstance(row, dict) else None
        if not isinstance(case_id, str) or not case_id or case_id in indexed:
            raise ManifestError("I2", "invalid or duplicate case id")
        indexed[case_id] = row
    return indexed


def _read_public_file(directory: Path, file: DatasetFile) -> bytes:
    path = _public_path(directory / file.path)
    if ".." in Path(file.path).parts or not _within(path, directory):
        raise ManifestError("I1", f"path outside dataset: {file.path}")
    try:
        with os.fdopen(_open_resolved(path, os.O_RDONLY), "rb") as stream:
            raw = stream.read()
    except OSError as exc:
        raise ManifestError("I1", file.path) from exc
    if len(raw) != file.bytes or hashlib.sha256(raw).hexdigest() != file.sha256:
        raise ManifestError("I1", file.path)
    return raw


def _public_cases(
    directory: Path, manifest: DatasetManifest
) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for file in manifest.files:
        raw = _read_public_file(directory, file)
        indexed = _case_index(raw, Path(file.path))
        if cases.keys() & indexed.keys():
            raise ManifestError("I2", "duplicate id across dataset files")
        cases.update(indexed)
    return cases


def _verify_cases(
    expected: list[CaseDigest], actual: dict[str, dict[str, Any]]
) -> None:
    if {case.id for case in expected} != actual.keys():
        raise ManifestError("I2", "case ids differ from manifest")
    for case in expected:
        try:
            digest = canonical_sha256(actual[case.id])
        except ValueError as exc:
            raise ManifestError("I2", case.id) from exc
        if digest != case.sha256:
            raise ManifestError("I2", case.id)


def _verified_contents(
    manifest_path: Path,
) -> tuple[DatasetManifest, dict[str, dict[str, Any]]]:
    manifest = _read_manifest(manifest_path)
    cases = _public_cases(manifest_path.parent.resolve(), manifest)
    by_id = {case.id: case for case in manifest.cases}
    if len(by_id) != len(manifest.cases) or any(
        case.split not in manifest.splits for case in manifest.cases
    ):
        raise ManifestError("I2", "duplicate case id or undefined split")
    ordered = sorted(manifest.cases, key=lambda c: (c.split, c.id))
    public = []
    for case in ordered:
        split = manifest.splits[case.split]
        if split.sealed and (split.location != "external" or case.id in cases):
            raise ManifestError("I5", case.id)
        if split.location == "in_repo":
            public.append(case)
    _verify_cases(public, cases)
    _verify_splits(manifest, ordered, by_id)
    _verify_canary(
        _checkout(manifest_path.resolve()) or REPO_ROOT, manifest.canary.encode()
    )
    return manifest, cases


def _verify_canary(checkout: Path, token: bytes) -> None:
    src = checkout / "src"
    if src.is_symlink():
        raise ManifestError("I8", "symlinked source directory")
    custody = _custody_root()
    if _within(custody, src) or _within(src, custody):
        raise ManifestError("I1", "source scan overlaps custody")
    for path in src.rglob("*"):
        if "__pycache__" in path.parts:
            continue
        if path.is_symlink():
            raise ManifestError(
                "I8", f"symlink in source: {path.relative_to(checkout)}"
            )
        if path.is_file() and token in path.read_bytes():
            raise ManifestError("I8", f"dataset canary in {path.relative_to(checkout)}")


def _verify_splits(
    manifest: DatasetManifest, ordered: list[CaseDigest], by_id: dict[str, CaseDigest]
) -> None:
    for name, split in manifest.splits.items():
        lines = sorted(f"{c.id}:{c.sha256}" for c in ordered if c.split == name)
        if split.case_count != len(lines) or split.split_sha256 != _digest_lines(lines):
            raise ManifestError("I3", name)
    if manifest.content_sha256 != _digest_lines(
        [f"{c.split}:{c.id}:{c.sha256}" for c in ordered]
    ):
        raise ManifestError("I4", "content digest mismatch")
    for subset in manifest.subsets.values():
        for case_id in subset.case_ids:
            if case_id not in by_id or manifest.splits[by_id[case_id].split].sealed:
                raise ManifestError("I6", case_id)
    if manifest.kind == "gold" and (
        "holdout" not in manifest.splits or not manifest.splits["holdout"].sealed
    ):
        raise ManifestError("I7", "gold requires a sealed holdout")


def _digest_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def verify_manifest(manifest_path: Path) -> DatasetManifest:
    manifest, _ = _verified_contents(manifest_path.resolve())
    return manifest


def ensure_outside_repo(path: Path, repo_root: Path) -> Path:
    resolved = path.resolve()
    if _within(resolved, repo_root.resolve()):
        raise HoldoutAccessError(
            "holdout_in_repo", "holdout resolves inside the repository"
        )
    return resolved


def _read_external_split(
    manifest_path: Path,
    manifest: DatasetManifest,
    split: str,
    *,
    allow_sealed: bool,
    purpose: SealedPurpose | None,
) -> tuple[dict[str, dict[str, Any]], Path]:
    if allow_sealed is not True:
        raise HoldoutAccessError("holdout_access", "explicit sealed access required")
    if purpose not in ("calibration_certification", "release_candidate"):
        raise HoldoutAccessError("holdout_purpose", "a sign-off purpose is required")
    if os.getenv("GITHUB_EVENT_NAME") == "schedule":
        raise HoldoutAccessError("holdout_ci", "scheduled access is forbidden")
    if os.getenv("CI", "") not in ("", "false"):
        raise HoldoutAccessError("holdout_ci", "CI access is forbidden")
    checkout = _checkout(manifest_path)
    directory = ensure_outside_repo(_custody_root(), REPO_ROOT)
    if checkout:
        directory = ensure_outside_repo(directory, checkout)
    ledger = _checked_ledger_path(manifest_path, manifest.name, checkout)
    path = directory / f"{manifest.name}-{split}.jsonl"
    try:
        fd = _open_resolved(path, os.O_RDONLY)
        with os.fdopen(fd, "rb") as stream:
            _check_holdout_mode(fd)
            return _case_index(stream.read(), path), ledger
    except HoldoutAccessError:
        raise
    except OSError as exc:
        raise HoldoutAccessError("holdout_file", path.name) from exc


def checkout_git_env(checkout: Path) -> dict[str, str]:
    """Preserve caller settings except Git's repository-local overrides."""
    env = os.environ.copy()
    local_vars = subprocess.check_output(
        ["git", "-C", checkout, "rev-parse", "--local-env-vars"],
        env={"PATH": env.get("PATH", os.defpath)},
        text=True,
    )
    for name in local_vars.splitlines():
        env.pop(name, None)
    return env


def _tracked_regular_files(checkout: Path, paths: list[str]) -> bool:
    env = checkout_git_env(checkout)
    # Compare HEAD with stage-zero index entries; conflict stages cannot be committed.
    for command in (
        ["ls-tree", "--format=0 %(objectmode) %(path)", "HEAD"],
        ["ls-files", "--format=%(stage) %(objectmode) %(path)"],
    ):
        entries = subprocess.check_output(
            ["git", "-C", checkout, *command, "--", *paths],
            env=env,
            stderr=subprocess.PIPE,
            text=True,
        ).splitlines()
        if any(
            f"0 100644 {path}" not in entries and f"0 100755 {path}" not in entries
            for path in paths
        ):
            return False
    return True


def _checked_ledger_path(manifest_path: Path, name: str, checkout: Path | None) -> Path:
    if checkout is None:
        raise HoldoutAccessError(
            "holdout_ledger", "expected the checkout dataset manifest"
        )
    dataset = Path("datasets") / name
    manifest = dataset / "manifest.json"
    ledger = dataset / "holdout_access.log"
    paths = [str(manifest), str(ledger)]
    try:
        tracked = (
            manifest_path.parent.samefile(checkout / dataset)
            and manifest_path.samefile(checkout / manifest)
            and _tracked_regular_files(checkout, paths)
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise HoldoutAccessError(
            "holdout_ledger", "could not verify the checkout manifest and ledger"
        ) from exc
    if not tracked:
        raise HoldoutAccessError(
            "holdout_ledger",
            "expected regular manifest and ledger entries in HEAD and index",
        )
    return checkout / ledger


def _check_holdout_mode(fd: int) -> None:
    mode = os.fstat(fd).st_mode
    if not stat.S_ISREG(mode) or stat.S_IMODE(mode) != 0o600:
        raise HoldoutAccessError("holdout_mode", "expected a regular 0600 holdout file")


def _append_access(path: Path, ref: DatasetRef, purpose: SealedPurpose | None) -> None:
    try:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "purpose": purpose,
            "label": ref.label,
            "caller": getpass.getuser(),
        }
        fd = _open_resolved(path, os.O_WRONLY | os.O_APPEND)
        with os.fdopen(fd, "a", encoding="utf-8") as ledger:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                ledger.write(json.dumps(entry) + "\n")
                return
    except OSError as exc:
        raise HoldoutAccessError(
            "holdout_ledger", "could not append access record"
        ) from exc
    raise HoldoutAccessError("holdout_ledger", "expected a regular ledger file")


def load_split(
    manifest_path: Path,
    split: str,
    *,
    allow_sealed: bool = False,
    purpose: SealedPurpose | None = None,
) -> VerifiedDataset:
    manifest_path = manifest_path.resolve()
    manifest, cases = _verified_contents(manifest_path)
    if split not in manifest.splits:
        raise ManifestError("split", f"unknown split: {split}")
    expected = [case for case in manifest.cases if case.split == split]
    external = manifest.splits[split].location == "external"
    if external:
        cases, ledger = _read_external_split(
            manifest_path, manifest, split, allow_sealed=allow_sealed, purpose=purpose
        )
        _verify_cases(expected, cases)
    ref = DatasetRef(
        name=manifest.name,
        dataset_version=manifest.dataset_version,
        content_sha256=manifest.content_sha256,
        split=split,
    )
    result = VerifiedDataset(ref=ref, cases=[cases[case.id] for case in expected])
    if external:
        _append_access(ledger, ref, purpose)
    return result


def verify_ledger_append_only(head_text: str | bytes, base_text: str | bytes) -> None:
    base = base_text.splitlines(keepends=True)
    if head_text.splitlines(keepends=True)[: len(base)] != base:
        raise ManifestError("ledger_rewritten", "ledger history changed")
