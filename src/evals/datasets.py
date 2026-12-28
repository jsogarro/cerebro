"""Content-addressed evaluation datasets and local holdout custody."""

import getpass
import hashlib
import json
import os
import stat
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


def _read_manifest(manifest_path: Path) -> DatasetManifest:
    try:
        return DatasetManifest.model_validate_json(manifest_path.read_bytes())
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


def _public_cases(
    directory: Path, manifest: DatasetManifest
) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for file in manifest.files:
        path = (directory / file.path).resolve()
        if ".." in Path(file.path).parts or not path.is_relative_to(directory):
            raise ManifestError("I1", f"path outside dataset: {file.path}")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ManifestError("I1", file.path) from exc
        if len(raw) != file.bytes or hashlib.sha256(raw).hexdigest() != file.sha256:
            raise ManifestError("I1", file.path)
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
    token = manifest.canary.encode()
    for path in (REPO_ROOT / "src").rglob("*"):
        if (
            "__pycache__" not in path.parts
            and path.is_file()
            and not path.is_symlink()
            and token in path.read_bytes()
        ):
            raise ManifestError(
                "I8", f"dataset canary in {path.relative_to(REPO_ROOT)}"
            )
    return manifest, cases


def _verify_splits(
    manifest: DatasetManifest, ordered: list[CaseDigest], by_id: dict[str, CaseDigest]
) -> None:
    for name, split in manifest.splits.items():
        lines = [f"{c.id}:{c.sha256}" for c in ordered if c.split == name]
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
    manifest, _ = _verified_contents(manifest_path)
    return manifest


def ensure_outside_repo(path: Path, repo_root: Path) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(repo_root.resolve()):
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
) -> dict[str, dict[str, Any]]:
    if not allow_sealed:
        raise HoldoutAccessError("holdout_access", "explicit sealed access required")
    if purpose not in ("calibration_certification", "release_candidate"):
        raise HoldoutAccessError("holdout_purpose", "a sign-off purpose is required")
    if os.getenv("GITHUB_EVENT_NAME") == "schedule":
        raise HoldoutAccessError("holdout_ci", "scheduled access is forbidden")
    if os.getenv("CI", "") not in ("", "false"):
        raise HoldoutAccessError("holdout_ci", "CI access is forbidden")
    directory = _holdout_directory(manifest_path)
    path = directory / f"{manifest.name}-{split}.jsonl"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            _check_holdout_mode(fd)
            return _case_index(stream.read(), path)
    except HoldoutAccessError:
        raise
    except OSError as exc:
        raise HoldoutAccessError("holdout_file", path.name) from exc


def _holdout_directory(manifest_path: Path) -> Path:
    configured = Path(os.environ.get("CEREBRO_EVAL_HOLDOUT_DIR", "~/.cerebro/holdout"))
    directory = ensure_outside_repo(configured.expanduser(), REPO_ROOT)
    for parent in manifest_path.resolve().parents:
        if (parent / ".git").exists():
            return ensure_outside_repo(directory, parent)
    return directory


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
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK)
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
    manifest, cases = _verified_contents(manifest_path)
    if split not in manifest.splits:
        raise ManifestError("split", f"unknown split: {split}")
    expected = [case for case in manifest.cases if case.split == split]
    external = manifest.splits[split].location == "external"
    if external:
        cases = _read_external_split(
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
        _append_access(manifest_path.parent / "holdout_access.log", ref, purpose)
    return result


def verify_ledger_append_only(head_text: str, base_text: str) -> None:
    base = base_text.splitlines(keepends=True)
    if head_text.splitlines(keepends=True)[: len(base)] != base:
        raise ManifestError("ledger_rewritten", "ledger history changed")
