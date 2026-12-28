import hashlib
import inspect
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from src.core.contracts.base import canonical_sha256
from src.evals import datasets
from src.evals.datasets import (
    DatasetManifest,
    HoldoutAccessError,
    ManifestError,
    checkout_git_env,
    ensure_outside_repo,
    load_split,
    verify_ledger_append_only,
    verify_manifest,
)

ROOT = Path(__file__).resolve().parents[3]
GOLDEN = ROOT / "datasets/golden/manifest.json"


def test_committed_schema_matches_the_model() -> None:
    schema = ROOT / "datasets/manifest.schema.json"
    assert schema.is_file()

    assert json.loads(schema.read_text()) == DatasetManifest.model_json_schema()


def test_golden_manifest_verifies() -> None:
    assert GOLDEN.is_file()

    manifest = verify_manifest(GOLDEN)
    dataset = load_split(GOLDEN, "all")
    assert manifest.kind == "regression_fixture"
    assert len(dataset.cases) == 51
    assert dataset.ref.label == "golden@2026-05-03:d5d6d83a7af2"
    assert (GOLDEN.parent / "holdout_access.log").is_file()


def test_canary_string_does_not_appear_in_src() -> None:
    assert GOLDEN.is_file()
    for manifest in (ROOT / "datasets").glob("*/manifest.json"):
        token = json.loads(manifest.read_text())["canary"].encode()
        assert all(
            token not in p.read_bytes()
            for p in (ROOT / "src").rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _file_record(path):
    raw = path.read_bytes()
    return {
        "path": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
    }


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    custody = tmp_path / "custody"
    monkeypatch.setenv("CEREBRO_EVAL_HOLDOUT_DIR", str(custody))
    custody.mkdir()
    directory = tmp_path / "checkout" / "datasets" / "sample"
    directory.mkdir(parents=True)
    public = {"id": "alpha", "text": "open"}
    private = {"id": "beta", "text": "synthetic"}
    external = custody / "sample-holdout.jsonl"
    external.write_text(json.dumps(private) + "\n")
    external.chmod(0o600)
    cases_file = directory / "cases.json"
    cases_file.write_text(json.dumps({"cases": [public]}))
    (directory / "holdout_access.log").touch()
    cases = [
        {"id": case["id"], "sha256": canonical_sha256(case), "split": split}
        for case, split in [(public, "canary"), (private, "holdout")]
    ]
    lines = [f"{case['id']}:{case['sha256']}" for case in cases]
    manifest = {
        "manifest_version": "1",
        "name": "sample",
        "dataset_version": "v1",
        "kind": "gold",
        "case_schema": {"id": "sample", "version": "1"},
        "files": [_file_record(cases_file)],
        "cases": cases,
        "canary": "CEREBRO-EVAL-CANARY-" + "a" * 32,
        "splits": {
            name: {
                "location": location,
                "sealed": sealed,
                "case_count": 1,
                "split_sha256": _digest(line),
            }
            for (name, location, sealed), line in zip(
                [("canary", "in_repo", False), ("holdout", "external", True)],
                lines,
                strict=True,
            )
        },
        "content_sha256": _digest(
            "\n".join(
                f"{case['split']}:{line}"
                for case, line in zip(cases, lines, strict=True)
            )
        ),
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _assert_invalid(sample, code):
    with pytest.raises(ManifestError) as exc:
        verify_manifest(sample)
    assert exc.value.code == code


def test_byte_flip(sample):
    file = sample.parent / "cases.json"
    file.write_bytes(file.read_bytes().replace(b"open", b"shut"))
    _assert_invalid(sample, "I1")


def test_symlink_escape(sample, tmp_path):
    file = sample.parent / "cases.json"
    outside = file.rename(tmp_path / "elsewhere")
    file.symlink_to(outside)
    _assert_invalid(sample, "I1")


@pytest.mark.parametrize("path", ["../sample/cases.json", "/cases.json"])
def test_unsafe_path(sample, path):
    manifest = json.loads(sample.read_text())
    manifest["files"][0]["path"] = path
    sample.write_text(json.dumps(manifest))
    _assert_invalid(sample, "I1")


@pytest.mark.parametrize(
    ("keys", "value", "code"),
    [
        (("files", 0, "bytes"), 1, "I1"),
        (("cases", 0, "id"), "absent", "I2"),
        (("cases", 0, "split"), "absent", "I2"),
        (("cases", 1, "id"), "alpha", "I2"),
        (("splits", "canary", "case_count"), 2, "I3"),
        (("splits", "canary", "split_sha256"), "0" * 64, "I3"),
        (("content_sha256",), "0" * 64, "I4"),
        (("splits", "holdout", "location"), "in_repo", "I5"),
        (("splits", "holdout", "sealed"), False, "I7"),
    ],
)
def test_altered_manifest_field(sample, keys, value, code):
    manifest = json.loads(sample.read_text())
    record = manifest
    for key in keys[:-1]:
        record = record[key]
    record[keys[-1]] = value
    sample.write_text(json.dumps(manifest))
    _assert_invalid(sample, code)


@pytest.mark.parametrize(
    ("rows", "code"),
    [
        ([{"id": "alpha", "text": "edited"}], "I2"),
        ([{"id": "alpha", "text": "open"}, {"id": "unknown"}], "I2"),
        ([{"id": "alpha", "text": "open"}, {"id": "beta"}], "I5"),
    ],
)
def test_altered_case_file(sample, rows, code):
    file = sample.parent / "cases.json"
    file.write_text(json.dumps({"cases": rows}))
    manifest = json.loads(sample.read_text())
    manifest["files"] = [_file_record(file)]
    sample.write_text(json.dumps(manifest))
    _assert_invalid(sample, code)


@pytest.mark.parametrize("case_id", ["beta", "unknown"])
def test_subset_excludes_sealed_and_unknown_ids(sample, case_id):
    manifest = json.loads(sample.read_text())
    manifest["subsets"] = {"tiny": {"case_ids": [case_id]}}
    sample.write_text(json.dumps(manifest))
    _assert_invalid(sample, "I6")


def test_load_split_returns_a_ref_with_label(sample):
    loaded = load_split(sample, "canary")
    digest = json.loads(sample.read_text())["content_sha256"]
    assert loaded.cases == [{"id": "alpha", "text": "open"}]
    assert loaded.ref.label == f"sample@v1:{digest[:12]}"
    assert loaded.ref.split == "canary"
    assert not (sample.parent / "holdout_access.log").read_bytes()


@pytest.mark.parametrize("source", ["template", "linked_file", "linked_directory"])
def test_verifier_rejects_a_canary_in_source(sample, tmp_path, source):
    checkout = sample.parents[2]
    (checkout / ".git").write_text("gitdir: ../linked-worktree")
    src = checkout / "src"
    src.mkdir()
    if source == "template":
        (src / "template.j2").write_text(json.loads(sample.read_text())["canary"])
    elif source == "linked_file":
        (src / "template.j2").symlink_to(sample)
    else:
        (src / "templates").symlink_to(sample.parent)
    with pytest.raises(datasets.ManifestError) as exc:
        datasets.verify_manifest(sample)
    assert exc.value.code == "I8"


def test_a_split_named_canary_is_accepted_by_the_schema(sample):
    manifest = DatasetManifest.model_validate_json(sample.read_bytes())
    assert "canary" in manifest.splits
    properties = DatasetManifest.model_json_schema()["properties"]
    for field in ("splits", "subsets"):
        assert properties[field]["additionalProperties"] is False
        assert "^[a-z][a-z0-9_]{0,31}$" in properties[field]["patternProperties"]


def _git(checkout, *args):
    subprocess.run(
        ["git", "-C", checkout, *args], env=checkout_git_env(checkout), check=True
    )


def _commit_fixture(checkout, path):
    for args in [
        ["init", "-q"],
        ["add", str(path)],
        [
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgSign=false",
            "commit",
            "-qm",
            "fixtures",
        ],
    ]:
        _git(checkout, *args)


@pytest.mark.parametrize(
    "variable", ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"]
)
def test_fixture_commit_ignores_caller_git_paths(
    sample, tmp_path, monkeypatch, variable
):
    caller = tmp_path / "caller"
    monkeypatch.setenv(variable, str(caller))
    checkout = sample.parents[2]
    _commit_fixture(checkout, sample.parent)
    assert (checkout / ".git/index").is_file()
    assert not caller.exists()


@pytest.fixture
def synthetic_read(sample):
    # Only this fixture enables reads, and sample points custody into tmp_path.
    _commit_fixture(sample.parents[2], sample.parent)
    return lambda **kwargs: inspect.unwrap(datasets.load_split)(
        sample,
        "holdout",
        **{"allow_sealed": True, "purpose": "release_candidate", **kwargs},
    )


@pytest.mark.parametrize(
    "options",
    [
        {"allow_sealed": False},
        {"allow_sealed": "false"},
        {"purpose": None},
        {"purpose": "nightly"},
    ],
)
def test_sealed_read_requires_allow_and_purpose(synthetic_read, options):
    with pytest.raises(HoldoutAccessError):
        synthetic_read(**options)


def test_omitting_sealed_opt_in_is_refused(sample):
    with pytest.raises(HoldoutAccessError, match="holdout_access"):
        load_split(sample, "holdout", purpose="release_candidate")


@pytest.mark.parametrize(
    "copy_location",
    ["detached", "elsewhere_in_checkout", "untracked_ledger", "untracked_manifest"],
)
def test_sealed_read_requires_the_checkout_ledger(
    sample, synthetic_read, tmp_path, copy_location
):
    target = tmp_path / "copy"
    if copy_location == "elsewhere_in_checkout":
        target = sample.parents[2] / "copy"
    if copy_location.startswith("untracked"):
        target = tmp_path / "other/datasets/sample"
    shutil.copytree(sample.parent, target)
    if copy_location.startswith("untracked"):
        tracked = (
            "manifest.json"
            if copy_location == "untracked_ledger"
            else "holdout_access.log"
        )
        _commit_fixture(target.parents[1], target / tracked)
    with pytest.raises(HoldoutAccessError, match="holdout_ledger"):
        inspect.unwrap(load_split)(
            target / "manifest.json",
            "holdout",
            allow_sealed=True,
            purpose="release_candidate",
        )
    assert not (target / "holdout_access.log").read_bytes()


def test_outside_repo_honors_the_filesystems_case_rules(tmp_path):
    repo = tmp_path / "Checkout"
    alias = tmp_path / "checkout"
    repo.mkdir()
    if not alias.exists():
        alias.mkdir()
        assert ensure_outside_repo(alias, repo) == alias.resolve()
    else:
        assert alias.samefile(repo)
        with pytest.raises(HoldoutAccessError, match="holdout_in_repo"):
            ensure_outside_repo(alias / "data", repo)


@pytest.mark.parametrize("staged", ["removal", "symlink"])
def test_sealed_read_requires_regular_ledger_in_index(sample, synthetic_read, staged):
    checkout = sample.parents[2]
    ledger = sample.with_name("holdout_access.log")
    if staged == "removal":
        args = ["rm", "--cached", str(ledger)]
    else:
        ledger.unlink()
        ledger.symlink_to(sample)
        args = ["add", str(ledger)]
    _git(checkout, *args)
    if staged == "symlink":
        ledger.unlink()
        ledger.touch()

    with pytest.raises(HoldoutAccessError, match="holdout_ledger"):
        synthetic_read()
    assert ledger.read_bytes() == b""


def test_caller_index_cannot_mask_staged_ledger_removal(
    sample, synthetic_read, tmp_path, monkeypatch
):
    checkout = sample.parents[2]
    ledger = sample.with_name("holdout_access.log")
    caller_index = tmp_path / "caller-index"
    shutil.copyfile(checkout / ".git/index", caller_index)
    _git(checkout, "rm", "--cached", str(ledger))
    monkeypatch.setenv("GIT_INDEX_FILE", str(caller_index))

    with pytest.raises(HoldoutAccessError, match="holdout_ledger"):
        synthetic_read()
    assert ledger.read_bytes() == b""


def test_sealed_read_uses_manifest_checkout_head(synthetic_read, tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "absent.git"))
    assert synthetic_read().cases[0]["id"] == "beta"


def test_sealed_read_honors_manifest_case_on_disk(sample, synthetic_read):
    alias = sample.parents[2] / "DATASETS/SAMPLE/MANIFEST.JSON"
    read = inspect.unwrap(load_split)
    options = {"allow_sealed": True, "purpose": "release_candidate"}
    if not alias.exists():
        shutil.copytree(sample.parent, alias.parent)
        (alias.parent / sample.name).rename(alias)
        with pytest.raises(HoldoutAccessError, match="holdout_ledger"):
            read(alias, "holdout", **options)
        return

    assert alias.samefile(sample)
    with patch.object(
        datasets, "_append_access", wraps=datasets._append_access
    ) as append:
        result = read(alias, "holdout", **options)
    ledger = sample.with_name("holdout_access.log")
    assert append.call_args.args[0] == ledger
    assert json.loads(ledger.read_bytes())["label"] == result.ref.label


@pytest.mark.parametrize("filename", ["cases.json", "sample-holdout.jsonl"])
def test_dataset_inputs_open_from_their_directory_descriptor(
    sample, synthetic_read, tmp_path, monkeypatch, filename
):
    directory = sample.parent if filename == "cases.json" else tmp_path / "custody"
    opens = []
    pinned_directories = set()
    original = os.open

    def record_open(path, flags, *args, dir_fd=None):
        fd = original(path, flags, *args, dir_fd=dir_fd)
        pinned = bool(flags & os.O_NOFOLLOW) and (
            path == os.sep
            or (dir_fd in pinned_directories and not Path(path).is_absolute())
        )
        pinned_directories.discard(fd)
        if pinned and flags & os.O_DIRECTORY:
            pinned_directories.add(fd)
        if Path(path).name == filename:
            opens.append(
                pinned and os.path.samestat(os.fstat(dir_fd), directory.stat())
            )
        return fd

    monkeypatch.setattr(os, "open", record_open)
    synthetic_read()
    assert opens == [True]


@pytest.mark.parametrize("location", ["manifest", "listed_file"])
def test_public_verification_excludes_custody_before_reading(
    sample, monkeypatch, location
):
    if location == "manifest":
        custody = sample.parent
        sample.write_bytes(b"invalid manifest")
    else:
        custody = sample.parent / "private"
        custody.mkdir()
        (sample.parent / "cases.json").rename(custody / "cases.json")
        (sample.parent / "cases.json").symlink_to(custody / "cases.json")
    monkeypatch.setenv("CEREBRO_EVAL_HOLDOUT_DIR", str(custody))
    original = datasets._open_resolved

    def public_open(path, flags):
        assert not path.is_relative_to(custody.resolve()), "read custody"
        return original(path, flags)

    monkeypatch.setattr(datasets, "_open_resolved", public_open)
    _assert_invalid(sample, "I1")


def test_split_digest_sorts_formatted_lines_and_content_sorts_ids(sample):
    manifest = json.loads(sample.read_text())
    public = [{"id": "a"}, {"id": "a0"}]
    file = sample.parent / "cases.json"
    file.write_text(json.dumps(public))
    manifest["files"] = [_file_record(file)]
    cases = [
        {"id": row["id"], "sha256": canonical_sha256(row), "split": "canary"}
        for row in public
    ]
    manifest["cases"] = [*cases, manifest["cases"][1]]
    lines = sorted(f"{c['id']}:{c['sha256']}" for c in cases)
    manifest["splits"]["canary"].update(
        case_count=2, split_sha256=_digest("\n".join(lines))
    )
    manifest["content_sha256"] = _digest(
        "\n".join(f"{c['split']}:{c['id']}:{c['sha256']}" for c in manifest["cases"])
    )
    sample.write_text(json.dumps(manifest))
    assert load_split(sample, "canary").cases == public


@pytest.mark.parametrize(
    ("ci", "event", "allowed"),
    [
        ("", "schedule", False),
        ("true", "workflow_dispatch", False),
        ("1", "", False),
        ("", "", True),
        ("false", "workflow_dispatch", True),
    ],
)
def test_sealed_read_ci_policy(synthetic_read, monkeypatch, ci, event, allowed):
    monkeypatch.setenv("CI", ci)
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    if allowed:
        assert synthetic_read().cases[0]["id"] == "beta"
    else:
        with pytest.raises(HoldoutAccessError) as exc:
            synthetic_read()
        assert exc.value.code == "holdout_ci"


def test_sealed_read_requires_the_holdout_directory(
    synthetic_read, tmp_path, monkeypatch
):

    monkeypatch.setenv("CEREBRO_EVAL_HOLDOUT_DIR", str(tmp_path / "absent"))
    with pytest.raises(HoldoutAccessError):
        synthetic_read()


def test_sealed_read_reverifies_case_digests(synthetic_read, tmp_path):
    (tmp_path / "custody/sample-holdout.jsonl").write_text(
        '{"id":"beta","text":"altered"}\n'
    )
    with pytest.raises(ManifestError) as exc:
        synthetic_read()
    assert exc.value.code == "I2"


@pytest.mark.parametrize("mode", [0o640, 0o644, 0o700, 0o600])
def test_sealed_read_refuses_a_holdout_file_that_is_not_0600(
    synthetic_read, tmp_path, mode
):

    (tmp_path / "custody/sample-holdout.jsonl").chmod(mode)
    if mode == 0o600:
        assert synthetic_read().cases
    else:
        with pytest.raises(HoldoutAccessError) as exc:
            synthetic_read()
        assert exc.value.code == "holdout_mode"


def test_ensure_outside_repo_is_public_and_resolves(tmp_path):
    outside = tmp_path / "outside"
    outside.symlink_to(tmp_path / "elsewhere")
    assert ensure_outside_repo(outside, ROOT) == outside.resolve()
    link = tmp_path / "link"
    link.symlink_to(ROOT)
    for path in (ROOT, link / "src"):
        with pytest.raises(HoldoutAccessError) as exc:
            ensure_outside_repo(path, ROOT)
        assert exc.value.code == "holdout_in_repo"


@pytest.mark.parametrize("symlink", [False, True])
def test_sealed_read_refuses_a_holdout_dir_inside_the_repo(
    synthetic_read, monkeypatch, tmp_path, symlink
):

    path = ROOT
    if symlink:
        path = tmp_path / "linked"
        path.symlink_to(ROOT)
    monkeypatch.setenv("CEREBRO_EVAL_HOLDOUT_DIR", str(path))
    with pytest.raises(HoldoutAccessError) as exc:
        synthetic_read()
    assert exc.value.code == "holdout_in_repo"


def test_load_split_uses_ensure_outside_repo(synthetic_read):
    with (
        patch(
            "src.evals.datasets.ensure_outside_repo",
            side_effect=PermissionError("blocked"),
        ),
        pytest.raises(PermissionError, match="blocked"),
    ):
        synthetic_read()


def test_holdout_cannot_live_in_the_manifest_checkout(
    sample, synthetic_read, monkeypatch
):
    # A CLI installation can verify manifests in another linked worktree.
    checkout = sample.parents[2]
    monkeypatch.setenv("CEREBRO_EVAL_HOLDOUT_DIR", str(checkout / "private"))
    with pytest.raises(HoldoutAccessError) as exc:
        synthetic_read()
    assert exc.value.code == "holdout_in_repo"


def test_sealed_read_appends_one_ledger_line_before_returning(synthetic_read, sample):
    ledger = sample.parent / "holdout_access.log"
    before = datetime.now(UTC)
    for index, purpose in enumerate(
        ("calibration_certification", "release_candidate"), 1
    ):
        result = synthetic_read(purpose=purpose)
        lines = ledger.read_text().splitlines()
        assert len(lines) == index
        entry = json.loads(lines[-1])
        assert entry["purpose"] == purpose
        assert entry["label"] == result.ref.label
        assert entry["caller"]
        assert before <= datetime.fromisoformat(entry["timestamp"]) <= datetime.now(UTC)


def test_unwritable_ledger_blocks_the_read(synthetic_read, sample):
    ledger = sample.parent / "holdout_access.log"
    ledger.unlink()
    ledger.mkdir()
    with pytest.raises(HoldoutAccessError):
        synthetic_read()


@pytest.mark.parametrize("head", ["a\nb\nc\nd\n", "b\nc\n", "x\nb\nc\n", "b\na\nc\n"])
def test_verify_ledger_append_only(head):
    base = "a\nb\nc\n"
    if head.startswith(base):
        verify_ledger_append_only(head, base)
    else:
        with pytest.raises(ManifestError) as exc:
            verify_ledger_append_only(head, base)
        assert exc.value.code == "ledger_rewritten"


@pytest.mark.parametrize("split", ["holdout", "canary"])
def test_default_test_run_never_reads_a_sealed_split(sample, split):
    with pytest.raises(pytest.fail.Exception, match="sealed"):
        load_split(sample, split, allow_sealed=True, purpose="release_candidate")
