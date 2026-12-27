"""Guard tests ensuring E2E journeys stay xfail/skip-free and match proof_bundle."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_E2E_DIR = _REPO_ROOT / "tests" / "e2e"
_JOURNEYS_DIR = _E2E_DIR / "journeys"
_WEB_E2E_DIR = _REPO_ROOT / "cerebro" / "web" / "tests" / "e2e"

_FORBIDDEN_MARKS = frozenset({"xfail", "skip", "skipif"})
_FORBIDDEN_RUNTIME_CALLS = frozenset({"skip", "xfail", "importorskip"})

_TS_TOKEN_RE = re.compile(
    r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|`(?:\\.|[^`\\])*`|//[^\n]*|/\*[\s\S]*?\*/"""
)
_PLAYWRIGHT_TEST_TITLE_RE = re.compile(
    r"""(?<![.\w$])test\(\s*(?:'((?:\\.|[^'\\])*)'|"((?:\\.|[^"\\])*)")"""
)


class _CollectionRecorder:
    def __init__(self) -> None:
        self.nodeids: list[str] = []
        self.marked: dict[str, tuple[str, ...]] = {}
        self.skipped_collectors: list[str] = []

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.skipped_collectors.append(report.nodeid)

    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        for item in items:
            self.nodeids.append(item.nodeid)
            marks = tuple(
                sorted(
                    {
                        mark.name
                        for mark in item.iter_markers()
                        if mark.name in _FORBIDDEN_MARKS
                    }
                )
            )
            if marks:
                self.marked[item.nodeid] = marks


def _collect(*targets: Path) -> _CollectionRecorder:
    recorder = _CollectionRecorder()
    # Disable pytest-cov, xdist, and cacheprovider so nested collection does not
    # interfere with an outer pytest session running with coverage.
    exit_code = pytest.main(
        [
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cov",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
            "-W",
            "ignore",
            f"--rootdir={_REPO_ROOT}",
            *(str(target) for target in targets),
        ],
        plugins=[recorder],
    )
    assert exit_code == pytest.ExitCode.OK, (
        f"pytest collection failed with exit code {exit_code} for {targets}"
    )
    assert recorder.nodeids, f"pytest collected zero items for {targets}"
    return recorder


def _collect_pytest_aliases(tree: ast.AST) -> tuple[set[str], dict[str, str]]:
    pytest_aliases: set[str] = {"pytest"}
    direct_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            pytest_aliases.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "pytest"
            )
        elif isinstance(node, ast.ImportFrom) and node.module in {
            "pytest",
            "_pytest.outcomes",
        }:
            for alias in node.names:
                if alias.name in _FORBIDDEN_RUNTIME_CALLS:
                    direct_aliases[alias.asname or alias.name] = alias.name
    return pytest_aliases, direct_aliases


def _describe_forbidden_call(
    func: ast.expr, pytest_aliases: set[str], direct_aliases: dict[str, str]
) -> str | None:
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in pytest_aliases
        and func.attr in _FORBIDDEN_RUNTIME_CALLS
    ):
        return f"{func.value.id}.{func.attr}()"
    if isinstance(func, ast.Name) and func.id in direct_aliases:
        return f"pytest.{direct_aliases[func.id]}()"
    return None


def _find_runtime_skip_or_xfail_calls(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    pytest_aliases, direct_aliases = _collect_pytest_aliases(tree)
    rel = path.relative_to(_REPO_ROOT)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            label = _describe_forbidden_call(node.func, pytest_aliases, direct_aliases)
            if label is not None:
                hits.append(f"{rel}:{node.lineno}: {label}")
    return sorted(hits)


def _nodeid_to_junit_identity(nodeid: str) -> str:
    file_path, *parts = nodeid.split("::")
    module = ".".join(Path(file_path).with_suffix("").parts)
    return ".".join([module, *parts])


def _extract_playwright_titles(spec_files: list[Path]) -> set[str]:
    titles: set[str] = set()
    for spec_file in spec_files:
        source = spec_file.read_text(encoding="utf-8")
        stripped = _TS_TOKEN_RE.sub(
            lambda m: "" if m.group(0).startswith(("//", "/*")) else m.group(0),
            source,
        )
        for match in _PLAYWRIGHT_TEST_TITLE_RE.finditer(stripped):
            raw = match.group(1) if match.group(1) is not None else match.group(2)
            titles.add(raw.replace("\\'", "'").replace('\\"', '"'))
    return titles


def test_no_journey_carries_an_effective_xfail_or_skip_mark() -> None:
    recorder = _collect(_JOURNEYS_DIR)
    assert not recorder.skipped_collectors, (
        "journey modules skipped at collection:\n"
        + "\n".join(sorted(recorder.skipped_collectors))
    )
    assert not recorder.marked, "journey tests carry xfail/skip marks:\n" + "\n".join(
        f"  {nodeid} ({', '.join(marks)})"
        for nodeid, marks in sorted(recorder.marked.items())
    )


def test_no_journey_calls_skip_or_xfail_at_runtime() -> None:
    journey_files = sorted(_JOURNEYS_DIR.glob("*.py"))
    assert journey_files, f"no journey Python files found under {_JOURNEYS_DIR}"

    violations: list[str] = []
    for path in journey_files:
        violations.extend(_find_runtime_skip_or_xfail_calls(path))

    assert not violations, (
        "journey modules call pytest.skip/xfail/importorskip at runtime:\n"
        + "\n".join(f"  {hit}" for hit in violations)
    )


def test_every_expected_identity_exists() -> None:
    # Imported lazily so the xfail/skip checks can run on baseline commits that
    # predate scripts/proof_bundle.py.
    from scripts import proof_bundle

    assert proof_bundle.OFFLINE_SUBSYSTEM_SPECS
    assert proof_bundle.EXPECTED_PLAYWRIGHT_IDENTITIES

    recorder = _collect(_E2E_DIR)
    collected_identities = {
        _nodeid_to_junit_identity(nodeid) for nodeid in recorder.nodeids
    }

    missing_pytest = [
        f"{spec.id}: {matcher}"
        for spec in proof_bundle.OFFLINE_SUBSYSTEM_SPECS
        for matcher in spec.pytest_matchers
        if matcher not in collected_identities
    ]

    spec_files = [_WEB_E2E_DIR / "golden-run.spec.ts"]
    real_dir = _WEB_E2E_DIR / "real"
    if real_dir.is_dir():
        spec_files.extend(sorted(real_dir.glob("*.spec.ts")))
    existing_spec_files = [path for path in spec_files if path.is_file()]
    assert existing_spec_files, f"no Playwright spec files found under {_WEB_E2E_DIR}"

    found_playwright_titles = _extract_playwright_titles(existing_spec_files)
    expected_playwright_titles = set(proof_bundle.EXPECTED_PLAYWRIGHT_IDENTITIES) | {
        title
        for spec in proof_bundle.OFFLINE_SUBSYSTEM_SPECS
        for title in spec.playwright_titles
    }
    missing_playwright = sorted(expected_playwright_titles - found_playwright_titles)

    failures: list[str] = []
    if missing_pytest:
        failures.append(
            "missing pytest identities:\n"
            + "\n".join(f"  {item}" for item in missing_pytest)
        )
    if missing_playwright:
        failures.append(
            "missing Playwright titles:\n"
            + "\n".join(f"  {title}" for title in missing_playwright)
        )
    assert not failures, "\n".join(failures)
