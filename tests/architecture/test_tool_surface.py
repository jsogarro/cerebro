"""Tool-surface tripwire: no code-execution primitive may enter an agent or MCP tool.

Agents read untrusted papers and third-party PDFs; adding ``subprocess``, ``eval``,
``os.system``, or a new tool widens the prompt-injection-to-execution surface and
must fail CI unless the same PR explicitly edits this test for review.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.agents.tools.registry import create_default_registry
from src.mcp import tools as mcp_tools

REPO_ROOT = Path(__file__).resolve().parents[2]

TOOL_DIRS: tuple[Path, ...] = (
    REPO_ROOT / "src" / "agents" / "tools",
    REPO_ROOT / "src" / "core" / "tools",
    REPO_ROOT / "src" / "mcp" / "tools",
    REPO_ROOT / "src" / "agents" / "integrations",
)

FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "pickle",
        "marshal",
        "ctypes",
        "socket",
        "importlib",
        "multiprocessing",
        "shelve",
        "pty",
    }
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
    }
)

FORBIDDEN_OS_EXACT: frozenset[str] = frozenset({"system", "popen"})
FORBIDDEN_OS_PREFIXES: tuple[str, ...] = ("exec", "spawn")

# (repo-relative path, symbol): (expected count, justification)
# Count is exact: a second call in the same file fails, and removing the site
# fails until this entry is deleted.
ALLOWLISTED_SITES: dict[tuple[str, str], tuple[int, str]] = {
    (
        "src/mcp/tools/__init__.py",
        "__import__",
    ): (
        1,
        "Lazy export resolver imports only values from the fixed _MODULES map.",
    ),
}

EXPECTED_BUILTIN_TOOLS: frozenset[str] = frozenset(
    {
        "arithmetic",
        "datetime_info",
        "unit_conversion",
    }
)

EXPECTED_MCP_MODULES: frozenset[str] = frozenset(
    {
        "AcademicSearchTool",
        "CitationTool",
        "KnowledgeGraphTool",
        "StatisticsTool",
    }
)


@dataclass(frozen=True)
class Finding:
    rel_path: str
    lineno: int
    symbol: str


def _is_forbidden_os_attr(attr: str) -> bool:
    return attr in FORBIDDEN_OS_EXACT or attr.startswith(FORBIDDEN_OS_PREFIXES)


def _module_aliases(tree: ast.AST, module_name: str) -> set[str]:
    aliases = {module_name}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == module_name and alias.asname:
                    aliases.add(alias.asname)
    return aliases


def _scan_source(source: str, rel_path: str) -> list[Finding]:
    """Return forbidden import and execution-primitive findings for one module."""
    tree = ast.parse(source, filename=rel_path)
    os_aliases = _module_aliases(tree, "os")
    builtins_aliases = _module_aliases(tree, "builtins")

    raw: list[tuple[int, int, Finding]] = []

    def record(lineno: int, col_offset: int, symbol: str) -> None:
        raw.append((lineno, col_offset, Finding(rel_path, lineno, symbol)))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    record(node.lineno, node.col_offset, f"import {root}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_MODULES:
                record(node.lineno, node.col_offset, f"import {root}")
            elif node.module == "os":
                for alias in node.names:
                    if alias.name == "*" or _is_forbidden_os_attr(alias.name):
                        record(node.lineno, node.col_offset, f"os.{alias.name}")
            elif node.module == "builtins":
                for alias in node.names:
                    if alias.name == "*" or alias.name in FORBIDDEN_BUILTINS:
                        record(node.lineno, node.col_offset, alias.name)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_BUILTINS:
                record(node.lineno, node.col_offset, func.id)
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id in os_aliases and _is_forbidden_os_attr(func.attr):
                    record(node.lineno, node.col_offset, f"os.{func.attr}")
                elif (
                    func.value.id in builtins_aliases
                    and func.attr in FORBIDDEN_BUILTINS
                ):
                    record(node.lineno, node.col_offset, func.attr)

    raw.sort(key=lambda item: (item[0], item[1]))
    return [finding for _, _, finding in raw]


def _scan_tool_surface() -> list[Finding]:
    findings: list[Finding] = []
    for directory in TOOL_DIRS:
        assert directory.is_dir(), f"Missing scanned tool directory: {directory}"
        py_files = sorted(directory.rglob("*.py"))
        assert py_files, f"No Python files found under {directory}"
        for path in py_files:
            rel_path = path.relative_to(REPO_ROOT).as_posix()
            findings.extend(_scan_source(path.read_text(encoding="utf-8"), rel_path))
    return findings


def _evaluate_findings(
    findings: list[Finding],
) -> tuple[list[Finding], list[str]]:
    counts: Counter[tuple[str, str]] = Counter()
    disallowed: list[Finding] = []
    for finding in findings:
        key = (finding.rel_path, finding.symbol)
        counts[key] += 1
        allowed = ALLOWLISTED_SITES.get(key)
        if allowed is None or counts[key] > allowed[0]:
            disallowed.append(finding)

    stale = [
        f"{rel_path} {symbol}: expected {expected_count} allowlisted site(s), "
        f"found {counts[(rel_path, symbol)]}"
        for (rel_path, symbol), (expected_count, _reason) in ALLOWLISTED_SITES.items()
        if counts[(rel_path, symbol)] < expected_count
    ]
    return disallowed, stale


def test_tool_surface_has_no_forbidden_imports_or_execution_calls() -> None:
    findings = _scan_tool_surface()
    disallowed, stale = _evaluate_findings(findings)
    assert not disallowed, (
        "Forbidden execution primitive(s) in tool surface: "
        + ", ".join(f"{f.rel_path}:{f.lineno} ({f.symbol})" for f in disallowed)
    )
    assert not stale, (
        "Stale allowlist entr(ies) in test_tool_surface.py — remove them: "
        + "; ".join(stale)
    )


def test_builtin_tool_names_match_snapshot() -> None:
    registry = create_default_registry()
    registered = {tool["name"] for tool in registry.list_tools()}
    assert registered == EXPECTED_BUILTIN_TOOLS


def test_mcp_tool_modules_match_snapshot() -> None:
    assert set(mcp_tools._MODULES) == EXPECTED_MCP_MODULES


def test_scanner_catches_forbidden_primitives_and_enforces_allowlist() -> None:
    sample = """
import subprocess
import importlib.util
import os as _os
import re
from pickle import loads
from os import system
from builtins import compile as builtin_compile

def bad(x):
    _os.system("id")
    os.popen("id")
    os.execv("/bin/sh", [])
    os.spawnlp(0, "sh")
    eval(x)
    exec(x)
    compile(x, "<f>", "exec")
    __import__("os")
    builtins.eval(x)

def ok(tool):
    re.compile("abc")
    tool.execute()
"""
    findings = _scan_source(sample, "src/agents/tools/example.py")
    symbols = [f.symbol for f in findings]
    assert symbols == [
        "import subprocess",
        "import importlib",
        "import pickle",
        "os.system",
        "compile",
        "os.system",
        "os.popen",
        "os.execv",
        "os.spawnlp",
        "eval",
        "exec",
        "compile",
        "__import__",
        "eval",
    ]

    two_imports = """
def __getattr__(name):
    a = __import__(name)
    b = __import__(name)
    return a, b
"""
    disallowed, stale = _evaluate_findings(
        _scan_source(two_imports, "src/mcp/tools/__init__.py")
    )
    assert len(disallowed) == 1
    assert disallowed[0].symbol == "__import__"
    assert stale == []
