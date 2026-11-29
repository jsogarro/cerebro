"""Tool-surface tripwire: no code-execution primitive may enter an agent or MCP tool.

Agents read untrusted papers and third-party PDFs; adding ``subprocess``, ``eval``,
``os.system``, or a new tool widens the prompt-injection-to-execution surface and
must fail CI unless the same PR explicitly edits this test for review.

This is a tripwire against plain additions, not a sandbox: the scan is per file
(a scanned tool importing an unscanned helper that shells out is not caught) and a
denylist cannot enumerate every string-built name. Names are matched
conservatively, so a local ``compile`` is flagged too; allowlist it, do not loosen
the rule.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.agents.tools.registry import create_default_registry
from src.mcp import tools as mcp_tools

REPO_ROOT = Path(__file__).resolve().parents[2]

SCAN_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "src" / "agents" / "tools",
    REPO_ROOT / "src" / "core" / "tools",
    REPO_ROOT / "src" / "mcp" / "tools",
    REPO_ROOT / "src" / "agents" / "integrations",
    REPO_ROOT / "src" / "mcp" / "server.py",
)

MCP_SERVER = REPO_ROOT / "src" / "mcp" / "server.py"
MCP_TOOL_SPECS = REPO_ROOT / "src" / "agents" / "integrations" / "mcp_tool_specs.py"

FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "_posixsubprocess",
        "pickle",
        "_pickle",
        "marshal",
        "shelve",
        "dill",
        "cloudpickle",
        "joblib",
        "ctypes",
        "_ctypes",
        "socket",
        "_socket",
        "importlib",
        "imp",
        "_imp",
        "runpy",
        "code",
        "codeop",
        "multiprocessing",
        "posix",
        "nt",
        "pty",
        "pexpect",
        "sh",
        "webbrowser",
        "timeit",
        "cProfile",
        "profile",
        "pdb",
        "pkgutil",
        "zipimport",
        "trace",
        "pydoc",
        "venv",
        "ensurepip",
        "docker",
        "cffi",
        "invoke",
        "plumbum",
        "paramiko",
        "asyncssh",
        "ptyprocess",
        "fabric",
    }
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__"}
)

# Introspection that reaches builtins or modules by string, defeating a name scan.
FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {"__builtins__", "globals", "locals", "vars"}
)

# Process-spawning attributes with no benign meaning on any receiver.
FORBIDDEN_ANY_ATTRS: frozenset[str] = frozenset(
    {
        "create_subprocess_exec",
        "create_subprocess_shell",
        "subprocess_exec",
        "subprocess_shell",
        "ProcessPoolExecutor",
        "run_process",
        "open_process",
        "Popen",
        "__globals__",
        "__subclasses__",
        "__builtins__",
        "__code__",
        "read_pickle",
        "unsafe_load",
        "full_load",
        "Loader",
        "UnsafeLoader",
        "FullLoader",
        "unsafe_load_all",
        "full_load_all",
        "load_module",
    }
)

FORBIDDEN_OS_EXACT: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "fork",
        "forkpty",
        "startfile",
        "posix_spawn",
        "posix_spawnp",
        "kill",
        "killpg",
    }
)
FORBIDDEN_OS_PREFIXES: tuple[str, ...] = ("exec", "spawn")

GUARDED_MODULES: tuple[str, ...] = ("os", "builtins", "sys")
FORBIDDEN_GUARDED_ATTRS: frozenset[str] = frozenset(
    {"__dict__", "__getattribute__", "__getattr__"}
)

# (repo-relative path, exact call source): (expected count, justification)
# Keyed on the call source so changing the vetted call's argument fails too;
# removing the site fails until this entry is deleted.
ALLOWLISTED_SITES: dict[tuple[str, str], tuple[int, str]] = {
    (
        "src/mcp/tools/__init__.py",
        "__import__(f'src.mcp.tools.{module_name}', fromlist=[name])",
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

EXPECTED_MCP_SERVER_TOOLS: frozenset[str] = frozenset(
    {
        "get_research_evidence",
        "get_research_results",
        "get_research_status",
        "start_research",
    }
)

MCP_SERVER_TOOL_IMPORT_METHODS: frozenset[str] = frozenset(
    {"mount", "add_provider", "from_fastapi", "from_openapi", "import_server"}
)

EXPECTED_BOUNDARY_TOOL_SPECS: frozenset[str] = frozenset(
    {
        "TOOL_ACADEMIC_SEARCH",
        "TOOL_ANALYZE_STATISTICS",
        "TOOL_BUILD_KNOWLEDGE_GRAPH",
        "TOOL_DATETIME_INFO",
        "TOOL_FORMAT_CITATIONS",
        "TOOL_SOURCE_FETCH",
        "TOOL_UNIT_CONVERSION",
    }
)


@dataclass(frozen=True)
class Finding:
    rel_path: str
    lineno: int
    symbol: str
    source: str


def _is_forbidden_os_attr(attr: str) -> bool:
    return attr in FORBIDDEN_OS_EXACT or attr.startswith(FORBIDDEN_OS_PREFIXES)


def _module_aliases(tree: ast.AST) -> dict[str, str]:
    """Map every local name bound to a guarded module to that module."""
    aliases = {name: name for name in GUARDED_MODULES}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in GUARDED_MODULES and alias.asname:
                    aliases[alias.asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            for alias in node.names:
                stripped = alias.name.lstrip("_")
                if stripped in GUARDED_MODULES:
                    aliases[alias.asname or alias.name] = stripped
    return aliases


def _import_symbols(node: ast.Import) -> list[str]:
    roots = (alias.name.split(".")[0] for alias in node.names)
    return [f"import {root}" for root in roots if root in FORBIDDEN_MODULES]


def _import_from_symbols(node: ast.ImportFrom) -> list[str]:
    if node.level != 0 or not node.module:
        return []
    root = node.module.split(".")[0]
    if root in FORBIDDEN_MODULES:
        return [f"import {root}"]
    names = [alias.name for alias in node.names]
    symbols = [n for n in names if n in FORBIDDEN_ANY_ATTRS]
    if node.module == "os":
        symbols += [f"os.{n}" for n in names if n == "*" or _is_forbidden_os_attr(n)]
    elif node.module == "builtins":
        symbols += [n for n in names if n == "*" or n in FORBIDDEN_BUILTINS]
    elif node.module == "sys":
        symbols += [f"sys.{n}" for n in names if n in {"*", "modules"}]
    return symbols


def _attribute_symbols(node: ast.Attribute, aliases: dict[str, str]) -> list[str]:
    attr = node.attr
    if attr in FORBIDDEN_ANY_ATTRS:
        return [attr]
    base = node.value
    if isinstance(base, ast.Name):
        module = aliases.get(base.id)
    elif isinstance(base, ast.Attribute):
        stripped = base.attr.lstrip("_")
        module = stripped if stripped in GUARDED_MODULES else None
    else:
        module = None
    if module is not None and attr in FORBIDDEN_GUARDED_ATTRS:
        return [attr]
    if module == "os" and _is_forbidden_os_attr(attr):
        return [f"os.{attr}"]
    if module == "builtins" and attr in FORBIDDEN_BUILTINS:
        return [attr]
    if module == "sys" and attr == "modules":
        return ["sys.modules"]
    return []


def _name_symbols(
    node: ast.Name, aliases: dict[str, str], parent: ast.AST | None
) -> list[str]:
    if node.id in FORBIDDEN_BUILTINS or node.id in FORBIDDEN_NAMES:
        return [node.id]
    module = aliases.get(node.id)
    is_attribute_base = isinstance(parent, ast.Attribute) and parent.value is node
    if module and not is_attribute_base and isinstance(node.ctx, ast.Load):
        return [f"bare {module}"]
    return []


def _getattr_symbols(node: ast.Call) -> list[str]:
    if not (isinstance(node.func, ast.Name) and node.func.id == "getattr"):
        return []
    forbidden = FORBIDDEN_BUILTINS | FORBIDDEN_OS_EXACT | FORBIDDEN_ANY_ATTRS
    return [
        f"getattr {arg.value}"
        for arg in node.args[1:2]
        if isinstance(arg, ast.Constant) and arg.value in forbidden
    ]


def _scan_source(source: str, rel_path: str) -> list[Finding]:
    """Return forbidden import and execution-primitive findings for one module."""
    tree = ast.parse(source, filename=rel_path)
    aliases = _module_aliases(tree)
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }

    raw: list[tuple[int, int, Finding]] = []
    for node in ast.walk(tree):
        parent = parents.get(node)
        if isinstance(node, ast.Import):
            symbols = _import_symbols(node)
        elif isinstance(node, ast.ImportFrom):
            symbols = _import_from_symbols(node)
        elif isinstance(node, ast.Attribute):
            symbols = _attribute_symbols(node, aliases)
        elif isinstance(node, ast.Name):
            symbols = _name_symbols(node, aliases, parent)
        elif isinstance(node, ast.Call):
            symbols = _getattr_symbols(node)
        else:
            continue
        site = parent if isinstance(parent, ast.Call) and parent.func is node else node
        raw.extend(
            (
                node.lineno,
                node.col_offset,
                Finding(rel_path, node.lineno, symbol, ast.unparse(site)),
            )
            for symbol in symbols
        )

    raw.sort(key=lambda item: (item[0], item[1]))
    return [finding for _, _, finding in raw]


def _scan_tool_surface() -> list[Finding]:
    findings: list[Finding] = []
    for scan_path in SCAN_PATHS:
        if scan_path.is_file():
            py_files = [scan_path]
        else:
            assert scan_path.is_dir(), f"Missing scanned tool path: {scan_path}"
            py_files = sorted(scan_path.rglob("*.py"))
        assert py_files, f"No Python files found under {scan_path}"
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
        key = (finding.rel_path, finding.source)
        counts[key] += 1
        allowed = ALLOWLISTED_SITES.get(key)
        if allowed is None or counts[key] > allowed[0]:
            disallowed.append(finding)

    stale = [
        f"{rel_path} {source}: expected {expected_count} allowlisted site(s), "
        f"found {counts[(rel_path, source)]}"
        for (rel_path, source), (expected_count, _reason) in ALLOWLISTED_SITES.items()
        if counts[(rel_path, source)] < expected_count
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


def _decorated_tool_names(tree: ast.AST) -> tuple[set[str], set[ast.AST]]:
    decorator_nodes: set[ast.AST] = set()
    registered: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for decorator in node.decorator_list:
            decorator_nodes.add(decorator)
            callee = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(callee, ast.Attribute) and callee.attr == "tool":
                registered.add(node.name)
    return registered, decorator_nodes


def _is_fastmcp_call(call: ast.Call) -> bool:
    func = call.func
    return (isinstance(func, ast.Name) and func.id == "FastMCP") or (
        isinstance(func, ast.Attribute) and func.attr == "FastMCP"
    )


def _imperative_tool_name(call: ast.Call) -> str | None:
    func = call.func
    if not isinstance(func, ast.Attribute):
        return None
    if func.attr in {"add_tool", "tool"}:
        arg0 = call.args[0] if call.args else None
        return arg0.id if isinstance(arg0, ast.Name) else "<call>"
    if func.attr in MCP_SERVER_TOOL_IMPORT_METHODS:
        return f"<{func.attr}>"
    return None


def _extract_mcp_server_tools(source: str) -> tuple[set[str], int]:
    tree = ast.parse(source)
    registered, decorator_nodes = _decorated_tool_names(tree)
    fastmcp_calls = 0

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _is_fastmcp_call(node):
            fastmcp_calls += 1
        if node not in decorator_nodes:
            tool_name = _imperative_tool_name(node)
            if tool_name is not None:
                registered.add(tool_name)

    return registered, fastmcp_calls


def test_mcp_server_tool_names_match_snapshot() -> None:
    registered, fastmcp_calls = _extract_mcp_server_tools(
        MCP_SERVER.read_text(encoding="utf-8")
    )
    assert fastmcp_calls == 1
    assert registered == EXPECTED_MCP_SERVER_TOOLS


@pytest.mark.parametrize(
    ("snippet", "expected_tools"),
    [
        ("@server.tool()\ndef f():\n    pass\n", {"f"}),
        ("@app.tool\nasync def f():\n    pass\n", {"f"}),
        ("x.add_tool(f)\n", {"f"}),
        ("mcp.tool()(f)\n", {"<call>"}),
        ("mcp.mount(sub)\n", {"<mount>"}),
        ("mcp.add_provider(p)\n", {"<add_provider>"}),
        ("FastMCP.from_fastapi(app)\n", {"<from_fastapi>"}),
        ("FastMCP.from_openapi(spec)\n", {"<from_openapi>"}),
        ("mcp.import_server(other)\n", {"<import_server>"}),
    ],
)
def test_mcp_server_tool_extractor_catches_registration_forms(
    snippet: str, expected_tools: set[str]
) -> None:
    tools, _ = _extract_mcp_server_tools(snippet)
    assert tools == expected_tools


def test_mcp_server_tool_extractor_counts_fastmcp_instances() -> None:
    _, count = _extract_mcp_server_tools('a = FastMCP("a")\nb = FastMCP("b")\n')
    assert count == 2


def _extract_tool_spec_names(source: str) -> list[str]:
    tree = ast.parse(source)
    names: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name_kw = next(
            (kw.value for kw in node.keywords if kw.arg == "name"),
            None,
        )
        if name_kw is not None:
            names.append(ast.unparse(name_kw))
            continue
        func = node.func
        is_tool_spec = (isinstance(func, ast.Name) and func.id == "ToolSpec") or (
            isinstance(func, ast.Attribute) and func.attr == "ToolSpec"
        )
        if not is_tool_spec:
            continue
        names.append(ast.unparse(node.args[0]) if node.args else "<call>")
    return names


def test_boundary_tool_specs_match_snapshot() -> None:
    names = _extract_tool_spec_names(MCP_TOOL_SPECS.read_text(encoding="utf-8"))
    assert len(names) == len(EXPECTED_BOUNDARY_TOOL_SPECS)
    assert set(names) == EXPECTED_BOUNDARY_TOOL_SPECS


@pytest.mark.parametrize(
    ("snippet", "expected"),
    [
        ("ToolSpec(name=TOOL_X, version='1')", ["TOOL_X"]),
        ("mod.ToolSpec(name='extra')", ["'extra'"]),
        ("ToolSpec('pos', '1')", ["'pos'"]),
        ("ToolSpec(**kw)", ["<call>"]),
        (
            "hardened_source_fetch_tool(store=s, name=TOOL_SOURCE_FETCH)",
            ["TOOL_SOURCE_FETCH"],
        ),
        ("snapshot_fetch_tool(store=s, name=TOOL_EXTRA)", ["TOOL_EXTRA"]),
    ],
)
def test_tool_spec_extractor_catches_name_forms(
    snippet: str, expected: list[str]
) -> None:
    assert _extract_tool_spec_names(snippet) == expected


@pytest.mark.parametrize(
    ("snippet", "symbol"),
    [
        ("import subprocess", "import subprocess"),
        ("import importlib.util", "import importlib"),
        ("from pickle import loads", "import pickle"),
        ("import _pickle", "import _pickle"),
        ("import timeit", "import timeit"),
        ("import cProfile", "import cProfile"),
        ("import profile", "import profile"),
        ("import pdb", "import pdb"),
        ("import pkgutil", "import pkgutil"),
        ("import zipimport", "import zipimport"),
        ("import _ctypes", "import _ctypes"),
        ("import _socket", "import _socket"),
        ("import imp", "import imp"),
        ("import _imp", "import _imp"),
        ("import trace", "import trace"),
        ("import pydoc", "import pydoc"),
        ("import venv", "import venv"),
        ("import ensurepip", "import ensurepip"),
        ("import docker", "import docker"),
        ("import cffi", "import cffi"),
        ("import invoke", "import invoke"),
        ("import plumbum", "import plumbum"),
        ("import paramiko", "import paramiko"),
        ("import asyncssh", "import asyncssh"),
        ("import ptyprocess", "import ptyprocess"),
        ("import fabric", "import fabric"),
        ("import runpy", "import runpy"),
        ("import posix", "import posix"),
        ("from os import system", "os.system"),
        ("from builtins import compile as c", "compile"),
        ("from sys import modules", "sys.modules"),
        ("import os as _os\n_os.system('id')", "os.system"),
        ("from shutil import os as o\no.system('id')", "os.system"),
        ("from posixpath import os as o\no.system('id')", "os.system"),
        ("from tempfile import _os\n_os.system('id')", "os.system"),
        ("from tempfile import _os as o\no.system('id')", "os.system"),
        ("from shutil import sys as s\ns.modules['subprocess']", "sys.modules"),
        ("os.popen('id')", "os.popen"),
        ("os.execv('/bin/sh', [])", "os.execv"),
        ("os.spawnlp(0, 'sh')", "os.spawnlp"),
        ("os.posix_spawn('a', [], {})", "os.posix_spawn"),
        ("os.fork()", "os.fork"),
        ("f = os.system", "os.system"),
        ("x = os", "bare os"),
        ("getattr(os, 'system')('id')", "bare os"),
        ("import os.path as p\np.os.system('x')", "os.system"),
        ("tempfile._os.system('id')", "os.system"),
        ("shutil.sys.modules['subprocess']", "sys.modules"),
        ("mod._builtins.eval(x)", "eval"),
        ("eval(x)", "eval"),
        ("exec(x)", "exec"),
        ("compile(x, '<f>', 'exec')", "compile"),
        ("__import__('os')", "__import__"),
        ("f = eval", "eval"),
        ("list(map(eval, xs))", "eval"),
        ("builtins.eval(x)", "eval"),
        ("builtins.__dict__['eval']", "__dict__"),
        ("os.__dict__['system']", "__dict__"),
        ("os.__getattribute__('system')", "__getattribute__"),
        ("os.__getattr__('system')", "__getattr__"),
        ("sys.__dict__['modules']", "__dict__"),
        ("builtins.__getattribute__('eval')", "__getattribute__"),
        ("__builtins__['eval']", "__builtins__"),
        ("globals()['ev' + 'al']", "globals"),
        ("vars(m)['system']", "vars"),
        ("getattr(obj, 'eval')", "getattr eval"),
        ("sys.modules['subprocess']", "sys.modules"),
        ("asyncio.create_subprocess_exec('ls')", "create_subprocess_exec"),
        ("from asyncio import create_subprocess_shell", "create_subprocess_shell"),
        ("loop.subprocess_exec(p)", "subprocess_exec"),
        ("from concurrent.futures import ProcessPoolExecutor", "ProcessPoolExecutor"),
        ("anyio.run_process(['id'])", "run_process"),
        ("anyio.open_process(['id'])", "open_process"),
        ("psutil.Popen(['id'])", "Popen"),
        ("f.__globals__['os']", "__globals__"),
        ("().__class__.__base__.__subclasses__()", "__subclasses__"),
        ("f.__builtins__['eval']", "__builtins__"),
        ("f.__code__", "__code__"),
        ("pd.read_pickle(p)", "read_pickle"),
        ("yaml.unsafe_load(s)", "unsafe_load"),
        ("yaml.full_load(s)", "full_load"),
        ("yaml.load(s, Loader=yaml.Loader)", "Loader"),
        ("yaml.load(s, Loader=yaml.UnsafeLoader)", "UnsafeLoader"),
        ("yaml.load(s, Loader=yaml.FullLoader)", "FullLoader"),
        ("yaml.unsafe_load_all(s)", "unsafe_load_all"),
        ("yaml.full_load_all(s)", "full_load_all"),
        ("loader.load_module('m')", "load_module"),
    ],
)
def test_scanner_flags_execution_primitive(snippet: str, symbol: str) -> None:
    symbols = [f.symbol for f in _scan_source(snippet, "src/agents/tools/x.py")]
    assert symbol in symbols


def test_scanner_ignores_benign_lookalikes() -> None:
    sample = """
import re
import platform
import yaml

def ok(tool, task, cursor, text):
    re.compile("abc")
    tool.execute()
    cursor.execute("select 1")
    platform.system()
    getattr(task, "id", "")
    os.environ.get("HOME")
    yaml.safe_load(text)
    yaml.load(text, Loader=yaml.SafeLoader)
"""
    assert _scan_source(sample, "src/agents/tools/x.py") == []


VETTED_IMPORT = "__import__(f'src.mcp.tools.{module_name}', fromlist=[name])"


def test_allowlist_rejects_a_second_vetted_call() -> None:
    source = f"a = {VETTED_IMPORT}\nb = {VETTED_IMPORT}\n"
    disallowed, stale = _evaluate_findings(
        _scan_source(source, "src/mcp/tools/__init__.py")
    )
    assert [f.lineno for f in disallowed] == [2]
    assert stale == []


def test_allowlist_rejects_a_changed_vetted_call() -> None:
    disallowed, stale = _evaluate_findings(
        _scan_source("a = __import__(name)\n", "src/mcp/tools/__init__.py")
    )
    assert [f.symbol for f in disallowed] == ["__import__"]
    assert len(stale) == 1
