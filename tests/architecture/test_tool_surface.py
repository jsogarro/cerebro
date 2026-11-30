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
import asyncio
import functools
import importlib
import inspect
import pkgutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

import src.agents as agents_pkg
from src.agents.integrations.mcp_tool_specs import build_specs
from src.agents.tools.base_tool import AgentTool
from src.agents.tools.registry import create_default_registry
from src.core.acquisition.snapshots import SnapshotStore
from src.core.tools.spec import ToolSpec
from src.mcp import tools as mcp_tools
from src.mcp.server import build_mcp_server
from src.security.content_sanitizer import ContentSanitizer

REPO_ROOT = Path(__file__).resolve().parents[2]

SCAN_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "src" / "agents" / "tools",
    REPO_ROOT / "src" / "core" / "tools",
    REPO_ROOT / "src" / "mcp" / "tools",
    REPO_ROOT / "src" / "agents" / "integrations",
    REPO_ROOT / "src" / "agents" / "llm_worker_base.py",
    REPO_ROOT / "src" / "agents" / "analytics_agents.py",
    REPO_ROOT / "src" / "mcp" / "server.py",
)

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

# Unambiguous module names flagged when reached as an attribute on another
# object (e.g. asyncio.subprocess.subprocess.run); generic words like code, sh,
# nt, trace, profile, invoke, fabric, docker, and imp stay import-only.
FORBIDDEN_MODULE_ATTRS: frozenset[str] = frozenset(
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
        "runpy",
        "codeop",
        "multiprocessing",
        "posix",
        "pty",
        "pexpect",
        "webbrowser",
        "timeit",
        "cProfile",
        "pdb",
        "pkgutil",
        "zipimport",
        "pydoc",
        "venv",
        "ensurepip",
        "cffi",
        "plumbum",
        "paramiko",
        "asyncssh",
        "ptyprocess",
    }
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__", "breakpoint"}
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
        "CLoader",
        "CUnsafeLoader",
        "CFullLoader",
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
    (
        "src/core/acquisition/fetch_tool.py",
        "import socket",
    ): (
        1,
        "Reads socket.SOCK_STREAM for DNS resolution inside SSRF-checked source.fetch.",
    ),
}

EXPECTED_BUILTIN_TOOLS: frozenset[str] = frozenset(
    {
        "arithmetic",
        "datetime_info",
        "unit_conversion",
    }
)

EXPECTED_AGENT_TOOL_CLASSES: frozenset[str] = frozenset(
    {
        "src.agents.tools.arithmetic_tool.ArithmeticTool",
        "src.agents.tools.datetime_tool.DatetimeTool",
        "src.agents.tools.unit_conversion_tool.UnitConversionTool",
    }
)

EXPECTED_MCP_MODULES: dict[str, str] = {
    "AcademicSearchTool": "academic_search_tool",
    "CitationTool": "citation_tool",
    "KnowledgeGraphTool": "knowledge_graph_tool",
    "StatisticsTool": "statistics_tool",
}

EXPECTED_MCP_SERVER_TOOLS: frozenset[str] = frozenset(
    {
        "get_research_evidence",
        "get_research_results",
        "get_research_status",
        "start_research",
    }
)

EXPECTED_BOUNDARY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "datetime_info",
        "mcp.academic_search",
        "mcp.analyze_statistics",
        "mcp.build_knowledge_graph",
        "mcp.format_citations",
        "source.fetch",
        "unit_conversion",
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


def _guarded_import_from_symbols(module: str, names: list[str]) -> list[str]:
    if module == "os":
        return [f"os.{n}" for n in names if n == "*" or _is_forbidden_os_attr(n)]
    if module == "builtins":
        return [n for n in names if n == "*" or n in FORBIDDEN_BUILTINS]
    if module == "sys":
        return [f"sys.{n}" for n in names if n in {"*", "modules"}]
    return []


def _import_from_symbols(node: ast.ImportFrom) -> list[str]:
    if node.level != 0 or not node.module:
        return []
    root = node.module.split(".")[0]
    if root in FORBIDDEN_MODULES:
        return [f"import {root}"]
    names = [alias.name for alias in node.names]
    symbols = [n for n in names if n in FORBIDDEN_ANY_ATTRS]
    for n in names:
        if n in FORBIDDEN_MODULES:
            symbols.append(f"import {n}")
        elif (stripped := n.lstrip("_")) in FORBIDDEN_MODULES:
            symbols.append(f"import {stripped}")
    symbols += _guarded_import_from_symbols(node.module, names)
    return symbols


def _guarded_base_module(base: ast.expr, aliases: dict[str, str]) -> str | None:
    if isinstance(base, ast.Name):
        return aliases.get(base.id)
    if isinstance(base, ast.Attribute):
        stripped = base.attr.lstrip("_")
        return stripped if stripped in GUARDED_MODULES else None
    return None


def _guarded_attr_symbols(module: str | None, attr: str) -> list[str]:
    if module is not None and attr in FORBIDDEN_GUARDED_ATTRS:
        return [attr]
    if module == "os" and _is_forbidden_os_attr(attr):
        return [f"os.{attr}"]
    if module == "builtins" and attr in FORBIDDEN_BUILTINS:
        return [attr]
    if module == "sys" and attr == "modules":
        return ["sys.modules"]
    return []


def _attribute_symbols(
    node: ast.Attribute, aliases: dict[str, str], parent: ast.AST | None
) -> list[str]:
    attr = node.attr
    if attr in FORBIDDEN_ANY_ATTRS:
        return [attr]
    stripped = attr.lstrip("_")
    if attr in FORBIDDEN_MODULE_ATTRS:
        return [f"attr {attr}"]
    if stripped in FORBIDDEN_MODULE_ATTRS:
        return [f"attr {stripped}"]
    is_attribute_base = isinstance(parent, ast.Attribute) and parent.value is node
    if (
        stripped in GUARDED_MODULES
        and not is_attribute_base
        and isinstance(node.ctx, ast.Load)
    ):
        return [f"bare {stripped}"]
    return _guarded_attr_symbols(_guarded_base_module(node.value, aliases), attr)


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
            symbols = _attribute_symbols(node, aliases, parent)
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


def _all_subclasses(base: type[Any]) -> set[type[Any]]:
    found: set[type[Any]] = set()
    for subclass in base.__subclasses__():
        found.add(subclass)
        found.update(_all_subclasses(subclass))
    return found


def _concrete_agent_tools() -> list[type[AgentTool[Any]]]:
    for _finder, module_name, _is_pkg in pkgutil.walk_packages(
        agents_pkg.__path__, prefix=f"{agents_pkg.__name__}."
    ):
        importlib.import_module(module_name)
    return sorted(
        (
            cls
            for cls in _all_subclasses(AgentTool)
            if cls.__module__.startswith("src.") and not inspect.isabstract(cls)
        ),
        key=lambda cls: f"{cls.__module__}.{cls.__qualname__}",
    )


class _StubSnapshotStore:
    pass


async def _stub_client() -> Any:
    raise RuntimeError("tool surface test must not invoke tool clients")


def _runtime_boundary_specs() -> tuple[ToolSpec, ...]:
    return build_specs(
        client=_stub_client,
        sanitizer=ContentSanitizer(),
        snapshot_store=cast(SnapshotStore, _StubSnapshotStore()),
    )


def _callable_source_file(fn: Any) -> Path:
    target = fn
    while isinstance(target, functools.partial):
        target = target.func
    target = inspect.unwrap(target)
    if inspect.ismethod(target):
        target = target.__func__
    return _source_file(target)


def _source_file(obj: Any) -> Path:
    path_str = inspect.getsourcefile(obj)
    assert path_str is not None, f"Could not resolve source file for {obj!r}"
    return Path(path_str).resolve()


class _StubKernel:
    pass


class _StubAuditLogger:
    pass


def _runtime_mcp_server_surface() -> tuple[
    list[Any], list[Any], list[Any], list[Any], list[Any]
]:
    server = build_mcp_server(
        kernel=cast(Any, _StubKernel()),
        audit_logger=_StubAuditLogger(),
    )

    async def _collect() -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        return (
            list(await server.list_tools()),
            list(await server.list_resources()),
            list(await server.list_resource_templates()),
            list(await server.list_prompts()),
        )

    tools, resources, templates, prompts = asyncio.run(_collect())
    routes = list(server._get_additional_http_routes())
    return tools, resources, templates, prompts, routes


def _collected_scan_files() -> list[Path]:
    files: set[Path] = set()
    for scan_path in SCAN_PATHS:
        if scan_path.is_file():
            files.add(scan_path.resolve())
        else:
            assert scan_path.is_dir(), f"Missing scanned tool path: {scan_path}"
            py_files = sorted(scan_path.rglob("*.py"))
            assert py_files, f"No Python files found under {scan_path}"
            files.update(path.resolve() for path in py_files)
    files.update(_source_file(cls) for cls in _concrete_agent_tools())
    files.update(
        _callable_source_file(spec.handler) for spec in _runtime_boundary_specs()
    )
    mcp_tools_list, *_ = _runtime_mcp_server_surface()
    for tool in mcp_tools_list:
        fn = getattr(tool, "fn", None)
        if fn is not None:
            files.add(_callable_source_file(fn))
    return sorted(files)


def _scan_tool_surface() -> list[Finding]:
    findings: list[Finding] = []
    for path in _collected_scan_files():
        rel_path = path.relative_to(REPO_ROOT).as_posix()
        findings.extend(_scan_source(path.read_text(encoding="utf-8"), rel_path))
    return findings


def _evaluate_findings(
    findings: list[Finding],
    allowlist: dict[tuple[str, str], tuple[int, str]] = ALLOWLISTED_SITES,
) -> tuple[list[Finding], list[str]]:
    counts: Counter[tuple[str, str]] = Counter()
    disallowed: list[Finding] = []
    for finding in findings:
        key = (finding.rel_path, finding.source)
        counts[key] += 1
        allowed = allowlist.get(key)
        if allowed is None or counts[key] > allowed[0]:
            disallowed.append(finding)

    stale = [
        f"{rel_path} {source}: expected {expected_count} allowlisted site(s), "
        f"found {counts[(rel_path, source)]}"
        for (rel_path, source), (expected_count, _reason) in allowlist.items()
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


def test_agent_tool_subclasses_match_snapshot() -> None:
    classes = {
        f"{cls.__module__}.{cls.__qualname__}" for cls in _concrete_agent_tools()
    }
    assert classes == EXPECTED_AGENT_TOOL_CLASSES


def test_builtin_tool_names_match_snapshot() -> None:
    registry = create_default_registry()
    registered = {tool["name"] for tool in registry.list_tools()}
    assert registered == EXPECTED_BUILTIN_TOOLS


def test_mcp_tool_modules_match_snapshot() -> None:
    assert mcp_tools._MODULES == EXPECTED_MCP_MODULES
    for class_name, module_name in EXPECTED_MCP_MODULES.items():
        resolved = getattr(mcp_tools, class_name)
        assert resolved.__name__ == class_name
        assert resolved.__module__ == f"src.mcp.tools.{module_name}"
    missing = "not_a_tool"
    with pytest.raises(AttributeError):
        getattr(mcp_tools, missing)


def test_mcp_server_tool_names_match_snapshot() -> None:
    tools, resources, templates, prompts, routes = _runtime_mcp_server_surface()
    tool_names = [tool.name for tool in tools]
    assert len(tool_names) == len(EXPECTED_MCP_SERVER_TOOLS)
    assert set(tool_names) == EXPECTED_MCP_SERVER_TOOLS
    assert resources == []
    assert templates == []
    assert prompts == []
    assert routes == []


def test_boundary_tool_specs_match_snapshot() -> None:
    names = [spec.name for spec in _runtime_boundary_specs()]
    assert len(names) == len(EXPECTED_BOUNDARY_TOOL_NAMES)
    assert set(names) == EXPECTED_BOUNDARY_TOOL_NAMES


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
        ("from os import *", "os.*"),
        ("from builtins import compile as c", "compile"),
        ("from builtins import *", "*"),
        ("from sys import modules", "sys.modules"),
        ("from sys import *", "sys.*"),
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
        ("yaml.load(s, Loader=yaml.CLoader)", "CLoader"),
        ("yaml.load(s, Loader=yaml.CUnsafeLoader)", "CUnsafeLoader"),
        ("yaml.load(s, Loader=yaml.CFullLoader)", "CFullLoader"),
        ("yaml.unsafe_load_all(s)", "unsafe_load_all"),
        ("yaml.full_load_all(s)", "full_load_all"),
        ("loader.load_module('m')", "load_module"),
        ("asyncio.subprocess.subprocess.run(['id'])", "attr subprocess"),
        ("from asyncio.base_subprocess import subprocess", "import subprocess"),
        ("from logging.handlers import pickle", "import pickle"),
        ("o = shutil.os\no.system('id')", "bare os"),
        ("breakpoint()", "breakpoint"),
    ],
)
def test_scanner_flags_execution_primitive(snippet: str, symbol: str) -> None:
    symbols = [f.symbol for f in _scan_source(snippet, "src/agents/tools/x.py")]
    assert symbol in symbols


@pytest.mark.parametrize("module", sorted(FORBIDDEN_MODULES))
def test_scanner_flags_every_forbidden_module(module: str) -> None:
    symbols = [
        f.symbol for f in _scan_source(f"import {module}\n", "src/agents/tools/x.py")
    ]
    assert f"import {module}" in symbols


@pytest.mark.parametrize("attr", sorted(FORBIDDEN_OS_EXACT))
def test_scanner_flags_every_forbidden_os_attr(attr: str) -> None:
    symbols = [
        f.symbol for f in _scan_source(f"os.{attr}()\n", "src/agents/tools/x.py")
    ]
    assert f"os.{attr}" in symbols


@pytest.mark.parametrize("name", sorted(FORBIDDEN_BUILTINS))
def test_scanner_flags_every_forbidden_builtin(name: str) -> None:
    symbols = [f.symbol for f in _scan_source(f"{name}()\n", "src/agents/tools/x.py")]
    assert name in symbols


@pytest.mark.parametrize("name", sorted(FORBIDDEN_NAMES))
def test_scanner_flags_every_forbidden_name(name: str) -> None:
    symbols = [f.symbol for f in _scan_source(f"{name}()\n", "src/agents/tools/x.py")]
    assert name in symbols


@pytest.mark.parametrize("attr", sorted(FORBIDDEN_ANY_ATTRS))
def test_scanner_flags_every_forbidden_any_attr(attr: str) -> None:
    symbols = [f.symbol for f in _scan_source(f"x.{attr}\n", "src/agents/tools/x.py")]
    assert attr in symbols


@pytest.mark.parametrize("module", sorted(FORBIDDEN_MODULE_ATTRS))
def test_scanner_flags_every_forbidden_module_attr(module: str) -> None:
    symbols = [
        f.symbol for f in _scan_source(f"x.{module}.run()\n", "src/agents/tools/x.py")
    ]
    assert f"attr {module}" in symbols


def test_scanner_ignores_benign_lookalikes() -> None:
    sample = """
import re
import platform
import yaml

def ok(tool, task, cursor, text, exc, result, obj):
    re.compile("abc")
    tool.execute()
    cursor.execute("select 1")
    platform.system()
    getattr(task, "id", "")
    os.environ.get("HOME")
    yaml.safe_load(text)
    yaml.load(text, Loader=yaml.SafeLoader)
    yaml.load(text, Loader=yaml.CSafeLoader)
    exc.code
    result.sh
    obj.trace
"""
    assert _scan_source(sample, "src/agents/tools/x.py") == []


VETTED_IMPORT = "__import__(f'src.mcp.tools.{module_name}', fromlist=[name])"


def test_allowlist_rejects_a_second_vetted_call() -> None:
    source = f"a = {VETTED_IMPORT}\nb = {VETTED_IMPORT}\n"
    init_allowlist = {
        k: v
        for k, v in ALLOWLISTED_SITES.items()
        if k[0] == "src/mcp/tools/__init__.py"
    }
    disallowed, stale = _evaluate_findings(
        _scan_source(source, "src/mcp/tools/__init__.py"),
        allowlist=init_allowlist,
    )
    assert [f.lineno for f in disallowed] == [2]
    assert stale == []


def test_allowlist_rejects_a_changed_vetted_call() -> None:
    init_allowlist = {
        k: v
        for k, v in ALLOWLISTED_SITES.items()
        if k[0] == "src/mcp/tools/__init__.py"
    }
    disallowed, stale = _evaluate_findings(
        _scan_source("a = __import__(name)\n", "src/mcp/tools/__init__.py"),
        allowlist=init_allowlist,
    )
    assert [f.symbol for f in disallowed] == ["__import__"]
    assert len(stale) == 1
