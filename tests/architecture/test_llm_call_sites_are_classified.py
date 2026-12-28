"""Ratchet worker, router, Gemini and invocation entry points, counting repeated calls.

The scanner does not follow a model callable returned by a higher-order helper
through assignment to a later call.
"""

import ast
import os
import subprocess
import symtable
from collections import Counter
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
CALLEES = {
    "route_and_generate",
    "generate_content",
    "generate_structured_content",
    "_generate_with_routing",
    "_generate_structured_with_routing",
    "_generate_tracked_with_routing",
    "_generate_with_gemini",
    "generate_research_plan",
    "invoke_model",
    "generate_content_result",
    "complete",
    "_generate_content",
    "_send_with_routing",
    "_route_call",
    "_metered_route_and_generate",
    "_gemini_response",
}

GOVERNED = [
    ("agents/critique/panel.py", "_run_role", "complete"),
    ("services/revision/core.py", "_Run.call", "complete"),
    ("services/document_fence.py", "FencedReviewModel.complete", "complete"),
    (
        "services/gemini_service.py",
        "GeminiService._generate_content",
        "generate_content_result",
    ),
    (
        "services/gemini_service.py",
        "GeminiService.generate_content",
        "_generate_content",
    ),
    (
        "services/gemini_service.py",
        "GeminiService.generate_structured_content",
        "_generate_content",
    ),
    (
        "ai_brain/providers/gemini_provider.py",
        "GeminiProvider._generate_via_service",
        "generate_content_result",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._gemini_response",
        "generate_content_result",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._generate_with_gemini",
        "_gemini_response",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._metered_route_and_generate",
        "_route_call",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._send_with_routing",
        "_route_call",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._generate_tracked_with_routing",
        "_send_with_routing",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._generate_with_routing",
        "_send_with_routing",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._generate_structured_with_routing",
        "_metered_route_and_generate",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._generate_structured_with_routing",
        "_metered_route_and_generate",
    ),
    (
        "agents/citation_agent.py",
        "CitationAgent._format_citations_with_gemini",
        "_generate_structured_with_routing",
    ),
    (
        "agents/comparative_analysis_agent.py",
        "ComparativeAnalysisAgent._analyze_comparison_with_prompt",
        "_generate_tracked_with_routing",
    ),
    (
        "agents/literature_review_agent.py",
        "LiteratureReviewAgent._analyze_literature_with_prompt",
        "_generate_tracked_with_routing",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._route_call.call",
        "route_and_generate",
    ),
    ("agents/llm_worker_base.py", "LLMWorkerAgentBase._route_call", "invoke_model"),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._send_with_routing",
        "_generate_with_gemini",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._send_with_routing",
        "_generate_with_gemini",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._generate_with_gemini",
        "generate_content",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._generate_with_gemini",
        "invoke_model",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._generate_structured_with_routing",
        "generate_structured_content",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._generate_structured_with_routing",
        "generate_structured_content",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase._execute_model_tool_call",
        "_generate_with_routing",
    ),
    (
        "agents/llm_worker_base.py",
        "LLMWorkerAgentBase.execute",
        "_generate_with_routing",
    ),
    (
        "agents/methodology_agent.py",
        "MethodologyAgent.execute",
        "_generate_structured_with_routing",
    ),
    (
        "agents/synthesis_agent.py",
        "SynthesisAgent.execute",
        "_generate_structured_with_routing",
    ),
    (
        "services/critique_service.py",
        "make_document_job_governor.govern",
        "invoke_model",
    ),
    (
        "services/critique_service.py",
        "make_document_job_governor.govern",
        "invoke_model",
    ),
]
KNOWN_UNGOVERNED = [
    (
        "agents/supervisors/research_quality_validator.py",
        "ResearchQualityValidator.validate_sources",
        "generate_structured_content",
    ),
    (
        "agents/supervisors/research_quality_validator.py",
        "ResearchQualityValidator.graduate_review",
        "generate_structured_content",
    ),
    (
        "agents/supervisors/research_quality_validator.py",
        "ResearchQualityValidator._run_copyedit_pass",
        "generate_structured_content",
    ),
    (
        "agents/supervisors/research_quality_validator.py",
        "ResearchQualityValidator._build_revised_paper",
        "generate_content",
    ),
    (
        "agents/supervisors/research_supervisor.py",
        "ResearchSupervisor._generate_paper_sections",
        "generate_content",
    ),
    (
        "api/services/real_supervisor_executor.py",
        "resolve_conflict_with_supervisor",
        "generate_content",
    ),
    (
        "api/services/supervisor_coordination_service.py",
        "SupervisorCoordinationService._synthesize_results",
        "generate_content",
    ),
]


DIRECT_NAMES = {name: name for name in CALLEES - {"complete"}}
DIRECT_NAMES["getattr"] = "getattr"
FUNCTION_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTION_SCOPES, ast.ClassDef)


def _target(node, aliases):
    if isinstance(node, ast.Attribute) and node.attr in CALLEES:
        return node.attr
    if isinstance(node, ast.Name):
        return aliases.get(node.id)
    if (
        isinstance(node, ast.Call)
        and len(node.args) >= 2
        and _target(node.func, aliases) == "getattr"
    ):
        attr = node.args[1]
        if not isinstance(attr, ast.Constant):
            return "<dynamic attribute>"
        if attr.value in CALLEES:
            return attr.value
    return None


def _bind_alias(node, scope, aliases):
    if isinstance(node, ast.ImportFrom):
        for item in node.names:
            if item.name in CALLEES or item.name == "getattr":
                aliases[item.asname or item.name] = item.name
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
        target = _target(node.value, aliases)
        if target:
            names = node.targets if isinstance(node, ast.Assign) else [node.target]
            for name in names:
                if target == "<dynamic attribute>" and isinstance(name, ast.Subscript):
                    # Data containers can hold dynamic fields. Calling such an entry is ambiguous.
                    aliases[ast.unparse(name.value) + "[]"] = target
                    continue
                assert isinstance(name, ast.Name), (
                    f"Unresolved binding in {scope}: {ast.unparse(node)}"
                )
                prior = aliases.get(name.id)
                assert prior in (None, target), (
                    f"Unresolved alias in {scope}: {name.id}"
                )
                aliases[name.id] = target
            return True
    return False


def _called_name(call, scope, aliases):
    callee = call.func
    name = _target(callee, aliases)
    if isinstance(callee, ast.Subscript):
        name = aliases.get(ast.unparse(callee.value) + "[]")
    if isinstance(callee, ast.Name) and callee.id in CALLEES:
        name = aliases.get(callee.id, callee.id)
    if isinstance(callee, ast.Call) and isinstance(callee.func, ast.Name):
        assert f"{callee.func.id}()" not in aliases, (
            f"Unresolved callable factory in {scope}: {ast.unparse(callee)}"
        )
    assert name != "<dynamic attribute>", (
        f"Unresolved call in {scope}: {ast.unparse(call)}"
    )
    return name


def _function_locals(table):
    """Use Python's lexical bindings, including parameters and captured locals."""
    for child in table.get_children():
        if isinstance(child, symtable.Function):
            yield (child.get_name(), child.get_lineno()), child.get_locals()
        yield from _function_locals(child)


def _returns_argument_attribute(function, aliases):
    params = function.args
    names = {arg.arg for arg in (*params.posonlyargs, *params.args, *params.kwonlyargs)}
    return any(
        isinstance(stmt, ast.Return)
        and isinstance(stmt.value, ast.Call)
        and _target(stmt.value, aliases) == "<dynamic attribute>"
        and isinstance(stmt.value.args[0], ast.Name)
        and stmt.value.args[0].id in names
        for stmt in function.body
    )


def _calls(source, aliases=None):
    if aliases is None:
        aliases = DIRECT_NAMES.copy()
    if isinstance(source, ast.AST):
        source = ast.unparse(source)
    bindings = dict(_function_locals(symtable.symtable(source, "<scanner>", "exec")))
    yield from _walk_calls(ast.parse(source), "<module>", aliases, bindings)


def _scope_aliases(node, enclosing, bindings):
    aliases = enclosing.copy()
    if isinstance(node, FUNCTION_SCOPES):
        for local in bindings[node.name, node.lineno]:
            aliases.pop(f"{local}()", None)
            if local in aliases or local in CALLEES:
                aliases[local] = None
    return aliases


def _ordered_children(node, aliases):
    # Calls can refer to functions and module aliases declared later in the source.
    children = sorted(
        ast.iter_child_nodes(node), key=lambda child: isinstance(child, SCOPES)
    )
    for child in children:
        if (
            not isinstance(node, ast.ClassDef)
            and isinstance(child, ast.FunctionDef)
            and _returns_argument_attribute(child, aliases)
        ):
            aliases[f"{child.name}()"] = "<dynamic attribute>"
    return children


def _walk_calls(node, scope, aliases, bindings):
    enclosing = aliases
    if isinstance(node, SCOPES):
        scope = node.name if scope == "<module>" else f"{scope}.{node.name}"
        aliases = _scope_aliases(node, enclosing, bindings)
    if _bind_alias(node, scope, aliases):
        return
    if isinstance(node, ast.Call):
        name = _called_name(node, scope, aliases)
        if name in CALLEES:
            yield scope, name
            for arg in [*node.args, *node.keywords]:
                yield from _walk_calls(arg, scope, aliases, bindings)
            return
    if not isinstance(node, ast.Name) or isinstance(node.ctx, ast.Load):
        assert _target(node, aliases) not in CALLEES, (
            f"Unresolved callable in {scope}: {ast.unparse(node)}"
        )
    for child in _ordered_children(node, aliases):
        # Defaults, annotations and decorators are evaluated in the enclosing scope.
        child_aliases = (
            enclosing
            if isinstance(node, FUNCTION_SCOPES) and not isinstance(child, ast.stmt)
            else aliases
        )
        yield from _walk_calls(child, scope, child_aliases, bindings)
    if isinstance(node, ast.ClassDef):
        escaped = aliases.items() - enclosing.items()
        assert not escaped, f"Unresolved class aliases in {scope}: {escaped}"


def _committed_exemptions():
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=SRC.parent, text=True
        ).strip()

    path = Path(__file__).relative_to(SRC.parent).as_posix()
    base = os.environ.get("LLM_RATCHET_BASE") or git(
        "merge-base", "HEAD", "origin/main"
    )
    if not git("ls-tree", base, "--", path):
        # The PR introducing the ratchet has no target-branch inventory yet.
        base = git("rev-list", "--reverse", "HEAD", "--", path).splitlines()[0]
    tree = ast.parse(git("show", f"{base}:{path}"))
    for statement in tree.body:
        if (
            isinstance(statement, ast.Assign)
            and ast.unparse(statement.targets[0]) == "KNOWN_UNGOVERNED"
        ):
            return Counter(ast.literal_eval(statement.value))
    raise AssertionError(f"No committed exemption snapshot at {base}:{path}")


def _inventory():
    actual = Counter()
    exports = {}
    for path in SRC.rglob("*.py"):
        aliases = DIRECT_NAMES.copy()
        actual.update(
            (path.relative_to(SRC).as_posix(), scope, name)
            for scope, name in _calls(path.read_text(), aliases=aliases)
        )
        for name, target in aliases.items():
            if target in CALLEES and name != target:
                exports.setdefault(name, set()).add(path)

    # An alias used in another module has lost its receiver. Require an explicit
    # entry point there instead of guessing the target from the alias spelling.
    if exports:
        for path in SRC.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.alias):
                    name = node.name
                    assert name != "*", f"Unresolved wildcard import in {path}"
                elif isinstance(node, ast.Attribute):
                    name = node.attr
                elif (
                    isinstance(node, ast.Call)
                    and _target(node.func, DIRECT_NAMES) == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                ):
                    name = node.args[1].value
                else:
                    continue
                assert not (exports.get(name, set()) - {path}), (
                    f"Unresolved exported model alias {name} in {path}"
                )
    return actual


def test_llm_call_sites_are_classified():
    growth = Counter(KNOWN_UNGOVERNED) - _committed_exemptions()
    assert not growth, f"New ungoverned exemption: {growth}"
    actual = _inventory()
    expected = Counter(GOVERNED + KNOWN_UNGOVERNED)
    assert not set(GOVERNED).intersection(KNOWN_UNGOVERNED)
    assert actual == expected, (
        f"Unclassified: {actual - expected}\nVanished: {expected - actual}"
    )


@pytest.mark.parametrize(
    ("source", "callee"),
    [
        (
            "from src.services.model_invocation import invoke_model as send\nsend(ctx)",
            "invoke_model",
        ),
        (
            "send = gemini.generate_content\nemit = send\nemit(prompt)",
            "generate_content",
        ),
        (
            "def worker():\n    send(prompt)\nsend = gemini.generate_content",
            "generate_content",
        ),
        ("generate_content(prompt)", "generate_content"),
        ('getattr(gemini, "generate_content")(prompt)', "generate_content"),
        (
            "def wrap(prompt):\n    return gemini.generate_content_result(prompt)",
            "generate_content_result",
        ),
        ("def wrap(prompt):\n    return model.complete(prompt)", "complete"),
    ],
)
def test_scanner_finds_indirect_calls(source, callee):
    assert [name for _, name in _calls(ast.parse(source))] == [callee]


@pytest.mark.parametrize(
    "notify",
    [
        "def notify(send):\n    send(email)",
        "async def notify():\n    send = mailer.deliver\n    await send(email)",
        "def notify():\n    from mailer import deliver as send\n    send(email)",
    ],
)
def test_shadowed_alias_only_counts_the_outer_model_call(notify):
    source = f"from provider import invoke_model as send\n{notify}\nsend(prompt)"
    assert list(_calls(ast.parse(source))) == [("<module>", "invoke_model")]


def test_unrelated_callable_factory_is_allowed():
    source = "factory()(value)\ngemini.generate_content(prompt)"
    assert list(_calls(ast.parse(source))) == [("<module>", "generate_content")]


@pytest.mark.parametrize(
    "source",
    [
        "send = getattr(gemini, operation)\nsend(prompt)",
        "dispatch(gemini.generate_content, prompt)",
        "self.send = getattr(gemini, operation)\nself.send(prompt)",
        "select = getattr\nselect(gemini, operation)(prompt)",
        "class Adapter:\n    send = gemini.generate_content\nAdapter.send(prompt)",
        "def choose(model, operation):\n    return getattr(model, operation)\nchoose(gemini, operation)(prompt)",
    ],
)
def test_scanner_refuses_unresolved_model_dispatch(source):
    with pytest.raises(AssertionError, match="Unresolved"):
        list(_calls(ast.parse(source)))


def test_a_governed_site_cannot_be_reclassified(monkeypatch):
    monkeypatch.setitem(globals(), "KNOWN_UNGOVERNED", [*KNOWN_UNGOVERNED, GOVERNED[0]])
    monkeypatch.setitem(globals(), "GOVERNED", GOVERNED[1:])
    with pytest.raises(AssertionError, match="exemption"):
        test_llm_call_sites_are_classified()


def test_exemptions_cannot_gain_a_duplicate(monkeypatch):
    monkeypatch.setitem(
        globals(), "KNOWN_UNGOVERNED", [*KNOWN_UNGOVERNED, KNOWN_UNGOVERNED[0]]
    )
    with pytest.raises(AssertionError, match="exemption"):
        test_llm_call_sites_are_classified()


def test_scanner_refuses_an_alias_escaping_its_module(monkeypatch, tmp_path):
    (tmp_path / "adapter.py").write_text("from provider import invoke_model as emit")
    (tmp_path / "worker.py").write_text("from adapter import emit\nemit(ctx)")
    monkeypatch.setitem(globals(), "SRC", tmp_path)
    with pytest.raises(AssertionError, match="Unresolved"):
        _inventory()
