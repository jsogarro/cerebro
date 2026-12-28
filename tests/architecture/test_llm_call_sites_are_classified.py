"""Ratchet worker, router, Gemini and invocation entry points, counting repeated calls."""

import ast
from collections import Counter
from pathlib import Path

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
}

GOVERNED = [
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


def _calls(node: ast.AST, scope: str = "<module>"):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        scope = node.name if scope == "<module>" else f"{scope}.{node.name}"
    if isinstance(node, ast.Call):
        callee = node.func
        name = (
            callee.attr
            if isinstance(callee, ast.Attribute)
            else getattr(callee, "id", None)
        )
        if name in CALLEES:
            yield scope, name
    for child in ast.iter_child_nodes(node):
        yield from _calls(child, scope)


def test_llm_call_sites_are_classified():
    actual = Counter(
        (path.relative_to(SRC).as_posix(), scope, name)
        for path in SRC.rglob("*.py")
        for scope, name in _calls(ast.parse(path.read_text()))
    )
    expected = Counter(GOVERNED + KNOWN_UNGOVERNED)
    assert not set(GOVERNED).intersection(KNOWN_UNGOVERNED)
    assert actual == expected, (
        f"Unclassified: {actual - expected}\nVanished: {expected - actual}"
    )
