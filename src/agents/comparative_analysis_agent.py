"""
Comparative Analysis Agent implementation.

This agent specializes in comparing different approaches, methods, or solutions
across multiple criteria to provide recommendations.
"""

import hashlib
import math
from collections.abc import Sequence
from typing import Any

from structlog import get_logger

from src.agents.comparative_insight_synthesizer import ComparativeInsightSynthesizer
from src.agents.comparative_matrix_builder import ComparisonMatrixBuilder
from src.agents.comparative_similarity_analyzer import SimilarityAnalyzer
from src.agents.comparative_theory_extractor import TheoryExtractor
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.llm_worker_base import LLMWorkerAgentBase
from src.agents.models import AgentResult, AgentTask
from src.agents.tools.mediation import ToolCallIdentity
from src.core.acquisition.tabular import TabularDataset
from src.core.constants import LONG_TERM_CACHE_TTL
from src.core.tools import RenderedPrompt
from src.mcp.tools.statistics_tool import (
    CORRELATION_DISCLAIMER,
    MAX_CORRELATION_COLUMNS,
    MIN_CORRELATION_N,
    SUPPORTED_CORRELATION_METHODS,
    format_correlation_narrative,
)
from src.services.parsers.json_parser import parse_json_response

logger = get_logger()


class ComparativeAnalysisAgent(LLMWorkerAgentBase):
    """
    Agent specialized in comparative analysis of research items.

    This agent compares different approaches, methods, or solutions,
    creates comparison matrices, identifies trade-offs, and provides
    contextual recommendations.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.matrix_builder = ComparisonMatrixBuilder()
        self.insight_synthesizer = ComparativeInsightSynthesizer()
        self.similarity_analyzer = SimilarityAnalyzer()
        self.theory_extractor = TheoryExtractor()

    def get_agent_type(self) -> str:
        """Return the agent type identifier."""
        return "comparative_analysis"

    def _handle_insufficient_items(
        self, task: AgentTask, items: list[dict[str, Any]]
    ) -> AgentResult:
        """Return a structured success for <2 comparison items (no hard error)."""
        item_count = len(items) if items else 0
        self.log_info(
            "comparative_analysis_insufficient_items",
            item_count=item_count,
            task_id=task.id,
        )
        if item_count == 1:
            analysis_text = (
                f"Single item provided: {items[0].get('name', 'Unknown')}. "
                "Comparison requires at least 2 items; provided standalone analysis "
                "of available characteristics instead of comparative assessment."
            )
        else:
            analysis_text = (
                "No items provided for comparison. "
                "Cannot perform comparative analysis with zero items."
            )
        return AgentResult(
            task_id=task.id,
            status="success",  # Structured success, not error
            output={
                "comparison_matrix": {},
                "rankings": [],
                "trade_offs": [],
                "recommendations": [analysis_text],
                "synthesis": analysis_text,
                "citations": [],
            },
            confidence=0.5 if item_count == 1 else 0.0,
            execution_time=0.0,  # Immediate return, no processing
            metadata={"insufficient_items": True, "item_count": item_count},
        )

    async def execute(self, task: AgentTask) -> AgentResult:
        """
        Execute a comparative analysis task.

        Args:
            task: The comparative analysis task to execute

        Returns:
            AgentResult containing comparison matrix and recommendations
        """
        try:
            items = task.input_data.get("items", [])
            criteria = task.input_data.get("criteria", [])

            # Degrade gracefully for insufficient items (< 2) instead of hard error.
            if not items or len(items) < 2:
                return self._handle_insufficient_items(task, items)

            if not criteria:
                return self.handle_error(
                    task, ValueError("Comparison criteria required")
                )

            cache_key = self._generate_cache_key(task)
            cached_result = await self.get_cached_result(cache_key)
            if cached_result:
                self.log_info(f"Using cached result for task {task.id}")
                return cached_result

            # Step 1: Gather comparative research using MCP tools
            comparative_research = await self._search_comparative_studies(
                task.input_data
            )

            # Step 2: Perform statistical analysis using MCP tools
            statistical_analysis = await self._perform_statistical_comparison(
                task.input_data, task
            )

            # Step 3: Build knowledge graph for relationship analysis
            relationship_graph = await self._build_comparison_knowledge_graph(
                task.input_data, comparative_research, task
            )

            # Step 4: Generate analysis using Gemini with MCP-enhanced data
            analysis, rendered_prompt = await self._analyze_comparison_with_prompt(
                task.input_data, comparative_research, statistical_analysis, task
            )

            # Process comparison matrix with MCP statistical enhancements
            matrix = analysis.get("comparison_matrix", {})
            enhanced_matrix = await self.matrix_builder.enhance_matrix_with_statistics(
                matrix, statistical_analysis
            )
            normalized_matrix = self.matrix_builder.normalize_comparison_matrix(
                enhanced_matrix
            )

            rankings = self.matrix_builder.calculate_rankings(
                normalized_matrix, criteria
            )
            statistical_rankings = (
                await self.matrix_builder.calculate_statistical_rankings(
                    normalized_matrix, statistical_analysis
                )
            )

            # Analyze trade-offs with relationship insights
            trade_offs = analysis.get("trade_offs", [])
            trade_off_analysis = self._analyze_trade_offs_with_relationships(
                trade_offs, normalized_matrix, relationship_graph
            )

            # Generate citations for comparative methodologies
            methodology_citations = await self._cite_comparison_methodologies(
                comparative_research, task=task, prompt=rendered_prompt
            )

            confidence = self._calculate_confidence_with_mcp(
                items_count=len(items),
                criteria_count=len(criteria),
                matrix_completeness=self.matrix_builder.assess_matrix_completeness(
                    normalized_matrix
                ),
                trade_offs=trade_offs,
                recommendations=analysis.get("recommendations", []),
                mcp_data_quality={
                    "research_quality": comparative_research.get("success", False),
                    "statistical_quality": statistical_analysis.get("success", False),
                    "graph_quality": relationship_graph.get("success", False),
                },
            )

            output = {
                "items_compared": analysis.get("items_compared", items),
                "comparison_criteria": criteria,
                "comparison_matrix": normalized_matrix,
                "enhanced_matrix": enhanced_matrix,
                "strengths_weaknesses": analysis.get("strengths_weaknesses", {}),
                "recommendations": analysis.get("recommendations", []),
                "trade_offs": trade_offs,
                "trade_off_analysis": trade_off_analysis,
                "statistical_analysis": statistical_analysis,
                "comparative_research": comparative_research,
                "relationship_insights": relationship_graph,
                "methodology_citations": methodology_citations,
                "data_sources": {
                    "research_papers": comparative_research.get("total_found", 0),
                    "statistical_tests": len(
                        statistical_analysis.get("tests_performed", [])
                    ),
                    "relationship_entities": len(
                        relationship_graph.get("entities", [])
                    ),
                },
                # `success` is now the tool boundary's answer rather than a
                # flag every fallback set to True, so "any of the three
                # succeeded" finally means what it says. It stays an `any`
                # because this output genuinely is MCP-enhanced when one of the
                # three answered, and degraded only when none did.
                "data_source": (
                    "mcp_enhanced"
                    if any(
                        [
                            comparative_research.get("success"),
                            statistical_analysis.get("success"),
                            relationship_graph.get("success"),
                        ]
                    )
                    else "fallback"
                ),
                "mcp_integration_status": self._get_mcp_status(),
            }

            if rankings:
                output["rankings"] = rankings
                output["statistical_rankings"] = statistical_rankings

            correlation_analysis = statistical_analysis.get("correlation_analysis")
            if isinstance(correlation_analysis, dict) and correlation_analysis:
                output["correlation_summary"] = correlation_analysis.get(
                    "narrative"
                ) or format_correlation_narrative(correlation_analysis)
                output["correlation_disclaimer"] = correlation_analysis.get(
                    "disclaimer", CORRELATION_DISCLAIMER
                )

            if task.input_data.get("generate_visual"):
                output["visual_data"] = self.matrix_builder.generate_visual_data(
                    normalized_matrix, criteria
                )

            if "context" in task.input_data:
                output["context_considerations"] = analysis.get(
                    "context_considerations", []
                )
                output["contextual_recommendation"] = analysis.get(
                    "contextual_recommendation", ""
                )

            result = AgentResult(
                task_id=task.id,
                status="success",
                output=output,
                confidence=confidence,
                execution_time=0.0,  # Would be calculated in real implementation
                metadata=self.build_execution_metadata(
                    items_count=len(items),
                    criteria_count=len(criteria),
                ),
            )

            # Cache the result
            await self.cache_result(
                cache_key, result, ttl=LONG_TERM_CACHE_TTL
            )  # 24 hours

            return result

        except Exception as e:
            self.log_error(f"Comparative analysis failed: {e!s}")
            return self.handle_error(task, e)

    async def validate_result(self, result: AgentResult) -> bool:
        """
        Validate the comparative analysis result.

        Args:
            result: The result to validate

        Returns:
            True if valid, False otherwise
        """
        if result.status != "success":
            return result.status == "failed"  # Failed results are valid

        output = result.output

        # Check required fields
        required_fields = ["items_compared", "comparison_matrix", "recommendations"]
        for field in required_fields:
            if field not in output:
                self.log_warning(f"Missing required field: {field}")
                return False

        matrix = output.get("comparison_matrix", {})
        if not isinstance(matrix, dict) or len(matrix) < 2:
            return False

        items = output.get("items_compared", [])
        return not (not isinstance(items, list) or len(items) < 2)

    def _normalize_comparison_matrix(
        self, matrix: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        """
        Normalize comparison matrix values to 0-1 range.

        Args:
            matrix: Raw comparison matrix

        Returns:
            Normalized matrix
        """
        return self.matrix_builder.normalize_comparison_matrix(matrix)

    def _calculate_rankings(
        self, matrix: dict[str, dict[str, float]], criteria: list[str]
    ) -> dict[str, list[str]]:
        """
        Calculate rankings for each criterion and overall.

        Args:
            matrix: Normalized comparison matrix
            criteria: List of criteria

        Returns:
            Rankings dictionary
        """
        return self.matrix_builder.calculate_rankings(matrix, criteria)

    def _analyze_trade_offs(
        self, trade_offs: list[str], matrix: dict[str, dict[str, float]]
    ) -> dict[str, Any]:
        """
        Analyze trade-offs between compared items.

        Args:
            trade_offs: List of identified trade-offs
            matrix: Comparison matrix

        Returns:
            Trade-off analysis
        """
        return self.insight_synthesizer.analyze_trade_offs(trade_offs, matrix)

    def _categorize_trade_offs(self, trade_offs: list[str]) -> dict[str, list[str]]:
        """
        Categorize trade-offs by type.

        Args:
            trade_offs: List of trade-off descriptions

        Returns:
            Categorized trade-offs
        """
        return self.insight_synthesizer.categorize_trade_offs(trade_offs)

    def _assess_trade_off_severity(
        self, trade_offs: list[str], matrix: dict[str, dict[str, float]]
    ) -> str:
        """
        Assess the severity of trade-offs.

        Args:
            trade_offs: List of trade-offs
            matrix: Comparison matrix

        Returns:
            Severity assessment
        """
        return self.insight_synthesizer.assess_trade_off_severity(trade_offs, matrix)

    def _assess_matrix_completeness(self, matrix: dict[str, dict[str, float]]) -> float:
        """
        Assess how complete the comparison matrix is.

        Args:
            matrix: Comparison matrix

        Returns:
            Completeness score (0-1)
        """
        return self.matrix_builder.assess_matrix_completeness(matrix)

    def _calculate_confidence(
        self,
        items_count: int,
        criteria_count: int,
        matrix_completeness: float,
        trade_offs: list[str],
        recommendations: list[str],
    ) -> float:
        """
        Calculate confidence score based on analysis completeness.

        Args:
            items_count: Number of items compared
            criteria_count: Number of criteria used
            matrix_completeness: Completeness of comparison matrix
            trade_offs: List of identified trade-offs
            recommendations: List of recommendations

        Returns:
            Confidence score between 0.0 and 1.0
        """
        return self.similarity_analyzer.calculate_confidence(
            items_count,
            criteria_count,
            matrix_completeness,
            trade_offs,
            recommendations,
        )

    def _calculate_confidence_with_mcp(
        self,
        items_count: int,
        criteria_count: int,
        matrix_completeness: float,
        trade_offs: list[str],
        recommendations: list[str],
        mcp_data_quality: dict[str, bool],
    ) -> float:
        """
        Calculate confidence score with MCP data quality factors.

        Args:
            items_count: Number of items compared
            criteria_count: Number of criteria used
            matrix_completeness: Completeness of comparison matrix
            trade_offs: List of identified trade-offs
            recommendations: List of recommendations
            mcp_data_quality: MCP data quality indicators

        Returns:
            Confidence score between 0.0 and 1.0
        """
        return self.similarity_analyzer.calculate_confidence_with_mcp(
            items_count,
            criteria_count,
            matrix_completeness,
            trade_offs,
            recommendations,
            mcp_data_quality,
        )

    def _calculate_matrix_similarity(
        self, matrix: dict[str, dict[str, float]]
    ) -> dict[str, Any]:
        """
        Calculate pairwise similarity between compared matrix items.

        Args:
            matrix: Comparison matrix

        Returns:
            Pairwise similarity summary
        """
        return self.similarity_analyzer.calculate_matrix_similarity(matrix)

    def _calculate_text_similarity(self, first: str, second: str) -> float:
        """
        Calculate text similarity using deterministic token overlap.

        Args:
            first: First text value
            second: Second text value

        Returns:
            Similarity score between 0.0 and 1.0
        """
        return self.similarity_analyzer.calculate_text_similarity(first, second)

    def _generate_visual_data(
        self, matrix: dict[str, dict[str, float]], criteria: list[str]
    ) -> dict[str, Any]:
        """
        Generate data for visual representation.

        Args:
            matrix: Comparison matrix
            criteria: List of criteria

        Returns:
            Visual data dictionary
        """
        return self.matrix_builder.generate_visual_data(matrix, criteria)

    async def _search_comparative_studies(
        self, input_data: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Search for comparative studies using MCP academic search tool.

        Args:
            input_data: Task input data

        Returns:
            Comparative research results
        """
        return await self.theory_extractor.search_comparative_studies(
            input_data,
            self.mcp_integration,
            self.log_info,
            self.log_warning,
            self.log_error,
        )

    @staticmethod
    def _correlation_series(
        comparison_data: Any, criteria: list[str]
    ) -> dict[str, list[float]] | None:
        """Validate ``comparison_data={criterion: [numbers]}``.

        Returns ordered numeric series for all criteria when at least two
        criteria are present, or None when there is nothing to correlate
        (empty data, or fewer than two criteria). Anything malformed or below
        ``MIN_CORRELATION_N`` raises ``ValueError``.
        """
        if comparison_data == {}:
            return None
        if not isinstance(comparison_data, dict):
            raise ValueError(
                "comparison_data must be a dict of {criterion: [numbers]}, "
                f"got {type(comparison_data).__name__}"
            )
        for name, values in comparison_data.items():
            if not isinstance(values, list) or not all(
                isinstance(v, int | float)
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in values
            ):
                raise ValueError(
                    f"comparison_data[{name!r}] must be a list of finite numbers"
                )
        if len(criteria) < 2:
            return None
        if len(set(criteria)) != len(criteria):
            raise ValueError("Duplicate criteria are not allowed for correlation")
        if len(criteria) > MAX_CORRELATION_COLUMNS:
            raise ValueError(
                f"At most {MAX_CORRELATION_COLUMNS} criteria may be correlated "
                f"per request, got {len(criteria)}"
            )
        missing = [c for c in criteria if c not in comparison_data]
        if missing:
            raise ValueError(f"comparison_data has no series for criteria {missing}")
        selected = {c: [float(v) for v in comparison_data[c]] for c in criteria}
        lengths = {len(vals) for vals in selected.values()}
        if len(lengths) != 1 or next(iter(lengths)) < MIN_CORRELATION_N:
            length_list = ", ".join(str(len(vals)) for vals in selected.values())
            raise ValueError(
                "comparison_data series for correlation must have equal length and "
                f"at least {MIN_CORRELATION_N} points, got {length_list}"
            )
        return selected

    async def analyze_tabular_correlation(
        self,
        dataset: TabularDataset,
        *,
        columns: Sequence[str] | None = None,
        method: str = "spearman",
        alpha: float = 0.05,
        confidence_level: float = 0.95,
        task: AgentTask | None = None,
    ) -> dict[str, Any]:
        """Run mediated multi-pair correlation on a parsed tabular dataset.

        Uses Spearman by default (Pearson only when explicitly requested),
        enforces ``n >= 10`` finite paired observations per pair, applies
        Holm-Bonferroni across all pairs, and attaches confidence intervals and
        the ``association, not causation`` disclaimer.
        """
        if method not in SUPPORTED_CORRELATION_METHODS:
            raise ValueError(
                f"Unsupported correlation method {method!r}; use 'spearman' or 'pearson'"
            )
        selected_cols = (
            list(columns)
            if columns is not None
            else list(dataset.numeric_series.keys())
        )
        if len(set(selected_cols)) != len(selected_cols):
            raise ValueError("Duplicate column names are not allowed for correlation")
        if len(selected_cols) < 2:
            raise ValueError(
                "Tabular correlation requires at least two numeric columns"
            )
        if len(selected_cols) > MAX_CORRELATION_COLUMNS:
            raise ValueError(
                f"At most {MAX_CORRELATION_COLUMNS} columns may be correlated "
                f"per request, got {len(selected_cols)}"
            )
        series_map = dataset.as_series_map(selected_cols)

        integration = self.mcp_integration or MCPIntegration(enable_fallback=False)
        result = await integration.analyze_statistics(
            operation="correlation",
            series=series_map,
            method=method,
            alpha=alpha,
            confidence_level=confidence_level,
            min_n=MIN_CORRELATION_N,
            identity=ToolCallIdentity.from_agent_task(task),
        )
        if not result.get("success"):
            detail = result.get("detail") or result.get("error") or "correlation failed"
            raise ValueError(str(detail))
        analysis: dict[str, Any] = dict(result.get("analysis", {}))
        analysis.setdefault("disclaimer", CORRELATION_DISCLAIMER)
        analysis.setdefault("narrative", format_correlation_narrative(analysis))
        return analysis

    async def _perform_statistical_comparison(
        self, input_data: dict[str, Any], task: AgentTask | None = None
    ) -> dict[str, Any]:
        """
        Perform statistical analysis of comparison data using MCP statistics tool.

        Args:
            input_data: Task input data

        Returns:
            Statistical analysis results
        """
        if not self.mcp_integration:
            self.log_warning("MCP integration not available for statistical analysis")
            return self._fallback_statistical_analysis(input_data)

        # A malformed shape must fail, not fall back to stand-in content.
        comparison_data = input_data.get("comparison_data", {})
        criteria = input_data.get("criteria", [])
        series = self._correlation_series(comparison_data, criteria)

        method = str(input_data.get("correlation_method", "spearman"))
        if method not in SUPPORTED_CORRELATION_METHODS:
            raise ValueError(
                f"Unsupported correlation_method {method!r}; use 'spearman' or 'pearson'"
            )
        alpha = float(input_data.get("alpha", 0.05))
        confidence_level = float(input_data.get("confidence_level", 0.95))

        tests_performed = []
        descriptive_stats: dict[str, Any] = {}
        correlation_analysis: dict[str, Any] = {}

        if comparison_data:
            descriptive_result = await self.mcp_integration.analyze_statistics(
                operation="descriptive",
                data=list(comparison_data.values()),
                identity=ToolCallIdentity.from_agent_task(task),
            )
            if descriptive_result.get("success"):
                tests_performed.append("descriptive_statistics")
                descriptive_stats = descriptive_result.get("analysis", {})

        if series:
            correlation_result = await self.mcp_integration.analyze_statistics(
                operation="correlation",
                series=series,
                method=method,
                alpha=alpha,
                confidence_level=confidence_level,
                min_n=MIN_CORRELATION_N,
                identity=ToolCallIdentity.from_agent_task(task),
            )
            # A degraded result carries stand-in content; keep none of it.
            if correlation_result.get("success"):
                tests_performed.append("correlation_analysis")
                correlation_analysis = correlation_result.get("analysis", {})

        return {
            "success": True,
            "tests_performed": tests_performed,
            "descriptive_stats": descriptive_stats,
            "correlation_analysis": correlation_analysis,
            "data_quality": "high" if comparison_data else "limited",
        }

    async def _build_comparison_knowledge_graph(
        self,
        input_data: dict[str, Any],
        research_data: dict[str, Any],
        task: AgentTask | None = None,
    ) -> dict[str, Any]:
        """
        Build knowledge graph for comparison relationships using MCP tools.

        Args:
            input_data: Task input data
            research_data: Research results from academic search

        Returns:
            Knowledge graph data
        """
        if not self.mcp_integration:
            return {"success": False, "error": "MCP integration not available"}

        # Combine items and criteria for entity extraction
        items = input_data.get("items", [])
        criteria = input_data.get("criteria", [])

        text_for_analysis = f"Comparison between {', '.join(items)} using criteria: {', '.join(criteria)}."

        sources = research_data.get("sources", [])
        for source in sources[:3]:  # Use top 3 sources
            abstract = source.get("abstract", "")
            if abstract:
                text_for_analysis += f" {abstract[:200]}"  # First 200 chars

        result = await self.mcp_integration.build_knowledge_graph(
            text=text_for_analysis, identity=ToolCallIdentity.from_agent_task(task)
        )

        if result.get("success"):
            entities = result.get("entities", [])
            self.log_info(
                f"Built comparison knowledge graph with {len(entities)} entities"
            )
            return dict(result)

        error = result.get("error")
        self.log_error(f"Comparison knowledge graph building failed: {error}")
        return {"success": False, "error": str(error)}

    def _generate_cache_key(self, task: AgentTask) -> str:
        """
        Generate a cache key for the task.

        Args:
            task: The task to generate key for

        Returns:
            Cache key string
        """
        key_parts = [
            self.get_agent_type(),
            str(sorted(task.input_data.get("items", []))),
            str(sorted(task.input_data.get("criteria", []))),
            str(task.input_data.get("generate_visual", False)),
        ]
        key_string = "|".join(key_parts)
        return hashlib.md5(key_string.encode()).hexdigest()

    def _generate_mock_analysis(self, task: AgentTask) -> dict[str, Any]:
        """
        Generate mock analysis for testing without Gemini.

        Args:
            task: The task to analyze

        Returns:
            Mock comparative analysis
        """
        items = task.input_data.get("items", [])
        criteria = task.input_data.get("criteria", [])

        # Generate mock comparison matrix
        matrix: dict[str, dict[str, float]] = {}
        for i, item in enumerate(items):
            matrix[item] = {}
            for j, criterion in enumerate(criteria):
                # Generate varied scores
                score = 0.5 + (i * 0.1) - (j * 0.05)
                matrix[item][criterion] = max(0.0, min(1.0, score))

        # Generate mock strengths and weaknesses
        strengths_weaknesses = {}
        for item in items:
            strengths_weaknesses[item] = {
                "strengths": [f"Strong in {criteria[0]}"],
                "weaknesses": [f"Weak in {criteria[-1]}"],
            }

        return {
            "items_compared": items,
            "comparison_criteria": criteria,
            "comparison_matrix": matrix,
            "strengths_weaknesses": strengths_weaknesses,
            "recommendations": [
                f"Recommend {items[0]} for general use",
                f"Consider {items[-1]} for specific cases",
            ],
            "trade_offs": [
                f"{criteria[0]} vs {criteria[-1]} trade-off",
                "Performance vs Cost consideration",
            ],
            "mcp_enhanced": True,
        }

    async def _analyze_comparison_with_prompt(
        self,
        input_data: dict[str, Any],
        research_data: dict[str, Any],
        statistical_data: dict[str, Any],
        task: AgentTask,
    ) -> tuple[dict[str, Any], RenderedPrompt | None]:
        """Analyze comparison using tracked prompt verification and return the binding."""
        # Enhance input with MCP data
        enhanced_input = input_data.copy()
        enhanced_input["research_findings"] = self._summarize_research_findings(
            research_data
        )
        enhanced_input["statistical_insights"] = statistical_data.get(
            "tests_performed", []
        )
        correlation_data = statistical_data.get("correlation_analysis")
        if isinstance(correlation_data, dict) and correlation_data:
            enhanced_input["statistical_correlation_summary"] = correlation_data.get(
                "narrative"
            ) or format_correlation_narrative(correlation_data)
        enhanced_input["data_quality"] = {
            "research_sources": research_data.get("total_found", 0),
            "statistical_tests": len(statistical_data.get("tests_performed", [])),
        }

        (
            content,
            _confidence,
            rendered_prompt,
        ) = await self._generate_tracked_with_routing(task, enhanced_input)

        try:
            if content is None or rendered_prompt is None:
                return (
                    self._generate_mock_analysis_with_mcp(
                        input_data, research_data, statistical_data
                    ),
                    None,
                )

            parsed_response = parse_json_response(content)
            analysis = (
                parsed_response.get("comparative_analysis")
                or parsed_response.get("analysis")
                or parsed_response
            )

            # Enhance analysis with MCP insights
            analysis["mcp_enhanced"] = True
            analysis["data_sources"] = {
                "academic_papers": research_data.get("total_found", 0),
                "statistical_tests": len(statistical_data.get("tests_performed", [])),
            }

            return dict(analysis), rendered_prompt

        except (ValueError, TypeError) as e:
            self.log_error(f"Gemini analysis with MCP data failed: {e}")
            return (
                self._generate_mock_analysis_with_mcp(
                    input_data, research_data, statistical_data
                ),
                None,
            )

    async def _analyze_comparison_with_gemini(
        self,
        input_data: dict[str, Any],
        research_data: dict[str, Any],
        statistical_data: dict[str, Any],
        task: AgentTask,
    ) -> dict[str, Any]:
        """
        Analyze comparison using Gemini with MCP-enhanced data.

        Args:
            input_data: Original task input
            research_data: Research results from MCP
            statistical_data: Statistical analysis from MCP
            task: AgentTask for routing context

        Returns:
            Enhanced comparative analysis from Gemini
        """
        analysis, _rendered_prompt = await self._analyze_comparison_with_prompt(
            input_data, research_data, statistical_data, task
        )
        return analysis

    async def _enhance_matrix_with_statistics(
        self, matrix: dict[str, dict[str, float]], statistical_data: dict[str, Any]
    ) -> dict[str, dict[str, float]]:
        """
        Enhance comparison matrix with statistical insights.

        Args:
            matrix: Original comparison matrix
            statistical_data: Statistical analysis results

        Returns:
            Enhanced matrix with statistical adjustments
        """
        return await self.matrix_builder.enhance_matrix_with_statistics(
            matrix, statistical_data
        )

    async def _calculate_statistical_rankings(
        self, matrix: dict[str, dict[str, float]], statistical_data: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Calculate statistically-informed rankings.

        Args:
            matrix: Normalized comparison matrix
            statistical_data: Statistical analysis results

        Returns:
            Statistical rankings with confidence intervals
        """
        return await self.matrix_builder.calculate_statistical_rankings(
            matrix, statistical_data
        )

    def _calculate_ranking_confidence(
        self, scores: dict[str, float], statistical_data: dict[str, Any]
    ) -> float:
        """
        Calculate confidence for individual item ranking.

        Args:
            scores: Item's scores across criteria
            statistical_data: Statistical analysis data

        Returns:
            Confidence score for ranking
        """
        return self.matrix_builder.calculate_ranking_confidence(
            scores, statistical_data
        )

    def _analyze_trade_offs_with_relationships(
        self,
        trade_offs: list[str],
        matrix: dict[str, dict[str, float]],
        relationship_graph: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Analyze trade-offs enhanced with relationship insights.

        Args:
            trade_offs: List of identified trade-offs
            matrix: Comparison matrix
            relationship_graph: Knowledge graph data

        Returns:
            Enhanced trade-off analysis
        """
        return self.insight_synthesizer.analyze_trade_offs_with_relationships(
            trade_offs, matrix, relationship_graph
        )

    async def _cite_comparison_methodologies(
        self,
        research_data: dict[str, Any],
        *,
        task: AgentTask | None = None,
        prompt: RenderedPrompt | None = None,
    ) -> dict[str, Any]:
        """
        Generate citations for comparison methodologies using MCP citation tool.

        Args:
            research_data: Research results from academic search

        Returns:
            Formatted citations for methodologies
        """
        return await self.insight_synthesizer.cite_comparison_methodologies(
            research_data,
            self.mcp_integration,
            self.log_info,
            self.log_error,
            identity=ToolCallIdentity.from_agent_task(task)
            if task is not None
            else None,
            prompt=prompt,
        )

    def _summarize_research_findings(self, research_data: dict[str, Any]) -> str:
        """
        Summarize research findings for Gemini analysis.

        Args:
            research_data: Research results from MCP

        Returns:
            Summary text of research findings
        """
        return self.insight_synthesizer.summarize_research_findings(research_data)

    def _extract_theories_from_sources(
        self, research_data: dict[str, Any]
    ) -> list[dict[str, str]]:
        """
        Extract theory/framework hints from comparative research sources.

        Args:
            research_data: Research results from MCP

        Returns:
            Extracted theory metadata
        """
        return self.theory_extractor.extract_theories_from_sources(research_data)

    def _fallback_comparative_research(
        self, input_data: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Fallback comparative research when MCP tools unavailable.

        Args:
            input_data: Task input data

        Returns:
            Mock research results
        """
        return self.theory_extractor.fallback_comparative_research(input_data)

    def _fallback_statistical_analysis(
        self, input_data: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Fallback statistical analysis when MCP tools unavailable.

        Args:
            input_data: Task input data

        Returns:
            Mock statistical analysis
        """
        return self.insight_synthesizer.fallback_statistical_analysis(input_data)

    def _generate_mock_analysis_with_mcp(
        self,
        input_data: dict[str, Any],
        research_data: dict[str, Any],
        statistical_data: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Generate mock analysis enhanced with MCP data.

        Args:
            input_data: Task input data
            research_data: Research results
            statistical_data: Statistical analysis

        Returns:
            Enhanced mock analysis
        """
        fake_task = AgentTask(
            id="mock",
            agent_type="comparative",
            input_data=input_data,
            priority=1,
        )
        return self.insight_synthesizer.generate_mock_analysis_with_mcp(
            self._generate_mock_analysis(fake_task),
            research_data,
            statistical_data,
        )

    def _get_mcp_status(self) -> dict[str, Any]:
        """Get MCP integration status for comparative analysis."""
        if not self.mcp_integration:
            return {"enabled": False, "status": "not_configured"}

        return {
            "enabled": True,
            "status": "configured",
            "tools_available": [
                "academic_search",
                "statistics",
                "knowledge_graph",
                "citation",
            ],
            "fallback_enabled": getattr(self.mcp_integration, "enable_fallback", False),
        }
