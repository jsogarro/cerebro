"""Analytics domain worker agents (LLM-reasoning; no external data)."""

from src.agents.llm_worker_base import LLMWorkerAgentBase
from src.agents.tools.registry import ToolRegistry


class DataAnalysisAgent(LLMWorkerAgentBase):
    """Analyzes the data/metrics described in the query."""

    agent_type = "data_analysis"

    def _register_tools(self, registry: ToolRegistry) -> None:
        """Register arithmetic tool for data analysis calculations."""
        from src.agents.tools import ArithmeticTool

        registry.register(ArithmeticTool())


class StatisticalModelingAgent(LLMWorkerAgentBase):
    """Reasons about appropriate statistical methods/models for the problem."""

    agent_type = "statistical_modeling"


class InsightSynthesisAgent(LLMWorkerAgentBase):
    """Synthesizes analysis into decision-ready insights and recommendations."""

    agent_type = "insight_synthesis"


__all__ = [
    "DataAnalysisAgent",
    "InsightSynthesisAgent",
    "StatisticalModelingAgent",
]
