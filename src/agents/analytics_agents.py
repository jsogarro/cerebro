"""Analytics domain worker agents (LLM-reasoning; no external data)."""

from src.agents.llm_worker_base import LLMWorkerAgentBase
from src.agents.models import AgentTask
from src.agents.tools.registry import ToolRegistry
from src.services.prompts import agent_prompts


class DataAnalysisAgent(LLMWorkerAgentBase):
    """Analyzes the data/metrics described in the query."""

    agent_type = "data_analysis"

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_data_analysis_agent_prompt(query, task)

    def _register_tools(self, registry: ToolRegistry) -> None:
        """Register arithmetic tool for data analysis calculations."""
        from src.agents.tools import ArithmeticTool

        registry.register(ArithmeticTool())


class StatisticalModelingAgent(LLMWorkerAgentBase):
    """Reasons about appropriate statistical methods/models for the problem."""

    agent_type = "statistical_modeling"

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_statistical_modeling_agent_prompt(query, task)


class InsightSynthesisAgent(LLMWorkerAgentBase):
    """Synthesizes analysis into decision-ready insights and recommendations."""

    agent_type = "insight_synthesis"

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_insight_synthesis_agent_prompt(query, task)


__all__ = [
    "DataAnalysisAgent",
    "InsightSynthesisAgent",
    "StatisticalModelingAgent",
]
