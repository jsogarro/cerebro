"""Finance domain worker agents.

LLM-reasoning agents that operate on figures/assumptions/theses supplied in the
query text — no market-data feeds or datasets required. Each agent produces a
focused analysis using the shared Gemini service.
"""

from typing import Any

from structlog import get_logger

from src.agents.llm_worker_base import LLMWorkerAgentBase
from src.agents.models import AgentTask
from src.services.prompts import agent_prompts

logger = get_logger()


class _FinanceAgentBase(LLMWorkerAgentBase):
    """Shared execute/validate scaffolding for finance worker agents."""

    agent_type: str = "finance"

    def get_agent_type(self) -> str:
        return self.agent_type

    def _precompute(self, task: AgentTask) -> dict[str, Any] | None:
        """Optional hook for deterministic precomputation.

        When a subclass returns a dict, the execute method will:
        1. Append a formatted "Precomputed exact values:" block to the prompt
        2. Merge the dict into output["computed"]

        Returns None by default (no precomputation).
        """
        return None


class FinancialAnalysisAgent(_FinanceAgentBase):
    """Analyzes financial-statement figures supplied in the query."""

    agent_type = "financial_analysis"

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_financial_analysis_agent_prompt(query, task)

    def _precompute(self, task: AgentTask) -> dict[str, Any] | None:
        """Compute exact financial ratios when structured parameters provided."""
        params = task.input_data.get("parameters", {})
        values = params.get("values")
        if not isinstance(values, dict) or not values:
            return None

        from src.agents.tools.finance_math import financial_ratios

        try:
            result = financial_ratios(values)
        except (TypeError, ValueError):
            # Non-numeric inputs: leave the answer to the model.
            return None
        return {"ratios": result.model_dump()}


class ValuationAgent(_FinanceAgentBase):
    """Produces a valuation from assumptions supplied in the query."""

    agent_type = "valuation"

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_valuation_agent_prompt(query, task)

    def _precompute(self, task: AgentTask) -> dict[str, Any] | None:
        """Compute exact DCF when structured parameters provided."""
        params = task.input_data.get("parameters", {})

        operation = params.get("operation")
        if operation == "dcf":
            try:
                from src.agents.tools.finance_math import dcf_gordon_growth

                result = dcf_gordon_growth(
                    params["fcf_next"], params["growth_rate"], params["discount_rate"]
                )
                return {"dcf": result.model_dump()}
            except (KeyError, ValueError, TypeError):
                return None

        # Auto-detect DCF inputs
        if all(k in params for k in ("fcf_next", "growth_rate", "discount_rate")):
            try:
                from src.agents.tools.finance_math import dcf_gordon_growth

                result = dcf_gordon_growth(
                    params["fcf_next"], params["growth_rate"], params["discount_rate"]
                )
                return {"dcf": result.model_dump()}
            except (ValueError, TypeError):
                return None

        return None


class RiskAssessmentAgent(_FinanceAgentBase):
    """Qualitatively assesses the risks of a thesis or portfolio in the query."""

    agent_type = "risk_assessment"

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_risk_assessment_agent_prompt(query, task)


__all__ = [
    "FinancialAnalysisAgent",
    "RiskAssessmentAgent",
    "ValuationAgent",
]
