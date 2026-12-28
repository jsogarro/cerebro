"""Cross-cutting verification (critic) agent.

Reviews another agent's output — or any content supplied in the query — for
factual errors, unsupported claims, logical inconsistencies, arithmetic
mistakes, and likely hallucinations. Returns a verdict plus specific issues.
LLM-reasoning only; no external data sources.
"""

from src.agents.llm_worker_base import LLMWorkerAgentBase
from src.agents.models import AgentTask
from src.services.prompts import agent_prompts
from src.services.prompts.agent_prompts import VERIFICATION_INSTRUCTIONS


class VerificationAgent(LLMWorkerAgentBase):
    """Adversarially reviews content for errors and unsupported claims."""

    agent_type = "verification"

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_verification_agent_prompt(query, task)


__all__ = ["VERIFICATION_INSTRUCTIONS", "VerificationAgent"]
