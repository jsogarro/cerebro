"""Cross-cutting verification (critic) agent.

Reviews another agent's output — or any content supplied in the query — for
factual errors, unsupported claims, logical inconsistencies, arithmetic
mistakes, and likely hallucinations. Returns a verdict plus specific issues.
LLM-reasoning only; no external data sources.
"""

from src.agents.llm_worker_base import LLMWorkerAgentBase
from src.services.prompts.agent_prompts import VERIFICATION_INSTRUCTIONS


class VerificationAgent(LLMWorkerAgentBase):
    """Adversarially reviews content for errors and unsupported claims."""

    agent_type = "verification"


__all__ = ["VERIFICATION_INSTRUCTIONS", "VerificationAgent"]
