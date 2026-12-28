"""Content domain worker agents (LLM-reasoning; no external data)."""

from src.agents.llm_worker_base import LLMWorkerAgentBase, UpstreamInput


class ContentPlanningAgent(LLMWorkerAgentBase):
    """Plans content strategy: audience, angle, and structure."""

    agent_type = "content_planning"


class DraftingAgent(LLMWorkerAgentBase):
    """Writes a full draft from the request and any plan."""

    agent_type = "drafting"
    upstream_input = UpstreamInput.SINGLE


class EditingAgent(LLMWorkerAgentBase):
    """Edits a draft for clarity, correctness, and flow."""

    agent_type = "editing"
    upstream_input = UpstreamInput.SINGLE


class OptimizationAgent(LLMWorkerAgentBase):
    """Optimizes content for readability and discoverability."""

    agent_type = "optimization"
    upstream_input = UpstreamInput.SINGLE


__all__ = [
    "ContentPlanningAgent",
    "DraftingAgent",
    "EditingAgent",
    "OptimizationAgent",
]
