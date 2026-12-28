"""Content domain worker agents (LLM-reasoning; no external data)."""

from src.agents.llm_worker_base import LLMWorkerAgentBase, UpstreamInput
from src.agents.models import AgentTask
from src.services.prompts import agent_prompts


class ContentPlanningAgent(LLMWorkerAgentBase):
    """Plans content strategy: audience, angle, and structure."""

    agent_type = "content_planning"

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_content_planning_agent_prompt(query, task)


class DraftingAgent(LLMWorkerAgentBase):
    """Writes a full draft from the request and any plan."""

    agent_type = "drafting"
    upstream_input = UpstreamInput.SINGLE

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_drafting_agent_prompt(query, task)


class EditingAgent(LLMWorkerAgentBase):
    """Edits a draft for clarity, correctness, and flow."""

    agent_type = "editing"
    upstream_input = UpstreamInput.SINGLE

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_editing_agent_prompt(query, task)


class OptimizationAgent(LLMWorkerAgentBase):
    """Optimizes content for readability and discoverability."""

    agent_type = "optimization"
    upstream_input = UpstreamInput.SINGLE

    def _build_prompt(self, query: str, task: AgentTask) -> str:
        return agent_prompts.generate_optimization_agent_prompt(query, task)


__all__ = [
    "ContentPlanningAgent",
    "DraftingAgent",
    "EditingAgent",
    "OptimizationAgent",
]
