from unittest.mock import AsyncMock, Mock

from src.agents.models import AgentTask
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.core.config import settings
from src.core.contracts import WorkerAssignment


async def test_plan_worker_has_no_cache_client(monkeypatch):
    monkeypatch.setattr(settings, "MCP_TOOL_PATH_ENABLED", False)
    registry = Mock()
    constructor = registry.resolve.return_value
    constructor.return_value.execute = AsyncMock()
    bridge = MASRSupervisorBridge(
        component_registry=registry, config={"cache_client": Mock()}
    )
    worker = WorkerAssignment(
        worker_id="w",
        worker_type="literature_review",
        objective="Find sources",
        output_schema={},
        permission_scopes=(),
        tool_allowlist=(),
    )
    await bridge._execute_plan_worker(worker, AgentTask("t", "worker", {}))
    assert constructor.call_args.kwargs["cache_client"] is None
