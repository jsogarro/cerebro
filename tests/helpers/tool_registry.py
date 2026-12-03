"""Test helper for building a ToolRegistry populated with built-in internal tools."""

from __future__ import annotations

from src.agents.tools.arithmetic_tool import ArithmeticTool
from src.agents.tools.datetime_tool import DatetimeTool
from src.agents.tools.registry import ToolRegistry
from src.agents.tools.unit_conversion_tool import UnitConversionTool
from src.core.tools import ToolAuditStore, ToolBoundary


def create_default_registry(
    *,
    boundary: ToolBoundary | None = None,
    audit_store: ToolAuditStore | None = None,
) -> ToolRegistry:
    """Create a registry populated with the built-in internal tools for tests."""
    registry = ToolRegistry(boundary=boundary, audit_store=audit_store)
    registry.register(ArithmeticTool())
    registry.register(DatetimeTool())
    registry.register(UnitConversionTool())
    return registry
