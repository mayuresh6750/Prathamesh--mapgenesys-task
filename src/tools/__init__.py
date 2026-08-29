"""
src/tools/__init__.py

Tools sub-package for the Mini Agentic AI Platform.

The single entrypoint for creating a fully-configured ToolServer is:

    from src.tools import build_tool_server
    server = build_tool_server()

All 5 tools are registered in build_tool_server(). Agents use this factory
rather than constructing a ToolServer directly.

Tool inventory:
  get_logs             — fetch filtered log lines from synthetic log files
  get_metrics          — fetch time-series metrics from synthetic JSON files
  simulate_restart     — simulate k8s rolling/immediate pod restart
  simulate_scale       — simulate horizontal replica scale-out
  get_dependency_graph — retrieve service dependency subgraph + blast radius
"""

from src.tools.get_dependency_graph import TOOL_DEFINITION as GET_DEPENDENCY_GRAPH
from src.tools.get_logs import TOOL_DEFINITION as GET_LOGS
from src.tools.get_metrics import TOOL_DEFINITION as GET_METRICS
from src.tools.simulate_restart import TOOL_DEFINITION as SIMULATE_RESTART
from src.tools.simulate_scale import TOOL_DEFINITION as SIMULATE_SCALE
from src.tools.tool_server import ToolServer


def build_tool_server() -> ToolServer:
    """Instantiate a ToolServer and register all platform tools.

    This is the canonical factory for the tool layer. Call once at
    workflow startup and inject the instance into agents.

    Returns:
        A fully configured ToolServer with all 5 tools registered.
    """
    server = ToolServer()
    server.register_tool(GET_LOGS)
    server.register_tool(GET_METRICS)
    server.register_tool(SIMULATE_RESTART)
    server.register_tool(SIMULATE_SCALE)
    server.register_tool(GET_DEPENDENCY_GRAPH)
    return server


__all__ = ["build_tool_server", "ToolServer"]
