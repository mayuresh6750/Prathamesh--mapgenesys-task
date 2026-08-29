"""
src/observability/__init__.py

Observability sub-package for the Mini Agentic AI Platform.

Exports the Tracer, TraceContext, _NullTraceContext and all schema models
so other modules can import from src.observability directly.
"""

from src.observability.trace_schema import (
    AgentStats,
    ToolCallRecord,
    TraceEvent,
    TraceLevel,
    TraceSummary,
    estimate_cost_usd,
    redact_dict,
)
from src.observability.tracer import (
    TraceContext,
    Tracer,
    _NullTraceContext,
)

__all__ = [
    # Tracer
    "Tracer",
    "TraceContext",
    "_NullTraceContext",
    # Schema
    "TraceLevel",
    "TraceEvent",
    "TraceSummary",
    "AgentStats",
    "ToolCallRecord",
    # Helpers
    "redact_dict",
    "estimate_cost_usd",
]
