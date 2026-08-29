"""
src/observability/trace_schema.py

Pydantic models for the structured observability trace system.

Trace hierarchy: Workflow → Agent → Step → Tool Call

The TraceEvent here is the RICH schema used by the new Tracer.
It is separate from the base TraceEvent in base_agent.py to preserve
backward compatibility — the Tracer.emit() accepts both.

Sensitive field redaction is handled here so it can be tested independently.
Sensitive keys (exact match, case-insensitive): api_key, secret, password, token.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Sensitive field redaction
# ---------------------------------------------------------------------------

#: Keys whose values will be replaced with REDACTED_PLACEHOLDER.
#: Matched case-insensitively against dict key names at any nesting level.
SENSITIVE_KEYS: frozenset[str] = frozenset({"api_key", "secret", "password", "token"})

#: Replacement value for redacted fields.
REDACTED_PLACEHOLDER: str = "***REDACTED***"


def redact_dict(d: dict[str, Any], depth: int = 0) -> dict[str, Any]:
    """Recursively redact sensitive keys from a dict.

    Traverses nested dicts up to ``depth=10`` to prevent infinite recursion
    on pathological inputs. Non-dict values are left unchanged.

    Args:
        d:     The dict to redact.
        depth: Current recursion depth (internal; do not set).

    Returns:
        A new dict with sensitive values replaced by REDACTED_PLACEHOLDER.

    Examples:
        >>> redact_dict({"api_key": "sk-123", "service": "payment"})
        {'api_key': '***REDACTED***', 'service': 'payment'}
        >>> redact_dict({"nested": {"token": "abc", "name": "db-proxy"}})
        {'nested': {'token': '***REDACTED***', 'name': 'db-proxy'}}
    """
    if depth > 10:
        return d
    result: dict[str, Any] = {}
    for k, v in d.items():
        if k.lower() in SENSITIVE_KEYS:
            result[k] = REDACTED_PLACEHOLDER
        elif isinstance(v, dict):
            result[k] = redact_dict(v, depth + 1)
        elif isinstance(v, list):
            result[k] = [
                redact_dict(item, depth + 1) if isinstance(item, dict) else item for item in v
            ]
        else:
            result[k] = v
    return result


# ---------------------------------------------------------------------------
# TraceLevel — matches the 4-level trace hierarchy from base_agent.py
# ---------------------------------------------------------------------------


class TraceLevel(str, Enum):
    """The 4-level observability hierarchy: Workflow → Agent → Step → Tool Call."""

    WORKFLOW = "workflow"
    AGENT = "agent"
    STEP = "step"
    TOOL_CALL = "tool_call"


# ---------------------------------------------------------------------------
# TraceEvent — rich schema (used by new Tracer.trace_step() and ToolServer)
# ---------------------------------------------------------------------------


class TraceEvent(BaseModel):
    """A single rich observability event in the structured trace hierarchy.

    Written as one JSON line to ``traces/<run_id>/trace.jsonl``.
    Sensitive fields in inputs/outputs are ALWAYS redacted before writing.

    This model is the EXTENDED schema; the base_agent.py TraceEvent is the
    LEGACY schema. The Tracer handles both transparently.
    """

    event_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique event identifier (UUID4).",
    )
    trace_level: TraceLevel = Field(
        description="Hierarchy level: WORKFLOW > AGENT > STEP > TOOL_CALL.",
    )
    run_id: str = Field(description="Workflow run UUID.")
    agent_name: str | None = Field(default=None, description="Name of the emitting agent.")
    step_name: str | None = Field(default=None, description="Logical step within the agent.")
    tool_name: str | None = Field(default=None, description="Tool name for TOOL_CALL events.")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    duration_ms: float | None = Field(
        default=None,
        description="Duration of the step or tool call in milliseconds.",
    )
    inputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Redacted inputs to this step or tool call.",
    )
    outputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Redacted outputs from this step or tool call.",
    )
    decisions: list[str] = Field(
        default_factory=list,
        description="Decisions made during this step, with reasoning.",
    )
    rejected_alternatives: list[str] = Field(
        default_factory=list,
        description="Options considered but rejected, with reasoning.",
    )
    llm_tokens_used: int | None = Field(
        default=None,
        description="Total LLM tokens consumed in this step (input + output).",
    )
    estimated_cost_usd: float | None = Field(
        default=None,
        description="Estimated USD cost for LLM tokens in this step.",
    )
    error: str | None = Field(
        default=None,
        description="Error message if this step failed. None if successful.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional context: model name, attempt count, etc.",
    )

    def model_post_init(self, __context: Any) -> None:
        """Auto-redact inputs and outputs after construction."""
        object.__setattr__(self, "inputs", redact_dict(self.inputs))
        object.__setattr__(self, "outputs", redact_dict(self.outputs))


# ---------------------------------------------------------------------------
# Cost estimation helper
# ---------------------------------------------------------------------------

# Groq llama-3.3-70b-versatile approximate pricing (per 1M tokens)
_COST_PER_1M_INPUT_USD: float = 0.59
_COST_PER_1M_OUTPUT_USD: float = 0.79
# Average for when input/output split is unknown
_COST_PER_1M_TOKENS_USD: float = (_COST_PER_1M_INPUT_USD + _COST_PER_1M_OUTPUT_USD) / 2.0


def estimate_cost_usd(total_tokens: int) -> float:
    """Estimate USD cost for a number of LLM tokens.

    Uses the average of Groq llama-3.3-70b-versatile input + output pricing.

    Args:
        total_tokens: Total tokens consumed (input + output combined).

    Returns:
        Estimated cost in USD, rounded to 6 decimal places.
    """
    return round(total_tokens * _COST_PER_1M_TOKENS_USD / 1_000_000, 6)


# ---------------------------------------------------------------------------
# TraceSummary — aggregated view of a completed run
# ---------------------------------------------------------------------------


class AgentStats(BaseModel):
    """Per-agent aggregated statistics from a completed run."""

    agent_name: str
    total_duration_ms: float = 0.0
    n_steps: int = 0
    n_decisions: int = 0
    n_rejected_alternatives: int = 0
    llm_tokens: int = 0


class ToolCallRecord(BaseModel):
    """One recorded tool call execution."""

    tool_name: str
    success: bool
    duration_ms: float | None = None
    agent_name: str | None = None
    error: str | None = None


class TraceSummary(BaseModel):
    """Aggregated view of the full trace JSONL for one workflow run.

    Generated by ``Tracer.generate_summary()`` after the run completes.
    """

    run_id: str
    total_new_events: int = 0
    total_legacy_events: int = 0
    total_duration_ms: float = 0.0
    per_agent_stats: dict[str, AgentStats] = Field(default_factory=dict)
    total_llm_tokens: int = 0
    estimated_cost_usd: float = 0.0
    all_decisions: list[str] = Field(default_factory=list)
    all_rejected_alternatives: list[str] = Field(default_factory=list)
    tool_call_records: list[ToolCallRecord] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
