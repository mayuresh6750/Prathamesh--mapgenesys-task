"""
src/orchestrator/__init__.py

Orchestrator sub-package for the Mini Agentic AI Platform.

Exports:
  WorkflowState    — the 13 workflow states
  WorkflowRun      — the state-machine orchestrator
  WorkflowResult   — Pydantic result model
  WorkflowEvent    — Pydantic event model (one per transition)
  can_transition   — pure predicate: is this transition legal?
  get_valid_transitions — list of reachable states from current state
  is_terminal      — True if a state has no outbound transitions
  VALID_TRANSITIONS — the full adjacency list (for inspection/testing)
  TERMINAL_STATES  — frozenset of terminal states
"""

from src.orchestrator.graph import WorkflowEvent, WorkflowResult, WorkflowRun
from src.orchestrator.states import WorkflowState
from src.orchestrator.transitions import (
    TERMINAL_STATES,
    VALID_TRANSITIONS,
    can_transition,
    get_valid_transitions,
    is_terminal,
)

__all__ = [
    "WorkflowState",
    "WorkflowRun",
    "WorkflowResult",
    "WorkflowEvent",
    "can_transition",
    "get_valid_transitions",
    "is_terminal",
    "VALID_TRANSITIONS",
    "TERMINAL_STATES",
]
