"""
src/orchestrator/transitions.py

Deterministic state transition rules for the incident remediation workflow.

This module is a pure-function module — no classes, no side effects, no I/O.
It contains only:
  - VALID_TRANSITIONS: the adjacency list of the state machine graph
  - can_transition(): predicate for edge existence
  - get_valid_transitions(): list of legal next states from current state
  - TERMINAL_STATES: frozenset of states with no outbound transitions

Design rules:
  1. This module MUST NOT import anything outside the standard library and states.py.
  2. It MUST NOT call any LLM.
  3. It MUST NOT have any I/O.
  4. Every state machine guard lives HERE, not scattered in WorkflowRun.handle().

This makes the transition logic provably correct and independently testable.
"""

from __future__ import annotations

from src.orchestrator.states import WorkflowState

# ---------------------------------------------------------------------------
# The state machine adjacency list
# ---------------------------------------------------------------------------
# Read as: "from state X, the workflow may legally move to any of the states
# listed in X's value list."
#
# An empty list means the state is TERMINAL — no further transitions allowed.
#
# One state may have multiple valid successors (e.g. SAFETY_CHECKING may move
# to AWAITING_APPROVAL, EXECUTING, or FAILED) — the CHOICE between them is
# made by deterministic WorkflowRun logic (not LLM output).
# ---------------------------------------------------------------------------

VALID_TRANSITIONS: dict[WorkflowState, list[WorkflowState]] = {
    WorkflowState.INITIALIZED: [
        WorkflowState.INCIDENT_RECEIVED,
    ],
    WorkflowState.INCIDENT_RECEIVED: [
        WorkflowState.PLANNING,
        WorkflowState.FAILED,
    ],
    WorkflowState.PLANNING: [
        WorkflowState.INVESTIGATING,
        WorkflowState.FAILED,
    ],
    WorkflowState.INVESTIGATING: [
        WorkflowState.EVIDENCE_GATHERED,
        WorkflowState.FAILED,
    ],
    WorkflowState.EVIDENCE_GATHERED: [
        WorkflowState.ACTION_PLANNING,
        # No FAILED here — evidence is already gathered; planning can still proceed
    ],
    WorkflowState.ACTION_PLANNING: [
        WorkflowState.SAFETY_CHECKING,
        WorkflowState.FAILED,
    ],
    WorkflowState.SAFETY_CHECKING: [
        WorkflowState.AWAITING_APPROVAL,  # some actions need human sign-off
        WorkflowState.EXECUTING,  # all approved + autonomy allows auto-execute
        WorkflowState.FAILED,  # all actions rejected by policy
    ],
    WorkflowState.AWAITING_APPROVAL: [
        WorkflowState.EXECUTING,  # operator approved
        WorkflowState.ROLLED_BACK,  # operator rejected → rollback
    ],
    WorkflowState.EXECUTING: [
        WorkflowState.VALIDATING_OUTCOME,  # all actions completed (success or partial)
        WorkflowState.ROLLED_BACK,  # execution failed → rollback attempted
        WorkflowState.FAILED,  # execution failed + rollback also failed
    ],
    WorkflowState.VALIDATING_OUTCOME: [
        WorkflowState.RESOLVED,  # metrics confirm resolution
        WorkflowState.ROLLED_BACK,  # validation failed → rollback
        WorkflowState.FAILED,  # validation failed + rollback not possible
    ],
    # Terminal states — no outbound transitions
    WorkflowState.RESOLVED: [],
    WorkflowState.FAILED: [
        WorkflowState.ROLLED_BACK,  # FAILED may trigger rollback if actions ran
    ],
    WorkflowState.ROLLED_BACK: [],
}

# ---------------------------------------------------------------------------
# Derived constants
# ---------------------------------------------------------------------------

#: States with no outbound transitions — the workflow is permanently stopped.
TERMINAL_STATES: frozenset[WorkflowState] = frozenset(
    state for state, nexts in VALID_TRANSITIONS.items() if not nexts
)

#: States considered "successful" terminal states.
SUCCESS_STATES: frozenset[WorkflowState] = frozenset({WorkflowState.RESOLVED})

#: States considered "failure" terminal states.
FAILURE_STATES: frozenset[WorkflowState] = frozenset(
    {
        WorkflowState.FAILED,
        WorkflowState.ROLLED_BACK,
    }
)


# ---------------------------------------------------------------------------
# Pure helper functions
# ---------------------------------------------------------------------------


def can_transition(current: WorkflowState, next_state: WorkflowState) -> bool:
    """Check whether a transition from `current` to `next_state` is legal.

    This is the single source of truth for transition validity — all code
    that changes workflow state must call this before mutating state.

    Args:
        current:    The current WorkflowState.
        next_state: The proposed next WorkflowState.

    Returns:
        True if the transition is allowed by VALID_TRANSITIONS; False otherwise.

    Examples:
        >>> can_transition(WorkflowState.INITIALIZED, WorkflowState.INCIDENT_RECEIVED)
        True
        >>> can_transition(WorkflowState.RESOLVED, WorkflowState.PLANNING)
        False
    """
    return next_state in VALID_TRANSITIONS.get(current, [])


def get_valid_transitions(current: WorkflowState) -> list[WorkflowState]:
    """Return all valid next states from `current`.

    Args:
        current: The current WorkflowState.

    Returns:
        List of WorkflowState values reachable from `current`.
        Empty list if `current` is a terminal state.
    """
    return list(VALID_TRANSITIONS.get(current, []))


def is_terminal(state: WorkflowState) -> bool:
    """Return True if `state` is a terminal (no outbound transitions) state.

    Args:
        state: WorkflowState to check.

    Returns:
        True if the state has no valid successors.
    """
    return state in TERMINAL_STATES
