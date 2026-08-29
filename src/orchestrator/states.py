"""
src/orchestrator/states.py

WorkflowState enum — the 13 states of the incident remediation state machine.

States are ordered to reflect the happy-path flow:
  INITIALIZED → INCIDENT_RECEIVED → PLANNING → INVESTIGATING →
  EVIDENCE_GATHERED → ACTION_PLANNING → SAFETY_CHECKING →
  AWAITING_APPROVAL (optional) → EXECUTING → VALIDATING_OUTCOME →
  RESOLVED

Terminal failure states:
  FAILED      — unrecoverable error at any stage
  ROLLED_BACK — rollback executed after a failed EXECUTING attempt

Design rule: NO code outside transitions.py may change the workflow state.
All state transitions go through WorkflowRun._transition(), which validates
the move via can_transition() before modifying self.state.
"""

from __future__ import annotations

from enum import Enum


class WorkflowState(str, Enum):
    """The 13 mutually-exclusive states of one incident remediation run.

    Using str as a mixin makes states JSON-serialisable without a custom
    encoder — important for the state.json snapshot written after each transition.
    """

    # ── Startup ──────────────────────────────────────────────────────
    INITIALIZED = "initialized"
    """WorkflowRun constructed; no incident processed yet."""

    INCIDENT_RECEIVED = "incident_received"
    """Incident dict validated and accepted; ready to plan."""

    # ── Agent stages ─────────────────────────────────────────────────
    PLANNING = "planning"
    """PlannerAgent is decomposing the incident into tasks."""

    INVESTIGATING = "investigating"
    """InvestigatorAgent is collecting logs, metrics, and RAG evidence."""

    EVIDENCE_GATHERED = "evidence_gathered"
    """Evidence bundle is complete; ready for action planning."""

    ACTION_PLANNING = "action_planning"
    """InfraAgent is proposing a remediation action plan."""

    SAFETY_CHECKING = "safety_checking"
    """VerifierAgent is running deterministic policy checks."""

    # ── Human approval gate ───────────────────────────────────────────
    AWAITING_APPROVAL = "awaiting_approval"
    """Waiting for human operator to approve or reject the plan via CLI."""

    # ── Execution ─────────────────────────────────────────────────────
    EXECUTING = "executing"
    """Approved actions are being executed against the ToolServer."""

    VALIDATING_OUTCOME = "validating_outcome"
    """Post-execution metrics check to confirm resolution."""

    # ── Terminal states ───────────────────────────────────────────────
    RESOLVED = "resolved"
    """Incident fully resolved. Terminal state — no further transitions."""

    FAILED = "failed"
    """Unrecoverable failure. May transition to ROLLED_BACK."""

    ROLLED_BACK = "rolled_back"
    """Rollback actions executed. Terminal state — no further transitions."""
