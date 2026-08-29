"""
tests/unit/test_orchestrator.py

Unit tests for the orchestrator layer.

Split into two sections:
  1. TestTransitions — pure state machine tests (zero external deps).
  2. TestWorkflowRun — full workflow tests using MockLLMClient + mock agents.

All tests run without a real LLM or model downloads.
MockLLMClient returns canned JSON that satisfies each agent's schema.
Agents are wired to real agent classes with MockLLMClient injected.

Test classes:
  TestTransitions         — can_transition, get_valid_transitions, is_terminal
  TestWorkflowRunMechanics — _transition(), state persistence, message logging
  TestWorkflowRunFlow     — full run() from INITIALIZED to RESOLVED/FAILED
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from src.agents.base_agent import A2AMessage, MessageRole, MessageType
from src.orchestrator.graph import WorkflowRun
from src.orchestrator.states import WorkflowState
from src.orchestrator.transitions import (
    FAILURE_STATES,
    SUCCESS_STATES,
    TERMINAL_STATES,
    VALID_TRANSITIONS,
    can_transition,
    get_valid_transitions,
    is_terminal,
)

# ===========================================================================
# 1. Transition rule tests (pure Python, zero deps)
# ===========================================================================


class TestTransitions:
    """Tests for the pure transition module — no agent, no LLM, no I/O."""

    def test_all_states_have_entry_in_valid_transitions(self) -> None:
        """Every WorkflowState must appear as a key in VALID_TRANSITIONS."""
        for state in WorkflowState:
            assert state in VALID_TRANSITIONS, (
                f"State {state.value!r} missing from VALID_TRANSITIONS"
            )

    def test_happy_path_transitions_are_valid(self) -> None:
        """The canonical happy path must be fully connected in VALID_TRANSITIONS."""
        happy_path = [
            (WorkflowState.INITIALIZED, WorkflowState.INCIDENT_RECEIVED),
            (WorkflowState.INCIDENT_RECEIVED, WorkflowState.PLANNING),
            (WorkflowState.PLANNING, WorkflowState.INVESTIGATING),
            (WorkflowState.INVESTIGATING, WorkflowState.EVIDENCE_GATHERED),
            (WorkflowState.EVIDENCE_GATHERED, WorkflowState.ACTION_PLANNING),
            (WorkflowState.ACTION_PLANNING, WorkflowState.SAFETY_CHECKING),
            (WorkflowState.SAFETY_CHECKING, WorkflowState.EXECUTING),
            (WorkflowState.EXECUTING, WorkflowState.VALIDATING_OUTCOME),
            (WorkflowState.VALIDATING_OUTCOME, WorkflowState.RESOLVED),
        ]
        for current, next_state in happy_path:
            assert can_transition(current, next_state), (
                f"Expected {current.value!r} → {next_state.value!r} to be valid"
            )

    def test_backward_transition_is_invalid(self) -> None:
        """No state should be reachable from a later state in the happy path."""
        assert not can_transition(WorkflowState.RESOLVED, WorkflowState.PLANNING)
        assert not can_transition(WorkflowState.EXECUTING, WorkflowState.INITIALIZED)

    def test_terminal_states_have_no_successors(self) -> None:
        """Terminal states must return an empty list from get_valid_transitions."""
        for state in TERMINAL_STATES:
            nexts = get_valid_transitions(state)
            assert nexts == [], (
                f"Terminal state {state.value!r} should have no successors. Got: {nexts}"
            )

    def test_resolved_and_rolled_back_are_terminal(self) -> None:
        """RESOLVED and ROLLED_BACK must both be terminal states."""
        assert is_terminal(WorkflowState.RESOLVED)
        assert is_terminal(WorkflowState.ROLLED_BACK)

    def test_failed_is_not_fully_terminal(self) -> None:
        """FAILED can transition to ROLLED_BACK — so it's not terminal."""
        assert not is_terminal(WorkflowState.FAILED)
        assert can_transition(WorkflowState.FAILED, WorkflowState.ROLLED_BACK)

    def test_awaiting_approval_paths(self) -> None:
        """AWAITING_APPROVAL must allow both EXECUTING and ROLLED_BACK."""
        assert can_transition(WorkflowState.AWAITING_APPROVAL, WorkflowState.EXECUTING)
        assert can_transition(WorkflowState.AWAITING_APPROVAL, WorkflowState.ROLLED_BACK)
        assert not can_transition(WorkflowState.AWAITING_APPROVAL, WorkflowState.FAILED)

    def test_safety_checking_can_reach_awaiting_approval(self) -> None:
        """SAFETY_CHECKING must be able to route to AWAITING_APPROVAL (human gate)."""
        assert can_transition(WorkflowState.SAFETY_CHECKING, WorkflowState.AWAITING_APPROVAL)

    def test_success_states_and_failure_states_are_disjoint(self) -> None:
        """A state cannot be both SUCCESS and FAILURE."""
        assert SUCCESS_STATES.isdisjoint(FAILURE_STATES), (
            f"Overlap between SUCCESS and FAILURE: {SUCCESS_STATES & FAILURE_STATES}"
        )

    def test_all_non_terminal_states_have_at_least_one_successor(self) -> None:
        """Every non-terminal state must have at least one reachable successor."""
        for state in WorkflowState:
            if not is_terminal(state):
                nexts = get_valid_transitions(state)
                assert len(nexts) >= 1, f"Non-terminal state {state.value!r} has no successors"

    def test_can_transition_returns_false_for_same_state(self) -> None:
        """Self-transition must be illegal (no cycles in happy path)."""
        for state in WorkflowState:
            assert not can_transition(state, state), (
                f"Self-transition not allowed for {state.value!r}"
            )


# ===========================================================================
# 2. WorkflowRun mechanics (no LLM)
# ===========================================================================


class TestWorkflowRunMechanics:
    """Tests for _transition(), persistence, and message recording."""

    def _make_run(self, tmp_dir: str) -> WorkflowRun:
        """Build a minimal WorkflowRun with mocked agent stubs."""
        incident = {
            "incident_id": "INC-TEST-001",
            "severity": "SEV-2",
            "affected_services": ["payment-service"],
            "environment": "production",
            "timeframe_minutes": 30,
        }
        run = WorkflowRun(
            incident=incident,
            agents={},
            tool_server=MagicMock(),
            tracer=MagicMock(emit=AsyncMock()),
            config=_make_test_config(tmp_dir),
        )
        return run

    def test_initial_state_is_initialized(self, tmp_path: Path) -> None:
        """WorkflowRun starts in INITIALIZED state."""
        run = self._make_run(str(tmp_path))
        assert run.state == WorkflowState.INITIALIZED

    def test_transition_updates_state(self, tmp_path: Path) -> None:
        """_transition() must update self.state to the new state."""
        run = self._make_run(str(tmp_path))
        run._trace_dir.mkdir(parents=True, exist_ok=True)
        run._transition(WorkflowState.INCIDENT_RECEIVED, trigger="test")
        assert run.state == WorkflowState.INCIDENT_RECEIVED

    def test_transition_appends_to_history(self, tmp_path: Path) -> None:
        """Each _transition() call must append one WorkflowEvent to history."""
        run = self._make_run(str(tmp_path))
        run._trace_dir.mkdir(parents=True, exist_ok=True)
        run._transition(WorkflowState.INCIDENT_RECEIVED, trigger="t1")
        run._transition(WorkflowState.PLANNING, trigger="t2")
        assert len(run.history) == 2
        assert run.history[0].from_state == WorkflowState.INITIALIZED
        assert run.history[0].to_state == WorkflowState.INCIDENT_RECEIVED
        assert run.history[1].to_state == WorkflowState.PLANNING

    def test_illegal_transition_raises_value_error(self, tmp_path: Path) -> None:
        """Illegal transition must raise ValueError and NOT change state."""
        run = self._make_run(str(tmp_path))
        run._trace_dir.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ValueError, match="Illegal state transition"):
            run._transition(WorkflowState.RESOLVED, trigger="bad_jump")
        assert run.state == WorkflowState.INITIALIZED  # unchanged

    def test_transition_creates_state_json(self, tmp_path: Path) -> None:
        """_transition() must write state.json to the trace directory."""
        run = self._make_run(str(tmp_path))
        run._trace_dir.mkdir(parents=True, exist_ok=True)
        run._transition(WorkflowState.INCIDENT_RECEIVED, trigger="test")
        state_file = run._trace_dir / "state.json"
        assert state_file.exists()
        snapshot = json.loads(state_file.read_text())
        assert snapshot["state"] == "incident_received"
        assert snapshot["run_id"] == run.run_id

    def test_state_json_contains_full_history(self, tmp_path: Path) -> None:
        """state.json must contain the full history after multiple transitions."""
        run = self._make_run(str(tmp_path))
        run._trace_dir.mkdir(parents=True, exist_ok=True)
        run._transition(WorkflowState.INCIDENT_RECEIVED, trigger="t1")
        run._transition(WorkflowState.PLANNING, trigger="t2")
        snapshot = json.loads((run._trace_dir / "state.json").read_text())
        assert len(snapshot["history"]) == 2

    def test_record_message_appends_to_jsonl(self, tmp_path: Path) -> None:
        """_record_message() must append to messages.jsonl."""
        run = self._make_run(str(tmp_path))
        run._trace_dir.mkdir(parents=True, exist_ok=True)
        msg = A2AMessage(
            from_agent=MessageRole.PLANNER,
            to_agent=MessageRole.ORCHESTRATOR,
            msg_type=MessageType.TASK_RESULT,
            correlation_id=run.run_id,
            payload={"test": True},
        )
        run._record_message(msg)
        run._record_message(msg)  # record twice
        lines = (run._trace_dir / "messages.jsonl").read_text().strip().split("\n")
        assert len(lines) == 2
        parsed = json.loads(lines[0])
        assert parsed["from_agent"] == "planner"

    def test_history_event_data_is_stored(self, tmp_path: Path) -> None:
        """WorkflowEvent.data must be stored in state.json history."""
        run = self._make_run(str(tmp_path))
        run._trace_dir.mkdir(parents=True, exist_ok=True)
        run._transition(
            WorkflowState.INCIDENT_RECEIVED,
            trigger="test",
            data={"custom_key": "custom_value"},
        )
        snapshot = json.loads((run._trace_dir / "state.json").read_text())
        assert snapshot["history"][0]["data"]["custom_key"] == "custom_value"


# ===========================================================================
# 3. WorkflowRun.run() — full workflow integration
# ===========================================================================


class TestWorkflowRunFlow:
    """Full workflow tests with mock agents that return valid structured data."""

    def _make_full_run(self, tmp_path: Path, autonomy_tier: str = "full-auto") -> WorkflowRun:
        """Build a WorkflowRun with all 4 mock agents returning valid payloads."""
        incident = {
            "incident_id": "INC-FULL-001",
            "severity": "SEV-2",
            "title": "DB connection pool exhausted",
            "description": "payment-service error rate 12%",
            "affected_services": ["payment-service", "db-proxy"],
            "environment": "production",
            "timeframe_minutes": 30,
        }

        config = _make_test_config(str(tmp_path), autonomy_tier=autonomy_tier)

        run = WorkflowRun(
            incident=incident,
            agents={
                MessageRole.PLANNER: _make_mock_planner_agent(),
                MessageRole.INVESTIGATOR: _make_mock_investigator_agent(),
                MessageRole.INFRA: _make_mock_infra_agent(),
                MessageRole.VERIFIER: _make_mock_verifier_agent(approved=True),
            },
            tool_server=_make_mock_tool_server(),
            tracer=MagicMock(emit=AsyncMock()),
            config=config,
        )
        return run

    @pytest.mark.asyncio
    async def test_full_run_reaches_resolved(self, tmp_path: Path) -> None:
        """Happy-path run must reach RESOLVED final state."""
        run = self._make_full_run(tmp_path, autonomy_tier="full-auto")
        result = await run.run()
        assert result.final_state == WorkflowState.RESOLVED, (
            f"Expected RESOLVED, got {result.final_state.value}. "
            f"History: {[(e.from_state.value, e.to_state.value) for e in run.history]}"
        )

    @pytest.mark.asyncio
    async def test_full_run_result_contains_run_id(self, tmp_path: Path) -> None:
        """WorkflowResult must contain the run_id."""
        run = self._make_full_run(tmp_path)
        result = await run.run()
        assert result.run_id == run.run_id

    @pytest.mark.asyncio
    async def test_full_run_creates_trace_directory(self, tmp_path: Path) -> None:
        """run() must create the traces/<run_id>/ directory."""
        run = self._make_full_run(tmp_path)
        await run.run()
        assert run._trace_dir.exists()
        assert (run._trace_dir / "state.json").exists()

    @pytest.mark.asyncio
    async def test_full_run_records_messages_jsonl(self, tmp_path: Path) -> None:
        """run() must write at least 4 entries to messages.jsonl (one per agent)."""
        run = self._make_full_run(tmp_path)
        await run.run()
        messages_file = run._trace_dir / "messages.jsonl"
        assert messages_file.exists()
        lines = messages_file.read_text().strip().split("\n")
        assert len(lines) >= 4, f"Expected ≥4 messages, got {len(lines)}"

    @pytest.mark.asyncio
    async def test_rejected_plan_reaches_failed_state(self, tmp_path: Path) -> None:
        """If verifier rejects all actions, run must reach FAILED state."""
        incident = {
            "incident_id": "INC-FAIL-001",
            "severity": "SEV-1",
            "affected_services": ["payment-service"],
            "environment": "production",
            "timeframe_minutes": 30,
        }
        config = _make_test_config(str(tmp_path), autonomy_tier="full-auto")
        run = WorkflowRun(
            incident=incident,
            agents={
                MessageRole.PLANNER: _make_mock_planner_agent(),
                MessageRole.INVESTIGATOR: _make_mock_investigator_agent(),
                MessageRole.INFRA: _make_mock_infra_agent(),
                MessageRole.VERIFIER: _make_mock_verifier_agent(approved=False),
            },
            tool_server=_make_mock_tool_server(),
            tracer=MagicMock(emit=AsyncMock()),
            config=config,
        )
        result = await run.run()
        assert result.final_state == WorkflowState.FAILED

    @pytest.mark.asyncio
    async def test_agent_timeout_transitions_to_failed(self, tmp_path: Path) -> None:
        """If an agent times out on all retries, run must transition to FAILED."""
        incident = {
            "incident_id": "INC-TIMEOUT-001",
            "severity": "SEV-2",
            "affected_services": ["payment-service"],
            "environment": "production",
            "timeframe_minutes": 30,
        }
        config = _make_test_config(str(tmp_path), autonomy_tier="full-auto")

        # Planner always times out
        async def _timeout_handle(msg):
            await asyncio.sleep(999)

        slow_planner = MagicMock()
        slow_planner.handle = _timeout_handle

        run = WorkflowRun(
            incident=incident,
            agents={MessageRole.PLANNER: slow_planner},
            tool_server=_make_mock_tool_server(),
            tracer=MagicMock(emit=AsyncMock()),
            config=config,
        )

        # Patch AGENT_TIMEOUT_SEC to 0.05s so test doesn't hang
        import src.orchestrator.graph as graph_mod

        original_timeout = graph_mod.AGENT_TIMEOUT_SEC
        original_retries = graph_mod.AGENT_MAX_RETRIES
        original_delay = graph_mod.AGENT_RETRY_DELAY_SEC
        graph_mod.AGENT_TIMEOUT_SEC = 0.05
        graph_mod.AGENT_MAX_RETRIES = 1
        graph_mod.AGENT_RETRY_DELAY_SEC = 0.01
        try:
            result = await run.run()
        finally:
            graph_mod.AGENT_TIMEOUT_SEC = original_timeout
            graph_mod.AGENT_MAX_RETRIES = original_retries
            graph_mod.AGENT_RETRY_DELAY_SEC = original_delay

        assert result.final_state == WorkflowState.FAILED

    @pytest.mark.asyncio
    async def test_history_shows_all_stages(self, tmp_path: Path) -> None:
        """Happy-path history must show all major stages as transitions."""
        run = self._make_full_run(tmp_path)
        await run.run()
        reached_states = {e.to_state for e in run.history}
        expected = {
            WorkflowState.INCIDENT_RECEIVED,
            WorkflowState.PLANNING,
            WorkflowState.INVESTIGATING,
            WorkflowState.EVIDENCE_GATHERED,
            WorkflowState.ACTION_PLANNING,
            WorkflowState.SAFETY_CHECKING,
            WorkflowState.EXECUTING,
            WorkflowState.VALIDATING_OUTCOME,
            WorkflowState.RESOLVED,
        }
        missing = expected - reached_states
        assert not missing, f"Missing states in history: {missing}"

    @pytest.mark.asyncio
    async def test_replay_prints_history(self, tmp_path: Path, capsys) -> None:
        """replay() must print the run history without errors."""
        run = self._make_full_run(tmp_path)
        await run.run()

        await WorkflowRun.replay(
            run_id=run.run_id,
            trace_output_dir=str(tmp_path),
        )

        captured = capsys.readouterr()
        assert run.run_id in captured.out
        assert "RESOLVED" in captured.out.upper()


# ===========================================================================
# Helper factories (module-level, reusable across test classes)
# ===========================================================================


def _make_test_config(tmp_dir: str, autonomy_tier: str = "full-auto") -> MagicMock:
    """Build a minimal mock config object."""
    cfg = MagicMock()
    cfg.trace_output_dir = tmp_dir
    cfg.autonomy_tier = autonomy_tier
    cfg.max_blast_radius = 3
    return cfg


def _make_mock_tool_server() -> MagicMock:
    """Mock ToolServer that returns success for all execute() calls."""
    ts = MagicMock()
    ts.validate_params = MagicMock(return_value=(True, ""))

    async def _fake_execute(tool_name, params, ctx):
        result = MagicMock()
        result.success = True
        result.data = {
            "lines": ["2024-01-01 ERROR payment-service connection pool exhausted"],
            "metrics": {"error_rate_pct": [12.0, 8.0, 0.5]},  # last value < 1.0 = resolved
            "nodes": ["payment-service", "db-proxy"],
            "blast_radius_estimate": 2,
            "directly_affected": ["api-gateway"],
        }
        result.error = None
        result.execution_time_ms = 1.0
        return result

    ts.execute = AsyncMock(side_effect=_fake_execute)
    return ts


def _make_mock_agent(role: MessageRole, reply_payload: dict, reply_type: MessageType) -> MagicMock:
    """Generic mock agent that returns a fixed A2AMessage reply."""
    agent = MagicMock()

    async def _handle(msg: A2AMessage) -> A2AMessage:
        return A2AMessage(
            from_agent=role,
            to_agent=MessageRole.ORCHESTRATOR,
            msg_type=reply_type,
            correlation_id=msg.correlation_id,
            payload=reply_payload,
            metadata={"run_id": msg.metadata.get("run_id", "test")},
        )

    agent.handle = _handle
    return agent


def _make_mock_planner_agent() -> MagicMock:
    return _make_mock_agent(
        MessageRole.PLANNER,
        reply_type=MessageType.TASK_RESULT,
        reply_payload={
            "decomposition": {
                "analysis_tasks": ["Retrieve last 30min logs for payment-service"],
                "hypotheses": ["DB connection pool exhausted"],
                "required_evidence": ["db-proxy connection_pool_utilization"],
                "recommended_agents": ["investigator", "infra", "verifier"],
            },
            "delegation_plan": [
                {"agent": "investigator", "task_type": "investigate", "params": {}, "priority": 1}
            ],
        },
    )


def _make_mock_investigator_agent() -> MagicMock:
    return _make_mock_agent(
        MessageRole.INVESTIGATOR,
        reply_type=MessageType.EVIDENCE_REPORT,
        reply_payload={
            "findings": {
                "root_cause_hypothesis": "DB connection pool exhaustion on db-proxy",
                "confidence": 0.92,
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "metric_anomalies": [
                    {
                        "service": "payment-service",
                        "metric": "error_rate_pct",
                        "max_value": 12.0,
                        "threshold": 1.0,
                        "exceeded_by": 11.0,
                        "source": "data/metrics/payment-service.json",
                    }
                ],
                "graph_context": {},
            },
            "incident": {
                "incident_id": "INC-FULL-001",
                "affected_services": ["payment-service", "db-proxy"],
                "environment": "production",
            },
        },
    )


def _make_mock_infra_agent() -> MagicMock:
    action_id = str(uuid.uuid4())
    rollback_id = str(uuid.uuid4())
    return _make_mock_agent(
        MessageRole.INFRA,
        reply_type=MessageType.ACTION_PROPOSAL,
        reply_payload={
            "actions": [
                {
                    "action_id": action_id,
                    "tool_name": "simulate_restart",
                    "tool_params": {
                        "service": "db-proxy",
                        "strategy": "rolling",
                        "reason": "DB connection pool exhaustion — SEV-2",
                    },
                    "order": 1,
                    "rationale": "Restart db-proxy to reset connection pool",
                    "rollback_action": {
                        "action_id": rollback_id,
                        "tool_name": "simulate_restart",
                        "tool_params": {
                            "service": "db-proxy",
                            "strategy": "rolling",
                            "reason": "Rollback: restore db-proxy to previous state",
                        },
                        "order": 1,
                        "rationale": "Rollback restart",
                        "rollback_action": None,
                        "requires_approval": True,
                        "estimated_blast_radius": 2,
                    },
                    "requires_approval": False,
                    "estimated_blast_radius": 2,
                }
            ],
            "reasoning": "Restarting db-proxy will reset the connection pool.",
            "estimated_resolution_minutes": 5,
            "validation_issues": [],
            "incident": {
                "incident_id": "INC-FULL-001",
                "affected_services": ["payment-service", "db-proxy"],
                "environment": "production",
            },
            "findings_summary": {
                "root_cause": "DB connection pool exhaustion",
                "confidence": 0.92,
            },
        },
    )


def _make_mock_verifier_agent(approved: bool = True) -> MagicMock:
    action_id = str(uuid.uuid4())
    return _make_mock_agent(
        MessageRole.VERIFIER,
        reply_type=MessageType.SAFETY_VERDICT,
        reply_payload={
            "verdicts": [
                {
                    "action_id": action_id,
                    "tool_name": "simulate_restart",
                    "approved": approved,
                    "requires_human_approval": False,
                    "policy_violations": [] if approved else ["BLAST_RADIUS_EXCEEDED: test"],
                    "risk_level": "medium",
                    "modified_params": None,
                }
            ],
            "overall_approved": approved,
            "summary": "1 action approved."
            if approved
            else "0 actions approved — policy violations.",
            "recommended_escalation": None,
        },
    )
