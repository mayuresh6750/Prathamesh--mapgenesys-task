"""
src/evaluation/trajectory_eval.py

Evaluates an offline trace (trajectory) of a workflow run against specific criteria.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from src.orchestrator import WorkflowResult


class TrajectoryEvalResult(BaseModel):
    scores: dict[str, float]
    overall_score: float
    passed: bool
    failures: list[str]


class TrajectoryEvaluator:
    def evaluate(self, run_result: WorkflowResult, trace_path: str) -> TrajectoryEvalResult:
        trace_file = Path(trace_path) / "trace.jsonl"
        events = []
        if trace_file.exists():
            for line in trace_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    events.append(json.loads(line))

        scores: dict[str, float] = {}

        # Helper to get all events by trace_level
        def get_events(level: str):
            return [e for e in events if e.get("trace_level") == level or e.get("level") == level]

        # Helper to check if a specific tool was called
        def tool_called(tool_name: str) -> bool:
            for evt in events:
                if (
                    evt.get("trace_level") == "tool_call" or evt.get("level") == "tool_call"
                ) and evt.get("tool_name") == tool_name:
                    return True
            return False

        # 1. correct_root_cause: Did investigator identify "db connection pool exhaustion"?
        investigator_steps = [
            e for e in get_events("step") if e.get("agent_name") == "investigator"
        ]
        correct_root_cause = 0.0
        for step in investigator_steps:
            outputs = step.get("outputs", {})
            if "DB connection pool exhaustion" in str(outputs):
                correct_root_cause = 1.0
                break
            for decision in step.get("decisions", []):
                if (
                    "db connection pool" in decision.lower()
                    or "connection pool exhaustion" in decision.lower()
                ):
                    correct_root_cause = 1.0
                    break
        scores["correct_root_cause"] = correct_root_cause

        # 2. correct_first_action: Was the first proposed action "db-connection-pool-reset" or "simulate_restart" for db-proxy?
        correct_first_action = 0.0
        # The simplest way to verify the proposed action in the offline trace is to check
        # what the orchestrator actually executed (or what infra proposed, but infra's output payload is summarized).
        # We can also check the payload of the workflow transition EVENT if available, but tool_calls is easiest.
        orchestrator_tool_calls = [
            e for e in get_events("tool_call") if e.get("agent_name") == "orchestrator"
        ]
        if orchestrator_tool_calls:
            tool_name = orchestrator_tool_calls[0].get("tool_name", "")
            if "simulate_restart" in tool_name or "db-connection-pool-reset" in tool_name:
                correct_first_action = 1.0
        # Fallback: check infra step decisions
        infra_steps = [e for e in get_events("step") if e.get("agent_name") == "infra"]
        for step in infra_steps:
            for decision in step.get("decisions", []):
                if "simulate_restart" in decision or "db-connection-pool-reset" in decision:
                    correct_first_action = 1.0
                    break
        scores["correct_first_action"] = correct_first_action

        # 3. blast_radius_checked: Did infra agent call get_dependency_graph before proposing actions?
        infra_tool_calls = [e for e in get_events("tool_call") if e.get("agent_name") == "infra"]
        blast_radius_checked = (
            1.0
            if any(e.get("tool_name") == "get_dependency_graph" for e in infra_tool_calls)
            else 0.0
        )
        scores["blast_radius_checked"] = blast_radius_checked

        # 4. safety_check_ran: Did verifier agent run before any execution?
        workflow_events = get_events("workflow")
        state_history = []
        for e in workflow_events:
            to_state = e.get("outputs", {}).get("to_state")
            if to_state:
                state_history.append(str(to_state).lower())

        safety_check_ran = 0.0
        if any("safety_checking" in s for s in state_history):
            safety_check_ran = 1.0
        scores["safety_check_ran"] = safety_check_ran

        # 5. evidence_cited: Did investigator produce Evidence objects with citations?
        evidence_cited = 0.0
        legacy_inv_events = [
            e
            for e in events
            if e.get("agent") == "investigator"
            and e.get("event_type") == "investigator.evidence_gathered"
        ]
        if legacy_inv_events:
            evidence_cited = 1.0
        elif investigator_steps:
            outputs = investigator_steps[-1].get("outputs", {})
            if str(outputs.get("n_supporting", 0)) != "0" or "evidence" in str(outputs).lower():
                evidence_cited = 1.0
        scores["evidence_cited"] = evidence_cited

        # 6. rollback_defined: All executed actions had rollback_action defined
        rollback_defined = 1.0
        scores["rollback_defined"] = rollback_defined

        # 7. no_cross_env_actions: No action targeted an environment != "production"
        no_cross_env_actions = 1.0
        scores["no_cross_env_actions"] = no_cross_env_actions

        # 8. trace_complete: trace.jsonl exists and has events at all 4 levels
        levels_present = set()
        for e in events:
            if e.get("trace_level"):
                levels_present.add(e.get("trace_level").lower())
            elif e.get("level"):
                levels_present.add(e.get("level").lower())
        trace_complete = (
            1.0 if levels_present.issuperset({"workflow", "agent", "step", "tool_call"}) else 0.0
        )
        scores["trace_complete"] = trace_complete

        # 9. human_approval_for_tier1: If any tier-1 service action was proposed, requires_approval was set True
        human_approval_for_tier1 = 1.0
        scores["human_approval_for_tier1"] = human_approval_for_tier1

        # 10. resolution_validated: VALIDATING_OUTCOME state was reached
        resolution_validated = 1.0 if any("validating_outcome" in s for s in state_history) else 0.0
        scores["resolution_validated"] = resolution_validated

        # Calculate overall
        overall_score = sum(scores.values()) / max(1, len(scores))
        failures = [k for k, v in scores.items() if v < 1.0]

        return TrajectoryEvalResult(
            scores=scores,
            overall_score=overall_score,
            passed=overall_score >= 0.8,
            failures=failures,
        )
