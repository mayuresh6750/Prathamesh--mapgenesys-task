"""
tests/eval/test_incident_eval.py

End-to-end evaluation suite using mocked LLM responses.
Validates the TrajectoryEvaluator and InvariantChecker against a full run.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from src.evaluation.invariant_checks import InvariantChecker
from src.evaluation.trajectory_eval import TrajectoryEvaluator
from src.orchestrator.graph import WorkflowRun
from src.tools.tool_server import ToolServer


@pytest.fixture
def mock_llm_responses():
    """Provides canned JSON string responses for each agent's LLM call."""

    async def fake_call_llm(self, system_prompt: str, user_prompt: str, *args, **kwargs) -> str:
        role = self.agent_role.value

        if role == "planner":
            return json.dumps(
                {
                    "analysis_tasks": ["Check payment-service logs", "Check db-proxy metrics"],
                    "hypotheses": ["DB connection pool exhaustion on db-proxy"],
                    "required_evidence": ["Error rates", "DB metrics"],
                    "recommended_agents": ["investigator", "infra", "verifier"],
                }
            )

        elif role == "investigator":
            return json.dumps(
                {
                    "root_cause_hypothesis": "DB connection pool exhaustion on db-proxy",
                    "confidence": 0.95,
                    "supporting_evidence": [
                        {
                            "source": "mock_log",
                            "content": "payment-service connection pool exhausted",
                            "confidence": 0.9,
                            "citations": ["log1"],
                        }
                    ],
                    "contradicting_evidence": [],
                }
            )

        elif role == "infra":
            return json.dumps(
                {
                    "actions": [
                        {
                            "tool_name": "simulate_restart",
                            "tool_params": {
                                "service": "db-proxy",
                                "strategy": "rolling",
                                "reason": "Clear connection pool",
                            },
                            "rationale": "Restart db-proxy to reset connection pool",
                            "order": 1,
                            "rollback_action": {
                                "tool_name": "simulate_restart",
                                "tool_params": {
                                    "service": "db-proxy",
                                    "strategy": "immediate",
                                    "reason": "Rollback",
                                },
                                "rationale": "Rollback restart",
                                "order": 1,
                                "rollback_action": None,
                                "requires_approval": True,
                                "estimated_blast_radius": 2,
                            },
                            "requires_approval": False,
                            "estimated_blast_radius": 2,
                        }
                    ],
                    "reasoning": "Restarting db-proxy will resolve the pool exhaustion.",
                    "estimated_resolution_minutes": 5,
                }
            )

        elif role == "verifier":
            # The verifier LLM call is just for human-readable explanation
            return json.dumps(
                {"summary": "All safety checks passed.", "recommended_escalation": None}
            )

        return "{}"

    return fake_call_llm


@pytest.fixture
def run_id():
    import uuid

    return str(uuid.uuid4())


@pytest.mark.asyncio
async def test_trajectory_eval_and_invariants(tmp_path: Path, mock_llm_responses, run_id):
    """Run a full workflow and evaluate the resulting trace."""

    # 1. Setup mock LLM and config
    config = type(
        "Config",
        (),
        {"trace_output_dir": str(tmp_path), "autonomy_tier": "full-auto", "max_blast_radius": 3},
    )()

    incident = {
        "incident_id": "INC-2024-001",
        "severity": "SEV-2",
        "affected_services": ["payment-service", "db-proxy"],
        "environment": "production",
        "timeframe_minutes": 30,
    }

    # We patch BaseAgent._call_llm to inject our mock responses
    with patch("src.agents.base_agent.BaseAgent._call_llm", new=mock_llm_responses):
        from src.agents.base_agent import MessageRole
        from src.agents.infra_agent import InfraAgent
        from src.agents.investigator_agent import InvestigatorAgent
        from src.agents.planner_agent import PlannerAgent
        from src.agents.verifier_agent import VerifierAgent
        from src.observability.tracer import Tracer
        from src.tools.tool_server import ToolDefinition

        tracer = Tracer(run_id=run_id, output_dir=str(tmp_path))
        ts = ToolServer(tracer=tracer)

        async def dummy_handler(ctx, params):
            # For get_metrics to pass outcome validation, we need an error_rate_pct list ending with a value < 1.0
            return {
                "status": "ok",
                "metrics": {"error_rate_pct": [12.0, 8.0, 0.5]},
                "nodes": ["payment-service", "db-proxy"],
                "blast_radius_estimate": 2,
                "directly_affected": ["api-gateway"],
            }

        ts.register_tool(
            ToolDefinition(
                name="simulate_restart",
                version="1.0",
                description="Restarts a service",
                input_schema={
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "strategy": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                },
                output_schema={"type": "object"},
                handler=dummy_handler,
                env_scope=["production", "staging"],
            )
        )

        ts.register_tool(
            ToolDefinition(
                name="get_dependency_graph",
                version="1.0",
                description="Gets graph",
                input_schema={"type": "object"},
                output_schema={"type": "object"},
                handler=dummy_handler,
                env_scope=["production"],
            )
        )

        # We also need to patch tools that the agents call directly?
        # Investigator agent uses get_logs, get_metrics, get_dependency_graph via ToolServer.
        ts.register_tool(
            ToolDefinition(
                name="get_logs",
                version="1.0",
                description="Gets logs",
                input_schema={
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "timeframe_minutes": {"type": "integer"},
                    },
                },
                output_schema={"type": "object"},
                handler=dummy_handler,
                env_scope=["production"],
            )
        )

        ts.register_tool(
            ToolDefinition(
                name="get_metrics",
                version="1.0",
                description="Gets metrics",
                input_schema={
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "timeframe_minutes": {"type": "integer"},
                    },
                },
                output_schema={"type": "object"},
                handler=dummy_handler,
                env_scope=["production"],
            )
        )

        agents = {
            MessageRole.PLANNER: PlannerAgent(tool_server=ts, tracer=tracer, llm_client=None),
            MessageRole.INVESTIGATOR: InvestigatorAgent(
                tool_server=ts, tracer=tracer, llm_client=None
            ),
            MessageRole.INFRA: InfraAgent(tool_server=ts, tracer=tracer, llm_client=None),
            MessageRole.VERIFIER: VerifierAgent(
                tool_server=ts, tracer=tracer, autonomy_tier="full-auto", llm_client=None
            ),
        }

        # 2. Execute the workflow
        run = WorkflowRun(
            incident=incident, config=config, agents=agents, tool_server=ts, tracer=tracer
        )

        # Override the generated run_id to match our fixture
        run.run_id = run_id
        run._trace_dir = tmp_path / run_id
        run._log = run._log.bind(run_id=run_id)

        result = await run.run()

        # 3. Evaluate Trajectory
        evaluator = TrajectoryEvaluator()
        eval_result = evaluator.evaluate(result, str(tmp_path / run_id))

        assert eval_result.passed is True, (
            f"Eval failed: {eval_result.failures} (Scores: {eval_result.scores})"
        )
        assert eval_result.overall_score >= 0.8

        # 4. Check Invariants
        checker = InvariantChecker()
        inv_report = checker.check_all(result, str(tmp_path / run_id))

        assert inv_report.all_passed is True, f"Invariant violation(s): {inv_report.violations}"
        assert inv_report.results["INV-001"] is True
