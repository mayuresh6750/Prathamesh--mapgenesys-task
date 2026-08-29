"""
tests/unit/test_planner.py

Unit tests for PlannerAgent's decomposition logic.

All tests use MockLLMClient — no API calls, no model downloads.
The agent is tested via its module-level helpers (_parse_and_validate,
_build_delegation_plan) so construction of the full agent is optional.

Test classes:
  TestDecompositionParsing  — LLM output parsing and schema validation
  TestDelegationPlan        — AgentTask construction from decomposition
  TestPlannerIntegration    — Full agent handle() with mock LLM
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from src.agents.base_agent import A2AMessage, MessageRole, MessageType
from src.agents.planner_agent import (
    DecompositionOutput,
    PlannerAgent,
    _build_delegation_plan,
    _build_user_prompt,
    _parse_and_validate,
)
from src.llm_client import MockLLMClient

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_DECOMPOSITION = {
    "analysis_tasks": [
        "Retrieve last 30 minutes of logs for payment-service and db-proxy",
        "Analyse connection pool metrics for db-proxy",
    ],
    "hypotheses": [
        "DB connection pool exhaustion caused by traffic spike on payment-service",
        "Memory leak in payment-service causing gradual connection leakage",
    ],
    "required_evidence": [
        "db-proxy connection_pool_utilization_pct > 95%",
        "payment-service ERROR logs with 'circuit breaker OPEN'",
    ],
    "recommended_agents": ["investigator", "infra", "verifier"],
}

SAMPLE_INCIDENT = {
    "incident_id": "INC-2024-001",
    "severity": "SEV-2",
    "title": "Payment service 503 errors",
    "description": "Elevated 503 rate on payment-service, db-proxy pool exhausted.",
    "affected_services": ["payment-service", "db-proxy"],
    "environment": "production",
    "timeframe_minutes": 30,
}


def _make_mock_tracer() -> AsyncMock:
    from contextlib import asynccontextmanager

    from src.observability.tracer import _NullTraceContext

    tracer = MagicMock()
    tracer.emit = AsyncMock()

    @asynccontextmanager
    async def _null_trace_step(agent_name, step_name, inputs=None):
        yield _NullTraceContext()

    tracer.trace_step = _null_trace_step
    return tracer


def _make_planner(responses: dict | None = None) -> PlannerAgent:
    """Build a PlannerAgent with a MockLLMClient and fake tracer."""
    llm = MockLLMClient(responses=responses or {})
    tracer = _make_mock_tracer()
    tool_server = MagicMock()
    tool_server.validate_params = MagicMock(return_value=(True, ""))
    return PlannerAgent(
        llm_client=llm,
        tool_server=tool_server,
        tracer=tracer,
    )


def _make_task_assign(incident: dict = SAMPLE_INCIDENT) -> A2AMessage:
    return A2AMessage(
        from_agent=MessageRole.ORCHESTRATOR,
        to_agent=MessageRole.PLANNER,
        msg_type=MessageType.TASK_ASSIGN,
        correlation_id="test-corr-001",
        payload={"incident": incident},
        metadata={"run_id": "test-run-001"},
    )


# ===========================================================================
# 1. Decomposition parsing tests
# ===========================================================================


class TestDecompositionParsing:
    """Tests for _parse_and_validate — handles various LLM output formats."""

    def test_valid_json_parses_correctly(self) -> None:
        """Clean JSON with all required fields → DecompositionOutput."""
        raw = json.dumps(VALID_DECOMPOSITION)
        result = _parse_and_validate(raw, "test-cid")
        assert isinstance(result, DecompositionOutput)
        assert len(result.analysis_tasks) == 2
        assert len(result.hypotheses) == 2
        assert result.recommended_agents == ["investigator", "infra", "verifier"]

    def test_strips_markdown_fences(self) -> None:
        """LLM output wrapped in ```json ... ``` → parsed correctly."""
        raw = f"```json\n{json.dumps(VALID_DECOMPOSITION)}\n```"
        result = _parse_and_validate(raw, "test-cid")
        assert result.analysis_tasks[0].startswith("Retrieve")

    def test_invalid_json_raises_value_error(self) -> None:
        """Non-JSON output → ValueError."""
        with pytest.raises(ValueError, match="not valid JSON"):
            _parse_and_validate("This is not JSON at all.", "test-cid")

    def test_missing_required_field_raises_value_error(self) -> None:
        """JSON missing 'hypotheses' key → ValueError (schema validation)."""
        partial = {
            "analysis_tasks": ["Investigate logs"],
            "required_evidence": ["logs"],
            "recommended_agents": ["investigator"],
            # hypotheses is missing
        }
        with pytest.raises(ValueError, match="schema validation"):
            _parse_and_validate(json.dumps(partial), "test-cid")

    def test_empty_analysis_tasks_raises_value_error(self) -> None:
        """Empty analysis_tasks list → ValueError (min_length=1)."""
        invalid = {**VALID_DECOMPOSITION, "analysis_tasks": []}
        with pytest.raises(ValueError, match="schema validation"):
            _parse_and_validate(json.dumps(invalid), "test-cid")

    def test_extra_fields_are_ignored(self) -> None:
        """Extra fields in LLM output don't break parsing."""
        with_extra = {**VALID_DECOMPOSITION, "unknown_field": "ignored"}
        result = _parse_and_validate(json.dumps(with_extra), "test-cid")
        assert result.analysis_tasks[0].startswith("Retrieve")

    def test_whitespace_padded_json_parses(self) -> None:
        """JSON with leading/trailing whitespace → parsed correctly."""
        raw = f"  \n  {json.dumps(VALID_DECOMPOSITION)}  \n  "
        result = _parse_and_validate(raw, "test-cid")
        assert len(result.recommended_agents) == 3


# ===========================================================================
# 2. Delegation plan tests
# ===========================================================================


class TestDelegationPlan:
    """Tests for _build_delegation_plan — constructs AgentTask list."""

    def test_investigator_gets_correct_task_type(self) -> None:
        """First recommended_agent 'investigator' → task_type='investigate'."""
        decomp = DecompositionOutput(**VALID_DECOMPOSITION)
        plan = _build_delegation_plan(decomp, SAMPLE_INCIDENT)
        investigator_tasks = [t for t in plan if t.agent == MessageRole.INVESTIGATOR]
        assert len(investigator_tasks) == 1
        assert investigator_tasks[0].task_type == "investigate"

    def test_infra_gets_remediate_task_type(self) -> None:
        """'infra' in recommended_agents → task_type='remediate'."""
        decomp = DecompositionOutput(**VALID_DECOMPOSITION)
        plan = _build_delegation_plan(decomp, SAMPLE_INCIDENT)
        infra_tasks = [t for t in plan if t.agent == MessageRole.INFRA]
        assert len(infra_tasks) == 1
        assert infra_tasks[0].task_type == "remediate"

    def test_priority_is_ordered(self) -> None:
        """Priority must start at 1 and increment per agent."""
        decomp = DecompositionOutput(**VALID_DECOMPOSITION)
        plan = _build_delegation_plan(decomp, SAMPLE_INCIDENT)
        priorities = [t.priority for t in plan]
        assert priorities == list(range(1, len(plan) + 1))

    def test_investigator_params_include_services(self) -> None:
        """Investigator task params must include services from incident."""
        decomp = DecompositionOutput(**VALID_DECOMPOSITION)
        plan = _build_delegation_plan(decomp, SAMPLE_INCIDENT)
        inv_task = next(t for t in plan if t.agent == MessageRole.INVESTIGATOR)
        assert "payment-service" in inv_task.params["services"]

    def test_unknown_agent_name_is_skipped(self) -> None:
        """Unknown agent name in recommended_agents → skipped silently."""
        decomp_data = {**VALID_DECOMPOSITION, "recommended_agents": ["unknown-bot", "investigator"]}
        decomp = DecompositionOutput(**decomp_data)
        plan = _build_delegation_plan(decomp, SAMPLE_INCIDENT)
        roles = [t.agent for t in plan]
        assert MessageRole.INVESTIGATOR in roles
        assert len(plan) == 1  # only investigator, unknown-bot skipped

    def test_user_prompt_contains_incident_fields(self) -> None:
        """_build_user_prompt must include key incident fields."""
        prompt = _build_user_prompt(SAMPLE_INCIDENT)
        assert "INC-2024-001" in prompt
        assert "SEV-2" in prompt
        assert "payment-service" in prompt
        assert "production" in prompt


# ===========================================================================
# 3. Integration: full agent handle()
# ===========================================================================


class TestPlannerIntegration:
    """End-to-end tests using MockLLMClient — no real LLM calls."""

    @pytest.mark.asyncio
    async def test_handle_returns_task_result_message(self) -> None:
        """handle() must return an A2AMessage with msg_type=TASK_RESULT."""
        # The planner user prompt always contains "incident" ("INCIDENT REPORT:"),
        # so MockLLMClient matches on that keyword and returns our valid JSON.
        llm = MockLLMClient(responses={"incident": json.dumps(VALID_DECOMPOSITION)})
        planner = PlannerAgent(
            llm_client=llm,
            tool_server=MagicMock(validate_params=MagicMock(return_value=(True, ""))),
            tracer=_make_mock_tracer(),
        )
        msg = _make_task_assign()
        reply = await planner.handle(msg)
        assert reply.msg_type == MessageType.TASK_RESULT

    @pytest.mark.asyncio
    async def test_handle_preserves_correlation_id(self) -> None:
        """Reply must carry the same correlation_id as the original message."""
        llm = MockLLMClient(responses={"incident": json.dumps(VALID_DECOMPOSITION)})
        planner = PlannerAgent(
            llm_client=llm,
            tool_server=MagicMock(validate_params=MagicMock(return_value=(True, ""))),
            tracer=_make_mock_tracer(),
        )
        msg = _make_task_assign()
        reply = await planner.handle(msg)
        assert reply.correlation_id == "test-corr-001"

    @pytest.mark.asyncio
    async def test_handle_reply_from_agent_is_planner(self) -> None:
        """Reply must come from MessageRole.PLANNER."""
        llm = MockLLMClient(responses={"incident": json.dumps(VALID_DECOMPOSITION)})
        planner = PlannerAgent(
            llm_client=llm,
            tool_server=MagicMock(validate_params=MagicMock(return_value=(True, ""))),
            tracer=_make_mock_tracer(),
        )
        msg = _make_task_assign()
        reply = await planner.handle(msg)
        assert reply.from_agent == MessageRole.PLANNER

    @pytest.mark.asyncio
    async def test_handle_payload_contains_decomposition_and_plan(self) -> None:
        """Payload must have both 'decomposition' and 'delegation_plan' keys."""
        llm = MockLLMClient(responses={"incident": json.dumps(VALID_DECOMPOSITION)})
        planner = PlannerAgent(
            llm_client=llm,
            tool_server=MagicMock(validate_params=MagicMock(return_value=(True, ""))),
            tracer=_make_mock_tracer(),
        )
        msg = _make_task_assign()
        reply = await planner.handle(msg)
        assert "decomposition" in reply.payload
        assert "delegation_plan" in reply.payload
        assert len(reply.payload["delegation_plan"]) >= 1

    @pytest.mark.asyncio
    async def test_handle_emits_trace_event(self) -> None:
        """handle() must call tracer.emit at least once."""
        llm = MockLLMClient(responses={"incident": json.dumps(VALID_DECOMPOSITION)})
        tracer = _make_mock_tracer()
        planner = PlannerAgent(
            llm_client=llm,
            tool_server=MagicMock(validate_params=MagicMock(return_value=(True, ""))),
            tracer=tracer,
        )
        msg = _make_task_assign()
        await planner.handle(msg)
        assert tracer.emit.call_count >= 1
