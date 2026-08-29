"""
tests/unit/test_base_agent.py

Unit tests for the A2A message schema and BaseAgent infrastructure.

Tests:
  1. A2AMessage serialisation / deserialisation round-trip
  2. correlation_id is preserved by _build_reply
  3. _call_llm retry logic: fail 2x, succeed on 3rd attempt
  4. _call_llm raises RuntimeError after MAX_LLM_RETRIES failures
  5. Evidence model validation (confidence clamped to [0, 1])
  6. MockLLMClient keyword matching and canned response selection

These tests use MockLLMClient — NO real API key is required.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from src.agents.base_agent import (
    A2AMessage,
    BaseAgent,
    Evidence,
    MessageRole,
    MessageType,
    TraceEvent,
)
from src.llm_client import (
    CANNED_RESPONSES,
    LLMResponse,
    MockLLMClient,
)

# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


class _NoOpTracer:
    """A tracer that does nothing — satisfies TracerProtocol for testing."""

    async def emit(self, event: TraceEvent) -> None:
        """Discard the event silently."""


class _ConcreteAgent(BaseAgent):
    """Minimal concrete implementation of BaseAgent for testing purposes.

    We cannot instantiate BaseAgent directly (it's abstract), so this stub
    provides a do-nothing handle() method that lets us exercise the
    inherited helper methods (_call_llm, _build_reply, _emit_trace).
    """

    async def handle(self, message: A2AMessage) -> A2AMessage:
        """Echo the message back as a STATUS_UPDATE."""
        return self._build_reply(
            original=message,
            msg_type=MessageType.STATUS_UPDATE,
            payload={"echo": "ok"},
        )


def _make_agent(llm_client: Any = None) -> _ConcreteAgent:
    """Factory: create a _ConcreteAgent wired to a MockLLMClient."""
    if llm_client is None:
        llm_client = MockLLMClient()
    return _ConcreteAgent(
        agent_role=MessageRole.PLANNER,
        llm_client=llm_client,
        tool_server=None,
        tracer=_NoOpTracer(),
    )


def _make_message(
    msg_type: MessageType = MessageType.TASK_ASSIGN,
    correlation_id: str = "corr-test-001",
) -> A2AMessage:
    """Factory: create a minimal A2AMessage for testing."""
    return A2AMessage(
        from_agent=MessageRole.ORCHESTRATOR,
        to_agent=MessageRole.PLANNER,
        msg_type=msg_type,
        correlation_id=correlation_id,
        payload={"incident_id": "INC-2024-001"},
    )


# ---------------------------------------------------------------------------
# 1. A2AMessage serialisation / deserialisation round-trip
# ---------------------------------------------------------------------------


class TestA2AMessageRoundTrip:
    """Verify that A2AMessage survives JSON serialisation and deserialisation intact."""

    def test_basic_round_trip(self) -> None:
        """Model → JSON string → Model should be identical."""
        original = _make_message()
        json_str = original.model_dump_json()
        restored = A2AMessage.model_validate_json(json_str)

        assert restored.msg_id == original.msg_id
        assert restored.from_agent == original.from_agent
        assert restored.to_agent == original.to_agent
        assert restored.msg_type == original.msg_type
        assert restored.correlation_id == original.correlation_id
        assert restored.payload == original.payload

    def test_timestamp_round_trip(self) -> None:
        """Timestamps must survive serialisation as UTC ISO-8601 strings."""
        original = _make_message()
        json_dict = original.model_dump(mode="json")
        restored = A2AMessage.model_validate(json_dict)

        # Both should be timezone-aware UTC datetimes
        assert restored.timestamp.tzinfo is not None
        assert abs((restored.timestamp - original.timestamp).total_seconds()) < 1

    def test_nested_payload_round_trip(self) -> None:
        """Complex nested payload dict must survive the round-trip unchanged."""
        msg = A2AMessage(
            from_agent=MessageRole.INVESTIGATOR,
            to_agent=MessageRole.ORCHESTRATOR,
            msg_type=MessageType.EVIDENCE_REPORT,
            correlation_id="corr-nested-001",
            payload={
                "evidence": [
                    {"source": "logs/payment-service.log", "confidence": 0.92},
                    {"source": "metrics/db-proxy.json", "confidence": 0.88},
                ],
                "root_cause": "DB pool exhaustion",
                "depth": {"level": 3, "nested": True},
            },
        )
        json_str = msg.model_dump_json()
        restored = A2AMessage.model_validate_json(json_str)

        assert restored.payload["root_cause"] == "DB pool exhaustion"
        assert restored.payload["depth"]["level"] == 3
        assert len(restored.payload["evidence"]) == 2

    def test_all_message_types_are_valid_enum_values(self) -> None:
        """Every MessageType value should be a valid str enum member."""
        for msg_type in MessageType:
            msg = _make_message(msg_type=msg_type)
            json_str = msg.model_dump_json()
            restored = A2AMessage.model_validate_json(json_str)
            assert restored.msg_type == msg_type

    def test_msg_id_is_unique_per_instance(self) -> None:
        """Each A2AMessage must get a distinct UUID4 msg_id."""
        m1 = _make_message()
        m2 = _make_message()
        assert m1.msg_id != m2.msg_id


# ---------------------------------------------------------------------------
# 2. correlation_id preserved in _build_reply
# ---------------------------------------------------------------------------


class TestBuildReply:
    """Verify that _build_reply correctly carries forward the correlation_id."""

    @pytest.mark.asyncio
    async def test_correlation_id_preserved(self) -> None:
        """The reply's correlation_id must match the original message's."""
        agent = _make_agent()
        original = _make_message(correlation_id="corr-important-xyz")
        reply = await agent.handle(original)

        assert reply.correlation_id == "corr-important-xyz"

    @pytest.mark.asyncio
    async def test_reply_from_agent_is_self(self) -> None:
        """The reply's from_agent must be the agent's own role."""
        agent = _make_agent()
        original = _make_message()
        reply = await agent.handle(original)

        assert reply.from_agent == MessageRole.PLANNER

    @pytest.mark.asyncio
    async def test_reply_to_agent_is_orchestrator(self) -> None:
        """Agents must always address replies to ORCHESTRATOR, never to other agents."""
        agent = _make_agent()
        original = _make_message()
        reply = await agent.handle(original)

        assert reply.to_agent == MessageRole.ORCHESTRATOR

    @pytest.mark.asyncio
    async def test_metadata_contains_in_reply_to(self) -> None:
        """Reply metadata must contain 'in_reply_to' set to the original msg_id."""
        agent = _make_agent()
        original = _make_message()
        reply = await agent.handle(original)

        assert "in_reply_to" in reply.metadata
        assert reply.metadata["in_reply_to"] == original.msg_id

    @pytest.mark.asyncio
    async def test_metadata_contains_agent_version(self) -> None:
        """Reply metadata must contain 'agent_version' from the VERSION dict."""
        agent = _make_agent()
        original = _make_message()
        reply = await agent.handle(original)

        assert "agent_version" in reply.metadata
        # Phase 2 sets version to "1.0.0"
        assert reply.metadata["agent_version"] == "1.0.0"


# ---------------------------------------------------------------------------
# 3. _call_llm retry logic
# ---------------------------------------------------------------------------


class TestCallLLMRetry:
    """Verify that _call_llm retries on failure and succeeds on the Nth attempt."""

    @pytest.mark.asyncio
    async def test_succeeds_on_third_attempt(self) -> None:
        """_call_llm must retry up to 3x and return content if any attempt succeeds."""
        # Fail on attempts 1 and 2, succeed on attempt 3
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                RuntimeError("Groq 503 — rate limited"),
                RuntimeError("Groq 503 — service unavailable"),
                LLMResponse(
                    content='{"result": "success on attempt 3"}',
                    model="llama-3.3-70b-versatile",
                    input_tokens=50,
                    output_tokens=10,
                    latency_ms=420.0,
                ),
            ]
        )

        agent = _make_agent(llm_client=mock_client)

        # Patch asyncio.sleep to avoid actual delays in tests
        with patch("src.agents.base_agent.asyncio.sleep", new_callable=AsyncMock):
            result = await agent._call_llm(
                system_prompt="You are helpful.",
                user_prompt="Plan the remediation.",
                correlation_id="corr-retry-test",
            )

        assert result == '{"result": "success on attempt 3"}'
        assert mock_client.complete.call_count == 3

    @pytest.mark.asyncio
    async def test_raises_after_max_retries_exhausted(self) -> None:
        """_call_llm must raise RuntimeError after all MAX_LLM_RETRIES fail."""
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(side_effect=RuntimeError("Groq unavailable"))

        agent = _make_agent(llm_client=mock_client)

        with patch("src.agents.base_agent.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(RuntimeError, match="LLM call failed after 3 attempts"):
                await agent._call_llm(
                    system_prompt="System.",
                    user_prompt="User.",
                    correlation_id="corr-exhaust-test",
                )

        assert mock_client.complete.call_count == 3

    @pytest.mark.asyncio
    async def test_raises_on_empty_content(self) -> None:
        """_call_llm must treat an empty string response as a failure and retry."""
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                # Attempt 1: empty content
                LLMResponse(
                    content="",
                    model="llama-3.3-70b-versatile",
                    input_tokens=10,
                    output_tokens=0,
                    latency_ms=100.0,
                ),
                # Attempt 2: whitespace only (also empty)
                LLMResponse(
                    content="   ",
                    model="llama-3.3-70b-versatile",
                    input_tokens=10,
                    output_tokens=0,
                    latency_ms=100.0,
                ),
                # Attempt 3: valid content
                LLMResponse(
                    content='{"ok": true}',
                    model="llama-3.3-70b-versatile",
                    input_tokens=10,
                    output_tokens=5,
                    latency_ms=200.0,
                ),
            ]
        )

        agent = _make_agent(llm_client=mock_client)

        with patch("src.agents.base_agent.asyncio.sleep", new_callable=AsyncMock):
            result = await agent._call_llm(
                system_prompt="System.",
                user_prompt="User.",
                correlation_id="corr-empty-test",
            )

        assert result == '{"ok": true}'
        assert mock_client.complete.call_count == 3

    @pytest.mark.asyncio
    async def test_succeeds_on_first_attempt(self) -> None:
        """_call_llm must NOT sleep or retry when the first attempt succeeds."""
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            return_value=LLMResponse(
                content='{"immediate": true}',
                model="llama-3.3-70b-versatile",
                input_tokens=20,
                output_tokens=5,
                latency_ms=350.0,
            )
        )

        agent = _make_agent(llm_client=mock_client)

        with patch("src.agents.base_agent.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            result = await agent._call_llm(
                system_prompt="System.",
                user_prompt="User.",
                correlation_id="corr-first-ok",
            )

        assert result == '{"immediate": true}'
        assert mock_client.complete.call_count == 1
        mock_sleep.assert_not_called()


# ---------------------------------------------------------------------------
# 4. Evidence model validation
# ---------------------------------------------------------------------------


class TestEvidenceModel:
    """Verify Evidence model constraints."""

    def test_confidence_bounds(self) -> None:
        """confidence must be clamped to [0.0, 1.0]."""
        e = Evidence(
            source="logs/test.log",
            content="some log line",
            confidence=0.75,
        )
        assert e.confidence == 0.75

    def test_confidence_rejects_out_of_range(self) -> None:
        """confidence > 1.0 must raise ValidationError."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            Evidence(source="test", content="test", confidence=1.5)

        with pytest.raises(ValidationError):
            Evidence(source="test", content="test", confidence=-0.1)

    def test_retrieved_at_defaults_to_utc_now(self) -> None:
        """retrieved_at must default to a UTC-aware datetime."""
        e = Evidence(source="test", content="test", confidence=0.5)
        assert e.retrieved_at.tzinfo is not None

    def test_citations_default_to_empty_list(self) -> None:
        """citations must default to []."""
        e = Evidence(source="test", content="test", confidence=0.5)
        assert e.citations == []


# ---------------------------------------------------------------------------
# 5. MockLLMClient keyword matching
# ---------------------------------------------------------------------------


class TestMockLLMClient:
    """Verify MockLLMClient correctly selects canned responses by keyword."""

    @pytest.mark.asyncio
    async def test_matches_plan_keyword(self) -> None:
        """User prompt containing 'plan' should return the plan canned response."""
        client = MockLLMClient(responses=CANNED_RESPONSES)
        response = await client.complete(
            system="You are a planner.",
            user="Please plan the incident investigation.",
        )
        assert "investigate" in response.content
        assert response.model == "mock-llm-v1"

    @pytest.mark.asyncio
    async def test_matches_investigate_keyword(self) -> None:
        """User prompt containing 'investigate' should return investigation response."""
        client = MockLLMClient(responses=CANNED_RESPONSES)
        response = await client.complete(
            system="You are an investigator.",
            user="Investigate the root cause of the payment-service errors.",
        )
        assert "root_cause" in response.content

    @pytest.mark.asyncio
    async def test_falls_back_to_default(self) -> None:
        """Unrecognised prompt should fall back to 'default' canned response."""
        client = MockLLMClient(responses=CANNED_RESPONSES)
        response = await client.complete(
            system="System.",
            user="This is a completely unrelated prompt about weather.",
        )
        assert "status" in response.content

    @pytest.mark.asyncio
    async def test_latency_is_zero(self) -> None:
        """MockLLMClient should always return latency_ms == 0.0 for fast CI."""
        client = MockLLMClient()
        response = await client.complete(system="", user="plan something")
        assert response.latency_ms == 0.0

    @pytest.mark.asyncio
    async def test_token_counts_are_positive(self) -> None:
        """Token counts must be positive even for mock responses."""
        client = MockLLMClient()
        response = await client.complete(
            system="You are helpful.",
            user="plan the incident remediation",
        )
        assert response.input_tokens > 0
        assert response.output_tokens > 0

    @pytest.mark.asyncio
    async def test_custom_responses_override_defaults(self) -> None:
        """Custom responses dict should take precedence over CANNED_RESPONSES."""
        custom = {"my_keyword": '{"custom": true}', "default": '{"fallback": true}'}
        client = MockLLMClient(responses=custom)
        response = await client.complete(
            system="",
            user="This prompt contains my_keyword somewhere.",
        )
        assert response.content == '{"custom": true}'
