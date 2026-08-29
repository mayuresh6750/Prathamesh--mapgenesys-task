"""
src/agents/base_agent.py

Defines the A2A (Agent-to-Agent) message schema and the abstract BaseAgent class
that all 4 agents (Planner, Investigator, Infra, Verifier) inherit from.

Architecture rules enforced here:
  - Agents communicate ONLY via typed A2AMessage Pydantic objects.
  - No agent passes raw strings to another agent.
  - LLM output from one agent is NEVER directly used to control workflow state.
  - Every agent step emits a structured TraceEvent via the injected tracer.
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import structlog
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from src.llm_client import BaseLLMClient

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_LLM_RETRIES: int = 3
RETRY_BASE_DELAY_SEC: float = 1.0  # Exponential backoff: 1s, 2s, 4s


# ---------------------------------------------------------------------------
# Enums — agent identity and message classification
# ---------------------------------------------------------------------------


class MessageRole(str, Enum):
    """Identifies which agent sent or should receive a message."""

    PLANNER = "planner"
    INVESTIGATOR = "investigator"
    INFRA = "infra"
    VERIFIER = "verifier"
    ORCHESTRATOR = "orchestrator"


class MessageType(str, Enum):
    """Classifies the semantic intent of an A2AMessage.

    The receiving agent uses this to dispatch the payload to the correct handler.
    """

    TASK_ASSIGN = "task_assign"  # Orchestrator → any agent: start a task
    TASK_RESULT = "task_result"  # Agent → orchestrator: task complete
    EVIDENCE_REPORT = "evidence_report"  # Investigator → Planner/Orchestrator
    ACTION_PROPOSAL = "action_proposal"  # Planner/Infra → Verifier
    SAFETY_VERDICT = "safety_verdict"  # Verifier → Orchestrator
    STATUS_UPDATE = "status_update"  # Any agent → Orchestrator: heartbeat/progress
    ERROR = "error"  # Any agent: unrecoverable failure


# ---------------------------------------------------------------------------
# Pydantic models — message payload components
# ---------------------------------------------------------------------------


class Evidence(BaseModel):
    """A single piece of evidence retrieved during investigation.

    Evidence objects are collected by the Investigator agent and bundled
    into an EVIDENCE_REPORT message payload.
    """

    source: str = Field(
        description="Origin of this evidence: e.g. 'data/logs/payment-service.log', "
        "'data/metrics/db-proxy.json', 'data/runbooks/db-connection-pool-reset.md'",
    )
    content: str = Field(
        description="The actual extracted text or data from the source.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Retrieval confidence score (0–1). BM25/embedding similarity score "
        "or 1.0 if directly fetched by exact ID.",
    )
    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC timestamp when this evidence was retrieved.",
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Optional list of additional source references (e.g. line numbers, "
        "metric keys) that support this evidence item.",
    )


class A2AMessage(BaseModel):
    """The canonical inter-agent message envelope.

    All agent-to-agent communication MUST use this type. No raw strings.
    The payload field carries message-type-specific data; its schema is
    validated downstream by each agent's handler based on msg_type.
    """

    msg_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique message identifier (UUID4). Generated automatically.",
    )
    from_agent: MessageRole = Field(
        description="Role of the agent that produced this message.",
    )
    to_agent: MessageRole = Field(
        description="Role of the agent this message is addressed to.",
    )
    msg_type: MessageType = Field(
        description="Semantic type of this message; drives receiver-side dispatch.",
    )
    correlation_id: str = Field(
        description="Links all messages belonging to the same logical request/workflow run. "
        "Set once by the orchestrator and carried forward by every reply.",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC timestamp when this message was created.",
    )
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Message-type-specific data. Schema is enforced by the receiving "
        "agent's handler, not at the envelope level.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Trace context and observability data: token counts, latency_ms, "
        "model name, run_id, step index, etc.",
    )


# ---------------------------------------------------------------------------
# TraceEvent — the 4-level observability model
# ---------------------------------------------------------------------------


class TraceLevel(str, Enum):
    """The 4-level trace hierarchy: Workflow → Agent → Step → ToolCall."""

    WORKFLOW = "workflow"
    AGENT = "agent"
    STEP = "step"
    TOOL_CALL = "tool_call"


class TraceEvent(BaseModel):
    """Structured trace event emitted by every agent step.

    Events are appended to traces/<run_id>/trace.jsonl (append-only JSONL).
    Sensitive fields (api_key, secret, password, token) MUST be redacted
    before the event is written to disk — enforced by the Tracer implementation.
    """

    event_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique ID for this trace event.",
    )
    run_id: str = Field(
        description="The workflow run identifier; maps to the traces/<run_id>/ directory.",
    )
    correlation_id: str = Field(
        description="Links this event to the A2AMessage chain that produced it.",
    )
    level: TraceLevel = Field(
        description="Hierarchy level: WORKFLOW > AGENT > STEP > TOOL_CALL.",
    )
    agent: str = Field(
        description="Name of the emitting agent (e.g. 'planner', 'investigator').",
    )
    event_type: str = Field(
        description="Short dot-delimited event name: e.g. 'llm.call.start', "
        "'tool.execute.complete', 'agent.handle.error'.",
    )
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary structured data for this event. Sensitive fields are "
        "redacted by the Tracer before writing.",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC timestamp when this event occurred.",
    )
    duration_ms: float | None = Field(
        default=None,
        description="Duration of the operation this event describes, in milliseconds.",
    )


# ---------------------------------------------------------------------------
# Tracer Protocol — dependency-injected into BaseAgent
# ---------------------------------------------------------------------------


@runtime_checkable
class TracerProtocol(Protocol):
    """Interface that any Tracer implementation must satisfy.

    Defined as a Protocol so BaseAgent doesn't import the concrete Tracer
    (which lives in a later phase). This keeps the dependency graph clean.
    """

    async def emit(self, event: TraceEvent) -> None:
        """Write a TraceEvent to the append-only JSONL trace file."""
        ...


# ---------------------------------------------------------------------------
# BaseAgent — abstract base class for all 4 agents
# ---------------------------------------------------------------------------


class BaseAgent(ABC):
    """Abstract base class that all 4 agents (Planner, Investigator, Infra, Verifier) inherit.

    Provides:
      - Structured LLM calls with 3x exponential-backoff retry
      - Automatic trace emission on every step
      - Typed reply construction that preserves correlation_id
      - Agent version lookup from the agents package VERSION dict

    Dependency injection pattern: llm_client, tool_server, and tracer are
    injected at construction time. This makes the agents trivially testable
    (swap in MockLLMClient and assert on emitted traces).
    """

    def __init__(
        self,
        agent_role: MessageRole,
        llm_client: BaseLLMClient,
        tool_server: Any,  # ToolServer — defined in a later phase
        tracer: TracerProtocol,
    ) -> None:
        """Initialise the agent with its role and injected dependencies.

        Args:
            agent_role:  The enum role for this agent (e.g. MessageRole.PLANNER).
            llm_client:  Concrete LLM client (GroqLLMClient, MockLLMClient, etc.).
            tool_server: ToolServer instance (injected; not yet implemented in Phase 2).
            tracer:      Tracer that writes TraceEvents to disk.
        """
        self.agent_role = agent_role
        self.llm_client = llm_client
        self.tool_server = tool_server
        self.tracer = tracer
        self._log = structlog.get_logger(self.__class__.__name__).bind(
            agent=agent_role.value,
        )

    # ------------------------------------------------------------------
    # Abstract interface — each concrete agent must implement this
    # ------------------------------------------------------------------

    @abstractmethod
    async def handle(self, message: A2AMessage) -> A2AMessage:
        """Process an incoming A2AMessage and return a typed reply.

        Args:
            message: The incoming A2AMessage from the orchestrator.

        Returns:
            A new A2AMessage addressed to the orchestrator (or next agent).
        """
        ...

    # ------------------------------------------------------------------
    # LLM call wrapper — retry + trace emission
    # ------------------------------------------------------------------

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1_000,
        correlation_id: str = "",
    ) -> str:
        """Call the LLM with automatic retry (3x, exponential backoff).

        Records token usage and latency in the trace. Raises RuntimeError
        after all retries are exhausted.

        Args:
            system_prompt:   The system instruction for the LLM.
            user_prompt:     The user/task-specific input.
            max_tokens:      Maximum tokens to generate.
            correlation_id:  Carried into the trace event for correlation.

        Returns:
            The non-empty string content from the LLM response.

        Raises:
            RuntimeError: If all retry attempts fail.
        """
        last_error: Exception | None = None

        for attempt in range(1, MAX_LLM_RETRIES + 1):
            delay = RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))  # 1s, 2s, 4s

            await self._emit_trace(
                event_type="llm.call.start",
                data={
                    "attempt": attempt,
                    "max_tokens": max_tokens,
                    "system_prompt_chars": len(system_prompt),
                    "user_prompt_chars": len(user_prompt),
                },
                correlation_id=correlation_id,
            )

            import time

            t0 = time.monotonic()
            try:
                response = await self.llm_client.complete(
                    system=system_prompt,
                    user=user_prompt,
                    max_tokens=max_tokens,
                )
                latency_ms = (time.monotonic() - t0) * 1_000

                if not response.content or not response.content.strip():
                    raise ValueError("LLM returned empty content")

                await self._emit_trace(
                    event_type="llm.call.complete",
                    data={
                        "attempt": attempt,
                        "model": response.model,
                        "input_tokens": response.input_tokens,
                        "output_tokens": response.output_tokens,
                        "latency_ms": round(latency_ms, 2),
                    },
                    correlation_id=correlation_id,
                )

                self._log.info(
                    "llm_call_complete",
                    attempt=attempt,
                    model=response.model,
                    output_tokens=response.output_tokens,
                    latency_ms=round(latency_ms, 2),
                )
                return response.content

            except Exception as exc:
                last_error = exc
                self._log.warning(
                    "llm_call_failed",
                    attempt=attempt,
                    max_retries=MAX_LLM_RETRIES,
                    error=str(exc),
                    retry_delay_sec=delay if attempt < MAX_LLM_RETRIES else None,
                )
                await self._emit_trace(
                    event_type="llm.call.error",
                    data={"attempt": attempt, "error": str(exc)},
                    correlation_id=correlation_id,
                )

                if attempt < MAX_LLM_RETRIES:
                    await asyncio.sleep(20.0)

        raise RuntimeError(
            f"LLM call failed after {MAX_LLM_RETRIES} attempts. Last error: {last_error}"
        )

    # ------------------------------------------------------------------
    # Trace emission helper
    # ------------------------------------------------------------------

    async def _emit_trace(
        self,
        event_type: str,
        data: dict[str, Any],
        correlation_id: str = "",
        duration_ms: float | None = None,
    ) -> None:
        """Construct and emit a TraceEvent via the injected tracer.

        Failures in trace emission are logged but never propagated —
        observability must not break the main workflow.

        Args:
            event_type:     Short dot-delimited name: e.g. 'llm.call.start'.
            data:           Arbitrary structured payload for this event.
            correlation_id: Message chain correlation ID.
            duration_ms:    Optional duration of the operation being traced.
        """
        try:
            event = TraceEvent(
                run_id=data.get("run_id", "unknown"),
                correlation_id=correlation_id,
                level=TraceLevel.AGENT,
                agent=self.agent_role.value,
                event_type=event_type,
                data=data,
                duration_ms=duration_ms,
            )
            await self.tracer.emit(event)
        except Exception as exc:
            # Trace failures must never kill the workflow
            self._log.warning("trace_emit_failed", error=str(exc), event_type=event_type)

    # ------------------------------------------------------------------
    # Structured step tracing — wraps trace_step() when available
    # ------------------------------------------------------------------

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _trace_step(self, step_name: str, inputs: dict | None = None):
        """Use tracer.trace_step() if available; otherwise yield a no-op context.

        This lets agents use the same ``async with self._trace_step(...)`` syntax
        regardless of whether a full Tracer or a MagicMock was injected.

        Args:
            step_name: Logical step name, e.g. 'decompose_incident'.
            inputs:    Optional dict of step inputs (will be redacted on emit).

        Yields:
            TraceContext (rich) or _NullTraceContext (mock/legacy tracer).
        """
        if hasattr(self.tracer, "trace_step"):
            async with self.tracer.trace_step(
                self.agent_role.value, step_name, inputs=inputs
            ) as ctx:
                yield ctx
        else:
            # Inject lazily to avoid circular import at module load time
            from src.observability.tracer import _NullTraceContext

            yield _NullTraceContext()

    # ------------------------------------------------------------------
    # Reply construction helper
    # ------------------------------------------------------------------

    def _build_reply(
        self,
        original: A2AMessage,
        msg_type: MessageType,
        payload: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> A2AMessage:
        """Build a typed reply to an A2AMessage, automatically carrying correlation_id.

        The reply is always addressed back to the ORCHESTRATOR regardless of
        the original sender — agents do NOT communicate directly with each other.

        Args:
            original:    The message being replied to.
            msg_type:    The semantic type of this reply.
            payload:     The reply payload dict.
            metadata:    Optional extra metadata (merged with defaults).

        Returns:
            A new A2AMessage ready to return from handle().
        """
        return A2AMessage(
            from_agent=self.agent_role,
            to_agent=MessageRole.ORCHESTRATOR,
            msg_type=msg_type,
            correlation_id=original.correlation_id,  # carry forward
            payload=payload,
            metadata={
                "in_reply_to": original.msg_id,
                "agent_version": self.agent_version,
                **(metadata or {}),
            },
        )

    # ------------------------------------------------------------------
    # Agent version property
    # ------------------------------------------------------------------

    @property
    def agent_version(self) -> str:
        """Return the version string for this agent from the package VERSION dict.

        Falls back to 'unknown' if the package VERSION dict is not populated.
        """
        from src.agents import VERSION

        return VERSION.get(self.agent_role.value, "unknown")
