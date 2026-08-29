"""
src/orchestrator/graph.py

LangGraph-powered orchestrator for the incident remediation workflow.

The workflow is modelled as a LangGraph StateGraph with 9 nodes (one per
workflow stage) connected by deterministic Python conditional edges.

Key invariants preserved from the original custom FSM:
  1. LLM output NEVER controls workflow transitions — only deterministic
     Python logic (verdicts, metric comparisons, explicit approval) does.
  2. State is persisted to disk after EVERY transition (traces/<run_id>/state.json).
  3. All A2A messages are appended to traces/<run_id>/messages.jsonl.
  4. Every agent call is wrapped with a 60-second timeout and up to 2 retries.
  5. The full WorkflowEvent history makes every run replayable from disk.

LangGraph additions over the previous custom FSM:
  - Workflow is declared as a typed StateGraph (visualisable via draw_mermaid())
  - HITL uses interrupt_before=["execute"] when autonomy_tier != "full-auto"
  - State flows through typed channels (GraphState TypedDict)
  - MemorySaver checkpointer provides in-process state checkpointing
"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import structlog
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from src.agents.base_agent import A2AMessage, MessageRole, MessageType
from src.config import settings
from src.orchestrator.states import WorkflowState
from src.orchestrator.transitions import can_transition, is_terminal
from src.tools.tool_server import ExecutionContext

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Orchestrator configuration constants
# ---------------------------------------------------------------------------
AGENT_TIMEOUT_SEC: float = 60.0  # asyncio.wait_for timeout per agent call
AGENT_MAX_RETRIES: int = 2  # retries after timeout/transient error
AGENT_RETRY_DELAY_SEC: float = (
    20.0  # backoff between retries (increased to 20s to handle rate limits)
)


# ---------------------------------------------------------------------------
# Pydantic models — kept identical to before for backward compatibility
# ---------------------------------------------------------------------------


class WorkflowEvent(BaseModel):
    """A single recorded state transition in the workflow history.

    Appended to the state after every node transition. Together they
    form the complete audit trail of the run.
    """

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    from_state: WorkflowState
    to_state: WorkflowState
    trigger: str = Field(description="Human-readable reason for the transition.")
    data: dict[str, Any] = Field(default_factory=dict)


class WorkflowResult(BaseModel):
    """Summary of a completed workflow run — returned from WorkflowRun.run()."""

    run_id: str
    incident_id: str
    final_state: WorkflowState
    total_duration_seconds: float
    actions_executed: int
    actions_approved: int
    actions_rolled_back: int
    resolution_summary: str
    trace_path: str  # absolute path to the traces/<run_id>/ directory


from typing import Annotated, Any, Literal, TypedDict

# ---------------------------------------------------------------------------
# LangGraph GraphState — the shared state channel passed between nodes
# ---------------------------------------------------------------------------


class GraphState(TypedDict, total=False):
    """Mutable dict-based state that flows through the LangGraph StateGraph.

    Fields are populated progressively as nodes execute.
    """
    run_id: str
    incident: dict[str, Any]
    correlation_id: str
    t0: str
    planner_reply: Any
    investigator_reply: Any
    infra_reply: Any
    verifier_reply: Any
    overall_approved: bool
    needs_human: bool
    human_approved: bool
    action_plan: list[dict]
    verdicts: list[dict]
    execution_results: list[dict]
    rollback_needed: bool
    rollback_succeeded: bool
    resolved: bool
    resolution_summary: str
    error: str | None
    remediation_retries: int
    verifier_feedback: str


# ---------------------------------------------------------------------------
# WorkflowRun — wraps the LangGraph StateGraph with the same public API
# ---------------------------------------------------------------------------


class WorkflowRun:
    """Drives one full execution of the incident remediation workflow.

    This class exposes the same public API as the original custom FSM:
        run = WorkflowRun(incident, agents, tool_server, tracer, config)
        result = await run.run()

    Internally it builds and invokes a LangGraph StateGraph whose nodes
    correspond 1:1 with the original stage sequence.

    Replay::
        await WorkflowRun.replay(run_id="<uuid>")
    """

    def __init__(
        self,
        incident: dict[str, Any],
        agents: dict[MessageRole, Any],  # BaseAgent subclasses
        tool_server: Any,  # ToolServer
        tracer: Any,  # TracerProtocol
        config: Any = None,  # Settings — defaults to singleton
    ) -> None:
        self.run_id: str = str(uuid.uuid4())
        self.incident: dict[str, Any] = incident
        self.agents: dict[MessageRole, Any] = agents
        self.tool_server = tool_server
        self.tracer = tracer
        self.config = config or settings

        # State machine — current state (kept in sync with graph execution)
        self.state: WorkflowState = WorkflowState.INITIALIZED
        self.history: list[WorkflowEvent] = []
        self.messages: list[A2AMessage] = []

        # Accumulated results
        self.action_plan: list[dict] = []
        self.verdicts: list[dict] = []
        self.execution_results: list[dict] = []

        # Paths
        self._trace_dir: Path = Path(self.config.trace_output_dir) / self.run_id

        self._log = logger.bind(run_id=self.run_id)

        # LangGraph checkpointer (in-memory; disk persistence via state.json)
        self._checkpointer = MemorySaver()

        # Build the compiled LangGraph
        self._graph = self._build_graph()

    # ------------------------------------------------------------------
    # LangGraph graph construction
    # ------------------------------------------------------------------

    def _build_graph(self):
        """Build and compile the LangGraph StateGraph.

        Nodes map 1:1 to the original sequential stages. Conditional edges
        implement the same deterministic routing as the original if/else logic.
        """
        builder = StateGraph(GraphState)

        # Add all nodes
        builder.add_node("receive_incident", self._node_receive_incident)
        builder.add_node("plan", self._node_plan)
        builder.add_node("investigate", self._node_investigate)
        builder.add_node("gather_evidence", self._node_gather_evidence)
        builder.add_node("plan_actions", self._node_plan_actions)
        builder.add_node("safety_check", self._node_safety_check)
        builder.add_node("await_human", self._node_await_human)
        builder.add_node("execute", self._node_execute)
        builder.add_node("validate_outcome", self._node_validate_outcome)
        builder.add_node("resolved", self._node_resolved)
        builder.add_node("failed", self._node_failed)
        builder.add_node("rolled_back", self._node_rolled_back)

        # Set entry point
        builder.set_entry_point("receive_incident")

        # Linear edges (deterministic, no branching)
        builder.add_edge("receive_incident", "plan")
        builder.add_edge("plan", "investigate")
        builder.add_edge("investigate", "gather_evidence")
        builder.add_edge("gather_evidence", "plan_actions")

        # Conditional edge: after safety check → execute / await_human / failed
        builder.add_conditional_edges(
            "safety_check",
            self._route_after_safety_check,
            {
                "execute": "execute",
                "await_human": "await_human",
                "failed": "failed",
                "plan_actions": "plan_actions",
            },
        )
        builder.add_edge("plan_actions", "safety_check")

        # After human approval: → execute or rolled_back
        builder.add_conditional_edges(
            "await_human",
            self._route_after_human_approval,
            {
                "execute": "execute",
                "rolled_back": "rolled_back",
            },
        )

        # After execution: → validate_outcome or rolled_back or failed
        builder.add_conditional_edges(
            "execute",
            self._route_after_execution,
            {
                "validate_outcome": "validate_outcome",
                "rolled_back": "rolled_back",
                "failed": "failed",
            },
        )

        # After outcome validation: → resolved or failed
        builder.add_conditional_edges(
            "validate_outcome",
            self._route_after_validation,
            {
                "resolved": "resolved",
                "failed": "failed",
            },
        )

        # Terminal nodes → END
        builder.add_edge("resolved", END)
        builder.add_edge("failed", END)
        builder.add_edge("rolled_back", END)

        # Compile with MemorySaver checkpointer for HITL support
        autonomy_tier = getattr(self.config, "autonomy_tier", "full-auto")
        interrupt_nodes = []
        if autonomy_tier != "full-auto":
            interrupt_nodes = ["await_human"]

        return builder.compile(
            checkpointer=self._checkpointer,
            interrupt_before=interrupt_nodes if interrupt_nodes else None,
        )

    # ------------------------------------------------------------------
    # Main entry point (same public API as original WorkflowRun)
    # ------------------------------------------------------------------

    async def run(self) -> WorkflowResult:
        """Execute the full incident remediation workflow via LangGraph.

        Returns:
            WorkflowResult with final state, counts, and trace path.
        """
        t0 = datetime.now(UTC)
        self._trace_dir.mkdir(parents=True, exist_ok=True)
        self._log.info("workflow_start", incident_id=self.incident.get("incident_id"))

        # Initial LangGraph state
        initial_state = GraphState(
            {
                "run_id": self.run_id,
                "incident": self.incident,
                "correlation_id": self.run_id,
                "t0": t0.isoformat(),
                # Agent replies (populated by nodes)
                "planner_reply": None,
                "investigator_reply": None,
                "infra_reply": None,
                "verifier_reply": None,
                # Derived from verifier reply
                "overall_approved": False,
                "needs_human": False,
                "human_approved": False,
                # Execution results
                "action_plan": [],
                "verdicts": [],
                "execution_results": [],
                "rollback_needed": False,
                "rollback_succeeded": False,
                # Final outcome
                "resolved": False,
                "resolution_summary": "",
                "error": None,
                "remediation_retries": 0,
                "verifier_feedback": "",
            }
        )

        # Thread config for LangGraph checkpointer
        thread_config = {"configurable": {"thread_id": self.run_id}}

        try:
            # Stream through the graph (collect all events)
            final_state = initial_state
            async for chunk in self._graph.astream(
                initial_state,
                config=thread_config,
                stream_mode="values",
            ):
                final_state = chunk

            # Sync accumulated results back onto self for result building
            self.action_plan = final_state.get("action_plan", [])
            self.verdicts = final_state.get("verdicts", [])
            self.execution_results = final_state.get("execution_results", [])

            return self._make_result(t0, final_state.get("resolution_summary", ""))

        except Exception as exc:
            self._log.error(
                "workflow_unhandled_exception",
                error=str(exc),
                state=self.state.value,
                exc_info=True,
            )
            if not is_terminal(self.state):
                try:
                    self._transition(
                        WorkflowState.FAILED,
                        trigger="unhandled_exception",
                        data={"error": str(exc)},
                    )
                except Exception:
                    pass
            t1 = datetime.now(UTC)
            return WorkflowResult(
                run_id=self.run_id,
                incident_id=str(self.incident.get("incident_id", "unknown")),
                final_state=self.state,
                total_duration_seconds=(t1 - t0).total_seconds(),
                actions_executed=len(self.execution_results),
                actions_approved=len([v for v in self.verdicts if v.get("approved")]),
                actions_rolled_back=0,
                resolution_summary=f"Workflow failed with unhandled exception: {exc}",
                trace_path=str(self._trace_dir.resolve()),
            )

    # ------------------------------------------------------------------
    # LangGraph Node functions
    # ------------------------------------------------------------------

    async def _node_receive_incident(self, state: GraphState) -> GraphState:
        """Stage 1: Validate and record incident receipt."""
        self._transition(
            WorkflowState.INCIDENT_RECEIVED,
            trigger="incident_submitted",
            data={"incident_id": state["incident"].get("incident_id")},
        )
        return state

    async def _node_plan(self, state: GraphState) -> GraphState:
        """Stage 2: Planner Agent decomposes the incident."""
        self._transition(WorkflowState.PLANNING, trigger="planning_started")

        msg = self._make_orchestrator_message(
            to_agent=MessageRole.PLANNER,
            msg_type=MessageType.TASK_ASSIGN,
            payload={"incident": state["incident"]},
            correlation_id=state["correlation_id"],
        )
        planner_reply = await self._call_agent(MessageRole.PLANNER, msg, stage="planning")
        self._record_message(planner_reply)
        return {**state, "planner_reply": planner_reply}

    async def _node_investigate(self, state: GraphState) -> GraphState:
        """Stage 3: Investigator Agent collects logs, metrics, RAG evidence."""
        self._transition(WorkflowState.INVESTIGATING, trigger="investigation_started")

        planner_reply: A2AMessage = state["planner_reply"]
        msg = self._make_orchestrator_message(
            to_agent=MessageRole.INVESTIGATOR,
            msg_type=MessageType.TASK_ASSIGN,
            payload={
                "incident": state["incident"],
                "task": _extract_primary_task(planner_reply),
                "services": state["incident"].get("affected_services", []),
                "timeframe_minutes": state["incident"].get("timeframe_minutes", 30),
            },
            correlation_id=state["correlation_id"],
        )
        investigator_reply = await self._call_agent(
            MessageRole.INVESTIGATOR, msg, stage="investigating"
        )
        self._record_message(investigator_reply)
        return {**state, "investigator_reply": investigator_reply}

    async def _node_gather_evidence(self, state: GraphState) -> GraphState:
        """Stage 4: Record that evidence has been gathered (explicit state)."""
        investigator_reply: A2AMessage = state["investigator_reply"]
        self._transition(
            WorkflowState.EVIDENCE_GATHERED,
            trigger="investigator_evidence_report_received",
            data={
                "confidence": investigator_reply.payload.get("findings", {}).get(
                    "confidence", 0
                ),
            },
        )
        return state

    async def _node_plan_actions(self, state: GraphState) -> GraphState:
        """Stage 5: Infra Agent proposes remediation actions."""
        self._transition(WorkflowState.ACTION_PLANNING, trigger="action_planning_started")

        investigator_reply: A2AMessage = state["investigator_reply"]
        payload = investigator_reply.payload.copy()
        payload["verifier_feedback"] = state.get("verifier_feedback", "")
        
        msg = self._make_orchestrator_message(
            to_agent=MessageRole.INFRA,
            msg_type=MessageType.EVIDENCE_REPORT,
            payload=payload,
            correlation_id=state["correlation_id"],
        )
        infra_reply = await self._call_agent(MessageRole.INFRA, msg, stage="action_planning")
        self._record_message(infra_reply)
        action_plan = infra_reply.payload.get("actions", [])
        self.action_plan = action_plan
        return {
            **state, 
            "infra_reply": infra_reply, 
            "action_plan": action_plan,
            "remediation_retries": state.get("remediation_retries", 0) + 1
        }

    async def _node_safety_check(self, state: GraphState) -> GraphState:
        """Stage 6: Verifier Agent checks policies and blast radius."""
        self._transition(WorkflowState.SAFETY_CHECKING, trigger="safety_check_started")

        infra_reply: A2AMessage = state["infra_reply"]
        msg = self._make_orchestrator_message(
            to_agent=MessageRole.VERIFIER,
            msg_type=MessageType.ACTION_PROPOSAL,
            payload=infra_reply.payload,
            correlation_id=state["correlation_id"],
        )
        verifier_reply = await self._call_agent(
            MessageRole.VERIFIER, msg, stage="safety_checking"
        )
        self._record_message(verifier_reply)

        verdicts = verifier_reply.payload.get("verdicts", [])
        overall_approved: bool = verifier_reply.payload.get("overall_approved", False)
        needs_human: bool = any(v.get("requires_human_approval") for v in verdicts)
        self.verdicts = verdicts
        
        # Build feedback string for replanning
        feedback = "\n".join([f"- {v.get('action_id')}: {v.get('feedback')}" for v in verdicts if not v.get('approved')])

        return {
            **state,
            "verifier_reply": verifier_reply,
            "verdicts": verdicts,
            "overall_approved": overall_approved,
            "needs_human": needs_human,
            "verifier_feedback": feedback,
        }

    async def _node_await_human(self, state: GraphState) -> GraphState:
        """Stage 7 (optional): Pause for human approval via CLI stdin.

        When autonomy_tier != 'full-auto' and blast radius is high, LangGraph
        interrupts before this node (interrupt_before=["await_human"]) and
        resumes only after the operator provides input.
        """
        self._transition(
            WorkflowState.AWAITING_APPROVAL,
            trigger="human_approval_required",
            data={"summary": state.get("verifier_reply", {})},
        )
        summary = state["verifier_reply"].payload.get("summary", "")
        verdicts = state.get("verdicts", [])
        approved = await self._prompt_human_approval(summary, verdicts)
        return {**state, "human_approved": approved}

    async def _node_execute(self, state: GraphState) -> GraphState:
        """Stage 8: Execute the approved actions via the ToolServer."""
        self._transition(WorkflowState.EXECUTING, trigger="execution_started")

        approved_actions = [
            a
            for a, v in zip(state["action_plan"], state["verdicts"])
            if v.get("approved")
        ]
        execution_results: list[dict] = []
        rollback_needed = False

        for action in sorted(approved_actions, key=lambda a: a.get("order", 999)):
            exec_result = await self._execute_action(action, state["correlation_id"])
            execution_results.append(exec_result)
            if not exec_result.get("success"):
                rollback_needed = True
                self._log.warning(
                    "action_execution_failed",
                    action_id=action.get("action_id"),
                    tool_name=action.get("tool_name"),
                )
                break  # stop on first failure; trigger rollback

        rollback_succeeded = False
        if rollback_needed:
            rollback_succeeded = await self._attempt_rollbacks(
                approved_actions, state["correlation_id"]
            )

        self.execution_results = execution_results

        return {
            **state,
            "execution_results": execution_results,
            "rollback_needed": rollback_needed,
            "rollback_succeeded": rollback_succeeded,
        }

    async def _node_validate_outcome(self, state: GraphState) -> GraphState:
        """Stage 9: Deterministic metric check — did the incident resolve?"""
        self._transition(
            WorkflowState.VALIDATING_OUTCOME, trigger="outcome_validation_started"
        )
        resolved = await self._validate_outcome(state["correlation_id"])
        return {**state, "resolved": resolved}

    async def _node_resolved(self, state: GraphState) -> GraphState:
        """Terminal: Incident resolved successfully."""
        approved_count = len([v for v in state.get("verdicts", []) if v.get("approved")])
        summary = f"Incident resolved after {approved_count} action(s)."
        self._transition(
            WorkflowState.RESOLVED,
            trigger="metrics_confirm_resolution",
            data={"resolution_summary": summary},
        )
        return {**state, "resolution_summary": summary}

    async def _node_failed(self, state: GraphState) -> GraphState:
        """Terminal: Workflow failed (rejected by policy or metrics didn't improve)."""
        if not is_terminal(self.state):
            self._transition(
                WorkflowState.FAILED,
                trigger=state.get("error") or "workflow_failed",
            )
        summary = state.get("resolution_summary", "Workflow ended in FAILED state.")
        return {**state, "resolution_summary": summary}

    async def _node_rolled_back(self, state: GraphState) -> GraphState:
        """Terminal: Execution failed; rollback was performed."""
        if not is_terminal(self.state):
            self._transition(
                WorkflowState.ROLLED_BACK,
                trigger="rollback_after_execution_failure",
            )
        return {**state, "resolution_summary": "Execution failed. Rollback attempted."}

    # ------------------------------------------------------------------
    # LangGraph conditional edge routing functions (deterministic Python)
    # ------------------------------------------------------------------

    def _route_after_safety_check(self, state: GraphState) -> Literal["execute", "await_human", "failed", "plan_actions"]:
        """Deterministic routing after the Verifier safety check.

        Never driven by LLM output — uses the boolean flags set by _node_safety_check.
        """
        if not state.get("overall_approved", False):
            if state.get("remediation_retries", 0) < 3:
                return "plan_actions"
            return "failed"
        autonomy_tier = getattr(self.config, "autonomy_tier", "full-auto")
        if state.get("needs_human", False) and autonomy_tier != "full-auto":
            return "await_human"
        return "execute"

    def _route_after_human_approval(self, state: GraphState) -> Literal["execute", "rolled_back"]:
        """Route based on the operator's explicit approval/rejection."""
        return "execute" if state.get("human_approved", False) else "rolled_back"

    def _route_after_execution(self, state: GraphState) -> Literal["validate_outcome", "rolled_back", "failed"]:
        """Route after execution based on success/failure/rollback outcome."""
        if not state.get("rollback_needed", False):
            return "validate_outcome"
        if state.get("rollback_succeeded", False):
            return "rolled_back"
        return "failed"

    def _route_after_validation(self, state: GraphState) -> Literal["resolved", "failed"]:
        """Route based on post-execution metric validation result."""
        return "resolved" if state.get("resolved", False) else "failed"

    # ------------------------------------------------------------------
    # State machine transition helper (disk persistence + logging)
    # ------------------------------------------------------------------

    def _transition(
        self,
        new_state: WorkflowState,
        trigger: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Validate and record a state transition.

        Steps:
          1. Validate the transition is legal (can_transition).
          2. Append a WorkflowEvent to self.history.
          3. Update self.state.
          4. Persist state snapshot to disk (state.json).
          5. Emit a structlog event.

        Args:
            new_state: The target WorkflowState.
            trigger:   Human-readable description of what triggered this transition.
            data:      Optional additional data stored in the WorkflowEvent.

        Raises:
            ValueError: If the transition is not allowed by VALID_TRANSITIONS.
        """
        if not can_transition(self.state, new_state):
            raise ValueError(
                f"Illegal state transition: {self.state.value!r} → {new_state.value!r}. "
                f"Trigger: {trigger!r}."
            )

        event = WorkflowEvent(
            from_state=self.state,
            to_state=new_state,
            trigger=trigger,
            data=data or {},
        )
        self.history.append(event)

        old_state = self.state
        self.state = new_state

        # Persist to disk after EVERY transition
        self._persist_state()

        # Emit WORKFLOW level trace event synchronously
        self._write_workflow_trace_sync(old_state, new_state, trigger)

        self._log.info(
            "state_transition",
            from_state=old_state.value,
            to_state=new_state.value,
            trigger=trigger,
        )

    def _write_workflow_trace_sync(
        self,
        from_state: WorkflowState,
        to_state: WorkflowState,
        trigger: str,
    ) -> None:
        """Append a WORKFLOW level event to trace.jsonl (synchronous)."""
        try:
            trace_file = self._trace_dir / "trace.jsonl"
            if not trace_file.parent.exists():
                return
            line = (
                json.dumps(
                    {
                        "event_id": str(uuid.uuid4()),
                        "trace_level": "workflow",
                        "run_id": self.run_id,
                        "agent_name": "orchestrator",
                        "step_name": f"transition.{to_state.value}",
                        "tool_name": None,
                        "timestamp": datetime.now(UTC).isoformat(),
                        "duration_ms": None,
                        "inputs": {"from_state": from_state.value, "trigger": trigger},
                        "outputs": {"to_state": to_state.value},
                        "decisions": [
                            f"State machine: {from_state.value} → {to_state.value} (trigger={trigger!r})"
                        ],
                        "rejected_alternatives": [],
                        "llm_tokens_used": None,
                        "estimated_cost_usd": None,
                        "error": None,
                        "metadata": {"trigger": trigger, "orchestrator": True},
                    },
                    default=str,
                )
                + "\n"
            )
            with open(trace_file, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass  # observability must NEVER kill the workflow

    # ------------------------------------------------------------------
    # Agent call wrapper (timeout + retry) — unchanged from original
    # ------------------------------------------------------------------

    async def _call_agent(
        self,
        role: MessageRole,
        message: A2AMessage,
        stage: str,
    ) -> A2AMessage:
        """Call an agent with timeout + retry."""
        agent = self.agents.get(role)
        if agent is None:
            raise RuntimeError(f"No agent registered for role: {role.value}")

        last_error: Exception | None = None

        for attempt in range(1, AGENT_MAX_RETRIES + 2):  # +2: 1 initial + 2 retries
            try:
                self._log.info(
                    "agent_call_start",
                    stage=stage,
                    agent=role.value,
                    attempt=attempt,
                )
                reply: A2AMessage = await asyncio.wait_for(
                    agent.handle(message),
                    timeout=AGENT_TIMEOUT_SEC,
                )
                self._log.info(
                    "agent_call_complete",
                    stage=stage,
                    agent=role.value,
                    msg_type=reply.msg_type.value,
                )
                return reply

            except TimeoutError as exc:
                last_error = exc
                self._log.warning(
                    "agent_call_timeout",
                    stage=stage,
                    agent=role.value,
                    attempt=attempt,
                    timeout_sec=AGENT_TIMEOUT_SEC,
                )
            except Exception as exc:
                last_error = exc
                self._log.warning(
                    "agent_call_error",
                    stage=stage,
                    agent=role.value,
                    attempt=attempt,
                    error=str(exc),
                )

            if attempt <= AGENT_MAX_RETRIES:
                await asyncio.sleep(AGENT_RETRY_DELAY_SEC)

        raise RuntimeError(
            f"Agent {role.value!r} failed after {AGENT_MAX_RETRIES + 1} attempts "
            f"at stage {stage!r}. Last error: {last_error}"
        )

    # ------------------------------------------------------------------
    # Action execution — unchanged from original
    # ------------------------------------------------------------------

    async def _execute_action(
        self,
        action: dict,
        correlation_id: str,
    ) -> dict:
        """Execute a single approved action via the ToolServer."""
        tool_name: str = action.get("tool_name", "")
        tool_params: dict = action.get("tool_params", {})
        action_id: str = action.get("action_id", "unknown")

        ctx = ExecutionContext(
            tenant_id=self.incident.get("tenant_id", "default"),
            environment=self.incident.get("environment", "production"),
            requesting_agent="orchestrator",
            trace_id=correlation_id,
            dry_run=False,  # real execution — not dry run
        )

        self._log.info("executing_action", action_id=action_id, tool_name=tool_name)
        result = await self.tool_server.execute(tool_name, tool_params, ctx)

        return {
            "action_id": action_id,
            "tool_name": tool_name,
            "success": result.success,
            "data": result.data,
            "error": result.error.model_dump() if result.error else None,
            "execution_time_ms": result.execution_time_ms,
        }

    async def _attempt_rollbacks(
        self,
        executed_actions: list[dict],
        correlation_id: str,
    ) -> bool:
        """Attempt rollback in reverse order for all actions with a rollback_action."""
        any_succeeded = False
        ctx = ExecutionContext(
            tenant_id=self.incident.get("tenant_id", "default"),
            environment=self.incident.get("environment", "production"),
            requesting_agent="orchestrator",
            trace_id=correlation_id,
            dry_run=False,
        )

        for action in reversed(executed_actions):
            rollback = action.get("rollback_action")
            if not rollback:
                continue

            rb_tool = rollback.get("tool_name", "")
            rb_params = rollback.get("tool_params", {})
            self._log.info("rollback_attempt", tool_name=rb_tool)

            try:
                result = await self.tool_server.execute(rb_tool, rb_params, ctx)
                if result.success:
                    any_succeeded = True
                    self._log.info("rollback_success", tool_name=rb_tool)
                else:
                    self._log.warning(
                        "rollback_failed",
                        tool_name=rb_tool,
                        error=result.error.message if result.error else "unknown",
                    )
            except Exception as exc:
                self._log.error("rollback_exception", tool_name=rb_tool, error=str(exc))

        return any_succeeded

    # ------------------------------------------------------------------
    # Outcome validation (deterministic — no LLM) — unchanged
    # ------------------------------------------------------------------

    async def _validate_outcome(self, correlation_id: str) -> bool:
        """Fetch post-execution metrics and compare to anomaly thresholds."""
        services: list[str] = self.incident.get("affected_services", [])
        if not services:
            return True

        ctx = ExecutionContext(
            tenant_id=self.incident.get("tenant_id", "default"),
            environment=self.incident.get("environment", "production"),
            requesting_agent="orchestrator",
            trace_id=correlation_id,
            dry_run=False,
        )
        services_with_error_rate = 0
        improved_count = 0
        for svc in services:
            result = await self.tool_server.execute(
                "get_metrics",
                {"service": svc, "last_n_minutes": 5},
                ctx,
            )
            if not result.success:
                continue

            metrics: dict = result.data.get("metrics", {})
            error_rate = metrics.get("error_rate_pct", [])
            if error_rate:
                services_with_error_rate += 1
                latest = error_rate[-1]
                if latest < 1.0:
                    improved_count += 1
                    self._log.info(
                        "outcome_metric_improved",
                        service=svc,
                        error_rate_pct=latest,
                    )
                else:
                    self._log.warning(
                        "outcome_metric_still_elevated",
                        service=svc,
                        error_rate_pct=latest,
                    )

        return improved_count == services_with_error_rate if services_with_error_rate else True

    # ------------------------------------------------------------------
    # Human approval (CLI prompt) — same as original
    # ------------------------------------------------------------------

    async def _prompt_human_approval(
        self,
        summary: str,
        verdicts: list[dict],
    ) -> bool:
        """Print an approval prompt to stdout and read the operator's decision."""
        print("\n" + "=" * 70)
        print("⚠️  HUMAN APPROVAL REQUIRED")
        print("=" * 70)
        print(f"\nRun ID:     {self.run_id}")
        print(f"Incident:   {self.incident.get('incident_id', 'N/A')}")
        print(f"Severity:   {self.incident.get('severity', 'N/A')}")
        print(f"\nSafety Summary:\n  {summary}")
        print(f"\nPending Actions ({len(verdicts)}):")
        for v in verdicts:
            status = "✅ APPROVED" if v.get("approved") else "❌ REJECTED"
            needs = " [NEEDS HUMAN APPROVAL]" if v.get("requires_human_approval") else ""
            print(
                f"  {status}{needs}: {v.get('tool_name', '?')} (blast_radius={v.get('risk_level', '?')})"
            )
            if v.get("policy_violations"):
                for pv in v["policy_violations"]:
                    print(f"    ⚠️  {pv}")
        print("\nType 'approve' to execute or 'reject' to cancel:")

        try:
            loop = asyncio.get_event_loop()
            raw = await loop.run_in_executor(None, sys.stdin.readline)
            decision = raw.strip().lower()
            approved = decision == "approve"
            self._log.info("human_approval_decision", decision=decision, approved=approved)
            return approved
        except Exception as exc:
            self._log.error("human_approval_input_error", error=str(exc))
            return False  # fail safe: reject on error

    # ------------------------------------------------------------------
    # Persistence — unchanged from original
    # ------------------------------------------------------------------

    def _persist_state(self) -> None:
        """Serialize the full workflow state to traces/<run_id>/state.json."""
        try:
            state_file = self._trace_dir / "state.json"
            snapshot = {
                "run_id": self.run_id,
                "incident_id": self.incident.get("incident_id"),
                "state": self.state.value,
                "history": [e.model_dump(mode="json") for e in self.history],
                "n_messages": len(self.messages),
                "n_actions": len(self.action_plan),
                "n_verdicts": len(self.verdicts),
                "n_execution_results": len(self.execution_results),
                "updated_at": datetime.now(UTC).isoformat(),
            }
            state_file.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        except Exception as exc:
            self._log.warning("state_persist_failed", error=str(exc))

    def _record_message(self, msg: A2AMessage) -> None:
        """Append an A2AMessage to self.messages and to messages.jsonl."""
        self.messages.append(msg)
        try:
            messages_file = self._trace_dir / "messages.jsonl"
            with messages_file.open("a", encoding="utf-8") as f:
                f.write(msg.model_dump_json() + "\n")
        except Exception as exc:
            self._log.warning("message_record_failed", error=str(exc))

    # ------------------------------------------------------------------
    # Helpers — unchanged from original
    # ------------------------------------------------------------------

    def _make_orchestrator_message(
        self,
        to_agent: MessageRole,
        msg_type: MessageType,
        payload: dict,
        correlation_id: str,
    ) -> A2AMessage:
        """Build an A2AMessage from ORCHESTRATOR to any agent."""
        return A2AMessage(
            from_agent=MessageRole.ORCHESTRATOR,
            to_agent=to_agent,
            msg_type=msg_type,
            correlation_id=correlation_id,
            payload=payload,
            metadata={
                "run_id": self.run_id,
                "incident_id": self.incident.get("incident_id"),
            },
        )

    def _make_result(
        self,
        start_time: datetime,
        resolution_summary: str = "",
    ) -> WorkflowResult:
        """Build a WorkflowResult from the current run state."""
        duration = (datetime.now(UTC) - start_time).total_seconds()
        approved_count = len([v for v in self.verdicts if v.get("approved")])
        rolled_back_count = len([r for r in self.execution_results if not r.get("success")])
        return WorkflowResult(
            run_id=self.run_id,
            incident_id=str(self.incident.get("incident_id", "unknown")),
            final_state=self.state,
            total_duration_seconds=round(duration, 2),
            actions_executed=len(self.execution_results),
            actions_approved=approved_count,
            actions_rolled_back=rolled_back_count,
            resolution_summary=resolution_summary,
            trace_path=str(self._trace_dir.resolve()),
        )

    # ------------------------------------------------------------------
    # Graph visualization (new LangGraph feature)
    # ------------------------------------------------------------------

    def print_graph(self) -> None:
        """Print a Mermaid diagram of the LangGraph workflow to stdout."""
        try:
            print("\n" + self._graph.get_graph().draw_mermaid())
        except Exception as exc:
            self._log.warning("graph_draw_failed", error=str(exc))

    # ------------------------------------------------------------------
    # Replay class method — reads state.json (backward compatible)
    # ------------------------------------------------------------------

    @classmethod
    async def replay(cls, run_id: str, trace_output_dir: str = "./traces") -> None:
        """Load and print the event history of a completed run (no re-execution).

        Reads traces/<run_id>/state.json and prints the full WorkflowEvent
        history in chronological order with human-readable formatting.

        Args:
            run_id:           The UUID of the run to replay.
            trace_output_dir: Root directory containing trace sub-directories.

        Raises:
            FileNotFoundError: If the trace directory or state.json does not exist.
        """
        state_file = Path(trace_output_dir) / run_id / "state.json"
        if not state_file.exists():
            raise FileNotFoundError(f"No trace found for run_id={run_id!r}. Expected: {state_file}")

        snapshot: dict = json.loads(state_file.read_text(encoding="utf-8"))

        print("\n" + "=" * 70)
        print(f"WORKFLOW REPLAY — Run ID: {snapshot['run_id']}")
        print(f"Incident:    {snapshot.get('incident_id', 'N/A')}")
        print(f"Final State: {snapshot['state'].upper()}")
        print("=" * 70)
        print(f"\nEvent History ({len(snapshot['history'])} transitions):\n")

        for i, evt in enumerate(snapshot["history"], start=1):
            ts = evt.get("timestamp", "")[:19].replace("T", " ")
            from_s = evt.get("from_state", "?")
            to_s = evt.get("to_state", "?")
            trigger = evt.get("trigger", "?")
            data = evt.get("data", {})
            data_str = f" | data={data}" if data else ""
            print(f"  {i:2d}. [{ts}]  {from_s} → {to_s}")
            print(f"       trigger: {trigger}{data_str}")

        messages_file = Path(trace_output_dir) / run_id / "messages.jsonl"
        n_messages = snapshot.get("n_messages", 0)
        print(f"\nA2A Messages: {n_messages} (stored in {messages_file})")
        print(f"Actions Proposed: {snapshot.get('n_actions', 0)}")
        print(f"Verdicts:         {snapshot.get('n_verdicts', 0)}")
        print(f"Execution Results:{snapshot.get('n_execution_results', 0)}")
        print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Pure module-level helper — unchanged
# ---------------------------------------------------------------------------


def _extract_primary_task(planner_reply: A2AMessage) -> str:
    """Extract the first analysis task from a PlannerAgent TASK_RESULT reply."""
    try:
        tasks: list[str] = planner_reply.payload.get("decomposition", {}).get("analysis_tasks", [])
        return tasks[0] if tasks else "Investigate the incident"
    except (KeyError, IndexError, TypeError):
        return "Investigate the incident"
