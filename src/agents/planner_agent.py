"""
src/agents/planner_agent.py

PlannerAgent — receives a raw incident dict from the Orchestrator and
decomposes it into structured investigation tasks and a delegation plan.

Responsibilities:
  1. LLM call: decompose incident into analysis_tasks, hypotheses,
     required_evidence, recommended_agents (JSON validated by Pydantic).
  2. Build an ordered AgentTask list (delegation plan) from the LLM output.
  3. Emit trace event: "planner.decomposition_complete"
  4. Return TASK_RESULT to Orchestrator with decomposition + delegation_plan.

No tool calls — the Planner is a pure reasoning agent. It never touches
infrastructure directly; it delegates to the Investigator and Infra agents.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, Field, ValidationError

from src.agents.base_agent import (
    A2AMessage,
    BaseAgent,
    MessageRole,
    MessageType,
)

logger = structlog.get_logger(__name__)

# Path to the versioned system prompt
_PROMPT_DIR: Path = Path(__file__).parent / "prompts"


# ---------------------------------------------------------------------------
# Output schema models — validated from LLM JSON output
# ---------------------------------------------------------------------------


class DecompositionOutput(BaseModel):
    """Validated LLM output from the Planner's decomposition step."""

    analysis_tasks: list[str] = Field(
        min_length=1,
        description="Ordered list of investigation sub-tasks.",
    )
    hypotheses: list[str] = Field(
        min_length=1,
        description="Root cause hypotheses, most-likely first.",
    )
    required_evidence: list[str] = Field(
        min_length=1,
        description="Specific evidence items needed to confirm/refute hypotheses.",
    )
    recommended_agents: list[str] = Field(
        min_length=1,
        description="Ordered list of agent roles to invoke.",
    )


class AgentTask(BaseModel):
    """A single delegated sub-task destined for a specific agent."""

    agent: MessageRole
    task_type: str = Field(description="Short descriptor: 'investigate' | 'remediate' | 'verify'.")
    params: dict[str, Any] = Field(default_factory=dict)
    priority: int = Field(ge=1, le=10, description="1 = highest priority.")


# ---------------------------------------------------------------------------
# PlannerAgent
# ---------------------------------------------------------------------------


class PlannerAgent(BaseAgent):
    """Decomposes a raw incident into structured tasks and a delegation plan.

    Only inherits BaseAgent — no additional dependencies beyond llm_client.
    The ToolServer is injected (via BaseAgent) but not called directly by
    the Planner; it's available for future extensions.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Construct PlannerAgent.

        Args:
            **kwargs: Forwarded to BaseAgent (agent_role is set automatically).
        """
        kwargs.setdefault("agent_role", MessageRole.PLANNER)
        super().__init__(**kwargs)
        self._system_prompt: str = self._load_prompt("planner_v1.txt")

    # ------------------------------------------------------------------
    # Main handler
    # ------------------------------------------------------------------

    async def handle(self, message: A2AMessage) -> A2AMessage:
        """Decompose an incident and return a structured delegation plan.

        Expected payload::

            {
              "incident": {
                "incident_id": str,
                "severity": str,
                "title": str,
                "description": str,
                "affected_services": list[str],
                ...
              }
            }

        Args:
            message: TASK_ASSIGN message from the Orchestrator.

        Returns:
            TASK_RESULT message with decomposition + delegation_plan in payload.
        """
        incident: dict = message.payload.get("incident", {})
        cid: str = message.correlation_id

        self._log.info("planner_handle_start", incident_id=incident.get("incident_id"))

        # ── Build user prompt ────────────────────────────────────────
        user_prompt = _build_user_prompt(incident)

        # ── LLM call + validation inside trace_step ──────────────────
        async with self._trace_step(
            "decompose_incident",
            inputs={
                "incident_id": incident.get("incident_id"),
                "n_services": len(incident.get("affected_services", [])),
            },
        ) as ctx:
            raw_output = await self._call_llm(
                system_prompt=self._system_prompt,
                user_prompt=user_prompt,
                max_tokens=1_200,
                correlation_id=cid,
            )

            # ── Parse + validate LLM output ──────────────────────────────
            decomposition = _parse_and_validate(raw_output, cid)

            # Record decisions and rejected alternatives in the trace
            if decomposition.hypotheses:
                ctx.record_decision(f"Primary hypothesis: {decomposition.hypotheses[0]}")
            for alt_hypothesis in decomposition.hypotheses[1:]:
                ctx.record_rejected(f"Secondary hypothesis (lower priority): {alt_hypothesis}")
            ctx.record_decision(f"Delegation order: {' → '.join(decomposition.recommended_agents)}")
            ctx.set_outputs(
                {
                    "n_tasks": len(decomposition.analysis_tasks),
                    "n_hypotheses": len(decomposition.hypotheses),
                    "top_agent": decomposition.recommended_agents[0]
                    if decomposition.recommended_agents
                    else "",
                }
            )

        # ── Build delegation plan ─────────────────────────────────────
        delegation_plan = _build_delegation_plan(decomposition, incident)

        # ── Emit trace ────────────────────────────────────────────────
        await self._emit_trace(
            event_type="planner.decomposition_complete",
            data={
                "run_id": message.metadata.get("run_id", "unknown"),
                "incident_id": incident.get("incident_id"),
                "n_tasks": len(decomposition.analysis_tasks),
                "n_hypotheses": len(decomposition.hypotheses),
                "n_delegation": len(delegation_plan),
                "top_hypothesis": decomposition.hypotheses[0] if decomposition.hypotheses else "",
            },
            correlation_id=cid,
            duration_ms=None,
        )

        self._log.info(
            "planner_decomposition_complete",
            n_tasks=len(decomposition.analysis_tasks),
            n_hypotheses=len(decomposition.hypotheses),
        )

        return self._build_reply(
            original=message,
            msg_type=MessageType.TASK_RESULT,
            payload={
                "decomposition": decomposition.model_dump(),
                "delegation_plan": [t.model_dump() for t in delegation_plan],
            },
            metadata={"run_id": message.metadata.get("run_id", "unknown")},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_prompt(self, filename: str) -> str:
        """Load a versioned prompt file from the prompts/ directory.

        Args:
            filename: Prompt file name (e.g. 'planner_v1.txt').

        Returns:
            Prompt text as a string.
        """
        prompt_path = _PROMPT_DIR / filename
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Module-level helpers (testable without instantiating the agent)
# ---------------------------------------------------------------------------


def _build_user_prompt(incident: dict) -> str:
    """Convert an incident dict into the user-facing prompt for the LLM."""
    return (
        f"INCIDENT REPORT:\n"
        f"ID:          {incident.get('incident_id', 'N/A')}\n"
        f"Severity:    {incident.get('severity', 'N/A')}\n"
        f"Title:       {incident.get('title', 'N/A')}\n"
        f"Description: {incident.get('description', 'N/A')}\n"
        f"Services:    {', '.join(incident.get('affected_services', []))}\n"
        f"Environment: {incident.get('environment', 'production')}\n"
        f"\nDecompose this incident into structured investigation tasks. "
        f"Output valid JSON only."
    )


def _parse_and_validate(raw_output: str, correlation_id: str) -> DecompositionOutput:
    """Parse the LLM's raw string output and validate it against DecompositionOutput.

    Strips markdown fences if the LLM forgot the instruction, then parses JSON.

    Args:
        raw_output:     Raw string from the LLM.
        correlation_id: For error logging.

    Returns:
        Validated DecompositionOutput.

    Raises:
        ValueError: If the output cannot be parsed or validated after stripping.
    """
    # Strip markdown fences (```json ... ```) if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_output.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)
    cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Planner LLM output is not valid JSON. "
            f"correlation_id={correlation_id}. "
            f"JSONDecodeError: {exc}. "
            f"Raw output (first 500 chars): {raw_output[:500]}"
        ) from exc

    try:
        return DecompositionOutput(**data)
    except ValidationError as exc:
        raise ValueError(
            f"Planner LLM output failed schema validation. "
            f"correlation_id={correlation_id}. "
            f"Errors: {exc.errors()}"
        ) from exc


def _build_delegation_plan(
    decomposition: DecompositionOutput,
    incident: dict,
) -> list[AgentTask]:
    """Build an ordered AgentTask list from the decomposition output.

    Maps each recommended_agents entry to a concrete AgentTask with
    pre-populated params from the incident.

    Args:
        decomposition: Validated LLM decomposition output.
        incident:      The original incident dict.

    Returns:
        Ordered list of AgentTask objects (priority starts at 1).
    """
    # Map string agent names → MessageRole
    role_map: dict[str, MessageRole] = {
        "investigator": MessageRole.INVESTIGATOR,
        "infra": MessageRole.INFRA,
        "verifier": MessageRole.VERIFIER,
        "planner": MessageRole.PLANNER,
    }

    tasks: list[AgentTask] = []
    services: list[str] = incident.get("affected_services", [])
    timeframe: int = incident.get("timeframe_minutes", 30)

    for priority, agent_name in enumerate(decomposition.recommended_agents, start=1):
        role = role_map.get(agent_name.lower())
        if role is None:
            logger.warning("planner_unknown_agent", agent_name=agent_name)
            continue

        # Derive task_type and params per role
        if role == MessageRole.INVESTIGATOR:
            task_type = "investigate"
            params: dict = {
                "task": decomposition.analysis_tasks[0] if decomposition.analysis_tasks else "",
                "services": services,
                "timeframe_minutes": timeframe,
            }
        elif role == MessageRole.INFRA:
            task_type = "remediate"
            params = {
                "incident": incident,
                "hypotheses": decomposition.hypotheses,
            }
        elif role == MessageRole.VERIFIER:
            task_type = "verify"
            params = {}
        else:
            task_type = "unknown"
            params = {}

        tasks.append(
            AgentTask(
                agent=role,
                task_type=task_type,
                params=params,
                priority=priority,
            )
        )

    return tasks
