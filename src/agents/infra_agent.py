"""
src/agents/infra_agent.py

InfraAgent — translates evidence findings into a concrete, ordered action plan.

Responsibilities:
  1. Call get_dependency_graph for all affected services (blast radius context).
  2. Call LLM with findings + dependency context to produce an action plan.
  3. Validate every proposed action against the ToolServer (validate_params).
  4. Reject/flag any action whose tool or params are invalid.
  5. Emit trace event: "infra.action_plan_generated"
  6. Return ACTION_PROPOSAL to Orchestrator.

The InfraAgent proposes actions — it does NOT execute them. Execution
happens only after the VerifierAgent approves the plan. This is the
fundamental safety invariant of the platform.

msg_type expected: EVIDENCE_REPORT
payload expected:  { findings: dict, incident: dict }
"""

from __future__ import annotations

import json
import re
import uuid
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
from src.tools.tool_server import ExecutionContext

logger = structlog.get_logger(__name__)

_PROMPT_DIR: Path = Path(__file__).parent / "prompts"


# ---------------------------------------------------------------------------
# Proposal schema models
# ---------------------------------------------------------------------------


class ProposedAction(BaseModel):
    """A single proposed infrastructure action with rollback."""

    action_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str
    tool_params: dict[str, Any] = Field(default_factory=dict)
    order: int = Field(default=1, ge=0)
    rationale: str
    rollback_action: ProposedAction | None = None
    requires_approval: bool = True
    estimated_blast_radius: int = Field(default=0, ge=0)


# Pydantic v2 requires this for self-referential model
ProposedAction.model_rebuild()


class ActionPlan(BaseModel):
    """Validated LLM output from the InfraAgent."""

    actions: list[ProposedAction] = Field(min_length=1)
    reasoning: str
    estimated_resolution_minutes: int = Field(ge=1)


# ---------------------------------------------------------------------------
# InfraAgent
# ---------------------------------------------------------------------------


class InfraAgent(BaseAgent):
    """Proposes concrete, ordered remediation actions from evidence findings."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("agent_role", MessageRole.INFRA)
        super().__init__(**kwargs)
        self._system_prompt: str = self._load_prompt("infra_v1.txt")

    # ------------------------------------------------------------------
    # Main handler
    # ------------------------------------------------------------------

    async def handle(self, message: A2AMessage) -> A2AMessage:
        """Generate an action plan from evidence findings.

        Args:
            message: EVIDENCE_REPORT from Orchestrator (forwarded from Investigator).

        Returns:
            ACTION_PROPOSAL to Orchestrator.
        """
        payload = message.payload
        findings: dict = payload.get("findings", {})
        incident: dict = payload.get("incident", {})
        cid: str = message.correlation_id
        env: str = incident.get("environment", "production")
        services: list[str] = incident.get("affected_services", [])

        self._log.info(
            "infra_handle_start",
            incident_id=incident.get("incident_id"),
            n_services=len(services),
        )

        verifier_feedback = payload.get("verifier_feedback", "")

        ctx = ExecutionContext(
            tenant_id=incident.get("tenant_id", "default"),
            environment=env,
            requesting_agent="infra",
            trace_id=cid,
            dry_run=True,  # InfraAgent only reads context — dry_run=True is safe
        )

        # ── 1. Collect dependency context ─────────────────────────────
        dependency_context = await self._collect_dependency_context(services, ctx)

        # ── 2. LLM: generate action plan inside trace_step ──────────────
        user_prompt = _build_user_prompt(findings, incident, dependency_context, verifier_feedback)

        async with self._trace_step(
            "generate_action_plan",
            inputs={
                "n_services": len(services),
                "root_cause": findings.get("root_cause_hypothesis", "")[:80],
            },
        ) as ctx:
            raw_output = await self._call_llm(
                system_prompt=self._system_prompt,
                user_prompt=user_prompt,
                max_tokens=2_000,
                correlation_id=cid,
            )

            plan = _parse_action_plan(raw_output, cid)

            # ── 3. Validate each action against ToolServer ──────────────────
            validated_actions, validation_issues = _validate_actions(plan.actions, self.tool_server)

            ctx.record_decision(
                f"Proposed {len(validated_actions)} action(s) in "
                f"{plan.estimated_resolution_minutes} min. "
                f"Reasoning: {plan.reasoning[:100]}"
            )
            if validation_issues:
                for issue in validation_issues:
                    ctx.record_rejected(
                        f"Action {issue['action_id'][:8]} ({issue['tool_name']}) "
                        f"failed schema validation: {issue['issue']}"
                    )
            ctx.set_outputs(
                {
                    "n_actions": len(validated_actions),
                    "n_validation_issues": len(validation_issues),
                    "estimated_resolution_minutes": plan.estimated_resolution_minutes,
                }
            )

        # ── 4. Emit trace ─────────────────────────────────────────────
        await self._emit_trace(
            event_type="infra.action_plan_generated",
            data={
                "run_id": message.metadata.get("run_id", "unknown"),
                "n_actions": len(validated_actions),
                "n_validation_issues": len(validation_issues),
                "estimated_resolution_minutes": plan.estimated_resolution_minutes,
                "reasoning_preview": plan.reasoning[:100],
            },
            correlation_id=cid,
        )

        self._log.info(
            "infra_plan_generated",
            n_actions=len(validated_actions),
            n_issues=len(validation_issues),
            resolution_min=plan.estimated_resolution_minutes,
        )

        return self._build_reply(
            original=message,
            msg_type=MessageType.ACTION_PROPOSAL,
            payload={
                "actions": [a.model_dump() for a in validated_actions],
                "reasoning": plan.reasoning,
                "estimated_resolution_minutes": plan.estimated_resolution_minutes,
                "validation_issues": validation_issues,
                "incident": incident,
                "findings_summary": {
                    "root_cause": findings.get("root_cause_hypothesis", ""),
                    "confidence": findings.get("confidence", 0.0),
                },
            },
            metadata={"run_id": message.metadata.get("run_id", "unknown")},
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _collect_dependency_context(
        self,
        services: list[str],
        ctx: ExecutionContext,
    ) -> dict[str, Any]:
        """Fetch dependency graphs for all affected services."""
        context: dict[str, Any] = {}
        for svc in services:
            result = await self.tool_server.execute(
                "get_dependency_graph",
                {"service": svc, "depth": 2},
                ctx,
            )
            if result.success:
                context[svc] = {
                    "blast_radius": result.data.get("blast_radius_estimate", 0),
                    "directly_affected": result.data.get("directly_affected", []),
                    "nodes": result.data.get("nodes", []),
                }
            else:
                context[svc] = {"error": result.error.message}
        return context

    def _load_prompt(self, filename: str) -> str:
        prompt_path = _PROMPT_DIR / filename
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _build_user_prompt(
    findings: dict,
    incident: dict,
    dependency_context: dict,
    verifier_feedback: str = "",
) -> str:
    """Build the InfraAgent's user prompt from evidence and context."""
    prompt = (
        f"INCIDENT:\n"
        f"  ID:          {incident.get('incident_id', 'N/A')}\n"
        f"  Severity:    {incident.get('severity', 'N/A')}\n"
        f"  Services:    {', '.join(incident.get('affected_services', []))}\n"
        f"  Environment: {incident.get('environment', 'production')}\n\n"
        f"ROOT CAUSE HYPOTHESIS:\n"
        f"  {findings.get('root_cause_hypothesis', 'Unknown')}\n"
        f"  Confidence: {findings.get('confidence', 0.0):.0%}\n\n"
        f"METRIC ANOMALIES:\n"
        + "\n".join(
            f"  - {a.get('service')}/{a.get('metric')}: max={a.get('max_value')} "
            f"(threshold={a.get('threshold')})"
            for a in findings.get("metric_anomalies", [])
        )
        + "\n\nDEPENDENCY CONTEXT:\n"
        + "\n".join(
            f"  {svc}: blast_radius={ctx.get('blast_radius', '?')}, "
            f"directly_affects={ctx.get('directly_affected', [])}"
            for svc, ctx in dependency_context.items()
            if "error" not in ctx
        )
    )

    if verifier_feedback:
        prompt += (
            f"\n\nVERIFIER REJECTION FEEDBACK:\n"
            f"Your previous plan was rejected due to safety or policy violations. "
            f"You MUST address these specific issues in your new plan. Do NOT propose the same rejected actions.\n"
            f"{verifier_feedback}\n"
        )
        
    prompt += "\n\nPropose a safe, ordered remediation plan. Output valid JSON only."
    return prompt


def _parse_action_plan(raw_output: str, cid: str) -> ActionPlan:
    """Parse and validate the LLM's action plan JSON output."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_output.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"InfraAgent LLM output is not valid JSON. cid={cid}. {exc}") from exc

    try:
        return ActionPlan(**data)
    except ValidationError as exc:
        raise ValueError(
            f"InfraAgent LLM output failed schema validation. cid={cid}. {exc.errors()}"
        ) from exc


def _validate_actions(
    actions: list[ProposedAction],
    tool_server: Any,
) -> tuple[list[ProposedAction], list[dict]]:
    """Validate each action's tool_name + params against the ToolServer.

    Actions that fail validation are flagged but still included (with a
    warning annotation) so the Verifier can make the final call.

    Args:
        actions:     List of ProposedAction from the LLM.
        tool_server: ToolServer instance with validate_params() method.

    Returns:
        (validated_actions, validation_issues)
        validated_actions: All actions (including flagged ones).
        validation_issues: List of dicts describing each validation failure.
    """
    validation_issues: list[dict] = []

    for action in actions:
        valid, message = tool_server.validate_params(action.tool_name, action.tool_params)
        if not valid:
            validation_issues.append(
                {
                    "action_id": action.action_id,
                    "tool_name": action.tool_name,
                    "issue": message,
                }
            )
            logger.warning(
                "infra_action_validation_failed",
                action_id=action.action_id,
                tool_name=action.tool_name,
                issue=message,
            )

    return actions, validation_issues
