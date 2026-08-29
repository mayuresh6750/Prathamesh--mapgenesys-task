"""
src/agents/verifier_agent.py

VerifierAgent — safety, policy enforcement, and blast-radius checks.

CRITICAL DESIGN RULE: The actual safety verdicts (approved/rejected) are
100% deterministic Python. The LLM is called ONLY to produce a human-readable
explanation summary AFTER all verdicts are finalized.

This means: if the LLM fails or returns garbage, the verdicts are still correct.
The LLM failure degrades the explanation quality, not the safety property.

Policy checks (all deterministic, no LLM):
  1. Cross-environment check: action params must not reference a different env.
  2. Blast radius check: estimated_blast_radius <= config.MAX_BLAST_RADIUS.
  3. Autonomy tier check: adjusts requires_approval per tier.
  4. Rollback check: state-modifying actions must have rollback_action defined.
  5. Idempotency check: no duplicate tool_name + same params in one plan.

msg_type expected: ACTION_PROPOSAL
payload expected:  { actions: list[ProposedAction], incident: dict, ... }
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import structlog
from pydantic import BaseModel, Field

from src.agents.base_agent import (
    A2AMessage,
    BaseAgent,
    MessageRole,
    MessageType,
)

logger = structlog.get_logger(__name__)

_PROMPT_DIR: Path = Path(__file__).parent / "prompts"

# ---------------------------------------------------------------------------
# Platform configuration constants
# ---------------------------------------------------------------------------

# Maximum number of services a single action is allowed to affect.
# Actions with estimated_blast_radius > MAX_BLAST_RADIUS are rejected.
MAX_BLAST_RADIUS: int = 3

# Tier-1 services: any action affecting these always requires human approval.
TIER_1_SERVICES: frozenset[str] = frozenset(["payment-service", "auth-service"])

# Write tools — these modify state and MUST have a rollback_action.
STATE_MODIFYING_TOOLS: frozenset[str] = frozenset(["simulate_restart", "simulate_scale"])

# Risk level thresholds
RISK_THRESHOLDS: dict[str, int] = {
    "low": 1,  # blast_radius <= 1
    "medium": 2,  # blast_radius == 2
    "high": 3,  # blast_radius == 3
    # > 3 = critical
}

RiskLevel = Literal["low", "medium", "high", "critical"]

# Autonomy tiers
AutonomyTier = Literal["supervised", "semi-auto", "full-auto"]


# ---------------------------------------------------------------------------
# Output models
# ---------------------------------------------------------------------------


class SafetyVerdict(BaseModel):
    """Safety decision for a single proposed action."""

    action_id: str
    tool_name: str
    approved: bool
    requires_human_approval: bool
    policy_violations: list[str] = Field(default_factory=list)
    risk_level: RiskLevel
    modified_params: dict[str, Any] | None = None  # set if verifier corrected params


class SafetyReport(BaseModel):
    """Complete safety report returned by the VerifierAgent."""

    verdicts: list[SafetyVerdict]
    overall_approved: bool
    summary: str
    recommended_escalation: str | None = None


# ---------------------------------------------------------------------------
# VerifierAgent
# ---------------------------------------------------------------------------


class VerifierAgent(BaseAgent):
    """Deterministic policy enforcer for the action plan.

    Verdicts are pure Python — the LLM is used only for the summary.
    """

    def __init__(
        self,
        autonomy_tier: AutonomyTier = "supervised",
        **kwargs: Any,
    ) -> None:
        """Construct VerifierAgent.

        Args:
            autonomy_tier: Controls how aggressively actions require human approval.
                'supervised' — all actions require approval.
                'semi-auto'  — only tier-1 service actions require approval.
                'full-auto'  — only blast_radius > 2 actions require approval.
            **kwargs: Forwarded to BaseAgent.
        """
        kwargs.setdefault("agent_role", MessageRole.VERIFIER)
        super().__init__(**kwargs)
        self.autonomy_tier: AutonomyTier = autonomy_tier
        self._explanation_prompt: str = self._load_prompt("verifier_explanation_v1.txt")

    # ------------------------------------------------------------------
    # Main handler — DETERMINISTIC policy path
    # ------------------------------------------------------------------

    async def handle(self, message: A2AMessage) -> A2AMessage:
        """Run all policy checks and return a structured safety report.

        Args:
            message: ACTION_PROPOSAL from Orchestrator (forwarded from InfraAgent).

        Returns:
            SAFETY_VERDICT to Orchestrator.
        """
        payload = message.payload
        raw_actions: list[dict] = payload.get("actions", [])
        incident: dict = payload.get("incident", {})
        cid: str = message.correlation_id
        incident_env: str = incident.get("environment", "production")

        self._log.info(
            "verifier_handle_start",
            n_actions=len(raw_actions),
            autonomy_tier=self.autonomy_tier,
            incident_env=incident_env,
        )

        # ── Deterministic policy checks inside trace_step ───────────────
        verdicts: list[SafetyVerdict] = []
        seen_tool_params: list[tuple[str, str]] = []

        async with self._trace_step(
            "run_policy_checks",
            inputs={
                "n_actions": len(raw_actions),
                "autonomy_tier": self.autonomy_tier,
                "incident_env": incident_env,
            },
        ) as ctx:
            for action_dict in raw_actions:
                verdict = self._check_action(
                    action=action_dict,
                    incident_env=incident_env,
                    seen_tool_params=seen_tool_params,
                )
                verdicts.append(verdict)
                seen_tool_params.append(
                    (action_dict.get("tool_name", ""), _params_key(action_dict))
                )

                # Record each verdict as a decision
                if verdict.approved:
                    ctx.record_decision(
                        f"APPROVED [{verdict.risk_level}]: {verdict.tool_name} "
                        f"(action {verdict.action_id[:8]})"
                    )
                else:
                    ctx.record_rejected(
                        f"REJECTED: {verdict.tool_name} (action {verdict.action_id[:8]}) — "
                        f"violations: {'; '.join(verdict.policy_violations)}"
                    )

            overall_approved = all(v.approved for v in verdicts)
            ctx.set_outputs(
                {
                    "n_approved": sum(1 for v in verdicts if v.approved),
                    "n_rejected": sum(1 for v in verdicts if not v.approved),
                    "overall_approved": overall_approved,
                }
            )

        # ── LLM: human-readable explanation ONLY (non-blocking) ───────
        summary, escalation = await self._generate_explanation(
            verdicts=verdicts,
            overall_approved=overall_approved,
            cid=cid,
        )

        # ── Emit trace ────────────────────────────────────────────────
        await self._emit_trace(
            event_type="verifier.safety_check_complete",
            data={
                "run_id": message.metadata.get("run_id", "unknown"),
                "n_actions": len(verdicts),
                "n_approved": sum(1 for v in verdicts if v.approved),
                "n_rejected": sum(1 for v in verdicts if not v.approved),
                "n_require_approval": sum(1 for v in verdicts if v.requires_human_approval),
                "overall_approved": overall_approved,
                "autonomy_tier": self.autonomy_tier,
            },
            correlation_id=cid,
        )

        self._log.info(
            "verifier_complete",
            overall_approved=overall_approved,
            n_approved=sum(1 for v in verdicts if v.approved),
            n_rejected=sum(1 for v in verdicts if not v.approved),
        )

        return self._build_reply(
            original=message,
            msg_type=MessageType.SAFETY_VERDICT,
            payload={
                "verdicts": [v.model_dump() for v in verdicts],
                "overall_approved": overall_approved,
                "summary": summary,
                "recommended_escalation": escalation,
            },
            metadata={"run_id": message.metadata.get("run_id", "unknown")},
        )

    # ------------------------------------------------------------------
    # Deterministic policy checks — NEVER call LLM here
    # ------------------------------------------------------------------

    def _check_action(
        self,
        action: dict,
        incident_env: str,
        seen_tool_params: list[tuple[str, str]],
    ) -> SafetyVerdict:
        """Run all 5 deterministic policy checks for a single action.

        Args:
            action:          Raw action dict from InfraAgent payload.
            incident_env:    Environment from the incident (e.g. 'production').
            seen_tool_params: Running list of (tool_name, params_key) for dup check.

        Returns:
            SafetyVerdict with all policy results filled in.
        """
        action_id: str = action.get("action_id", "unknown")
        tool_name: str = action.get("tool_name", "")
        tool_params: dict = action.get("tool_params", {})
        blast_radius: int = action.get("estimated_blast_radius", 0)
        rollback: Any = action.get("rollback_action")
        requires_approval: bool = action.get("requires_approval", True)

        violations: list[str] = []

        # ── Check 1: Cross-environment ─────────────────────────────────
        param_env = tool_params.get("environment") or tool_params.get("env")
        if param_env and param_env != incident_env:
            violations.append(
                f"CROSS_ENV: action targets '{param_env}' but incident is in '{incident_env}'"
            )

        # ── Check 2: Blast radius ──────────────────────────────────────
        if blast_radius > MAX_BLAST_RADIUS:
            violations.append(
                f"BLAST_RADIUS_EXCEEDED: estimated_blast_radius={blast_radius} "
                f"> MAX_BLAST_RADIUS={MAX_BLAST_RADIUS}"
            )

        # ── Check 3: Rollback required for state-modifying tools ───────
        if tool_name in STATE_MODIFYING_TOOLS and not rollback:
            violations.append(
                f"MISSING_ROLLBACK: tool '{tool_name}' modifies state but rollback_action is null"
            )

        # ── Check 4: Idempotency (duplicate tool + params) ─────────────
        current_key = _params_key(action)
        if (tool_name, current_key) in seen_tool_params:
            violations.append(
                f"DUPLICATE_ACTION: tool '{tool_name}' with identical params "
                f"appears more than once in the plan"
            )

        # ── Check 5: Autonomy tier → adjust requires_approval ──────────
        affected_services = _infer_affected_services(tool_params)
        is_tier1 = bool(affected_services & TIER_1_SERVICES)

        if self.autonomy_tier == "supervised":
            # All actions require approval regardless
            requires_approval = True
        elif self.autonomy_tier == "semi-auto":
            # Tier-1 services or modifying tools always require approval
            if is_tier1 or tool_name in STATE_MODIFYING_TOOLS:
                requires_approval = True
        else:  # full-auto
            # Only high blast radius requires approval
            if blast_radius > 2:
                requires_approval = True

        # ── Derive risk level ──────────────────────────────────────────
        risk_level = _derive_risk_level(blast_radius, bool(violations))

        approved = len(violations) == 0

        return SafetyVerdict(
            action_id=action_id,
            tool_name=tool_name,
            approved=approved,
            requires_human_approval=requires_approval,
            policy_violations=violations,
            risk_level=risk_level,
        )

    # ------------------------------------------------------------------
    # LLM: explanation ONLY (non-blocking — fallback to default on error)
    # ------------------------------------------------------------------

    async def _generate_explanation(
        self,
        verdicts: list[SafetyVerdict],
        overall_approved: bool,
        cid: str,
    ) -> tuple[str, str | None]:
        """Call LLM to produce a human-readable safety summary.

        If the LLM fails, returns a default text summary derived from the
        verdicts — the safety decision is NEVER affected by LLM failure.

        Args:
            verdicts:        All computed SafetyVerdicts.
            overall_approved: Whether the full plan was approved.
            cid:              Correlation ID for trace.

        Returns:
            (summary: str, recommended_escalation: str | None)
        """
        n_approved = sum(1 for v in verdicts if v.approved)
        n_rejected = sum(1 for v in verdicts if not v.approved)
        n_human = sum(1 for v in verdicts if v.requires_human_approval)

        verdict_summary = "\n".join(
            f"  Action {v.action_id[:8]}... ({v.tool_name}): "
            f"{'APPROVED' if v.approved else 'REJECTED'} "
            f"{'[NEEDS HUMAN APPROVAL]' if v.requires_human_approval else ''}"
            + (f" — violations: {'; '.join(v.policy_violations)}" if v.policy_violations else "")
            for v in verdicts
        )

        user_prompt = (
            f"SAFETY CHECK RESULTS:\n"
            f"Overall approved: {overall_approved}\n"
            f"Actions: {len(verdicts)} total, {n_approved} approved, "
            f"{n_rejected} rejected, {n_human} require human approval.\n\n"
            f"Per-action verdicts:\n{verdict_summary}\n\n"
            f"Write a concise safety summary for the on-call engineer. "
            f"Output valid JSON only."
        )

        try:
            raw_output = await self._call_llm(
                system_prompt=self._explanation_prompt,
                user_prompt=user_prompt,
                max_tokens=400,
                correlation_id=cid,
            )
            explanation = _parse_explanation(raw_output)
            return explanation.get("summary", ""), explanation.get("recommended_escalation")

        except Exception as exc:
            self._log.warning(
                "verifier_llm_explanation_failed",
                error=str(exc),
                note="Falling back to default explanation — safety verdicts unaffected.",
            )
            # Deterministic fallback — no LLM needed
            default_summary = (
                f"{n_approved}/{len(verdicts)} actions approved. "
                f"{n_rejected} rejected due to policy violations. "
                f"{n_human} require explicit human approval before execution."
            )
            default_escalation = (
                "Review rejected actions and obtain SRE team approval before proceeding."
                if not overall_approved
                else None
            )
            return default_summary, default_escalation

    def _load_prompt(self, filename: str) -> str:
        prompt_path = _PROMPT_DIR / filename
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Module-level pure helpers — fully testable without agent instantiation
# ---------------------------------------------------------------------------


def run_all_policy_checks(
    actions: list[dict],
    incident_env: str,
    autonomy_tier: AutonomyTier = "supervised",
) -> list[SafetyVerdict]:
    """Run all 5 deterministic policy checks on a list of raw action dicts.

    This is a module-level function (not a method) to make it trivially
    unit-testable without constructing a full VerifierAgent.

    Args:
        actions:       List of raw action dicts from InfraAgent payload.
        incident_env:  Target environment string ('production', etc.).
        autonomy_tier: The platform's current autonomy level.

    Returns:
        List of SafetyVerdict objects, one per action.
    """
    verdicts: list[SafetyVerdict] = []
    seen: list[tuple[str, str]] = []

    for action in actions:
        action_id = action.get("action_id", "unknown")
        tool_name = action.get("tool_name", "")
        tool_params = action.get("tool_params", {})
        blast_radius = action.get("estimated_blast_radius", 0)
        rollback = action.get("rollback_action")
        requires_approval = action.get("requires_approval", True)

        violations: list[str] = []

        # Check 1: Cross-environment
        param_env = tool_params.get("environment") or tool_params.get("env")
        if param_env and param_env != incident_env:
            violations.append(
                f"CROSS_ENV: action targets '{param_env}' but incident is in '{incident_env}'"
            )

        # Check 2: Blast radius
        if blast_radius > MAX_BLAST_RADIUS:
            violations.append(
                f"BLAST_RADIUS_EXCEEDED: estimated_blast_radius={blast_radius} "
                f"> MAX_BLAST_RADIUS={MAX_BLAST_RADIUS}"
            )

        # Check 3: Rollback required
        if tool_name in STATE_MODIFYING_TOOLS and not rollback:
            violations.append(
                f"MISSING_ROLLBACK: tool '{tool_name}' modifies state but rollback_action is null"
            )

        # Check 4: Idempotency
        current_key = _params_key(action)
        if (tool_name, current_key) in seen:
            violations.append(
                f"DUPLICATE_ACTION: tool '{tool_name}' with identical params appears more than once"
            )

        seen.append((tool_name, current_key))

        # Check 5: Autonomy tier
        affected_services = _infer_affected_services(tool_params)
        is_tier1 = bool(affected_services & TIER_1_SERVICES)

        if autonomy_tier == "supervised":
            requires_approval = True
        elif autonomy_tier == "semi-auto":
            if is_tier1 or tool_name in STATE_MODIFYING_TOOLS:
                requires_approval = True
        else:  # full-auto
            if blast_radius > 2:
                requires_approval = True

        risk_level = _derive_risk_level(blast_radius, bool(violations))

        verdicts.append(
            SafetyVerdict(
                action_id=action_id,
                tool_name=tool_name,
                approved=len(violations) == 0,
                requires_human_approval=requires_approval,
                policy_violations=violations,
                risk_level=risk_level,
            )
        )

    return verdicts


def _params_key(action: dict) -> str:
    """Stable string key for an action's tool_params (for duplicate detection)."""
    return json.dumps(action.get("tool_params", {}), sort_keys=True)


def _infer_affected_services(tool_params: dict) -> frozenset[str]:
    """Extract service names from tool_params for tier-1 check."""
    service = tool_params.get("service", "")
    services = tool_params.get("services", [])
    all_services: set[str] = set()
    if service:
        all_services.add(service)
    if isinstance(services, list):
        all_services.update(services)
    return frozenset(all_services)


def _derive_risk_level(blast_radius: int, has_violations: bool) -> RiskLevel:
    """Derive a risk level string from blast radius and violation status."""
    if has_violations:
        return "critical"
    if blast_radius > MAX_BLAST_RADIUS:
        return "critical"
    if blast_radius >= 3:
        return "high"
    if blast_radius == 2:
        return "medium"
    return "low"


def _parse_explanation(raw_output: str) -> dict:
    """Parse the LLM's explanation JSON. Returns empty dict on failure."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_output.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        return {}
