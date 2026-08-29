"""
src/tools/simulate_restart.py

Tool: simulate_restart  version: 1.0

Simulates a rolling or immediate restart of a Kubernetes service deployment.
Reads from data/infra_metadata/ to validate the service exists and determine
blast radius. Updates in-memory state when dry_run=False.

RESTRICTED to production and staging environments — not permitted in dev.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import structlog

from src.tools.tool_server import ExecutionContext, ToolDefinition

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TOOL_NAME: str = "simulate_restart"
TOOL_VERSION: str = "1.0"

_DATA_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data"
_SERVICES_FILE: Path = _DATA_DIR / "infra_metadata" / "services.json"
_GRAPH_FILE: Path = _DATA_DIR / "infra_metadata" / "dependency_graph.json"

# Estimated restart duration by strategy (seconds)
_RESTART_DURATION: dict[str, int] = {
    "rolling": 90,  # k8s rolling restart — one pod at a time
    "immediate": 30,  # delete all pods simultaneously
}

# ---------------------------------------------------------------------------
# In-memory state store (persists within a process for replay/audit)
# ---------------------------------------------------------------------------
# Maps service_name → action record. Reset between test runs by tests directly.
_RESTART_STATE: dict[str, dict] = {}

# ---------------------------------------------------------------------------
# JSON Schemas
# ---------------------------------------------------------------------------
INPUT_SCHEMA: dict = {
    "type": "object",
    "required": ["service", "strategy", "reason"],
    "properties": {
        "service": {
            "type": "string",
            "description": "Target service name (must exist in services.json).",
        },
        "strategy": {
            "type": "string",
            "enum": ["rolling", "immediate"],
            "description": "'rolling' replaces pods one-at-a-time; 'immediate' replaces all at once.",
        },
        "reason": {
            "type": "string",
            "minLength": 10,
            "description": "Human-readable justification for this restart (min 10 chars, audited).",
        },
    },
    "additionalProperties": False,
}

OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "action": {"type": "string"},
        "service": {"type": "string"},
        "strategy": {"type": "string"},
        "dry_run": {"type": "boolean"},
        "estimated_duration_seconds": {"type": "integer"},
        "affected_services": {"type": "array", "items": {"type": "string"}},
        "blast_radius": {"type": "integer"},
        "action_id": {"type": "string"},
    },
}


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


async def _handler(context: ExecutionContext, params: dict) -> dict:
    """Simulate or execute a service restart.

    In dry_run=True mode: returns full simulation with estimated duration.
    In dry_run=False mode: records the action in _RESTART_STATE and returns action_id.

    Always loads the dependency graph to populate affected_services and
    blast_radius — so the caller always knows the downstream impact.

    Args:
        context: ExecutionContext with dry_run flag.
        params:  Validated dict: service, strategy, reason.

    Returns:
        Dict with action metadata, affected services, and blast radius.

    Raises:
        FileNotFoundError: If service is not found in services.json.
    """
    service: str = params["service"]
    strategy: str = params["strategy"]
    reason: str = params["reason"]

    # Validate service exists
    services_data: dict = json.loads(_SERVICES_FILE.read_text(encoding="utf-8"))
    known_services: set[str] = {s["name"] for s in services_data["services"]}
    if service not in known_services:
        raise FileNotFoundError(
            f"Service '{service}' not found in infrastructure metadata. "
            f"Known services: {sorted(known_services)}"
        )

    # Load blast radius from dependency graph
    graph_data: dict = json.loads(_GRAPH_FILE.read_text(encoding="utf-8"))
    blast_rules: dict = graph_data.get("blast_radius_rules", {})
    svc_blast: dict = blast_rules.get(service, {})
    directly_affected: list[str] = svc_blast.get("directly_affected", [])
    affected_services: list[str] = [service] + directly_affected

    estimated_duration: int = _RESTART_DURATION.get(strategy, 60)

    if context.dry_run:
        logger.info(
            "simulate_restart_dry_run",
            service=service,
            strategy=strategy,
            affected=affected_services,
        )
        return {
            "action": "restart",
            "service": service,
            "strategy": strategy,
            "reason": reason,
            "dry_run": True,
            "simulated": True,
            "estimated_duration_seconds": estimated_duration,
            "affected_services": affected_services,
            "blast_radius": len(affected_services),
            "note": ("DRY RUN — no actual restart initiated. Set dry_run=False to execute."),
        }

    # Non-dry-run: record action in in-memory state
    action_id = str(uuid.uuid4())
    _RESTART_STATE[service] = {
        "action_id": action_id,
        "strategy": strategy,
        "reason": reason,
        "requesting_agent": context.requesting_agent,
        "executed_at": datetime.now(UTC).isoformat(),
        "affected_services": affected_services,
    }

    logger.warning(
        "simulate_restart_executed",
        service=service,
        strategy=strategy,
        action_id=action_id,
        affected=affected_services,
        note="SIMULATED — no real k8s rollout initiated",
    )

    return {
        "action": "restart",
        "action_id": action_id,
        "service": service,
        "strategy": strategy,
        "reason": reason,
        "dry_run": False,
        "estimated_duration_seconds": estimated_duration,
        "affected_services": affected_services,
        "blast_radius": len(affected_services),
    }


# ---------------------------------------------------------------------------
# ToolDefinition
# ---------------------------------------------------------------------------
TOOL_DEFINITION = ToolDefinition(
    name=TOOL_NAME,
    version=TOOL_VERSION,
    description=(
        "Simulate a Kubernetes rolling or immediate pod restart for a service. "
        "dry_run=True returns impact analysis without side effects. "
        "dry_run=False records the action in the in-memory audit log. "
        "Always returns blast radius from the dependency graph."
    ),
    input_schema=INPUT_SCHEMA,
    output_schema=OUTPUT_SCHEMA,
    handler=_handler,
    # Destructive action — restricted to production and staging only
    env_scope=["production", "staging"],
    agent_scope=["infra", "orchestrator", "orchestrator_rollback", "orchestrator_validation"],
)
