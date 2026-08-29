"""
src/tools/simulate_scale.py

Tool: simulate_scale  version: 1.0

Simulates horizontally scaling a service's pod replica count in Kubernetes.
Reads from data/infra_metadata/services.json to validate the service and
enforce the max_replicas constraint.

RESTRICTED to production and staging environments.

NOTE: Scaling to more replicas INCREASES DB connection demand. The tool
always reports the projected new DB connection count so callers can check
against db-proxy pool capacity before executing.
"""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from src.tools.tool_server import ExecutionContext, ToolDefinition

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TOOL_NAME: str = "simulate_scale"
TOOL_VERSION: str = "1.0"

_SERVICES_FILE: Path = (
    Path(__file__).resolve().parent.parent.parent / "data" / "infra_metadata" / "services.json"
)

# Seconds per additional replica to reach Ready state (k8s pull + startup)
_SECONDS_PER_REPLICA: int = 30

# ---------------------------------------------------------------------------
# In-memory state store — tracks current replica counts per service
# ---------------------------------------------------------------------------
# Maps service_name → current replica count. Initialised from services.json on first call.
_SCALE_STATE: dict[str, int] = {}

# ---------------------------------------------------------------------------
# JSON Schemas
# ---------------------------------------------------------------------------
INPUT_SCHEMA: dict = {
    "type": "object",
    "required": ["service", "replicas", "reason"],
    "properties": {
        "service": {
            "type": "string",
            "description": "Target service name (must exist in services.json).",
        },
        "replicas": {
            "type": "integer",
            "minimum": 1,
            "maximum": 10,
            "description": "Desired replica count. Must not exceed service max_replicas.",
        },
        "reason": {
            "type": "string",
            "minLength": 10,
            "description": "Justification for scaling (min 10 chars, audited).",
        },
    },
    "additionalProperties": False,
}

OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "service": {"type": "string"},
        "previous_replicas": {"type": "integer"},
        "new_replicas": {"type": "integer"},
        "max_replicas": {"type": "integer"},
        "reason": {"type": "string"},
        "dry_run": {"type": "boolean"},
        "estimated_ready_seconds": {"type": "integer"},
        "db_connections_projected": {"type": "integer"},
    },
}


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


async def _handler(context: ExecutionContext, params: dict) -> dict:
    """Simulate or execute a service replica scale operation.

    Validates replicas against max_replicas from services.json.
    Projects the new DB connection count (replicas × db_connections_per_pod)
    so callers can evaluate impact on the connection pool before executing.

    Args:
        context: ExecutionContext with dry_run flag.
        params:  Validated dict: service, replicas, reason.

    Returns:
        Dict with previous/new replica counts, DB projection, and ready time estimate.

    Raises:
        FileNotFoundError: If service is not in services.json.
        ValueError: If requested replicas exceed max_replicas.
    """
    service: str = params["service"]
    requested_replicas: int = params["replicas"]
    reason: str = params["reason"]

    services_data: dict = json.loads(_SERVICES_FILE.read_text(encoding="utf-8"))
    service_cfg: dict | None = next(
        (s for s in services_data["services"] if s["name"] == service),
        None,
    )
    if service_cfg is None:
        raise FileNotFoundError(
            f"Service '{service}' not found in infrastructure metadata. "
            f"Known: {[s['name'] for s in services_data['services']]}"
        )

    max_replicas: int = service_cfg.get("max_replicas", 10)
    db_conns_per_pod: int = service_cfg.get("db_connections_per_pod", 0)

    # Current replicas: use in-memory state if set, otherwise from services.json
    current_replicas: int = _SCALE_STATE.get(service, service_cfg.get("replicas", 1))

    # Business rule: cannot exceed max_replicas
    if requested_replicas > max_replicas:
        raise ValueError(
            f"Requested replicas ({requested_replicas}) exceeds max_replicas "
            f"({max_replicas}) for service '{service}'. "
            f"Increase max_replicas first via infra team."
        )

    # Estimate time to reach Ready state
    delta = requested_replicas - current_replicas
    if delta > 0:
        estimated_ready_seconds: int = max(60, delta * _SECONDS_PER_REPLICA)
    else:
        estimated_ready_seconds = 10  # scale-down is fast

    db_connections_projected: int = requested_replicas * db_conns_per_pod

    if context.dry_run:
        logger.info(
            "simulate_scale_dry_run",
            service=service,
            current=current_replicas,
            requested=requested_replicas,
        )
        return {
            "service": service,
            "previous_replicas": current_replicas,
            "new_replicas": requested_replicas,
            "max_replicas": max_replicas,
            "reason": reason,
            "dry_run": True,
            "simulated": True,
            "estimated_ready_seconds": estimated_ready_seconds,
            "db_connections_projected": db_connections_projected,
            "note": ("DRY RUN — no scaling applied. Set dry_run=False to execute."),
        }

    # Non-dry-run: commit new replica count to in-memory state
    _SCALE_STATE[service] = requested_replicas

    logger.warning(
        "simulate_scale_executed",
        service=service,
        previous=current_replicas,
        new=requested_replicas,
        db_connections_projected=db_connections_projected,
        note="SIMULATED — no real kubectl scale issued",
    )

    return {
        "service": service,
        "previous_replicas": current_replicas,
        "new_replicas": requested_replicas,
        "max_replicas": max_replicas,
        "reason": reason,
        "dry_run": False,
        "estimated_ready_seconds": estimated_ready_seconds,
        "db_connections_projected": db_connections_projected,
    }


# ---------------------------------------------------------------------------
# ToolDefinition
# ---------------------------------------------------------------------------
TOOL_DEFINITION = ToolDefinition(
    name=TOOL_NAME,
    version=TOOL_VERSION,
    description=(
        "Simulate or execute a Kubernetes horizontal pod scale for a service. "
        "Enforces max_replicas from services.json. "
        "Projects new DB connection count (replicas × db_connections_per_pod). "
        "dry_run=True returns impact analysis without updating state. "
        "CAUTION: scaling up INCREASES DB connection demand — check pool capacity first."
    ),
    input_schema=INPUT_SCHEMA,
    output_schema=OUTPUT_SCHEMA,
    handler=_handler,
    # Resource mutation — restricted to production and staging
    env_scope=["production", "staging"],
    agent_scope=["infra", "orchestrator", "orchestrator_rollback", "orchestrator_validation"],
)
