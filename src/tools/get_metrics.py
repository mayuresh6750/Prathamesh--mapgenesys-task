"""
src/tools/get_metrics.py

Tool: get_metrics  version: 1.0

Retrieves time-series metrics for a given service from the synthetic metrics JSON.
Reads from data/metrics/<service>.json — no real infrastructure access.

Returns the last N data points for the requested metrics, along with
ISO-8601 timestamps generated from the file's window_start + granularity.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import structlog

from src.tools.tool_server import ExecutionContext, ToolDefinition

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TOOL_NAME: str = "get_metrics"
TOOL_VERSION: str = "1.0"

_METRICS_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data" / "metrics"

# ---------------------------------------------------------------------------
# JSON Schemas
# ---------------------------------------------------------------------------
INPUT_SCHEMA: dict = {
    "type": "object",
    "required": ["service", "last_n_minutes"],
    "properties": {
        "service": {
            "type": "string",
            "description": "Service name — must match a file in data/metrics/.",
        },
        "last_n_minutes": {
            "type": "integer",
            "minimum": 1,
            "maximum": 60,
            "description": "Return the last N minutes of data (1 data point = 1 minute).",
        },
        "metric_names": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Optional list of specific metric names to return. "
            "Omit to return all available metrics.",
        },
    },
    "additionalProperties": False,
}

OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "service": {"type": "string"},
        "metrics": {"type": "object"},
        "timestamps": {"type": "array", "items": {"type": "string"}},
        "data_points": {"type": "integer"},
        "window_start": {"type": "string"},
    },
}


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


async def _handler(context: ExecutionContext, params: dict) -> dict:
    """Read and return metrics time-series data for a service.

    Args:
        context: ExecutionContext (dry_run has no effect — read-only tool).
        params:  Validated dict: service, last_n_minutes, metric_names (optional).

    Returns:
        Dict with metrics values, generated timestamps, and window metadata.

    Raises:
        FileNotFoundError: If no metrics file exists for the requested service.
    """
    service: str = params["service"]
    last_n_minutes: int = params["last_n_minutes"]
    requested_metrics: list[str] | None = params.get("metric_names")

    metrics_file = _METRICS_DIR / f"{service}.json"
    if not metrics_file.exists():
        raise FileNotFoundError(
            f"No metrics file found for service '{service}'. "
            f"Expected: {metrics_file}. "
            f"Available: {[f.stem for f in _METRICS_DIR.glob('*.json')]}"
        )

    raw: dict = json.loads(metrics_file.read_text(encoding="utf-8"))

    total_points: int = raw["data_points"]
    n: int = min(last_n_minutes, total_points)
    window_start: datetime = datetime.fromisoformat(raw["window_start"].replace("Z", "+00:00"))
    granularity_sec: int = raw.get("granularity_sec", 60)

    # Select metrics — all or only those requested
    all_metrics: dict = raw["metrics"]
    if requested_metrics:
        selected = {k: v for k, v in all_metrics.items() if k in requested_metrics}
        missing = set(requested_metrics) - set(all_metrics.keys())
        if missing:
            logger.warning(
                "get_metrics_unknown_names",
                service=service,
                unknown=list(missing),
            )
    else:
        selected = all_metrics

    # Slice the last N values from each metric's values list
    start_idx: int = total_points - n
    result_metrics: dict[str, list[float]] = {}
    for metric_name, metric_body in selected.items():
        # Metric body can be a dict (with "values" key) or a plain list
        if isinstance(metric_body, dict):
            values: list = metric_body.get("values", [])
        else:
            values = metric_body
        result_metrics[metric_name] = values[start_idx:]

    # Generate ISO-8601 timestamps for each returned data point
    granularity = timedelta(seconds=granularity_sec)
    timestamps: list[str] = [
        (window_start + granularity * (start_idx + i)).isoformat() for i in range(n)
    ]

    logger.debug(
        "get_metrics_complete",
        service=service,
        n=n,
        metrics_returned=list(result_metrics.keys()),
    )

    return {
        "service": service,
        "metrics": result_metrics,
        "timestamps": timestamps,
        "data_points": n,
        "window_start": window_start.isoformat(),
        "granularity_sec": granularity_sec,
        "annotations": raw.get("annotations", []),
    }


# ---------------------------------------------------------------------------
# ToolDefinition
# ---------------------------------------------------------------------------
TOOL_DEFINITION = ToolDefinition(
    name=TOOL_NAME,
    version=TOOL_VERSION,
    description=(
        "Retrieve time-series metrics for a service. Returns last N minutes of "
        "data points with generated ISO-8601 timestamps. Read-only: no side effects."
    ),
    input_schema=INPUT_SCHEMA,
    output_schema=OUTPUT_SCHEMA,
    handler=_handler,
    env_scope=["production", "staging", "dev"],
)
