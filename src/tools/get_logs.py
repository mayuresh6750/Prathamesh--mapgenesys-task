"""
src/tools/get_logs.py

Tool: get_logs  version: 1.0

Retrieves filtered log lines from a synthetic service log file.
Reads from data/logs/<service>.log — no real infrastructure access.

Returns lines within the last N minutes of the latest timestamp found
in the log file (so the tool is always useful even on replayed incidents).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

import structlog

from src.tools.tool_server import ExecutionContext, ToolDefinition

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TOOL_NAME: str = "get_logs"
TOOL_VERSION: str = "1.0"

# data/logs/ is three directories above this file (project root / data / logs)
_LOG_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data" / "logs"

# Matches the log timestamp format: [2024-11-15T14:02:03Z]
_TS_PATTERN: re.Pattern[str] = re.compile(r"^\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\]")

# Map abbreviated level strings to what appears in the log lines
_LEVEL_ALIASES: dict[str, str] = {
    "WARNING": "WARN",
}

# ---------------------------------------------------------------------------
# JSON Schemas
# ---------------------------------------------------------------------------
INPUT_SCHEMA: dict = {
    "type": "object",
    "required": ["service", "timeframe_minutes"],
    "properties": {
        "service": {
            "type": "string",
            "description": "Service name — must match a file in data/logs/ (e.g. 'payment-service').",
        },
        "timeframe_minutes": {
            "type": "integer",
            "minimum": 1,
            "maximum": 60,
            "description": "Return lines from the last N minutes of the log's time window.",
        },
        "level": {
            "type": "string",
            "enum": ["DEBUG", "INFO", "WARN", "WARNING", "ERROR"],
            "description": "Optional: filter to only return lines matching this log level.",
        },
    },
    "additionalProperties": False,
}

OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "lines": {"type": "array", "items": {"type": "string"}},
        "total_lines": {"type": "integer"},
        "service": {"type": "string"},
        "timeframe_minutes": {"type": "integer"},
        "reference_time": {"type": "string"},
        "cutoff_time": {"type": "string"},
    },
}


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


async def _handler(context: ExecutionContext, params: dict) -> dict:
    """Read and filter log lines for a given service and time window.

    Args:
        context: ExecutionContext (dry_run flag has no effect — this is read-only).
        params:  Validated dict with keys: service, timeframe_minutes, level (optional).

    Returns:
        Dict with filtered log lines, counts, and time boundary metadata.

    Raises:
        FileNotFoundError: If no log file exists for the requested service.
    """
    service: str = params["service"]
    timeframe_minutes: int = params["timeframe_minutes"]
    level_filter: str | None = params.get("level")

    log_file = _LOG_DIR / f"{service}.log"
    if not log_file.exists():
        raise FileNotFoundError(
            f"No log file found for service '{service}'. "
            f"Expected: {log_file}. "
            f"Available: {[f.stem for f in _LOG_DIR.glob('*.log')]}"
        )

    raw_lines = log_file.read_text(encoding="utf-8").splitlines()

    # Parse each line's timestamp; skip comments and blank lines
    parsed: list[tuple[datetime, str]] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _TS_PATTERN.match(stripped)
        if match:
            ts = datetime.fromisoformat(match.group(1).replace("Z", "+00:00"))
            parsed.append((ts, stripped))

    if not parsed:
        return {
            "lines": [],
            "total_lines": 0,
            "service": service,
            "timeframe_minutes": timeframe_minutes,
            "reference_time": None,
            "cutoff_time": None,
        }

    # Use the latest timestamp as the synthetic "now" so replayed incidents work
    reference_time = max(ts for ts, _ in parsed)
    cutoff_time = reference_time - timedelta(minutes=timeframe_minutes)

    filtered = [line for ts, line in parsed if ts >= cutoff_time]

    # Optional level filter — normalise aliases (WARNING → WARN)
    if level_filter:
        normalised = _LEVEL_ALIASES.get(level_filter, level_filter)
        filtered = [
            line for line in filtered if f" {normalised} " in line or f" {normalised}\t" in line
        ]

    logger.debug(
        "get_logs_complete",
        service=service,
        timeframe_minutes=timeframe_minutes,
        total_lines_returned=len(filtered),
    )

    return {
        "lines": filtered,
        "total_lines": len(filtered),
        "service": service,
        "timeframe_minutes": timeframe_minutes,
        "reference_time": reference_time.isoformat(),
        "cutoff_time": cutoff_time.isoformat(),
    }


# ---------------------------------------------------------------------------
# ToolDefinition — imported by build_tool_server()
# ---------------------------------------------------------------------------
TOOL_DEFINITION = ToolDefinition(
    name=TOOL_NAME,
    version=TOOL_VERSION,
    description=(
        "Retrieve filtered log lines from a service's log file. "
        "Filters by the last N minutes of the log's own time window "
        "and optionally by log level. Read-only: no side effects."
    ),
    input_schema=INPUT_SCHEMA,
    output_schema=OUTPUT_SCHEMA,
    handler=_handler,
    env_scope=["production", "staging", "dev"],
)
