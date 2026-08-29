"""
src/tools/tool_server.py

MCP-style local ToolServer for the Mini Agentic AI Platform.

Architecture rule: Agents NEVER call raw SDKs or file I/O directly.
All infrastructure actions go through this server, which provides:
  - JSON Schema validation of every input
  - ExecutionContext enforcement (environment scope, tenant scope)
  - Dry-run mode (simulate without side effects)
  - Structured ToolResult envelope for every call
  - Full tool registry with discovery via list_tools()

Every tool is versioned (name + version). Changing a tool's behaviour
means bumping the version string, not silently modifying the handler.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any

import jsonschema
import structlog
from pydantic import BaseModel, ConfigDict, Field

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Type alias for tool handler callables
# ---------------------------------------------------------------------------
ToolHandler = Callable[["ExecutionContext", dict[str, Any]], Awaitable[dict[str, Any]]]


# ---------------------------------------------------------------------------
# Pydantic models — public API surface of the tool layer
# ---------------------------------------------------------------------------


class ExecutionContext(BaseModel):
    """Runtime context that must accompany every tool call.

    Agents construct and pass this to ToolServer.execute(). The server
    uses it to enforce environment scope, tenant scope, and dry-run mode.
    """

    tenant_id: str = Field(
        description="Tenant identifier — used for tenant-scoped tool access control.",
    )
    environment: str = Field(
        description="Target environment: 'production' | 'staging' | 'dev'.",
    )
    requesting_agent: str = Field(
        description="Name of the agent making this tool call (e.g. 'infra', 'investigator').",
    )
    trace_id: str = Field(
        description="Trace/correlation ID for linking this tool call to a workflow run.",
    )
    dry_run: bool = Field(
        default=False,
        description=(
            "If True, the tool simulates the action without producing side effects. "
            "Tools must honour this flag — dry_run=True must never modify state."
        ),
    )


class ToolError(BaseModel):
    """Structured error envelope for failed tool executions."""

    code: str = Field(
        description=(
            "Machine-readable error code. Standard values: "
            "'VALIDATION_ERROR' | 'PERMISSION_DENIED' | 'NOT_FOUND' | 'EXECUTION_ERROR'."
        ),
    )
    message: str = Field(
        description="Human-readable error description.",
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional structured context (schema paths, allowed values, etc.).",
    )


class ToolResult(BaseModel):
    """Uniform result envelope for every tool execution.

    Always returned by ToolServer.execute() regardless of success or failure.
    Agents must check result.success before using result.data.
    """

    tool_name: str = Field(description="Name of the tool that was invoked.")
    tool_version: str = Field(description="Version of the tool that was invoked.")
    success: bool = Field(description="True if the tool executed without error.")
    data: dict[str, Any] | None = Field(
        default=None,
        description="Tool output payload on success. None on failure.",
    )
    error: ToolError | None = Field(
        default=None,
        description="Structured error on failure. None on success.",
    )
    execution_time_ms: float = Field(
        description="Wall-clock time from dispatch to completion, in milliseconds.",
    )
    dry_run: bool = Field(
        description="Mirrors ExecutionContext.dry_run — confirms whether this was a simulation.",
    )


class ToolDefinition(BaseModel):
    """Full specification of a registered tool.

    The handler callable is an async function with signature::

        async def my_tool(context: ExecutionContext, params: dict) -> dict

    Pydantic arbitrary_types_allowed is required because callables are
    not natively serialisable.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(description="Unique tool name used as the registry lookup key.")
    version: str = Field(description="Semantic version string, e.g. '1.0'.")
    description: str = Field(description="Human-readable description of what this tool does.")
    input_schema: dict[str, Any] = Field(
        description="JSON Schema dict used to validate caller-supplied params.",
    )
    output_schema: dict[str, Any] = Field(
        description="JSON Schema dict describing the shape of a successful result.data.",
    )
    handler: ToolHandler = Field(
        description=(
            "Async callable: (context: ExecutionContext, params: dict) -> dict. "
            "Must honour context.dry_run."
        ),
    )
    env_scope: list[str] = Field(
        default_factory=lambda: ["production", "staging", "dev"],
        description=(
            "Environments in which this tool is permitted to execute. "
            "ExecutionContext.environment must be in this list."
        ),
    )
    tenant_scope: list[str] | None = Field(
        default=None,
        description="Tenant IDs permitted to use this tool. None means all tenants allowed.",
    )
    agent_scope: list[str] = Field(
        default_factory=lambda: ["investigator", "infra", "orchestrator", "verifier"],
        description="Agent roles permitted to use this tool.",
    )


# ---------------------------------------------------------------------------
# ToolServer
# ---------------------------------------------------------------------------


class ToolServer:
    """Central registry and execution engine for all platform tools.

    Usage::

        server = ToolServer()
        server.register_tool(ToolDefinition(name="get_logs", ...))
        result = await server.execute("get_logs", params, context)

    All infrastructure actions MUST route through this server.
    Agents must never call file I/O, SDKs, or subprocess directly.
    """

    def __init__(self, tracer: Any | None = None) -> None:
        """Initialise an empty tool registry.

        Args:
            tracer: Optional Tracer instance. If provided, every execute() call
                    emits a TOOL_CALL level TraceEvent to the trace JSONL.
                    Accepts any object with an emit_tool_call() coroutine.
        """
        self._registry: dict[str, ToolDefinition] = {}
        self._tracer = tracer  # Optional[Tracer] — set to None in tests that don't need tracing
        self._log = structlog.get_logger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_tool(self, tool_def: ToolDefinition) -> None:
        """Register a tool definition in the server's registry.

        Overwrites any existing registration with the same name (useful for
        upgrading tool versions at startup without restarting the server).

        Args:
            tool_def: The complete ToolDefinition to register.
        """
        self._registry[tool_def.name] = tool_def
        self._log.info(
            "tool_registered",
            name=tool_def.name,
            version=tool_def.version,
        )

    def list_tools(self) -> list[ToolDefinition]:
        """Return all registered tool definitions.

        Used by agents to discover available tools at workflow start.

        Returns:
            List of all registered ToolDefinition objects.
        """
        return list(self._registry.values())

    # ------------------------------------------------------------------
    # Param validation (no handler invocation)
    # ------------------------------------------------------------------

    def validate_params(
        self,
        tool_name: str,
        params: dict[str, Any],
    ) -> tuple[bool, str]:
        """Validate tool existence and params against input_schema — no handler called.

        Used by InfraAgent to pre-screen proposed actions before submitting them
        to the Verifier. Runs pipeline steps 1 and 4 only.

        Args:
            tool_name: Name of the registered tool.
            params:    Proposed input parameters.

        Returns:
            (valid: bool, message: str) — message is empty string when valid,
            or a human-readable error description when invalid.
        """
        if tool_name not in self._registry:
            return False, f"Tool '{tool_name}' is not registered. Known: {list(self._registry)}"
        tool_def = self._registry[tool_name]
        try:
            jsonschema.validate(instance=params, schema=tool_def.input_schema)
            return True, ""
        except jsonschema.ValidationError as exc:
            return False, f"Schema validation failed: {exc.message}"

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def execute(
        self,
        tool_name: str,
        params: dict[str, Any],
        context: ExecutionContext,
    ) -> ToolResult:
        """Validate and execute a registered tool.

        Execution pipeline:
          1. Tool existence check → NOT_FOUND
          2. Environment scope check → PERMISSION_DENIED
          3. Tenant scope check → PERMISSION_DENIED
          4. JSON Schema validation of params → VALIDATION_ERROR
          5. Handler invocation → EXECUTION_ERROR on exception
          6. Wrap result in ToolResult envelope

        Args:
            tool_name: Name of the registered tool to invoke.
            params:    Input parameters (validated against input_schema).
            context:   ExecutionContext with environment, tenant, dry_run.

        Returns:
            ToolResult — always returned, never raises. Check result.success.
        """
        t0 = time.monotonic()
        log = self._log.bind(
            tool=tool_name,
            env=context.environment,
            agent=context.requesting_agent,
            dry_run=context.dry_run,
        )

        # ── 1. Tool existence ──────────────────────────────────────────
        if tool_name not in self._registry:
            log.warning("tool_not_found")
            return ToolResult(
                tool_name=tool_name,
                tool_version="unknown",
                success=False,
                data=None,
                error=ToolError(
                    code="NOT_FOUND",
                    message=f"Tool '{tool_name}' is not registered in the ToolServer.",
                    details={"registered_tools": list(self._registry.keys())},
                ),
                execution_time_ms=0.0,
                dry_run=context.dry_run,
            )

        tool_def = self._registry[tool_name]

        # ── 2. Environment scope ───────────────────────────────────────
        if context.environment not in tool_def.env_scope:
            log.warning(
                "tool_env_permission_denied",
                allowed=tool_def.env_scope,
            )
            return ToolResult(
                tool_name=tool_name,
                tool_version=tool_def.version,
                success=False,
                data=None,
                error=ToolError(
                    code="PERMISSION_DENIED",
                    message=(
                        f"Tool '{tool_name}' is not permitted in "
                        f"'{context.environment}' environment."
                    ),
                    details={"allowed_environments": tool_def.env_scope},
                ),
                execution_time_ms=0.0,
                dry_run=context.dry_run,
            )

        # ── 3. Tenant scope ────────────────────────────────────────────
        if tool_def.tenant_scope is not None and context.tenant_id not in tool_def.tenant_scope:
            log.warning("tool_tenant_permission_denied")
            return ToolResult(
                tool_name=tool_name,
                tool_version=tool_def.version,
                success=False,
                data=None,
                error=ToolError(
                    code="PERMISSION_DENIED",
                    message=f"Tenant '{context.tenant_id}' is not permitted to use '{tool_name}'.",
                    details={},
                ),
                execution_time_ms=0.0,
                dry_run=context.dry_run,
            )

        # ── 3.5 Agent scope ─────────────────────────────────────────────
        if context.requesting_agent not in tool_def.agent_scope:
            log.warning("tool_agent_permission_denied", agent=context.requesting_agent)
            return ToolResult(
                tool_name=tool_name,
                tool_version=tool_def.version,
                success=False,
                data=None,
                error=ToolError(
                    code="PERMISSION_DENIED",
                    message=f"Agent '{context.requesting_agent}' is not permitted to use '{tool_name}'.",
                    details={"allowed_agents": tool_def.agent_scope},
                ),
                execution_time_ms=0.0,
                dry_run=context.dry_run,
            )

        # ── 4. JSON Schema validation ─────────────────────────────────
        try:
            jsonschema.validate(instance=params, schema=tool_def.input_schema)
        except jsonschema.ValidationError as exc:
            log.warning("tool_validation_error", error=exc.message)
            return ToolResult(
                tool_name=tool_name,
                tool_version=tool_def.version,
                success=False,
                data=None,
                error=ToolError(
                    code="VALIDATION_ERROR",
                    message=exc.message,
                    details={
                        "path": list(exc.path),
                        "schema_path": list(exc.schema_path),
                        "validator": exc.validator,
                    },
                ),
                execution_time_ms=round((time.monotonic() - t0) * 1_000, 2),
                dry_run=context.dry_run,
            )

        # ── 5. Handler invocation ─────────────────────────────────────
        log.info("tool_executing")
        try:
            result_data = await tool_def.handler(context, params)
            elapsed = round((time.monotonic() - t0) * 1_000, 2)
            log.info("tool_success", elapsed_ms=elapsed)
            result = ToolResult(
                tool_name=tool_name,
                tool_version=tool_def.version,
                success=True,
                data=result_data,
                error=None,
                execution_time_ms=elapsed,
                dry_run=context.dry_run,
            )
            # Emit TOOL_CALL trace (non-blocking, never fails the workflow)
            if self._tracer is not None:
                try:
                    await self._tracer.emit_tool_call(
                        tool_name=tool_name,
                        inputs=params,
                        outputs=result_data or {},
                        duration_ms=elapsed,
                        success=True,
                        agent_name=context.requesting_agent,
                    )
                except Exception:
                    pass  # Trace failure must never propagate
            return result

        except FileNotFoundError as exc:
            elapsed = round((time.monotonic() - t0) * 1_000, 2)
            log.warning("tool_not_found_error", error=str(exc))
            if self._tracer is not None:
                try:
                    await self._tracer.emit_tool_call(
                        tool_name=tool_name,
                        inputs=params,
                        outputs={},
                        duration_ms=elapsed,
                        success=False,
                        agent_name=context.requesting_agent,
                        error=str(exc),
                    )
                except Exception:
                    pass
            return ToolResult(
                tool_name=tool_name,
                tool_version=tool_def.version,
                success=False,
                data=None,
                error=ToolError(
                    code="NOT_FOUND",
                    message=str(exc),
                    details={},
                ),
                execution_time_ms=elapsed,
                dry_run=context.dry_run,
            )

        except Exception as exc:
            elapsed = round((time.monotonic() - t0) * 1_000, 2)
            log.error("tool_execution_error", error=str(exc), exc_info=True)
            return ToolResult(
                tool_name=tool_name,
                tool_version=tool_def.version,
                success=False,
                data=None,
                error=ToolError(
                    code="EXECUTION_ERROR",
                    message=str(exc),
                    details={"exception_type": type(exc).__name__},
                ),
                execution_time_ms=elapsed,
                dry_run=context.dry_run,
            )
