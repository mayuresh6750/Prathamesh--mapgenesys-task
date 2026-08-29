"""
src/observability/tracer.py

Concrete Tracer implementation that:
  1. Appends all events (legacy + rich) to traces/<run_id>/trace.jsonl.
  2. Provides trace_step() async context manager for rich step instrumentation.
  3. Aggregates the trace file into a TraceSummary after a run completes.
  4. Prints a formatted report using Rich (falls back to plain text if absent).

Design decisions:
  - emit() accepts BOTH the legacy TraceEvent from base_agent.py AND the new
    TraceEvent from trace_schema.py. Distinguished by presence of "trace_level"
    field. Both are serialised to JSONL.
  - Redaction happens in TraceEvent.model_post_init() for new events, and
    explicitly in emit() for legacy events.
  - _write_lock ensures no interleaved writes when multiple agents run
    concurrently (even though the current orchestrator is sequential).
  - Tracer failures are always logged + swallowed — never crash the workflow.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import structlog

from src.observability.trace_schema import (
    AgentStats,
    ToolCallRecord,
    TraceEvent,
    TraceLevel,
    TraceSummary,
    estimate_cost_usd,
    redact_dict,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# TraceContext — yielded by trace_step()
# ---------------------------------------------------------------------------


class TraceContext:
    """Mutable context object yielded inside a trace_step() block.

    Callers use this to attach decisions, rejected alternatives, and
    token counts to the auto-generated TraceEvent.

    Example::

        async with tracer.trace_step("planner", "decompose_incident") as ctx:
            result = await _call_llm(...)
            ctx.record_decision("Chose DB investigation first — highest confidence")
            ctx.record_rejected("Memory leak hypothesis — no supporting metrics")
            ctx.set_llm_tokens(response.total_tokens)
    """

    def __init__(
        self,
        agent_name: str,
        step_name: str,
        run_id: str,
    ) -> None:
        self.agent_name: str = agent_name
        self.step_name: str = step_name
        self.run_id: str = run_id
        self.decisions: list[str] = []
        self.rejected_alternatives: list[str] = []
        self.inputs: dict[str, Any] = {}
        self.outputs: dict[str, Any] = {}
        self._llm_tokens: int | None = None
        self._error: str | None = None

    def record_decision(self, decision: str) -> None:
        """Record a decision made during this step.

        Args:
            decision: Human-readable decision with rationale.
        """
        self.decisions.append(decision)

    def record_rejected(self, alternative: str) -> None:
        """Record an alternative that was considered and rejected.

        Args:
            alternative: Description of the rejected option with reason.
        """
        self.rejected_alternatives.append(alternative)

    def set_inputs(self, inputs: dict[str, Any]) -> None:
        """Set the step's inputs (will be auto-redacted on emit).

        Args:
            inputs: Dict of input parameters for this step.
        """
        self.inputs = inputs

    def set_outputs(self, outputs: dict[str, Any]) -> None:
        """Set the step's outputs (will be auto-redacted on emit).

        Args:
            outputs: Dict of output values from this step.
        """
        self.outputs = outputs

    def set_llm_tokens(self, total_tokens: int) -> None:
        """Record LLM token usage for cost estimation.

        Args:
            total_tokens: Input + output tokens combined.
        """
        self._llm_tokens = total_tokens

    def _set_error(self, error: str) -> None:
        """Internal: called by trace_step() on exception."""
        self._error = error


# ---------------------------------------------------------------------------
# Null context — returned when tracer has no trace_step() capability
# ---------------------------------------------------------------------------


class _NullTraceContext:
    """No-op context for tests/mocks that don't inject a full Tracer."""

    def record_decision(self, _: str) -> None:
        pass  # noqa: E704

    def record_rejected(self, _: str) -> None:
        pass  # noqa: E704

    def set_inputs(self, _: dict) -> None:
        pass  # noqa: E704

    def set_outputs(self, _: dict) -> None:
        pass  # noqa: E704

    def set_llm_tokens(self, _: int) -> None:
        pass  # noqa: E704


# ---------------------------------------------------------------------------
# Tracer
# ---------------------------------------------------------------------------


class Tracer:
    """Structured observability tracer for the Mini Agentic AI Platform.

    Creates ``traces/<run_id>/trace.jsonl`` on construction and appends
    a JSON line for each emitted event. Thread-safe for concurrent agents
    via asyncio.Lock.

    Usage::

        tracer = Tracer(run_id="abc-123", output_dir="./traces")

        # Legacy emit (base_agent._emit_trace calls this)
        await tracer.emit(legacy_trace_event)

        # Rich step instrumentation
        async with tracer.trace_step("planner", "decompose") as ctx:
            ctx.record_decision("Chose DB hypothesis first")

        summary = tracer.generate_summary()
        tracer.print_trace_report()
    """

    def __init__(self, run_id: str, output_dir: str = "./traces") -> None:
        """Initialise the tracer and create the trace file.

        Args:
            run_id:     The workflow run UUID. Used as the sub-directory name.
            output_dir: Root directory for all trace files.
        """
        self.run_id: str = run_id
        self._trace_dir: Path = Path(output_dir) / run_id
        self._trace_dir.mkdir(parents=True, exist_ok=True)
        self._trace_file: Path = self._trace_dir / "trace.jsonl"
        self._write_lock: asyncio.Lock = asyncio.Lock()
        self._log = logger.bind(run_id=run_id)

    # ------------------------------------------------------------------
    # emit() — accepts both legacy and new TraceEvent types
    # ------------------------------------------------------------------

    async def emit(self, event: Any) -> None:
        """Append a trace event to trace.jsonl.

        Accepts BOTH the legacy ``TraceEvent`` from ``base_agent.py`` (which
        has ``level``, ``agent``, ``event_type`` fields) and the new
        ``TraceEvent`` from ``trace_schema.py`` (which has ``trace_level``,
        ``agent_name``, ``step_name`` fields).

        Distinguishes them by the presence of ``trace_level`` on the model.
        Redacts both types before writing.

        Args:
            event: A Pydantic BaseModel representing a trace event.
        """
        try:
            raw: dict = event.model_dump(mode="json")

            # Discriminator: new-style events have "trace_level"
            if "trace_level" in raw:
                # New-style TraceEvent — inputs/outputs already redacted by
                # model_post_init(); redact metadata for safety
                raw["metadata"] = redact_dict(raw.get("metadata", {}))
            else:
                # Legacy TraceEvent (base_agent.py) — redact data dict
                raw["data"] = redact_dict(raw.get("data", {}))
                raw["_schema"] = "legacy"  # discriminator for generate_summary()

            line = json.dumps(raw, default=str) + "\n"

            async with self._write_lock:
                self._trace_file.write_text(
                    (
                        self._trace_file.read_text(encoding="utf-8")
                        if self._trace_file.exists()
                        else ""
                    )
                    + line,
                    encoding="utf-8",
                )

            # Mirror to structlog at appropriate level
            level = raw.get("trace_level", raw.get("level", "agent"))
            if raw.get("error"):
                self._log.error("trace_event", **_log_fields(raw))
            elif level == "tool_call":
                self._log.debug("trace_event", **_log_fields(raw))
            else:
                self._log.debug("trace_event", **_log_fields(raw))

        except Exception as exc:
            # Trace failures must NEVER propagate — just log and continue
            self._log.warning("tracer_emit_failed", error=str(exc))

    # ------------------------------------------------------------------
    # trace_step() — async context manager
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def trace_step(
        self,
        agent_name: str,
        step_name: str,
        inputs: dict[str, Any] | None = None,
    ) -> AsyncIterator[TraceContext]:
        """Auto-timed async context manager for a logical agent step.

        Emits one STEP-level TraceEvent on exit with:
          - duration_ms (auto-measured)
          - decisions and rejected_alternatives recorded via TraceContext
          - llm_tokens_used and estimated_cost_usd (if set via ctx)
          - error field set if an exception was raised inside the block

        Args:
            agent_name: Name of the emitting agent (e.g. 'planner').
            step_name:  Name of the logical step (e.g. 'decompose_incident').
            inputs:     Optional input dict to record (will be redacted).

        Yields:
            TraceContext — use to record decisions and rejected alternatives.

        Example::

            async with tracer.trace_step("planner", "decompose") as ctx:
                result = await llm_call()
                ctx.record_decision("Chose DB hypothesis first")
                ctx.record_rejected("Memory leak — no metric evidence")
        """
        ctx = TraceContext(
            agent_name=agent_name,
            step_name=step_name,
            run_id=self.run_id,
        )
        if inputs:
            ctx.set_inputs(inputs)

        t0 = time.monotonic()
        error_str: str | None = None

        try:
            yield ctx
        except Exception as exc:
            error_str = str(exc)
            ctx._set_error(error_str)
            raise
        finally:
            duration_ms = (time.monotonic() - t0) * 1_000.0
            tokens = ctx._llm_tokens
            event = TraceEvent(
                trace_level=TraceLevel.STEP,
                run_id=self.run_id,
                agent_name=agent_name,
                step_name=step_name,
                duration_ms=round(duration_ms, 2),
                inputs=ctx.inputs,
                outputs=ctx.outputs,
                decisions=ctx.decisions,
                rejected_alternatives=ctx.rejected_alternatives,
                llm_tokens_used=tokens,
                estimated_cost_usd=estimate_cost_usd(tokens) if tokens is not None else None,
                error=error_str,
                metadata={"agent": agent_name, "step": step_name},
            )
            await self.emit(event)

    # ------------------------------------------------------------------
    # emit_tool_call() — convenience for ToolServer
    # ------------------------------------------------------------------

    async def emit_tool_call(
        self,
        tool_name: str,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        duration_ms: float,
        success: bool,
        agent_name: str | None = None,
        error: str | None = None,
    ) -> None:
        """Emit a TOOL_CALL level event from the ToolServer.

        Args:
            tool_name:   Registered tool name.
            inputs:      Tool input params (will be redacted).
            outputs:     Tool output data (will be redacted).
            duration_ms: Execution duration in milliseconds.
            success:     Whether the tool call succeeded.
            agent_name:  Requesting agent name (from ExecutionContext).
            error:       Error message if success=False.
        """
        event = TraceEvent(
            trace_level=TraceLevel.TOOL_CALL,
            run_id=self.run_id,
            agent_name=agent_name,
            tool_name=tool_name,
            duration_ms=round(duration_ms, 2),
            inputs=inputs,
            outputs=outputs if success else {},
            error=error,
            metadata={"success": success},
        )
        await self.emit(event)

    # ------------------------------------------------------------------
    # generate_summary() — read trace.jsonl and aggregate
    # ------------------------------------------------------------------

    def generate_summary(self) -> TraceSummary:
        """Read trace.jsonl and aggregate into a TraceSummary.

        Handles both legacy (_schema=legacy) and new (trace_level present)
        events. Called after the run completes — purely synchronous read.

        Returns:
            TraceSummary with per-agent breakdowns, token counts, and decisions.
        """
        if not self._trace_file.exists():
            return TraceSummary(run_id=self.run_id)

        events: list[dict] = []
        for line in self._trace_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

        summary = TraceSummary(run_id=self.run_id)
        per_agent: dict[str, AgentStats] = {}

        for evt in events:
            is_legacy = evt.get("_schema") == "legacy"

            if is_legacy:
                summary.total_legacy_events += 1
                # Extract token data from legacy llm.call.complete events
                if evt.get("event_type") == "llm.call.complete":
                    data = evt.get("data", {})
                    tokens = data.get("input_tokens", 0) + data.get("output_tokens", 0)
                    summary.total_llm_tokens += tokens
                    agent = evt.get("agent", "unknown")
                    stats = per_agent.setdefault(agent, AgentStats(agent_name=agent))
                    stats.llm_tokens += tokens
                continue

            # New-style STEP events
            summary.total_new_events += 1
            level = evt.get("trace_level", "")
            agent = evt.get("agent_name") or "unknown"
            duration = evt.get("duration_ms") or 0.0
            tokens = evt.get("llm_tokens_used") or 0

            if level == TraceLevel.STEP.value:
                stats = per_agent.setdefault(agent, AgentStats(agent_name=agent))
                stats.total_duration_ms += duration
                stats.n_steps += 1
                summary.total_duration_ms += duration

                decisions: list[str] = evt.get("decisions", [])
                rejected: list[str] = evt.get("rejected_alternatives", [])
                stats.n_decisions += len(decisions)
                stats.n_rejected_alternatives += len(rejected)
                summary.all_decisions.extend(decisions)
                summary.all_rejected_alternatives.extend(rejected)

                if tokens:
                    summary.total_llm_tokens += tokens
                    stats.llm_tokens += tokens

                if evt.get("error"):
                    summary.errors.append(f"[{agent}/{evt.get('step_name', '?')}] {evt['error']}")

            elif level == TraceLevel.TOOL_CALL.value:
                summary.tool_call_records.append(
                    ToolCallRecord(
                        tool_name=evt.get("tool_name", "unknown"),
                        success=evt.get("metadata", {}).get("success", True),
                        duration_ms=duration or None,
                        agent_name=agent if agent != "unknown" else None,
                        error=evt.get("error"),
                    )
                )

        summary.per_agent_stats = per_agent
        summary.estimated_cost_usd = estimate_cost_usd(summary.total_llm_tokens)
        return summary

    # ------------------------------------------------------------------
    # print_trace_report() — Rich-formatted console output
    # ------------------------------------------------------------------

    def print_trace_report(self) -> None:
        """Print a formatted trace report to the console.

        Uses the Rich library if available; falls back to plain-text output.
        """
        summary = self.generate_summary()

        try:
            from rich import box
            from rich.console import Console
            from rich.panel import Panel
            from rich.table import Table
            from rich.tree import Tree

            _print_rich_report(summary, Console())
        except ImportError:
            _print_plain_report(summary)


# ---------------------------------------------------------------------------
# Rich report printer
# ---------------------------------------------------------------------------


def _print_rich_report(summary: TraceSummary, console: Any) -> None:
    """Print a Rich-formatted trace report."""
    from rich import box
    from rich.panel import Panel
    from rich.table import Table
    from rich.tree import Tree

    # ── Header ────────────────────────────────────────────────────────
    console.print(
        Panel(
            f"[bold cyan]Run ID:[/] {summary.run_id}\n"
            f"[bold cyan]Total Duration:[/] {summary.total_duration_ms:.0f} ms\n"
            f"[bold cyan]LLM Tokens:[/] {summary.total_llm_tokens:,} "
            f"(~${summary.estimated_cost_usd:.4f} USD)\n"
            f"[bold cyan]Events:[/] {summary.total_new_events} rich + "
            f"{summary.total_legacy_events} legacy",
            title="[bold white]🔍 Workflow Trace Summary[/]",
            border_style="cyan",
        )
    )

    # ── Per-agent timeline table ───────────────────────────────────────
    table = Table(
        title="Agent Contributions",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Agent", style="cyan", no_wrap=True)
    table.add_column("Steps", justify="right")
    table.add_column("Duration (ms)", justify="right")
    table.add_column("LLM Tokens", justify="right")
    table.add_column("Decisions", justify="right")
    table.add_column("Rejected", justify="right")

    for agent_name, stats in summary.per_agent_stats.items():
        table.add_row(
            agent_name,
            str(stats.n_steps),
            f"{stats.total_duration_ms:.0f}",
            f"{stats.llm_tokens:,}",
            str(stats.n_decisions),
            str(stats.n_rejected_alternatives),
        )

    console.print(table)

    # ── Decision tree ──────────────────────────────────────────────────
    if summary.all_decisions:
        tree = Tree("🧠 [bold]Decisions Made[/]")
        for dec in summary.all_decisions:
            tree.add(f"[green]✓[/] {dec[:120]}")
        console.print(tree)

    if summary.all_rejected_alternatives:
        tree = Tree("🚫 [bold]Alternatives Rejected[/]")
        for alt in summary.all_rejected_alternatives:
            tree.add(f"[red]✗[/] {alt[:120]}")
        console.print(tree)

    # ── Tool calls ─────────────────────────────────────────────────────
    if summary.tool_call_records:
        tool_table = Table(
            title="Tool Calls",
            box=box.SIMPLE_HEAVY,
            show_header=True,
            header_style="bold yellow",
        )
        tool_table.add_column("Tool", style="yellow")
        tool_table.add_column("Agent")
        tool_table.add_column("Duration (ms)", justify="right")
        tool_table.add_column("Status", justify="center")

        for tc in summary.tool_call_records:
            status = "[green]✅ OK[/]" if tc.success else "[red]❌ FAIL[/]"
            tool_table.add_row(
                tc.tool_name,
                tc.agent_name or "—",
                f"{tc.duration_ms:.0f}" if tc.duration_ms else "—",
                status,
            )
        console.print(tool_table)

    # ── Errors ─────────────────────────────────────────────────────────
    if summary.errors:
        for err in summary.errors:
            console.print(f"[bold red]ERROR:[/] {err}")

    console.print(f"\n[dim]Trace file: [/]{summary.run_id}/trace.jsonl\n")


def _print_plain_report(summary: TraceSummary) -> None:
    """Fallback plain-text trace report (no Rich dependency)."""
    sep = "=" * 70
    print(f"\n{sep}")
    print("WORKFLOW TRACE SUMMARY")
    print(f"{sep}")
    print(f"Run ID:         {summary.run_id}")
    print(f"Total Duration: {summary.total_duration_ms:.0f} ms")
    print(f"LLM Tokens:     {summary.total_llm_tokens:,} (~${summary.estimated_cost_usd:.4f} USD)")
    print(f"Events:         {summary.total_new_events} rich + {summary.total_legacy_events} legacy")

    if summary.per_agent_stats:
        print("\nAgent Contributions:")
        for agent, stats in summary.per_agent_stats.items():
            print(
                f"  {agent}: {stats.n_steps} steps, "
                f"{stats.total_duration_ms:.0f}ms, {stats.llm_tokens:,} tokens, "
                f"{stats.n_decisions} decisions"
            )

    if summary.all_decisions:
        print("\nDecisions Made:")
        for d in summary.all_decisions:
            print(f"  + {d[:100]}")

    if summary.all_rejected_alternatives:
        print("\nAlternatives Rejected:")
        for r in summary.all_rejected_alternatives:
            print(f"  - {r[:100]}")

    if summary.tool_call_records:
        print("\nTool Calls:")
        for tc in summary.tool_call_records:
            status = "OK" if tc.success else "FAIL"
            print(
                f"  [{status}] {tc.tool_name} ({tc.duration_ms:.0f}ms)"
                if tc.duration_ms
                else f"  [{status}] {tc.tool_name}"
            )

    if summary.errors:
        print("\nErrors:")
        for e in summary.errors:
            print(f"  ERROR: {e}")

    print(f"\nTrace file: {summary.run_id}/trace.jsonl")
    print(f"{sep}\n")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _log_fields(raw: dict) -> dict[str, Any]:
    """Extract compact structlog fields from a raw event dict."""
    return {
        "event_id": raw.get("event_id", "")[:8],
        "level": raw.get("trace_level", raw.get("level", "?")),
        "agent": raw.get("agent_name", raw.get("agent", "?")),
        "step": raw.get("step_name", raw.get("event_type", "?")),
    }
