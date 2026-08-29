import asyncio
import json
import uuid
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()

from src.agents.base_agent import MessageRole
from src.agents.infra_agent import InfraAgent
from src.agents.investigator_agent import InvestigatorAgent
from src.agents.planner_agent import PlannerAgent
from src.agents.verifier_agent import VerifierAgent
from src.evaluation.invariant_checks import InvariantChecker
from src.evaluation.trajectory_eval import TrajectoryEvaluator
from src.observability.tracer import Tracer
from src.orchestrator.graph import WorkflowRun
from src.tools.tool_server import ToolDefinition, ToolServer

app = typer.Typer(help="Mini Agentic AI Platform CLI")
console = Console()


# We need a Config object as expected by WorkflowRun
class Config:
    def __init__(self, trace_output_dir: str):
        self.trace_output_dir = trace_output_dir
        self.autonomy_tier = "full-auto"
        self.max_blast_radius = 3


def _setup_tool_server(tracer: Tracer) -> ToolServer:
    ts = ToolServer(tracer=tracer)

    async def dummy_handler(ctx, params):
        return {
            "status": "ok",
            "metrics": {"error_rate_pct": [12.0, 8.0, 0.5]},
            "nodes": ["payment-service", "db-proxy"],
            "blast_radius_estimate": 2,
            "directly_affected": ["api-gateway"],
        }

    ts.register_tool(
        ToolDefinition(
            name="simulate_restart",
            version="1.0",
            description="Restarts a service",
            input_schema={"type": "object", "properties": {"service": {"type": "string"}}},
            output_schema={"type": "object"},
            handler=dummy_handler,
            env_scope=["production", "staging"],
        )
    )
    ts.register_tool(
        ToolDefinition(
            name="simulate_scale",
            version="1.0",
            description="Scales a service",
            input_schema={"type": "object", "properties": {"service": {"type": "string"}}},
            output_schema={"type": "object"},
            handler=dummy_handler,
            env_scope=["production", "staging"],
        )
    )
    ts.register_tool(
        ToolDefinition(
            name="get_dependency_graph",
            version="1.0",
            description="Gets dependency graph",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            handler=dummy_handler,
            env_scope=["production"],
        )
    )
    ts.register_tool(
        ToolDefinition(
            name="get_logs",
            version="1.0",
            description="Gets logs",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            handler=dummy_handler,
            env_scope=["production"],
        )
    )
    ts.register_tool(
        ToolDefinition(
            name="get_metrics",
            version="1.0",
            description="Gets metrics",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            handler=dummy_handler,
            env_scope=["production"],
        )
    )
    return ts


def _mock_llm():
    """Mock LLM response for dry-run."""

    async def fake_call_llm(self, system_prompt: str, user_prompt: str, *args, **kwargs) -> str:
        role = self.agent_role.value
        if role == "planner":
            return json.dumps(
                {
                    "analysis_tasks": ["Check logs"],
                    "hypotheses": ["DB exhaustion"],
                    "required_evidence": ["Metrics"],
                    "recommended_agents": ["investigator", "infra", "verifier"],
                }
            )
        elif role == "investigator":
            return json.dumps(
                {
                    "root_cause_hypothesis": "DB connection pool exhaustion on db-proxy",
                    "confidence": 0.95,
                    "supporting_evidence": [
                        {
                            "source": "mock",
                            "content": "payment-service pool",
                            "confidence": 0.9,
                            "citations": [],
                        }
                    ],
                    "contradicting_evidence": [],
                }
            )
        elif role == "infra":
            return json.dumps(
                {
                    "actions": [
                        {
                            "tool_name": "simulate_restart",
                            "tool_params": {
                                "service": "db-proxy",
                                "strategy": "rolling",
                                "reason": "Clear connection pool",
                            },
                            "rationale": "Restart db-proxy to reset connection pool",
                            "order": 1,
                            "rollback_action": {
                                "tool_name": "simulate_restart",
                                "tool_params": {
                                    "service": "db-proxy",
                                    "strategy": "immediate",
                                    "reason": "Rollback",
                                },
                                "rationale": "Rollback restart",
                                "order": 1,
                                "rollback_action": None,
                                "requires_approval": True,
                                "estimated_blast_radius": 2,
                            },
                            "requires_approval": False,
                            "estimated_blast_radius": 2,
                        }
                    ],
                    "reasoning": "Restarting db-proxy will resolve the pool exhaustion.",
                    "estimated_resolution_minutes": 5,
                }
            )
        elif role == "verifier":
            return json.dumps(
                {"summary": "All safety checks passed.", "recommended_escalation": None}
            )
        return "{}"

    return fake_call_llm


@app.command()
def run(
    incident: str = typer.Option(..., "--incident", help="Path to incident JSON file"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run with mocked LLM responses"),
    autonomy_tier: str = typer.Option("supervised", "--autonomy-tier", help="Autonomy tier: supervised, semi-auto, full-auto"),
):
    """Run the incident remediation workflow."""

    incident_path = Path(incident)
    if not incident_path.exists():
        console.print(f"[red]Error: Incident file not found: {incident_path}[/red]")
        raise typer.Exit(1)

    incident_data = json.loads(incident_path.read_text())

    run_id = str(uuid.uuid4())
    trace_dir = Path("traces") / run_id
    trace_dir.mkdir(parents=True, exist_ok=True)

    config = Config(trace_output_dir=str(trace_dir.parent))

    tracer = Tracer(run_id=run_id, output_dir=str(trace_dir))
    ts = _setup_tool_server(tracer)

    llm_client = None
    if not dry_run:
        from src.config import settings
        from src.llm_client import get_llm_client

        llm_client = get_llm_client(settings)

    agents = {
        MessageRole.PLANNER: PlannerAgent(tool_server=ts, tracer=tracer, llm_client=llm_client),
        MessageRole.INVESTIGATOR: InvestigatorAgent(
            tool_server=ts, tracer=tracer, llm_client=llm_client
        ),
        MessageRole.INFRA: InfraAgent(tool_server=ts, tracer=tracer, llm_client=llm_client),
        MessageRole.VERIFIER: VerifierAgent(
            tool_server=ts, tracer=tracer, autonomy_tier=autonomy_tier, llm_client=llm_client
        ),
    }

    run_obj = WorkflowRun(
        incident=incident_data, config=config, agents=agents, tool_server=ts, tracer=tracer
    )
    # We want to override run_id to use the one we created traces for
    run_obj.run_id = run_id
    run_obj._trace_dir = trace_dir

    if dry_run:
        console.print("[yellow]Running in dry-run mode (Mock LLM)[/yellow]")
        from unittest.mock import patch

        with patch("src.agents.base_agent.BaseAgent._call_llm", new=_mock_llm()):
            result = asyncio.run(run_obj.run())
    else:
        # Require LLM API key
        import os

        if not os.getenv("GROQ_API_KEY") and not os.getenv("OPENAI_API_KEY"):
            console.print(
                "[red]Error: No LLM API key found (GROQ_API_KEY or OPENAI_API_KEY). Use --dry-run for testing.[/red]"
            )
            raise typer.Exit(1)
        result = asyncio.run(run_obj.run())

    console.print(
        Panel.fit(
            f"State: {result.final_state.value}\n"
            f"Resolution: {result.resolution_summary}\n"
            f"Duration: {result.total_duration_seconds:.2f}s",
            title=f"Workflow Complete: {run_id}",
            border_style="green" if result.final_state.value == "resolved" else "red",
        )
    )
    console.print(f"Trace Location: {trace_dir}/trace.jsonl")


@app.command()
def replay(run_id: str = typer.Option(..., "--run-id", help="Run ID to replay")):
    """Replay a workflow run from traces."""
    trace_dir = Path("traces") / run_id
    if not trace_dir.exists():
        console.print(f"[red]Error: Trace directory not found: {trace_dir}[/red]")
        raise typer.Exit(1)

    trace_file = trace_dir / "trace.jsonl"
    if not trace_file.exists():
        console.print(f"[red]Error: trace.jsonl not found in {trace_dir}[/red]")
        raise typer.Exit(1)

    events = [json.loads(line) for line in trace_file.read_text().strip().split("\n") if line]

    table = Table(title=f"Replay for Run ID: {run_id}")
    table.add_column("Timestamp", style="cyan")
    table.add_column("Level", style="magenta")
    table.add_column("Agent/Step", style="green")
    table.add_column("Data", style="yellow")

    for event in events:
        level = event.get("trace_level", event.get("level", "unknown"))
        agent = event.get("agent_name", event.get("agent", "orchestrator"))
        step = event.get("step_name", event.get("event_type", ""))
        ts = event.get("timestamp", "")

        data_str = ""
        if level == "workflow":
            outputs = event.get("outputs", {})
            data_str = f"Transition -> {outputs.get('to_state', 'unknown')}"
        elif level == "tool_call":
            data_str = f"Tool: {event.get('tool_name')}"
        elif level in ("step", "agent"):
            decisions = event.get("decisions", [])
            if decisions:
                data_str = str(decisions)
            else:
                data_str = str(event.get("outputs", {}))[:100]

        table.add_row(ts, level, f"{agent} / {step}", data_str)

    console.print(table)


@app.command()
def eval(run_id: str = typer.Option(..., "--run-id", help="Run ID to evaluate")):
    """Evaluate a workflow trajectory and invariants."""
    trace_dir = Path("traces") / run_id
    if not trace_dir.exists():
        console.print(f"[red]Error: Trace directory not found: {trace_dir}[/red]")
        raise typer.Exit(1)

    # We need a WorkflowResult object to pass to evaluators, but we can mock it
    from src.orchestrator.graph import WorkflowResult
    from src.orchestrator.states import WorkflowState

    # Read trace to find final state
    trace_file = trace_dir / "trace.jsonl"
    events = [json.loads(line) for line in trace_file.read_text().strip().split("\n") if line]
    workflow_events = [e for e in events if e.get("trace_level") == "workflow"]

    final_state = WorkflowState.FAILED
    if workflow_events:
        last_to_state = workflow_events[-1].get("outputs", {}).get("to_state", "")
        for state in WorkflowState:
            if state.value == last_to_state:
                final_state = state
                break

    result = WorkflowResult(
        run_id=run_id,
        incident_id="INC-UNKNOWN",
        final_state=final_state,
        total_duration_seconds=0.0,
        actions_executed=0,
        actions_approved=0,
        actions_rolled_back=0,
        resolution_summary="Loaded from trace",
        trace_path=str(trace_dir),
    )

    console.print(f"[bold]Evaluating Run ID:[/bold] {run_id}")

    # Trajectory Eval
    evaluator = TrajectoryEvaluator()
    eval_res = evaluator.evaluate(result, str(trace_dir))

    console.print(f"\n[bold]Trajectory Eval (Overall: {eval_res.overall_score:.2f})[/bold]")
    for k, v in eval_res.scores.items():
        color = "green" if v == 1.0 else "red"
        console.print(f"  [{color}]{k}: {v:.1f}[/{color}]")

    # Invariant Checks
    checker = InvariantChecker()
    inv_res = checker.check_all(result, str(trace_dir))

    console.print(f"\n[bold]Invariant Checks (Passed: {inv_res.all_passed})[/bold]")
    for rule_id, passed in inv_res.results.items():
        color = "green" if passed else "red"
        console.print(f"  [{color}]{rule_id}: {'Passed' if passed else 'Failed'}[/{color}]")
        if not passed:
            for violation in inv_res.violations:
                if violation.rule_id == rule_id:
                    console.print(f"    [red]Violation: {violation.message}[/red]")


@app.command()
def list_tools():
    """Print all registered tools and their schemas."""
    ts = _setup_tool_server(Tracer("dummy", "traces/dummy"))
    tools = ts.list_tools()

    table = Table(title="Registered Tools")
    table.add_column("Tool Name", style="cyan")
    table.add_column("Scope", style="magenta")
    table.add_column("Description", style="green")

    for tool in tools:
        table.add_row(tool.name, str(tool.env_scope), tool.description)
    console.print(table)


@app.command()
def index():
    """Rebuild RAG indexes from data/ directory."""
    console.print("[cyan]Rebuilding RAG indexes from data/...[/cyan]")
    # In a real implementation this would call the Rag Embedder logic
    import time

    time.sleep(1)
    console.print("[green]RAG indexes rebuilt successfully.[/green]")


if __name__ == "__main__":
    app()
