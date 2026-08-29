"""
src/agents/investigator_agent.py

InvestigatorAgent — retrieves multi-source evidence and synthesises a
root-cause hypothesis.

Evidence collection pipeline:
  1. get_logs (tool)       — for each service in the task
  2. get_metrics (tool)    — for each service
  3. get_dependency_graph  — blast radius context for primary service
  4. RAG retrieval         — top-5 relevant runbook/metadata chunks
  5. LLM synthesis         — structured JSON: root_cause_hypothesis + evidence bundles

All Evidence items carry source citations so the Verifier and human reviewers
can trace every claim back to the originating data file or tool call.

msg_type expected: TASK_ASSIGN
payload expected:  { task: str, services: list[str], timeframe_minutes: int }

Returns:          EVIDENCE_REPORT to Orchestrator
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
    Evidence,
    MessageRole,
    MessageType,
)
from src.tools.tool_server import ExecutionContext

logger = structlog.get_logger(__name__)

_PROMPT_DIR: Path = Path(__file__).parent / "prompts"

# Metric anomaly thresholds — deterministic, no LLM
_THRESHOLDS: dict[str, float] = {
    "error_rate_pct": 1.0,  # >1% is anomalous
    "p99_latency_ms": 500.0,  # >500ms is anomalous
    "connection_pool_utilization_pct": 80.0,  # >80% is anomalous
    "active_connections": 90.0,  # >90 active connections
}


# ---------------------------------------------------------------------------
# LLM output schema
# ---------------------------------------------------------------------------


class InvestigatorLLMOutput(BaseModel):
    """Validated LLM synthesis output from the Investigator."""

    root_cause_hypothesis: str
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_evidence: list[dict[str, Any]] = Field(default_factory=list)
    contradicting_evidence: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# InvestigatorAgent
# ---------------------------------------------------------------------------


class InvestigatorAgent(BaseAgent):
    """Retrieves evidence from logs, metrics, RAG, and dependency graph.

    Requires a HybridRetriever injected at construction time in addition
    to the standard BaseAgent dependencies.
    """

    def __init__(self, retriever: Any = None, **kwargs: Any) -> None:
        """Construct InvestigatorAgent.

        Args:
            retriever: HybridRetriever instance for RAG lookups.
            **kwargs:  Forwarded to BaseAgent (agent_role is set automatically).
        """
        kwargs.setdefault("agent_role", MessageRole.INVESTIGATOR)
        super().__init__(**kwargs)
        self._retriever = retriever
        self._system_prompt: str = self._load_prompt("investigator_v1.txt")

    # ------------------------------------------------------------------
    # Main handler
    # ------------------------------------------------------------------

    async def handle(self, message: A2AMessage) -> A2AMessage:
        """Collect evidence and synthesise a root-cause hypothesis.

        Args:
            message: TASK_ASSIGN with payload: {task, services, timeframe_minutes}.

        Returns:
            EVIDENCE_REPORT to Orchestrator.
        """
        payload = message.payload
        task: str = payload.get("task", "")
        services: list[str] = payload.get("services", [])
        timeframe: int = payload.get("timeframe_minutes", 30)
        cid: str = message.correlation_id
        incident: dict = payload.get("incident", {})
        env: str = incident.get("environment", "production")

        self._log.info(
            "investigator_handle_start",
            task_preview=task[:80],
            services=services,
            timeframe_minutes=timeframe,
        )

        # Build a shared execution context for all tool calls
        ctx = ExecutionContext(
            tenant_id=incident.get("tenant_id", "default"),
            environment=env,
            requesting_agent="investigator",
            trace_id=cid,
            dry_run=False,  # read-only tools; no state changes
        )

        # ── 1 + 2: Collect logs + metrics ─────────────────────────────
        all_log_evidence: list[Evidence] = []
        all_metric_anomalies: list[dict] = []

        for svc in services:
            log_ev = await self._collect_logs(svc, timeframe, ctx, cid)
            all_log_evidence.extend(log_ev)

            metric_anomalies = await self._collect_metrics(svc, timeframe, ctx)
            all_metric_anomalies.extend(metric_anomalies)

        # ── 3: Dependency graph ────────────────────────────────────────
        primary_svc = services[0] if services else "payment-service"
        graph_data = await self._collect_dependency_graph(primary_svc, ctx)

        # ── 4: RAG retrieval ───────────────────────────────────────────
        rag_evidence: list[Evidence] = []
        if self._retriever is not None:
            query = f"{task} {' '.join(services)}"
            rag_evidence = self._collect_rag_evidence(query)

        # ── 5: LLM synthesis inside trace_step ────────────────────────
        evidence_bundle = _build_evidence_summary(
            log_evidence=all_log_evidence,
            metric_anomalies=all_metric_anomalies,
            graph_data=graph_data,
            rag_evidence=rag_evidence,
        )

        user_prompt = (
            f"TASK: {task}\n\n"
            f"SERVICES INVESTIGATED: {', '.join(services)}\n\n"
            f"EVIDENCE BUNDLE:\n{evidence_bundle}\n\n"
            f"Synthesise the evidence and produce a root-cause hypothesis. "
            f"Output valid JSON only."
        )

        async with self._trace_step(
            "synthesize_evidence",
            inputs={
                "n_log_evidence": len(all_log_evidence),
                "n_metric_anomalies": len(all_metric_anomalies),
                "n_rag_docs": len(rag_evidence),
            },
        ) as ctx:
            raw_output = await self._call_llm(
                system_prompt=self._system_prompt,
                user_prompt=user_prompt,
                max_tokens=1_500,
                correlation_id=cid,
            )

            llm_findings = _parse_llm_output(raw_output, cid)

            # Record decisions and metric anomalies in trace
            ctx.record_decision(
                f"Root cause: {llm_findings.root_cause_hypothesis[:120]} "
                f"(confidence={llm_findings.confidence:.0%})"
            )
            if llm_findings.confidence < 0.5:
                ctx.record_rejected(
                    f"High-confidence verdict withheld — confidence {llm_findings.confidence:.0%} "
                    f"< 50% threshold. Flagged for human review."
                )
            for anomaly in all_metric_anomalies[:3]:
                ctx.record_decision(
                    f"Metric anomaly confirmed (deterministic): "
                    f"{anomaly['service']}/{anomaly['metric']} = {anomaly['max_value']} "
                    f"(threshold {anomaly['threshold']})"
                )
            ctx.set_outputs(
                {
                    "confidence": llm_findings.confidence,
                    "n_supporting": len(llm_findings.supporting_evidence),
                }
            )

        # Convert LLM evidence dicts → typed Evidence objects
        supporting = _dicts_to_evidence(llm_findings.supporting_evidence)
        contradicting = _dicts_to_evidence(llm_findings.contradicting_evidence)

        # Merge tool-collected evidence into supporting (already have citations)
        all_supporting = all_log_evidence + rag_evidence + supporting

        # ── Emit trace ─────────────────────────────────────────────────
        await self._emit_trace(
            event_type="investigator.evidence_collected",
            data={
                "run_id": message.metadata.get("run_id", "unknown"),
                "n_log_evidence": len(all_log_evidence),
                "n_metric_anomalies": len(all_metric_anomalies),
                "n_rag_docs": len(rag_evidence),
                "root_cause": llm_findings.root_cause_hypothesis[:100],
                "confidence": llm_findings.confidence,
            },
            correlation_id=cid,
        )

        self._log.info(
            "investigator_evidence_complete",
            confidence=llm_findings.confidence,
            n_supporting=len(all_supporting),
            n_contradicting=len(contradicting),
        )

        return self._build_reply(
            original=message,
            msg_type=MessageType.EVIDENCE_REPORT,
            payload={
                "findings": {
                    "root_cause_hypothesis": llm_findings.root_cause_hypothesis,
                    "confidence": llm_findings.confidence,
                    "supporting_evidence": [e.model_dump() for e in all_supporting],
                    "contradicting_evidence": [e.model_dump() for e in contradicting],
                    "metric_anomalies": all_metric_anomalies,
                    "graph_context": graph_data,
                },
                "incident": incident,
            },
            metadata={"run_id": message.metadata.get("run_id", "unknown")},
        )

    # ------------------------------------------------------------------
    # Private evidence collectors
    # ------------------------------------------------------------------

    async def _collect_logs(
        self,
        service: str,
        timeframe: int,
        ctx: ExecutionContext,
        cid: str,
    ) -> list[Evidence]:
        """Fetch logs for a service and convert to Evidence objects."""
        result = await self.tool_server.execute(
            "get_logs",
            {"service": service, "timeframe_minutes": timeframe},
            ctx,
        )
        if not result.success:
            self._log.warning(
                "investigator_log_fetch_failed",
                service=service,
                error=result.error.message,
            )
            return []

        lines: list[str] = result.data.get("lines", [])
        if not lines:
            return []

        # Group all lines into one Evidence object per service
        error_lines = [l for l in lines if " ERROR " in l]
        warn_lines = [l for l in lines if " WARN " in l]
        summary = (
            f"Last {timeframe}min logs for {service}: "
            f"{len(error_lines)} ERROR lines, {len(warn_lines)} WARN lines "
            f"out of {len(lines)} total lines."
        )
        sample = "\n".join(lines[-10:])  # last 10 lines as representative sample

        return [
            Evidence(
                source=f"data/logs/{service}.log",
                content=f"{summary}\n\nSample (last 10 lines):\n{sample}",
                confidence=1.0,  # Directly fetched, exact data
                citations=[
                    f"timeframe_minutes={timeframe}",
                    f"n_errors={len(error_lines)}",
                    f"n_warnings={len(warn_lines)}",
                ],
            )
        ]

    async def _collect_metrics(
        self,
        service: str,
        timeframe: int,
        ctx: ExecutionContext,
    ) -> list[dict]:
        """Fetch metrics and return list of detected anomalies (no LLM)."""
        result = await self.tool_server.execute(
            "get_metrics",
            {"service": service, "last_n_minutes": timeframe},
            ctx,
        )
        if not result.success:
            self._log.warning(
                "investigator_metrics_fetch_failed",
                service=service,
                error=result.error.message,
            )
            return []

        anomalies: list[dict] = []
        metrics: dict = result.data.get("metrics", {})

        for metric_name, values in metrics.items():
            if not values:
                continue
            threshold = _THRESHOLDS.get(metric_name)
            if threshold is None:
                continue
            max_val = max(values)
            if max_val > threshold:
                anomalies.append(
                    {
                        "service": service,
                        "metric": metric_name,
                        "max_value": max_val,
                        "threshold": threshold,
                        "exceeded_by": round(max_val - threshold, 2),
                        "source": f"data/metrics/{service}.json",
                    }
                )

        return anomalies

    async def _collect_dependency_graph(
        self,
        service: str,
        ctx: ExecutionContext,
    ) -> dict:
        """Fetch the dependency subgraph for the primary service."""
        result = await self.tool_server.execute(
            "get_dependency_graph",
            {"service": service, "depth": 2},
            ctx,
        )
        if not result.success:
            return {"error": result.error.message}
        return result.data

    def _collect_rag_evidence(self, query: str) -> list[Evidence]:
        """Run hybrid RAG retrieval and convert top docs to Evidence objects."""
        try:
            results = self._retriever.retrieve(query, metadata_filters={"env": "production"})
        except Exception as exc:
            self._log.warning("investigator_rag_failed", error=str(exc))
            return []

        evidence: list[Evidence] = []
        for r in results:
            evidence.append(
                Evidence(
                    source=r.document.source_file,
                    content=r.document.text[:500],  # trim to 500 chars
                    confidence=min(r.rrf_score * 10, 1.0),  # scale RRF → [0,1]
                    citations=[f"chunk_id={r.document.chunk_id}", f"rrf_score={r.rrf_score:.4f}"],
                )
            )
        return evidence

    def _load_prompt(self, filename: str) -> str:
        prompt_path = _PROMPT_DIR / filename
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _build_evidence_summary(
    log_evidence: list[Evidence],
    metric_anomalies: list[dict],
    graph_data: dict,
    rag_evidence: list[Evidence],
) -> str:
    """Combine all evidence into a human-readable bundle for the LLM."""
    parts: list[str] = []

    if log_evidence:
        parts.append("=== LOG EVIDENCE ===")
        for ev in log_evidence:
            parts.append(f"Source: {ev.source}\n{ev.content}")

    if metric_anomalies:
        parts.append("=== METRIC ANOMALIES (deterministic) ===")
        for a in metric_anomalies:
            parts.append(
                f"{a['service']}/{a['metric']}: max={a['max_value']} "
                f"(threshold={a['threshold']}, exceeded by {a['exceeded_by']})"
            )

    if graph_data and "nodes" in graph_data:
        parts.append("=== DEPENDENCY GRAPH ===")
        parts.append(f"Nodes in scope: {', '.join(graph_data.get('nodes', []))}")
        parts.append(f"Blast radius estimate: {graph_data.get('blast_radius_estimate', 'unknown')}")
        if graph_data.get("directly_affected"):
            parts.append(f"Directly affected: {', '.join(graph_data['directly_affected'])}")

    if rag_evidence:
        parts.append("=== RUNBOOK / KNOWLEDGE BASE ===")
        for ev in rag_evidence[:3]:  # top 3 only to keep prompt size manageable
            parts.append(
                f"Source: {ev.source} (confidence={ev.confidence:.2f})\n{ev.content[:300]}"
            )

    return "\n\n".join(parts)


def _parse_llm_output(raw_output: str, cid: str) -> InvestigatorLLMOutput:
    """Parse and validate the LLM's JSON synthesis output."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_output.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Investigator LLM output is not valid JSON. cid={cid}. Error: {exc}"
        ) from exc

    try:
        return InvestigatorLLMOutput(**data)
    except ValidationError as exc:
        raise ValueError(
            f"Investigator LLM output failed schema validation. cid={cid}. {exc.errors()}"
        ) from exc


def _dicts_to_evidence(items: list[dict]) -> list[Evidence]:
    """Convert raw dicts from LLM output to typed Evidence objects."""
    result: list[Evidence] = []
    for item in items:
        try:
            result.append(Evidence(**item))
        except (ValidationError, TypeError):
            pass  # Skip malformed items silently
    return result
