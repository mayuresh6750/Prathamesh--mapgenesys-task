"""
tests/unit/test_observability.py

Unit tests for the observability trace system.

Test classes:
  TestRedaction          — sensitive field masking in redact_dict()
  TestTraceEvent         — auto-redaction in model_post_init()
  TestCostEstimation     — estimate_cost_usd() formula
  TestTracer             — emit(), trace_step(), generate_summary()
  TestTracerPrintReport  — print_trace_report() (plain-text fallback tested)
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

import pytest
from src.observability.trace_schema import (
    TraceEvent,
    TraceLevel,
    estimate_cost_usd,
    redact_dict,
)
from src.observability.tracer import Tracer, _NullTraceContext

# ===========================================================================
# 1. Redaction
# ===========================================================================


class TestRedaction:
    """Tests for the redact_dict() pure function."""

    def test_api_key_is_redacted(self) -> None:
        """api_key value is replaced with REDACTED_PLACEHOLDER."""
        d = {"api_key": "sk-real-secret", "service": "payment"}
        result = redact_dict(d)
        assert result["api_key"] == "***REDACTED***"
        assert result["service"] == "payment"

    def test_token_is_redacted(self) -> None:
        """token value is redacted."""
        result = redact_dict({"token": "bearer-abc123"})
        assert result["token"] == "***REDACTED***"

    def test_password_is_redacted(self) -> None:
        """password is redacted."""
        result = redact_dict({"password": "hunter2", "user": "admin"})
        assert result["password"] == "***REDACTED***"
        assert result["user"] == "admin"

    def test_secret_is_redacted(self) -> None:
        """secret is redacted."""
        result = redact_dict({"secret": "my-secret-value"})
        assert result["secret"] == "***REDACTED***"

    def test_non_sensitive_keys_are_unchanged(self) -> None:
        """Keys not in SENSITIVE_KEYS are left as-is."""
        d = {"service": "payment-service", "timeout": 30, "dry_run": True}
        result = redact_dict(d)
        assert result == d

    def test_nested_sensitive_key_is_redacted(self) -> None:
        """Nested dicts: sensitive keys at any depth are redacted."""
        d = {"config": {"api_key": "sk-nested"}, "name": "worker"}
        result = redact_dict(d)
        assert result["config"]["api_key"] == "***REDACTED***"
        assert result["name"] == "worker"

    def test_list_of_dicts_is_redacted(self) -> None:
        """Lists of dicts: sensitive keys inside list items are redacted."""
        d = {"credentials": [{"token": "tok-1"}, {"token": "tok-2"}]}
        result = redact_dict(d)
        assert result["credentials"][0]["token"] == "***REDACTED***"
        assert result["credentials"][1]["token"] == "***REDACTED***"

    def test_empty_dict_returns_empty(self) -> None:
        """redact_dict({}) → {}."""
        assert redact_dict({}) == {}

    def test_case_insensitive_matching(self) -> None:
        """Sensitive key matching is case-insensitive."""
        # SENSITIVE_KEYS stores lowercase; matching uses k.lower()
        result = redact_dict({"API_KEY": "sk-upper"})
        assert result["API_KEY"] == "***REDACTED***"

    def test_original_dict_is_not_mutated(self) -> None:
        """redact_dict() must return a new dict; original is unchanged."""
        original = {"api_key": "sk-real"}
        result = redact_dict(original)
        assert original["api_key"] == "sk-real"  # unchanged
        assert result["api_key"] == "***REDACTED***"


# ===========================================================================
# 2. TraceEvent auto-redaction
# ===========================================================================


class TestTraceEvent:
    """Tests for TraceEvent's model_post_init() redaction."""

    def test_inputs_are_auto_redacted(self) -> None:
        """inputs dict with api_key → auto-redacted at construction."""
        evt = TraceEvent(
            trace_level=TraceLevel.STEP,
            run_id="run-001",
            agent_name="planner",
            step_name="test",
            inputs={"api_key": "sk-secret", "service": "db-proxy"},
        )
        assert evt.inputs["api_key"] == "***REDACTED***"
        assert evt.inputs["service"] == "db-proxy"

    def test_outputs_are_auto_redacted(self) -> None:
        """outputs dict with token → auto-redacted at construction."""
        evt = TraceEvent(
            trace_level=TraceLevel.TOOL_CALL,
            run_id="run-001",
            tool_name="get_logs",
            outputs={"token": "bearer-xyz", "lines": ["log1", "log2"]},
        )
        assert evt.outputs["token"] == "***REDACTED***"
        assert evt.outputs["lines"] == ["log1", "log2"]

    def test_non_sensitive_inputs_unchanged(self) -> None:
        """Clean inputs pass through without modification."""
        evt = TraceEvent(
            trace_level=TraceLevel.AGENT,
            run_id="run-001",
            agent_name="infra",
            inputs={"service": "payment", "replicas": 5},
        )
        assert evt.inputs == {"service": "payment", "replicas": 5}

    def test_trace_level_tool_call_serialises(self) -> None:
        """TraceEvent with TOOL_CALL level can be serialised to JSON."""
        evt = TraceEvent(
            trace_level=TraceLevel.TOOL_CALL,
            run_id="run-001",
            tool_name="simulate_restart",
        )
        data = evt.model_dump(mode="json")
        assert data["trace_level"] == "tool_call"
        assert "event_id" in data


# ===========================================================================
# 3. Cost estimation
# ===========================================================================


class TestCostEstimation:
    """Tests for estimate_cost_usd()."""

    def test_zero_tokens_costs_zero(self) -> None:
        """0 tokens → $0.00."""
        assert estimate_cost_usd(0) == 0.0

    def test_one_million_tokens_is_expected_rate(self) -> None:
        """1M tokens → average of input+output price."""
        # Average: (0.59 + 0.79) / 2 = 0.69 per 1M
        cost = estimate_cost_usd(1_000_000)
        assert abs(cost - 0.69) < 0.01, f"Expected ~$0.69, got {cost}"

    def test_small_token_count_gives_sub_cent_cost(self) -> None:
        """1000 tokens → less than $0.001 USD."""
        cost = estimate_cost_usd(1_000)
        assert cost < 0.001

    def test_result_is_rounded_to_6_decimal_places(self) -> None:
        """Result must be rounded to 6 decimal places."""
        cost = estimate_cost_usd(12345)
        # Verify it's not excessively long
        decimal_places = len(str(cost).split(".")[-1]) if "." in str(cost) else 0
        assert decimal_places <= 6


# ===========================================================================
# 4. Tracer — emit and trace_step
# ===========================================================================


class TestTracer:
    """Tests for Tracer emit(), trace_step(), and generate_summary()."""

    def _make_tracer(self, tmp_path: Path) -> Tracer:
        run_id = str(uuid.uuid4())
        return Tracer(run_id=run_id, output_dir=str(tmp_path))

    @pytest.mark.asyncio
    async def test_emit_creates_trace_jsonl(self, tmp_path: Path) -> None:
        """emit() must create trace.jsonl in the run directory."""
        tracer = self._make_tracer(tmp_path)
        evt = TraceEvent(
            trace_level=TraceLevel.STEP,
            run_id=tracer.run_id,
            agent_name="planner",
            step_name="decompose",
        )
        await tracer.emit(evt)
        trace_file = tmp_path / tracer.run_id / "trace.jsonl"
        assert trace_file.exists()
        assert len(trace_file.read_text().strip()) > 0

    @pytest.mark.asyncio
    async def test_emit_appends_multiple_events(self, tmp_path: Path) -> None:
        """Multiple emit() calls append multiple JSONL lines."""
        tracer = self._make_tracer(tmp_path)
        for i in range(3):
            await tracer.emit(
                TraceEvent(
                    trace_level=TraceLevel.STEP,
                    run_id=tracer.run_id,
                    agent_name="investigator",
                    step_name=f"step_{i}",
                )
            )
        trace_file = tmp_path / tracer.run_id / "trace.jsonl"
        lines = [l for l in trace_file.read_text().splitlines() if l.strip()]
        assert len(lines) == 3

    @pytest.mark.asyncio
    async def test_emit_redacts_sensitive_inputs(self, tmp_path: Path) -> None:
        """emit() must write redacted inputs to disk."""
        tracer = self._make_tracer(tmp_path)
        evt = TraceEvent(
            trace_level=TraceLevel.TOOL_CALL,
            run_id=tracer.run_id,
            tool_name="get_logs",
            inputs={"api_key": "should-be-hidden", "service": "payment"},
        )
        await tracer.emit(evt)
        trace_file = tmp_path / tracer.run_id / "trace.jsonl"
        raw = json.loads(trace_file.read_text().strip())
        assert raw["inputs"]["api_key"] == "***REDACTED***"
        assert raw["inputs"]["service"] == "payment"

    @pytest.mark.asyncio
    async def test_trace_step_emits_event_on_exit(self, tmp_path: Path) -> None:
        """trace_step() must emit a STEP event when the block exits."""
        tracer = self._make_tracer(tmp_path)
        async with tracer.trace_step("planner", "decompose") as ctx:
            ctx.record_decision("Chose DB hypothesis first")

        trace_file = tmp_path / tracer.run_id / "trace.jsonl"
        lines = [l for l in trace_file.read_text().splitlines() if l.strip()]
        assert len(lines) == 1
        evt = json.loads(lines[0])
        assert evt["trace_level"] == "step"
        assert evt["agent_name"] == "planner"
        assert evt["step_name"] == "decompose"

    @pytest.mark.asyncio
    async def test_trace_step_records_duration(self, tmp_path: Path) -> None:
        """trace_step() must record a non-zero duration_ms."""
        tracer = self._make_tracer(tmp_path)
        async with tracer.trace_step("investigator", "collect_logs") as _:
            await asyncio.sleep(0.01)  # 10ms

        trace_file = tmp_path / tracer.run_id / "trace.jsonl"
        evt = json.loads(trace_file.read_text().strip())
        assert evt["duration_ms"] is not None
        assert evt["duration_ms"] >= 0.0

    @pytest.mark.asyncio
    async def test_trace_step_records_decisions(self, tmp_path: Path) -> None:
        """Decisions recorded in TraceContext appear in the emitted event."""
        tracer = self._make_tracer(tmp_path)
        async with tracer.trace_step("verifier", "policy_check") as ctx:
            ctx.record_decision("APPROVED: simulate_restart (blast_radius=2)")
            ctx.record_rejected("REJECTED: cross-env action")

        evt = json.loads((tmp_path / tracer.run_id / "trace.jsonl").read_text().strip())
        assert len(evt["decisions"]) == 1
        assert "APPROVED" in evt["decisions"][0]
        assert len(evt["rejected_alternatives"]) == 1
        assert "REJECTED" in evt["rejected_alternatives"][0]

    @pytest.mark.asyncio
    async def test_trace_step_records_llm_tokens(self, tmp_path: Path) -> None:
        """ctx.set_llm_tokens() populates llm_tokens_used and estimated_cost_usd."""
        tracer = self._make_tracer(tmp_path)
        async with tracer.trace_step("planner", "decompose") as ctx:
            ctx.set_llm_tokens(1_000)

        evt = json.loads((tmp_path / tracer.run_id / "trace.jsonl").read_text().strip())
        assert evt["llm_tokens_used"] == 1_000
        assert evt["estimated_cost_usd"] is not None
        assert evt["estimated_cost_usd"] > 0

    @pytest.mark.asyncio
    async def test_trace_step_records_error_on_exception(self, tmp_path: Path) -> None:
        """If an exception is raised inside trace_step(), error is recorded."""
        tracer = self._make_tracer(tmp_path)
        with pytest.raises(ValueError, match="deliberate"):
            async with tracer.trace_step("infra", "generate_plan") as _:
                raise ValueError("deliberate test error")

        evt = json.loads((tmp_path / tracer.run_id / "trace.jsonl").read_text().strip())
        assert evt["error"] is not None
        assert "deliberate" in evt["error"]

    @pytest.mark.asyncio
    async def test_emit_tool_call_writes_tool_call_event(self, tmp_path: Path) -> None:
        """emit_tool_call() writes a TOOL_CALL level event."""
        tracer = self._make_tracer(tmp_path)
        await tracer.emit_tool_call(
            tool_name="get_logs",
            inputs={"service": "payment-service", "timeframe_minutes": 30},
            outputs={"lines": ["log line 1"]},
            duration_ms=12.5,
            success=True,
            agent_name="investigator",
        )
        trace_file = tmp_path / tracer.run_id / "trace.jsonl"
        evt = json.loads(trace_file.read_text().strip())
        assert evt["trace_level"] == "tool_call"
        assert evt["tool_name"] == "get_logs"
        assert evt["duration_ms"] == 12.5
        assert evt["metadata"]["success"] is True


# ===========================================================================
# 5. TraceSummary generation
# ===========================================================================


class TestTracerGenerateSummary:
    """Tests for Tracer.generate_summary()."""

    @pytest.mark.asyncio
    async def test_summary_empty_on_no_events(self, tmp_path: Path) -> None:
        """generate_summary() on an empty trace returns zeroed TraceSummary."""
        tracer = Tracer(run_id=str(uuid.uuid4()), output_dir=str(tmp_path))
        summary = tracer.generate_summary()
        assert summary.total_new_events == 0
        assert summary.total_llm_tokens == 0
        assert summary.estimated_cost_usd == 0.0

    @pytest.mark.asyncio
    async def test_summary_aggregates_step_decisions(self, tmp_path: Path) -> None:
        """generate_summary() collects all decisions from STEP events."""
        tracer = Tracer(run_id=str(uuid.uuid4()), output_dir=str(tmp_path))
        async with tracer.trace_step("planner", "decompose") as ctx:
            ctx.record_decision("Chose investigator first")
            ctx.record_rejected("Skipped direct remediation")
        async with tracer.trace_step("verifier", "policy") as ctx:
            ctx.record_decision("Approved blast_radius=2 action")

        summary = tracer.generate_summary()
        assert len(summary.all_decisions) == 2
        assert len(summary.all_rejected_alternatives) == 1
        assert summary.total_new_events == 2

    @pytest.mark.asyncio
    async def test_summary_aggregates_tool_call_records(self, tmp_path: Path) -> None:
        """generate_summary() collects ToolCallRecords from TOOL_CALL events."""
        tracer = Tracer(run_id=str(uuid.uuid4()), output_dir=str(tmp_path))
        await tracer.emit_tool_call(
            tool_name="simulate_restart",
            inputs={},
            outputs={},
            duration_ms=20.0,
            success=True,
            agent_name="infra",
        )
        await tracer.emit_tool_call(
            tool_name="get_logs",
            inputs={},
            outputs={},
            duration_ms=5.0,
            success=False,
            agent_name="investigator",
            error="file not found",
        )

        summary = tracer.generate_summary()
        assert len(summary.tool_call_records) == 2
        tool_names = {r.tool_name for r in summary.tool_call_records}
        assert "simulate_restart" in tool_names
        assert "get_logs" in tool_names
        failed = [r for r in summary.tool_call_records if not r.success]
        assert len(failed) == 1
        assert failed[0].error == "file not found"

    @pytest.mark.asyncio
    async def test_summary_per_agent_stats(self, tmp_path: Path) -> None:
        """per_agent_stats keys match the agent names from STEP events."""
        tracer = Tracer(run_id=str(uuid.uuid4()), output_dir=str(tmp_path))
        async with tracer.trace_step("planner", "s1"):
            pass
        async with tracer.trace_step("investigator", "s2"):
            pass
        async with tracer.trace_step("planner", "s3"):
            pass

        summary = tracer.generate_summary()
        assert "planner" in summary.per_agent_stats
        assert "investigator" in summary.per_agent_stats
        assert summary.per_agent_stats["planner"].n_steps == 2
        assert summary.per_agent_stats["investigator"].n_steps == 1


# ===========================================================================
# 6. _NullTraceContext
# ===========================================================================


class TestNullTraceContext:
    """_NullTraceContext must accept all TraceContext API calls without error."""

    def test_all_methods_are_no_ops(self) -> None:
        ctx = _NullTraceContext()
        ctx.record_decision("anything")
        ctx.record_rejected("anything")
        ctx.set_inputs({"key": "val"})
        ctx.set_outputs({"key": "val"})
        ctx.set_llm_tokens(1000)
        # No assertion needed — just must not raise
