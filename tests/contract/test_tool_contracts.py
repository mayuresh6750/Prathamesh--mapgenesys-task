"""
tests/contract/test_tool_contracts.py

Contract tests for all 5 platform tools.

A contract test verifies the public interface contract of a tool:
  ✓ Valid input returns ToolResult.success == True with populated .data
  ✗ Invalid input (type mismatch) → error.code == "VALIDATION_ERROR"
  ✗ Unknown service → error.code == "NOT_FOUND"
  ✗ Wrong environment → error.code == "PERMISSION_DENIED"
  ✓ dry_run=True never produces state side effects

Tests use build_tool_server() — the same factory the orchestrator uses.
No mocks are needed; tools read from the real synthetic data files.
No API keys are required — all tools are fully local.
"""

from __future__ import annotations

import pytest
import src.tools.simulate_restart as _restart_mod
import src.tools.simulate_scale as _scale_mod
from src.tools import build_tool_server
from src.tools.tool_server import ExecutionContext, ToolServer

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def server() -> ToolServer:
    """Shared ToolServer instance for all contract tests."""
    return build_tool_server()


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    """Clear in-memory state stores before each test for isolation."""
    _restart_mod._RESTART_STATE.clear()
    _scale_mod._SCALE_STATE.clear()


def _ctx(env: str = "production", dry_run: bool = False) -> ExecutionContext:
    """Helper: build an ExecutionContext for testing."""
    return ExecutionContext(
        tenant_id="tenant-test-001",
        environment=env,
        requesting_agent="infra",
        trace_id="trace-contract-001",
        dry_run=dry_run,
    )


# ===========================================================================
# get_logs contracts
# ===========================================================================


class TestGetLogsContracts:
    """Contract tests for the get_logs tool."""

    @pytest.mark.asyncio
    async def test_valid_input_returns_success(self, server: ToolServer) -> None:
        """Valid service + timeframe → success with populated lines."""
        result = await server.execute(
            "get_logs",
            {"service": "payment-service", "timeframe_minutes": 30},
            _ctx(),
        )
        assert result.success is True
        assert result.error is None
        assert result.tool_name == "get_logs"
        assert result.tool_version == "1.0"
        assert "lines" in result.data
        assert isinstance(result.data["lines"], list)
        assert result.data["service"] == "payment-service"
        assert result.data["total_lines"] >= 0

    @pytest.mark.asyncio
    async def test_valid_input_with_level_filter(self, server: ToolServer) -> None:
        """Level filter returns only matching lines."""
        result = await server.execute(
            "get_logs",
            {"service": "payment-service", "timeframe_minutes": 30, "level": "ERROR"},
            _ctx(),
        )
        assert result.success is True
        for line in result.data["lines"]:
            assert " ERROR " in line

    @pytest.mark.asyncio
    async def test_invalid_type_returns_validation_error(self, server: ToolServer) -> None:
        """String where integer expected → VALIDATION_ERROR."""
        result = await server.execute(
            "get_logs",
            {"service": "payment-service", "timeframe_minutes": "not-a-number"},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "VALIDATION_ERROR"
        assert result.data is None

    @pytest.mark.asyncio
    async def test_missing_required_field_returns_validation_error(
        self, server: ToolServer
    ) -> None:
        """Omitting required field timeframe_minutes → VALIDATION_ERROR."""
        result = await server.execute(
            "get_logs",
            {"service": "payment-service"},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "VALIDATION_ERROR"

    @pytest.mark.asyncio
    async def test_unknown_service_returns_not_found(self, server: ToolServer) -> None:
        """Service with no log file → NOT_FOUND."""
        result = await server.execute(
            "get_logs",
            {"service": "totally-unknown-service", "timeframe_minutes": 10},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "NOT_FOUND"
        assert "totally-unknown-service" in result.error.message

    @pytest.mark.asyncio
    async def test_timeframe_out_of_range_returns_validation_error(
        self, server: ToolServer
    ) -> None:
        """timeframe_minutes=61 exceeds max of 60 → VALIDATION_ERROR."""
        result = await server.execute(
            "get_logs",
            {"service": "payment-service", "timeframe_minutes": 61},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "VALIDATION_ERROR"

    @pytest.mark.asyncio
    async def test_all_log_services_are_readable(self, server: ToolServer) -> None:
        """All 4 synthetic log files must be readable without error."""
        for svc in ["payment-service", "auth-service", "api-gateway", "db-proxy"]:
            result = await server.execute(
                "get_logs",
                {"service": svc, "timeframe_minutes": 60},
                _ctx(),
            )
            assert result.success is True, f"get_logs failed for {svc}: {result.error}"


# ===========================================================================
# get_metrics contracts
# ===========================================================================


class TestGetMetricsContracts:
    """Contract tests for the get_metrics tool."""

    @pytest.mark.asyncio
    async def test_valid_input_returns_success(self, server: ToolServer) -> None:
        """Valid service + last_n_minutes → success with metric data."""
        result = await server.execute(
            "get_metrics",
            {"service": "payment-service", "last_n_minutes": 15},
            _ctx(),
        )
        assert result.success is True
        assert "metrics" in result.data
        assert "timestamps" in result.data
        assert len(result.data["timestamps"]) == 15
        assert result.data["service"] == "payment-service"

    @pytest.mark.asyncio
    async def test_specific_metric_names_filter(self, server: ToolServer) -> None:
        """Requesting specific metric_names returns only those metrics."""
        result = await server.execute(
            "get_metrics",
            {
                "service": "payment-service",
                "last_n_minutes": 10,
                "metric_names": ["error_rate_pct"],
            },
            _ctx(),
        )
        assert result.success is True
        assert "error_rate_pct" in result.data["metrics"]
        # Should not contain other metrics
        assert "p99_latency_ms" not in result.data["metrics"]

    @pytest.mark.asyncio
    async def test_error_rate_spike_visible_in_last_15_minutes(self, server: ToolServer) -> None:
        """The incident spike (>5% error rate) must be visible in the last 15 minutes."""
        result = await server.execute(
            "get_metrics",
            {
                "service": "payment-service",
                "last_n_minutes": 15,
                "metric_names": ["error_rate_pct"],
            },
            _ctx(),
        )
        assert result.success is True
        values = result.data["metrics"]["error_rate_pct"]
        assert max(values) > 5.0, "Error rate spike should be visible in last 15 minutes"

    @pytest.mark.asyncio
    async def test_invalid_type_returns_validation_error(self, server: ToolServer) -> None:
        """String for last_n_minutes → VALIDATION_ERROR."""
        result = await server.execute(
            "get_metrics",
            {"service": "payment-service", "last_n_minutes": "thirty"},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "VALIDATION_ERROR"

    @pytest.mark.asyncio
    async def test_unknown_service_returns_not_found(self, server: ToolServer) -> None:
        """Non-existent service → NOT_FOUND."""
        result = await server.execute(
            "get_metrics",
            {"service": "ghost-service", "last_n_minutes": 5},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "NOT_FOUND"

    @pytest.mark.asyncio
    async def test_db_proxy_pool_saturation_visible(self, server: ToolServer) -> None:
        """db-proxy pool utilization must reach >=95% in the incident window."""
        result = await server.execute(
            "get_metrics",
            {"service": "db-proxy", "last_n_minutes": 30},
            _ctx(),
        )
        assert result.success is True
        utilization = result.data["metrics"]["connection_pool_utilization_pct"]
        assert max(utilization) >= 95, "Pool saturation must be visible in metrics"


# ===========================================================================
# simulate_restart contracts
# ===========================================================================


class TestSimulateRestartContracts:
    """Contract tests for the simulate_restart tool."""

    @pytest.mark.asyncio
    async def test_dry_run_returns_success_without_state_change(self, server: ToolServer) -> None:
        """dry_run=True must succeed without updating _RESTART_STATE."""
        result = await server.execute(
            "simulate_restart",
            {
                "service": "payment-service",
                "strategy": "rolling",
                "reason": "INC-2024-001 remediation test",
            },
            _ctx(dry_run=True),
        )
        assert result.success is True
        assert result.data["dry_run"] is True
        assert result.data["simulated"] is True
        assert result.dry_run is True
        # Critical: no side effects
        assert _restart_mod._RESTART_STATE == {}, "dry_run must not update state"

    @pytest.mark.asyncio
    async def test_non_dry_run_updates_state(self, server: ToolServer) -> None:
        """dry_run=False must record the action in _RESTART_STATE."""
        result = await server.execute(
            "simulate_restart",
            {
                "service": "payment-service",
                "strategy": "rolling",
                "reason": "INC-2024-001 remediation live",
            },
            _ctx(dry_run=False),
        )
        assert result.success is True
        assert result.data["dry_run"] is False
        assert "action_id" in result.data
        assert "payment-service" in _restart_mod._RESTART_STATE

    @pytest.mark.asyncio
    async def test_wrong_environment_returns_permission_denied(self, server: ToolServer) -> None:
        """simulate_restart is not allowed in 'dev' environment → PERMISSION_DENIED."""
        result = await server.execute(
            "simulate_restart",
            {
                "service": "payment-service",
                "strategy": "rolling",
                "reason": "INC-2024-001 remediation test",
            },
            _ctx(env="dev"),
        )
        assert result.success is False
        assert result.error.code == "PERMISSION_DENIED"
        assert "dev" in result.error.message

    @pytest.mark.asyncio
    async def test_invalid_strategy_returns_validation_error(self, server: ToolServer) -> None:
        """Unknown strategy value → VALIDATION_ERROR (enum mismatch)."""
        result = await server.execute(
            "simulate_restart",
            {
                "service": "payment-service",
                "strategy": "gradual",  # not in enum
                "reason": "INC-2024-001 test",
            },
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "VALIDATION_ERROR"

    @pytest.mark.asyncio
    async def test_reason_too_short_returns_validation_error(self, server: ToolServer) -> None:
        """reason shorter than 10 chars → VALIDATION_ERROR (minLength constraint)."""
        result = await server.execute(
            "simulate_restart",
            {"service": "payment-service", "strategy": "rolling", "reason": "short"},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "VALIDATION_ERROR"

    @pytest.mark.asyncio
    async def test_unknown_service_returns_not_found(self, server: ToolServer) -> None:
        """Non-existent service → NOT_FOUND."""
        result = await server.execute(
            "simulate_restart",
            {
                "service": "ghost-service",
                "strategy": "rolling",
                "reason": "Testing unknown service handling",
            },
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "NOT_FOUND"

    @pytest.mark.asyncio
    async def test_blast_radius_always_returned(self, server: ToolServer) -> None:
        """affected_services and blast_radius must always be in the result."""
        result = await server.execute(
            "simulate_restart",
            {
                "service": "payment-service",
                "strategy": "rolling",
                "reason": "INC-2024-001 remediation test run",
            },
            _ctx(dry_run=True),
        )
        assert result.success is True
        assert "affected_services" in result.data
        assert "blast_radius" in result.data
        assert result.data["blast_radius"] >= 1


# ===========================================================================
# simulate_scale contracts
# ===========================================================================


class TestSimulateScaleContracts:
    """Contract tests for the simulate_scale tool."""

    @pytest.mark.asyncio
    async def test_dry_run_returns_success_without_state_change(self, server: ToolServer) -> None:
        """dry_run=True must succeed and not update _SCALE_STATE."""
        result = await server.execute(
            "simulate_scale",
            {
                "service": "payment-service",
                "replicas": 6,
                "reason": "Traffic spike remediation test",
            },
            _ctx(dry_run=True),
        )
        assert result.success is True
        assert result.data["dry_run"] is True
        assert result.data["new_replicas"] == 6
        assert "payment-service" not in _scale_mod._SCALE_STATE

    @pytest.mark.asyncio
    async def test_non_dry_run_updates_scale_state(self, server: ToolServer) -> None:
        """dry_run=False must update _SCALE_STATE with new replica count."""
        result = await server.execute(
            "simulate_scale",
            {
                "service": "payment-service",
                "replicas": 4,
                "reason": "Traffic spike remediation live run",
            },
            _ctx(dry_run=False),
        )
        assert result.success is True
        assert _scale_mod._SCALE_STATE.get("payment-service") == 4

    @pytest.mark.asyncio
    async def test_wrong_environment_returns_permission_denied(self, server: ToolServer) -> None:
        """simulate_scale not permitted in 'dev' → PERMISSION_DENIED."""
        result = await server.execute(
            "simulate_scale",
            {"service": "payment-service", "replicas": 5, "reason": "Scale test in dev env"},
            _ctx(env="dev"),
        )
        assert result.success is False
        assert result.error.code == "PERMISSION_DENIED"

    @pytest.mark.asyncio
    async def test_replicas_exceeds_schema_maximum_returns_validation_error(
        self, server: ToolServer
    ) -> None:
        """replicas > 10 (schema maximum) → VALIDATION_ERROR."""
        result = await server.execute(
            "simulate_scale",
            {"service": "payment-service", "replicas": 15, "reason": "Scale to 15 replicas"},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "VALIDATION_ERROR"

    @pytest.mark.asyncio
    async def test_unknown_service_returns_not_found(self, server: ToolServer) -> None:
        """Non-existent service → NOT_FOUND."""
        result = await server.execute(
            "simulate_scale",
            {"service": "no-such-svc", "replicas": 3, "reason": "Scale unknown service test"},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "NOT_FOUND"

    @pytest.mark.asyncio
    async def test_db_connection_projection_returned(self, server: ToolServer) -> None:
        """db_connections_projected must be returned for capacity planning."""
        result = await server.execute(
            "simulate_scale",
            {"service": "payment-service", "replicas": 6, "reason": "Capacity planning test run"},
            _ctx(dry_run=True),
        )
        assert result.success is True
        assert "db_connections_projected" in result.data
        # payment-service: 15 conns/pod × 6 replicas = 90
        assert result.data["db_connections_projected"] == 90


# ===========================================================================
# get_dependency_graph contracts
# ===========================================================================


class TestGetDependencyGraphContracts:
    """Contract tests for the get_dependency_graph tool."""

    @pytest.mark.asyncio
    async def test_valid_service_returns_success(self, server: ToolServer) -> None:
        """Valid service → success with nodes, edges, and blast radius."""
        result = await server.execute(
            "get_dependency_graph",
            {"service": "payment-service", "depth": 2},
            _ctx(),
        )
        assert result.success is True
        assert "nodes" in result.data
        assert "edges" in result.data
        assert "blast_radius_estimate" in result.data
        assert "payment-service" in result.data["nodes"]

    @pytest.mark.asyncio
    async def test_db_proxy_blast_radius_is_three(self, server: ToolServer) -> None:
        """db-proxy blast radius must be exactly 3 (the configured MAX_BLAST_RADIUS)."""
        result = await server.execute(
            "get_dependency_graph",
            {"service": "db-proxy", "depth": 3},
            _ctx(),
        )
        assert result.success is True
        assert result.data["blast_radius_estimate"] == 3

    @pytest.mark.asyncio
    async def test_db_proxy_directly_affects_payment_and_auth(self, server: ToolServer) -> None:
        """db-proxy must directly affect payment-service and auth-service."""
        result = await server.execute(
            "get_dependency_graph",
            {"service": "db-proxy"},
            _ctx(),
        )
        assert result.success is True
        directly = set(result.data["directly_affected"])
        assert "payment-service" in directly
        assert "auth-service" in directly

    @pytest.mark.asyncio
    async def test_invalid_depth_type_returns_validation_error(self, server: ToolServer) -> None:
        """String for depth → VALIDATION_ERROR."""
        result = await server.execute(
            "get_dependency_graph",
            {"service": "payment-service", "depth": "two"},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "VALIDATION_ERROR"

    @pytest.mark.asyncio
    async def test_depth_out_of_range_returns_validation_error(self, server: ToolServer) -> None:
        """depth=5 exceeds maximum of 3 → VALIDATION_ERROR."""
        result = await server.execute(
            "get_dependency_graph",
            {"service": "payment-service", "depth": 5},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "VALIDATION_ERROR"

    @pytest.mark.asyncio
    async def test_unknown_service_returns_not_found(self, server: ToolServer) -> None:
        """Service not in graph → NOT_FOUND."""
        result = await server.execute(
            "get_dependency_graph",
            {"service": "phantom-service"},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "NOT_FOUND"


# ===========================================================================
# ToolServer-level contracts (unregistered tool)
# ===========================================================================


class TestToolServerContracts:
    """Contracts at the ToolServer level (cross-tool behaviour)."""

    @pytest.mark.asyncio
    async def test_unregistered_tool_returns_not_found(self, server: ToolServer) -> None:
        """Calling an unknown tool name → NOT_FOUND."""
        result = await server.execute(
            "definitely_not_a_real_tool",
            {},
            _ctx(),
        )
        assert result.success is False
        assert result.error.code == "NOT_FOUND"
        assert result.tool_version == "unknown"

    @pytest.mark.asyncio
    async def test_list_tools_returns_all_five(self, server: ToolServer) -> None:
        """build_tool_server() must register exactly 5 tools."""
        tools = server.list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "get_logs",
            "get_metrics",
            "simulate_restart",
            "simulate_scale",
            "get_dependency_graph",
        }

    @pytest.mark.asyncio
    async def test_execution_time_always_populated(self, server: ToolServer) -> None:
        """execution_time_ms must be >= 0 for all result types."""
        # Success case
        result_ok = await server.execute(
            "get_logs",
            {"service": "payment-service", "timeframe_minutes": 5},
            _ctx(),
        )
        assert result_ok.execution_time_ms >= 0

        # Failure case (validation error)
        result_fail = await server.execute(
            "get_logs",
            {"service": "payment-service", "timeframe_minutes": "bad"},
            _ctx(),
        )
        assert result_fail.execution_time_ms >= 0

    @pytest.mark.asyncio
    async def test_dry_run_mirrored_in_result(self, server: ToolServer) -> None:
        """ToolResult.dry_run must always mirror ExecutionContext.dry_run."""
        ctx_dry = _ctx(dry_run=True)
        result = await server.execute(
            "get_logs",
            {"service": "payment-service", "timeframe_minutes": 5},
            ctx_dry,
        )
        assert result.dry_run is True
