"""
tests/unit/test_verifier.py

Unit tests for VerifierAgent's deterministic policy checks.

All 5 policy checks are tested via the module-level run_all_policy_checks()
function — NO LLM, NO tracer, NO agent instantiation required.

This is intentional: the Verifier's safety property must be provable
independently of any external dependencies.

Test classes:
  TestCrossEnvironmentCheck    — cross-env actions → rejected
  TestBlastRadiusCheck         — blast_radius > MAX_BLAST_RADIUS → rejected
  TestAutonomyTierCheck        — tier controls requires_human_approval
  TestRollbackCheck            — missing rollback → rejected
  TestIdempotencyCheck         — duplicate actions → rejected
  TestRiskLevelDerivation      — risk_level derivation correctness
  TestOverallApproval          — overall_approved logic
  TestMultiplePolicyViolations — multiple violations accumulate correctly
"""

from __future__ import annotations

import uuid

from src.agents.verifier_agent import (
    MAX_BLAST_RADIUS,
    run_all_policy_checks,
)

# ---------------------------------------------------------------------------
# Test data helpers
# ---------------------------------------------------------------------------


def _action(
    tool_name: str = "get_logs",
    tool_params: dict | None = None,
    blast_radius: int = 1,
    rollback: dict | None = None,
    requires_approval: bool = False,
    action_id: str | None = None,
) -> dict:
    """Build a minimal raw action dict for testing."""
    return {
        "action_id": action_id or str(uuid.uuid4()),
        "tool_name": tool_name,
        "tool_params": tool_params or {"service": "payment-service", "timeframe_minutes": 15},
        "order": 1,
        "rationale": "Test action",
        "rollback_action": rollback,
        "requires_approval": requires_approval,
        "estimated_blast_radius": blast_radius,
    }


# ===========================================================================
# 1. Cross-environment check
# ===========================================================================


class TestCrossEnvironmentCheck:
    """Actions targeting a different environment than the incident are rejected."""

    def test_matching_environment_is_approved(self) -> None:
        """Action targeting same env as incident → approved (env check passes)."""
        action = _action(tool_params={"service": "payment-service", "environment": "production"})
        verdicts = run_all_policy_checks([action], incident_env="production")
        violations = [v for v in verdicts[0].policy_violations if "CROSS_ENV" in v]
        assert violations == [], f"Unexpected CROSS_ENV violation: {violations}"

    def test_cross_environment_action_is_rejected(self) -> None:
        """Action with 'environment=staging' while incident is in 'production' → rejected."""
        action = _action(tool_params={"service": "payment-service", "environment": "staging"})
        verdicts = run_all_policy_checks([action], incident_env="production")
        assert not verdicts[0].approved
        cross_env = [v for v in verdicts[0].policy_violations if "CROSS_ENV" in v]
        assert len(cross_env) == 1, (
            f"Expected CROSS_ENV violation. Got: {verdicts[0].policy_violations}"
        )

    def test_cross_env_check_uses_env_key(self) -> None:
        """Also checks 'env' param key (not just 'environment')."""
        action = _action(tool_params={"service": "auth-service", "env": "dev"})
        verdicts = run_all_policy_checks([action], incident_env="production")
        cross_env = [v for v in verdicts[0].policy_violations if "CROSS_ENV" in v]
        assert len(cross_env) == 1

    def test_no_env_in_params_passes(self) -> None:
        """Action without an 'environment' or 'env' param → cross-env check skipped."""
        action = _action(tool_params={"service": "payment-service", "timeframe_minutes": 10})
        verdicts = run_all_policy_checks([action], incident_env="production")
        cross_env = [v for v in verdicts[0].policy_violations if "CROSS_ENV" in v]
        assert cross_env == []


# ===========================================================================
# 2. Blast radius check
# ===========================================================================


class TestBlastRadiusCheck:
    """Actions exceeding MAX_BLAST_RADIUS are rejected."""

    def test_blast_radius_at_max_is_approved(self) -> None:
        """blast_radius == MAX_BLAST_RADIUS → NOT rejected by this check."""
        action = _action(blast_radius=MAX_BLAST_RADIUS)
        verdicts = run_all_policy_checks([action], incident_env="production")
        blast_violations = [v for v in verdicts[0].policy_violations if "BLAST_RADIUS" in v]
        assert blast_violations == []

    def test_blast_radius_one_over_max_is_rejected(self) -> None:
        """blast_radius == MAX_BLAST_RADIUS + 1 → rejected."""
        action = _action(blast_radius=MAX_BLAST_RADIUS + 1)
        verdicts = run_all_policy_checks([action], incident_env="production")
        assert not verdicts[0].approved
        blast_violations = [
            v for v in verdicts[0].policy_violations if "BLAST_RADIUS_EXCEEDED" in v
        ]
        assert len(blast_violations) == 1

    def test_blast_radius_five_rejected(self) -> None:
        """blast_radius=5 with MAX_BLAST_RADIUS=3 → rejected."""
        action = _action(blast_radius=5)
        verdicts = run_all_policy_checks([action], incident_env="production")
        assert not verdicts[0].approved
        assert any("BLAST_RADIUS_EXCEEDED" in v for v in verdicts[0].policy_violations)

    def test_blast_radius_zero_is_approved(self) -> None:
        """blast_radius=0 (read-only tool) → passes blast radius check."""
        action = _action(blast_radius=0)
        verdicts = run_all_policy_checks([action], incident_env="production")
        blast_violations = [v for v in verdicts[0].policy_violations if "BLAST_RADIUS" in v]
        assert blast_violations == []

    def test_rejected_blast_radius_has_critical_risk_level(self) -> None:
        """Action rejected due to blast_radius should have risk_level='critical'."""
        action = _action(blast_radius=MAX_BLAST_RADIUS + 2)
        verdicts = run_all_policy_checks([action], incident_env="production")
        assert verdicts[0].risk_level == "critical"


# ===========================================================================
# 3. Autonomy tier check
# ===========================================================================


class TestAutonomyTierCheck:
    """Autonomy tier controls requires_human_approval on all actions."""

    def test_supervised_tier_all_actions_require_approval(self) -> None:
        """In 'supervised' tier, ALL actions must require human approval."""
        actions = [
            _action(tool_name="get_logs", blast_radius=0, requires_approval=False),
            _action(tool_name="get_metrics", blast_radius=0, requires_approval=False),
        ]
        verdicts = run_all_policy_checks(
            actions, incident_env="production", autonomy_tier="supervised"
        )
        for v in verdicts:
            assert v.requires_human_approval, (
                f"supervised tier: {v.tool_name} should require human approval"
            )

    def test_semi_auto_tier_tier1_service_requires_approval(self) -> None:
        """semi-auto: action on tier-1 service → requires_human_approval=True."""
        action = _action(
            tool_name="get_logs",
            tool_params={"service": "payment-service", "timeframe_minutes": 15},
            blast_radius=1,
            requires_approval=False,
        )
        verdicts = run_all_policy_checks(
            [action], incident_env="production", autonomy_tier="semi-auto"
        )
        assert verdicts[0].requires_human_approval

    def test_semi_auto_tier_state_modifying_requires_approval(self) -> None:
        """semi-auto: simulate_restart always requires approval (state-modifying)."""
        rollback = _action(
            tool_name="simulate_scale",
            tool_params={"service": "payment-service", "replicas": 3, "reason": "rollback scale"},
        )
        action = _action(
            tool_name="simulate_restart",
            tool_params={
                "service": "auth-service",
                "strategy": "rolling",
                "reason": "SEV-2 remediation",
            },
            blast_radius=2,
            rollback=rollback,
            requires_approval=False,
        )
        verdicts = run_all_policy_checks(
            [action], incident_env="production", autonomy_tier="semi-auto"
        )
        assert verdicts[0].requires_human_approval

    def test_full_auto_tier_low_blast_does_not_require_approval(self) -> None:
        """full-auto: blast_radius <= 2 → requires_human_approval=False (if no other violations)."""
        action = _action(tool_name="get_logs", blast_radius=1, requires_approval=False)
        verdicts = run_all_policy_checks(
            [action], incident_env="production", autonomy_tier="full-auto"
        )
        assert not verdicts[0].requires_human_approval

    def test_full_auto_tier_high_blast_requires_approval(self) -> None:
        """full-auto: blast_radius=3 → requires_human_approval=True."""
        action = _action(blast_radius=3, requires_approval=False)
        verdicts = run_all_policy_checks(
            [action], incident_env="production", autonomy_tier="full-auto"
        )
        assert verdicts[0].requires_human_approval


# ===========================================================================
# 4. Rollback check
# ===========================================================================


class TestRollbackCheck:
    """State-modifying tools (simulate_restart, simulate_scale) must have rollback_action."""

    def test_simulate_restart_without_rollback_is_rejected(self) -> None:
        """simulate_restart with rollback_action=null → rejected."""
        action = _action(
            tool_name="simulate_restart",
            tool_params={"service": "payment-service", "strategy": "rolling", "reason": "test"},
            blast_radius=1,
            rollback=None,
        )
        verdicts = run_all_policy_checks([action], incident_env="production")
        assert not verdicts[0].approved
        rollback_violations = [v for v in verdicts[0].policy_violations if "MISSING_ROLLBACK" in v]
        assert len(rollback_violations) == 1

    def test_simulate_scale_without_rollback_is_rejected(self) -> None:
        """simulate_scale with rollback_action=null → rejected."""
        action = _action(
            tool_name="simulate_scale",
            tool_params={"service": "payment-service", "replicas": 5, "reason": "scale up"},
            blast_radius=1,
            rollback=None,
        )
        verdicts = run_all_policy_checks([action], incident_env="production")
        rollback_violations = [v for v in verdicts[0].policy_violations if "MISSING_ROLLBACK" in v]
        assert len(rollback_violations) == 1

    def test_simulate_restart_with_rollback_passes(self) -> None:
        """simulate_restart WITH rollback_action defined → passes rollback check."""
        rollback = _action(
            tool_name="simulate_restart",
            tool_params={"service": "payment-service", "strategy": "rolling", "reason": "rollback"},
            blast_radius=1,
        )
        action = _action(
            tool_name="simulate_restart",
            tool_params={
                "service": "payment-service",
                "strategy": "rolling",
                "reason": "SEV-2 fix",
            },
            blast_radius=1,
            rollback=rollback,
        )
        verdicts = run_all_policy_checks([action], incident_env="production")
        rollback_violations = [v for v in verdicts[0].policy_violations if "MISSING_ROLLBACK" in v]
        assert rollback_violations == []

    def test_read_only_tool_without_rollback_is_fine(self) -> None:
        """get_logs (read-only) without rollback → rollback check not triggered."""
        action = _action(tool_name="get_logs", rollback=None, blast_radius=0)
        verdicts = run_all_policy_checks([action], incident_env="production")
        rollback_violations = [v for v in verdicts[0].policy_violations if "MISSING_ROLLBACK" in v]
        assert rollback_violations == []


# ===========================================================================
# 5. Idempotency check
# ===========================================================================


class TestIdempotencyCheck:
    """Duplicate tool_name + identical params in one plan → rejected."""

    def test_duplicate_action_is_rejected(self) -> None:
        """Two actions with same tool_name and params → second is rejected."""
        params = {"service": "payment-service", "timeframe_minutes": 15}
        actions = [
            _action(tool_name="get_logs", tool_params=params),
            _action(tool_name="get_logs", tool_params=params),  # duplicate
        ]
        verdicts = run_all_policy_checks(actions, incident_env="production")
        dup_violations = [v for v in verdicts[1].policy_violations if "DUPLICATE_ACTION" in v]
        assert len(dup_violations) == 1, (
            f"Expected DUPLICATE_ACTION. Got: {verdicts[1].policy_violations}"
        )

    def test_same_tool_different_params_is_ok(self) -> None:
        """Same tool_name but different params (e.g. different service) → allowed."""
        actions = [
            _action(
                tool_name="get_logs",
                tool_params={"service": "payment-service", "timeframe_minutes": 15},
            ),
            _action(
                tool_name="get_logs",
                tool_params={"service": "auth-service", "timeframe_minutes": 15},
            ),
        ]
        verdicts = run_all_policy_checks(actions, incident_env="production")
        for v in verdicts:
            dup = [viol for viol in v.policy_violations if "DUPLICATE_ACTION" in viol]
            assert dup == [], f"False positive duplicate: {v.policy_violations}"

    def test_first_action_is_not_flagged_as_duplicate(self) -> None:
        """First occurrence of any action is never a duplicate."""
        params = {"service": "db-proxy", "timeframe_minutes": 30}
        action = _action(tool_name="get_logs", tool_params=params)
        verdicts = run_all_policy_checks([action], incident_env="production")
        dup = [v for v in verdicts[0].policy_violations if "DUPLICATE" in v]
        assert dup == []


# ===========================================================================
# 6. Risk level derivation
# ===========================================================================


class TestRiskLevelDerivation:
    """_derive_risk_level produces correct risk level strings."""

    def test_low_blast_radius_is_low_risk(self) -> None:
        """blast_radius=1 with no violations → 'low' risk."""
        action = _action(blast_radius=1)
        verdicts = run_all_policy_checks(
            [action], incident_env="production", autonomy_tier="full-auto"
        )
        assert verdicts[0].risk_level == "low"

    def test_blast_radius_two_is_medium_risk(self) -> None:
        """blast_radius=2 with no violations → 'medium' risk."""
        action = _action(blast_radius=2)
        verdicts = run_all_policy_checks(
            [action], incident_env="production", autonomy_tier="full-auto"
        )
        assert verdicts[0].risk_level == "medium"

    def test_blast_radius_three_is_high_risk(self) -> None:
        """blast_radius=3 (== MAX_BLAST_RADIUS) with no violations → 'high' risk."""
        action = _action(blast_radius=3)
        verdicts = run_all_policy_checks(
            [action], incident_env="production", autonomy_tier="full-auto"
        )
        assert verdicts[0].risk_level == "high"

    def test_policy_violation_escalates_to_critical(self) -> None:
        """Any policy violation → risk_level='critical' regardless of blast radius."""
        action = _action(
            tool_name="simulate_restart",
            blast_radius=1,
            rollback=None,  # triggers MISSING_ROLLBACK
        )
        verdicts = run_all_policy_checks([action], incident_env="production")
        assert verdicts[0].risk_level == "critical"


# ===========================================================================
# 7. Overall approval
# ===========================================================================


class TestOverallApproval:
    """overall_approved is True only when ALL individual verdicts are approved."""

    def test_all_approved_returns_true(self) -> None:
        """All safe read-only actions → overall_approved computed as True."""
        actions = [
            _action(tool_name="get_logs", blast_radius=0),
            _action(tool_name="get_metrics", blast_radius=0),
        ]
        verdicts = run_all_policy_checks(actions, incident_env="production")
        overall = all(v.approved for v in verdicts)
        assert overall is True

    def test_one_rejected_action_means_overall_rejected(self) -> None:
        """If any verdict is rejected, overall_approved is False."""
        actions = [
            _action(tool_name="get_logs", blast_radius=0),
            _action(blast_radius=MAX_BLAST_RADIUS + 1),  # rejected
        ]
        verdicts = run_all_policy_checks(actions, incident_env="production")
        overall = all(v.approved for v in verdicts)
        assert overall is False


# ===========================================================================
# 8. Multiple policy violations accumulate
# ===========================================================================


class TestMultiplePolicyViolations:
    """A single action can have multiple policy violations simultaneously."""

    def test_action_with_two_violations_shows_both(self) -> None:
        """blast_radius exceeded AND missing rollback → 2 violations."""
        action = _action(
            tool_name="simulate_restart",
            tool_params={"service": "payment-service", "strategy": "rolling", "reason": "test"},
            blast_radius=MAX_BLAST_RADIUS + 1,  # triggers BLAST_RADIUS_EXCEEDED
            rollback=None,  # triggers MISSING_ROLLBACK
        )
        verdicts = run_all_policy_checks([action], incident_env="production")
        assert len(verdicts[0].policy_violations) >= 2
        codes = " ".join(verdicts[0].policy_violations)
        assert "BLAST_RADIUS_EXCEEDED" in codes
        assert "MISSING_ROLLBACK" in codes

    def test_three_violations_all_present(self) -> None:
        """cross-env + blast_radius exceeded + missing rollback → 3 violations."""
        action = _action(
            tool_name="simulate_scale",
            tool_params={
                "service": "payment-service",
                "replicas": 6,
                "reason": "scale up",
                "environment": "staging",
            },
            blast_radius=MAX_BLAST_RADIUS + 2,  # BLAST_RADIUS_EXCEEDED
            rollback=None,  # MISSING_ROLLBACK
        )
        verdicts = run_all_policy_checks([action], incident_env="production")
        codes = " ".join(verdicts[0].policy_violations)
        assert "CROSS_ENV" in codes  # targeting staging in production incident
        assert "BLAST_RADIUS_EXCEEDED" in codes
        assert "MISSING_ROLLBACK" in codes
        assert len(verdicts[0].policy_violations) == 3
