"""
src/agents/__init__.py

Agents sub-package for the Mini Agentic AI Platform.

Contains four agents:
  - Planner      — decomposes the incident into an investigation plan
  - Investigator — retrieves and correlates evidence from logs/metrics/runbooks
  - Infra        — proposes and (simulated) executes remediation actions
  - Verifier     — deterministic safety checks + human-readable LLM explanation

VERSION and PROMPT_VERSION are read by BaseAgent.agent_version and used in
trace metadata to ensure full reproducibility of every run.
"""

# ---------------------------------------------------------------------------
# Agent implementation versions
# Bump the version when an agent's logic changes between phases.
# ---------------------------------------------------------------------------
VERSION: dict[str, str] = {
    "planner": "1.0.0",
    "investigator": "1.0.0",
    "infra": "1.0.0",
    "verifier": "1.0.0",
}

# ---------------------------------------------------------------------------
# Prompt file versions
# Maps each agent to the versioned prompt filename (without path).
# Lives in src/agents/prompts/<name>.txt
# Changing a prompt = new file (e.g. planner_v2.txt), not editing the old one.
# ---------------------------------------------------------------------------
PROMPT_VERSION: dict[str, str] = {
    "planner": "planner_v1",
    "investigator": "investigator_v1",
    "infra": "infra_v1",
    "verifier": "verifier_v1",
}
