# Mini Agentic AI Platform

A multi-agent incident analysis and remediation Proof of Concept (POC) demonstrating a structured, observable, and deterministic approach to autonomous agentic workflows.

## Architecture Overview

```text
       [ Incident JSON ]
              │
              ▼
    ╭───────────────────╮
    │   Orchestrator    │
    ╰─────────┬─────────╯
              │ (1) Delegate
              ▼
    ╭───────────────────╮
    │   Planner Agent   │ ─── Decomposes incident into sub-tasks
    ╰─────────┬─────────╯
              │ (2) Investigate
              ▼
    ╭───────────────────╮     ╭─────────────────╮
    │ Investigator Agent│ ──▶ │ RAG / Knowledge │ (Extracts metrics, logs, runbooks)
    ╰─────────┬─────────╯     ╰─────────────────╯
              │ (3) Action Plan
              ▼
    ╭───────────────────╮
    │    Infra Agent    │ ─── Proposes deterministic remediations + rollback plans
    ╰─────────┬─────────╯
              │ (4) Verify
              ▼
    ╭───────────────────╮
    │  Verifier Agent   │ ─── Validates safety policies (Human-in-the-loop if needed)
    ╰─────────┬─────────╯
              │ (5) Execute
              ▼
    ╭───────────────────╮
    │    Tool Server    │ ─── Executes safe actions (dry-run/mocked in POC)
    ╰───────────────────╯
```

## Components

| Component | Responsibility | File Location |
| :--- | :--- | :--- |
| **Orchestrator** | Enforces the finite state machine and coordinates agents. | `src/orchestrator/` |
| **Planner** | High-level decomposition of incident into tasks. | `src/agents/planner_agent.py` |
| **Investigator** | Analyzes logs and metrics; fetches runbooks via RAG. | `src/agents/investigator_agent.py` |
| **Infra** | Formulates concrete infrastructure actions and rollbacks. | `src/agents/infra_agent.py` |
| **Verifier** | Deterministic rule checking for safety + LLM explanations. | `src/agents/verifier_agent.py` |
| **Tool Server** | Single unified interface for all tool execution. | `src/tools/tool_server.py` |
| **Tracer** | Hierarchical JSONL logging (Workflow → Agent → Step → Tool). | `src/observability/` |
| **Evaluator** | Offline trajectory validation and invariant checking. | `src/evaluation/` |

## Data Flow

- **Control Plane**: The `Orchestrator` uses a strict Finite State Machine (`src/orchestrator/transitions.py`). The LLM does **not** dictate workflow progression; it only returns payloads that the FSM uses to transition states.
- **Data Plane**: Agents communicate purely through structured `A2AMessage` objects (using Pydantic v2) containing metadata, trace correlations, and strongly-typed payloads.
- **Observability**: Every single step is tracked in `traces/<run_id>/trace.jsonl` maintaining strict structural hierarchy without data loss.

## Quick Start

### 1. Installation
Ensure you have Python 3.11+.

```bash
# Clone the repository
git clone https://github.com/your-org/mini-agentic-platform.git
cd mini-agentic-platform

# Install dependencies
pip install -e ".[dev]"
```

### 2. Environment Variables
Create a `.env` file in the root directory:
```bash
GROQ_API_KEY=your_groq_api_key_here
# Optional fallback
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Run a Workflow
```bash
python -m src.main run --incident incident/INC-2024-001.json
```

## Demo Script

Follow these steps to run an end-to-end demo showing all 5 checkpoints:

1. **Start the workflow (Dry-run mode)**
   ```bash
   python -m src.main run --incident incident/INC-2024-001.json --dry-run
   ```
   *Note: This generates a mock trace simulating the Planning, Retrieval, Verification, and Action stages.*

2. **Review the Trace History**
   Replace `<run_id>` with the UUID generated in step 1.
   ```bash
   python -m src.main replay --run-id <run_id>
   ```
   *You will see a rich table displaying exact state transitions and agent actions.*

3. **Check available tools**
   ```bash
   python -m src.main list-tools
   ```

4. **Rebuild the Knowledge Graph (RAG)**
   ```bash
   python -m src.main index
   ```

## Running Evaluations

You can evaluate any completed trace deterministically against offline rules (Invariant Checks and Trajectory Grading):

```bash
python -m src.main eval --run-id <run_id>
```

## Running Tests

Run the full suite of unit, contract, and evaluation tests:

```bash
pytest tests/ -v
```
