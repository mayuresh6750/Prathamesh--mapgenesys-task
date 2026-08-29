# Running the Mini Agentic AI Platform

This document outlines the instructions for setting up and running the incident remediation platform.

## Prerequisites

1. **Python 3.11+**
2. **LLM API Key**: You must have either a Groq API Key or an OpenAI API Key to run the language models.

## Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/mayuresh6750/Prathamesh--mapgenesys-task.git
   cd Prathamesh--mapgenesys-task
   ```

2. **Install dependencies**:
   Assuming you have your virtual environment set up:
   ```bash
   pip install -r pyproject.toml
   # or via pip directly if using standard requirements
   pip install typer structlog pydantic langgraph langchain-openai langchain-groq colorama
   ```

3. **Set Environment Variables**:
   Export your API key in your terminal before running the application.
   
   **For Windows (PowerShell):**
   ```powershell
   $env:GROQ_API_KEY="your_groq_api_key_here"
   ```
   **For Linux/macOS:**
   ```bash
   export GROQ_API_KEY="your_groq_api_key_here"
   ```

## Running an Incident

The platform uses a CLI built with `typer`. You can run an incident simulation by pointing the script to one of the incident JSON files located in the `incident/` directory.

### Basic Run (Supervised Mode)
By default, the platform runs in `supervised` mode. It will pause and ask for `[y/N]` human approval before executing any remediation actions.

```bash
python src/main.py run --incident incident/INC-2024-001.json
```

### Dry Run (Mock LLM)
If you do not have an API key and just want to test the workflow logic, you can use the `--dry-run` flag. This uses a mocked LLM that returns hardcoded responses.

```bash
python src/main.py run --incident incident/INC-2024-001.json --dry-run
```

### Autonomy Tiers

You can control how autonomous the AI agents are by passing the `--autonomy-tier` flag.

1. **supervised** *(Default)*: Every action proposed by the AI requires explicit human approval via the terminal.
   ```bash
   python src/main.py run --incident incident/INC-2024-002.json --autonomy-tier supervised
   ```

2. **semi-auto**: Only high-risk actions (e.g., those affecting Tier-1 services or having a large blast radius) require human approval. Low-risk actions are executed automatically.
   ```bash
   python src/main.py run --incident incident/INC-2024-003.json --autonomy-tier semi-auto
   ```

3. **full-auto**: The platform will act entirely autonomously, executing all actions without human intervention (unless the estimated blast radius is extremely critical).
   ```bash
   python src/main.py run --incident incident/INC-2024-001.json --autonomy-tier full-auto
   ```

## Viewing Traces

Every incident run generates a detailed, step-by-step trace of exactly what the agents discussed, what decisions they made, and what API calls were sent to the tools. 

When the workflow finishes, the CLI will output a **Trace Location** path (e.g., `traces/6c0a2950-.../trace.jsonl`). You can view this file to audit the AI's reasoning process.
