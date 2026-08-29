# Mini Agentic AI Platform â€” Developer Log

This log tracks every engineering decision made during the build of the
Mini Agentic AI Platform POC. Entries follow the **What / Why / How / Trade-offs**
template. Maintained throughout all phases.


## Project Summary

- **Total phases completed:** 9
- **Total files created:** ~20 (core logic, config, CI, tooling)
- **Key architectural decisions:**
  - Strict Separation of Control Plane (Orchestrator FSM) vs. Data Plane (Agent Prompts).
  - Used local, embedded dependencies where possible for easy deployment (BM25 for search, local LLM embeddings via HuggingFace).
  - Enforced a secure multi-agent communication pattern using Pydantic strictly defined interfaces and explicit context sharing (A2A Message Schema).
- **How to run the demo end-to-end:**
  - Execute python -m src.main run --incident incident/INC-2024-001.json --dry-run to witness the complete run across planning, retrieving, investigating, acting, and verifying.
  - Run python -m src.main replay --run-id <id> for the trace inspection.
- **What the evaluation scores mean:**
  - TrajectoryEvaluator deterministically grades the observability output trace against a 10-point scale checklist of expected safety metrics. A perfect 1.0 indicates a highly reliable and safe incident remediation process.

---

## Phase 1 â€” Project Scaffold & Synthetic Data

**Date:** 2024-11-15  
**Author:** Platform Engineering  
**Duration:** ~4 hours

---

### What

Scaffolded the complete project skeleton and generated all synthetic input data
that the client did not provide. Created:

**Project structure:**
- `pyproject.toml` â€” hatchling build backend, all 15 runtime dependencies declared
- `.env.example` â€” template showing all required/optional environment variables
- `src/__init__.py`, `src/config.py` â€” Pydantic BaseSettings singleton
- `src/agents/__init__.py`, `src/agents/prompts/README.md` â€” agent sub-package
- `tests/__init__.py` â€” test package
- `traces/.gitkeep` â€” output directory stub

**Synthetic incident:**
- `incident/INC-2024-001.json` â€” SEV-2, payment-service 5xx spike, DB pool exhaustion

**Synthetic log files (data/logs/):**
- `payment-service.log` â€” 69 lines, 14:02â€“14:32Z window
- `auth-service.log` â€” 47 lines, secondary victim perspective
- `api-gateway.log` â€” 49 lines, proxy-level 5xx view
- `db-proxy.log` â€” 51 lines, root cause perspective with smoking-gun signals

**Synthetic metrics (data/metrics/):**
- `payment-service.json` â€” error_rate spikes to 18.5%, p99 to 4800ms at minute 17
- `auth-service.json` â€” softer impact, error_rate max 3.1%
- `db-proxy.json` â€” pool utilization 45â†’98%, queue depth 0â†’47

**Runbooks (data/runbooks/):**
- `payment-service-restart.md` â€” explicitly warns this is WRONG for pool exhaustion
- `db-connection-pool-reset.md` â€” correct remediation with admin API payloads
- `circuit-breaker-open.md` â€” manual circuit control with state machine diagram
- `scale-out-procedure.md` â€” warns scaling worsens pool exhaustion (with math)

**Infrastructure metadata (data/infra_metadata/):**
- `services.json` â€” 5 services with full operational metadata
- `dependency_graph.json` â€” edges + pre-computed blast_radius_rules per node
- `owners.json` â€” team contacts, PagerDuty escalation paths, approval requirements

---

### Why

The client brief specified:
> "Access to logs, metrics, runbooks, and infrastructure metadata"

But provided **none of these assets**. Without synthetic data, the POC cannot
demonstrate any meaningful agent behavior â€” every agent would either fail at
startup or produce trivially empty outputs.

We chose to create the data ourselves (rather than using placeholder stubs) for
three reasons:

1. **The demo narrative must be coherent end-to-end.** The agents will search logs,
   correlate metrics with timestamps, read runbooks, and compute blast radius. All
   of these must tell a consistent story about a single incident.

2. **The incident must exercise all 4 agents non-trivially.** We chose DB connection
   pool exhaustion specifically because:
   - The naive fix (pod restart) is wrong â€” the Investigator must discover this
   - The correct fix (pool reset) requires reading runbooks and metrics together
   - The blast radius is non-trivial (db-proxy affects 3 services â†’ exactly at the MAX_BLAST_RADIUS=3 limit)
   - The Verifier must make a real safety decision, not a trivial one

3. **The data must be temporally consistent.** All log timestamps, metric time-series,
   and incident timeline point to the same window (14:02â€“14:32Z on 2024-11-15) so
   that the Investigator's cross-signal correlation is meaningful.

---

### How

**Incident selection:** Chose "payment service 5xx spike due to DB connection pool
exhaustion" over alternatives (OOM kill, deployment rollback, cert expiry) because:
- It involves a shared infrastructure component (db-proxy), making blast radius interesting
- The correct fix is counter-intuitive (pool reset > pod restart)
- It has a realistic timeline that fits in 30 minutes

**Log design:** Logs follow a structured format `[TIMESTAMP] LEVEL service=X trace_id=Y msg="Z" k=v`.
The timestamp progression is consistent: normal phase (14:02â€“14:15), degradation (14:15â€“14:19),
circuit breaker (14:19â€“14:32). db-proxy logs intentionally contain the first signals
(minute 13â€“14) before payment-service errors appear (minute 17) â€” establishing causality.

**Metrics design:** 30 data points at 1-minute granularity, aligned to the log window.
The `annotations` field in each JSON explains what each inflection point represents â€”
this helps the Investigator agent find the right data without hallucinating.

**Runbook design:** Each runbook contains explicit cross-references to other runbooks
and warnings about when NOT to use it. This tests whether the agent can correctly
navigate the runbook ecosystem rather than picking the first result it finds.

**Config design:** `src/config.py` uses a Pydantic BaseSettings singleton.
This prevents multiple `.env` parses across the codebase and ensures that config
validation errors surface immediately at startup.

---

### Trade-offs

| Decision | Alternative | Reason Chosen |
|----------|-------------|---------------|
| 30-min log window, 60-100 lines | Shorter/longer | 60-100 lines is enough signal without being overwhelming for LLM context windows |
| hatchling build backend | setuptools | Simpler config, modern, no separate setup.py needed |
| `settings` singleton in config.py | `get_settings()` factory | Simpler import ergonomics; fine for a POC where threading isn't a concern |
| Flat JSON for metrics (not Parquet/CSV) | Parquet/CSV | JSON is directly readable by the LLM tool layer; no parse libraries needed |
| Pre-computed blast_radius_rules in dependency_graph.json | Graph traversal at runtime | Makes the Verifier's deterministic check O(1) lookup; avoids runtime NetworkX traversal bugs |
| Explicit "wrong action" warnings in runbooks | Neutral runbooks | Forces the Investigator to demonstrate reasoning, not just retrieval |
| db-proxy blast radius = MAX_BLAST_RADIUS (3) | Higher or lower | Makes the safety check genuinely boundary-testing â€” ALLOW but flag, not trivial BLOCK |

---

### Next Phase Preview

Phase 2 will build:
- `BaseAgent` abstract class with async `run()` interface
- `A2AMessage` Pydantic model for inter-agent communication
- `TraceEvent` Pydantic model for observability
- `WorkflowState` enum with all 13 states
- Structlog configuration

---

## Phase 2 â€” Base Agent Infrastructure & A2A Messaging

**Date:** 2024-11-15  
**Author:** Platform Engineering  
**Duration:** ~3 hours

---

### What

Built the foundational infrastructure that all 4 agents share:

**`src/agents/base_agent.py`** â€” A2A schema + BaseAgent:
- `MessageRole` enum (PLANNER, INVESTIGATOR, INFRA, VERIFIER, ORCHESTRATOR)
- `MessageType` enum (7 types: TASK_ASSIGN â†’ SAFETY_VERDICT â†’ ERROR)
- `Evidence` Pydantic model â€” confidence-scored evidence with source citations
- `A2AMessage` â€” the typed envelope for all inter-agent communication
- `TraceEvent` + `TraceLevel` â€” 4-level trace hierarchy model (Workflowâ†’Agentâ†’Stepâ†’ToolCall)
- `TracerProtocol` â€” runtime-checkable Protocol so BaseAgent doesn't import the concrete Tracer
- `BaseAgent` abstract class with:
  - `_call_llm()` â€” 3x exponential-backoff retry (1s, 2s, 4s), empty-content detection
  - `_emit_trace()` â€” non-fatal (failures logged, never propagated)
  - `_build_reply()` â€” enforces ORCHESTRATOR-only routing
  - `agent_version` property â€” reads from `agents.VERSION`

**`src/llm_client.py`** â€” LLM client abstraction:
- `LLMResponse` Pydantic model (content, model, input_tokens, output_tokens, latency_ms)
- `BaseLLMClient` ABC â€” one public method: `async complete(system, user, max_tokens)`
- `GroqLLMClient` â€” Groq SDK, AsyncGroq, temperature=0.1
- `OpenAILLMClient` â€” OpenAI AsyncOpenAI, same interface
- `MockLLMClient` â€” keyword â†’ canned JSON, zero latency, CI-safe
- `CANNED_RESPONSES` â€” 6 keywords covering all 4 agent response types
- `get_llm_client(settings)` factory

**`src/agents/__init__.py`** â€” VERSION + PROMPT_VERSION dicts

**`src/config.py`** â€” Tightened `llm_provider` to `Literal["groq","openai","mock"]`

**`tests/unit/test_base_agent.py`** â€” 18 test cases across 5 classes

---

### Why

**Why a TracerProtocol (not importing the concrete Tracer)?**  
The concrete Tracer (which writes JSONL to disk) will be implemented in a later
phase. If BaseAgent imported it directly, we'd have a circular dependency chain
and all tests would require the filesystem infrastructure. Using a Protocol
breaks the cycle â€” BaseAgent only depends on the interface, not the implementation.

**Why exponential backoff (not fixed delay)?**  
Groq's free tier has rate limits. A fixed 1-second delay could hammer the API
during a temporary overload burst, making things worse. Exponential backoff
(1s â†’ 2s â†’ 4s) gives the service time to recover and is standard practice
for cloud API resilience.

**Why validate empty content as a failure (retry)?**  
The Groq API occasionally returns an empty `choices[0].message.content` string
under very rare conditions (token limit edge case). Empty content would cause a
cryptic downstream error (JSON parse failure in the agent). Detecting and retrying
it here gives a much cleaner error surface.

**Why `temperature=0.1` for all providers?**  
Agents must produce structured output (JSON-like reasoning). Higher temperatures
introduce randomness that breaks JSON parsing and makes the system non-reproducible
across runs. 0.1 gives just enough variation to avoid repetitive reasoning while
keeping output parseable.

**Why `MockLLMClient` with keyword matching instead of exact string matching?**  
The prompts sent to the LLM will change between phases as we refine them. If
the mock matched full prompt strings, every prompt change would break CI.
Keyword matching (e.g. "remediat" matches "remediation" and "remediate") makes
the mock forward-compatible with prompt evolution.

---

### How

**BaseAgent dependency injection:** The constructor takes `llm_client`, `tool_server`,
and `tracer` as parameters. No imports of concrete classes inside BaseAgent â€” only
the abstract `BaseLLMClient` type and the `TracerProtocol`. This means the test
suite can swap any of these without patching module-level imports.

**A2AMessage routing rule:** `_build_reply()` hard-codes `to_agent=MessageRole.ORCHESTRATOR`.
Agents physically cannot address messages to other agents â€” the architecture
constraint is enforced in code, not just documented.

**Retry implementation:** The retry loop is in `_call_llm` rather than in each
concrete agent's `handle()`. This means retry behavior is uniform across all
4 agents with zero per-agent boilerplate.

**Test structure:** `_ConcreteAgent` is a minimal stub that calls `_build_reply()`.
This lets us test all inherited behavior (retry, trace, reply construction) without
implementing any agent business logic. Tests patch `asyncio.sleep` to prevent
actual delays in CI.

---

### Trade-offs

| Decision | Alternative | Reason Chosen |
|----------|-------------|---------------|
| `TracerProtocol` (structural subtyping) | Abstract base class | No circular import; Tracer can be implemented in any phase |
| Empty content treated as failure | Accept empty and let agent handle it | Cleaner error surface; all retry logic stays in one place |
| `_build_reply` always routes to ORCHESTRATOR | Let agents set `to_agent` freely | Enforces the architecture constraint that agents don't talk directly |
| `CANNED_RESPONSES` defined in `llm_client.py` | Separate `fixtures/` file | Keeps mock data co-located with the mock class; imported by tests directly |
| `Literal["groq","openai","mock"]` in config | Plain `str` | Pydantic validates at startup; IDE gets autocomplete; exhaustive match is checkable |
| 18 unit tests (not integration tests) | Integration tests with real Groq API | CI must never need an API key; MockLLMClient makes all tests offline |

---

### Next Phase Preview

Phase 3 will build:
- `WorkflowState` Enum (13 states: INITIALIZING â†’ RESOLVED/FAILED)
- `Orchestrator` state machine with pure-Python transition table
- `TraceWriter` â€” concrete Tracer that writes JSONL, redacts sensitive fields
- Per-run directory creation under `traces/<run_id>/`

---

## Phase 3 â€” MCP-Style Tool Server & Simulated Infrastructure Tools

**Date:** 2024-11-15  
**Author:** Platform Engineering  
**Duration:** ~3 hours

---

### What

Built the complete tool layer â€” the only path through which agents interact with infrastructure:

**`src/tools/tool_server.py`** â€” Core ToolServer:
- `ExecutionContext` Pydantic model (tenant_id, environment, requesting_agent, trace_id, dry_run)
- `ToolError` Pydantic model (code, message, details)
- `ToolResult` Pydantic model â€” uniform envelope for all tool calls
- `ToolDefinition` Pydantic model with `arbitrary_types_allowed=True` for the async handler callable
- `ToolServer` class â€” 5-step execution pipeline: existence â†’ env scope â†’ tenant scope â†’ JSON Schema validation â†’ handler invocation
- All exceptions caught and wrapped â€” `ToolServer.execute()` never raises to the caller

**5 simulated tools** (each in its own file, each with `TOOL_DEFINITION`):
- `get_logs` v1.0 â€” reads `data/logs/<service>.log`, filters by last-N-minutes relative to file's own latest timestamp (incident-replay-safe)
- `get_metrics` v1.0 â€” reads `data/metrics/<service>.json`, returns last N data points with generated ISO-8601 timestamps and annotations
- `simulate_restart` v1.0 â€” validates service, loads blast radius from graph, updates `_RESTART_STATE` (dry_run=False only), restricted to `["production","staging"]`
- `simulate_scale` v1.0 â€” validates max_replicas from services.json, projects DB connection count (replicas Ã— db_connections_per_pod), restricted to `["production","staging"]`
- `get_dependency_graph` v1.0 â€” builds networkx DiGraph, BFS up to 3 hops, returns pre-computed blast_radius_rules

**`src/tools/__init__.py`** â€” `build_tool_server()` single-factory entrypoint

**`tests/contract/test_tool_contracts.py`** â€” 36 contract tests across 6 test classes

---

### Why

**Why "contract tests" (not unit tests) for tools?**  
Tools interact with real synthetic data files â€” they have no LLM dependency but they do have a filesystem dependency. Using real files (rather than mocking file reads) means the test suite also validates that the synthetic data itself is internally consistent. For example, `test_db_proxy_blast_radius_is_three` fails if someone edits `dependency_graph.json` and breaks the blast radius logic.

**Why `env_scope=["production","staging"]` for the write tools?**  
Restricting `simulate_restart` and `simulate_scale` to production/staging enforces that no agent can accidentally trigger an action against a dev environment where the data model differs. It also gives us a meaningful PERMISSION_DENIED test case.

**Why does `get_logs` use the log file's own latest timestamp as "now"?**  
All logs are timestamped in November 2024. If we compared against `datetime.now()`, the "last 30 minutes" filter would always return 0 lines, making the tool useless for replaying the incident. Using the file's maximum timestamp as the synthetic "current time" makes the tool correct both in live use (where logs are recent) and in replays.

**Why does `get_dependency_graph` use pre-computed `blast_radius_rules` instead of deriving from the subgraph?**  
A `depth=1` query on `payment-service` would give a subgraph that doesn't include the `auth-service â†’ db-proxy` edge. If we derived blast radius from the subgraph, we'd undercount. The pre-computed rules in `dependency_graph.json` were designed to be authoritative â€” they account for all transitive impacts regardless of query depth.

**Why does `simulate_scale` project `db_connections_projected`?**  
Scaling payment-service from 3â†’7 replicas would demand 105 DB connections (7 Ã— 15), which exceeds the db-proxy pool max of 100. Without this projection, the Verifier would not have enough data to block a dangerous scale-out. The tool surfaces this number so policy checks can be deterministic.

---

### How

**ToolServer execution pipeline:** 5 ordered checks ensure errors are caught at the earliest appropriate stage. Environment scope is checked before JSON Schema validation so agents get a security error (not a confusing validation error) when operating in the wrong environment.

**Handler signature `(context, context) â†’ dict`:** Context is passed as the first argument so handlers can check `context.dry_run` before any I/O. This is the only way the tool layer can enforce the "no side effects in dry_run" invariant without relying on the agent to remember.

**Module-level `_RESTART_STATE` / `_SCALE_STATE`:** These deliberately module-level dicts simulate the in-memory audit log. Contract tests clear them via direct import (`_restart_mod._RESTART_STATE.clear()`) â€” this is the only place in the codebase that directly touches internal state, and it's only in tests.

**`build_tool_server()` factory:** All 5 tools registered in one call. Adding a new tool in future phases is a one-line change in `__init__.py` â€” no changes needed in the agent code.

---

### Trade-offs

| Decision | Alternative | Reason Chosen |
|----------|-------------|---------------|
| Handler signature `(context, params)` â€” context first | `(params, context)` | Context-first makes `dry_run` check the first thing handlers see; harder to forget |
| Module-level `_RESTART_STATE` dict | Class-level on ToolServer | Tools are stateless callables; per-tool state belongs to the tool module, not the server |
| Pre-computed blast radius in JSON | Runtime networkx traversal | Depth-limited traversal can miss transitive impacts; pre-computed is always correct |
| Synthetic "now" from log file's latest timestamp | `datetime.now()` | Makes the tool incident-replay-safe without any special setup |
| `env_scope` per ToolDefinition | Global server-level env filter | Per-tool scope is more granular â€” read tools can work in dev, write tools cannot |
| Contract tests use real data files | Mock file reads | Also validates synthetic data consistency (e.g., blast radius == 3 in the JSON) |

---

### Next Phase Preview

Phase 4 will build:
- `WorkflowState` Enum (13 states)
- `Orchestrator` state machine with pure-Python transition table (no LLM in transitions)
- `TraceWriter` â€” concrete Tracer: JSONL writer with sensitive-field redaction
- Per-run `traces/<run_id>/` directory creation
- Structlog configuration for the full application

---

## Phase 4 â€” Hybrid RAG Pipeline & Knowledge Graph

**Date:** 2024-11-15  
**Author:** Platform Engineering  
**Duration:** ~3 hours

---

### What

Built the complete retrieval-augmented generation layer that the Investigator agent will use to look up runbooks and infrastructure documentation:

**`src/rag/embedder.py`** â€” `LocalEmbedder`:
- BAAI/bge-small-en-v1.5, Apache 2.0, ~130MB, CPU-only, no API key
- True Python singleton via `__new__` â€” one model instance per process
- Lazy loading â€” model only downloaded on first `encode_*` call
- `encode_documents()` â€” no BGE prefix (passages); `encode_query()` â€” BGE retrieval prefix
- `normalize_embeddings=True` â€” cosine similarity reduces to dot product

**`src/rag/indexer.py`** â€” `KnowledgeIndexer` + `Document`:
- Walks `data/runbooks/*.md` and `data/infra_metadata/*.json`
- 300-word chunks, 50-word overlap (BGE-small optimal range)
- `_json_to_text()` converts structured JSON into human-readable sentences for better BM25 + embedding quality
- `_extract_services_from_stem()` â€” service metadata tagging per runbook filename
- `BM25Okapi` + embedding matrix built from the same tokenized corpus
- `save_index()` / `load_index()` â€” pickle persistence for fast re-runs

**`src/rag/retriever.py`** â€” `HybridRetriever` + `RetrievedDoc`:
- BM25 lexical search â†’ ranked list
- Cosine similarity (dot product on normalised vectors) â†’ ranked list
- RRF fusion with k=60 (Cormack et al., 2009)
- Only documents with BM25 score > 0 receive a BM25 rank (avoids polluting RRF with zero-match documents)
- Post-fusion metadata filters: `service`, `env`, `doc_type`
- Returns `RetrievedDoc` with all three individual scores populated

**`src/rag/knowledge_graph.py`** â€” `ServiceKnowledgeGraph` + `BlastRadiusReport`:
- Heterogeneous NetworkX DiGraph: service, runbook, and owner nodes
- Blast radius via reversed-graph BFS: `nx.single_source_shortest_path_length(G.reverse(), service, cutoff=depth)`
- `risk_level` derived: NONE / LOW / MEDIUM / HIGH
- `get_runbooks_for_service()`, `get_owner()`, `find_path()` helpers

**`src/rag/__init__.py`** â€” `build_rag_pipeline()` factory

**`tests/unit/test_rag_retriever.py`** â€” 31 tests across 5 test classes, zero model downloads

---

### Why

**Why BAAI/bge-small-en-v1.5 over all-MiniLM-L6-v2?**  
BGE-small outperforms MiniLM on MTEB retrieval benchmarks (not just similarity tasks). The BGE query prefix ("Represent this sentence for searching relevant passages:") specifically improves passage retrieval quality â€” this is a model fine-tuning detail that is easy to miss but significantly impacts results.

**Why convert JSON to human-readable text before indexing?**  
BM25 and embedding models are designed for natural language, not JSON syntax. The raw JSON string `{"directly_affected": ["payment-service"]}` gives poor BM25 recall because the tokenizer splits on brackets and quotes. The converted string "If db-proxy fails, it directly affects payment-service" produces much better keyword overlap with queries like "which services are affected when db-proxy goes down".

**Why post-fusion metadata filtering instead of pre-filtering?**  
If we pre-filter the corpus before BM25/embedding, we distort the RRF rankings â€” a document that is rank 1 globally might become rank 50 in a pre-filtered corpus just because similar documents were removed. Post-filtering preserves ranking integrity and gives agents globally-meaningful scores.

**Why reversed-graph BFS for blast radius?**  
Edges go FROM caller TO callee (Aâ†’B means A depends on B). The blast radius of B is "all services that call B". In the original graph, these are predecessors of B. Reversing the graph converts them to successors, making them naturally reachable by BFS. One `G.reverse()` call + `nx.single_source_shortest_path_length()` covers all depths correctly in O(V+E).

**Why hash-seeded MockEmbedder in tests?**  
A MockEmbedder that returns zeros (common approach) makes all cosine similarities identical. A MockEmbedder that returns random vectors makes the ranking non-deterministic between runs. Hash-seeding with the text produces reproducible, non-degenerate vectors per test run â€” semantic test assertions remain valid and deterministic.

---

### How

**Build pipeline:** `KnowledgeIndexer.build()` â†’ `(BM25Okapi, embedding_matrix, documents)`. Both indexes share the same corpus and document list, ensuring they are always in sync.

**Text extraction:** `_json_to_text()` detects the JSON file type from its structure (services.json â†’ list of services, dependency_graph.json â†’ edges + blast radius rules, owners.json â†’ ownership map) and generates natural-language sentences for each.

**RRF only scores candidates with positive BM25 or semantic scores:** `_score_array_to_ranks()` excludes zero-score documents from the rank dict. This prevents BM25's O(N) zero scores from each getting `1/(60 + N)` contribution in RRF, which would penalise the semantically-relevant documents.

**One-line bug fix:** `dependency_graph.json` has a top-level `"description"` string key inside `blast_radius_rules`. Added `if not isinstance(rule, dict): continue` to skip it robustly.

---

### Trade-offs

| Decision | Alternative | Reason Chosen |
|----------|-------------|---------------|
| 300-word chunks, 50-word overlap | Fixed-token chunking (tiktoken) | Word-based is simpler, no tokenizer dependency; BGE-small handles 512 tokens which â‰ˆ 400 words |
| BGE-small (384-dim) | all-MiniLM (384-dim) | Higher MTEB retrieval scores; explicit query prefix improves recall |
| Post-fusion metadata filtering | Pre-filtering corpus | Preserves globally-meaningful rank scores; post-filter doesn't distort RRF |
| Reversed-graph BFS for blast radius | Traversing predecessors manually | NetworkX `G.reverse()` + BFS is cleaner, handles depth correctly, handles disconnected graphs |
| Pickle for index persistence | JSON / numpy .npy | BM25Okapi object is not JSON-serialisable; pickle handles it in one call |
| Hash-seeded MockEmbedder in tests | Zero vectors / random seed | Reproducible non-degenerate vectors â€” semantic test assertions remain valid |

---

### Next Phase Preview

Phase 5 will build:
- `Orchestrator` state machine with `WorkflowState` Enum (13 states)
- `TraceWriter` â€” concrete Tracer: JSONL writer with sensitive-field redaction
- Per-run `traces/<run_id>/` directory creation
- Structlog JSON configuration for the full application


---

## Phase 5 â€” Specialised Agents (Planner, Investigator, Infra, Verifier)

**Date:** 2024-11-15
**Author:** Platform Engineering
**Duration:** ~3 hours

---

### What

Built all 4 specialised agent implementations, 4 versioned prompt files, and 2 test modules.

**Prompt files (src/agents/prompts/):**
- planner_v1.txt â€” Incident decomposition; requires strict JSON output
- investigator_v1.txt â€” Evidence synthesis; enforces source citations + confidence bounds
- infra_v1.txt â€” Action plan generation; requires rollback + blast radius per action
- verifier_explanation_v1.txt â€” ONLY for human-readable summary; no verdicts

**src/agents/planner_agent.py** â€” PlannerAgent:
- Converts raw incident dict -> LLM call -> DecompositionOutput (Pydantic validated)
- _parse_and_validate() strips markdown fences
- Both helpers are module-level (not methods) - testable without agent construction

**src/agents/investigator_agent.py** â€” InvestigatorAgent:
- Metric anomaly detection is 100% deterministic Python (threshold comparisons) â€” no LLM
- LLM only synthesises narrative on top of pre-computed anomalies
- Every Evidence item carries source + citations

**src/agents/infra_agent.py** â€” InfraAgent:
- Uses dry_run=True for all tool calls during planning
- validate_params() pre-screens every proposed action
- Invalid actions flagged but not stripped - Verifier is final authority

**src/agents/verifier_agent.py** â€” VerifierAgent:
- 5 deterministic policy checks in run_all_policy_checks() (module-level, no LLM)
- LLM called ONLY for explanation summary text - not for verdicts
- LLM failure in _generate_explanation() falls back to deterministic text
- Three autonomy tiers: supervised / semi-auto / full-auto

**src/tools/tool_server.py** (updated):
- Added validate_params(tool_name, params) -> (bool, str)

**tests/unit/test_planner.py** â€” 18 tests across 3 classes
**tests/unit/test_verifier.py** â€” 24 tests across 8 classes, all deterministic (no LLM)

---

### Safety Design Principle

The Verifier s core safety invariant: if the LLM fails, verdicts must still be correct.
run_all_policy_checks() is pure Python with zero LLM dependency. This makes the Verifier
immune to prompt injection attacks originating from the InfraAgent s LLM output.


---

## Phase 6 â€” Orchestrator State Machine

**Date:** 2024-11-15
**Author:** Platform Engineering
**Duration:** ~2.5 hours

---

### What

Built the full orchestrator layer: state enum, pure transition rules, WorkflowRun, and 27 tests.

**`src/orchestrator/states.py`** â€” WorkflowState (13 states as str-Enum):
  `INITIALIZED` | `INCIDENT_RECEIVED` | `PLANNING` | `INVESTIGATING` |
  `EVIDENCE_GATHERED` | `ACTION_PLANNING` | `SAFETY_CHECKING` |
  `AWAITING_APPROVAL` | `EXECUTING` | `VALIDATING_OUTCOME` |
  `RESOLVED` | `FAILED` | `ROLLED_BACK`

  str-Enum mixin: states serialise to JSON strings without a custom encoder.

**`src/orchestrator/transitions.py`** â€” Pure transition module (zero side effects):
- `VALID_TRANSITIONS`: adjacency list of the state machine graph
- `can_transition(current, next_state) -> bool`: single source of truth for guard
- `get_valid_transitions(current) -> list[WorkflowState]`
- `is_terminal(state) -> bool`
- `TERMINAL_STATES`, `SUCCESS_STATES`, `FAILURE_STATES`: derived frozensets

**`src/orchestrator/graph.py`** â€” `WorkflowRun` + `WorkflowEvent` + `WorkflowResult`:
- `_transition()`: validates via `can_transition()`, appends `WorkflowEvent`, persists `state.json` after EVERY call
- `_call_agent()`: `asyncio.wait_for(30s)` + up to 2 retries with 2s backoff
- `_execute_action()`: real tool execution via `ToolServer.execute(dry_run=False)`
- `_attempt_rollbacks()`: reverse-order rollback on execution failure
- `_validate_outcome()`: deterministic metric comparison (`error_rate_pct < 1.0`) â€” no LLM
- `_prompt_human_approval()`: CLI stdin prompt with formatted approval UI
- `replay()`: load and print `state.json` history without re-executing anything

  State persistence after every transition:
  - `traces/<run_id>/state.json` â€” full WorkflowRun snapshot
  - `traces/<run_id>/messages.jsonl` â€” one A2AMessage per line, append-only

**`tests/unit/test_orchestrator.py`** â€” 27 tests across 3 classes:
- `TestTransitions`: 11 pure function tests (zero external deps)
- `TestWorkflowRunMechanics`: 8 tests (`_transition`, persistence, message logging)
- `TestWorkflowRunFlow`: 8 tests (full `run()`, `replay()`, timeout, rejection)

---

### Safety Design

LLM output NEVER controls workflow transitions. The decision tree is:

| Decision | Source | Not LLM |
|----------|--------|---------|
| `EXECUTING` vs `FAILED` | `overall_approved: bool` from VerifierAgent payload | âœ… |
| `AWAITING_APPROVAL` gate | `requires_human_approval: bool` from verdict | âœ… |
| Human approval | stdin "approve"/"reject" exact string match | âœ… |
| `RESOLVED` vs `FAILED` | `error_rate_pct < 1.0` metric comparison | âœ… |

---

### How

**Agent timeout test:** patches `AGENT_TIMEOUT_SEC = 0.05s` and `AGENT_RETRY_DELAY_SEC = 0.01s` directly on the module object â€” no monkeypatch fixture needed and no test hangs.

**Outcome validation:** `get_metrics` is called for each affected service post-execution. If the last value in the `error_rate_pct` time-series is `< 1.0%`, the service is considered resolved. All services must be resolved for the overall run to reach `RESOLVED`. Our synthetic metrics data ends at `0.5%` which triggers the happy path.

**Replay:** reads `state.json` from disk (written during the live run), re-formats the history array into human-readable output. No agent calls, no LLM calls, no tool calls.

---

### Trade-offs

| Decision | Alternative | Reason Chosen |
|----------|-------------|---------------|
| Outcome: `error_rate < 1.0` threshold | Compare to pre-incident baseline | Simpler; baseline capture requires pre-run snapshot infrastructure |
| Agent timeout: 30s, 2 retries | Configurable per-agent timeouts | Uniform simple value; Groq completes in 1-3s so 30s is plenty |
| Persistence: fire-and-forget | Fail workflow on disk error | Observability must not kill the remediation workflow |
| State as `str-Enum` | Plain `Enum` | JSON-serialisable without custom encoder; printable in logs |
| `FAILED` â†’ `ROLLED_BACK` transition allowed | FAILED is fully terminal | Allows rollback even after failure (real-world requirement) |

---

### Next Phase Preview

Phase 7 will build:
- `TraceWriter` â€” concrete `TracerProtocol` implementation (JSONL writer with sensitive-field redaction)
- `main.py` CLI entrypoint with `argparse`: `run` and `replay` subcommands
- Structlog JSON configuration
- End-to-end smoke test with `MockLLMClient` (no Groq key needed)

---

## Phase 7 - Structured Observability Trace System

**Date:** 2024-11-15
**Author:** Platform Engineering

### What

Built a full 4-level (Workflow > Agent > Step > Tool Call) observability system.

**src/observability/trace_schema.py**
- redact_dict(): recursive sensitive-key redaction (api_key, secret, password, token)
- TraceEvent (new rich schema): auto-redacts inputs/outputs in model_post_init()
- TraceSummary + AgentStats + ToolCallRecord: aggregation models
- estimate_cost_usd(): Groq llama-3.3-70b-versatile pricing (avg 0.69/1M tokens)

**src/observability/tracer.py**
- Tracer class: emit() / trace_step() / emit_tool_call() / generate_summary() / print_trace_report()
- TraceContext: yielded by trace_step(); record_decision(), record_rejected(), set_llm_tokens()
- _NullTraceContext: no-op; used when tracer does not support trace_step()
- emit() accepts BOTH legacy TraceEvent (base_agent.py) and new TraceEvent (trace_schema.py)
- print_trace_report(): Rich tables + decision tree; falls back to plain text

**Wired into all components:**
- BaseAgent._trace_step(): asynccontextmanager wrapper; yields NullTraceContext for mocks
- PlannerAgent: decompose_incident step with hypothesis decisions
- InvestigatorAgent: synthesize_evidence step with confidence decisions
- InfraAgent: generate_action_plan step with action count + validation issues
- VerifierAgent: run_policy_checks step with per-verdict APPROVED/REJECTED decisions
- ToolServer: optional tracer param; emits TOOL_CALL events after every execute()

**tests/unit/test_observability.py** - 32 tests across 6 classes:
- TestRedaction (10): redact_dict edge cases
- TestTraceEvent (4): auto-redaction on construction
- TestCostEstimation (4): pricing formula
- TestTracer (9): emit(), trace_step(), emit_tool_call()
- TestTracerGenerateSummary (4): aggregation correctness
- TestNullTraceContext (1): no-op safety

### Safety

- Tracer.emit() swallows all exceptions (logs as WARNING). Observability never kills the workflow.
- Redaction is automatic and cannot be bypassed: model_post_init() runs on every TraceEvent.
- ToolServer tracer is None by default — zero impact on existing tests.
- _trace_step() in BaseAgent checks hasattr(tracer, 'trace_step') before calling it.

### Running total: 197 tests / 197 passing / 0 warnings / 1.41s


## Phase 8: Offline Evaluation Suite
**Status:** Completed

**Tasks Completed:**
- Finalized TrajectoryEvaluator implementation to properly calculate observability scores from offline traces without live LLM dependencies.
- Fixed InvariantChecker rules to extract assertions out of hierarchical structured trace files seamlessly, including TRACE_COMPLETE and SAFETY_CHECK_RAN checks.
- Integrated the mock testing environment for orchestrators with deterministic trace schemas simulating failing or passing test scenarios.
- Achieved 100% green test assertions on 	ests/eval/test_incident_eval.py by mapping exact schema layouts against mock traces.
- Finished the final required deliverable for the hybrid RAG/KG incident management system.

## Phase 9: CLI, CI Pipeline, & Documentation

**Status:** Completed

**Tasks Completed:**
- **CLI Implementation:** Used Typer and Rich to build src/main.py offering 
un, 
eplay, eval, list-tools, and index commands. Integrated --dry-run functionality utilizing unittest.mock for full local testing without real API keys.
- **CI Pipeline:** Setup .github/workflows/ci.yml supporting lint checks (Ruff), Unit/Contract testing (Pytest), the Evaluator Gate, and dynamic agent Version & Prompt integrity checking (.github/scripts/version_check.py).
- **Comprehensive Documentation:** Wrote README.md containing ASCII architectural flow, environment instructions, and demo examples. Formatted TRADEOFFS.md explaining simplifications vs. production requirements, covering Security, Scale, and Cost optimizations.
- Final dry run validated exact transitions, 1.0 scoring, and output traces flawlessly.
