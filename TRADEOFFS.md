# Architecture Tradeoffs & Production Hardening

This document outlines the simplifications made for the Proof of Concept (POC) and how they should be hardened for a production deployment.

## 1. POC Simplifications vs. Production Hardening

| Component | POC Approach | Production Hardening |
| :--- | :--- | :--- |
| **Tool Execution** | Simulated tool execution using Python mocks and a centralized `ToolServer`. | Integrate actual APIs (e.g., Kubernetes, DataDog, AWS SDKs). Execute tools in isolated, ephemeral sandboxes (e.g., Docker/WASM) for safety. |
| **RAG / Embeddings** | `sentence-transformers` running locally with BM25 (in-memory lexical search). | Migrate to a dedicated Vector DB (e.g., Pinecone, Qdrant, Milvus) for distributed scaling. |
| **State Management** | Ephemeral, single-node execution with local file dumps (`trace.jsonl` / `state.json`). | Use a distributed persistent datastore (e.g., PostgreSQL for state, Redis for locks, S3 for traces). |
| **Agent Execution** | Single-process `asyncio` execution where agents block the event loop temporarily. | Deploy agents as independent microservices interacting via message queues (e.g., Kafka, RabbitMQ) to allow independent scaling. |
| **Knowledge Graph** | Local `networkx` graph loaded into memory. | Migrate to a robust Graph DB (e.g., Neo4j, Amazon Neptune). |

## 2. Security Considerations

- **API Key Management:** Currently relying on basic `.env` files. Production requires secrets managers (e.g., AWS Secrets Manager, HashiCorp Vault) explicitly injected into the Tool Server at runtime.
- **Audit Logging:** The hierarchical tracing is excellent for observability but must be shipped to secure log aggregators (e.g., Splunk, Datadog) with immutability guarantees.
- **RBAC (Role-Based Access Control):** Tools need strict access boundaries. The Tool Server should assume minimal IAM roles per-tool execution, rather than a monolithic broad-access service account. 
- **Sensitive Data Redaction:** Traces already implement redaction, but PII scanning (e.g., using AWS Macie or Nightfall) should be enforced at the boundary.

## 3. Scalability Considerations

- **Distributed Agents:** Agents should act as independent worker nodes consuming tasks from Kafka. This allows horizontally scaling the Investigator or Infra agents during high incident volumes.
- **State Machine Resiliency:** The Orchestrator's finite state machine needs to support distributed checkpoints. If an orchestrator node dies, another node must resume exactly where it left off by reading state from Postgres.
- **Vector DB Scaling:** In-memory BM25 index creation at runtime is non-viable for thousands of runbooks. Use a deployed vector DB with asynchronous ingestion pipelines.

## 4. Cost Considerations

- **LLM Token Optimization:** Sending huge chunks of raw logs to LLMs is expensive. Production should enforce strict pre-processing, summarization, and semantic chunking to keep token usage low.
- **Caching:** Identical queries to RAG or identical infrastructure state requests should hit a cache layer (e.g., Redis) before triggering an LLM.
- **Model Selection:** Use faster, cheaper models (e.g., Groq Llama 3 8B, Claude 3 Haiku) for Planner and Investigator steps, reserving heavy models (GPT-4o, Claude 3.5 Sonnet) only for complex Infra Agent action proposals or Verifier safety reasoning.
