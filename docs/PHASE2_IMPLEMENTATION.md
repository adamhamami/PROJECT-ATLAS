# PROJECT ATLAS — Phase 2 foundation implementation

**Status:** Core foundation implemented in the isolated Work workspace. This is not yet the complete product or a target-machine release.

## Implemented modules

| Area | Files | Current capability |
|---|---|---|
| Configuration | `src/atlas/config.py` | Environment settings, strict boolean/numeric parsing, loopback-only API and Ollama hosts, bearer token, GPU concurrency limit |
| Domain models | `src/atlas/core/models.py` | Typed chat messages, retrieved docs, LLM results, execution states and response model |
| Workflow persistence | `src/atlas/core/execution_store.py` | Durable run state, validated state transitions and per-run event history in SQLite |
| Core engine | `src/atlas/core/engine.py` | Session persistence, retrieval, bounded context, sequential generation, bounded native tool-call loop, explicit workflow state history |
| Citation checks | `src/atlas/core/citations.py` | Deterministic `[Sx]` reference validation; explicitly does not claim semantic entailment |
| LLM | `src/atlas/llm/ollama_client.py` | Standard-library HTTP client for `/api/tags`, `/api/chat`, `/api/embed`; timeouts and typed failures |
| Memory | `src/atlas/memory/sqlite_store.py` | Session history, proposal/approval flow, personal/project scopes, session-to-project isolation, exact-text dedupe, keyword memory retrieval, delete, SQLite backup/restore, additive schema migration |
| Gold Set worklist | `tools/build_gold_worklist.py`, `tools/evaluate_human_gold.py`, `reports/gold_adjudication_worklist_v2.jsonl` | Versioned review copy for 25 questions and 1,000 evidence candidates; triage labels are suggestions only; evaluation blocks until every passage and question is human-reviewed |
| Knowledge adapter | `src/atlas/knowledge/hybrid_rag_adapter.py` | Private runtime copy of existing scripts; same-directory FAISS/metadata pair check; lazy read-only index load; no index builder invocation |
| Learning and model registry | `src/atlas/learning/` | User-reviewed feedback tied to the original user prompt, conservative dataset validation, candidate model registry with evaluation/approval gates, VRAM/RAM fine-tuning preflight (no training launched) |
| Evaluation | `src/atlas/evaluation/retrieval_metrics.py`, `tools/evaluate_retrieval.py` | Deterministic Hit@K, MRR@K, Precision@K, Recall@K, NDCG@K and per-query results against frozen qrels |
| Planning | `src/atlas/planning/planner.py` | Typed tasks, dependency validation, cycle detection, ready-task selection |
| Research | `src/atlas/research/engine.py`, `ddgs_provider.py` | Provider-agnostic search interface; optional DDGS provider, URL validation/deduplication, bounded snippets and source attribution |
| Docker sandbox | `src/atlas/tools/docker_sandbox.py` | Optional no-network, read-only, resource-limited Python container; enabled only when Docker and the image are available |
| Tools | `src/atlas/tools/registry.py` | Typed registry, argument validation, workspace path confinement, no-overwrite file creation, explicit approval for sensitive actions; Python execution stays unregistered without a real sandbox |
| Resource management | `src/atlas/observability/resource_manager.py` | Single-slot semaphore serializing GPU-heavy retrieval and generation work |
| Logging | `src/atlas/observability/logging_config.py` | Structured JSON console/file logs, 5 MiB rotation, three backups |
| API | `src/atlas/api/app.py` | Local FastAPI endpoints for health, sessions, chat, projects, task plans, memory proposals/approval/list/delete |
| Projects and tasks | `src/atlas/planning/project_store.py` | SQLite project registry with user-configured local root paths, archived projects, persisted plans, dependency-aware task status transitions |
| Web UI | `src/atlas/ui/index.html` | Lightweight local browser interface for chat, project creation/task planning and memory approvals |
| Windows scripts | `scripts/install_windows.ps1`, `scripts/start_atlas.ps1` | Python 3.11 installation path and loopback-only API launch |

## Hybrid RAG integration safety

The adapter copies Python source files into `data/rag_runtime/scripts/` before importing them. The uploaded vendor snapshot remains the source of truth and is not imported directly, because the existing RAG script creates log files relative to its own project root.

The adapter points FAISS and metadata at the same protected index directory, validates that both files exist together, and delegates to the existing loader/validator. It sets `project_kb=False` and reranking off for the first integration so it does not regenerate the supplied `project_kb.npz` cache or download/load a cross-encoder. No index rebuild function is called.

The adapter is implemented but **real initialization is blocked in Work**: `faiss` is not installed, and package-index DNS prevented dependency installation. A direct adapter load produced the expected explicit error `ModuleNotFoundError: No module named 'faiss'`; it did not rebuild or alter the index.

## API endpoints

- `GET /health`
- `GET/POST /feedback`, `PATCH /feedback/{feedback_id}/decision`
- `GET /learning/training-candidates`, `GET /learning/preflight`
- `GET /models`, `POST /models/candidates`, `POST /models/{model_id}/evaluation`, `POST /models/{model_id}/promote`, `POST /models/{family}/rollback`
- `GET /runs`, `GET /runs/{run_id}`
- `GET /health/ollama`
- `POST /sessions`
- `POST /chat`
- `GET /memory`, `GET /memory/search`
- `GET /memory/proposals`
- `POST /memory/proposals`
- `POST /memory/proposals/{proposal_id}/decision`
- `DELETE /memory/{memory_id}`
- `GET /projects`, `POST /projects`, `GET/PATCH /projects/{project_id}`
- `POST /projects/{project_id}/archive`
- `POST /projects/{project_id}/plans`, `GET /plans/{plan_id}`
- `GET /projects/{project_id}/tasks`, `PATCH /tasks/{task_id}/status`
- `GET /tools`, `POST /tools/{tool_name}/execute` (workspace-confined read/create tools; optional web search)

The API is configured to bind only to loopback (`127.0.0.1`, `localhost` or `::1`) and requires a bearer token on all non-public routes. If `ATLAS_API_TOKEN` is unset, a random token is stored in `data/auth_token` and injected into the same-origin UI page. Do not expose it to a LAN or reverse proxy.

## Test evidence

Executed in the Work Linux container with Python 3.13.5:

```text
120 passed (latest combined Atlas + upstream expert-review run; see TEST_REPORT.md)
```

Coverage includes:
- config parsing and loopback guard;
- SQLite session history, approval, project scope, deduplication, keyword retrieval, backup/restore and additive migration;
- feedback review gates, dataset secret/duplicate checks, model promotion/rollback gates and mocked GPU preflight checks;
- tool path confinement and approval gating;
- Qwen/Ollama native tool-call loop using mock responses; Python execution unavailable unless a real sandbox backend is injected;
- planner dependency/cycle checks and durable workflow-state transitions/failure capture;
- Ollama HTTP contract against a local mock HTTP server;
- FastAPI health, project/task, memory and workspace-tool APIs via TestClient;
- Hybrid RAG adapter copy integrity and refusal to overwrite a changed runtime copy;
- deterministic citation reference checks;
- original uploaded path/router regression tests;
- source archive and normalized file integrity;
- Gold Set candidate mapping and original-template immutability;
- session/project boundary enforcement and project-root tool scoping;
- deterministic retrieval metric calculations and query-set consistency.

The editable package install and wheel build succeeded with `--no-deps`; the UI asset is included in the wheel. The project `.venv` dependency installation remains blocked by package-index DNS, so this is not evidence of a reproducible clean dependency install. The Ollama tests use a local mock server, not a real Qwen model. Native Qwen3 tool calling remains a target-machine validation gate. DDGS network search is not exercised in Work.

## Deliberately not enabled

- Real FAISS/BM25 retrieval until dependencies are available.
- ProjectKB rebuild or cache refresh.
- Cross-encoder reranking.
- LangGraph or Qwen-Agent runtime integration; the current core remains a deterministic sequential pipeline.
- Arbitrary code execution by default. `run_python_file` is registered only when `ATLAS_CODE_EXECUTION_ENABLED=true` and Docker plus the pre-pulled image are available; every run requires explicit approval.
- Actual QLoRA/Unsloth training execution; model promotion is approval-gated and only records metadata.

## Remaining blockers

1. Dependency installation and lockfile generation from a network-enabled environment.
2. Real FAISS/BM25 integration test and index dimension/count verification.
3. Real Ollama Qwen3 chat and Nomic embedding tests.
4. Target Windows 11 / actual GPU RAM and VRAM profiling; the latest user-reported check is RTX 3050 4 GiB, while historical reports mention RTX 4060 8 GiB.
6. OS-level code sandbox backend.
7. Semantic citation support evaluation.
8. LangGraph graph/checkpoint integration and richer project-aware RAG routing.
9. Complete all 25 × 40 Gold passage judgments (1,000 total) plus question-level answerability and reviewer provenance before retrieval optimization; maintain a separate holdout.
