# Technical decisions — PROJECT ATLAS

## ADR-001 — Preserve existing Hybrid RAG artifacts
**Status:** Accepted.
No FAISS rebuild, re-embedding, metadata rewrite, or destructive migration is permitted during the audit.

## ADR-002 — Modular monolith for local MVP
**Status:** Proposed.
A modular Python application with a local API and lightweight UI is preferred over microservices because the target has 16 GiB RAM.

## ADR-003 — Single orchestrator
**Status:** Proposed.
Evaluate LangGraph as the sole orchestrator. Qwen-Agent may be tested as a Qwen tool-calling adapter, not as a parallel orchestrator.

## ADR-004 — Separate memory classes
**Status:** Proposed.
Conversation checkpoints, project knowledge, and durable personal memory must be stored and governed separately.

## ADR-005 — Offline fine-tuning only
**Status:** Accepted.
No fine-tuning process may run concurrently with the daily assistant. Stable model promotion requires an explicit benchmark and manual approval.

## ADR-007 — Use a small standard-library Ollama HTTP adapter
**Status:** Accepted for the MVP.
The current RAG already uses Ollama's local HTTP API. A small `urllib` adapter avoids adding another client dependency and makes request/response behavior explicit. Tool calling extensions can be added after target-model tests.

## ADR-008 — Keep code execution disabled without a real sandbox
**Status:** Accepted.
The tool registry only exposes Python execution when an OS/container-isolated `PythonSandbox` implementation is injected. Approval alone is not treated as a sandbox.

## ADR-009 — Loopback-only local API
**Status:** Accepted for the MVP.
FastAPI host validation rejects non-loopback addresses. Authentication is still an open requirement before any network exposure.

## ADR-010 — Import the RAG through a private runtime copy
**Status:** Accepted.
The existing scripts create logs relative to their project root. PROJECT ATLAS copies only those scripts into its own runtime directory and points the loader at the original protected FAISS/metadata pair. This avoids writing logs or runtime state into the immutable vendor snapshot.

## ADR-011 — Separate project memory from personal memory
**Status:** Accepted.
SQLite memory proposals carry a scope (`personal` or `project`) and a `project_id` for project scope. Memory remains pending until approval. Duplicate detection is exact normalized-text matching only; semantic contradiction detection remains future work.


## ADR-012 — Lightweight same-origin HTML UI for the first local release
**Status:** Accepted for the current foundation.
A small HTML/JavaScript interface is served by the existing FastAPI process. This avoids a separate UI service and avoids adding Streamlit to the constrained runtime. The UI uses same-origin API requests and `textContent` for user/model content rather than injecting HTML. A richer UI can be considered after the backend contracts stabilize.

## ADR-013 — Persist projects and plans separately from execution
**Status:** Accepted.
Projects and task plans are stored in SQLite. Task status transitions and dependency completion are validated by the repository. Creating a plan never executes tasks; autonomous execution is a later phase behind the tool permission system. Archiving a project does not delete its files or task history.


## ADR-014 — Native Ollama tool calls with a read-only agent allowlist
**Status:** Accepted for the current MVP, pending target-model validation.
The application sends Ollama's documented JSON tool schemas and parses structured `message.tool_calls`. Only read-only workspace file access is exposed to the model. The loop is bounded (three rounds/four calls). Writes require a direct user API action; code execution remains unavailable until a real sandbox exists. If Qwen3 native parsing fails on the target Ollama version, evaluate Qwen-Agent's Hermes parser before considering any environment workaround.


## ADR-015 — Persist workflow runs independently of chat history
**Status:** Accepted.
Each chat turn receives a run ID and durable state/event history in SQLite. This gives the MVP auditability and failure visibility while the LangGraph checkpoint adapter remains unimplemented. Conversation messages and workflow execution state remain separate concerns.


## ADR-016 — Feedback and model promotion are human-gated
**Status:** Accepted.
User corrections are stored as pending feedback. Only accepted corrections paired with the original user prompt become training candidates. Dataset validation checks malformed JSONL, duplicates, empty examples and credential-like strings. Model versions remain candidates until an evaluation pass is recorded and the user explicitly approves promotion. Rollback is also explicit. The current preflight measures hardware only; it does not start training.


## ADR-017 — Local API bearer token
**Status:** Accepted.
The API requires a bearer token for all non-public routes. If no token is configured in `ATLAS_API_TOKEN`, the application generates one in `data/auth_token` and injects it into the same-origin UI page. The API remains loopback-only. This is a local application control, not a substitute for OS account security or a reason to expose the service to a network.


## ADR-018 — Docker is the optional code execution boundary
**Status:** Accepted for the opt-in mode; not enabled by default.
Python execution is only registered when Docker CLI and a pre-pulled `python:3.11-slim` image are available and the user enables `ATLAS_CODE_EXECUTION_ENABLED`. Containers run without network, with a read-only workspace mount, read-only root, dropped capabilities, no-new-privileges and resource limits. The direct API call still requires explicit approval. The model's automatic tool allowlist remains read-only.


## ADR-019 — Project roots are explicit file-access boundaries
**Status:** Accepted.
A project may have a local root path configured by the user. When a chat is bound to that project, read-only file tools are confined to that root instead of the global workspace. An archived project cannot execute tools. The application does not scan arbitrary directories or infer project paths.


## ADR-020 — Conversation sessions are bound to one project
**Status:** Accepted.
A session stores its project ID at creation. The engine infers the project context from the session when omitted and rejects a request that attempts to rebind the session to another project. This prevents accidental mixing of project memories and file roots.


## ADR-021 — Explicit Atlas runtime profile for the protected Hybrid RAG
**Status:** Accepted for adapter integration; target-device revalidation required.

The Atlas adapter now passes its runtime configuration explicitly to `rag_pro.ProConfig`, instead of inheriting source defaults implicitly. The selected candidate profile is RRF K=20, FAISS weight=1.0, BM25 weight=2.0, glossary enabled, tokenizer V2 disabled, project KB disabled, and `BAAI/bge-reranker-base` using adaptive CUDA/CPU fallback. This choice is supported by the supplied C01-C25 optimization campaign: selected configuration `s6_selected_final_config_benchmark`, all-question Hit@7=0.76 and MRR@7=0.6167; answerable-only Hit@7=0.7917 and MRR@7=0.6424. A separate RTX 4060 CUDA run reported 2.85 s median warm latency and 1.527 GiB peak reranker VRAM. These are historical measurements from the user's machine, not measurements performed in Work, and the relevance labels are regex-derived weak labels rather than human-adjudicated ground truth.

The values are applied only through Atlas runtime settings and environment variables. The immutable upstream source continues to declare RRF K=60 and the `ProConfig` BM25 weight default=1.0. Operators can disable the reranker with `ATLAS_RAG_RERANKER_MODEL=none`, and can revert the runtime profile to RRF K=60 / BM25 weight=1.0 without editing the vendor scripts.

## ADR-022 — Report unsupported project-scoped corpus filtering explicitly
**Status:** Accepted.

The supplied `ProEngine.retrieve(question)` accepts a question only and does not expose a project ID or metadata filter. The adapter does not pretend to filter the corpus. When a project-scoped chat invokes knowledge retrieval, diagnostics explicitly record that the request was not applied and that results are corpus-wide. Project-scoped SQLite memory and file-tool boundaries remain separate. A real corpus project filter requires a separately benchmarked upstream interface extension and is not included in this integration.


## ADR-023 — Keep FAISS CPU-backed on Windows; reserve CUDA for cross-encoder reranking
**Status:** Accepted for the Windows target candidate.

The current Faiss installation matrix lists CPU packages for Windows x86-64 and GPU packages for Linux x86-64. Therefore Atlas does not attempt an unsupported Windows FAISS GPU installation or claim that the RTX 4060 accelerates FAISS search. The existing index remains loaded by FAISS CPU; the optional BGE cross-encoder uses a CUDA-enabled PyTorch wheel. The target validation wrapper fails closed when `torch.cuda.is_available()` is false. The PyTorch wheel must be selected for Windows/Pip/Python/CUDA using the official selector, then verified locally.

The RTX 4060 figures above remain historical measurements only. The latest user-reported device check is an RTX 3050 Laptop GPU with 4 GiB VRAM; the exact target hardware must be reconfirmed with `nvidia-smi` before selecting a CUDA wheel or accepting the BGE profile. The live validator now records successful prediction device calls and distinguishes actual CUDA use from a CPU fallback. A CUDA-visible runtime alone is not considered proof of GPU reranking.

## ADR-024 — Never calculate human-gold metrics from pending annotations
**Status:** Accepted.

The original upstream evaluator does not reject the `PENDING_HUMAN_SEMANTIC_ADJUDICATION` state before calculating metrics and labels its output as human-audited unconditionally. Its output is therefore not accepted as a human-ground-truth benchmark. Atlas keeps the vendor source immutable and supplies a separate v2 worklist covering the 40 audit candidates per question (1,000 candidates total), with suggested labels preserved only as triage hints. `tools/evaluate_human_gold.py` blocks retrieval evaluation until question-level and passage-level human judgments, reviewer identity, review timestamp and rationales are complete and internally consistent.


## ADR-025 — Redact high-confidence credential-like strings at the model boundary
**Status:** Accepted as defense-in-depth.

The corpus contains key-shaped values in notebook examples. The canonical vendor snapshot, metadata and FAISS index are immutable, so this audit does not edit or rebuild those artifacts. Instead, Atlas redacts recognized provider-key, bearer, AWS, GitHub, Slack and PEM private-key patterns in retrieved text, source metadata, approved memory, web snippets and tool outputs before they reach the model. This is heuristic filtering, not a complete secret scanner or credential-revocation mechanism.
