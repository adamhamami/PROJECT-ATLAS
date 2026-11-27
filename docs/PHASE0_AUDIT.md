# PROJECT ATLAS — Phase 0 / Phase 1 Audit

**Audit execution:** 2026-11-23
**Workspace:** `/mnt/data/PROJECT_ATLAS` (isolated Linux Work container)
**Scope:** workspace, uploaded source archive, normalized source mirror, static code, supplied reports, available tests.
**Status:** Phase 0 integrity checks passed; Phase 1 benchmark adjudication remains blocked on human semantic review.

## 1. Work environment — observed facts

| Item | Observed value | Qualification |
|---|---|---|
| OS | Linux x86_64, kernel 6.18.57 | Not the target Windows 11 system |
| Python | 3.13.5 | Available in Work container |
| pip | 25.1.1 | Package installation attempted; network DNS unavailable |
| Git | 2.47.3 | Repository initialized on `main` |
| CPU | 5 logical CPUs visible | Container limit, not target laptop CPU |
| RAM | 5.81 GiB total; 4.37 GiB available at observation | Container limit, not target laptop RAM |
| Disk | 29.25 GiB free at observation | Container filesystem |
| NVIDIA | `nvidia-smi` unavailable | No GPU test possible here |
| Ollama | CLI/service unavailable in this environment | No model/API integration test possible here |

`pip install -e ".[dev]"` was attempted in `.venv` and failed because the environment could not resolve the package index host (`Temporary failure in name resolution`). The venv currently contains pip only. This is an environment/network limitation, not a dependency-resolution success.

The repository declaration supports Python `>=3.11,<3.14`. For the Windows target, Python 3.11.x remains the preferred candidate until the exact FAISS, PyTorch/CUDA and optional reranker wheel matrix is verified. Python 3.13.5 was used only for static checks and pure-Python tests here.

## 2. Source archive integrity — PASS

- Original archive: `inputs/RAG-Full-Source.zip`.
- Archive SHA-256 expected and observed: `9306c18921eec993efb4cda7591bb8155eb4335346ab98c72c427764c31e9f24`.
- ZIP CRC/integrity check: passed (`testzip()` returned `None`).
- Archive entries: 175 (172 files and 3 directory entries).
- Normalized mirror: `vendor/hybrid_rag_source_normalized/`.
- All 172 normalized files match the supplied SHA-256 manifest.
- Missing files: 0.
- Hash mismatches: 0.
- Original extracted Windows-path snapshot remains separately preserved under `vendor/hybrid_rag_source/`.

Verification command:

```bash
python tools/verify_source_integrity.py --json-out reports/source_integrity_verification.json
```

This command is read-only. It does not open or modify the FAISS index contents.

## 3. Existing RAG assets — observed facts and limits

| Asset | Observation | Verification status |
|---|---|---|
| `metadata.jsonl` | 24,215 valid JSONL rows; no malformed rows | Independently counted and parsed |
| `knowledge_base.faiss` | 74,388,525 bytes; SHA-256 matches source manifest | File integrity verified; FAISS header/index dimension not opened because `faiss` is not installed |
| Reported vector dimension | 768 | Reported by supplied evaluation/audit artifacts; not independently read from FAISS in this environment |
| `project_kb.npz` | `emb` shape `(130, 768)`, float32; `sig` scalar string | Independently inspected with NumPy |
| `eval/gold.jsonl` | 34 questions: 25 corpus + 9 project | Independently parsed |
| `gold_audited_TEMPLATE.jsonl` | 25 corpus questions; all 25 marked `PENDING_HUMAN_SEMANTIC_ADJUDICATION` | Independently parsed |

No index was rebuilt, re-embedded, rewritten, or deleted. The original archive and normalized mirror remain unchanged.

## 4. Runtime configuration discrepancies — do not silently reconcile

The implementation, Modelfile, optimization report and user-supplied implementation prompt do not all describe the same active configuration.

| Setting | Baseline `rag_assistant.py` | `ProConfig` default | Selected campaign report | User prompt assertion |
|---|---:|---:|---:|---:|
| `TOP_K` | 7 | 7 | 7 | 7 |
| FAISS candidates | 60 | 60 | 60 | 60 |
| BM25 candidates | 60 | 60 | 60 | 60 |
| RRF K | 60 | inherits 60 | 20 | 20 |
| FAISS weight | unweighted baseline | 1.0 | 1.0 | 1.0 |
| BM25 weight | unweighted baseline | 1.0 | 2.0 in selected run | 2.0 |
| Glossary | n/a | True | True | enabled |
| Tokenizer V2 | n/a | False | False | disabled |
| Project KB | n/a | True | False in selected run | not specified in config list |
| Reranker | n/a | `None` (disabled) | `BAAI/bge-reranker-base` in selected run | adaptive GPU reranker tested |
| Reranker device | n/a | `cpu` | campaign report does not establish a persistent default | adaptive GPU tested |
| Generation model alias | `qwen3-rag:8b` | inherits baseline | not a retrieval metric setting | Qwen3 8B |
| Modelfile base | `qwen3:8b` | — | — | Qwen3 8B |
| Runtime `NUM_PREDICT` | 2560 | inherits baseline | not established by retrieval report | not specified |
| Modelfile `num_predict` | 4096 | — | — | not specified |

Important: the selected campaign configuration is recorded as a candidate in its report. It is not the same as the checked-in runtime defaults. No settings were changed during this audit.

## 5. Benchmark divergence — unresolved, not a proven regression

Two supplied benchmark reports were inspected directly:

### 5.1 Optimization campaign, selected final configuration

File: `reports/full_optimization_campaign_20261122_015302/runs/s6_selected_final_config_benchmark/hybrid_eval_20261122_023929.json`.

- 25 questions; 24 answerable; 1 unanswerable.
- Configuration: FAISS candidates 60, BM25 candidates 60, RRF K 20, top K 7, glossary enabled, tokenizer V2 disabled, Project KB disabled, BGE reranker selected.
- RRF and PRO all-question Hit@7: 0.76; MRR@7: 0.6167.
- RRF and PRO answerable-only Hit@7: 0.7917; MRR@7: 0.6424.
- The campaign report explicitly says regex weak labels are not semantic ground truth and notes possible overfitting on C01–C25.

These are the values closest to the user's prompt's preliminary 76% / 0.617 figures.

### 5.2 Human Gold evaluation report

File: `reports/human_gold_eval_20261123_010951/hybrid_eval_20261123_010951.json` and corresponding Markdown.

- 25 questions; 22 answerable; 3 unanswerable.
- Configuration: FAISS candidates 60, BM25 candidates 60, RRF K 60, top K 7, glossary enabled, tokenizer V2 disabled, Project KB disabled, no reranker.
- RRF all-question Hit@7: 0.52; MRR@7: 0.3270.
- RRF answerable-only Hit@7: 0.5909; MRR@7: 0.3716.
- The report states that relevance still comes from regex `must` annotations and is not manually validated ground truth.

### 5.3 Interpretation

These reports differ in answerability labels and retrieval configuration, including RRF K and reranker use. They cannot be compared as a controlled before/after experiment. The 25-row audit template still has all 25 statuses pending human semantic adjudication. Therefore no score is promoted as the final validated RAG baseline.

## 6. Static code inspection

Inspected source modules include:
- `scripts/rag_assistant.py` — baseline retrieval and generation path;
- `scripts/rag_pro.py` — project router, ProjectKB, weighted RRF, selection, optional reranker, answer audit;
- `scripts/memory_manager.py` — SQLite memory and approval flow;
- `scripts/project_paths.py` — index pair path resolution;
- `tools/hybrid_eval.py` and `tools/human_gold_eval.py` — retrieval evaluation;
- `tests/test_project_paths.py` and `tests/test_router.py` — existing regression tests.

`compileall` succeeded for the selected source `scripts/`, `tools/`, and `tests/` trees. A direct AST parser using `utf-8` initially flagged UTF-8 BOM markers in two Python files; this is an encoding handling issue in the audit snippet, not a Python syntax failure. `compileall` accepted those files.

The source package contains two test modules. Their current tests plus two new integrity tests were run together:

```text
12 passed in 0.67s
```

The existing router tests use import shims for FAISS and rank_bm25 when those packages are absent. Therefore the result validates pure-Python routing and path logic, not real FAISS/BM25 integration.

## 7. Dependency and test limitations

Observed imports available in the Work system Python: `pytest`, `numpy`, `fastapi`, `httpx`, `pydantic`. Not available in that interpreter: `faiss`, `rank_bm25`, `ollama`, `streamlit`, `langgraph`.

The project venv has no installed project dependencies because package installation could not reach the index. No real retrieval run was possible. No Ollama generation, Qwen3 model load, reranker load, GPU telemetry, or Windows validation was performed.

## 8. Confirmed risks

- **P0:** do not run `build_vector_index.py` against canonical paths.
- **P1:** runtime configuration defaults do not match the selected optimization campaign.
- **P1:** generation model alias in source differs from the Modelfile `FROM` name.
- **P1:** Gold Set semantic adjudication remains pending.
- **P1:** historical audit flags project-router false negatives and citation attribution edge cases; new routing defaults must not be promoted without benchmark evidence.
- **P1:** personal SQLite memory is not encrypted according to the supplied source documentation; do not put secrets in it.
- **P2:** `rag_pro.py` is a large multipurpose module and should only be modularized after the baseline is frozen.
- **P2:** logs are append-only JSONL; retention and redaction policy are needed before broader autonomous use.
- **P2:** optional cross-encoder and adaptive GPU path need target-machine dependency and resource tests.

## 9. Phase gates

### Phase 0 — environment and preservation

**PASS** for isolated workspace creation, Git initialization, archive hash, ZIP integrity, source mirror hashes, static compilation, and initial test execution.

**PARTIAL** for reproducible dependency setup: `pyproject.toml` exists, but dependency installation is blocked by unavailable package-index DNS. No lockfile has been generated.

### Phase 1 — RAG audit and Gold Set

**PARTIAL / BLOCKED**: source and reports inspected; benchmark divergence identified; the initial v1 worklist contained 122 weak-label passages and was superseded by a v2 worklist containing 40 audit candidates per question (1,000 total). Suggested labels remain hints only; semantic qrels are pending human adjudication. The v2 evaluator fails closed while any passage is pending. No retrieval tuning or source modification is authorized by this audit.

### Next work

1. Complete technology and dependency compatibility review against official documentation.
2. Build a stable baseline harness that records exact source hashes, config, dataset and per-question outputs.
3. Prepare a human adjudication worksheet for C01–C25, without editing the supplied template or source labels.
4. Complete `reports/gold_adjudication_worklist_v2.jsonl` using `reports/gold_adjudication_summary_v2.md`; the original template and v1 worklist remain unchanged.
5. Once qrels are validated, run the same retrieval protocol on each candidate configuration in a separate output directory.
5. Only after Phase 1 acceptance, begin Phase 2 application skeleton and integration.
