# Project-scoped Knowledge Base — Atlas

## Status and safety boundary

The legacy vendor `ProjectKB` is not scoped by Atlas `project_id` and must remain disabled:

```powershell
$env:ATLAS_RAG_PROJECT_KB = "false"
```

The replacement is `ProjectScopedKnowledge`, an Atlas-owned local index with a cache namespace derived from the selected project ID. It is **opt-in** and defaults to disabled:

```powershell
$env:ATLAS_PROJECT_SCOPED_KB_ENABLED = "false"
```

This is a local single-user project isolation mechanism. It is not a multi-tenant authorization boundary and must not be represented as SaaS-grade tenant isolation.

## Indexing policy

Project embeddings are never created on the chat request path. A project index must be explicitly built/refreshed by `tools/refresh_project_kb.py`. Retrieval loads only a cache whose project namespace, root-dependent fingerprint, embedding model, chunk manifest, and vector SHA-256 all match.

After source files change, run the refresh command and restart the running Atlas process so its in-memory snapshot reloads the verified cache.

```powershell
$env:ATLAS_PROJECT_SCOPED_KB_ENABLED = "true"
$env:ATLAS_RAG_PROJECT_KB = "false"
.\.venv\Scripts\python.exe .\tools\refresh_project_kb.py --project-id "<PROJECT_ID>"
```

The CLI verifies that the project is not archived and that the requested root (if supplied) matches the root stored in Atlas. It writes bounded, non-content diagnostics to `reports/project_scoped_refresh/`.

## Scanner controls

The scanner is restricted to allowlisted text/code extensions; excludes VCS, virtual environments, dependency directories, build output, caches, `data`, logs, runtime and backups; refuses symlinks and path escapes; and enforces file-count, per-file byte, total byte, and chunk-count limits. High-confidence secret patterns and sensitive filenames are skipped. This is a heuristic scanner, not a complete DLP system. Review exclusions before indexing any confidential repository.

The cache stores vectors and manifests containing relative paths, IDs, offsets and SHA-256 hashes, not copied plaintext passage bodies. Passage text is read from the project's current filesystem snapshot during retrieval and held in process memory.

## Explicit refresh and request path

- `index_project` / `refresh_project`: scan, chunk, embed and atomically write the one project's cache namespace.
- `load_project_index`: read a pre-existing verified cache only.
- `retrieve`: load a verified cache if necessary, embed the query, run dense cosine + BM25 + weighted RRF. A missing/stale cache fails closed and tells the operator to refresh.
- File changes are intentionally not detected on every chat request. Refresh is an explicit administrative operation; restart Atlas after refresh.

## Protected inputs

This implementation does not modify vendor FAISS, global metadata, or the legacy ProjectKB NPZ cache. Do not enable the legacy `ATLAS_RAG_PROJECT_KB` flag.
