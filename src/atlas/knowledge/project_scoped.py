"""Fail-closed, project-scoped local retrieval store.

This module deliberately does not reuse the legacy vendor ProjectKB: each project
gets a distinct cache namespace derived from project_id. Only bounded, text-based
files under the configured project root are indexed. The cache contains vectors and
source offsets/hashes, not copied plaintext document bodies.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atlas.core.models import RetrievedDocument


class ProjectScopedKBError(RuntimeError):
    """Raised when a project-scoped index cannot be safely built or queried."""


@dataclass(frozen=True, slots=True)
class _Chunk:
    chunk_id: str
    relative_path: str
    content: str
    source_sha256: str
    content_sha256: str
    start: int
    end: int


_ALLOWED_SUFFIXES = {
    ".md",
    ".mdx",
    ".txt",
    ".rst",
    ".py",
    ".pyi",
    ".json",
    ".jsonc",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".xml",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".kt",
    ".kts",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".sql",
    ".sh",
    ".bash",
    ".ps1",
    ".bat",
    ".cmd",
    ".gradle",
    ".properties",
    ".env.example",
    ".dockerfile",
    ".makefile",
}
_EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    "dist",
    "build",
    "target",
    "coverage",
    "site-packages",
    "vendor",
    "backups",
    "data",
    "logs",
    "runtime",
    "cache",
    "caches",
}
_EXCLUDED_NAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".npmrc",
    ".pypirc",
    "id_rsa",
    "id_ed25519",
    "auth_token",
    "credentials.json",
    "secrets.json",
}
_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)
_TOKEN_RE = re.compile(r"[\w./:+-]+", re.UNICODE)
_SENSITIVE_FILENAME_RE = re.compile(
    r"(?i)(?:^|[._-])(?:secret|secrets|credential|credentials|password|passwords|token|tokens|id_rsa|id_ed25519)(?:[._-]|$)"
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _tokenize(value: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_RE.findall(value) if token]


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _chunk_spans(text: str, chunk_chars: int, overlap_chars: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(length, start + chunk_chars)
        if end < length:
            boundary = text.rfind("\n", start + int(chunk_chars * 0.65), end)
            if boundary > start:
                end = boundary + 1
        if end <= start:
            end = min(length, start + chunk_chars)
        if text[start:end].strip():
            spans.append((start, end))
        if end >= length:
            break
        start = max(start + 1, end - overlap_chars)
    return spans


def _bm25_scores(query_tokens: list[str], documents: list[list[str]]) -> np.ndarray:
    """Small deterministic Okapi BM25 implementation for one project corpus."""
    count = len(documents)
    if not count:
        return np.zeros(0, dtype=np.float32)
    lengths = np.asarray([len(doc) for doc in documents], dtype=np.float64)
    average_length = float(lengths.mean()) if lengths.size else 0.0
    if average_length <= 0:
        return np.zeros(count, dtype=np.float32)

    document_frequency: dict[str, int] = {}
    frequencies: list[dict[str, int]] = []
    for document in documents:
        counts: dict[str, int] = {}
        for token in document:
            counts[token] = counts.get(token, 0) + 1
        frequencies.append(counts)
        for token in counts:
            document_frequency[token] = document_frequency.get(token, 0) + 1

    scores = np.zeros(count, dtype=np.float64)
    k1, b = 1.5, 0.75
    for token in set(query_tokens):
        df = document_frequency.get(token, 0)
        if not df:
            continue
        inverse = math.log(1.0 + (count - df + 0.5) / (df + 0.5))
        for index, term_counts in enumerate(frequencies):
            frequency = term_counts.get(token, 0)
            if not frequency:
                continue
            denominator = frequency + k1 * (1.0 - b + b * lengths[index] / average_length)
            scores[index] += inverse * frequency * (k1 + 1.0) / denominator
    return scores.astype(np.float32)


class ProjectScopedKnowledge:
    """Dense + BM25 + RRF retrieval isolated by project ID and filesystem root."""

    def __init__(
        self,
        cache_root: Path | str,
        embedder: Callable[[str], Sequence[float]],
        *,
        batch_embedder: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
        embedding_model: str = "nomic-embed-text:latest",
        chunk_chars: int = 1200,
        overlap_chars: int = 180,
        max_files: int = 2500,
        max_file_bytes: int = 512_000,
        max_total_bytes: int = 40_000_000,
        max_chunks: int = 12_000,
        candidate_pool: int = 40,
        rrf_k: int = 20,
        w_dense: float = 1.0,
        w_bm25: float = 2.0,
    ) -> None:
        if not callable(embedder):
            raise ValueError("A project embedding function is required")
        if chunk_chars < 200 or overlap_chars < 0 or overlap_chars >= chunk_chars:
            raise ValueError("Invalid project chunking configuration")
        if min(max_files, max_file_bytes, max_total_bytes, max_chunks, candidate_pool, rrf_k) < 1:
            raise ValueError("Project index limits must be positive")
        if not math.isfinite(float(w_dense)) or float(w_dense) <= 0:
            raise ValueError("w_dense must be finite and positive")
        if not math.isfinite(float(w_bm25)) or float(w_bm25) <= 0:
            raise ValueError("w_bm25 must be finite and positive")
        self.cache_root = Path(cache_root).resolve()
        self.embedder = embedder
        self.batch_embedder = batch_embedder
        self.embedding_model = embedding_model
        self.chunk_chars = chunk_chars
        self.overlap_chars = overlap_chars
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.max_chunks = max_chunks
        self.candidate_pool = candidate_pool
        self.rrf_k = rrf_k
        self.w_dense = float(w_dense)
        self.w_bm25 = float(w_bm25)
        self._lock = threading.RLock()
        self._indexes: dict[str, tuple[str, list[_Chunk], np.ndarray, list[list[str]]]] = {}
        self._roots: dict[str, str] = {}
        self.last_diagnostics: dict[str, object] = {"status": "not_indexed"}

    @staticmethod
    def namespace_for_project(project_id: str) -> str:
        if not isinstance(project_id, str) or not project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        return hashlib.sha256(project_id.encode("utf-8")).hexdigest()[:32]

    def _scan_project(
        self, project_root: Path
    ) -> tuple[Path, list[tuple[str, str, str]], list[str]]:
        root = project_root.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ProjectScopedKBError("Configured project root is not a directory")
        files: list[tuple[str, str, str]] = []
        skipped: list[str] = []
        total_bytes = 0
        self.last_diagnostics["scan_limit_reached"] = False

        for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            dirnames[:] = sorted(
                name
                for name in dirnames
                if name.casefold() not in _EXCLUDED_DIRS and not (Path(current) / name).is_symlink()
            )
            for filename in sorted(filenames):
                path = Path(current) / filename
                lowered = filename.casefold()
                if path.is_symlink() or lowered in _EXCLUDED_NAMES:
                    skipped.append(path.relative_to(root).as_posix())
                    continue
                if lowered.startswith(".env") or _SENSITIVE_FILENAME_RE.search(lowered):
                    skipped.append(path.relative_to(root).as_posix())
                    continue
                if path.suffix.casefold() not in _ALLOWED_SUFFIXES and lowered not in {
                    "dockerfile",
                    "makefile",
                }:
                    continue
                try:
                    resolved = path.resolve(strict=True)
                    if not _is_under(resolved, root) or not resolved.is_file():
                        skipped.append(path.relative_to(root).as_posix())
                        continue
                    size = resolved.stat().st_size
                    if size < 1 or size > self.max_file_bytes:
                        skipped.append(path.relative_to(root).as_posix())
                        continue
                    if len(files) >= self.max_files or total_bytes + size > self.max_total_bytes:
                        self.last_diagnostics["scan_limit_reached"] = True
                        break
                    raw = resolved.read_bytes()
                    text = raw.decode("utf-8-sig", errors="replace")
                    if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
                        skipped.append(path.relative_to(root).as_posix())
                        continue
                    relative = resolved.relative_to(root).as_posix()
                    files.append((relative, text, _sha256_bytes(raw)))
                    total_bytes += size
                except (OSError, ValueError):
                    skipped.append(path.relative_to(root).as_posix())
            if (
                len(files) >= self.max_files
                or total_bytes >= self.max_total_bytes
                or bool(self.last_diagnostics.get("scan_limit_reached", False))
            ):
                break

        return root, files, skipped

    def _make_chunks(self, project_hash: str, files: list[tuple[str, str, str]]) -> list[_Chunk]:
        chunks: list[_Chunk] = []
        for relative, text, source_hash in files:
            for start, end in _chunk_spans(text, self.chunk_chars, self.overlap_chars):
                content = text[start:end].strip()
                if not content:
                    continue
                chunk_id = hashlib.sha256(
                    f"{project_hash}\0{relative}\0{source_hash}\0{start}\0{end}".encode()
                ).hexdigest()[:24]
                chunks.append(
                    _Chunk(
                        chunk_id=chunk_id,
                        relative_path=relative,
                        content=content,
                        source_sha256=source_hash,
                        content_sha256=_sha256_bytes(content.encode("utf-8")),
                        start=start,
                        end=end,
                    )
                )
                if len(chunks) >= self.max_chunks:
                    return chunks
        return chunks

    def _embed_many(self, texts: list[str]) -> np.ndarray:
        prefixed = [f"search_document: {text}" for text in texts]
        if self.batch_embedder is not None:
            raw_vectors: list[Sequence[float]] = []
            for start in range(0, len(prefixed), 64):
                batch = prefixed[start : start + 64]
                returned = list(self.batch_embedder(batch))
                if len(returned) != len(batch):
                    raise ProjectScopedKBError(
                        "Embedding batch returned the wrong number of vectors"
                    )
                raw_vectors.extend(returned)
        else:
            raw_vectors = [self.embedder(text) for text in prefixed]
        try:
            matrix = np.asarray(raw_vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ProjectScopedKBError("Embedding result is not a numeric matrix") from exc
        if matrix.ndim != 2 or matrix.shape[0] != len(texts) or matrix.shape[1] < 1:
            raise ProjectScopedKBError("Embedding matrix has an invalid shape")
        if not np.isfinite(matrix).all():
            raise ProjectScopedKBError("Embedding matrix contains non-finite values")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ProjectScopedKBError("Embedding matrix contains a zero vector")
        return matrix / norms

    def _load_or_build_vectors(
        self,
        project_hash: str,
        fingerprint: str,
        chunks: list[_Chunk],
        *,
        allow_build: bool = True,
    ) -> tuple[np.ndarray, str]:
        namespace = self.cache_root / project_hash
        if allow_build:
            namespace.mkdir(parents=True, exist_ok=True)
        elif not namespace.is_dir():
            raise ProjectScopedKBError(
                "Project-scoped index is missing or stale. Run tools/refresh_project_kb.py "
                "for this project before querying it; request-time embedding is disabled."
            )
        manifest_path = namespace / "manifest.json"
        vectors_path = namespace / "embeddings.npz"
        if manifest_path.is_file() and vectors_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                vector_hash = _sha256_bytes(vectors_path.read_bytes())
                if (
                    manifest.get("project_namespace") == project_hash
                    and manifest.get("fingerprint") == fingerprint
                    and manifest.get("embedding_model") == self.embedding_model
                    and manifest.get("vectors_sha256") == vector_hash
                    and manifest.get("chunks")
                    == [
                        {
                            "chunk_id": chunk.chunk_id,
                            "path": chunk.relative_path,
                            "source_sha256": chunk.source_sha256,
                            "content_sha256": chunk.content_sha256,
                            "start": chunk.start,
                            "end": chunk.end,
                        }
                        for chunk in chunks
                    ]
                ):
                    with np.load(vectors_path, allow_pickle=False) as saved:
                        matrix = np.asarray(saved["embeddings"], dtype=np.float32)
                    if (
                        matrix.ndim == 2
                        and matrix.shape[0] == len(chunks)
                        and np.isfinite(matrix).all()
                    ):
                        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                        if np.isfinite(norms).all() and np.all(norms > 0):
                            normalized = matrix / norms
                            if np.isfinite(normalized).all():
                                return normalized, "cache_hit"
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass

        if not allow_build:
            raise ProjectScopedKBError(
                "Project-scoped index is missing or stale. Run tools/refresh_project_kb.py "
                "for this project before querying it; request-time embedding is disabled."
            )

        matrix = self._embed_many([chunk.content for chunk in chunks])
        tmp_vectors = namespace / "embeddings.tmp.npz"
        with tmp_vectors.open("wb") as stream:
            np.savez_compressed(stream, embeddings=matrix)
        os.replace(tmp_vectors, vectors_path)
        vector_hash = _sha256_bytes(vectors_path.read_bytes())
        manifest = {
            "schema_version": 1,
            "project_namespace": project_hash,
            "embedding_model": self.embedding_model,
            "fingerprint": fingerprint,
            "vectors_sha256": vector_hash,
            "embedding_dimension": int(matrix.shape[1]),
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "path": chunk.relative_path,
                    "source_sha256": chunk.source_sha256,
                    "content_sha256": chunk.content_sha256,
                    "start": chunk.start,
                    "end": chunk.end,
                }
                for chunk in chunks
            ],
            "plaintext_content_persisted": False,
        }
        tmp_manifest = namespace / "manifest.tmp.json"
        tmp_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp_manifest, manifest_path)
        return matrix, "cache_built"

    def _prepare_project_index(
        self, project_id: str, project_root: Path | str, *, allow_build: bool
    ) -> dict[str, object]:
        project_hash = self.namespace_for_project(project_id)
        with self._lock:
            root, files, skipped = self._scan_project(Path(project_root))
            if not files:
                raise ProjectScopedKBError("No eligible text files found inside the project root")
            chunks = self._make_chunks(project_hash, files)
            if not chunks:
                raise ProjectScopedKBError("Project text files produced no indexable chunks")
            fingerprint_payload = {
                "project_namespace": project_hash,
                "root": str(root),
                "embedding_model": self.embedding_model,
                "chunk_chars": self.chunk_chars,
                "overlap_chars": self.overlap_chars,
                "files": [(path, digest) for path, _, digest in files],
                "chunks": [chunk.content_sha256 for chunk in chunks],
            }
            fingerprint = hashlib.sha256(
                json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")
            ).hexdigest()
            matrix, cache_status = self._load_or_build_vectors(
                project_hash, fingerprint, chunks, allow_build=allow_build
            )
            if matrix.shape[1] < 1:
                raise ProjectScopedKBError("Project embeddings have an invalid dimension")
            tokenized = [_tokenize(chunk.content) for chunk in chunks]
            self._indexes[project_hash] = (fingerprint, chunks, matrix, tokenized)
            self._roots[project_hash] = str(root)
            self.last_diagnostics = {
                "status": "indexed" if allow_build else "cache_loaded",
                "project_scope_applied": True,
                "project_namespace": project_hash,
                "project_root": str(root),
                "file_count": len(files),
                "chunk_count": len(chunks),
                "skipped_file_count": len(skipped),
                "scan_limit_reached": bool(self.last_diagnostics.get("scan_limit_reached", False)),
                "cache_status": cache_status,
                "cache_dir": str(self.cache_root / project_hash),
                "embedding_model": self.embedding_model,
                "fusion": {
                    "method": "dense_cosine_plus_bm25_weighted_rrf",
                    "rrf_k": self.rrf_k,
                    "w_dense": self.w_dense,
                    "w_bm25": self.w_bm25,
                },
                "plaintext_content_persisted": False,
            }
            return dict(self.last_diagnostics)

    def index_project(self, project_id: str, project_root: Path | str) -> dict[str, object]:
        """Build/update vectors explicitly in this project's cache namespace."""
        return self._prepare_project_index(project_id, project_root, allow_build=True)

    def load_project_index(self, project_id: str, project_root: Path | str) -> dict[str, object]:
        """Load only a verified existing cache; never trigger embeddings at request time."""
        return self._prepare_project_index(project_id, project_root, allow_build=False)

    def retrieve(
        self, query: str, project_id: str, project_root: Path | str, top_k: int = 5
    ) -> list[RetrievedDocument]:
        if not isinstance(query, str) or not query.strip():
            return []
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        project_hash = self.namespace_for_project(project_id)
        with self._lock:
            cached = self._indexes.get(project_hash)
            expected_root = Path(project_root).expanduser().resolve(strict=True)
            if cached is None or self._roots.get(project_hash) != str(expected_root):
                self.load_project_index(project_id, expected_root)
            fingerprint, chunks, matrix, tokenized = self._indexes[project_hash]
            query_text = f"search_query: {query}"
            raw_query = self.embedder(query_text)
            query_vector = np.asarray(raw_query, dtype=np.float32).reshape(-1)
            if query_vector.shape[0] != matrix.shape[1] or not np.isfinite(query_vector).all():
                raise ProjectScopedKBError(
                    "Query embedding dimension/values do not match project index"
                )
            norm = float(np.linalg.norm(query_vector))
            if not math.isfinite(norm) or norm <= 0:
                raise ProjectScopedKBError("Query embedding norm is invalid or zero")
            query_vector = query_vector / norm
            dense_scores = matrix @ query_vector
            lexical_scores = _bm25_scores(_tokenize(query), tokenized)
            pool = min(len(chunks), max(top_k * 5, self.candidate_pool))
            dense_ids = sorted(
                range(len(chunks)), key=lambda i: (-float(dense_scores[i]), chunks[i].chunk_id)
            )[:pool]
            lexical_ids = sorted(
                range(len(chunks)), key=lambda i: (-float(lexical_scores[i]), chunks[i].chunk_id)
            )[:pool]
            dense_ranks = {index: rank for rank, index in enumerate(dense_ids, 1)}
            lexical_ranks = {
                index: rank
                for rank, index in enumerate([i for i in lexical_ids if lexical_scores[i] > 0], 1)
            }
            union = set(dense_ranks) | set(lexical_ranks)
            fused: list[tuple[int, float]] = []
            for index in union:
                score = (
                    self.w_dense / (self.rrf_k + dense_ranks[index])
                    if index in dense_ranks
                    else 0.0
                )
                score += (
                    self.w_bm25 / (self.rrf_k + lexical_ranks[index])
                    if index in lexical_ranks
                    else 0.0
                )
                fused.append((index, score))
            fused.sort(key=lambda pair: (-pair[1], chunks[pair[0]].chunk_id))
            documents: list[RetrievedDocument] = []
            for rank, (index, rrf_score) in enumerate(fused[:top_k], 1):
                chunk = chunks[index]
                documents.append(
                    RetrievedDocument(
                        chunk_id=chunk.chunk_id,
                        content=chunk.content,
                        source=chunk.relative_path,
                        score=float(rrf_score),
                        metadata={
                            "project_id": project_id,
                            "project_namespace": project_hash,
                            "project_scope": "project_local",
                            "relative_path": chunk.relative_path,
                            "source_sha256": chunk.source_sha256,
                            "content_sha256": chunk.content_sha256,
                            "dense_score": float(dense_scores[index]),
                            "bm25_score": float(lexical_scores[index]),
                            "rrf_score": float(rrf_score),
                            "project_rank": rank,
                        },
                    )
                )
            self.last_diagnostics = {
                "status": "retrieved",
                "project_scope_applied": True,
                "project_namespace": project_hash,
                "project_root": str(expected_root),
                "index_fingerprint": fingerprint,
                "candidate_count": len(union),
                "returned_documents": len(documents),
                "cache_dir": str(self.cache_root / project_hash),
                "plaintext_content_persisted": False,
                "refresh_policy": "explicit_refresh_project_required_after_file_changes",
            }
            return documents

    def refresh_project(self, project_id: str, project_root: Path | str) -> dict[str, object]:
        """Rescan source files and rebuild vectors only in this project's cache namespace."""
        project_hash = self.namespace_for_project(project_id)
        with self._lock:
            self._indexes.pop(project_hash, None)
            self._roots.pop(project_hash, None)
            return self.index_project(project_id, project_root)
