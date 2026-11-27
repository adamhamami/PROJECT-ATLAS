"""Run a real, read-only Hybrid RAG validation on the target machine.

This is a live integration check, not a mock. It requires the protected FAISS
index/metadata, FAISS/BM25 dependencies and a running local Ollama embedding model.
The script never rebuilds indexes or writes to the upstream source tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import requests

from atlas.config import Settings
from atlas.knowledge.factory import create_knowledge_engine
from atlas.knowledge.hybrid_rag_adapter import HybridRAGAdapter

DEFAULT_QUERY = (
    "What is retrieval augmented generation (RAG), and how do vector search, "
    "BM25 and reciprocal rank fusion work together?"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protected_asset_hashes(paths: list[Path]) -> dict[str, str | None]:
    """Fingerprint protected assets and record absence so new files are detected."""
    return {str(path): sha256(path) if path.is_file() else None for path in paths}


def package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def ollama_tags(base_url: str, timeout: float) -> tuple[list[str], dict[str, Any]]:
    response = requests.get(f"{base_url}/api/tags", timeout=(5, timeout))
    response.raise_for_status()
    payload = response.json()
    models = payload.get("models", [])
    names = sorted(
        {
            str(item.get("name", ""))
            for item in models
            if isinstance(item, dict) and item.get("name")
        }
    )
    return names, payload


def resource_snapshot() -> dict[str, Any]:
    """Best-effort host telemetry; unavailable measurements are explicitly null."""
    snapshot: dict[str, Any] = {
        "process_rss_bytes": None,
        "system_ram_total_bytes": None,
        "system_ram_available_bytes": None,
        "process_cpu_percent": None,
        "torch_available": False,
        "cuda_available": False,
        "cuda_device": None,
        "cuda_total_memory_bytes": None,
        "cuda_free_memory_bytes": None,
        "cuda_allocated_bytes": None,
        "cuda_reserved_bytes": None,
        "cuda_peak_allocated_bytes": None,
        "cuda_peak_reserved_bytes": None,
    }
    try:
        import psutil

        process = psutil.Process()
        snapshot["process_rss_bytes"] = process.memory_info().rss
        memory = psutil.virtual_memory()
        snapshot["system_ram_total_bytes"] = memory.total
        snapshot["system_ram_available_bytes"] = memory.available
        snapshot["process_cpu_percent"] = process.cpu_percent(interval=0.1)
    except ImportError:
        snapshot["psutil_available"] = False
    except Exception as exc:  # telemetry must not break retrieval validation
        snapshot["psutil_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import torch

        snapshot["torch_available"] = True
        snapshot["torch_version"] = str(torch.__version__)
        snapshot["cuda_available"] = bool(torch.cuda.is_available())
        if snapshot["cuda_available"]:
            device_index = torch.cuda.current_device()
            snapshot["cuda_device"] = torch.cuda.get_device_name(device_index)
            properties = torch.cuda.get_device_properties(device_index)
            snapshot["cuda_total_memory_bytes"] = int(properties.total_memory)
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
                snapshot["cuda_free_memory_bytes"] = int(free_bytes)
                snapshot["cuda_total_memory_bytes"] = int(total_bytes)
            except (RuntimeError, TypeError):
                pass
            snapshot["cuda_allocated_bytes"] = int(torch.cuda.memory_allocated(device_index))
            snapshot["cuda_reserved_bytes"] = int(torch.cuda.memory_reserved(device_index))
            snapshot["cuda_peak_allocated_bytes"] = int(
                torch.cuda.max_memory_allocated(device_index)
            )
            snapshot["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device_index))
    except ImportError:
        pass
    except Exception as exc:  # CPU-only builds may not expose all CUDA APIs
        snapshot["cuda_telemetry_error"] = f"{type(exc).__name__}: {exc}"
    return snapshot


def run_validation(
    queries: list[str], require_reranker: bool, require_cuda: bool
) -> dict[str, Any]:
    settings = Settings.from_env()
    adapter = create_knowledge_engine(settings)
    if not isinstance(adapter, HybridRAGAdapter):
        raise RuntimeError("RAG is disabled. Set ATLAS_RAG_ENABLED=true to run this validation.")

    index_path = settings.rag_index_dir / "knowledge_base.faiss"
    metadata_path = settings.rag_index_dir / "metadata.jsonl"
    project_kb_path = settings.rag_index_dir / "project_kb.npz"
    # Include ProjectKB even when absent at start: unexpected creation during
    # validation is also a write to a protected upstream asset location.
    protected_paths = [index_path, metadata_path, project_kb_path]

    def protected_hashes() -> dict[str, str | None]:
        return protected_asset_hashes(protected_paths)

    asset_hashes_before = protected_hashes()

    # FAISS and BM25 initialization can be verified independently of Ollama.
    load_started = time.perf_counter()
    adapter.load()
    load_time_ms = round((time.perf_counter() - load_started) * 1000, 2)
    load_resources = resource_snapshot()
    if require_cuda and not load_resources.get("cuda_available"):
        return {
            "schema_version": "1.0",
            "status": "BLOCKED_CUDA_UNAVAILABLE",
            "created_at": datetime.now(UTC).isoformat(),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "resources_after_faiss_bm25_load": load_resources,
            },
            "knowledge_engine": adapter.health(),
            "timings": {"faiss_bm25_load_ms": load_time_ms},
            "notes": [
                "FAISS and BM25 loaded before the CUDA check.",
                "The validation target requires a CUDA-visible PyTorch runtime; install the wheel selected for Windows/Pip/Python/CUDA from the official PyTorch selector.",  # noqa: E501
                "No claim about GPU reranking is made because CUDA is unavailable to this process.",
            ],
        }
    try:
        model_names, _ollama_payload = ollama_tags(
            settings.ollama_base_url,
            settings.embedding_timeout_seconds,
        )
    except requests.RequestException as exc:
        hashes_after_load = {
            **protected_hashes(),
        }
        return {
            "schema_version": "1.0",
            "status": "PARTIAL_FAISS_BM25_LOAD_OLLAMA_UNAVAILABLE",
            "created_at": datetime.now(UTC).isoformat(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "resources_after_faiss_bm25_load": load_resources,
                "packages": {
                    name: package_version(name)
                    for name in (
                        "numpy",
                        "faiss-cpu",
                        "rank-bm25",
                        "requests",
                        "sentence-transformers",
                        "torch",
                    )
                },
            },
            "knowledge_engine": adapter.health(),
            "timings": {"faiss_bm25_load_ms": load_time_ms},
            "protected_assets": {
                "sha256_before": asset_hashes_before,
                "sha256_after_load": hashes_after_load,
                "unchanged": asset_hashes_before == hashes_after_load,
            },
            "notes": [
                "Real FAISS index loading, metadata alignment and BM25 in-memory construction completed.",  # noqa: E501
                "Live query retrieval could not be run because the local Ollama API did not respond.",  # noqa: E501
                "Run again with Ollama running and the configured embedding model available.",
                "The protected ProjectKB cache, when present, is included in the asset hash guard.",
            ],
        }
    embedding_matches = [
        name
        for name in model_names
        if name == settings.embedding_model
        or name.split(":", 1)[0] == settings.embedding_model.split(":", 1)[0]
    ]
    if not embedding_matches:
        raise RuntimeError(
            f"Ollama model {settings.embedding_model!r} is not available. "
            f"Detected models: {model_names}"
        )

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except (ImportError, RuntimeError, AttributeError):
        pass

    queries_report: list[dict[str, Any]] = []
    for query in queries:
        started = time.perf_counter()
        documents = adapter.retrieve(query, top_k=7)
        elapsed_ms = (time.perf_counter() - started) * 1000
        trace = adapter.health()
        if not documents:
            raise RuntimeError(f"No documents were retrieved for query: {query!r}")
        if not trace.get("faiss"):
            raise RuntimeError("Retrieval trace contains no FAISS candidates")
        if not trace.get("bm25"):
            raise RuntimeError("Retrieval trace contains no positive BM25 candidates")
        if int(trace.get("fused_size", 0)) < 1:
            raise RuntimeError("RRF fusion returned no candidates")

        source_ok = all(
            document.source
            and "/" in document.source
            and all(part and part != "unknown" for part in document.source.split("/", 1))
            and document.chunk_id
            and document.content.strip()
            for document in documents
        )
        citations = [
            {
                "citation_id": document.metadata.get("citation_id"),
                "chunk_id": document.chunk_id,
                "source": document.source,
            }
            for document in documents
        ]
        citation_ids = [item["citation_id"] for item in citations]
        citations_valid = (
            len(citation_ids) == len(set(citation_ids))
            and all(isinstance(value, str) and value.startswith("S") for value in citation_ids)
            and all(item["chunk_id"] and item["source"] for item in citations)
        )
        queries_report.append(
            {
                "query": query,
                "latency_ms": round(elapsed_ms, 2),
                "documents_returned": len(documents),
                "faiss_candidates": len(trace.get("faiss", [])),
                "bm25_candidates": len(trace.get("bm25", [])),
                "rrf_fused_candidates": int(trace.get("fused_size", 0)),
                "reranker_loaded": bool(trace.get("reranker_loaded")),
                "reranker_failed": bool(trace.get("reranker_failed")),
                "reranker_execution_events": trace.get("reranker_execution_events", []),
                "reranker_gpu_used": bool(trace.get("reranker_gpu_used", False)),
                "reranker_cpu_fallback_used": bool(trace.get("reranker_cpu_fallback_used", False)),
                "source_attribution_valid": source_ok,
                "citation_mapping_valid": citations_valid,
                "citations": citations,
                "resources_after_query": resource_snapshot(),
                "trace": trace,
            }
        )
        if not source_ok:
            raise RuntimeError("At least one retrieved document has incomplete source attribution")
        if not citations_valid:
            raise RuntimeError(
                "Citation IDs are missing, duplicated or not mapped to source chunks"
            )

    reranker_enabled = settings.rag_reranker_model is not None
    reranker_loaded = all(item["reranker_loaded"] for item in queries_report)
    if require_reranker and not reranker_enabled:
        raise RuntimeError(
            "The validation requires a reranker, but ATLAS_RAG_RERANKER_MODEL is disabled. "
            "Set it to BAAI/bge-reranker-base or omit --require-reranker."
        )
    if require_reranker and not reranker_loaded:
        raise RuntimeError(
            "Reranker was configured but did not load. Check sentence-transformers, model cache, "
            "PyTorch/CUDA and the adapter logs."
        )

    if require_cuda and reranker_enabled:
        queries_without_cuda_rerank = [
            item["query"] for item in queries_report if not item["reranker_gpu_used"]
        ]
        if queries_without_cuda_rerank:
            raise RuntimeError(
                "CUDA was visible but the reranker did not complete a CUDA prediction "
                f"for every query (likely fallback or skipped execution): {queries_without_cuda_rerank}"  # noqa: E501
            )

    asset_hashes_after = protected_hashes()
    assets_unchanged = asset_hashes_before == asset_hashes_after
    if not assets_unchanged:
        raise RuntimeError("Protected index or metadata hash changed during read-only validation")

    query_latencies = [item["latency_ms"] for item in queries_report]
    sorted_latencies = sorted(query_latencies)
    p95_index = max(
        0, min(len(sorted_latencies) - 1, int(0.95 * len(sorted_latencies) + 0.999) - 1)
    )
    return {
        "schema_version": "1.0",
        "status": "PASS_REAL_INTEGRATION",
        "created_at": datetime.now(UTC).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "resources_after_live_queries": resource_snapshot(),
            "packages": {
                name: package_version(name)
                for name in (
                    "numpy",
                    "faiss-cpu",
                    "rank-bm25",
                    "requests",
                    "sentence-transformers",
                    "torch",
                )
            },
        },
        "ollama": {
            "base_url": settings.ollama_base_url,
            "available_models": model_names,
            "embedding_model_match": embedding_matches,
            "llm_model_present": any(
                name == settings.llm_model
                or name.split(":", 1)[0] == settings.llm_model.split(":", 1)[0]
                for name in model_names
            ),
        },
        "knowledge_engine": adapter.health(),
        "timings": {
            "faiss_bm25_load_ms": load_time_ms,
            "query_latencies_ms": query_latencies,
            "query_latency_mean_ms": round(statistics.mean(query_latencies), 2),
            "query_latency_median_ms": round(statistics.median(query_latencies), 2),
            "query_latency_p95_ms": round(sorted_latencies[p95_index], 2),
            "first_query_includes_model_warmup": True,
        },
        "reranker": {
            "configured_model": settings.rag_reranker_model,
            "device_policy": settings.rag_reranker_device,
            "loaded_for_all_queries": reranker_loaded if reranker_enabled else None,
            "cuda_prediction_completed_for_all_queries": (
                all(item["reranker_gpu_used"] for item in queries_report)
                if reranker_enabled
                else None
            ),
            "required": require_reranker,
        },
        "protected_assets": {
            "sha256_before": asset_hashes_before,
            "sha256_after": asset_hashes_after,
            "unchanged": assets_unchanged,
        },
        "queries": queries_report,
        "notes": [
            "Live FAISS, BM25, RRF and Ollama embedding integration was executed by this script.",
            "RAM/CUDA fields are best-effort snapshots; CUDA peaks cover this process since peak counters were reset before the query loop.",  # noqa: E501
            "This script does not call Qwen generation; run the separate Ollama model check for chat generation and tool calls.",  # noqa: E501
            "Reranker model loading and actual successful prediction devices are reported separately from FAISS/BM25/RRF retrieval.",  # noqa: E501
            "The ProjectKB cache is hash-guarded when present; Atlas runtime writes are redirected to its private cache directory.",  # noqa: E501
            "project_id filtering is not implemented by the upstream ProEngine interface; results are corpus-wide.",  # noqa: E501
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query", action="append", dest="queries", help="Query to test (repeatable)"
    )
    parser.add_argument(
        "--require-reranker",
        action="store_true",
        help="Fail if the configured reranker cannot load (recommended for strict target-GPU validation).",  # noqa: E501
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail unless PyTorch detects a CUDA device (use on the target NVIDIA-GPU machine).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/live_hybrid_rag_validation.json"),
    )
    args = parser.parse_args()
    queries = [query for query in (args.queries or [DEFAULT_QUERY]) if query.strip()]
    if not queries:
        parser.error("At least one non-empty --query is required")

    try:
        report = run_validation(queries, args.require_reranker, args.require_cuda)
    except Exception as exc:
        report = {
            "schema_version": "1.0",
            "status": "BLOCKED_OR_FAILED_REAL_INTEGRATION",
            "created_at": datetime.now(UTC).isoformat(),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        exit_code = 2
    else:
        exit_code = 0 if report.get("status") == "PASS_REAL_INTEGRATION" else 3

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nReport written to: {args.output}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
