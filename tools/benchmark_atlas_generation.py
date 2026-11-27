"""Target-machine benchmark of the real Atlas API generation path.

This benchmark uses isolated Atlas data/log/workspace directories, keeps the
protected RAG index read-only, and records no answer text or auth-token values.
It measures end-to-end /chat and model-reported generation time separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERIES = [
    "Explique les étapes principales d'un pipeline RAG et distingue indexation et génération.",
    (
        "Quelle est la formule RRF pondérée utilisée par Atlas et quels "
        "paramètres actifs sont configurés ?"
    ),
    "Explique la différence entre BM25 et la recherche vectorielle.",
    "Quel est le rôle d'un cross-encoder reranker et quelles sont ses limites ?",
    "Comment Atlas valide-t-il les identifiants de citation ?",
    "Quels contrôles empêchent une lecture de fichier hors du workspace autorisé ?",
]
_CITATION_RE = re.compile(r"\[(S\d+)\]")


def percentile_nearest_rank(values: list[float], percentile: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile from an empty sample")
    if not 0 < percentile <= 1:
        raise ValueError("percentile must be in (0, 1]")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _read_queries(path: Path | None) -> list[str]:
    if path is None:
        return DEFAULT_QUERIES
    queries: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            query = item.get("question") if isinstance(item, dict) else item
        except json.JSONDecodeError:
            query = line
        if isinstance(query, str) and query.strip():
            queries.append(query.strip())
    if not queries:
        raise ValueError("No valid query found")
    return queries


def _nvidia_smi() -> dict[str, Any] | None:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        return {"raw": result.stdout.strip(), "returncode": result.returncode}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _hash_query(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 1:
        raise ValueError("--warmup must be at least 1")
    if args.iterations < 30:
        raise ValueError("--iterations must be at least 30 for an empirical P95")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        args.output.parent if args.output else ROOT / "reports" / f"generation_benchmark_{stamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime = out_dir / "isolated_runtime"
    env_data = runtime / "data"
    env_logs = runtime / "logs"
    env_workspace = runtime / "workspace"
    for path in (env_data, env_logs, env_workspace):
        path.mkdir(parents=True, exist_ok=True)

    # Ensure the benchmark does not write sessions or runtime caches into normal user data.
    os.environ["ATLAS_DATA_DIR"] = str(env_data.resolve())
    os.environ["ATLAS_LOG_DIR"] = str(env_logs.resolve())
    os.environ["ATLAS_WORKSPACE_DIR"] = str(env_workspace.resolve())
    os.environ["ATLAS_RESEARCH_ENABLED"] = "false"
    os.environ["ATLAS_CODE_EXECUTION_ENABLED"] = "false"
    os.environ["ATLAS_RAG_PROJECT_KB"] = "false"
    os.environ["ATLAS_PROJECT_SCOPED_KB_ENABLED"] = "false"

    from fastapi.testclient import TestClient

    from atlas.api.app import app, build_engine, get_project_store, get_settings

    get_settings.cache_clear()
    build_engine.cache_clear()
    get_project_store.cache_clear()
    settings = get_settings()
    if not settings.rag_enabled:
        raise RuntimeError("RAG must be enabled for the Atlas generation benchmark")
    headers = {"Authorization": f"Bearer {settings.api_token}"}
    queries = _read_queries(args.queries)

    try:
        import psutil

        process = psutil.Process()
        virtual_memory = psutil.virtual_memory
        ram_before = {
            "system_available_bytes": int(virtual_memory().available),
            "process_rss_bytes": int(process.memory_info().rss),
        }
    except Exception:
        psutil = None
        process = None
        virtual_memory = None
        ram_before = None

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_device = torch.cuda.get_device_name(0) if cuda_available else None
        if cuda_available:
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None
        cuda_available = False
        cuda_device = None

    nvidia_before = _nvidia_smi()
    samples: list[dict[str, Any]] = []
    warmup: list[dict[str, Any]] = []
    latencies: list[float] = []
    generation_times: list[float] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    minimum_ram_available: int | None = None
    maximum_process_rss: int | None = None

    with TestClient(app, headers=headers) as client:
        build_started = time.perf_counter()
        build_engine()
        engine_init_ms = (time.perf_counter() - build_started) * 1000

        total_calls = args.warmup + args.iterations
        for call_index in range(total_calls):
            query = queries[call_index % len(queries)]
            started = time.perf_counter()
            response = client.post("/chat", json={"message": query})
            wall_ms = (time.perf_counter() - started) * 1000
            if response.status_code != 200:
                raise RuntimeError(
                    f"Atlas /chat returned HTTP {response.status_code}: {response.text[:500]}"
                )
            body = response.json()
            diagnostics = body.get("diagnostics") or {}
            generation_ms = diagnostics.get("generation_duration_ms")
            prompt_count = diagnostics.get("prompt_tokens")
            completion_count = diagnostics.get("completion_tokens")
            answer = str(body.get("answer", ""))
            source_ids = {
                str(source.get("citation_id"))
                for source in body.get("sources", [])
                if isinstance(source, dict) and source.get("citation_id")
            }
            cited_ids = set(_CITATION_RE.findall(answer))
            invalid_ids = sorted(cited_ids - source_ids)
            sample = {
                "call": call_index + 1,
                "query_sha256": _hash_query(query),
                "phase": "warmup" if call_index < args.warmup else "timed",
                "http_status": response.status_code,
                "wall_ms": round(wall_ms, 3),
                "model_generation_ms": round(float(generation_ms), 3)
                if isinstance(generation_ms, (int, float))
                else None,
                "prompt_tokens": prompt_count,
                "completion_tokens": completion_count,
                "answer_length_chars": len(answer),
                "source_count": len(source_ids),
                "citation_count": len(cited_ids),
                "invalid_citation_ids": invalid_ids,
                "retrieval_total_ms": (diagnostics.get("knowledge_retrieval") or {}).get(
                    "retrieval_total_ms"
                ),
                "reranker_stage_ms": (diagnostics.get("knowledge_retrieval") or {}).get(
                    "reranker_stage_ms"
                ),
            }
            if call_index < args.warmup:
                warmup.append(sample)
            else:
                samples.append(sample)
                latencies.append(wall_ms)
                if isinstance(generation_ms, (int, float)):
                    generation_times.append(float(generation_ms))
                if isinstance(prompt_count, int):
                    prompt_tokens.append(prompt_count)
                if isinstance(completion_count, int):
                    completion_tokens.append(completion_count)
            if psutil is not None and process is not None:
                try:
                    available = int(virtual_memory().available)
                    rss = int(process.memory_info().rss)
                    minimum_ram_available = (
                        available
                        if minimum_ram_available is None
                        else min(minimum_ram_available, available)
                    )
                    maximum_process_rss = (
                        rss if maximum_process_rss is None else max(maximum_process_rss, rss)
                    )
                except Exception:
                    pass

    if len(latencies) != args.iterations:
        raise RuntimeError("Timed sample count does not match requested iterations")
    wall_total_seconds = sum(latencies) / 1000.0
    p95_generation = (
        percentile_nearest_rank(generation_times, 0.95) if len(generation_times) >= 30 else None
    )
    try:
        ram_after = (
            {
                "system_available_bytes": int(virtual_memory().available),
                "process_rss_bytes": int(process.memory_info().rss),
            }
            if psutil is not None and process is not None
            else None
        )
    except Exception:
        ram_after = None
    torch_memory = None
    if cuda_available and torch is not None:
        torch_memory = {
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }

    report = {
        "schema_version": "1.0",
        "benchmark_type": "ATLAS_END_TO_END_GENERATION",
        "created_at": datetime.now(UTC).isoformat(),
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "cuda_available": cuda_available,
            "cuda_device": cuda_device,
        },
        "measurement_policy": {
            "warmup_runs": args.warmup,
            "timed_iterations": args.iterations,
            "warmup_excluded": True,
            "p95_method": "nearest_rank",
            "measurement_scope": "FastAPI /chat: retrieval + reranker + Ollama generation",
            "project_kb_enabled": False,
            "project_scoped_kb_enabled": False,
            "research_enabled": False,
            "code_execution_enabled": False,
            "runtime_data_isolated": True,
            "answers_or_auth_tokens_persisted": False,
        },
        "initialization_ms": round(engine_init_ms, 3),
        "warmup_samples": warmup,
        "latency_ms": {
            "wall_p50": round(percentile_nearest_rank(latencies, 0.50), 3),
            "wall_p95": round(percentile_nearest_rank(latencies, 0.95), 3),
            "wall_mean": round(sum(latencies) / len(latencies), 3),
            "model_generation_p50": round(percentile_nearest_rank(generation_times, 0.50), 3)
            if generation_times
            else None,
            "model_generation_p95": round(p95_generation, 3)
            if p95_generation is not None
            else None,
        },
        "throughput": {
            "completed_chats": len(samples),
            "wall_queries_per_second": round(len(samples) / wall_total_seconds, 6)
            if wall_total_seconds > 0
            else None,
            "mean_prompt_tokens": round(sum(prompt_tokens) / len(prompt_tokens), 2)
            if prompt_tokens
            else None,
            "mean_completion_tokens": round(sum(completion_tokens) / len(completion_tokens), 2)
            if completion_tokens
            else None,
        },
        "memory": {
            "ram_before": ram_before,
            "ram_after": ram_after,
            "minimum_system_available_bytes_during_run": minimum_ram_available,
            "maximum_process_rss_bytes_during_run": maximum_process_rss,
            "torch_cuda": torch_memory,
            "nvidia_smi_before": nvidia_before,
            "nvidia_smi_after": _nvidia_smi(),
        },
        "samples": samples,
        "limitations": [
            (
                "A 30-query empirical P95 describes this machine and workload only; "
                "it is not a universal SLA."
            ),
            (
                "nvidia-smi is whole-device telemetry; PyTorch allocator metrics "
                "only include PyTorch allocations."
            ),
            "Citation ID mapping is syntax validation, not semantic faithfulness.",
            "Project-scoped retrieval is deliberately disabled in this benchmark.",
        ],
    }
    output_path = args.output or (out_dir / "generation_benchmark.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Generation benchmark report: {output_path}")
    print(
        f"Wall P50/P95: {report['latency_ms']['wall_p50']} / {report['latency_ms']['wall_p95']} ms"
    )
    model_generation_p50 = report["latency_ms"]["model_generation_p50"]
    model_generation_p95 = report["latency_ms"]["model_generation_p95"]
    print(f"Model generation P50/P95: {model_generation_p50} / {model_generation_p95} ms")
    print(f"Throughput: {report['throughput']['wall_queries_per_second']} queries/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
