from pathlib import Path

import pytest

from atlas.config import Settings


def test_settings_parse_and_validate() -> None:
    settings = Settings.from_env(
        {
            "ATLAS_API_PORT": "9000",
            "ATLAS_REQUIRE_TOOL_APPROVAL": "yes",
            "ATLAS_DATA_DIR": "./tmp-data",
        }
    )
    assert settings.api_port == 9000
    assert settings.require_tool_approval is True
    assert settings.data_dir == Path("tmp-data")


def test_invalid_boolean_is_rejected() -> None:
    with pytest.raises(ValueError, match="ATLAS_REQUIRE_TOOL_APPROVAL"):
        Settings.from_env({"ATLAS_REQUIRE_TOOL_APPROVAL": "sometimes"})


def test_gpu_concurrency_is_hard_limited_to_one() -> None:
    with pytest.raises(ValueError, match="Only one concurrent GPU job"):
        Settings.from_env({"ATLAS_MAX_CONCURRENT_GPU_JOBS": "2"})


def test_sensitive_tool_approval_cannot_be_disabled():
    with pytest.raises(ValueError, match="cannot be disabled"):
        Settings.from_env({"ATLAS_REQUIRE_TOOL_APPROVAL": "false"})


def test_weak_api_token_is_rejected():
    with pytest.raises(ValueError, match="at least 32 characters"):
        Settings.from_env({"ATLAS_API_TOKEN": "short-token"})


def test_remote_ollama_url_is_rejected_for_local_first_runtime():
    with pytest.raises(ValueError, match="local HTTP Ollama service"):
        Settings.from_env({"ATLAS_OLLAMA_BASE_URL": "http://192.168.1.20:11434"})


def test_hybrid_rag_runtime_profile_uses_benchmarked_candidate_values():
    settings = Settings.from_env({})
    assert settings.rag_rrf_k == 20
    assert settings.rag_faiss_weight == 1.0
    assert settings.rag_bm25_weight == 2.0
    assert settings.rag_glossary is True
    assert settings.rag_tokenizer_v2 is False
    assert settings.rag_reranker_model == "BAAI/bge-reranker-base"
    assert settings.rag_reranker_device == "adaptive"


def test_hybrid_rag_runtime_profile_can_disable_reranker():
    settings = Settings.from_env({"ATLAS_RAG_RERANKER_MODEL": "none"})
    assert settings.rag_reranker_model is None


def test_invalid_rag_runtime_settings_are_rejected():
    with pytest.raises(ValueError, match="ATLAS_RAG_RRF_K"):
        Settings.from_env({"ATLAS_RAG_RRF_K": "0"})
    with pytest.raises(ValueError, match="ATLAS_RAG_RERANKER_DEVICE"):
        Settings.from_env({"ATLAS_RAG_RERANKER_DEVICE": "gpu-maybe"})


def test_non_finite_rag_weights_are_rejected():
    with pytest.raises(ValueError, match="must be finite"):
        Settings.from_env({"ATLAS_RAG_BM25_WEIGHT": "nan"})


def test_legacy_global_project_kb_is_rejected_and_scoped_feature_defaults_off():
    settings = Settings.from_env({})
    assert settings.project_scoped_kb_enabled is False
    with pytest.raises(ValueError, match="legacy global ProjectKB"):
        Settings.from_env({"ATLAS_RAG_PROJECT_KB": "true"})


def test_project_scoped_kb_requires_main_rag_engine():
    with pytest.raises(ValueError, match="requires ATLAS_RAG_ENABLED"):
        Settings.from_env(
            {
                "ATLAS_RAG_ENABLED": "false",
                "ATLAS_PROJECT_SCOPED_KB_ENABLED": "true",
            }
        )
