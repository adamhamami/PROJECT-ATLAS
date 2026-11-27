from __future__ import annotations

import json
from pathlib import Path

import pytest

from atlas.knowledge.project_scoped import ProjectScopedKBError, ProjectScopedKnowledge


def _embed(text: str) -> list[float]:
    lowered = text.casefold()
    if "alpha" in lowered or "project-a" in lowered:
        return [1.0, 0.0, 0.0]
    if "beta" in lowered or "project-b" in lowered:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


def _make_retriever(tmp_path: Path) -> ProjectScopedKnowledge:
    return ProjectScopedKnowledge(
        tmp_path / "private-cache",
        _embed,
        embedding_model="fake-test-model",
        chunk_chars=240,
        overlap_chars=20,
        candidate_pool=10,
    )


def test_project_indexes_and_caches_are_namespaced_by_project_id(tmp_path: Path):
    root_a = tmp_path / "project-a"
    root_b = tmp_path / "project-b"
    root_a.mkdir()
    root_b.mkdir()
    (root_a / "notes.md").write_text(
        "Alpha project architecture and module boundaries.", encoding="utf-8"
    )
    (root_b / "notes.md").write_text("Beta project deployment and release notes.", encoding="utf-8")

    retriever = _make_retriever(tmp_path)
    retriever.index_project("project-A", root_a)
    docs_a = retriever.retrieve("alpha architecture", "project-A", root_a, top_k=3)
    diag_a = dict(retriever.last_diagnostics)
    retriever.index_project("project-B", root_b)
    docs_b = retriever.retrieve("beta deployment", "project-B", root_b, top_k=3)
    diag_b = dict(retriever.last_diagnostics)

    assert docs_a and all(item.metadata["project_id"] == "project-A" for item in docs_a)
    assert docs_b and all(item.metadata["project_id"] == "project-B" for item in docs_b)
    assert {item.source for item in docs_a} == {"notes.md"}
    assert {item.source for item in docs_b} == {"notes.md"}
    assert diag_a["project_namespace"] != diag_b["project_namespace"]
    assert diag_a["cache_dir"] != diag_b["cache_dir"]


def test_project_cache_does_not_persist_plaintext_document_content(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    content = "Private architecture detail unique-sentinel-alpha."
    (root / "architecture.md").write_text(content, encoding="utf-8")
    retriever = _make_retriever(tmp_path)
    retriever.index_project("project-1", root)

    manifest_path = Path(retriever.last_diagnostics["cache_dir"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["plaintext_content_persisted"] is False
    assert content not in manifest_path.read_text(encoding="utf-8")
    assert (manifest_path.parent / "embeddings.npz").is_file()


def test_project_scanner_excludes_env_credentials_and_dependency_folders(tmp_path: Path):
    root = tmp_path / "project"
    (root / "node_modules").mkdir(parents=True)
    (root / ".venv").mkdir()
    (root / "docs").mkdir()
    (root / ".env").write_text("API_TOKEN=should-never-be-indexed", encoding="utf-8")
    (root / "credentials.json").write_text('{"token":"should-not-index"}', encoding="utf-8")
    (root / "node_modules" / "package.md").write_text("Alpha dependency text", encoding="utf-8")
    (root / ".venv" / "site.py").write_text("Alpha environment text", encoding="utf-8")
    (root / "docs" / "readme.md").write_text("Alpha safe documentation", encoding="utf-8")
    root.mkdir(exist_ok=True)

    retriever = _make_retriever(tmp_path)
    retriever.index_project("p-1", root)
    documents = retriever.retrieve("alpha documentation", "p-1", root, top_k=5)
    assert documents
    assert {doc.source for doc in documents} == {"docs/readme.md"}


def test_same_project_id_rebound_to_another_root_rebuilds_namespace_content(tmp_path: Path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "one.md").write_text("Alpha first root documentation", encoding="utf-8")
    (second / "two.md").write_text("Beta second root documentation", encoding="utf-8")

    retriever = _make_retriever(tmp_path)
    retriever.index_project("same-id", first)
    first_docs = retriever.retrieve("alpha", "same-id", first)
    # A project ID cannot silently switch roots using a stale cache.
    with pytest.raises(ProjectScopedKBError, match="missing or stale"):
        retriever.retrieve("beta", "same-id", second)
    retriever.refresh_project("same-id", second)
    second_docs = retriever.retrieve("beta", "same-id", second)
    assert {item.source for item in first_docs} == {"one.md"}
    assert {item.source for item in second_docs} == {"two.md"}


def test_project_scoped_retrieval_rejects_missing_project_id(tmp_path: Path):
    retriever = _make_retriever(tmp_path)
    with pytest.raises(ValueError, match="project_id"):
        retriever.namespace_for_project("")


def test_project_refresh_rebuilds_after_source_changes(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    source = root / "readme.md"
    source.write_text("Alpha initial documentation", encoding="utf-8")
    retriever = _make_retriever(tmp_path)
    before = retriever.index_project("project-1", root)
    source.write_text("Beta updated documentation", encoding="utf-8")
    after = retriever.refresh_project("project-1", root)
    assert before["cache_status"] == "cache_built"
    assert after["cache_status"] == "cache_built"
    assert retriever.retrieve("beta", "project-1", root)[0].content.startswith("Beta")


def test_project_scanner_keeps_source_code_in_memory_named_package(tmp_path: Path):
    root = tmp_path / "project"
    package = root / "src" / "atlas" / "memory"
    package.mkdir(parents=True)
    (package / "sqlite_store.py").write_text(
        "Alpha source implementation for persistent session storage", encoding="utf-8"
    )
    (package / "private.sqlite3").write_bytes(b"not indexable")

    retriever = _make_retriever(tmp_path)
    retriever.index_project("project-memory", root)
    documents = retriever.retrieve(
        "Alpha persistent session storage", "project-memory", root, top_k=5
    )

    assert documents
    assert any(doc.source == "src/atlas/memory/sqlite_store.py" for doc in documents)
    assert all(not doc.source.endswith(".sqlite3") for doc in documents)


def test_retrieve_never_builds_missing_project_cache_on_request_path(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "readme.md").write_text("Alpha explicit indexing required", encoding="utf-8")
    calls = {"count": 0}

    def counting_embed(text: str) -> list[float]:
        calls["count"] += 1
        return _embed(text)

    retriever = ProjectScopedKnowledge(
        tmp_path / "private-cache", counting_embed, embedding_model="fake-test-model"
    )
    with pytest.raises(ProjectScopedKBError, match="request-time embedding is disabled"):
        retriever.retrieve("alpha", "project-explicit", root)
    assert calls["count"] == 0
    assert not (
        tmp_path / "private-cache" / retriever.namespace_for_project("project-explicit")
    ).exists()

    retriever.index_project("project-explicit", root)
    assert calls["count"] > 0
    docs = retriever.retrieve("alpha", "project-explicit", root)
    assert docs


def test_project_cache_becomes_stale_until_explicit_refresh(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    source = root / "guide.md"
    source.write_text("Alpha original text", encoding="utf-8")
    retriever = _make_retriever(tmp_path)
    retriever.index_project("stale-test", root)

    source.write_text("Beta changed text", encoding="utf-8")
    # The in-memory index remains a snapshot until explicit refresh; retrieval
    # must not perform expensive embeddings or silently re-index on the request path.
    before_refresh = retriever.retrieve("alpha", "stale-test", root)
    assert before_refresh and before_refresh[0].content.startswith("Alpha")

    retriever.refresh_project("stale-test", root)
    docs = retriever.retrieve("beta", "stale-test", root)
    assert docs and docs[0].content.startswith("Beta")


def test_scanner_keeps_tokenizer_but_excludes_token_files(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "tokenizer.py").write_text(
        "Alpha tokenizer implementation for text normalization", encoding="utf-8"
    )
    (root / "api-token.txt").write_text("do-not-index-secret-token", encoding="utf-8")
    retriever = _make_retriever(tmp_path)
    retriever.index_project("token-filter", root)
    docs = retriever.retrieve("Alpha tokenizer", "token-filter", root)
    assert docs
    assert any(doc.source == "tokenizer.py" for doc in docs)
    assert all(doc.source != "api-token.txt" for doc in docs)


def test_project_rrf_uses_configured_weights(tmp_path: Path):
    retriever = ProjectScopedKnowledge(
        tmp_path / "private-cache",
        _embed,
        embedding_model="fake-test-model",
        w_dense=1.5,
        w_bm25=2.5,
        rrf_k=10,
    )
    assert retriever.w_dense == 1.5
    assert retriever.w_bm25 == 2.5
    assert retriever.rrf_k == 10


def test_corrupted_project_embedding_cache_fails_closed(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "readme.md").write_text("Alpha project cache integrity", encoding="utf-8")
    builder = _make_retriever(tmp_path)
    builder.index_project("cache-integrity", root)
    cache_dir = Path(builder.last_diagnostics["cache_dir"])
    vectors = cache_dir / "embeddings.npz"
    vectors.write_bytes(b"tampered-cache")

    fresh_process_store = _make_retriever(tmp_path)
    with pytest.raises(ProjectScopedKBError, match="missing or stale"):
        fresh_process_store.retrieve("alpha", "cache-integrity", root)
