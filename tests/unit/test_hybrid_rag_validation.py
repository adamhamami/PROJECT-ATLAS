from __future__ import annotations

from pathlib import Path

from scripts.validate_hybrid_rag import protected_asset_hashes


def test_protected_asset_hashes_detect_creation_and_deletion(tmp_path: Path) -> None:
    index = tmp_path / "knowledge_base.faiss"
    metadata = tmp_path / "metadata.jsonl"
    project_kb = tmp_path / "project_kb.npz"
    index.write_bytes(b"immutable-index")
    metadata.write_text('{"chunk_id":"a"}\n', encoding="utf-8")

    paths = [index, metadata, project_kb]
    before = protected_asset_hashes(paths)
    assert before[str(index)] is not None
    assert before[str(metadata)] is not None
    assert before[str(project_kb)] is None

    project_kb.write_bytes(b"unexpected-cache")
    after_creation = protected_asset_hashes(paths)
    assert after_creation != before
    assert after_creation[str(project_kb)] is not None

    project_kb.unlink()
    after_deletion = protected_asset_hashes(paths)
    assert after_deletion == before
