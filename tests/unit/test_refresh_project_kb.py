from __future__ import annotations

from pathlib import Path

import pytest

from atlas.config import Settings
from atlas.planning.project_store import ProjectStore
from tools import refresh_project_kb


class FakeKnowledge:
    def refresh_project(self, project_id: str, project_root: Path):
        return {
            "status": "indexed",
            "project_scope_applied": True,
            "project_namespace": "a" * 32,
            "project_root": str(project_root),
            "file_count": 3,
            "chunk_count": 4,
            "skipped_file_count": 1,
            "scan_limit_reached": False,
            "cache_status": "cache_built",
            "embedding_model": "fake-model",
            "fusion": {"method": "weighted_rrf", "rrf_k": 20, "w_dense": 1.0, "w_bm25": 2.0},
            "plaintext_content_persisted": False,
        }


def _setup_project(tmp_path: Path, monkeypatch, *, enabled: bool = True):
    data = tmp_path / "data"
    root = tmp_path / "client-project"
    root.mkdir()
    settings = Settings(
        data_dir=data,
        log_dir=tmp_path / "logs",
        workspace_dir=tmp_path / "workspace",
        project_scoped_kb_enabled=enabled,
    )
    store = ProjectStore(data / "memory" / "atlas.sqlite3")
    project = store.create_project("Client project", root_path=str(root))
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(refresh_project_kb, "ROOT", tmp_path)
    monkeypatch.setattr(
        refresh_project_kb, "create_knowledge_engine", lambda _settings: FakeKnowledge()
    )
    return settings, project, root


def test_refresh_cli_requires_feature_flag(tmp_path, monkeypatch):
    _settings, project, _root = _setup_project(tmp_path, monkeypatch, enabled=False)
    with pytest.raises(RuntimeError, match="disabled by default"):
        refresh_project_kb.refresh(project["project_id"])


def test_refresh_cli_requires_exact_project_root(tmp_path, monkeypatch):
    _settings, project, root = _setup_project(tmp_path, monkeypatch)
    another_root = tmp_path / "other"
    another_root.mkdir()
    with pytest.raises(RuntimeError, match="differs from the project root"):
        refresh_project_kb.refresh(project["project_id"], another_root)
    assert root.is_dir()


def test_refresh_cli_writes_redacted_diagnostics_without_absolute_root(tmp_path, monkeypatch):
    _settings, project, root = _setup_project(tmp_path, monkeypatch)
    result = refresh_project_kb.refresh(project["project_id"])
    report_path = (
        tmp_path / result["report"]
        if Path(result["report"]).is_absolute()
        else refresh_project_kb.ROOT / result["report"]
    )
    assert result["cache_status"] == "cache_built"
    assert result["plaintext_content_persisted"] is False
    report_text = report_path.read_text(encoding="utf-8")
    assert str(root) not in report_text
    assert "project_id" in report_text
