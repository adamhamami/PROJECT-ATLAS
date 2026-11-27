from pathlib import Path

import pytest

from atlas.core.models import ChatMessage
from atlas.memory.sqlite_store import MemoryStore


def test_session_history_round_trip(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    session = store.create_session(project_id="atlas", title="Test")
    store.append_message(session, ChatMessage("user", "Bonjour"))
    store.append_message(session, ChatMessage("assistant", "Bonjour !"))
    messages = store.list_messages(session)
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[0].content == "Bonjour"


def test_memory_requires_explicit_approval(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    proposal = store.propose_memory("preference", "Réponses en français", "user feedback")
    assert store.list_memories() == []
    assert len(store.list_pending_proposals()) == 1
    memory_id = store.decide_memory(proposal, approve=True)
    assert memory_id
    assert store.list_memories()[0]["content"] == "Réponses en français"
    with pytest.raises(ValueError, match="already been decided"):
        store.decide_memory(proposal, approve=True)


def test_rejected_memory_never_becomes_active(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    proposal = store.propose_memory("fact", "Non validé", "test")
    assert store.decide_memory(proposal, approve=False) is None
    assert store.list_memories() == []


def test_unknown_session_is_rejected(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    with pytest.raises(KeyError):
        store.append_message("unknown", ChatMessage("user", "x"))


def test_project_memory_is_scoped_and_deduplicated(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    proposal = store.propose_memory(
        "project", "Use FastAPI", "project setup", scope="project", project_id="atlas"
    )
    store.decide_memory(proposal, approve=True)
    assert len(store.list_memories(scope="project", project_id="atlas")) == 1
    assert store.list_memories(scope="personal") == []
    with pytest.raises(ValueError, match="duplicate"):
        store.propose_memory(
            "project", "  USE   FASTAPI ", "duplicate", scope="project", project_id="atlas"
        )


def test_project_scope_requires_project_id(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    with pytest.raises(ValueError, match="project_id is required"):
        store.propose_memory("project", "A fact", "source", scope="project")


def test_sqlite_backup_and_restore_to_new_path(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    session = store.create_session()
    store.append_message(session, ChatMessage("user", "backup me"))
    backup = store.backup_to(tmp_path / "backups" / "atlas-backup.sqlite3")
    restored_path = MemoryStore.restore_from(backup, tmp_path / "restored.sqlite3")
    restored = MemoryStore(restored_path)
    assert restored.list_messages(session)[0].content == "backup me"
    with pytest.raises(FileExistsError):
        store.backup_to(backup)


def test_additive_schema_migration_preserves_existing_memory_tables(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy.sqlite3"
    db = sqlite3.connect(db_path)
    db.executescript(
        """
        CREATE TABLE memory_items (
            memory_id TEXT PRIMARY KEY, category TEXT NOT NULL, content TEXT NOT NULL,
            source TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE memory_proposals (
            proposal_id TEXT PRIMARY KEY, category TEXT NOT NULL, content TEXT NOT NULL,
            source TEXT NOT NULL, status TEXT NOT NULL,
            created_at TEXT NOT NULL, decided_at TEXT,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );
        """
    )
    db.commit()
    db.close()
    store = MemoryStore(db_path)
    proposal = store.propose_memory("semantic", "Existing DB retained", "migration test")
    assert store.decide_memory(proposal, approve=True)
    assert store.list_memories()[0]["scope"] == "personal"


def test_personal_memory_rejects_project_id(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    with pytest.raises(ValueError, match="not allowed for personal memory"):
        store.propose_memory("fact", "Personal fact", "source", project_id="atlas")


def test_memory_search_returns_only_approved_personal_and_current_project_items(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    personal = store.propose_memory("preference", "Prefer French technical explanations", "user")
    store.decide_memory(personal, approve=True)
    project = store.propose_memory(
        "decision",
        "PROJECT ATLAS uses a local SQLite memory store",
        "architecture",
        scope="project",
        project_id="atlas",
    )
    store.decide_memory(project, approve=True)
    pending = store.propose_memory("fact", "Pending memory about Ollama", "test")

    personal_results = store.search_memories("French explanations")
    assert len(personal_results) == 1
    assert personal_results[0]["content"] == "Prefer French technical explanations"

    project_results = store.search_memories("SQLite memory", project_id="atlas")
    assert len(project_results) == 1
    assert project_results[0]["content"].startswith("PROJECT ATLAS")
    assert all(item["memory_id"] != pending for item in project_results)


def test_memory_search_validates_limit(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    with pytest.raises(ValueError, match="limit must be between"):
        store.search_memories("anything", limit=11)


def test_session_project_scope_is_retrievable_and_unknown_sessions_fail(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "atlas.sqlite3")
    session = store.create_session(project_id="project-1")
    assert store.get_session_project_id(session) == "project-1"
    with pytest.raises(KeyError, match="Unknown session"):
        store.get_session_project_id("missing")
