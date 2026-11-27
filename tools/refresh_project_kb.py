"""Explicitly build/refresh one project's isolated local retrieval index.

Request-time retrieval never builds embeddings. This administrative command is
required after creating a project index or changing files under its root.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from atlas.config import Settings  # noqa: E402
from atlas.knowledge.factory import create_knowledge_engine  # noqa: E402
from atlas.planning.project_store import ProjectStore  # noqa: E402


def _same_path(left: Path, right: Path) -> bool:
    return left.resolve(strict=True) == right.resolve(strict=True)


def refresh(project_id: str, requested_root: Path | None = None) -> dict[str, Any]:
    settings = Settings.from_env()
    if not settings.rag_enabled:
        raise RuntimeError("ATLAS_RAG_ENABLED must be true")
    if not settings.project_scoped_kb_enabled:
        raise RuntimeError(
            "ProjectKB is disabled by default. For an explicitly approved refresh only, "
            "set ATLAS_PROJECT_SCOPED_KB_ENABLED=true in this PowerShell process."
        )
    if settings.rag_project_kb:
        raise RuntimeError("Legacy ATLAS_RAG_PROJECT_KB must remain false")

    store = ProjectStore(settings.data_dir / "memory" / "atlas.sqlite3")
    project = store.get_project(project_id)
    if project.get("is_archived"):
        raise RuntimeError("Cannot refresh an archived project")
    configured_root = project.get("root_path")
    if not configured_root:
        raise RuntimeError("The selected project has no configured root_path")
    root = Path(configured_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise RuntimeError("The configured project root is not a directory")
    if requested_root is not None and not _same_path(root, requested_root.expanduser()):
        raise RuntimeError(
            "The requested root differs from the project root stored in Atlas; refusing refresh"
        )

    knowledge = create_knowledge_engine(settings)
    refresh_method = getattr(knowledge, "refresh_project", None)
    if not callable(refresh_method):
        raise RuntimeError("Configured knowledge engine does not support project-scoped refresh")

    result = refresh_method(project_id, root)
    safe = {
        "schema_version": "1.0",
        "created_at": datetime.now(UTC).isoformat(),
        "project_id": project_id,
        "project_namespace": result.get("project_namespace"),
        "file_count": result.get("file_count"),
        "chunk_count": result.get("chunk_count"),
        "skipped_file_count": result.get("skipped_file_count"),
        "scan_limit_reached": result.get("scan_limit_reached"),
        "cache_status": result.get("cache_status"),
        "embedding_model": result.get("embedding_model"),
        "fusion": result.get("fusion"),
        "plaintext_content_persisted": result.get("plaintext_content_persisted"),
        "root_path_persisted_in_report": False,
        "refresh_policy": "explicit_admin_command_only",
    }
    report_dir = ROOT / "reports" / "project_scoped_refresh"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"refresh_{safe['project_namespace']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    report_path.write_text(json.dumps(safe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    safe["report"] = str(report_path.relative_to(ROOT))
    return safe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-id", required=True)
    parser.add_argument(
        "--project-root", type=Path, help="Optional assertion; must match the DB root"
    )
    args = parser.parse_args()
    result = refresh(args.project_id, args.project_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
