"""Local model metadata registry with explicit evaluation and promotion gates."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from atlas.core.models import utc_now


class ModelRegistry:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 20000")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_versions (
                    model_id TEXT PRIMARY KEY,
                    family TEXT NOT NULL,
                    name TEXT NOT NULL,
                    base_model TEXT NOT NULL,
                    quantization TEXT NOT NULL,
                    artifact_path TEXT,
                    artifact_sha256 TEXT,
                    status TEXT NOT NULL CHECK(
                        status IN ('candidate','stable','archived','rejected')
                    ),
                    evaluation_passed INTEGER NOT NULL DEFAULT 0,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS stable_models (
                    family TEXT PRIMARY KEY,
                    current_model_id TEXT,
                    previous_model_id TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(current_model_id) REFERENCES model_versions(model_id),
                    FOREIGN KEY(previous_model_id) REFERENCES model_versions(model_id)
                );
                """
            )

    @staticmethod
    def _hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @classmethod
    def _assert_artifact_unchanged(cls, row: sqlite3.Row) -> None:
        """Refuse to evaluate or activate an artifact that changed after registration."""
        artifact_path = row["artifact_path"]
        expected_hash = row["artifact_sha256"]
        if artifact_path is None and expected_hash is None:
            return
        if not artifact_path or not expected_hash:
            raise ValueError("Model artifact provenance is incomplete")
        path = Path(artifact_path)
        if not path.is_file():
            raise ValueError(f"Model artifact is missing: {path}")
        actual_hash = cls._hash_file(path)
        if actual_hash != expected_hash:
            raise ValueError(
                "Model artifact changed after registration; register a new candidate "
                "and evaluate the exact artifact before promotion"
            )

    def register_candidate(
        self,
        family: str,
        name: str,
        base_model: str,
        quantization: str,
        artifact_path: Path | str | None = None,
    ) -> str:
        if not all(value.strip() for value in (family, name, base_model, quantization)):
            raise ValueError("family, name, base_model and quantization are required")
        resolved_path = Path(artifact_path).resolve() if artifact_path else None
        if resolved_path is not None and not resolved_path.is_file():
            raise FileNotFoundError(resolved_path)
        digest = self._hash_file(resolved_path) if resolved_path else None
        model_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute(
                "INSERT INTO model_versions("
                "model_id,family,name,base_model,quantization,artifact_path,"
                "artifact_sha256,status,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    model_id,
                    family,
                    name,
                    base_model,
                    quantization,
                    str(resolved_path) if resolved_path else None,
                    digest,
                    "candidate",
                    utc_now(),
                ),
            )
        return model_id

    def record_evaluation(self, model_id: str, passed: bool, metrics: dict[str, Any]) -> None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM model_versions WHERE model_id=?", (model_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown model: {model_id}")
            if row["status"] != "candidate":
                raise ValueError("Only candidate models can receive evaluation results")
            self._assert_artifact_unchanged(row)
            db.execute(
                "UPDATE model_versions SET evaluation_passed=?,metrics_json=? WHERE model_id=?",
                (int(passed), json.dumps(metrics, ensure_ascii=False), model_id),
            )

    def promote(self, model_id: str, *, user_approved: bool) -> dict[str, Any]:
        if not user_approved:
            raise PermissionError("Explicit user approval is required to promote a model")
        with self._connect() as db:
            candidate = db.execute(
                "SELECT * FROM model_versions WHERE model_id=?", (model_id,)
            ).fetchone()
            if candidate is None:
                raise KeyError(f"Unknown model: {model_id}")
            if candidate["status"] != "candidate" or not candidate["evaluation_passed"]:
                raise ValueError("Model must be an evaluated candidate before promotion")
            self._assert_artifact_unchanged(candidate)
            stable = db.execute(
                "SELECT * FROM stable_models WHERE family=?", (candidate["family"],)
            ).fetchone()
            previous_id = stable["current_model_id"] if stable else None
            if previous_id:
                db.execute(
                    "UPDATE model_versions SET status='archived' WHERE model_id=?", (previous_id,)
                )
            db.execute("UPDATE model_versions SET status='stable' WHERE model_id=?", (model_id,))
            db.execute(
                "INSERT INTO stable_models("
                "family,current_model_id,previous_model_id,updated_at) "
                "VALUES(?,?,?,?) "
                "ON CONFLICT(family) DO UPDATE SET "
                "current_model_id=excluded.current_model_id, "
                "previous_model_id=excluded.previous_model_id, "
                "updated_at=excluded.updated_at",
                (candidate["family"], model_id, previous_id, utc_now()),
            )
        return self.get_model(model_id)

    def rollback(self, family: str, *, user_approved: bool) -> dict[str, Any]:
        if not user_approved:
            raise PermissionError("Explicit user approval is required to rollback a model")
        with self._connect() as db:
            stable = db.execute("SELECT * FROM stable_models WHERE family=?", (family,)).fetchone()
            if stable is None or not stable["previous_model_id"]:
                raise ValueError("No previous stable model is available for rollback")
            current_id, previous_id = stable["current_model_id"], stable["previous_model_id"]
            previous = db.execute(
                "SELECT * FROM model_versions WHERE model_id=?", (previous_id,)
            ).fetchone()
            if previous is None:
                raise ValueError("Previous stable model record is missing")
            self._assert_artifact_unchanged(previous)
            db.execute(
                "UPDATE model_versions SET status='archived' WHERE model_id=?", (current_id,)
            )
            db.execute("UPDATE model_versions SET status='stable' WHERE model_id=?", (previous_id,))
            db.execute(
                "UPDATE stable_models SET current_model_id=?,"
                "previous_model_id=?,updated_at=? WHERE family=?",
                (previous_id, current_id, utc_now(), family),
            )
        return self.get_model(previous_id)

    def get_model(self, model_id: str) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM model_versions WHERE model_id=?", (model_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown model: {model_id}")
        return dict(row) | {
            "evaluation_passed": bool(row["evaluation_passed"]),
            "metrics": json.loads(row["metrics_json"]),
        }

    def list_models(self, family: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM model_versions WHERE family=? ORDER BY created_at DESC"
                if family
                else "SELECT * FROM model_versions ORDER BY created_at DESC",
                (family,) if family else (),
            ).fetchall()
        return [
            dict(row)
            | {
                "evaluation_passed": bool(row["evaluation_passed"]),
                "metrics": json.loads(row["metrics_json"]),
            }
            for row in rows
        ]

    def get_stable(self, family: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT current_model_id FROM stable_models WHERE family=?", (family,)
            ).fetchone()
        return self.get_model(row["current_model_id"]) if row and row["current_model_id"] else None
