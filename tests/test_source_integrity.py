from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.verify_source_integrity import verify


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SourceIntegrityTests(unittest.TestCase):
    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "inputs" / "RAG-Full-Source.zip").is_file(),
        "full PROJECT_ATLAS source assets are not present in this patch-only bundle",
    )
    def test_verifies_exact_uploaded_archive_and_declared_normalized_state(self) -> None:
        root = Path(__file__).resolve().parents[1]
        result = verify(
            root / "inputs" / "RAG-Full-Source.zip",
            root / "reports" / "source_manifest.json",
            root / "vendor" / "hybrid_rag_source_normalized",
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["checked_files"], 172)
        self.assertEqual(result["checked_directories"], 3)
        self.assertEqual(result["missing_files"], [])
        self.assertEqual(result["unauthorized_hash_mismatches"], [])
        self.assertEqual(result["upstream_archive_integrity"], "PASS")
        self.assertIn(
            result["normalized_mirror_status"],
            {"EXACT_UPSTREAM_MIRROR", "UPSTREAM_PLUS_AUTHORIZED_PATCHES"},
        )

    def _make_fixture(
        self, root: Path, *, patched: bool = False
    ) -> tuple[Path, Path, Path, Path, Path]:
        archive = root / "source.zip"
        normalized = root / "normalized"
        normalized.mkdir()
        base = b"original upstream source\n"
        changed = b"authorized patched source\n" if patched else base
        diff = b"--- a/sample.py\n+++ b/sample.py\n@@\n-original\n+patched\n"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("sample.py", base)
        (normalized / "sample.py").write_bytes(changed)

        manifest_path = root / "source_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "source_archive_sha256": digest(archive.read_bytes()),
                    "files": [
                        {"path": "sample.py", "size_bytes": len(base), "sha256": digest(base)}
                    ],
                }
            ),
            encoding="utf-8",
        )
        patch_manifest_path = root / "authorized_source_patches.json"
        patch_dir = root / "patches"
        patch_dir.mkdir()
        diff_path = patch_dir / "sample.diff"
        diff_path.write_bytes(diff)
        patch_manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source_archive_sha256": digest(archive.read_bytes()),
                    "patches": [
                        {
                            "patch_id": "TEST-PATCH-1",
                            "path": "sample.py",
                            "base_sha256": digest(base),
                            "patched_sha256": digest(changed),
                            "diff_path": "patches/sample.diff",
                            "diff_sha256": digest(diff),
                            "purpose": "unit test fixture",
                            "tests": ["test_authorized_patch_is_accepted"],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return archive, manifest_path, normalized, patch_manifest_path, diff_path

    def test_accepts_exact_upstream_archive_and_normalized_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest, normalized, patch_manifest, _ = self._make_fixture(Path(tmp))
            patch_manifest.unlink()
            result = verify(archive, manifest, normalized)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["normalized_mirror_status"], "EXACT_UPSTREAM_MIRROR")
            self.assertEqual(result["hash_mismatches"], [])

    def test_accepts_only_a_hash_bound_authorized_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest, normalized, _, _ = self._make_fixture(Path(tmp), patched=True)
            result = verify(archive, manifest, normalized)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["upstream_archive_integrity"], "PASS")
            self.assertEqual(result["normalized_mirror_status"], "UPSTREAM_PLUS_AUTHORIZED_PATCHES")
            self.assertEqual(len(result["authorized_hash_mismatches"]), 1)
            self.assertEqual(result["unauthorized_hash_mismatches"], [])

    def test_rejects_unauthorized_modified_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest, normalized, patch_manifest, _ = self._make_fixture(
                Path(tmp), patched=True
            )
            patch_manifest.unlink()
            result = verify(archive, manifest, normalized)
            self.assertFalse(result["ok"])
            self.assertEqual(len(result["unauthorized_hash_mismatches"]), 1)

    def test_rejects_modified_patch_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest, normalized, _, diff_path = self._make_fixture(
                Path(tmp), patched=True
            )
            diff_path.write_text("tampered diff", encoding="utf-8")
            result = verify(archive, manifest, normalized)
            self.assertFalse(result["ok"])
            self.assertIn(
                "patch_diff_hash_mismatch: patches/sample.diff",
                result["patch_manifest_errors"],
            )

    def test_rejects_patch_with_wrong_upstream_base_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest, normalized, patch_manifest, _ = self._make_fixture(
                Path(tmp), patched=True
            )
            payload = json.loads(patch_manifest.read_text(encoding="utf-8"))
            payload["patches"][0]["base_sha256"] = "0" * 64
            patch_manifest.write_text(json.dumps(payload), encoding="utf-8")
            result = verify(archive, manifest, normalized)
            self.assertFalse(result["ok"])
            self.assertTrue(
                any(
                    "patch_base_hash_does_not_match_upstream_manifest" in error
                    for error in result["patch_manifest_errors"]
                )
            )

    def test_detects_tampered_normalized_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            archive = temp / "source.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("sample.txt", b"original")
            archive_hash = digest(archive.read_bytes())
            normalized = temp / "normalized"
            normalized.mkdir()
            (normalized / "sample.txt").write_text("changed", encoding="utf-8")
            manifest = temp / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "source_archive_sha256": archive_hash,
                        "files": [{"path": "sample.txt", "sha256": digest(b"original")}],
                    }
                ),
                encoding="utf-8",
            )
            result = verify(archive, manifest, normalized)
            self.assertFalse(result["ok"])
            self.assertEqual(len(result["unauthorized_hash_mismatches"]), 1)

    def test_rejects_path_traversal_in_patch_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest, normalized, patch_manifest, _ = self._make_fixture(
                Path(tmp), patched=True
            )
            payload = json.loads(patch_manifest.read_text(encoding="utf-8"))
            payload["patches"][0]["diff_path"] = "../outside.diff"
            patch_manifest.write_text(json.dumps(payload), encoding="utf-8")
            result = verify(archive, manifest, normalized)
            self.assertFalse(result["ok"])
            self.assertTrue(
                any("unsafe relative path" in error for error in result["patch_manifest_errors"])
            )

    def test_rejects_invalid_patch_manifest_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest, normalized, patch_manifest, _ = self._make_fixture(
                Path(tmp), patched=True
            )
            patch_manifest.write_text("{not-json", encoding="utf-8")
            result = verify(archive, manifest, normalized)
            self.assertFalse(result["ok"])
            self.assertEqual(result["patch_manifest_status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
