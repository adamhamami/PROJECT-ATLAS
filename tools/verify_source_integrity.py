"""Verify the immutable Hybrid RAG upstream snapshot and declared local patches.

The uploaded ZIP and source_manifest.json remain the immutable upstream baseline.
Local modifications are accepted only when they are explicitly declared in
reports/authorized_source_patches.json and both the patch artifact and patched
file match their recorded SHA-256 hashes.

This verifier is read-only with respect to project source assets. It only writes
when --json-out is explicitly supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "inputs" / "RAG-Full-Source.zip"
DEFAULT_MANIFEST = ROOT / "reports" / "source_manifest.json"
DEFAULT_NORMALIZED = ROOT / "vendor" / "hybrid_rag_source_normalized"
DEFAULT_PATCH_MANIFEST = ROOT / "reports" / "authorized_source_patches.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative_path(raw: str) -> str:
    """Normalize a project-relative path and reject absolute/traversal paths."""
    normalized = str(raw).replace("\\", "/")
    path = PurePosixPath(normalized)
    if not normalized or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe relative path: {raw!r}")
    if path.parts and ":" in path.parts[0]:
        raise ValueError(f"drive-qualified path is not allowed: {raw!r}")
    return path.as_posix()


def _load_patch_manifest(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    if not path.is_file():
        return None, []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return None, [f"cannot_read_patch_manifest: {type(error).__name__}: {error}"]
    if not isinstance(payload, dict):
        return None, ["patch_manifest_root_must_be_object"]
    if payload.get("schema_version") != 1:
        return None, ["unsupported_patch_manifest_schema_version"]
    if not isinstance(payload.get("patches"), list):
        return None, ["patch_manifest_patches_must_be_list"]
    return payload, []


def verify(
    archive: Path = DEFAULT_ARCHIVE,
    manifest_path: Path = DEFAULT_MANIFEST,
    normalized_root: Path = DEFAULT_NORMALIZED,
    patch_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Verify upstream archive, upstream manifest, normalized tree and patches.

    `patch_manifest_path` defaults to `authorized_source_patches.json` next to
    `manifest_path`. A mismatch from the upstream baseline is accepted only if
    the patch manifest binds (1) the upstream base hash, (2) the patch diff hash,
    and (3) the current patched file hash.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_archive_hash = str(manifest["source_archive_sha256"])
    actual_archive_hash = sha256_file(archive)
    archive_hash_ok = actual_archive_hash == expected_archive_hash

    if patch_manifest_path is None:
        patch_manifest_path = manifest_path.parent / "authorized_source_patches.json"
    patch_manifest, patch_manifest_errors = _load_patch_manifest(patch_manifest_path)

    # Normalize manifest entries and build the immutable baseline map.
    baseline: dict[str, dict[str, Any]] = {}
    directory_paths: set[str] = set()
    manifest_errors: list[str] = []
    for item in manifest.get("files", []):
        raw_path = str(item.get("path", ""))
        is_directory = raw_path.replace("\\", "/").endswith("/")
        try:
            relative = _safe_relative_path(raw_path.rstrip("/\\"))
        except ValueError as error:
            manifest_errors.append(str(error))
            continue
        if relative in baseline or relative in directory_paths:
            manifest_errors.append(f"duplicate_manifest_path: {relative}")
            continue
        if is_directory:
            directory_paths.add(relative)
        else:
            baseline[relative] = item

    # Verify the original archive's ZIP structure and the source manifest's
    # per-file hashes against the actual archive members, not just the mirror.
    zip_error: str | None = None
    archive_member_hashes: dict[str, str] = {}
    archive_missing: list[str] = []
    archive_member_mismatches: list[dict[str, str]] = []
    try:
        with zipfile.ZipFile(archive) as bundle:
            zip_error = bundle.testzip()
            members: dict[str, str] = {}
            for info in bundle.infolist():
                if info.is_dir():
                    continue
                try:
                    member_path = _safe_relative_path(info.filename)
                except ValueError as error:
                    manifest_errors.append(f"unsafe_zip_member: {error}")
                    continue
                if member_path in members:
                    manifest_errors.append(f"duplicate_zip_member: {member_path}")
                    continue
                members[member_path] = info.filename

            for relative, item in baseline.items():
                member_name = members.get(relative)
                if member_name is None:
                    archive_missing.append(relative)
                    continue
                member_hash = hashlib.sha256(bundle.read(member_name)).hexdigest()
                archive_member_hashes[relative] = member_hash
                expected_hash = str(item.get("sha256", ""))
                if member_hash != expected_hash:
                    archive_member_mismatches.append(
                        {"path": relative, "expected": expected_hash, "actual": member_hash}
                    )
    except (OSError, zipfile.BadZipFile) as error:
        zip_error = repr(error)

    # Validate the patch declarations. The manifest itself is an auditable
    # declaration, not a digital signature; keep it under version control.
    patch_errors = list(patch_manifest_errors)
    authorized_by_path: dict[str, dict[str, Any]] = {}
    if patch_manifest is not None:
        if patch_manifest.get("source_archive_sha256") != expected_archive_hash:
            patch_errors.append("patch_manifest_source_archive_hash_mismatch")
        for patch in patch_manifest["patches"]:
            if not isinstance(patch, dict):
                patch_errors.append("patch_entry_must_be_object")
                continue
            try:
                relative = _safe_relative_path(str(patch.get("path", "")))
                diff_relative = _safe_relative_path(str(patch.get("diff_path", "")))
            except ValueError as error:
                patch_errors.append(str(error))
                continue
            if relative not in baseline:
                patch_errors.append(f"patch_path_not_in_upstream_manifest: {relative}")
                continue
            if relative in authorized_by_path:
                patch_errors.append(f"duplicate_patch_declaration: {relative}")
                continue

            expected_base = str(baseline[relative].get("sha256", ""))
            declared_base = str(patch.get("base_sha256", ""))
            if declared_base != expected_base:
                patch_errors.append(f"patch_base_hash_does_not_match_upstream_manifest: {relative}")
            if archive_member_hashes.get(relative) != expected_base:
                patch_errors.append(f"patch_base_hash_does_not_match_archive_member: {relative}")

            patch_root = patch_manifest_path.parent.resolve()
            diff_path = (patch_root / Path(*PurePosixPath(diff_relative).parts)).resolve()
            if not diff_path.is_relative_to(patch_root):
                patch_errors.append(f"patch_diff_escapes_manifest_directory: {diff_relative}")
                actual_diff_hash = None
            elif not diff_path.is_file():
                patch_errors.append(f"patch_diff_missing: {diff_relative}")
                actual_diff_hash = None
            else:
                actual_diff_hash = sha256_file(diff_path)
            declared_diff = str(patch.get("diff_sha256", ""))
            if actual_diff_hash != declared_diff:
                patch_errors.append(f"patch_diff_hash_mismatch: {diff_relative}")

            candidate = normalized_root / Path(*PurePosixPath(relative).parts)
            actual_patched_hash = sha256_file(candidate) if candidate.is_file() else None
            declared_patched = str(patch.get("patched_sha256", ""))
            if actual_patched_hash != declared_patched:
                patch_errors.append(f"patched_file_hash_mismatch: {relative}")

            authorized_by_path[relative] = {
                "patch_id": patch.get("patch_id"),
                "path": relative,
                "base_sha256": declared_base,
                "patched_sha256_expected": declared_patched,
                "patched_sha256_actual": actual_patched_hash,
                "diff_path": diff_relative,
                "diff_sha256_expected": declared_diff,
                "diff_sha256_actual": actual_diff_hash,
                "status": "AUTHORIZED_APPLIED"
                if (
                    declared_base == expected_base
                    and archive_member_hashes.get(relative) == expected_base
                    and actual_diff_hash == declared_diff
                    and actual_patched_hash == declared_patched
                )
                else "INVALID",
            }

    missing: list[str] = []
    hash_mismatches: list[dict[str, str]] = []
    authorized_mismatches: list[dict[str, str]] = []
    unauthorized_mismatches: list[dict[str, str]] = []
    checked_files = 0
    checked_directories = 0

    for relative in sorted(directory_paths):
        candidate = normalized_root / Path(*PurePosixPath(relative).parts)
        if candidate.is_dir():
            checked_directories += 1
        else:
            missing.append(relative + "/")

    for relative, item in baseline.items():
        candidate = normalized_root / Path(*PurePosixPath(relative).parts)
        if not candidate.is_file():
            missing.append(relative)
            continue
        checked_files += 1
        actual = sha256_file(candidate)
        expected = str(item.get("sha256", ""))
        if actual != expected:
            mismatch = {"path": relative, "expected": expected, "actual": actual}
            hash_mismatches.append(mismatch)
            patch_status = authorized_by_path.get(relative, {}).get("status")
            if patch_status == "AUTHORIZED_APPLIED":
                authorized_mismatches.append(mismatch)
            else:
                unauthorized_mismatches.append(mismatch)

    # A declaration must correspond to an actual, differing file. This stops a
    # stale patch manifest from silently surviving after the patch is reverted.
    unapplied_patches = [
        path
        for path in authorized_by_path
        if path not in {entry["path"] for entry in authorized_mismatches}
    ]
    if unapplied_patches:
        patch_errors.extend(f"declared_patch_not_applied: {path}" for path in unapplied_patches)

    patches_ok = (
        patch_manifest is None and not patch_manifest_errors and not authorized_by_path
    ) or (
        patch_manifest is not None
        and not patch_errors
        and len(authorized_mismatches) == len(authorized_by_path)
    )
    archive_integrity_ok = (
        archive_hash_ok
        and zip_error is None
        and not archive_missing
        and not archive_member_mismatches
        and not manifest_errors
    )
    overall_ok = archive_integrity_ok and not missing and not unauthorized_mismatches and patches_ok

    return {
        "archive": str(archive),
        "manifest": str(manifest_path),
        "normalized_root": str(normalized_root),
        "patch_manifest": str(patch_manifest_path),
        "archive_sha256_expected": expected_archive_hash,
        "archive_sha256_actual": actual_archive_hash,
        "archive_hash_ok": archive_hash_ok,
        "zip_test_error": zip_error,
        "manifest_entries": len(manifest.get("files", [])),
        "checked_files": checked_files,
        "checked_directories": checked_directories,
        "missing_files": missing,
        "hash_mismatches": hash_mismatches,
        "authorized_hash_mismatches": authorized_mismatches,
        "unauthorized_hash_mismatches": unauthorized_mismatches,
        "archive_missing_members": archive_missing,
        "archive_member_mismatches": archive_member_mismatches,
        "manifest_errors": manifest_errors,
        "upstream_archive_integrity": "PASS" if archive_integrity_ok else "FAIL",
        "normalized_mirror_status": (
            "EXACT_UPSTREAM_MIRROR"
            if not hash_mismatches and not missing
            else "UPSTREAM_PLUS_AUTHORIZED_PATCHES"
            if patches_ok and not unauthorized_mismatches and not missing
            else "DIVERGED_OR_INCOMPLETE"
        ),
        "authorized_patches": list(authorized_by_path.values()),
        "patch_manifest_status": (
            "NOT_PRESENT"
            if patch_manifest is None and not patch_manifest_errors
            else "PASS"
            if patches_ok
            else "FAIL"
        ),
        "patch_manifest_errors": patch_errors,
        "ok": overall_ok,
        "read_only": True,
        "limitations": [
            "SHA-256 checks provide integrity, not signer identity or non-repudiation.",
            (
                "An authorized patch is bound to its declared base hash, diff hash, and "
                "patched-file hash; review and version-control protection of the patch "
                "manifest remain required."
            ),
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--normalized-root", type=Path, default=DEFAULT_NORMALIZED)
    parser.add_argument("--patch-manifest", type=Path, default=None)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    result = verify(args.archive, args.manifest, args.normalized_root, args.patch_manifest)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
