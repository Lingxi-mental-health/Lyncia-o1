"""Verify a deployment's revision and complete declared runtime source tree."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from fastapi import HTTPException

from harness_rl.util.atomic_io import contained_path

_SOURCE_DIRS = ("harness_rl", "prompts", "rubrics")
_EXTRA_ASSETS = ("artifacts/atomic_skill_map.json", "artifacts/atomic_id2desc.json")


def deployment_files(root: Path) -> list[Path]:
    """Include every source/asset extension while excluding interpreter caches."""
    files = []
    for name in _SOURCE_DIRS:
        if (root / name).is_symlink():
            raise HTTPException(503, "Deployment source must not contain symlinks")
        for path in (root / name).rglob("*"):
            if (
                "__pycache__" in path.parts
                or path.suffix in (".pyc", ".pyo")
                or path.name == ".DS_Store"
            ):
                continue
            if path.is_symlink():
                raise HTTPException(503, "Deployment source must not contain symlinks")
            if path.is_file():
                files.append(path)
    for name in _EXTRA_ASSETS:
        path = root / name
        if path.is_symlink():
            raise HTTPException(503, "Deployment source must not contain symlinks")
        if path.is_file():
            files.append(path)
    return sorted(files)


def source_digest(root: Path) -> str:
    """Digest current bytes without a stale process-wide identity cache."""
    digest = hashlib.sha256()
    try:
        for path in deployment_files(root):
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_bytes() + b"\0")
    except OSError as exc:
        raise HTTPException(503, "Deployment source is unavailable") from exc
    return digest.hexdigest()


def _manifest_revision(root: Path, manifest_path: str) -> str:
    """Verify a build-generated manifest for installations without Git metadata."""
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        revision = manifest["source_revision"]
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Invalid revision")
        files = manifest["files"]
        expected = {path.relative_to(root).as_posix() for path in deployment_files(root)}
        if not isinstance(files, dict) or not files or set(files) != expected:
            raise ValueError("Incomplete manifest")
        for relative, checksum in files.items():
            path = contained_path(root, relative)
            if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError("Manifest hash mismatch")
        return revision
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise HTTPException(503, "Frozen deployment manifest is invalid") from exc


def verified_revision(root: Path) -> str:
    """Bind revision to a clean Git deployment or verified packaged manifest.

    The external build manifest is a trusted operator/build input, not an
    authenticity signature. Its per-file hashes bind the declared revision to
    the delivered bytes. No manifest is generated from a dirty live server.
    """
    manifest = os.environ.get("HARNESS_PRODUCT_MANIFEST", "")
    if manifest:
        return _manifest_revision(root, manifest)
    try:

        def git(*arguments: str) -> str:
            return subprocess.run(
                ["git", "-C", str(root), *arguments],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,
                text=True,
            ).stdout.strip()

        if Path(git("rev-parse", "--show-toplevel")).resolve() != root.resolve():
            raise ValueError("Not a standalone source checkout")
        revision = git("rev-parse", "HEAD")
        status = git(
            "status", "--porcelain", "--untracked-files=all", "--", *_SOURCE_DIRS, *_EXTRA_ASSETS
        )
        if status:
            raise ValueError("Deployment source differs from the configured revision")
        tracked = set(git("ls-files", "-z", "--", *_SOURCE_DIRS, *_EXTRA_ASSETS).split("\0"))
        actual = {path.relative_to(root).as_posix() for path in deployment_files(root)}
        if not actual or not actual.issubset(tracked):
            raise ValueError("Deployment contains unversioned source assets")
        return revision
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise HTTPException(
            503, "A clean source checkout or frozen build manifest is required"
        ) from exc
