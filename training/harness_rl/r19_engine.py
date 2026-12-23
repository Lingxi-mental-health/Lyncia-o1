"""Build an isolated pinned Relax provider; never modify the shared installation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Any, cast

from harness_rl.r19_recovery import file_hash as file_sha256
from harness_rl.util.atomic_io import atomic_write_json

PATCH = Path(__file__).resolve().parents[1] / "patches/relax/r19-difficulty.patch"
_SPEC = json.loads(PATCH.with_suffix(".json").read_text())
ENGINE_PATCH = PATCH.with_name("0001-counsel-o1-engine.patch")
BASE_SHA = _SPEC["base_sha"]
PREIMAGES = _SPEC["preimages"]
CONTRACT = "r19-isolated-relax-difficulty-v3"


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, timeout=120)


def _files(root: Path) -> dict[str, str]:
    names = _git(root, "ls-files", "-z").strip("\0").split("\0")
    if not names or not names[0]:
        raise ValueError("empty provider checkout")
    result = {}
    for name in names:
        path = root / name
        if path.is_symlink():
            continue
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError("provider inventory requires regular in-root files: " + name)
        result[name] = file_sha256(path)
    return result


def _links(root: Path) -> dict[str, str]:
    links = {}
    for name in _git(root, "ls-files", "-z").strip("\0").split("\0"):
        path = root / name
        if path.is_symlink():
            target = path.resolve()
            if not target.is_relative_to(root) or not target.exists():
                raise ValueError("tracked provider link escapes checkout or is missing")
            links[name] = os.readlink(path)
    return links


def prepare_provider(source: Path, output: Path) -> Path:
    """Clone committed source into a new directory and retain a reviewable patch receipt."""
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("provider must be outside the shared checkout")
    if output.exists():
        receipt = output / "r19-provider.json"
        verify_provider(receipt)
        return receipt
    if _git(source, "rev-parse", "HEAD").strip() != BASE_SHA:
        raise ValueError("shared Relax revision differs from reviewed base")
    subprocess.run(
        ["git", "clone", "--no-hardlinks", "--no-checkout", str(source), str(output)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    _git(output, "checkout", "--detach", BASE_SHA)
    _git(output, "apply", "--index", str(ENGINE_PATCH))
    for name, digest in PREIMAGES.items():
        if file_sha256(output / name) != digest:
            raise ValueError("committed provider preimage differs: " + name)
    _git(output, "apply", "--check", str(PATCH))
    _git(output, "apply", "--index", str(PATCH))
    if _git(output, "write-tree").strip() != _SPEC["patched_tree"]:
        raise ValueError("patched Relax tree differs from release")
    files = _files(output)
    receipt = output / "r19-provider.json"
    atomic_write_json(
        receipt,
        dict(
            contract=CONTRACT,
            root=".",
            base_sha=BASE_SHA,
            engine_patch_sha256=file_sha256(ENGINE_PATCH),
            patch_sha256=file_sha256(PATCH),
            files=files,
            links=_links(output),
        ),
    )
    verify_provider(receipt)
    return receipt


def verify_provider(receipt: Path) -> dict[str, Any]:
    """Check full tracked inventory and reject unbound executable files."""
    receipt = receipt.resolve()
    row = json.loads(receipt.read_text())
    root = receipt.resolve().parent
    if (
        row.get("contract") != CONTRACT
        or row.get("root") != "."
        or row.get("base_sha") != BASE_SHA
        or row.get("engine_patch_sha256") != file_sha256(ENGINE_PATCH)
        or _git(root, "diff-index", "--cached", "--name-only", _SPEC["patched_tree"])
        or _git(root, "diff", "--no-ext-diff", "--name-only")
        or row.get("patch_sha256") != file_sha256(PATCH)
        or _git(root, "rev-parse", "HEAD").strip() != BASE_SHA
        or row.get("files") != _files(root)
        or row.get("links") != _links(root)
    ):
        raise ValueError("isolated Relax provider identity changed")
    for path in root.rglob("*"):
        if ".git" in path.relative_to(root).parts:
            continue
        if path.is_symlink():
            if str(path.relative_to(root)) not in row["links"]:
                raise ValueError("unbound symlink in isolated provider")
            continue
        if "__pycache__" in path.parts:
            continue
        if path.is_file() and path != receipt and str(path.relative_to(root)) not in row["files"]:
            raise ValueError("unbound file in isolated provider: " + str(path.relative_to(root)))
    return cast(dict[str, Any], row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            {"receipt": str(prepare_provider(args.source, args.output)), "gpu_verified": False}
        )
    )


if __name__ == "__main__":
    main()
