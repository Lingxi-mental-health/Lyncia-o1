"""Build an isolated pinned Relax provider; never modify the shared installation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from harness_rl.c7_manifest import file_sha256
from harness_rl.util.atomic_io import atomic_write_json

BASE_SHA = "6d9ecdf0f44fd2214500f993c3f4de4b608c6bdb"
PATCH = Path(__file__).resolve().parents[1] / "patches/relax/c7-drain-admitted.patch"
PREIMAGES = {
    "relax/agentic/rollout.py": "9d2e7f182807679778310d76bf19765e1cf5e114d16dbb1c322dd47698d7741c",
    "relax/utils/arguments.py": "6be48f4a0d84e9aa03ecb43139a4c7587f46014e97ef5a6d029dd9dd19383b65",
    "relax/distributed/ray/rollout.py": "5895c4adb4e3908a9f6d6e8a5b1b79ce4e02af7a37784a58e3464ef7d0aa3e37",
}
CONTRACT = "c7-isolated-relax-drain-v1"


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
        raise FileExistsError("provider exists; reconcile rather than rebuilding")
    if _git(source, "rev-parse", "HEAD").strip() != BASE_SHA:
        raise ValueError("shared Relax revision differs from reviewed base")
    for name, digest in PREIMAGES.items():
        if file_sha256(source / name) != digest:
            raise ValueError("shared Relax preimage changed: " + name)
    subprocess.run(
        ["git", "clone", "--no-hardlinks", "--no-checkout", str(source), str(output)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    _git(output, "checkout", "--detach", BASE_SHA)
    for name, digest in PREIMAGES.items():
        if file_sha256(output / name) != digest:
            raise ValueError("committed provider preimage differs: " + name)
    _git(output, "apply", "--check", str(PATCH))
    _git(output, "apply", str(PATCH))
    files = _files(output)
    receipt = output / "c7-provider.json"
    atomic_write_json(
        receipt,
        dict(
            contract=CONTRACT,
            root=str(output),
            base_sha=BASE_SHA,
            patch_sha256=file_sha256(PATCH),
            files=files,
            links=_links(output),
        ),
    )
    verify_provider(receipt)
    return receipt


def verify_provider(receipt: Path) -> dict[str, Any]:
    """Check full tracked inventory and reject unbound executable files."""
    row = json.loads(receipt.read_text())
    root = receipt.resolve().parent
    if (
        row.get("contract") != CONTRACT
        or row.get("root") != str(root)
        or row.get("base_sha") != BASE_SHA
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
    return row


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
