"""Read native checkpoint objects only from a trusted local run."""

import hashlib
import os
from pathlib import Path
import stat


def verified_bytes(path: Path, files: dict[str, str], step: int) -> bytes:
    """Require a producer digest provided separately from the checkpoint tree."""
    kind = {"common.pt": "COMMON", ".metadata": "METADATA"}[path.name]
    key = f"R19_TRUSTED_{kind}_SHA256_{step}"
    expected = os.environ.get(key)
    if not expected or files.get(path.name) != expected:
        raise ValueError(f"missing or mismatched trusted digest: {key}")
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError("expected a direct absolute checkpoint path")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError("expected an owner-controlled local checkpoint file")
        payload = stream.read()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("checkpoint bytes differ from trusted digest")
    return payload
