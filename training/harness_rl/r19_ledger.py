"""Write-ahead dirty set for request ledgers; JSON remains the source of truth."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import stat
import time
from typing import Callable, Iterator

DIRECTORY = ".request-checks-v1"
LOCK_TIMEOUT_SECONDS = 10.0


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def index_directory(root: Path, *, create: bool = False) -> Path | None:
    """Return a private, versioned directory without following a symlink."""
    path = root / DIRECTORY
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
        _sync(root)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("R19 request check directory must be private and not a symlink")
    return path


@contextmanager
def _locked_marker(path: Path, *, create: bool) -> Iterator[int | None]:
    """Reopen after unlink/recreate: a lock on an orphan inode protects nothing."""
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if create else 0), 0o600)
        except FileNotFoundError:
            if create:
                raise
            yield None
            return
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                raise ValueError("R19 request check marker must be a private regular file")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(0.01)
                continue
            try:
                current = path.lstat()
            except FileNotFoundError:
                continue
            if (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino):
                continue
            yield fd
            return
        finally:
            os.close(fd)
    raise RuntimeError("R19 request check lock timed out; reconcile before continuing")


def _name(name: str) -> str:
    if re.fullmatch(r"[0-9a-f]{64}\.json", name) is None:
        raise ValueError("invalid R19 request check identity")
    return name


@contextmanager
def pending_write(root: Path, name: str) -> Iterator[None]:
    """Durably register BEFORE JSON publication; callers retain their request lock."""
    directory = index_directory(root)
    if directory is None:
        raise RuntimeError("R19 request check directory disappeared")
    with _locked_marker(directory / _name(name), create=True) as fd:
        assert fd is not None
        os.fsync(fd)
        _sync(directory)
        yield


def check_pending(root: Path, check: Callable[[Path], bool]) -> int:
    """Recheck dirty records; retire only settled states under the publisher's lock."""
    directory = index_directory(root)
    if directory is None:
        raise RuntimeError("R19 request check directory disappeared")
    checked = 0
    # Materialize the boundary snapshot; later writes belong to the next fence.
    for marker in list(directory.iterdir()):
        name = _name(marker.name)
        with _locked_marker(marker, create=False) as fd:
            if fd is None:
                continue
            settled = check(root / name)
            checked += 1
            if settled:
                marker.unlink()
                _sync(directory)
    return checked
