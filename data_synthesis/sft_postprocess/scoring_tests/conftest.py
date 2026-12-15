"""Run adapter tests in a dedicated process against the unmodified native checkout."""
import os
from pathlib import Path
import sys

import pytest

WORKSPACE = Path(__file__).resolve().parents[3]
NATIVE = Path(os.environ['SFT_NATIVE_ROOT']).resolve(strict=True)
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(NATIVE), str(NATIVE / 'tests')]


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    monkeypatch.setattr(os, 'environ', os.environ.copy())


def deny_network(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("scoring regression must not call external services")

sys.addaudithook(deny_network)
