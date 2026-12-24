import hashlib

import pytest

from harness_rl.c7_patient import replica_commands
from harness_rl.util.checkpoint_input import verified_bytes


def commands(host):
    return replica_commands(["--tp", "1", "--dp", "8", "--host", host, "--port", "30001"])


@pytest.mark.parametrize(
    "host", ["0.0.0.0", "::", "8.8.8.8", "172.32.0.1", "localhost", "169.254.1.1"]
)
def test_reject_non_private_bind(host):
    with pytest.raises(ValueError):
        commands(host)


@pytest.mark.parametrize("host", ["127.0.0.1", "10.1.1.1", "172.31.0.2", "192.168.0.3"])
def test_replica_hosts(host):
    replicas = commands(host)
    assert len(replicas) == 8
    assert all(cmd[cmd.index("--host") + 1] == host for cmd in replicas)


@pytest.mark.parametrize("name,kind", [("common.pt", "COMMON"), (".metadata", "METADATA")])
def test_checkpoint_trust(tmp_path, monkeypatch, name, kind):
    path = tmp_path.resolve() / name
    path.write_bytes(b"fixture")
    path.chmod(0o600)
    files = {name: hashlib.sha256(b"fixture").hexdigest()}
    key = f"R19_TRUSTED_{kind}_SHA256_3"
    monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError):
        verified_bytes(path, files, 3)
    monkeypatch.setenv(key, files[name])
    assert verified_bytes(path, files, 3) == b"fixture"
    with pytest.raises(ValueError):
        verified_bytes(path, {}, 3)
    path.chmod(0o666)
    with pytest.raises(ValueError):
        verified_bytes(path, files, 3)
    path.write_bytes(b"changed")
    path.chmod(0o600)
    with pytest.raises(ValueError):
        verified_bytes(path, files, 3)
    link = tmp_path.resolve() / "link"
    link.symlink_to(tmp_path.resolve())
    with pytest.raises(ValueError):
        verified_bytes(link / name, files, 3)
