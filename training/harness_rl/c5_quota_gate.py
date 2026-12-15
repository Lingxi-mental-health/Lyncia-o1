"""Eight-node fail-closed quota preflight for the isolated C5 extension."""

import json
import os
import socket
import time
import subprocess
import multiprocessing
from pathlib import Path
from harness_rl.c6_revalidate import verify_manifest
from harness_rl.c6_revalidate_launch import load_launcher as load_launcher, quota_directory
from harness_rl.util.v6_quota import RollingQuota


def contend(path):
    q = RollingQuota(path, 17, 1000, clock=lambda: 100.0)
    return sum(q.try_acquire(10) == 0 for _ in range(30))


def check_nodes(output, rank):
    OUT = Path(output)
    verify_manifest(OUT)
    host = socket.gethostname()
    assert (
        subprocess.check_output(["stat", "-f", "-c", "%T", "/dev/shm"], text=True).strip()
        == "tmpfs"
    ), "/dev/shm must be tmpfs"
    root = Path(quota_directory(OUT)) / "node_preflight"
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"marker_{rank}").open("x") as f:
        f.write(host)
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        counts = pool.map(contend, [str(root / "quota.json")] * 4)
    data = json.loads((root / "quota.json").read_text())
    assert sum(counts) == 17 and len(data["events"]) == 17
    assert sum(e[1] for e in data["events"]) == 170
    reports = OUT / "node_preflight"
    reports.mkdir(exist_ok=True)

    def publish(phase, data):
        p = reports / f"{phase}_{rank}.json"
        with p.with_suffix(".tmp").open("x") as f:
            json.dump(data, f)
        os.rename(p.with_suffix(".tmp"), p)

    def gather(phase):
        end = time.monotonic() + 1200
        while time.monotonic() < end:
            paths = [reports / f"{phase}_{i}.json" for i in range(8)]
            if all(p.exists() for p in paths):
                return [json.loads(p.read_text()) for p in paths]
            time.sleep(2)
        raise TimeoutError("Not all eight nodes passed " + phase)

    publish(
        "ready",
        dict(rank=rank, host=host, filesystem="tmpfs", accepted=sum(counts), quota=str(root)),
    )
    allready = gather("ready")
    assert len({r["host"] for r in allready}) == 8, "host allocation not unique"
    visible = sorted(p.name for p in root.glob("marker_*"))
    assert visible == [f"marker_{rank}"], ("cross-node marker visible", visible)
    publish("passed", dict(rank=rank, host=host, visible_markers=visible, passed=True))
    passed = gather("passed")
    assert all(r["passed"] for r in passed)
    verify_manifest(OUT)
    print("QUOTA_PREFLIGHT_ALL_8_PASSED: C5 extension may start", flush=True)
