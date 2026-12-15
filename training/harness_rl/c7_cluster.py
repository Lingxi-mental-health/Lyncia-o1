"""Eight-node engineering bootstrap with bounded lifetime and isolated accounting."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from typing import Any, Mapping, Sequence

from harness_rl.c7_runtime import _locked
from harness_rl.util.atomic_io import atomic_write_json

RANK_KEYS = "PADDLE_TRAINER_ID RANK NODE_RANK EDL_POD_RANK VC_TASK_INDEX PET_NODE_RANK OMPI_COMM_WORLD_RANK SLURM_NODEID".split()
WORLD_KEYS = "PADDLE_TRAINERS_NUM WORLD_SIZE NNODES PET_NNODES VC_WORKER_NUM SLURM_NNODES".split()


def topology(env: Mapping[str, str]) -> tuple[int, str]:
    ranks = {int(env[k]) for k in RANK_KEYS if env.get(k)}
    worlds = {int(env[k]) for k in WORLD_KEYS if env.get(k)}
    if len(ranks) != 1 or worlds != {8} or env.get("ROLE"):
        raise ValueError("C7 requires unambiguous eight-node platform rank metadata")
    rank = ranks.pop()
    if not 0 <= rank < 8:
        raise ValueError("C7 node rank must be 0..7")
    return rank, "train-head" if rank == 0 else "train-worker" if rank < 6 else "patient"


def allocate_tokens(total: int, rank: int) -> int:
    if type(total) is not int or total < 6 or type(rank) is not int or not 0 <= rank < 6:
        raise ValueError("budget allocation requires six training hosts and positive tokens")
    return total // 6 + int(rank < total % 6)


def validate_members(members: Sequence[Mapping[str, Any]], source: str) -> None:
    if (
        len(members) != 8
        or {m["rank"] for m in members} != set(range(8))
        or len({m["host"] for m in members}) != 8
        or any(m["source"] != source for m in members)
    ):
        raise ValueError("C7 requires eight distinct hosts with identical verified source")


def rendezvous(root: Path, rank: int, source: str, *, timeout: float = 600) -> list[dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{rank}.claim").open("x") as stream:
        stream.write(socket.gethostname())
    atomic_write_json(
        root / f"{rank}.json", dict(rank=rank, host=socket.gethostname(), source=source)
    )
    deadline = time.monotonic() + timeout
    while not all((root / f"{i}.json").exists() for i in range(8)):
        if time.monotonic() >= deadline:
            raise TimeoutError("eight-node rendezvous timed out; do not reuse this run")
        time.sleep(1)
    members = [json.loads((root / f"{i}.json").read_text()) for i in range(8)]
    validate_members(members, source)
    # Exercise the same filesystem/atomic-replace/lock primitive as group admission.
    for _ in range(10):
        with _locked(root, "lock-probe") as path:
            state = json.loads(path.read_text()) if path.exists() else {"count": 0}
            atomic_write_json(path, {"count": state["count"] + 1})
    (root / f"{rank}.probe-done").touch(exist_ok=False)
    while not all((root / f"{i}.probe-done").exists() for i in range(8)):
        if time.monotonic() >= deadline:
            raise TimeoutError("eight-node filesystem probe timed out")
        time.sleep(1)
    if json.loads((root / "lock-probe.json").read_text())["count"] != 80:
        raise ValueError("shared filesystem did not preserve cross-node lock updates")
    return members


def supervise(
    command: list[str], env: Mapping[str, str], output: Path, rank: int, max_seconds: int
) -> int:
    """Stop this job's process group on head completion, peer failure, or deadline."""
    deadline = time.monotonic() + max_seconds
    process = subprocess.Popen(command, env=dict(env), start_new_session=True)
    result = output / "cluster_result.json"
    code = 1
    try:
        while True:
            # Publication and failure reconciliation share one cross-node lock.
            with _locked(output, "cluster-state"):
                own = process.poll()
                if own is not None:
                    if rank != 0 and own == 0 and not result.exists():
                        own = 1
                    atomic_write_json(
                        output / f"node-{rank}-exit.json", {"rank": rank, "exit_code": own}
                    )
                failed = [
                    json.loads(p.read_text())
                    for p in output.glob("node-*-exit.json")
                    if json.loads(p.read_text())["exit_code"] != 0
                ]
                if failed:
                    code = own if own not in (None, 0) else 1
                    atomic_write_json(result, {"exit_code": code, "kind": "node_failure"})
                    break
                if result.exists():
                    code = json.loads(result.read_text())["exit_code"]
                    break
                judge_stop = output / "judge_control/stop.json"
                if judge_stop.exists():
                    code = 86
                    atomic_write_json(result, {"exit_code": code, "kind": "judge_circuit"})
                    break
                if own is not None:
                    code = own
                    if rank == 0:
                        atomic_write_json(result, {"exit_code": code, "kind": "head_exit"})
                    break
                if time.monotonic() >= deadline:
                    code = 124
                    atomic_write_json(
                        output / f"node-{rank}-exit.json", {"rank": rank, "exit_code": code}
                    )
                    atomic_write_json(result, {"exit_code": code, "kind": "deadline"})
                    break
            time.sleep(2)
    finally:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=10)
    return code
