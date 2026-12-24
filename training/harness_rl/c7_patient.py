"""C7 patient replicas using supported SGLang GPU and port configuration only."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit

from harness_rl.util.private_host import private_host

REPLICAS = 8
HTTP_PORT = 30001
NCCL_PORT = 31001


def replica_commands(arguments: list[str]) -> list[list[str]]:
    """Split the approved TP1/DP8 recipe into eight explicit TP1/DP1 replicas."""
    managed = {"--tp", "--dp", "--host", "--port"}
    forbidden = {
        "--tensor-parallel-size",
        "--data-parallel-size",
        "--tp-size",
        "--dp-size",
        "--nccl-port",
        "--base-gpu-id",
        "--gpu-id-step",
        "--nnodes",
        "--node-rank",
        "--dist-init-addr",
        "--enable-dp-attention",
        "--enable-dp-lm-head",
        "--pp",
        "--pp-size",
        "--pipeline-parallel-size",
    }
    keys = [arg.split("=", 1)[0] for arg in arguments if arg.startswith("--")]
    if forbidden.intersection(keys) or any(keys.count(key) != 1 for key in managed):
        raise ValueError("conflicting patient topology or port options")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--dp", type=int, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    known, extra = parser.parse_known_args(arguments)
    if (known.tp, known.dp, known.port) != (1, REPLICAS, HTTP_PORT):
        raise ValueError("C7 patient recipe requires TP1/DP8 on port 30001")
    private_host(known.host)
    return [
        [
            sys.executable,
            "-m",
            "sglang.launch_server",
            *extra,
            "--tp",
            "1",
            "--dp",
            "1",
            "--host",
            known.host,
            "--port",
            str(HTTP_PORT + gpu),
            "--nccl-port",
            str(NCCL_PORT + gpu),
            "--base-gpu-id",
            str(gpu),
        ]
        for gpu in range(REPLICAS)
    ]


def expand_endpoints(csv: str) -> str:
    """Expand each discovered patient host into all eight health-checked endpoints."""
    endpoints = []
    for value in csv.split(","):
        url = urlsplit(value)
        if (
            url.scheme != "http"
            or not url.hostname
            or url.port != HTTP_PORT
            or url.path != "/v1"
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("invalid C7 patient endpoint")
        host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
        endpoints.extend(f"http://{host}:{HTTP_PORT + gpu}/v1" for gpu in range(REPLICAS))
    if len(endpoints) != len(set(endpoints)):
        raise ValueError("duplicate C7 patient hosts")
    return ",".join(endpoints)


def check_ports(ports: list[int], ephemeral: tuple[int, int], host: str = "127.0.0.1") -> None:
    """Check the actual host range and occupied listeners before starting any GPU work."""
    low, high = ephemeral
    if not 0 < low <= high <= 65535:
        raise ValueError("invalid Linux ephemeral port range")
    if len(ports) != len(set(ports)) or any(not 1024 <= port <= 65535 for port in ports):
        raise ValueError("patient ports must be distinct and unprivileged")
    if any(low <= port <= high for port in ports):
        raise ValueError("patient port overlaps the Linux ephemeral range")
    with ExitStack() as stack:
        for port in ports:
            sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            sock.bind((private_host(host), port))


def _signal_group(process: subprocess.Popen, signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def _stop_replicas(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        _signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + 5
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    # A service parent can exit before its scheduler; kill its owned group as well.
    for process in processes:
        _signal_group(process, signal.SIGKILL)
        process.wait(timeout=5)


def supervise_replicas(commands: list[list[str]], log_dir: Path) -> int:
    """Fail the node on any exit; terminate all owned groups on error or cancellation."""
    processes: list[subprocess.Popen] = []
    stopped = 0

    def stop(signum: int, _frame: object) -> None:
        nonlocal stopped
        stopped = signum

    log_dir.mkdir(parents=True, exist_ok=True)
    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with ExitStack() as stack:
            try:
                for gpu, command in enumerate(commands):
                    if stopped:
                        return 128 + stopped
                    output = stack.enter_context((log_dir / f"gpu{gpu}.log").open("xb"))
                    processes.append(
                        subprocess.Popen(
                            command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
                        )
                    )
                while not stopped:
                    for gpu, process in enumerate(processes):
                        code = process.poll()
                        if code is not None:
                            print(json.dumps({"replica": gpu, "exit_code": code}), flush=True)
                            return code if code > 0 else 1
                    time.sleep(0.2)
                return 128 + stopped
            finally:
                _stop_replicas(processes)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main(arguments: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if arguments is None else arguments
    if os.environ.get("HARNESS_C7") != "1":
        raise ValueError("C7 patient supervisor requires explicit HARNESS_C7=1")
    if len(arguments) == 2 and arguments[0] == "endpoints":
        print(expand_endpoints(arguments[1]))
        return 0
    commands = replica_commands(arguments)
    low, high = map(int, Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split())
    ports = [base + gpu for base in (HTTP_PORT, NCCL_PORT) for gpu in range(REPLICAS)]
    check_ports(ports, (low, high), commands[0][commands[0].index("--host") + 1])
    print(
        json.dumps(
            {
                "patient_replicas": REPLICAS,
                "ephemeral_ports": [low, high],
                "http_ports": ports[:REPLICAS],
                "nccl_ports": ports[REPLICAS:],
            }
        ),
        flush=True,
    )
    root = Path(os.environ["EXP_HOME"]) / "log" / f"patient_{socket.gethostname()}"
    return supervise_replicas(commands, root)


if __name__ == "__main__":
    raise SystemExit(main())
