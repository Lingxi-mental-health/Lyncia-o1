"""Per-node supervisor: stop this submission, then centrally report its failure."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from harness_rl.util.judge_health import atomic_json, first_json, publish_stop, read_stop

TOKEN_ENV = "R17_JOB_TOKEN"
FAILURE_EXIT = 75


def owned_processes(token):
    import psutil

    found = []
    for process in psutil.process_iter():
        try:
            if process.pid != os.getpid() and process.environ().get(TOKEN_ENV) == token:
                if process.status() != psutil.STATUS_ZOMBIE:
                    found.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def cleanup(token, child=None, grace=10):
    """Exact job-token ownership also catches Ray processes that daemonize."""
    import psutil

    if not token:
        raise ValueError("Refuse process cleanup without an exact submission token")
    # The directly launched process group is ours even on platforms that do not
    # expose process environments. Detached Ray workers are found by the token.
    group = child.pid if child is not None else None

    def signal_group(sig):
        if group is not None:
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                pass

    signaled = set()
    deadline = time.monotonic() + grace
    signal_group(signal.SIGTERM)
    while True:
        processes = owned_processes(token)
        for process in processes:
            try:
                if process.pid not in signaled:
                    process.terminate()
                    signaled.add(process.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if not processes and (child is None or child.poll() is not None):
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    signal_group(signal.SIGKILL)
    # Repeat the scan after termination to catch children spawned during exit.
    deadline = time.monotonic() + 5
    while True:
        remaining = owned_processes(token)
        for process in remaining:
            try:
                process.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if not remaining or time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    if child is not None:
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    remaining = [p.pid for p in owned_processes(token)]
    return dict(
        cleanup_verified=not remaining and (child is None or child.poll() is not None),
        remaining_pids=remaining,
        terminated_processes=len(signaled),
    )


def saved_checkpoints(home):
    """Report durable markers separately from an unverified current step."""
    rows = []
    for marker in sorted(
        Path(home).glob("C[1-5]/attempt_*/checkpoints/latest_checkpointed_iteration.txt")
    ):
        try:
            iteration = int(marker.read_text())
            folder = marker.parent / f"iter_{iteration:07d}"
            if iteration >= 0 and folder.is_dir() and (folder / ".metadata").is_file():
                rows.append(
                    dict(
                        stage=marker.parents[2].name,
                        checkpoint=str(marker.parent),
                        iteration=iteration,
                        marker_mtime=marker.stat().st_mtime,
                        dcp_shards_revalidated=False,
                    )
                )
        except (OSError, ValueError):
            continue
    return rows


def report_payload(directory, env):
    directory = Path(directory)
    stop = read_stop(directory)
    expected = int(env.get("R17_WATCHDOG_NODES", "9"))
    acknowledgements = []
    for rank in range(expected):
        try:
            ack = json.loads((directory / f"exit_rank_{rank}.json").read_text())
            if ack["token"] == env[TOKEN_ENV]:
                acknowledgements.append(ack)
        except FileNotFoundError:
            pass
    checkpoints = saved_checkpoints(env["R16_RUN_HOME"])
    return dict(
        event=stop,
        run_home=env["R16_RUN_HOME"],
        all_node_workloads_stopped=len(acknowledgements) == expected
        and all(a["cleanup_verified"] for a in acknowledgements),
        stopped_nodes=sum(a["cleanup_verified"] for a in acknowledgements),
        expected_nodes=expected,
        node_results=acknowledgements,
        checkpoints=checkpoints,
        latest_checkpoint=max(checkpoints, key=lambda c: c["marker_mtime"])
        if checkpoints
        else None,
        initial_c4_checkpoint=env.get("R16_RESTART_C5_FROM"),
        initial_sft_checkpoint=env.get("R16_SFT_CKPT"),
        platform_resources_released="unverified",
    )


def wandb_report(directory):
    """Invoked in a bounded child process AFTER local GPU processes are stopped."""
    import wandb

    directory = Path(directory)
    env = os.environ
    run_id = (
        "judge-"
        + hashlib.sha256(env[TOKEN_ENV].removesuffix("-reporter").encode()).hexdigest()[:16]
    )
    # The cleanup process token is different; acknowledgements use the job token.
    job_env = {**env, TOKEN_ENV: env[TOKEN_ENV].removesuffix("-reporter")}
    payload = report_payload(directory, job_env)
    store = directory / "wandb"
    store.mkdir(exist_ok=True)
    run = wandb.init(
        entity=env["WANDB_ENTITY"],
        project=env["WANDB_PROJECT"],
        group=env["WANDB_RUN_GROUP"],
        id=run_id,
        resume="allow",
        job_type="judge-monitor",
        name=env["RENDEZVOUS_ID"] + "-judge-monitor",
        dir=str(store),
        mode="online",
        config={"training_run_home": env["R16_RUN_HOME"], "rendezvous_id": env["RENDEZVOUS_ID"]},
        settings=wandb.Settings(init_timeout=15),
    )
    event = payload["event"]
    columns = [
        "time",
        "category",
        "channel",
        "http_status",
        "provider_code",
        "request_id",
        "origin_host",
        "attempt",
        "all_node_workloads_stopped",
    ]

    def log(current):
        row = [
            event["timestamp"],
            event["category"],
            event.get("channel"),
            event.get("http_status"),
            event.get("provider_code"),
            event.get("request_id"),
            event["hostname"],
            event.get("attempt"),
            current["all_node_workloads_stopped"],
        ]
        run.log(
            {
                "judge_alerts": wandb.Table(columns=columns, data=[row]),
                "judge/unavailable": int(event.get("channel") in ("generic", "numeric")),
                "judge/stopped_nodes": current["stopped_nodes"],
                "judge/all_node_workloads_stopped": int(current["all_node_workloads_stopped"]),
            }
        )
        run.summary.update(current)

    log(payload)
    deadline = time.monotonic() + 25
    while len(payload["node_results"]) < payload["expected_nodes"] and time.monotonic() < deadline:
        time.sleep(1)
        payload = report_payload(directory, job_env)
    log(payload)
    atomic_json(directory / "report.json", payload)
    url = run.url
    # finish may block on network; the parent enforces a hard overall deadline.
    run.finish(exit_code=1)
    atomic_json(
        directory / "wandb_delivery.json", dict(status="sdk_finished", url=url, run_id=run_id)
    )


def send_report(directory, env):
    """One elected reporter across nodes. Failed upload never delays GPU cleanup."""
    claim = dict(rank=env["R17_NODE_RANK"], hostname=socket.gethostname())
    if not first_json(Path(directory) / "reporter_claim.json", claim):
        return
    from harness_rl.util.judge_notifications import ENABLED

    if env.get(ENABLED, "0") == "1":
        # Independent delivery: a failed webhook must not skip W&B, and a stuck
        # W&B SDK must not prevent the webhook from being attempted.
        try:
            run_reporter(directory, env, "webhook", 40)
        except Exception as exc:
            atomic_json(
                Path(directory) / "webhook_delivery.json",
                dict(status="failed", error_type=type(exc).__name__),
            )
    else:
        atomic_json(Path(directory) / "webhook_delivery.json", dict(status="disabled"))
    run_reporter(directory, env, "report", 60)


def run_reporter(directory, env, kind, timeout):
    delivery = "wandb" if kind == "report" else "webhook"
    report_env = dict(env)
    report_env[TOKEN_ENV] = env[TOKEN_ENV] + ("-reporter" if kind == "report" else "-webhook")
    report_env.pop("WANDB_RUN_ID", None)
    report_env.pop("WANDB_RESUME", None)
    process = subprocess.Popen(
        [sys.executable, "-m", __name__, "--" + kind, str(directory)],
        env=report_env,
        start_new_session=True,
    )
    try:
        code = process.wait(timeout=timeout)
        if code:
            atomic_json(
                Path(directory) / f"{delivery}_delivery.json", dict(status="failed", exit_code=code)
            )
    except subprocess.TimeoutExpired:
        atomic_json(
            Path(directory) / f"{delivery}_delivery.json",
            dict(status="timeout", delivery_unconfirmed=True),
        )
    finally:
        cleanup(report_env[TOKEN_ENV], process, grace=1)


def supervise(command, env):
    import importlib.util

    if importlib.util.find_spec("psutil") is None:
        raise RuntimeError("psutil is required to inspect process ownership before launch")

    directory = Path(env["HARNESS_JUDGE_CONTROL_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    token, rank = env[TOKEN_ENV], int(env["R17_NODE_RANK"])
    expected = int(env.get("R17_WATCHDOG_NODES", "9"))
    # Stale stop markers are never cleared; a new submission uses a fresh ID.
    existing = read_stop(directory)
    if existing:
        raise RuntimeError("Submission already stopped; use a fresh RENDEZVOUS_ID")
    child = None
    started = time.time()
    received = []

    def request_stop(signum, frame):
        received.append(signum)

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    stop = None
    try:
        # Reject a host that cannot inspect process ownership before it starts GPUs.
        owned_processes(token)
        # Only the supervisor/reporter needs the secret hook URL, never Ray workers.
        workload_env = {k: v for k, v in env.items() if k != "JUDGE_WEBHOOK_URL"}
        child = subprocess.Popen(command, env=workload_env, start_new_session=True)
        while stop is None:
            now = time.time()
            atomic_json(
                directory / f"heartbeat_rank_{rank}.json",
                dict(timestamp=now, token=token, rank=rank),
            )
            if received:
                publish_stop(
                    "supervisor_interrupted",
                    directory=directory,
                    token=token,
                    rank=rank,
                    signal=received[0],
                )
            code = child.poll()
            if code is not None:
                category = (
                    "training_completed" if rank == 0 and code == 0 else "node_process_exited"
                )
                publish_stop(category, directory=directory, token=token, rank=rank, exit_code=code)
            for peer in range(expected):
                try:
                    beat = json.loads((directory / f"heartbeat_rank_{peer}.json").read_text())
                    last = beat["timestamp"] if beat["token"] == token else started
                except FileNotFoundError:
                    last = started
                if now - last > 90:
                    publish_stop("supervisor_lost", directory=directory, token=token, rank=peer)
            stop = read_stop(directory)
            if stop is None:
                time.sleep(1)
    except Exception as exc:
        # Monitor failures themselves must not leave a live training job.
        stop = dict(
            category="watchdog_error",
            timestamp=time.time(),
            hostname=socket.gethostname(),
            token=token,
            error_type=type(exc).__name__,
        )
        try:
            publish_stop(**stop, directory=directory)
        except Exception:
            pass
    finally:
        try:
            outcome = cleanup(token, child)
        except Exception as exc:
            if child is not None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=2)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
            outcome = dict(
                cleanup_verified=False, remaining_pids=[], cleanup_error=type(exc).__name__
            )
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        atomic_json(
            directory / f"exit_rank_{rank}.json",
            dict(
                rank=rank,
                token=token,
                timestamp=time.time(),
                hostname=socket.gethostname(),
                **outcome,
            ),
        )
    if stop and (stop["category"] != "training_completed" or not outcome["cleanup_verified"]):
        # Always keep a local record, including when W&B is unreachable.
        try:
            atomic_json(directory / f"report_rank_{rank}.json", report_payload(directory, env))
            send_report(directory, env)
        except Exception as exc:
            print(json.dumps(dict(watchdog_report_error=type(exc).__name__)), flush=True)
        return FAILURE_EXIT
    return 0 if outcome["cleanup_verified"] else FAILURE_EXIT


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report")
    mode.add_argument("--webhook")
    args = parser.parse_args()
    if args.webhook:
        from harness_rl.util.judge_notifications import webhook_report

        webhook_report(args.webhook, os.environ)
    else:
        wandb_report(args.report)
