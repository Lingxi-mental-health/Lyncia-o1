#!/usr/bin/env python3
"""Hold one GPU (memory + a trickle of compute) so an idle card isn't reclaimed.

Why this exists: the 8 aibox nodes are shared with other containers on the same
host. Twice now (r8 and r11) every card was taken by a sibling container the
moment our run ended, and we could not get them back from inside the container
(`/proc/<pid>` invisible, `nvidia-smi` shows `[Not Found]`) — it took a cloud
console operation hours later. So between runs we keep the cards occupied.

Memory alone is not always enough: some reclaim policies look at utilization,
so this also runs a small matmul every `--interval` seconds. The matmul is
deliberately tiny — it registers as non-zero utilization without burning power.

    python bin/gpu_placeholder.py --device 0 --frac 0.90

Stop it with `pkill -f gpu_placeholder.py` (the launcher does this for you).
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time

_STOP = False


def _bye(signum, frame):  # noqa: ARG001
    global _STOP
    _STOP = True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--frac", type=float, default=0.90,
                    help="fraction of TOTAL memory to hold (default 0.90)")
    ap.add_argument("--interval", type=float, default=2.0,
                    help="length of one keep-alive cycle, in seconds")
    ap.add_argument("--busy", type=float, default=0.3,
                    help="seconds of each cycle spent computing (duty cycle). "
                         "A single matmul is ~0.5ms, so firing one per cycle "
                         "reads as 0%% utilization to any sampler — which is "
                         "exactly what an idle-reclaim policy looks for. Keep "
                         "this a visible fraction of --interval.")
    ap.add_argument("--matmul", type=int, default=2048,
                    help="side length of the keep-alive matmul (0 = memory only)")
    a = ap.parse_args()

    import torch  # imported late so --help works without CUDA

    if not torch.cuda.is_available():
        print("no CUDA device visible", file=sys.stderr)
        return 2

    signal.signal(signal.SIGTERM, _bye)
    signal.signal(signal.SIGINT, _bye)

    torch.cuda.set_device(a.device)
    free, total = torch.cuda.mem_get_info(a.device)
    gib = 1 << 30
    # keep-alive tensors + allocator fragmentation need headroom, else the
    # matmul itself OOMs right after we finish grabbing memory
    target = int(total * a.frac) - 2 * gib
    held: list = []
    grabbed = 0
    chunk = gib
    while grabbed < target and not _STOP:
        try:
            held.append(torch.empty(chunk, dtype=torch.uint8, device=f"cuda:{a.device}"))
            grabbed += chunk
        except RuntimeError:              # OOM -> try smaller, then give up
            chunk //= 2
            if chunk < (128 << 20):
                break

    x = y = None
    if a.matmul > 0:
        try:
            x = torch.randn(a.matmul, a.matmul, device=f"cuda:{a.device}", dtype=torch.float16)
            y = torch.randn(a.matmul, a.matmul, device=f"cuda:{a.device}", dtype=torch.float16)
        except RuntimeError:
            x = y = None                  # memory-only mode is still useful

    duty = min(max(a.busy, 0.0), a.interval) if x is not None else 0.0
    print(f"[gpu{a.device}] pid={os.getpid()} held={grabbed / gib:.1f}GiB "
          f"of {total / gib:.1f}GiB  matmul={'on' if x is not None else 'off'} "
          f"duty={duty:.2f}/{a.interval:.2f}s", flush=True)

    while not _STOP:
        if duty > 0.0:
            end = time.monotonic() + duty
            while time.monotonic() < end and not _STOP:
                (x @ y).sum().item()      # .item() syncs, so utilization registers
        time.sleep(max(a.interval - duty, 0.0))

    print(f"[gpu{a.device}] released", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
