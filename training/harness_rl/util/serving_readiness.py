"""Bounded readiness checks for experiment-local SGLang services."""

import time

import httpx


def check_cuda_graph(endpoints, *, readiness_timeout=180.0):
    """Check effective server settings after scheduler warmup, before training."""
    endpoints = list(dict.fromkeys(endpoints))
    if not endpoints:
        raise RuntimeError("No CUDA graph service endpoints discovered")
    checks = []
    with httpx.Client(trust_env=False, timeout=30.0) as client:
        for base in endpoints:
            url = base.rstrip("/").removesuffix("/v1") + "/get_server_info"
            deadline = time.monotonic() + readiness_timeout
            while True:
                remaining = max(0.001, deadline - time.monotonic())
                try:
                    response = client.get(
                        url,
                        timeout=httpx.Timeout(min(30.0, remaining), connect=min(5.0, remaining)),
                    )
                    response.raise_for_status()
                    break
                except (
                    httpx.TimeoutException,
                    httpx.NetworkError,
                    httpx.RemoteProtocolError,
                    httpx.HTTPStatusError,
                ) as error:
                    if isinstance(
                        error, httpx.HTTPStatusError
                    ) and error.response.status_code not in (502, 503, 504):
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError(
                            f"CUDA graph service readiness timed out: {url}"
                        ) from error
                    print(
                        f"[judge-smoke] Waiting for scheduler warmup: {url}; "
                        f"{type(error).__name__}",
                        flush=True,
                    )
                    time.sleep(min(5.0, remaining))
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"CUDA graph service readiness timed out: {url}"
                        ) from error
            info = response.json()
            if info.get("disable_cuda_graph") is not False:
                raise RuntimeError(f"CUDA graph is disabled or unreported: {base}")
            checks.append(
                dict(
                    endpoint=base,
                    disable_cuda_graph=False,
                    cuda_graph_max_bs=info.get("cuda_graph_max_bs"),
                    disable_piecewise_cuda_graph=info.get("disable_piecewise_cuda_graph"),
                )
            )
    return checks
