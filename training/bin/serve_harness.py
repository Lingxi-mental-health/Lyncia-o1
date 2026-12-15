#!/usr/bin/env python3
"""Serve the harness API (harness_rl/service/app.py).

启动路径 (run from): repo root (or anywhere with PYTHONPATH=<repo root>)
启动命令 (command):
    PYTHONPATH=. <venv-with-fastapi>/bin/python bin/serve_harness.py --port 8130

On the demo container the venv is OpenQwenChat/.venv-omni. Env knobs:
    HARNESS_COURSES_DIR    course JSON dirs (default artifacts/harness_courses)
    HARNESS_CHAT_BASE_URL  required explicit archival LLM endpoint
    HARNESS_CHAT_MODEL     archival LLM model name (default qwen3-omni)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8130)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import uvicorn

    from harness_rl.service.app import app

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
