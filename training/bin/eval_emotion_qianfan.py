#!/usr/bin/env python3
"""Evaluate a Qianfan chat model on the held-out emotion gold set.

The evaluator intentionally reuses parsing, post-processing, and metrics from
``eval_emotion_sft.py`` so hosted-model results are directly comparable with
the local base/LoRA runs.  Output is append-only and safe to resume.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import sys
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

_SPEC = importlib.util.spec_from_file_location(
    "eval_emotion_sft", REPO / "bin" / "eval_emotion_sft.py")
_EVAL = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_EVAL)


def _usage_dict(usage) -> dict:
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump(exclude_none=True)
    return dict(usage)


def qianfan_key() -> str:
    """Load the key without sourcing arbitrary shell content from .env."""
    if os.getenv("BAIDU_API_KEY"):
        return os.environ["BAIDU_API_KEY"]
    from harness_rl.config import qianfan_api_key

    try:
        return qianfan_api_key()
    except RuntimeError:
        parent_env = REPO.parent / ".env"
        if parent_env.is_file():
            for line in parent_env.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("BAIDU_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
        raise


def call_model(session, *, url: str, api_key: str, model: str,
               messages: list[dict], max_tokens: int,
               max_retries: int, thinking: str) -> tuple[str, str, dict]:
    """Call one model, retrying transient failures but not invalid requests."""
    delay = 2.0
    for attempt in range(max_retries):
        try:
            response = session.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "response_format": {"type": "json_object"},
                    "thinking": {"type": thinking},
                    "stream": False,
                },
                timeout=300,
            )
            if response.status_code < 400:
                payload = response.json()
                message = payload["choices"][0]["message"]
                return (
                    message.get("content") or "",
                    message.get("reasoning_content") or "",
                    payload.get("usage") or {},
                )
            if response.status_code < 500 and response.status_code != 429:
                raise RuntimeError(
                    f"Qianfan HTTP {response.status_code}: {response.text[:1000]}")
            error = RuntimeError(
                f"Qianfan HTTP {response.status_code}: {response.text[:1000]}")
        except RuntimeError:
            raise
        except Exception as exc:
            error = exc
        if attempt == max_retries - 1:
            raise error
        time.sleep(delay)
        delay = min(delay * 2, 60.0)
    raise RuntimeError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", default="deepseek-r1-distill-qwen-14b")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-retries", type=int, default=8)
    ap.add_argument("--request-interval", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--retry-invalid", action="store_true",
                    help="rerun saved rows that do not pass the business schema")
    ap.add_argument("--retry-empty", action="store_true",
                    help="rerun saved rows with no final response content")
    ap.add_argument("--thinking", choices=("disabled", "low", "high", "max"),
                    default="disabled")
    args = ap.parse_args()

    import requests
    from harness_rl.config import QIANFAN_BASE_URL

    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    if args.limit is not None:
        rows = rows[:args.limit]

    done: dict[tuple[str, str], dict] = {}
    if args.output.exists():
        for line in args.output.open():
            record = json.loads(line)
            done[(record["meta"]["dialog_id"], record["meta"]["turn_id"])] = record
    if args.retry_invalid:
        done = {key: record for key, record in done.items()
                if _EVAL.normalized_emotions(record.get("parsed")) is not None}
    elif args.retry_empty:
        done = {key: record for key, record in done.items()
                if record.get("response")}

    pending = [row for row in rows if (
        row["meta"]["dialog_id"], row["meta"]["turn_id"]) not in done]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    url = f"{QIANFAN_BASE_URL.rstrip('/')}/chat/completions"
    api_key = qianfan_key()

    def evaluate(row: dict) -> dict:
        session = requests.Session()
        session.trust_env = False
        try:
            content, reasoning, usage = call_model(
                session, url=url, api_key=api_key, model=args.model,
                messages=row["messages"][:2],
                max_tokens=args.max_tokens, max_retries=args.max_retries,
                thinking=args.thinking)
        finally:
            session.close()
        parsed_raw = _EVAL.extract_json(content)
        return {
            "meta": row["meta"],
            "reference": json.loads(row["messages"][2]["content"]),
            "response": content,
            "reasoning_content": reasoning,
            "usage": usage,
            "parsed_raw": parsed_raw,
            "parsed": _EVAL.postprocess_prediction(parsed_raw),
        }

    def completed_records():
        if args.workers <= 1:
            for row in pending:
                yield evaluate(row)
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate, row) for row in pending]
            for future in concurrent.futures.as_completed(futures):
                yield future.result()

    with args.output.open("a", encoding="utf-8") as out:
        for index, record in enumerate(completed_records(), 1):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            key = (record["meta"]["dialog_id"], record["meta"]["turn_id"])
            done[key] = record
            current = _EVAL.compute_metrics(list(done.values()))
            print(f"{len(done)}/{len(rows)} primary={current['primary_accuracy']:.3f} "
                  f"micro_f1={current['micro_f1']:.3f} "
                  f"valid={current['json_schema_valid_rate']:.3f}", flush=True)
            if args.workers == 1 and args.request_interval > 0 and index < len(pending):
                time.sleep(args.request_interval)

    metrics = _EVAL.compute_metrics(list(done.values()))
    metrics.update({"model": args.model, "provider": "qianfan",
                    "thinking": args.thinking})
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"metrics -> {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
