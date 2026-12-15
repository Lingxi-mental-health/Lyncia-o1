#!/usr/bin/env python3
"""Evaluate a remote OpenAI-compatible model on the emotion gold set."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import requests


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SPEC = importlib.util.spec_from_file_location(
    "eval_emotion_sft", REPO / "bin" / "eval_emotion_sft.py")
EVAL = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(EVAL)


def load_key(name: str) -> str:
    if os.getenv(name):
        return os.environ[name]
    for path in (REPO / ".env", REPO.parent / ".env"):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError(f"{name} is not set")


def call_model(session: requests.Session, *, url: str, key: str, model: str,
               messages: list[dict], reasoning_effort: str | None,
               retries: int) -> tuple[str, str, dict]:
    payload = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    delay = 2.0
    for attempt in range(retries):
        try:
            response = session.post(
                url,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"},
                json=payload,
                timeout=300,
            )
            if response.status_code < 400:
                data = response.json()
                message = data["choices"][0]["message"]
                return (message.get("content") or "",
                        message.get("reasoning_content") or "",
                        data.get("usage") or {})
            body = response.text[:1000]
            if (response.status_code < 500 and response.status_code != 429) or any(
                    marker in body for marker in
                    ("insufficient_quota", "credit_balance_exhausted")):
                raise RuntimeError(f"HTTP {response.status_code}: {body}")
            error: Exception = RuntimeError(
                f"HTTP {response.status_code}: {body}")
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            error = exc
        if attempt == retries - 1:
            raise error
        time.sleep(delay)
        delay = min(delay * 2, 60.0)
    raise RuntimeError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    if args.limit is not None:
        rows = rows[:args.limit]
    done: dict[tuple[str, str], dict] = {}
    if args.output.exists():
        for line in args.output.open():
            record = json.loads(line)
            meta = record["meta"]
            done[(meta["dialog_id"], meta["turn_id"])] = record
    pending = [row for row in rows if (
        row["meta"]["dialog_id"], row["meta"]["turn_id"]) not in done]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    key = load_key(args.key_env)
    url = f"{args.base_url.rstrip('/')}/chat/completions"

    def evaluate(row: dict) -> dict:
        session = requests.Session()
        session.trust_env = False
        try:
            content, reasoning, usage = call_model(
                session, url=url, key=key, model=args.model,
                messages=row["messages"][:2],
                reasoning_effort=args.reasoning_effort, retries=args.retries)
        finally:
            session.close()
        parsed_raw = EVAL.extract_json(content)
        return {
            "meta": row["meta"],
            "reference": json.loads(row["messages"][2]["content"]),
            "response": content,
            "reasoning_content": reasoning,
            "usage": usage,
            "parsed_raw": parsed_raw,
            "parsed": EVAL.postprocess_prediction(parsed_raw),
        }

    with args.output.open("a", encoding="utf-8") as out:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate, row) for row in pending]
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                meta = record["meta"]
                done[(meta["dialog_id"], meta["turn_id"])] = record
                metrics = EVAL.compute_metrics(list(done.values()))
                print(f"{len(done)}/{len(rows)} "
                      f"primary={metrics['primary_accuracy']:.3f} "
                      f"micro_f1={metrics['micro_f1']:.3f} "
                      f"macro_f1={metrics['macro_f1']:.3f} "
                      f"mae={metrics['matched_intensity_mae']:.3f} "
                      f"valid={metrics['json_schema_valid_rate']:.3f}", flush=True)

    metrics = EVAL.compute_metrics(list(done.values()))
    metrics.update({"model": args.model, "provider": args.provider,
                    "reasoning_effort": args.reasoning_effort})
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"metrics -> {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
