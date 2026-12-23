#!/usr/bin/env python3
"""Label Emotion-SFT JSONL through an OpenAI-compatible served checkpoint."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SPEC = importlib.util.spec_from_file_location(
    "eval_emotion_sft", REPO / "bin" / "eval_emotion_sft.py")
EVAL = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(EVAL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="qwen35-9b-emotion")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()

    import httpx
    from openai import OpenAI

    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    done = {}
    if args.output.is_file():
        for line in args.output.open():
            rec = json.loads(line)
            done[(rec["meta"]["dialog_id"], rec["meta"]["turn_id"])] = rec
    pending = [row for row in rows if (
        row["meta"]["dialog_id"], row["meta"]["turn_id"]) not in done]

    def label(row):
        client = OpenAI(
            base_url=args.base_url, api_key="EMPTY", timeout=300,
            http_client=httpx.Client(trust_env=False, timeout=300))
        response = client.chat.completions.create(
            model=args.model, messages=row["messages"][:2], temperature=0.0,
            max_tokens=args.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        text = response.choices[0].message.content or ""
        parsed_raw = EVAL.extract_json(text)
        return {
            "meta": row["meta"], "reference": None, "response": text,
            "parsed_raw": parsed_raw,
            "parsed": EVAL.postprocess_prediction(parsed_raw),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as out:
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(args.workers, 1)) as pool:
            futures = [pool.submit(label, row) for row in pending]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                rec = future.result()
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{len(done) + index}/{len(rows)} labeled", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
