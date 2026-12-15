#!/usr/bin/env python3
"""把 Flash / Terra / Sol 三票归并为 labels_final.jsonl。

只保留首要标签可决的轮次：前两票一致，或前两票分歧且 Sol 支持其中一票。
三方各执一词、缺票轮次均挂起。分歧轮优先采用 Sol 的完整标注；前两票一致时
采用 Terra，若该记录有已知校验违规则退回采用干净的 Flash 记录。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "artifacts" / "psyinsight_emotion"

DEFAULT_FLASH = ART / "plan__openrouter__google-gemini-3.7-flash__v1.jsonl"
DEFAULT_TERRA = ART / "plan__openrouter__openai-gpt-5.6-terra__v2.jsonl"
DEFAULT_SOL = ART / "vote3__openrouter__openai-gpt-5.6-sol__v3.jsonl"
DEFAULT_OUT = ART / "labels_final.jsonl"


def load(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if not isinstance(rec.get("label"), dict):
            continue
        emotions = rec["label"].get("emotions") or []
        if not emotions:
            continue
        out[(rec["dialog_id"], rec["turn_id"])] = rec
    return out


def primary(rec: dict) -> str:
    return rec["label"]["emotions"][0]["label"]


def clean(rec: dict) -> bool:
    return rec.get("status") != "ok_with_violations" and not rec.get("errors")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flash", type=Path, default=DEFAULT_FLASH)
    ap.add_argument("--terra", type=Path, default=DEFAULT_TERRA)
    ap.add_argument("--sol", type=Path, default=DEFAULT_SOL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    flash, terra, sol = load(args.flash), load(args.terra), load(args.sol)
    keys = sorted(set(flash) | set(terra))
    rows = []
    stats = Counter()

    for key in keys:
        f, t, s = flash.get(key), terra.get(key), sol.get(key)
        if not f or not t:
            stats["missing_first_two"] += 1
            continue

        fl, tl = primary(f), primary(t)
        if fl == tl:
            chosen = t if clean(t) or not clean(f) else f
            resolution = "first_two_agree"
            voters = ["flash", "terra"]
        elif s and primary(s) in {fl, tl}:
            matched = f if primary(s) == fl else t
            chosen = s if clean(s) or not clean(matched) else matched
            resolution = "sol_majority"
            voters = ["sol", "flash" if primary(s) == fl else "terra"]
        else:
            stats["three_way_split" if s else "missing_sol"] += 1
            continue

        rows.append({
            "dialog_id": key[0],
            "turn_id": key[1],
            "label": chosen["label"],
            "votes": {
                "n": 2 if resolution == "first_two_agree" else 3,
                "agree": 2,
                "resolution": resolution,
                "majority": primary(chosen),
                "voters": voters,
                "selected_provider": chosen.get("provider"),
                "selected_model": chosen.get("model"),
            },
        })
        stats[resolution] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"写入 {len(rows)} 条 -> {args.out}")
    print(dict(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
