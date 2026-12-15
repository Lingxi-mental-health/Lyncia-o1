#!/usr/bin/env python3
"""Build emotion gold TTS v2, replacing rejected voices with approved ones."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import threading
import time
from collections import Counter
from pathlib import Path

from generate_emotion_gold_tts import dotenv_value, synthesize, target_text


REPLACED_VOICES = {
    "saturn_zh_female_chengshujiejie_tob",
    "zh_female_gaolengyujie_uranus_bigtts",
    "zh_female_qingxinnvsheng_uranus_bigtts",
    "zh_male_ruyaqingnian_uranus_bigtts",
}
# The v1 gold set assigned every numbness example to a male voice. Re-render
# two gender-unknown numbness rows and pin two fear rows as female so all 14
# emotions retain both genders after deterministic balancing.
FEMALE_REBALANCE_LINES = {7, 63, 118, 126}

NEGATIVE = {"恐惧", "愤怒", "焦虑", "羞耻", "内疚", "悲伤", "抑郁", "无望", "孤独", "困惑", "麻木"}

# Gender is an explicit project decision.  Sophie is intentionally female even
# though the accepted provider speaker ID contains the token ``male``.
VOICES = {
    "zh_male_sophie_uranus_bigtts": ("魅力苏菲", "female", {"恐惧", "焦虑", "羞耻", "内疚", "悲伤", "抑郁", "无望", "孤独", "困惑", "麻木", "积极"}),
    "zh_female_wenroushunv_uranus_bigtts": ("温柔淑女", "female", {"焦虑", "羞耻", "内疚", "悲伤", "孤独", "困惑", "平静", "无情绪表达"}),
    "zh_female_shuangkuaisisi_uranus_bigtts": ("爽快思思", "female", {"愤怒", "焦虑", "困惑", "平静", "无情绪表达", "积极"}),
    "zh_female_tianmeitaozi_uranus_bigtts": ("甜美桃子", "female", {"积极", "平静"}),
    "zh_female_xinlingjitang_uranus_bigtts": ("心灵鸡汤", "female", {"焦虑", "内疚", "悲伤", "孤独", "困惑", "平静", "无情绪表达", "积极"}),
    "zh_male_liufei_uranus_bigtts": ("刘飞", "male", {"恐惧", "愤怒", "焦虑", "悲伤", "困惑", "平静", "无情绪表达", "积极"}),
    "zh_male_shaonianzixin_uranus_bigtts": ("少年梓辛", "male", {"恐惧", "焦虑", "羞耻", "内疚", "悲伤", "困惑", "积极"}),
    "saturn_zh_male_cixingnansang_tob": ("磁性男嗓", "male", {"恐惧", "愤怒", "焦虑", "悲伤", "抑郁", "无望", "麻木"}),
    "zh_male_ruyayichen_uranus_bigtts": ("儒雅逸辰", "male", {"羞耻", "内疚", "悲伤", "抑郁", "无望", "孤独", "困惑", "麻木"}),
    "zh_male_m191_uranus_bigtts": ("云舟", "male", {"恐惧", "焦虑", "悲伤", "困惑", "平静", "无情绪表达", "积极"}),
    "zh_male_shenyeboke_uranus_bigtts": ("深夜播客", "male", NEGATIVE),
}


def safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "_.-" else "_" for c in value).strip("_")


def eligible(voice: str, names: list[str], gender: str) -> bool:
    display, voice_gender, _ = VOICES[voice]
    if gender != "unknown" and voice_gender != gender:
        return False
    if display == "甜美桃子" and names[0] != "积极":
        return False
    if display == "深夜播客" and any(name not in NEGATIVE for name in names):
        return False
    return True


def assign_voice(row: dict, source: dict, usage: Counter[str], forced_gender: str | None = None) -> str:
    names = source["emotion_labels"]
    gender = forced_gender or source["inferred_gender"]
    candidates = [voice for voice in VOICES if eligible(voice, names, gender)]
    scores = {
        voice: 2 * (names[0] in VOICES[voice][2])
        + sum(name in VOICES[voice][2] for name in names[1:])
        for voice in candidates
    }
    best_score = max(scores.values())
    best = [voice for voice in candidates if scores[voice] == best_score]
    least_used = min(usage[voice] for voice in best)
    best = [voice for voice in best if usage[voice] == least_used]
    stable = f"{row['meta']['turn_id']}|{'|'.join(names)}"
    voice = sorted(best)[int(hashlib.sha256(stable.encode()).hexdigest(), 16) % len(best)]
    usage[voice] += 1
    return voice


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=Path("artifacts/emotion_sft/emotion_sft.gold.jsonl"))
    ap.add_argument("--source-dir", type=Path, default=Path("artifacts/emotion_sft/tts_full"))
    ap.add_argument("--source-manifest", type=Path, default=Path("artifacts/emotion_sft/tts_full.manifest.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts/emotion_sft/tts_full_v2"))
    ap.add_argument("--manifest", type=Path, default=Path("artifacts/emotion_sft/tts_full_v2.manifest.jsonl"))
    ap.add_argument("--dotenv", type=Path, default=Path("../.env"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=90)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.gold.open(encoding="utf-8") if line.strip()]
    source = [json.loads(line) for line in args.source_manifest.open(encoding="utf-8") if line.strip()]
    if len(rows) != len(source) or [x["source_gold_line"] for x in source] != list(range(1, len(rows) + 1)):
        raise ValueError("gold and source manifest are not aligned")

    usage: Counter[str] = Counter()
    plan = []
    for row, old in zip(rows, source):
        voice = old["voice_id"]
        line_number = old["source_gold_line"]
        replace = voice in REPLACED_VOICES or line_number in FEMALE_REBALANCE_LINES
        if replace:
            voice = assign_voice(
                row, old, usage,
                forced_gender="female" if line_number in FEMALE_REBALANCE_LINES else None,
            )
        plan.append((row, old, voice, replace))

    print(f"rows={len(plan)} replace={sum(x[3] for x in plan)} reuse={sum(not x[3] for x in plan)}")
    print("replacement voices:")
    for voice, count in usage.most_common():
        print(f"  {VOICES[voice][0]} ({voice}): {count}")
    if args.dry_run:
        return 0

    api_key = os.getenv("DOUBAO_API_KEY") or dotenv_value(args.dotenv, "DOUBAO_API_KEY")
    if not api_key:
        ap.error("DOUBAO_API_KEY is missing")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed: dict[int, dict] = {}
    if args.manifest.exists():
        for line in args.manifest.open(encoding="utf-8"):
            item = json.loads(line)
            completed[item["source_gold_line"]] = item
    lock = threading.Lock()

    def write_manifest() -> None:
        temp = args.manifest.with_suffix(args.manifest.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as out:
            for key in sorted(completed):
                out.write(json.dumps(completed[key], ensure_ascii=False) + "\n")
        os.replace(temp, args.manifest)

    def work(item: tuple[dict, dict, str, bool]) -> dict:
        row, old, voice, replace = item
        line_number = old["source_gold_line"]
        filename = old["audio_file"] if not replace else (
            f"gold_{line_number:03d}_{safe_name(row['meta']['turn_id'])}_{voice}.mp3"
        )
        output = args.output_dir / filename
        previous = completed.get(line_number)
        if previous and previous.get("voice_id") in VOICES:
            previous_output = args.output_dir / previous["audio_file"]
            if previous_output.exists() and previous_output.stat().st_size > 1024:
                return previous
        if replace:
            error = None
            for attempt in range(1, args.retries + 1):
                try:
                    synthesize(api_key, target_text(row), voice, old["emotion_instruction"], output, args.timeout)
                    error = None
                    break
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    if attempt < args.retries:
                        time.sleep(attempt * 2)
            if error:
                raise RuntimeError(f"gold line {line_number}: {error}")
        else:
            shutil.copy2(args.source_dir / old["audio_file"], output)
        display, voice_gender, _ = VOICES.get(voice, (None, old["voice_gender"], set()))
        result = dict(old)
        result.update(
            audio_file=filename,
            audio_bytes=output.stat().st_size,
            voice_id=voice,
            voice_gender=voice_gender,
            version="tts_full_v2",
            reused_from_v1=not replace,
        )
        if display:
            result["voice_name"] = display
        if voice == "zh_male_sophie_uranus_bigtts":
            result["voice_gender_source"] = "manual_override"
        return result

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, item): item[1]["source_gold_line"] for item in plan}
        for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            line_number = futures[future]
            try:
                result = future.result()
                with lock:
                    completed[line_number] = result
                    write_manifest()
                print(f"[{count}/{len(plan)}] line {line_number} ok", flush=True)
            except Exception as exc:
                failures.append((line_number, str(exc)))
                print(f"[{count}/{len(plan)}] line {line_number} FAILED: {exc}", flush=True)
    if failures:
        print(json.dumps({"failures": failures}, ensure_ascii=False, indent=2))
        return 1
    print(f"complete: {len(completed)} rows -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
