#!/usr/bin/env python3
"""Generate comparable negative-emotion samples for candidate Seed-TTS voices."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from generate_emotion_gold_tts import dotenv_value, synthesize


VOICES = {
    "魅力苏菲": "zh_male_sophie_uranus_bigtts",
    "刘飞": "zh_male_liufei_uranus_bigtts",
    "少年梓辛": "zh_male_shaonianzixin_uranus_bigtts",
    "爽快思思": "zh_female_shuangkuaisisi_uranus_bigtts",
    "心灵鸡汤": "zh_female_xinlingjitang_uranus_bigtts",
    "病娇萌妹": "ICL_zh_female_bingjiaomengmei_tob",
}

CASES = {
    "anxiety": (
        "焦虑",
        "我知道可能只是自己想得太多，可一想到明天还要面对这件事，心里就一直悬着，怎么也放松不下来。",
        "用自然、克制但清晰可辨的焦虑语气说话，不要戏剧化",
    ),
    "sad_hopeless": (
        "悲伤、无望",
        "我已经努力很久了，可事情好像一点都没有变。有时候真的觉得，无论再做什么，最后可能还是一样。",
        "用疲惫、悲伤并带有无望感的语气说话，情绪真实克制，不要戏剧化",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=Path("artifacts/emotion_sft/tts_voice_smoke_negative"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("artifacts/emotion_sft/tts_voice_smoke_negative.manifest.jsonl"))
    parser.add_argument("--dotenv", type=Path, default=Path("../.env"))
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()

    api_key = os.getenv("DOUBAO_API_KEY") or dotenv_value(args.dotenv, "DOUBAO_API_KEY")
    if not api_key:
        parser.error("DOUBAO_API_KEY is missing")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for voice_name, voice_id in VOICES.items():
        for case_id, (emotions, text, instruction) in CASES.items():
            output = args.output_dir / f"{voice_name}_{case_id}.mp3"
            record = {
                "voice_name": voice_name,
                "voice_id": voice_id,
                "case": case_id,
                "emotion_labels": emotions.split("、"),
                "text": text,
                "emotion_instruction": instruction,
                "audio_file": output.name,
                "resource_id": "seed-tts-2.0",
            }
            if output.exists() and output.stat().st_size > 1024:
                record.update(status="ok", audio_bytes=output.stat().st_size)
                records.append(record)
                print(f"skip: {voice_name} / {case_id} -> {output}", flush=True)
                continue
            try:
                synthesize(api_key, text, voice_id, instruction, output, args.timeout)
                record.update(status="ok", audio_bytes=output.stat().st_size)
            except Exception as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            records.append(record)
            print(f"{record['status']}: {voice_name} / {case_id}", flush=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    temp = args.manifest.with_suffix(args.manifest.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temp, args.manifest)
    succeeded = sum(record["status"] == "ok" for record in records)
    print(f"complete: {succeeded}/{len(records)} samples -> {args.manifest}")
    return 0 if succeeded == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
