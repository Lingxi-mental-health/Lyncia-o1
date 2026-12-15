#!/usr/bin/env python3
"""Select and synthesize a stratified 1,200-row emotion SFT audio set."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from generate_emotion_gold_tts import (
    dotenv_value,
    emotion_instruction,
    infer_gender,
    labels,
    synthesize,
    target_text,
)
from generate_emotion_gold_tts_v2 import NEGATIVE, VOICES, safe_name


# Exact total: 1,200. This deliberately flattens the source distribution so
# rare clinical emotions remain useful in audio training without making the
# common neutral/positive classes disappear.
PRIMARY_QUOTAS = {
    "无情绪表达": 150,
    "积极": 150,
    "焦虑": 130,
    "困惑": 110,
    "恐惧": 86,
    "悲伤": 86,
    "愤怒": 80,
    "平静": 70,
    "羞耻": 70,
    "抑郁": 79,
    "孤独": 65,
    "无望": 65,
    "内疚": 48,
    "麻木": 11,
}


def stable_rank(seed: str, row: dict) -> str:
    key = f"{seed}|{row['meta']['dialog_id']}|{row['meta']['turn_id']}"
    return hashlib.sha256(key.encode()).hexdigest()


def select_rows(rows: list[dict], seed: str) -> list[tuple[int, dict]]:
    grouped: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for source_line, row in enumerate(rows, 1):
        grouped[labels(row)[0]].append((source_line, row))
    for emotion, quota in PRIMARY_QUOTAS.items():
        if len(grouped[emotion]) < quota:
            raise ValueError(f"not enough {emotion}: need {quota}, have {len(grouped[emotion])}")

    # Rarer labels select first. Prefer one row per dialog globally, then fill
    # any remainder deterministically from the unused rows.
    selected: list[tuple[int, dict]] = []
    used_turns: set[tuple[str, str]] = set()
    used_dialogs: set[str] = set()
    for emotion in sorted(PRIMARY_QUOTAS, key=lambda x: (len(grouped[x]), x)):
        quota = PRIMARY_QUOTAS[emotion]
        candidates = sorted(grouped[emotion], key=lambda x: stable_rank(seed, x[1]))
        chosen = []
        for source_line, row in candidates:
            if row["meta"]["dialog_id"] not in used_dialogs:
                chosen.append((source_line, row))
                used_dialogs.add(row["meta"]["dialog_id"])
                used_turns.add((row["meta"]["dialog_id"], row["meta"]["turn_id"]))
                if len(chosen) == quota:
                    break
        if len(chosen) < quota:
            for source_line, row in candidates:
                key = (row["meta"]["dialog_id"], row["meta"]["turn_id"])
                if key not in used_turns:
                    chosen.append((source_line, row))
                    used_turns.add(key)
                    if len(chosen) == quota:
                        break
        selected.extend(chosen)
    return sorted(selected, key=lambda x: stable_rank(seed + "|output", x[1]))


def voice_eligible(voice: str, names: list[str], gender: str) -> bool:
    display, voice_gender, _ = VOICES[voice]
    if voice_gender != gender:
        return False
    if display == "甜美桃子" and names[0] != "积极":
        return False
    if display == "深夜播客" and any(name not in NEGATIVE for name in names):
        return False
    return True


def assign_voices(selected: list[tuple[int, dict]]) -> list[dict]:
    gender_by_primary: dict[str, Counter[str]] = defaultdict(Counter)
    voice_by_primary: dict[str, Counter[str]] = defaultdict(Counter)
    voice_total: Counter[str] = Counter()
    assignments = []
    for selected_line, (source_line, row) in enumerate(selected, 1):
        names = labels(row)
        inferred, source = infer_gender(row, target_text(row))
        if inferred == "unknown":
            counts = gender_by_primary[names[0]]
            gender = "female" if counts["female"] <= counts["male"] else "male"
            gender_source = "balanced_unknown"
        else:
            gender = inferred
            gender_source = source
        candidates = [v for v in VOICES if voice_eligible(v, names, gender)]
        scores = {
            v: 2 * (names[0] in VOICES[v][2])
            + sum(name in VOICES[v][2] for name in names[1:])
            for v in candidates
        }
        best_score = max(scores.values())
        best = [v for v in candidates if scores[v] == best_score]
        min_primary = min(voice_by_primary[names[0]][v] for v in best)
        best = [v for v in best if voice_by_primary[names[0]][v] == min_primary]
        min_total = min(voice_total[v] for v in best)
        best = [v for v in best if voice_total[v] == min_total]
        key = f"{row['meta']['turn_id']}|{'|'.join(names)}|{gender}"
        voice = sorted(best)[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(best)]
        gender_by_primary[names[0]][gender] += 1
        voice_by_primary[names[0]][voice] += 1
        voice_total[voice] += 1
        assignments.append({
            "selected_line": selected_line,
            "source_train_line": source_line,
            "row": row,
            "voice_id": voice,
            "voice_name": VOICES[voice][0],
            "voice_gender": VOICES[voice][1],
            "inferred_gender": inferred,
            "gender_source": gender_source,
            "emotion_labels": names,
        })
    return assignments


def print_plan(assignments: list[dict]) -> None:
    primary = Counter(x["emotion_labels"][0] for x in assignments)
    voices = Counter(x["voice_name"] for x in assignments)
    gender = defaultdict(Counter)
    corpus = Counter(x["row"]["meta"]["corpus"] for x in assignments)
    for x in assignments:
        gender[x["emotion_labels"][0]][x["voice_gender"]] += 1
    print(f"selected={len(assignments)} unique_turns={len({x['row']['meta']['turn_id'] for x in assignments})} "
          f"unique_dialogs={len({x['row']['meta']['dialog_id'] for x in assignments})}")
    print("primary", json.dumps(dict(primary), ensure_ascii=False, sort_keys=True))
    print("gender", json.dumps({k: dict(v) for k, v in gender.items()}, ensure_ascii=False, sort_keys=True))
    print("voices", json.dumps(dict(voices), ensure_ascii=False, sort_keys=True))
    print("corpus", json.dumps(dict(corpus), ensure_ascii=False, sort_keys=True))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=Path("artifacts/emotion_sft/emotion_sft.train.jsonl"))
    ap.add_argument("--selected", type=Path, default=Path("artifacts/emotion_sft/emotion_sft.train_tts1200.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts/emotion_sft/tts_train_1200"))
    ap.add_argument("--manifest", type=Path, default=Path("artifacts/emotion_sft/tts_train_1200.manifest.jsonl"))
    ap.add_argument("--dotenv", type=Path, default=Path("../.env"))
    ap.add_argument("--seed", default="emotion-train-tts-1200-v1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=90)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.train.open(encoding="utf-8") if line.strip()]
    assignments = assign_voices(select_rows(rows, args.seed))
    print_plan(assignments)
    if args.dry_run:
        return 0

    api_key = os.getenv("DOUBAO_API_KEY") or dotenv_value(args.dotenv, "DOUBAO_API_KEY")
    if not api_key:
        ap.error("DOUBAO_API_KEY is missing")
    args.selected.parent.mkdir(parents=True, exist_ok=True)
    with args.selected.open("w", encoding="utf-8") as out:
        for x in assignments:
            out.write(json.dumps(x["row"], ensure_ascii=False) + "\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    completed: dict[int, dict] = {}
    if args.manifest.exists():
        for line in args.manifest.open(encoding="utf-8"):
            item = json.loads(line)
            if item.get("voice_id") in VOICES:
                completed[item["source_gold_line"]] = item
    lock = threading.Lock()

    def write_manifest() -> None:
        temp = args.manifest.with_suffix(args.manifest.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as out:
            for key in sorted(completed):
                out.write(json.dumps(completed[key], ensure_ascii=False) + "\n")
        os.replace(temp, args.manifest)

    # Recover valid files that finished after an interrupted manifest write.
    # Voice IDs are matched against the approved pool, so removed voices are
    # never resurrected by recovery.
    by_line = {x["selected_line"]: x for x in assignments}
    for output in args.output_dir.glob("train_*.mp3"):
        try:
            line_number = int(output.name.split("_", 2)[1])
        except (IndexError, ValueError):
            continue
        if line_number in completed or line_number not in by_line or output.stat().st_size <= 1024:
            continue
        actual_voice = next((voice for voice in VOICES if output.name.endswith(f"_{voice}.mp3")), None)
        if actual_voice is None:
            continue
        x = by_line[line_number]
        row = x["row"]
        completed[line_number] = {
            "source_gold_line": line_number,
            "source_train_line": x["source_train_line"],
            "turn_id": row["meta"]["turn_id"],
            "audio_file": output.name,
            "audio_bytes": output.stat().st_size,
            "voice_id": actual_voice,
            "voice_name": VOICES[actual_voice][0],
            "voice_gender": VOICES[actual_voice][1],
            "inferred_gender": x["inferred_gender"],
            "gender_source": x["gender_source"],
            "emotion_labels": x["emotion_labels"],
            "emotion_instruction": emotion_instruction(x["emotion_labels"]),
            "provider": "doubao",
            "resource_id": "seed-tts-2.0",
            "sample_rate": 24000,
            "format": "mp3",
            "dataset_version": "emotion_sft_train_tts1200_v1",
        }
    write_manifest()

    def work(x: dict) -> dict:
        row = x["row"]
        line_number = x["selected_line"]
        voice = x["voice_id"]
        filename = f"train_{line_number:04d}_{safe_name(row['meta']['turn_id'])}_{voice}.mp3"
        output = args.output_dir / filename
        previous = completed.get(line_number)
        if previous and previous.get("voice_id") in VOICES:
            previous_output = args.output_dir / previous["audio_file"]
            if previous_output.exists() and previous_output.stat().st_size > 1024:
                return previous
        instruction = emotion_instruction(x["emotion_labels"])
        error = None
        if not (output.exists() and output.stat().st_size > 1024):
            for attempt in range(1, args.retries + 1):
                try:
                    synthesize(api_key, target_text(row), voice, instruction, output, args.timeout)
                    error = None
                    break
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    if attempt < args.retries:
                        time.sleep(attempt * 2)
        if error:
            raise RuntimeError(f"selected line {line_number}: {error}")
        return {
            # Kept for compatibility with build_emotion_tts_relax.py: this is
            # the line in the selected 1,200-row JSONL, not the source train line.
            "source_gold_line": line_number,
            "source_train_line": x["source_train_line"],
            "turn_id": row["meta"]["turn_id"],
            "audio_file": filename,
            "audio_bytes": output.stat().st_size,
            "voice_id": voice,
            "voice_name": x["voice_name"],
            "voice_gender": x["voice_gender"],
            "inferred_gender": x["inferred_gender"],
            "gender_source": x["gender_source"],
            "emotion_labels": x["emotion_labels"],
            "emotion_instruction": instruction,
            "provider": "doubao",
            "resource_id": "seed-tts-2.0",
            "sample_rate": 24000,
            "format": "mp3",
            "dataset_version": "emotion_sft_train_tts1200_v1",
        }

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, x): x["selected_line"] for x in assignments}
        for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            line_number = futures[future]
            try:
                result = future.result()
                with lock:
                    completed[line_number] = result
                    write_manifest()
                print(f"[{count}/{len(assignments)}] line {line_number} ok", flush=True)
            except Exception as exc:
                failures.append((line_number, str(exc)))
                print(f"[{count}/{len(assignments)}] line {line_number} FAILED: {exc}", flush=True)
    if failures:
        print(json.dumps({"failures": failures}, ensure_ascii=False, indent=2))
        return 1
    print(f"complete: {len(completed)} rows -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
