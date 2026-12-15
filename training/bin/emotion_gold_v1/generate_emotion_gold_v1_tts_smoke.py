#!/usr/bin/env python3
"""Pilot or full gold generation using approved voices and Seed TTS 2.0."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
from pathlib import Path
import sys
import shutil
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate_emotion_gold_tts import synthesize, emotion_instruction
from generate_emotion_gold_tts_v2 import VOICES, assign_voice
from generate_emotion_gold_v1_audio import select_pilot, digest, atomic_json, probe, api_key


def make_plan(rows, full=False):
    usage = Counter()
    plan = []
    pilot = select_pilot(rows)
    selected = pilot
    if full:
        pilot_ids = {r["id"] for r in pilot}
        selected = pilot + sorted((r for r in rows if r["id"] not in pilot_ids), key=lambda r: r["id"])
        if len(selected) != 1500 or len({r["id"] for r in selected}) != 1500:
            raise ValueError("Expected 1500 unique gold rows")
    for row in selected:
        voice = assign_voice({"meta": {"turn_id": row["id"]}},
                             {"emotion_labels": [row["label"]],
                              "inferred_gender": row["speaker"]["gender"]}, usage)
        name, gender, compatible = VOICES[voice]
        elderly = row["speaker"]["age_group"] == "60+"
        if elderly:
            voice, name = (("zh_female_popo_uranus_bigtts", "婆婆 2.0") if gender == "female"
                           else ("ICL_uranus_zh_male_youmodaye_tob", "幽默大爷 2.0"))
            compatible = set()  # New candidates, not yet approved by listening.
        plan.append({"id": row["id"], "text": row["text"], "speaker": row["speaker"],
                     "label": row["label"], "source_sha256": digest(row),
                     "split_group": row["split_group"], "provider": "doubao", "model": "seed-tts-2.0",
                     "voice_id": voice, "voice_name": name, "voice_gender": gender,
                     "emotion_instruction": emotion_instruction([row["label"]]),
                     "emotion_compatibility_previously_listed": row["label"] in compatible,
                     "age_voice_match": "not_guaranteed", "version": "gold-v2-voices-smoke-v1",
                     "audio_config": {"format": "mp3", "sample_rate": 24000, "bit_rate": 64000,
                                      "speech_rate": 0, "loudness_rate": 0}})
        if elderly:
            plan[-1]["voice_approval"] = "elderly_candidate_pending_listening"
    return plan


def report(output, plan):
    items, cards = [], []
    for row in plan:
        p = output / (row["id"] + ".json")
        status = json.loads(p.read_text()) if p.exists() else {"status": "pending"}
        item = {**row, **status}
        if len(plan) > 30:
            item['voice_approval'] = 'user_approved_smoke_rule'
        items.append(item)
        esc = html.escape
        audio = f'<audio controls preload="none" src="{esc(row["id"])}.mp3"></audio>' if status["status"] == "ok" else ""
        cards.append(f'<article><h2>{esc(row["label"])} · {esc(row["voice_name"])}</h2>'
                     f'<p>{esc(row["id"])} · {row["speaker"]["age"]}岁 · {esc(row["voice_gender"])}</p>'
                     f'<p>{esc(row["text"])}</p>{audio}<small>{esc(status["status"])} · '
                     '试听：文字一致 / 性别 / 情绪 / 自然度 / 多余声音</small></article>')
    tmp = output / "manifest.jsonl.tmp"
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
    tmp.replace(output / "manifest.jsonl")
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8">'
        '<title>Gold v2 音色 · 30 条试听</title><style>body{max-width:900px;margin:40px auto;font:17px/1.7 sans-serif;background:#f5f6f8;color:#222}article{background:white;margin:16px 0;padding:22px;border-radius:12px}audio{width:100%}h2{font-size:21px}</style>'
        '<h1>Gold v2 认可音色 · 30 条试听</h1><p>Seed TTS 2.0 · 每类情绪男女各一条。年龄为原始背景，预设音色不保证年龄匹配。厌恶为新增适配试听。</p>'
        + '<p>老年候选：婆婆 2.0 / 幽默大爷 2.0，尚待试听认可。</p>' + "".join(cards) + '</html>')
    if len(plan) > 30:
        page = page.replace('30 条试听', f'{len(plan)} 条音频').replace('每类情绪男女各一条。', '15 类情绪各 100 条。')
        page = page.replace('厌恶为新增适配试听。', '音色规则已通过 smoke 试听。')
        page = page.replace('老年候选：婆婆 2.0 / 幽默大爷 2.0，尚待试听认可。', '老年组：婆婆 2.0 / 幽默大爷 2.0，已通过 smoke 试听；全量逐条人工验收待完成。')
    (output / "index.html").write_text(page)
    return Counter(x["status"] for x in items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=Path("artifacts/emotion_gold_set_v1/emotion_gold_set_v1.gold.jsonl"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--reuse-smoke", type=Path)
    parser.add_argument("--dotenv", type=Path, default=Path("../.env"))
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    maximum = 1500 if args.full else 30
    args.limit = args.limit if args.limit is not None else maximum
    args.output = args.output or Path('artifacts/emotion_gold_set_v1') / ('tts_full1500_gold_v2_voices' if args.full else 'tts_smoke30_gold_v2_voices')
    if not 1 <= args.limit <= maximum or not 1 <= args.workers <= 8:
        parser.error(f"limit must be 1..{maximum}; workers must be 1..8")
    rows = [json.loads(x) for x in args.gold.read_text().splitlines() if x.strip()]
    plan = make_plan(rows, full=args.full)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        old_plan = {r["id"]: r for r in json.loads(plan_path.read_text())}
        for row in plan:
            if (args.output / (row["id"] + ".json")).exists() and old_plan.get(row["id"]) != row:
                raise ValueError("Generated plan changed; use a new output directory")
    atomic_json(plan_path, plan)
    if args.reuse_smoke:
        for row in plan:
            src = args.reuse_smoke / (row['id'] + '.json')
            dst = args.output / src.name
            if not src.exists() or dst.exists():
                continue
            state = json.loads(src.read_text())
            if state.get('status') != 'ok' or state.get('plan_sha256') != digest(row):
                raise ValueError(f"Smoke mismatch: {row['id']}")
            audio = args.reuse_smoke / state['audio_file']
            if probe(audio) != state['audio_qa']:
                raise ValueError(f"Smoke audio mismatch: {row['id']}")
            shutil.copy2(audio, args.output / audio.name)
            atomic_json(dst, {**state, 'reused_from_smoke': True, 'listening_qa': 'user_approved_smoke'})
    report(args.output, plan)
    if not args.generate:
        print(Counter(r["voice_name"] for r in plan))
        return
    key = api_key(args.dotenv)

    def work(row):
        state_path = args.output / (row["id"] + ".json")
        audio_path = args.output / (row["id"] + ".mp3")
        old = json.loads(state_path.read_text()) if state_path.exists() else {}
        if old.get("status") == "ok":
            if old["plan_sha256"] != digest(row) or probe(audio_path) != old["audio_qa"]:
                raise ValueError(f"Cache mismatch: {row['id']}")
            return
        if old and not args.retry_failed:
            raise ValueError(f"Explicit --retry-failed needed: {row['id']}")
        status = {"status": "in_progress", "plan_sha256": digest(row), "attempt": old.get("attempt", 0) + 1}
        atomic_json(state_path, status)
        try:
            synthesize(key, row["text"], row["voice_id"], row["emotion_instruction"], audio_path, 180)
            qa = probe(audio_path)
            if qa["channels"] != 1 or qa["sample_rate"] != 24000:
                raise ValueError(f"Unexpected audio format: {qa}")
            status.update(status="ok", audio_qa=qa, audio_file=audio_path.name, listening_qa="pending")
        except Exception as exc:
            detail = exc.read().decode(errors="replace")[:2000] if isinstance(exc, urllib.error.HTTPError) else str(exc)
            status.update(status="failed_or_uncertain", error=detail.replace(key, "[REDACTED]"))
            atomic_json(state_path, status)
            raise RuntimeError(f"{row['id']}: {status['error']}") from None
        atomic_json(state_path, status)

    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, row): row for row in plan[:args.limit]}
        for completed, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                future.result()
                print(f"OK {row['id']} {row['label']} {row['voice_name']}", flush=True)
            except Exception as exc:
                errors.append(str(exc))
                print(f"ERROR {exc}", flush=True)
            if completed % 25 == 0 or errors:
                report(args.output, plan)
    print(dict(report(args.output, plan)), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
