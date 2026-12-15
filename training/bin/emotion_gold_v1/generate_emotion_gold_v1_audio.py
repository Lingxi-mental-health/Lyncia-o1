#!/usr/bin/env python3
"""Generate a reproducible Seed Audio 1.0 listening pilot without preset voices."""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.request
import uuid

ENDPOINT = "https://openspeech.bytedance.com/api/v3/tts/create"
MODEL = "seed-audio-1.0"
VERSION = "age-gender-emotion-v1"
AGES = ["13-17", "18-24", "25-39", "40-59", "60+"]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def select_pilot(rows):
    selected = []
    for i, label in enumerate(sorted({r["label"] for r in rows})):
        for j, gender in enumerate(("female", "male")):
            age_group = AGES[(2 * i + j) % len(AGES)]
            candidates = [r for r in rows if r["label"] == label
                          and r["speaker"]["gender"] == gender
                          and r["speaker"]["age_group"] == age_group]
            if not candidates:
                raise ValueError(f"Missing stratum: {label}/{gender}/{age_group}")
            selected.append(min(candidates, key=lambda r: digest(["pilot30-v1", r["id"]])))
    if len(selected) != 30 or len({r["id"] for r in selected}) != 30:
        raise ValueError("Expected 15 labels and 30 unique pilot rows")
    return selected


def make_payload(row):
    speaker = row["speaker"]
    gender = {"female": "女性", "male": "男性"}[speaker["gender"]]
    emotion = row["label"]
    delivery = {
        "无情绪表达": "中性自然，没有明显情绪倾向",
        "麻木": "麻木、情感迟钝，语调起伏较少，仍然自然清楚",
        "平静": "平静、安稳、自然",
    }.get(emotion, f"自然表达{emotion}情绪，不夸张表演")
    prompt = (
        f"生成一段单人普通话口语录音。说话者是一位{speaker['age']}岁的{gender}，"
        f"声音符合其年龄和性别。说话方式：{delivery}。"
        "只有这位说话者的干净人声，无背景音乐、环境音效或其他人的声音。"
        "只说下面的台词，逐字保留原文，不增加、删减或改写，不朗读这些说明或台词标记。"
        "按照标点自然停顿，说完即结束。\n<台词>\n" + row["text"] + "\n</台词>"
    )
    if len(prompt) > 3000:
        raise ValueError(f"Prompt too long: {row['id']}")
    return {"model": MODEL, "text_prompt": prompt,
            "audio_config": {"format": "mp3", "sample_rate": 24000,
                             "enable_subtitle": True}}


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def probe(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                             "-of", "json", str(path)], capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    duration = float(info["format"]["duration"])
    if len(streams) != 1 or not 0 < duration <= 121:
        raise ValueError("Invalid audio stream or duration")
    return {"duration_seconds": duration, "sample_rate": int(streams[0]["sample_rate"]),
            "channels": streams[0]["channels"], "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def api_key(dotenv):
    key = os.getenv("DOUBAO_API_KEY")
    if not key and dotenv.exists():
        for line in dotenv.read_text().splitlines():
            if line.startswith("DOUBAO_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise ValueError("DOUBAO_API_KEY is missing")
    return key


def render_index(output, plan):
    cards = []
    manifest = []
    for item in plan:
        status_file = output / (item["id"] + ".json")
        status = json.loads(status_file.read_text()) if status_file.exists() else {"status": "pending"}
        manifest.append({**item, **status})
        audio = f'<audio controls preload="none" src="{html.escape(item["id"])}.mp3"></audio>' if status.get("status") == "ok" else ""
        cards.append(f'<article><h2>{html.escape(item["label"])} · {html.escape(item["id"])}</h2>'
                     f'<p>{item["speaker"]["age"]} 岁 / {html.escape(item["speaker"]["gender"])}</p>'
                     f'<p>{html.escape(item["text"])}</p>{audio}<p>状态：{html.escape(status["status"])}</p>'
                     '<p>试听检查：原文一致 · 年龄与性别 · 情绪自然 · 无多余声音</p></article>')
    (output / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manifest))
    (output / "index.html").write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Gold 30 条试听</title>'
        '<style>body{max-width:900px;margin:40px auto;font:17px/1.7 sans-serif;background:#f6f7f9;color:#222}article{background:white;padding:20px;margin:18px 0;border-radius:12px}audio{width:100%}h2{font-size:20px}</style>'
        '<h1>Emotion Gold · 30 条试听</h1><p>Seed Audio 1.0 · 年龄、性别和情绪描述生成 · 等待人工试听验收</p>' + "".join(cards) + '</html>')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=Path("artifacts/emotion_gold_set_v1/emotion_gold_set_v1.gold.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/emotion_gold_set_v1/audio_pilot30_seed_audio_v1"))
    parser.add_argument("--dotenv", type=Path, default=Path("../.env"))
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--retry-failed", action="store_true", help="Explicitly retry failed/uncertain requests; may bill twice")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.gold.read_text().splitlines() if line.strip()]
    plan = [{"id": r["id"], "text": r["text"], "label": r["label"], "speaker": r["speaker"],
             "split_group": r["split_group"], "source_sha256": digest(r), "prompt_version": VERSION,
             "payload": make_payload(r)} for r in select_pilot(rows)]
    args.output.mkdir(parents=True, exist_ok=True)
    plan_file = args.output / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("Plan changed; use a new output directory")
    atomic_json(plan_file, plan)
    render_index(args.output, plan)
    if not args.generate:
        print(f"Prepared {len(plan)} rows: {args.output}")
        return
    key = api_key(args.dotenv)
    for item in plan[:args.limit]:
        status_file = args.output / (item["id"] + ".json")
        audio_file = args.output / (item["id"] + ".mp3")
        old = json.loads(status_file.read_text()) if status_file.exists() else {}
        if old.get("status") == "ok":
            if old["request_sha256"] != digest(item["payload"]) or probe(audio_file) != old["audio_qa"]:
                raise ValueError(f"Cached audio mismatch: {item['id']}")
            continue
        if old and not args.retry_failed:
            raise ValueError(f"Prior {old['status']} request requires explicit --retry-failed: {item['id']}")
        status = {"status": "in_progress", "provider": "doubao", "model": MODEL,
                  "request_id": str(uuid.uuid4()), "request_sha256": digest(item["payload"]),
                  "attempt": old.get("attempt", 0) + 1}
        atomic_json(status_file, status)
        print(f"Generating {item['id']} ({item['label']})", flush=True)
        try:
            req = urllib.request.Request(ENDPOINT, data=json.dumps(item["payload"], ensure_ascii=False).encode(),
                headers={"Content-Type": "application/json", "X-Api-Key": key,
                         "X-Api-Request-Id": status["request_id"]})
            with urllib.request.urlopen(req, timeout=300) as response:
                result = json.load(response)
                status["log_id"] = response.headers.get("X-Tt-Logid")
            if not result.get("audio"):
                raise ValueError(f"No audio: {result.get('code')} {result.get('message')}")
            tmp = audio_file.with_suffix(".tmp.mp3")
            tmp.write_bytes(base64.b64decode(result["audio"], validate=True))
            status["audio_qa"] = probe(tmp)
            tmp.replace(audio_file)
            status.update(status="ok", audio_file=audio_file.name,
                          duration=result.get("duration"), original_duration=result.get("original_duration"),
                          subtitle=result.get("subtitle"), listening_qa="pending")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").replace(key, "[REDACTED]")[:2000]
            status.update(status="failed_or_uncertain", http_status=exc.code,
                          log_id=exc.headers.get("X-Tt-Logid"), error=detail)
            atomic_json(status_file, status)
            render_index(args.output, plan)
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from None
        except Exception as exc:
            status.update(status="failed_or_uncertain", error=f"{type(exc).__name__}: {exc}")
            atomic_json(status_file, status)
            render_index(args.output, plan)
            raise
        atomic_json(status_file, status)
        render_index(args.output, plan)
    print("Generation complete; human listening QA pending", flush=True)


if __name__ == "__main__":
    main()
