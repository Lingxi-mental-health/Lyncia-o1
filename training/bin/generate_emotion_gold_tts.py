#!/usr/bin/env python3
"""Generate Doubao Seed-TTS 2.0 audio for the emotion gold set.

The command is resumable: valid existing MP3 files are skipped.  A manifest is
rewritten atomically after each completed item so every audio file remains
auditable (voice, gender inference, emotion instruction, and source row).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


TARGET_RE = re.compile(
    r"(?ms)(>>> 待标注轮[^\n]*\n\[[^\n]+?\]\s*[^:\n]+:\s*)(.+?)\s*$"
)

VOICES = {
    "zh_male_m191_uranus_bigtts": ("male", {"焦虑", "恐惧", "困惑", "平静", "无情绪表达", "积极"}),
    "zh_male_ruyaqingnian_uranus_bigtts": ("male", {"焦虑", "恐惧", "羞耻", "内疚", "悲伤", "孤独", "困惑", "平静", "无情绪表达"}),
    "zh_male_ruyayichen_uranus_bigtts": ("male", {"抑郁", "无望", "羞耻", "内疚", "悲伤", "孤独", "困惑", "麻木"}),
    "saturn_zh_male_cixingnansang_tob": ("male", {"愤怒", "恐惧", "悲伤", "抑郁", "无望", "麻木"}),
    "zh_male_shenyeboke_uranus_bigtts": ("male", {"内疚", "悲伤", "抑郁", "无望", "孤独", "麻木"}),
    "saturn_zh_female_chengshujiejie_tob": ("female", {"恐惧", "愤怒", "焦虑", "羞耻", "内疚", "悲伤", "抑郁", "无望", "孤独", "困惑", "麻木"}),
    "zh_female_gaolengyujie_uranus_bigtts": ("female", {"愤怒", "抑郁", "无望", "困惑", "麻木"}),
    "zh_female_wenroushunv_uranus_bigtts": ("female", {"焦虑", "羞耻", "内疚", "悲伤", "孤独", "困惑", "平静", "无情绪表达"}),
    "zh_female_qingxinnvsheng_uranus_bigtts": ("female", {"焦虑", "恐惧", "困惑", "平静", "无情绪表达", "积极"}),
    "zh_female_vv_uranus_bigtts": ("female", {"积极"}),
    "zh_female_xiaohe_uranus_bigtts": ("female", {"积极"}),
    "zh_female_tianmeitaozi_uranus_bigtts": ("female", {"积极"}),
}


def dotenv_value(path: Path, name: str) -> str:
    if not path.exists():
        return ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def target_text(row: dict) -> str:
    match = TARGET_RE.search(row["messages"][1]["content"])
    if not match:
        raise ValueError(f"cannot find target turn: {row.get('meta', {}).get('turn_id')}")
    return match.group(2).strip()


def labels(row: dict) -> list[str]:
    answer = json.loads(row["messages"][2]["content"])
    return [item["label"] for item in answer["emotions"]]


def emotion_instruction(names: list[str]) -> str:
    if names == ["无情绪表达"]:
        return "用中性自然、不带明显情绪的语气说话"
    if names == ["麻木"]:
        return "用麻木平淡、缺少情绪起伏的语气说话"
    joined = names[0] if len(names) == 1 else "、".join(names[:-1]) + "和" + names[-1]
    return f"用{joined}的语气说话"


def infer_gender(row: dict, text: str) -> tuple[str, str]:
    # Explicit self-identification in the target utterance is strongest.
    female_target = re.search(r"我是.{0,12}(?:女性|女生|女孩|女，|女。)", text)
    male_target = re.search(r"我是.{0,12}(?:男性|男生|男孩|男，|男。)", text)
    if female_target and not male_target:
        return "female", "target_self_description"
    if male_target and not female_target:
        return "male", "target_self_description"

    content = row["messages"][1]["content"]
    header = content.split("## 上文", 1)[0]
    match = re.search(r"来访者背景:\s*([^\n]+)", header)
    background = match.group(1) if match else ""
    # Only inspect the opening identity clause; later mentions often describe a
    # partner or parent rather than the client.
    identity = re.split(r"[。；;]", background, maxsplit=1)[0][:80]
    female = bool(re.search(r"(?:\d+\s*(?:周)?岁|中年|青年|未成年)?.{0,8}(?:女性|女生|女孩|女，|女$)", identity))
    male = bool(re.search(r"(?:\d+\s*(?:周)?岁|中年|青年|未成年)?.{0,8}(?:男性|男生|男孩|男，|男$)", identity))
    if female and not male:
        return "female", "client_background"
    if male and not female:
        return "male", "client_background"
    return "unknown", "not_explicit"


def choose_voice(row: dict, line_number: int, names: list[str], gender: str) -> str:
    candidates = [voice for voice, (voice_gender, _) in VOICES.items()
                  if gender == "unknown" or voice_gender == gender]
    # Primary emotion counts twice; remaining labels count once.  This chooses
    # a compatible base timbre without making every row use the same speaker.
    scores = {}
    for voice in candidates:
        supported = VOICES[voice][1]
        scores[voice] = 2 * (names[0] in supported) + sum(name in supported for name in names[1:])
    best = [voice for voice in candidates if scores[voice] == max(scores.values())]
    stable_key = f"{row.get('meta', {}).get('turn_id', line_number)}|{'|'.join(names)}"
    pick = int(hashlib.sha256(stable_key.encode()).hexdigest(), 16) % len(best)
    return sorted(best)[pick]


def synthesize(api_key: str, text: str, voice: str, instruction: str,
               output: Path, timeout: float) -> None:
    body = {
        "user": {"uid": "emotion-sft-gold"},
        "req_params": {
            "text": text,
            "speaker": voice,
            "sample_rate": 24000,
            "audio_params": {
                "format": "mp3", "speech_rate": 0,
                "loudness_rate": 0, "bit_rate": 64000,
            },
            "additions": json.dumps({
                "post_process": {"pitch": 0},
                "disable_markdown_filter": True,
                "enable_latex_tn": False,
                "context_texts": [instruction],
            }),
        },
    }
    request = urllib.request.Request(
        "https://openspeech.bytedance.com/api/v3/tts/unidirectional/sse",
        data=json.dumps(body, ensure_ascii=False).encode(), method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Api-Key": api_key,
            "X-Api-Resource-Id": "seed-tts-2.0",
            "X-Api-Request-Id": str(uuid.uuid4()),
        },
    )
    chunks = []
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:].strip())
            code = event.get("code", 0)
            if code not in (0, 20000000):
                raise RuntimeError(f"Doubao code={code}: {event.get('message', '')}")
            if event.get("data"):
                chunks.append(base64.b64decode(event["data"]))
    if not chunks:
        raise RuntimeError("Doubao returned no audio")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=output.name, suffix=".tmp", dir=output.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(b"".join(chunks))
        os.replace(temp_name, output)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "turn"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dotenv", type=Path, default=Path("../.env"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=90)
    args = ap.parse_args()

    api_key = os.getenv("DOUBAO_API_KEY") or dotenv_value(args.dotenv, "DOUBAO_API_KEY")
    if not api_key:
        ap.error("DOUBAO_API_KEY is missing")
    rows = [json.loads(line) for line in args.gold.open(encoding="utf-8") if line.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    completed: dict[int, dict] = {}
    if args.manifest.exists():
        for line in args.manifest.open(encoding="utf-8"):
            item = json.loads(line)
            completed[item["source_gold_line"]] = item

    def write_manifest() -> None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        temp = args.manifest.with_suffix(args.manifest.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as out:
            for key in sorted(completed):
                out.write(json.dumps(completed[key], ensure_ascii=False) + "\n")
        os.replace(temp, args.manifest)

    def work(item: tuple[int, dict]) -> dict:
        index, row = item
        line_number = index + 1
        text = target_text(row)
        names = labels(row)
        gender, gender_source = infer_gender(row, text)
        voice = choose_voice(row, line_number, names, gender)
        instruction = emotion_instruction(names)
        filename = f"gold_{line_number:03d}_{safe_name(row['meta']['turn_id'])}_{voice}.mp3"
        output = args.output_dir / filename
        previous = completed.get(line_number)
        if previous and output.exists() and output.stat().st_size > 1024:
            return previous
        error = None
        for attempt in range(1, args.retries + 1):
            try:
                synthesize(api_key, text, voice, instruction, output, args.timeout)
                error = None
                break
            except Exception as exc:  # retry transient transport/provider errors
                error = f"{type(exc).__name__}: {exc}"
                if attempt < args.retries:
                    time.sleep(attempt * 2)
        if error:
            raise RuntimeError(f"gold line {line_number}: {error}")
        return {
            "source_gold_line": line_number,
            "turn_id": row["meta"]["turn_id"],
            "audio_file": filename,
            "audio_bytes": output.stat().st_size,
            "voice_id": voice,
            "voice_gender": VOICES[voice][0],
            "inferred_gender": gender,
            "gender_source": gender_source,
            "emotion_labels": names,
            "emotion_instruction": instruction,
            "provider": "doubao",
            "resource_id": "seed-tts-2.0",
            "sample_rate": 24000,
            "format": "mp3",
        }

    pending = [(i, row) for i, row in enumerate(rows)]
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, item): item[0] + 1 for item in pending}
        for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            line_number = futures[future]
            try:
                result = future.result()
                with lock:
                    completed[line_number] = result
                    write_manifest()
                print(f"[{count}/{len(rows)}] gold line {line_number} ok", flush=True)
            except Exception as exc:
                failures.append((line_number, str(exc)))
                print(f"[{count}/{len(rows)}] gold line {line_number} FAILED: {exc}", flush=True)
    if failures:
        print(json.dumps({"failures": failures}, ensure_ascii=False, indent=2))
        return 1
    print(f"complete: {len(completed)} rows -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
