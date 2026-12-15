#!/usr/bin/env python3
"""Build Relax multimodal rows from emotion gold rows plus TTS audio files.

Only the utterance after the final ``>>> 待标注轮`` marker is replaced by an
``<audio>`` placeholder.  The rest of the system/user prompt, assistant gold
answer, and metadata remain unchanged.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


GOLD_LINE_RE = re.compile(r"^gold_(\d+)_.*\.mp3$")
TARGET_RE = re.compile(
    r"(?ms)(>>> 待标注轮[^\n]*\n\[[^\n]+?\]\s*[^:\n]+:\s*)(.+?)\s*$"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--audio-dir", type=Path, required=True)
    ap.add_argument("--audio-root", required=True,
                    help="Path to the same audio directory as seen by inference workers")
    ap.add_argument("--manifest", type=Path,
                    help="Optional TTS manifest; its fields are copied to meta.tts")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    gold = [json.loads(line) for line in args.gold.open(encoding="utf-8") if line.strip()]
    indexed_audio: list[tuple[int, Path, dict]] = []
    if args.manifest:
        manifest = [json.loads(line) for line in args.manifest.open(encoding="utf-8")
                    if line.strip()]
        for item in manifest:
            indexed_audio.append((item["source_gold_line"],
                                  args.audio_dir / item["audio_file"], item))
    else:
        for audio in sorted(args.audio_dir.glob("gold_*.mp3")):
            match = GOLD_LINE_RE.match(audio.name)
            if match:
                indexed_audio.append((int(match.group(1)), audio, {}))
    if not indexed_audio:
        ap.error(f"no gold_<line>_*.mp3 files found under {args.audio_dir}")

    rows = []
    seen_lines = set()
    for line_number, audio, tts_meta in indexed_audio:
        if not 1 <= line_number <= len(gold):
            raise ValueError(f"audio {audio.name} refers to missing gold line {line_number}")
        if line_number in seen_lines:
            raise ValueError(f"duplicate audio for gold line {line_number}")
        seen_lines.add(line_number)
        if not audio.exists() or audio.stat().st_size <= 1024:
            raise ValueError(f"audio is missing or invalid: {audio}")
        row = json.loads(json.dumps(gold[line_number - 1], ensure_ascii=False))
        user = row["messages"][1]
        content = user["content"]
        match = TARGET_RE.search(content)
        if not match:
            raise ValueError(f"cannot locate target utterance in gold line {line_number}")
        original_utterance = match.group(2).strip()
        user["content"] = content[:match.start()] + match.group(1) + "<audio>"
        row["audios"] = [str(Path(args.audio_root) / audio.name)]
        metadata = {
            "provider": "doubao",
            "resource_id": "seed-tts-2.0",
            "source_gold_line": line_number,
            "original_utterance": original_utterance,
        }
        metadata.update(tts_meta)
        row.setdefault("meta", {})["tts"] = metadata
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
