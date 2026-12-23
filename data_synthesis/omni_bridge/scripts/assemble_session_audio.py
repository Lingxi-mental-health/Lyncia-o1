"""把 dynamic 语音轨 session 的逐轮真实音频拼接成 record.wav（供音频维度评测）。

语音轨 run 里：来访者轮 = 本地 Qwen3-TTS 的 16k PCM；咨询师轮 = realtime API
原生返回的 24k PCM（这正是「咨询师语音必须来自 API 而非 TTS」的要求）。
本脚本按 events.jsonl 的轮次顺序读取两侧 audio_ref，统一重采样到 16k、
轮间插入静音后写出单声道 record.wav + assemble_meta.json。

用法：
  python -m data_pipeline.omni_bridge.scripts.assemble_session_audio --data-root <run_dir> [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List

PACKAGE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE_DIR.parents[1]))

from data_pipeline.omni_bridge.paths import add_omnieval_to_syspath  # noqa: E402

add_omnieval_to_syspath()

from omnieval.dynamic.providers.speech_qwen_local import resample_pcm_s16le  # noqa: E402

SAMPLE_RATE = 16000
GAP_MS = 400


def _read_pcm(path: Path) -> bytes:
    data = path.read_bytes()
    if data[:4] == b"RIFF":
        idx = data.find(b"data")
        return data[idx + 8:] if idx >= 0 else b""
    return data


def assemble_session(session_dir: Path, overwrite: bool = False) -> Dict[str, Any] | None:
    events_path = session_dir / "events.jsonl"
    record_wav = session_dir / "record.wav"
    if not events_path.exists():
        return None
    if record_wav.exists() and not overwrite:
        return {"session_dir": str(session_dir), "skipped": True}

    combined = bytearray()
    gap = b"\x00\x00" * int(SAMPLE_RATE * GAP_MS / 1000)
    turns: List[Dict[str, Any]] = []
    for line in events_path.read_text(encoding="utf-8").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") not in ("visitor_turn", "counselor_turn"):
            continue
        ref = ev.get("audio_ref") or {}
        path = ref.get("path")
        if not path:
            continue
        p = Path(path)
        if not p.is_absolute():
            p = session_dir / path
        if not p.exists():
            # 路径可能记录为生成时的绝对路径；回退到 audio/<basename>
            alt = session_dir / "audio" / p.name
            if not alt.exists():
                continue
            p = alt
        pcm = _read_pcm(p)
        rate = int(ref.get("sample_rate") or SAMPLE_RATE)
        pcm = resample_pcm_s16le(pcm, rate, SAMPLE_RATE)
        if combined:
            combined += gap
        combined += pcm
        turns.append({
            "seq": ev.get("seq"), "type": ev["type"],
            "path": str(p), "src_rate": rate,
            "duration_ms": int(len(pcm) / 2 / SAMPLE_RATE * 1000),
        })

    if not combined:
        return None
    with wave.open(str(record_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(bytes(combined))
    meta = {
        "session_dir": str(session_dir),
        "sample_rate": SAMPLE_RATE,
        "gap_ms": GAP_MS,
        "n_turns": len(turns),
        "total_duration_ms": int(len(combined) / 2 / SAMPLE_RATE * 1000),
        "turns": turns,
    }
    (session_dir / "assemble_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = []
    for sdir in sorted(Path(args.data_root).glob("visitor-*/session_*")):
        if not sdir.is_dir():
            continue
        meta = assemble_session(sdir, overwrite=args.overwrite)
        if meta:
            out.append({k: meta[k] for k in ("session_dir",) if k in meta} |
                       {"n_turns": meta.get("n_turns"),
                        "minutes": round((meta.get("total_duration_ms") or 0) / 60000, 2),
                        "skipped": meta.get("skipped", False)})
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out else 1


if __name__ == "__main__":
    raise SystemExit(main())
