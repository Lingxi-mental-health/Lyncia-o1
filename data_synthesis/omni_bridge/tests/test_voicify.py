"""voicify 离线测试：fake TTS（无网络、无 key）验证解析/拼接/产物布局。"""

from __future__ import annotations

import asyncio
import json
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from data_pipeline.omni_bridge.voicify import (  # noqa: E402
    SAMPLE_RATE,
    parse_transcript,
    voicify_data_root,
    voicify_session,
)

TRANSCRIPT = """来访者: 你好，我最近总是心慌。
咨询师: 你好，愿意具体说说吗？
来访者：晚上也睡不好。
"""


@dataclass
class _Ref:
    path: str
    format: str = "pcm"
    sample_rate: int = SAMPLE_RATE
    duration_ms: int = 0


class FakeSpeech:
    """把每个字合成 10ms 静音的确定性假 TTS；stt 返回固定文本。"""

    name = "fake"

    def __init__(self, audio_dir: Path):
        self.audio_dir = Path(audio_dir)
        self.calls = []

    async def tts(self, text: str, voice: str):
        self.calls.append((text, voice))
        pcm = b"\x01\x00" * int(SAMPLE_RATE * 0.01) * max(len(text), 1)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        p = self.audio_dir / f"tts_{len(self.calls):04d}.pcm"
        p.write_bytes(pcm)
        return _Ref(path=str(p), duration_ms=10 * len(text))

    async def stt(self, ref):
        return "回环文本"


def test_parse_transcript_both_separators():
    turns = parse_transcript(TRANSCRIPT)
    assert [r for r, _ in turns] == ["client", "counselor", "client"]
    assert turns[2][1] == "晚上也睡不好。"


def test_voicify_session_artifacts(tmp_path):
    sdir = tmp_path / "visitor-x-1_小明" / "session_01"
    sdir.mkdir(parents=True)
    (sdir / "record_anonymized.txt").write_text(TRANSCRIPT, encoding="utf-8")
    speech = FakeSpeech(sdir / "audio")

    meta = asyncio.run(voicify_session(sdir, speech=speech, asr_check=True))
    assert meta["n_turns"] == 3
    # 双音色：client/counselor 各用各的
    voices = {c[1] for c in speech.calls}
    assert len(voices) == 2
    # 逐轮产物 + 拼接 wav
    assert (sdir / "audio" / "001_client.pcm").exists()
    assert (sdir / "audio" / "002_counselor.pcm").exists()
    wav = sdir / "record.wav"
    assert wav.exists()
    with wave.open(str(wav)) as w:
        assert w.getframerate() == SAMPLE_RATE
        assert w.getnchannels() == 1
        assert w.getnframes() > 0
    saved = json.loads((sdir / "voicify_meta.json").read_text(encoding="utf-8"))
    assert saved["turns"][0]["asr_text"] == "回环文本"

    # resume：不重复合成
    n_calls = len(speech.calls)
    meta2 = asyncio.run(voicify_session(sdir, speech=speech))
    assert len(speech.calls) == n_calls
    assert meta2["n_turns"] == 3


def test_voicify_data_root_filters(tmp_path):
    for v, s in (("visitor-a-1_甲", 1), ("visitor-b-2_乙", 1), ("visitor-b-2_乙", 2)):
        sdir = tmp_path / v / f"session_{s:02d}"
        sdir.mkdir(parents=True)
        (sdir / "record_generated.txt").write_text(TRANSCRIPT, encoding="utf-8")
    speech = FakeSpeech(tmp_path / "scratch")

    metas = asyncio.run(voicify_data_root(
        tmp_path, visitors=["b-2"], sessions=[2], speech=speech))
    assert len(metas) == 1
    assert metas[0]["visitor"] == "visitor-b-2_乙"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
