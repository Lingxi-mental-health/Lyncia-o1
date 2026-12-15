"""voicify — 把文本咨询转录合成为双声道音频，供音频维度评测使用。

输入：omnieval 布局的 data_root（``visitor-*/session_NN/record_anonymized.txt``，
每行「来访者:」/「咨询师:」；dynamic run 的 ``record_generated.txt`` 同样适用）。
输出：每个 session 目录下
  * ``audio/NNN_{client|counselor}.pcm`` — 逐轮 TTS（PCM S16LE @16 kHz）
  * ``record.wav``       — 全 session 顺序拼接（含轮间静音），单声道 16 kHz
  * ``voicify_meta.json``— 每轮时长/文件与所用音色

TTS 走 Lyncia-OmniPsychoEval 的 HuoshanSpeech（火山 v3 单向流式，环境变量
``HUOSHAN_API_KEY``）；来访者/咨询师使用两个不同音色以便听觉区分。
``--asr-check`` 时对每轮再走 SAUC ASR 回环并把识别文本写进 meta（质检用）。

依赖注入：``voicify_session(..., speech=)`` 允许传入任意实现
``async tts(text, voice)`` 的对象，测试/离线 mock 无需网络。
"""

from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .paths import add_omnieval_to_syspath

SAMPLE_RATE = 16000
# 双音色：来访者=女声，咨询师=男声（火山大模型音色库）
DEFAULT_CLIENT_VOICE = "zh_female_wanwanxiaohe_moon_bigtts"
DEFAULT_COUNSELOR_VOICE = "zh_male_beijingxiaoye_emo_v2_mars_bigtts"
# 本地 Qwen3-TTS CustomVoice 内置音色（固定 speaker 保证性别/音色一致）
QWEN_CLIENT_VOICE = "vivian"
QWEN_COUNSELOR_VOICE = "ryan"
# 轮与轮之间插入的静音（自然停顿，也帮助评测模型分割说话人）
GAP_MS = 400

_ROLE_PREFIXES = (("来访者", "client"), ("咨询师", "counselor"))


def parse_transcript(text: str) -> List[Tuple[str, str]]:
    """``来访者:/咨询师:`` 逐行转录 → [(role, utterance)]，role ∈ {client,counselor}。"""
    turns: List[Tuple[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for prefix, role in _ROLE_PREFIXES:
            for sep in ("：", ":"):
                if line.startswith(prefix + sep):
                    turns.append((role, line[len(prefix) + len(sep):].strip()))
                    break
            else:
                continue
            break
    return turns


def _build_speech(audio_dir: Path, provider: str = "huoshan") -> Any:
    add_omnieval_to_syspath()
    block = {
        "audio_dir": str(audio_dir),
        "output_format": "pcm",
        "sample_rate": SAMPLE_RATE,
    }
    if provider == "qwen_local":
        from omnieval.dynamic.providers.speech_qwen_local import QwenLocalSpeech

        return QwenLocalSpeech(block)
    from omnieval.dynamic.providers.speech_huoshan import HuoshanSpeech

    return HuoshanSpeech(block)


def write_wav(path: Path, pcm: bytes, sample_rate: int = SAMPLE_RATE) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)


async def voicify_session(
    session_dir: Path,
    *,
    speech: Any = None,
    speech_provider: str = "huoshan",
    client_voice: str = DEFAULT_CLIENT_VOICE,
    counselor_voice: str = DEFAULT_COUNSELOR_VOICE,
    asr_check: bool = False,
    resume: bool = True,
) -> Dict[str, Any]:
    """合成一个 session；返回 meta dict（并写入 voicify_meta.json）。"""
    session_dir = Path(session_dir)
    transcript = None
    for name in ("record_anonymized.txt", "record_generated.txt"):
        cand = session_dir / name
        if cand.exists():
            transcript = cand
            break
    if transcript is None:
        raise FileNotFoundError(f"no transcript under {session_dir}")

    meta_path = session_dir / "voicify_meta.json"
    record_wav = session_dir / "record.wav"
    if resume and meta_path.exists() and record_wav.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    audio_dir = session_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    if speech is None:
        speech = _build_speech(audio_dir, speech_provider)

    turns = parse_transcript(transcript.read_text(encoding="utf-8"))
    gap = b"\x00\x00" * int(SAMPLE_RATE * GAP_MS / 1000)
    combined = bytearray()
    turn_meta: List[Dict[str, Any]] = []
    # （…）舞台指示是 meta 信息：辅助合成（HuoshanSpeech 内部映射情绪/静音），
    # 但绝不读出；这里同步剥离用于 meta 记录与字符计数。
    add_omnieval_to_syspath()
    from omnieval.dynamic.providers.speech_huoshan import split_stage_directions

    for i, (role, utterance) in enumerate(turns, start=1):
        if not utterance:
            continue
        clean, directions = split_stage_directions(utterance)
        if not clean:
            continue
        voice = client_voice if role == "client" else counselor_voice
        ref = await speech.tts(utterance, voice)
        if ref is None:
            continue
        pcm = Path(ref.path).read_bytes()
        # 逐轮落盘为稳定文件名（TTS 产物名随机）
        turn_path = audio_dir / f"{i:03d}_{role}.pcm"
        Path(ref.path).rename(turn_path)
        if combined:
            combined += gap
        combined += pcm
        entry: Dict[str, Any] = {
            "turn": i, "role": role, "voice": voice,
            "path": str(turn_path.relative_to(session_dir)),
            "duration_ms": int(len(pcm) / 2 / SAMPLE_RATE * 1000),
            "chars": len(clean),
        }
        if directions:
            entry["directions"] = directions
        if asr_check:
            ref2 = type(ref)(path=str(turn_path), format="pcm",
                             sample_rate=SAMPLE_RATE, duration_ms=entry["duration_ms"])
            # 质检 fail-soft：服务端偶发错误（如 55000000）重试一次后记录，不中断合成
            for attempt in (1, 2):
                try:
                    entry["asr_text"] = await speech.stt(ref2)
                    entry.pop("asr_error", None)
                    break
                except Exception as exc:
                    entry["asr_error"] = f"{type(exc).__name__}: {exc}"
                    if attempt == 1:
                        await asyncio.sleep(2)
        turn_meta.append(entry)

    write_wav(record_wav, bytes(combined))
    meta = {
        "session_dir": str(session_dir),
        "transcript": transcript.name,
        "sample_rate": SAMPLE_RATE,
        "gap_ms": GAP_MS,
        "n_turns": len(turn_meta),
        "total_duration_ms": int(len(combined) / 2 / SAMPLE_RATE * 1000),
        "record_wav": record_wav.name,
        "client_voice": client_voice,
        "counselor_voice": counselor_voice,
        "turns": turn_meta,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    return meta


async def voicify_data_root(
    data_root: Path,
    *,
    visitors: Optional[List[str]] = None,
    sessions: Optional[List[int]] = None,
    speech: Any = None,
    speech_provider: str = "huoshan",
    client_voice: str = DEFAULT_CLIENT_VOICE,
    counselor_voice: str = DEFAULT_COUNSELOR_VOICE,
    asr_check: bool = False,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    """对 data_root 下（可筛选的）所有 visitor/session 逐个合成。"""
    data_root = Path(data_root)
    out: List[Dict[str, Any]] = []
    for vdir in sorted(data_root.glob("visitor-*")):
        if visitors and not any(sel in vdir.name for sel in visitors):
            continue
        for sdir in sorted(vdir.glob("session_*")):
            try:
                sidx = int(sdir.name.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if sessions and sidx not in sessions:
                continue
            meta = await voicify_session(
                sdir, speech=speech, speech_provider=speech_provider,
                client_voice=client_voice,
                counselor_voice=counselor_voice, asr_check=asr_check,
                resume=resume)
            meta["visitor"] = vdir.name
            out.append(meta)
    return out


def cmd_voicify(args: Any) -> int:
    provider = getattr(args, "speech", "huoshan") or "huoshan"
    client_voice, counselor_voice = args.client_voice, args.counselor_voice
    # 换到本地 Qwen3-TTS 时，如仍是火山默认音色则自动映射到 CustomVoice 内置音色
    if provider == "qwen_local":
        if client_voice == DEFAULT_CLIENT_VOICE:
            client_voice = QWEN_CLIENT_VOICE
        if counselor_voice == DEFAULT_COUNSELOR_VOICE:
            counselor_voice = QWEN_COUNSELOR_VOICE
    results = asyncio.run(voicify_data_root(
        Path(args.data_root),
        visitors=args.visitors,
        sessions=args.sessions,
        speech_provider=provider,
        client_voice=client_voice,
        counselor_voice=counselor_voice,
        asr_check=args.asr_check,
        resume=not args.overwrite,
    ))
    total_ms = sum(m.get("total_duration_ms", 0) for m in results)
    print(json.dumps({
        "sessions": len(results),
        "total_audio_minutes": round(total_ms / 60000, 2),
        "outputs": [f'{m.get("visitor")}/{Path(m["session_dir"]).name}/{m["record_wav"]}'
                    for m in results],
    }, ensure_ascii=False, indent=2))
    return 0 if results else 1
