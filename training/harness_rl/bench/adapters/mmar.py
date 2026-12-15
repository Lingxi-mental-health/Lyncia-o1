"""MMAR（NeurIPS 2025）适配器。

数据：https://github.com/ddlBoJack/MMAR （标注 `MMAR-meta.jsonl`，1000 题）
     音频 https://huggingface.co/datasets/BoJack/MMAR

原始字段（2026-08 核对）：
    id, audio_path("./audio/xxx.wav"), question, choices[list], answer(选项原文),
    modality(speech/music/sound/mix-*), category(Signal/Perception/Semantic/Cultural Layer),
    sub-category, language(en/zh/…, 可为 null), source, url, timestamp,
    thinking(参考推理), cue[list], rubric[list]  ← 后三个本框架不用（rubric 打分要 GPT judge）

情绪相关子集：sub-category == "Emotion and Intention"，全量 60 条，其中 54 条含语音。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness_rl.bench.adapters.base import BenchAdapter, register
from harness_rl.bench.sample import BenchSample
from harness_rl.bench.scoring import validate_choices
from harness_rl.util.atomic_io import contained_path


@register
class MMARAdapter(BenchAdapter):
    name = "mmar"
    meta_candidates = ("MMAR-meta.jsonl", "MMAR-meta.json", "meta.jsonl")
    emotion_subsets = frozenset({"Emotion and Intention"})
    speech_key = "modality"
    speech_values = frozenset({"speech"})  # 子串判定，覆盖 mix-*-speech

    def parse(self, raw: dict[str, Any], data_root: Path) -> BenchSample | None:
        choices = raw.get("choices")
        answer = raw.get("answer")
        rel = raw.get("audio_path")
        if not choices or answer is None or not rel:
            return None
        validate_choices({"choices": choices, "answer": answer})
        choices = list(choices)
        if raw.get("id") is None:
            raise ValueError("Benchmark sample is missing its ID")
        sub = str(raw.get("sub-category") or "")
        return BenchSample(
            sample_id=f"mmar/{raw.get('id')}",
            benchmark=self.name,
            # 标注里是 "./audio/xxx.wav" 这种相对路径，统一成绝对路径（推理跨节点要 NFS 绝对路径）
            audio_paths=[str(contained_path(data_root, str(rel)))],
            question=str(raw.get("question") or "").strip(),
            choices=choices,
            answer=str(answer),
            lang=(str(raw.get("language")).split("|")[0] if raw.get("language") else "en"),
            subset=sub,
            group={
                "modality": str(raw.get("modality") or ""),
                "category": str(raw.get("category") or ""),
                "source": str(raw.get("source") or ""),
                "language": str(raw.get("language") or "en"),
            },
            is_emotion=sub in self.emotion_subsets,
        )
