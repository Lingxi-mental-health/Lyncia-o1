"""MMAU 适配器（test-mini 1000 题带答案；test 9000 题无答案，只能提交 HF Space）。

数据：https://github.com/Sakshi113/MMAU （`mmau-test-mini.json`，顶层 list）
     音频随仓库发布的 test-mini-audios 压缩包

原始字段（2026-08 核对）：
    id, audio_id("./test-mini-audios/<id>.wav"), question, choices[list],
    answer(选项原文), dataset(AudioSet/meld/iemocap/mustard/…), task(sound/music/speech),
    split, category(Reasoning/Information Extraction), sub-category, difficulty

情绪相关子集（speech 三项 + music 一项，共 132 条）：
    Emotion State summarisation 44 / Dissonant Emotion Interpretation 35 /
    Emotion Flip Detection 20 / Emotional Tone Interpretation 33（music，非语音）

**训练重叠警告**：speech 题里 70 条来自 MELD，而 MELD 是我们 D1 的训练语料。
`BenchSample.train_overlap` 会自动标出来，报告里必须单独拆开看。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness_rl.bench.adapters.base import BenchAdapter, register
from harness_rl.bench.sample import BenchSample
from harness_rl.bench.scoring import validate_choices
from harness_rl.util.atomic_io import contained_path


@register
class MMAUAdapter(BenchAdapter):
    name = "mmau"
    meta_candidates = ("mmau-test-mini.json", "mmau-test.json", "mmau-test-mini.jsonl")
    emotion_subsets = frozenset(
        {
            "Emotion State summarisation",
            "Dissonant Emotion Interpretation",
            "Emotion Flip Detection",
            "Emotional Tone Interpretation",  # music 情绪，--subset speech_emotion 会自动排除
        }
    )
    speech_key = "task"
    speech_values = frozenset({"speech"})

    def parse(self, raw: dict[str, Any], data_root: Path) -> BenchSample | None:
        choices = raw.get("choices")
        rel = raw.get("audio_id")
        answer = raw.get("answer")
        # test 切分没有 answer（答案不公开），此时跳过——本框架只做本地可打分的评测
        if not choices or not rel or answer is None:
            return None
        validate_choices({"choices": choices, "answer": answer})
        choices = list(choices)
        if raw.get("id") is None:
            raise ValueError("Benchmark sample is missing its ID")
        sub = str(raw.get("sub-category") or "")
        return BenchSample(
            sample_id=f"mmau/{raw.get('id')}",
            benchmark=self.name,
            audio_paths=[str(contained_path(data_root, str(rel)))],
            question=str(raw.get("question") or "").strip(),
            choices=choices,
            answer=str(answer),
            lang="en",  # MMAU 无 language 字段，全英文
            subset=sub,
            group={
                "task": str(raw.get("task") or ""),
                "category": str(raw.get("category") or ""),
                "dataset": str(raw.get("dataset") or ""),
                "difficulty": str(raw.get("difficulty") or ""),
                "split": str(raw.get("split") or ""),
            },
            is_emotion=sub in self.emotion_subsets,
        )
