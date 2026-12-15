"""统一样本结构 + 侧车 meta 的读写。

一条 benchmark 题目 = 一个 BenchSample。所有 adapter 都归一到这个结构，
后面的 route / scoring / report 都只认它，不认原始数据集的字段名。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

# 我们 D1 训练用过的公开语料（`mm_data_cook/sft_pipelines/produce_quota.py` 的配额表）。
# benchmark 里若混入同源语料，指标必须单独拆出来报——否则"是否只过拟合了 D1"这个
# 问题会被自己的训练数据回答掉。MMAU 的 speech 情绪题就有 70 条来自 MELD。
TRAINED_CORPORA = {
    "meld": "MELD（D1 训练用过）",
    "crema-d": "CREMA-D（D1 训练用过）",
    "cremad": "CREMA-D（D1 训练用过）",
    "esd": "ESD（D1 训练用过）",
    "ch-sims": "CH-SIMS（D1 训练用过）",
    "chsims": "CH-SIMS（D1 训练用过）",
    "sims": "CH-SIMS（D1 训练用过）",
}


@dataclass
class BenchSample:
    """一道题。

    sample_id   全局唯一键（`<benchmark>/<原始 id>`），预测回连 meta 靠它。
    audio_paths 绝对路径，数量必须与提问里 `<audio>` 占位符个数一致。
    choices     闭集选项原文；空 list 表示开放作答题（本框架当前两个 benchmark 都有选项）。
    answer      金标准，取值必须是 choices 之一（adapter 负责保证）。
    subset      主分组维度（一般是 sub-category），报告按它拆行。
    group       其余分组维度（modality/category/dataset/difficulty…），报告可按任意键拆。
    """

    sample_id: str
    benchmark: str
    audio_paths: list[str]
    question: str
    choices: list[str]
    answer: str
    lang: str = "en"
    subset: str = ""
    group: dict[str, str] = field(default_factory=dict)
    is_emotion: bool = False

    @property
    def train_overlap(self) -> str | None:
        """命中我们训练用过的语料就返回说明串，否则 None。"""
        src = (self.group.get("dataset") or self.group.get("source") or "").strip().lower()
        return TRAINED_CORPORA.get(src)

    def to_meta(self, route: str) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "benchmark": self.benchmark,
            "route": route,
            "question": self.question,
            "choices": list(self.choices),
            "answer": self.answer,
            "lang": self.lang,
            "subset": self.subset,
            "group": dict(self.group),
            "is_emotion": self.is_emotion,
            "train_overlap": self.train_overlap,
            "audio_paths": list(self.audio_paths),
        }


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_raw(path: str | Path) -> list[dict[str, Any]]:
    """读原始标注文件：`.jsonl` 逐行，`.json` 认顶层 list 或 {"data": [...]}。"""
    p = Path(path)
    if p.suffix == ".jsonl":
        return list(read_jsonl(p))
    obj = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        for k in ("data", "samples", "questions"):
            if isinstance(obj.get(k), list):
                return obj[k]
        raise ValueError(f"{p}: 顶层 dict 里找不到 data/samples/questions 列表")
    if not isinstance(obj, list):
        raise ValueError(f"{p}: 期望 list 或 dict，实得 {type(obj).__name__}")
    return obj
