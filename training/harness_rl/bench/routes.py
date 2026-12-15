"""提问方式（route）——同一道题的两种问法，对应调研文档 §3.4 的路 A / 路 B。

路 A `a_mcq`   给出选项、要求只吐一个字母。**可与公开榜单对齐**，但离我们的训练
               分布远（SFT 从没这样训过），测出来的一部分是"指令服从"而不是情绪感知。
路 B `b_free`  不给选项、自由作答，事后把自由文本映射回选项。**贴近训练分布**，
               与我们现有 D1 关键词命中口径同源，用于"是否只过拟合 D1"的内部诊断。
路 B' `b_d1style` 情绪题额外换成 D1 训练时的原句提问（逐字取自
               `mm_data_cook/sft_pipelines/d1_speech.py::USER_INSTR_ZH/EN`），
               是"完全回到训练分布"的上界参照；非情绪题自动退化成 b_free。

两条路都跑、分开报——单看任何一条都会误判。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from harness_rl.bench.sample import BenchSample

#: 选项字母表（本框架只处理 ≤26 选项）
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# D1 训练时的提问，逐字保持一致——改这两行等于改"训练分布参照"的定义。
D1_INSTR_ZH = "TA 说这段话的时候，是什么情绪？语气里能听出什么？"
D1_INSTR_EN = "What's the emotion when they say this? What can I hear in their tone?"

_A_TAIL = {
    "en": "Answer with a single option letter (e.g. A) and nothing else.",
    "zh": "只输出一个选项字母（如 A），不要输出其它内容。",
}
_B_TAIL = {
    "en": "Answer in one or two sentences. Do not list options.",
    "zh": "用一到两句话回答，不要罗列选项。",
}


def resolve_lang(sample: BenchSample, instr_lang: str) -> str:
    """指令语言。auto = 跟音频语种走（MMAR 有中文音频），其余按显式指定。"""
    if instr_lang in ("zh", "en"):
        return instr_lang
    return "zh" if str(sample.lang).lower().startswith("zh") else "en"


def render_choices(choices: list[str]) -> str:
    return "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))


def gold_letter(sample: BenchSample) -> str:
    """金标准选项的字母；答案不在 choices 里（脏数据）时返回空串。"""
    for i, c in enumerate(sample.choices):
        if c.strip() == sample.answer.strip():
            return LETTERS[i]
    return ""


@dataclass(frozen=True)
class Route:
    name: str
    #: 生成 user 消息正文（不含 `<audio>` 前缀，前缀由 builder 统一加）
    build_question: Callable[[BenchSample, str], str]
    #: 参考答案（写进 messages 末条 assistant，仅供人看/对齐，打分只认 meta）
    build_reference: Callable[[BenchSample], str]
    #: 打分器名，见 scoring.py
    scorer: str


def _a_mcq(s: BenchSample, lang: str) -> str:
    return f"{s.question}\n{render_choices(s.choices)}\n{_A_TAIL[lang]}"


def _b_free(s: BenchSample, lang: str) -> str:
    return f"{s.question}\n{_B_TAIL[lang]}"


def _b_d1style(s: BenchSample, lang: str) -> str:
    # 情绪题才换成训练原句；非情绪题换了就问非所答，退回 b_free
    if not s.is_emotion:
        return _b_free(s, lang)
    return D1_INSTR_ZH if lang == "zh" else D1_INSTR_EN


ROUTES: dict[str, Route] = {
    r.name: r
    for r in [
        Route("a_mcq", _a_mcq, lambda s: f"{gold_letter(s)}. {s.answer}".lstrip(". "), "mcq"),
        Route("b_free", _b_free, lambda s: s.answer, "freetext"),
        Route("b_d1style", _b_d1style, lambda s: s.answer, "freetext"),
    ]
}


def get_route(name: str) -> Route:
    if name not in ROUTES:
        raise KeyError(f"未知 route：{name}（可选：{sorted(ROUTES)}）")
    return ROUTES[name]
