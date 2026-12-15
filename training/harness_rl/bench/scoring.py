"""把模型的自由文本判成对/错。

两个打分器：
  mcq       路 A——从回复里抽选项字母（抽不到再退回选项原文匹配 / MMAR 官方 string_match）
  freetext  路 B——不给选项的自由作答，靠「选项原文命中 → 情绪词典概念 → 判别性 token」
            三级映射回选项；映射不上的记 unmapped，**按错算**，同时单独报映射率。

所有打分器都返回同一个结构，report.py 只认它。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from harness_rl.bench.lexicon import POLARITY, salient_concepts
from harness_rl.bench.routes import LETTERS

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_SPECIALS = re.compile(r"<\|[^|]*\|>")
_WORD = re.compile(r"\b\w+\b")
# 选项文本里到处都是的功能词，不能拿来当判别依据
_STOP = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "and",
    "or",
    "but",
    "not",
    "no",
    "it",
    "its",
    "he",
    "she",
    "they",
    "his",
    "her",
    "their",
    "this",
    "that",
    "these",
    "those",
    "there",
    "then",
    "speaker",
    "person",
    "man",
    "woman",
    "audio",
    "clip",
    "voice",
    "s",
    "t",
}


@dataclass
class Judgement:
    correct: bool
    #: 命中的选项字母（映射不上为空串）
    picked: str = ""
    #: 打分器走到了哪一级（letter/choice_text/string_match/lexicon/token/unmapped/empty）
    method: str = "unmapped"
    mapped: bool = False
    truncated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ 文本预处理 --


def split_think(completion: str) -> tuple[str, str, bool]:
    """拆 `<think>…</think>` 与口语部分。

    推理侧预置了 `<think>\\n`（见 PROJECT_OVERVIEW §4.8），所以 completion 一般以开标签
    起头。返回 (think, spoken, truncated)；truncated=True 表示没等到闭标签就到长度上限，
    这类样本**没有可判的答案**，是长度预算问题而不是能力问题，报告里单列。
    """
    text = _SPECIALS.sub("", completion or "")
    if _THINK_CLOSE in text:
        head, _, tail = text.partition(_THINK_CLOSE)
        return head.replace(_THINK_OPEN, "").strip(), tail.strip(), False
    if _THINK_OPEN in text:
        return text.replace(_THINK_OPEN, "").strip(), "", True
    return "", text.strip(), False


def answer_text(completion: str, fallback_think: bool = False) -> tuple[str, bool]:
    """取用于判分的文本。截断样本可选退回 think 尾部（默认不退，保守计错）。"""
    think, spoken, truncated = split_think(completion)
    if spoken:
        return spoken, truncated
    if fallback_think and think:
        return think[-400:], truncated
    return "", truncated


def tokens(text: str) -> set[str]:
    return {t for t in _WORD.findall((text or "").lower()) if t not in _STOP}


def unique_indices(choices: list[str]) -> list[int]:
    """去重后各选项首次出现的下标。

    MMAU 的 Emotion State summarisation 里有**重复选项**（同一句话在 choices 里出现两次，
    99 条里 14 条如此）。不去重的话：判别性 token 互相抵消 → 全空；选项原文命中 → 两个
    下标同时命中 → 判成"歧义"。整条路 B 会在这批题上白掉。
    """
    seen: dict[str, int] = {}
    for i, c in enumerate(choices):
        seen.setdefault(c.strip().lower(), i)
    return sorted(seen.values())


def same_choice(a: str, b: str) -> bool:
    return (a or "").strip().lower() == (b or "").strip().lower()


def distinctive(choices: list[str]) -> list[set[str]]:
    """每个选项**独有**的 token（其它选项都没有的）。共有词判别不了任何东西。"""
    toks = [tokens(c) for c in choices]
    out = []
    for i, t in enumerate(toks):
        others: set[str] = set()
        for j, u in enumerate(toks):
            if i != j:
                others |= u
        out.append(t - others)
    return out


# ------------------------------------------------------------------ 路 A：MCQ --

_LETTER_PATTERNS = [
    re.compile(
        r"(?:答案|选项|answer|option)\s*(?:is|为|是|:|：)?\s*[\(\[]?([A-Z])(?![A-Za-z])[\)\]\.、,，]?",
        re.I,
    ),
    re.compile(r"^\s*[\(\[]?([A-Z])[\)\]\.、,，]\s"),
    re.compile(r"^\s*[\(\[]?([A-Z])[\)\]\.、,，]?\s*$"),
]
# markdown 强调符会挡住字母匹配（"**D**"），先剥掉
_EMPHASIS = re.compile(r"[*_`#]+")


def extract_letter(text: str, n_choices: int) -> str:
    """从回复里抽选项字母。抽不到返回空串。"""
    if not isinstance(n_choices, int) or not 1 <= n_choices <= len(LETTERS):
        raise ValueError("choices count must be between 1 and 26")
    valid = set(LETTERS[:n_choices])
    text = _EMPHASIS.sub("", text or "").strip()
    for pat in _LETTER_PATTERNS:
        m = pat.search(text or "")
        if m and m.group(1).upper() in valid:
            return m.group(1).upper()
    # 兜底：全文里只出现了唯一一个合法字母（独立成词），才认
    hits = {c for c in re.findall(r"\b([A-Z])\b", text or "") if c in valid}
    return hits.pop() if len(hits) == 1 else ""


def mmar_string_match(pred: str, answer: str, choices: list[str]) -> bool:
    """MMAR 官方 `evaluation.py::string_match` 的等价实现（保证与榜单口径一致）：
    答案 token 全部出现在预测里，且预测不含任何"错误选项独有"的 token。"""
    p = set(_WORD.findall((pred or "").lower()))
    a = set(_WORD.findall((answer or "").lower()))
    if not a or not a.issubset(p):
        return False
    wrong: set[str] = set()
    for c in choices:
        if c.strip() != answer.strip():
            wrong |= set(_WORD.findall(c.lower()))
    return not (p & (wrong - a))


def validate_choices(meta: dict[str, Any]) -> None:
    """Reject malformed benchmark metadata rather than manufacture a score."""
    choices = meta.get("choices")
    if (
        not isinstance(choices, list)
        or not 1 <= len(choices) <= len(LETTERS)
        or any(not isinstance(c, str) or not c.strip() for c in choices)
    ):
        raise ValueError("choices must contain 1–26 nonempty strings")
    answer = meta.get("answer")
    if not isinstance(answer, str) or not any(same_choice(answer, c) for c in choices):
        raise ValueError("answer must be one of choices")


def score_mcq(text: str, meta: dict[str, Any], truncated: bool = False) -> Judgement:
    validate_choices(meta)
    choices: list[str] = meta["choices"]
    answer: str = meta["answer"]
    if not text:
        return Judgement(False, "", "empty", False, truncated)

    # 对错一律按**选项文本**比，不按下标——重复选项时下标不唯一（见 unique_indices）
    letter = extract_letter(text, len(choices))
    if letter:
        idx = LETTERS.index(letter)
        return Judgement(same_choice(choices[idx], answer), letter, "letter", True, truncated)

    # 没吐字母：退回选项原文命中（去重后唯一命中才算）
    idx, method = map_free_to_choice(text, choices)
    if idx >= 0:
        return Judgement(same_choice(choices[idx], answer), LETTERS[idx], method, True, truncated)

    if mmar_string_match(text, answer, choices):
        gold = next((LETTERS[i] for i, c in enumerate(choices) if same_choice(c, answer)), "")
        return Judgement(True, gold, "string_match", True, truncated)
    return Judgement(False, "", "unmapped", False, truncated)


# -------------------------------------------------------------- 路 B：自由作答 --


def map_free_to_choice(text: str, choices: list[str]) -> tuple[int, str]:
    """自由文本 → 选项下标（原始 choices 里的下标）。返回 (idx, method)，-1 = 映射不上。

    重复选项先去重（MMAU 有这毛病），否则一级和三级都会被自己的副本卡死。
    """
    if not text:
        return -1, "empty"
    if not choices:
        return -1, "unmapped"
    keep = unique_indices(choices)
    uniq = [choices[i] for i in keep]
    low = text.lower()

    # 一级：选项原文整串出现，且只有一个
    def contains_choice(choice: str) -> bool:
        phrase = choice.strip().lower()
        if not phrase:
            return False
        if phrase.isascii():
            return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", low) is not None
        return phrase in low

    hit = [k for k, c in enumerate(uniq) if contains_choice(c)]
    if len(hit) == 1:
        return keep[hit[0]], "choice_text"
    if len(hit) > 1:  # 多个都出现：取最长的那个（最具体），长度打平才算歧义
        longest = max(len(uniq[k].strip()) for k in hit)
        top = [k for k in hit if len(uniq[k].strip()) == longest]
        if len(top) == 1:
            return keep[top[0]], "choice_text"

    # 二级：情绪词典概念交集（"很烦躁" ↔ "annoyed"）
    pred_c = salient_concepts(text)
    if pred_c:
        scores = []
        for c in uniq:
            inter = pred_c & salient_concepts(c)
            # 具体情绪权重高于极性兜底，避免 positive/negative 抢走细分情绪
            scores.append(len(inter - POLARITY) * 2 + len(inter & POLARITY))
        best = max(scores)
        if best > 0 and scores.count(best) == 1:
            return keep[scores.index(best)], "lexicon"

    # 三级：判别性 token 重合
    scores = [len(tokens(text) & d) for d in distinctive(uniq)]
    best = max(scores) if scores else 0
    if best > 0 and scores.count(best) == 1:
        return keep[scores.index(best)], "token"
    return -1, "unmapped"


def score_freetext(text: str, meta: dict[str, Any], truncated: bool = False) -> Judgement:
    validate_choices(meta)
    choices: list[str] = meta["choices"]
    answer: str = meta["answer"]
    if not text:
        return Judgement(False, "", "empty", False, truncated)
    idx, method = map_free_to_choice(text, choices)
    if idx < 0:
        return Judgement(False, "", method, False, truncated)
    return Judgement(same_choice(choices[idx], answer), LETTERS[idx], method, True, truncated)


SCORERS = {"mcq": score_mcq, "freetext": score_freetext}


def judge(
    completion: str, meta: dict[str, Any], scorer: str, fallback_think: bool = False
) -> Judgement:
    text, truncated = answer_text(completion, fallback_think)
    return SCORERS[scorer](text, meta, truncated)
