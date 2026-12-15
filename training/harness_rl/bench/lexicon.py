"""情绪词典：中英表层词 → 情绪概念 id。

路 B 的模型输出是自由文本，要判对错必须先把它映射回选项。选项本身也是自然语言
（"Frustrated" / "She is annoyed at first then calms down"），所以两边都过这张表，
比字符串包含稳得多——模型说"很烦躁"、选项写 "annoyed" 也能对上。

概念粒度对齐三处口径：Ekman 六/七类、我们 D1 打分表（`score_val_predictions.py::EMO_KW`）、
RL 线的 9 类咨询情绪闭集（`harness_rl/schema/closed_sets.py::EMOTIONS`）。
中文别名会在 import 时从 closed_sets 自动并进来（该模块不在时静默跳过，保持本包可移植）。
"""

from __future__ import annotations

import re

# concept id -> 表层词（小写；中文按子串匹配，英文按词边界匹配）
LEXICON: dict[str, list[str]] = {
    "anger": [
        "angry",
        "anger",
        "annoyed",
        "annoyance",
        "irritated",
        "irritation",
        "mad",
        "furious",
        "rage",
        "outraged",
        "resentful",
        "indignant",
        "hostile",
        "愤怒",
        "生气",
        "恼火",
        "恼怒",
        "气愤",
        "烦躁",
        "怨恨",
        "不满",
        "火大",
        "抵触",
    ],
    "disgust": [
        "disgust",
        "disgusted",
        "revulsion",
        "repulsed",
        "contempt",
        "contemptuous",
        "厌恶",
        "恶心",
        "嫌弃",
        "反感",
        "鄙夷",
        "轻蔑",
    ],
    "fear": [
        "fear",
        "afraid",
        "scared",
        "frightened",
        "terrified",
        "panic",
        "panicked",
        "apprehensive",
        "恐惧",
        "害怕",
        "惊恐",
        "恐慌",
        "畏惧",
        "戒备",
    ],
    "anxiety": [
        "anxious",
        "anxiety",
        "nervous",
        "nervousness",
        "worried",
        "worry",
        "uneasy",
        "tense",
        "stressed",
        "焦虑",
        "紧张",
        "担忧",
        "担心",
        "不安",
        "心慌",
        "着急",
        "焦躁",
        "紧绷",
        "顾虑",
        "压力",
    ],
    "happy": [
        "happy",
        "happiness",
        "joy",
        "joyful",
        "cheerful",
        "glad",
        "delighted",
        "pleased",
        "excited",
        "excitement",
        "elated",
        "enthusiastic",
        "amused",
        "开心",
        "高兴",
        "快乐",
        "愉快",
        "喜悦",
        "兴奋",
        "欣喜",
        "雀跃",
    ],
    "positive": [
        "positive",
        "optimistic",
        "hopeful",
        "hope",
        "encouraged",
        "confident",
        "proud",
        "pride",
        "grateful",
        "relieved",
        "relief",
        "affection",
        "warm",
        "正面",
        "积极",
        "正向",
        "希望",
        "期待",
        "轻松",
        "振奋",
        "信心",
        "自豪",
        "感激",
        "释然",
        "温暖",
    ],
    "sad": [
        "sad",
        "sadness",
        "unhappy",
        "sorrow",
        "sorrowful",
        "upset",
        "hurt",
        "disappointed",
        "disappointment",
        "grief",
        "melancholy",
        "down",
        "悲伤",
        "难过",
        "伤心",
        "哀伤",
        "委屈",
        "失落",
        "遗憾",
        "低落",
        "沮丧",
        "失望",
    ],
    "depression": [
        "depressed",
        "depression",
        "hopeless",
        "despair",
        "despairing",
        "抑郁",
        "消沉",
        "郁闷",
        "绝望",
        "无望",
        "疲惫无力",
    ],
    "shame": [
        "ashamed",
        "shame",
        "embarrassed",
        "embarrassment",
        "guilty",
        "guilt",
        "humiliated",
        "羞耻",
        "羞愧",
        "内疚",
        "自责",
        "丢脸",
        "尴尬",
        "愧疚",
        "羞赧",
    ],
    "numb": [
        "numb",
        "numbness",
        "empty",
        "detached",
        "dissociated",
        "indifferent",
        "apathetic",
        "麻木",
        "空虚",
        "疏离",
        "冷漠",
        "无感",
        "解离",
        "提不起",
    ],
    "neutral": [
        "neutral",
        "calm",
        "composed",
        "flat",
        "matter-of-fact",
        "even-toned",
        "平静",
        "中性",
        "平和",
        "平淡",
        "冷静",
        "从容",
        "稳定",
        "放松",
        "坦然",
    ],
    "surprise": [
        "surprised",
        "surprise",
        "astonished",
        "shocked",
        "startled",
        "amazed",
        "惊讶",
        "吃惊",
        "诧异",
        "意外",
        "震惊",
        "惊喜",
    ],
    "confusion": [
        "confused",
        "confusion",
        "puzzled",
        "unsure",
        "hesitant",
        "doubtful",
        "困惑",
        "迷茫",
        "疑惑",
        "犹豫",
        "不确定",
    ],
    "sarcasm": [
        "sarcastic",
        "sarcasm",
        "ironic",
        "irony",
        "mocking",
        "teasing",
        "sardonic",
        "讽刺",
        "反讽",
        "挖苦",
        "嘲讽",
        "调侃",
        "阴阳怪气",
    ],
    "boredom": ["bored", "boredom", "uninterested", "无聊", "厌倦", "乏味"],
    "sympathy": [
        "sympathetic",
        "sympathy",
        "empathetic",
        "empathy",
        "concerned",
        "caring",
        "同情",
        "共情",
        "关切",
        "体谅",
    ],
    "negative": ["negative", "负面", "消极", "负向"],
}

# 极性概念不该和具体情绪互斥打架：只有当选项里找不到具体情绪时才用它们兜底。
POLARITY = {"positive", "negative", "neutral"}

try:  # 与 RL 线闭集共用中文别名，避免两处词表漂移
    from harness_rl.schema.closed_sets import EMOTIONS as _CLOSED

    _CLOSED_TO_CONCEPT = {
        "焦虑": "anxiety",
        "抑郁": "depression",
        "悲伤": "sad",
        "愤怒": "anger",
        "羞耻": "shame",
        "恐惧": "fear",
        "麻木": "numb",
        "平静": "neutral",
        "积极": "positive",
    }
    for _label, _aliases in _CLOSED.items():
        _cid = _CLOSED_TO_CONCEPT.get(_label)
        if _cid:
            _bucket = LEXICON.setdefault(_cid, [])
            for _w in [_label, *_aliases]:
                if _w not in _bucket:
                    _bucket.append(_w)
except ImportError:  # pragma: no cover - 分支里没有 schema 包时照常工作
    pass

_ASCII = re.compile(r"^[\x00-\x7f]+$")
# 表层词 -> concept，长词优先（"disappointed" 不能被 "disappoint" 之外的短词抢走）
_SURFACE: list[tuple[str, str]] = sorted(
    ((w.lower(), cid) for cid, ws in LEXICON.items() for w in ws),
    key=lambda kv: -len(kv[0]),
)


def concepts(text: str) -> set[str]:
    """抽出文本里出现的情绪概念。英文按词边界，中文按子串。"""
    if not text:
        return set()
    low = text.lower()
    found: set[str] = set()
    for word, cid in _SURFACE:
        if _ASCII.match(word):
            if re.search(rf"\b{re.escape(word)}\b", low):
                found.add(cid)
        elif word in low:
            found.add(cid)
    return found


def salient_concepts(text: str) -> set[str]:
    """去掉极性兜底后的具体情绪概念；没有具体情绪时退回极性。"""
    c = concepts(text)
    specific = c - POLARITY
    return specific or c
