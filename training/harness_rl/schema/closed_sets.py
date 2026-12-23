"""Closed sets for verifiable rewards (training plan §3, D4/D5).

Two per-turn verifiable closed sets — EMOTIONS and SKILLS — plus the
session-level macro stage (D9: stage is harness-controlled, never emitted
per turn by the policy).

EMOTIONS_V0 is the provisional 9-label set from the plan; WP1 finalizes and
FREEZES it (bump EMOTION_SET_VERSION when that happens — never mutate in place
after RL data has been produced against a version).
"""

from __future__ import annotations

import os

# v0 = the frozen 9-label set below (r2-r13). v2 = the 14-label Psy-Insight
# taxonomy with multi-label + intensity (r14), selected by HARNESS_EMOTION_SET.
# Default stays v0 so every pre-r14 reproduction is byte-identical (invariant 7).
EMOTION_SET_VERSION = os.getenv("HARNESS_EMOTION_SET", "v0")

# label -> aliases seen in patient-env fields / PsychEval <client_state> free text.
# Aliases are used by the offline mapper (data/psycheval_seed.py) and the
# env-truth normalizer; the policy must emit the canonical label only.
EMOTIONS: dict[str, list[str]] = {
    # order matters: normalize_emotion scans in dict order, so explicit
    # negative emotions win over engagement/positivity descriptions.
    "焦虑": ["紧张", "担忧", "不安", "心慌", "着急", "焦躁", "担心", "紧绷", "顾虑"],
    "抑郁": ["低落", "消沉", "郁闷", "沮丧", "绝望", "无望", "疲惫无力"],
    "悲伤": ["难过", "伤心", "哀伤", "委屈", "失落", "遗憾"],
    "愤怒": ["生气", "恼火", "愤懑", "怨恨", "烦躁", "不满", "抵触"],
    "羞耻": ["羞愧", "内疚", "自责", "丢脸", "尴尬", "愧疚", "羞赧", "别扭"],
    "恐惧": ["害怕", "恐慌", "惊恐", "畏惧", "戒备"],
    "麻木": ["空虚", "疏离", "冷漠", "无感", "解离", "提不起"],
    # PsychEval <client_state> often describes engagement rather than affect;
    # WP1 mapping decision: calm-cooperative -> 平静, improving/hopeful -> 积极.
    "平静": [
        "放松",
        "平稳",
        "安定",
        "坦然",
        "稳定",
        "合作",
        "配合",
        "开放",
        "理性",
        "务实",
        "踏实",
        "从容",
        "冷静",
    ],
    "积极": [
        "开心",
        "高兴",
        "喜悦",
        "期待",
        "轻松",
        "希望",
        "振奋",
        "信心",
        "改善",
        "提升",
        "被理解",
        "掌控感",
        "动机良好",
        "跃跃欲试",
    ],
}

# Adjacent pairs earn partial credit in the emotion verifier (§3.1).
EMOTION_NEIGHBORS: set[frozenset[str]] = {
    frozenset(p)
    for p in [
        ("焦虑", "恐惧"),
        ("抑郁", "悲伤"),
        ("抑郁", "麻木"),
        ("羞耻", "悲伤"),
        ("愤怒", "焦虑"),
        ("平静", "积极"),
    ]
}

# CBT toolbox — verbatim from
# cbt_agent_demo/src/components/strategy/registry.py::CBTTechnique.
SKILLS: dict[str, str] = {
    "empathic_validation": "共情验证",
    "psycho_education": "心理教育",
    "socratic_questioning": "苏格拉底提问",
    "downward_arrow": "下行箭头法",
    "evidence_examination": "证据检验",
    "gentle_confrontation": "温和面质",
    "behavioral_experiment": "行为实验设计",
    "topic_redirect": "话题引导",
    "info_gathering": "信息收集",
    "assessment_summary": "评估总结与反馈",
    "session_closing": "会话结束",
    "free_discussion": "自由讨论",
}

# PsychEval atomic-skill IDs (4577) -> SKILLS mapping is a WP1 deliverable;
# loaded lazily from a JSON artifact once built (schema: {"<atomic_id>": "<skill>"}).
ATOMIC_SKILL_MAP_PATH = "artifacts/atomic_skill_map.json"

# Macro therapy stages — session-level ONLY (harness-injected, plan §3.2).
# Aligned to PsychEval global_plan 3 stages and omnieval S1/S2/S3.
MACRO_STAGES: dict[str, str] = {
    "conceptualization": "问题概念化与目标设定",  # -> S1
    "intervention": "核心认知与行为干预",  # -> S2
    "consolidation": "巩固与结束",  # -> S3
}
MACRO_STAGE_TO_OMNIEVAL = {
    "conceptualization": "S1",
    "intervention": "S2",
    "consolidation": "S3",
}


def normalize_emotion(text: str) -> str | None:
    """Map free text (env field / <client_state> fragment) to a canonical label."""
    if not text:
        return None
    text = text.strip()
    if text in EMOTIONS:
        return text
    for label, aliases in EMOTIONS.items():
        if label in text:
            return label
        for a in aliases:
            if a in text:
                return label
    return None


def emotion_score(pred: str | None, truth: str | None, partial: float = 0.5) -> float:
    """Closed-set match: 1.0 exact, `partial` for neighbor pair, 0.0 otherwise."""
    if pred is None or truth is None:
        return 0.0
    if pred == truth:
        return 1.0
    if frozenset((pred, truth)) in EMOTION_NEIGHBORS:
        return partial
    return 0.0


# ===========================================================================
# Emotion closed set v2 (r14) — the 14-label Psy-Insight taxonomy
# ===========================================================================
# Single logical source of truth is annotation/psyinsight_emotion/taxonomy.py
# (EMOTIONS_13, EXCLUSIVE, MAX_LABELS_PER_TURN, INTENSITY_*). That module is an
# OFFLINE labeling tool and must not be imported by agent/env, so the labels are
# restated here and `tests/test_emotion_set_v2.py` asserts the two never drift.
#
# What changed vs v0, and why it matters for reward comparability:
#   * 内疚 split out of 羞耻 ("I did a bad thing" vs "I am bad") and 无望 out of
#     抑郁 — both were v0 ALIASES, so their v0 aliases are removed below or the
#     normalizer would swallow the new labels;
#   * 孤独 / 困惑 / 无情绪表达 are new slots with no v0 equivalent;
#   * 中性 was renamed 无情绪表达 (taxonomy v2->v3) — it asserts something about
#     the TEXT ("this turn expresses no emotion"), not about a neutral feeling.
# emotion_acc under v2 is NOT comparable to r8-r13: 14 classes instead of 9,
# multi-label instead of single, and a different truth producer.
EMOTIONS_V2: dict[str, list[str]] = {
    "焦虑": ["紧张", "担忧", "不安", "心慌", "着急", "焦躁", "担心", "紧绷", "顾虑"],
    "恐惧": ["害怕", "恐慌", "惊恐", "畏惧", "戒备"],
    "愤怒": ["生气", "恼火", "愤懑", "怨恨", "烦躁", "不满", "抵触"],
    "羞耻": ["羞愧", "丢脸", "尴尬", "羞赧", "别扭", "见不得人"],
    "内疚": ["愧疚", "自责", "对不起", "过意不去", "亏欠"],
    "悲伤": ["难过", "伤心", "哀伤", "委屈", "失落", "遗憾"],
    "抑郁": ["低落", "消沉", "郁闷", "沮丧", "疲惫无力", "兴趣丧失"],
    "无望": ["绝望", "没希望", "怎么做都没用", "看不到出路", "活着没意思"],
    "孤独": ["没人理解", "孤单", "被排除", "格格不入", "没人可说"],
    "困惑": ["迷茫", "说不清", "不知道该怎么", "糊涂", "理不清", "卷在里面"],
    "麻木": ["空虚", "疏离", "冷漠", "无感", "解离", "提不起", "感觉不到"],
    "无情绪表达": ["陈述事实", "程序性应答", "例行回答"],
    "平静": [
        "放松",
        "平稳",
        "安定",
        "坦然",
        "稳定",
        "合作",
        "配合",
        "开放",
        "理性",
        "务实",
        "踏实",
        "从容",
        "冷静",
    ],
    "积极": [
        "开心",
        "高兴",
        "喜悦",
        "期待",
        "轻松",
        "希望",
        "振奋",
        "信心",
        "改善",
        "提升",
        "被理解",
        "掌控感",
        "跃跃欲试",
    ],
}

# Neighbor pairs earn partial credit. v0's six pairs plus the ones the split
# created: a 内疚/羞耻 or 无望/抑郁 confusion is a fine distinction, not a miss.
EMOTION_NEIGHBORS_V2: set[frozenset[str]] = {
    frozenset(p)
    for p in [
        ("焦虑", "恐惧"),
        ("抑郁", "悲伤"),
        ("抑郁", "麻木"),
        ("羞耻", "悲伤"),
        ("愤怒", "焦虑"),
        ("平静", "积极"),
        ("羞耻", "内疚"),  # the split pair — "I am bad" vs "I did bad"
        ("抑郁", "无望"),  # the other split pair
        ("孤独", "悲伤"),  # taxonomy collapses 孤独 -> 悲伤 for harness9
        ("困惑", "焦虑"),  # taxonomy collapses 困惑 -> 焦虑
        ("无情绪表达", "平静"),  # taxonomy collapses 无情绪表达 -> 平静
    ]
}

# Labels that assert "no emotion signal" / "feeling is switched off" — they
# cannot co-occur with anything (taxonomy.EXCLUSIVE).
EMOTION_EXCLUSIVE = frozenset({"无情绪表达", "麻木"})
MAX_EMOTION_LABELS = 3  # taxonomy.MAX_LABELS_PER_TURN
INTENSITY_MIN, INTENSITY_MAX = 1, 5  # taxonomy.INTENSITY_*

if EMOTION_SET_VERSION == "v2":
    EMOTIONS = EMOTIONS_V2
    EMOTION_NEIGHBORS = EMOTION_NEIGHBORS_V2


def _class_weights() -> dict[str, float]:
    """Per-class weight for the macro-recall reward, mean-normalized to 1.0.

    Macro recall weighs every CLASS equally, so a policy that always predicts
    the majority emotion scores badly on it while scoring fine on plain
    accuracy. The per-turn surrogate for that is to weight a truth label's
    credit by the inverse of how often the class occurs.

    Default is UNIFORM, deliberately: the Psy-Insight corpus shipped in
    dataset/Psy-Insight/data/cn_data_version7.json carries no emotion field, so
    there is no measured distribution to derive weights from and inventing one
    would put a made-up prior into the reward. Uniform still gives the macro
    property that matters most here — each label in the truth set contributes
    equally regardless of how common it is (contrast micro/instance weighting,
    where frequent classes dominate). Once a labeled set exists, set
    HARNESS_EMOTION_CLASS_WEIGHTS="焦虑:0.6,困惑:2.1,..." and unlisted labels
    stay 1.0.
    """
    spec = (os.getenv("HARNESS_EMOTION_CLASS_WEIGHTS") or "").strip()
    w = {lab: 1.0 for lab in EMOTIONS_V2}
    if not spec:
        return w
    for part in spec.replace(";", ",").split(","):
        if ":" not in part:
            continue
        lab, val = part.split(":", 1)
        lab = lab.strip()
        if lab in w:
            try:
                w[lab] = max(float(val), 0.0)
            except ValueError:
                pass
    mean = sum(w.values()) / len(w)
    return {k: (v / mean if mean > 0 else 1.0) for k, v in w.items()}


EMOTION_CLASS_WEIGHT = _class_weights()


def _label_credit(label: str, pred_labels: list[str], partial: float) -> float:
    """1.0 if the truth label was predicted, `partial` if a neighbor of any
    predicted label, else 0.0."""
    if label in pred_labels:
        return 1.0
    if any(frozenset((label, p)) in EMOTION_NEIGHBORS_V2 for p in pred_labels):
        return partial
    return 0.0


def emotion_multi_score(
    pred: list[tuple[str, int]] | None,
    truth: list[tuple[str, int]] | None,
    *,
    partial: float = 0.5,
    w_rank: float = 0.3,
    w_intensity: float = 0.2,
) -> float:
    """Multi-label emotion score in [0, 1] for the v2 closed set (r14).

    Three terms, because the single-label `emotion_score` cannot express what
    goes wrong with a set prediction:

    1. **macro recall** (weight 1 - w_rank - w_intensity) — did the policy name
       the emotions that were actually there? Each TRUTH label contributes
       equally (times its class weight), so naming only the easy majority
       emotion cannot buy a good score. Over-prediction is penalized by
       dividing by max(|pred|, |truth|) rather than |truth|: without that,
       emitting all 14 labels would score a perfect recall.
    2. **rank agreement** (w_rank) — labels are ordered by descending
       intensity, so pred[0] is the policy's claim about the DOMINANT emotion.
       Getting the dominant one right is worth more than a secondary; this term
       is the primary-slot credit.
    3. **intensity closeness** (w_intensity) — mean of 1 - |Δ|/(MAX-MIN) over
       labels present in both, so a correct label with a wildly wrong intensity
       is not fully rewarded. Truth labels the policy missed score 0 here, and
       the mean is taken over max(|pred|, |truth|) — normalizing by |truth|
       alone let a shotgun prediction keep FULL intensity credit for the one
       label it happened to hit (all-14 spam measured 0.386 instead of 0.20).

    Returns 0.0 when either side is empty — same convention as `emotion_score`
    with a None argument (no signal to score against, no credit).
    """
    if not pred or not truth:
        return 0.0
    pred_labels = [p[0] for p in pred]
    truth_labels = [t[0] for t in truth]

    # --- 1. macro (class-equal) recall, over-prediction guarded -------------
    num = sum(
        EMOTION_CLASS_WEIGHT.get(lab, 1.0) * _label_credit(lab, pred_labels, partial)
        for lab in truth_labels
    )
    den = sum(EMOTION_CLASS_WEIGHT.get(lab, 1.0) for lab in truth_labels)
    recall = (num / den) if den > 0 else 0.0
    if len(pred_labels) > len(truth_labels):
        recall *= len(truth_labels) / len(pred_labels)

    # --- 2. rank agreement: the dominant emotion --------------------------
    rank = _label_credit(truth_labels[0], pred_labels[:1], partial)

    # --- 3. intensity closeness on the labels both sides named -------------
    tmap = dict(truth)
    span = max(INTENSITY_MAX - INTENSITY_MIN, 1)
    hits = [1.0 - abs(int(i) - int(tmap[lab])) / span for lab, i in pred if lab in tmap]
    inten = (sum(hits) / max(len(pred_labels), len(truth_labels))) if hits else 0.0

    w_recall = max(1.0 - w_rank - w_intensity, 0.0)
    return max(0.0, min(1.0, w_recall * recall + w_rank * rank + w_intensity * inten))
