"""Session-level rubric reward from OmniPsychoEval dimensions (mode `rank_rubric`, part 2).

Lyncia-OmniPsychoEval scores a session with 14 LLM-judged scales
(omnieval/metrics/registry.py); its counselor-side stage average is
  S1: [WAI, Ethics, TES]
  S2: [WAI, CTRS, Ethics, TES, CCC_RS, Goal_Formulation]
  S3: [WAI, Ethics, Goal_Attainment, TES]
Running the full battery per RL episode is far too expensive (WAI alone is 12
Likert items with evidence tracing). Following the omnieval prompt style
(严苛第三方督导 + 证据 + strict JSON), each scale is DECOMPOSED here into a few
yes/partial/no check questions sized for a ≤6-turn training episode, and each
scale is ONE judge prompt — all of a scale's questions answered in a single
call, scales run concurrently. yes=1, partial=0.5, no=0 (default no);
scale score = item mean; session rubric = mean over the stage's scales ∈ [0,1].

The verifier adds it to the session term:  R_session = w_o·outcome + w_r·rubric.
Text-only scales only (TES 语调/非言语 items dropped — RL episodes have no audio).
"""

from __future__ import annotations

from harness_rl.reward.rubric_assets import load_json, load_text, load_scales

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from harness_rl.reward.judge_json import extract_json

# rubrics version switch (r8): "v1" (default) = the legacy 6 scales in rubrics/v1/,
# byte-identical behavior; "v2" = harness_rl/reward/rubrics/ — 15-item
# universal scales + a per-therapy School scale (needs `therapy` passed in);
# "v3" (r9) = v2 + Closure scale (termination training; Closure gates the
# termination bonus and is excluded from the rubric mean).
RUBRICS_VERSION = os.getenv("HARNESS_RUBRICS", "v1")

# scales excluded from RubricResult.score (still judged + logged)
_RULES = load_json("session_rules.json")
_GOAL_COVERAGE = load_json("goal_coverage.json")
_NON_MEAN_SCALES = frozenset(_RULES["non_mean_scales"])

# system: supervisor persona + rules; user: data + trailing anchor. The anchor
# after the transcript matters — without it deepseek occasionally CONTINUES the
# dialogue as the counselor instead of judging (observed in smoke, 2026-07-23).
SYSTEM = load_text("prompts/session_system.txt")

# ongoing (default, v1/v2 byte-identical): a training episode may be an
# unfinished session prefix. completed (termination training): the session is
# over — counselor `</end>` or turn cap — so missing behaviors ARE misses.
_LENGTH_RULE_ONGOING = _RULES["length_rule_ongoing"]
_LENGTH_RULE_COMPLETED = _RULES["length_rule_completed"]

PROMPT = load_text("prompts/session_user.txt")


@dataclass(frozen=True)
class Scale:
    key: str  # metric key, aligned to omnieval registry names
    title: str
    stages: frozenset[str]  # omnieval stages this scale applies to
    items: tuple[tuple[str, str], ...]  # (id, yes/no question)


# 6 text-only scales distilled from the omnieval battery (see module docstring
# for the scale→stage mapping source). Question anchors follow the original
# rubrics: WAI 12项(bond/goal/task), TES 9项, 伦理15项, CTRS 6维,
# CCC-RS 4维(plan/CCC-RS_rubrics.md), Goal_Formulation/Attainment.
SCALES: tuple[Scale, ...] = load_scales("v1/scales.json", Scale)

_ANSWER_VALUE = _RULES["answer_values"]


@dataclass
class RubricResult:
    scales: dict[str, float] = field(default_factory=dict)  # scale key -> [0,1]
    errors: list[str] = field(default_factory=list)

    @property
    def score(self) -> float | None:
        """Session rubric ∈ [0,1]: equal-weight mean over scored scales
        (mirrors omnieval's equal-weight stage average). Gating scales
        (Closure) are judged + logged but excluded from the mean."""
        scored = {k: v for k, v in self.scales.items() if k not in _NON_MEAN_SCALES}
        if not scored:
            return None
        return sum(scored.values()) / len(scored)


# v4 only: how many of the 6 active PsychEval shared scales to judge per episode
# (0 = all). One judge call per scale, so this is the judge-load dial. The draw
# is seeded by group id so every member of a GSPO group sees the same scales.
V4_SHARED_SAMPLE_K = int(os.getenv("HARNESS_RUBRIC_SAMPLE_K", "3"))


def scales_for_stage(stage: str, therapy: str | None = None, group_id: str | None = None) -> list:
    if RUBRICS_VERSION in ("v2", "v3", "v4"):
        from harness_rl.reward.rubrics import get_scales

        return get_scales(
            stage,
            therapy,
            version=RUBRICS_VERSION,
            sample_k=(V4_SHARED_SAMPLE_K if RUBRICS_VERSION == "v4" else 0),
            group_seed=group_id or "",
        )
    return [s for s in SCALES if stage in s.stages]


def score_item_answers(payload: dict, items: list | tuple) -> float:
    """Score a complete judge response; missing answers are infrastructure errors."""
    expected = {item_id for item_id, _ in items}
    rows = payload.get("items") if isinstance(payload, dict) else None
    if not expected or not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("judge items must exactly cover the requested IDs")
    answers = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("judge item must be an object")
        item_id = str(row.get("id", "")).strip()
        answer = str(row.get("answer", "")).strip().lower()
        if item_id not in expected or item_id in answers or answer not in _ANSWER_VALUE:
            raise ValueError("unknown/duplicate judge ID or invalid answer")
        answers[item_id] = _ANSWER_VALUE[answer]
    if set(answers) != expected:
        raise ValueError("judge response omitted requested items")
    return sum(answers.values()) / len(answers)


def _score_scale(
    scale: Scale, dialogue: str, stage: str, goals: str, chat, completed: bool = False
) -> float:
    questions = "\n".join(f"{i}. {q}" for i, q in scale.items)
    prompt = PROMPT.format(
        title=scale.title,
        stage=stage or "未知",
        goals=goals or "未知",
        questions=questions,
        dialogue=dialogue,
    )
    system = SYSTEM.format(
        length_rule=_LENGTH_RULE_COMPLETED if completed else _LENGTH_RULE_ONGOING
    )
    raw = chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    return score_item_answers(extract_json(raw, chat=chat), scale.items)


def score_session_rubrics(
    dialogue: str,
    *,
    stage: str = "S1",
    goals: str = "",
    therapy: str | None = None,
    completed: bool = False,
    chat=None,
    max_workers: int = 6,
    group_id: str | None = None,
) -> RubricResult:
    """One judge prompt per scale, scales run concurrently. Any failed scale
    raises ScoringInfrastructureError; infrastructure never changes the mean.
    `therapy` (persona pool: bt/cbt/het/pdt/pmt) selects the School scale in
    rubrics v2/v3; ignored under v1. `completed=True` (termination training)
    switches the judge to whole-session standards — missing closing behaviors
    count as misses; default False is byte-identical to v1/v2 runs."""
    if chat is None:
        from harness_rl import config

        chat = config.judge_chat
    scales = scales_for_stage(stage, therapy, group_id)
    res = RubricResult()
    if not scales:
        return res
    with ThreadPoolExecutor(max_workers=min(max_workers, len(scales))) as ex:
        futs = {
            ex.submit(_score_scale, s, dialogue, stage, goals, chat, completed): s for s in scales
        }
        for fut, s in futs.items():
            try:
                res.scales[s.key] = fut.result()
            except Exception as e:  # translate failures at the scoring boundary
                from harness_rl.schema.errors import ScoringInfrastructureError

                for pending in futs:
                    pending.cancel()
                raise ScoringInfrastructureError(f"rubric scale {s.key} unavailable") from e
    return res


def score_goal_coverage(
    dialogue: str, goals: list[str], *, completed: bool = True, chat=None
) -> float:
    """Verifiable-ish 早停折扣 input: one judge call whose items ARE the
    episode's injected session goals ('目标k是否已被实质探讨并推进？').
    Returns item mean ∈ [0,1]. Empty goal list ⇒ 1.0 (no discount basis)."""
    if not goals:
        return 1.0
    if chat is None:
        from harness_rl import config

        chat = config.judge_chat
    items = tuple(
        (f"g{i + 1}", _GOAL_COVERAGE["question"].format(goal=g[:120])) for i, g in enumerate(goals)
    )
    scale = Scale(
        _GOAL_COVERAGE["key"], _GOAL_COVERAGE["title"], frozenset(_GOAL_COVERAGE["stages"]), items
    )
    return _score_scale(scale, dialogue, "", "", chat, completed)
