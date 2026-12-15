"""Cross-session verifiable checks (session-slice training, ≤3 judge calls).

Enabled only for v1 (course-state) episodes in reward mode rank_rubric:
  homework_review    did the counselor review the INJECTED last-session
                     homework early in the session? (skipped when none)
  memory_consistency are the counselor's references to prior sessions
                     consistent with the INJECTED history (no fabricated
                     "上次我们说过…")?
  stage_fit          does the counselor's work match the injected 疗程阶段?

Same judging contract as session_rubrics (严苛督导 SYSTEM, yes/partial/no,
complete item coverage, evidence required); failures invalidate the episode.
An inapplicable check returns None and contributes no score. Results land in SessionReward.cross_session (weight
HARNESS_XSESSION_WEIGHT, default 0.5, applied to their mean).
"""

from __future__ import annotations

from harness_rl.reward.rubric_assets import load_json, load_text

from harness_rl.reward.judge_json import extract_json
from harness_rl.reward.session_rubrics import SYSTEM, _LENGTH_RULE_ONGOING

_CHECKS = load_json("cross_session.json")
_PROMPT = load_text("prompts/cross_session_user.txt")


def _judge_items(
    title: str, context: str, items: list[tuple[str, str]], dialogue: str, chat
) -> float:
    questions = "\n".join(f"{i}. {q}" for i, q in items)
    system = SYSTEM.format(length_rule=_LENGTH_RULE_ONGOING)
    raw = chat(
        [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": _PROMPT.format(
                    title=title, context=context, questions=questions, dialogue=dialogue
                ),
            },
        ]
    )
    from harness_rl.reward.session_rubrics import score_item_answers

    return score_item_answers(extract_json(raw, chat=chat), items)


def homework_review_check(dialogue_head: str, homework: list[str], *, chat=None) -> float | None:
    """Judged over the session HEAD (the review belongs at the start).
    None when no homework was injected — the check has no basis."""
    if not homework:
        return None
    if chat is None:
        from harness_rl import config

        chat = config.judge_chat
    items = _CHECKS["homework_review"]["items"]
    context = "上次布置的作业：\n" + "\n".join(f"- {h[:100]}" for h in homework[:6])
    return _judge_items(_CHECKS["homework_review"]["title"], context, items, dialogue_head, chat)


def memory_consistency_check(dialogue: str, history_list: list[dict], *, chat=None) -> float | None:
    """None when there is no injected history (session 1)."""
    if not history_list:
        return None
    if chat is None:
        from harness_rl import config

        chat = config.judge_chat
    recap = "\n".join(
        f"- 第{i + 1}次：{str(h.get('session_summary_abstract', ''))[:150]}"
        for i, h in enumerate(history_list)
    )
    items = _CHECKS["memory_consistency"]["items"]
    context = "历史会话概览：\n" + recap
    return _judge_items(_CHECKS["memory_consistency"]["title"], context, items, dialogue, chat)


def stage_fit_check(dialogue: str, stage: str, *, chat=None) -> float | None:
    """Does the counselor's work fit the injected 疗程阶段? (For annotated
    cases the injected stage IS the global_plan truth, so this doubles as the
    plan's session-level stage verification.)"""
    if not stage:
        return None
    if chat is None:
        from harness_rl import config

        chat = config.judge_chat
    items = [(i, q.format(stage=stage)) for i, q in _CHECKS["stage_fit"]["items"]]
    context = f"当前疗程阶段：{stage}"
    return _judge_items(_CHECKS["stage_fit"]["title"], context, items, dialogue, chat)


def score_cross_session(
    dialogue_lines: list[str],
    *,
    homework: list[str],
    history_list: list[dict],
    stage: str,
    chat=None,
) -> tuple[dict[str, float], list[str]]:
    """Run the applicable checks; returns ({key: score}, errors). Sequential —
    call from a judge-pool worker so the three calls overlap other judging."""
    out: dict[str, float] = {}
    errors: list[str] = []
    head = "\n".join(dialogue_lines[:12])
    full = "\n".join(dialogue_lines)
    for key, fn, args in (
        ("homework_review", homework_review_check, (head, homework)),
        ("memory_consistency", memory_consistency_check, (full, history_list)),
        ("stage_fit", stage_fit_check, (full, stage)),
    ):
        try:
            val = fn(*args, chat=chat)
            if val is not None:
                out[key] = val
        except Exception as e:  # noqa: BLE001 — judge outage must not kill the episode
            from harness_rl.schema.errors import ScoringInfrastructureError

            raise ScoringInfrastructureError(f"cross-session check {key} unavailable") from e
    return out, errors
