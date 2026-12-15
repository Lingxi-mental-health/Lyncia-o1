"""Turn-level skill RANKING reward (reward mode `rank_rubric`, part 1).

Legacy `skill_valid` only checks that declared skills resolve to the closed
set — any valid skill scores full marks regardless of fit. This module adds an
appropriateness ranking on top:

  1. the judge (deepseek-v4-pro, `config.judge_chat`) reads the dialogue
     context the counselor saw BEFORE its turn (spoken text only — never the
     policy's <think> content, so the judge cannot be steered by it) and ranks
     the TOP_K (default 5) most suitable skills from the closed set;
  2. the declared skills are scored with recall@N (default N=3):

         rank = |declared ∩ judge_top_N| / min(|declared|, N)   ∈ [0, 1]

     (declaring one skill that the judge also ranks top-3 ⇒ 1.0; the min()
     denominator keeps 1.0 reachable, so the turn-reward ceiling is unchanged);
  3. the verifier multiplies:  skill term = w_s · skill_valid · rank.

Knobs (env): HARNESS_SKILL_JUDGE_TOPK (5), HARNESS_SKILL_RECALL_AT (3),
HARNESS_JUDGE_MODEL (deepseek-v4-pro).
"""

from __future__ import annotations

from harness_rl.reward.rubric_assets import load_text

import os

from harness_rl.reward.judge_json import extract_json
from harness_rl.schema import closed_sets as cs

JUDGE_TOPK = int(os.getenv("HARNESS_SKILL_JUDGE_TOPK", "5"))
RECALL_AT = int(os.getenv("HARNESS_SKILL_RECALL_AT", "3"))

SYSTEM = load_text("prompts/skill_rank_system.txt")

PROMPT = load_text("prompts/skill_rank_user.txt")


def _skill_set_text() -> str:
    return "\n".join(f"- {k}: {v}" for k, v in cs.SKILLS.items())


def judge_top_skills(
    dialogue: str, *, stage: str = "", goals: str = "", top_k: int | None = None, chat=None
) -> list[str]:
    """One judge call → ranked skill names (closed set, deduped, ≤ top_k).
    `chat` is injectable for tests; defaults to config.judge_chat."""
    if chat is None:
        from harness_rl import config

        chat = config.judge_chat
    top_k = top_k or JUDGE_TOPK
    prompt = PROMPT.format(
        stage=stage or "未知", goals=goals or "未知", skill_set=_skill_set_text(), dialogue=dialogue
    )
    raw = chat(
        [
            {"role": "system", "content": SYSTEM.format(top_k=top_k)},
            {"role": "user", "content": prompt},
        ]
    )
    ranked, seen = [], set()
    for s in extract_json(raw, chat=chat).get("skills", []):
        s = str(s).strip()
        if s in cs.SKILLS and s not in seen:
            ranked.append(s)
            seen.add(s)
    if not ranked:
        raise ValueError(f"judge returned no closed-set skills: {raw[:200]!r}")
    return ranked[:top_k]


def recall_at_k(declared: list[str], ranked: list[str], k: int | None = None) -> float:
    """recall@k of the declared skills against the judge's top-k.
    1.0 is reachable whenever every declared skill is in the judge top-k."""
    k = k or RECALL_AT
    if not declared:
        return 0.0
    top = set(ranked[:k])
    hits = sum(1 for s in dict.fromkeys(declared) if s in top)
    return hits / min(len(dict.fromkeys(declared)), k)
