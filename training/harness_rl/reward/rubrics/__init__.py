"""Rubrics v2 (r8): 15-item scales + school-specific case rubrics.

Design (2026-07-27, r8):
- 5 UNIVERSAL scales (WAI/TES/Ethics/CCC_RS/Goal), 15 yes/partial/no items
  each (`universal.py`) — the v1 3–6-item versions saturated under the local
  qwen3.5-9b judge (r7: rubric pinned at ~0.92, zero eval gain); 15 stricter
  items per scale restore discriminative headroom.
- 1 SCHOOL scale (key "School", 15 items) selected by the episode persona's
  therapy pool (`schools.py`): bt/cbt/het/pdt/pmt. The counselor policy is a
  CBT counselor by system prompt, so school items grade *case-appropriate
  handling* of that pool's cases (executable within an integrative-CBT
  frame), NOT adherence to a different modality. v1's CTRS content is folded
  into the cbt school scale.
- Scoring contract is unchanged from v1: yes=1/partial=0.5/no=0 (default no,
  evidence required), scale = item mean, session rubric = mean over
  applicable scales. One judge prompt per scale.

Selected via env `HARNESS_RUBRICS=v2` (see session_rubrics.py); the default
"v1" keeps the exact legacy scales, so older runs are unaffected.

v3 (r9, termination training) = v2 + the Closure scale (`closure.py`). The
Closure score gates the termination bonus and is EXCLUDED from the session
rubric mean (session_rubrics.RubricResult.score).
"""

from __future__ import annotations

from harness_rl.reward.rubrics.base import Scale
from harness_rl.reward.rubrics.closure import CLOSURE_SCALE
from harness_rl.reward.rubrics.schools import SCHOOL_SCALES
from harness_rl.reward.rubrics.universal import UNIVERSAL_SCALES

__all__ = ["Scale", "UNIVERSAL_SCALES", "SCHOOL_SCALES", "CLOSURE_SCALE", "get_scales"]


def get_scales(
    stage: str,
    therapy: str | None = None,
    version: str = "v2",
    *,
    sample_k: int = 0,
    group_seed: str = "",
) -> list[Scale]:
    """v2/v3 scale set for one episode: stage-applicable universal scales, plus
    the persona pool's school scale when `therapy` is known. Unknown/missing
    therapy degrades to universal-only (never a wrong school's rubric).
    version="v3" appends the Closure scale.

    version="v4" (r11) swaps the whole set for the PsychEval-aligned scales
    (`psycheval.py`): the shared pool mirrors the benchmark's counselor-shared
    metrics and the school slot mirrors its counselor-specific metric. Closure
    is still appended (termination gating). `sample_k`/`group_seed` thin the
    shared pool per group — see get_scales_v4."""
    if version == "v4":
        from harness_rl.reward.rubrics.psycheval import get_scales_v4

        out = get_scales_v4(stage, therapy, sample_k=sample_k, group_seed=group_seed)
        out.append(CLOSURE_SCALE)
        return out
    out = [s for s in UNIVERSAL_SCALES if stage in s.stages]
    school = SCHOOL_SCALES.get((therapy or "").strip().lower())
    if school is not None and stage in school.stages:
        out.append(school)
    if version == "v3":
        out.append(CLOSURE_SCALE)
    return out
