"""Closure scale (rubrics v3, termination training).

Grades the session's CLOSING ARC — the behavior the PsychAgent eval demands
before `</end>` (小结 → 作业 → 预告 → 情绪安顿 → 非问句告别). Evidence-required
items (c2/c5/c6/c15) are the anti-boilerplate teeth: a template closing line
with no in-dialogue grounding scores near zero.

Contract notes (see verifier.score_termination):
- the scale is judged with the other v3 scales but EXCLUDED from the session
  rubric mean — it gates the termination bonus instead (double-counting
  closing quality would let one behavior dominate the return);
- judged with completed=True semantics: the session is over (counselor `</end>`
  or turn cap), so missing closing behaviors ARE misses.
"""

from __future__ import annotations

from harness_rl.reward.rubric_assets import load_scales

from harness_rl.reward.rubrics.base import Scale

CLOSURE_SCALE = load_scales("v3/closure.json", Scale)[0]
