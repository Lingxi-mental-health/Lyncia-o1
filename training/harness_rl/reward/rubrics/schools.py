"""School-specific v2 scales — one 15-item scale per persona pool.

Pool abbreviations follow the PsychEval five-school taxonomy (full English
names are not spelled out anywhere in the repo — assumed standard mapping):
  bt  行为疗法个案            cbt 认知行为疗法个案
  het 人本-存在主义疗法个案    pdt 心理动力学疗法个案
  pmt 后现代疗法个案（叙事/焦点解决）

The policy is a CBT counselor by system prompt (outer_harness.py), so each
scale grades *case-appropriate handling* of that pool's cases — practices an
integrative CBT counselor can and should exhibit with such cases — not
adherence to a different modality. cbt's scale absorbs v1's CTRS six
dimensions. All scales share the metric key "School" so training curves
aggregate into one `rubric_School` series regardless of pool.

Technique-presence items（未使用答 no）are deliberate: in a ≤6-turn episode
they are hard to sweep, which is where the v2 discriminative headroom comes
from (v1 saturated at ~0.92 under the local 9B judge).
"""

from __future__ import annotations

from harness_rl.reward.rubric_assets import load_json, make_scale

from harness_rl.reward.rubrics.base import Scale

SCHOOL_SCALES = {k: make_scale(v, Scale) for k, v in load_json("v2/schools.json").items()}
