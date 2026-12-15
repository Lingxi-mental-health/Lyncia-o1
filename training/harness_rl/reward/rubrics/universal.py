"""Universal (school-agnostic) v2 scales — 15 items each.

Anchored to the same instruments as v1 (see session_rubrics.py docstring):
WAI-SR 联结/目标/任务三因子（5+5+5），TES 共情，APA/中国心理学会伦理通则，
CCC-RS 概念化/协作/循证/优势四维，Goal_Formulation/Attainment。v1 的每个
问题都保留（措辞微调后编号可能不同），新增项按"更难拿满"的原则设计。
"""

from __future__ import annotations

from harness_rl.reward.rubric_assets import load_scales

from harness_rl.reward.rubrics.base import Scale

UNIVERSAL_SCALES = load_scales("v2/universal.json", Scale)
