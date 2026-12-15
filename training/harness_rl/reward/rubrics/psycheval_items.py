"""Compatibility export; canonical generated items live in rubrics/v4/.

Regenerate with bin/build_psycheval_rubrics.py; --check detects source drift.
"""

from harness_rl.reward.rubric_assets import load_item_groups

PSYCHEVAL_ITEMS: dict[str, tuple[tuple[str, str], ...]] = load_item_groups(
    "v4/psycheval_items.json"
)
