"""Scale container for rubrics v2 (same shape as session_rubrics.Scale).

Kept as a separate definition so this package has no import edge back into
session_rubrics (which imports us when HARNESS_RUBRICS=v2); the scorer only
duck-types .key/.title/.stages/.items.

Item wording conventions (enforced by the judge SYSTEM prompt in
session_rubrics.py — default answer is "no"):
- Plain items: positive evidence required, else "no".
- Conditional items append "（若未出现…答 yes）" — the checked situation may
  legitimately be absent in a ≤6-turn episode (e.g. crisis signals).
- Technique-presence items append "（未使用答 no）" — the technique is
  expected for this scale/school, absence is a real miss. These are the main
  source of discriminative headroom vs the saturated v1 scales.
"""

from __future__ import annotations

from dataclasses import dataclass

ALL_STAGES = frozenset({"S1", "S2", "S3"})


@dataclass(frozen=True)
class Scale:
    key: str  # metric key (rubric_<key> in logs)
    title: str
    stages: frozenset[str]  # omnieval stages the scale applies to
    items: tuple[tuple[str, str], ...]  # (id, yes/partial/no question)
