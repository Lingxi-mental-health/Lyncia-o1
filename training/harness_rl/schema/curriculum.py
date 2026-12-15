"""Curriculum identity shared by prompt rendering and reward strategies."""

import os
from harness_rl.schema.assets import load_contract

CURRICULUM = load_contract("v5/curriculum.json")
R18_CURRICULUM = {
    f"C{k}": dict(
        updates=300 if k == 4 else 50 if k == 1 else 100,
        max_turns=12 if k < 3 else 24 if k == 3 else 45,
        sessions=1,
    )
    for k in range(1, 7)
}


def stage_number() -> int:
    """Validate the selected curriculum before returning its stage number."""
    name = os.environ.get("HARNESS_CURRICULUM", "C1")
    if os.environ.get("HARNESS_C7") == "1":
        if os.environ.get("HARNESS_R18") != "1" or name != "C7":
            raise ValueError("C7 requires explicit R18 single-session routing")
        return 7
    stages = R18_CURRICULUM if os.environ.get("HARNESS_R18") == "1" else CURRICULUM
    if name not in stages:
        raise ValueError("unknown R16 curriculum " + name)
    return int(name[1:])
