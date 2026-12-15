"""Generate offline budget alternatives; never calls a provider or selects a winner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from harness_rl.reward.r19_assets import load_candidate, select
from harness_rl.reward.r19_budget import Budget, encoded, plan_batches
from harness_rl.reward.r19_judge import SYSTEM


def compact_options(positive_items: int) -> list[dict]:
    proposals = []
    for quote_chars, reason_chars in [(40, 30), (80, 30), (240, 120)]:
        sizes = []
        row = {
            "id": "v7_goal_attainment_attainment_generalization",
            "status": "scored",
            "score": 5,
            "opportunity": True,
            "reason": "\U0001f600" * reason_chars,
            "quotes": [
                {
                    "segment": "t999999.c",
                    "role": "counselor",
                    "quote": "\U0001f600" * quote_chars,
                    "start": 99999999,
                    "end": 99999999,
                }
            ]
            * 3,
        }
        for cap in [4, 6, 8]:
            sizes.append(
                max(
                    n
                    for n in range(1, cap + 1)
                    if len(encoded({"items": [row] * n})) + 512 <= 16384
                )
            )
        proposals.append(
            {
                "quote_chars": quote_chars,
                "reason_chars": reason_chars,
                "output_only_max_sizes_for_complex_caps_4_6_8": sizes,
                "cbt_positive_items": positive_items,
                "one_group_three_repeats_three_configs_positive_requests": sum(
                    (positive_items + n - 1) // n for n in sizes
                )
                * 8
                * 3,
                "status": "proposal only, not implemented or validated; input may split further",
            }
        )
    return proposals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-dialogue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidate = load_candidate()
    public = json.loads(args.public_dialogue.read_text())
    rows = []
    for therapy in ["bt", "cbt", "het", "pdt", "pmt"]:
        selection = select(
            candidate,
            curriculum=6,
            therapy=therapy,
            session_stage="S2",
            transition=True,
            evidence=frozenset({"course_history", "frozen_goals", "homework"}),
        )
        items = [i for i in selection["enabled"] if i["mode"] == "reward"]
        for simple, complexity in [(8, 4), (12, 6), (24, 8)]:
            batches = plan_batches(
                items,
                public,
                simple_limit=simple,
                complex_limit=complexity,
                budget=Budget(),
                system=SYSTEM,
            )
            rows.append(
                dict(
                    therapy=therapy,
                    limits=[simple, complexity],
                    items=len(items),
                    batches=len(batches),
                    actual_sizes=[b["actual_items"] for b in batches],
                    positive_only_one_group_three_repeats_attempts=len(batches) * 8 * 3,
                )
            )
    report = {
        "candidate_hash": candidate["sha256"],
        "counts": candidate["source_manifest"]["counts"],
        "budget": {
            "context": 262144,
            "output": 16384,
            "quote_max_chars": 240,
            "method": "escaped UTF8 bytes, not token count",
        },
        "rows": rows,
        "total_http_limit": 240,
        "calls_made": 0,
        "scope": "Input is a dialogue length envelope only, not complete-group sampling; safety, monitor and retries not included.",
    }
    report["compact_protocol_options"] = compact_options(
        next(r["items"] for r in rows if r["therapy"] == "cbt")
    )
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
