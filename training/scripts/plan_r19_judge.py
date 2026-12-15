"""Write an auditable R19 judge request plan; never sends requests or starts training."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from harness_rl.reward.r19_budget import Budget
from harness_rl.reward.r19_dispatch import load_profile, plan_requests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-dialogue", type=Path, required=True)
    parser.add_argument("--materials", type=Path)
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "rubrics/v7/calibration_profile.json",
    )
    parser.add_argument("--curriculum", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--therapy", choices=["bt", "cbt", "het", "pdt", "pmt"], required=True)
    parser.add_argument("--stage", choices=["S1", "S2", "S3"], required=True)
    parser.add_argument("--transition", action="store_true")
    parser.add_argument("--s1-end", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = load_profile(args.profile)
    public = json.loads(args.public_dialogue.read_text(encoding="utf-8"))
    materials = json.loads(args.materials.read_text(encoding="utf-8")) if args.materials else None
    result = plan_requests(
        public,
        curriculum=args.curriculum,
        therapy=args.therapy,
        session_stage=args.stage,
        transition=args.transition,
        s1_end=args.s1_end,
        batch_items=profile["batch_items"],
        grouping=profile.get("grouping", "role-v1"),
        materials=materials,
        model=profile["model"],
        budget=Budget(**profile["budget"]),
    )
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"counts": result["counts"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
