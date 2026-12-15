#!/usr/bin/env python3
"""Join target slots with neutral event cards for dialogue generation."""

import argparse
import json
from pathlib import Path

BASE = Path("artifacts/emotion_gold_set_v1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=Path, default=BASE / "grounded_generation_smoke15.plan.json")
    ap.add_argument("--cards", type=Path, default=BASE / "grounded_event_cards.smoke15.v2.sol.jsonl")
    ap.add_argument("--out", type=Path, default=BASE / "event_card_dialogue_smoke15.plan.json")
    args = ap.parse_args()
    targets = json.loads(args.targets.read_text(encoding="utf-8"))["rows"]
    cards = {row["slot_id"]: row for row in
             (json.loads(line) for line in args.cards.read_text(encoding="utf-8").splitlines())
             if row.get("status") == "ok"}
    def target_id(row):
        return row.get("id") or row["slot_id"]

    if {target_id(row) for row in targets} != set(cards):
        raise ValueError("target/event-card id mismatch")
    rows = []
    for target in targets:
        card_row = cards[target_id(target)]
        speaker = target.get("speaker") or {"gender": target["gender"], "age": target["age"],
                                             "age_group": target["age_group"]}
        rows.append({"id": target_id(target), "label": target["label"], "speaker": speaker,
                     "target_scenario": target["target_scenario"],
                     "interaction_style": target["interaction_style"], "difficulty": target["difficulty"],
                     "challenge_type": target["challenge_type"],
                     "confusable_label": target["confusable_label"], "lexical_mode": target["lexical_mode"],
                     "source_candidate_id": card_row["source"]["source_candidate_id"],
                     "split_group": card_row["source"]["split_group"],
                     "source": {**card_row["source"], "event_card": card_row["event_card"]}})
    args.out.write_text(json.dumps({"version": "emotion-gold-v1-event-card-dialogue-smoke15-1",
                                    "total": len(rows), "rows": rows}, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"rows={len(rows)} out={args.out}")


if __name__ == "__main__":
    main()
