#!/usr/bin/env python3
"""Merge generated adaptations and independent reviews into candidate records."""

from __future__ import annotations

import argparse, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--adapted",type=Path,default=BASE/"adapted_pilot_30.sol.jsonl")
    ap.add_argument("--reviews",type=Path,default=BASE/"adapted_pilot_30.gemini37.review.jsonl")
    ap.add_argument("--human-review",type=Path,
                    help="Optional JSONL decisions overriding non-pass model reviews")
    ap.add_argument("--out",type=Path,default=BASE/"adapted_pilot_30.candidates.jsonl"); args=ap.parse_args()
    generated={x["id"]:x for x in map(json.loads,args.adapted.open()) if x.get("status")=="ok"}
    reviews={x["id"]:x for x in map(json.loads,args.reviews.open()) if x.get("status")=="ok"}
    human={x["id"]:x for x in map(json.loads,args.human_review.open())} if args.human_review else {}
    if set(generated)!=set(reviews): raise ValueError("generation/review id mismatch")
    unknown_human=set(human)-set(generated)
    if unknown_human: raise ValueError(f"unknown human review ids: {sorted(unknown_human)}")
    rows=[]
    for id_,g in generated.items():
        a=g["adapted"]; rv=reviews[id_]
        model_decision=rv["review"]["decision"]
        hr=human.get(id_)
        if model_decision != "pass" and not hr:
            raise ValueError(f"non-pass model review lacks human decision: {id_}")
        if hr and hr["status"] not in {"approved", "rejected"}:
            raise ValueError(f"unresolved human decision for {id_}: {hr['status']}")
        # In this review UI, rejecting a non-pass item rejects its original label;
        # the retained utterance adopts Gemini's observed label. An approval uses
        # the human-selected label.
        final_label=(rv["review"]["observed_label"] if hr and hr["status"] == "rejected"
                     else hr["label"] if hr else g["label"])
        case_scenario=hr["caseScenario"] if hr else a["case_scenario"]
        utterance_scenario=hr["utteranceScenario"] if hr else g["target_scenario"]
        original_source = g["source"]
        source = {key: original_source.get(key) for key in
                  ("corpus", "dialog_id", "turn_id", "turn_index", "context_window_version")}
        rows.append({"id":id_,"text":a["text"],"label":final_label,"speaker":g["speaker"],
                     "context":a["context"],"background":a["background"],
                     "case_scenario":{"scenario":case_scenario},
                     "utterance_scenario":{"scenario":utterance_scenario},
                     "target_scenario":utterance_scenario,
                     "construction":{"method":"adapted","source_candidate_id":g["source_candidate_id"],
                                     "text_modified":True,"change_summary":a["change_summary"],
                                     "interaction_style":g.get("interaction_style"),
                                     "difficulty":g.get("difficulty"),
                                     "challenge_type":g.get("challenge_type"),
                                     "confusable_label":g.get("confusable_label"),
                                     "lexical_mode":g.get("lexical_mode"),
                                     "provider":g["provider"],"model":g["model"],
                                     "prompt_version":g["prompt_version"],"usage":g["usage"]},
                     "source":source,"split_group":g["split_group"],
                     "review":{"gold_status":("accepted_gemini_relabel_after_human_reject"
                                                 if hr and hr["status"] == "rejected"
                                                 else "accepted_human_review" if hr
                                                 else "accepted_model_review"),
                               "original_label":g["label"],"model_review":rv["review"],
                               "provider":rv["provider"],"model":rv["model"],
                               "prompt_version":rv["prompt_version"],"usage":rv["usage"],
                               "human_review":hr}})
    if len({r["id"] for r in rows})!=len(rows):
        raise ValueError("expected unique candidate ids")
    args.out.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    print(f"rows={len(rows)} out={args.out}")

if __name__=="__main__": main()
