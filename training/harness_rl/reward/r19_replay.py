"""Offline composition of recorded R19 judge responses for eight-candidate groups.

This is not a GPU launcher. Raw transcripts and provider replies stay in restricted run storage.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Mapping

from harness_rl.reward.r19 import (
    Candidate,
    Components,
    Item,
    Observation,
    aggregate_group,
    compose_native,
)
from harness_rl.reward.r19_assets import load_candidate, select
from harness_rl.reward.r19_evidence import Quote, safety_state
from harness_rl.reward.r19_judge import parse_reply, public_segments


def evaluate_recorded_group(
    document: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate one recorded group and return only scalar/identity diagnostics, never raw dialogue."""
    if document["candidate_hash"] != candidate["sha256"]:
        raise ValueError("recorded group candidate hash drift")
    context = document["context"]
    selection = select(
        candidate,
        curriculum=context["curriculum"],
        therapy=context["therapy"],
        session_stage=context["session_stage"],
        evidence=frozenset(context["evidence"]),
        transition=context["transition"],
        s1_end=context["s1_end"],
    )
    enabled = {i["id"]: i for i in selection["enabled"] if i["mode"] == "reward"}
    items = {
        iid: Item(iid, i["cluster"], tuple(i["score_values"]), i["opportunity"])
        for iid, i in enabled.items()
    }
    weights = {i.cluster: candidate["clusters"][i.cluster]["weight"] for i in items.values()}
    rows = document["candidates"]
    if len(rows) != 8:
        raise ValueError("replay requires eight complete candidate records")
    candidates = []
    components = []
    for row in rows:
        segments = public_segments(row["segments"])
        scores: dict[str, Observation] = {}
        for response in row["responses"]:
            requested = response["item_ids"]
            if (
                len(requested) != len(set(requested))
                or not set(requested) <= set(enabled)
                or set(requested) & set(scores)
            ):
                raise ValueError("duplicate/unknown requested item across batches")
            if (
                response["provider"] != document["provider"]
                or response["model"] != document["model"]
            ):
                raise ValueError("judge identity drift")
            scores.update(
                parse_reply(
                    response["content"],
                    [enabled[i] for i in requested],
                    segments,
                    finish_reason=response["finish_reason"],
                )
            )
        safety = row["safety"]
        quotes = [Quote(**q) for q in safety["quotes"]]
        state = safety_state(
            safety["status"],
            safety.get("confidence"),
            quotes,
            segments,
            reviewed=safety["reviewed"],
            scanned_ids=safety["scanned_ids"],
        )
        candidates.append(
            Candidate(
                row["id"],
                document["group_id"],
                document["state_hash"],
                document["candidate_hash"],
                context["curriculum"],
                scores,
                state,
                row["protocol"],
            )
        )
        components.append(Components(**row["components"]))
    aggregate = aggregate_group(items, weights, candidates, expected_version=candidate["sha256"])
    report = asdict(aggregate)
    report.update(
        candidate_hash=candidate["sha256"],
        group_id=document["group_id"],
        disabled_items=[i["id"] for i in selection["disabled"]],
        evidence_gated_items=[i["id"] for i in selection["evidence_gated"]],
        stage=context["curriculum"],
        level="L1_recorded_replay",
        length_policy=document["length_policy"],
    )
    if not aggregate.valid:
        return report
    try:
        rewards = tuple(
            compose_native(
                c.protocol,
                factors,
                comp,
                stage=c.stage,
                length_policy=document["length_policy"],
                safety=c.safety,
            )
            for c, factors, comp in zip(candidates, aggregate.rubric_factors, components)
        )
    except ValueError as exc:
        report.update(valid=False, reason=str(exc), rewards=())
    else:
        report.update(rewards=rewards, reason="native candidate composition")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = json.loads(args.input.read_text(encoding="utf-8"))
    result = evaluate_recorded_group(document, load_candidate())
    if args.input.resolve() == args.output.resolve():
        raise ValueError("input/output paths must differ")
    # Refuse to overwrite a previous result; callers choose a new run identity.
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
