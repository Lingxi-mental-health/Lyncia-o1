"""Explicit C7 single-session reward route with immutable group configuration."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from harness_rl.c7_runtime import admit_group, reconcile_window
from harness_rl.r18_runtime import admitted_update
from harness_rl.reward.c7_aggregation import aggregate
from harness_rl.reward.c7_candidates import (
    assess_candidate,
    validate_definition,
    validate_activation_counts,
)
from harness_rl.schema.rubric_training import FactorInputs, RewardBundle, rubric_definition_hash


@dataclass(frozen=True)
class ScoreContext:
    bundle: RewardBundle
    definitions: tuple[Mapping[str, Any], ...]
    metadata: Mapping[str, Any]


def enabled() -> bool:
    return os.environ.get("HARNESS_C7") == "1"


def _validate_new_items(document: Mapping[str, Any], window: Mapping[str, Any], root: Path) -> None:
    previous = {}
    if window["start_update"] == 0:
        if window.get("parent") is not None:
            raise ValueError("initial window cannot have a parent")
    else:
        parent = reconcile_window(root, window["parent"])["manifest"]
        if (
            parent["state"] != "committed"
            or parent["run_id"] != window["run_id"]
            or parent["start_update"] + parent["updates"] != window["start_update"]
        ):
            raise ValueError("activation requires the committed preceding window")
        raw = Path(document["parent_bundle_file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != parent["bundle_sha256"]:
            raise ValueError("parent bundle hash mismatch")
        previous = {
            item["id"]: rubric_definition_hash(item) for item in json.loads(raw)["definitions"]
        }
    current = {item["id"]: rubric_definition_hash(item) for item in document["definitions"]}
    actual = {iid for iid, digest in current.items() if previous.get(iid) != digest}
    declared = document.get("new_ids", [])
    if (
        not isinstance(declared, list)
        or len(declared) != len(set(declared))
        or set(declared) != actual
    ):
        raise ValueError("declared new items differ from verified parent inventory")
    validate_activation_counts(
        {item["id"]: item["family"] for item in document["definitions"]}, actual
    )


def load_context(state: Any) -> ScoreContext:
    """Bind at admitted update before policy/judge side effects, then recheck at score."""
    raw = Path(os.environ["HARNESS_C7_BUNDLE_FILE"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != os.environ["HARNESS_C7_BUNDLE_SHA256"]:
        raise ValueError("C7 bundle hash mismatch")
    document = json.loads(raw)
    bundle = RewardBundle(**document["config"])
    # Non-baseline aggregation needs an independently calibrated, hash-bound verdict.
    if bundle.gamma != 2 or bundle.length_weight != 1:
        from harness_rl.reward.c7_calibration import choose_configuration

        calibration = document["calibration"]
        if any(
            document["splits"].get(case) != "calibration"
            for case in calibration["calibration_cases"]
        ):
            raise ValueError("aggregation evidence is outside the frozen calibration split")
        decision = choose_configuration(
            calibration["candidates"], calibration_cases=calibration["calibration_cases"]
        )
        selected = calibration["configurations"][decision["selected"]]
        if RewardBundle(**selected).as_dict() != bundle.as_dict():
            raise ValueError("bundle differs from independent calibration selection")
    definitions = document["definitions"]
    index = {}
    for item in definitions:
        validate_definition(item)
        if item["id"] in index or item["lifecycle"] != "active":
            raise ValueError("bundle requires unique active definitions")
        evidence = document["evidence"][item["id"]]
        if assess_candidate(evidence)["decision"] != "eligible":
            raise ValueError("dynamic rubric has not passed independent shadow admission")
        if evidence.get("definition_sha256") != rubric_definition_hash(item):
            raise ValueError("shadow evidence is not bound to the active definition")
        if any(document["splits"].get(case) != "calibration" for case in evidence["case_ids"]):
            raise ValueError("dynamic evidence is outside the frozen calibration split")
        index[item["id"]] = item
    expected = {iid for ids in bundle.dynamic_items.values() for iid in ids}
    if set(index) != expected or any(
        index[iid]["family"] != family
        for family, ids in bundle.dynamic_items.items()
        for iid in ids
    ):
        raise ValueError("dynamic definition inventory differs from bundle")
    validate_activation_counts(
        {i: d["family"] for i, d in index.items()}, set(document.get("new_ids", []))
    )
    if state.session_index < 2 or not state.history_list:
        raise ValueError("C7 requires frozen preceding history")
    applicable = []
    for item in definitions:
        condition = item["applicability"]
        if (
            condition == "always"
            or (condition == "has_frozen_history" and state.history_list)
            or (condition == "has_frozen_homework" and state.homework_assigned)
        ):
            applicable.append(item)
    by_family = {
        family: tuple(i["id"] for i in applicable if i["family"] == family)
        for family in bundle.dynamic_items
    }
    by_family = {family: ids for family, ids in by_family.items() if ids}
    group_bundle = RewardBundle(**{**bundle.as_dict(), "dynamic_items": by_family})
    if os.environ.get("RELAX_ROLLOUT_MODE", "train") != "train":
        return ScoreContext(
            RewardBundle(),
            (),
            {
                "c7_evaluation": "fixed_r18_audit",
                "c7_training_bundle_sha256": digest,
            },
        )
    update = admitted_update(os.environ["RELAX_SESSION_ID"])
    root = Path(os.environ["HARNESS_C7_WINDOW_ROOT"])
    window_id = os.environ["HARNESS_C7_WINDOW_ID"]
    window = reconcile_window(root, window_id)["manifest"]
    _validate_new_items(document, window, root)
    # This binding is an expected version, checked against real Sample.weight_versions
    # by validate_policy_group before an accepted group can enter optimization.
    expected_version = str(update - window["start_update"] + 1)
    admit_group(
        root,
        window_id=window_id,
        group_id=os.environ["RELAX_GROUP_ID"],
        update=update,
        bundle_sha256=digest,
        policy_identity="expected-weight-version:" + expected_version,
        applicability_sha256=group_bundle.sha256,
    )
    return ScoreContext(
        group_bundle,
        tuple(applicable),
        {
            "c7_update": update,
            "c7_window_start": window["start_update"],
            "c7_bundle_sha256": digest,
            "c7_applicability_sha256": group_bundle.sha256,
            "c7_window_id": window_id,
        },
    )


def apply_reward(
    result: Any, state: Any, inputs: FactorInputs, context: ScoreContext, chat: Any = None
) -> Any:
    """Keep the fixed R18 audit and score only pre-admitted dynamic criteria."""
    from harness_rl.reward import r16_judge as judge
    from harness_rl.reward.r16 import segments_for

    fixed_reward = result.ret
    fixed_factors = dict(result.r16_factors)
    scores = {}
    dynamic_audit = []
    for family in ("Q", "U", "T", "O", "L"):
        definitions = [
            dict(item, condition="always")
            for item in context.definitions
            if item["family"] == family
        ]
        if not definitions:
            continue
        allowed = {"therapy": state.modality, "therapy_stage": state.stage}
        if family == "L":
            allowed.update(
                history=state.history_list,
                frozen_goals=state.session_focus,
                homework=state.homework_assigned,
            )
        scored = judge.score_items(definitions, segments_for(result), allowed, chat)
        dynamic_audit.append(scored)
        for item in scored["result"]["items"]:
            if item["status"] != "scored" or item["score"] is None:
                raise judge.ScoringInfrastructureError(
                    "admitted dynamic rubric did not produce a valid score"
                )
            scores[item["id"]] = item["score"]
    outcome = aggregate(inputs, context.bundle, dynamic_scores=scores)
    result.ret = outcome.reward
    result.r16_factors = {"P": inputs.protocol, **outcome.factors}
    result.r16_audit.update(stage="C7", version=context.bundle.version)
    result.r16_audit["c7"] = {
        **context.metadata,
        "fixed_r18_reward": fixed_reward,
        "fixed_r18_factors": fixed_factors,
        "log_contributions": dict(outcome.log_contributions),
        "effective_mixing": dict(outcome.effective_mixing),
        "dynamic": dynamic_audit,
        "factor_inputs": {
            "protocol": inputs.protocol,
            "readability": inputs.readability,
            "rubric": dict(inputs.rubric),
            "emotion": inputs.emotion,
            "risk": inputs.risk,
            "technique": inputs.technique,
            "completion": inputs.completion,
            "longitudinal": inputs.longitudinal,
            "length": inputs.length,
        },
    }
    return result


def validate_policy_group(samples: Sequence[Any]) -> str:
    """Pinned Relax weight updater starts at zero and increments before each sync.

    This expectation must pass real-engine smoke before training admission. Empty,
    stale and mixed actual versions are rejected, not replaced with update labels.
    """
    if len(samples) != 8:
        raise ValueError("C7 requires eight complete samples")
    fields = ("c7_update", "c7_window_start", "c7_bundle_sha256", "c7_window_id")
    identities = {tuple(sample.metadata.get(k) for k in fields) for sample in samples}
    if len(identities) != 1 or any(v is None for v in next(iter(identities))):
        raise ValueError("C7 group identity mismatch")
    update, start, _, _ = next(iter(identities))
    if type(update) is not int or type(start) is not int or not 0 <= update - start < 25:
        raise ValueError("C7 group update is outside its window")
    versions = set()
    for sample in samples:
        actual = getattr(sample, "weight_versions", None)
        if not actual:
            raise ValueError("actual synchronized weight versions are missing")
        versions.update(str(v) for v in actual)
    expected = str(update - start + 1)
    if versions != {expected}:
        raise ValueError("stale or mixed actual synchronized policy versions")
    return expected
