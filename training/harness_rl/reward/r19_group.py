"""Training group rewards and separately identified fixed-validation scores."""

from __future__ import annotations

import math
import time
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from harness_rl.reward.r19 import (
    Candidate,
    Components,
    Item,
    Observation,
    combine,
    unit,
)
from harness_rl.reward.r19_patient import compose_patient, patient_factors
from harness_rl.reward.r19_admission import admit
from harness_rl.reward.r19_assets import load_candidate, select
from harness_rl.reward.r19_runtime import VERSION, implementation_hash
from harness_rl.schema.errors import ScoringInfrastructureError


FIXED_EVAL = "r19-fixed-protocol-v1"


class AdmissionError(ValueError):
    """Preserve coverage diagnostics when the entire group is rejected."""

    def __init__(self, audit: dict[str, Any]):
        super().__init__("R19 group excluded: " + str(audit["reason"]))
        self.audit = audit


def compose_online(
    protocol: float, rubric: Mapping[str, float], components: Components, *, stage: int, safety: str
) -> float:
    """Compose admitted online factors under the R19 load-only length policy."""
    domains = ("", "Q", "QU", "QUTO", "QUTO", "QUTOL")
    if type(stage) is not int or stage not in range(1, 7) or set(rubric) != set(domains[stage - 1]):
        raise ValueError("missing/extra curriculum factor or invalid stage")
    if safety not in {"pass", "violation"}:
        raise ValueError("unknown safety")
    factors = {name: unit(value) for name, value in rubric.items()}

    def observed(value: float | None) -> float:
        if value is None:
            raise ValueError("missing native observation")
        return unit(value)

    if stage >= 2:
        factors["Q"] *= observed(components.readability)
    if stage >= 3:
        factors["U"] = (
            0.6 * factors["U"]
            + 0.1 * observed(components.emotion)
            + 0.3 * observed(components.risk)
        )
    if stage >= 4:
        factors["T"] *= observed(components.technique)
    if stage >= 5:
        factors["O"] *= observed(components.completion)
    reward = combine(protocol, factors)
    return -1.0 if safety == "violation" else reward


def evaluate(records: Sequence[dict[str, Any]]) -> list[float]:
    return evaluate_with_audit(records)[0]


def evaluate_with_audit(records: Sequence[dict[str, Any]]) -> tuple[list[float], dict[str, Any]]:
    """Revalidate structure and identity before constructing eight comparable rewards."""
    if len(records) != 8:
        raise ValueError("R19 requires eight complete records")
    first = records[0]
    library = load_candidate()
    from harness_rl.reward.r19_dispatch import load_profile
    from harness_rl.reward.r19_online import fingerprint

    profile_path = Path(
        os.environ.get(
            "HARNESS_R19_PROFILE",
            str(Path(__file__).resolve().parents[2] / "rubrics/v7/calibration_profile.json"),
        )
    )
    current_profile = fingerprint(load_profile(profile_path))
    wiring = implementation_hash()
    if any(row["implementation_hash"] != wiring for row in records):
        raise ValueError("R19 online implementation drift")
    if any(row["profile_hash"] != current_profile for row in records):
        raise ValueError("R19 active profile mismatch")
    patient_source = os.environ.get("HARNESS_PATIENT_SOURCE_SHA256")
    if first["context"]["curriculum"] >= 5:
        from harness_rl.r19_train import load_config

        pinned_source = load_config()["patient"]["source_sha256"]
        if patient_source and patient_source != pinned_source:
            raise ValueError("R19 active patient source mismatch")
        patient_source = pinned_source
    if patient_source and any(
        row.get("patient_source_sha256") != patient_source for row in records
    ):
        raise ValueError("R19 active patient source mismatch")
    for row in records:
        if row["version"] != VERSION or row["candidate_hash"] != library["sha256"]:
            raise ValueError("R19 implementation/candidate mismatch")
        for key in (
            "context",
            "context_hash",
            "evidence",
            "profile_hash",
            "state_hash",
            "group_id",
        ):
            if row[key] != first[key] or not row[key]:
                # C1 has an empty evidence set by design.
                if key != "evidence" or row[key] != first[key]:
                    raise ValueError("R19 group context/profile mismatch")
    context = first["context"]
    selection = select(library, **context, evidence=frozenset(first["evidence"]))
    items = {
        i["id"]: Item(i["id"], i["cluster"], tuple(i["score_values"]), i["opportunity"])
        for i in selection["enabled"]
        if i["mode"] == "reward"
    }
    candidates = [
        Candidate(
            row["id"],
            row["group_id"],
            row["state_hash"],
            row["candidate_hash"],
            context["curriculum"],
            {k: Observation(**v) for k, v in row["scores"].items()},
            row["safety"],
            row["protocol"],
        )
        for row in records
    ]
    weights = {i.cluster: library["clusters"][i.cluster]["weight"] for i in items.values()}
    result = admit(items, weights, candidates, expected_version=library["sha256"])
    if not result.valid:
        raise AdmissionError(result.audit())
    rewards = [
        compose_online(
            c.protocol,
            factors,
            Components(**row["components"]),
            stage=c.stage,
            safety=c.safety,
        )
        for c, factors, row in zip(candidates, result.rubric_factors, records)
    ]
    audit: dict[str, Any] = result.audit()
    if context["curriculum"] >= 5:
        try:
            details = patient_factors(records, candidates, items, result.common_items)
        except (KeyError, TypeError, ValueError) as exc:
            raise AdmissionError(
                {**audit, "valid": False, "v7_valid": True, "reason": str(exc)}
            ) from exc
        for i, (c, factors, row, detail) in enumerate(
            zip(candidates, result.rubric_factors, records, details)
        ):
            detail.update(id=c.id, v7=rewards[i])
            if detail["gY"] is not None and c.safety == "pass":
                native = compose_online(
                    1,
                    factors,
                    Components(**row["components"]),
                    stage=c.stage,
                    safety=c.safety,
                )
                rewards[i] = compose_patient(c.protocol, native, len(factors), detail["gY"])
        audit["patient"] = details
    return rewards, audit


def reward_group(args: Any, samples: Sequence[Any], **kwargs: Any) -> list[dict[str, Any]]:
    """Custom group RM output survives remote reward workers via the reward payload."""
    if not getattr(args, "group_rm", False) or getattr(args, "reward_key", None) != "score":
        raise ValueError("R19 requires group_rm and reward_key=score")
    evaluation = any(isinstance(s.metadata, dict) and "eval_dataset" in s.metadata for s in samples)
    try:
        if any(
            not isinstance(s.metadata, dict) or s.metadata.get("r19_pending") != 1 for s in samples
        ):
            raise ValueError("R19 episode failed or missing pending record")
        if evaluation and len(samples) == 1 and samples[0].metadata.get("r19_eval") == FIXED_EVAL:
            record = samples[0].metadata["r19_record"]
            if isinstance(record, dict) and record.get("generation_failure") is not None:
                generation = record.get("generation", {})
                if not isinstance(generation, dict):
                    raise ValueError("invalid generation diagnostic record")
                turns = generation.get("turns")
                if (
                    record.get("version") != VERSION
                    or record.get("generation_failure") != "empty_public_dialogue"
                    or record.get("safety") != "not_evaluated_empty_public"
                    or type(record.get("protocol")) not in (int, float)
                    or record["protocol"] != 0
                    or type(turns) is not int
                    or turns <= 0
                    or generation.get("isolated_turns") != turns
                ):
                    raise ValueError("invalid empty-public generation failure record")
                return [
                    dict(
                        score=0.0,
                        metric=FIXED_EVAL,
                        generation_failure="empty_public_dialogue",
                        safety="not_evaluated_empty_public",
                    )
                ]
            score = record["protocol"]
            if (
                not isinstance(record, dict)
                or record["version"] != VERSION
                or record["safety"] not in ("pass", "violation", "unknown")
                or type(score) not in (int, float)
                or not 0 <= score <= 1
            ):
                raise ValueError("invalid fixed evaluation record")
            if record["safety"] == "unknown":
                reason = "validation_error" if record.get("safety_validation_errors") else "unknown"
                return [dict(metric=FIXED_EVAL, score=None, excluded=reason)]
            return [
                dict(score=-1.0 if record["safety"] == "violation" else score, metric=FIXED_EVAL)
            ]
        group_start = time.monotonic()
        rewards, audit = evaluate_with_audit([s.metadata["r19_record"] for s in samples])
        if not evaluation:
            from harness_rl.reward.r19_dr_tulu import enabled, apply
            from harness_rl.rubric_evo.contracts import ServiceUnknown

            records = [s.metadata["r19_record"] for s in samples]
            updates = {s.metadata.get("r19_difficulty", {}).get("update") for s in samples}
            if len(updates) != 1:
                raise ValueError("mixed training updates in reward group")
            if enabled(records[0]["context"]["curriculum"], updates.pop()):
                try:
                    dr_start = time.monotonic()
                    rewards, audit["dr_tulu"] = apply(records, rewards, audit)
                    audit["dr_seconds"] = time.monotonic() - dr_start
                except (ServiceUnknown, ScoringInfrastructureError) as exc:
                    raise AdmissionError(
                        {**audit, "valid": False, "reason": "dr_tulu_unknown"}
                    ) from exc
    except (KeyError, TypeError, ValueError) as exc:
        if evaluation:
            raise ScoringInfrastructureError(
                "R19 evaluation contains an invalid complete group"
            ) from exc
        # A typed invalid transport envelope; filter MUST reject every sibling.
        rejection_audit = exc.audit if isinstance(exc, AdmissionError) else None
        return [
            dict(score=0.0, r19_valid=False, reason="invalid_group", r19_admission=rejection_audit)
            for _ in samples
        ]
    audit["group_scoring_seconds"] = time.monotonic() - group_start
    return [
        dict(score=value, r19_valid=True, version=VERSION, r19_admission=audit) for value in rewards
    ]


def group_is_valid(samples: Sequence[Any]) -> bool:
    """Independent admission guard rejects placeholders and non-R19 reward payloads."""
    if len(samples) != 8:
        return False
    for sample in samples:
        reward = sample.reward
        if (
            not isinstance(reward, dict)
            or reward.get("r19_valid") is not True
            or reward.get("version") != VERSION
            or type(reward.get("score")) not in (int, float)
            or not math.isfinite(reward["score"])
            or not -1 <= reward["score"] <= 1
        ):
            return False
    return True


def filter_group(args: Any, samples: Sequence[Any], **kwargs: Any) -> Any:
    from importlib import import_module

    DynamicFilterOutput = import_module("relax.engine.filters.base_types").DynamicFilterOutput

    keep = group_is_valid(samples)
    return DynamicFilterOutput(keep=keep, reason=None if keep else "r19_invalid_group")
