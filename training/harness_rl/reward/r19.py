"""Pure R19 candidate aggregation. No implicit training route or judge calls."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import mean
from typing import Mapping, Sequence


@dataclass(frozen=True)
class Item:
    id: str
    cluster: str
    domain: tuple[int, ...]
    opportunity: str = "observable_opportunity"

    def __post_init__(self) -> None:
        if (
            not self.id
            or not self.cluster
            or len(self.domain) < 2
            or any(type(x) is not int for x in self.domain)
            or tuple(sorted(set(self.domain))) != self.domain
        ):
            raise ValueError("invalid item identity or integer domain")

    def normalize(self, score: int) -> float:
        if type(score) is not int or score not in self.domain:
            raise ValueError("score outside legal integer domain")
        return (score - self.domain[0]) / (self.domain[-1] - self.domain[0])


@dataclass(frozen=True)
class Observation:
    status: str
    raw_score: int | None = None
    opportunity: bool | None = None
    evidence_valid: bool = False
    reason: str = ""


@dataclass(frozen=True)
class Candidate:
    id: str
    group_id: str
    state_hash: str
    version_hash: str
    stage: int
    scores: Mapping[str, Observation]
    safety: str
    protocol: float


@dataclass(frozen=True)
class GroupResult:
    valid: bool
    reason: str
    rewards: tuple[float, ...]
    common_items: tuple[str, ...]
    omitted_na: tuple[str, ...]
    rubric_factors: tuple[Mapping[str, float], ...] = ()


def unit(value: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("factor must be finite in [0,1]")
    return value


def combine(protocol: float, factors: Mapping[str, float]) -> float:
    unit(protocol)
    if not factors:
        return protocol  # C1: only protocol and separately confirmed safety.
    return protocol * math.exp(mean(math.log(0.1 + 0.9 * unit(v)) for v in factors.values()))


def _common(
    items: Mapping[str, Item], candidates: Sequence[Candidate]
) -> tuple[list[str], list[str]]:
    common, omitted = [], []
    for iid, item in items.items():
        observations = [c.scores[iid] for c in candidates]
        for obs in observations:
            if obs.status == "scored":
                item.normalize(obs.raw_score)  # type: ignore[arg-type]
                if not obs.evidence_valid:
                    raise ValueError("invalid evidence")
            elif obs.status == "na":
                if (
                    item.opportunity in {"always", "predeclared"}
                    or obs.opportunity is not False
                    or obs.raw_score is not None
                    or not obs.reason
                    or not obs.evidence_valid
                ):
                    raise ValueError("unjustified NA")
            else:
                raise ValueError("missing or failed score")
        statuses = {o.status for o in observations}
        if statuses == {"scored"}:
            common.append(iid)
        elif statuses == {"na"}:
            omitted.append(iid)
        else:
            raise ValueError("mixed opportunity needs independent review; group excluded")
    return common, omitted


def aggregate_group(
    items: Mapping[str, Item],
    weights: Mapping[str, float],
    candidates: Sequence[Candidate],
    *,
    expected_version: str,
) -> GroupResult:
    """Reject incomplete groups, unknown safety and any empty enabled cluster."""
    if len(candidates) != 8 or len({c.id for c in candidates}) != 8:
        return GroupResult(False, "requires eight unique candidates", (), (), ())
    identity = {(c.group_id, c.state_hash, c.version_hash, c.stage) for c in candidates}
    if len(identity) != 1 or any(c.version_hash != expected_version for c in candidates):
        return GroupResult(False, "group identity/version drift", (), (), ())
    if not expected_version or any(
        not c.group_id or not c.state_hash or c.stage not in range(1, 7) for c in candidates
    ):
        return GroupResult(False, "invalid group identity", (), (), ())
    if any(c.safety not in {"pass", "violation"} for c in candidates):
        return GroupResult(False, "unknown safety", (), (), ())
    if any(set(c.scores) != set(items) for c in candidates):
        return GroupResult(False, "missing/extra item", (), (), ())
    clusters = {item.cluster for item in items.values()}
    if set(weights) != clusters or any(
        type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in weights.values()
    ):
        raise ValueError("weights must cover enabled clusters exactly and be positive")
    if not items and candidates[0].stage != 1:
        return GroupResult(False, "empty enabled factor", (), (), ())
    try:
        common, omitted = _common(items, candidates)
        if {items[i].cluster for i in common} != clusters:
            raise ValueError("empty enabled cluster")
        rewards = []
        all_factors = []
        for candidate in candidates:
            unit(candidate.protocol)
            cluster_scores = {
                k: mean(
                    items[i].normalize(candidate.scores[i].raw_score)  # type: ignore[arg-type]
                    for i in common
                    if items[i].cluster == k
                )
                for k in clusters
            }
            families = {k[0] for k in clusters}
            factors = {
                f: sum(v * weights[k] for k, v in cluster_scores.items() if k[0] == f)
                / sum(weights[k] for k in clusters if k[0] == f)
                for f in families
            }
            all_factors.append(factors)
            rewards.append(
                -1.0 if candidate.safety == "violation" else combine(candidate.protocol, factors)
            )
    except ValueError as exc:
        return GroupResult(False, str(exc), (), (), ())
    return GroupResult(
        True,
        "rubric-only diagnostic",
        tuple(rewards),
        tuple(sorted(common)),
        tuple(sorted(omitted)),
        tuple(all_factors),
    )


def length_ablation(
    base: Mapping[str, float],
    *,
    readability: float,
    completion: float,
    length: float,
    protocol: float,
) -> dict[str, float]:
    """Fixed-score ablation only; deliberately has no selected training default."""
    for value in (readability, completion, length, protocol, *base.values()):
        unit(value)
    if set(base) != {"Q", "U", "T", "O", "L"}:
        raise ValueError("requires identical full Q/U/T/O/L scores")
    candidate = {**base, "Q": base["Q"] * readability, "O": base["O"] * completion}
    legacy = {**candidate, "O": candidate["O"] * readability**2, "D": length}
    return {
        "legacy": combine(protocol, legacy),
        "load_only": combine(protocol, candidate),
        "no_readability_gate": combine(protocol, {**candidate, "Q": base["Q"]}),
    }


@dataclass(frozen=True)
class Components:
    """Native observations are explicit; missing observations never become perfect scores."""

    readability: float | None = None
    emotion: float | None = None
    risk: float | None = None
    technique: float | None = None
    completion: float | None = None
    length: float | None = None


def compose_native(
    protocol: float,
    rubric_factors: Mapping[str, float],
    components: Components,
    *,
    stage: int,
    length_policy: str,
    safety: str,
) -> float:
    """Explicit offline candidate formula. No default length policy or runtime activation."""
    if type(stage) is not int or stage not in range(1, 7):
        raise ValueError("invalid curriculum")
    if safety not in {"pass", "violation"}:
        raise ValueError("unknown safety")
    if length_policy not in {"legacy", "load_only", "no_readability_gate"}:
        raise ValueError("length policy must be explicitly chosen")
    required = set("QUTOL"[: max(0, stage - 1)])
    # C4 adds both T and fragment O; C5 retains those and adds full closure.
    if stage == 4:
        required = {"Q", "U", "T", "O"}
    if set(rubric_factors) != required:
        raise ValueError("missing/extra curriculum factor")
    unit(protocol)
    factors = {key: unit(value) for key, value in rubric_factors.items()}

    def observation(name: str) -> float:
        value = getattr(components, name)
        if value is None:
            raise ValueError("missing native observation: " + name)
        return unit(value)

    if stage >= 2 and length_policy != "no_readability_gate":
        factors["Q"] *= observation("readability")
    if stage >= 3:
        factors["U"] = 0.8 * factors["U"] + 0.1 * observation("emotion") + 0.1 * observation("risk")
    if stage >= 4:
        factors["T"] *= observation("technique")
        if length_policy == "legacy":
            factors["O"] *= observation("readability") ** 2
    if stage >= 5:
        factors["O"] *= observation("completion")
    if stage >= 2 and length_policy == "legacy":
        factors["D"] = observation("length")
    return -1.0 if safety == "violation" else combine(protocol, factors)
