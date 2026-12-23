"""Versioned common-item admission over the immutable candidate. No judge calls."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Mapping, Sequence

from harness_rl.reward.r19 import Candidate, GroupResult, Item, _common, aggregate_group

POLICY = "r19-common-na-v4-coverage90"
MIN_GROUP_PERCENT = 90
MIN_CLUSTER_PERCENT = 80


def policy_config() -> dict[str, object]:
    return dict(
        policy=POLICY,
        min_group_percent=MIN_GROUP_PERCENT,
        min_cluster_percent=MIN_CLUSTER_PERCENT,
        cluster_coverage_rule="all_for_1_2_one_loss_for_3_4_else_percent",
        coverage_baseline="enabled_minus_all_na",
    )


def minimum_cluster_retained(baseline: int) -> int:
    """Required common items after all-NA removal, with integer-only boundaries."""
    if type(baseline) is not int or baseline < 0:
        raise ValueError("cluster baseline must be a nonnegative integer")
    if baseline <= 2:
        return baseline
    if baseline <= 4:
        return baseline - 1
    return (MIN_CLUSTER_PERCENT * baseline + 99) // 100


@dataclass(frozen=True)
class AdmissionResult(GroupResult):
    mixed_na: tuple[str, ...] = ()
    coverage: Mapping[str, tuple[int, int]] = field(default_factory=dict)

    def audit(self) -> dict[str, object]:
        return dict(
            policy=POLICY,
            valid=self.valid,
            reason=self.reason,
            common_items=list(self.common_items),
            all_na=list(self.omitted_na),
            mixed_na=list(self.mixed_na),
            coverage={k: dict(retained=v[0], baseline=v[1]) for k, v in self.coverage.items()},
        )


def admit(
    items: Mapping[str, Item],
    weights: Mapping[str, float],
    candidates: Sequence[Candidate],
    *,
    expected_version: str,
) -> AdmissionResult:
    """Validate every observation before masking; keep all eight candidates intact."""
    baseline = aggregate_group(items, weights, candidates, expected_version=expected_version)
    mixed_error = "mixed opportunity needs independent review; group excluded"
    if not baseline.valid and baseline.reason != mixed_error:
        return AdmissionResult(**asdict(baseline))
    # Reuse the frozen observation validator for every row. A mixed item may not
    # hide a malformed score/NA, even if the baseline stopped at an earlier item.
    try:
        for candidate in candidates:
            _common(items, [candidate])
    except ValueError as exc:
        return AdmissionResult(False, str(exc), (), (), ())
    all_na = tuple(sorted(i for i in items if all(c.scores[i].status == "na" for c in candidates)))
    mixed = tuple(sorted(i for i in items if len({c.scores[i].status for c in candidates}) == 2))
    comparable = set(items) - set(all_na)
    retained = comparable - set(mixed)
    clusters = {item.cluster for item in items.values()}
    coverage = {"group": (len(retained), len(comparable))}
    for cluster in sorted(clusters):
        members = {i for i in comparable if items[i].cluster == cluster}
        coverage[cluster] = (len(members & retained), len(members))

    def rejected(reason: str) -> AdmissionResult:
        return AdmissionResult(
            False, reason, (), tuple(sorted(retained)), all_na, mixed_na=mixed, coverage=coverage
        )

    if any(coverage[k][0] == 0 for k in clusters):
        return rejected("empty enabled cluster")
    if 100 * len(retained) < MIN_GROUP_PERCENT * len(comparable):
        return rejected(f"group coverage below {MIN_GROUP_PERCENT}%")
    if any(coverage[k][0] < minimum_cluster_retained(coverage[k][1]) for k in clusters):
        return rejected("cluster coverage below size-aware minimum")
    filtered = {i: item for i, item in items.items() if i not in mixed}
    rows = [replace(c, scores={i: c.scores[i] for i in filtered}) for c in candidates]
    result = aggregate_group(filtered, weights, rows, expected_version=expected_version)
    return AdmissionResult(**asdict(result), mixed_na=mixed, coverage=coverage)
