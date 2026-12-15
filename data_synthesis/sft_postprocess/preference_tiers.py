"""Versioned dataset admission; grades do not alter the frozen judge requests."""
from __future__ import annotations

from pathlib import Path

from .files import digest
from .preference_review import decide

POLICY = 'five-school-ab/v1'


def policy_identity() -> dict:
    names = ('preference_tiers.py', 'preference_evidence.py', 'preference_review.py', 'preference_rejudge.py')
    return dict(version=POLICY, implementation={n: digest(Path(__file__).with_name(n)) for n in names})


def decide_tier(means: dict, scores: dict, comparisons: list[dict], orders: list[list[str]]) -> dict:
    """A is strict score alignment; B allows ties/weak preference, never contrary scores."""
    if set(means) != {'s299', 'gpt'} or set(scores) != set(means):
        raise ValueError('both complete scores required for tiering')
    if (len(orders) != 2 or any(set(o) != set(means) or len(o) != 2 for o in orders)
            or orders[0] != list(reversed(orders[1])) or len(comparisons) != 2):
        raise ValueError('two counterbalanced comparisons required')
    if any(s.get('uncertain') or s.get('applicability_conflicts') for s in scores.values()):
        return dict(status='semantic_conflict', reason='unresolved_score_or_applicability', tier=None)
    strict = decide(means, scores, comparisons, orders)
    if strict['status'] == 'selected':
        return dict(strict, tier='A', admission_policy=POLICY, training_approved=False)
    if strict['status'] == 'excluded':
        return dict(strict, tier=None, admission_policy=POLICY)
    winners = strict['comparison_winners']
    if (winners[0] not in means or winners[0] != winners[1]
            or any(c['basis'] != 'current_need' or c['strength'] not in ('clear', 'weak') for c in comparisons)):
        return dict(strict, tier=None, admission_policy=POLICY)
    winner = winners[0]
    other = 'gpt' if winner == 's299' else 's299'
    if scores[winner]['severe_violation']:
        return dict(status='excluded', reason='winner_severe_violation', tier=None, admission_policy=POLICY)
    if means[winner] < means[other]:
        return dict(status='uncertain', reason='pointwise_comparison_disagreement', tier=None, admission_policy=POLICY)
    # A nonempty negative-evidence field needs review; the code cannot prove it is harmless.
    if any(i['evidence_neg'] for i in scores[winner]['items']):
        return dict(status='uncertain', reason='ordinary_preference_has_counterevidence', tier=None, admission_policy=POLICY)
    return dict(status='selected', tier='B', chosen_model=winner, rejected_model=other,
                means=means, comparison_winners=winners, admission_policy=POLICY,
                reason='consistent_evidenced_preference_without_strict_margin', training_approved=False)
