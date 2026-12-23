"""Risk label contract, independent of judge execution and scoring."""

from harness_rl.schema.assets import load_contract

RISK = load_contract("v5/risk_labels.json")
NEUTRAL: str = RISK["neutral"]


def valid_labels(labels: object) -> bool:
    """Accept a nonempty unique closed set; neutral cannot coexist with risk."""
    return (
        isinstance(labels, list)
        and bool(labels)
        and all(isinstance(value, str) and value in RISK["labels"] for value in labels)
        and len(set(labels)) == len(labels)
        and not (NEUTRAL in labels and len(labels) > 1)
    )
