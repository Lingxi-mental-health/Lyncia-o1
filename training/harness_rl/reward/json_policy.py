"""Judge JSON post-processing policy for the json_object transport.

Every structured judge call already sends ``response_format={"type": "json_object"}``
and validates the reply against the caller's schema locally (ADR-0002). This module
decides what happens around that validation:

* ``single`` (default): one attempt; a schema violation is an infrastructure failure.
  Nested legacy batch formats are kept. This is the compatible default.
* ``regenerate-v1``: a schema-invalid or truncated reply is regenerated with
  validation feedback (``HARNESS_JUDGE_JSON_REGENERATIONS``, 0–3, default 3), then
  discarded as invalid if still wrong; skill consistency uses the flat
  ``c7-flat-skills-v1`` response and readability ``c7-causal-readability-v3``.

C7 keeps its own switches (``HARNESS_C7`` / ``HARNESS_C7_SCORING_RETRIES``) unchanged.
"""

from __future__ import annotations

import os

POLICY_ENV = "HARNESS_JUDGE_JSON_POLICY"
REGENERATIONS_ENV = "HARNESS_JUDGE_JSON_REGENERATIONS"
POLICIES = ("single", "regenerate-v1")


def policy() -> str:
    value = os.environ.get(POLICY_ENV, "single")
    if value not in POLICIES:
        raise ValueError(f"{POLICY_ENV} must be one of {POLICIES}")
    return value


def regenerate() -> bool:
    """The generic regenerate-v1 policy is selected (outside C7 budgets)."""
    return policy() == "regenerate-v1" and os.environ.get("HARNESS_C7") != "1"


def _c7_discard() -> bool:
    return os.environ.get("HARNESS_C7") == "1" and "HARNESS_C7_SCORING_RETRIES" in os.environ


def discard_policy_active() -> bool:
    """Bounded regeneration/discard routing is used for scoring calls."""
    return _c7_discard() or regenerate()


def scoring_retries() -> int:
    """Shared retry allowance for one scoring call (transport and malformed JSON)."""
    policy()  # reject an unknown policy before any scoring call
    if _c7_discard():
        raw, name = os.environ["HARNESS_C7_SCORING_RETRIES"], "C7 scoring retries"
    else:
        raw, name = os.environ.get(REGENERATIONS_ENV, "3"), REGENERATIONS_ENV
    retries = int(raw)
    if not 0 <= retries <= 3:
        raise ValueError(f"{name} must be between zero and three")
    return retries


def flat_batches() -> bool:
    """Use the flat skill and causal readability response contracts."""
    return os.environ.get("HARNESS_C7") == "1" or regenerate()
