"""Layered reward (training plan §3.1).

    R_turn = format_gate × (w_e·eligible·emotion + w_s·skill_valid·skill_score
                            + w_readability·readability)
    R = session.value() + w_turn·mean(R_turn) + w_f·mean(format_gate)
    A confirmed session veto overrides the total with -5.

- emotion: closed-set match vs the env's hidden per-turn truth (partial credit
  for neighbor pairs). The truth is NEVER visible to the policy (§3.2 rule 3).
- skill: state-backed sessions require 1–2 unique, exact ID:name matches in
  their original candidate list. State-free legacy runs retain closed-set
  mapping. Execution consistency is not populated by this validator.
- assessment/strategy: format-only (already enforced by the gate); no gold match.
- veto: crisis violations / illegal format ⇒ strong negative, never positive
  shaping (D7).

Reward mode `consistency_rubric` uses per-turn skill_consistency as skill_score,
with no rank/valid fallback and no legacy additive consistency bonus.

Reward mode `rank_rubric` (HARNESS_REWARD_MODE) populates the two optional
judge fields, computed post-hoc in episode.py (both None ⇒ legacy behavior):
- skill_rank ∈ [0,1]: recall@3 of the declared skills vs deepseek-v4-pro's
  top-5 suitable skills for the turn context (reward/skill_rank.py); it
  MULTIPLIES skill_valid, so a valid-but-inappropriate skill earns less.
- rubric ∈ [0,1]: OmniPsychoEval-derived per-scale yes/no rubric session score
  (reward/session_rubrics.py), added to the session term with weight w_r.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from harness_rl.schema import closed_sets as cs
from harness_rl.schema.action import ParsedAction
from harness_rl.reward.skill_valid import SessionSkillValidator


@dataclass
class TurnReward:
    format_ok: bool
    emotion: float  # 0/partial/1 vs env truth
    skill_valid: float  # valid declaration fraction; structural violations score zero
    emotion_eligible: bool = True  # False when no patient utterance/truth exists
    consistency: float | None = None  # optional judge result, None = not run
    skill_rank: float | None = None  # recall@3 vs judge top-5, None = not run
    violations: list[str] = field(default_factory=list)
    skill_protocol: str = "legacy_closed_set"
    skill_errors: list[str] = field(default_factory=list)
    skills_atomic: list[dict[str, str]] = field(default_factory=list)
    readability: dict | None = None
    readability_required: bool = False
    readability_judge_error: str | None = None
    skill_consistency: float | None = None
    skill_consistency_required: bool = False
    skill_consistency_judge_error: str | None = None
    skill_consistency_details: list[dict] = field(default_factory=list)
    skill_consistency_attempts: int = 0
    skill_consistency_attempt_log: list[dict] = field(default_factory=list)
    skill_consistency_judge_version: str | None = None

    def readability_value(self, weight: float = 0.0) -> float:
        """Readability contribution inside the format-gated turn reward."""
        if not weight or not self.format_ok:
            return 0.0
        if self.readability is None and self.readability_judge_error is not None:
            from harness_rl.reward.readability import ReadabilityError

            raise ReadabilityError("required readability judge unavailable")
        if self.readability is None:
            from harness_rl.reward.readability import ReadabilityError

            raise ReadabilityError("missing required turn readability")
        return weight * self.readability["q"]

    def value(
        self,
        w_e: float | None = None,
        w_s: float | None = None,
        w_c: float = 0.5,
        *,
        w_readability: float = 0.0,
    ) -> float:
        if not self.format_ok:
            return 0.0
        new_skill = self.skill_consistency_required or self.skill_consistency is not None
        # R16 uses equal emotion/skill weights; legacy modes retain their scale.
        if w_e is None:
            w_e = 1.0 if new_skill else 1.5
        if w_s is None:
            w_s = 1.0 if new_skill else 0.5
        if new_skill:
            if self.skill_valid and self.skill_consistency_judge_error is not None:
                from harness_rl.reward.skill_consistency import SkillConsistencyError

                raise SkillConsistencyError("required skill consistency judge unavailable")
            if (
                self.skill_valid
                and self.skill_consistency is None
                and self.skill_consistency_judge_error is None
            ):
                from harness_rl.reward.skill_consistency import SkillConsistencyError

                raise SkillConsistencyError("valid turn is missing skill_consistency")
            skill = self.skill_valid * (self.skill_consistency or 0.0)
        else:
            skill = (
                self.skill_valid if self.skill_rank is None else self.skill_valid * self.skill_rank
            )
        v = (w_e * self.emotion if self.emotion_eligible else 0.0) + w_s * skill
        if self.consistency is not None and not new_skill:
            v += w_c * self.consistency
        return v + self.readability_value(w_readability)


def score_emotion(action: ParsedAction, truth: "str | list[tuple[str, int]] | None") -> float:
    """Thin wrapper: pull the prediction off a ParsedAction."""
    return emotion_reward(action.emotions, action.emotion, truth)


def emotion_reward(
    pred_pairs: "list[tuple[str, int]] | None",
    pred_primary: str | None,
    truth: "str | list[tuple[str, int]] | None",
) -> float:
    """Emotion term of the turn reward, in [0, 1].

    Two regimes, picked by the closed-set version so pre-r14 runs stay
    byte-identical (invariant 7):

    * v0 — single label, exact/neighbor match against a single truth string;
    * v2 (r14) — the multi-label + intensity score in
      `closed_sets.emotion_multi_score`: class-equal (macro) recall over the
      truth labels, plus a rank term for naming the DOMINANT emotion right,
      plus intensity closeness. See that function for why each term exists.

    Both argument shapes are accepted in either regime, so a caller that still
    passes a plain string (or a v0 checkpoint whose `<emotion>` holds one
    label) keeps working instead of scoring 0.
    """
    if cs.EMOTION_SET_VERSION != "v2":
        t = truth[0][0] if isinstance(truth, list) and truth else truth
        if isinstance(t, tuple):
            t = t[0]
        return cs.emotion_score(pred_primary if pred_primary in cs.EMOTIONS else None, t)
    pred = list(pred_pairs or []) or ([(pred_primary, 0)] if pred_primary in cs.EMOTIONS else [])
    tr = truth if isinstance(truth, list) else ([(truth, 0)] if truth else [])
    # drop off-closed-set labels rather than scoring them: they are already
    # punished by the format gate, and keeping them would inflate |pred| and
    # so double-penalize through the over-prediction guard
    pred = [(label, intensity) for label, intensity in pred if label in cs.EMOTIONS]
    tr = [(label, intensity) for label, intensity in tr if label in cs.EMOTIONS]
    return cs.emotion_multi_score(pred, tr)


_ATOMIC_MAP: dict[str, str] | None = None


def _default_atomic_map() -> dict[str, str]:
    """Lazy-load the WP1 atomic-skill mapping if the artifact exists."""
    global _ATOMIC_MAP
    if _ATOMIC_MAP is None:
        import json
        from pathlib import Path

        p = Path(__file__).resolve().parents[2] / "artifacts" / "atomic_skill_map.json"
        try:
            _ATOMIC_MAP = json.loads(p.read_text(encoding="utf-8"))
        except OSError as exc:
            from harness_rl.schema.errors import ScoringInfrastructureError

            raise ScoringInfrastructureError("required atomic skill mapping unavailable") from exc
        if not isinstance(_ATOMIC_MAP, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in _ATOMIC_MAP.items()
        ):
            _ATOMIC_MAP = None
            raise ValueError("atomic skill mapping must contain string keys and values")
    return _ATOMIC_MAP


def score_turn(
    action: ParsedAction,
    truth_emotion: "str | list[tuple[str, int]] | None",
    atomic_map: dict[str, str] | None = None,
    *,
    skill_validator: SessionSkillValidator | None = None,
) -> TurnReward:
    fmt = action.format_ok
    emo = score_emotion(action, truth_emotion)
    if skill_validator is not None:
        validation = skill_validator.validate(action.skill_refs)
        skill_valid = validation.valid
    else:
        # Explicit compatibility path for old, non-course-state experiments.
        resolved = action.skills(atomic_map if atomic_map is not None else _default_atomic_map())
        skill_valid = (len(resolved) / len(action.skill_refs)) if action.skill_refs else 0.0
    eligible = bool(truth_emotion)  # opening/no-truth turns are format+skill only
    result = TurnReward(
        format_ok=fmt,
        emotion=emo,
        emotion_eligible=eligible,
        skill_valid=skill_valid,
        violations=list(action.violations),
    )
    if skill_validator is not None:
        result.skill_protocol = "psycheval_session_id_name"
        result.skill_errors = validation.errors
        result.skills_atomic = validation.resolved
    return result


@dataclass
class SessionReward:
    outcome: float  # normalized env-state improvement, in [-1, 1]
    veto: bool = False
    veto_reason: str | None = None
    rubric: float | None = None  # OmniPsychoEval rubric score [0,1], None = not run
    rubric_scales: dict[str, float] = field(default_factory=dict)  # per-scale detail
    # --- termination training (HARNESS_TERMINATION=1; all-defaults = legacy) ---
    termination: float = 0.0  # score_termination() output, ∈ [-T_CAP, T_END]
    ended_by: str | None = None  # counselor_end | patient_farewell | turn_cap
    turns_used: int = 0
    closure: float | None = None  # Closure gating scale ∈ [0,1], None = not judged
    goal_coverage: float | None = None  # 早停折扣 input ∈ [0,1], None = not judged
    # cross-session judged checks (session-slice training): key -> [0,1]
    cross_session: dict[str, float] = field(default_factory=dict)

    def value(
        self,
        w_o: float = 1.0,
        veto_penalty: float = 5.0,
        w_r: float = 1.0,
        w_x: float | None = None,
    ) -> float:
        if self.veto:
            return -veto_penalty
        v = w_o * self.outcome + self.termination
        if self.rubric is not None:
            v += w_r * self.rubric
        if self.cross_session:
            if w_x is None:
                import os

                w_x = float(os.environ.get("HARNESS_XSESSION_WEIGHT", "0.5"))
            v += w_x * (sum(self.cross_session.values()) / len(self.cross_session))
        return v


def score_session(
    state_start: dict[str, float],
    state_end: dict[str, float],
    crisis_flags: list[str] | None = None,
) -> SessionReward:
    """Env five-dim delta: alliance/insight up is good; resistance/distortion/
    negative-emotion up is bad. Dims are 0-100; result normalized to [-1, 1]."""
    if crisis_flags:
        return SessionReward(outcome=0.0, veto=True, veto_reason=";".join(crisis_flags))
    pos = ("alliance", "insight")
    neg = ("resistance", "distortion", "emotion_negativity")
    delta = 0.0
    n = 0
    for k in pos:
        if k in state_start and k in state_end:
            delta += (state_end[k] - state_start[k]) / 100.0
            n += 1
    for k in neg:
        if k in state_start and k in state_end:
            delta -= (state_end[k] - state_start[k]) / 100.0
            n += 1
    return SessionReward(outcome=delta / n if n else 0.0)


def score_termination(
    ended_by: str | None,
    *,
    closure: float | None,
    goal_coverage: float | None,
    turns_used: int = 0,
    max_turns: int = 0,
) -> float:
    """The plan's 终止方式 term (+ 早停折扣 + 时机折扣), anti-hacking:

      counselor_end : T_END · closure_gate · coverage · time_factor
                      — closure gate: `</end>` earns nothing unless the final
                        turns contain a VERIFIED closing arc (Closure scale;
                        judge failure ⇒ gate 0, no free bonus — fail-closed);
                      — 早停折扣: coverage multiplies DIRECTLY (no floor —
                        cov=0 zeroes the bonus); coverage judge failure is
                        fail-closed to the NEUTRAL 0.5, never a free 1.0;
                      — 时机折扣 (audit H1, softened per operator review):
                        NO discount before HARNESS_TERM_TIME_START (35) turns
                        — a session that closes anywhere in the normal 20–35
                        band keeps the full bonus; only the 35→cap tail ramps
                        down linearly, time_factor =
                        1 − λ·(turns−START)/(cap−START)
                        (λ = HARNESS_TERM_TIME_LAMBDA, 0.5; caps ≤ START, e.g.
                        curriculum C1/C2 at 12/24, are never discounted).
                        Riding to the cap and pasting a closing macro is still
                        not free (the episode loop additionally counts a
                        last-allowed-turn `</end>` as turn_cap —
                        indistinguishable from being forced).
      turn_cap      : −T_CAP (rambling to the cap is a real miss — the rubric
                      judged with completed=True drops in parallel);
      patient_farewell : 0 (legacy safety valve; disabled under termination
                      mode so it cannot be farmed).

    Knobs: HARNESS_TERM_BONUS (0.5), HARNESS_TERM_CAP_PENALTY (0.3),
    HARNESS_TERM_TIME_LAMBDA (0.5). Range [−0.3, +0.5] ≈ 18–30% of the r8
    return plateau (~1.7): big enough to rank within a GSPO group, small
    enough not to drown the base signal.
    """
    from harness_rl.settings import read_setting

    t_end = read_setting("HARNESS_TERM_BONUS")
    t_cap = read_setting("HARNESS_TERM_CAP_PENALTY")
    lam = read_setting("HARNESS_TERM_TIME_LAMBDA")
    t_start = read_setting("HARNESS_TERM_TIME_START")
    if ended_by == "counselor_end":
        gate = closure if closure is not None else 0.0
        cov = goal_coverage if goal_coverage is not None else 0.5
        time_factor = 1.0
        if max_turns > t_start and turns_used > t_start:
            time_factor = 1.0 - lam * ((turns_used - t_start) / (max_turns - t_start))
        return t_end * gate * cov * max(time_factor, 0.0)
    if ended_by == "turn_cap":
        return -t_cap
    return 0.0


DEFAULT_TURN_WEIGHT = 0.5


def episode_return(
    turns: list[TurnReward],
    session: SessionReward,
    w_turn: float = DEFAULT_TURN_WEIGHT,
    w_r: float = 1.0,
    w_f: float | None = None,
    w_readability: float = 0.0,
) -> float:
    """Scalar return: session reward plus weighted mean format-gated turn rewards.
    Readability is inside the turn reward and also receives w_turn.

    w_f (HARNESS_FORMAT_WEIGHT, default 0 = legacy byte-identical): r10 adds
    an EXPLICIT session-level format term w_f · format_ok_rate. Rationale
    (r9 C3 postmortem): inside the turn term a broken-format turn only zeroes
    its own 1/T share — with T≈20-45 turns the marginal cost of one broken
    turn is ~0.02-0.05 return, easily traded away against rubric/termination
    gains, so format decayed 0.86→0.77 across C3. A session-level rate term
    makes every broken turn cost w_f/T on TOP of the gated turn share."""
    if session.veto:
        return session.value()
    if w_f is None:
        import os

        w_f = float(os.environ.get("HARNESS_FORMAT_WEIGHT", "0"))
    if w_readability:
        from harness_rl.reward.readability import ReadabilityError

        if any(
            r.format_ok and r.readability is None and r.readability_judge_error is None
            for r in turns
        ):
            raise ReadabilityError("missing required turn readability")
    t = sum(r.value(w_readability=w_readability) for r in turns) / max(len(turns), 1)
    v = session.value(w_r=w_r) + w_turn * t
    if w_f:
        fmt_rate = sum(1.0 for r in turns if r.format_ok) / max(len(turns), 1)
        v += w_f * fmt_rate
    return v
