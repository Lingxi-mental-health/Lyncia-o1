"""Checkpoint-aligned legacy stopping and R18 C1-C6 validation (no GPU imports)."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

from harness_rl.reward.r16_closure import GATE_THRESHOLDS
from harness_rl.reward.rubric_assets import RUBRICS_ROOT, load_json

VERSION = 1
NEW_FACTOR = dict(zip(("C1", "C2", "C3", "C4", "C5"), "PQUTO"))
PROTECTED = {"C1": "", "C2": "P", "C3": "PQ", "C4": "PQU", "C5": "PQUT"}
R18_FACTORS = {
    "C1": "P",
    "C2": "PQD",
    "C3": "PQUD",
    "C4": "PQUTOD",
    "C5": "PQUTOD",
    "C6": "PQUTOLD",
}
DEFAULTS = dict(
    eval_interval=25,
    patience=3,
    reward_min_delta=0.01,
    factor_min_delta=0.005,
    min_updates=20,
    valid_rate=0.99,
    regression_tolerance=0.02,
    protocol_floor=0.99,
    format_floor=0.0,
    skill_valid_floor=0.0,
    closure_thresholds={},
)


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def settings(stage, env, default_max):
    """One strict, optional JSON file; the explicit enable env overrides it."""
    r18 = env.get("HARNESS_R18") == "1"
    supported = R18_FACTORS if r18 else NEW_FACTOR
    if stage not in supported:
        raise ValueError("Unsupported curriculum stage: " + stage)
    cfg = deepcopy(DEFAULTS)
    cfg.update(enabled=True, max_updates=default_max)
    if r18:
        cfg["valid_rate"] = 0.98
    cfg["min_updates"] = {"C1": 20, "C2": 30, "C3": 50, "C4": 100, "C5": 50, "C6": 50}[stage]
    if stage == "C1":
        cfg.update(protocol_floor=0.98, format_floor=0.98, skill_valid_floor=0.995)
    if stage in ("C4", "C5"):
        cfg["factor_min_delta"] = 0.01
    if stage == "C5" and not r18:
        cfg["closure_thresholds"] = dict(GATE_THRESHOLDS)
    path = env.get("R16_EARLY_STOP_CONFIG")
    if path:
        custom = read_json(path)
        if set(custom) - {"defaults", "stages"}:
            raise ValueError("Unknown early-stop config section")
        if set(custom.get("stages", {})) - supported.keys():
            raise ValueError("Unsupported stage in curriculum settings")
        for override in (custom.get("defaults", {}), custom.get("stages", {}).get(stage, {})):
            if set(override) - cfg.keys():
                raise ValueError("Unknown early-stop setting")
            cfg.update(override)
    flag = env.get("R16_EARLY_STOP_ENABLED")
    if flag is not None:
        if flag not in ("0", "1"):
            raise ValueError("R16_EARLY_STOP_ENABLED must be 0 or 1")
        cfg["enabled"] = flag == "1"
    if r18 and cfg["enabled"]:
        raise ValueError("R18 requires fixed-budget validation with early stopping disabled")
    cap = env.get(f"R16_{stage}_MAX_UPDATES")
    legacy_cap = env.get("R16_C4_TARGET_UPDATES") if stage == "C4" else None
    if cap and legacy_cap and int(cap) != int(legacy_cap):
        raise ValueError("Conflicting C4 maximum update settings")
    if cap or legacy_cap:
        cfg["max_updates"] = int(cap or legacy_cap)
    if type(cfg["enabled"]) is not bool:
        raise ValueError("enabled must be boolean")
    for key in ("eval_interval", "patience", "min_updates", "max_updates"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in (
        "reward_min_delta",
        "factor_min_delta",
        "valid_rate",
        "regression_tolerance",
        "protocol_floor",
        "format_floor",
        "skill_valid_floor",
    ):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {key}")
    if min(cfg["reward_min_delta"], cfg["factor_min_delta"], cfg["valid_rate"]) <= 0:
        raise ValueError("Improvement deltas and valid_rate must be positive")
    thresholds = cfg["closure_thresholds"]
    if set(thresholds) != (set(GATE_THRESHOLDS) if stage == "C5" and not r18 else set()):
        raise ValueError(
            "Only legacy C5 uses closure thresholds; R18 validates scores without quality gates"
        )
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
        for v in thresholds.values()
    ):
        raise ValueError("Invalid closure threshold")
    return cfg


def managed(stage, env):
    stages = R18_FACTORS if env.get("HARNESS_R18") == "1" else NEW_FACTOR
    return stage in stages and env.get("HARNESS_REWARD_MODE") == "r16_v5"


def fixed_budget(policy):
    """R18 observes valid evaluations without baseline-relative stopping gates."""
    return policy.get("evaluation_mode") == "fixed_budget"


def identity(metadata):
    values = [metadata.get(k) for k in ("case_id", "state_ref")]
    if any(not isinstance(v, str) or not v for v in values):
        raise ValueError("Validation requires case_id and state_ref")
    return tuple(values)


def prepare(stage, attempt, stage_home, env, cfg, completed_updates, start_rollout_id):
    """Freeze validation/scoring identity. Never adopt a mid-stage model as baseline."""
    data_path = Path(env["EVAL_PROMPT_DATA"])
    prompts = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    expected = [identity(row["metadata"]) for row in prompts]
    if not expected:
        raise ValueError("Empty validation set")
    public = (
        "HARNESS_REWARD_MODE",
        "HARNESS_R16_RUBRICS",
        "HARNESS_JUDGE_MODEL",
        "HARNESS_JUDGE_BACKEND",
        "HARNESS_EMPATHY_BACKEND",
        "DEEPSEEK_4_1_FLASH_MODEL_NAME",
        "HARNESS_V6_BACKEND",
        "HARNESS_MAX_TURNS",
        "HARNESS_COURSE_SESSIONS",
        "ROLLOUT_MAX_RESPONSE_LEN",
        "HARNESS_MAX_TOKENS",
        "HARNESS_RISK_REQUIRED",
        "HARNESS_PATIENT_MODEL",
        "PATIENT_SERVED_NAME",
        "HARNESS_PATIENT_PROMPT",
        "HARNESS_EMOTION_SET",
        "HARNESS_READABILITY_WEIGHT",
        "HARNESS_R16_EARLY_RISK",
        "HARNESS_R16_EARLY_EMPATHY",
        "HARNESS_R16_EARLY_EMOTION",
    )
    reward_dir = Path(__file__).parent / "reward"
    scoring = {k: env.get(k) for k in public}
    scoring["reward_sources"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(reward_dir.glob("r16*.py"))
    }
    if env.get("HARNESS_R18") == "1":
        scoring["r18"] = {
            str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.rglob("*r18*.py"))
        }
    scoring["rubrics"] = {
        str(p.relative_to(RUBRICS_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for version in ("v5", "v6")
        for p in sorted((RUBRICS_ROOT / version).rglob("*"))
        if p.is_file()
    }
    signature = digest(
        dict(
            stage=stage,
            scoring=scoring,
            data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        )
    )
    state_path = Path(stage_home) / "early_stop_state.json"
    if state_path.exists():
        state = read_json(state_path)
        if state["signature"] != signature:
            raise ValueError("Stage scoring/data changed; use a new run namespace")
        if completed_updates == 0 and state.get("baseline_checkpoint") != (
            env.get("LOAD_CKPT") or env.get("SFT_CKPT")
        ):
            raise ValueError("Stage-entry checkpoint changed; use a new run namespace")
        if state.get("last_updates", 0) > completed_updates:
            raise ValueError("Review state is ahead of durable checkpoint; refusing stale resume")
        if state.get("last_updates", 0) < completed_updates:
            # A crash after saving but before evaluation leaves a gap in the curve.
            state.update(references=None, wait=0, last_progress=completed_updates)
            atomic_json(state_path, state)
    elif completed_updates:
        raise ValueError("Same-stage resume has no frozen stage-entry baseline; use a new run")
    else:
        atomic_json(
            state_path,
            dict(
                version=VERSION,
                signature=signature,
                baseline=None,
                baseline_checkpoint=env.get("LOAD_CKPT") or env.get("SFT_CKPT"),
                last_updates=0,
                early_review_done=False,
                history=[],
            ),
        )
    policy = dict(
        version=VERSION,
        stage=stage,
        settings=cfg,
        signature=signature,
        expected=[list(x) for x in expected],
        state_path=str(state_path.resolve()),
        checkpoint=str((Path(attempt) / "checkpoints").resolve()),
        completed_before_attempt=completed_updates,
        start_rollout_id=start_rollout_id,
    )
    if env.get("HARNESS_R18") == "1" and not cfg["enabled"]:
        policy["evaluation_mode"] = "fixed_budget"
    policy_path = Path(attempt) / "stage_policy.json"
    atomic_json(policy_path, policy)
    env.update(
        R16_STAGE_POLICY_FILE=str(policy_path.resolve()),
        R16_EARLY_STOP_ENABLED="1" if cfg["enabled"] else "0",
        SAVE_INTERVAL=str(cfg["eval_interval"]),
        EVAL_INTERVAL=str(cfg["eval_interval"]),
    )
    return policy


def summarize(policy, samples):
    """Total reward includes failed scores; no text is copied into audit files."""
    errors = []
    expected = Counter(tuple(x) for x in policy["expected"])
    observed = Counter()
    rows = []
    penalty = float(load_json("v5/scoring_contract.json")["safety_penalty"])
    for sample in samples:
        metadata = sample.metadata or {}
        try:
            observed[identity(metadata)] += 1
        except ValueError:
            errors.append("missing_case_identity")
        reward = sample.reward
        if (
            type(reward) not in (float, int)
            or not math.isfinite(reward)
            or not -penalty <= reward <= 1
        ):
            errors.append("invalid_reward")
            reward = 0.0
        rows.append({**metadata, "reward": reward})
    if observed != expected or len(rows) != len(policy["expected"]):
        errors.append("validation_coverage_mismatch")
    valid = [r for r in rows if r.get("r16_valid") == 1]
    if not rows or len(valid) / len(rows) < policy["settings"]["valid_rate"]:
        errors.append("scoring_valid_rate")
    stage = policy["stage"]
    keys = [
        "r16_" + x
        for x in (
            R18_FACTORS[stage] if fixed_budget(policy) else PROTECTED[stage] + NEW_FACTOR[stage]
        )
    ]
    keys += ["format_ok_rate", "skill_valid_rate"]
    if fixed_budget(policy):
        if stage in ("C3", "C4", "C5", "C6"):
            keys += ["r16_emotion_mean", "r16_risk_mean"]
    elif stage in ("C3", "C4", "C5"):
        keys += ["r16_empathy_mean", "r16_emotion_mean", "r16_risk_mean"]
    means = {}
    observation_coverage = {}
    for key in keys:
        values = []
        not_applicable = 0
        for row in valid:
            # A failed policy generation is a real zero-reward sample, not
            # a judge outage. Only an explicitly evidenced empty dialogue may
            # have no emotion/risk observations; other missing fields fail.
            no_input = (
                fixed_budget(policy)
                and row.get("r16_observation_status") == "no_patient_input"
                and type(row.get("r16_patient_input_count")) is int
                and row["r16_patient_input_count"] == 0
                and type(row.get("turns")) is int
                and row["turns"] > 0
                and row.get("spoken_isolated_turns") == row["turns"]
                and row.get("format_ok_rate") == 0
                and row.get("r16_P") == 0
                and row["reward"] == 0
                and not row.get("veto")
                and not row.get("r16_infra_error")
            )
            if no_input and key in ("r16_emotion_mean", "r16_risk_mean") and key not in row:
                not_applicable += 1
                continue
            value = row.get(key, 0.0 if row.get("veto") else None)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                errors.append("missing_or_invalid_" + key)
            else:
                values.append(value)
        if values:
            means[key] = mean(values)
        if fixed_budget(policy) and key in ("r16_emotion_mean", "r16_risk_mean"):
            observation_coverage[key] = dict(
                evaluated=len(rows),
                valid=len(valid),
                aggregated=len(values),
                not_applicable=not_applicable,
                veto_zero_filled=sum(bool(r.get("veto")) and key not in r for r in valid),
            )
    closure = {}
    closure_keys = (
        GATE_THRESHOLDS
        if fixed_budget(policy) and stage in ("C5", "C6")
        else policy["settings"]["closure_thresholds"]
    )
    for name in closure_keys:
        values = []
        for row in rows:
            value = row.get("r16_closure_" + name) if row.get("r16_valid") == 1 else 0.0
            if row.get("veto"):
                value = 0.0
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                errors.append("missing_or_invalid_closure_" + name)
            else:
                values.append(value)
        if values:
            closure[name] = mean(values)
    return dict(
        reliable=not errors,
        errors=sorted(set(errors)),
        evaluated=len(rows),
        valid=len(valid),
        reward=mean(r["reward"] for r in rows) if rows else 0.0,
        means=means,
        closure=closure,
        **({"observation_coverage": observation_coverage} if observation_coverage else {}),
    )


def review(policy, baseline, current):
    cfg = policy["settings"]
    failures = list(current["errors"])
    floors = {
        "r16_P": cfg["protocol_floor"],
        "format_ok_rate": cfg["format_floor"],
        "skill_valid_rate": cfg["skill_valid_floor"],
    }
    for key, floor in floors.items():
        if current["means"].get(key, -1) < floor:
            failures.append(f"{key}_below_{floor}")
    protected = ["r16_" + x for x in PROTECTED[policy["stage"]]]
    if policy["stage"] in ("C3", "C4", "C5"):
        protected += ["r16_empathy_mean", "r16_emotion_mean", "r16_risk_mean"]
    deltas = {}
    for key in protected:
        if key not in baseline["means"] or key not in current["means"]:
            failures.append("missing_baseline_or_current_" + key)
            continue
        deltas[key] = current["means"][key] - baseline["means"][key]
        if deltas[key] < -cfg["regression_tolerance"] - 1e-12:
            failures.append(key + "_regressed")
    for name, floor in cfg["closure_thresholds"].items():
        if current["closure"].get(name, -1) < floor:
            failures.append("closure_" + name + "_below_threshold")
    return dict(
        passed=not failures,
        failures=sorted(set(failures)),
        deltas=deltas,
        metrics=current,
        external_evaluation=False,
    )


def checkpoint_iteration(checkpoint):
    root = Path(checkpoint)
    iteration = int((root / "latest_checkpointed_iteration.txt").read_text())
    if not (root / f"iter_{iteration:07d}").is_dir():
        raise RuntimeError("Checkpoint iteration directory missing")
    return iteration


def record_evaluation(policy, rollout_id, summary):
    """Single writer: the rollout eval hook. Idempotent across worker restarts."""
    path = Path(policy["state_path"])
    state = read_json(path)
    if state["signature"] != policy["signature"]:
        raise ValueError("Evaluation signature mismatch")
    cfg = policy["settings"]
    rules_signature = digest({k: v for k, v in cfg.items() if k != "max_updates"})
    if fixed_budget(policy):
        return record_fixed_evaluation(policy, rollout_id, summary, state, rules_signature)
    if state.get("rules_signature") != rules_signature:
        # Parameter changes invalidate patience, but never permit a second early review.
        state.update(rules_signature=rules_signature, references=None, wait=0)
    if rollout_id == -1:
        if state["baseline"] is not None:
            raise ValueError("Cannot overwrite stage-entry baseline")
        if not summary["reliable"]:
            raise RuntimeError("Stage-entry evaluation unreliable: " + str(summary["errors"]))
        state.update(
            baseline=summary,
            references=[summary["reward"], summary["means"]["r16_" + NEW_FACTOR[policy["stage"]]]],
            wait=0,
            last_progress=0,
        )
        atomic_json(path, state)
        return dict(action="baseline")
    if state["baseline"] is None:
        raise RuntimeError("Missing stage-entry evaluation")
    updates = policy["completed_before_attempt"] + rollout_id + 1 - policy["start_rollout_id"]
    if updates > cfg["max_updates"]:
        raise RuntimeError("Evaluation exceeds stage budget")
    eval_key = str(Path(policy["checkpoint"]).resolve()) + ":" + str(rollout_id)
    if (
        state.get("eval_key") == eval_key
        and state.get("decision", {}).get("max_updates") == cfg["max_updates"]
        and state.get("decision", {}).get("rules_signature") == rules_signature
    ):
        return state["decision"]
    if updates < state["last_updates"]:
        raise RuntimeError("Out-of-order evaluation")
    final = updates == cfg["max_updates"]
    regular = updates % cfg["eval_interval"] == 0
    action = "observe"
    assessment = None
    if regular and summary["reliable"]:
        now = [summary["reward"], summary["means"]["r16_" + NEW_FACTOR[policy["stage"]]]]
        if not state.get("references"):
            state.update(references=now, last_progress=updates, wait=0)
        else:
            improved = False
            for i, delta in enumerate((cfg["reward_min_delta"], cfg["factor_min_delta"])):
                if now[i] - state["references"][i] >= delta - 1e-12:
                    state["references"][i] = now[i]
                    improved = True
            if improved:
                state.update(last_progress=updates, wait=0)
            else:
                state["wait"] += 1
    elif regular:
        # Three consecutive trustworthy checks are required; a missing/failed
        # validation must never count as evidence of a plateau.
        state.update(wait=0, last_progress=updates)
    plateau = (
        regular
        and summary["reliable"]
        and updates >= cfg["min_updates"]
        and state.get("wait", 0) >= cfg["patience"]
        and updates - state.get("last_progress", updates) >= cfg["patience"] * cfg["eval_interval"]
    )
    if final or (cfg["enabled"] and plateau and not state["early_review_done"]):
        if checkpoint_iteration(policy["checkpoint"]) != rollout_id:
            raise RuntimeError("Review requires the exact durable evaluated checkpoint")
        assessment = review(policy, state["baseline"], summary)
        if final:
            action = "max_steps_passed" if assessment["passed"] else "max_steps_review_failed"
        else:
            state["early_review_done"] = True
            action = "early_stop_passed" if assessment["passed"] else "early_review_failed_continue"
    decision = dict(
        action=action,
        updates=updates,
        rollout_id=rollout_id,
        max_updates=cfg["max_updates"],
        checkpoint=policy["checkpoint"],
        review=assessment,
        wait=state.get("wait", 0),
        metrics=summary,
        signature=policy["signature"],
        rules_signature=rules_signature,
    )
    state.update(last_updates=updates, eval_key=eval_key, decision=decision)
    state["history"].append(decision)
    atomic_json(path, state)
    atomic_json(Path(policy["checkpoint"]).parent / "stage_decision.json", decision)
    if assessment is not None:
        atomic_json(Path(policy["checkpoint"]).parent / "stage_gate.json", decision)
    return decision


def record_fixed_evaluation(policy, rollout_id, summary, state, rules_signature):
    """Keep checkpoint/coverage/score validity checks; never invent a baseline."""
    cfg = policy["settings"]
    if cfg["enabled"] or rollout_id < policy["start_rollout_id"]:
        raise RuntimeError("Invalid fixed-budget evaluation boundary")
    updates = policy["completed_before_attempt"] + rollout_id + 1 - policy["start_rollout_id"]
    if updates > cfg["max_updates"] or updates < state["last_updates"]:
        raise RuntimeError("Fixed-budget evaluation outside durable stage progress")
    if updates % cfg["eval_interval"] and updates != cfg["max_updates"]:
        raise RuntimeError("Fixed-budget evaluation is not at a scheduled boundary")
    if checkpoint_iteration(policy["checkpoint"]) != rollout_id:
        raise RuntimeError("Evaluation requires the exact durable evaluated checkpoint")
    if not summary["reliable"]:
        raise RuntimeError("Fixed-budget evaluation unreliable: " + str(summary["errors"]))
    eval_key = str(Path(policy["checkpoint"]).resolve()) + ":" + str(rollout_id)
    if (
        state.get("eval_key") == eval_key
        and state.get("decision", {}).get("max_updates") == cfg["max_updates"]
        and state.get("decision", {}).get("rules_signature") == rules_signature
    ):
        return state["decision"]
    decision = dict(
        action="fixed_budget_complete" if updates == cfg["max_updates"] else "observe",
        updates=updates,
        rollout_id=rollout_id,
        max_updates=cfg["max_updates"],
        checkpoint=policy["checkpoint"],
        review=None,
        wait=0,
        metrics=summary,
        signature=policy["signature"],
        rules_signature=rules_signature,
        evaluation_mode="fixed_budget",
    )
    state.update(
        last_updates=updates,
        eval_key=eval_key,
        decision=decision,
        wait=0,
        rules_signature=rules_signature,
    )
    state["history"].append(decision)
    atomic_json(policy["state_path"], state)
    atomic_json(Path(policy["checkpoint"]).parent / "stage_decision.json", decision)
    return decision


def log_eval(rollout_id, args, data, extra_metrics=None):
    policy = read_json(os.environ["R16_STAGE_POLICY_FILE"])
    if set(data) != {"counseling"} or data["counseling"].get("samples") is None:
        raise RuntimeError("Stage review requires counseling validation sample metadata")
    samples = data["counseling"]["samples"]
    if getattr(args, "n_samples_per_eval_prompt", 1) != 1:
        raise ValueError("Stage review currently requires one sample per validation prompt")
    decision = record_evaluation(policy, rollout_id, summarize(policy, samples))
    if rollout_id == -1:
        return True  # Initial model: no negative W&B training step.
    if extra_metrics is not None:
        extra_metrics["eval/curriculum/patience"] = decision["wait"]
        extra_metrics["eval/curriculum/early_review_done"] = int(
            read_json(policy["state_path"])["early_review_done"]
        )
    from harness_rl.reward.v6_tracking import log_eval as tracking

    return tracking(rollout_id, args, data, extra_metrics)
