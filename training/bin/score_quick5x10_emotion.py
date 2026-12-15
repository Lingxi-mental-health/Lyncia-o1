#!/usr/bin/env python3
"""Build Emotion-SFT inputs from PsychAgent rollouts and score r15 emotions.

Expected input layout::

    MODEL_ROOT/<therapy>/<case>/session_<n>.json

The builder emits one row for every counselor response to a real client turn.
Run ``eval_emotion_sft.py --predict-only`` on that JSONL, then use ``score`` to
join the cached truth labels back to the counselor's structured prediction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from annotation.psyinsight_emotion.sft_prompt import SYSTEM  # noqa: E402
from harness_rl.reward.verifier import emotion_reward  # noqa: E402
from harness_rl.schema import closed_sets as cs  # noqa: E402
from harness_rl.schema.action import (  # noqa: E402
    EMO_SPLIT, TAG_RES, canonical_think, parse,
)

CASES = {
    "bt": (1, 8, 36, 41, 42),
    "cbt": (412, 426, 447, 455, 466),
    "het": (831, 836, 849, 851, 856),
    "pdt": (1237, 1238, 1242, 1249, 1253),
    "pmt": (1648, 1653, 1655, 1660, 1661),
}
SESSION_RE = re.compile(r"session_(\d+)\.json$")


def _key(meta: dict) -> str:
    return "/".join(str(meta[x]) for x in
                    ("model", "therapy", "case", "session", "turn"))


def _spoken(text: str) -> str:
    action = parse(canonical_think(text or ""))
    if "no_think_block" not in action.violations:
        return action.spoken
    # DeepSeek-V4-Flash may omit both think delimiters and separate its four
    # tags from the spoken reply with the literal word "response".
    match = re.search(r"</strategy>\s*(?:response)?\s*(.+)$", text or "", re.S)
    return match.group(1).strip() if match else (text or "").strip()


def _render(history: list[dict], current: int, therapy: str,
            case: int, session: int) -> str:
    lines = [
        "## 会谈信息", f"流派: {therapy.upper()}", f"主题: 未知",
        f"阶段: 第{session}次会谈", f"来访者背景: Psycheval case {case}", "",
        "## 上文（本会谈从头开始）",
    ]
    for idx, item in enumerate(history[:current]):
        role = "来访者" if item["role"] == "user" else "咨询师"
        content = item["content"] if item["role"] == "user" else _spoken(item["content"])
        lines.append(f"[{idx}] {role}({role}): {content}")
    item = history[current]
    lines.extend(["", ">>> 待标注轮（只标这一轮，只输出一个 JSON 对象）",
                  f"[{current}] 来访者(来访者): {item['content']}"])
    return "\n".join(lines)


def build_rows(model_root: Path, model_name: str, max_sessions: int,
               max_turns: int = 12) -> list[dict]:
    rows = []
    for therapy, cases in CASES.items():
        for case in cases:
            case_dir = model_root / therapy / str(case)
            for path in sorted(case_dir.glob("session_*.json"),
                               key=lambda p: int(SESSION_RE.search(p.name).group(1))):
                session = int(SESSION_RE.search(path.name).group(1))
                if session > max_sessions:
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                transcript = [x for x in payload.get("transcript", [])
                              if x.get("role") in {"user", "assistant"}]
                episode_turn = 0
                for i, item in enumerate(transcript[:-1]):
                    if item["role"] != "user" or transcript[i + 1]["role"] != "assistant":
                        continue
                    episode_turn += 1
                    if episode_turn > max_turns:
                        break
                    # PsychAgent's synthetic session opener is not a client utterance.
                    if re.fullmatch(r"这是第\d+次会话", item.get("content", "").strip()):
                        continue
                    meta = {"model": model_name, "therapy": therapy, "case": case,
                            "session": session, "turn": i + 1,
                            "client_text": item["content"],
                            # Providers may return private reasoning separately
                            # from spoken content.  The rollout parser consumes
                            # execution_view, so offline emotion scoring must use
                            # that same canonical action rather than spoken-only
                            # provider content.
                            "counselor_response": (
                                transcript[i + 1].get("execution_view")
                                or transcript[i + 1]["content"])}
                    meta["dialog_id"] = f"{model_name}/{therapy}/{case}/session_{session}"
                    meta["turn_id"] = str(i + 1)
                    rows.append({"meta": meta, "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": _render(
                            transcript, i, therapy, case, session)},
                    ]})
    return rows


def cmd_build(args: argparse.Namespace) -> int:
    rows = build_rows(args.model_root, args.model_name, args.max_sessions,
                      args.max_turns)
    expected = {(t, c) for t, cases in CASES.items() for c in cases}
    seen = {(r["meta"]["therapy"], r["meta"]["case"]) for r in rows}
    missing = sorted(expected - seen)
    if missing and not args.allow_missing:
        raise SystemExit(f"missing/empty fixed cases: {missing}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                           encoding="utf-8")
    manifest = {"model": args.model_name, "n": len(rows),
                "max_sessions": args.max_sessions, "max_turns": args.max_turns,
                "cases": {k: list(v) for k, v in CASES.items()}, "missing": missing,
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _pairs(parsed: dict | None) -> list[tuple[str, int]] | None:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("emotions"), list):
        return None
    out = []
    for e in parsed["emotions"]:
        if not isinstance(e, dict) or e.get("label") not in cs.EMOTIONS:
            return None
        if not isinstance(e.get("intensity"), int):
            return None
        out.append((e["label"], e["intensity"]))
    if not 1 <= len(out) <= cs.MAX_EMOTION_LABELS:
        return None
    labels = [x[0] for x in out]
    if len(set(labels)) != len(labels):
        return None
    if any(not cs.INTENSITY_MIN <= x[1] <= cs.INTENSITY_MAX for x in out):
        return None
    if any(x[1] < y[1] for x, y in zip(out, out[1:])):
        return None
    if len(out) > 1 and any(x in cs.EMOTION_EXCLUSIVE for x in labels):
        return None
    if labels == ["无情绪表达"] and out[0][1] != cs.INTENSITY_MIN:
        return None
    return out


def _components(pred: list[tuple[str, int]], truth: list[tuple[str, int]]) -> dict:
    pred_labels, truth_labels = [x[0] for x in pred], [x[0] for x in truth]
    credit = lambda lab, choices: (1.0 if lab in choices else
        (0.5 if any(frozenset((lab, p)) in cs.EMOTION_NEIGHBORS_V2
                    for p in choices) else 0.0))
    num = sum(cs.EMOTION_CLASS_WEIGHT.get(lab, 1.0) * credit(lab, pred_labels)
              for lab in truth_labels)
    den = sum(cs.EMOTION_CLASS_WEIGHT.get(lab, 1.0) for lab in truth_labels)
    recall = num / den if den else 0.0
    if len(pred) > len(truth):
        recall *= len(truth) / len(pred)
    rank = credit(truth_labels[0], pred_labels[:1])
    truth_map = dict(truth)
    hits = [1.0 - abs(i - truth_map[lab]) / (cs.INTENSITY_MAX - cs.INTENSITY_MIN)
            for lab, i in pred if lab in truth_map]
    intensity = sum(hits) / max(len(pred), len(truth)) if hits else 0.0
    return {"recall_component": recall, "rank_component": rank,
            "intensity_component": intensity}


def _valid_prediction(action) -> bool:
    """Emotion evaluation only gates on the emotion/intensity sub-schema.

    Other r15 action violations remain diagnostic metadata, but do not turn a
    parseable emotion prediction into a zero. This intentionally accepts the
    rollout-compatible missing-opening-<think> repair.
    """
    emotion_violations = {
        "emotion_empty", "emotion_not_in_closed_set", "emotion_duplicate",
        "emotion_exclusive_conflict", "intensity_not_int",
        "intensity_out_of_range", "intensity_not_descending",
        "intensity_neutral_not_min",
    }
    bad_prefixes = ("emotion_count_", "emotion_too_many_",
                    "intensity_count_", "intensity_count_mismatch_")
    return bool(action.emotions) and not any(
        v in emotion_violations or v.startswith(bad_prefixes)
        for v in action.violations)


def _prediction(text: str) -> tuple[list[tuple[str, int]], list[str]]:
    """Parse the emotion sub-schema independently of the outer think wrapper."""
    action = parse(canonical_think(text or ""))
    if action.emotions:
        return (action.emotions, [] if _valid_prediction(action) else action.violations)
    emotions = TAG_RES["emotion"].findall(text or "")
    intensities = TAG_RES["intensity"].findall(text or "")
    violations = []
    if len(emotions) != 1:
        return [], [f"emotion_count_{len(emotions)}"]
    if len(intensities) != 1:
        return [], [f"intensity_count_{len(intensities)}"]
    labels = [x.strip() for x in EMO_SPLIT.split(emotions[0]) if x.strip()]
    raw_ints = [x.strip() for x in EMO_SPLIT.split(intensities[0]) if x.strip()]
    try:
        values = [int(x) for x in raw_ints]
    except ValueError:
        return [], ["intensity_not_int"]
    pairs = list(zip(labels, values)) if len(labels) == len(values) else []
    if not pairs:
        violations.append(f"intensity_count_mismatch_{len(values)}v{len(labels)}")
    if not 1 <= len(labels) <= cs.MAX_EMOTION_LABELS:
        violations.append(f"emotion_count_invalid_{len(labels)}")
    if any(x not in cs.EMOTIONS for x in labels):
        violations.append("emotion_not_in_closed_set")
    if len(set(labels)) != len(labels):
        violations.append("emotion_duplicate")
    if any(not cs.INTENSITY_MIN <= x <= cs.INTENSITY_MAX for x in values):
        violations.append("intensity_out_of_range")
    if any(x < y for x, y in zip(values, values[1:])):
        violations.append("intensity_not_descending")
    if len(labels) > 1 and any(x in cs.EMOTION_EXCLUSIVE for x in labels):
        violations.append("emotion_exclusive_conflict")
    if labels == ["无情绪表达"] and values != [cs.INTENSITY_MIN]:
        violations.append("intensity_neutral_not_min")
    return pairs, violations


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _case_macro(records: list[dict], field: str) -> float:
    groups = defaultdict(list)
    for r in records:
        groups[(r["therapy"], r["case"])].append(r[field])
    return _mean([_mean(v) for v in groups.values()])


def _bootstrap(records: list[dict], field: str, seed: int, n: int) -> list[float]:
    groups = defaultdict(list)
    for r in records:
        groups[(r["therapy"], r["case"])].append(r[field])
    values = [_mean(v) for v in groups.values()]
    rng = random.Random(seed)
    draws = sorted(_mean(rng.choices(values, k=len(values))) for _ in range(n))
    return [draws[int(.025 * (n - 1))], draws[int(.975 * (n - 1))]]


def _readme_metrics(records: list[dict]) -> dict:
    """Metrics used by the Emotion-SFT README, with invalid predictions empty."""
    tp = fp = fn = primary = exact = 0
    intensity_errors = []
    by_label = {label: Counter(tp=0, fp=0, fn=0) for label in cs.EMOTIONS}
    for rec in records:
        gold = rec["truth"]
        pred = rec["prediction"] if rec["valid"] else []
        gs, ps = {x[0] for x in gold}, {x[0] for x in pred}
        primary += bool(pred and pred[0][0] == gold[0][0])
        exact += gs == ps
        tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
        gm, pm = dict(gold), dict(pred)
        intensity_errors.extend(abs(gm[k] - pm[k]) for k in gs & ps)
        for label in cs.EMOTIONS:
            by_label[label]["tp"] += label in gs and label in ps
            by_label[label]["fp"] += label not in gs and label in ps
            by_label[label]["fn"] += label in gs and label not in ps
    n = len(records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    per_label, f1s = {}, []
    for label in sorted(cs.EMOTIONS):
        counts = by_label[label]
        p = counts["tp"] / (counts["tp"] + counts["fp"]) \
            if counts["tp"] + counts["fp"] else 0.0
        r = counts["tp"] / (counts["tp"] + counts["fn"]) \
            if counts["tp"] + counts["fn"] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        f1s.append(f1)
        per_label[label] = {"precision": p, "recall": r, "f1": f1,
                            "support": counts["tp"] + counts["fn"]}
    return {
        "primary_accuracy": primary / n if n else 0.0,
        "set_exact_match": exact / n if n else 0.0,
        "micro_precision": precision, "micro_recall": recall,
        "micro_f1": 2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "matched_intensity_mae": (sum(intensity_errors) / len(intensity_errors)
                                  if intensity_errors else math.nan),
        "schema_valid_rate": (sum(r["valid"] for r in records) / n if n else 0.0),
        "per_label": per_label,
    }


def cmd_score(args: argparse.Namespace) -> int:
    inputs = [json.loads(x) for x in args.inputs.read_text().splitlines() if x.strip()]
    truths = [json.loads(x) for x in args.truth.read_text().splitlines() if x.strip()]
    by_key = {_key(x["meta"]): x for x in truths}
    records = []
    for row in inputs:
        meta = row["meta"]
        truth_rec = by_key.get(_key(meta))
        truth = _pairs(truth_rec.get("parsed") if truth_rec else None)
        if truth is None:
            continue  # GT failures are reported but never enter either denominator.
        prediction, violations = _prediction(meta["counselor_response"])
        pred_valid = bool(prediction) and not violations
        primary = prediction[0][0] if prediction else None
        score = emotion_reward(prediction, primary, truth) if pred_valid else 0.0
        components = (_components(prediction, truth) if pred_valid else
                      {"recall_component": 0.0, "rank_component": 0.0,
                       "intensity_component": 0.0})
        records.append({**{k: meta[k] for k in ("model", "therapy", "case", "session", "turn")},
                        "truth": truth, "prediction": prediction,
                        "violations": violations, "valid": pred_valid,
                        "emotion_score_e2e": score,
                        "emotion_score_valid": score if pred_valid else None,
                        "primary_exact": float(bool(prediction)
                                               and prediction[0][0] == truth[0][0]),
                        **components})
    valid = [r for r in records if r["valid"]]
    valid_groups = defaultdict(list)
    for r in valid:
        valid_groups[(r["therapy"], r["case"])].append(r["emotion_score_valid"])
    valid_macro = _mean([_mean(v) for v in valid_groups.values()])
    metrics = {
        "model": inputs[0]["meta"]["model"] if inputs else None,
        "input_turns": len(inputs), "gt_valid_turns": len(records),
        "gt_valid_rate": len(records) / len(inputs) if inputs else 0.0,
        "prediction_valid_turns": len(valid),
        "prediction_valid_rate": len(valid) / len(records) if records else 0.0,
        "emotion_score_e2e_case_macro": _case_macro(records, "emotion_score_e2e"),
        "emotion_score_valid_case_macro": valid_macro,
        "primary_accuracy_e2e_case_macro": _case_macro(records, "primary_exact"),
        "recall_component_case_macro": _case_macro(records, "recall_component"),
        "rank_component_case_macro": _case_macro(records, "rank_component"),
        "intensity_component_case_macro": _case_macro(records, "intensity_component"),
        "emotion_score_e2e_bootstrap_95ci": _bootstrap(
            records, "emotion_score_e2e", args.seed, args.bootstrap) if records else [0, 0],
        "by_therapy_e2e": {t: _case_macro([r for r in records if r["therapy"] == t],
                                          "emotion_score_e2e") for t in CASES},
        "violation_counts": Counter(v for r in records for v in r["violations"]),
        "emotion_sft_readme_metrics": _readme_metrics(records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"metrics": metrics, "records": records},
                                      ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    if cs.EMOTION_SET_VERSION != "v2":
        raise SystemExit("set HARNESS_EMOTION_SET=v2")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-input")
    build.add_argument("--model-root", type=Path, required=True)
    build.add_argument("--model-name", required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--max-sessions", type=int, default=10)
    build.add_argument("--max-turns", type=int, default=12)
    build.add_argument("--allow-missing", action="store_true")
    build.set_defaults(func=cmd_build)
    score = sub.add_parser("score")
    score.add_argument("--inputs", type=Path, required=True)
    score.add_argument("--truth", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--bootstrap", type=int, default=10000)
    score.add_argument("--seed", type=int, default=7)
    score.set_defaults(func=cmd_score)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
