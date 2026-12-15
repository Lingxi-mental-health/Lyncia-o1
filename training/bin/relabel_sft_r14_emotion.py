#!/usr/bin/env python3
"""Relabel state-backed SFT-r3 rows with r14 multi-label emotions.

The specialist (A) sees exactly the latest client utterance plus the visible
conversation prefix used by the emotion-SFT interface.  The legacy label (B)
is read from seed-v3's ``labels.emotion``; that value was produced by the old
rule-first, Qianfan-fallback pipeline.  A is authoritative for the rewritten
target, while A/B agreement is retained for audit.

Outputs are never written over the source seed.  Model predictions are cached
as append-only JSONL so interrupted remote runs can resume safely.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ANNOTATION_DIR = REPO_ROOT / "annotation" / "psyinsight_emotion"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(ANNOTATION_DIR))

from adapters import PSYCHEVAL_SCHOOL, strip_counselor_thinking  # noqa: E402
from render import render_turn  # noqa: E402
from sft_prompt import SYSTEM as EMOTION_SYSTEM  # noqa: E402
from taxonomy import COLLAPSE_TO_HARNESS9, EMOTIONS_14  # noqa: E402

from bin.eval_emotion_sft import (  # noqa: E402
    extract_json,
    normalized_emotions,
    postprocess_prediction,
)
from harness_rl.schema.action import parse  # noqa: E402


THERAPIES = frozenset(("cbt", "bt", "het", "pdt", "pmt"))
KEY_FIELDS = ("therapy", "case", "session", "turn")
THINK_RE = re.compile(r"^<think>(.*?)</think>\s*(.*)$", re.S)
TAG_RE = {name: re.compile(rf"<{name}>(.*?)</{name}>", re.S)
          for name in ("assessment", "client_state", "skill", "strategy")}
OLD_SUFFIX_RE = re.compile(
    r"\s*[（(]\s*当前情绪\s*<emotion>.*?</emotion>"
    r"(?:\s*<intensity>.*?</intensity>)?\s*[）)]\s*$",
    re.S,
)

B_SYSTEM = """你是资深临床心理咨询督导。请把咨询师对来访者会谈初始状态的
client_state 判断，归纳成结构化的当前情绪标签。这是尚无患者本轮发言时的先验判断，
不是对咨询师本人情绪的标注。只能依据给出的 client_state，不得补充疗程历史、未来
对话或隐藏人物信息。

证据边界：每一个输出标签都必须在 client_state 本身有直接文字证据。client_state 只要
出现紧张、担忧、难过、内疚等明确情绪线索，就不得输出“无情绪表达”。“合作、
配合、开放、愿意被引导”是会谈参与度，不等于“积极”；除非 client_state 另有开心、
希望、期待、有信心或被理解等正性情绪证据，否则不得输出“积极”。

严格区分情绪词和旁证。client_state 本来就是咨询师对开场状态的先验判断，因此
“可能、预计、或许 + 明确情绪词”（如可能紧张、预计焦虑、或许低落）仍应标注对应
情绪，但把强度相对文字描述下调一级、最低为 1；不能因为带推测语气就改成
“无情绪表达”。相反，“谨慎、拘谨、停顿、语速慢、疲惫、能量低、时间敏感”等
行为、身体或风格描述，若没有明确情绪词、明确担忧内容或成组的情绪性生理唤醒，
不能单独推出焦虑、抑郁等情绪。高警觉、出汗、语速加快等多项共同出现时可作为焦虑
证据。不要把暂时疲惫自动解释成具有持续性的抑郁，也不要依据咨询师准备采取的策略
（如“需要温和进入”）反推来访者情绪。确实没有情绪证据时才输出“无情绪表达”。

负例（必须遵守）：
- client_state 只有“可能谨慎表达、愿意配合”，不得增加焦虑，应输出无情绪表达。
- client_state 只有“预计疲惫、能量低、合作意愿在”，不得增加抑郁，应输出无情绪表达。
- 只有在同时出现明确担忧/紧张、明确低落，或足以相互印证的其他直接证据时，才能在
  上述行为或身体描述之外增加焦虑或抑郁标签。

情绪闭集及定义：
{labels}

输出一个 JSON 对象，不要 markdown 或额外文字：
{{"reason":"简要说明 client_state 中的证据","emotions":[{{"label":"焦虑","intensity":3}}]}}

硬约束：emotions 为 1～3 个，按 intensity 1～5 从高到低排列；标签不得重复；
“无情绪表达”和“麻木”不得与其他标签共现；“无情绪表达”强度固定为 1。
""".format(labels="\n".join(f"- {k}：{v}" for k, v in EMOTIONS_14.items()))


def row_key(meta: dict) -> str:
    return "/".join(str(meta.get(k)) for k in KEY_FIELDS)


def _session_for_case(case: dict, session_index: int) -> tuple[dict, list[int]]:
    sessions = case.get("sessions") or []
    if not 0 <= session_index < len(sessions):
        raise IndexError(f"session index {session_index} outside {len(sessions)} sessions")
    sess = sessions[session_index]
    info = case.get("client_info") or {}
    static = info.get("static_traits") or {}
    bg = "。".join(p for p in (
        f"{static.get('age', '')}{static.get('gender', '')}，{static.get('occupation', '')}".strip("，"),
        info.get("main_problem") or "",
    ) if p).strip() or "（无）"
    dialog, raw_indices = [], []
    for raw_i, turn in enumerate(sess.get("session_dialogue") or []):
        role = str(turn.get("role") or "")
        counselor = role.strip().lower().startswith("coun")
        content = turn.get("text") or ""
        if counselor:
            content = strip_counselor_thinking(content)
        if not content.strip():
            continue
        dialog.append({
            "id": f"raw-{raw_i}",
            "speaker": "Supporter" if counselor else "Seeker",
            "participant": "治疗师" if counselor else "来访者",
            "content": content,
        })
        raw_indices.append(raw_i)
    rendered = {
        "psychotherapy": PSYCHEVAL_SCHOOL.get(
            (case.get("theoretical") or "").lower(), "未知"),
        "topic": info.get("topic") or "未知",
        "stage": (f"{session_index + 1}st Session" if session_index == 0
                  else f"{session_index + 1}th Session"),
        "background": bg,
        "dialog": dialog,
    }
    return rendered, raw_indices


def render_a_input(meta: dict, psycheval_root: Path) -> tuple[str, dict]:
    """Render the latest client turn preceding this counselor target."""
    therapy, case_name = str(meta["therapy"]), str(meta["case"])
    case_path = psycheval_root / therapy / f"{case_name}.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    sess, raw_indices = _session_for_case(case, int(meta["session"]))
    counselor_raw_i = int(meta["turn"])
    candidates = [i for i, raw_i in enumerate(raw_indices)
                  if raw_i < counselor_raw_i
                  and sess["dialog"][i]["speaker"] == "Seeker"]
    if not candidates:
        raise ValueError("no client utterance precedes counselor target")
    idx = candidates[-1]
    return render_turn(sess, idx), {
        "source_client_raw_turn": raw_indices[idx],
        "source_client_turn_id": sess["dialog"][idx]["id"],
        "source_client_text": sess["dialog"][idx]["content"],
    }


def target_client_state(text: str) -> str:
    match = THINK_RE.match(text.strip())
    if not match:
        raise ValueError("assistant target lacks a complete leading <think>")
    hits = TAG_RE["client_state"].findall(match.group(1))
    if len(hits) != 1:
        raise ValueError(f"target has {len(hits)} <client_state> blocks")
    return OLD_SUFFIX_RE.sub("", hits[0].strip()).rstrip()


def render_b_input(row: dict, artifacts_root: Path) -> tuple[str, dict]:
    """Render upgraded-B input for counselor-opening rows only."""
    meta = row["meta"]
    ref = meta.get("state_ref")
    if not ref:
        raise ValueError("opening target has no state_ref")
    if not (artifacts_root / ref).is_file():
        raise FileNotFoundError(artifacts_root / ref)
    client_state = target_client_state(row["messages"][-1]["content"])
    user = "## 待归纳的原始 client_state\n" + client_state
    return user, {
        "source_client_raw_turn": None,
        "source_client_turn_id": None,
        "source_client_text": None,
        "source_client_state": client_state,
        "state_ref": ref,
        "legacy_emotion": (row.get("labels") or {}).get("emotion"),
    }


def _request(endpoint: str, model: str, user: str, timeout: float,
             max_tokens: int) -> tuple[str, dict, dict]:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": EMOTION_SYSTEM},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        # With a raw OpenAI-compatible HTTP request this must be top-level.
        # (`extra_body` is an SDK argument and would otherwise be ignored by
        # SGLang as an unknown nested request field.)
        "chat_template_kwargs": {"enable_thinking": False},
    }, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions", data=payload,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    text = body["choices"][0]["message"].get("content") or ""
    raw_model = extract_json(text)
    raw = raw_model
    # A small number of otherwise valid specialist responses use the compact
    # single-label shape.  Preserve the raw object, but adapt it losslessly to
    # the canonical list schema before applying the strict validator.
    if (isinstance(raw, dict) and "emotions" not in raw
            and raw.get("label") in EMOTIONS_14
            and isinstance(raw.get("intensity"), int)):
        raw = {
            "reason": "模型返回单标签简写；标签与强度原样规范化",
            "emotions": [{"label": raw["label"],
                          "intensity": raw["intensity"]}],
        }
    parsed = postprocess_prediction(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("emotions"), list):
        # Deployment postprocessing has already made intensity order stable and
        # enforced 麻木 exclusivity.  The r14 contract allows at most three
        # labels, so retain the three strongest (model order breaks ties).
        parsed = dict(parsed)
        parsed["emotions"] = parsed["emotions"][:3]
    return text, raw_model, parsed


def label_one(key: str, user: str, source: dict, args: argparse.Namespace) -> dict:
    error = None
    last_response = None
    last_parsed_raw = None
    last_parsed = None
    for attempt in range(1, args.retries + 1):
        try:
            response, parsed_raw, parsed = _request(
                args.endpoint, args.model, user, args.timeout, args.max_tokens)
            last_response, last_parsed_raw, last_parsed = response, parsed_raw, parsed
            pairs = normalized_emotions(parsed)
            if pairs is None:
                raise ValueError(f"invalid emotion schema after postprocess: {parsed!r}")
            return {
                "key": key, "source": source, "response": response,
                "parsed_raw": parsed_raw, "parsed": parsed,
                "emotions": [{"label": x, "intensity": i} for x, i in pairs],
                "attempts": attempt,
            }
        except Exception as exc:  # keep exact failure in the resumable cache
            error = f"{type(exc).__name__}: {exc}"
            if attempt < args.retries:
                time.sleep(min(args.retry_delay * attempt, 30.0))
    return {"key": key, "source": source, "error": error,
            "response": last_response, "parsed_raw": last_parsed_raw,
            "parsed": last_parsed, "attempts": args.retries}


def label_opening_b(key: str, user: str, source: dict,
                    args: argparse.Namespace) -> dict:
    from harness_rl import config

    error = None
    for attempt in range(1, args.retries + 1):
        try:
            response = config.qianfan_chat(
                [{"role": "system", "content": B_SYSTEM},
                 {"role": "user", "content": user}],
                temperature=0.0, max_tokens=384,
                model=args.b_model, max_retries=1)
            parsed_raw = extract_json(response)
            parsed = postprocess_prediction(parsed_raw)
            pairs = normalized_emotions(parsed)
            if pairs is None:
                raise ValueError(f"invalid emotion schema after postprocess: {parsed!r}")
            return {
                "key": key, "source": source, "response": response,
                "parsed_raw": parsed_raw, "parsed": parsed,
                "emotions": [{"label": x, "intensity": i} for x, i in pairs],
                "attempts": attempt, "label_mode": "B_upgraded",
                "model": args.b_model,
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if attempt < args.retries:
                time.sleep(min(args.retry_delay * attempt, 30.0))
    return {"key": key, "source": source, "error": error,
            "attempts": args.retries, "label_mode": "B_upgraded",
            "model": args.b_model}


def load_cache(path: Path) -> dict[str, dict]:
    done = {}
    if path.is_file():
        for line in path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                # A later retry supersedes an earlier failed cache record.
                done[rec["key"]] = rec
    return done


def classify(a_labels: list[str], legacy: str | None) -> str:
    if not legacy:
        return "unclassified"
    if a_labels[0] == legacy:
        return "consistent"
    if legacy in a_labels:
        return "compatible"
    collapsed = COLLAPSE_TO_HARNESS9.get(a_labels[0])
    if collapsed == legacy:
        return "compatible"
    return "conflict"


def rewrite_target(text: str, emotions: list[dict]) -> str:
    match = THINK_RE.match(text.strip())
    if not match:
        raise ValueError("assistant target lacks a complete leading <think>")
    think, spoken = match.groups()
    parts = {}
    for name, rx in TAG_RE.items():
        hits = rx.findall(think)
        if len(hits) != 1:
            raise ValueError(f"target has {len(hits)} <{name}> blocks")
        parts[name] = hits[0].strip()
    client_state = OLD_SUFFIX_RE.sub("", parts["client_state"]).rstrip()
    labels = ";".join(e["label"] for e in emotions)
    intensities = ";".join(str(e["intensity"]) for e in emotions)
    client_state += (f"(当前情绪<emotion>{labels}</emotion>"
                     f"<intensity>{intensities}</intensity>)")
    rebuilt = (
        f"<think><assessment>{parts['assessment']}</assessment>"
        f"<client_state>{client_state}</client_state>"
        f"<skill>{parts['skill']}</skill>"
        f"<strategy>{parts['strategy']}</strategy></think>\n{spoken}")
    action = parse(rebuilt)
    # PsychEval keeps atomic skill IDs which are mapped to the harness closed
    # set later.  The original seed builder intentionally tolerates only those
    # skill-prefixed violations; every structural/emotion violation stays fatal.
    fatal = [v for v in action.violations if not v.startswith("skill")]
    if fatal:
        raise ValueError(f"rewritten target violates r14 schema: {fatal}")
    expected = [(e["label"], int(e["intensity"])) for e in emotions]
    if action.emotions != expected:
        raise ValueError(f"parser returned {action.emotions}, expected {expected}")
    return rebuilt


def source_rows(args: argparse.Namespace) -> tuple[list[dict], Counter]:
    rows, counts = [], Counter()
    with args.seed.open(encoding="utf-8") as src:
        for line in src:
            counts["source_rows"] += 1
            row = json.loads(line)
            meta = row.get("meta") or {}
            if meta.get("therapy") not in THERAPIES:
                counts["skipped_therapy"] += 1
                continue
            ref = meta.get("state_ref")
            if not ref or not (args.artifacts_root / ref).is_file():
                counts["skipped_no_state"] += 1
                continue
            rows.append(row)
    counts["eligible_rows"] = len(rows)
    return rows, counts


def annotate(rows: list[dict], args: argparse.Namespace) -> dict[str, dict]:
    cache = load_cache(args.cache)
    targets = {}
    for row in rows:
        key = row_key(row["meta"])
        targets.setdefault(key, row)
    if args.only_opening:
        targets = {k: r for k, r in targets.items()
                   if int(r["meta"].get("turn", -1)) == 0}
    if args.retry_errors_only:
        targets = {k: r for k, r in targets.items()
                   if k in cache and cache[k].get("error")}
    pending = [(key, row) for key, row in targets.items()
               if key not in cache or cache[key].get("error")]
    if args.skip:
        pending = pending[args.skip:]
    if args.limit is not None:
        pending = pending[:args.limit]
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    print(f"eligible unique={len(targets)} cached={len(cache)} pending={len(pending)}",
          flush=True)

    def work(item: tuple[str, dict]) -> dict:
        key, row = item
        meta = row["meta"]
        try:
            if int(meta.get("turn", -1)) == 0:
                user, source = render_b_input(row, args.artifacts_root)
                return label_opening_b(key, user, source, args)
            user, source = render_a_input(meta, args.psycheval_root)
        except Exception as exc:
            return {"key": key, "error": f"input: {type(exc).__name__}: {exc}"}
        rec = label_one(key, user, source, args)
        rec.update({"label_mode": "A_specialist", "model": args.model})
        return rec

    mode = "a" if args.cache.exists() else "w"
    with args.cache.open(mode, encoding="utf-8") as out, \
         ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, item) for item in pending]
        for i, future in enumerate(as_completed(futures), 1):
            rec = future.result()
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            cache[rec["key"]] = rec
            if i % 100 == 0 or i == len(futures):
                failures = sum(bool(r.get("error")) for r in cache.values())
                print(f"labeled {i}/{len(futures)} cache={len(cache)} failures={failures}",
                      flush=True)
    return cache


def materialize(rows: list[dict], cache: dict[str, dict], base_counts: Counter,
                args: argparse.Namespace) -> dict:
    counts = Counter(base_counts)
    labels = Counter()
    primary = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as dst, \
         args.conflicts.open("w", encoding="utf-8") as bad:
        for row in rows:
            key = row_key(row["meta"])
            pred = cache.get(key) or {}
            if pred.get("error") or not pred.get("emotions"):
                counts["unlabeled_rows"] += 1
                continue
            emotions = pred["emotions"]
            legacy = (row.get("labels") or {}).get("emotion")
            status = classify([e["label"] for e in emotions], legacy)
            try:
                rewritten = rewrite_target(row["messages"][-1]["content"], emotions)
            except Exception as exc:
                counts["rewrite_invalid"] += 1
                bad.write(json.dumps({
                    "key": key, "kind": "rewrite_invalid", "error": str(exc),
                    "row": row, "prediction": pred,
                }, ensure_ascii=False) + "\n")
                continue
            rec = dict(row)
            rec["messages"] = [dict(m) for m in row["messages"]]
            rec["messages"][-1]["content"] = rewritten
            rec["labels"] = dict(row.get("labels") or {})
            rec["labels"]["emotion"] = emotions[0]["label"]
            rec["labels"]["emotions"] = emotions
            rec["meta"] = dict(row["meta"])
            rec["meta"].update({
                "emotion_source": pred.get("model", args.model),
                "emotion_label_mode": pred.get("label_mode", "A_specialist"),
                "emotion_target_basis": ("client_state_prior" if
                    pred.get("label_mode") == "B_upgraded" else "latest_client_utterance"),
                "has_preceding_client_utterance": pred.get("label_mode") != "B_upgraded",
                "emotion_consistency": status,
                "legacy_emotion": legacy,
                **pred.get("source", {}),
            })
            dst.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts["written_rows"] += 1
            counts[status] += 1
            primary[emotions[0]["label"]] += 1
            labels.update(e["label"] for e in emotions)
            if status == "conflict":
                bad.write(json.dumps({
                    "key": key, "kind": "conflict", "legacy_emotion": legacy,
                    "new_emotions": emotions, "source": pred.get("source"),
                    "client_state": TAG_RE["client_state"].findall(
                        row["messages"][-1]["content"])[0],
                    "model_reason": (pred.get("parsed") or {}).get("reason"),
                    "row": rec,
                }, ensure_ascii=False) + "\n")
    stats = {
        "source": str(args.seed), "output": str(args.output),
        "cache": str(args.cache), "conflicts": str(args.conflicts),
        "model": args.model, "endpoint": args.endpoint,
        "opening_b_model": args.b_model,
        "counts": dict(sorted(counts.items())),
        "primary_distribution": dict(primary.most_common()),
        "all_label_distribution": dict(labels.most_common()),
    }
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--psycheval-root", type=Path, required=True)
    ap.add_argument("--artifacts-root", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:30001/v1")
    ap.add_argument("--model", default="qwen35-9b-emotion")
    ap.add_argument("--b-model", default="deepseek-v4-flash")
    ap.add_argument("--output", type=Path,
                    default=Path("artifacts/seed_r14_emotion.jsonl"))
    ap.add_argument("--cache", type=Path,
                    default=Path("artifacts/seed_r14_emotion.predictions.jsonl"))
    ap.add_argument("--conflicts", type=Path,
                    default=Path("artifacts/seed_r14_emotion.conflicts.jsonl"))
    ap.add_argument("--stats", type=Path,
                    default=Path("artifacts/seed_r14_emotion.stats.json"))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--retry-delay", type=float, default=2.0)
    ap.add_argument("--limit", type=int, help="label at most N pending unique targets")
    ap.add_argument("--skip", type=int, default=0,
                    help="skip N pending unique targets before applying --limit")
    ap.add_argument("--materialize-only", action="store_true")
    ap.add_argument("--only-opening", action="store_true",
                    help="label only counselor-opening targets (upgraded B smoke)")
    ap.add_argument("--retry-errors-only", action="store_true",
                    help="retry only keys whose latest cache record is an error")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    # The parser selects the r14 contract at import time.
    if os.environ.get("HARNESS_EMOTION_SET") != "v2":
        raise SystemExit("set HARNESS_EMOTION_SET=v2 before running")
    rows, counts = source_rows(args)
    cache = load_cache(args.cache) if args.materialize_only else annotate(rows, args)
    stats = materialize(rows, cache, counts, args)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
