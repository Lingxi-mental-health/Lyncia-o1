#!/usr/bin/env python3
"""Build the deterministic 1,500-slot plan for emotion gold set v1.

The plan is deliberately separate from generation.  It fixes demographic quotas,
assigns leak-safe source utterances where possible, and marks the remaining slots
as synthetic.  A source dialogue can be assigned at most once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN = REPO / "artifacts/emotion_sft/emotion_sft.train.jsonl"
DEFAULT_GOLD = REPO / "artifacts/emotion_sft/emotion_sft.gold.jsonl"
DEFAULT_OUT = REPO / "artifacts/emotion_gold_set_v1/plan.json"

LABELS = (
    "恐惧", "愤怒", "焦虑", "羞耻", "内疚", "悲伤", "抑郁", "无望",
    "孤独", "困惑", "麻木", "无情绪表达", "平静", "积极", "厌恶",
)
LABEL_SLUGS = {
    "恐惧": "fear", "愤怒": "anger", "焦虑": "anxiety", "羞耻": "shame",
    "内疚": "guilt", "悲伤": "sadness", "抑郁": "depression", "无望": "hopelessness",
    "孤独": "loneliness", "困惑": "confusion", "麻木": "numbness",
    "无情绪表达": "no-emotion", "平静": "calm", "积极": "positive", "厌恶": "disgust",
}
AGE_QUOTA = (("13-17", 10), ("18-24", 20), ("25-39", 25), ("40-59", 30), ("60+", 15))
GENDERS = ("female", "male")
TARGET_RE = re.compile(r">>> 待标注轮[^\n]*\n\[[^\]]+\][^:：]*[:：]\s*(.*)\Z", re.S)
BACKGROUND_RE = re.compile(r"来访者背景:\s*([^\n]+)")
AGE_RE = re.compile(r"(?<!\d)(\d{1,3})\s*岁")
TURN_LINE_RE = re.compile(r"^\[([^\]]+)\]\s*([^:：]+)[:：]\s*(.*)$")


def female_count(label_index: int, group_index: int, total: int) -> int:
    """Alternate odd-slot extras across odd-sized age bands for exact 50/50 totals."""
    odd_index = sum(count % 2 for _, count in AGE_QUOTA[:group_index])
    return total // 2 + (total % 2 if (label_index + odd_index) % 2 == 0 else 0)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                yield lineno, json.loads(line)


def age_group(age: int) -> str | None:
    if age < 13:
        return None
    if age <= 17:
        return "13-17"
    if age <= 24:
        return "18-24"
    if age <= 39:
        return "25-39"
    if age <= 59:
        return "40-59"
    if age <= 100:
        return "60+"
    return None


def demographic(user: str) -> tuple[str | None, int | None, str | None]:
    match = BACKGROUND_RE.search(user)
    bg = match.group(1) if match else ""
    am = AGE_RE.search(bg)
    age = int(am.group(1)) if am else None
    # Only explicit background metadata counts; never infer gender from names/style.
    female = bool(re.search(r"(?:女性|女生|女(?:士|性)?[，,。\s]|岁女)", bg))
    male = bool(re.search(r"(?:男性|男生|男(?:士|性)?[，,。\s]|岁男)", bg))
    gender = "female" if female and not male else ("male" if male and not female else None)
    return gender, age, age_group(age) if age is not None else None


def label_of(row: dict) -> str | None:
    try:
        target = json.loads(row["messages"][-1]["content"])
        emotions = target["emotions"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return None
    # Existing multi-label examples are not silently collapsed into single-label gold.
    return emotions[0]["label"] if len(emotions) == 1 else None


def source_key(row: dict) -> tuple[str, str, str]:
    m = row["meta"]
    return str(m.get("corpus")), str(m.get("dialog_id")), str(m.get("turn_id"))


def held_out_dialogs(path: Path) -> set[tuple[str, str]]:
    out = set()
    for _, row in read_jsonl(path):
        m = row.get("meta") or {}
        out.add((str(m.get("corpus")), str(m.get("dialog_id"))))
    return out


def candidates(path: Path, held_out: set[tuple[str, str]]) -> dict[tuple[str, str, str], list[dict]]:
    pools: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for lineno, row in read_jsonl(path):
        label = label_of(row)
        if label not in LABELS or label == "厌恶":
            continue
        meta = row.get("meta") or {}
        dialog_key = (str(meta.get("corpus")), str(meta.get("dialog_id")))
        if dialog_key in held_out:
            continue
        user = row["messages"][1]["content"]
        gender, age, group = demographic(user)
        tm = TARGET_RE.search(user)
        if gender is None or group is None or tm is None:
            continue
        before_target = user.split(">>> 待标注轮", 1)[0]
        context = []
        for line in before_target.splitlines():
            turn_match = TURN_LINE_RE.match(line.strip())
            if turn_match:
                context.append({"turn_id": turn_match.group(1),
                                "speaker": turn_match.group(2).strip(),
                                "text": turn_match.group(3).strip()})
        bg_match = BACKGROUND_RE.search(user)
        pools[(label, gender, group)].append({
            "corpus": meta.get("corpus"),
            "dialog_id": meta.get("dialog_id"),
            "turn_id": meta.get("turn_id"),
            "source_train_line": lineno,
            "original_age": age,
            "original_gender": gender,
            "background": bg_match.group(1).strip() if bg_match else "（无）",
            "context": context[-4:],
            "text": tm.group(1).strip(),
        })
    return pools


def slot_ages(group: str, n: int) -> list[int]:
    bounds = {"13-17": (13, 17), "18-24": (18, 24), "25-39": (25, 39),
              "40-59": (40, 59), "60+": (60, 75)}
    lo, hi = bounds[group]
    return [lo + i % (hi - lo + 1) for i in range(n)]


def build(train: Path, old_gold: Path, seed: int) -> dict:
    rng = random.Random(seed)
    pools = candidates(train, held_out_dialogs(old_gold))
    for pool in pools.values():
        rng.shuffle(pool)

    used_dialogs: set[tuple[str, str]] = set()
    rows = []
    serial = Counter()
    for label in LABELS:
        for gi, (group, total) in enumerate(AGE_QUOTA):
            # Odd age-band totals alternate the extra female/male item by label.
            li = LABELS.index(label)
            female_n = female_count(li, gi, total)
            genders = ["female"] * female_n + ["male"] * (total - female_n)
            rng.shuffle(genders)
            ages = slot_ages(group, total)
            rng.shuffle(ages)
            for gender, age in zip(genders, ages):
                serial[label] += 1
                pool = pools.get((label, gender, group), [])
                source = None
                while pool:
                    candidate = pool.pop()
                    dkey = (candidate["corpus"], candidate["dialog_id"])
                    if dkey not in used_dialogs:
                        source = candidate
                        used_dialogs.add(dkey)
                        break
                rows.append({
                    "id": f"egv1-{LABELS.index(label)+1:02d}-{serial[label]:03d}",
                    "label": label,
                    "speaker": {"gender": gender, "age": age, "age_group": group},
                    "method": "adapted" if source else "synthetic",
                    "source": source,
                    "split_group": (
                        f"source:{source['corpus']}:{source['dialog_id']}"
                        if source else f"synthetic:{label}:{gender}:{group}"
                    ),
                    "status": "planned",
                })

    rng.shuffle(rows)
    return {
        "version": "emotion-gold-set-v1-plan",
        "seed": seed,
        "labels": list(LABELS),
        "quota": {"per_label": 100, "gender_per_label": 50,
                  "age_group_per_label": dict(AGE_QUOTA)},
        "leakage_policy": "group by source corpus+dialog_id; old emotion_sft gold dialogs excluded",
        "rows": rows,
    }


def validate(plan: dict) -> list[str]:
    errors = []
    rows = plan.get("rows") or []
    if len(rows) != 1500:
        errors.append(f"rows={len(rows)}, expected 1500")
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        errors.append("duplicate ids")
    labels = Counter(r.get("label") for r in rows)
    for label in LABELS:
        if labels[label] != 100:
            errors.append(f"{label}: {labels[label]} != 100")
        genders = Counter(r["speaker"]["gender"] for r in rows if r.get("label") == label)
        if genders != Counter({"female": 50, "male": 50}):
            errors.append(f"{label}: gender quota {dict(genders)}")
        ages = Counter(r["speaker"]["age_group"] for r in rows if r.get("label") == label)
        if ages != Counter(dict(AGE_QUOTA)):
            errors.append(f"{label}: age quota {dict(ages)}")
    source_dialogs = [(r["source"]["corpus"], r["source"]["dialog_id"])
                      for r in rows if r.get("source")]
    if len(source_dialogs) != len(set(source_dialogs)):
        errors.append("a source dialogue is assigned more than once")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--old-gold", type=Path, default=DEFAULT_GOLD)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=20260904)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    plan = build(args.train, args.old_gold, args.seed)
    errors = validate(plan)
    if errors:
        raise SystemExit("plan validation failed:\n- " + "\n- ".join(errors))
    methods = Counter(r["method"] for r in plan["rows"])
    digest = hashlib.sha256(json.dumps(plan, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]
    print(f"rows=1500 methods={dict(methods)} sha256={digest}")
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
