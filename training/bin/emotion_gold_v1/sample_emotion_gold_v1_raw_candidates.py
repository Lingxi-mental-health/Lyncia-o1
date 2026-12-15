#!/usr/bin/env python3
"""High-recall sampling directly from raw Psy-Insight/PsychEval/SMILE corpora.

Recall buckets are search hints, never labels. All selected rows must go through
the blind v1 relabel pipeline. Dialogues already present in the old train/gold
exports are excluded as whole groups.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts/emotion_gold_set_v1"
INV_SPEC = importlib.util.spec_from_file_location(
    "source_inventory", REPO / "bin/emotion_gold_v1/inventory_emotion_gold_v1_sources.py")
source_inventory = importlib.util.module_from_spec(INV_SPEC)
assert INV_SPEC.loader is not None
INV_SPEC.loader.exec_module(source_inventory)

PATTERNS = {
    "恐惧": r"害怕|恐惧|惊恐|不敢|吓|发抖|心跳.{0,4}快|手心出汗|怕.{0,8}(人|狗|黑|死|病|打)",
    "愤怒": r"生气|愤怒|恼火|火大|烦躁|气死|气炸|凭什么|欺负|不尊重|针对我|恨",
    "焦虑": r"焦虑|紧张|担心|忧虑|不安|心慌|怕.{0,12}(以后|将来|万一|失败|出错|来不及)",
    "羞耻": r"丢脸|羞耻|没脸|见不得人|不配|我这种人|我就是.{0,8}(失败|没用|差|废)",
    "内疚": r"内疚|愧疚|后悔|自责|对不起|都是我的错|我不该|愧对|想弥补",
    "悲伤": r"难过|伤心|悲伤|心酸|想哭|哭了|失落|委屈|舍不得|很想[他她]|去世|离开了",
    "抑郁": r"抑郁|持续低落|一直低落|提不起劲|提不起兴趣|什么都不想做|没有力气|很疲惫",
    "无望": r"绝望|没希望|不会好了|看不到出路|怎么做都没用|活着没意义|不想活|放弃了",
    "孤独": r"孤独|孤单|没人理解|没有人懂|被排斥|像外人|不合群|没人陪|融不进去",
    "困惑": r"困惑|迷茫|想不明白|搞不懂|不知道怎么办|该怎么办|怎么理解|理不清|很纠结",
    "麻木": r"麻木|没感觉|没有感觉|感觉不到|空空的|像隔着|不真实|不是我自己|钝|情感关闭",
    "无情绪表达": r"^(好|好的|可以|行|嗯|知道了|明白了|没问题|就这样|按这个来)[。！!？?… ]*$|"
                   r"^(大概|差不多|是的|不是|有|没有|不太清楚)[。！!？?… ]*$",
    "平静": r"平静|放松|踏实|安心|安定|坦然|松了口气|轻松|稳下来|没那么紧|缓下来了",
    "积极": r"开心|高兴|有希望|期待|有信心|做得到|能做到|能跟上|愿意试|好多了|更有把握",
    "厌恶": r"厌恶|嫌恶|恶心|反胃|膈应|反感|受不了.{0,8}(味|样子|做法|行为)|不想碰|离我远点",
}
REGEX = {label: re.compile(pattern) for label, pattern in PATTERNS.items()}


def excluded_dialogs(paths: list[Path]) -> set[tuple[str, str]]:
    result = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            meta = json.loads(line).get("meta") or {}
            result.add((str(meta.get("corpus")), str(meta.get("dialog_id"))))
    return result


def excluded_plan_dialogs(paths: list[Path]) -> set[tuple[str, str]]:
    result = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("rows", []):
            source = row.get("source") or {}
            result.add((str(source.get("corpus")), str(source.get("dialog_id"))))
    return result


def explicit_age_group(background: str) -> str | None:
    match = re.search(r"(?<!\d)(\d{1,3})\s*岁", background or "")
    if not match:
        return None
    age = int(match.group(1))
    if 13 <= age <= 17:
        return "13-17"
    if 18 <= age <= 100:
        return "18+"
    return None


def priority(seed: int, label: str, source: dict) -> str:
    value = f"{seed}|{label}|{source['corpus']}|{source['dialog_id']}|{source['turn_id']}"
    return hashlib.sha256(value.encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260904)
    ap.add_argument("--minor-per-label", type=int, default=0)
    ap.add_argument("--id-prefix", default="raw-")
    ap.add_argument("--corpus", default="psyinsight,psycheval,smile")
    ap.add_argument("--data-root", action="append", default=[], metavar="CORPUS=PATH")
    ap.add_argument("--exclude", type=Path, action="append", default=[
        REPO / "artifacts/emotion_sft/emotion_sft.train.jsonl",
        REPO / "artifacts/emotion_sft/emotion_sft.gold.jsonl",
    ])
    ap.add_argument("--allow-old-train", action="store_true",
                    help="allow original dialogues used by the old training export")
    ap.add_argument("--exclude-plan", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, default=BASE / "raw_candidates_750.plan.json")
    args = ap.parse_args()

    corpora = [x.strip() for x in args.corpus.split(",") if x.strip()]
    roots = source_inventory.parse_roots(args.data_root)
    exclude_paths = args.exclude
    if args.allow_old_train:
        old_train = (REPO / "artifacts/emotion_sft/emotion_sft.train.jsonl").resolve()
        exclude_paths = [path for path in exclude_paths if path.resolve() != old_train]
    excluded = excluded_dialogs(exclude_paths) | excluded_plan_dialogs(args.exclude_plan)
    pools = defaultdict(list)
    scanned = Counter()
    matched = Counter()
    for row in source_inventory.inventory(roots, corpora, excluded):
        corpus = row["source"]["corpus"]
        scanned[corpus] += 1
        text = row["text"]
        for label, pattern in REGEX.items():
            if pattern.search(text):
                item = dict(row)
                item["recall_label"] = label
                item["recall_rule"] = "lexical-v1"
                pools[(label, corpus)].append((priority(args.seed, label, row["source"]), item))
                matched[label] += 1

    # Per label prefer cross-corpus coverage (round-robin), while globally allowing
    # only one selected turn per source dialogue.
    used_dialogs = set()
    selected = []
    shortfalls = {}
    label_order = sorted(PATTERNS, key=lambda label: len({
        (item[1]["source"]["corpus"], item[1]["source"]["dialog_id"])
        for corpus in corpora for item in pools[(label, corpus)]
    }))
    for label in label_order:
        cells = {}
        for corpus in corpora:
            cells[corpus] = [x[1] for x in sorted(pools[(label, corpus)])]
        picked = []
        if args.minor_per_label:
            minor_cells = {corpus: [item for item in cells[corpus]
                                    if explicit_age_group(item.get("background", "")) == "13-17"]
                           for corpus in corpora}
            while len(picked) < min(args.minor_per_label, args.per_label):
                progressed = False
                for corpus in corpora:
                    while minor_cells[corpus]:
                        item = minor_cells[corpus].pop(0)
                        key = (item["source"]["corpus"], item["source"]["dialog_id"])
                        if key in used_dialogs:
                            continue
                        used_dialogs.add(key)
                        item["id"] = f"{args.id_prefix}{len(selected)+len(picked)+1:05d}"
                        item["status"] = "planned_for_blind_relabel"
                        item["demographic_recall"] = "explicit_13-17"
                        picked.append(item); progressed = True; break
                    if len(picked) >= args.minor_per_label:
                        break
                if not progressed:
                    break
        while len(picked) < args.per_label:
            progressed = False
            for corpus in corpora:
                while cells[corpus]:
                    item = cells[corpus].pop(0)
                    key = (item["source"]["corpus"], item["source"]["dialog_id"])
                    if key in used_dialogs:
                        continue
                    used_dialogs.add(key)
                    item["id"] = f"{args.id_prefix}{len(selected)+len(picked)+1:05d}"
                    item["status"] = "planned_for_blind_relabel"
                    picked.append(item)
                    progressed = True
                    break
                if len(picked) >= args.per_label:
                    break
            if not progressed:
                break
        selected.extend(picked)
        if len(picked) < args.per_label:
            shortfalls[label] = args.per_label - len(picked)

    plan = {"version": "emotion-gold-v1-raw-recall-expansion-2", "seed": args.seed,
            "per_label": args.per_label, "excluded_dialogs": len(excluded),
            "minor_per_label": args.minor_per_label,
            "scanned": dict(scanned), "lexical_matches": dict(matched),
            "shortfalls": shortfalls, "rows": selected}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(selected), "scanned": dict(scanned),
                      "by_recall": dict(Counter(r["recall_label"] for r in selected)),
                      "by_corpus": dict(Counter(r["source"]["corpus"] for r in selected)),
                      "explicit_minor": dict(Counter(r["recall_label"] for r in selected
                                                     if r.get("demographic_recall") == "explicit_13-17")),
                      "shortfalls": shortfalls}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
