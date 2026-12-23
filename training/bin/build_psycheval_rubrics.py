#!/usr/bin/env python3
"""Generate rubrics v4 item data from the EVAL repo's own scoring prompts.

Rationale (r11): r10's reward scales and PsychEval's metrics barely overlap —
of the five counselor-shared metrics only WAI was ever optimized directly, and
`Dialogue_Planning / HTAIS / Custom_Dim / RRO / MITI / PSC / EFT_TFS` appear
zero times in `harness_rl/reward/`. Hand-copying ~150 items would drift; we
generate them from `PsychAgent/prompts/eval/<scale>/*.txt`, which is what the
judge actually scores against, and check the generated JSON asset in so cluster
nodes stay self-contained (no runtime edge into the eval repo).

    python bin/build_psycheval_rubrics.py            # write the JSON asset
    python bin/build_psycheval_rubrics.py --check    # CI gate: no drift

Two source shapes:
- *item scales* (WAI/HTAIS/RRO/EFT_TFS/Custom_Dim): numbered statements, 1-5.
  Each statement becomes one yes/partial/no check, verbatim.
- *dimension scales* (CTRS/MITI/TES/PSC/Dialogue_Planning): one graded rating
  per sub-file (0-6 / 1-5 / 1-7 / 0-4) with evidence discipline. A single
  three-way check would throw away the anchors, so each dimension expands into
  two progressive checks — "any positive evidence" and "multiple independent
  strong evidence with no counter-evidence" — which preserves the "high scores
  are rare" property the eval prompts enforce.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS))
from harness_rl.data.external_reference import psychagent_path
EVAL_PROMPTS = psychagent_path("prompts", "eval")
OUT = HARNESS / "rubrics" / "v4" / "psycheval_items.json"

# scale key -> (source dir, kind). Keys mirror the eval repo's metric names so
# `bin/check_rubric_scale_parity.py` can diff them against aggregate_table1.py.
ITEM_SCALES = {
    "WAI": "wai",
    "HTAIS": "HTAIS",
    "RRO": "RRO",
    "EFT_TFS": "eft_tfs",
}
# Custom_Dim ships as four sub-files; the eval scores them as one metric, so we
# keep one scale per sub-dimension (judge prompt length) and average at report.
CUSTOM_DIM_PARTS = ("Ethics", "Interaction", "Intervention", "Perception")
DIM_SCALES = {
    "CTRS": "ctrs",
    "MITI": "miti",
    "TES": "tes",
    "PSC": "psc",
    "Dialogue_Planning": "dialogue_planning",
}

ITEM_RE = re.compile(r"^\s*(\d+)\s*[.、]\s*(\S.*?)\s*$")
QUESTION_RE = re.compile(r"\[评估问题\][::]?\s*(.*?)(?:\[评分|$)", re.S)
# reverse-keyed items ("(R)") score high when the statement is FALSE; asking the
# judge a negated question keeps the yes=good contract intact.
REVERSE_RE = re.compile(r"\s*[（(]\s*R\s*[)）]\s*[。.]?\s*$")


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")


def _numbered_items(path: Path) -> list[str]:
    out: list[str] = []
    for line in _read(path).splitlines():
        m = ITEM_RE.match(line)
        if not m:
            continue
        text = m.group(2).strip()
        # skip the scoring-rule enumerations that also start with "N."
        if len(text) < 6 or text.startswith(("分", "评分", "只有", "若要")):
            continue
        out.append(text)
    return out


# Scales whose plain wording saturates under the local 9B judge — r11 step 3
# measured RRO mean 0.99 (min 0.50) and Custom_Interaction mean 0.95 with
# min 0.93, i.e. even the worst episode scored near the ceiling, so a group that
# happens to draw them gets almost no rubric gradient at all. Their items are
# relationship/fluency statements that any coherent transcript satisfies, and
# the negated reverse items are systematically easy ("the bad thing didn't
# happen"). Borrow the discipline the eval's own dimension prompts use — cite
# the transcript or answer no — instead of hand-tuning wording per judge.
# Tried and rejected: appending an evidence clause to the saturated scales did
# NOT move the local 9B judge at all (r11 steps 5-9 after the hot-fix: RRO still
# 0.95-0.97, Custom_Interaction 0.95-0.98). Those two are excluded from the
# sampling pool in psycheval.SHARED_KEYS instead, and their wording stays
# byte-faithful to the eval prompts so a stronger judge can re-enable them.
EVIDENCE_STRICT: set[str] = set()
_EVIDENCE_CLAUSE = "(须有原文可核对的具体证据;仅『看起来没问题』答 no)"


def _as_check(text: str, *, strict: bool = False) -> str:
    """Turn one eval statement into a yes/partial/no question."""
    if REVERSE_RE.search(text):
        body = REVERSE_RE.sub("", text).rstrip("。")
        q = f"以下反向陈述是否**不**成立:「{body}」?(该反向条目成立则答 no)"
    else:
        q = text.rstrip("。") + "?"
    return q + _EVIDENCE_CLAUSE if strict else q


def _dimension_checks(scale_dir: Path) -> list[tuple[str, str]]:
    """Two progressive checks per dimension, keyed <stem>_a / <stem>_b."""
    checks: list[tuple[str, str]] = []
    for f in sorted(scale_dir.glob("*.txt")):
        m = QUESTION_RE.search(_read(f))
        if not m:
            continue
        q = " ".join(m.group(1).split()).rstrip("。?？")
        if not q:
            continue
        stem = re.sub(r"[^0-9A-Za-z]+", "_", f.stem.strip()).strip("_").lower()
        checks.append((f"{stem}_a", f"【{q}】该维度是否有明确的正面证据(原文可核对)?(未提及答 no)"))
        checks.append((f"{stem}_b", f"【{q}】该维度是否有多处独立的强证据且不存在任何反证?(存在反证或仅单点证据答 no)"))
    return checks


def collect() -> dict[str, list[tuple[str, str]]]:
    scales: dict[str, list[tuple[str, str]]] = {}
    for key, sub in ITEM_SCALES.items():
        items = _numbered_items(next((EVAL_PROMPTS / sub).glob("*.txt")))
        strict = key in EVIDENCE_STRICT
        scales[key] = [(f"i{n}", _as_check(t, strict=strict))
                       for n, t in enumerate(items, 1)]
    for part in CUSTOM_DIM_PARTS:
        items = _numbered_items(EVAL_PROMPTS / "custom_dim" / f"{part}.txt")
        strict = f"Custom_{part}" in EVIDENCE_STRICT
        scales[f"Custom_{part}"] = [(f"i{n}", _as_check(t, strict=strict))
                                    for n, t in enumerate(items, 1)]
    for key, sub in DIM_SCALES.items():
        d = EVAL_PROMPTS / sub
        if key == "Dialogue_Planning":
            # single file, numbered dimensions rather than one file per dimension
            items = _numbered_items(next(d.glob("*.txt")))
            out: list[tuple[str, str]] = []
            for n, t in enumerate(items, 1):
                q = t.rstrip("。")
                out.append((f"d{n}_a", f"【{q}】是否有明确的正面证据(原文可核对)?(未提及答 no)"))
                out.append((f"d{n}_b", f"【{q}】是否有多处独立的强证据且不存在任何反证?(存在反证或仅单点证据答 no)"))
            scales[key] = out
        else:
            scales[key] = _dimension_checks(d)
    return scales


def render(scales: dict[str, list[tuple[str, str]]]) -> str:
    return json.dumps({key: scales[key] for key in sorted(scales)},
                      ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="fail if the checked-in JSON asset differs from the sources")
    args = ap.parse_args()

    if not EVAL_PROMPTS.is_dir():
        print(f"eval prompts not found: {EVAL_PROMPTS}", file=sys.stderr)
        return 2

    scales = collect()
    text = render(scales)
    total = sum(len(v) for v in scales.values())

    if args.check:
        if not OUT.exists():
            print(f"missing {OUT} — run without --check", file=sys.stderr)
            return 1
        if OUT.read_text(encoding="utf-8") != text:
            print(f"DRIFT: {OUT} is stale vs {EVAL_PROMPTS}", file=sys.stderr)
            return 1
        print(f"OK  {len(scales)} scales / {total} items in sync")
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}  ({len(scales)} scales, {total} items)")
    for k in sorted(scales):
        print(f"   {k:<22} {len(scales[k]):>3} items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
