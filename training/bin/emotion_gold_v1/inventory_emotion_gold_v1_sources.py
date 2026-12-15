#!/usr/bin/env python3
"""Inventory raw utterances for emotion-gold-v1 candidate discovery.

This scans the original corpora rather than treating the existing SFT export as
the universe.  It does not assign gold labels: raw rows must be relabelled under
the v1 single-label contract before selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ANNO = REPO / "annotation" / "psyinsight_emotion"
sys.path.insert(0, str(ANNO))

from adapters import _from_psycheval, _from_smile, load_corpus  # noqa: E402
from render import CORPUS_ROOT  # noqa: E402

DEFAULT_OUT = REPO / "artifacts/emotion_gold_set_v1/source_inventory.jsonl"


def parse_roots(values: list[str]) -> dict[str, Path]:
    roots = dict(CORPUS_ROOT)
    for value in values:
        if "=" not in value:
            raise ValueError(f"--data-root must be CORPUS=PATH, got {value!r}")
        corpus, path = value.split("=", 1)
        roots[corpus.strip()] = Path(path.strip())
    return roots


def old_gold_dialogs(path: Path) -> set[tuple[str, str]]:
    result = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            meta = json.loads(line).get("meta") or {}
            result.add((str(meta.get("corpus")), str(meta.get("dialog_id"))))
    return result


def context_window(dialog: list[dict], index: int) -> list[dict]:
    """At most five real prior turns, preferring a Supporter-starting suffix."""
    window = dialog[max(0, index - 5):index]
    if window and window[0].get("speaker") != "Supporter":
        start = next((i for i, turn in enumerate(window)
                      if turn.get("speaker") == "Supporter"), None)
        if start is not None:
            window = window[start:]
    return window


def inventory(roots: dict[str, Path], corpora: list[str], excluded: set[tuple[str, str]]):
    for corpus in corpora:
        root = roots.get(corpus)
        if root is None:
            raise ValueError(f"no root configured for {corpus!r}")
        if not root.exists():
            print(f"[warn] missing {corpus}: {root}", file=sys.stderr)
            continue
        # The shared adapter's public API returns a list.  Stream file-backed
        # corpora here because SMILE/PsychEval are large enough that materialising
        # every session makes a simple inventory unnecessarily slow and memory-heavy.
        if corpus == "psycheval":
            sessions = (s for p in sorted(root.glob("*/*.json")) for s in _from_psycheval(p))
        elif corpus == "smile":
            sessions = (s for p in sorted(root.glob("*.json"), key=lambda x: x.stem)
                        for s in _from_smile(p))
        else:
            sessions = iter(load_corpus(corpus, root))
        for session in sessions:
            dialog_id = str(session["dialog_id"])
            if (corpus, dialog_id) in excluded:
                continue
            for index, turn in enumerate(session["dialog"]):
                if turn.get("speaker") != "Seeker":
                    continue
                text = str(turn.get("content") or "").strip()
                if not text:
                    continue
                yield {
                    "source": {
                        "corpus": corpus,
                        "dialog_id": dialog_id,
                        "turn_id": str(turn.get("id")),
                        "turn_index": index,
                    },
                    "text": text,
                    "context": [
                        {"speaker": t.get("speaker"), "text": t.get("content")}
                        for t in context_window(session["dialog"], index)
                    ],
                    "background": session.get("background") or "（无）",
                    "topic": session.get("topic") or "未知",
                    "split_group": f"source:{corpus}:{dialog_id}",
                    "status": "unlabelled_source_candidate",
                    "context_window_version": "previous-5-prefer-supporter-v1",
                }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="psyinsight,psycheval,smile")
    ap.add_argument("--data-root", action="append", default=[], metavar="CORPUS=PATH")
    ap.add_argument("--old-gold", type=Path,
                    default=REPO / "artifacts/emotion_sft/emotion_sft.gold.jsonl")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    corpora = [x.strip() for x in args.corpus.split(",") if x.strip()]
    rows = inventory(parse_roots(args.data_root), corpora, old_gold_dialogs(args.old_gold))
    counts = Counter()
    total = 0
    if args.dry_run:
        for row in rows:
            counts[row["source"]["corpus"]] += 1
            total += 1
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for row in rows:
                counts[row["source"]["corpus"]] += 1
                total += 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(args.out)
    print(f"rows={total} corpora={dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
