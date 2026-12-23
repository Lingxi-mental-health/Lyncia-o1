"""Precompute per-(modality, stage) skill shortlists from the eval library.

Purpose: session-static `suggested_skills` for course states that lack
annotations (the self-play path over the 980-profile pool, Phase 8).
Annotation-backed states embed their own `suggest_skills` micro-skills and
never touch this artifact. The training cluster reads only the output JSON —
zero embedding-API dependency at rollout time.

Two ranking modes:
  - embedding (preferred, matches eval's bge-m3 retrieval): set
    EMBEDDING_BASE_URL / EMBEDDING_API_KEY / EMBEDDING_MODEL (OpenAI-compatible
    /embeddings). Query = the stage's meta_skills text; per-focus retrieval at
    state-generation time can then re-rank within this shortlist.
  - fallback (no network): library order (micro_skills.json insertion order —
    deterministic).

Output: artifacts/skill_shortlists/<modality>/stage{1,2,3}.json
        [{skill_id, skill_name, skill_description, when_to_use, trigger}, ...]

Usage:
  python bin/build_skill_shortlists.py [--top-k 15] [--skills-root PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness_rl import config

MODALITIES = ("bt", "cbt", "het", "pdt", "pmt")
from harness_rl.data.external_reference import psychagent_path
DEFAULT_SKILLS_ROOT = None
FIELDS = ("skill_id", "skill_name", "skill_description", "when_to_use",
          "trigger")


def _embed(texts: list[str]) -> list[list[float]] | None:
    base = os.getenv("EMBEDDING_BASE_URL")
    if not base:
        return None
    from openai import OpenAI
    client = OpenAI(base_url=base,
                    api_key=os.getenv("EMBEDDING_API_KEY", "EMPTY"))
    model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    out: list[list[float]] = []
    for i in range(0, len(texts), 64):
        resp = client.embeddings.create(model=model, input=texts[i:i + 64])
        out.extend(d.embedding for d in resp.data)
    return out


def _cos(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = sum(x * x for x in a) ** 0.5
    db = sum(y * y for y in b) ** 0.5
    return num / (da * db) if da and db else 0.0


def build_stage(stage_dir: Path, top_k: int) -> list[dict]:
    micro = json.loads((stage_dir / "micro_skills.json").read_text(
        encoding="utf-8"))
    items = list(micro.values()) if isinstance(micro, dict) else list(micro)
    rows = [{f: str(m.get(f, "")) for f in FIELDS} for m in items]

    meta_fp = stage_dir / "meta_skills.json"
    query = ""
    if meta_fp.is_file():
        meta = json.loads(meta_fp.read_text(encoding="utf-8"))
        metas = list(meta.values()) if isinstance(meta, dict) else list(meta)
        query = "\n".join(str(m)[:200] for m in metas[:10])

    if query:
        docs = [f"{r['skill_name']}:{r['skill_description']}" for r in rows]
        vecs = _embed([query] + docs)
        if vecs:
            qv, dvs = vecs[0], vecs[1:]
            order = sorted(range(len(rows)),
                           key=lambda i: -_cos(qv, dvs[i]))
            rows = [rows[i] for i in order]
    return rows[:top_k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills-root", type=Path, default=DEFAULT_SKILLS_ROOT)
    ap.add_argument("--out", type=Path,
                    default=config.REPO_ROOT / "artifacts" / "skill_shortlists")
    ap.add_argument("--top-k", type=int, default=15)
    args = ap.parse_args()
    if args.skills_root is None:
        args.skills_root = psychagent_path("assets", "skills", "sect")

    mode = "embedding" if os.getenv("EMBEDDING_BASE_URL") else "library-order"
    for m in MODALITIES:
        for stage in (1, 2, 3):
            sd = args.skills_root / m / f"stage{stage}"
            if not sd.is_dir():
                print(f"skip {m}/stage{stage}: not found")
                continue
            shortlist = build_stage(sd, args.top_k)
            out_fp = args.out / m / f"stage{stage}.json"
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            out_fp.write_text(
                json.dumps(shortlist, ensure_ascii=False, sort_keys=True,
                           indent=1),
                encoding="utf-8")
            print(f"{m}/stage{stage}: {len(shortlist)} skills ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
