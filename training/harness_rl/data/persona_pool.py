"""Persona pool loader — explicit deployment root (plan §2.3).

Layout: {bt,cbt,het,pdt,pmt}/{sample,rft}/*.json — 980 profiles.
Split discipline (hard rule): `rft` feeds training (RL prompt pool);
`sample` feeds rollout sampling for eval — never mix.
"""

from __future__ import annotations

import json
import random
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from harness_rl import config

THERAPIES = ("bt", "cbt", "het", "pdt", "pmt")


@dataclass
class Persona:
    persona_id: str
    therapy: str
    split: str  # "rft" | "sample"
    main_problem: str
    topic: str
    core_demands: str
    growth_experiences: str
    raw: dict
    # r13: the FULL ground-truth profile the eval client simulator renders
    # (10 static_traits + main_problem/topic/core_demands + growth list + the
    # per-modality theory block). The four flat fields above are the pre-r13
    # patient view and stay for `to_system_prompt` / v0 pools; they are a
    # lossy projection of this dict, not a substitute for it.
    # Policy-visible? NO. This is patient-side only, same status as
    # truth.json — env/patient_prompt.py is its only consumer.
    client_info: dict = field(default_factory=dict)
    # Numeric patient state at session start for engines that carry it across sessions
    # (HARNESS_PATIENT_ENGINE=v2_tuned on selfplay_v2 rows). Patient-side only, like
    # client_info; empty for every other persona source.
    patient_start: dict[str, float] = field(default_factory=dict)

    def to_system_prompt(self) -> str:
        return (
            "你将扮演一位前来心理咨询的来访者。严格保持角色,不要跳出。\n"
            f"主要困扰:{self.main_problem}\n"
            f"话题领域:{self.topic}\n"
            f"成长经历:{self.growth_experiences}\n"
            f"(内心的核心诉求,不会主动全盘托出:{self.core_demands})\n"
            "表达方式贴近真实来访者:口语化、有迟疑、不一次说完所有信息。"
        )


def load_pool(
    split: str, therapies: tuple[str, ...] = THERAPIES, root: Path | None = None
) -> list[Persona]:
    """Load a validated selection with bounded file-identity caching.

    Every call returns independent mutable values; source replacement, edits,
    additions and removals change the cache key. This is a local-file cache,
    not a provenance identity or a snapshot across concurrent corpus writers.
    """
    if split not in ("rft", "sample"):
        raise ValueError(f"Invalid persona split: {split}")
    if not therapies or any(th not in THERAPIES for th in therapies):
        raise ValueError("Unsupported persona therapy")
    root = Path(root or config.PERSONA_POOL_DIR)
    if not root.is_dir():
        raise FileNotFoundError(f"Persona pool root does not exist: {root}")
    identity = []
    for th in therapies:
        for fp in sorted((root / th / split).glob("*.json")):
            stat = fp.stat()
            identity.append(
                (
                    th,
                    str(fp.resolve()),
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                )
            )
    if not identity:
        raise ValueError(f"Persona pool is empty for split {split}")
    return deepcopy(list(_load_files(split, tuple(identity))))


@lru_cache(maxsize=8)
def _load_files(
    split: str, identity: tuple[tuple[str, str, int, int, int, int], ...]
) -> tuple[Persona, ...]:
    out: list[Persona] = []
    for th, filename, *_ in identity:
        fp = Path(filename)
        d = json.loads(fp.read_text(encoding="utf-8"))
        b = d.get("basic_info", {})
        out.append(
            Persona(
                persona_id=str(d.get("user_id", fp.stem)),
                therapy=th,
                split=split,
                main_problem=b.get("main_problem", ""),
                topic=b.get("topic", ""),
                core_demands=b.get("core_demands", ""),
                growth_experiences=b.get("growth_experiences", ""),
                raw=d,
                client_info=b,
            )
        )
    return tuple(out)


def build_prompt_dataset(
    out_path: Path, split: str = "rft", limit: int | None = None, seed: int = 0
) -> int:
    """Emit a Relax --prompt-data JSONL: one line per episode task.

    The `messages` here are only the seed context; the real episode is run by
    the agent process (harness_rl.agent), which reads `metadata` to
    reconstruct persona + harness state.
    """
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    pool = load_pool(split)
    rng = random.Random(seed)
    rng.shuffle(pool)
    if limit is not None:
        pool = pool[:limit]
    rows = []
    for p in pool:
        row = {
            "messages": [
                {"role": "user", "content": f"[counseling-episode] persona={p.persona_id}"}
            ],
            "metadata": {
                "persona_id": p.persona_id,
                "therapy": p.therapy,
                "split": p.split,
            },
        }
        rows.append(json.dumps(row, ensure_ascii=False) + "\n")
    from harness_rl.util.atomic_io import atomic_write_text

    atomic_write_text(out_path, "".join(rows))
    return len(pool)


def get_persona(persona_id: str, split: str, *, therapy: str | None = None) -> Persona:
    """Resolve a qualified identity; legacy IDs must be unique across therapies."""
    therapies = (therapy,) if therapy is not None else THERAPIES
    matches = [p for p in load_pool(split, therapies=therapies) if p.persona_id == persona_id]
    if len(matches) > 1:
        raise ValueError(f"ambiguous persona {persona_id}; specify therapy")
    if matches:
        return matches[0]
    raise KeyError(f"persona {persona_id} not in split {split}")
