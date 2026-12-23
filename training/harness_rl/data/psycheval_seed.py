"""WP1: PsychEval benchmark cases -> SFT seed in the D5 action format.

Keeps the native four-tag CoT; per counselor turn:
  1. embed <emotion>LABEL</emotion> into <client_state>
     (tier 1: rule lexicon; tier 2: qianfan labeler; tier 3: drop turn);
  2. keep skill refs as atomic IDs (closed-set merge to CBT13 is a later
     WP1 artifact — IDs are recorded into artifacts/atomic_skill_vocab.json);
  3. validate with the strict parser; only format-clean turns enter the seed.

Output JSONL, one row per counselor turn:
  {"messages":[...context...,{"role":"assistant","content":<four-tag turn>}],
   "labels":{"emotion":...,"skills":[...]},
   "meta":{"case":...,"therapy":...,"session":...,"turn":...}}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from harness_rl import config
from harness_rl.schema.action import END_TOKEN, parse
from harness_rl.schema.closed_sets import EMOTIONS, normalize_emotion
from harness_rl.util.atomic_io import contained_path
from harness_rl.util.seed_checkpoint import SeedCheckpoint, file_sha256

TAG = {
    n: re.compile(rf"<{n}>(.*?)</{n}>", re.S)
    for n in ("assessment", "client_state", "skill", "strategy")
}
THINK_SPLIT = re.compile(r"^<think>(.*?)</think>\s*(.*)$", re.S)

# eval opener — byte-identical to PsychAgent runner's opening_instr
SESSION_OPENER = "这是第{n}次会话"


@dataclass
class SeedV2Options:
    """v3-seed conversion knobs (sft-r3). `v2=None` in convert_case/build_seed
    keeps the v1 path byte-identical.

    - end_token: append </end> to the spoken text of each session's FINAL
      counselor turn (mid-session turns never carry it — the implicit
      "not-yet" contrastive signal). No turn-count/progress hints are injected
      so the closing decision stays content-conditioned.
    - tail_copies: oversample the closing arc — (final, T-1, T-2) row copies.
      Duplication, not sampling weights (Relax SFT has no per-row weight).
    - history_window / history_char_budget: in-session context; the closing
      turn must be able to source a faithful 阶段小结, so 24 messages
      (12 exchanges) instead of v1's 8.
    """

    end_token: bool = True
    inject_block: bool = True  # meta.state_ref for the shared-template system
    history_window: int = 24
    history_char_budget: int = 12000
    tail_copies: tuple[int, int, int] = (3, 2, 2)
    states_dir: Path | None = None  # default: artifacts/course_states/annotations


def load_emotion_index(seed_path: Path) -> dict[tuple, str]:
    """Index an existing v1/v3 seed by (therapy, case, session, turn) → emotion
    so a v3 rebuild reuses every previously assigned label (rule- or
    LLM-derived) and only newly surviving rows hit the LLM fallback."""
    idx: dict[tuple, str] = {}
    if not seed_path.is_file():
        return idx
    with seed_path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            m, lab = row.get("meta", {}), row.get("labels", {})
            emo = lab.get("emotion")
            if emo:
                idx[(m.get("therapy"), m.get("case"), m.get("session"), m.get("turn"))] = emo
    return idx


_LLM_BATCH_PROMPT = (
    "下面是若干条咨询师对来访者当下状态的判断。对每一条,从闭集{labels}中选出最贴切的一个情绪标签。\n"
    "输出格式:每行『序号:标签』,不输出其他任何字。\n{items}"
)


def label_emotion(client_state: str, *, use_llm: bool, client=None) -> str | None:
    return normalize_emotion(client_state)


def label_emotions_batch(states: list[str], *, client=None, batch: int = 20) -> list[str | None]:
    """LLM fallback for states the rule lexicon misses — one call per `batch`."""
    if batch < 1:
        raise ValueError("Emotion batch size must be positive")
    out: list[str | None] = [None] * len(states)
    for i in range(0, len(states), batch):
        chunk = states[i : i + batch]
        items = "\n".join(f"{j + 1}. {s[:150]}" for j, s in enumerate(chunk))
        resp = config.qianfan_chat(
            [
                {
                    "role": "user",
                    "content": _LLM_BATCH_PROMPT.format(labels="、".join(EMOTIONS), items=items),
                }
            ],
            temperature=0.0,
            max_tokens=16 * len(chunk),
            client=client,
        )
        for line in resp.splitlines():
            m = re.match(r"\s*(\d+)\s*[:.、]\s*(\S+)", line)
            if not m:
                continue
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(chunk):
                lab = m.group(2).strip()
                out[i + idx] = lab if lab in EMOTIONS else normalize_emotion(lab)
    return out


def _extract_parts(text: str) -> tuple[dict, str] | None:
    m = THINK_SPLIT.match(text.strip())
    if not m:
        return None
    think, spoken = m.group(1), m.group(2).strip()
    if not spoken:
        return None
    parts = {}
    for n, rx in TAG.items():
        hits = rx.findall(think)
        if len(hits) != 1:
            return None
        parts[n] = hits[0].strip()
    return parts, spoken


def _build_row(parts: dict, spoken: str, emo: str, end: bool = False) -> tuple[str, dict] | None:
    cstate = f"{parts['client_state']}(当前情绪<emotion>{emo}</emotion>)"
    skills = [s.strip() for s in re.split(r"[;；]", parts["skill"]) if s.strip()]
    skill_ids = [s.split(":", 1)[0].strip() for s in skills]
    tail = END_TOKEN if end else ""
    rebuilt = (
        f"<think><assessment>{parts['assessment']}</assessment>"
        f"<client_state>{cstate}</client_state>"
        f"<skill>{'; '.join(skills)}</skill>"
        f"<strategy>{parts['strategy']}</strategy></think>\n{spoken}{tail}"
    )
    a = parse(rebuilt)
    fatal = [
        v
        for v in a.violations
        if not v.startswith("skill")  # atomic IDs resolve via WP1 map later
        and v != "emotion_not_in_closed_set"
    ]
    if fatal or a.emotion != emo or (end and not a.wants_end):
        return None
    return rebuilt, {"emotion": emo, "skills": skill_ids}


def _v2_messages(hist: list[dict], full: bool, si: int, v2: SeedV2Options) -> list[dict]:
    """Assemble the v3 context: eval opener when the window reaches the
    session start; char-budget trim from the front; user-first guarantee
    (Qwen chat template needs a user turn before the assistant target)."""
    msgs = list(hist)
    if full:
        msgs = [{"role": "user", "content": SESSION_OPENER.format(n=si + 1)}] + msgs
    while len(msgs) > 1 and sum(len(m["content"]) for m in msgs) > v2.history_char_budget:
        msgs.pop(0)
    while msgs and msgs[0]["role"] == "assistant":
        msgs.pop(0)
    if not msgs:
        msgs = [{"role": "user", "content": SESSION_OPENER.format(n=si + 1)}]
    return msgs


def _state_ref(therapy: str, stem: str, si: int, v2: SeedV2Options) -> str | None:
    root = v2.states_dir or (config.REPO_ROOT / "artifacts" / "course_states" / "annotations")
    fp = root / f"{therapy}_{stem}" / f"s{si + 1}.json"
    if not fp.is_file():
        return None
    artifacts = config.REPO_ROOT / "artifacts"
    try:
        return str(fp.resolve().relative_to(artifacts.resolve()))
    except ValueError as exc:
        raise ValueError("Course state must be inside the artifact root") from exc


def convert_case(
    fp: Path,
    *,
    use_llm: bool,
    client=None,
    v2: SeedV2Options | None = None,
    emotion_index: dict[tuple, str] | None = None,
) -> tuple[list[dict], dict]:
    """Two-pass: rules first, then ONE batched LLM call set for the misses.
    `v2=None` keeps the v1 behavior byte-identical."""
    d = json.loads(fp.read_text(encoding="utf-8"))
    therapy = fp.parent.name
    stats = {"turns": 0, "kept": 0}
    vocab: set[str] = set()
    win = v2.history_window if v2 else 8

    # pass 1: extract + rule-label (+ index reuse for v2 rebuilds)
    cands = []  # (si, ti, parts, spoken, emo_or_None, hist_snapshot, full)
    ct_all: dict[int, list[int]] = {}  # every counselor turn, per session
    for si, sess in enumerate(d.get("sessions", [])):
        history: list[dict] = []
        for ti, t in enumerate(sess.get("session_dialogue", [])):
            if t.get("role") == "Client":
                history.append({"role": "user", "content": t["text"]})
                continue
            stats["turns"] += 1
            ct_all.setdefault(si, []).append(ti)
            ext = _extract_parts(t["text"])
            if ext:
                parts, spoken = ext
                emo = normalize_emotion(parts["client_state"])
                if emo is None and emotion_index:
                    emo = emotion_index.get((therapy, fp.stem, si, ti))
                cands.append(
                    (si, ti, parts, spoken, emo, list(history[-win:]), len(history) <= win)
                )
            history.append({"role": "assistant", "content": t["text"]})

    # pass 2: batched LLM fallback for unmapped states
    if use_llm:
        miss_idx = [i for i, c in enumerate(cands) if c[4] is None]
        labels = label_emotions_batch(
            [cands[i][2]["client_state"] for i in miss_idx], client=client
        )
        for i, lab in zip(miss_idx, labels):
            si, ti, parts, spoken, _, hist, full = cands[i]
            cands[i] = (si, ti, parts, spoken, lab, hist, full)

    rows = []
    for si, ti, parts, spoken, emo, hist, full in cands:
        if emo is None:
            continue
        if v2 is None:
            built = _build_row(parts, spoken, emo)
            if not built:
                continue
            turn_text, labels = built
            rows.append(
                {
                    "messages": hist + [{"role": "assistant", "content": turn_text}],
                    "labels": labels,
                    "meta": {"case": fp.stem, "therapy": therapy, "session": si, "turn": ti},
                }
            )
            vocab.update(labels["skills"])
            stats["kept"] += 1
            continue

        # ---- v3 path ----
        cts = ct_all[si]
        pos_from_end = len(cts) - 1 - cts.index(ti)
        is_final = pos_from_end == 0
        built = _build_row(parts, spoken, emo, end=v2.end_token and is_final)
        if not built:
            continue
        turn_text, labels = built
        base = {
            "messages": _v2_messages(hist, full, si, v2)
            + [{"role": "assistant", "content": turn_text}],
            "labels": labels,
            "meta": {
                "case": fp.stem,
                "therapy": therapy,
                "session": si,
                "turn": ti,
                "session_number": si + 1,
                "turn_of_session": cts.index(ti),
                "turns_in_session": len(cts),
                "is_final_turn": is_final,
                "state_ref": _state_ref(therapy, fp.stem, si, v2) if v2.inject_block else None,
            },
        }
        copies = {0: v2.tail_copies[0], 1: v2.tail_copies[1], 2: v2.tail_copies[2]}.get(
            pos_from_end, 1
        )
        for c in range(copies):
            row = dict(base) if c == 0 else {**base, "meta": {**base["meta"], "oversample": True}}
            rows.append(row)
        vocab.update(labels["skills"])
        stats["kept"] += 1
    stats["skill_vocab"] = sorted(vocab)
    return rows, stats


def _conversion_identity(use_llm: bool, v2: SeedV2Options | None, reuse: Path | None) -> str:
    """Hash effective nonsecret conversion inputs, independent of case selection."""
    from harness_rl.schema import action, closed_sets

    state_files = {}
    if v2 and v2.inject_block:
        root = v2.states_dir or (config.REPO_ROOT / "artifacts/course_states/annotations")
        state_files = {
            str(path.relative_to(root)): file_sha256(path) for path in sorted(root.rglob("*.json"))
        }
    inputs = {
        "source_root": str(config.PSYCHEVAL_DATA_DIR.resolve()),
        "converter": {
            name: file_sha256(Path(path))
            for name, path in (
                ("seed", __file__),
                ("action", action.__file__),
                ("taxonomy", closed_sets.__file__),
            )
        },
        "emotions": list(EMOTIONS),
        "emotion_set_version": closed_sets.EMOTION_SET_VERSION,
        "risk_required": os.getenv("HARNESS_RISK_REQUIRED") == "1",
        "v2": asdict(v2) if v2 else None,
        "states": state_files,
        "reuse": file_sha256(reuse) if reuse and reuse.is_file() else None,
        "use_llm": use_llm,
        "provider": {"model": config.QIANFAN_MODEL, "endpoint": config.QIANFAN_BASE_URL}
        if use_llm
        else None,
    }
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def build_seed(
    out_path: Path,
    *,
    therapies=("cbt",),
    limit_cases: int | None = None,
    use_llm: bool = False,
    resume: bool = True,
    v2: SeedV2Options | None = None,
    emotion_reuse_from: Path | None = None,
) -> dict:
    """Commit fsynced case appends; recover output and sidecars from one checkpoint.

    Legacy files require an explicit fresh rebuild. Fresh replacement of an
    existing build is staged so conversion failures preserve its valid output.
    No provider operation is automatically retried after a failed invocation.
    The legacy atomic_skill_vocab.json projects the last selected build in its
    directory; each output checkpoint retains its own authoritative vocabulary.
    """
    if limit_cases is not None and (type(limit_cases) is not int or limit_cases <= 0):
        raise ValueError("Seed case limit must be a positive integer or None")
    root = config.PSYCHEVAL_DATA_DIR.resolve()
    if not root.is_dir():
        raise ValueError("Seed source root must be an existing directory")
    files = []
    for therapy in therapies:
        if (
            not isinstance(therapy, str)
            or not therapy
            or therapy in (".", "..")
            or any(c in therapy for c in "/\\\n\r")
        ):
            raise ValueError("Seed therapy must be a single directory name")
        directory = contained_path(root, therapy)
        if not directory.is_dir():
            raise ValueError("Seed therapy must select an existing source directory")
        selected = sorted(path for path in directory.glob("*.json") if path.is_file())
        files.extend(selected[:limit_cases] if limit_cases is not None else selected)
    if not files:
        raise ValueError("Seed build requires at least one selected source file")
    identity = _conversion_identity(use_llm, v2, emotion_reuse_from)
    total = {"cases": 0, "turns": 0, "kept": 0}
    client = None
    with SeedCheckpoint(out_path, root, identity, resume=resume) as store:
        if store.resumed:
            store.publish()
        emotion_index = load_emotion_index(emotion_reuse_from) if emotion_reuse_from else None
        done = store.done
        try:
            for source in files:
                relative = source.relative_to(root).as_posix()
                if source.is_symlink() or contained_path(root, relative) != source:
                    raise ValueError(
                        "Seed source must remain inside its source root without symlinks"
                    )
                key = relative[:-5]
                if key in done:
                    continue
                source_hash = file_sha256(source)
                if use_llm and client is None:
                    client = config.qianfan_client()
                rows, stats = convert_case(
                    source, use_llm=use_llm, client=client, v2=v2, emotion_index=emotion_index
                )
                if file_sha256(source) != source_hash:
                    raise ValueError(
                        "Seed source changed during conversion; resume explicitly after reconciliation"
                    )
                store.append(source, source_hash, rows, stats)
                done.add(key)
                total["cases"] += 1
                total["turns"] += stats["turns"]
                total["kept"] += stats["kept"]
            if _conversion_identity(use_llm, v2, emotion_reuse_from) != identity:
                raise ValueError("Seed conversion inputs changed during build; rebuild explicitly")
            store.activate()
            if total["cases"] or not store.resumed:
                store.publish()
            total["skill_vocab_size"] = len(store.state["vocab"])
        finally:
            if client is not None:
                client.close()
    total["keep_rate"] = round(total["kept"] / max(total["turns"], 1), 3)
    return total
