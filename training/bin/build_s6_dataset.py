"""Build and fully verify S6 using the actual S4 Relax renderer (CPU only)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness_rl.data.s6 import clip_rounds, split_cases

S4 = Path(
    "/workspace/Counsel-o1/training/exp/2026-09-13_sft-qwen3omni-30b-r16-crisis-16k"
)
SYN = Path("/workspace/Counsel-o1/sft_syn_v2/outputs")
SOURCES = {
    "old_train": (
        S4 / "data/train.jsonl",
        "176c2eaf23a02680c7527f73c6fef4477b1e2d9609fc1644abde211d57f6153a",
    ),
    "old_eval": (
        S4 / "data/eval.jsonl",
        "736ce5eb93b9e7dc62bdadddbdc702a28ff7a1b4971456adae604798ebc26857",
    ),
    "mom": (
        SYN / "gpt55_v2pro_mom35_10s_20261106/exports/sft_full_trajectories.jsonl",
        "23149e9e8c6f71ddbff6fb8875ef74861179712d8062458796bc93651c5d25fe",
    ),
    "cps": (
        SYN / "gpt55_v2pro_cps35_10s_20261110/exports/sft_full_trajectories.jsonl",
        "a522268b222c83b190b66f87163a06e7d118b3eb4a5409d88c07b273d9e95c5c",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def init_renderer(relax: str, model: str) -> None:
    global TOKENIZER, CANONICAL_MESSAGE, CANONICAL_SAMPLE, RENDER, MASK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, relax)
    import torch
    from relax.utils.data.processing_utils import load_tokenizer
    from relax.engine.sft.dataset import CanonicalMessage, CanonicalSample
    from relax.engine.sft.dataset.chat_template import render_to_text, render_with_loss_mask

    torch.set_num_threads(1)
    TOKENIZER = load_tokenizer(model, trust_remote_code=True, local_files_only=True)
    CANONICAL_MESSAGE, CANONICAL_SAMPLE = CanonicalMessage, CanonicalSample
    RENDER, MASK = render_to_text, render_with_loss_mask


def canonical(messages: list[dict[str, Any]]) -> Any:
    return CANONICAL_SAMPLE(
        messages=[
            CANONICAL_MESSAGE(role=m["role"], content=m["content"], learn=m.get("learn", False))
            for m in messages
        ],
        metadata={"source_dataset": "s6", "row_index": 0},
    )


def count_tokens(messages: list[dict[str, Any]]) -> int:
    return len(
        TOKENIZER(RENDER(canonical(messages), tokenizer=TOKENIZER), add_special_tokens=False)[
            "input_ids"
        ]
    )


def transform(
    item: tuple[str, str, int, dict[str, Any]],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    source, split, index, row = item
    identity = dict(
        source=source,
        split=split,
        source_row=index,
        case=row["meta"]["case"],
        therapy=row["meta"]["therapy"],
        session_number=row["meta"].get("session_number"),
    )
    try:
        original = row["messages"]
        messages, removed, before, after = clip_rounds(original, count_tokens)
        if messages[0] != original[0] or messages[-2:] != original[-2:]:
            raise ValueError("system or target context changed")
        sample = canonical(messages)
        rendered = RENDER(sample, tokenizer=TOKENIZER)
        ids, mask = MASK(sample, tokenizer=TOKENIZER)
        encoded = TOKENIZER(rendered, add_special_tokens=False, return_offsets_mapping=True)
        if ids.tolist() != encoded["input_ids"] or len(ids) != after or after > 16384:
            raise ValueError("token identity/length mismatch")
        header = "<|im_start|>assistant\n"
        target_start = rendered.rfind(header) + len(header)
        target_end = rendered.index("<|im_end|>", target_start)
        body = rendered[target_start:target_end]
        # Match the pinned Qwen template's explicit newline normalization.
        target = messages[-1]["content"]
        if target.count("<think>") != 1 or target.count("</think>") != 1:
            raise ValueError("expected exactly one target think block")
        reasoning, spoken = target.split("</think>")
        reasoning = reasoning.rstrip("\n").split("<think>")[-1].lstrip("\n")
        expected_body = "<think>\n" + reasoning.strip("\n") + "\n</think>\n\n" + spoken.lstrip("\n")
        if body != expected_body:
            raise ValueError("rendered target changed")
        if messages[0]["content"].strip() not in rendered[:target_start]:
            raise ValueError("rendered system changed")
        mask_start = target_start + (len("<think>\n") if body.startswith("<think>\n") else 0)
        for value, (start, end) in zip(mask.tolist(), encoded["offset_mapping"], strict=True):
            if end > start and end <= mask_start and value != 0:
                raise ValueError("context/opening token supervised")
            if end > start and start < target_end and end > mask_start and value != 1:
                raise ValueError("target token unsupervised")
        if not int(mask.sum()):
            raise ValueError("empty target loss mask")
        row["messages"] = messages
        audit = dict(
            identity,
            removed_rounds=removed,
            original_tokens=before,
            tokens=after,
            supervised_tokens=int(mask.sum()),
        )
        row["meta"]["s6"] = audit
        return split, row, audit
    except (ValueError, RuntimeError, KeyError) as exc:
        return split, None, dict(identity, error=str(exc))


def records(splits: dict[str, Any]):
    for source in ("old_train", "old_eval"):
        with SOURCES[source][0].open() as stream:
            for index, line in enumerate(stream, 1):
                yield source, source.removeprefix("old_"), index, json.loads(line)
    for source in ("mom", "cps"):
        with SOURCES[source][0].open() as stream:
            cases = [json.loads(line) for line in stream]
        for case in sorted(cases, key=lambda row: row["case"]):
            case_id = case["case"]
            split = "eval" if case_id in splits[source]["eval"] else "train"
            sessions = case["sessions"]
            if len(sessions) != 10 or len({s["session_number"] for s in sessions}) != 10:
                raise ValueError(f"{case_id}: expected ten unique sessions")
            for session in sessions:
                indices = [turn["msg_index"] for turn in session["turns"]]
                assistants = [
                    i for i, m in enumerate(session["messages"]) if m["role"] == "assistant"
                ]
                if indices != assistants:
                    raise ValueError(f"{case_id}: turn indices do not match assistant targets")
                for turn in session["turns"]:
                    target = turn["msg_index"]
                    messages = deepcopy(session["messages"][: target + 1])
                    for index, message in enumerate(messages):
                        message["learn"] = index == target
                    meta = {
                        **case["meta"],
                        **session["meta"],
                        **turn,
                        "case": case_id,
                        "session_number": session["session_number"],
                    }
                    yield source, split, target, {"messages": messages, "meta": meta}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relax", default=str(S4 / "code/Relax"))
    parser.add_argument(
        "--model", default="/workspace/models/Qwen3-Omni-30B-A3B-Thinking"
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to("/workspace"):
        raise ValueError("outputs must be under /workspace")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "status": "building",
        "sources": {},
        "seed": 42,
        "limit": 16384,
        "template_overrides": {},
    }
    splits = {}
    for name, (path, expected) in SOURCES.items():
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"{name}: input hash mismatch")
        manifest["sources"][name] = {"path": str(path), "sha256": actual}
        if name in ("mom", "cps"):
            with path.open() as stream:
                splits[name] = split_cases([json.loads(line)["case"] for line in stream])
    write_json(args.output / "case_splits.json", splits)
    manifest["splits"] = splits
    manifest["renderer_sha256"] = sha256(
        Path(args.relax) / "relax/engine/sft/dataset/chat_template.py"
    )
    manifest["tokenizer_files"] = {
        p.name: sha256(p)
        for p in Path(args.model).glob("*")
        if p.is_file() and ("token" in p.name or "template" in p.name)
    }
    counts, case_sets, stats = {"train": 0, "eval": 0}, {"train": set(), "eval": set()}, {}
    failures = []
    try:
        with (
            (args.output / "train.jsonl").open("x") as train,
            (args.output / "eval.jsonl").open("x") as evaluation,
            (args.output / "audit.jsonl").open("x") as audit_stream,
        ):
            outputs = {"train": train, "eval": evaluation}
            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=init_renderer,
                initargs=(args.relax, args.model),
            ) as executor:
                for split, row, audit in executor.map(transform, records(splits), chunksize=16):
                    if row is None:
                        failures.append(audit)
                        write_json(args.output / "invalid_rows.json", failures)
                        print(json.dumps(audit), flush=True)
                        continue
                    outputs[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                    audit_stream.write(json.dumps(audit, ensure_ascii=False) + "\n")
                    counts[split] += 1
                    case_sets[split].add((audit["therapy"], audit["case"]))
                    key = f"{audit['source']}/{split}"
                    stat = stats.setdefault(
                        key, dict(rows=0, clipped=0, max_before=0, max_after=0, removed_rounds=0)
                    )
                    stat["rows"] += 1
                    stat["clipped"] += audit["removed_rounds"] > 0
                    stat["removed_rounds"] += audit["removed_rounds"]
                    stat["max_before"] = max(stat["max_before"], audit["original_tokens"])
                    stat["max_after"] = max(stat["max_after"], audit["tokens"])
                    if sum(counts.values()) % 1000 == 0:
                        print(json.dumps({"verified_rows": counts, "stats": stats}), flush=True)
        if failures:
            raise ValueError(
                f"{len(failures)} invalid samples; no training manifest published; see invalid_rows.json"
            )
        if case_sets["train"] & case_sets["eval"]:
            raise ValueError("case leakage across combined train/eval")
        if counts["train"] + counts["eval"] != 65296 + 7367 + 8783 + 9316:
            raise ValueError("total count mismatch")
        for source, expected in [
            ("old_train", 65296),
            ("old_eval", 7367),
            ("mom", 8783),
            ("cps", 9316),
        ]:
            if sum(v["rows"] for k, v in stats.items() if k.startswith(source + "/")) != expected:
                raise ValueError(f"{source}: target count mismatch")
        manifest.update(
            status="passed",
            counts=counts,
            stats=stats,
            cases={s: sorted(v) for s, v in case_sets.items()},
            all_rows_loss_mask_verified=True,
            expected_steps=(counts["train"] // 480) * 2,
        )
        manifest["outputs"] = {
            name: sha256(args.output / name)
            for name in ("train.jsonl", "eval.jsonl", "audit.jsonl", "case_splits.json")
        }
        write_json(args.output / "manifest.json", manifest)
        print(json.dumps(manifest, ensure_ascii=False), flush=True)
    except BaseException as exc:
        write_json(
            args.output / "failure.json",
            dict(status="failed", error=str(exc), counts=counts, stats=stats),
        )
        raise


if __name__ == "__main__":
    main()
