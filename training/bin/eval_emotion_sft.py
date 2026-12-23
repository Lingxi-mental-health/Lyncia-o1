#!/usr/bin/env python3
"""Evaluate a base or HF-PEFT emotion model on the held-out gold JSONL.

The input is the chat JSONL produced by ``bin/build_emotion_sft.py``.  Only the
system and user messages are sent to the model; the assistant message is kept as
the reference.  Predictions are appended to JSONL so an interrupted run can be
resumed safely.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


LABELS = {
    "恐惧", "愤怒", "焦虑", "羞耻", "内疚", "悲伤", "抑郁", "无望",
    "孤独", "困惑", "麻木", "无情绪表达", "平静", "积极",
}


def extract_json(text: str) -> dict | None:
    """Extract the first complete JSON object from a model response."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    decoder = json.JSONDecoder()
    for pos, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[pos:])
        except json.JSONDecodeError:
            continue
        return obj if isinstance(obj, dict) else None
    return None


def postprocess_prediction(obj: dict | None) -> dict | None:
    """Apply deterministic deployment rules without rewriting model reasoning.

    Keep the raw model response separately at the call site so the correction is
    auditable.  Malformed objects are left for schema validation to reject.
    """
    if not isinstance(obj, dict) or not isinstance(obj.get("emotions"), list):
        return obj

    result = dict(obj)
    emotions = [dict(item) if isinstance(item, dict) else item
                for item in obj["emotions"]]
    numb = [item for item in emotions
            if isinstance(item, dict) and item.get("label") == "麻木"]
    if numb:
        # 麻木表示感受能力关闭，按 taxonomy 是独占标签。
        emotions = numb[:1]
    elif all(isinstance(item, dict)
             and isinstance(item.get("intensity"), int) for item in emotions):
        # Python 的排序稳定；强度相同的标签保持模型原有顺序。
        emotions.sort(key=lambda item: item["intensity"], reverse=True)
    result["emotions"] = emotions
    return result


def normalized_emotions(obj: dict | None) -> list[tuple[str, int]] | None:
    if not isinstance(obj, dict) or not isinstance(obj.get("reason"), str):
        return None
    emotions = obj.get("emotions")
    if not isinstance(emotions, list) or not 1 <= len(emotions) <= 3:
        return None
    out: list[tuple[str, int]] = []
    for item in emotions:
        if not isinstance(item, dict) or item.get("label") not in LABELS:
            return None
        intensity = item.get("intensity")
        if not isinstance(intensity, int) or not 1 <= intensity <= 5:
            return None
        out.append((item["label"], intensity))
    if any(out[i][1] < out[i + 1][1] for i in range(len(out) - 1)):
        return None
    names = [x[0] for x in out]
    if len(set(names)) != len(names):
        return None
    if ("无情绪表达" in names or "麻木" in names) and len(names) != 1:
        return None
    if names == ["无情绪表达"] and out[0][1] != 1:
        return None
    return out


def compute_metrics(records: list[dict]) -> dict:
    tp = fp = fn = 0
    valid = primary_ok = exact = 0
    intensity_errors: list[int] = []
    by_label: dict[str, Counter] = {label: Counter(tp=0, fp=0, fn=0) for label in LABELS}
    for rec in records:
        if not isinstance(rec.get("reference"), dict):
            raise ValueError("compute_metrics requires reference labels")
        gold = [(e["label"], int(e["intensity"])) for e in rec["reference"]["emotions"]]
        pred = normalized_emotions(rec.get("parsed"))
        if pred is None:
            pred = []
        else:
            valid += 1
        gs, ps = {x[0] for x in gold}, {x[0] for x in pred}
        primary_ok += bool(pred and pred[0][0] == gold[0][0])
        exact += ps == gs
        tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
        gm, pm = dict(gold), dict(pred)
        intensity_errors.extend(abs(gm[k] - pm[k]) for k in gs & ps)
        for label in LABELS:
            by_label[label]["tp"] += label in gs and label in ps
            by_label[label]["fp"] += label not in gs and label in ps
            by_label[label]["fn"] += label in gs and label not in ps

    n = len(records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    macro_f1 = []
    per_label = {}
    for label in sorted(LABELS):
        c = by_label[label]
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        macro_f1.append(f)
        per_label[label] = {"precision": p, "recall": r, "f1": f,
                            "support": c["tp"] + c["fn"]}
    return {
        "n": n,
        "json_schema_valid_rate": valid / n if n else 0.0,
        "primary_accuracy": primary_ok / n if n else 0.0,
        "set_exact_match": exact / n if n else 0.0,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "macro_f1": sum(macro_f1) / len(macro_f1),
        "matched_intensity_mae": (sum(intensity_errors) / len(intensity_errors)
                                  if intensity_errors else math.nan),
        "per_label": per_label,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--predict-only", action="store_true",
                    help="label system+user JSONL without reference answers or metrics")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        ap.error("require num-shards >= 1 and 0 <= shard-index < num-shards")
    rows = rows[args.shard_index::args.num_shards]
    if args.limit:
        rows = rows[:args.limit]
    done: dict[tuple[str, str], dict] = {}
    if args.output.exists():
        for line in args.output.open():
            rec = json.loads(line)
            done[(rec["meta"]["dialog_id"], rec["meta"]["turn_id"])] = rec

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if args.adapter:
        from peft import PeftConfig, get_peft_model
        from peft.utils.save_and_load import set_peft_model_state_dict
        from safetensors.torch import load_file

        # PEFT 0.20 probes torchao for every linear layer. The shared training
        # environment has torchao 0.9, but this bf16 model does not use torchao
        # tensors. Disable only that unused optional dispatcher.
        try:
            from peft.tuners.lora import torchao as peft_torchao

            peft_torchao.is_torchao_available = lambda: False
        except ImportError:
            pass

        config = PeftConfig.from_pretrained(args.adapter)
        model = get_peft_model(model, config)
        raw_state = load_file(str(Path(args.adapter) / "adapter_model.safetensors"))
        state = {
            key.replace("model.language_model.", "base_model.model.model.", 1): value
            for key, value in raw_state.items()
        }
        load_result = set_peft_model_state_dict(model, state)
        missing_lora = [key for key in load_result.missing_keys if "lora_" in key]
        unexpected_lora = [
            key for key in load_result.unexpected_keys
            if "lora_" in key and ".visual." not in key
        ]
        if missing_lora or unexpected_lora:
            raise RuntimeError(
                f"LoRA state mismatch: missing={missing_lora[:5]} "
                f"unexpected={unexpected_lora[:5]}"
            )
    model.eval()

    pending = [row for row in rows if (row["meta"]["dialog_id"], row["meta"]["turn_id"]) not in done]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as out, torch.inference_mode():
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            prompts = [tokenizer.apply_chat_template(
                row["messages"][:2], tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            ) for row in batch]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True)
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            suffix = generated[:, encoded["input_ids"].shape[1]:]
            texts = tokenizer.batch_decode(suffix, skip_special_tokens=True)
            for row, text in zip(batch, texts):
                parsed_raw = extract_json(text)
                reference = None
                if len(row["messages"]) > 2:
                    reference = json.loads(row["messages"][2]["content"])
                rec = {
                    "meta": row["meta"],
                    "reference": reference,
                    "response": text,
                    "parsed_raw": parsed_raw,
                    "parsed": postprocess_prediction(parsed_raw),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                done[(row["meta"]["dialog_id"], row["meta"]["turn_id"])] = rec
            if args.predict_only:
                print(f"{len(done)}/{len(rows)} labeled", flush=True)
            else:
                current = compute_metrics(list(done.values()))
                print(f"{len(done)}/{len(rows)} primary={current['primary_accuracy']:.3f} "
                      f"micro_f1={current['micro_f1']:.3f} valid={current['json_schema_valid_rate']:.3f}",
                      flush=True)

    if args.predict_only:
        return 0
    metrics = compute_metrics(list(done.values()))
    metrics.update({"model": args.model, "adapter": args.adapter})
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"metrics -> {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
