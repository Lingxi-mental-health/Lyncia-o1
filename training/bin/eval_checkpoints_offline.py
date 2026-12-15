#!/usr/bin/env python3
"""离线逐-checkpoint val 推理(不用 Relax 训练期 predict / 不碰 SGLang)。

对一个 HF 格式 checkpoint(--save-hf 产出),用 transformers 对 VAL_DATA 全量
贪心生成 assistant 回复,写 predictions jsonl(prompt/reference/completion)。

torchrun 数据并行:每个 rank 一张卡加载一份完整模型(Qwen3-Omni-30B-A3B bf16
≈60GB,80G A800 放得下),按 rank 跨步分片 val;各 rank 写独立 part 文件
`<out>.part<rank>`,由调用方(训练脚本)用 cat 归并。

渲染与 Relax predict 一致:丢弃末条 assistant 作 prompt,`<audio>` 占位符转
成 audio content 元素,processor(text, audio=[...]) 展开占位符,generate 贪心。

用法(单机 8 卡):
  torchrun --nproc_per_node=8 bin/eval_checkpoints_offline.py \
      --ckpt <hf_ckpt_dir> --val val.jsonl --processor <HF_CKPT带tokenizer.json> \
      --out .../predictions_step_N.jsonl --max-new-tokens 4096
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch


def split_prompt_and_reference(messages: list[dict]) -> tuple[list[dict], str]:
    """丢弃最后一条 assistant(生成目标),返回 (prompt 消息, reference 文本)。
    与 Relax engine/sft/predict/loop.py::split_prompt_and_reference 同义。"""
    last_a = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
    if last_a < 0:
        return list(messages), ""
    return messages[:last_a], messages[last_a]["content"]


def to_multimodal(msg: dict) -> dict:
    """把 content 字符串里的 `<audio>` 占位符切成 audio content 元素;
    无占位符则原样保留字符串。"""
    content = msg["content"]
    if "<audio>" not in content:
        return {"role": msg["role"], "content": content}
    segs = content.split("<audio>")
    parts: list[dict] = []
    for i, s in enumerate(segs):
        if s:
            parts.append({"type": "text", "text": s})
        if i < len(segs) - 1:
            parts.append({"type": "audio", "audio": "x"})  # 占位;实际波形经 audio= 传入
    return {"role": msg["role"], "content": parts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="HF 格式 checkpoint 目录(权重)")
    ap.add_argument("--val", required=True, help="val jsonl(messages + audios)")
    ap.add_argument("--processor", required=True,
                    help="processor/tokenizer 来源(含 tokenizer.json 的 HF_CKPT)")
    ap.add_argument("--out", required=True, help="输出 jsonl;各 rank 实际写 <out>.part<rank>")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--sr", type=int, default=16000, help="音频重采样率")
    ap.add_argument("--prefill-think", action=argparse.BooleanOptionalAction, default=True,
                    help="prompt 末尾预置 '<think>\\n'。训练时 Relax 把开标签排除在 loss 外"
                         "(视作骨架、假定推理侧提供),SFT 后模型自己吐不出开标签,必须预置"
                         "才能回到训练分布;completion 落盘时会把前缀补回。--no-prefill-think 复现旧行为。")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dev = f"cuda:{local_rank}"

    import librosa
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.processor, trust_remote_code=True)

    # 模型类:优先 Qwen3-Omni 专用 ForConditionalGeneration;拿不到退回 AutoModelForCausalLM。
    model_cls = None
    for name in ("Qwen3OmniMoeForConditionalGeneration",
                 "Qwen3OmniMoeThinkerForConditionalGeneration"):
        try:
            import transformers
            model_cls = getattr(transformers, name)
            break
        except AttributeError:
            continue
    if model_cls is None:
        from transformers import AutoModelForCausalLM as model_cls  # noqa: N813

    model = model_cls.from_pretrained(
        args.ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(dev).eval()

    rows = [json.loads(l) for l in open(args.val, encoding="utf-8")]
    # 保留原始行号:part 文件 cat 归并后行序打乱,val 行内又无 case_id
    # (在 meta 侧车里,按行序对齐),row_idx 是打分时连回标签的唯一键
    mine = list(enumerate(rows))[rank::world]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.parent / f"{out_path.name}.part{rank}"

    n_done = n_fail = 0
    with part_path.open("w", encoding="utf-8") as f:
        for row_idx, r in mine:
            prompt_msgs, reference = split_prompt_and_reference(r["messages"])
            text = None
            try:
                text = processor.apply_chat_template(
                    [to_multimodal(m) for m in prompt_msgs],
                    tokenize=False, add_generation_prompt=True,
                )
                if args.prefill_think:
                    text += "<think>\n"
                kw = {"text": text, "return_tensors": "pt"}
                if r.get("audios"):
                    kw["audio"] = [librosa.load(p, sr=args.sr)[0] for p in r["audios"]]
                # processor 输出的音频特征是 fp32,模型是 bf16——浮点张量须
                # 转 bf16(否则音频编码器卷积 dtype 不匹配),整型(input_ids 等)只搬设备
                inputs = {
                    k: (v.to(dev, torch.bfloat16) if torch.is_floating_point(v) else v.to(dev))
                    if isinstance(v, torch.Tensor) else v
                    for k, v in processor(**kw).items()
                }
                gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False,
                                  pad_token_id=processor.tokenizer.eos_token_id)
                try:
                    # Omni 包装类的 generate 里 thinker_max_new_tokens(默认 1024)
                    # 先占住 thinker_kwargs["max_new_tokens"],普通 max_new_tokens
                    # 在 shared_kwargs 合并时因 key 已存在被丢弃——必须用前缀参数传
                    out_ids = model.generate(**inputs, **gen_kwargs, return_audio=False,
                                             thinker_max_new_tokens=args.max_new_tokens)
                except TypeError:
                    out_ids = model.generate(**inputs, **gen_kwargs)
                new_ids = out_ids[0][inputs["input_ids"].shape[1]:]
                completion = processor.tokenizer.decode(new_ids, skip_special_tokens=False)
                if args.prefill_think:
                    completion = "<think>\n" + completion
                n_done += 1
            except Exception as e:  # 单条失败不拖垮整卡
                completion = ""
                reference = reference if isinstance(reference, str) else ""
                n_fail += 1
                print(f"[rank{rank}] row {row_idx} failed: {type(e).__name__}: {e}",
                      flush=True)
            f.write(json.dumps({
                "row_idx": row_idx,
                "case_id": r.get("case_id"),
                "subblock": r.get("subblock"),
                "block": r.get("block"),
                "source": r.get("source"),
                "prompt": text,
                "reference": reference,
                "completion": completion,
            }, ensure_ascii=False) + "\n")

    print(f"[rank{rank}] done={n_done} fail={n_fail} -> {part_path}", flush=True)


if __name__ == "__main__":
    main()
