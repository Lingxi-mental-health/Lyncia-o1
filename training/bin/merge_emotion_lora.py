#!/usr/bin/env python3
"""Merge the validated emotion-SFT PEFT adapter into a standalone HF model.

SGLang 0.5.10 exposes dynamic LoRA flags, but its LoRA manager crashes on the
Qwen3.5 multimodal config (``Qwen3_5Config.vocab_size``).  The adapter must
therefore be merged offline.  The destination must not exist, preventing
accidental overwrite of a model that may already be serving training traffic.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    if args.output.exists():
        ap.error(f"output already exists (refusing to overwrite): {args.output}")
    if not Path(args.base).is_dir():
        ap.error(f"base model does not exist: {args.base}")
    if not Path(args.adapter).is_dir():
        ap.error(f"adapter does not exist: {args.adapter}")

    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
    )

    # The shared runtime has peft 0.20 + torchao 0.9.  This bf16 model does not
    # contain torchao tensors, but PEFT probes the incompatible optional
    # dispatcher for every linear layer unless it is disabled explicitly.
    try:
        from peft.tuners.lora import torchao as peft_torchao

        peft_torchao.is_torchao_available = lambda: False
    except ImportError:
        pass

    # The adapter was trained against the language submodel.  Merge it there
    # first so PEFT's module names match exactly, then transplant the merged
    # language model and lm_head into the original multimodal wrapper.  Applying
    # PEFT directly to the wrapper silently reports missing adapter keys;
    # saving only AutoModelForCausalLM produces an architecture SGLang rejects.
    text_base = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(text_base, args.adapter)
    merged_text = peft_model.merge_and_unload(safe_merge=True)

    full = AutoModelForImageTextToText.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if not hasattr(full, "model") or not hasattr(full.model, "language_model"):
        raise RuntimeError("unexpected Qwen3.5 wrapper: model.language_model missing")
    if not hasattr(merged_text, "model") or not hasattr(merged_text, "lm_head"):
        raise RuntimeError("unexpected Qwen3.5 text model structure")
    full.model.language_model = merged_text.model
    full.lm_head = merged_text.lm_head

    args.output.mkdir(parents=True)
    full.save_pretrained(args.output, safe_serialization=True,
                         max_shard_size="5GB")
    processor = AutoProcessor.from_pretrained(args.base,
                                               trust_remote_code=True)
    processor.save_pretrained(args.output)
    print(f"merged model -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
