#!/usr/bin/env python3
"""Load a PEFT adapter through the public API and verify its LoRA-B weights."""

import argparse

import torch
from transformers import AutoModelForCausalLM


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args()

    # The shared environment has an old optional torchao package. The bf16 model
    # does not use torchao tensors, so disable only PEFT's unused dispatcher.
    from peft.tuners.lora import torchao as peft_torchao

    peft_torchao.is_torchao_available = lambda: False
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    state = model.state_dict()
    keys = [key for key in state if ".lora_B.default.weight" in key]
    nonzero_sum = sum(state[key].float().abs().sum().item() for key in keys)
    if not keys or nonzero_sum == 0:
        raise RuntimeError(f"adapter did not load non-zero LoRA-B weights: {len(keys)=}")
    print(f"LOADED lora_B_tensors={len(keys)} abs_sum={nonzero_sum:.6f} adapter={args.adapter}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
