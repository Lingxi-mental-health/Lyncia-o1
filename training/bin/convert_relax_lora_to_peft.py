#!/usr/bin/env python3
"""Convert a legacy Relax LoRA export into a standard HF-PEFT directory."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def normalize_state(state: dict, target_modules: list[str]) -> dict:
    targets = set(target_modules)
    normalized = {}
    for key, tensor in state.items():
        if ".lora_A." not in key and ".lora_B." not in key:
            continue
        module_name = key.rsplit(".lora_", 1)[0].rsplit(".", 1)[-1]
        if module_name not in targets:
            continue
        if key.startswith("base_model."):
            new_key = key
        elif key.startswith("model.language_model."):
            new_key = "base_model.model.model." + key.removeprefix("model.language_model.")
        else:
            new_key = "base_model.model." + key
        if new_key in normalized:
            raise ValueError(f"duplicate key after normalization: {new_key}")
        normalized[new_key] = tensor.contiguous()
    if not normalized:
        raise ValueError("no LoRA tensors matched adapter_config.target_modules")
    return normalized


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    if args.destination.exists():
        raise SystemExit(f"destination already exists: {args.destination}")
    config = json.loads((args.source / "adapter_config.json").read_text())
    source_state = load_file(str(args.source / "adapter_model.safetensors"))
    state = normalize_state(source_state, config["target_modules"])

    args.destination.mkdir(parents=True)
    shutil.copy2(args.source / "adapter_config.json", args.destination / "adapter_config.json")
    metadata = args.source / "relax_lora_meta.json"
    if metadata.exists():
        shutil.copy2(metadata, args.destination / metadata.name)
    save_file(state, str(args.destination / "adapter_model.safetensors"))
    print(json.dumps({
        "source_tensors": len(source_state),
        "peft_tensors": len(state),
        "dropped_tensors": len(source_state) - len(state),
        "destination": str(args.destination),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
