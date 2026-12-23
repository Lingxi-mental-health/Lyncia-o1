"""Render the SFT dataset into Relax SFT format (instruction/output).

instruction = chat template over [system + history], with generation
              prompt — ends with the PRE-FILLED "<think>\n"
output      = assistant target with the leading "<think>" stripped (it is
              already in the instruction), so the two concatenate seamlessly.
              A closing turn's trailing </end> stays inside `output` — the
              trained span — which is exactly what the policy must emit.

Defaults keep the original (v1 / Qwen3.5-9B) behavior; sft-r3 runs:

    python bin/build_sft_relax.py \
        --src artifacts/sft_r3_counselor.train.jsonl \
        --dst artifacts/sft_relax_r3.train.jsonl \
        --tokenizer /workspace/models/Qwen3-Omni-30B-A3B-Thinking
    (same for the eval split)
"""

import argparse
import json
from pathlib import Path

DEFAULT_TOKENIZER = "/workspace/models/Qwen3.5-9B"


def convert(src: Path, dst: Path, tok) -> int:
    n = 0
    with src.open(encoding="utf-8") as f, dst.open("w", encoding="utf-8") as g:
        for line in f:
            row = json.loads(line)
            msgs = row["messages"]
            target = msgs[-1]["content"]
            if not target.startswith("<think>"):
                continue
            ctx = msgs[:-1]
            if not any(m["role"] == "user" for m in ctx):
                # counselor-opens rows: Qwen template needs >=1 user turn;
                # mirror the RL harness session-start convention
                ctx = ctx + [{"role": "user",
                              "content": "(咨询开始,请你先开口。)"}]
            prompt = tok.apply_chat_template(
                ctx, tokenize=False, add_generation_prompt=True)
            # prompt ends with "<think>\n"; drop the tag (+ optional newline)
            out = target[len("<think>"):].lstrip("\n")
            g.write(json.dumps({"instruction": prompt, "output": out},
                               ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=None,
                    help="single input file (with --dst); default: v1 pair")
    ap.add_argument("--dst", type=Path, default=None)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    if tok.chat_template is None:
        # multimodal checkpoints (Qwen3-Omni) keep the template at the
        # PROCESSOR level (chat_template.json), which AutoTokenizer ignores
        tpl = Path(args.tokenizer) / "chat_template.json"
        assert tpl.exists(), f"no chat template on tokenizer or at {tpl}"
        tok.chat_template = json.loads(tpl.read_text(encoding="utf-8"))["chat_template"]

    if args.src or args.dst:
        assert args.src and args.dst, "--src and --dst go together"
        n = convert(args.src, args.dst, tok)
        print(f"{args.src} -> {args.dst}: {n}")
        return 0

    a = convert(Path("artifacts/sft_qwen35_counselor.train.jsonl"),
                Path("artifacts/sft_relax.train.jsonl"), tok)
    b = convert(Path("artifacts/sft_qwen35_counselor.eval.jsonl"),
                Path("artifacts/sft_relax.eval.jsonl"), tok)
    print(f"train={a} eval={b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
