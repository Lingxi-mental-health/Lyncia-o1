"""Fail-closed token budgets for the R16 local judge, including its +512 output reserve."""

from dataclasses import dataclass
from functools import lru_cache
import json
import os


class BudgetExceeded(ValueError):
    pass


@dataclass
class TokenBudget:
    tokenizer: object
    context_limit: int
    output_limit: int = 4096
    transport_reserve: int = 512
    margin: int = 64

    def __post_init__(self):
        if (
            self.context_limit <= 0
            or self.output_limit <= self.transport_reserve
            or self.transport_reserve < 0
            or self.margin < 0
        ):
            raise ValueError("invalid v6 token budget")

    def text_tokens(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def output_tokens(self, identifiers):
        # Compact keyed numeric JSON, plus formatting/EOS space. No explanations.
        text = json.dumps(
            {"items": {key: 0.5 for key in identifiers}}, ensure_ascii=False, separators=(",", ":")
        )
        return max(128, self.text_tokens(text) + 64)

    def check(self, messages, schema, output_tokens):
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if not isinstance(ids, list) or any(type(i) is not int for i in ids):
            raise ValueError("unexpected judge tokenizer output")
        # SGLang receives schema as EBNF, outside the prompt. Reserving its
        # tokenized size as well is conservative and protects alternate transport.
        schema_tokens = self.text_tokens(
            json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        )
        wire_output = output_tokens + self.transport_reserve
        total = len(ids) + schema_tokens + wire_output + self.margin
        if wire_output > self.output_limit or total >= self.context_limit:
            raise BudgetExceeded(
                f"v6 token budget exceeded: input={len(ids)}, schema={schema_tokens}, "
                f"wire_output={wire_output}/{self.output_limit}, total={total}/{self.context_limit}"
            )
        return dict(
            input_tokens=len(ids),
            schema_tokens=schema_tokens,
            output_tokens=output_tokens,
            transport_reserve=self.transport_reserve,
            wire_max_tokens=wire_output,
            margin=self.margin,
            total_reserved_tokens=total,
            context_limit=self.context_limit,
        )


@lru_cache(maxsize=4)
def _load(tokenizer_path, context_limit, output_limit, endpoints):
    from transformers import AutoTokenizer
    import httpx

    if not endpoints:
        raise ValueError("v6 token budgeting requires the R16 local judge endpoints")
    # Match the running servers rather than guessing from the model's advertised
    # maximum context. Every round-robin endpoint must provide its effective cap.
    with httpx.Client(trust_env=False, timeout=15) as client:
        for base in endpoints:
            root = base.rstrip("/").removesuffix("/v1")
            response = client.get(root + "/get_model_info")
            response.raise_for_status()
            info = response.json()
            limit = info.get("context_length")
            if type(limit) is not int or limit <= 0:
                raise ValueError("judge must expose effective context_length in /get_model_info")
            served_tokenizer = info.get("tokenizer_path") or info.get("model_path")
            if not served_tokenizer or os.path.realpath(served_tokenizer) != os.path.realpath(
                tokenizer_path
            ):
                raise ValueError("judge tokenizer path does not match the running server")
            context_limit = min(context_limit, limit)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=False
    )
    if not tokenizer.chat_template:
        raise ValueError("judge tokenizer has no chat template")
    return TokenBudget(tokenizer, context_limit, output_limit)


def configured_budget():
    backend = os.environ.get("HARNESS_V6_BACKEND", "local")
    if backend == "qianfan":
        return CloudBudget(
            int(os.environ.get("HARNESS_V6_CONTEXT_TOKENS", "262144")),
            int(os.environ.get("HARNESS_V6_MAX_OUTPUT_TOKENS", "4096")),
        )
    if backend != "local":
        raise ValueError("unknown v6 backend")
    from harness_rl.config import JUDGE_ENDPOINTS

    return _load(
        os.environ["HARNESS_V6_JUDGE_TOKENIZER"],
        int(os.environ["HARNESS_V6_CONTEXT_TOKENS"]),
        int(os.environ.get("HARNESS_V6_MAX_OUTPUT_TOKENS", "4096")),
        tuple(JUDGE_ENDPOINTS),
    )


@dataclass
class CloudBudget:
    """UTF-8 byte upper bound, not a Qwen tokenizer estimate for DeepSeek.

    Includes schema/framing and maximum output; 262144 is our conservative
    application cap, not a claim about the provider's advertised context.
    """

    context_limit: int = 262144
    output_limit: int = 4096

    def __post_init__(self):
        if not 1 <= self.context_limit <= 262144 or not 1 <= self.output_limit <= 4096:
            raise ValueError("cloud application caps must be <=262144 context and <=4096 output")

    def output_tokens(self, identifiers):
        content = json.dumps({"items": dict.fromkeys(identifiers, 0.5)}, ensure_ascii=False)
        return max(128, len(content.encode("utf-8")) + 128)

    def check(self, messages, schema, output_tokens):
        from harness_rl.util.v6_quota import reservation_tokens

        form = {
            "type": "json_schema",
            "json_schema": {"name": "r16_judgment", "strict": True, "schema": schema},
        }
        total = reservation_tokens(messages, output_tokens, form)
        if output_tokens > self.output_limit or total >= self.context_limit:
            raise BudgetExceeded(
                f"v6 cloud token budget exceeded: reserved={total}/{self.context_limit}, output={output_tokens}/{self.output_limit}"
            )
        return dict(
            input_tokens=total - output_tokens,
            schema_tokens=0,
            output_tokens=output_tokens,
            transport_reserve=0,
            wire_max_tokens=output_tokens,
            margin=0,
            total_reserved_tokens=total,
            context_limit=self.context_limit,
            counting="utf8_upper_bound_including_schema_and_framing",
        )
