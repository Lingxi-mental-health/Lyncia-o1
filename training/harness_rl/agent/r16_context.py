"""Check the actual Omni chat context; never silently truncate course history."""

from functools import lru_cache
from copy import deepcopy
import json
import os
from pathlib import Path
from harness_rl.reward.r16_judge import ScoringInfrastructureError


class ContextBudgetError(ScoringInfrastructureError):
    pass


class SessionContextExhausted(Exception):
    """A planned session window ended; score its real turns as a truncation."""


CONTEXT_CLOSING_NOTICE = (
    "【会谈环境提示，非来访者发言】本场可用上下文即将用完，请开始收尾："
    "围绕已讨论内容做简要总结，询问反馈并确认适当的后续安排，不开启新议题。"
    "完成真实收尾后按格式协议输出</end>；不要编造来访者的同意或把本提示当作危机信号。"
)


class SessionContextBudget:
    """Share remaining lineage capacity while reserving future observations.

    Only observations are appended. Generated messages are never rewritten,
    and hitting the cap never fabricates a counselor closing response.
    """

    def __init__(
        self,
        count_tokens,
        *,
        sessions_remaining,
        boundary_reserve,
        max_new_tokens,
        patient_max_tokens,
        context_limit,
    ):
        self.count_tokens = count_tokens
        self.sessions_remaining = sessions_remaining
        self.boundary_reserve = boundary_reserve
        self.max_new_tokens = max_new_tokens
        self.warning_tokens = 3 * (max_new_tokens + patient_max_tokens + 32)
        self.limit = context_limit - 1
        self.cap = None
        self.audit = {"warning_sent": False, "exhausted": False}

    def before_policy(self, messages):
        size = self.count_tokens(messages)
        if self.cap is None:
            available = self.limit - size - (self.sessions_remaining - 1) * self.boundary_reserve
            self.cap = size + available // self.sessions_remaining
            self.audit.update(
                input_start=size,
                token_cap=self.cap,
                sessions_remaining=self.sessions_remaining,
                boundary_reserve=self.boundary_reserve,
            )
            if size + self.max_new_tokens > self.cap:
                # No actual turn exists to score: oversized initial state is
                # still an infrastructure failure, never a valid empty session.
                raise ContextBudgetError("insufficient context for all course sessions")
        if size + self.max_new_tokens > self.cap:
            self.audit.update(exhausted=True, input_at_cap=size)
            raise SessionContextExhausted()
        if not self.audit["warning_sent"] and self.cap - size <= self.warning_tokens:
            messages.append({"role": "user", "content": CONTEXT_CLOSING_NOTICE})
            warned_size = self.count_tokens(messages)
            if warned_size + self.max_new_tokens > self.cap:
                # The notice has not been sent, so removing it changes no
                # committed history. Leave room for a complete policy action.
                messages.pop()
            else:
                self.audit.update(warning_sent=True, input_at_warning=warned_size)


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer

    configured = os.environ.get("HARNESS_TOKENIZER_PATH")
    if not configured:
        raise ValueError("HARNESS_TOKENIZER_PATH must be configured")
    root = Path(configured)
    obj = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True, local_files_only=True)
    if not obj.chat_template:
        obj.chat_template = json.loads((root / "chat_template.json").read_text())["chat_template"]
    return obj


def token_length(encoded):
    if hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("expected one conversation")
        encoded = encoded[0]
    if not isinstance(encoded, list) or not all(isinstance(x, int) for x in encoded):
        raise ValueError("unexpected tokenizer output")
    return len(encoded)


def check_context(messages, max_new_tokens, *, input_tokens=None):
    size = (
        token_length(
            tokenizer().apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        )
        if input_tokens is None
        else input_tokens
    )
    limit = int(os.environ.get("HARNESS_CONTEXT_LIMIT", "65536"))
    # SGLang requires prompt + generation to be strictly below context_length.
    if size + max_new_tokens >= limit:
        raise ContextBudgetError(
            f"context_budget_exceeded: input={size}, generation={max_new_tokens}, limit={limit}"
        )
    return size


class PolicyContext:
    """Count the append-only Relax lineage, including preserved reasoning tokens.

    Re-templating a whole conversation can discard past reasoning. Anchor on
    the server's actual usage instead, then encode only the new observation
    using SGLangMessageCompiler._build_observation_prompt_sync's contract.
    This counter never edits messages or the generated assistant response.
    """

    def __init__(self, chat_template_kwargs=None):
        self.template_kwargs = chat_template_kwargs or {}
        self.messages = []
        self.total_tokens = 0

    def input_tokens(self, messages):
        tok = tokenizer()
        if not self.messages:
            return token_length(
                tok.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, **self.template_kwargs
                )
            )
        if messages[: len(self.messages)] != self.messages:
            raise ValueError("policy history diverged from the committed Relax lineage")
        delta = messages[len(self.messages) :]
        if not delta:
            return self.total_tokens
        dummy = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "I am a user."},
        ]
        prefix = tok.apply_chat_template(
            dummy, tokenize=False, add_generation_prompt=False, **self.template_kwargs
        ).rstrip("\n")
        prompt = tok.apply_chat_template(
            dummy + delta, tokenize=False, add_generation_prompt=True, **self.template_kwargs
        )
        added = len(tok.encode(prompt, add_special_tokens=False)) - len(
            tok.encode(prefix, add_special_tokens=False)
        )
        if added < 0:
            raise ValueError("negative Relax observation token delta")
        return self.total_tokens + added

    def record(self, messages, assistant, usage):
        if usage is None or usage.prompt_tokens is None or usage.completion_tokens is None:
            raise ValueError("Relax response is missing token usage for context accounting")
        self.total_tokens = int(usage.prompt_tokens) + int(usage.completion_tokens)
        self.messages = deepcopy([*messages, assistant])
