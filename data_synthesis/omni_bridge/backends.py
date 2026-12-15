"""模型串 → 后端识别与默认并发/限速；确保 API key 进入环境变量。

omnieval 按模型串自动选后端（见 Lyncia omnieval/config.py::parse_model_spec）：
    含 '@'  → 本地 vLLM（MODEL@host:port），key 取 VLLM_API_KEY（默认 EMPTY）
    不含    → OpenRouter/通用 OpenAI 兼容端点，key 取 OPENROUTER_API_KEY / CHAT_API_KEY

因此「运行时切后端」只需切换 --model 串，本模块再按后端补默认限速：
    OpenRouter 必设 rps(~12) 防 429；本地 vLLM 用 api_concurrency(~48) 调并发。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from . import paths


def detect_backend(model: str) -> str:
    return "vllm" if "@" in (model or "") else "openrouter"


def _load_key_from_env_file(env_file: Path, key: str) -> Optional[str]:
    if not env_file.exists():
        return None
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'")
    except Exception:
        return None
    return None


def ensure_openrouter_key() -> bool:
    """确保 OPENROUTER_API_KEY 在环境里；缺失时尝试从 Lyncia/.env 读入。返回是否可用。"""
    if os.getenv("OPENROUTER_API_KEY") or os.getenv("CHAT_API_KEY"):
        return True
    key = _load_key_from_env_file(paths.LYNCIA_ROOT / ".env", "OPENROUTER_API_KEY")
    if key:
        os.environ["OPENROUTER_API_KEY"] = key
        return True
    return False


def resolve_backend(
    model: str,
    rps: Optional[float] = None,
    api_concurrency: Optional[int] = None,
) -> Dict[str, Any]:
    """按后端给出传给 omnieval.evaluate 的 overrides（用户显式值优先）。

    返回 {"backend": "vllm"|"openrouter", "overrides": {...}}。
    """
    backend = detect_backend(model)
    overrides: Dict[str, Any] = {}
    if backend == "openrouter":
        overrides["rps"] = rps if rps is not None else 12.0     # 防 429
        overrides["reasoning_off"] = True
        if api_concurrency is not None:
            overrides["api_concurrency"] = api_concurrency
        if not ensure_openrouter_key():
            raise RuntimeError(
                "OpenRouter 后端需要 OPENROUTER_API_KEY："
                "环境变量或 Lyncia-OmniPsychoEval/.env 均未找到。"
            )
    else:  # vllm
        overrides["api_concurrency"] = api_concurrency if api_concurrency is not None else 48
        overrides["enable_thinking"] = False
        if rps is not None:
            overrides["rps"] = rps
    return {"backend": backend, "overrides": overrides}
