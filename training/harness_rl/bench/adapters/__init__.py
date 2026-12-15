"""Adapter 注册表入口。加新 benchmark 时在这里补一行 import 即可。"""

from harness_rl.bench.adapters.base import (
    BenchAdapter,
    get_adapter,  # noqa: F401
    list_adapters,
    register,
)
from harness_rl.bench.adapters import mmar as _mmar  # noqa: F401
from harness_rl.bench.adapters import mmau as _mmau  # noqa: F401

__all__ = ["BenchAdapter", "get_adapter", "list_adapters", "register"]
