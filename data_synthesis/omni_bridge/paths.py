"""路径解析：定位工作区根与两个成员仓，惰性把 Omni 仓(omnieval) 加入 sys.path。

约定目录布局（架构 v0.2，工作区 counselor_agent 顶层）：
    counselor_agent/
    ├── data_pipeline/omni_bridge/      <- 本包（唯一实现目录）
    ├── assistant/counselor-agent/      <- 合成侧 submodule（原 cbt_agent_demo）
    └── benchmark/omni-psycheval/       <- 评测侧 submodule（原 Omni-PsyBench，含 omnieval 包）

可用环境变量覆盖：OMNIEVAL_BRIDGE_COUNSEL_ROOT / OMNIEVAL_BRIDGE_CBT_ROOT。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent          # .../counselor_agent/data_pipeline/omni_bridge
REPO_ROOT = PACKAGE_DIR.parents[1]                     # .../counselor_agent


def _resolved(env_key: str, default: Path) -> Path:
    v = os.getenv(env_key)
    return Path(v).expanduser().resolve() if v else default


COUNSEL_ROOT = _resolved("OMNIEVAL_BRIDGE_COUNSEL_ROOT", REPO_ROOT / "benchmark/omni-psycheval")
CBT_ROOT = _resolved("OMNIEVAL_BRIDGE_CBT_ROOT", REPO_ROOT / "assistant/counselor-agent")


def add_omnieval_to_syspath() -> Path:
    """把 Counsel 根加入 sys.path 使 ``import omnieval`` 可用，返回该根路径。"""
    if not COUNSEL_ROOT.exists():
        raise FileNotFoundError(
            f"未找到 Omni 评测仓（benchmark/omni-psycheval）：{COUNSEL_ROOT}"
            "（可用 OMNIEVAL_BRIDGE_COUNSEL_ROOT 覆盖）"
        )
    if not (COUNSEL_ROOT / "omnieval" / "__init__.py").exists():
        raise FileNotFoundError(
            f"{COUNSEL_ROOT} 下缺少 omnieval 包——submodule 是否已 checkout？"
        )
    p = str(COUNSEL_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)
    return COUNSEL_ROOT
