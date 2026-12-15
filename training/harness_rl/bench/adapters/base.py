"""Adapter 基类与注册表。

加一个新 benchmark = 在本目录新建 `<name>.py`，写一个 `BenchAdapter` 子类并
`@register` 上去，然后在 `adapters/__init__.py` 里 import 一行。除此之外不用改任何代码。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Iterable

from harness_rl.bench.sample import BenchSample

_REGISTRY: dict[str, type["BenchAdapter"]] = {}


def register(cls: type["BenchAdapter"]) -> type["BenchAdapter"]:
    if not cls.name:
        raise ValueError(f"{cls.__name__}.name 不能为空")
    if cls.name in _REGISTRY:
        raise ValueError(f"benchmark 名冲突：{cls.name}")
    _REGISTRY[cls.name] = cls
    return cls


def get_adapter(name: str) -> "BenchAdapter":
    if name not in _REGISTRY:
        raise KeyError(f"未注册的 benchmark：{name}（已注册：{sorted(_REGISTRY)}）")
    return _REGISTRY[name]()


def list_adapters() -> list[str]:
    return sorted(_REGISTRY)


class BenchAdapter(ABC):
    """原始数据集 → BenchSample 的适配器。"""

    #: benchmark 名（命令行 --benchmark 用它）
    name: str = ""
    #: 标注文件相对 data_root 的候选路径，按顺序取第一个存在的
    meta_candidates: tuple[str, ...] = ()
    #: 情绪相关的 sub-category 白名单（用于 --subset emotion）
    emotion_subsets: frozenset[str] = frozenset()
    #: 判定"含语音"的谓词，子类覆盖（用于 --subset speech）
    speech_key: str = ""
    speech_values: frozenset[str] = frozenset()

    # ---------------------------------------------------------------- 加载 --

    def meta_path(self, data_root: str | Path) -> Path:
        root = Path(data_root)
        for rel in self.meta_candidates:
            p = root / rel
            if p.exists():
                return p
        raise FileNotFoundError(
            f"{self.name}: 在 {root} 下找不到标注文件，试过 {list(self.meta_candidates)}"
        )

    @abstractmethod
    def parse(self, raw: dict[str, Any], data_root: Path) -> BenchSample | None:
        """单条原始记录 → BenchSample；返回 None 表示丢弃（字段缺失等）。"""

    def load(self, data_root: str | Path, meta_file: str | Path | None = None) -> list[BenchSample]:
        from harness_rl.bench.sample import load_raw

        root = Path(data_root)
        path = Path(meta_file) if meta_file else self.meta_path(root)
        out: list[BenchSample] = []
        for raw in load_raw(path):
            s = self.parse(raw, root)
            if s is not None:
                out.append(s)
        return out

    # ---------------------------------------------------------------- 过滤 --

    def is_speech(self, s: BenchSample) -> bool:
        v = (s.group.get(self.speech_key) or "").lower()
        # MMAR 的 modality 有 mix-sound-speech 之类的复合值，用子串判定
        return any(x in v for x in self.speech_values) if v else False

    def subset_filter(self, subset: str) -> Callable[[BenchSample], bool]:
        """--subset 取值 → 过滤谓词。

        all            全量
        emotion        情绪相关 sub-category（任意模态）
        speech         含语音的题
        speech_emotion 两者交集（默认推荐：我们要测的是"从语音里读情绪"）
        <其它>         当作 sub-category 精确名，允许逗号分隔多个
        """
        if subset == "all":
            return lambda s: True
        if subset == "emotion":
            return lambda s: s.is_emotion
        if subset == "speech":
            return self.is_speech
        if subset == "speech_emotion":
            return lambda s: s.is_emotion and self.is_speech(s)
        names = {x.strip() for x in subset.split(",") if x.strip()}
        return lambda s: s.subset in names

    def select(self, samples: Iterable[BenchSample], subset: str) -> list[BenchSample]:
        keep = self.subset_filter(subset)
        return [s for s in samples if keep(s)]
