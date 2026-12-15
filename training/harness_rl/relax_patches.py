"""对 Relax 的运行时补丁(monkeypatch),不改 Relax 源码。

由训练脚本 runtime_env 的 worker_process_setup_hook 指到本模块 install(),
在 job 的每个 Ray worker 进程启动时安装。install() 首先执行 Relax 原 hook
(asyncio 日志过滤),再叠加本仓需要的补丁,因此脚本里直接用本函数**替换**
原 hook 字符串即可。

补丁清单:
0. 按 token id 从训练损失中剔除 special token(见 _install_loss_exclude_rl /
   _install_loss_exclude_sft)。HARNESS_LOSS_EXCLUDE_TOKEN_IDS 未设置时完全
   no-op(不变量 7)。
1. SFT predict 路径的 tokenizer 回填:
   `relax/engine/sft/predict/loop.py::render_eval_prompts` 用裸
   `AutoTokenizer.from_pretrained` 加载 tokenizer,而 Qwen3-Omni 的 chat template
   在独立的 chat_template.json 里(AutoTokenizer 不读),导致 predict 期
   `apply_chat_template` 抛错。训练路径的同类问题已由集群 Relax 副本
   `components/sft.py` 的未提交改动修复(改用 load_tokenizer);这里给 predict
   路径同款处理。
2. SFT+predict+colocate 的 actor init 后 sleep(见 _install_sft_actor_init_sleep)。
3. 训练路径音频 kwarg 键名 `audios`→`audio`(见 _install_sft_fetch_media_audio_key)。
4. 多模态 pad-token id 从嵌套 config 解析(见 _install_sft_pad_token_ids_nested)。
"""

import functools
import inspect
import threading
import warnings
import json
import os
import sys
import traceback

from harness_rl.curriculum_runtime import install_actor, install_backend, install_rollout
from harness_rl.r18_runtime import install as install_r18
from harness_rl.c6_revalidate import install_backend_guard, install_manager_guard


def _tokenizer_backfill_from_pretrained(orig_from_pretrained):
    """包装 AutoTokenizer.from_pretrained:加载后若缺 chat_template,从模型目录
    的 chat_template.json 回填——语义与 Relax processing_utils.load_tokenizer
    一致(不能直接用它:其内部调 AutoTokenizer.from_pretrained,替换后会自递归)。
    """

    @functools.wraps(orig_from_pretrained)
    def patched(name_or_path, *args, **kwargs):
        tokenizer = orig_from_pretrained(name_or_path, *args, **kwargs)
        if getattr(tokenizer, "chat_template", None) is None and os.path.isdir(str(name_or_path)):
            sidecar = os.path.join(str(name_or_path), "chat_template.json")
            if os.path.isfile(sidecar):
                with open(sidecar, encoding="utf-8") as f:
                    chat_template = json.load(f).get("chat_template")
                if chat_template:
                    tokenizer.chat_template = chat_template
        return tokenizer

    return patched


def _install_predict_tokenizer_backfill() -> None:
    import relax.engine.sft.predict.loop as predict_loop

    if getattr(predict_loop.render_eval_prompts, "_harness_tokenizer_backfill", False):
        return
    orig_render = predict_loop.render_eval_prompts
    _require_signature(orig_render, "config")

    @functools.wraps(orig_render)
    def render_eval_prompts(config):
        # render_eval_prompts 在函数体内 `from transformers import AutoTokenizer`,
        # 无法注入模块名,只能在调用期间临时替换类属性,finally 恢复
        import transformers

        with _TOKENIZER_PATCH_LOCK:
            raw = transformers.AutoTokenizer.__dict__["from_pretrained"]
            transformers.AutoTokenizer.from_pretrained = _tokenizer_backfill_from_pretrained(
                transformers.AutoTokenizer.from_pretrained
            )
            try:
                return orig_render(config)
            finally:
                setattr(transformers.AutoTokenizer, "from_pretrained", raw)

    render_eval_prompts._harness_tokenizer_backfill = True
    predict_loop.render_eval_prompts = render_eval_prompts


def _install_sft_actor_init_sleep() -> None:
    """SFT+predict+colocate 的启动时序补丁。

    Relax 的服务串行创建顺序是 sft → actor → rollout。RL 模式 actor init 完
    会 sleep 让出 GPU(actor.py `if self._per_step_rollout: self.sleep()`),
    SGLang 引擎在空 GPU 上起服;SFT 模式 `_per_step_rollout` 为 False,actor
    init 后常驻显存,轮到引擎初始化时只能挤剩余空间——预处理 rank 还驻着
    音频/视觉塔的优化器状态,实测直接 "Not enough memory"(mem_fraction=0.5)。

    补丁让 SFT+predict 下的 actor 与 RL 同样行为:init 末尾 sleep(引擎随后
    在空 GPU 起服并被 create_rollout_manager 立即 offload),首个 train()
    入口 wake_up 一次;之后训练期间常驻、predict 期间由 run_sft_predict
    自带的 sleep/wake 循环接管,与原设计一致。
    """
    from relax.backends.megatron import actor as megatron_actor
    from relax.engine.sft.runtime import is_sft_mode

    cls = megatron_actor.MegatronTrainRayActor
    if getattr(cls, "_harness_init_sleep_patched", False):
        return

    _require_signature(cls.init, "self", "args", "role")
    _require_signature(cls.train, "self", "rollout_id")
    for operation in ("sleep", "wake_up"):
        if not callable(getattr(cls, operation, None)):
            raise RuntimeError(f"Relax actor is missing {operation}")
    orig_init = cls.init
    orig_train = cls.train

    @functools.wraps(orig_init)
    def init(self, args, role, *a, **kw):
        result = orig_init(self, args, role, *a, **kw)
        if (
            role == "actor"
            and is_sft_mode(args)
            and getattr(args, "sft_predict_interval", None)
            and getattr(args, "offload_train", False)
        ):
            self.sleep()
            self._harness_wake_pending = True
        return result

    @functools.wraps(orig_train)
    def train(self, rollout_id):
        if getattr(self, "_harness_wake_pending", False):
            self._harness_wake_pending = False
            self.wake_up()
        return orig_train(self, rollout_id)

    cls.init = init
    cls.train = train
    cls._harness_init_sleep_patched = True


def _install_sft_fetch_media_audio_key() -> None:
    """训练路径音频 kwarg 键名修正:`audios` → `audio`。

    Relax SFT 数据路径 `engine/sft/dataset/multimodal.py::_fetch_media` 把音频
    波形放进 `mm_inputs["audios"]`(复数),经 IPC 透传给 ProcessorPool 子进程,
    子进程 `adapt_processor_kwargs` 对 Qwen 系原样透传,最终 `processor(text=...,
    audios=[...])`。但 Qwen3-Omni processor 的 __call__ 参数名是 `audio`(单数),
    `audios` 落进 **kwargs 被忽略 → audio_lengths 为空 → 文本里的 <|audio_pad|>
    在 replace_multimodal_special_tokens 里 next() 即 StopIteration。
    (predict 路径 loop.py::_build_multimodal_inputs 用的已是正确的单数 `audio`,
    只有训练路径这一处写成复数,应为从未跑过消费音频的 Qwen3-Omni 训练所致。)

    _fetch_media 在主进程(SFT replica 的 prefetch 线程)执行,走本 hook;包一层
    把返回 dict 的 `audios` 键改名为 `audio`。processor 输出键(input_features 等)
    与此无关,下游不读这个输入键,改名安全。
    """
    from relax.engine.sft.dataset import multimodal as mm_mod

    if getattr(mm_mod._fetch_media, "_harness_audio_key_patched", False):
        return
    orig_fetch = mm_mod._fetch_media
    _require_signature(orig_fetch, "sample", "rendered_text")

    @functools.wraps(orig_fetch)
    def _fetch_media(sample, rendered_text):
        mm_inputs, text = orig_fetch(sample, rendered_text)
        if isinstance(mm_inputs, dict) and "audios" in mm_inputs:
            mm_inputs["audio"] = mm_inputs.pop("audios")
        return mm_inputs, text

    _fetch_media._harness_audio_key_patched = True
    mm_mod._fetch_media = _fetch_media


def _install_sft_pad_token_ids_nested() -> None:
    """多模态 pad-token id 解析支持嵌套子配置。

    SFT loss mask 用 chat-template tokenizer 出"短序列"(音频占位符 1 个),
    再对齐到 processor 的"展开序列"(<|audio_pad|> 展开成 N 个);对齐算法靠
    `pad_token_ids` 识别哪些 token 是会被展开的多模态 pad,遇到 pad 就把短序列
    的 1 个匹配展开序列的一整段。Relax 的 `_resolve_pad_token_ids_from_config`
    只从 config 顶层读 image/video/audio_token_id,但 Qwen3-Omni 把它们放在
    `config.thinker_config` 下(顶层为 None),导致 pad_token_ids 为空 → 音频
    展开处对齐即报 "disagree on a non-multimodal token"。

    包一层:顶层之外再扫所有 `*_config` 嵌套子配置(thinker_config/talker_config
    等)收集这三个 id。该函数在 SFT replica(主进程)__init__ 里调用,走本 hook。
    """
    from relax.components import sft as sft_mod

    if getattr(sft_mod._resolve_pad_token_ids_from_config, "_harness_nested_patched", False):
        return
    original = sft_mod._resolve_pad_token_ids_from_config
    _require_signature(original, "model_path")
    keys = sft_mod._PAD_TOKEN_ID_KEYS

    def resolve(model_path):
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        candidates = [cfg]
        for attr in dir(cfg):
            if attr.endswith("_config"):
                sub = getattr(cfg, attr, None)
                if sub is not None and hasattr(sub, "__dict__"):
                    candidates.append(sub)
        ids = list(original(model_path))
        for c in candidates:
            for key in keys:
                v = getattr(c, key, None)
                if isinstance(v, int) and v >= 0:
                    ids.append(v)
        return frozenset(ids)

    resolve._harness_nested_patched = True
    sft_mod._resolve_pad_token_ids_from_config = resolve


def _install_moe_router_freeze() -> None:
    """冻结阶梯配置 C:冻结 MoE router(gate 线性层)。

    动机:SFT 用 --moe-aux-loss-coeff 0(无负载均衡约束),小数据全量微调可能
    把预训练学出的路由分布带偏(专家分工被扰动);router 仅 ~13M 参数,冻结
    几乎不损失拟合容量。Relax/Megatron 没有对应开关,故在这里补:包装
    Qwen3OmniMoeModel.freeze()(provider 在建模后、DDP/optimizer 构建前调用,
    时机保证冻结真正生效),在原 freeze 之后把名字含 ".mlp.router." 的参数设
    requires_grad=False。

    注意:provider 只在 language/vision/vision_projection 任一 freeze flag 为
    真时才调用 model.freeze(),所以本补丁必须与冻塔 flag(配置 B)同时使用
    ——冻结阶梯里 C=B+router,天然满足。由 HARNESS_FREEZE_MOE_ROUTER=1 启用。
    """
    if os.environ.get("HARNESS_FREEZE_MOE_ROUTER") != "1":
        return
    from relax.models.qwen_omni.modeling_qwen3_omni import model as omni_model

    cls = omni_model.Qwen3OmniMoeModel
    if getattr(cls, "_harness_router_freeze_patched", False):
        return
    orig_freeze = cls.freeze
    _require_signature(orig_freeze, "self")

    @functools.wraps(orig_freeze)
    def freeze(self, *a, **kw):
        result = orig_freeze(self, *a, **kw)
        n = 0
        for name, p in self.named_parameters():
            if ".mlp.router." in name:
                p.requires_grad = False
                n += 1
        if not n:
            raise RuntimeError("Requested MoE router freeze matched no parameters")
        print(f"[harness_rl.relax_patches] MoE router 冻结生效: {n} 个参数", file=sys.stderr)
        return result

    cls.freeze = freeze
    cls._harness_router_freeze_patched = True


# ---- special token 不进训练损失 ----
# 动机:</think>(151668)、<|im_end|>(151645) 这类结构 token 被 RL 反复强化后,
# 模型对它们的输出倾向远超 SFT 基线,serve 侧再也压不住(r10 实测:
# enable_thinking=false 的空 think 预填失效,格式项照发;counselor_end 0.999
# 疑似薅终止奖励)。把它们从 loss 里剔掉,格式能力保持在 SFT 水平、由提示词
# 控制,RL 只学"说什么",不再强化"骨架怎么写"。
#
# 开关 HARNESS_LOSS_EXCLUDE_TOKEN_IDS(未设置 = 完全不装,行为字节不变):
#   special            剔除全部 tokenizer added token(ChatML/多模态/think/
#                      tool; HARNESS_LOSS_EXCLUDE_TOKENIZER 指定本地词表)。
#                      注意 </think> special=False、不在 all_special_ids 里,
#                      added_tokens_decoder 包含它。
#   151645,151668,...  显式 id 列表(逗号/空格分隔)。
# 四标签(<assessment> 等)和 </end> 是普通 BPE 序列,不受影响——终止奖励照常。
#
# 剔除的自洽性:GSPO 的序列比率就是按 loss_mask 加权并按 mask.sum() 归一
# (relax/utils/training/ppo_utils.py::compute_gspo_kl),pg_loss reducer 同用
# loss_masks——mask 清零即同时退出比率、归一化与梯度,无需改 loss 代码。
#
# 两个接缝(都在 mask 尚未做 next-token 错位对齐的地方,token↔mask 一一对应):
#   RL : DataIterator.get_next —— rollout_data 的 loss_masks[k] 直接对应
#        response 第 k 个 token(tokens[-R:][k]);训练与 log_prob forward 全
#        走这里,清零一次处处一致,且幂等(重复调用不重复计数)。
#   SFT: render_with_loss_mask —— 返回 (input_ids, loss_mask) 同长对齐,
#        align_loss_mask_for_sft 的左移发生在下游 get_batch。


_TOKENIZER_PATCH_LOCK = threading.RLock()


def _require_signature(function, *parameters: str) -> None:
    """Reject a private engine hook whose named contract changed."""
    try:
        actual = inspect.signature(function).parameters
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Cannot verify Relax hook signature") from exc
    missing = set(parameters) - set(actual)
    if missing:
        raise RuntimeError(f"Unsupported Relax hook signature: missing {sorted(missing)}")


def _exclude_spec(mode: str) -> str:
    if mode not in {"rl", "sft"}:
        raise ValueError("Loss exclusion mode must be rl or sft")
    return os.environ.get(
        f"HARNESS_{mode.upper()}_LOSS_EXCLUDE_TOKEN_IDS",
        os.environ.get("HARNESS_LOSS_EXCLUDE_TOKEN_IDS", ""),
    ).strip()


def _parse_exclude_rule(mode: str = "rl") -> tuple[str, object] | None:
    """Resolve mode-specific IDs; the common legacy knob remains a fallback.

    An explicitly empty mode-specific knob disables that mode. `special`
    reads the actual tokenizer added vocabulary. Historical threshold runs
    must explicitly supply HARNESS_LOSS_EXCLUDE_MIN_ID to retain that rule.
    """
    spec = _exclude_spec(mode)
    if not spec:
        return None
    if spec.lower() == "special":
        tokenizer_path = os.environ.get("HARNESS_LOSS_EXCLUDE_TOKENIZER")
        if tokenizer_path:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
            ids = sorted(tokenizer.added_tokens_decoder)
            if not ids or any(not isinstance(i, int) or i < 0 for i in ids):
                raise ValueError("Tokenizer has no valid added token IDs")
            return ("ids", ids)
        minimum = os.environ.get("HARNESS_LOSS_EXCLUDE_MIN_ID")
        if minimum is None:
            raise ValueError(
                "special requires HARNESS_LOSS_EXCLUDE_TOKENIZER; "
                "legacy threshold needs explicit HARNESS_LOSS_EXCLUDE_MIN_ID"
            )
        threshold = int(minimum)
        if threshold < 0:
            raise ValueError("HARNESS_LOSS_EXCLUDE_MIN_ID must be nonnegative")
        warnings.warn(
            "Explicit legacy token threshold is model-specific; migrate to "
            "HARNESS_LOSS_EXCLUDE_TOKENIZER",
            DeprecationWarning,
            stacklevel=2,
        )
        return ("threshold", threshold)
    try:
        ids = sorted({int(x) for x in spec.replace(",", " ").split()})
    except ValueError as exc:
        raise ValueError(f"Invalid {mode} loss exclusion token IDs") from exc
    if not ids or min(ids) < 0:
        raise ValueError(f"Invalid {mode} loss exclusion token IDs")
    return ("ids", ids)


def _blocked_positions(token_ids, rule):
    """返回与 token_ids 同形的 bool 张量:True = 该 token 不参与 loss。"""
    import torch

    kind, val = rule
    if kind == "threshold":
        return token_ids >= val
    return torch.isin(token_ids, torch.tensor(val, device=token_ids.device, dtype=token_ids.dtype))


_EXCLUDE_STATS = {"calls": 0, "zeroed": 0}


def _log_exclude(where: str, newly_zeroed: int) -> None:
    _EXCLUDE_STATS["calls"] += 1
    _EXCLUDE_STATS["zeroed"] += newly_zeroed
    if _EXCLUDE_STATS["calls"] <= 3 or _EXCLUDE_STATS["calls"] % 200 == 0:
        print(
            f"[harness_rl.relax_patches] loss-exclude({where}): "
            f"本次清零 {newly_zeroed} 个 token(累计 {_EXCLUDE_STATS['zeroed']},"
            f"第 {_EXCLUDE_STATS['calls']} 次调用)",
            file=sys.stderr,
        )


def _install_loss_exclude_rl() -> None:
    """RL 路径:包装 DataIterator.get_next,按 token id 清零 loss_masks。"""
    rule = _parse_exclude_rule("rl")
    if rule is None:
        return
    import torch

    from relax.backends.megatron import data as data_mod

    cls = data_mod.DataIterator
    if getattr(cls, "_harness_loss_exclude_patched", False):
        return
    orig_get_next = cls.get_next
    _require_signature(orig_get_next, "self", "keys")

    @functools.wraps(orig_get_next)
    def get_next(self, keys):
        batch = orig_get_next(self, keys)
        for column in ("tokens", "loss_masks"):
            if column in keys and batch.get(column) is None:
                raise RuntimeError(f"Relax batch is missing requested column: {column}")
        masks = batch.get("loss_masks")
        toks = batch.get("tokens")
        if masks is None or toks is None:
            return batch
        if len(masks) != len(toks):
            raise RuntimeError("Relax token/mask batch size mismatch")
        zeroed = 0
        for mask, tk in zip(masks, toks):
            if not (torch.is_tensor(mask) and torch.is_tensor(tk)):
                raise RuntimeError("Relax token/mask entries must be tensors")
            if mask.ndim != 1 or tk.ndim != 1:
                raise RuntimeError("Relax token/mask entries must be one-dimensional")
            r = mask.shape[0]
            if tk.shape[0] < r:
                raise RuntimeError("Relax response mask exceeds token sequence")
            if r == 0:
                continue
            # loss_mask[k] 对应 response 第 k 个 token = tokens[-r:][k]
            # (get_batch 的 F.pad(mask, (prompt_length-1, 1)) 错位对齐在下游)。
            blocked = _blocked_positions(tk[tk.shape[0] - r :], rule) & (mask != 0)
            if blocked.any():
                mask[blocked] = 0  # 就地清零:rollout_data 内共享引用,
                zeroed += int(blocked.sum())  # 训练/forward 两条路一致;幂等
        if zeroed:
            _log_exclude("rl", zeroed)
        return batch

    cls.get_next = get_next
    cls._harness_loss_exclude_patched = True
    print(f"[harness_rl.relax_patches] loss-exclude(rl) 已启用: rule={rule}", file=sys.stderr)


def _install_loss_exclude_sft() -> None:
    """SFT 路径:包装 render_with_loss_mask,按 token id 清零 loss_mask。"""
    rule = _parse_exclude_rule("sft")
    if rule is None:
        return
    from relax.engine.sft.dataset import chat_template as ct_mod

    if getattr(ct_mod.render_with_loss_mask, "_harness_loss_exclude_patched", False):
        return
    orig_render = ct_mod.render_with_loss_mask

    @functools.wraps(orig_render)
    def render_with_loss_mask(*args, **kwargs):
        input_ids, loss_mask = orig_render(*args, **kwargs)
        if input_ids.shape != loss_mask.shape:
            raise RuntimeError("Relax SFT token/mask shape mismatch")
        blocked = _blocked_positions(input_ids, rule) & (loss_mask != 0)
        if blocked.any():
            loss_mask = loss_mask.clone()
            loss_mask[blocked] = 0
            _log_exclude("sft", int(blocked.sum()))
        return input_ids, loss_mask

    render_with_loss_mask._harness_loss_exclude_patched = True
    ct_mod.render_with_loss_mask = render_with_loss_mask
    print(f"[harness_rl.relax_patches] loss-exclude(sft) 已启用: rule={rule}", file=sys.stderr)


# ---- 延迟安装机制 ----
# worker_process_setup_hook 在 job 的**每个** Ray worker 进程里执行,包括
# Serve proxy 这类轻量进程。若 hook 里直接执行上述补丁,其 import(megatron/
# torch/TE 整条链)在 NFS 冷缓存下要几十秒,超过 Serve proxy 5s×3 的就绪检查
# → proxy 被反复判死重建,任务永远起不来(实测踩中)。因此 hook 只注册一个
# import 钩子:目标模块被真正需要它的进程自然 import 完成时,才就地打补丁;
# 不 import Megatron 的进程(proxy 等)永远不掏这笔成本。


_PATCH_SPECS = (
    ("r18 schedule", "relax.agentic.pipeline.runtime", install_r18),
    ("curriculum backend", "relax.backends.megatron.actor", install_backend),
    ("curriculum actor", "relax.components.actor", install_actor),
    ("curriculum rollout", "relax.components.rollout", install_rollout),
    ("predict tokenizer", "relax.engine.sft.predict.loop", _install_predict_tokenizer_backfill),
    ("sft actor init-sleep", "relax.backends.megatron.actor", _install_sft_actor_init_sleep),
    (
        "sft fetch_media audio-key",
        "relax.engine.sft.dataset.multimodal",
        _install_sft_fetch_media_audio_key,
    ),
    ("sft pad-token-ids nested", "relax.components.sft", _install_sft_pad_token_ids_nested),
    (
        "moe router freeze",
        "relax.models.qwen_omni.modeling_qwen3_omni.model",
        _install_moe_router_freeze,
    ),
    ("loss exclude token-ids (rl)", "relax.backends.megatron.data", _install_loss_exclude_rl),
    (
        "loss exclude token-ids (sft)",
        "relax.engine.sft.dataset.chat_template",
        _install_loss_exclude_sft,
    ),
    ("independent C6 backend", "relax.backends.megatron.actor", install_backend_guard),
    ("independent C6 manager", "relax.distributed.ray.rollout", install_manager_guard),
)

_INSTALLED = False


def _run_patch(name, patch) -> None:
    try:
        patch()
    except Exception as exc:
        mode = "sft" if name.endswith("(sft)") else "rl"
        if (name.startswith("loss exclude") and _exclude_spec(mode)) or (
            name == "moe router freeze" and os.environ.get("HARNESS_FREEZE_MOE_ROUTER") == "1"
        ):
            raise RuntimeError(f"Required Relax patch failed: {name}") from exc
        if name.startswith("independent C6 ") and os.environ.get("R18_C6_REVALIDATE_DIR"):
            raise
        if name == "r18 schedule" and os.environ.get("HARNESS_R18") == "1":
            raise
        if name.startswith("curriculum ") and os.environ.get("R16_STAGE_POLICY_FILE"):
            raise  # Training must not proceed with only part of the control protocol.
        # 补丁失败不拖垮 worker(影响面是 predict / 启动时序,训练逻辑
        # 本身无碍),但要在 worker 日志里留下完整现场
        print(f"[harness_rl.relax_patches] {name} 补丁安装失败:", file=sys.stderr)
        traceback.print_exc()


class _AfterImportLoader:
    """包装原 loader:模块正常 exec 完成后执行回调(打补丁)。"""

    def __init__(self, loader, callbacks):
        self._loader = loader
        self._callbacks = callbacks

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        for cb in self._callbacks:
            cb()

    def __getattr__(self, item):
        return getattr(self._loader, item)


class _PostImportPatcher:
    """sys.meta_path finder:对被监视的模块名,把解析出的 loader 换成
    _AfterImportLoader;每个模块只触发一次。"""

    def __init__(self, mapping):
        self._mapping = mapping  # {module_name: [callback]}
        self._busy = set()  # 防 find_spec 自递归

    def find_spec(self, fullname, path=None, target=None):
        callbacks = self._mapping.get(fullname)
        if not callbacks or fullname in self._busy:
            return None
        import importlib.util

        self._busy.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._busy.discard(fullname)
        if spec is None or spec.loader is None:
            return None
        del self._mapping[fullname]
        spec.loader = _AfterImportLoader(spec.loader, callbacks)
        return spec


def install() -> None:
    """worker_process_setup_hook 入口。幂等。本函数必须保持轻量(见上)。"""
    global _INSTALLED
    from relax.utils.logging_utils import install_asyncio_noise_filter

    install_asyncio_noise_filter()
    if _INSTALLED:
        return
    _INSTALLED = True

    mapping = {}
    if os.environ.get("HARNESS_R19") == "1":
        from harness_rl.r19_pilot_wandb import install as install_online_wandb

        def patch_wandb():
            install_online_wandb(sys.modules["wandb"])

        if "wandb" in sys.modules:
            patch_wandb()
        else:
            mapping["wandb"] = [patch_wandb]
    for name, module_name, patch in _PATCH_SPECS:
        if module_name in sys.modules:
            # 目标已加载(如手工验证场景),直接打
            _run_patch(name, patch)
        else:
            mapping.setdefault(module_name, []).append(
                (lambda n, p: (lambda: _run_patch(n, p)))(name, patch)
            )
    if mapping:
        sys.meta_path.insert(0, _PostImportPatcher(mapping))
