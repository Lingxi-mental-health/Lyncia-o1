# Rubrics v6.1.2

本分支运行协议为 `rubrics-v6.1.2-reward-only-v1`，详见 [optimize_skill 计划](../../exp/2026-10-02_optimize-skill-c4/PLAN.md)。源条目与锚点保留原对齐快照；实际请求使用 `judge_reward_only.txt`，只返回题号到 `0/0.5/1` 的数值映射，不返回或校验证据。原 `judge_system.txt`、`scoring_contract.json` 与证据校验辅助函数只保留作源版本兼容资料，不是本分支的实际响应协议。

242个正向来源条目在judge前合并为200项。安全完全复用v5：71条红线一次请求、布尔veto、原证据与惩罚规则。v6正向请求不再包含安全三档评分。

## 文件

- capabilities.json：200个canonical定义、复杂度与所有来源的启用门控。
- source_items.json：242个来源问题、原量表锚点与溯源。
- judge_system.txt：0/0.5/1正向评分，不引入安全判定。
- scoring_contract.json：聚合和启用契约。
- source_snapshot.json、source_manifest.json：冻结来源与哈希。

## 启用

保留HARNESS_REWARD_MODE=r16_v5，设置HARNESS_R16_RUBRICS=v6。默认仍为v5。
简单题每批最多48、复杂题每批最多12，合计请求字节上限120000。实际 tokenizer 对完整消息和 chat template 计数，并计入 schema 预留、输出预算、R16 传输附加的512 token及64 token余量。每次发送和重试都必须通过上下文/输出限制；超限继续分批，单题超限报错，不截断/丢题。

每项提示词携带source_scales，标明已激活的来源评测、量表ID、名称、类型与原条目编号，保留统一0/0.5/1锚点。

harness_rl.reward.r16_v6接入原R16执行链，沿用同一并发池。veto、risk、readability、逐轮技巧和closure语义不变。多场仅在真实会谈文本齐全后计算L项。

harness_rl.reward.v6_tracking通过Relax公开rollout/eval hook，输出 `rollout/benchmarks/psycheval/TES`、`eval/benchmarks/lyncia-omnipsyeval/CTRS` 等[0,1]曲线；横轴分别为rollout/step和eval/step，兼容原R16 MetricsService。分组是指标namespace，不是W&B run.group。未激活的来源维度不补零；附带coverage、items、samples。

## 验证

```bash
python3 bin/build_rubrics_v6.py --check
python3 -m unittest discover -s tests -p test_rubrics_v6.py -v
python3 -m pytest tests/test_r16_v6.py tests/test_r16_formal.py tests/test_r16_closure.py
python3 bin/document_rubrics_v6.py
```

生成器需要框架工作区内的原始评测仓库及C4 Markdown报告，重建的是来源对齐快照；运行需要本包资产及实际服务的tokenizer。本分支验证结果与待完成项见实验PLAN.md；历史版本的验证不代表本分支已经进行服务器训练或在线judge验收。

