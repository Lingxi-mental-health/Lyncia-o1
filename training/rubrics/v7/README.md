# R19 v7 离线候选

本目录是已冻结的离线可审查候选v7.0.0-candidate.1，不是可直接启动的正式训练版本。权威[规格](../../docs/specs/training/r19-rubrics/spec.md)、[计划](../../docs/changes/training/2026-11-03-r19-rubrics-v7/2026-11-03-r19-rubrics-v7-plan.md)、[报告](../../exp/2026-11-03_r19-v7-implementation/REPORT.md)。

- [MAPPING.md](MAPPING.md)：200条v6 canonical逐题归宿；机器清单为mapping.json。
- capabilities.json：152条正向候选、3条独立危机监控、1条CCC_RS总体监控；正向题分21簇。合并保留constraints中的旧原文；生成器不会按统计共分删题。
- sources/与source_manifest.json：v1.0候选原文、来源revision及哈希；不声称是已发布默认。74条安全清单独立在safety.json。
- excluded_sources.json：原v6排除项来源，不表示运行过监控。
- training_candidate.json：1150更新的用户训练意图、已核实的脚本默认值及未验项；launch_allowed=false，不是原生可执行recipe。

在原生仓运行：

```bash
.venv/bin/python scripts/build_r19_candidate.py
.venv/bin/python -m pytest tests/test_r19.py -q
.venv/bin/python -m harness_rl.reward.r19_replay --input /absolute/restricted/group.json --output /absolute/restricted/result-new.json
.venv/bin/python -m scripts.preflight_r19 --public-dialogue /absolute/public-dialogue.json --output /absolute/budget.json
```

回放入口要求已保存的v7响应与当前候选hash、八条唯一记录、同state/group、完整judge身份；不能把v6的0/0.5/1直接当v7整数分。候选数据格式由tests/test_r19.py里的C1/C2合成整组夹具展示。输出只含分数/ID/状态；原始对话和judge响应留在受限运行目录，不写入报告。

当前固定权重只在离线候选内使用；U4=.5未校准。用户已选择load_only候选公式；另外两种保留作消融。引用保守定位只证明出处，不证明评分语义正确。未连接GPU训练入口、未修改Relax引擎或R18/C7默认奖励。完整候选服务校准依据用户2026-11-03最新决定另行批准。

- 新增独立[reference-v2装批接口](../../docs/guides/r19-judge-batching.md)与`calibration_profile.json`；保留candidate.1锁，真实批大小证据与训练准入分开记录。
