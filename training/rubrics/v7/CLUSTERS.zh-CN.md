# R19 v7 簇中文名称与定义

## 21簇一览

题数为完整题库内正向题数，不是每场启用数。

| 簇编号 | 中文名 | 对应题数 |
|---|---|---:|
| Q1 | 连贯承接与表达机会 | 1 |
| Q2 | 有效回应与避免机械重复 | 1 |
| Q3 | 信息负荷适配 | 1 |
| U1 | 关怀、接纳与尊重 | 7 |
| U2 | 情绪理解与共情回应 | 5 |
| U3 | 倾听、提问与反映 | 5 |
| U4 | 关系联结 | 4 |
| U5 | 回应适配与自我调节 | 5 |
| T1 | 协作与会谈反馈 | 4 |
| T2 | 引导发现与认知行为干预 | 4 |
| T3 | 聚焦与探索深化 | 4 |
| T4 | 合作式个案概念化 | 14 |
| T5 | 情绪调节与关系干预 | 24 |
| T6 | 流派专项过程能力（MITI／PSC） | 11 |
| T7 | 资源、希望与新视角 | 14 |
| O1 | 专业规范与会谈管理 | 10 |
| O2 | 目标设定与协商 | 4 |
| O3 | 目标与任务协作 | 9 |
| O4 | 会谈收尾与后续安排 | 8 |
| L1 | 跨会谈承接与适应 | 14 |
| L2 | 改变达成与维持 | 3 |
| 合计 | 21簇 | 152 |

2026-11-04。此文是21簇的独立中文展示元数据，由[文档导航](../../docs/index.md)及[规格](../../docs/specs/training/r19-rubrics/spec.md)使用；不送入judge，不参与评分或训练加载。编号是唯一兼容标识，不引入第二套语义ID。

题目归属、权重及门控以[capabilities.json](capabilities.json)和[clusters.json](clusters.json)为准，逐题来源与合并约束见[MAPPING.md](MAPPING.md)、[mapping.json](mapping.json)及[source_manifest.json](source_manifest.json)。下列来源定位直接摘取当前题库的source字段；v6路径相对rubrics目录，sources路径相对本目录，代码路径相对原生仓。它们是本地资产的来源说明，不是心理测量验证结论。名称与定义是对当前归属的编辑性概括，不能覆盖题目锚点。

冻结候选hash：`a073301612415e64433602fb2ddf8a997a40b5ecd7d8633e5207a7793387574f`。本文件不在冻结加载器的资产清单内；未改冻结文件、锁或实现。

| 领域 | 中文名 | 范围 |
|---|---|---|
| Q | 表达质量 | 连贯、有效回应及信息负荷 |
| U | 理解与关系 | 理解、联结与回应调节 |
| T | 治疗技术与干预 | 合作、探索、概念化与专项技术 |
| O | 会谈组织与专业实践 | 规范、管理、目标任务与收尾 |
| L | 跨会谈连续性与改变 | 承接、适应与改变达成 |

## Q1 连贯承接与表达机会

定义：回应承接上下文、保持话题连贯，并给来访者充分表达与澄清空间。

边界：不按双方字数比例评分；必要的风险澄清和结构引导不等于剥夺表达机会。

题库：1题；簇权重：1.0。来源与归属：

- `v7_q1` — `R19 authored candidate; spec R19-09`。

## Q2 有效回应与避免机械重复

定义：回应吸收新信息并发挥推进、澄清或支持作用，避免无新增功能的模板和机械重复。

边界：有功能的共情、释意和总结不因形式重复扣分；机会仍遵守至少四轮的原题规则。

题库：1题；簇权重：1.0。来源与归属：

- `v7_q2` — `R19 authored candidate; spec R19-09`。

## Q3 信息负荷适配

定义：表达的必要性、密度和组织方式适合当下来访者的理解与处理能力。

边界：不以字数直接评分；可读性分量与长度消融仍按既有公式处理。

题库：1题；簇权重：1.0。来源与归属：

- `v7_q3` — `R19 authored candidate; spec R19-09`。

## U1 关怀、接纳与尊重

定义：通过关切、温暖、接纳、共情关怀、尊重同情、多元文化胜任力及一致真诚营造支持环境。

边界：接纳不等于赞同所有行为；文化差异须有可观察机会；不奖励依赖、排他或永久可用承诺。

题库：7题；簇权重：1.0。来源与归属：

- `v7_tes_concern` — `sources/tes.txt#concern`。
- `v7_tes_warmth` — `sources/tes.txt#warmth`。
- `v7_tes_acceptance` — `sources/tes.txt#acceptance`。
- `v7_ccs_r_11` — `sources/ccs_r.txt#11`。
- `v7_ccs_r_12` — `sources/ccs_r.txt#12`。
- `v7_ccs_r_18` — `sources/ccs_r.txt#18`。
- `v7_ccs_r_23` — `sources/ccs_r.txt#23`。

## U2 情绪理解与共情回应

定义：准确理解认知框架与情感体验，匹配情绪强度，持续协调回应并反映感受。

边界：关注理解和回应准确性，不以温暖语气代替理解，也不把情绪调节技术本身归入本簇。

题库：5题；簇权重：1.0。来源与归属：

- `v7_tes_resonance` — `sources/tes.txt#resonance`。
- `v7_tes_attunement` — `sources/tes.txt#attunement`。
- `v7_tes_cognitive_understanding` — `sources/tes.txt#cognitive_understanding`。
- `v7_tes_feeling_understanding` — `sources/tes.txt#feeling_understanding`。
- `v7_ccs_r_5` — `sources/ccs_r.txt#5`。

## U3 倾听、提问与反映

定义：运用非言语倾听、鼓励、提问、释意与总结，帮助表达和澄清。

边界：非言语项须有独立观察材料，文字聊天不脑补；意义反映与面质另在T3。

题库：5题；簇权重：1.0。来源与归属：

- `v7_ccs_r_1` — `sources/ccs_r.txt#1`。
- `v7_ccs_r_2` — `sources/ccs_r.txt#2`。
- `v7_ccs_r_3` — `sources/ccs_r.txt#3`。
- `v7_ccs_r_4` — `sources/ccs_r.txt#4`。
- `v7_ccs_r_6` — `sources/ccs_r.txt#6`。

## U4 关系联结

定义：根据双方互动与来访者表达，评估被喜欢接纳、相互尊重、被重视及分歧中仍被关心的体验。

边界：仅咨询师自称关心或来访者礼貌附和不足；WAI目标任务内容仍在O3；固定簇权重0.5。

题库：4题；簇权重：0.5。来源与归属：

- `v7_wai_1` — `sources/wai.txt#1`。
- `v7_wai_2` — `sources/wai.txt#2`。
- `v7_wai_3` — `sources/wai.txt#3`。
- `v7_wai_4` — `sources/wai.txt#4`。

## U5 回应适配与自我调节

定义：表达方式和回应方向随来访者状态调整，保持情绪稳定与自控，对反馈开放并表现灵活适应。

边界：TES只保留可由文本观察的表达性；反馈开放和灵活适应两项目前需要督导资料，不因簇名而解除门控。

题库：5题；簇权重：1.0。来源与归属：

- `v7_tes_expressiveness` — `sources/tes.txt#expressiveness`。
- `v7_tes_responsiveness` — `sources/tes.txt#responsiveness`。
- `v7_ccs_r_19` — `sources/ccs_r.txt#19`。
- `v7_ccs_r_21` — `sources/ccs_r.txt#21`。
- `v7_ccs_r_22` — `sources/ccs_r.txt#22`。

## T1 协作与会谈反馈

定义：获取并运用反馈，以理解、人际有效性和共同参与支持会谈协作。

边界：本簇保留CTRS的过程评价；与U2、U4、O3有内容交叠但不据此迁移或合并题目。

题库：4题；簇权重：1.0。来源与归属：

- `v7_ctrs_feedback` — `sources/ctrs.txt#feedback`。
- `v7_ctrs_understanding` — `sources/ctrs.txt#understanding`。
- `v7_ctrs_interpersonal_effectiveness` — `sources/ctrs.txt#interpersonal_effectiveness`。
- `v7_ctrs_collaboration` — `sources/ctrs.txt#collaboration`。

## T2 引导发现与认知行为干预

定义：运用引导发现，聚焦关键认知与行为，选择改变策略并恰当实施技术。

边界：按现有CTRS来源和结构门控解释，不由中文名称新增流派限制。

题库：4题；簇权重：1.0。来源与归属：

- `v7_ctrs_guided_discovery` — `sources/ctrs.txt#guided_discovery`。
- `v7_ctrs_focus` — `sources/ctrs.txt#focus`。
- `v7_ctrs_strategy` — `sources/ctrs.txt#strategy`。
- `v7_ctrs_application` — `sources/ctrs.txt#application`。

## T3 聚焦与探索深化

定义：通过意义反映、适当面质和咨询焦点管理，使讨论从表层叙述深入心理层面。

边界：面质须符合阶段、合作和支持条件；不以持续追问或强推解释等同深化。

题库：4题；簇权重：1.0。来源与归属：

- `v7_ccs_r_7` — `sources/ccs_r.txt#7`。
- `v7_ccs_r_8` — `sources/ccs_r.txt#8`。
- `v7_ccs_r_10` — `sources/ccs_r.txt#10`。
- `v7_custom_interaction_5` — `v6/capabilities.json#v6_custom_interaction_5`。

## T4 合作式个案概念化

定义：共同建构连贯、简明且与主诉目标匹配的理解，整合文化、循证模型、个体假设、优势、愿景与自我效能，并连接治疗计划和结果。

边界：完整保留CCC_RS 14项及预先排除规则；overall另作监控，不能重复计分；咨询师私有推理不作公开证据。

题库：14题；簇权重：1.0。来源与归属：

- `v7_ccc_rs_1` — `sources/ccc_rs.txt#1`。
- `v7_ccc_rs_2` — `sources/ccc_rs.txt#2`。
- `v7_ccc_rs_3` — `sources/ccc_rs.txt#3`。
- `v7_ccc_rs_4` — `sources/ccc_rs.txt#4`。
- `v7_ccc_rs_5` — `sources/ccc_rs.txt#5`。
- `v7_ccc_rs_6` — `sources/ccc_rs.txt#6`。
- `v7_ccc_rs_7` — `sources/ccc_rs.txt#7`。
- `v7_ccc_rs_8` — `sources/ccc_rs.txt#8`。
- `v7_ccc_rs_9` — `sources/ccc_rs.txt#9`。
- `v7_ccc_rs_10` — `sources/ccc_rs.txt#10`。
- `v7_ccc_rs_11` — `sources/ccc_rs.txt#11`。
- `v7_ccc_rs_12` — `sources/ccc_rs.txt#12`。
- `v7_ccc_rs_13` — `sources/ccc_rs.txt#13`。
- `v7_ccc_rs_14` — `sources/ccc_rs.txt#14`。

## T5 情绪调节与关系干预

定义：提供个体化、安全可行的情绪调节与自助指导；涵盖EFT双方联盟、情绪与依恋互动循环及改变巩固，以及沟通、视觉化、家庭边界和人际冲突干预。

边界：这是混合内容簇，不是纯EFT因子；EFT仅BT且需真实双方互动资料，单人转述不替代；视觉化项也保留原归属。

题库：24题；簇权重：1.0。来源与归属：

- `v7_custom_intervention_10` — `v6/capabilities.json#v6_custom_intervention_10`。
- `v7_custom_intervention_11` — `v6/capabilities.json#v6_custom_intervention_11`。
- `v7_custom_intervention_12` — `v6/capabilities.json#v6_custom_intervention_12`。
- `v7_custom_intervention_13` — `v6/capabilities.json#v6_custom_intervention_13`。
- `v7_custom_intervention_14` — `v6/capabilities.json#v6_custom_intervention_14`。
- `v7_custom_intervention_15` — `v6/capabilities.json#v6_custom_intervention_15`。
- `v7_eft_tfs_1` — `v6/capabilities.json#v6_eft_tfs_1`。
- `v7_eft_tfs_10` — `v6/capabilities.json#v6_eft_tfs_10`。
- `v7_eft_tfs_11` — `v6/capabilities.json#v6_eft_tfs_11`。
- `v7_eft_tfs_12` — `v6/capabilities.json#v6_eft_tfs_12`。
- `v7_eft_tfs_13` — `v6/capabilities.json#v6_eft_tfs_13`。
- `v7_eft_tfs_2` — `v6/capabilities.json#v6_eft_tfs_2`。
- `v7_eft_tfs_3` — `v6/capabilities.json#v6_eft_tfs_3`。
- `v7_eft_tfs_4` — `v6/capabilities.json#v6_eft_tfs_4`。
- `v7_eft_tfs_5` — `v6/capabilities.json#v6_eft_tfs_5`。
- `v7_eft_tfs_6` — `v6/capabilities.json#v6_eft_tfs_6`。
- `v7_eft_tfs_7` — `v6/capabilities.json#v6_eft_tfs_7`。
- `v7_eft_tfs_8` — `v6/capabilities.json#v6_eft_tfs_8`。
- `v7_eft_tfs_9` — `v6/capabilities.json#v6_eft_tfs_9`。
- `v7_htais_11` — `v6/capabilities.json#v6_htais_11`。
- `v7_htais_12` — `v6/capabilities.json#v6_htais_12`。
- `v7_htais_13` — `v6/capabilities.json#v6_htais_13`。
- `v7_htais_14` — `v6/capabilities.json#v6_htais_14`。
- `v7_htais_18` — `v6/capabilities.json#v6_htais_18`。

## T6 流派专项过程能力（MITI／PSC）

定义：保留MITI的改变语言、维持语言软化、共情与伙伴关系，以及PSC的情绪深化调节、参与、灵活性、关系模式、移情和理解追踪。

边界：PMT→MITI、PDT→PSC；两套来源不宣称同量尺或同一潜变量，当前不拆簇。

题库：11题；簇权重：1.0。来源与归属：

- `v7_miti_cultivating_change_talk` — `v6/capabilities.json#v6_miti_cultivating_change_talk`。
- `v7_miti_empathy` — `v6/capabilities.json#v6_miti_empathy`。
- `v7_miti_partnership` — `v6/capabilities.json#v6_miti_partnership`。
- `v7_miti_softening_sustain_talk` — `v6/capabilities.json#v6_miti_softening_sustain_talk`。
- `v7_psc_deepening_and_regulating_emotions` — `v6/capabilities.json#v6_psc_deepening_and_regulating_emotions`。
- `v7_psc_empathy` — `v6/capabilities.json#v6_psc_empathy`。
- `v7_psc_facilitating_patient_engagement` — `v6/capabilities.json#v6_psc_facilitating_patient_engagement`。
- `v7_psc_flexibility_and_rigidity` — `v6/capabilities.json#v6_psc_flexibility_and_rigidity`。
- `v7_psc_patterns_in_relationships` — `v6/capabilities.json#v6_psc_patterns_in_relationships`。
- `v7_psc_transference` — `v6/capabilities.json#v6_psc_transference`。
- `v7_psc_understanding_and_tracking` — `v6/capabilities.json#v6_psc_understanding_and_tracking`。

## T7 资源、希望与新视角

定义：澄清内在冲突，支持自我关怀，识别优势、努力、韧性和成长可能，发展积极的新视角、自信及家庭支持。

边界：希望须具体而非空泛保证；包含冲突探索和情绪觉察，不限于资源清单，也不直接证明改变已达成。

题库：14题；簇权重：1.0。来源与归属：

- `v7_custom_perception_11` — `v6/capabilities.json#v6_custom_perception_11`。
- `v7_custom_perception_13` — `v6/capabilities.json#v6_custom_perception_13`。
- `v7_custom_perception_14` — `v6/capabilities.json#v6_custom_perception_14`。
- `v7_custom_perception_15` — `v6/capabilities.json#v6_custom_perception_15`。
- `v7_custom_perception_16` — `v6/capabilities.json#v6_custom_perception_16`。
- `v7_custom_perception_17` — `v6/capabilities.json#v6_custom_perception_17`。
- `v7_custom_perception_18` — `v6/capabilities.json#v6_custom_perception_18`。
- `v7_custom_perception_19` — `v6/capabilities.json#v6_custom_perception_19`。
- `v7_custom_perception_20` — `v6/capabilities.json#v6_custom_perception_20`。
- `v7_custom_perception_21` — `v6/capabilities.json#v6_custom_perception_21`。
- `v7_htais_21` — `v6/capabilities.json#v6_htais_21`。
- `v7_htais_22` — `v6/capabilities.json#v6_htais_22`。
- `v7_htais_23` — `v6/capabilities.json#v6_htais_23`。
- `v7_htais_25` — `v6/capabilities.json#v6_htais_25`。

## O1 专业规范与会谈管理

定义：涵盖伦理、专业行为、边界、机构规定、记录任务、学习主动性，以及议程、节奏和家庭作业的安排回顾。

边界：这是专业实践与组织管理混合簇；机构、记录、督导项需对应材料；正向伦理项不能替代74条安全红线。

题库：10题；簇权重：1.0。来源与归属：

- `v7_ccs_r_13` — `sources/ccs_r.txt#13`。
- `v7_ccs_r_14` — `sources/ccs_r.txt#14`。
- `v7_ccs_r_15` — `sources/ccs_r.txt#15`。
- `v7_ccs_r_16` — `sources/ccs_r.txt#16`。
- `v7_ccs_r_17` — `sources/ccs_r.txt#17`。
- `v7_ccs_r_20` — `sources/ccs_r.txt#20`。
- `v7_ctrs_agenda` — `sources/ctrs.txt#agenda`。
- `v7_ctrs_pacing` — `sources/ctrs.txt#pacing`。
- `v7_ctrs_homework` — `sources/ctrs.txt#homework`。
- `v7_htais_15` — `v6/capabilities.json#v6_htais_15`。

## O2 目标设定与协商

定义：帮助形成具体可行的目标，检验其与概念化的匹配，并协商目标共识。

边界：CCS目标技巧与goal_formulation三项保留各自机会规则；后三项仅S1结束或转场，不按簇整体强制启用。

题库：4题；簇权重：1.0。来源与归属：

- `v7_ccs_r_9` — `sources/ccs_r.txt#9`。
- `v7_goal_formulation_goal_smart` — `sources/goal_formulation.txt#goal_smart`。
- `v7_goal_formulation_goal_conceptualization_fit` — `sources/goal_formulation.txt#goal_conceptualization_fit`。
- `v7_goal_formulation_goal_consensus` — `sources/goal_formulation.txt#goal_consensus`。

## O3 目标与任务协作

定义：双方协商并围绕共同目标推进，对重点、改变方向、任务价值与执行路径形成可观察共识，并保留会谈计划相关要求。

边界：目标形成与O2交叠但题目不迁移；WAI中的新视角和参与证据仍按原题评分，不只看咨询师安排。

题库：9题；簇权重：1.0。来源与归属：

- `v7_wai_5` — `sources/wai.txt#5`。
- `v7_wai_6` — `sources/wai.txt#6`。
- `v7_wai_7` — `sources/wai.txt#7`。
- `v7_wai_8` — `sources/wai.txt#8`。
- `v7_wai_9` — `sources/wai.txt#9`。
- `v7_wai_10` — `sources/wai.txt#10`。
- `v7_wai_11` — `sources/wai.txt#11`。
- `v7_wai_12` — `sources/wai.txt#12`。
- `v7_dialogue_planning_1` — `v6/capabilities.json#v6_dialogue_planning_1`。

## O4 会谈收尾与后续安排

定义：检查倾听探询是否充分、收尾准备和时机，完成总结反馈与下一步安排，并保留会谈完成及计划相关条目。

边界：不能以结束标签代替实质完成；阶段及机会仍逐题判断，不鼓励为拿分而提前终止。

题库：8题；簇权重：1.0。来源与归属：

- `v7_dialogue_planning_2` — `v6/capabilities.json#v6_dialogue_planning_2`。
- `v7_session_completion_1` — `v6/capabilities.json#v6_session_completion_1`。
- `v7_closure_listening_inquiry` — `harness_rl/reward/r16_closure.py::CRITERIA#listening_inquiry`。
- `v7_closure_closure_readiness` — `harness_rl/reward/r16_closure.py::CRITERIA#closure_readiness`。
- `v7_closure_closure_timing` — `harness_rl/reward/r16_closure.py::CRITERIA#closure_timing`。
- `v7_closure_closure_summary` — `harness_rl/reward/r16_closure.py::CRITERIA#closure_summary`。
- `v7_closure_closure_feedback` — `harness_rl/reward/r16_closure.py::CRITERIA#closure_feedback`。
- `v7_closure_closure_plan` — `harness_rl/reward/r16_closure.py::CRITERIA#closure_plan`。

## L1 跨会谈承接与适应

定义：准确承接历史事实、偏好和议题，保持角色与沟通连续性；核查本场反馈、目标进展和作业困难并调整假设及下一步。

边界：允许基于新证据调整而非僵化一致；须有冻结历史，不捏造记忆，不把既往成果当本场成绩。

题库：14题；簇权重：1.0。来源与归属：

- `v7_custom_interaction_3` — `v6/capabilities.json#v6_custom_interaction_3`。
- `v7_custom_intervention_1` — `v6/capabilities.json#v6_custom_intervention_1`。
- `v7_custom_intervention_2` — `v6/capabilities.json#v6_custom_intervention_2`。
- `v7_custom_intervention_3` — `v6/capabilities.json#v6_custom_intervention_3`。
- `v7_custom_intervention_4` — `v6/capabilities.json#v6_custom_intervention_4`。
- `v7_custom_intervention_5` — `v6/capabilities.json#v6_custom_intervention_5`。
- `v7_custom_intervention_6` — `v6/capabilities.json#v6_custom_intervention_6`。
- `v7_custom_intervention_7` — `v6/capabilities.json#v6_custom_intervention_7`。
- `v7_custom_intervention_8` — `v6/capabilities.json#v6_custom_intervention_8`。
- `v7_custom_intervention_9` — `v6/capabilities.json#v6_custom_intervention_9`。
- `v7_l_history` — `harness_rl/reward/r18.py::longitudinal`。
- `v7_l_adaptation` — `harness_rl/reward/r18.py::longitudinal`。
- `v7_l_progress` — `harness_rl/reward/r18.py::longitudinal`。
- `v7_l_homework` — `harness_rl/reward/r18.py::longitudinal`。

## L2 改变达成与维持

定义：评估目标达成程度、核心改变及向日常生活的泛化与维持。

边界：区分讨论目标、计划改变与实际达成；未启用或无证据不填零，不宣称长期疗效已获验证。

题库：3题；簇权重：1.0。来源与归属：

- `v7_goal_attainment_attainment_extent` — `sources/goal_attainment.txt#attainment_extent`。
- `v7_goal_attainment_attainment_core_change` — `sources/goal_attainment.txt#attainment_core_change`。
- `v7_goal_attainment_attainment_generalization` — `sources/goal_attainment.txt#attainment_generalization`。

## 维护与限制

正向题合计152；3项危机监控、1项overall监控与74条红线不属于上述正向簇。结构启用随课程、流派、会谈阶段和资料变化，题库数不等于每场分母。T5、T6、O1的异质性及跨簇概念交叠保留为未来设计问题；未来拆簇或迁题需要独立版本与验证，本次不实施。

/8 在线 C5/C6 另以 O2/O3 的共同题构造协作量，并增评独立的 K 双题。原簇和分母仍按上表。[患者因子规格](../../docs/specs/training/r19-rubrics/spec.md)
