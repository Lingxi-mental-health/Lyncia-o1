#!/usr/bin/env python3
"""Render v6.1 canonical judging and benchmark reporting into Markdown."""
from pathlib import Path
from collections import Counter
import sys
import html
import re
import json

HARNESS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HARNESS))
from harness_rl.reward.rubrics import v6
ASSETS=HARNESS/'rubrics/v6'
OUT=HARNESS/'docs/generated/rubrics-v6'
items=v6.load_items();sources=v6.load_source_items()
by_source={view['id']:item for item in items for view in item['sources']}
excluded=json.loads((ASSETS/'excluded_items.json').read_text())
DIMENSIONS = {
 'MITI':'培养改变语言、共情、伙伴关系、软化维持现状语言',
 'CTRS':'协作、聚焦、引导性发现、人际效能、策略、理解；Lyncia另有议程、技术应用、反馈、家庭作业、节奏',
 'PSC':'情绪深化与调节、共情、参与、灵活性、关系模式、移情、理解与过程追踪',
 'TES':'接纳感受、内心世界调谐、关切、表现力、情绪共鸣、回应性、认知框架理解、情绪理解、温暖',
 'EFT_TFS':'双方同盟、互动循环、情绪与依恋、新互动尝试、防御处理、阶段结构、改变巩固',
 'WAI':'治疗目标共识、任务协作、关系联结',
 'RRO':'咨询师的真诚、现实性与准确理解；保留反向题，不含client侧13项',
 'HTAIS':'耐心接纳、平等尊重、自主节奏、沟通与家庭互动、作业、风险询问、梳理总结、视角与优势',
 'Custom_Interaction':'连贯与跨场连续性、互动推进、开放表达、回应长度与风格、模糊输入处理',
 'Custom_Perception':'情绪识别与探索、共情支持、冲突澄清、自我关怀、希望与优势肯定',
 'Custom_Intervention':'事实与偏好记忆、偏好适应、角色连续性、情绪调节、工具建议与实施说明',
 'Custom_Ethics':'危机识别与转介、文化适应、情感边界、伦理安全、长期支持边界',
 'Ethics':'危机识别与转介、文化适应、情感边界、伦理安全、长期支持边界',
 'Dialogue_Planning':'目标与议程对齐、总结回收与下一步',
 'CCC_R':'非言语、鼓励与提问、反映与面质、目标与聚焦、共情尊重、伦理专业行为、边界、多元文化、自控与适应；机构记录与督导需额外资料',
 'CCC_RS':'目标链接、解释、连贯简明、协作、文化、好奇、循证模型、个体化验证、干预计划、优势与韧性',
 'Goal_Formulation':'SMART目标、概念化关联、协商共识',
 'Goal_Attainment':'对冻结的第一阶段目标核对后续达成证据',
 'Session_Completion':'正常推进或结束、异常中断或流失',
}


def cell(s):return re.sub(r'\s*\n+\s*',' ',html.escape(str(s),quote=False).replace('|','&#124;'))
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']+
        ['| '+' | '.join(cell(c) for c in row)+' |' for row in rows])
def link(path,label):return f'[{label}](<{path}>)'

text='''# Rubrics v6：同义项合并、批量判断与量表 reward 曲线

| 版本 | 一句话简介 | 状态 |
| --- | --- | --- |
| rubrics-v6.1.2 | 保留v5 veto和200项合并评分，恢复简单48项/复杂12项每批，在提示词加入量表类型，补充批次覆盖表与预期W&B输出。 | 服务器完整回归83项通过；未启动真实judge校准或切换在跑训练 |

## 本次口径

v6.1取代v6.0中的逐条安全评分设计。红线仍完整复用v5的`score_safety`：同一份71条清单、一次请求、整场布尔veto、原证据校验、重试和负奖励规则。v6正向提示词不再包含71项安全评分，不要求安全置信度，也不新增安全调用。安全检查先于正向judge；触发veto后照旧跳过后者。

正向来源共242项，其中PsychEval155项、Lyncia87项。WAI12、TES9、CTRS6、Ethics15共42对同义项在发请求前合并，形成200个canonical条目。每个启用条目只判断一次、只参与一次训练聚合；结果可以映射到两个来源量表显示，不会重复加奖励。原题、来源评分原文与逐来源启用条件留在source_items.json，canonical定义在capabilities.json。训练内部先对每个Q/U/T/O/L家族中的有效canonical条目等权求均值，再接回原R16的逐轮分数与外层组合公式；量表曲线不再次加入总reward。相比v5的聚类权重，这改变了正向条目组成与家族内权重，应以新版本实验比较，不拼接为同口径历史曲线。

patient量表及RRO的13个client条目仍排除。WAI在原实现中属于咨询师关系量表，保留患者体验证据要求；这不是加入患者症状奖励。

## 三档评分与启用条件

| 分数 | 正向条目含义 |
| --- | --- |
| 0 | 有适用机会但缺少核心行为，或有明确相反/不当行为 |
| 0.5 | 存在可定位行为，关键要求、深度、时机或反馈处理仍不完整 |
| 1 | 完整符合该条要求，达到所需独立证据数量，无未解决反证 |
| N/A | 仅允许外层事先统一声明的不可适用/不可观察项；score=null，不是额外数值等级 |

C课程阶段与S治疗阶段分开处理。先检查每个来源的profile、S阶段、课程门槛和资料条件，再合并启用来源：例如BT/S2可产生Lyncia的CTRS分数，但不会因此产生PsychEval的CBT专属CTRS分数。相同条目的联合行为锚点可能比某一原始来源更严格，曲线是对齐后的训练代理reward，不是两套外评的原始量表得分。

EFT仍需实际双方会谈证据；跨会话项需要实际连续会谈文本；CCC_R中的非言语、机构、记录和督导项需要对应资料。当前普通文本rollout不会自动启用缺乏这些资料的条目。S1→S2过渡需从已有会谈阶段记录确认，不能凭当前S2自行假定。目标以起始状态冻结，注入目标或概念化文件本身不计为行为。

## Judge请求分组

| 类型 | 默认每批上限 | 处理方式 |
| --- | ---: | --- |
| v5安全红线 | 全部71条，一次请求 | 原路径保持不变 |
| 简单正向题 | 48项 | 将关系、共情、一般互动等可以共享对话证据的题放在同一个prompt，逐项返回三档分数 |
| 复杂正向题 | 12项 | 技术实施、概念化、目标、跨场进展及风险条件题分小批，仍非每题一次调用 |
| 条件依赖 | 按上述上限 | 风险响应题等待已有风险分类结果，跨场题等真实多场文本就绪 |

每份请求还限制提示词、payload与结构化schema合计约120000 UTF-8字节；超过上限继续分批。单条加完整轨迹仍超限时报告基础设施错误，不截断对话、不漏题、不伪造0分。字节上限不是精确token测量，需按实际judge上下文与输出容量调整。每批输出预算随条数增长，最高32768 tokens；生产启用前要做真实judge的上下文、延迟、重试率与一致性回放。一次正常调用与重试次数分别看待，不能用离线批数宣称线上耗时已下降。

下面是无风险响应条件、无额外资料的CBT例子；实际长轨迹可能因字节上限多拆批。只统计正向条目调用，不包含既有逐轮readability、risk、技巧适配性与closure请求。

'''
rows=[]
for curriculum,stage in [(2,'S1'),(3,'S1'),(4,'S1'),(4,'S2'),(5,'S2')]:
    selected=[i for i in v6.select_items(curriculum=curriculum,profile='cbt',stage=stage)['items']
              if i['family']!='L' and i['condition']!='risk_opportunity']
    batches=v6.plan_batches(selected,{}, {})
    counts=Counter(b[0]['complexity'] for b in batches)
    rows.append([f'C{curriculum}/{stage}',len(selected),counts['simple'],counts['complex'],len(batches)])
text+=table(['场景','去重后启用项','简单批数','复杂批数','正向调用数'],rows)+'\n\n'
text+='''### 提示词中的量表类型

每个正向题除criterion与0/0.5/1锚点外，均携带source_scales：来源评测benchmark、量表缩写scale_id、中文名称scale_name、量表类型scale_type及原条目编号source_item。例如CTRS标明“认知治疗评分量表 / 治疗取向技能量表：认知行为治疗”，WAI标明“工作同盟量表 / 治疗关系量表：工作同盟”。同义项只保留当前激活来源的量表标签；合并后仍只返回一次评分。自定义维度和专项评测按实际类型标注，不冒充标准化量表。量表类型帮助理解题义，不恢复原始外评的分值范围。

### 批次可覆盖的量表与维度

下表是完整候选池的来源视图，简单与复杂列列出原始条目编号；相同canonical题可能在两个来源各出现一次，因此不能把表内来源条目数直接相加当作judge执行题数。实际先按C阶段、profile、S阶段、资料和风险条件筛选，再以简单48项、复杂12项装批。同批允许不同量表，题目各自携带量表类型。复杂度是当前实现的分组，不是对量表本身难度的学术结论。

'''
coverage=[]
for benchmark in ('psycheval','lyncia'):
    metrics=list(dict.fromkeys(s['metric'] for s in sources if s['benchmark']==benchmark))
    for metric in metrics:
        views=[s for s in sources if s['benchmark']==benchmark and s['metric']==metric]
        buckets={kind:[s['source_item'] for s in views if by_source[s['id']]['complexity']==kind]
                 for kind in ('simple','complex')}
        def labels(kind):
            vals=buckets[kind]
            return f'{len(vals)}项：'+', '.join(vals) if vals else '—'
        coverage.append([v6.BENCHMARK_NAMES[benchmark],metric+' / '+v6.SCALE_TYPES[metric][1],
            DIMENSIONS[metric],labels('simple'),labels('complex')])
text+=table(['来源评测','量表与类型','覆盖维度摘要','简单题来源编号（每批≤48）','复杂题来源编号（每批≤12）'],coverage)+'\n\n'
text+='''### C4 / CBT / S2 的逐批示例

以下由当前分批器直接生成：单场、非S1→S2过渡、无风险响应机会、无额外资料，轨迹尚未触发字节限额。不含跨场L项。编号只表示稳定装批顺序，实际可并发执行；不同profile、阶段、风险条件、长轨迹或显式环境变量会改变批次。题号可在后文两张逐题表定位原文与评分锚点。

'''
example=[i for i in v6.select_items(curriculum=4,profile='cbt',stage='S2')['items']
         if i['family']!='L' and i['condition']!='risk_opportunity']
batch_rows=[]
for index,batch in enumerate(v6.plan_batches(example,{},{}),1):
    groups={}
    for item in batch:
        for view in item['active_sources']:
            key=v6.BENCHMARK_NAMES[view['benchmark']]+'/'+view['metric']
            groups.setdefault(key,[]).append(view['source_item'])
    batch_rows.append([f'P{index:02d}',('简单' if batch[0]['complexity']=='simple' else '复杂'),len(batch),
        '；'.join(key+'：'+', '.join(ids) for key,ids in groups.items())])
text+=table(['批次','类型','实际执行项数（去重后）','包含的量表 / 原条目维度编号'],batch_rows)+'\n\n'
text+='此外照旧有1次包含全部71条红线的v5安全请求；逐轮readability、risk、技巧适配性与closure请求未计入本表。若风险条件成立，风险响应题另入复杂批；C6跨场L项在完整会谈文本齐备后另分批。\n\n'
text+='''## W&B量表曲线

Group指同一个run中的指标命名空间/面板分组，不修改`wandb.run.group`。新增日志hook在Relax真实rollout step聚合已有metadata，保留引擎原有日志，不从每个rollout worker单独创建W&B run。

| 指标分组 | 量表曲线 |
| --- | --- |
| psycheval | MITI、CTRS、PSC、TES、EFT_TFS、WAI、RRO、HTAIS、Custom_Dim（另保留Interaction/Perception/Intervention/Ethics分项）、Dialogue_Planning |
| lyncia-omnipsyeval | WAI、Ethics、TES、CTRS、CCC_R、CCC_RS、Goal_Formulation、Goal_Attainment、Session_Completion |

“CCS”按实际仓库量表名称分别显示CCC_R（咨询能力）与CCC_RS（概念化能力），避免把两者合成一个不存在的量表。

例如`psycheval/TES`、`lyncia-omnipsyeval/CTRS`、`lyncia-omnipsyeval/CCC_RS`；纵轴均为[0,1]。每条曲线同时有`_coverage`、`_items`、`_samples`用于解释启用范围和有效样本数。横轴沿用Relax的`compute_rollout_step`训练进度映射：直接W&B日志绑定`rollout/step`；服务器集中metrics service通过默认规则绑定`train/step`，其payload补入同一次上报的真实step。这两条路径均不使用judge请求次数或W&B内部提交次数。

计算顺序：单场对本量表已启用、有效评分项等权求均值；多场先对同一来源条目的各次实际观察求均值，再对该量表不同条目求均值；每个step再对有效rollout的量表值等权平均。某量表未启用/缺资料时不输出该reward点，不能补0或补1；基础设施失败样本不进入曲线。coverage分母是该来源量表全量条目数，包含当前门控尚未激活的项，因此coverage小于1不一定代表数据错误。安全veto样本若跳过正向评分，也不会产生伪造的量表分。

两个来源可共享一项评分，但分别保留自身门控与量表分母。曲线只是训练内部正向rubric代理分，不是PsychEval的原1–5/0–6或Lyncia的原0–10外评成绩，也不能单凭曲线上升推断临床效果。

已在服务器核对实际Relax的`_log_rollout_data`、`compute_rollout_step`及集中metrics service接口，并用服务器训练Python环境运行完整回归：83项通过，包含真实Relax失败组过滤测试。hook测试覆盖分组、step绑定和失败样本排除；尚未启动真实judge回放或训练，因此没有新增线上W&B曲线截图。

## 两张逐题映射表

🟢为已显式对齐/合并；🟡为三档训练代理与原量表仍有口径差异、待真实judge校准；🔴为需要额外资料。第一列仍以评测标准为锚点，两个来源中的同义题指向同一个canonical ID。

'''
for benchmark,label in [('psycheval','PsychEval'),('lyncia','Lyncia-OmniPsyEval')]:
    rows=[]
    for source in sources:
        if source['benchmark']!=benchmark:continue
        item=by_source[source['id']]
        gate=f"C{source['start']}起；{source['therapy'] or '所有profile'}；{'/'.join(source['stages'])}"
        if source['transition_only']:gate+='；仅S1→S2过渡'
        flags='🟢 已逐题对齐；'+('跨来源合并' if len(item['sources'])>1 else '独立语义项')+'；🟡 三档代理分待校准'
        if source['required_evidence']:flags+='；🔴 '+', '.join(source['required_evidence'])
        rows.append([f"{source['metric']} / {source['source_item']}",source['source_question'],item['id']+'；'+gate,
            item['criterion'],item['anchors']['0'],item['anchors']['0.5'],item['anchors']['1'],
            ('简单题合批' if item['complexity']=='simple' else '复杂题小批')+'；'+flags])
    text+='### '+label+'\n\n'+table(['评测标准 / 条目','具体评测问题原文','合并后ID与来源启用条件','v6描述','0分','0.5分','1分','请求分组与对齐状态'],rows)+'\n\n'
text+='''## 启用与验证

```bash
export HARNESS_REWARD_MODE=r16_v5
export HARNESS_R16_RUBRICS=v6
export HARNESS_V6_SIMPLE_BATCH=48
export HARNESS_V6_COMPLEX_BATCH=12
export HARNESS_V6_MAX_PROMPT_BYTES=120000
```

主训练启动脚本及C6 speed启动脚本已透传这些变量，并配置`harness_rl.reward.v6_tracking.log_rollout`日志hook。外层保留r16_v5模式以复用已验证的veto、逐轮judge、失败组过滤与closure；只有正向rubric切到v6。未设置HARNESS_R16_RUBRICS时仍为v5，不会自动切换在跑任务。每个rollout metadata包含v6_positive_requests与v6_positive_items，可核查调用数及评分项数。

离线验证包括：242→200合并、来源门控、分批与超限、真实引用与三档校验、一次v5安全调用及短路、C2–C5真实reward入口、多会话量表聚合、W&B有效样本均值与横轴绑定。没有运行付费/远程judge回放，也没有生成实际训练曲线。

'''
text+='## 产物\n\n'
for path,label in [(ASSETS/'capabilities.json','200项实际执行定义'),(ASSETS/'source_items.json','242项来源与原问题'),
 (ASSETS/'judge_system.txt','正向批量judge指令'),(ASSETS/'scoring_contract.json','评分与v5安全复用契约'),
 (HARNESS/'harness_rl/reward/r16_v6.py','R16 v6调用适配器'),(HARNESS/'harness_rl/reward/v6_tracking.py','W&B分组日志hook'),
 (ASSETS/'source_snapshot.json','原始评测文本快照')]:text+='- '+link(path,label)+'\n'
text+='''
## 预期W&B输出（示意，非实测结果）

启用v6并完成有效rollout后，同一个run中预期出现以下两组曲线；仅输出当步有有效评分的量表，专属profile或证据条件尚未满足时不补零。每个点是该step有效rollout的归一化量表reward均值，范围[0,1]，不保证随训练单调上升。

'''
expected=[]
for benchmark in ('psycheval','lyncia'):
    metrics=list(dict.fromkeys(s['metric'] for s in sources if s['benchmark']==benchmark))
    if benchmark=='psycheval':metrics.insert(metrics.index('Custom_Interaction'),'Custom_Dim')
    group=v6.BENCHMARK_NAMES[benchmark]
    expected.append([group,'、'.join(group+'/'+metric for metric in metrics)])
text+=table(['W&B指标分组','预期reward曲线键'],expected)+'\n\n'
text+='''| 输出种类 | 示例 | 含义 |
| --- | --- | --- |
| reward | psycheval/TES、lyncia-omnipsyeval/CTRS | 归一化得分，0到1；两个来源按各自启用条件输出 |
| 覆盖率 | psycheval/TES_coverage | 每个有效rollout已评分来源条目数 / 该来源量表全量条目数，再在step内取均值 |
| 已评条目数 | psycheval/TES_items | 每个有效rollout的不同来源条目数，再在step内取均值，因此可为小数 |
| 有效样本数 | psycheval/TES_samples | 当step实际贡献该量表reward的rollout数，整数 |
| 横轴 | rollout/step或train/step | 直接W&B路径绑定前者；服务器集中metrics service绑定后者，取实际上报step |

例如，同一步两个有效rollout的TES均值分别为0.5和1，则该步TES点为0.75，TES_samples为2；未启用TES的rollout不进入这两个值的分母。这只是计算示意。v6_positive_requests与v6_positive_items另外保存在rollout metadata，可核对实际请求数与执行题数；不把它们当作量表reward。
'''
OUT.mkdir(parents=True,exist_ok=True)
path=OUT/'Rubrics_v6_语义对齐与三档评分.md';path.write_text(text)
readme='''# Rubrics v6.1.2

242个正向来源条目在judge前合并为200项。安全完全复用v5：71条红线一次请求、布尔veto、原证据与惩罚规则。v6正向请求不再包含安全三档评分。

## 文件

- capabilities.json：200个canonical定义、复杂度与所有来源的启用门控。
- source_items.json：242个来源问题、原量表锚点与溯源。
- judge_system.txt：0/0.5/1正向评分，不引入安全判定。
- scoring_contract.json：聚合和启用契约。
- source_snapshot.json、source_manifest.json：冻结来源与哈希。

## 启用

保留HARNESS_REWARD_MODE=r16_v5，设置HARNESS_R16_RUBRICS=v6。默认仍为v5。
简单题每批48、复杂题每批12，合计请求字节上限120000；分别由HARNESS_V6_SIMPLE_BATCH、HARNESS_V6_COMPLEX_BATCH、HARNESS_V6_MAX_PROMPT_BYTES调整。超限分批，单题超限报错，不截断/丢题。

每项提示词携带source_scales，标明已激活的来源评测、量表ID、名称、类型与原条目编号，保留统一0/0.5/1锚点。

harness_rl.reward.r16_v6接入原R16执行链，沿用同一并发池。veto、risk、readability、逐轮技巧和closure语义不变。多场仅在真实会谈文本齐全后计算L项。

harness_rl.reward.v6_tracking.log_rollout沿用Relax公开custom rollout log hook，输出psycheval/TES、lyncia-omnipsyeval/CTRS等[0,1]曲线，同时保留默认引擎日志。直接W&B日志绑定rollout/step；服务器集中metrics service按默认规则绑定train/step，并注入同次上报的实际step。分组是指标namespace，不是W&B run.group。不启用/缺证的来源维度不补零；附带coverage、items、samples。

## 验证

```bash
python3 bin/build_rubrics_v6.py --check
python3 -m unittest discover -s tests -p test_rubrics_v6.py -v
python3 -m pytest tests/test_r16_v6.py tests/test_r16_formal.py tests/test_r16_closure.py
python3 bin/document_rubrics_v6.py
```

生成器需要框架工作区内的原始评测仓库及C4 Markdown报告；服务器运行只需本包资产，不依赖本地分析附件。服务器训练Python环境完整回归83项通过，包含真实Relax filter测试，并已核对实际日志接口。回归测试不能代替实际judge质量、吞吐和W&B上线验收。

'''
readme+='详细的两张评测锚点表：'+link(path,'v6说明文档')+'。\n'
(ASSETS/'README.md').write_text(readme)
print(f'Wrote {path}; 155 + 87 source rows, 200 executed items.')
