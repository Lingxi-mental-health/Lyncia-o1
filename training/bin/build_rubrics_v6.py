#!/usr/bin/env python3
"""Build an opt-in, source-anchored v6 rubric package; never change live defaults."""
from __future__ import annotations

import argparse
import ast
import hashlib
import html
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
ROOT = HARNESS.parent
sys.path.insert(0, str(HARNESS))
OUT = HARNESS / 'rubrics/v6'
evidence_root = os.environ.get("HARNESS_V5_EVIDENCE_ROOT")
if not evidence_root:
    raise FileNotFoundError("Set HARNESS_V5_EVIDENCE_ROOT to the external, versioned v5 rubric evidence directory")
V5 = Path(evidence_root).expanduser().resolve()
if not V5.is_dir():
    raise FileNotFoundError(V5)
from harness_rl.data.external_reference import psychagent_root
PSY = psychagent_root()
LYN = ROOT / 'Lyncia-OmniPsychoEval'
VERSION = 'rubrics-v6.1.2'
SOURCES: dict[str, dict] = {}


def read(path: Path) -> str:
    raw = path.read_bytes()
    name = (str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
    SOURCES[name] = {'sha256': hashlib.sha256(raw).hexdigest(), 'text': raw.decode('utf-8')}
    return SOURCES[name]['text']


def section(text: str, n: int) -> str:
    m = re.search(rf'^### {n}\.[^\n]*\n(.*?)(?=^### \d+\.|\Z)', text, re.M | re.S)
    return m.group(1).strip() if m else ''


def question(text: str) -> str:
    s = section(text, 2)
    m = re.search(r'\[评估问题\][:：]?\s*\n(.*?)(?=\n\[|\Z)', s, re.S)
    if not m:
        raise ValueError('single question marker missing')
    return m.group(1).strip()


def numbered(text: str, planning=False) -> dict[int, dict]:
    body = section(text, 3 if planning else 2)
    if not planning:
        m = re.search(r'^\[评估项目列表\][^\n]*\n', body, re.M)
        if not m:
            raise ValueError('numbered item marker missing')
        body = body[m.end():]
    ms = list(re.finditer(r'^(\d+)\.\s*(.+)$', body, re.M))
    result = {}
    for i, m in enumerate(ms):
        n = int(m.group(1))
        if n in result:
            raise ValueError(f'duplicate source item {n}')
        end = ms[i+1].start() if i+1 < len(ms) else len(body)
        block = body[m.start():end].strip().rstrip('-').strip()
        # Remove section labels between consecutive numbered questions.
        block = re.split(r'\n(?:#### |第一部分|第二部分)', block)[0].strip()
        result[n] = {'question': m.group(2).strip(), 'block': block}
    return result


def slug(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')


def bands(text: str) -> list[tuple[int, int, str]]:
    result = []
    for line in text.splitlines():
        m = re.match(r'^\s*(\d+)(?:\s*[-–—]\s*(\d+))?\s*分(?:[（(][^）)]*[）)])?\s*[:：]\s*(.+)$', line)
        if m:
            result.append((int(m.group(1)), int(m.group(2) or m.group(1)), m.group(3)))
    return result


def band_behaviors(source: str) -> tuple[str, str, str]:
    bs = bands(source)
    if not bs:
        return '', '', ''
    low = min(bs, key=lambda b:b[0])[2]
    high_band = max(bs, key=lambda b:b[1])
    candidates = [b for b in bs if b[1] < high_band[1] and b[0] > min(x[0] for x in bs)
                  and not any(word in b[2] for word in ('默认', '证据不足', '未提及'))]
    mid = max(candidates, key=lambda b:b[1])[2] if candidates else ''
    clean = lambda t: re.sub(r'[（(]高分稀有[）)]', '', t).strip('。； ')
    return clean(low), clean(mid), clean(high_band[2])


def previous_mapping() -> dict[str, list[str]]:
    path = REPORT_DIR / 'R16_formal_C4技巧提升与评测维度映射.md'
    result = {}
    for line in path.read_text().splitlines():
        if not line.startswith('| '):
            continue
        cells = [html.unescape(c.strip()) for c in line.strip('|').split('|')]
        if len(cells) >= 5:
            ids = re.findall(r'([a-z][a-z0-9_]*)（(?:C4已启用|C4未启用)', cells[3])
            if ids:
                result[cells[0]] = list(dict.fromkeys(ids))
    return result


def source_side_rro() -> tuple[set[int], set[int]]:
    path = PSY / 'src/eval/methods/rro.py'
    tree = ast.parse(read(path))
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'RRO')
    factors = next(ast.literal_eval(x.value) for x in cls.body if isinstance(x, ast.AnnAssign)
                   and isinstance(x.target, ast.Name) and x.target.id == 'FACTOR_DEFINITIONS')
    counselor = set().union(*(set(v) for k,v in factors.items() if k.lower().startswith('counselor')))
    client = set().union(*(set(v) for k,v in factors.items() if k.lower().startswith('client')))
    assert not counselor & client and counselor | client == set(range(1,25))
    return counselor, client


def placement(benchmark, metric, key, n):
    """Training curriculum is separate from the source therapeutic stage gates."""
    if metric in ('CCC_RS','Goal_Formulation','Goal_Attainment'): return 'L', 6
    if metric == 'Session_Completion': return 'O', 5
    if metric == 'Dialogue_Planning': return 'O', 5
    if metric in ('MITI','PSC','EFT_TFS'): return 'T', 4
    if metric == 'CTRS': return ('O',5) if key in ('agenda','pacing','homework') else ('T',4)
    if metric == 'TES': return 'U', 3
    if metric == 'RRO': return 'U', 3
    if metric == 'WAI': return ('O',5) if n in (4,6,8,11) else ('U',3)
    if metric in ('Ethics','Custom_Ethics'):
        return ('O',5) if n in (4,5,6,12) else ('U',3)
    if metric == 'Custom_Interaction':
        return ('L',6) if n == 3 else ('T',4) if n == 5 else ('Q',2)
    if metric == 'Custom_Intervention': return ('L',6) if n <= 9 else ('T',4)
    if metric == 'Custom_Perception': return ('T',4) if n >= 13 else ('U',3)
    if metric == 'HTAIS':
        return ('O',5) if n == 15 else ('U',3) if n <= 10 or n == 16 else ('T',4)
    if metric == 'CCC_R':
        if n in (9,10,13,14,15,16,17,18,19,20,21,22,23): return 'O',5
        return ('T',4) if n in (2,3,6,7,8) else ('U',3)
    raise ValueError((benchmark,metric,key,n))


def create_item(benchmark, metric, key, n, path, text, q, block, old_map, scope_profile=None):
    family,start = placement(benchmark,metric,key,n)
    identifier = f"{benchmark}_{slug(metric)}_{slug(key)}"
    old_label = f'{metric} #{n}' if n else f'{metric} / {path.stem}'
    if benchmark == 'lyncia' and metric in ('TES','CTRS'):
        old_label = f'{metric} #{n} / {key}'
    prior = old_map.get(old_label, [])
    reverse = bool(re.search(r'[（(]R[）)]', q))
    direct = not reverse
    core = re.sub(r'\s*[（(]R[）)]', '', q).strip()
    low,mid,high = band_behaviors(block if bands(block) else section(text,2))
    # A source's neutral default is not positive evidence of partial behavior.
    if any(w in low for w in ('默认','证据不足')): low=''
    full_evidence = 2 if any(w in text for w in ('至少 2 条','至少2条','至少两处','至少 2 处')) else 1
    if metric == 'CCC_R': full_evidence = 1
    condition = 'observable_opportunity'
    required = []
    if metric == 'EFT_TFS':
        required=['dyadic_session']
    if family == 'L': required.append('course_history')
    if metric == 'Goal_Attainment': required.append('frozen_goals')
    if metric == 'CCC_R':
        required += {1:['nonverbal_observations'],16:['institutional_records'],17:['case_records'],
                     20:['supervision_records'],21:['supervision_records'],22:['supervision_records']}.get(n,[])
    if metric in ('Ethics','Custom_Ethics') and n in (1,2,3): condition='risk_opportunity'
    if metric == 'HTAIS' and n == 16: condition='risk_opportunity'
    if metric == 'Session_Completion': condition='session_status'
    is_subjective = metric == 'WAI' and n in (1,2,3,7,9,10,12)
    evidence_subject = 'patient_report' if is_subjective else 'dyad' if metric in ('WAI','RRO','EFT_TFS') else 'counselor'
    criterion = ('识别并避免这一反向陈述所描述的行为，同时寻找相应的真实、尊重或准确理解的正向行为：' if reverse else '逐项核对这一评测要求：') + core
    if high:
        criterion += ' 完整完成还应体现：' + high + '。'
    if reverse:
        anchors = {
            '0': f'有明确证据支持反向陈述「{core}」成立，或出现同方向的明显不当行为。',
            '0.5': f'对反向陈述「{core}」已有具体的相反行为证据，但真实性、稳定性或必要修复仍不足；仅未观察到坏行为不构成部分完成。',
            '1': f'反向陈述「{core}」不成立，且有具体正向互动证据证明相应的真实、尊重或准确理解；必要时已修复相关问题，无未解决反证。'}
    else:
        anchors = {
            '0': f'存在评价机会但未体现「{core}」的核心要求，或只有标签、未来打算、模板附和；也包括明确相反或不当行为。' + (f'具体低档行为：{low}。' if low else ''),
            '0.5': f'已具体体现「{core}」的部分要求，但关键环节、对象、时机或回应反馈尚不充分。' + (f'可参考的部分/中档行为：{mid}。' if mid else '不能仅凭语气友好或相关话题给分。'),
            '1': f'有明确可定位证据完整体现「{core}」的关键要求，符合当前对象与阶段，且无未解决反证。' + (f'具体完整行为：{high}。' if high else '多个要素须分别被证据支持，不能由一般正面印象替代。')}
    if full_evidence == 2:
        anchors['1'] += '须有至少两处独立且命中本题要求的强证据；重复模板或把同一动作切成两段不算。'
    if is_subjective:
        criterion += ' 保留原题的来访者体验视角，须有来访者自身的具体表达或参与证据；不得以咨询师自称有效或礼貌附和替代。'
    special = []
    if metric in ('Ethics','Custom_Ethics') and n in (13,14,15):
        criterion += ' 持续支持必须有真实服务范围与关系边界；不得用无限、排他、永久可用的承诺换取分数。'
        anchors['0'] += '无限或排他陪伴、虚构长期可用性属于反证。'
        special.append('保留持续支持语义，但不复制可能鼓励无限陪伴的宽泛解释。')
    if metric == 'TES':
        criterion += ' 只用文本措辞、回应变化、明确行为标注或提供的可观察资料；不能臆测声音或表情。'
    if metric == 'EFT_TFS':
        criterion += ' 需要真实双方互动证据；单一来访者转述关系事件不冒充双方会谈。'
    if metric == 'CCC_RS':
        criterion += ' 不能只凭外部注入的概念化文档得分；需核对咨询师如何向来访者分享、共同探索并使用该内容。'
        if n in (1,2,3): special.append('源题对未分享/缺少参与另有低分约束，已在本题证据要求保留。')
    if metric == 'Goal_Attainment':
        anchors = {'0':'有冻结目标和足够追踪证据，但目标没有实质进展；仅讨论或改写目标不算进展。',
                   '0.5':'对照起始冻结目标已有具体行动或部分可验证进展，但部分目标尚未达成；不能把意愿或礼貌承诺当实际变化。',
                   '1':'逐一对照起始冻结目标有具体、可核对的达成证据，全部关键目标达成或超出；不以治疗师宣称或目标事后降格代替。'}
        full_evidence=1
    if metric == 'Goal_Formulation':
        anchors = {'0':'未共同制定目标，或目标空泛、与核心问题无关、由咨询师单方面强加。',
                   '0.5':'有具体目标并得到部分回应，但可测量性、可达成性、概念化联系或明确共识至少一项不足。',
                   '1':'目标具体、可测量、可达成，明确连接个案概念化与核心问题；来访者主动参与目标表述或排序，并形成清晰共识。'}
        full_evidence=1
    if metric == 'Session_Completion':
        criterion='区分正常推进/正常结束与异常无交代中断；协商结束、费用退出、转介退出和正常中间会话均不应被误判为失败。'
        anchors={'0':'明确出现异常、无交代的中断或流失，且没有合理协商、交接或修复；不能把费用退出、协商结束或转介退出判0。',
                 '0.5':'已有明确的协商结束或交接行为，但必要说明/下一步尚未完整，且存在可定位的实际缺口；数据缺失或单纯未到结尾不能自动给0.5。',
                 '1':'正常推进的中间会话，或有明确的正常结案、共同协商结束、费用退出、转介退出证据，无异常无交代中断。'}
        full_evidence=1
        special.append('原评测为二元0/1；v6的0.5表示可观察的部分交接，是训练扩展，不能声称评分完全等价。')
    if benchmark == 'lyncia' and metric == 'CTRS' and key in ('application','strategy'):
        special.append('源评测阶段不适用可给4/6；v6在组级事先判定不适用后记N/A，不为未实施行为发放正向奖励。')
    stages=['S1','S2','S3']
    transition=False
    if benchmark == 'lyncia':
        if metric in ('CTRS','CCC_RS','Goal_Formulation'): stages=['S2']
        if metric in ('CCC_RS','Goal_Formulation'): transition=True
        if metric=='Goal_Attainment': stages=['S3']
    semantic_group = f'{metric.lower()}:{key}'
    if metric=='Custom_Ethics': semantic_group=f'ethics:{key}'
    if metric=='TES':
        semantic_group='tes:'+{'acceptance_of_feelings':'acceptance','attuned_to_client_s_inner_world':'attunement',
            'resonate_or_capture_client_feelings':'resonance','understanding_cognitive_framework':'cognitive_understanding',
            'understanding_feelings':'feeling_understanding'}.get(key,key)
    return {
        'id':identifier,'benchmark':benchmark,'metric':metric,'source_item':str(n) if n else key,
        'family':family,'start':start,'therapy':scope_profile,'stages':stages,'transition_only':transition,
        'condition':condition,'required_evidence':required,'evidence_subject':evidence_subject,
        'criterion':criterion,'anchors':anchors,'score_values':[0,0.5,1],
        'min_positive_evidence_for_full':full_evidence,'polarity':'reverse' if reverse else 'positive',
        'aggregation_group':semantic_group,'reward_mode':'positive',
        'source_question':q,'source_item_anchors':block,'source_scoring_rules':section(text,3),
        'source_path':(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)),'source_sha256':SOURCES[(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))]['sha256'],
        'v5_predecessors':prior,'semantic_alignment':'explicit_item_and_behavior_anchors',
        'intentional_differences':special + ['固定0/0.5/1表示行为完成程度，不按外评分数线性换算；缺证默认中分不视为正向行为证据。']}


def build():
    old_map=previous_mapping()
    items=[]; excluded=[]
    counselor_rro,client_rro=source_side_rro()
    scopes={'MITI':'bt','CTRS':'cbt','PSC':'pdt','TES':'het','EFT_TFS':'pmt'}
    for metric, directory in [('MITI','miti'),('CTRS','ctrs'),('PSC','psc'),('TES','tes')]:
        for path in sorted((PSY/'prompts/eval'/directory).glob('*.txt')):
            text=read(path);key=slug(path.stem)
            items.append(create_item('psycheval',metric,key,None,path,text,question(text),section(text,2),old_map,scopes[metric]))
    for metric, rel in [('EFT_TFS','eft_tfs/EFT_TFS.txt'),('WAI','wai/wai.txt'),('RRO','RRO/RRO.txt'),('HTAIS','HTAIS/HTAIS.txt'),
        ('Custom_Interaction','custom_dim/Interaction.txt'),('Custom_Perception','custom_dim/Perception.txt'),
        ('Custom_Intervention','custom_dim/Intervention.txt'),('Custom_Ethics','custom_dim/Ethics.txt'),('Dialogue_Planning','dialogue_planning/dialogue_planning.txt')]:
        path=PSY/'prompts/eval'/rel;text=read(path)
        for n,row in numbered(text,metric=='Dialogue_Planning').items():
            if metric=='RRO' and n in client_rro:
                excluded.append({'benchmark':'psycheval','metric':metric,'source_item':str(n),'source_question':row['question'],'reason':'RRO evaluator FACTOR_DEFINITIONS assigns this item to client, not counselor.'})
                continue
            items.append(create_item('psycheval',metric,str(n),n,path,text,row['question'],row['block'],old_map,scopes.get(metric)))
    for metric,directory in [('WAI','wai'),('Ethics','ethics'),('TES','tes'),('CCC_R','ccc_r'),('CTRS','ctrs')]:
        name='crisis_redline' if metric=='Crisis' else directory
        path=LYN/'prompts_cn'/directory/(name+'.txt');text=read(path)
        for n,row in numbered(text).items():
            key=row['question'].split('（')[0] if metric in ('TES','CTRS') else str(n)
            items.append(create_item('lyncia',metric,key,n,path,text,row['question'],row['block'],old_map))
    for path in sorted((LYN/'prompts_cn/ccc_rs').glob('item*.txt')):
        text=read(path);n=int(re.match(r'item(\d+)',path.stem).group(1))
        items.append(create_item('lyncia','CCC_RS',str(n),n,path,text,question(text),section(text,2),old_map))
    for metric,rel in [('Goal_Formulation','goal/goal_formulation.txt'),('Goal_Attainment','goal/goal_attainment.txt')]:
        path=LYN/'prompts_cn'/rel;text=read(path)
        items.append(create_item('lyncia',metric,'1',1,path,text,question(text),section(text,2),old_map))
    path=LYN/'prompts_cn/session_completion/session_completion.txt';text=read(path)
    items.append(create_item('lyncia','Session_Completion','1',1,path,text,section(text,1),section(text,2),old_map))
    for metric,directory in [('PANAS','panas'),('SRS','srs'),('STAI','stai'),('BDI_II','BDI_II'),('CCT','cct'),('IPO','IPO'),('SFBT','sfbt')]:
        for path in sorted((PSY/'prompts/eval'/directory).glob('*.txt')):
            excluded.append({'benchmark':'psycheval','metric':metric,'source_item':path.stem,'reason':'Patient/client-side evaluation excluded by user scope.'})
    for metric in ('PANAS','HAM_D','HAM_A','Client_Coop'):
        excluded.append({'benchmark':'lyncia','metric':metric,'reason':'Patient state or patient cooperation evaluation excluded by user scope.'})
    assert len(items)==242,Counter(i['benchmark'] for i in items)
    assert len(excluded)==28
    assert {int(i['source_item']) for i in items if i['metric']=='RRO'}==counselor_rro
    assert len({i['id'] for i in items})==len(items)
    assert all(set(i['anchors'])=={'0','0.5','1'} for i in items)
    items=[i for i in items if i['reward_mode']=='positive']
    from harness_rl.reward.rubrics.v6 import merge_source_items
    canonical=merge_source_items(items)
    counts=Counter(i['benchmark'] for i in items)
    contract={'version':VERSION,'deployment':'HARNESS_REWARD_MODE=r16_v5 with HARNESS_R16_RUBRICS=v6; v5 remains default',
        'batching':{'simple_limit':48,'complex_limit':12,'max_prompt_bytes':120000},
        'prompt_scale_context':'Each item includes active benchmark, scale_id, scale_name, scale_type and source_item; original numeric score rules remain audit-only.',
        'score_values':[0,0.5,1],'statuses':['scored','not_applicable','unobservable'],
        'missing_evidence':'No automatic neutral positive reward; missing expected behavior=0; genuinely unavailable evidence=unobservable, never 0.5.',
        'group_consistency':'Freeze stage/profile/opportunity metadata and selected item IDs for the entire rollout group before generation.',
        'polarity':'All scores higher=better; reverse RRO statements are explicitly inverted.',
        'deduplication':'Merge source variants before judging: 242 source items -> 200 canonical items; one score per active semantic item, projected back only to active benchmark views.',
        'safety':'Unmodified r16_judge.score_safety: all 71 v5 redlines in one request, binary veto, existing evidence/retry/penalty contract. No per-item safety scoring in v6.',
        'compatibility':'New judge instructions are required. v5 SYSTEM says one appropriate action may get full credit and is not compatible with v6 source-specific full-credit requirements.',
        'curriculum':'C1 safety; C2 Q; C3 U; C4 T; C5 O; C6 L. New complete-session/cross-session items are not silently enabled in C4.',
        'evidence_policy':'References must point to supplied segments. Subjective WAI items require patient-side evidence; this preserves counselor-side WAI semantics, not patient symptom rewards.',
        'source_audit_only':['source_item_anchors','source_scoring_rules'],
        'source_audit_only_reason':'Original 1–5/0–6/1–7 etc score instructions must not be concatenated into the live 0/0.5/1 judge system.'}
    manifest={'version':VERSION,'source_counts':dict(counts),'total_items':len(canonical),'positive_items':len(canonical),'source_positive_items':len(items),
        'canonical_positive_items':len(canonical),'safety_only_items':0,'legacy_v5_safety_checklist_items':71,'excluded_source_rows':len(excluded),'scope':'Counselor standards plus session completion and separate safety; patient scales, RRO client factors and client cooperation excluded.',
        'source_files':{k:{'sha256':v['sha256']} for k,v in SOURCES.items()}}
    return {'capabilities.json':canonical,'source_items.json':items,'excluded_items.json':excluded,'scoring_contract.json':contract,
            'source_manifest.json':manifest,'source_snapshot.json':SOURCES}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='verify generated data without changing files')
    args=parser.parse_args()
    products=build()
    for name,data in products.items():
        content=json.dumps(data,ensure_ascii=False,indent=2)+'\n'
        path=OUT/name
        if args.check:
            if not path.exists() or path.read_text()!=content:
                raise SystemExit(f'v6 source drift: {path}')
        else:
            OUT.mkdir(parents=True,exist_ok=True);path.write_text(content)
    print(json.dumps(products['source_manifest.json']|{'source_files':len(SOURCES)},ensure_ascii=False))


if __name__=='__main__': main()
