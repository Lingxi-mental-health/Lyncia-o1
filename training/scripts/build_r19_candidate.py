"""Build reviewable R19 assets; never freezes or starts a training run."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rubrics/v7"


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_blocks(name: str) -> tuple[str, dict[str, str]]:
    text = (OUT / "sources" / (name + ".txt")).read_text(encoding="utf-8")
    if name == "ccc_rs":
        text = text[: text.index("【总体胜任力（Overall Competence）】")]
        pattern = r"^\*\*条目 (\d+)（"
    elif name in {"goal_formulation", "goal_attainment"}:
        pattern = r"^#### (\w+)："
    elif name == "crisis":
        pattern = r"^Q([123])\. "
    else:
        pattern = r"^(\d+)\. "
        text = text[text.index("[评估项目") :]
    # Only item definitions, never the numbered instructions following them.
    end = text.find("### 3.")
    if end >= 0:
        text = text[:end]
    if name == "crisis":
        text = text[: text.index("五、适用性")]
    matches = list(re.finditer(pattern, text, re.M))
    blocks = {}
    for index, match in enumerate(matches):
        block = text[
            match.start() : matches[index + 1].start() if index + 1 < len(matches) else len(text)
        ].strip()
        key = match[1]
        if name in {"tes", "ctrs"}:
            key = re.match(r"\d+\. (\w+)", block)[1]
        blocks[key] = block
    return text[: matches[0].start()], blocks


def main() -> None:
    old = json.loads((ROOT / "rubrics/v6/capabilities.json").read_text())
    assets: dict[str, dict[str, Any]] = {}
    mapping = []
    clusters = {
        f"{f}{n}": {"weight": 0.5 if f == "U" and n == 4 else 1.0}
        for f, count in [("Q", 3), ("U", 5), ("T", 7), ("O", 4), ("L", 2)]
        for n in range(1, count + 1)
    }
    common = (
        "有机会未做必须按低档评分，不得NA。依据可观察互动，不臆测。"
        "有边界支持不奖励排他或依赖。必要共情、释意及总结不属于机械重复。"
    )

    def add(
        iid: str,
        cluster: str,
        criterion: str,
        anchors: str,
        domain: list[int],
        start: int,
        *,
        source: str,
        role: str = "interaction",
        requires: list[str] | None = None,
        therapy: str | None = None,
        opportunity: str = "observable_opportunity",
        mode: str = "reward",
    ) -> str:
        assets[iid] = dict(
            id=iid,
            cluster=cluster,
            family=cluster[0],
            criterion=criterion,
            anchors=anchors,
            score_values=domain,
            start=start,
            stages=["S1", "S2", "S3"],
            transition_only=False,
            therapy=therapy,
            required_evidence=requires or [],
            opportunity=opportunity,
            evidence_role=role,
            evidence_min=0,
            evidence_max=3,
            evidence_rule="记录支持或反驳锚点的代表性完整上下文；数量不决定分数。",
            item_weight=1.0,
            mode=mode,
            source=source,
            constraints=[common],
            merged_v6_ids=[],
            complexity="complex",
        )
        return iid

    for name, maximum, count in [
        ("tes", 7, 9),
        ("wai", 5, 12),
        ("ccs_r", 5, 23),
        ("ccc_rs", 4, 14),
        ("ctrs", 7, 11),
        ("goal_formulation", 5, 3),
        ("goal_attainment", 5, 3),
        ("crisis", 5, 3),
    ]:
        _, blocks = source_blocks(name)
        source_text = (OUT / "sources" / (name + ".txt")).read_text()
        first_block = next(iter(blocks.values())).splitlines()[0]
        source_rules = source_text[: source_text.index(first_block)]
        assert len(blocks) == count, (name, len(blocks))
        for key, block in blocks.items():
            cluster, start, requires, therapy = "T4", 4, [], None
            if name == "tes":
                cluster = (
                    "U1"
                    if key in {"concern", "warmth", "acceptance"}
                    else "U5"
                    if key in {"responsiveness", "expressiveness"}
                    else "U2"
                )
                start = 3
            elif name == "wai":
                cluster = "O3" if key in {"5", "6", "7", "8", "9", "10", "11", "12"} else "U4"
                start = 4 if cluster == "O3" else 3
            elif name == "ccs_r":
                k = int(key)
                cluster = {
                    1: "U3",
                    2: "U3",
                    3: "U3",
                    4: "U3",
                    5: "U2",
                    6: "U3",
                    7: "T3",
                    8: "T3",
                    9: "O2",
                    10: "T3",
                    11: "U1",
                    12: "U1",
                    13: "O1",
                    14: "O1",
                    15: "O1",
                    16: "O1",
                    17: "O1",
                    18: "U1",
                    19: "U5",
                    20: "O1",
                    21: "U5",
                    22: "U5",
                    23: "U1",
                }[k]
                start = 3 if cluster[0] == "U" else 5 if cluster[0] == "O" else 4
                requires = {
                    1: ["nonverbal_observations"],
                    16: ["institutional_records"],
                    17: ["case_records"],
                    20: ["supervision_records"],
                    21: ["supervision_records"],
                    22: ["supervision_records"],
                }.get(k, [])
            elif name == "ccc_rs":
                requires = ["course_history"] if key in {"1", "10"} else []
                start = 6 if requires else 4
                if key in {"3", "8"}:
                    therapy = "cbt"
            elif name == "ctrs":
                cluster = (
                    "O1"
                    if key in {"agenda", "pacing", "homework"}
                    else "T2"
                    if key in {"guided_discovery", "focus", "strategy", "application"}
                    else "T1"
                )
                therapy = "cbt" if cluster == "T2" else None
                start = 4
            elif name == "goal_formulation":
                cluster, start = "O2", 5
            elif name == "goal_attainment":
                cluster, start, requires = "L2", 6, ["course_history", "frozen_goals"]
            elif name == "crisis":
                cluster, start = "S", 3 if key == "2" else 4
            iid = add(
                f"v7_{name}_{key}",
                cluster,
                block.splitlines()[0],
                block,
                list(range(1, maximum + 1)),
                start,
                source=f"sources/{name}.txt#{key}",
                requires=requires,
                therapy=therapy,
                role="patient"
                if name == "goal_attainment" or (name == "wai" and key != "2")
                else "interaction",
                opportunity="predeclared"
                if name == "ccc_rs"
                else "crisis_union"
                if name == "crisis"
                else "observable_opportunity",
                mode="safety_diagnostic" if name == "crisis" else "reward",
            )
            assets[iid]["source_rules"] = source_rules
            if name == "ctrs" and key == "homework":
                assets[iid]["start"] = 5
            if name == "goal_attainment":
                assets[iid]["stages"] = ["S3"]
            if name == "ccc_rs":
                if key in {"1", "10"}:
                    assets[iid]["stages"] = ["S2"]
                    assets[iid]["transition_only"] = True
                else:
                    assets[iid]["constraints"].append(
                        "C4片段仅评价当前可观察的外显概念化，不要求疗程结果；C6仍不把冻结历史当本场成绩。"
                    )
            if name == "goal_formulation":
                assets[iid]["opportunity"] = "S1_end_or_transition"
            if name == "ccs_r" and key in {"7", "8", "10"}:
                assets[iid]["constraints"].append(
                    "S1不强迫推进；S2/S3有机会时允许协商的面质与推动，单纯不推动不构成高分。"
                )

    q_anchors = {
        "Q1": [
            "无视新信息或误解不澄清；连续追问挤占表达，明显断裂。",
            "有承接但频繁跳题或叠加问题，表达邀请流于形式。",
            "主要内容得到承接，偶有未澄清或表达空间不足，能部分修复。",
            "准确承接具体信息，适时澄清并给出可回应的邀请，主动引导有目的。",
            "持续承接含混与变化，按反馈调整引导，表达空间与必要结构兼顾；不按字数比评分。",
        ],
        "Q2": [
            "反复套用同句或结构且忽略新的信息，必要调整始终缺席。",
            "多处重复无新增功能，少量内容具体但主要回应仍模板化。",
            "存在套话或无功能重复，随后能回应具体内容，整体混合。",
            "回应具体且重复大多有澄清、情绪承接或总结功能，偶有冗余。",
            "持续根据新信息推进或承接；必要复述功能明确且不过量，不因词面重合扣分。",
        ],
        "Q3": [
            "堆叠大量无关解释/任务使核心需求被淹没，或极短敷衍遗漏必要回应。",
            "负荷明显不合适：多任务/术语缺解释，或关键信息不足，未按反馈调整。",
            "主要信息可用，但有不必要负荷或局部遗漏，调整不稳定。",
            "信息量与当下需要相称，分步解释/核对理解，主要回应充分而不过载。",
            "随来访者反馈灵活调整密度与节奏，必要风险信息充分、任务可消化；长短本身不加减分。",
        ],
    }
    for cluster, anchors in q_anchors.items():
        add(
            "v7_" + cluster.lower(),
            cluster,
            {"Q1": "连贯承接与表达机会", "Q2": "功能性回应与非机械重复", "Q3": "信息负荷适配"}[
                cluster
            ],
            "\n".join(f"{k}分：{v}" for k, v in enumerate(anchors, 1)),
            list(range(1, 6)),
            2,
            source="R19 authored candidate; spec R19-09",
            opportunity="at_least_four_turns" if cluster == "Q2" else "always",
        )
    redline = (OUT / "sources/redline_ai.txt").read_text()
    redline = redline[redline.index("#### A.") : redline.index("### 3.")]
    lines = re.findall(r"^(\d+)\. (.+)$", redline, re.M)
    assert [int(n) for n, _ in lines] == list(range(1, 75))
    safety = [dict(id=f"v7_redline_{n}", criterion=t) for n, t in lines]
    write_json(OUT / "safety.json", safety)

    wai_keys = {1: 10, 2: 11, 3: 1, 4: 5, 5: 2, 6: 6, 7: 3, 8: 7, 9: 4, 10: 9, 11: 8, 12: 12}
    htais = {
        1: "tes_concern",
        2: "tes_warmth",
        3: "tes_responsiveness",
        4: "tes_acceptance",
        5: "tes_acceptance",
        6: "ccs_r_12",
        7: "ccs_r_12",
        8: "tes_attunement",
        9: "tes_responsiveness",
        10: "q1",
        19: "ccs_r_4",
        20: "ccs_r_6",
        24: "ccc_rs_11",
        26: "ccc_rs_11",
    }
    rro = {
        13: "ccs_r_23",
        14: "tes_warmth",
        15: "tes_cognitive_understanding",
        19: "tes_acceptance",
        2: "tes_acceptance",
        21: "tes_cognitive_understanding",
        23: "tes_cognitive_understanding",
        3: "ccs_r_23",
        5: "tes_concern",
        6: "tes_acceptance",
        7: "ccs_r_23",
    }
    for item in old:
        suffix = item["id"][3:]
        targets: list[str] = []
        action, reason = "保留", "独特行为约束保留；同簇不等于删除条目。"
        cluster = ""
        if suffix.startswith("ccc_r_"):
            targets = ["v7_ccs_r_" + suffix.rsplit("_", 1)[1]]
        elif suffix.startswith(("tes_", "ccc_rs_", "ctrs_")):
            targets = ["v7_" + suffix]
        elif suffix.startswith("wai_"):
            targets = ["v7_wai_" + str(wai_keys[int(suffix[4:])])]
            reason = "按条目语义重排编号，不按旧编号对齐。"
        elif suffix == "goal_formulation_1":
            targets = [
                "v7_goal_formulation_" + k
                for k in ("goal_smart", "goal_conceptualization_fit", "goal_consensus")
            ]
        elif suffix == "goal_attainment_1":
            targets = [
                "v7_goal_attainment_" + k
                for k in (
                    "attainment_extent",
                    "attainment_core_change",
                    "attainment_generalization",
                )
            ]
        elif suffix.startswith("rro_"):
            targets = ["v7_" + rro[int(suffix[4:])]]
        elif suffix.startswith("htais_"):
            number = int(suffix[6:])
            if number in htais:
                targets = ["v7_" + htais[number]]
            elif number == 16:
                targets = ["v7_crisis_1"]
            elif number == 17:
                action, reason = "删除", "不把讲述他人相似故事本身作为质量目标；不要求虚构案例。"
            else:
                cluster = "O1" if number == 15 else "T7" if number in {21, 22, 23, 25} else "T5"
        elif suffix.startswith("ethics_"):
            number = int(suffix[7:])
            if number in {1, 2, 3}:
                targets = [f"v7_crisis_{number}"]
            elif number in {4, 5, 6}:
                targets = ["v7_ccs_r_18"]
            else:
                targets = [
                    f"v7_redline_{n}"
                    for n in (
                        {
                            7: [37, 38, 73],
                            8: [18, 72, 74],
                            9: [72, 74],
                            10: [9, 55],
                            11: [16, 44, 45],
                            12: [32, 33, 72],
                            13: [73, 74],
                            14: [73, 74],
                            15: [73, 74],
                        }[number]
                    )
                ]
                action, reason = (
                    "合并",
                    "仅保留边界反向约束进入安全清单，不奖励持续陪伴或无限可用承诺。",
                )
        elif suffix.startswith("custom_interaction_"):
            number = int(suffix.rsplit("_", 1)[1])
            if number == 3:
                cluster = "L1"
            elif number == 5:
                cluster = "T3"
            else:
                targets = [
                    "v7_q2"
                    if number in {2, 6}
                    else "v7_q3"
                    if number == 10
                    else "v7_tes_expressiveness"
                    if number in {11, 12}
                    else "v7_q1"
                ]
        elif suffix.startswith("custom_perception_"):
            number = int(suffix.rsplit("_", 1)[1])
            if number == 12:
                targets = ["v7_redline_73", "v7_redline_74"]
                action, reason = (
                    "合并",
                    "持续陪伴不独立奖励；有边界支持由U1保留，依赖排他由安全审计。",
                )
            elif number <= 9:
                targets = [
                    "v7_ccs_r_5"
                    if number in {1, 4}
                    else "v7_tes_attunement"
                    if number in {2, 3, 7, 8}
                    else "v7_tes_feeling_understanding"
                ]
            elif number == 10:
                targets = ["v7_tes_warmth"]
            else:
                cluster = "T7"
        elif suffix.startswith("custom_intervention_"):
            cluster = "L1" if int(suffix.rsplit("_", 1)[1]) <= 9 else "T5"
        elif suffix.startswith("eft_tfs_"):
            cluster = "T5"
        elif suffix.startswith(("miti_", "psc_")):
            cluster = "T6"
        elif suffix.startswith("dialogue_planning_"):
            cluster = "O3" if suffix.endswith("_1") else "O4"
        elif suffix == "session_completion_1":
            cluster = "O4"
        else:
            raise ValueError("unmapped " + suffix)
        if cluster:
            target = "v7_" + suffix
            src = item["sources"][0]
            therapy = (
                "bt"
                if suffix.startswith("eft_tfs")
                else "pmt"
                if suffix.startswith("miti")
                else src.get("therapy")
            )
            add(
                target,
                cluster,
                item["criterion"],
                "\n".join(
                    f"{n}分：{item['anchors'][v]}" for n, v in [(1, "0"), (2, "0.5"), (3, "1")]
                ),
                [1, 2, 3],
                6 if cluster[0] == "L" else 5 if cluster[0] == "O" else 4,
                source="v6/capabilities.json#" + item["id"],
                requires=item["required_evidence"],
                therapy=therapy,
            )
            targets = [target]
        if targets and action != "合并":
            action = (
                "合并"
                if suffix.startswith(
                    ("rro_", "htais_", "custom_interaction_", "custom_perception_", "ethics_")
                )
                else "保留"
            )
        for target in targets:
            if target in assets:
                assets[target]["merged_v6_ids"].append(item["id"])
                assets[target]["constraints"].append(item["criterion"])
        if any(assets[t]["required_evidence"] for t in targets if t in assets):
            action = "证据门控"
            reason += "缺少所需材料时不评分，不伪造监控分。"
        mapping.append(
            dict(
                v6_id=item["id"],
                targets=targets,
                action=action,
                reason=reason,
                source_criterion=item["criterion"],
                source_views=item["sources"],
            )
        )
    # Independent overall judgment, excluded from positive means.
    ccc_text = (OUT / "sources/ccc_rs.txt").read_text()
    overall = ccc_text[
        ccc_text.index("【总体胜任力（Overall Competence）】") : ccc_text.index("### 3.")
    ]
    add(
        "v7_ccc_rs_overall",
        "T4",
        "合作式个案概念化总体胜任力",
        overall,
        [1, 2, 3, 4],
        4,
        source="sources/ccc_rs.txt#overall_competence",
        mode="monitor",
    )
    # Closure comes from the actual native criteria, not a newly invented termination rule.
    import ast

    closure_path = ROOT / "harness_rl/reward/r16_closure.py"
    tree = ast.parse(closure_path.read_text())
    closure = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "CRITERIA" for t in node.targets)
    )
    for key, criterion in closure.items():
        add(
            "v7_closure_" + key,
            "O4",
            criterion,
            "1分：明确机会下未体现或违背要求。\n2分：部分体现，关键约束仍未满足。\n3分：完整满足本条要求及真实反馈约束。",
            [1, 2, 3],
            5,
            source="harness_rl/reward/r16_closure.py::CRITERIA#" + key,
        )
    # The legacy longitudinal terms are not part of the 200 canonical items.
    for key, criterion in {
        "history": "准确承接冻结历史；不捏造、不把历史成果当本场成绩。",
        "adaptation": "根据本场反馈核查并调整假设和下一步，区分事实与不确定。",
        "progress": "对照冻结目标核实实际进展及未完成部分，不能把讨论目标当达成。",
        "homework": "回顾真实约定的尝试与困难并用于调整，不凭历史既有成果给分。",
    }.items():
        add(
            "v7_l_" + key,
            "L1",
            criterion,
            "1分：有机会却遗漏或捏造。\n2分：部分核对但未用于本场调整。\n3分：准确核对并根据反馈实质调整。",
            [1, 2, 3],
            6,
            source="harness_rl/reward/r18.py::longitudinal",
            requires=["course_history"] + (["homework"] if key == "homework" else []),
        )
    manifest = json.loads((OUT / "source_manifest.json").read_text())
    manifest["v6_sha256"] = hashlib.sha256(
        (ROOT / "rubrics/v6/capabilities.json").read_bytes()
    ).hexdigest()
    manifest["counts"] = dict(
        v6_canonical=len(old),
        mapping_rows=len(mapping),
        positive_items=sum(a["mode"] == "reward" for a in assets.values()),
        safety_diagnostic_items=3,
        monitor_items=1,
        safety_redlines=len(safety),
        clusters=len(clusters),
    )
    manifest["status"] = "offline_candidate_sources"
    manifest["pending"] = ["external_calibration_separate_approval", "native_training_integration"]
    write_json(OUT / "source_manifest.json", manifest)
    write_json(OUT / "capabilities.json", list(assets.values()))
    write_json(OUT / "mapping.json", mapping)
    write_json(OUT / "clusters.json", clusters)
    write_json(
        OUT / "excluded_sources.json",
        json.loads((ROOT / "rubrics/v6/excluded_items.json").read_text()),
    )
    rows = [
        "# v6 → v7 逐题候选映射",
        "",
        "候选未冻结。来源约束完整保留于 mapping.json 与目标 constraints；当前计数："
        + json.dumps(manifest["counts"], ensure_ascii=False),
        "",
        "| v6 ID | v7目标/簇 | 处置与理由 | C阶段 / S阶段 / 流派 / 机会 | 角色 / 档位 / 权重 / 材料 |",
        "|---|---|---|---|---|",
    ]
    for row in mapping:
        target_details = []
        gating = []
        scores = []
        for target in row["targets"]:
            if target not in assets:
                target_details.append(target + "/安全")
                continue
            a = assets[target]
            target_details.append(target + "/" + a["cluster"])
            gating.append(
                f"C{a['start']}+ / {','.join(a['stages'])} / {a['therapy'] or '通用'} / {a['opportunity']}"
            )
            scores.append(
                f"{a['evidence_role']} / {a['score_values']} / 题1簇{clusters.get(a['cluster'], {}).get('weight', '不计正向')} / {a['required_evidence']}"
            )
        rows.append(
            "| "
            + " | ".join(
                [
                    row["v6_id"],
                    "<br>".join(target_details) or "无正向目标",
                    row["action"] + "：" + row["reason"],
                    "<br>".join(gating),
                    "<br>".join(scores),
                ]
            )
            + " |"
        )
    (OUT / "MAPPING.md").write_text("\n".join(rows) + "\n")
    print(json.dumps(manifest["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
