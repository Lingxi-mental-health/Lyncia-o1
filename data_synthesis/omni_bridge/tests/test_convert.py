"""convert.py 单测：合成 result.json → omnieval dataset 目录格式。

可直接跑：python -m data_pipeline.omni_bridge.tests.test_convert
或 pytest：pytest data_pipeline/omni_bridge/tests/test_convert.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# 允许 `python data_pipeline/omni_bridge/tests/test_convert.py` 直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from data_pipeline.omni_bridge.convert import (  # noqa: E402
    build_transcript,
    convert_experiment_result,
    resolve_visitor_key,
)

SAMPLE = {
    "experiment_name": "demo_exp",
    "config": {"profile_id": None, "mode": "free_practice"},
    "sessions": [
        {
            "session_index": 0,
            "cbt_user_id": "sim_1782276954",
            "total_turns": 2,
            "turns": [
                {"turn_number": 1, "patient_message": "叫我明山就可以。",
                 "therapist_message": "好的，明山，\n很高兴认识你。"},
                {"turn_number": 2, "patient_message": "我最近压力很大。",
                 "therapist_message": ""},   # 结束轮，无咨询师回应
            ],
        },
        {
            "session_index": 1,
            "cbt_user_id": "sim_1782276954",
            "total_turns": 1,
            "turns": [
                {"turn_number": 1, "patient_message": "第二次咨询开始。",
                 "therapist_message": "欢迎回来。"},
            ],
        },
    ],
}


def test_visitor_key_sanitizes_underscore():
    key = resolve_visitor_key(SAMPLE)
    # id 段取 cbt_user_id 且去下划线；name 段取 experiment_name（name 段允许下划线）
    assert key == "visitor-sim1782276954_demo_exp", key
    # id 段（visitor- 与首个 _ 之间）不得含下划线，否则 omnieval _VISITOR_RE 会错切
    id_seg = key[len("visitor-"):].split("_", 1)[0]
    assert "_" not in id_seg, id_seg


def test_build_transcript_order_and_oneline():
    t = build_transcript(SAMPLE["sessions"][0]["turns"])
    lines = t.strip().split("\n")
    assert lines[0] == "来访者: 叫我明山就可以。", lines
    assert lines[1] == "咨询师: 好的，明山， 很高兴认识你。", lines   # 换行折叠为空格
    assert lines[2] == "来访者: 我最近压力很大。", lines
    assert len(lines) == 3, lines   # 空 therapist_message 不产生咨询师行


def test_convert_writes_expected_layout(tmp_path: Path):
    conv = convert_experiment_result(SAMPLE, tmp_path)
    assert conv["visitor_key"] == "visitor-sim1782276954_demo_exp"
    assert len(conv["sessions"]) == 2
    # 0-based → 1-based session_NN
    names = [s["session_name"] for s in conv["sessions"]]
    assert names == ["session_01", "session_02"], names
    p1 = tmp_path / "visitor-sim1782276954_demo_exp" / "session_01" / "record_anonymized.txt"
    assert p1.exists()
    body = p1.read_text(encoding="utf-8")
    assert body.startswith("来访者: ")
    assert "咨询师: 欢迎回来。" in (
        tmp_path / "visitor-sim1782276954_demo_exp" / "session_02" / "record_anonymized.txt"
    ).read_text(encoding="utf-8")


def _run_all():
    import tempfile
    test_visitor_key_sanitizes_underscore()
    test_build_transcript_order_and_oneline()
    with tempfile.TemporaryDirectory() as d:
        test_convert_writes_expected_layout(Path(d))
    print("OK: all convert.py tests passed")


if __name__ == "__main__":
    _run_all()
