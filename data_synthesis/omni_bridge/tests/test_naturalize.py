"""naturalize 纯函数测试"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from data_pipeline.omni_bridge.naturalize import (
    clean_result, naturalness_metrics, split_sentences, count_questions,
)

SAMPLE = {
    "sessions": [
        {"session_index": 0, "turns": [
            {"turn_number": 1, "patient_message": "我最近很烦。",
             "therapist_message": "听起来最近压力不小。发生了什么吗？"},
            {"turn_number": 2, "patient_message": "实习提前结束了。",
             "therapist_message": "我遇到了一些技术问题。让我们继续刚才的话题，你刚才在说什么？"},
            {"turn_number": 3, "patient_message": "实习提前结束了。",
             "therapist_message": "那件事一定让你很失落。"},
            {"turn_number": 4, "patient_message": "对。",
             "therapist_message": "那件事一定让你很失落。"},
        ]},
    ],
}


def test_split_sentences():
    assert split_sentences("你好。今天怎么样？") == ["你好。", "今天怎么样？"]


def test_count_questions():
    assert count_questions("发生了什么吗？还有呢？") == 2
    assert count_questions("那一定很难。") == 0


def test_clean_removes_glitch_and_dup():
    cleaned, removed = clean_result(SAMPLE)
    turns = cleaned["sessions"][0]["turns"]
    assert turns[1]["therapist_message"] == ""
    assert turns[3]["therapist_message"] == ""
    assert len(removed) == 2


def test_naturalness_metrics():
    m = naturalness_metrics(SAMPLE)
    assert 0.0 <= m["question_turn_ratio"] <= 1.0
    assert m["glitch_turns"] == 1
    assert m["duplicate_therapist_turns"] == 1
    assert "declarative_ratio" in m
