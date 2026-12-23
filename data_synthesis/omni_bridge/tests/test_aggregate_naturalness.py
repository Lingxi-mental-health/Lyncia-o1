import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from data_pipeline.omni_bridge.scripts.aggregate_naturalness import aggregate

def test_aggregate_means():
    rows = [
        {"arm": "A", "question_turn_ratio": 1.0, "declarative_ratio": 0.2, "avg_therapist_chars": 120},
        {"arm": "A", "question_turn_ratio": 0.8, "declarative_ratio": 0.4, "avg_therapist_chars": 100},
        {"arm": "C", "question_turn_ratio": 0.4, "declarative_ratio": 0.7, "avg_therapist_chars": 60},
    ]
    out = aggregate(rows)
    assert round(out["A"]["question_turn_ratio"], 2) == 0.9
    assert out["C"]["question_turn_ratio"] == 0.4
