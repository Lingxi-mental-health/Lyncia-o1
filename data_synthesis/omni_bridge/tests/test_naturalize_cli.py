"""naturalize CLI 解析测试"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from data_pipeline.omni_bridge.__main__ import build_parser


def test_parser_has_naturalize():
    p = build_parser()
    args = p.parse_args(["naturalize", "--result", "x.json", "--out", "y.json"])
    assert args.command == "naturalize"
    assert args.result == "x.json"
    assert args.out == "y.json"
