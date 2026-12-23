"""Run the provisioned train/eval parity acceptance gate; missing assets fail."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys


class NoSkippedParity:
    """A collected or runtime skip is an acceptance failure in this profile."""

    def __init__(self) -> None:
        self.skipped: list[str] = []

    def pytest_collectreport(self, report: object) -> None:
        if getattr(report, "skipped", False):
            self.skipped.append(str(getattr(report, "nodeid", "collection")))

    def pytest_runtest_logreport(self, report: object) -> None:
        if getattr(report, "skipped", False):
            self.skipped.append(str(getattr(report, "nodeid", "test")))


def main(argv: list[str] | None = None) -> int:
    """Require external renderer/templates before running all parity assertions."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-repo",
        type=Path,
        default=Path(
            os.environ.get(
                "HARNESS_EVAL_REPO", root.parent / "counselor_agent_eval/multi_session/PsychAgent"
            )
        ),
    )
    args = parser.parse_args(argv)
    eval_repo = args.eval_repo.resolve()
    required = [eval_repo / "src/sample/prompt_manager.py"]
    required.extend(
        eval_repo / f"prompts/psychagent/{modality}/counsel/system_ours.jinja2"
        for modality in ("bt", "cbt", "het", "pdt", "pmt")
    )
    missing = [path for path in required if not path.is_file()]
    for path in missing:
        print(f"Missing required external parity asset: {path}", file=sys.stderr)
    if missing:
        return 2
    for dependency in ("pytest", "jinja2"):
        if importlib.util.find_spec(dependency) is None:
            print(f"Missing external parity dependency: {dependency}", file=sys.stderr)
            return 2
    import pytest

    os.environ["HARNESS_EVAL_REPO"] = str(eval_repo)
    checker = NoSkippedParity()
    result = pytest.main([str(root / "tests/test_template_parity.py"), "-q"], plugins=[checker])
    if checker.skipped:
        print("External parity acceptance skipped: " + ", ".join(checker.skipped), file=sys.stderr)
        return 1
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
