#!/usr/bin/env python3
"""Offline r18-alpha inspection and algorithm tools; no service/GPU submission.

Online training remains gated on the P0-P5 evidence and native integration.
This tool does not treat offline validation as a completed launch preflight.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness_rl.c7_manifest import validate_run_manifest  # noqa: E402
from harness_rl.reward.c7_calibration import choose_configuration  # noqa: E402
from harness_rl.reward.c7_candidates import assess_candidate, validate_definition  # noqa: E402
from harness_rl.reward.c7_diagnostics import summarize_groups  # noqa: E402
from harness_rl.reward.c7_history import inspect_native_history  # noqa: E402
from harness_rl.schema.rubric_training import content_hash, rubric_definition_hash  # noqa: E402
from harness_rl.util.atomic_io import atomic_write_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    inspect = sub.add_parser("inspect", help="validate explicit run identities/budgets offline")
    inspect.add_argument("--manifest", type=Path, required=True)
    inspect.add_argument(
        "--verify-checkpoint", action="store_true", help="stream and verify every checkpoint file"
    )
    history = sub.add_parser("inspect-history", help="read one explicit historical R18 C6 run")
    history.add_argument("--root", type=Path, required=True)
    history.add_argument("--output", type=Path, required=True)
    for name in ("diagnose", "calibrate", "shadow"):
        child = sub.add_parser(name)
        child.add_argument("--input", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = getattr(args, "output", None)
        if output is not None and output.exists():
            raise ValueError("output already exists; preserve evidence and choose a new path")
        if args.operation == "inspect":
            manifest = validate_run_manifest(
                json.loads(args.manifest.read_text(encoding="utf-8")),
                verify_files=args.verify_checkpoint,
            )
            result = {
                "manifest_sha256": content_hash(manifest),
                "structure_valid": True,
                "checkpoint_files_verified": args.verify_checkpoint,
                "model_load_verified": False,
                "training_ready": False,
            }
        elif args.operation == "inspect-history":
            result = inspect_native_history(args.root)
        else:
            data = json.loads(args.input.read_text(encoding="utf-8"))
            if args.operation == "diagnose":
                result = summarize_groups(data)
            elif args.operation == "calibrate":
                result = choose_configuration(
                    data["candidates"], calibration_cases=data["calibration_cases"]
                )
            else:
                validate_definition(data["definition"])
                result = assess_candidate(data["evidence"])
                result["definition_sha256"] = rubric_definition_hash(data["definition"])
        if output is not None:
            atomic_write_json(output, result)
            print(
                json.dumps(
                    {
                        "operation": args.operation,
                        "output": str(output),
                        "result_sha256": content_hash(result),
                    },
                    ensure_ascii=False,
                )
            )
        else:
            print(json.dumps(result, ensure_ascii=False))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        print(f"r18-alpha: {message}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
