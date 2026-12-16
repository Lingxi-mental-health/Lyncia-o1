"""Prepare a local R19 deployment from an explicit path map and four user datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from harness_rl.data.course_states import load_state
from harness_rl.r18_history import apply_frozen_history
from harness_rl.util.atomic_io import contained_path


def input_digest(path: Path, deployment: dict, *, c6: bool) -> str:
    """Validate the same bytes that enter the dataset fingerprint."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                row = json.loads(raw)
                messages = row["messages"]
                if (
                    not isinstance(messages, list)
                    or not messages
                    or not all(
                        isinstance(m, dict) and m.get("role") and "content" in m for m in messages
                    )
                ):
                    raise ValueError("expected a nonempty messages array")
                meta = row["metadata"]
                state = load_state(meta["state_ref"], Path(deployment["state_root"])).validate()
                therapy, stem = state.case_id.split("_", 1)
                case = contained_path(Path(deployment["psycheval_data"]), f"{therapy}/{stem}.json")
                if not case.is_file():
                    raise ValueError("missing case file")
                if c6:
                    if not Path(meta["r18_history_ref"]).is_absolute():
                        raise ValueError("expected an absolute C6 history path")
                    apply_frozen_history(state, meta)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"invalid training input at {path}:{number}") from exc
        if stream.tell() == 0:
            raise ValueError(f"empty training input: {path}")
    return digest.hexdigest()


def prepare(paths: dict) -> dict:
    from harness_rl.r19_train import ROOT, load_config

    config = load_config()
    deployment = config["deployment"]
    unknown = paths.keys() - deployment.keys()
    if unknown:
        raise ValueError(f"unknown deployment keys: {sorted(unknown)}")
    deployment.update(engine_root=str(ROOT / ".runtime/Relax"), state_root=str(ROOT / "artifacts"))
    deployment.update(paths)
    for key, value in deployment.items():
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"absolute path required for {key}")
    config["patient"]["source_root"] = str(ROOT / "patient")
    config["experiment"] = "r19_local"
    # Local launches use explicit CLI intent and deployment checks, never a historical receipt.
    del config["acceptance_receipt"], config["launch_allowed"]
    for key in config["data_sha256"]:
        config["data_sha256"][key] = input_digest(
            Path(deployment[key]), deployment, c6=key.startswith("c6_")
        )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = prepare(json.loads(args.paths.read_text()))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
