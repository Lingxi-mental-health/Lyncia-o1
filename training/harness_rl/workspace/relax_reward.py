"""relax_reward: identity of the Harness reward stack (reward role of a Relax training run).

Runs with cwd = this repository and never imports the reward modules. ``validate``
requires the reward mode to be one the native episode loop knows, hashes every reward
module and rubric file so the run manifest binds the exact reward code, and records the
rubric and judge settings as given. It does not score anything; benchmark judges are
separate components and never share this identity. ``environment`` turns the same
configuration into the ``HARNESS_*`` settings the native episode reads, for the launch.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict

from harness_rl.workspace.port import BackendFailure, Handler, WorkspacePort

COMPONENT_ID = "relax_reward"
# Reward modes read by harness_rl.agent.episode.run_episode / relax_app (native closed set).
REWARD_MODES = ("legacy", "rank_rubric", "consistency_rubric", "r16_v5")
CLOSURE_RUBRICS = ("v3", "v4")
# Configuration key -> environment variable read by relax_app / episode / config.
ENVIRONMENT = {
    "reward_mode": "HARNESS_REWARD_MODE",
    "rubrics": "HARNESS_RUBRICS",
    "termination": "HARNESS_TERMINATION",
    "rubric_weight": "HARNESS_RUBRIC_WEIGHT",
    "judge_model": "HARNESS_JUDGE_MODEL",
    "judge_endpoints": "HARNESS_JUDGE_ENDPOINTS",
    "judge_workers": "HARNESS_JUDGE_WORKERS",
    "r19_profile": "HARNESS_R19_PROFILE",
    "r19_ledger": "HARNESS_R19_LEDGER",
}


def _root() -> Path:
    root = Path(os.environ.get("RELAX_HARNESS_ROOT") or os.getcwd()).resolve()
    if not (root / "harness_rl/reward/verifier.py").is_file():
        raise BackendFailure(
            "native_root",
            "relax_reward: cwd must be the harness repository (harness_rl/reward/verifier.py missing)",
        )
    return root


def _checked(config: Dict[str, Any]) -> Dict[str, Any]:
    mode = config.get("reward_mode")
    if mode not in REWARD_MODES:
        raise BackendFailure(
            "bad_config",
            f"relax_reward: reward_mode must be one of {REWARD_MODES} (HARNESS_REWARD_MODE), got {mode!r}",
        )
    rubrics = config.get("rubrics")
    if mode == "r16_v5" and rubrics is not None and rubrics not in ("v5", "v6", "v7"):
        raise BackendFailure("bad_config", "relax_reward: r16_v5 rubrics must be v5, v6 or v7")
    if rubrics == "v7":
        if mode != "r16_v5" or not config.get("r19_profile") or not config.get("r19_ledger"):
            raise BackendFailure(
                "bad_config", "v7 rubrics require r16_v5 and explicit R19 profile/ledger"
            )
        from harness_rl.reward.r19_dispatch import load_profile

        load_profile(Path(config["r19_profile"]))
    elif config.get("r19_profile") or config.get("r19_ledger"):
        raise BackendFailure("bad_config", "R19 settings require v7")
    termination = bool(config.get("termination", False))
    if (
        termination
        and mode in ("rank_rubric", "consistency_rubric")
        and rubrics not in CLOSURE_RUBRICS
    ):
        raise BackendFailure(
            "bad_config",
            f"relax_reward: termination with rubric rewards needs rubrics in {CLOSURE_RUBRICS}; the Closure gate would stay zero",
        )
    return {"reward_mode": mode, "rubrics": rubrics, "termination": termination}


def environment(config: Dict[str, Any]) -> Dict[str, str]:
    """The launch settings of a bound reward configuration; a key without one is refused, never dropped."""
    _checked(config)
    unsupported = sorted(set(config) - set(ENVIRONMENT))
    if unsupported:
        raise BackendFailure(
            "role_binding_unsupported",
            f"relax_reward: {unsupported} have no native launch setting; "
            f"supported keys: {sorted(ENVIRONMENT)}",
        )
    env = {}
    for key, value in config.items():
        if value is None:
            continue
        if isinstance(value, bool):
            text = "1" if value else "0"
        elif isinstance(value, list) and all(isinstance(item, str) for item in value):
            text = ",".join(value)
        elif isinstance(value, (str, int, float)):
            text = str(value)
        else:
            raise BackendFailure(
                "bad_config",
                f"relax_reward: {key} must be text, a number, a boolean or a list of text",
            )
        env_key = (
            "HARNESS_R16_RUBRICS"
            if key == "rubrics" and config["reward_mode"] == "r16_v5"
            else ENVIRONMENT[key]
        )
        env[env_key] = text
    if config.get("rubrics") == "v7":
        env.update(HARNESS_R19="1", HARNESS_R18="1", HARNESS_C7="0")
    return env


def operations(port: WorkspacePort) -> Dict[str, Handler]:
    """``relax_reward`` handlers by operation name; the reward code hash uses the workspace fingerprint."""

    def validate(
        payload: Dict[str, Any], context: Dict[str, Any], request: Dict[str, Any]
    ) -> Dict[str, Any]:
        root = _root()
        config = {
            **(payload.get("component_config") or {}),
            **((payload.get("config") or {}).get("reward") or {}),
        }
        checked = _checked(config)
        files = []
        for path in sorted((root / "harness_rl" / "reward").rglob("*.py")):
            files.append(
                [str(path.relative_to(root)), hashlib.sha256(path.read_bytes()).hexdigest()]
            )
        rubric_assets = sorted(
            str(p.relative_to(root))
            for p in (root / "harness_rl" / "reward" / "rubrics").glob("*")
            if p.is_file()
        )
        return {
            "validated": True,
            **checked,
            "reward_code_hash": port.fingerprint(files),
            "modules": len(files),
            "rubric_files": rubric_assets,
            "judge": {
                k: v
                for k, v in config.items()
                if k.startswith("judge_") and not isinstance(v, dict)
            },
        }

    return {"validate": validate}
