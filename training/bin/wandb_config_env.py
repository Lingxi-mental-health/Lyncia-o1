"""Read literal W&B settings from a dotenv file for a shell launcher.

Only the allowlisted settings are emitted; no dotenv expressions are executed.
Stdout is intended for shell command substitution and must not be logged.
"""
import os
import re
import shlex
import sys
from pathlib import Path


KEYS = {
    "WANDB_API_KEY", "WANDB_ENTITY", "WANDB_PROJECT", "WANDB_RUN_GROUP",
    "WANDB_MODE", "WANDB_BASE_URL",
}


def read_settings(path, *, extra_keys=()):
    allowed = KEYS.union(extra_keys)
    settings = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        match = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
        if not match or match[1] not in allowed:
            continue
        key, raw = match.groups()
        try:
            parts = shlex.split(raw, comments=True, posix=True)
        except ValueError:
            raise ValueError(f"Invalid quoting for {key} at line {number}") from None
        if len(parts) > 1 or "$" in raw or "`" in raw:
            raise ValueError(f"{key} must be a single literal value at line {number}")
        settings[key] = parts[0] if parts else ""
    for key in ("WANDB_API_KEY", "WANDB_ENTITY"):
        if not settings.get(key):
            raise ValueError(f"Required setting missing from W&B file: {key}")
    return settings


if __name__ == "__main__":
    try:
        values = {
            "WANDB_PROJECT": "counselor-harness-rl",
            "WANDB_RUN_GROUP": "r16-formal",
            "WANDB_MODE": "online",
            **read_settings(os.environ["R16_WANDB_ENV_FILE"]),
        }
    except (OSError, ValueError, KeyError) as error:
        print(f"W&B configuration error: {error}", file=sys.stderr)
        sys.exit(1)
    if os.environ.get("R16_WANDB_RUN_GROUP"):
        values["WANDB_RUN_GROUP"] = os.environ["R16_WANDB_RUN_GROUP"]
    if "WANDB_BASE_URL" not in values:
        print("unset WANDB_BASE_URL")
    for key, value in values.items():
        print(f"export {key}={shlex.quote(value)}")
