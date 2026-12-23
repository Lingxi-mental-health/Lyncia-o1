"""CLI for static inventory. There is intentionally no score/run-judge command."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import audit
from .config import validate_config
from .files import read_object


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = read_object(args.config)
    try:
        validate_config(config)
    except ValueError as exc:
        parser.error(str(exc))
    manifest = audit(config, args.output)
    print(json.dumps(manifest['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
