"""Run the local coding executor directly, without starting a Selene session."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from isaac.core.local_coding import CodingTask, LocalCodingExecutor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="JSON task file, or - to read from stdin")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview edits (default)")
    mode.add_argument("--apply", action="store_true", help="Write validated edits")
    args = parser.parse_args()
    try:
        task_json = sys.stdin.read() if args.task == "-" else Path(args.task).read_text("utf-8")
        task = CodingTask.model_validate_json(task_json)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    result = LocalCodingExecutor().execute(task, apply=args.apply)
    print(json.dumps(asdict(result), indent=2))
    return int(result.status == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
