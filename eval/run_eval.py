#!/usr/bin/env python3
"""CLI entrypoint for the evaluation harness — prints a scorecard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from delta_chat.eval.runner import run_eval
from delta_chat.eval.scorecard import format_scorecard, write_scorecard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run delta-chat evaluation harness")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to eval/datasets (default: auto-detect)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval/results"),
        help="Where to write scorecard JSON/TXT",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only write files; do not print the scorecard",
    )
    args = parser.parse_args(argv)

    scorecard = run_eval(args.dataset)
    path = write_scorecard(scorecard, output_dir=args.output_dir)
    text = format_scorecard(scorecard)
    if not args.quiet:
        print(text)
        print(f"Wrote {path}")
        print(f"Latest: {Path(args.output_dir) / 'scorecard-latest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
