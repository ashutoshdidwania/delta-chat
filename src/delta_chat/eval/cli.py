"""``python -m delta_chat.eval`` / console script entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from delta_chat.eval.runner import run_eval
from delta_chat.eval.scorecard import format_scorecard, write_scorecard


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run delta-chat evaluation harness")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    scorecard = run_eval(args.dataset)
    path = write_scorecard(scorecard, output_dir=args.output_dir)
    if not args.quiet:
        print(format_scorecard(scorecard))
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
