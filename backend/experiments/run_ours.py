"""Adapter that runs the production algorithm for offline comparison only."""
import argparse
import json
from pathlib import Path

from backend.app.algorithms.pipeline import analyze_screenshots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--output", type=Path, default=Path("ours.json"))
    args = parser.parse_args()
    diff_path = args.output.with_name(args.output.stem + "_diff.png")
    result = analyze_screenshots(args.baseline, args.test, diff_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result["comparison"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
