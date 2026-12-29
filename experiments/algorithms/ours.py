"""Adapter that invokes the production algorithm for offline experiments."""
import argparse
import json
from pathlib import Path

from server.src.detection.pipeline import analyze_screenshots


def detect(baseline_path: Path, test_path: Path) -> dict:
    diff_path = test_path.with_name(test_path.stem + "_ours_diff.png")
    result = analyze_screenshots(baseline_path, test_path, diff_path)
    return result["comparison"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--output", type=Path, default=Path("ours.json"))
    args = parser.parse_args()
    result = detect(args.baseline, args.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
