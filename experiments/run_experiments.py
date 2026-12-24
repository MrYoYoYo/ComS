"""Run the three comparison methods on one baseline/test screenshot pair."""
import argparse
import json
import time
from pathlib import Path

from experiments.algorithms import orb_matching, ours, pixel_difference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()
    methods = {
        "pixel_difference": lambda: pixel_difference.detect(args.baseline, args.test),
        "orb_matching": lambda: orb_matching.detect(args.baseline, args.test),
        "ours": lambda: ours.detect(args.baseline, args.test),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, run in methods.items():
        started = time.perf_counter()
        result = run()
        result["runtime_seconds"] = round(time.perf_counter() - started, 6)
        destination = args.output_dir / f"{name}.json"
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name}: {destination} ({result['runtime_seconds']:.6f}s)")


if __name__ == "__main__":
    main()
