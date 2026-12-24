"""Standard ORB + BFMatcher baseline for offline experiments; no layout constraints."""
import argparse
import json
from pathlib import Path

import cv2


def detect(baseline_path: Path, test_path: Path, ratio: float = 0.75) -> dict:
    baseline = cv2.imread(str(baseline_path), cv2.IMREAD_GRAYSCALE)
    test = cv2.imread(str(test_path), cv2.IMREAD_GRAYSCALE)
    if baseline is None or test is None:
        raise ValueError("Cannot read baseline or test screenshot")

    orb = cv2.ORB_create(nfeatures=3000)
    base_keypoints, base_descriptors = orb.detectAndCompute(baseline, None)
    test_keypoints, test_descriptors = orb.detectAndCompute(test, None)
    if base_descriptors is None or test_descriptors is None:
        return {"algorithm": "orb_matching", "matches": 0, "boxes": []}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(base_descriptors, test_descriptors, k=2)
    good = [first for pair in pairs if len(pair) == 2
            for first, second in [pair] if first.distance < ratio * second.distance]

    # Report the test-side locations of matched keypoints as feature evidence.
    # This baseline intentionally does not infer UI components or layout relations.
    points = [test_keypoints[item.trainIdx].pt for item in good]
    boxes = []
    radius = 12
    for x, y in points:
        boxes.append({
            "x": max(0, int(x) - radius),
            "y": max(0, int(y) - radius),
            "width": radius * 2,
            "height": radius * 2,
        })
    return {
        "algorithm": "orb_matching",
        "keypoints_baseline": len(base_keypoints),
        "keypoints_test": len(test_keypoints),
        "matches": len(good),
        "boxes": boxes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--output", type=Path, default=Path("orb_matching.json"))
    parser.add_argument("--ratio", type=float, default=0.75)
    args = parser.parse_args()
    result = detect(args.baseline, args.test, args.ratio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
