"""Pixel-difference baseline for offline experiments; not used by the web API."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def detect(baseline_path: Path, test_path: Path, threshold: int = 30) -> dict:
    baseline = cv2.imread(str(baseline_path))
    test = cv2.imread(str(test_path))
    if baseline is None or test is None:
        raise ValueError("Cannot read baseline or test screenshot")

    height = max(baseline.shape[0], test.shape[0])
    width = max(baseline.shape[1], test.shape[1])
    base_canvas = np.full((height, width, 3), 255, np.uint8)
    test_canvas = np.full_like(base_canvas, 255)
    base_canvas[: baseline.shape[0], : baseline.shape[1]] = baseline
    test_canvas[: test.shape[0], : test.shape[1]] = test

    diff = cv2.absdiff(base_canvas, test_canvas)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]

    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h >= 16:
            boxes.append({"x": x, "y": y, "width": w, "height": h})
    boxes.sort(key=lambda box: box["width"] * box["height"], reverse=True)
    return {"algorithm": "pixel_difference", "boxes": boxes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--output", type=Path, default=Path("pixel_difference.json"))
    parser.add_argument("--threshold", type=int, default=30)
    args = parser.parse_args()
    result = detect(args.baseline, args.test, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
