"""Evaluate algorithm result boxes against manually annotated ground truth."""
import argparse
import json
from pathlib import Path


def iou(first: dict, second: dict) -> float:
    left = max(first["x"], second["x"])
    top = max(first["y"], second["y"])
    right = min(first["x"] + first["width"], second["x"] + second["width"])
    bottom = min(first["y"] + first["height"], second["y"] + second["height"])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = first["width"] * first["height"] + second["width"] * second["height"] - intersection
    return intersection / union if union else 0.0


def evaluate_pair(predicted: list[dict], expected: list[dict], threshold: float) -> dict:
    candidates = sorted(
        ((iou(prediction, target), p, g)
         for p, prediction in enumerate(predicted)
         for g, target in enumerate(expected)),
        reverse=True,
    )
    used_predictions, used_expected = set(), set()
    matched_ious = []
    for score, prediction_index, expected_index in candidates:
        if score < threshold:
            break
        if prediction_index in used_predictions or expected_index in used_expected:
            continue
        used_predictions.add(prediction_index)
        used_expected.add(expected_index)
        matched_ious.append(score)
    true_positive = len(matched_ious)
    false_positive = len(predicted) - true_positive
    false_negative = len(expected) - true_positive
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "mean_iou": round(sum(matched_ious) / len(matched_ious), 6) if matched_ious else 0.0,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--ground-truth", type=Path, default=Path("experiments/dataset/ground_truth"))
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()
    summaries = {}
    for result_path in sorted(args.results.glob("*.json")):
        truth_path = args.ground_truth / result_path.name
        if not truth_path.is_file():
            print(f"skip {result_path.name}: ground truth not found")
            continue
        prediction = json.loads(result_path.read_text(encoding="utf-8"))
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        summaries[result_path.stem] = evaluate_pair(
            prediction.get("boxes", []), truth.get("boxes", []), args.iou_threshold
        )
        summaries[result_path.stem]["runtime_seconds"] = prediction.get("runtime_seconds")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
