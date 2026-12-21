from dataclasses import replace
from pathlib import Path

import cv2

from backend.app.algorithms.anomalies import compare_layout_failures
from backend.app.algorithms.features import extract_component_features
from backend.app.algorithms.layout_graph import build_layout_graph
from backend.app.algorithms.matching import MatchingConfig, match_components
from backend.app.algorithms.uied_baseline import detect_components
from backend.app.algorithms.webui_improved import detect_web_components
from backend.app.vision import compare_images

SUPPORTED_ALGORITHMS = {
    "pixel_difference",
    "uied_baseline",
    "orb_only",
    "visual_layout",
}


def _read_screenshot(path: Path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"截图文件无法读取：{path.name}")
    return image


def _segment(image, algorithm: str) -> dict:
    if algorithm == "uied_baseline":
        return detect_components(image)
    return detect_web_components(image)


def _layout_and_features(image, segmentation: dict) -> tuple[dict, dict]:
    components = segmentation["components"]
    features = extract_component_features(image, components)
    graph = build_layout_graph(
        components,
        {"width": image.shape[1], "height": image.shape[0]},
    )
    return features, graph


def _issue_view(issue: dict, status: str) -> dict:
    box = issue.get("bbox")
    position = (
        f"x:{box['x']} y:{box['y']} · {box['width']}×{box['height']}"
        if box
        else "—"
    )
    severity = issue.get("severity")
    description = issue["description"]
    if severity is not None:
        description = f"{description}（差异程度 {severity:.3f}）"
    return {
        "type": issue["type"],
        "position": position,
        "description": description,
        "status": status,
        "bbox": box,
        "severity": severity,
        "component_ids": issue.get("component_ids", []),
    }


def _overlay_boxes(diff_path: Path, boxes: list[dict]) -> None:
    image = cv2.imread(str(diff_path))
    if image is None:
        raise ValueError("差异图片无法读取以绘制布局异常")
    for box in boxes:
        left = max(0, int(box["x"]))
        top = max(0, int(box["y"]))
        right = min(image.shape[1] - 1, int(box["x"] + box["width"]))
        bottom = min(image.shape[0] - 1, int(box["y"] + box["height"]))
        if right > left and bottom > top:
            cv2.rectangle(image, (left, top), (right, bottom), (32, 48, 220), 3)
    if not cv2.imwrite(str(diff_path), image):
        raise ValueError("差异图片标注保存失败")


def analyze_screenshots(
    baseline_path: Path | None,
    actual_path: Path,
    diff_path: Path | None,
    algorithm: str = "visual_layout",
) -> dict:
    """运行所选对照算法并生成可持久化的组件级分析结果。"""
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"不支持的检测算法：{algorithm}")
    actual_image = _read_screenshot(actual_path)

    if algorithm == "pixel_difference":
        if baseline_path is None or diff_path is None:
            return {
                "comparison": {
                    "algorithm": algorithm,
                    "status": "WARN",
                    "change_ratio": None,
                    "changed_pixels": 0,
                    "boxes": [],
                    "issues": [
                        {
                            "type": "待建立基准",
                            "position": "—",
                            "description": "尚未选择基准图，当前截图已保存",
                            "status": "WARN",
                        }
                    ],
                    "baseline_size": None,
                    "actual_size": {
                        "width": actual_image.shape[1],
                        "height": actual_image.shape[0],
                    },
                },
                "analysis": {"algorithm": algorithm, "actual_components": []},
            }
        pixel_result = compare_images(baseline_path, actual_path, diff_path)
        comparison = {
            "algorithm": algorithm,
            **pixel_result,
            "issues": [
                {**issue, "status": pixel_result["status"], "bbox": None}
                for issue in pixel_result["issues"]
            ],
        }
        return {
            "comparison": comparison,
            "analysis": {
                "algorithm": algorithm,
                "pixel_difference": pixel_result,
                "baseline_components": [],
                "actual_components": [],
            },
        }

    actual_segmentation = _segment(actual_image, algorithm)
    actual_features, actual_graph = _layout_and_features(
        actual_image,
        actual_segmentation,
    )
    baseline_image = _read_screenshot(baseline_path) if baseline_path else None
    if baseline_image is None:
        boxes = [
            {
                "x": item["x"],
                "y": item["y"],
                "width": item["width"],
                "height": item["height"],
            }
            for item in actual_segmentation["components"]
        ]
        return {
            "comparison": {
                "algorithm": algorithm,
                "status": "WARN",
                "change_ratio": None,
                "changed_pixels": 0,
                "boxes": boxes,
                "issues": [
                    {
                        "type": "待建立基准",
                        "position": "—",
                        "description": "已完成组件切片；保存为基准图后可比较布局变化",
                        "status": "WARN",
                    }
                ],
                "baseline_size": None,
                "actual_size": {
                    "width": actual_image.shape[1],
                    "height": actual_image.shape[0],
                },
                "component_count": len(actual_segmentation["components"]),
            },
            "analysis": {
                "algorithm": algorithm,
                "baseline_components": [],
                "actual_components": actual_segmentation["components"],
                "actual_features": actual_features,
                "actual_layout_graph": actual_graph,
            },
        }

    if diff_path is None:
        raise ValueError("选择基准图时必须提供差异结果路径")
    baseline_segmentation = _segment(baseline_image, algorithm)
    baseline_features, baseline_graph = _layout_and_features(
        baseline_image,
        baseline_segmentation,
    )
    pixel_result = compare_images(baseline_path, actual_path, diff_path)
    match_config = MatchingConfig()
    if algorithm == "uied_baseline":
        match_config = replace(match_config, alpha=1.0, beta=0.0)
    elif algorithm == "orb_only":
        match_config = replace(match_config, alpha=1.0, beta=0.0, orb_only=True)
    matching = match_components(
        baseline_features,
        actual_features,
        baseline_graph,
        actual_graph,
        match_config,
    )
    anomaly_report = compare_layout_failures(
        baseline_graph,
        actual_graph,
        matching,
    )
    issues = [
        _issue_view(issue, anomaly_report["status"])
        for issue in anomaly_report["issues"]
    ]
    if not issues:
        issues = [
            {
                "type": "无明显布局异常",
                "position": "—",
                "description": "组件视觉特征与相对布局均在当前门限范围内",
                "status": "PASS",
                "bbox": None,
                "severity": 0,
                "component_ids": [],
            }
        ]
    boxes = []
    seen_boxes = set()
    for box in [*pixel_result["boxes"], *(issue["bbox"] for issue in issues if issue["bbox"])]:
        key = (box["x"], box["y"], box["width"], box["height"])
        if key not in seen_boxes:
            seen_boxes.add(key)
            boxes.append(box)
    _overlay_boxes(diff_path, [issue["bbox"] for issue in issues if issue["bbox"]])

    comparison = {
        "algorithm": algorithm,
        "status": anomaly_report["status"],
        "change_ratio": pixel_result["change_ratio"],
        "changed_pixels": pixel_result["changed_pixels"],
        "boxes": boxes,
        "issues": issues,
        "baseline_size": pixel_result["baseline_size"],
        "actual_size": pixel_result["actual_size"],
        "component_counts": {
            "baseline": len(baseline_segmentation["components"]),
            "actual": len(actual_segmentation["components"]),
            "matched": len(matching["matches"]),
        },
        "unmatched_baseline": matching["unmatched_baseline"],
        "unmatched_actual": matching["unmatched_actual"],
    }
    return {
        "comparison": comparison,
        "analysis": {
            "algorithm": algorithm,
            "baseline_components": baseline_segmentation["components"],
            "actual_components": actual_segmentation["components"],
            "baseline_features": baseline_features,
            "actual_features": actual_features,
            "baseline_layout_graph": baseline_graph,
            "actual_layout_graph": actual_graph,
            "matching": matching,
            "anomalies": anomaly_report,
            "pixel_difference": pixel_result,
        },
    }
