from pathlib import Path

import cv2
import numpy as np


def _extract_components(
    mask: np.ndarray,
    source_gray: np.ndarray | None = None,
) -> list[dict]:
    """提取二值图中的主要连通组件及其位置。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if width * height < 16 or area < 8:
            continue
        component = {
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "area": float(area),
        }
        if source_gray is not None:
            region = source_gray[y : y + height, x : x + width]
            if region.size:
                component["mean"] = float(np.mean(region))
                component["std"] = float(np.std(region))
            else:
                component["mean"] = 0.0
                component["std"] = 0.0
        components.append(component)
    return sorted(components, key=lambda item: item["area"], reverse=True)[:100]


def _find_overlaps(components: list[dict]) -> list[dict]:
    """查找实际组件之间存在的矩形重叠区域。"""
    issues = []
    for index, component in enumerate(components):
        for other in components[index + 1 :]:
            overlap_width = max(
                0,
                min(component["x"] + component["width"], other["x"] + other["width"])
                - max(component["x"], other["x"]),
            )
            overlap_height = max(
                0,
                min(component["y"] + component["height"], other["y"] + other["height"])
                - max(component["y"], other["y"]),
            )
            if overlap_width >= 8 and overlap_height >= 8:
                issues.append(
                    {
                        "type": "组件重叠",
                        "position": f"x:{component['x']} y:{component['y']}",
                        "description": f"检测到重叠区域约 {overlap_width}×{overlap_height} px",
                    }
                )
    return issues


def _find_edge_overflow(components: list[dict], width: int, height: int) -> list[dict]:
    """查找触及实际截图边缘且可能越界的组件。"""
    issues = []
    for component in components:
        if (
            component["x"] <= 0
            or component["y"] <= 0
            or component["x"] + component["width"] >= width
            or component["y"] + component["height"] >= height
        ):
            if component["width"] < width and component["height"] < height:
                continue
            issues.append(
                {
                    "type": "越界异常",
                    "position": f"x:{component['x']} y:{component['y']}",
                    "description": f"组件触及实际截图边缘（{width}×{height}）",
                }
            )
    return issues


def compare_images(baseline_path: Path, actual_path: Path, output_path: Path) -> dict:
    """通过像素差分定位变化区域，并生成带矩形标注的结果图。"""
    baseline = cv2.imread(str(baseline_path))
    actual = cv2.imread(str(actual_path))
    if baseline is None or actual is None:
        raise ValueError("截图文件无法读取")

    baseline_height, baseline_width = baseline.shape[:2]
    actual_height, actual_width = actual.shape[:2]
    canvas_width = max(baseline_width, actual_width)
    canvas_height = max(baseline_height, actual_height)
    baseline_canvas = np.full((canvas_height, canvas_width, 3), 255, dtype=np.uint8)
    actual_canvas = np.full_like(baseline_canvas, 255)
    baseline_canvas[:baseline_height, :baseline_width] = baseline
    actual_canvas[:actual_height, :actual_width] = actual

    difference = cv2.absdiff(baseline_canvas, actual_canvas)
    grayscale = cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(grayscale, 30, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    marked = actual_canvas.copy()
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, width, height = cv2.boundingRect(contour)
        if width * height < 16:
            continue
        boxes.append({"x": x, "y": y, "width": width, "height": height})
        cv2.rectangle(marked, (x, y), (x + width, y + height), (32, 48, 220), 2)
        if len(boxes) == 100:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), marked):
        raise ValueError("差分结果图片写入失败")

    changed_pixels = int(cv2.countNonZero(mask))
    change_ratio = changed_pixels / (canvas_width * canvas_height)
    size_changed = (baseline_width, baseline_height) != (actual_width, actual_height)
    if size_changed or change_ratio >= 0.015:
        status = "FAIL"
    elif change_ratio >= 0.001:
        status = "WARN"
    else:
        status = "PASS"

    baseline_gray = cv2.cvtColor(baseline_canvas, cv2.COLOR_BGR2GRAY)
    actual_gray = cv2.cvtColor(actual_canvas, cv2.COLOR_BGR2GRAY)
    baseline_mask = cv2.threshold(baseline_gray, 248, 255, cv2.THRESH_BINARY_INV)[1]
    actual_mask = cv2.threshold(actual_gray, 248, 255, cv2.THRESH_BINARY_INV)[1]
    kernel = np.ones((5, 5), np.uint8)
    baseline_mask = cv2.morphologyEx(baseline_mask, cv2.MORPH_CLOSE, kernel)
    actual_mask = cv2.morphologyEx(actual_mask, cv2.MORPH_CLOSE, kernel)
    baseline_components = _extract_components(baseline_mask, baseline_gray)
    actual_components = _extract_components(actual_mask, actual_gray)

    issues = []
    matched_actual = set()
    for baseline_component in baseline_components:
        baseline_center = (
            baseline_component["x"] + baseline_component["width"] / 2,
            baseline_component["y"] + baseline_component["height"] / 2,
        )
        candidates = []
        for index, actual_component in enumerate(actual_components):
            if index in matched_actual:
                continue
            size_ratio = actual_component["area"] / max(baseline_component["area"], 1)
            if size_ratio < 0.25 or size_ratio > 4.0:
                continue
            actual_center = (
                actual_component["x"] + actual_component["width"] / 2,
                actual_component["y"] + actual_component["height"] / 2,
            )
            center_offset = np.hypot(
                actual_center[0] - baseline_center[0],
                actual_center[1] - baseline_center[1],
            )
            baseline_aspect = baseline_component["width"] / max(
                baseline_component["height"], 1
            )
            actual_aspect = actual_component["width"] / max(actual_component["height"], 1)
            aspect_delta = abs(baseline_aspect - actual_aspect)
            size_delta = abs(1.0 - size_ratio)
            visual_delta = abs(
                actual_component.get("mean", 0.0) - baseline_component.get("mean", 0.0)
            ) / 255.0
            cost = center_offset + size_delta * 80 + aspect_delta * 30 + visual_delta * 20
            maximum_offset = np.hypot(canvas_width, canvas_height) * 0.35
            if cost < 300 and center_offset < maximum_offset:
                candidates.append((cost, index))
        if not candidates:
            issues.append(
                {
                    "type": "组件缺失",
                    "position": (
                        f"x:{baseline_component['x']} y:{baseline_component['y']} · "
                        f"{baseline_component['width']}×{baseline_component['height']}"
                    ),
                    "description": "基准图中的视觉组件在实际截图中未找到对应组件",
                }
            )
            continue
        _, actual_index = min(candidates)
        matched_actual.add(actual_index)
        actual_component = actual_components[actual_index]
        offset_x = actual_component["x"] - baseline_component["x"]
        offset_y = actual_component["y"] - baseline_component["y"]
        width_delta = actual_component["width"] - baseline_component["width"]
        height_delta = actual_component["height"] - baseline_component["height"]
        if max(abs(offset_x), abs(offset_y)) >= 8:
            issues.append(
                {
                    "type": "组件偏移",
                    "position": f"x:{actual_component['x']} y:{actual_component['y']}",
                    "description": f"组件相对基准位置偏移 {offset_x:+d} px / {offset_y:+d} px",
                }
            )
        elif abs(width_delta) >= 8 or abs(height_delta) >= 8:
            issues.append(
                {
                    "type": (
                        "越界异常"
                        if (
                            actual_component["x"] <= 0
                            or actual_component["y"] <= 0
                            or actual_component["x"] + actual_component["width"] >= actual_width
                            or actual_component["y"] + actual_component["height"] >= actual_height
                        )
                        else "尺寸异常"
                    ),
                    "position": f"x:{actual_component['x']} y:{actual_component['y']}",
                    "description": (
                        f"组件尺寸由 {baseline_component['width']}×{baseline_component['height']} "
                        f"变为 {actual_component['width']}×{actual_component['height']}"
                    ),
                }
            )

    for index, component in enumerate(actual_components):
        if (
            component["x"] < 0
            or component["y"] < 0
            or component["x"] + component["width"] > actual_width
            or component["y"] + component["height"] > actual_height
        ):
            issues.append(
                {
                    "type": "越界异常",
                    "position": f"x:{component['x']} y:{component['y']}",
                    "description": f"组件超出实际截图边界（{actual_width}×{actual_height}）",
                }
            )
    issues.extend(_find_overlaps(actual_components))
    issues.extend(_find_edge_overflow(actual_components, actual_width, actual_height))

    for box in boxes:
        if not issues:
            issues.append(
                {
                    "type": "视觉差异",
                    "position": f"x:{box['x']} y:{box['y']} · {box['width']}×{box['height']}",
                    "description": "检测到与基准图不同的像素区域",
                }
            )
    if size_changed:
        issues.insert(
            0,
            {
                "type": "尺寸异常",
                "position": f"{actual_width}×{actual_height}",
                "description": f"实际截图与基准图尺寸不同（{baseline_width}×{baseline_height}）",
            },
        )
    if not issues:
        issues.append(
            {"type": "无明显差异", "position": "—", "description": "实际截图与基准图基本一致"}
        )

    return {
        "status": status,
        "change_ratio": round(change_ratio, 6),
        "changed_pixels": changed_pixels,
        "boxes": boxes,
        "issues": issues,
        "baseline_size": {"width": baseline_width, "height": baseline_height},
        "actual_size": {"width": actual_width, "height": actual_height},
    }
