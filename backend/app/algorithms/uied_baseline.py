from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class UIEDBaselineConfig:
    """UIED 传统视觉基线的可调整参数。"""

    gradient_threshold: int = 3
    min_component_area: int = 25
    close_kernel_size: int = 3
    max_component_height_ratio: float = 0.8
    max_width_height_ratio: float = 50.0
    max_height_width_ratio: float = 40.0
    min_dimension: int = 8
    max_slender_ratio: float = 10.0
    line_thickness: int = 8
    line_length_ratio: float = 0.95
    max_line_gap: int = 5
    merge_iou_threshold: float = 0.02
    merge_overlap_ratio: float = 0.2


def _validate_image(image: np.ndarray) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("输入截图为空")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("输入截图必须为灰度、BGR 或 BGRA 图像")


def gradient_map(image: np.ndarray) -> np.ndarray:
    """按 UIED 源码使用水平和垂直一阶差分构造梯度图。"""
    gray = _validate_image(image).astype(np.float32)
    horizontal_kernel = np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=np.float32)
    vertical_kernel = np.array([[0, 0, 0], [0, -1, 0], [0, 1, 0]], dtype=np.float32)
    horizontal = np.abs(cv2.filter2D(gray, -1, horizontal_kernel))
    vertical = np.abs(cv2.filter2D(gray, -1, vertical_kernel))
    return np.clip(horizontal + vertical, 0, 255).astype(np.uint8)


def _line_runs(line: np.ndarray, max_gap: int) -> tuple[int, int] | None:
    active = np.flatnonzero(line)
    if active.size == 0 or np.any(np.diff(active) - 1 > max_gap):
        return None
    return int(active[0]), int(active[-1]) + 1


def _remove_long_lines(
    binary: np.ndarray,
    config: UIEDBaselineConfig,
) -> np.ndarray:
    """去除跨越绝大部分画幅的细直线干扰。"""
    result = binary.copy()
    row_candidates = [
        _line_runs(row, config.max_line_gap) is not None
        and _line_runs(row, config.max_line_gap)[1] / result.shape[1] >= config.line_length_ratio
        for row in result
    ]
    _clear_thin_runs(result, row_candidates, axis=0, thickness=config.line_thickness)

    column_candidates = [
        _line_runs(column, config.max_line_gap) is not None
        and _line_runs(column, config.max_line_gap)[1] / result.shape[0] >= config.line_length_ratio
        for column in result.T
    ]
    _clear_thin_runs(result, column_candidates, axis=1, thickness=config.line_thickness)
    return result


def _clear_thin_runs(
    image: np.ndarray,
    candidates: list[bool],
    axis: int,
    thickness: int,
) -> None:
    start = None
    for index in range(len(candidates) + 1):
        active = index < len(candidates) and candidates[index]
        if active and start is None:
            start = index
        elif not active and start is not None:
            if index - start < thickness:
                if axis == 0:
                    image[start:index, :] = 0
                else:
                    image[:, start:index] = 0
            start = None


def _filter_components(
    components: list[dict],
    image_shape: tuple[int, int],
    config: UIEDBaselineConfig,
) -> list[dict]:
    height_limit = image_shape[0] * config.max_component_height_ratio
    filtered = []
    for component in components:
        width = component["width"]
        height = component["height"]
        if (
            component["pixel_area"] < config.min_component_area
            or component["area"] < config.min_component_area
            or height > height_limit
        ):
            continue
        width_height_ratio = width / max(height, 1)
        height_width_ratio = height / max(width, 1)
        if width_height_ratio > config.max_width_height_ratio:
            continue
        if height_width_ratio > config.max_height_width_ratio:
            continue
        if min(width, height) < config.min_dimension and max(
            width_height_ratio, height_width_ratio
        ) > config.max_slender_ratio:
            continue
        filtered.append(component)
    return filtered


def _merge_intersecting_boxes(
    components: list[dict],
    config: UIEDBaselineConfig,
) -> list[dict]:
    """按 UIED 的 IoU/相交面积门限迭代合并相交候选框。"""
    boxes = [component.copy() for component in components]
    changed = True
    while changed:
        changed = False
        merged: list[dict] = []
        for component in boxes:
            for existing in merged:
                left = max(component["x"], existing["x"])
                top = max(component["y"], existing["y"])
                right = min(
                    component["x"] + component["width"],
                    existing["x"] + existing["width"],
                )
                bottom = min(
                    component["y"] + component["height"],
                    existing["y"] + existing["height"],
                )
                intersection = max(0, right - left) * max(0, bottom - top)
                if intersection == 0:
                    continue
                area_component = component["width"] * component["height"]
                area_existing = existing["width"] * existing["height"]
                union = area_component + area_existing - intersection
                if (
                    intersection / max(union, 1) >= config.merge_iou_threshold
                    or intersection / max(area_component, 1) > config.merge_overlap_ratio
                    or intersection / max(area_existing, 1) > config.merge_overlap_ratio
                ):
                    x = min(component["x"], existing["x"])
                    y = min(component["y"], existing["y"])
                    right_edge = max(
                        component["x"] + component["width"],
                        existing["x"] + existing["width"],
                    )
                    bottom_edge = max(
                        component["y"] + component["height"],
                        existing["y"] + existing["height"],
                    )
                    existing.update(
                        {
                            "x": x,
                            "y": y,
                            "width": right_edge - x,
                            "height": bottom_edge - y,
                        }
                    )
                    existing["area"] = existing["width"] * existing["height"]
                    existing["pixel_area"] = max(
                        component.get("pixel_area", 0),
                        existing.get("pixel_area", 0),
                    )
                    changed = True
                    break
            else:
                merged.append(component.copy())
        boxes = merged
    return boxes


def detect_components(
    image: np.ndarray,
    config: UIEDBaselineConfig | None = None,
) -> dict:
    """运行 UIED 风格传统视觉流程并返回中间图和组件边界框。"""
    params = config or UIEDBaselineConfig()
    gray = _validate_image(image)
    gradient = gradient_map(gray)
    binary = cv2.threshold(
        gradient,
        params.gradient_threshold,
        255,
        cv2.THRESH_BINARY,
    )[1]
    kernel = np.ones(
        (params.close_kernel_size, params.close_kernel_size),
        dtype=np.uint8,
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = _remove_long_lines(binary, params)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=4,
    )
    components = []
    for label in range(1, component_count):
        x, y, width, height, pixel_area = (int(value) for value in stats[label])
        if width <= 3 or height <= 3:
            continue
        components.append(
            {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "area": width * height,
                "pixel_area": pixel_area,
            }
        )

    components = _filter_components(components, gray.shape[:2], params)
    components = _merge_intersecting_boxes(components, params)
    components.sort(key=lambda item: (item["y"], item["x"]))
    for index, component in enumerate(components):
        component["id"] = index
        component["normalized"] = {
            "x": round(component["x"] / gray.shape[1], 6),
            "y": round(component["y"] / gray.shape[0], 6),
            "width": round(component["width"] / gray.shape[1], 6),
            "height": round(component["height"] / gray.shape[0], 6),
        }

    return {
        "algorithm": "uied_baseline",
        "image_size": {"width": gray.shape[1], "height": gray.shape[0]},
        "parameters": asdict(params),
        "components": components,
        "gradient": gradient,
        "binary": binary,
    }
