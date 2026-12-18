from dataclasses import asdict, dataclass, field, replace

import numpy as np

from backend.app.algorithms.uied_baseline import (
    UIEDBaselineConfig,
    detect_components,
)


@dataclass(frozen=True)
class WebUIImprovedConfig:
    """针对网页截图的组件闭合与文本碎片聚合参数。"""

    baseline: UIEDBaselineConfig = field(default_factory=UIEDBaselineConfig)
    adaptive_close_ratio: float = 0.004
    max_close_kernel_size: int = 9
    max_text_height_ratio: float = 0.045
    text_gap_height_ratio: float = 1.5
    min_vertical_overlap_ratio: float = 0.55
    max_fragment_width_height_ratio: float = 4.0


def _adaptive_kernel_size(
    width: int,
    height: int,
    config: WebUIImprovedConfig,
) -> int:
    scale = min(width, height)
    requested = max(3, int(round(scale * config.adaptive_close_ratio)))
    if requested % 2 == 0:
        requested += 1
    maximum = max(3, config.max_close_kernel_size)
    if maximum % 2 == 0:
        maximum -= 1
    return min(requested, maximum)


def _vertical_overlap_ratio(first: dict, second: dict) -> float:
    overlap = max(
        0,
        min(first["y"] + first["height"], second["y"] + second["height"])
        - max(first["y"], second["y"]),
    )
    return overlap / max(1, min(first["height"], second["height"]))


def coalesce_text_fragments(
    components: list[dict],
    image_height: int,
    config: WebUIImprovedConfig | None = None,
) -> list[dict]:
    """合并同一文本行中被边缘切片分开的窄小视觉片段。"""
    params = config or WebUIImprovedConfig()
    max_height = max(1, image_height * params.max_text_height_ratio)
    fragments = []
    preserved = []
    for component in components:
        if (
            component["height"] <= max_height
            and component["width"] / max(1, component["height"])
            <= params.max_fragment_width_height_ratio
        ):
            fragments.append(component)
        else:
            preserved.append(component)

    fragments.sort(key=lambda item: (item["y"], item["x"]))
    lines: list[list[dict]] = []
    for fragment in fragments:
        destination = None
        for line in reversed(lines):
            line_box = _line_box(line)
            height_ratio = max(line_box["height"], fragment["height"]) / max(
                1, min(line_box["height"], fragment["height"])
            )
            gap = max(0, fragment["x"] - (line_box["x"] + line_box["width"]))
            max_gap = max(
                2,
                int(max(line_box["height"], fragment["height"]) * params.text_gap_height_ratio),
            )
            if (
                height_ratio <= 2.0
                and gap <= max_gap
                and _vertical_overlap_ratio(line_box, fragment)
                >= params.min_vertical_overlap_ratio
            ):
                destination = line
                break
        if destination is None:
            lines.append([fragment])
        else:
            destination.append(fragment)

    merged = []
    for line in lines:
        if len(line) == 1:
            merged.append(line[0])
            continue
        box = _line_box(line)
        merged.append(
            {
                **box,
                "area": box["width"] * box["height"],
                "pixel_area": sum(item.get("pixel_area", 0) for item in line),
                "member_ids": [item["id"] for item in line],
                "kind": "aligned_fragments",
            }
        )

    output = sorted(preserved + merged, key=lambda item: (item["y"], item["x"]))
    for index, component in enumerate(output):
        if "member_ids" not in component:
            component["member_ids"] = [component["id"]]
        component["id"] = index
    return output


def _line_box(line: list[dict]) -> dict:
    left = min(item["x"] for item in line)
    top = min(item["y"] for item in line)
    right = max(item["x"] + item["width"] for item in line)
    bottom = max(item["y"] + item["height"] for item in line)
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def detect_web_components(
    image: np.ndarray,
    config: WebUIImprovedConfig | None = None,
) -> dict:
    """运行分辨率自适应预处理和网页文本碎片聚合。"""
    params = config or WebUIImprovedConfig()
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("输入截图为空")
    height, width = image.shape[:2]
    kernel_size = _adaptive_kernel_size(width, height, params)
    baseline_config = replace(params.baseline, close_kernel_size=kernel_size)
    result = detect_components(image, baseline_config)
    components = coalesce_text_fragments(
        result["components"],
        image_height=height,
        config=params,
    )
    for component in components:
        component["normalized"] = {
            "x": round(component["x"] / width, 6),
            "y": round(component["y"] / height, 6),
            "width": round(component["width"] / width, 6),
            "height": round(component["height"] / height, 6),
        }
    return {
        "algorithm": "webui_improved",
        "image_size": result["image_size"],
        "parameters": asdict(params),
        "effective_baseline_parameters": result["parameters"],
        "components": components,
        "gradient": result["gradient"],
        "binary": result["binary"],
    }
