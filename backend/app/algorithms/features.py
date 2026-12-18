import base64
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FeatureConfig:
    """组件视觉特征提取参数。"""

    orb_max_features: int = 128
    orb_edge_threshold: int = 31
    color_histogram_bins: int = 16
    texture_histogram_bins: int = 16


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("输入截图为空")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError("输入截图必须为灰度、BGR 或 BGRA 图像")


def _component_crop(image: np.ndarray, component: dict) -> np.ndarray:
    x = int(component["x"])
    y = int(component["y"])
    width = int(component["width"])
    height = int(component["height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"组件 {component.get('id', '?')} 的边界框尺寸无效")
    left = max(0, x)
    top = max(0, y)
    right = min(image.shape[1], x + width)
    bottom = min(image.shape[0], y + height)
    if right <= left or bottom <= top:
        raise ValueError(f"组件 {component.get('id', '?')} 不在截图范围内")
    return image[top:bottom, left:right]


def _color_histogram(
    crop: np.ndarray,
    bins: int,
) -> dict[str, list[float]]:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    result = {}
    for channel, name, upper in ((0, "h", 180), (1, "s", 256), (2, "v", 256)):
        histogram = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [bins],
            [0, upper],
        ).flatten()
        total = float(histogram.sum())
        normalized = histogram / total if total else histogram
        result[name] = [round(float(value), 6) for value in normalized]
    return result


def _lbp_histogram(gray: np.ndarray, bins: int) -> list[float]:
    """计算八邻域局部二值模式，并输出归一化纹理直方图。"""
    padded = np.pad(gray, 1, mode="reflect")
    center = padded[1:-1, 1:-1]
    pattern = np.zeros(center.shape, dtype=np.uint8)
    neighbors = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
    )
    for bit, (offset_y, offset_x) in enumerate(neighbors):
        neighbor = padded[1 + offset_y : 1 + offset_y + gray.shape[0],
                          1 + offset_x : 1 + offset_x + gray.shape[1]]
        pattern |= ((neighbor >= center).astype(np.uint8) << bit)
    histogram = np.histogram(pattern, bins=bins, range=(0, 256))[0].astype(np.float32)
    total = float(histogram.sum())
    normalized = histogram / total if total else histogram
    return [round(float(value), 6) for value in normalized]


def _orb_feature(crop: np.ndarray, config: FeatureConfig) -> dict:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edge_threshold = min(
        config.orb_edge_threshold,
        max(3, min(gray.shape[:2]) // 4),
    )
    orb = cv2.ORB_create(
        nfeatures=config.orb_max_features,
        edgeThreshold=edge_threshold,
    )
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if descriptors is None:
        return {"keypoint_count": len(keypoints), "descriptor_shape": None, "data": None}
    encoded = base64.b64encode(descriptors.tobytes()).decode("ascii")
    return {
        "keypoint_count": len(keypoints),
        "descriptor_shape": [int(descriptors.shape[0]), int(descriptors.shape[1])],
        "data": encoded,
    }


def extract_component_features(
    image: np.ndarray,
    components: list[dict],
    config: FeatureConfig | None = None,
) -> dict:
    """为切片边界框提取 ORB、颜色、纹理和归一化几何特征。"""
    params = config or FeatureConfig()
    bgr = _to_bgr(image)
    image_height, image_width = bgr.shape[:2]
    features = []
    for component in components:
        crop = _component_crop(bgr, component)
        height, width = crop.shape[:2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        features.append(
            {
                "component_id": component.get("id"),
                "bbox": {
                    "x": int(component["x"]),
                    "y": int(component["y"]),
                    "width": int(component["width"]),
                    "height": int(component["height"]),
                },
                "geometry": {
                    "normalized_x": round(component["x"] / image_width, 6),
                    "normalized_y": round(component["y"] / image_height, 6),
                    "normalized_width": round(component["width"] / image_width, 6),
                    "normalized_height": round(component["height"] / image_height, 6),
                    "normalized_area": round(
                        component["width"] * component["height"]
                        / (image_width * image_height),
                        8,
                    ),
                    "aspect_ratio": round(component["width"] / component["height"], 6),
                },
                "orb": _orb_feature(crop, params),
                "color_histogram": _color_histogram(
                    crop,
                    params.color_histogram_bins,
                ),
                "texture_histogram": _lbp_histogram(
                    gray,
                    params.texture_histogram_bins,
                ),
            }
        )
    return {
        "algorithm": "component_features_v1",
        "image_size": {"width": image_width, "height": image_height},
        "parameters": asdict(params),
        "components": features,
    }
