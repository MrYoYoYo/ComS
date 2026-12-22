import base64
from dataclasses import asdict, dataclass
from math import log

import cv2
import numpy as np


@dataclass(frozen=True)
class MatchingConfig:
    """视觉与布局联合匹配的权重和门限。"""

    alpha: float = 0.6
    beta: float = 0.4
    orb_weight: float = 0.6
    orb_only: bool = False
    color_weight: float = 0.25
    texture_weight: float = 0.15
    direction_weight: float = 0.25
    distance_weight: float = 0.25
    size_weight: float = 0.3
    hierarchy_weight: float = 0.2
    match_threshold: float = 0.62
    max_neighbor_distances: int = 4


def _validate_config(config: MatchingConfig) -> None:
    if config.alpha < 0 or config.beta < 0 or config.alpha + config.beta == 0:
        raise ValueError("视觉和布局权重必须非负且总和大于零")
    if not 0 <= config.match_threshold <= 1:
        raise ValueError("匹配门限必须位于 0 到 1 之间")
    weights = (
        config.orb_weight,
        config.color_weight,
        config.texture_weight,
        config.direction_weight,
        config.distance_weight,
        config.size_weight,
        config.hierarchy_weight,
    )
    if any(weight < 0 for weight in weights):
        raise ValueError("子项权重不能为负数")
    if config.max_neighbor_distances < 1:
        raise ValueError("邻居距离样本数量至少为 1")


def _histogram_similarity(first: list[float], second: list[float]) -> float:
    first_array = np.asarray(first, dtype=np.float32)
    second_array = np.asarray(second, dtype=np.float32)
    if first_array.shape != second_array.shape or first_array.size == 0:
        return 0.0
    first_sum = float(first_array.sum())
    second_sum = float(second_array.sum())
    if first_sum == 0 or second_sum == 0:
        return 0.0
    first_array /= first_sum
    second_array /= second_sum
    coefficient = float(np.sqrt(first_array * second_array).sum())
    return min(1.0, max(0.0, coefficient))


def _orb_similarity(first: dict | None, second: dict | None) -> float | None:
    if not first or not second or not first.get("data") or not second.get("data"):
        return None
    first_shape = first.get("descriptor_shape")
    second_shape = second.get("descriptor_shape")
    if not first_shape or not second_shape:
        return None
    first_bytes = base64.b64decode(first["data"], validate=True)
    second_bytes = base64.b64decode(second["data"], validate=True)
    first_descriptors = np.frombuffer(first_bytes, dtype=np.uint8).reshape(first_shape)
    second_descriptors = np.frombuffer(second_bytes, dtype=np.uint8).reshape(second_shape)
    if first_descriptors.size == 0 or second_descriptors.size == 0:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(
        first_descriptors,
        second_descriptors,
    )
    if not matches:
        return 0.0
    matches = sorted(matches, key=lambda item: item.distance)
    coverage = len(matches) / min(len(first_descriptors), len(second_descriptors))
    quality = sum(max(0.0, 1.0 - match.distance / 256.0) for match in matches) / len(matches)
    return min(1.0, coverage) * quality


def _visual_cost(first: dict, second: dict, config: MatchingConfig) -> dict:
    modalities = []
    orb_score = _orb_similarity(first.get("orb"), second.get("orb"))
    if config.orb_only:
        similarity = orb_score if orb_score is not None else 0.0
        return {
            "similarity": round(similarity, 6),
            "cost": round(1.0 - similarity, 6),
            "orb_similarity": None if orb_score is None else round(orb_score, 6),
        }
    if orb_score is not None:
        modalities.append((config.orb_weight, orb_score))

    first_color = first.get("color_histogram", {})
    second_color = second.get("color_histogram", {})
    color_names = sorted(set(first_color) & set(second_color))
    if color_names:
        color_score = sum(
            _histogram_similarity(first_color[name], second_color[name])
            for name in color_names
        ) / len(color_names)
        modalities.append((config.color_weight, color_score))

    if first.get("texture_histogram") is not None and second.get("texture_histogram") is not None:
        texture_score = _histogram_similarity(
            first["texture_histogram"],
            second["texture_histogram"],
        )
        modalities.append((config.texture_weight, texture_score))

    if not modalities:
        similarity = 0.0
    else:
        total_weight = sum(weight for weight, _ in modalities)
        similarity = sum(weight * score for weight, score in modalities) / total_weight
    return {
        "similarity": round(similarity, 6),
        "cost": round(1.0 - similarity, 6),
        "orb_similarity": None if orb_score is None else round(orb_score, 6),
    }


def _edge_profiles(graph: dict) -> dict:
    profiles = {
        node["id"]: {
            "directions": {},
            "distances": [],
            "children": 0,
            "parent_id": node.get("parent_id"),
            "depth": node.get("hierarchy_depth", 0),
        }
        for node in graph.get("nodes", [])
    }
    for edge in graph.get("edges", []):
        if edge.get("type") == "contains":
            if edge["source"] in profiles:
                profiles[edge["source"]]["children"] += 1
            continue
        if edge.get("type") != "spatial" or edge.get("source") not in profiles:
            continue
        profile = profiles[edge["source"]]
        direction = edge.get("direction", "overlap")
        profile["directions"][direction] = profile["directions"].get(direction, 0) + 1
        profile["distances"].append(float(edge.get("distance", 0.0)))
    for profile in profiles.values():
        profile["distances"].sort()
    return profiles


def _direction_distance(first: dict, second: dict) -> float:
    directions = ("above", "below", "left", "right", "overlap")
    first_total = max(1, sum(first["directions"].values()))
    second_total = max(1, sum(second["directions"].values()))
    return sum(
        abs(
            first["directions"].get(direction, 0) / first_total
            - second["directions"].get(direction, 0) / second_total
        )
        for direction in directions
    ) / 2


def _distance_distance(first: dict, second: dict, config: MatchingConfig) -> float:
    first_values = first["distances"][: config.max_neighbor_distances]
    second_values = second["distances"][: config.max_neighbor_distances]
    count = max(len(first_values), len(second_values), 1)
    first_values += [1.0] * (count - len(first_values))
    second_values += [1.0] * (count - len(second_values))
    return min(
        1.0,
        sum(abs(a - b) for a, b in zip(first_values, second_values)) / count,
    )


def _size_distance(first: dict, second: dict) -> float:
    first_geometry = first.get("geometry", {})
    second_geometry = second.get("geometry", {})
    differences = []
    for key in ("normalized_width", "normalized_height", "normalized_area"):
        a = max(float(first_geometry.get(key, 0.0)), 1e-8)
        b = max(float(second_geometry.get(key, 0.0)), 1e-8)
        differences.append(min(1.0, abs(log(a / b)) / log(16)))
    return sum(differences) / len(differences)


def _hierarchy_distance(first: dict, second: dict) -> float:
    parent_penalty = 0.5 if (first["parent_id"] is None) != (second["parent_id"] is None) else 0.0
    depth_penalty = min(1.0, abs(first["depth"] - second["depth"]) / 4)
    child_penalty = min(1.0, abs(first["children"] - second["children"]) / 4)
    return parent_penalty + (depth_penalty + child_penalty) / 2


def _layout_cost(
    first_feature: dict,
    second_feature: dict,
    first_profile: dict,
    second_profile: dict,
    config: MatchingConfig,
) -> dict:
    differences = {
        "direction": _direction_distance(first_profile, second_profile),
        "distance": _distance_distance(first_profile, second_profile, config),
        "size": _size_distance(first_feature, second_feature),
        "hierarchy": _hierarchy_distance(first_profile, second_profile),
    }
    weights = {
        "direction": config.direction_weight,
        "distance": config.distance_weight,
        "size": config.size_weight,
        "hierarchy": config.hierarchy_weight,
    }
    total_weight = sum(weights.values())
    cost = (
        sum(weights[key] * differences[key] for key in differences) / total_weight
        if total_weight
        else 0.0
    )
    return {
        "cost": round(cost, 6),
        "differences": {key: round(value, 6) for key, value in differences.items()},
    }


def _hungarian_assignment(costs: list[list[float]]) -> list[tuple[int, int]]:
    """使用匈牙利算法求解方阵全局最小代价指派。"""
    size = len(costs)
    if size == 0:
        return []
    if any(len(row) != size for row in costs):
        raise ValueError("匈牙利算法输入必须是方阵")
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for row in range(1, size + 1):
        p[0] = row
        column0 = 0
        minimum = [float("inf")] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = float("inf")
            column1 = 0
            for column in range(1, size + 1):
                if used[column]:
                    continue
                current = costs[row0 - 1][column - 1] - u[row0] - v[column]
                if current < minimum[column]:
                    minimum[column] = current
                    way[column] = column0
                if minimum[column] < delta:
                    delta = minimum[column]
                    column1 = column
            for column in range(size + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break
    return sorted(
        (p[column] - 1, column - 1)
        for column in range(1, size + 1)
        if p[column] > 0
    )


def _feature_index(features: dict) -> dict:
    indexed = {}
    for item in features.get("components", []):
        component_id = item.get("component_id")
        if component_id is None:
            raise ValueError("组件特征缺少 component_id")
        if component_id in indexed:
            raise ValueError(f"组件特征编号重复：{component_id}")
        indexed[component_id] = item
    return indexed


def match_components(
    baseline_features: dict,
    actual_features: dict,
    baseline_graph: dict,
    actual_graph: dict,
    config: MatchingConfig | None = None,
) -> dict:
    """联合视觉与布局代价，并通过带虚拟节点的匈牙利算法匹配组件。"""
    params = config or MatchingConfig()
    _validate_config(params)
    baseline = _feature_index(baseline_features)
    actual = _feature_index(actual_features)
    baseline_ids = list(baseline)
    actual_ids = list(actual)
    baseline_profiles = _edge_profiles(baseline_graph)
    actual_profiles = _edge_profiles(actual_graph)
    match_costs = []
    details = {}

    for baseline_id in baseline_ids:
        row = []
        if baseline_id not in baseline_profiles:
            raise ValueError(f"基准组件 {baseline_id} 缺少布局图节点")
        for actual_id in actual_ids:
            if actual_id not in actual_profiles:
                raise ValueError(f"实际组件 {actual_id} 缺少布局图节点")
            visual = _visual_cost(baseline[baseline_id], actual[actual_id], params)
            layout = _layout_cost(
                baseline[baseline_id],
                actual[actual_id],
                baseline_profiles[baseline_id],
                actual_profiles[actual_id],
                params,
            )
            total = (
                params.alpha * visual["cost"] + params.beta * layout["cost"]
            ) / (params.alpha + params.beta)
            row.append(total)
            details[(baseline_id, actual_id)] = {
                "baseline_id": baseline_id,
                "actual_id": actual_id,
                "visual": visual,
                "layout": layout,
                "total_cost": round(total, 6),
            }
        match_costs.append(row)

    baseline_count = len(baseline_ids)
    actual_count = len(actual_ids)
    matrix_size = baseline_count + actual_count
    if matrix_size == 0:
        return {
            "algorithm": "visual_layout_hungarian_v1",
            "parameters": asdict(params),
            "cost_matrix": [],
            "matches": [],
            "unmatched_baseline": [],
            "unmatched_actual": [],
        }

    unmatched_cost = params.match_threshold * 0.55
    forbidden_cost = 1_000_000.0
    augmented = [[0.0] * matrix_size for _ in range(matrix_size)]
    for row in range(baseline_count):
        for column in range(actual_count):
            pair_cost = match_costs[row][column]
            augmented[row][column] = (
                pair_cost if pair_cost <= params.match_threshold else forbidden_cost
            )
        for column in range(actual_count, matrix_size):
            augmented[row][column] = unmatched_cost
    for row in range(baseline_count, matrix_size):
        for column in range(actual_count):
            augmented[row][column] = unmatched_cost

    assignment = _hungarian_assignment(augmented)
    matches = []
    unmatched_baseline = []
    matched_actual = set()
    for row, column in assignment:
        if row >= baseline_count:
            continue
        if column >= actual_count or augmented[row][column] >= forbidden_cost:
            unmatched_baseline.append(baseline_ids[row])
            continue
        baseline_id = baseline_ids[row]
        actual_id = actual_ids[column]
        pair = details[(baseline_id, actual_id)]
        matches.append(pair)
        matched_actual.add(actual_id)
    unmatched_actual = [component_id for component_id in actual_ids if component_id not in matched_actual]

    return {
        "algorithm": "visual_layout_hungarian_v1",
        "parameters": asdict(params),
        "cost_matrix": [
            {
                "baseline_id": baseline_id,
                "costs": [
                    details[(baseline_id, actual_id)]["total_cost"]
                    for actual_id in actual_ids
                ],
            }
            for baseline_id in baseline_ids
        ],
        "matches": matches,
        "unmatched_baseline": unmatched_baseline,
        "unmatched_actual": unmatched_actual,
    }
