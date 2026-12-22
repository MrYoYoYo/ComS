from dataclasses import asdict, dataclass

from backend.app.algorithms.matching import MatchingConfig, match_components


@dataclass(frozen=True)
class AnomalyConfig:
    """布局异常与响应式检查的阈值。"""

    position_delta_threshold: float = 0.025
    size_ratio_threshold: float = 0.2
    overlap_ratio_threshold: float = 0.1
    boundary_tolerance: float = 0.005


def _index_nodes(graph: dict) -> dict:
    return {node["id"]: node for node in graph.get("nodes", [])}


def _intersection_ratio(first: dict, second: dict) -> float:
    a = first["normalized_bbox"]
    b = second["normalized_bbox"]
    width = max(0.0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    height = max(
        0.0,
        min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]),
    )
    intersection = width * height
    return intersection / max(
        min(a["width"] * a["height"], b["width"] * b["height"]),
        1e-8,
    )


def _outside_viewport(node: dict, tolerance: float) -> dict | None:
    box = node["normalized_bbox"]
    overflow = {
        "left": max(0.0, -box["x"]),
        "top": max(0.0, -box["y"]),
        "right": max(0.0, box["x"] + box["width"] - 1),
        "bottom": max(0.0, box["y"] + box["height"] - 1),
    }
    exceeded = {edge: round(value, 6) for edge, value in overflow.items() if value > tolerance}
    return exceeded or None


def _issue(
    issue_type: str,
    component_ids: list,
    bbox: dict | None,
    severity: float,
    description: str,
    baseline_bbox: dict | None = None,
) -> dict:
    result = {
        "type": issue_type,
        "component_ids": component_ids,
        "bbox": bbox,
        "severity": round(min(1.0, max(0.0, severity)), 6),
        "description": description,
    }
    if baseline_bbox is not None:
        result["baseline_bbox"] = baseline_bbox
    return result


def compare_layout_failures(
    baseline_graph: dict,
    actual_graph: dict,
    matching: dict,
    config: AnomalyConfig | None = None,
) -> dict:
    """依据匹配和空间关系差异报告同视口布局异常。"""
    params = config or AnomalyConfig()
    baseline_nodes = _index_nodes(baseline_graph)
    actual_nodes = _index_nodes(actual_graph)
    mapping = {
        item["baseline_id"]: item["actual_id"]
        for item in matching.get("matches", [])
    }
    reverse_mapping = {actual_id: baseline_id for baseline_id, actual_id in mapping.items()}
    issues = []
    changes = []

    for baseline_id in matching.get("unmatched_baseline", []):
        node = baseline_nodes.get(baseline_id)
        issues.append(
            _issue(
                "组件缺失",
                [baseline_id],
                node["bbox"] if node else None,
                1.0,
                "基准布局中的组件没有匹配到实际组件",
            )
        )
    for actual_id in matching.get("unmatched_actual", []):
        node = actual_nodes.get(actual_id)
        issues.append(
            _issue(
                "新增组件",
                [actual_id],
                node["bbox"] if node else None,
                0.6,
                "实际布局中出现未匹配到基准组件的区域",
            )
        )

    for baseline_id, actual_id in mapping.items():
        baseline_node = baseline_nodes.get(baseline_id)
        actual_node = actual_nodes.get(actual_id)
        if not baseline_node or not actual_node:
            continue
        baseline_center = baseline_node["center"]
        actual_center = actual_node["center"]
        dx = actual_center["normalized_x"] - baseline_center["normalized_x"]
        dy = actual_center["normalized_y"] - baseline_center["normalized_y"]
        position_delta = (dx * dx + dy * dy) ** 0.5
        changes.append(
            {
                "baseline_id": baseline_id,
                "actual_id": actual_id,
                "normalized_delta": {"x": round(dx, 6), "y": round(dy, 6)},
                "position_delta": round(position_delta, 6),
            }
        )
        if position_delta > params.position_delta_threshold:
            issues.append(
                _issue(
                    "组件偏移",
                    [baseline_id, actual_id],
                    actual_node["bbox"],
                    position_delta,
                    f"归一化位置偏移 dx={dx:+.3f}, dy={dy:+.3f}",
                    baseline_node["bbox"],
                )
            )

        baseline_box = baseline_node["normalized_bbox"]
        actual_box = actual_node["normalized_bbox"]
        width_change = abs(actual_box["width"] / max(baseline_box["width"], 1e-8) - 1)
        height_change = abs(actual_box["height"] / max(baseline_box["height"], 1e-8) - 1)
        area_change = abs(
            actual_box["width"] * actual_box["height"]
            / max(baseline_box["width"] * baseline_box["height"], 1e-8)
            - 1
        )
        size_change = max(width_change, height_change, area_change)
        if size_change > params.size_ratio_threshold:
            issues.append(
                _issue(
                    "尺寸异常",
                    [baseline_id, actual_id],
                    actual_node["bbox"],
                    size_change,
                    (
                        f"归一化尺寸变化 width={width_change:.3f}, "
                        f"height={height_change:.3f}, area={area_change:.3f}"
                    ),
                    baseline_node["bbox"],
                )
            )
        overflow = _outside_viewport(actual_node, params.boundary_tolerance)
        if overflow:
            issues.append(
                _issue(
                    "组件越界",
                    [baseline_id, actual_id],
                    actual_node["bbox"],
                    max(overflow.values()),
                    f"组件超出视口边界：{overflow}",
                    baseline_node["bbox"],
                )
            )

    baseline_ids = list(baseline_nodes)
    for index, first_baseline_id in enumerate(baseline_ids):
        first_actual_id = mapping.get(first_baseline_id)
        if first_actual_id is None:
            continue
        for second_baseline_id in baseline_ids[index + 1 :]:
            second_actual_id = mapping.get(second_baseline_id)
            if second_actual_id is None:
                continue
            first_baseline = baseline_nodes[first_baseline_id]
            second_baseline = baseline_nodes[second_baseline_id]
            first_actual = actual_nodes[first_actual_id]
            second_actual = actual_nodes[second_actual_id]
            before = _intersection_ratio(first_baseline, second_baseline)
            after = _intersection_ratio(first_actual, second_actual)
            if before <= params.overlap_ratio_threshold < after:
                issues.append(
                    _issue(
                        "组件重叠",
                        [first_actual_id, second_actual_id],
                        first_actual["bbox"],
                        after - before,
                        "两个基准中不重叠的组件在实际布局中发生交叠",
                        first_baseline["bbox"],
                    )
                )

    baseline_to_actual = mapping
    for baseline_child_id, baseline_child in baseline_nodes.items():
        baseline_parent_id = baseline_child.get("parent_id")
        actual_child_id = baseline_to_actual.get(baseline_child_id)
        actual_parent_id = baseline_to_actual.get(baseline_parent_id)
        if (
            baseline_parent_id is None
            or actual_child_id is None
            or actual_parent_id is None
        ):
            continue
        actual_child = actual_nodes[actual_child_id]["normalized_bbox"]
        actual_parent = actual_nodes[actual_parent_id]["normalized_bbox"]
        protrusion = max(
            actual_parent["x"] - actual_child["x"],
            actual_parent["y"] - actual_child["y"],
            actual_child["x"] + actual_child["width"]
            - actual_parent["x"]
            - actual_parent["width"],
            actual_child["y"] + actual_child["height"]
            - actual_parent["y"]
            - actual_parent["height"],
            0.0,
        )
        if protrusion > params.boundary_tolerance:
            issues.append(
                _issue(
                    "容器越界",
                    [actual_child_id, actual_parent_id],
                    actual_nodes[actual_child_id]["bbox"],
                    protrusion,
                    "组件超出其基准对应容器的边界",
                    baseline_nodes[baseline_child_id]["bbox"],
                )
            )

    critical_types = {"组件缺失", "组件重叠", "组件越界", "容器越界"}
    status = (
        "FAIL"
        if any(issue["type"] in critical_types for issue in issues)
        else "WARN" if issues else "PASS"
    )
    return {
        "algorithm": "layout_anomaly_check_v1",
        "parameters": asdict(params),
        "status": status,
        "matched_count": len(mapping),
        "changes": changes,
        "issues": issues,
    }


def _edge_directions(graph: dict, allowed_ids: set | None = None) -> dict:
    directions = {}
    for edge in graph.get("edges", []):
        if edge.get("type") != "spatial":
            continue
        source, target = edge["source"], edge["target"]
        if allowed_ids is None or (source in allowed_ids and target in allowed_ids):
            directions[(source, target)] = edge["direction"]
    return directions


def analyze_responsive_layouts(
    snapshots: list[dict],
    matching_config: MatchingConfig | None = None,
    anomaly_config: AnomalyConfig | None = None,
) -> dict:
    """跨视口记录组件显隐、正常重排和新增的重叠/越界风险。"""
    if len(snapshots) < 2:
        raise ValueError("响应式分析至少需要两个视口截图")
    ordered = sorted(snapshots, key=lambda item: item["graph"]["viewport"]["width"])
    widths = [item["graph"]["viewport"]["width"] for item in ordered]
    if len(set(widths)) != len(widths):
        raise ValueError("响应式分析中的视口宽度不能重复")

    config = anomaly_config or AnomalyConfig()
    transitions = []
    failures = []
    for first, second in zip(ordered, ordered[1:]):
        first_graph = first["graph"]
        second_graph = second["graph"]
        matching = match_components(
            first["features"],
            second["features"],
            first_graph,
            second_graph,
            matching_config,
        )
        mapping = {
            item["baseline_id"]: item["actual_id"]
            for item in matching["matches"]
        }
        pair = {
            "from_width": first_graph["viewport"]["width"],
            "to_width": second_graph["viewport"]["width"],
            "visibility_changes": {
                "hidden": matching["unmatched_baseline"],
                "shown": matching["unmatched_actual"],
            },
            "reflows": [],
            "overlaps": [],
            "overflow": [],
        }

        first_directions = _edge_directions(first_graph, set(mapping))
        second_directions = _edge_directions(second_graph, set(mapping.values()))
        for (first_source, first_target), direction in first_directions.items():
            actual_source = mapping[first_source]
            actual_target = mapping[first_target]
            counterpart_direction = second_directions.get((actual_source, actual_target))
            if counterpart_direction and counterpart_direction != direction:
                pair["reflows"].append(
                    {
                        "component_ids": [first_source, first_target],
                        "from_relation": direction,
                        "to_relation": counterpart_direction,
                        "classification": "响应式重排（记录，不直接判为故障）",
                    }
                )

        first_nodes = _index_nodes(first_graph)
        second_nodes = _index_nodes(second_graph)
        matched_ids = list(mapping)
        for index, first_id in enumerate(matched_ids):
            for second_id in matched_ids[index + 1 :]:
                before = _intersection_ratio(first_nodes[first_id], first_nodes[second_id])
                actual_first_id = mapping[first_id]
                actual_second_id = mapping[second_id]
                after = _intersection_ratio(
                    second_nodes[actual_first_id],
                    second_nodes[actual_second_id],
                )
                if before <= config.overlap_ratio_threshold < after:
                    pair["overlaps"].append(
                        {
                            "component_ids": [actual_first_id, actual_second_id],
                            "overlap_ratio": round(after, 6),
                        }
                    )
        for node in second_graph.get("nodes", []):
            overflow = _outside_viewport(node, config.boundary_tolerance)
            if overflow:
                pair["overflow"].append(
                    {
                        "component_id": node["id"],
                        "bbox": node["bbox"],
                        "overflow": overflow,
                    }
                )
        if pair["overlaps"] or pair["overflow"]:
            failures.append(pair)
        transitions.append(pair)

    return {
        "algorithm": "responsive_layout_analysis_v1",
        "viewports": widths,
        "status": "FAIL" if failures else "PASS",
        "transitions": transitions,
        "failures": failures,
    }
