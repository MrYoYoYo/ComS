from dataclasses import asdict, dataclass
from math import hypot


@dataclass(frozen=True)
class LayoutGraphConfig:
    """截图组件空间关系图的稀疏化参数。"""

    max_neighbors_per_component: int = 6
    minimum_containment_ratio: float = 1.0
    include_overlap_edges: bool = True


def _validate_components(
    components: list[dict],
    viewport: dict,
) -> list[dict]:
    width = viewport.get("width", 0)
    height = viewport.get("height", 0)
    if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
        raise ValueError("视口宽高必须为数字")
    if width <= 0 or height <= 0:
        raise ValueError("视口宽高必须大于零")

    nodes = []
    seen_ids = set()
    for index, component in enumerate(components):
        x = component.get("x")
        y = component.get("y")
        box_width = component.get("width")
        box_height = component.get("height")
        if not all(isinstance(value, (int, float)) for value in (x, y, box_width, box_height)):
            raise ValueError(f"组件 {index} 的边界框必须是数字")
        if box_width <= 0 or box_height <= 0:
            raise ValueError(f"组件 {index} 的边界框尺寸必须大于零")
        component_id = component.get("id", index)
        if component_id in seen_ids:
            raise ValueError(f"组件编号重复：{component_id}")
        seen_ids.add(component_id)
        center_x = x + box_width / 2
        center_y = y + box_height / 2
        nodes.append(
            {
                "id": component_id,
                "bbox": {
                    "x": x,
                    "y": y,
                    "width": box_width,
                    "height": box_height,
                },
                "normalized_bbox": {
                    "x": round(x / width, 6),
                    "y": round(y / height, 6),
                    "width": round(box_width / width, 6),
                    "height": round(box_height / height, 6),
                },
                "center": {
                    "x": round(center_x, 3),
                    "y": round(center_y, 3),
                    "normalized_x": round(center_x / width, 6),
                    "normalized_y": round(center_y / height, 6),
                },
                "area": box_width * box_height,
                "aspect_ratio": round(box_width / box_height, 6),
                "parent_id": None,
                "hierarchy_depth": 0,
            }
        )
    return nodes


def _intersection(first: dict, second: dict) -> tuple[float, float, float]:
    a = first["bbox"]
    b = second["bbox"]
    width = max(0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    height = max(
        0,
        min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]),
    )
    area = width * height
    union = first["area"] + second["area"] - area
    return area, union, area / max(union, 1)


def _direction(first: dict, second: dict, overlap: float) -> str:
    if overlap > 0:
        return "overlap"
    dx = second["center"]["normalized_x"] - first["center"]["normalized_x"]
    dy = second["center"]["normalized_y"] - first["center"]["normalized_y"]
    if abs(dx) >= abs(dy):
        return "right" if dx >= 0 else "left"
    return "below" if dy >= 0 else "above"


def _spatial_edge(
    first: dict,
    second: dict,
    viewport: dict,
) -> dict:
    intersection, _, iou = _intersection(first, second)
    dx = second["center"]["normalized_x"] - first["center"]["normalized_x"]
    dy = second["center"]["normalized_y"] - first["center"]["normalized_y"]
    first_box = first["bbox"]
    second_box = second["bbox"]
    return {
        "type": "spatial",
        "source": first["id"],
        "target": second["id"],
        "direction": _direction(first, second, intersection),
        "distance": round(hypot(dx, dy), 6),
        "delta_x": round(dx, 6),
        "delta_y": round(dy, 6),
        "gap_x": round(
            (second_box["x"] - first_box["x"] - first_box["width"])
            / viewport["width"],
            6,
        ),
        "gap_y": round(
            (second_box["y"] - first_box["y"] - first_box["height"])
            / viewport["height"],
            6,
        ),
        "width_ratio": round(second_box["width"] / first_box["width"], 6),
        "height_ratio": round(second_box["height"] / first_box["height"], 6),
        "area_ratio": round(second["area"] / first["area"], 6),
        "intersection_over_union": round(iou, 6),
    }


def _find_parent(nodes: list[dict], config: LayoutGraphConfig) -> None:
    for child in nodes:
        containers = []
        for parent in nodes:
            if parent["id"] == child["id"] or parent["area"] <= child["area"]:
                continue
            parent_box = parent["bbox"]
            child_box = child["bbox"]
            contained_area = max(
                0,
                min(
                    parent_box["x"] + parent_box["width"],
                    child_box["x"] + child_box["width"],
                )
                - max(parent_box["x"], child_box["x"]),
            ) * max(
                0,
                min(
                    parent_box["y"] + parent_box["height"],
                    child_box["y"] + child_box["height"],
                )
                - max(parent_box["y"], child_box["y"]),
            )
            ratio = contained_area / max(child["area"], 1)
            if ratio >= config.minimum_containment_ratio:
                containers.append(parent)
        if containers:
            child["parent_id"] = min(containers, key=lambda node: node["area"])["id"]

    by_id = {node["id"]: node for node in nodes}
    for node in nodes:
        parent_id = node["parent_id"]
        visited = {node["id"]}
        while parent_id is not None:
            if parent_id in visited:
                node["parent_id"] = None
                node["hierarchy_depth"] = 0
                break
            visited.add(parent_id)
            node["hierarchy_depth"] += 1
            parent_id = by_id[parent_id]["parent_id"]


def build_layout_graph(
    components: list[dict],
    viewport: dict,
    config: LayoutGraphConfig | None = None,
) -> dict:
    """从截图组件边界框生成包含层级和相对空间关系的稀疏图。"""
    params = config or LayoutGraphConfig()
    if params.max_neighbors_per_component < 1:
        raise ValueError("每个组件的邻居数量至少为 1")
    nodes = _validate_components(components, viewport)
    _find_parent(nodes, params)
    indexed_nodes = {node["id"]: node for node in nodes}

    pairs = set()
    for node in nodes:
        neighbors = sorted(
            (other for other in nodes if other["id"] != node["id"]),
            key=lambda other: hypot(
                node["center"]["normalized_x"] - other["center"]["normalized_x"],
                node["center"]["normalized_y"] - other["center"]["normalized_y"],
            ),
        )
        for neighbor in neighbors[: params.max_neighbors_per_component]:
            pairs.add(frozenset((node["id"], neighbor["id"])))

    edges = []
    for pair in pairs:
        first_id, second_id = sorted(pair, key=lambda item: str(item))
        first, second = indexed_nodes[first_id], indexed_nodes[second_id]
        intersection, _, _ = _intersection(first, second)
        if intersection and not params.include_overlap_edges:
            continue
        edges.append(_spatial_edge(first, second, viewport))
        edges.append(_spatial_edge(second, first, viewport))

    for child in nodes:
        if child["parent_id"] is None:
            continue
        parent = indexed_nodes[child["parent_id"]]
        edges.append(
            {
                "type": "contains",
                "source": parent["id"],
                "target": child["id"],
                "direction": "contains",
                "distance": round(
                    hypot(
                        parent["center"]["normalized_x"]
                        - child["center"]["normalized_x"],
                        parent["center"]["normalized_y"]
                        - child["center"]["normalized_y"],
                    ),
                    6,
                ),
                "width_ratio": round(
                    child["bbox"]["width"] / parent["bbox"]["width"],
                    6,
                ),
                "height_ratio": round(
                    child["bbox"]["height"] / parent["bbox"]["height"],
                    6,
                ),
                "hierarchy_depth": child["hierarchy_depth"],
            }
        )

    edges.sort(key=lambda edge: (str(edge["source"]), str(edge["target"]), edge["type"]))
    return {
        "algorithm": "screenshot_layout_graph_v1",
        "viewport": {"width": viewport["width"], "height": viewport["height"]},
        "parameters": asdict(params),
        "nodes": nodes,
        "edges": edges,
    }
