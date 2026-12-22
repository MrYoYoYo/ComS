import unittest

from backend.app.algorithms.layout_graph import (
    LayoutGraphConfig,
    build_layout_graph,
)


class LayoutGraphTests(unittest.TestCase):
    def test_nodes_have_normalized_geometry_and_containment_hierarchy(self) -> None:
        components = [
            {"id": 1, "x": 10, "y": 10, "width": 80, "height": 80},
            {"id": 2, "x": 20, "y": 25, "width": 10, "height": 10},
            {"id": 3, "x": 70, "y": 40, "width": 10, "height": 10},
        ]
        graph = build_layout_graph(components, {"width": 100, "height": 100})
        child = next(node for node in graph["nodes"] if node["id"] == 2)
        self.assertEqual(1, child["parent_id"])
        self.assertEqual(1, child["hierarchy_depth"])
        self.assertEqual(0.1, child["normalized_bbox"]["width"])
        containment = [
            edge for edge in graph["edges"] if edge["type"] == "contains"
        ]
        self.assertEqual({(1, 2), (1, 3)}, {
            (edge["source"], edge["target"]) for edge in containment
        })

    def test_spatial_edges_encode_direction_distance_and_size(self) -> None:
        components = [
            {"id": "left", "x": 10, "y": 40, "width": 20, "height": 20},
            {"id": "right", "x": 60, "y": 45, "width": 30, "height": 10},
        ]
        graph = build_layout_graph(components, {"width": 100, "height": 100})
        edge = next(
            item
            for item in graph["edges"]
            if item["type"] == "spatial"
            and item["source"] == "left"
            and item["target"] == "right"
        )
        self.assertEqual("right", edge["direction"])
        self.assertGreater(edge["distance"], 0)
        self.assertEqual(1.5, edge["width_ratio"])
        reverse = next(
            item
            for item in graph["edges"]
            if item["type"] == "spatial"
            and item["source"] == "right"
            and item["target"] == "left"
        )
        self.assertEqual("left", reverse["direction"])

    def test_neighbor_limit_keeps_graph_sparse(self) -> None:
        components = [
            {"id": index, "x": index * 30, "y": 10, "width": 10, "height": 10}
            for index in range(5)
        ]
        graph = build_layout_graph(
            components,
            {"width": 160, "height": 80},
            LayoutGraphConfig(max_neighbors_per_component=1),
        )
        spatial_pairs = {
            frozenset((edge["source"], edge["target"]))
            for edge in graph["edges"]
            if edge["type"] == "spatial"
        }
        self.assertLessEqual(len(spatial_pairs), len(components))

    def test_invalid_viewport_and_duplicate_component_ids_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "大于零"):
            build_layout_graph([], {"width": 0, "height": 100})
        with self.assertRaisesRegex(ValueError, "编号重复"):
            build_layout_graph(
                [
                    {"id": 1, "x": 0, "y": 0, "width": 10, "height": 10},
                    {"id": 1, "x": 20, "y": 0, "width": 10, "height": 10},
                ],
                {"width": 100, "height": 100},
            )


if __name__ == "__main__":
    unittest.main()
