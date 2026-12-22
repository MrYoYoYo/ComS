import base64
import unittest

from backend.app.algorithms.layout_graph import build_layout_graph
from backend.app.algorithms.matching import (
    MatchingConfig,
    _visual_cost,
    _hungarian_assignment,
    match_components,
)


class MatchingTests(unittest.TestCase):
    def feature(self, component_id: int, x: int = 10) -> dict:
        histogram = [1.0] + [0.0] * 15
        return {
            "component_id": component_id,
            "bbox": {"x": x, "y": 10, "width": 20, "height": 20},
            "geometry": {
                "normalized_x": x / 100,
                "normalized_y": 0.1,
                "normalized_width": 0.2,
                "normalized_height": 0.2,
                "normalized_area": 0.04,
                "aspect_ratio": 1.0,
            },
            "orb": {"descriptor_shape": None, "data": None},
            "color_histogram": {"h": histogram, "s": histogram, "v": histogram},
            "texture_histogram": histogram,
        }

    def graph(self, components: list[dict]) -> dict:
        return build_layout_graph(components, {"width": 100, "height": 100})

    def test_orb_only_ignores_color_and_texture_when_descriptors_are_missing(self) -> None:
        first = self.feature(1)
        second = self.feature(2)
        result = _visual_cost(first, second, MatchingConfig(orb_only=True))
        self.assertEqual(0.0, result["similarity"])
        self.assertEqual(1.0, result["cost"])

    def test_orb_only_uses_orb_descriptors_without_color_or_texture(self) -> None:
        first = self.feature(1)
        second = self.feature(2)
        descriptors = base64.b64encode(bytes([0] * 32)).decode("ascii")
        first["orb"] = {"descriptor_shape": [1, 32], "data": descriptors}
        second["orb"] = {"descriptor_shape": [1, 32], "data": descriptors}
        second["color_histogram"] = {key: [0.0] * 16 for key in ("h", "s", "v")}
        second["texture_histogram"] = [0.0] * 16
        result = _visual_cost(first, second, MatchingConfig(orb_only=True))
        self.assertEqual(1.0, result["similarity"])
        self.assertEqual(0.0, result["cost"])

    def test_hungarian_finds_global_minimum_not_greedy_pairing(self) -> None:
        assignment = _hungarian_assignment([[1.0, 2.0], [1.1, 100.0]])
        self.assertEqual([(0, 1), (1, 0)], assignment)

    def test_identical_feature_and_layout_are_matched(self) -> None:
        components = [{"id": 5, "x": 10, "y": 10, "width": 20, "height": 20}]
        features = {"components": [self.feature(5)]}
        result = match_components(
            features,
            features,
            self.graph(components),
            self.graph(components),
        )
        self.assertEqual([(5, 5)], [
            (item["baseline_id"], item["actual_id"]) for item in result["matches"]
        ])
        self.assertEqual(0.0, result["matches"][0]["total_cost"])
        self.assertEqual(1, len(result["cost_matrix"]))

    def test_threshold_allows_components_to_remain_unmatched(self) -> None:
        baseline_components = [{"id": 1, "x": 10, "y": 10, "width": 20, "height": 20}]
        actual_components = [{"id": 2, "x": 10, "y": 10, "width": 20, "height": 20}]
        baseline_features = {"components": [self.feature(1)]}
        actual_feature = self.feature(2)
        actual_feature["color_histogram"] = {
            key: [0.0] * 15 + [1.0]
            for key in ("h", "s", "v")
        }
        actual_feature["texture_histogram"] = [0.0] * 15 + [1.0]
        result = match_components(
            baseline_features,
            {"components": [actual_feature]},
            self.graph(baseline_components),
            self.graph(actual_components),
            MatchingConfig(match_threshold=0.4),
        )
        self.assertEqual([], result["matches"])
        self.assertEqual([1], result["unmatched_baseline"])
        self.assertEqual([2], result["unmatched_actual"])

    def test_empty_sides_and_invalid_inputs_are_handled(self) -> None:
        empty_graph = self.graph([])
        result = match_components(
            {"components": []},
            {"components": [self.feature(3)]},
            empty_graph,
            self.graph([{"id": 3, "x": 1, "y": 1, "width": 10, "height": 10}]),
        )
        self.assertEqual([3], result["unmatched_actual"])
        with self.assertRaisesRegex(ValueError, "门限"):
            match_components(
                {"components": []},
                {"components": []},
                empty_graph,
                empty_graph,
                MatchingConfig(match_threshold=1.1),
            )


if __name__ == "__main__":
    unittest.main()
