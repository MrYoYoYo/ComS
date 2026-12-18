import unittest

from backend.app.algorithms.anomalies import (
    analyze_responsive_layouts,
    compare_layout_failures,
)
from backend.app.algorithms.layout_graph import build_layout_graph


class LayoutAnomalyTests(unittest.TestCase):
    def graph(self, components: list[dict], width: int = 100, height: int = 100) -> dict:
        return build_layout_graph(components, {"width": width, "height": height})

    def features(self, components: list[dict], image_width: int = 100) -> dict:
        items = []
        for component in components:
            hue = [0.0] * 16
            hue[component["id"] % 16] = 1.0
            histogram = [1.0] + [0.0] * 15
            items.append(
                {
                    "component_id": component["id"],
                    "geometry": {
                        "normalized_width": component["width"] / image_width,
                        "normalized_height": component["height"] / 100,
                        "normalized_area": component["width"] * component["height"]
                        / (image_width * 100),
                    },
                    "orb": {"descriptor_shape": None, "data": None},
                    "color_histogram": {
                        "h": hue,
                        "s": histogram,
                        "v": histogram,
                    },
                    "texture_histogram": histogram,
                }
            )
        return {"components": items}

    def test_matched_component_offset_is_reported_in_normalized_coordinates(self) -> None:
        baseline = [{"id": 1, "x": 10, "y": 10, "width": 20, "height": 20}]
        actual = [{"id": 9, "x": 25, "y": 10, "width": 20, "height": 20}]
        result = compare_layout_failures(
            self.graph(baseline),
            self.graph(actual),
            {
                "matches": [{"baseline_id": 1, "actual_id": 9}],
                "unmatched_baseline": [],
                "unmatched_actual": [],
            },
        )
        self.assertEqual("WARN", result["status"])
        self.assertEqual("组件偏移", result["issues"][0]["type"])
        self.assertEqual(0.15, result["issues"][0]["severity"])

    def test_missing_component_is_reported(self) -> None:
        baseline = [{"id": 1, "x": 10, "y": 10, "width": 20, "height": 20}]
        result = compare_layout_failures(
            self.graph(baseline),
            self.graph([]),
            {
                "matches": [],
                "unmatched_baseline": [1],
                "unmatched_actual": [],
            },
        )
        self.assertEqual("组件缺失", result["issues"][0]["type"])

    def test_new_overlap_and_viewport_overflow_are_reported(self) -> None:
        baseline = [
            {"id": 1, "x": 5, "y": 10, "width": 20, "height": 20},
            {"id": 2, "x": 50, "y": 10, "width": 20, "height": 20},
        ]
        actual = [
            {"id": 11, "x": 75, "y": 10, "width": 30, "height": 20},
            {"id": 22, "x": 90, "y": 10, "width": 20, "height": 20},
        ]
        result = compare_layout_failures(
            self.graph(baseline),
            self.graph(actual),
            {
                "matches": [
                    {"baseline_id": 1, "actual_id": 11},
                    {"baseline_id": 2, "actual_id": 22},
                ],
                "unmatched_baseline": [],
                "unmatched_actual": [],
            },
        )
        issue_types = {issue["type"] for issue in result["issues"]}
        self.assertIn("组件重叠", issue_types)
        self.assertIn("组件越界", issue_types)

    def test_container_protrusion_is_reported(self) -> None:
        baseline = [
            {"id": 1, "x": 10, "y": 10, "width": 80, "height": 80},
            {"id": 2, "x": 20, "y": 20, "width": 20, "height": 20},
        ]
        actual = [
            {"id": 11, "x": 10, "y": 10, "width": 80, "height": 80},
            {"id": 22, "x": 75, "y": 20, "width": 20, "height": 20},
        ]
        result = compare_layout_failures(
            self.graph(baseline),
            self.graph(actual),
            {
                "matches": [
                    {"baseline_id": 1, "actual_id": 11},
                    {"baseline_id": 2, "actual_id": 22},
                ],
                "unmatched_baseline": [],
                "unmatched_actual": [],
            },
        )
        self.assertIn("容器越界", {issue["type"] for issue in result["issues"]})

    def test_responsive_reflow_is_reported_as_information_not_failure(self) -> None:
        wide = [
            {"id": 1, "x": 20, "y": 20, "width": 20, "height": 20},
            {"id": 2, "x": 120, "y": 20, "width": 20, "height": 20},
        ]
        narrow = [
            {"id": 1, "x": 20, "y": 20, "width": 20, "height": 20},
            {"id": 2, "x": 20, "y": 60, "width": 20, "height": 20},
        ]
        result = analyze_responsive_layouts(
            [
                {
                    "features": self.features(wide, image_width=200),
                    "graph": self.graph(wide, width=200),
                },
                {
                    "features": self.features(narrow, image_width=100),
                    "graph": self.graph(narrow, width=100),
                },
            ]
        )
        self.assertEqual("PASS", result["status"])
        self.assertTrue(result["transitions"][0]["reflows"])
        self.assertEqual([], result["failures"])


if __name__ == "__main__":
    unittest.main()
