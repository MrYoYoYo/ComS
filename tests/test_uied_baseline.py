import unittest

try:
    import cv2
    import numpy as np
    from backend.app.algorithms.uied_baseline import (
        UIEDBaselineConfig,
        _merge_intersecting_boxes,
        _remove_long_lines,
        detect_components,
        gradient_map,
    )
except ImportError:
    cv2 = None
    np = None


@unittest.skipIf(cv2 is None or np is None, "需要安装 requirements.txt 中的 OpenCV 和 NumPy")
class UIEDBaselineTests(unittest.TestCase):
    def test_gradient_map_returns_first_order_edges(self) -> None:
        image = np.full((40, 60), 255, dtype=np.uint8)
        image[10:30, 20:40] = 0
        gradient = gradient_map(image)
        self.assertEqual(image.shape, gradient.shape)
        self.assertGreater(int(gradient.max()), 0)
        self.assertEqual(0, int(gradient[15, 25]))

    def test_detection_returns_boxes_and_reproducibility_parameters(self) -> None:
        image = np.full((120, 160, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (30, 25), (90, 75), (20, 20, 20), -1)
        result = detect_components(image, UIEDBaselineConfig(min_component_area=20))
        self.assertEqual("uied_baseline", result["algorithm"])
        self.assertEqual(160, result["image_size"]["width"])
        self.assertEqual(20, result["parameters"]["min_component_area"])
        self.assertTrue(result["components"])
        box = result["components"][0]
        self.assertLessEqual(box["x"], 30)
        self.assertGreaterEqual(box["x"] + box["width"], 90)
        self.assertIn("normalized", box)

    def test_long_horizontal_rule_is_removed(self) -> None:
        image = np.zeros((80, 120), dtype=np.uint8)
        image[35:38, 2:118] = 255
        cleaned = _remove_long_lines(image, UIEDBaselineConfig())
        self.assertEqual(0, int(cv2.countNonZero(cleaned)))

    def test_small_local_rule_is_preserved(self) -> None:
        image = np.zeros((80, 120), dtype=np.uint8)
        image[35:38, 30:70] = 255
        cleaned = _remove_long_lines(image, UIEDBaselineConfig())
        self.assertGreater(int(cv2.countNonZero(cleaned)), 0)

    def test_overlapping_regions_merge_but_separate_boxes_remain(self) -> None:
        components = [
            {"x": 10, "y": 10, "width": 30, "height": 30, "area": 900, "pixel_area": 400},
            {"x": 35, "y": 15, "width": 30, "height": 30, "area": 900, "pixel_area": 400},
            {"x": 100, "y": 10, "width": 20, "height": 20, "area": 400, "pixel_area": 200},
        ]
        merged = _merge_intersecting_boxes(components, UIEDBaselineConfig())
        self.assertEqual(2, len(merged))
        self.assertEqual((10, 65), (merged[0]["x"], merged[0]["x"] + merged[0]["width"]))


if __name__ == "__main__":
    unittest.main()
