import base64
import unittest

try:
    import cv2
    import numpy as np
    from backend.app.algorithms.features import (
        FeatureConfig,
        extract_component_features,
    )
except ImportError:
    cv2 = None
    np = None


@unittest.skipIf(cv2 is None or np is None, "需要安装 requirements.txt 中的 OpenCV 和 NumPy")
class ComponentFeatureTests(unittest.TestCase):
    def test_features_include_orb_color_texture_and_geometry(self) -> None:
        image = np.full((120, 160, 3), 255, dtype=np.uint8)
        for y in range(20, 90, 8):
            for x in range(30, 100, 8):
                cv2.rectangle(image, (x, y), (x + 3, y + 3), (0, 0, 180), -1)
        components = [{"id": 7, "x": 20, "y": 10, "width": 100, "height": 90}]

        result = extract_component_features(image, components, FeatureConfig())

        self.assertEqual("component_features_v1", result["algorithm"])
        feature = result["components"][0]
        self.assertEqual(7, feature["component_id"])
        self.assertEqual([20, 10, 100, 90], [
            feature["bbox"]["x"],
            feature["bbox"]["y"],
            feature["bbox"]["width"],
            feature["bbox"]["height"],
        ])
        self.assertEqual(16, len(feature["texture_histogram"]))
        self.assertAlmostEqual(1.0, sum(feature["texture_histogram"]), places=4)
        for histogram in feature["color_histogram"].values():
            self.assertEqual(16, len(histogram))
            self.assertAlmostEqual(1.0, sum(histogram), places=4)
        self.assertGreater(feature["orb"]["keypoint_count"], 0)
        descriptor_shape = feature["orb"]["descriptor_shape"]
        descriptor_bytes = base64.b64decode(feature["orb"]["data"])
        self.assertEqual(descriptor_shape[0] * descriptor_shape[1], len(descriptor_bytes))
        self.assertAlmostEqual(0.125, feature["geometry"]["normalized_x"])

    def test_grayscale_input_and_empty_component_list(self) -> None:
        image = np.full((40, 50), 128, dtype=np.uint8)
        result = extract_component_features(image, [])
        self.assertEqual([], result["components"])
        self.assertEqual({"width": 50, "height": 40}, result["image_size"])

    def test_invalid_component_bounds_raise_clear_error(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "不在截图范围内"):
            extract_component_features(
                image,
                [{"id": 4, "x": 30, "y": 0, "width": 5, "height": 5}],
            )


if __name__ == "__main__":
    unittest.main()
