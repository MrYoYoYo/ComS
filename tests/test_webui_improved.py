import unittest

try:
    import cv2
    import numpy as np
    from backend.app.algorithms.webui_improved import (
        WebUIImprovedConfig,
        _adaptive_kernel_size,
        coalesce_text_fragments,
        detect_web_components,
    )
except ImportError:
    cv2 = None
    np = None


@unittest.skipIf(cv2 is None or np is None, "需要安装 requirements.txt 中的 OpenCV 和 NumPy")
class WebUIImprovedTests(unittest.TestCase):
    def test_adaptive_kernel_scales_with_viewport(self) -> None:
        config = WebUIImprovedConfig()
        self.assertEqual(3, _adaptive_kernel_size(320, 240, config))
        self.assertEqual(5, _adaptive_kernel_size(1440, 900, config))

    def test_aligned_fragments_merge_and_separate_rows_remain(self) -> None:
        components = [
            {"id": 0, "x": 10, "y": 20, "width": 6, "height": 12, "area": 72},
            {"id": 1, "x": 22, "y": 21, "width": 8, "height": 11, "area": 88},
            {"id": 2, "x": 10, "y": 60, "width": 8, "height": 12, "area": 96},
            {"id": 3, "x": 120, "y": 20, "width": 80, "height": 40, "area": 3200},
        ]
        result = coalesce_text_fragments(components, image_height=400)
        grouped = next(item for item in result if item.get("kind") == "aligned_fragments")
        self.assertEqual([0, 1], grouped["member_ids"])
        self.assertEqual((10, 20, 20, 12), (
            grouped["x"], grouped["y"], grouped["width"], grouped["height"]
        ))
        self.assertEqual(3, len(result))
        self.assertTrue(any(item["id"] == 1 and item["x"] == 120 for item in result))

    def test_web_variant_reports_its_effective_parameters(self) -> None:
        image = np.full((120, 160, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (30, 25), (90, 75), (20, 20, 20), -1)
        result = detect_web_components(image)
        self.assertEqual("webui_improved", result["algorithm"])
        self.assertEqual(3, result["effective_baseline_parameters"]["close_kernel_size"])
        self.assertTrue(result["components"])


if __name__ == "__main__":
    unittest.main()
