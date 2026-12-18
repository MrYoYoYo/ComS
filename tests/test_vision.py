import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
    from backend.app.vision import (
        _find_edge_overflow,
        _find_overlaps,
        compare_images,
    )
except ImportError:
    cv2 = None
    np = None


@unittest.skipIf(cv2 is None or np is None, "需要安装 requirements.txt 中的 OpenCV 和 NumPy")
class VisualComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def compare(self, baseline, actual) -> dict:
        baseline_path = self.root / "baseline.png"
        actual_path = self.root / "actual.png"
        diff_path = self.root / "diff.png"
        cv2.imwrite(str(baseline_path), baseline)
        cv2.imwrite(str(actual_path), actual)
        return compare_images(baseline_path, actual_path, diff_path)

    def image(self, value: int = 255):
        return np.full((240, 320, 3), value, dtype=np.uint8)

    def test_identical_images_pass(self) -> None:
        image = self.image()
        cv2.rectangle(image, (40, 40), (90, 80), (20, 20, 20), -1)
        result = self.compare(image, image.copy())
        self.assertEqual("PASS", result["status"])
        self.assertEqual("无明显差异", result["issues"][0]["type"])

    def test_shifted_component_is_detected(self) -> None:
        baseline = self.image()
        actual = self.image()
        cv2.rectangle(baseline, (40, 40), (80, 80), (20, 20, 20), -1)
        cv2.rectangle(actual, (80, 40), (120, 80), (20, 20, 20), -1)
        result = self.compare(baseline, actual)
        types = [issue["type"] for issue in result["issues"]]
        self.assertIn("组件偏移", types)

    def test_missing_component_is_detected(self) -> None:
        baseline = self.image()
        actual = self.image()
        cv2.rectangle(baseline, (40, 40), (80, 80), (20, 20, 20), -1)
        result = self.compare(baseline, actual)
        types = [issue["type"] for issue in result["issues"]]
        self.assertIn("组件缺失", types)

    def test_resized_component_is_detected(self) -> None:
        baseline = self.image()
        actual = self.image()
        cv2.rectangle(baseline, (40, 40), (80, 80), (20, 20, 20), -1)
        cv2.rectangle(actual, (40, 40), (100, 100), (20, 20, 20), -1)
        result = self.compare(baseline, actual)
        types = [issue["type"] for issue in result["issues"]]
        self.assertTrue({"尺寸异常", "越界异常"}.intersection(types))

    def test_overlapping_components_are_detected(self) -> None:
        components = [
            {"x": 40, "y": 40, "width": 60, "height": 60, "area": 3600},
            {"x": 70, "y": 70, "width": 60, "height": 60, "area": 3600},
        ]
        issues = _find_overlaps(components)
        self.assertTrue(issues)
        self.assertEqual("组件重叠", issues[0]["type"])

    def test_edge_overflow_is_detected(self) -> None:
        components = [
            {"x": 0, "y": 20, "width": 320, "height": 80, "area": 25600},
        ]
        issues = _find_edge_overflow(components, 320, 240)
        self.assertTrue(issues)
        self.assertEqual("越界异常", issues[0]["type"])

    def test_page_size_change_is_detected(self) -> None:
        baseline = self.image()
        actual = np.full((200, 280, 3), 255, dtype=np.uint8)
        cv2.rectangle(baseline, (40, 40), (80, 80), (20, 20, 20), -1)
        cv2.rectangle(actual, (40, 40), (80, 80), (20, 20, 20), -1)
        result = self.compare(baseline, actual)
        types = [issue["type"] for issue in result["issues"]]
        self.assertIn("尺寸异常", types)


if __name__ == "__main__":
    unittest.main()
