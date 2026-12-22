import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
    from backend.app.algorithms.pipeline import analyze_screenshots
except ImportError:
    cv2 = None
    np = None


@unittest.skipIf(cv2 is None or np is None, "需要安装 requirements.txt 中的 OpenCV 和 NumPy")
class ScreenshotPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.baseline_path = self.root / "baseline.png"
        self.actual_path = self.root / "actual.png"
        self.diff_path = self.root / "diff.png"
        self.baseline = np.full((120, 160, 3), 255, dtype=np.uint8)
        cv2.rectangle(self.baseline, (30, 25), (90, 75), (20, 20, 20), -1)
        cv2.imwrite(str(self.baseline_path), self.baseline)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def write_actual(self, image) -> None:
        cv2.imwrite(str(self.actual_path), image)

    def test_joint_pipeline_persists_components_features_and_graphs(self) -> None:
        self.write_actual(self.baseline.copy())
        outcome = analyze_screenshots(
            self.baseline_path,
            self.actual_path,
            self.diff_path,
            "visual_layout",
        )
        self.assertEqual("PASS", outcome["comparison"]["status"])
        self.assertEqual("visual_layout", outcome["analysis"]["algorithm"])
        self.assertTrue(outcome["analysis"]["baseline_components"])
        self.assertTrue(outcome["analysis"]["actual_features"]["components"])
        self.assertIn("edges", outcome["analysis"]["actual_layout_graph"])
        self.assertTrue(self.diff_path.is_file())

    def test_feature_comparison_modes_run_independently(self) -> None:
        # ORB 比较需要包含角点和局部纹理的组件样本；纯色矩形保留在其他测试中。
        orb_sample = self.baseline.copy()
        rng = np.random.default_rng(42)
        texture = rng.integers(0, 256, size=(49, 59), dtype=np.uint8)
        orb_sample[26:75, 31:90] = np.repeat(texture[:, :, None], 3, axis=2)
        cv2.imwrite(str(self.baseline_path), orb_sample)
        self.write_actual(orb_sample.copy())
        for algorithm in ("uied_baseline", "orb_only", "visual_layout"):
            with self.subTest(algorithm=algorithm):
                result_path = self.root / f"{algorithm}.png"
                outcome = analyze_screenshots(
                    self.baseline_path,
                    self.actual_path,
                    result_path,
                    algorithm,
                )
                self.assertEqual(algorithm, outcome["comparison"]["algorithm"])
                diagnostics = {
                    "counts": outcome["comparison"]["component_counts"],
                    "baseline": [
                        {
                            "id": item["component_id"],
                            "bbox": item["bbox"],
                            "orb_keypoints": item["orb"]["keypoint_count"],
                            "descriptor_shape": item["orb"]["descriptor_shape"],
                        }
                        for item in outcome["analysis"].get("baseline_features", {}).get("components", [])
                    ],
                    "actual": [
                        {
                            "id": item["component_id"],
                            "bbox": item["bbox"],
                            "orb_keypoints": item["orb"]["keypoint_count"],
                            "descriptor_shape": item["orb"]["descriptor_shape"],
                        }
                        for item in outcome["analysis"].get("actual_features", {}).get("components", [])
                    ],
                    "unmatched_baseline": outcome["comparison"].get("unmatched_baseline"),
                    "unmatched_actual": outcome["comparison"].get("unmatched_actual"),
                }
                self.assertGreater(
                    outcome["comparison"]["component_counts"]["matched"],
                    0,
                    msg=f"组件匹配诊断：{diagnostics}",
                )
                self.assertTrue(result_path.is_file())

    def test_no_baseline_still_saves_segmentation_for_baseline_creation(self) -> None:
        self.write_actual(self.baseline.copy())
        outcome = analyze_screenshots(None, self.actual_path, None, "uied_baseline")
        self.assertEqual("WARN", outcome["comparison"]["status"])
        self.assertGreater(outcome["comparison"]["component_count"], 0)
        self.assertTrue(outcome["analysis"]["actual_features"]["components"])

    def test_pixel_difference_is_a_separate_comparison_mode(self) -> None:
        actual = self.baseline.copy()
        cv2.rectangle(actual, (100, 25), (130, 55), (0, 0, 0), -1)
        self.write_actual(actual)
        outcome = analyze_screenshots(
            self.baseline_path,
            self.actual_path,
            self.diff_path,
            "pixel_difference",
        )
        self.assertEqual("pixel_difference", outcome["comparison"]["algorithm"])
        self.assertNotEqual("visual_layout", outcome["comparison"]["algorithm"])
        self.assertTrue(outcome["comparison"]["boxes"])
        self.assertTrue(self.diff_path.is_file())


if __name__ == "__main__":
    unittest.main()
