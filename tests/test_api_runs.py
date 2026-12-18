import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import cv2
    import numpy as np
    from backend.app import main
except ImportError:
    cv2 = None
    np = None


@unittest.skipIf(cv2 is None or np is None, "需要安装 requirements.txt 中的 OpenCV 和 NumPy")
class RunApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_saves_component_analysis_and_history_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            screenshot_directory = root / "screenshots"
            result_directory = root / "results"
            screenshot_directory.mkdir()
            result_directory.mkdir()
            original_values = (
                main.SCREENSHOT_DIR,
                main.RESULT_DIR,
                main.RUNS_FILE,
            )
            main.SCREENSHOT_DIR = screenshot_directory
            main.RESULT_DIR = result_directory
            main.RUNS_FILE = root / "runs.json"
            try:
                async def capture(url, output_path, browser_name, viewport):
                    image = np.full((120, 160, 3), 255, dtype=np.uint8)
                    cv2.rectangle(image, (30, 25), (90, 75), (20, 20, 20), -1)
                    cv2.imwrite(output_path, image)

                with patch("backend.app.main.capture_screenshot", new=capture):
                    result = await main.create_run(
                        main.RunRequest(
                            url="https://example.com",
                            algorithm="visual_layout",
                        )
                    )

                self.assertEqual("WARN", result["status"])
                self.assertEqual("visual_layout", result["comparison"]["algorithm"])
                self.assertTrue((result_directory / f"{result['id']}.json").is_file())
                analysis = json.loads(
                    (result_directory / f"{result['id']}.json").read_text(encoding="utf-8")
                )
                self.assertTrue(analysis["actual_components"])
                self.assertTrue(analysis["actual_features"]["components"])
                self.assertEqual(
                    result["id"],
                    json.loads(main.RUNS_FILE.read_text(encoding="utf-8"))[0]["id"],
                )
            finally:
                (
                    main.SCREENSHOT_DIR,
                    main.RESULT_DIR,
                    main.RUNS_FILE,
                ) = original_values


if __name__ == "__main__":
    unittest.main()
