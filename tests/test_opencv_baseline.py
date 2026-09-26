
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from opencv.glcm_analyzer import (  # noqa: E402
    GLCMEmulsionAnalyzer,
    evaluate_samples,
)


class OpenCVGLCMTests(unittest.TestCase):
    def test_quantization_is_exact_and_validates_input(self):
        analyzer = GLCMEmulsionAnalyzer()
        image = np.array([[0, 15, 16, 31, 32, 254, 255]], dtype=np.uint8)

        quantized = analyzer.quantize_grayscale(image)

        np.testing.assert_array_equal(
            quantized,
            np.array([[0, 0, 1, 1, 2, 15, 15]], dtype=np.uint8),
        )
        with self.assertRaisesRegex(ValueError, "single-channel"):
            analyzer.quantize_grayscale(np.zeros((8, 8, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "empty"):
            analyzer.quantize_grayscale(np.empty((0, 0), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "\\[0, 255\\]"):
            analyzer.quantize_grayscale(np.array([[256]], dtype=np.int16))

    def test_uniform_image_has_normalized_symmetric_glcm_and_zero_contrast(self):
        analyzer = GLCMEmulsionAnalyzer()
        image = np.zeros((8, 8), dtype=np.uint8)

        glcm = analyzer.build_glcm(image)

        self.assertAlmostEqual(float(glcm.sum()), 1.0)
        np.testing.assert_allclose(glcm, glcm.T)
        self.assertAlmostEqual(glcm[0, 0], 1.0)
        self.assertAlmostEqual(analyzer.extract_contrast(image), 0.0)

    def test_two_level_pattern_has_known_glcm_and_contrast(self):
        analyzer = GLCMEmulsionAnalyzer()
        image = np.array([[0, 255], [0, 255]], dtype=np.uint8)

        glcm = analyzer.build_glcm(image)

        self.assertAlmostEqual(float(glcm.sum()), 1.0)
        np.testing.assert_allclose(glcm, glcm.T)
        self.assertAlmostEqual(glcm[0, 0], 0.25)
        self.assertAlmostEqual(glcm[15, 15], 0.25)
        self.assertAlmostEqual(glcm[0, 15], 0.25)
        self.assertAlmostEqual(glcm[15, 0], 0.25)
        self.assertAlmostEqual(analyzer.extract_contrast(image), 112.5)

    def test_two_anchor_calibration_interpolation_bounds_and_errors(self):
        analyzer = GLCMEmulsionAnalyzer()
        with self.assertRaisesRegex(RuntimeError, "calibrated"):
            analyzer.predict(7.0)
        with self.assertRaisesRegex(ValueError, "empty"):
            analyzer.fit_calibration([])
        with self.assertRaisesRegex(ValueError, "missing calibration anchor"):
            analyzer.fit_calibration([{"truth": 0.0, "contrast": 10.0}])
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            analyzer.fit_calibration(
                [
                    {"truth": 0.0, "contrast": 5.0},
                    {"truth": 100.0, "contrast": 5.0},
                ]
            )
        with self.assertRaisesRegex(ValueError, "greater mean contrast"):
            analyzer.fit_calibration(
                [
                    {"truth": 0.0, "contrast": 3.0},
                    {"truth": 100.0, "contrast": 11.0},
                ]
            )

        analyzer.fit_calibration(
            [
                {"truth": 0.0, "contrast": 10.0},
                {"truth": 0.0, "contrast": 12.0},
                {"truth": 20.0, "contrast": 8.0},
                {"truth": 100.0, "contrast": 2.0},
                {"truth": 100.0, "contrast": 4.0},
            ]
        )

        self.assertEqual(analyzer.contrast_0_percent, 11.0)
        self.assertEqual(analyzer.contrast_100_percent, 3.0)
        self.assertAlmostEqual(analyzer.predict(11.0), 0.0)
        self.assertAlmostEqual(analyzer.predict(7.0), 50.0)
        self.assertAlmostEqual(analyzer.predict(3.0), 100.0)
        self.assertEqual(analyzer.predict(20.0), 0.0)
        self.assertEqual(analyzer.predict(0.0), 100.0)
        with self.assertRaisesRegex(ValueError, "finite"):
            analyzer.predict(float("nan"))

    def test_calibration_json_round_trip_and_bad_schema(self):
        analyzer = GLCMEmulsionAnalyzer()
        analyzer.fit_calibration(
            [
                {"truth": 0.0, "contrast": 11.0},
                {"truth": 100.0, "contrast": 3.0},
            ]
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "calibration.json"
            analyzer.save_calibration(path, {"source": "unit-test"})
            restored = GLCMEmulsionAnalyzer.load_calibration(path)

            self.assertEqual(restored.contrast_0_percent, analyzer.contrast_0_percent)
            self.assertEqual(restored.contrast_100_percent, analyzer.contrast_100_percent)
            self.assertEqual(restored.metadata, {"source": "unit-test"})
            self.assertAlmostEqual(restored.predict(7.0), 50.0)

            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["schema_version"] = 999
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema version"):
                GLCMEmulsionAnalyzer.load_calibration(path)

    def test_evaluate_samples_returns_known_shared_metrics(self):
        analyzer = GLCMEmulsionAnalyzer()
        analyzer.fit_calibration(
            [
                {"truth": 0.0, "contrast": 100.0},
                {"truth": 100.0, "contrast": 0.0},
            ]
        )
        samples = [
            {"truth": 0.0, "contrast": 100.0},
            {"truth": 20.0, "contrast": 71.0},
            {"truth": 100.0, "contrast": 9.0},
        ]

        predictions, overall, per_label = evaluate_samples(analyzer, samples)

        for actual, expected in zip(predictions, (0.0, 29.0, 91.0)):
            self.assertAlmostEqual(actual, expected, places=10)
        self.assertAlmostEqual(overall["mae_percent"], 6.0)
        self.assertAlmostEqual(overall["rmse_percent"], math.sqrt(54.0))
        self.assertAlmostEqual(overall["mbe_percent"], 0.0)
        self.assertAlmostEqual(overall["within_5_percent"], 100.0 / 3.0)
        self.assertAlmostEqual(overall["within_10_percent"], 100.0)
        self.assertEqual(set(per_label), {0, 20, 100})
        self.assertAlmostEqual(per_label[20]["mae_percent"], 9.0)
        self.assertAlmostEqual(per_label[100]["mbe_percent"], -9.0)


if __name__ == "__main__":
    unittest.main()
