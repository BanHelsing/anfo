
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from pipeline_common import (  # noqa: E402
    VALID_LABELS,
    VALID_SPLITS,
    cpu_state_dict,
    create_model,
    generate_manifest,
    load_state_dict_safely,
    regression_metrics,
    validate_manifest,
)


class PipelineCommonTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.data_dir = self.root / "recorte"
        self._create_dataset()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _create_dataset(self):
        timestamps = ("10.00.00", "10.00.20", "10.00.40", "10.01.00")
        for label in VALID_LABELS:
            folder = self.data_dir / ("00" if label == 0 else str(label))
            folder.mkdir(parents=True)
            for burst_index, timestamp in enumerate(timestamps):
                color = (label + burst_index * 7) % 256
                for suffix in ("", "-1"):
                    filename = (
                        f"placa_2026-05-06 {timestamp}{suffix}.png"
                    )
                    Image.new("RGB", (12, 12), (color, color, color)).save(
                        folder / filename
                    )

    def test_manifest_is_deterministic_and_group_safe(self):
        first_path = self.root / "first.csv"
        second_path = self.root / "second.csv"

        first = generate_manifest(self.data_dir, first_path, seed=42)
        second = generate_manifest(self.data_dir, second_path, seed=42)

        self.assertEqual(first, second)
        validate_manifest(self.data_dir, first)

        for label in VALID_LABELS:
            self.assertEqual(
                {record.split for record in first if record.label == label},
                set(VALID_SPLITS),
            )

        split_by_group = {}
        for record in first:
            split_by_group.setdefault(record.group_id, set()).add(record.split)
        self.assertTrue(all(len(splits) == 1 for splits in split_by_group.values()))

        same_timestamp = [
            record
            for record in first
            if record.label == 0 and record.timestamp.endswith("10:00:00")
        ]
        self.assertEqual(len(same_timestamp), 2)
        self.assertEqual(len({record.group_id for record in same_timestamp}), 1)
        self.assertEqual(len({record.split for record in same_timestamp}), 1)

    def test_manifest_validation_rejects_modified_image(self):
        manifest_path = self.root / "split.csv"
        records = generate_manifest(self.data_dir, manifest_path, seed=42)
        changed_path = self.data_dir / records[0].relative_path
        Image.new("RGB", (14, 14), (255, 0, 0)).save(changed_path)

        with self.assertRaisesRegex(ValueError, "mismatch"):
            validate_manifest(self.data_dir, records)

    def test_metrics_match_known_values(self):
        metrics = regression_metrics([0.0, 30.0, 90.0], [0.0, 20.0, 100.0])
        self.assertAlmostEqual(metrics["mae_percent"], 20.0 / 3.0)
        self.assertAlmostEqual(metrics["rmse_percent"], (200.0 / 3.0) ** 0.5)
        self.assertAlmostEqual(metrics["mbe_percent"], 0.0)
        self.assertAlmostEqual(metrics["within_5_percent"], 100.0 / 3.0)
        self.assertAlmostEqual(metrics["within_10_percent"], 100.0)

    def test_model_predictions_are_bounded_and_checkpoint_is_safe(self):
        model = create_model(pretrained=False, freeze_for_training=False)
        model.eval()
        with torch.no_grad():
            predictions = model(torch.randn(2, 3, 224, 224)).squeeze(dim=1)

        self.assertTrue(torch.all(predictions >= 0.0))
        self.assertTrue(torch.all(predictions <= 1.0))

        checkpoint = self.root / "model.pth"
        torch.save(cpu_state_dict(model), checkpoint)
        restored = create_model(pretrained=False, freeze_for_training=False)
        restored.load_state_dict(load_state_dict_safely(checkpoint))


if __name__ == "__main__":
    unittest.main()
