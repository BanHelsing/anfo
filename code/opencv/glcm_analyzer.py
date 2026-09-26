import argparse
import csv
import json
import math
import sys
from pathlib import Path, PurePosixPath

import cv2
import numpy as np


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from pipeline_common import (  # noqa: E402
    ManifestRecord,
    create_run_directory,
    manifest_fingerprint,
    metrics_by_label,
    read_manifest,
    records_for_split,
    regression_metrics,
    validate_manifest,
    write_json,
)


EXTRACTOR_VERSION = "glcm-haralick-contrast-v1"
CALIBRATION_SCHEMA_VERSION = 1
GLCM_LEVELS = 16
GLCM_DISTANCE = 1
GLCM_DIRECTIONS = ("horizontal", "vertical")
ANCHOR_EPSILON = 1e-12


def portable_path(path):
    """Represent project-local artifacts without machine-specific prefixes."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


class GLCMEmulsionAnalyzer:
    """Estimate emulsion percentage from two-anchor GLCM contrast."""

    def __init__(self):
        self.contrast_0_percent = None
        self.contrast_100_percent = None
        self.metadata = {}

    @staticmethod
    def quantize_grayscale(img_gray):
        """Quantize a single-channel 8-bit image from 256 to 16 levels."""
        image = np.asarray(img_gray)
        if image.ndim != 2:
            raise ValueError("GLCM extraction expects a single-channel image")
        if image.size == 0:
            raise ValueError("GLCM extraction received an empty image")
        if not np.issubdtype(image.dtype, np.number):
            raise ValueError("GLCM extraction expects numeric pixel values")
        if not np.isfinite(image).all():
            raise ValueError("GLCM extraction received non-finite pixel values")
        if float(np.min(image)) < 0.0 or float(np.max(image)) > 255.0:
            raise ValueError("GLCM extraction expects pixel values in [0, 255]")

        image_u16 = image.astype(np.uint16, copy=False)
        return ((image_u16 * GLCM_LEVELS) // 256).astype(np.uint8)

    @classmethod
    def build_glcm(cls, img_gray):
        """Build the symmetric normalized GLCM for d=1 at 0° and 90°."""
        quantized = cls.quantize_grayscale(img_gray)
        height, width = quantized.shape
        if height < 2 and width < 2:
            raise ValueError("GLCM extraction requires at least one adjacent pixel pair")

        counts = np.zeros(GLCM_LEVELS * GLCM_LEVELS, dtype=np.float64)
        if width > GLCM_DISTANCE:
            source = quantized[:, :-GLCM_DISTANCE].astype(np.intp, copy=False)
            target = quantized[:, GLCM_DISTANCE:].astype(np.intp, copy=False)
            encoded = source * GLCM_LEVELS + target
            counts += np.bincount(
                encoded.ravel(), minlength=GLCM_LEVELS * GLCM_LEVELS
            )
        if height > GLCM_DISTANCE:
            source = quantized[:-GLCM_DISTANCE, :].astype(np.intp, copy=False)
            target = quantized[GLCM_DISTANCE:, :].astype(np.intp, copy=False)
            encoded = source * GLCM_LEVELS + target
            counts += np.bincount(
                encoded.ravel(), minlength=GLCM_LEVELS * GLCM_LEVELS
            )

        glcm = counts.reshape((GLCM_LEVELS, GLCM_LEVELS))
        glcm = glcm + glcm.T
        total = float(np.sum(glcm))
        if total <= 0.0 or not math.isfinite(total):
            raise ValueError("GLCM normalization failed because no valid pairs exist")
        return glcm / total

    @classmethod
    def extract_contrast(cls, img_gray):
        """Return Haralick contrast from the normalized GLCM."""
        glcm = cls.build_glcm(img_gray)
        row, column = np.indices((GLCM_LEVELS, GLCM_LEVELS))
        contrast = float(np.sum(glcm * (row - column) ** 2))
        if not math.isfinite(contrast) or contrast < 0.0:
            raise ValueError("GLCM contrast must be finite and non-negative")
        return contrast

    def fit_calibration(self, train_samples):
        """Fit the 0% and 100% contrast anchors using training records only."""
        if not train_samples:
            raise ValueError("The training split is empty")

        grouped = {0.0: [], 100.0: []}
        for sample in train_samples:
            truth = float(sample["truth"])
            if truth in grouped:
                contrast = float(sample["contrast"])
                if not math.isfinite(contrast) or contrast < 0.0:
                    raise ValueError("Training contrasts must be finite and non-negative")
                grouped[truth].append(contrast)

        missing = [int(level) for level, values in grouped.items() if not values]
        if missing:
            labels = ", ".join(str(level) for level in missing)
            raise ValueError(f"Training split is missing calibration anchor(s): {labels}")

        contrast_0 = float(np.mean(grouped[0.0]))
        contrast_100 = float(np.mean(grouped[100.0]))
        if not all(math.isfinite(value) for value in (contrast_0, contrast_100)):
            raise ValueError("Calibration anchors must be finite")
        if abs(contrast_0 - contrast_100) <= ANCHOR_EPSILON:
            raise ValueError("Calibration anchors are indistinguishable")
        if contrast_0 <= contrast_100:
            raise ValueError(
                "Training data contradict the declared GLCM relation: "
                "0% emulsion must have greater mean contrast than 100%"
            )

        self.contrast_0_percent = contrast_0
        self.contrast_100_percent = contrast_100

    def predict(self, contrast):
        """Map GLCM contrast linearly to a percentage bounded to [0, 100]."""
        if self.contrast_0_percent is None or self.contrast_100_percent is None:
            raise RuntimeError("The analyzer must be calibrated before prediction")
        contrast = float(contrast)
        if not math.isfinite(contrast) or contrast < 0.0:
            raise ValueError("Prediction contrast must be finite and non-negative")

        denominator = self.contrast_0_percent - self.contrast_100_percent
        prediction = 100.0 * (self.contrast_0_percent - contrast) / denominator
        return float(np.clip(prediction, 0.0, 100.0))

    def save_calibration(
        self, filepath, metadata = None
    ):
        """Save the fitted two-anchor estimator as a portable JSON artifact."""
        if self.contrast_0_percent is None or self.contrast_100_percent is None:
            raise RuntimeError("Cannot save an analyzer that has not been calibrated")
        write_json(
            filepath,
            {
                "schema_version": CALIBRATION_SCHEMA_VERSION,
                "extractor_version": EXTRACTOR_VERSION,
                "parameters": {
                    "gray_levels": GLCM_LEVELS,
                    "distance_pixels": GLCM_DISTANCE,
                    "directions": list(GLCM_DIRECTIONS),
                    "symmetric": True,
                    "normalized": True,
                    "descriptor": "haralick_contrast",
                },
                "anchors": {
                    "contrast_0_percent": self.contrast_0_percent,
                    "contrast_100_percent": self.contrast_100_percent,
                },
                "metadata": metadata or {},
            },
        )

    @classmethod
    def load_calibration(cls, filepath):
        """Load and validate a calibration created by :meth:`save_calibration`."""
        try:
            with filepath.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read calibration '{filepath}': {exc}") from exc

        if payload.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
            raise ValueError("Unsupported calibration schema version")
        if payload.get("extractor_version") != EXTRACTOR_VERSION:
            raise ValueError("Calibration was created by a different feature extractor")

        expected_parameters = {
            "gray_levels": GLCM_LEVELS,
            "distance_pixels": GLCM_DISTANCE,
            "directions": list(GLCM_DIRECTIONS),
            "symmetric": True,
            "normalized": True,
            "descriptor": "haralick_contrast",
        }
        if payload.get("parameters") != expected_parameters:
            raise ValueError("Calibration GLCM parameters do not match this extractor")

        anchors = payload.get("anchors")
        if not isinstance(anchors, dict):
            raise ValueError("Calibration anchors are missing")
        try:
            contrast_0 = float(anchors["contrast_0_percent"])
            contrast_100 = float(anchors["contrast_100_percent"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Calibration anchors are invalid") from exc
        if not all(math.isfinite(value) and value >= 0.0 for value in (
            contrast_0, contrast_100
        )):
            raise ValueError("Calibration anchors must be finite and non-negative")
        if contrast_0 <= contrast_100 or abs(contrast_0 - contrast_100) <= ANCHOR_EPSILON:
            raise ValueError("Calibration anchors have an invalid order or separation")

        analyzer = cls()
        analyzer.contrast_0_percent = contrast_0
        analyzer.contrast_100_percent = contrast_100
        metadata = payload.get("metadata", {})
        analyzer.metadata = metadata if isinstance(metadata, dict) else {}
        return analyzer


def extract_samples(
    analyzer,
    data_dir,
    records,
):
    """Decode manifest images and attach their GLCM contrast."""
    samples = []
    total = len(records)
    print(f"Extracting GLCM contrast for {total} images...", flush=True)
    for index, record in enumerate(records, start=1):
        image_path = data_dir.joinpath(*PurePosixPath(record.relative_path).parts)
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"OpenCV could not decode: {record.relative_path}")
        samples.append(
            {
                "record": record,
                "truth": float(record.label),
                "contrast": analyzer.extract_contrast(image),
            }
        )
        if index % 100 == 0 or index == total:
            print(f"  extracted {index}/{total}", flush=True)
    return samples


def evaluate_samples(
    analyzer,
    samples,
):
    """Predict in-memory samples and return the shared project metrics."""
    predictions = [analyzer.predict(sample["contrast"]) for sample in samples]
    targets = [float(sample["truth"]) for sample in samples]
    return (
        predictions,
        regression_metrics(predictions, targets),
        metrics_by_label(predictions, targets),
    )


def write_predictions(
    path,
    samples,
    predictions,
):
    columns = [
        "relative_path",
        "group_id",
        "target_percent",
        "glcm_contrast",
        "prediction_percent",
        "error_percent",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for sample, prediction in zip(samples, predictions):
            record = sample["record"]
            target = float(sample["truth"])
            writer.writerow(
                [
                    record.relative_path,
                    record.group_id,
                    f"{target:.6f}",
                    f"{float(sample['contrast']):.12f}",
                    f"{prediction:.6f}",
                    f"{prediction - target:.6f}",
                ]
            )


def _split_metrics_payload(
    split,
    records,
    overall,
    per_label,
    fingerprint,
    manifest,
):
    return {
        "dataset_fingerprint": fingerprint,
        "manifest": portable_path(manifest),
        "method": "glcm_haralick_contrast_two_anchor",
        "split": split,
        "images": len(records),
        "groups": len({record.group_id for record in records}),
        "overall": overall,
        "per_label": per_label,
    }


def write_report(
    path,
    analyzer,
    train_records,
    split_results,
    fingerprint,
    manifest,
):
    """Write a human-readable report from measured run results."""
    lines = [
        "GLCM-HARALICK BASELINE EVALUATION",
        "==================================",
        f"Split manifest: {portable_path(manifest)}",
        f"Dataset fingerprint: {fingerprint}",
        f"Training images: {len(train_records)}",
        f"Training groups: {len({record.group_id for record in train_records})}",
        "",
        "Method: grayscale quantization to 16 levels; symmetric normalized",
        "GLCM from horizontal and vertical neighbours at d=1; Haralick",
        "contrast; two-anchor linear calibration fitted only on train 0/100.",
        "This is internal group-held-out validation, not external validation.",
        "",
        f"Train mean contrast at 0%: {analyzer.contrast_0_percent:.12f}",
        f"Train mean contrast at 100%: {analyzer.contrast_100_percent:.12f}",
    ]
    for split in ("validation", "test"):
        result = split_results[split]
        overall = result["overall"]
        lines.extend(
            [
                "",
                split.upper(),
                "-" * len(split),
                f"Images: {result['images']}",
                f"Groups: {result['groups']}",
                f"RMSE: {overall['rmse_percent']:.2f}%",
                f"MAE: {overall['mae_percent']:.2f}%",
                f"MBE: {overall['mbe_percent']:+.2f}%",
                f"Within +/-5%: {overall['within_5_percent']:.2f}%",
                f"Within +/-10%: {overall['within_10_percent']:.2f}%",
                "",
                "Per target:",
                "Target  Count    MAE   RMSE    MBE    Min    Max",
            ]
        )
        for target, metrics in sorted(result["per_label"].items()):
            lines.append(
                f"{int(target):>6}  {int(metrics['count']):>5}  "
                f"{metrics['mae_percent']:>5.2f}  "
                f"{metrics['rmse_percent']:>5.2f}  "
                f"{metrics['mbe_percent']:>+6.2f}  "
                f"{metrics['min_prediction_percent']:>5.2f}  "
                f"{metrics['max_prediction_percent']:>5.2f}"
            )
    lines.extend(
        [
            "",
            "MBE is prediction minus target. Positive means overestimation;",
            "negative means underestimation.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run_evaluation(args):
    records = read_manifest(args.split_manifest)
    validate_manifest(args.data_dir, records)
    train_records = records_for_split(records, "train")
    validation_records = records_for_split(records, "val")
    test_records = records_for_split(records, "test")

    analyzer = GLCMEmulsionAnalyzer()
    ordered_records = [*train_records, *validation_records, *test_records]
    samples = extract_samples(analyzer, args.data_dir, ordered_records)
    train_end = len(train_records)
    validation_end = train_end + len(validation_records)
    train_samples = samples[:train_end]
    validation_samples = samples[train_end:validation_end]
    test_samples = samples[validation_end:]

    analyzer.fit_calibration(train_samples)
    fingerprint = manifest_fingerprint(records)
    run_dir = create_run_directory(args.output_dir, "opencv_glcm", args.seed)

    calibration_records = [
        record for record in train_records if record.label in (0, 100)
    ]
    analyzer.save_calibration(
        run_dir / "calibration.json",
        {
            "dataset_fingerprint": fingerprint,
            "split_manifest": portable_path(args.split_manifest),
            "training_image_count": len(train_records),
            "training_group_count": len({record.group_id for record in train_records}),
            "calibration_image_count": len(calibration_records),
            "calibration_group_count": len(
                {record.group_id for record in calibration_records}
            ),
            "calibration_labels": [0, 100],
        },
    )

    split_results = {}
    for split, split_records, split_samples in (
        ("validation", validation_records, validation_samples),
        ("test", test_records, test_samples),
    ):
        predictions, overall, per_label = evaluate_samples(analyzer, split_samples)
        write_predictions(
            run_dir / f"{split}_predictions.csv", split_samples, predictions
        )
        payload = _split_metrics_payload(
            split,
            split_records,
            overall,
            per_label,
            fingerprint,
            args.split_manifest,
        )
        write_json(run_dir / f"{split}_metrics.json", payload)
        split_results[split] = payload

    write_report(
        run_dir / "report.txt",
        analyzer,
        train_records,
        split_results,
        fingerprint,
        args.split_manifest,
    )
    test_overall = split_results["test"]["overall"]
    print(
        "Held-out test: "
        f"MAE {test_overall['mae_percent']:.2f}%, "
        f"RMSE {test_overall['rmse_percent']:.2f}%, "
        f"MBE {test_overall['mbe_percent']:+.2f}%"
    )
    print(f"Artifacts written to: {run_dir.resolve()}")
    return run_dir


def run_single_prediction(image_path, calibration_path):
    analyzer = GLCMEmulsionAnalyzer.load_calibration(calibration_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"OpenCV could not decode image: {image_path}")
    contrast = analyzer.extract_contrast(image)
    result = {
        "image": str(image_path.resolve()),
        "calibration": str(calibration_path.resolve()),
        "prediction_percent": analyzer.predict(contrast),
        "glcm_contrast": contrast,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return result


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Fit and evaluate the fixed GLCM-Haralick contrast baseline."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate = commands.add_parser(
        "evaluate",
        help="Fit two train anchors and evaluate held-out validation/test bursts.",
    )
    evaluate.add_argument("--data-dir", type=Path, default=Path("data/recorte"))
    evaluate.add_argument(
        "--split-manifest", type=Path, default=Path("splits/burst_seed42.csv")
    )
    evaluate.add_argument("--output-dir", type=Path, default=Path("runs"))
    evaluate.add_argument("--seed", type=int, default=42)

    predict = commands.add_parser(
        "predict", help="Predict one image with a saved GLCM calibration."
    )
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--calibration", type=Path, required=True)
    return parser


def main():
    parser = build_argument_parser()
    args = parser.parse_args()
    try:
        if args.command == "evaluate":
            run_evaluation(args)
        else:
            run_single_prediction(args.image, args.calibration)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
