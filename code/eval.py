import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from pipeline_common import (
    ManifestDataset,
    create_model,
    create_run_directory,
    ensure_manifest,
    git_commit,
    git_worktree_dirty,
    load_state_dict_safely,
    make_data_loader,
    make_transforms,
    manifest_fingerprint,
    metrics_by_label,
    predict,
    records_for_split,
    regression_metrics,
    seed_everything,
    select_device,
    sha256_file,
    split_summary,
    write_json,
)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return number


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate one explicit checkpoint on the held-out test bursts."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/recorte"))
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("splits/burst_seed42.csv"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Exact best_model.pth produced by a training run.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "mps", "dml", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    return args


def write_predictions(path, records, predictions, targets):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "relative_path",
                "group_id",
                "target_percent",
                "prediction_percent",
                "error_percent",
            ]
        )
        for record, prediction, target in zip(records, predictions, targets):
            writer.writerow(
                [
                    record.relative_path,
                    record.group_id,
                    f"{target:.6f}",
                    f"{prediction:.6f}",
                    f"{prediction - target:.6f}",
                ]
            )


def format_report(records, metrics, per_label, checkpoint, device_name):
    group_counts = {
        label: len({record.group_id for record in records if record.label == label})
        for label in sorted(per_label)
    }
    lines = [
        "MOBILENETV2 HELD-OUT TEST REPORT",
        "========================================",
        "Method: burst-held-out internal evaluation",
        f"Checkpoint: {checkpoint}",
        f"Selected device: {device_name}",
        f"Test images: {len(records)}",
        f"Test bursts: {len({record.group_id for record in records})}",
        "",
        "OVERALL METRICS (0-100% SCALE)",
        f"MAE:        {metrics['mae_percent']:.2f}%",
        f"RMSE:       {metrics['rmse_percent']:.2f}%",
        f"MBE:        {metrics['mbe_percent']:+.2f}%",
        f"Within 5%:  {metrics['within_5_percent']:.2f}%",
        f"Within 10%: {metrics['within_10_percent']:.2f}%",
        "",
        "RESULT CONTEXT",
        "Evaluation                         MAE       RMSE      Interpretation",
        "---------------------------------  --------  --------  ----------------------------",
        "Historical random-frame split      4.92%     6.33%     optimistic/leakage-prone",
        f"Current burst-held-out test         {metrics['mae_percent']:>5.2f}%    "
        f"{metrics['rmse_percent']:>5.2f}%    internal validation",
        "External independent validation     N/A       N/A       not available",
        "",
        "BY TARGET",
        "Target  Images  Bursts  MAE      RMSE     MBE      Min pred  Max pred",
        "------  ------  ------  -------  -------  -------  --------  --------",
    ]
    for label, values in sorted(per_label.items()):
        lines.append(
            f"{label:>6}  {int(values['count']):>6}  {group_counts[label]:>6}  "
            f"{values['mae_percent']:>6.2f}%  {values['rmse_percent']:>6.2f}%  "
            f"{values['mbe_percent']:>+6.2f}%  "
            f"{values['min_prediction_percent']:>7.2f}%  "
            f"{values['max_prediction_percent']:>7.2f}%"
        )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    seed_everything(args.seed)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint}")

    records, _ = ensure_manifest(
        args.data_dir,
        args.split_manifest,
        seed=args.seed,
        create_if_missing=False,
    )
    test_records = records_for_split(records, "test")
    state_dict = load_state_dict_safely(args.checkpoint)
    device, device_name = select_device(args.device)

    output_dir = create_run_directory(args.output_dir, "evaluation", args.seed)
    manifest_copy = output_dir / "split_manifest.csv"
    shutil.copy2(args.split_manifest, manifest_copy)
    checkpoint_hash = sha256_file(args.checkpoint)
    config = {
        "batch_size": args.batch_size,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "data_dir": str(args.data_dir),
        "device_requested": args.device,
        "device_selected": device_name,
        "git_commit": git_commit(),
        "git_worktree_dirty": git_worktree_dirty(),
        "manifest_fingerprint": manifest_fingerprint(records),
        "num_workers": args.num_workers,
        "seed": args.seed,
        "split_manifest": str(args.split_manifest),
        "split_strategy": "capture-source bursts separated by gaps over 10 seconds",
        "split_summary": split_summary(records),
        "test_only": True,
    }
    config_path = output_dir / "config.json"
    write_json(config_path, config)

    dataset = ManifestDataset(args.data_dir, test_records, make_transforms(False))
    loader = make_data_loader(
        dataset, args.batch_size, False, args.seed, args.num_workers
    )
    model = create_model(pretrained=False, freeze_for_training=False)
    model.load_state_dict(state_dict)
    model = model.to(device)
    predictions, targets = predict(model, loader, device)
    metrics = regression_metrics(predictions, targets)
    per_label = metrics_by_label(predictions, targets)

    predictions_path = output_dir / "test_predictions.csv"
    write_predictions(predictions_path, test_records, predictions, targets)
    metrics_path = output_dir / "test_metrics.json"
    write_json(
        metrics_path,
        {
            "checkpoint_sha256": checkpoint_hash,
            "images": len(test_records),
            "groups": len({record.group_id for record in test_records}),
            "overall": metrics,
            "per_label": per_label,
        },
    )
    report_path = output_dir / "evaluation_report.txt"
    report_path.write_text(
        format_report(
            test_records, metrics, per_label, args.checkpoint.name, device_name
        ),
        encoding="utf-8",
    )

    plot_path = output_dir / "evaluation_plot.png"
    try:
        from plot_eval import plot_evaluation_results

        np.random.seed(args.seed)
        plot_evaluation_results(targets, predictions, str(plot_path))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Warning: evaluation plot was not generated: {error}")

    artifacts = [
        config_path,
        manifest_copy,
        predictions_path,
        metrics_path,
        report_path,
    ]
    if plot_path.is_file():
        artifacts.append(plot_path)
    artifact_hashes = {path.name: sha256_file(path) for path in artifacts}
    artifact_hashes[f"source_checkpoint:{args.checkpoint.name}"] = checkpoint_hash
    write_json(output_dir / "artifact_hashes.json", artifact_hashes)

    print(report_path.read_text(encoding="utf-8"))
    print(f"Evaluation artifacts: {output_dir}")


if __name__ == "__main__":
    main()
