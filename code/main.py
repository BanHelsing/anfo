import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from pipeline_common import (
    ManifestDataset,
    cpu_state_dict,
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
        description="Train MobileNetV2 using a deterministic burst-held-out split."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/recorte"))
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("splits/burst_seed42.csv"),
        help="Existing manifest to validate, or destination for a new manifest.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "mps", "dml", "cpu"), default="auto")
    parser.add_argument("--epochs", type=positive_int, default=200)
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=positive_int, default=10)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Skip ImageNet weights (mainly useful for offline smoke tests).",
    )
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    return args


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    # Preserve the frozen blocks' pretrained batch-normalization statistics.
    model.features[:-1].eval()
    total_loss = 0.0
    total_images = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images).squeeze(dim=1), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.shape[0]
        total_images += labels.shape[0]
    return total_loss / total_images


def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_images = 0
    predictions_percent = []
    targets_percent = []
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).squeeze(dim=1)
            loss = criterion(predictions, labels.to(device))
            total_loss += loss.item() * labels.shape[0]
            total_images += labels.shape[0]
            predictions_percent.extend((predictions.cpu() * 100.0).tolist())
            targets_percent.extend((labels * 100.0).tolist())
    return total_loss / total_images, regression_metrics(
        predictions_percent, targets_percent
    )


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


def format_validation_report(records, metrics, per_label, device_name, best_epoch):
    group_counts = {
        label: len({record.group_id for record in records if record.label == label})
        for label in sorted(per_label)
    }
    lines = [
        "MOBILENETV2 VALIDATION REPORT",
        "========================================",
        "Method: burst-held-out internal validation",
        f"Selected device: {device_name}",
        f"Best epoch: {best_epoch}",
        f"Validation images: {len(records)}",
        f"Validation bursts: {len({record.group_id for record in records})}",
        "",
        "OVERALL METRICS (0-100% SCALE)",
        f"MAE:        {metrics['mae_percent']:.2f}%",
        f"RMSE:       {metrics['rmse_percent']:.2f}%",
        f"MBE:        {metrics['mbe_percent']:+.2f}%",
        f"Within 5%:  {metrics['within_5_percent']:.2f}%",
        f"Within 10%: {metrics['within_10_percent']:.2f}%",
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
    records, manifest_created = ensure_manifest(
        args.data_dir,
        args.split_manifest,
        seed=args.seed,
        create_if_missing=True,
    )
    train_records = records_for_split(records, "train")
    val_records = records_for_split(records, "val")
    summary = split_summary(records)
    device, device_name = select_device(args.device)
    run_dir = create_run_directory(args.output_dir, "burst", args.seed)

    manifest_copy = run_dir / "split_manifest.csv"
    shutil.copy2(args.split_manifest, manifest_copy)
    config = {
        "batch_size": args.batch_size,
        "burst_gap_seconds": 10,
        "data_dir": str(args.data_dir),
        "device_requested": args.device,
        "device_selected": device_name,
        "epochs": args.epochs,
        "git_commit": git_commit(),
        "git_worktree_dirty": git_worktree_dirty(),
        "manifest_created": manifest_created,
        "manifest_fingerprint": manifest_fingerprint(records),
        "model": "MobileNetV2 with sigmoid-bounded scalar output",
        "num_workers": args.num_workers,
        "patience": args.patience,
        "pretrained": not args.no_pretrained,
        "seed": args.seed,
        "split_manifest": str(args.split_manifest),
        "split_strategy": "capture-source bursts separated by gaps over 10 seconds",
        "split_summary": summary,
    }
    config_path = run_dir / "config.json"
    write_json(config_path, config)
    write_json(run_dir / "run_status.json", {"status": "training"})

    print(f"Run directory: {run_dir}")
    print(
        f"Manifest: {args.split_manifest} "
        f"({'created' if manifest_created else 'validated'})"
    )
    print(
        "Split summary: "
        + " | ".join(
            f"{name}={values['images']} images/{values['groups']} bursts"
            for name, values in summary.items()
        )
    )
    print(f"Device: {device_name}")

    train_dataset = ManifestDataset(args.data_dir, train_records, make_transforms(True))
    val_dataset = ManifestDataset(args.data_dir, val_records, make_transforms(False))
    train_loader = make_data_loader(
        train_dataset, args.batch_size, True, args.seed, args.num_workers
    )
    val_loader = make_data_loader(
        val_dataset, args.batch_size, False, args.seed, args.num_workers
    )

    model = create_model(
        pretrained=not args.no_pretrained, freeze_for_training=True
    ).to(device)
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    print(f"Trainable parameters: {trainable:,}")

    criterion = nn.MSELoss()
    optimizer = optim.SGD(
        [
            {"params": model.features[-1].parameters(), "lr": 0.0001},
            {"params": model.classifier.parameters(), "lr": 0.001},
        ],
        momentum=0.9,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=5
    )

    log_path = run_dir / "training_log.csv"
    checkpoint_path = run_dir / "best_model.pth"
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    stopped_epoch = 0

    with log_path.open("w", newline="", encoding="utf-8") as log_handle:
        writer = csv.writer(log_handle, lineterminator="\n")
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "val_loss",
                "val_mae_percent",
                "val_rmse_percent",
                "val_mbe_percent",
                "within_5_percent",
                "within_10_percent",
                "lr_backbone",
                "lr_classifier",
                "duration_seconds",
            ]
        )
        for epoch in range(1, args.epochs + 1):
            started_at = time.perf_counter()
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_metrics = validate_epoch(
                model, val_loader, criterion, device
            )
            scheduler.step(val_loss)
            duration = time.perf_counter() - started_at
            stopped_epoch = epoch
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.10f}",
                    f"{val_loss:.10f}",
                    f"{val_metrics['mae_percent']:.8f}",
                    f"{val_metrics['rmse_percent']:.8f}",
                    f"{val_metrics['mbe_percent']:.8f}",
                    f"{val_metrics['within_5_percent']:.8f}",
                    f"{val_metrics['within_10_percent']:.8f}",
                    optimizer.param_groups[0]["lr"],
                    optimizer.param_groups[1]["lr"],
                    f"{duration:.4f}",
                ]
            )
            log_handle.flush()
            print(
                f"Epoch {epoch:03d}/{args.epochs} | train={train_loss:.5f} | "
                f"val={val_loss:.5f} | RMSE={val_metrics['rmse_percent']:.2f}% | "
                f"{duration:.1f}s"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(cpu_state_dict(model), checkpoint_path)
                patience_counter = 0
                print(f"  Saved improved checkpoint: {checkpoint_path.name}")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"Early stopping after epoch {epoch}.")
                    break

    best_model = create_model(pretrained=False, freeze_for_training=False)
    best_model.load_state_dict(load_state_dict_safely(checkpoint_path))
    best_model = best_model.to(device)
    predictions, targets = predict(best_model, val_loader, device)
    metrics = regression_metrics(predictions, targets)
    per_label = metrics_by_label(predictions, targets)

    predictions_path = run_dir / "validation_predictions.csv"
    write_predictions(predictions_path, val_records, predictions, targets)
    metrics_path = run_dir / "validation_metrics.json"
    write_json(
        metrics_path,
        {
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "images": len(val_records),
            "groups": len({record.group_id for record in val_records}),
            "overall": metrics,
            "per_label": per_label,
            "stopped_epoch": stopped_epoch,
        },
    )
    report_path = run_dir / "validation_report.txt"
    report_path.write_text(
        format_validation_report(
            val_records, metrics, per_label, device_name, best_epoch
        ),
        encoding="utf-8",
    )

    plot_path = run_dir / "validation_plot.png"
    try:
        from plot_eval import plot_evaluation_results

        np.random.seed(args.seed)
        plot_evaluation_results(targets, predictions, str(plot_path))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Warning: validation plot was not generated: {error}")

    artifacts = [
        config_path,
        manifest_copy,
        log_path,
        checkpoint_path,
        predictions_path,
        metrics_path,
        report_path,
    ]
    if plot_path.is_file():
        artifacts.append(plot_path)
    write_json(
        run_dir / "artifact_hashes.json",
        {path.name: sha256_file(path) for path in artifacts},
    )
    write_json(
        run_dir / "run_status.json",
        {
            "best_epoch": best_epoch,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "status": "complete",
            "stopped_epoch": stopped_epoch,
        },
    )
    print(f"Training complete. Best validation RMSE: {metrics['rmse_percent']:.2f}%")
    print(f"Artifacts: {run_dir}")

if __name__ == "__main__":
    main()
