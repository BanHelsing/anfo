import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter


class DecimalCommaFormatter(ScalarFormatter):
    """Format axis labels with decimal commas for the report.

    Preserve Matplotlib's decimal precision and replace only the separator
    so tick labels retain consistent precision.
    """

    def __init__(self):
        super().__init__(useOffset=False, useMathText=False)

    def __call__(self, value, pos = None):
        return super().__call__(value, pos).replace(".", ",")


def plot_evaluation_results(
    y_true, y_pred, output_path, jitter_seed = 42
):
    """Plot predictions and per-level errors with deterministic jitter."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.size == 0:
        raise ValueError("There are no predictions to plot.")
    if y_true.shape != y_pred.shape:
        raise ValueError("Target and prediction arrays must have the same length.")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Predictions contain nonfinite values.")

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = [
        "Times New Roman", "Times", "DejaVu Serif", "Liberation Serif", "serif"
    ]
    plt.rcParams["text.usetex"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    unique_targets = np.unique(y_true)
    rng = np.random.default_rng(jitter_seed)
    x_jittered = y_true + rng.uniform(-2.0, 2.0, size=y_true.size)

    ax1.scatter(
        x_jittered, y_pred, color="#1d4ed8", alpha=0.6,
        edgecolors="none", s=25, label="Predicciones",
    )
    lower_limit = min(0.0, float(y_true.min()), float(y_pred.min()))
    upper_limit = max(100.0, float(y_true.max()), float(y_pred.max()))
    margin = max((upper_limit - lower_limit) * 0.08, 2.0)
    line_limits = [lower_limit - margin, upper_limit + margin]
    ax1.plot(
        line_limits, line_limits, color="#374151", linestyle="--",
        linewidth=1.5, label="Predicción perfecta",
    )
    ax1.set_xlim(line_limits)
    ax1.set_ylim(line_limits)
    ax1.set_xticks(unique_targets)
    ax1.set_xticklabels([f"{target:g}%" for target in unique_targets])
    ax1.set_xlabel("Emulsión real (%)", fontsize=11, labelpad=8)
    ax1.set_ylabel("Emulsión predicha (%)", fontsize=11, labelpad=8)
    ax1.yaxis.set_major_formatter(DecimalCommaFormatter())
    ax1.set_title(
        "Emulsión predicha frente a real", fontsize=12, fontweight="bold", pad=10
    )
    ax1.grid(True, which="both", linestyle="--", alpha=0.3, color="#9ca3af")
    ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)

    mae_values, rmse_values, mbe_values = [], [], []
    for target in unique_targets:
        errors = y_pred[y_true == target] - target
        mae_values.append(float(np.mean(np.abs(errors))))
        rmse_values.append(float(np.sqrt(np.mean(errors**2))))
        mbe_values.append(float(np.mean(errors)))

    x_indices = np.arange(len(unique_targets))
    width = 0.25
    ax2.bar(
        x_indices - width, mae_values, width, label="MAE (%)",
        color="#2563eb", alpha=0.9, edgecolor="black", linewidth=0.5,
    )
    ax2.bar(
        x_indices, rmse_values, width, label="RMSE (%)",
        color="#dc2626", alpha=0.9, edgecolor="black", linewidth=0.5,
    )
    ax2.bar(
        x_indices + width, mbe_values, width, label="MBE (%)",
        color="#10b981", alpha=0.9, edgecolor="black", linewidth=0.5,
    )
    ax2.axhline(0, color="#374151", linewidth=0.8, alpha=0.5)
    # Reserve vertical space so the legend does not overlap the tallest bars.
    lowest = min([0.0, *mae_values, *rmse_values, *mbe_values])
    highest = max([0.0, *mae_values, *rmse_values, *mbe_values])
    bar_span = max(highest - lowest, 1.0)
    ax2.set_ylim(lowest - 0.08 * bar_span, highest + 0.30 * bar_span)
    ax2.set_xticks(x_indices)
    ax2.set_xticklabels([f"{target:g}%" for target in unique_targets])
    ax2.set_xlabel("Valor real", fontsize=11, labelpad=8)
    ax2.set_ylabel("Error (puntos porcentuales)", fontsize=11, labelpad=8)
    ax2.yaxis.set_major_formatter(DecimalCommaFormatter())
    ax2.set_title("Métricas por nivel", fontsize=12, fontweight="bold", pad=10)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3, color="#9ca3af")
    ax2.legend(loc="upper right", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Evaluation plot saved to {destination}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot recorded predictions from a test CSV file."
    )
    parser.add_argument(
        "predictions_csv", type=Path,
        help="CSV file with target_percent and prediction_percent columns",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output figure path")
    parser.add_argument("--seed", type=int, default=42, help="Visual jitter seed")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if not arguments.predictions_csv.is_file():
        raise SystemExit(f"Error: file not found: {arguments.predictions_csv}")
    predictions = pd.read_csv(arguments.predictions_csv)
    required_columns = {"target_percent", "prediction_percent"}
    missing_columns = required_columns.difference(predictions.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise SystemExit(f"Error: missing required columns: {missing}")
    try:
        plot_evaluation_results(
            predictions["target_percent"], predictions["prediction_percent"],
            arguments.output, jitter_seed=arguments.seed,
        )
    except ValueError as error:
        raise SystemExit(f"Error: {error}") from error
