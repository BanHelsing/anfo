import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter


REQUIRED_COLUMNS = {"epoch", "train_loss", "val_loss"}


class DecimalCommaFormatter(ScalarFormatter):
    """Format axis labels with decimal commas for the report.

    Preserve Matplotlib's decimal precision and replace only the separator
    so tick labels retain consistent precision.
    """

    def __init__(self):
        super().__init__(useOffset=False, useMathText=False)

    def __call__(self, value, pos = None):
        return super().__call__(value, pos).replace(".", ",")


def load_training_log(csv_path):
    """Load and validate the columns used by the convergence plot."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Training log not found: {path}. "
            "Run training or provide an existing CSV file."
        )

    data = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        columns = ", ".join(sorted(missing))
        raise ValueError(f"Training log {path} is missing required columns: {columns}")
    if data.empty:
        raise ValueError(f"Training log is empty: {path}")

    data = data.sort_values("epoch").reset_index(drop=True)
    numeric_columns = ["epoch", "train_loss", "val_loss"]
    if not np.isfinite(data[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError(f"Training log contains nonnumeric or nonfinite values: {path}")
    if data["epoch"].duplicated().any():
        raise ValueError(f"Training log contains duplicate epochs: {path}")
    return data


def plot_convergence_curve(
    csv_path,
    output_image_path = "loss_curve.png",
):
    """Plot training and validation loss using only recorded observations."""
    data = load_training_log(csv_path)
    epochs = data["epoch"].to_numpy()
    train_loss = data["train_loss"].to_numpy()
    val_loss = data["val_loss"].to_numpy()

    best_index = int(np.argmin(val_loss))
    best_epoch = epochs[best_index]
    stopping_epoch = epochs[-1]

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = [
        "Times New Roman", "Times", "DejaVu Serif", "Liberation Serif", "serif"
    ]
    plt.rcParams["text.usetex"] = False

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        epochs, train_loss, label="Pérdida de entrenamiento",
        color="#1d4ed8", linewidth=2.0,
    )
    ax.plot(
        epochs, val_loss, label="Pérdida de validación",
        color="#dc2626", linestyle="--", linewidth=2.0,
    )

    span = max(float(stopping_epoch - epochs[0]), 1.0)
    ax.set_xlim(float(epochs[0]) - 0.02 * span, float(stopping_epoch) + 0.02 * span)
    ax.set_xlabel("Época", fontsize=12, labelpad=8)
    ax.set_ylabel("Error cuadrático medio (MSE)", fontsize=12, labelpad=8)
    ax.xaxis.set_major_formatter(DecimalCommaFormatter())
    ax.yaxis.set_major_formatter(DecimalCommaFormatter())
    ax.tick_params(axis="both", which="major", labelsize=11)
    ax.grid(True, which="both", linestyle="--", alpha=0.3, color="#9ca3af")

    ax.scatter(
        best_epoch, val_loss[best_index], color="#16a34a", s=45, zorder=5,
        edgecolors="black", linewidths=0.7,
        label=f"Mejor validación (época {best_epoch:g})",
    )
    ax.axvline(
        x=stopping_epoch, color="#6b7280", linestyle=":", alpha=0.8,
        linewidth=1.2, label=f"Última época registrada ({stopping_epoch:g})",
    )
    ax.legend(
        loc="upper right", fontsize=9, frameon=True, facecolor="#ffffff",
        edgecolor="#e5e7eb", framealpha=0.95,
    )
    fig.tight_layout()

    output_path = Path(output_image_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Loss curve saved to {output_path} "
        f"(best epoch: {best_epoch:g}; last epoch: {stopping_epoch:g})."
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot recorded losses from the training CSV file."
    )
    parser.add_argument("training_log", type=Path, help="Training CSV file")
    parser.add_argument(
        "--output", type=Path, default=Path("loss_curve.png"),
        help="Output figure path (default: loss_curve.png)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    try:
        plot_convergence_curve(arguments.training_log, arguments.output)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error
