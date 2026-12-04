"""Create plots for a training run stored in results.csv."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from DataHandler import LABELS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results.csv"
OUTPUT_DIR = ROOT / "visualizations"


def read_result(result_id):
    with RESULTS.open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.DictReader(source) if row.get("id") == str(result_id)]
    if len(rows) != 1:
        raise ValueError(f"Expected one result with ID {result_id}, found {len(rows)}")
    return rows[0]


def plot_loss_jsd(data, result_id, weight):
    """Compare cross-entropy with JSD, as measured and as added to the loss."""
    if "val_jsd" not in data[0]:
        raise ValueError(f"Result {result_id} was recorded before JSD was logged")
    epochs = [entry["epoch"] for entry in data]
    fig, (parts, raw, share) = plt.subplots(3, 1, figsize=(8, 11), sharex=True)

    def line(ax, key, label, **style):
        values = [entry.get(key) for entry in data]
        if any(value is not None for value in values):
            ax.plot(epochs, values, marker="o", label=label, **style)

    line(parts, "train_loss", "Training loss (total)")
    line(parts, "train_ce", "Training cross-entropy", linestyle="--")
    line(parts, "train_weighted_jsd", "Training weight × JSD")
    parts.set(ylabel="Loss", title=f"Loss and JSD — result {result_id}, consistency weight {weight:g}")
    line(raw, "train_jsd", "Training JSD")
    line(raw, "val_jsd", "Validation JSD")
    raw.set(ylabel="JSD (unweighted)")
    ratios = [entry["train_weighted_jsd"] / entry["train_ce"] * 100 for entry in data]
    share.plot(epochs, ratios, marker="o", label="Weight × JSD as % of cross-entropy (training)")
    share.set(xlabel="Epoch", ylabel="%")
    share.set_xticks(epochs)
    for ax in (parts, raw, share):
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        if ax.lines:
            ax.legend()
    return fig


def create_plot(result_id, plot):
    row = read_result(result_id)
    field = "confusion_matrix" if plot == "confusion-matrix" else "loss_history"
    if not row.get(field):
        raise ValueError(f"Result {result_id} has no {field} data")
    data = json.loads(row[field])
    if not data:
        raise ValueError(f"Result {result_id} has no {field} data")

    if plot == "loss":
        fig, ax = plt.subplots(figsize=(8, 5))
        epochs = [entry["epoch"] for entry in data]
        ax.plot(epochs, [entry["train_loss"] for entry in data], marker="o", label="Training")
        ax.plot(epochs, [entry["val_loss"] for entry in data], marker="o", label="Validation")
        ax.set(xlabel="Epoch", ylabel="Loss", title=f"Training and validation loss — result {result_id}")
        ax.set_xticks(epochs)
        ax.grid(True, alpha=0.3)
        ax.legend()
    elif plot == "loss-jsd":
        fig = plot_loss_jsd(data, result_id, float(row.get("consistency_weight") or 0))
    else:
        matrix = [[data[actual][predicted] for predicted in LABELS] for actual in LABELS]
        fig, ax = plt.subplots(figsize=(9, 7))
        heatmap = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(heatmap, ax=ax, label="Count")
        ax.set_xticks(range(len(LABELS)), labels=LABELS, rotation=35, ha="right")
        ax.set_yticks(range(len(LABELS)), labels=LABELS)
        ax.set(xlabel="Predicted label", ylabel="Actual label", title=f"Confusion matrix — result {result_id}")
        threshold = max(max(row) for row in matrix) / 2
        for i, values in enumerate(matrix):
            for j, value in enumerate(values):
                ax.text(j, i, str(value), ha="center", va="center", color="white" if value > threshold else "black")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_DIR / f"result_{result_id}_{plot}.png"
    try:
        fig.savefig(target, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return target


def main():
    parser = argparse.ArgumentParser(description="Plot a training result from results.csv")
    parser.add_argument("id", type=int, help="Incremental result ID")
    parser.add_argument("plot", choices=("loss", "loss-jsd", "confusion-matrix"), help="Plot to generate")
    args = parser.parse_args()
    if args.id < 1:
        parser.error("Result ID must be positive")
    try:
        path = create_plot(args.id, args.plot)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
