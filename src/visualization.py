"""Matplotlib visualizations for measured research results and model structure."""

import matplotlib.pyplot as plt
import numpy as np


def model_architecture_figure(patch, abundance_channels, num_classes):
    """Draw the layer sequence defined by the notebook's ``build_model``."""
    layers = [
        f"Input\n{patch} x {patch} x {abundance_channels} x 1",
        f"Conv3D 32\n3 x 3 x {min(7, abundance_channels)}",
        "BatchNorm",
        f"Conv3D 64\n3 x 3 x {min(5, abundance_channels)}",
        "BatchNorm",
        "Reshape",
        "Conv2D 128\n3 x 3",
        "BatchNorm",
        "GlobalAverage\nPooling2D",
        "Dense 256\nReLU",
        "Dropout 0.4",
        "Dense 128\nReLU",
        "Dropout 0.3",
        f"Dense {num_classes}\nSoftmax",
    ]
    fig, axis = plt.subplots(figsize=(19, 4))
    axis.set_xlim(0, len(layers))
    axis.set_ylim(0, 1)
    axis.axis("off")

    for index, label in enumerate(layers):
        axis.text(
            index + 0.5,
            0.5,
            label,
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#e8f1fb", "edgecolor": "#3973ac"},
        )
        if index < len(layers) - 1:
            axis.annotate(
                "",
                xy=(index + 0.92, 0.5),
                xytext=(index + 0.78, 0.5),
                arrowprops={"arrowstyle": "->", "color": "#526779"},
            )

    axis.set_title("CNN architecture from the research model definition", fontsize=13)
    fig.tight_layout()
    return fig


def unmixing_metrics_figure(metrics):
    """Plot the actual VCA-FCLS and EISNMF metrics from the saved CSV."""
    columns = [
        ("SAD (rad)", "SAD (radians)"),
        ("SID", "SID"),
        ("RMSE", "Abundance RMSE"),
        ("Rec. error", "Relative reconstruction error"),
    ]
    fig, axes = plt.subplots(1, len(columns), figsize=(15, 4))
    for axis, (column, title) in zip(axes, columns):
        axis.bar(metrics["Method"], metrics[column], color=["#7b9acc", "#2f6b9a"])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def vca_initialization_figure(ground_truth, initial_endmembers, names, permutation):
    """Compare actual VCA-initialized spectra with reference endmembers."""
    fig, axes = plt.subplots(1, len(names), figsize=(max(8, 3.2 * len(names)), 3.5), squeeze=False)
    for index, (axis, name) in enumerate(zip(axes[0], names)):
        axis.plot(ground_truth[:, index], color="black", label="Ground truth")
        axis.plot(
            initial_endmembers[:, permutation[index]],
            color="#3973ac",
            linestyle=":",
            label="VCA initialization",
        )
        axis.set_title(str(name))
        axis.set_xlabel("Band")
        if index == 0:
            axis.set_ylabel("Reflectance")
            axis.legend(fontsize=8)
    fig.tight_layout()
    return fig


def confusion_matrix_figure(matrix, normalized=False):
    """Plot a confusion matrix supplied from the genuine test predictions."""
    values = matrix.to_numpy(dtype=float)
    if normalized:
        totals = values.sum(axis=1, keepdims=True)
        values = np.divide(values, totals, out=np.zeros_like(values), where=totals != 0)

    fig, axis = plt.subplots(figsize=(max(5, 1.2 * len(matrix)), max(4, 0.8 * len(matrix))))
    image = axis.imshow(values, cmap="Blues")
    fig.colorbar(image, ax=axis, fraction=0.046)
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Ground truth")
    axis.set_title("Row-normalized confusion matrix" if normalized else "Confusion matrix")
    threshold = values.max() / 2 if values.size and values.max() else 0
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            label = f"{values[row, column]:.2f}" if normalized else f"{int(values[row, column])}"
            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                color="white" if values[row, column] > threshold else "black",
                fontsize=8,
            )
    fig.tight_layout()
    return fig


def per_class_accuracy_figure(per_class):
    """Plot measured per-class test accuracy from the saved evaluation CSV."""
    fig, axis = plt.subplots(figsize=(max(6, 1.2 * len(per_class)), 4))
    bars = axis.bar(per_class["Class"], per_class["Accuracy %"], color="#3973ac")
    axis.set_ylim(0, 105)
    axis.set_ylabel("Accuracy (%)")
    axis.set_title("Per-class test accuracy")
    axis.tick_params(axis="x", rotation=30)
    for bar, value in zip(bars, per_class["Accuracy %"]):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}", ha="center", fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def dataset_comparison_figure(comparison):
    """Compare actual OA, AA, and Kappa values from completed dataset runs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    comparison.plot(
        x="Dataset",
        y=["OA %", "AA %"],
        kind="bar",
        ax=axes[0],
        color=["#3973ac", "#73a9d8"],
    )
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Classification accuracy")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(comparison["Dataset"], comparison["Kappa"], color="#5b8c5a")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Cohen's Kappa")
    axes[1].set_title("Chance-corrected agreement")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def unmixing_dataset_comparison_figure(metrics):
    """Compare measured VCA-FCLS and EISNMF metrics across datasets."""
    datasets = list(dict.fromkeys(metrics["Dataset"].astype(str)))
    methods = list(dict.fromkeys(metrics["Method"].astype(str)))
    columns = [
        ("SAD (rad)", "SAD (radians)"),
        ("SID", "SID"),
        ("RMSE", "Abundance RMSE"),
        ("Rec. error", "Relative reconstruction error"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    positions = np.arange(len(datasets))
    width = 0.8 / max(len(methods), 1)

    for axis, (column, title) in zip(axes.flat, columns):
        for index, method in enumerate(methods):
            rows = metrics[metrics["Method"].astype(str) == method].set_index("Dataset")
            values = rows[column].reindex(datasets).to_numpy(dtype=float)
            offset = (index - (len(methods) - 1) / 2) * width
            axis.bar(positions + offset, values, width=width, label=method)
        axis.set_title(title)
        axis.set_xticks(positions, datasets, rotation=20, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].legend()
    fig.tight_layout()
    return fig


def training_time_comparison_figure(comparison):
    """Plot recorded CNN training time; no missing runtime values are inferred."""
    column = (
        "Training time"
        if "Training time" in comparison.columns
        else "Train time (s)"
        if "Train time (s)" in comparison.columns
        else None
    )
    if column is None:
        raise KeyError("Comparison data does not contain a recorded training-time column.")

    fig, axis = plt.subplots(figsize=(7, 4))
    bars = axis.bar(comparison["Dataset"], comparison[column], color="#3973ac")
    axis.set_ylabel("CNN training time (seconds)")
    axis.set_title("Recorded CNN training time")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, comparison[column]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    return fig


def test_prediction_map_figure(prediction_map, class_names):
    """Show held-out CNN predictions, leaving all non-test pixels blank."""
    values = np.ma.masked_where(prediction_map == 0, prediction_map - 1)
    cmap = plt.get_cmap("tab10", len(class_names)).copy()
    cmap.set_bad("white")

    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(
        values,
        cmap=cmap,
        vmin=0,
        vmax=len(class_names) - 1,
        interpolation="nearest",
    )
    colorbar = fig.colorbar(image, ax=axis, ticks=np.arange(len(class_names)))
    colorbar.ax.set_yticklabels(class_names)
    axis.set_title("Saved CNN predictions on held-out test pixels")
    axis.axis("off")
    fig.tight_layout()
    return fig


def pipeline_figure():
    """Render the project's documented research workflow."""
    steps = [
        "Hyperspectral dataset",
        "Data loading and preprocessing",
        "VCA endmember initialization",
        "FCLS abundance initialization",
        "EISNMF spectral unmixing",
        "Endmember estimates + abundance maps",
        "Hyperspectral reconstruction",
        "Abundance cube preparation",
        "Block-based train / validation / test split",
        "Patch extraction + training augmentation",
        "CNN model training",
        "Pixel-wise classification",
        "Performance evaluation",
        "Classification maps + results",
    ]
    fig, axis = plt.subplots(figsize=(11, 12))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, len(steps))
    axis.axis("off")

    for index, label in enumerate(steps):
        y = len(steps) - index - 0.5
        axis.text(
            5,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#e8f1fb", "edgecolor": "#3973ac"},
        )
        if index < len(steps) - 1:
            axis.annotate(
                "",
                xy=(5, y - 0.43),
                xytext=(5, y - 0.08),
                arrowprops={"arrowstyle": "->", "color": "#526779"},
            )

    axis.set_title("EISNMF-CNN research workflow", fontsize=15, pad=12)
    fig.tight_layout()
    return fig
