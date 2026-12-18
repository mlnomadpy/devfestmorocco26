"""Charts from archived local predictions. No source photographs required."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy.special import expit

from field.grid_plot import CYAN, DARK, GOLD, slide
from field.patch import ROOT
from scale.models import ARCHS

DEST = Path("results/patch_figures")
ARMS = ["image", "local", "repeat", "tiles", "mixed", "material"]
NAMES = [
    "Image labels",
    "Patch masks",
    "Repeat 128",
    "All 1,074 tiles",
    "Tiles + flowers",
    "Tiles + industrial",
]


def objective():
    fig = plt.figure(figsize=(6.4, 4), facecolor="black")
    for y, label, eq, color in [
        (0.86, "Marked cells", r"$A = \mathrm{mean}_{i\,\in\,P}\,[-\log p_i]$", CYAN),
        (0.55, "Clean cells", r"$B = \mathrm{mean}_{i\,\in\,N}\,[-\log(1-p_i)]$", GOLD),
        (0.23, "Training loss", r"$L = L_{\mathrm{image}}+A+B$", "white"),
    ]:
        fig.text(0.5, y, label, color=color, ha="center", fontsize=14)
        fig.text(0.5, y - 0.14, eq, color=color, ha="center", fontsize=21)
    fig.savefig(DEST / "objective.png", dpi=200, facecolor="black")
    plt.close(fig)


def example():
    # Fixed first positive, no selection by prediction.
    truth = np.load("data/local_targets.npz")["test"][0]
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 4), facecolor="black")
    fig.subplots_adjust(left=0.01, right=0.99, wspace=0.08, top=0.86, bottom=0.1)
    values = [truth] + [
        expit(np.load(ROOT / f"resnet18-{arm}-11.npz")["logits"][461])
        for arm in ("image", "local")
    ]
    for ax, v, title in zip(axs, values, ["Target", "Image loss", "Patch loss"]):
        ax.imshow(v, interpolation="nearest", vmin=0, vmax=1, cmap="magma")
        ax.set_title(title, color="white", fontsize=15)
        ax.set_axis_off()
    fig.text(
        0.5,
        0.12,
        "Brighter cells have higher scores",
        ha="center",
        color="white",
        fontsize=13,
    )
    fig.savefig(DEST / "maps.png", dpi=200, facecolor="black")
    plt.close(fig)


def comparison(ax, df, metric, colors, short=False):
    arms = ARMS[:2] if short else ARMS
    y = np.arange(len(arms))
    for k, (arch, label) in enumerate(zip(ARCHS, ["ResNet-18", "ViT / 8"])):
        for i, arm in enumerate(arms):
            v = df.query("arch==@arch and arm==@arm")[metric].to_numpy()
            row = i + (k - 0.5) * 0.29
            ax.scatter(
                v, row + np.array([-0.047, 0, 0.047]), s=17, color=colors[k], alpha=0.7
            )
            ax.plot(
                [v.mean()] * 2,
                [row - 0.105, row + 0.105],
                lw=3,
                color=colors[k],
                label=label if i == 0 else None,
            )
    ax.set_yticks(y, NAMES[: len(arms)])
    ax.set_ylim(len(arms) - 0.55, -0.45)
    ax.set_xlim(0, 1.02)
    if metric.endswith("auc"):
        ax.axvline(0.5, ls="--", lw=1, color="#999")
        ax.set_xlim(0.3, 1.01)
    else:
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    if metric.endswith("_hit"):
        center = df[metric.replace("_hit", "_center")].mean()
        ax.axvline(center, ls=":", color="#959595", lw=1.5)
    ax.grid(axis="x", alpha=0.18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, fontsize=11)


def main():
    DEST.mkdir(exist_ok=True)
    objective()
    df = pd.read_csv("results/patch_runs.csv")
    for name, key, title in [
        ("local", "test_hit", "Peak inside simulated mark"),
        ("source", "test_auc", "Simulated test AUROC"),
        ("transfer", "industrial_hit", "Peak inside industrial crack"),
        ("recall", "test_recall", "Simulated recall"),
        ("external", "external_recall", "Industrial recall"),
    ]:
        fig, ax = slide()
        comparison(ax, df, key, [CYAN, GOLD], name == "local")
        ax.set_xlabel(title)
        if name == "recall":
            ax.axvline(0.9, ls="--", color="#bbb")
        fig.savefig(DEST / (name + ".png"), dpi=200)
        plt.close(fig)
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    for ax, key, label in zip(
        axes.flat,
        ["test_auc", "test_recall", "test_hit", "industrial_hit"],
        [
            "Simulated AUROC",
            "Simulated recall",
            "Peak on simulated mark",
            "Peak on industrial crack",
        ],
    ):
        comparison(ax, df, key, DARK)
        ax.set_xlabel(label)
        if key == "test_recall":
            ax.axvline(0.9, ls="--", c="grey")
    fig.savefig(DEST / "study.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--example", action="store_true")
    if ap.parse_args().example:
        DEST.mkdir(exist_ok=True)
        example()
    else:
        main()
