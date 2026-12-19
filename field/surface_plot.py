"""Three paired questions for the talk, plus the common paper figure."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from field.grid_plot import CYAN, DARK, GOLD, slide
from scale.models import ARCHS

DEST = Path("results/surface_figures")
PANELS = [
    (
        "surfaces",
        ["tiles", "textures", "normal"],
        ["Zellige only", "Mixed surfaces", "Industrial tiles"],
        "test_auc",
        "Simulated test AUROC",
    ),
    (
        "schedule",
        ["short", "slow", "normal"],
        ["800 · 3e−4", "800 · 1.5e−4", "1,600 · 1.5e−4"],
        "test_auc",
        "ViT test AUROC",
    ),
    (
        "pixels",
        ["normal", "fine", "native"],
        ["96 px / 8", "96 px / 4", "192 px / 8"],
        "test_auc",
        "Simulated test AUROC",
    ),
    (
        "warn",
        ["normal", "fine", "native"],
        ["96 px / 8", "96 px / 4", "192 px / 8"],
        "test_recall",
        "Simulated recall",
    ),
]


def chart(ax, df, item, colors):
    name, arms, labels, metric, xlabel = item
    for k, arch in enumerate(ARCHS):
        if name == "schedule" and k == 0:
            continue
        y = np.arange(len(arms)) + (0 if name == "schedule" else (k - 0.5) * 0.32)
        v = (
            df.query("arch==@arch")
            .pivot(index="arm", columns="seed", values=metric)
            .loc[arms]
            .values
        )
        for j in range(3):
            ax.scatter(v[:, j], y + (j - 1) * 0.055, color=colors[k], s=23, alpha=0.72)
        for i, x in enumerate(v.mean(1)):
            ax.plot(
                [x, x],
                [y[i] - 0.13, y[i] + 0.13],
                lw=3,
                color=colors[k],
                label=(["ResNet-18", "ViT-Tiny"][k] if not i else None),
            )
    ax.set_yticks(np.arange(len(arms)), labels)
    ax.set_ylim(2.5, -0.5)
    if name == "warn":
        ax.set_xlim(0, 1.01)
        ax.axvline(0.9, ls="--", lw=1.5, color="#999999")
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    else:
        ax.set_xlim(0.5, 1.01)
        ax.set_xticks(np.arange(0.5, 1.01, 0.1))
    ax.grid(axis="x", alpha=0.18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, fontsize=11)
    ax.set_xlabel(xlabel)


def transfer_plot(df):
    other = pd.read_csv("results/transfer_summary.csv")
    fig, ax = slide()
    for k, arch in enumerate(ARCHS):
        part = df[df.arch == arch]
        arm = part.groupby("arm").validation.mean().idxmax()
        seed = part[(part.arm == arm) & (part.seed == 11)].iloc[0]
        t = other[other.arch == arch].set_index("bank")
        v = [
            seed.test_auc,
            seed.external_auc,
            t.loc["magnetic", "auc"],
            t.loc["tasin99", "auc"],
        ]
        y = np.arange(4) + (k - 0.5) * 0.32
        ax.scatter(
            v, y, color=[CYAN, GOLD][k], s=50, label=["ResNet-18", "ViT-Tiny"][k]
        )
        for xx, yy in zip(v, y):
            ax.text(xx - 0.035, yy, f"{xx:.2f}", ha="right", va="center", fontsize=11)
    ax.set_yticks(np.arange(4), ["Simulated", "Industrial", "Magnetic", "Web photos"])
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(0, 1.04)
    ax.axvline(0.5, ls="--", color="#999")
    ax.set_xlabel("AUROC · one fixed model per backbone")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, fontsize=11)
    fig.savefig(DEST / "shift.png", dpi=200)
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True)
    df = pd.read_csv("results/surface_runs.csv")
    transfer_plot(df)
    for item in PANELS:
        fig, ax = slide()
        chart(ax, df, item, [CYAN, GOLD])
        fig.savefig(DEST / (item[0] + ".png"), dpi=200)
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
    for ax, item in zip(axes.flat, PANELS):
        chart(ax, df, item, DARK)
    fig.savefig(DEST / "study.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
