"""Paper and talk charts for the paired width × patch experiment."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

DIR = Path("results/vit_figures")
CYAN = "#82e2f2"
GOLD = "#ffbd70"
DARK = ["#006960", "#aa4e14"]
CONFIG = [(192, 16), (276, 16), (192, 8), (276, 8)]


def slide():
    plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.edgecolor": "#555555",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )
    fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
    ax.grid(axis="y", alpha=0.14)
    return fig, ax


def save(fig, key):
    fig.savefig(DIR / (key + ".png"), dpi=200)
    plt.close(fig)


def old_control():
    d = pd.read_csv("results/brightness.csv")
    df = d.query("arch=='vit_tiny' and budget==512 and arm=='alternating'")
    fig, ax = slide()
    for i, key in enumerate(["original", "shade_only", "restored"]):
        v = df[df.condition == key].paired_win.mean()
        ax.bar(i, v, width=0.6, color=[CYAN, GOLD, CYAN][i])
        ax.text(i, v + 0.025, f"{v:.1%}", ha="center", weight="bold", fontsize=16)
    ax.set_xticks(range(3), ["Mark", "Shade only", "Mark with\nmean restored"])
    ax.axhline(0.5, c="#999999", ls="--", lw=1)
    ax.set(ylabel="Paired win rate", ylim=(0, 1.12), yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "shortcut")


def settings():
    fig, ax = slide()
    for col, (name, values) in enumerate(
        [("Width 192", [5.493696, 5.40384]), ("Width 276", [11.235684, 11.106516])]
    ):
        x = np.arange(2) + (col - 0.5) * 0.34
        ax.bar(x, values, width=0.31, color=[CYAN, GOLD][col], label=name)
        for u, v in zip(x, values):
            ax.text(u, v + 0.18, f"{v:.1f}M", ha="center", fontsize=14)
    ax.set_xticks([0, 1], ["16 × 16 patches\n36 tokens", "8 × 8 patches\n144 tokens"])
    ax.set(ylabel="Encoder parameters (millions)", ylim=(0, 14))
    ax.legend(ncol=2, loc="upper center")
    save(fig, "setup")


def scatter(ax, df, key, colors):
    for j, w in enumerate([192, 276]):
        for i, p in enumerate([16, 8]):
            y = df.query("width==@w and patch==@p")[key].to_numpy()
            x = i + (j - 0.5) * 0.34
            ax.scatter(
                x + np.array([-0.06, 0, 0.06]),
                y,
                color=colors[j],
                s=24,
                alpha=0.8,
                label=f"Width {w}" if i == 0 else None,
            )
            ax.plot([x - 0.13, x + 0.13], [y.mean()] * 2, color=colors[j], lw=3)
    ax.set_xticks([0, 1], ["16 × 16", "8 × 8"])
    ax.set_xlim(-0.45, 1.45)
    ax.set_xlabel("Patch size")


def charts():
    DIR.mkdir(exist_ok=True)
    old_control()
    settings()
    df = pd.read_csv("results/vit_grid_runs.csv")
    h = pd.read_csv("results/vit_grid_curves.csv")
    fig, ax = slide()
    v = df.query("width==192 and patch==8")
    for i, key in enumerate(["shade_auc", "original_auc", "restored_auc"]):
        y = v[key].mean()
        ax.bar(i, y, color=[GOLD, CYAN, CYAN][i], width=0.56)
        ax.text(i, y + 0.02, f"{y:.3f}", ha="center", fontsize=15, weight="bold")
    ax.set_xticks([0, 1, 2], ["Shade only", "Mark", "Mark with\nmean restored"])
    ax.set(ylabel="AUROC vs. clean images", ylim=(0, 0.82))
    ax.axhline(0.5, ls="--", color="#ddd", lw=1)
    save(fig, "replay")
    for field, title in [
        ("test_auc", "Simulated test AUROC"),
        ("seconds", "Training and scoring (minutes)"),
        ("test_recall", "Simulated recall"),
    ]:
        fig, ax = slide()
        if field == "seconds":
            scatter(ax, df.assign(seconds=df.seconds / 60), field, [CYAN, GOLD])
            ax.set_ylim(bottom=0)
        else:
            scatter(ax, df, field, [CYAN, GOLD])
        if field == "test_auc":
            ax.axhline(0.5, c="#999999", ls="--", lw=1)
        if field == "test_recall":
            ax.axhline(0.90, c="#999999", ls="--", lw=1)
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel(title)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
        save(fig, field)
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.3), layout="constrained")
    for ax, (w, p) in zip(axs.flat, CONFIG):
        part = h.query("width==@w and patch==@p")
        for s, run in part.groupby("seed"):
            line = ax.plot(run.epoch, run.validation, lw=1.5, label=f"Seed {s}")[0]
            peak = run.loc[run.validation.idxmax()]
            ax.scatter(peak.epoch, peak.validation, color=line.get_color(), s=32)
        ax.set_title(f"Width {w}, patch {p} × {p}", weight="bold", loc="left")
        ax.set(
            ylim=(min(0.47, h.validation.min() - 0.01), h.validation.max() + 0.015),
            xlim=(0, 620),
        )
        ax.axhline(0.5, c="gray", ls="--", lw=1)
        ax.grid(axis="y", alpha=0.16)
    for ax in axs[:, 0]:
        ax.set_ylabel("Validation AUROC")
    for ax in axs[1]:
        ax.set_xlabel("Epoch")
    axs[0, 0].legend(fontsize=8, ncol=3, loc="upper left")
    fig.savefig(DIR / "curves.pdf")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, key, label in zip(
        axs, ["test_auc", "seconds"], ["Simulated test AUROC", "Elapsed minutes"]
    ):
        scatter(ax, df.assign(seconds=df.seconds / 60), key, DARK)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.18)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    axs[0].axhline(0.5, c="gray", ls="--", lw=1)
    axs[1].set_ylim(bottom=0)
    fig.savefig(DIR / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    charts()
