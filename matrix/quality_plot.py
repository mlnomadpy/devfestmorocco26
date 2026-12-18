"""Recreate the validation diagnostic comparison from public summaries alone."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw():
    metrics = [
        ("centered_rank", "Centered RankMe"),
        ("participation", "Participation ratio"),
        ("rotation_cka", "Rotation CKA"),
        ("defect_median", "Response to mark"),
        ("rotation_median", "Response to rotation"),
        ("defect_gt_rotation", "Mark exceeds rotation"),
        ("knn_auc", "Weighted k-NN"),
        ("ridge_auc", "Linear ridge"),
        ("paired_win", "Within-pair ordering"),
    ]
    stats = json.loads(Path("results/matrix_quality.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.9), sharey=True)
    fig.subplots_adjust(left=0.27, right=0.96, top=0.79, bottom=0.17, wspace=0.17)
    fig.text(
        0.04,
        0.93,
        "Which embedding diagnostics predict transfer?",
        size=18,
        weight="bold",
    )
    fig.text(
        0.04,
        0.866,
        "Spearman correlation across 25 objectives averaged over three seeds",
        size=11,
    )
    for ax, arch, name in zip(
        axes, ["resnet18", "vit_tiny"], ["ResNet-18", "ViT-Tiny/16"]
    ):
        data = np.array(
            [[stats[f"{arch}_{b}"][key] for b in (32, 128, 512)] for key, _ in metrics]
        )
        ax.imshow(data, cmap="BrBG", vmin=-1, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(data):
            ax.text(
                j,
                i,
                f"{v:+.2f}",
                color="white" if abs(v) > 0.57 else "#172633",
                ha="center",
                va="center",
                size=11,
            )
        ax.set_title(name, loc="left", weight="bold")
        ax.set_yticks(range(len(metrics)), [v for _, v in metrics])
        ax.set_xticks(range(3), ["32", "128", "512"])
        ax.tick_params(length=0, pad=7)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.61, 0.08, "Training labels for fine-tuning", ha="center", size=11)
    fig.text(
        0.04,
        0.017,
        "Validation features vs. simulated test AUROC at matched rates. Associations are descriptive.",
        size=9,
    )
    fig.savefig("results/matrix_quality.png", dpi=180)
    plt.close(fig)


def trial():
    df = pd.read_csv("results/paired_field.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.1), sharex=True)
    fig.subplots_adjust(
        top=0.78, bottom=0.15, left=0.11, right=0.97, wspace=0.17, hspace=0.17
    )
    fig.text(
        0.055,
        0.93,
        "Does alternating clean and marked views help?",
        size=17,
        weight="bold",
    )
    for col, (arch, name) in enumerate(
        [("resnet18", "ResNet-18"), ("vit_tiny", "ViT-Tiny/16")]
    ):
        axes[0, col].set_title(name, loc="left", weight="bold")
        for row, metric in enumerate(["test_auc", "paired_win"]):
            ax = axes[row, col]
            ax.axhline(0.5, ls="--", lw=1, c="#b7bec6")
            for i, (arm, label, color) in enumerate(
                [
                    ("fixed_label", "Fixed label", "#904622"),
                    ("alternating", "Alternating", "#007575"),
                ]
            ):
                y = df.query("arch==@arch and arm==@arm").pivot(
                    index="budget", columns="seed", values=metric
                )
                x = np.arange(3) + 0.08 * (i - 0.5)
                ax.plot(x, y.mean(axis=1), marker="o", color=color, label=label, lw=2)
                ax.scatter(
                    np.repeat(x, 3), y.to_numpy().ravel(), color=color, alpha=0.45, s=16
                )
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xticks(range(3), ["32", "128", "512"])
            if not col:
                ax.set_ylabel("Test AUROC" if not row else "Paired win rate")
            if row:
                ax.set_xlabel("Training backgrounds")
    for row in axes:
        lo = min(a.get_ylim()[0] for a in row)
        hi = max(a.get_ylim()[1] for a in row)
        for a in row:
            a.set_ylim(lo, hi)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.043, 0.92),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.055,
        0.025,
        "Grouped simulation. Dots show individual seeds. Lines connect three-seed means.",
        size=9,
    )
    fig.savefig("results/paired_field.png", dpi=180)
    plt.close(fig)


def screening():
    table = pd.read_csv("results/matrix_screen_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), sharey=True)
    fig.subplots_adjust(top=0.73, bottom=0.24, left=0.09, right=0.98, wspace=0.1)
    fig.text(
        0.04, 0.91, "How should we spend 32 validation labels?", size=17, weight="bold"
    )
    for ax, (arch, label) in zip(
        axes, [("resnet18", "ResNet-18"), ("vit_tiny", "ViT-Tiny/16")]
    ):
        for i, (key, name, color) in enumerate(
            [
                ("one", "32 different designs", "#955027"),
                ("paired", "16 clean / marked pairs", "#007575"),
            ]
        ):
            t = table.query(
                "arch == @arch and review_budget==32 and sampling==@key"
            ).sort_values("train_budget")
            x = np.arange(3) + (i - 0.5) * 0.19
            y = t.rho_median.to_numpy()
            ax.errorbar(
                x,
                y,
                yerr=[y - t.rho_p10, t.rho_p90 - y],
                fmt="o",
                label=name,
                color=color,
                capsize=4,
                ms=7,
                lw=2,
            )
        ax.axhline(0, ls="--", c="#9ea7ab", lw=1)
        ax.set_title(label, loc="left", weight="bold")
        ax.set_xticks(range(3), [32, 128, 512])
        ax.set_xlim(-0.45, 2.45)
        ax.set_xlabel("Training labels")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Spearman correlation")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.04, 0.902),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.045,
        0.035,
        "Median and 10th–90th percentiles across 30 draws. Each draw ranks 25 objectives.",
        size=10,
    )
    fig.savefig("results/matrix_screen.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    screening()
    draw()
    if Path("results/paired_field.csv").exists():
        trial()
