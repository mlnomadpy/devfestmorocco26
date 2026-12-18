"""Render the two report figures from the archived CSVs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9AADBC",
            "text.color": "#162B40",
            "axes.labelcolor": "#162B40",
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    a, b = "#006D62", "#B84E1B"
    d = json.loads(Path("results/field_diagnostics.json").read_text())
    fig, ax = plt.subplots(figsize=(6.3, 1.75), layout="constrained")
    for j, domain in enumerate(["pattern", "factory"]):
        x, y = d[domain]["thin"], d[domain]["thick"]
        ax.plot([x, y], [j, j], lw=2, color="#AEC3C7")
        for val, c, label, align in [
            (x, b, "1 pixel", "left"),
            (y, a, "2–4 pixels", "right"),
        ]:
            ax.scatter(val, j, color=c, s=43, label=label if j == 0 else None, zorder=3)
            ax.text(val, j + 0.17, f"{val:.1%}", ha=align, weight="bold", color=c)
    ax.set(
        xlim=(0, 1.02),
        ylim=(-0.35, 1.72),
        yticks=[0, 1],
        yticklabels=["Patterns", "Industrial"],
        xlabel="Recall at the original threshold",
    )
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.96))
    fig.savefig("report/width.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    t = pd.read_csv("results/field_summary.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.35), layout="constrained")
    ax.axhline(0.5, ls="--", color="#8094A4", lw=1)
    ax.axvline(3.5, color="#B4C8C8")
    for k, arm in enumerate(
        [
            "fixed-base",
            "fixed-views",
            "dynamic-base",
            "dynamic-views",
            "vit150",
            "vit300",
        ]
    ):
        for i, (m, c, label) in enumerate(
            [("test_auc", a, "Simulated"), ("external_auc", b, "Industrial")]
        ):
            v = t[t.arm == arm][m]
            pos = k + 0.32 * (i - 0.5)
            ax.scatter(
                pos + np.linspace(-0.055, 0.055, len(v)),
                v,
                color=c,
                s=17,
                label=label if k == 0 else None,
            )
            ax.hlines(v.mean(), pos - 0.13, pos + 0.13, color=c, lw=1.6)
    ax.set(
        xticks=range(6),
        xticklabels=["Fixed", "Views", "Redraw", "Both", "ViT 150", "ViT 300"],
        ylabel="Test AUROC",
        ylim=(
            min(0.30, t.external_auc.min() - 0.04),
            max(0.75, t.external_auc.max() + 0.04),
        ),
    )
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.96))
    fig.savefig("report/field.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
