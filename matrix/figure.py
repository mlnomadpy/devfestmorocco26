"""Four views of the 25-objective sweep at 512 training labels."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .analyze import ARCHS, NAMES


def _style(ax, title):
    ax.set_title(title, loc="left", weight="bold", color="#162B40", pad=8)
    ax.set_axisbelow(True)
    ax.grid(color="#dde6e8", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9aabb4")


def _label(ax, x, y, text, dx, dy, color="#162B40", ha="left"):
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=7.8,
        color=color,
        ha=ha,
        va="center",
    )


def draw(avg, scratch=None):
    matched = avg.xs(("matched", 512), level=("stage", "budget"))
    frozen = avg.xs(("frozen", 512), level=("stage", "budget"))
    base = {}
    if scratch is not None and len(scratch):
        s512 = scratch[scratch.budget == 512].groupby("arch").mean(numeric_only=True)
        base = {a: s512.loc[a] for a in ARCHS if a in s512.index}
    with plt.rc_context(
        {
            "font.size": 9.5,
            "text.color": "#162B40",
            "axes.labelcolor": "#162B40",
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.0))
        (transfer, probe_ax), (cost, decisions) = axes
        for ax, title in zip(
            (transfer, probe_ax, cost, decisions),
            (
                "Cross-backbone ranking",
                "Frozen probe vs. fine-tuning",
                "Time and ranking",
                "Inspection decisions",
            ),
            strict=True,
        ):
            _style(ax, title)

        both = set(ARCHS).issubset(matched.index.get_level_values("arch"))
        if both:
            piv = matched.test_auc.unstack(0).dropna()
            transfer.scatter(
                piv.resnet18,
                piv.vit_tiny,
                s=42,
                color="#335c67",
                alpha=0.82,
                edgecolors="white",
                linewidths=0.6,
            )
            if "resnet18" in base:
                transfer.axvline(
                    base["resnet18"].test_auc,
                    color="#00766a",
                    ls="--",
                    lw=0.9,
                    alpha=0.75,
                )
            if "vit_tiny" in base:
                transfer.axhline(
                    base["vit_tiny"].test_auc,
                    color="#b45121",
                    ls="--",
                    lw=0.9,
                    alpha=0.75,
                )
            for name, dx, dy, ha in [
                ("DDPM", 2, -10, "right"),
                ("4M-21", -6, 5, "right"),
                ("4M", 5, -3, "left"),
                ("CLIP", 5, 5, "left"),
                ("DeepCluster", -2, -10, "left"),
            ]:
                if name in piv.index:
                    _label(
                        transfer,
                        piv.loc[name, "resnet18"],
                        piv.loc[name, "vit_tiny"],
                        name,
                        dx,
                        dy,
                        ha=ha,
                    )
        transfer.set(
            xlabel="ResNet-18 AUROC",
            ylabel="ViT-Tiny/16 AUROC",
            xlim=(0.56, 1.0),
            ylim=(0.50, 0.76),
        )

        probe_ax.plot([0.5, 0.98], [0.5, 0.98], ":", color="#8f9eaa", lw=1.0, zorder=1)
        for a, color, marker in zip(
            ARCHS, ("#00766a", "#b45121"), ("o", "^"), strict=True
        ):
            if a not in matched.index.get_level_values("arch"):
                continue
            m = matched.loc[a]
            f = frozen.loc[a].reindex(m.index)
            probe_ax.scatter(
                f.test_auc,
                m.test_auc,
                label=NAMES[a],
                s=42,
                color=color,
                marker=marker,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.6,
            )
            cost.scatter(
                m.pretrain_s / 60,
                m.test_auc,
                label=NAMES[a],
                s=42,
                color=color,
                marker=marker,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.6,
            )
            decisions.scatter(
                m.test_fpr,
                m.test_recall,
                label=NAMES[a],
                s=42,
                color=color,
                marker=marker,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.6,
            )
            if a in base:
                cost.axhline(
                    base[a].test_auc, color=color, ls="--", lw=0.9, alpha=0.75
                )
                decisions.scatter(
                    [base[a].test_fpr],
                    [base[a].test_recall],
                    s=52,
                    facecolors="none",
                    edgecolors=color,
                    marker=marker,
                    linewidths=1.3,
                    zorder=4,
                )

        if "resnet18" in matched.index.get_level_values("arch"):
            mr, fr = matched.loc["resnet18"], frozen.loc["resnet18"]
            for name, dx, dy, ha in [
                ("DDPM", 5, 2, "left"),
                ("SwAV", -5, -2, "right"),
                ("4M", -5, 4, "right"),
            ]:
                if name in mr.index:
                    _label(
                        probe_ax,
                        fr.loc[name, "test_auc"],
                        mr.loc[name, "test_auc"],
                        name,
                        dx,
                        dy,
                        "#00766a",
                        ha,
                    )
            for name, dx, dy, ha in [
                ("DDPM", 5, 2, "left"),
                ("DINOv3", 5, 2, "left"),
            ]:
                if name in mr.index:
                    _label(
                        cost,
                        mr.loc[name, "pretrain_s"] / 60,
                        mr.loc[name, "test_auc"],
                        name,
                        dx,
                        dy,
                        "#00766a",
                        ha,
                    )
            for name, dx, dy, ha in [
                ("DDPM", 5, 3, "left"),
                ("4M", 5, -2, "left"),
                ("SwAV", -5, 3, "right"),
            ]:
                if name in mr.index:
                    _label(
                        decisions,
                        mr.loc[name, "test_fpr"],
                        mr.loc[name, "test_recall"],
                        name,
                        dx,
                        dy,
                        "#00766a",
                        ha,
                    )
        if "vit_tiny" in matched.index.get_level_values("arch"):
            mv, fv = matched.loc["vit_tiny"], frozen.loc["vit_tiny"]
            if "4M-21" in mv.index:
                _label(
                    probe_ax,
                    fv.loc["4M-21", "test_auc"],
                    mv.loc["4M-21", "test_auc"],
                    "4M-21",
                    -5,
                    -7,
                    "#b45121",
                    "right",
                )
                _label(
                    cost,
                    mv.loc["4M-21", "pretrain_s"] / 60,
                    mv.loc["4M-21", "test_auc"],
                    "4M-21",
                    5,
                    4,
                    "#b45121",
                    "left",
                )
                _label(
                    decisions,
                    mv.loc["4M-21", "test_fpr"],
                    mv.loc["4M-21", "test_recall"],
                    "4M-21",
                    5,
                    2,
                    "#b45121",
                    "left",
                )
            if "GAN" in mv.index:
                _label(
                    cost,
                    mv.loc["GAN", "pretrain_s"] / 60,
                    mv.loc["GAN", "test_auc"],
                    "GAN",
                    -5,
                    5,
                    "#b45121",
                    "right",
                )

        probe_ax.set(
            xlabel="Frozen probe AUROC",
            ylabel="Fine-tuned AUROC",
            xlim=(0.50, 0.76),
            ylim=(0.50, 1.0),
        )
        cost.set(xlabel="Pretraining minutes", ylabel="Simulated AUROC", ylim=(0.45, 1.0))
        decisions.set(
            xlabel="False alarms",
            ylabel="Recall",
            xlim=(-0.004, max(0.115, matched.test_fpr.max() + 0.025)),
            ylim=(-0.025, 1.025),
        )
        decisions.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        decisions.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        decisions.fill_between(
            [0, 0.05], 0.9, 1, color="#dcefe8", edgecolor="#00766a", zorder=0
        )
        decisions.text(0.002, 0.946, "Target", color="#006d62", va="center", fontsize=8.5)
        handles, labels = cost.get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                frameon=False,
                ncol=2,
                bbox_to_anchor=(0.5, 0.005),
            )
        fig.subplots_adjust(
            left=0.095, right=0.98, bottom=0.125, top=0.935, hspace=0.42, wspace=0.30
        )
        fig.savefig("report/matrix_cost.pdf", metadata={"CreationDate": None})
        plt.close(fig)
