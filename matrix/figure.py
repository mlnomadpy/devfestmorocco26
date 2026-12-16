"""Two views of the matched-rate experiment at 512 training labels."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .analyze import ARCHS, NAMES


def draw(avg):
    frame = avg.xs(("matched", 512), level=("stage", "budget"))
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": "#162B40",
            "axes.labelcolor": "#162B40",
            "pdf.fonttype": 42,
        }
    ):
        fig, (cost, decisions) = plt.subplots(1, 2, figsize=(8.3, 4))
        for ax, title in zip(
            (cost, decisions), ("Time and ranking", "Inspection decisions"), strict=True
        ):
            ax.set_title(title, loc="left", weight="bold", color="#162B40", pad=10)
            ax.set_axisbelow(True)
            ax.grid(color="#dde6e8", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#9aabb4")
        for a, color, marker in zip(
            ARCHS, ("#00766a", "#b45121"), ("o", "^"), strict=True
        ):
            if a not in frame.index.get_level_values("arch"):
                continue
            m = frame.loc[a]
            for ax, x, y in [
                (cost, m.pretrain_s / 60, m.test_auc),
                (decisions, m.test_fpr, m.test_recall),
            ]:
                ax.scatter(
                    x,
                    y,
                    label=NAMES[a],
                    s=48,
                    color=color,
                    marker=marker,
                    alpha=0.78,
                    edgecolors="white",
                    linewidths=0.6,
                )
        cost.set(xlabel="Pretraining minutes", ylabel="Simulated AUROC", ylim=(0.4, 1))
        decisions.set(
            xlabel="False alarms",
            ylabel="Recall",
            xlim=(-0.004, max(0.12, frame.test_fpr.max() + 0.01)),
            ylim=(-0.025, 1.025),
        )
        decisions.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        decisions.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        decisions.fill_between(
            [0, 0.05], 0.9, 1, color="#dcefe8", edgecolor="#00766a", zorder=0
        )
        decisions.text(0.002, 0.946, "Target", color="#006d62", va="center", fontsize=9)
        fig.legend(
            *cost.get_legend_handles_labels(), loc="lower center", frameon=False, ncol=2
        )
        fig.subplots_adjust(left=0.09, right=0.975, bottom=0.245, top=0.88, wspace=0.38)
        fig.savefig("report/matrix_cost.pdf", metadata={"CreationDate": None})
        plt.close(fig)
