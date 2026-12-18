"""Rebuild architecture comparisons directly from validation trajectories and scores."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SRC = Path("results/scale")
OUT = Path("report")
ARCH = {"resnet18": "ResNet-18", "vit_tiny": "ViT-Tiny/16"}
MODE = {"scratch": "Scratch", "matched": "Masked, same LR", "tuned": "Masked, lower LR"}
BUDGETS = [32, 128, 512]
SEEDS = [11, 23, 47]
INK = "#192F46"
TEAL = "#007668"
RUST = "#B84E1D"
GRAY = "#536A82"
COLORS = [GRAY, TEAL, RUST]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#9BAAB8",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    }
)


def load():
    results = {}
    records = []
    for file in sorted(SRC.glob("*.json")):
        d = json.loads(file.read_text())
        key = (d["arch"], d["mode"], d["budget"], d["seed"])
        assert key not in results
        results[key] = d
        if d["mode"] == "masked":
            continue
        record = {
            k: d[k]
            for k in (
                "arch",
                "mode",
                "budget",
                "seed",
                "selected",
                "updates",
                "params",
                "validation",
                "threshold",
                "peak",
            )
        }
        for domain in ("test", "external"):
            for k, v in d[domain].items():
                record[domain + "_" + k] = v
        record["final_validation"] = d["history"][-1][2]
        record["elapsed_s"] = d["history"][-1][3]
        records.append(record)
    assert len(results) == 60
    return results, pd.DataFrame(records)


def bootstrap(data):
    # Pair-level weighted U-statistic. Both arms see identical resampled indices.
    rng = np.random.default_rng(2026)
    w = rng.multinomial(229, np.ones(229) / 229, 5000) / 229
    rows = []
    for arch in ARCH:
        for b in BUDGETS:

            def wins(mode):
                s = np.array(
                    [data[arch, mode, b, seed]["scores"][460:918] for seed in SEEDS]
                )
                diff = s[:, 1::2, None] - s[:, None, ::2]
                return ((diff > 0) + 0.5 * (diff == 0)).mean(0)

            ref = wins("scratch")
            for mode in ["matched", "tuned"]:
                d = wins(mode) - ref
                low, high = np.percentile(((w @ d) * w).sum(1), [2.5, 97.5])
                rows.append(
                    dict(
                        arch=arch,
                        budget=b,
                        mode=mode,
                        delta=d.mean(),
                        low=low,
                        high=high,
                    )
                )
    return pd.DataFrame(rows)


def save(fig, name):
    fig.savefig(
        OUT / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def format_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DBE3E9", lw=0.6)
    ax.tick_params(axis="both", length=0, pad=5)


def legend(fig, labels, colors):
    handles = [Line2D([0], [0], lw=2, color=c) for c in colors]
    fig.legend(
        handles,
        labels,
        ncol=len(labels),
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
    )


def learning(data):
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 5.2), sharey="row")
    for i, (a, name) in enumerate(ARCH.items()):
        ax = axes[0, i]
        ax.set_title(name)
        h = np.array([data[a, "masked", 0, s]["history"] for s in SEEDS])
        for j, c, lbl in [(1, GRAY, "Training loss"), (2, TEAL, "Validation loss")]:
            z = h[:, :, j]
            ax.fill_between(h[0, :, 0], z.min(0), z.max(0), color=c, alpha=0.14)
            ax.plot(h[0, :, 0], z.mean(0), color=c, lw=1.9, label=lbl)
        ax.set_xticks([10, 50, 100, 150, 200])
        ax.set_xlabel("Pretraining epoch")
        format_axis(ax)
        ax = axes[1, i]
        for m, c in zip(MODE, COLORS):
            h = np.array([data[a, m, 512, s]["history"] for s in SEEDS])
            z = h[:, :, 2]
            ax.fill_between(h[0, :, 0], z.min(0), z.max(0), color=c, alpha=0.10)
            ax.plot(h[0, :, 0], z.mean(0), color=c, lw=1.9)
        ax.axhline(0.5, color="#8F9EAA", ls=":", lw=1)
        ax.set_xticks([10, 30, 60, 90, 120, 150])
        ax.set_xlabel("Downstream epoch")
        format_axis(ax)
    axes[0, 0].set_ylabel("Masked cross-entropy")
    axes[0, 1].legend(frameon=False, loc="upper right", fontsize=8.5)
    axes[1, 0].set_ylabel("Validation AUROC")
    legend(fig, list(MODE.values()), COLORS)
    fig.subplots_adjust(
        left=0.09, right=0.99, top=0.94, bottom=0.17, hspace=0.45, wspace=0.12
    )
    save(fig, "learning")


def budgets(frame):
    fig, axes = plt.subplots(1, 2, figsize=(8.25, 3.1), sharey=True)
    for i, (a, name) in enumerate(ARCH.items()):
        ax = axes[i]
        ax.set_title(name)
        for k, (m, c, mk) in enumerate(zip(MODE, COLORS, ["o", "s", "^"])):
            z = frame[(frame.arch == a) & (frame["mode"] == m)].pivot(
                index="budget", columns="seed", values="test_auc"
            )
            positions = np.arange(3) + (k - 1) * 0.035
            ax.errorbar(
                positions,
                z.mean(1),
                yerr=z.std(1),
                marker=mk,
                color=c,
                lw=1.8,
                capsize=3,
                elinewidth=1,
                ms=5,
            )
        ax.set_xticks(range(3), BUDGETS)
        ax.set_xlim(-0.2, 2.2)
        ax.set_xlabel("Labeled training images")
        ax.axhline(0.5, color="#8F9EAA", ls=":", lw=1)
        format_axis(ax)
    axes[0].set_ylabel("Simulated test AUROC")
    legend(fig, list(MODE.values()), COLORS)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.3, wspace=0.11)
    save(fig, "budgets")


def operating(data):
    fig, axes = plt.subplots(1, 2, figsize=(8.25, 3.5), sharex=True, sharey=True)
    for i, (a, name) in enumerate(ARCH.items()):
        ax = axes[i]
        ax.set_title(name)
        for k, (m, c) in enumerate(zip(MODE, COLORS)):
            for s in SEEDS:
                d = data[a, m, 512, s]
                x = np.asarray(d["scores"][460:918])

                f, t, _ = roc_curve(np.arange(len(x)) % 2, x)
                ax.step(f, t, where="post", color=c, alpha=0.43, lw=1)
                ax.scatter(
                    d["test"]["fpr"],
                    d["test"]["recall"],
                    color=c,
                    s=22,
                    edgecolors="white",
                    linewidth=0.5,
                    zorder=3,
                )
        ax.fill_between([0, 0.05], 0.9, 1, color=TEAL, alpha=0.17)
        ax.plot([0, 0.05, 0.05], [0.9, 0.9, 1], color=TEAL, lw=1.1)
        ax.text(0.06, 0.94, "Target", color=TEAL, va="center")
        ax.plot([0, 0.25], [0, 0.25], ":", lw=1, color="#8F9EAA")
        ax.set(xlim=(0, 0.25), ylim=(0, 1.01), xlabel="False positive rate")
        format_axis(ax)
    axes[0].set_ylabel("True positive rate")
    legend(fig, list(MODE.values()), COLORS)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.27, wspace=0.11)
    save(fig, "operating")


def latex(rows, name):
    (OUT / (name + ".tex")).write_text(
        "".join(" & ".join(r) + r"\\" + "\n" for r in rows)
    )


def tables(data, frame, delta):
    rows = []
    checks = []
    lr = []
    for a, name in ARCH.items():
        for m, label in MODE.items():
            d = frame[(frame.arch == a) & (frame["mode"] == m)]
            g = d.groupby("budget")
            avg = g.mean(numeric_only=True)
            z = avg.loc[512]
            rows.append(
                [
                    name if m == "scratch" else "",
                    label,
                    *[f"{num:.3f}" for num in avg.test_auc],
                    f"{z.test_ap:.3f}",
                    f"{z.external_auc:.3f}",
                ]
            )
            checks.append(
                [
                    name if m == "scratch" else "",
                    label,
                    *[
                        f"{100 * z[k]:.1f}"
                        for k in (
                            "test_recall",
                            "test_fpr",
                            "external_recall",
                            "external_fpr",
                        )
                    ],
                    f"{g.test_auc.std().loc[512]:.3f}",
                ]
            )
            for b in BUDGETS:
                group = d[d.budget == b]
                lr.append(
                    [
                        name if m == "scratch" and b == 32 else "",
                        label if b == 32 else "",
                        str(b),
                        "/".join(str(t) for t in group.sort_values("seed").selected),
                        f"{group.validation.mean():.3f}",
                        f"{group.final_validation.mean():.3f}",
                        f"{group.test_auc.mean():.3f}",
                        f"{group.test_auc.std():.3f}",
                        f"{group.external_auc.mean():.3f}",
                    ]
                )
    latex(rows, "scale_results")
    latex(checks, "scale_rates")
    latex(lr, "scale_selection")
    rows = []
    for a, name in ARCH.items():
        for m in ["matched", "tuned"]:
            d = delta[(delta.arch == a) & (delta["mode"] == m)].sort_values("budget")
            for r in d.itertuples():
                rows.append(
                    [
                        name if m == "matched" and r.budget == 32 else "",
                        MODE[m] if r.budget == 32 else "",
                        str(r.budget),
                        f"{r.delta:+.3f}",
                        f"[{r.low:+.3f}, {r.high:+.3f}]",
                    ]
                )
    latex(rows, "scale_delta")
    rows = []
    for a, name in ARCH.items():
        hist = np.array([data[a, "masked", 0, s]["history"] for s in SEEDS])
        rows.append(
            [
                name,
                *[f"{n:.3f}" for n in hist[:, :, 2].mean(0)[[0, 4, 9, 14, 19]]],
                "/".join(str(data[a, "masked", 0, s]["selected"]) for s in SEEDS),
            ]
        )
    latex(rows, "scale_epochs")
    durations = []
    for a, name in ARCH.items():

        def elapsed(m, b):
            return np.median([data[a, m, b, s]["history"][-1][-1] for s in (23, 47)])

        durations.append(
            [
                name,
                f"{elapsed('masked', 0):.1f}",
                *[f"{elapsed(m, 512):.1f}" for m in MODE],
            ]
        )
    latex(durations, "warm_times")


def main():
    data, frame = load()
    frame.to_csv("results/scale_runs.csv", index=False)
    delta = bootstrap(data)
    delta.to_csv("results/scale_delta.csv", index=False)
    means = frame.groupby(["arch", "mode", "budget"]).agg(
        {
            "test_auc": ["mean", "std"],
            "test_ap": "mean",
            "test_recall": "mean",
            "test_fpr": "mean",
            "external_auc": "mean",
            "external_recall": "mean",
            "external_fpr": "mean",
        }
    )
    means.columns = ["_".join(c) for c in means.columns]
    means.to_csv("results/scale_means.csv")
    budgets(frame)
    operating(data)
    learning(data)
    tables(data, frame, delta)


if __name__ == "__main__":
    main()
