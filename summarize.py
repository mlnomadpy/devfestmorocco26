"""Regenerate the report tables from checked-in JAX scores without downloading images."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark import ALL, BUDGETS


def main():
    root = Path("results/runs")
    df = pd.concat(
        [pd.read_csv(p) for p in sorted(root.glob("*.csv"))], ignore_index=True
    )
    assert set(df.method) == set(ALL) and set(df.seed) == {11, 23, 47}
    assert set(df.steps) == {120} and set(df.labels) == set(BUDGETS)
    assert (
        len(df) == len(ALL) * 27
        and not df.duplicated(["method", "labels", "domain", "seed"]).any()
    )
    agg = df.groupby(["method", "labels", "domain"]).agg(
        auc=("auc", "mean"),
        sd=("auc", "std"),
        ap=("ap", "mean"),
        recall=("recall", "mean"),
        fpr=("fpr", "mean"),
        pre=("pre_s", "median"),
        adapt=("fit_eval_s", "median"),
    )
    agg.to_csv("results/summary.csv")
    # Select using validation only. Exclude the three controls.
    best = max(ALL[3:], key=lambda m: agg.loc[(m, 512, "val"), "auc"])
    print("Selected", best)
    table = []
    for m in ALL:
        r = [agg.loc[(m, b, "test")] for b in BUDGETS]
        ext = agg.loc[(m, 512, "external")]
        table.append(
            " & ".join(
                [
                    m,
                    *[f"{v.auc:.3f}" for v in r],
                    f"{r[2].sd:.3f}",
                    f"{r[2].ap:.3f}",
                    f"{ext.auc:.3f}",
                    f"{r[2].pre:.2f}",
                ]
            )
            + r" \\"
        )
    Path("report/table.tex").write_text("\n".join(table) + "\n")
    # Paired bootstrap. Resample entire backgrounds, using the same draws for each model/seed.
    rng = np.random.default_rng(2026)
    indices = rng.integers(229, size=(5000, 229))

    def paired(m):
        scores = np.stack(
            [
                np.load(root / f"{m}-{s}.npz")["512_test"].reshape(-1, 2)
                for s in (11, 23, 47)
            ]
        )
        return (
            (scores[:, :, 1] > scores[:, :, 0])
            + 0.5 * (scores[:, :, 1] == scores[:, :, 0])
        ).mean(0)

    diff = paired(best) - paired("Supervised")
    lo, hi = np.quantile(diff[indices].mean(1), [0.025, 0.975])
    stats = {
        "Winner": best,
        "RankWin": paired(best).mean(),
        "RankBase": paired("Supervised").mean(),
        "Diff": diff.mean(),
        "Low": lo,
        "High": hi,
    }
    for tag, m in [("Chosen", best), ("Base", "Supervised")]:
        for key, domain in [
            ("Proxy", "test"),
            ("Real", "external"),
            ("Validation", "val"),
        ]:
            row = agg.loc[(m, 512, domain)]
            stats[tag + key + "auc"] = row["auc"]
            for name in ["recall", "fpr"]:
                stats[tag + key + name] = f"{100 * row[name]:.1f}\\%"
    print(stats)

    def fmt(x):
        return x if isinstance(x, str) else f"{x:.3f}"

    Path("report/stats.tex").write_text(
        "".join("\\newcommand{\\" + k + "}{" + fmt(v) + "}\n" for k, v in stats.items())
    )
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, domain, title in zip(
        axs,
        ["test", "external"],
        ["Simulated cracks on zellige", "Industrial tile transfer"],
    ):
        ax.axhline(0.5, color="#96999d", ls="--", lw=1)
        for m, c, marker in zip(
            ["Supervised", "Random", "FixMatch", best],
            ["#112a45", "#958466", "#d06543", "#008477"],
            ["o", "s", "^", "D"],
        ):
            sub = agg.loc[[(m, b, domain) for b in BUDGETS]]
            ax.plot(range(3), sub.auc, color=c, marker=marker, label=m, lw=1.8)
        ax.set_xticks(range(3), BUDGETS)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Training labels")
        ax.set_ylabel("Mean AUROC")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(
        fontsize=8, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(1, -0.24)
    )
    fig.savefig("report/curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
