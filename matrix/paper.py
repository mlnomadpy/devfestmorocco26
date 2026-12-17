"""Render only completed cells. No ranking across an incomplete sweep."""

from pathlib import Path

import pandas as pd

from .analyze import ARCHS, BUDGETS, METHODS, NAMES, collect, select, summarize
from .figure import draw


def render():
    df, scores = collect(check=True, partial=True)
    count = len(df) // 9
    assert count and count * 9 == len(df)
    avg = summarize(df)
    complete = count == 150
    out = [
        f"At this snapshot, {count} of 150 encoder runs and {len(df):,} of 1,350 downstream evaluations passed score reconstruction."
    ]
    if complete:
        out = [
            "We reconstructed all 1,350 downstream evaluations from the saved scores of 150 encoder runs."
        ]
        sel = select(avg, scores)
        out.append(
            r"Across the 25 mean test rankings at 512 labels, Spearman $\rho$ was "
            + f"{sel['spearman']:.3f}."
        )
        for a in ARCHS:
            s = sel[a]
            d = s["delta"][512]
            out.append(
                f"{NAMES[a]} improved on scratch for {s['positive']} of 25 objectives. Validation selected {s['method']}, with an AUROC change of {d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]."
            )
    else:
        out.append(
            "The sweep is in progress. We withhold cross-method rankings and inferential comparisons until all three seeds are available on both backbones."
        )
    out.append(r"\par")
    scratch = pd.read_csv("results/scale_runs.csv")
    scratch = scratch[scratch["mode"] == "scratch"]
    scratch = scratch[scratch.seed.isin(df.seed.unique())]
    n = df.drop_duplicates(["arch", "seed", "method"])
    out.append(
        f"Recorded pretraining time totals {n.pretrain_s.sum() / 3600:.2f} GPU-hours including compilation and any reclustering. This excludes downstream fitting, setup, serialization and interrupted jobs."
    )
    draw(avg)
    out.append(
        r"\plot{1}{matrix_cost.pdf}{Each point represents one objective on one backbone at 512 labels, averaged across its available seeds. Left, pretraining includes compilation. Right, the shaded region requires at least 90\% recall and at most 5\% false alarms. All cutoffs come from validation.}"
    )
    matched = avg.xs(("matched", 512), level=("stage", "budget"))
    hits = ((matched.test_recall >= 0.9) & (matched.test_fpr <= 0.05)).sum()
    out.append(
        f"At 512 labels, {hits} of {len(matched)} matched-rate configurations reached both inspection limits on the simulated test set. These results cannot quantify savings on genuine zellige faults."
    )
    for a in ARCHS:
        records = avg.loc[a] if a in avg.index.levels[0] else None
        if records is None:
            continue
        baseline = scratch[scratch.arch == a].groupby("budget").mean(numeric_only=True)
        if a != ARCHS[0] or len(records) > 9 * 2:
            out.append(r"\clearpage")
        out.extend(
            [
                r"\subsection{" + NAMES[a] + r" at fixed label budgets}",
                r"\tabstart\footnotesize\setlength{\tabcolsep}{3pt}",
                r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}\toprule",
                r"Objective & $n$ & 32 & 128 & 512 & SD & Probe & Recall & FPR & Ind. & Sec.\\\midrule",
            ]
        )
        for i, m in enumerate(
            ["Scratch"]
            + [
                m
                for m in METHODS
                if m in records.index.levels[0]
                and m in records.index.get_level_values(0)
            ]
        ):
            base = m == "Scratch"
            d = baseline if base else records.loc[(m, "matched"), :]
            row = d.loc[512]
            sd = (
                scratch[(scratch.arch == a) & (scratch.budget == 512)].test_auc.std()
                if base
                else row.seed_sd
            )
            probe = (
                "--" if base else f"{records.loc[(m, 'frozen', 512), 'test_auc']:.3f}"
            )
            seconds = "--" if base else f"{row.pretrain_s:.0f}"
            cells = (
                [m, str(scratch.seed.nunique()) if base else str(int(row.runs))]
                + [f"{d.loc[b].test_auc:.3f}" for b in BUDGETS]
                + [
                    f"{sd:.3f}" if pd.notna(sd) else "--",
                    probe,
                    f"{100 * row.test_recall:.1f}",
                    f"{100 * row.test_fpr:.1f}",
                    f"{row.external_auc:.3f}",
                    seconds,
                ]
            )
            out.append(
                (r"\rowcolor{mist}" if i % 2 == 0 else "") + " & ".join(cells) + r"\\"
            )
        out.extend(
            [
                r"\bottomrule\end{tabular*}\tabend",
                r"\captionof{table}{Matched-rate simulated test AUROC at three budgets, averaged over $n$ seeds. Remaining performance columns use 512 labels. SD is across seeds, Probe is frozen AUROC, recall and false positives are percentages, Ind. is industrial AUROC and Sec. is mean pretraining time. Dashes denote unavailable or inapplicable values.}",
            ]
        )
        if complete:
            m = sel[a]["method"]
            d = records.loc[(m, "matched"), :]
            row = d.loc[512]
            out.append(
                f"Validation selected {m}. At 512 labels its mean recall was {100 * row.test_recall:.1f}\\% with {100 * row.test_fpr:.1f}\\% false alarms. Lowering the peak learning rate gave AUROC {records.loc[(m, 'tuned', 512), 'test_auc']:.3f}."
            )
            for b in (32, 128):
                ci = sel[a]["delta"][b]
                out.append(
                    f"At {b} labels the change against scratch was {ci['diff']:+.3f} [{ci['low']:+.3f}, {ci['high']:+.3f}]."
                )
            out.append(
                f"At the locked thresholds the same 512-label models caught {100 * row.external_recall:.1f}\\% of industrial cracks on average."
            )
            for name, k in [(m, "pre_budget"), ("Scratch", "scratch_budget")]:
                val = sel[a][k]
                out.append(
                    name
                    + (
                        f" first qualified at {val} labels."
                        if val
                        else " did not meet both inspection limits at any tested budget."
                    )
                )
    Path("report/matrix_results.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    render()
