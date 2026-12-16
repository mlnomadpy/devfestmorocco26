"""Generate both follow-up tables and a seed-level data export."""

import json
from pathlib import Path
import pandas as pd

rows = []
for folder in ("longer", "paired", "resolution"):
    for path in sorted(Path("results", folder).glob("*.json")):
        d = json.loads(path.read_text())
        if folder == "longer":
            for budget, scores in d["budgets"].items():
                rows.append(
                    dict(
                        method=d["method"],
                        seed=d["seed"],
                        labels=int(budget),
                        rank=d["rank"],
                        alignment=d["alignment"],
                        uniformity=d["uniformity"],
                        **{k: v for k, v in scores.items() if k != "scores"},
                    )
                )
        elif d["budget"] == 512:
            name = "Paired" if folder == "paired" else "Independent"
            rows.append(
                dict(
                    method=f"{name} {d['size']}",
                    seed=d["seed"],
                    labels=512,
                    validation=d["validation"],
                    test=d["test"]["auc"],
                    external=d["external"]["auc"],
                    **{k: d["test"][k] for k in ("recall", "fpr", "ap")},
                )
            )
df = pd.DataFrame(rows)
assert len(df) == 102 and df.groupby(["method", "labels"]).seed.nunique().eq(3).all()
df.to_csv("results/followup.csv", index=False)
means = df.groupby(["method", "labels"]).mean().reset_index()
full = means[means.labels == 512].set_index("method")
sd = df[df.labels == 512].groupby("method").test.std()
cnn = ["Independent 32", "Independent 96", "Paired 32", "Paired 96"]
ssl = full.drop(cnn + ["Random"]).sort_values("validation", ascending=False)
print(full.round(4).to_string())


def write(name, lines):
    Path("report", name + ".tex").write_text(
        "".join(" & ".join(line) + r"\\" + "\n" for line in lines)
    )


def auc(k):
    return f"{full.loc[k, 'test']:.3f} $\\pm$ {sd[k]:.4f}"


write(
    "cnn",
    [
        [
            k,
            auc(k),
            f"{full.loc[k, 'external']:.3f}",
            *[f"{full.loc[k, c] * 100:.1f}\\%" for c in ("recall", "fpr")],
        ]
        for k in cnn
    ],
)
write(
    "ssl",
    [
        [
            k,
            *[
                f"{v:.3f}"
                for v in means[means.method == k].sort_values("labels").test.iloc[:2]
            ],
            auc(k),
            *[f"{full.loc[k, c]:.3f}" for c in ("validation", "external", "knn")],
        ]
        for k in ["Random", *ssl.index]
    ],
)
winner = ssl.index[0]
Path("report/verdict.tex").write_text(
    f"{winner} led on validation. At 512 labels its simulated test AUROC was "
    f"{full.loc[winner, 'test']:.3f}, compared with {full.loc['Random', 'test']:.3f} for random features. "
    f"At the validation-selected cutoff it caught {100 * full.loc[winner, 'recall']:.1f}\\% of simulated marks.\n"
)
