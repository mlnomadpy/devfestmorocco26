"""Rebuild the auxiliary frozen-readout table."""

from pathlib import Path
import json
import pandas as pd
from .analyze import ARCH, SEEDS, BUDGETS, latex


def main():
    runs = []
    for a in ARCH:
        for m in ("random", "masked"):
            for s in SEEDS:
                d = json.loads(Path(f"results/probes/{a}-{s}-{m}.json").read_text())
                for b in BUDGETS:
                    x = d["results"][str(b)]
                    runs.append(
                        dict(
                            arch=a,
                            seed=s,
                            mode=m,
                            budget=b,
                            **d["diagnostics"],
                            validation=x["validation"],
                            auc=x["test"]["auc"],
                            external=x["external"]["auc"],
                            recall=x["test"]["recall"],
                            fpr=x["test"]["fpr"],
                        )
                    )
    df = pd.DataFrame(runs)
    df.to_csv("results/scale_probes.csv", index=False)
    means = df.drop(columns="seed").groupby(["arch", "mode", "budget"]).mean()
    lines = []
    for a, name in ARCH.items():
        for m in ("random", "masked"):
            v = means.loc[a, m, :]
            z = v.loc[512]
            lines.append(
                [
                    name if m == "random" else "",
                    m.capitalize(),
                    *[f"{x:.3f}" for x in v.auc],
                    f"{z.external:.3f}",
                    f"{z['rank']:.1f}",
                    f"{z.alignment:.3f}",
                    f"{z.uniformity:.2f}",
                ]
            )
    latex(lines, "probe_results")


if __name__ == "__main__":
    main()
