"""Reconstruct the trial from saved predictions without any accelerator."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from matrix.analyze import verify

root = Path("results")


def main():
    df = pd.read_csv(root / "field_controls.csv")
    df["decision"] = df.score >= df.threshold
    matrix = df.groupby(["arm", "pair"]).decision.mean().unstack("arm")
    rng = np.random.default_rng(42)
    out = {}
    for source in ["pattern", "factory"]:
        d = (matrix[source + "_thin"] - matrix[source + "_thick"]).dropna().values
        assert len(d) == 229
        boot = rng.choice(d, (10000, len(d))).mean(1)
        out[source] = dict(
            thin_minus_thick=d.mean(),
            paired_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            **{k: matrix[source + "_" + k].mean() for k in ["clean", "thin", "thick"]},
        )
    out["real"] = df[df.arm == "real"].groupby("label").decision.mean().to_dict()
    (root / "field_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")
    labels = pd.read_csv(root / "external.csv").label.values
    rows = []
    for path in sorted((root / "field_trial").glob("*/*.json")):
        r = json.loads(path.read_text())
        verify(r, labels)
        assert r["selected"] == max(r["history"], key=lambda v: v[2])[0]
        arm = path.parent.name
        assert r["epochs"] == (300 if arm == "vit300" else 150)
        assert r["updates"] == 16 * r["epochs"] and r["budget"] == 512
        rows.append(
            dict(
                arm=arm,
                seed=r["seed"],
                seconds=r["history"][-1][-1],
                selected=r["selected"],
                **{
                    s + "_" + k: r[s][k]
                    for s in ["test", "external"]
                    for k in ["auc", "recall", "fpr"]
                },
            )
        )
    t = pd.DataFrame(rows)
    assert all(sorted(g.seed) == [11, 23, 47] for _, g in t.groupby("arm"))
    expected = {
        "fixed-base",
        "fixed-views",
        "dynamic-base",
        "dynamic-views",
        "vit150",
        "vit300",
    }
    if set(t.arm) != expected:
        raise ValueError(f"Expected all six arms. Found {sorted(set(t.arm))}")
    means = t.groupby("arm").mean()
    a, b = means.loc["vit150"], means.loc["vit300"]
    text = (
        f"With the same 512 examples, doubling the horizon from 2,400 to 4,800 updates changed "
        f"mean simulated AUROC from {a.test_auc:.3f} to {b.test_auc:.3f} and industrial AUROC from "
        f"{a.external_auc:.3f} to {b.external_auc:.3f}. "
        "The longer cosine schedule changes the learning rate trajectory and doubles the number of validation checkpoints. "
        "This comparison concerns training from random weights. It cannot establish the best duration for each pretraining objective."
    )
    Path("report/field_duration.tex").write_text(text + chr(10))
    t.to_csv(root / "field_summary.csv", index=False)
    print(t.groupby("arm").mean().round(4).to_string())


if __name__ == "__main__":
    main()
