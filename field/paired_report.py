"""Audit the 36 scratch fits. Intervals resample designs within fixed trained seeds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from matrix.analyze import schedule, verify
from scale.models import ARCHS
from scale.train import BUDGETS, SEEDS


def paired_interval(delta, groups, repetitions=10000):
    """Resample whole design clusters, averaging predictions over seeds first."""
    groups = np.asarray(groups)
    if delta.ndim != 2 or delta.shape[1] != len(groups):
        raise ValueError("Expected one column per test background")
    _, index = np.unique(groups, return_inverse=True)
    sizes = np.bincount(index)
    total = np.bincount(index, weights=delta.mean(0))
    rng = np.random.default_rng(42)
    idx = rng.integers(len(sizes), size=(repetitions, len(sizes)))
    estimates = total[idx].sum(1) / sizes[idx].sum(1)
    return [float(delta.mean()), *np.quantile(estimates, [0.025, 0.975]).tolist()]


def paired_wins(s):
    return 0.5 + 0.5 * np.sign(s[1::2] - s[::2])


def main():
    root = Path("results/paired_field")
    ext = pd.read_csv("results/external.csv").label.values
    groups = (
        pd.read_csv("results/field_groups.csv")
        .query("split == 'test'")
        .sort_values("index")
    )
    assert np.array_equal(groups["index"], np.arange(229))
    hashes, rows, comparison = set(), [], {}
    for a in ARCHS:
        for b in BUDGETS:
            diffs = []
            for seed in SEEDS:
                wins = []
                for arm in ["fixed_label", "alternating"]:
                    record = json.loads(
                        (root / arm / f"{a}-{seed}-scratch-{b}.json").read_text()
                    )
                    verify(record, ext)
                    hashes.add(record["data_sha256"])
                    assert (record["arch"], record["budget"], record["seed"]) == (
                        a,
                        b,
                        seed,
                    )
                    assert record["alternate"] == (arm == "alternating")
                    assert record["distinct_backgrounds"] == b
                    assert record["epochs"] == schedule(a, True)[1]
                    assert record["updates"] == record["epochs"] * b // 32
                    best = max(record["history"], key=lambda row: row[2])
                    assert best[0] == record["selected"] and np.isclose(
                        best[2], record["validation"]
                    )
                    scores = np.array(record["scores"][460:918])
                    wins.append(paired_wins(scores))
                    row = {
                        "arm": arm,
                        "arch": a,
                        "seed": seed,
                        "budget": b,
                        "epochs": record["epochs"],
                        "updates": record["updates"],
                        "selected": record["selected"],
                        "validation": record["validation"],
                        "seconds": record["history"][-1][-1],
                        "paired_win": wins[-1].mean(),
                        "partial_auc": roc_auc_score(
                            np.arange(458) % 2, scores, max_fpr=0.05
                        ),
                    }
                    for split in ["test", "external"]:
                        row.update(
                            {split + "_" + k: v for k, v in record[split].items()}
                        )
                    rows.append(row)
                diffs.append(wins[1] - wins[0])
            comparison[f"{a}_{b}"] = paired_interval(np.array(diffs), groups.group)
    assert len(hashes) == 1
    df = pd.DataFrame(rows)
    df.to_csv(root.with_suffix(".csv"), index=False)
    root.with_suffix(".json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(
        df.groupby(["arch", "budget", "arm"])[
            ["test_auc", "paired_win", "test_recall", "test_fpr"]
        ].mean()
    )


if __name__ == "__main__":
    main()
