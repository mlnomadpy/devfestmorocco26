"""How much can a small *validation* budget tell us about a training objective?"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from scale.models import ARCHS
from scale.train import SEEDS

from .quality import groups, unit
from .tasks import METHODS


def draws(n, budget, repeats=30, paired=False):
    """One or both views per design. Balanced folds, paired draws across models and budgets."""
    if n < budget or budget % 8:
        raise ValueError("Need at least budget groups and four balanced folds")
    for i in range(repeats):
        rng = np.random.default_rng(2026 + i)
        order = rng.permutation(n)[:budget]
        flips = rng.integers(2, size=budget // 2)
        labels = np.stack((flips, 1 - flips), axis=1).reshape(-1)
        if paired:
            yield 2 * np.repeat(order[: budget // 2], 2) + labels
        else:
            yield 2 * order + labels


def small_knn(x, ids):
    """Exactly len(ids) labeled items across four folds, 10 neighbors, cosine temperature .07."""
    z = x[ids]
    y = ids % 2
    pred = np.zeros(len(y))
    folds = np.arange(len(y)) // (len(y) // 4)
    for fold in range(4):
        bank = z[folds != fold]
        mu = bank.mean(0)
        sim = unit(z[folds == fold] - mu) @ unit(bank - mu).T
        idx = np.argsort(-sim, axis=1)[:, :10]
        weights = np.exp(np.take_along_axis(sim, idx, axis=1) / 0.07)
        pred[folds == fold] = (weights * y[folds != fold][idx]).sum(1) / weights.sum(1)
    diff = pred[y == 1, None] - pred[y == 0][None, :]
    return float(0.5 + 0.5 * np.sign(diff).mean())


def measure():
    g = groups()
    assert len(set(g[g >= 0])) == (g >= 0).sum()
    mask = np.repeat(g >= 0, 2)
    records = []
    for arch in ARCHS:
        for m in METHODS:
            for seed in SEEDS:
                path = Path("data/matrix_features") / f"{arch}-{m}-{seed}.npz"
                with np.load(path) as data:
                    x = data["z"][: len(mask)][mask].astype(float)
                for budget in [32, 128]:
                    for sampling in ("one", "paired"):
                        for i, ids in enumerate(
                            draws(len(x) // 2, budget, paired=sampling == "paired")
                        ):
                            records.append(
                                (arch, m, seed, sampling, budget, i, small_knn(x, ids))
                            )
    pd.DataFrame(
        records,
        columns=["arch", "method", "seed", "sampling", "review_budget", "draw", "auc"],
    ).to_csv("results/matrix_screen.csv", index=False)


def report():
    frame = pd.read_csv("results/matrix_screen.csv")
    downstream = pd.read_csv("results/matrix_runs.csv").query("stage=='matched'")
    assert (
        len(frame) == 18000
        and not frame.duplicated(
            ["arch", "method", "seed", "sampling", "review_budget", "draw"]
        ).any()
    )
    assert np.isfinite(frame.auc).all()
    out = []
    for (arch, sampling, n), block in frame.groupby(
        ["arch", "sampling", "review_budget"]
    ):
        pred = block.groupby(["method", "draw"]).auc.mean().unstack()
        assert pred.shape == (25, 30) and not pred.isna().any().any()
        for b in [32, 128, 512]:
            target = (
                downstream.query("arch==@arch and budget==@b")
                .groupby("method")
                .test_auc.mean()
                .loc[pred.index]
            )
            rhos = [spearmanr(scores, target).statistic for _, scores in pred.items()]
            ranks = rankdata(-target)
            top = np.argmax(pred.to_numpy(), axis=0)
            out.append(
                [
                    arch,
                    sampling,
                    n,
                    b,
                    *np.quantile(rhos, [0.1, 0.5, 0.9]),
                    np.mean(ranks[top] <= 5),
                    np.median(target.max() - target.to_numpy()[top]),
                ]
            )
    summary = pd.DataFrame(
        out,
        columns=[
            "arch",
            "sampling",
            "review_budget",
            "train_budget",
            "rho_p10",
            "rho_median",
            "rho_p90",
            "top5_rate",
            "median_auc_gap",
        ],
    )
    summary.to_csv("results/matrix_screen_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", action="store_true")
    if not ap.parse_args().summarize:
        measure()
    report()
