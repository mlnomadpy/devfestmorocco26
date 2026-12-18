"""Verify the twelve ViT fits and contrast settings on the same held-out groups."""

import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from field.brightness import contrast
from field.width import EPOCHS, ROOT, STEP
from matrix.analyze import verify
from scale.train import SEEDS


def count(width, patch):
    return 12 * (12 * width**2 + 13 * width) + width * (
        3 * patch**2 + 5 + (96 // patch) ** 2
    )


def read():
    ext = pd.read_csv("results/external.csv").label.to_numpy()
    rows = []
    curves = []
    scores = {}
    hashes = set()
    for w, p, seed in product([192, 276], [16, 8], SEEDS):
        d = json.loads((ROOT / f"w{w}-p{p}-s{seed}.json").read_text())
        assert (d["width"], d["patch"], d["seed"]) == (w, p, seed)
        assert d["params"] == count(w, p)
        hashes.add(d["data_sha256"])
        verify(d, ext)
        h = np.asarray(d["history"])
        assert h.shape == (d["epochs"] // STEP, 5) and np.isfinite(h).all()
        np.testing.assert_array_equal(h[:, 0], np.arange(STEP, d["epochs"] + 1, STEP))
        assert d["updates"] == 4 * d["epochs"] and d["max_epochs"] == EPOCHS
        assert 400 <= d["epochs"] <= EPOCHS and (np.diff(h[:, 4]) > 0).all()
        for i, (e, bce, rank, auc, secs) in enumerate(h):
            best = h[: i + 1, 3].argmax()
            stop = e >= 400 and e - h[best, 0] >= 120
            assert (stop or e == EPOCHS) == (i == len(h) - 1)
            curves.append([w, p, seed, int(e), bce, rank, auc, secs])
        assert d["selected"] == h[best, 0] and abs(h[best, 3] - d["validation"]) < 1e-7
        clean, mark, shade, restored = np.asarray(d["controls"]).reshape(4, 229)
        original = np.asarray(d["scores"][460:918])
        scores[w, p, seed] = original
        row = {
            k: d[k]
            for k in [
                "width",
                "patch",
                "seed",
                "params",
                "epochs",
                "updates",
                "selected",
                "seconds",
                "validation",
                "threshold",
            ]
        }
        row.update(
            tokens=1 + (96 // p) ** 2,
            final_bce=h[-1, 1],
            final_val=h[-1, 3],
            replay_error=np.max(np.abs(original - np.stack([clean, mark], 1).ravel())),
            partial_auc=roc_auc_score(np.arange(458) % 2, original, max_fpr=0.05),
        )
        for name, other in [
            ("original", mark),
            ("shade", shade),
            ("restored", restored),
        ]:
            row[name + "_auc"], row[name + "_win"] = contrast(clean, other)
            row[name + "_shift"] = float(np.abs(other - clean).mean())
        for split in ["test", "external"]:
            row.update({split + "_" + k: v for k, v in d[split].items()})
        rows.append(row)
    assert len(hashes) == 1
    return (
        pd.DataFrame(rows),
        pd.DataFrame(
            curves,
            columns=[
                "width",
                "patch",
                "seed",
                "epoch",
                "bce",
                "ranking_loss",
                "validation",
                "seconds",
            ],
        ),
        scores,
    )


def intervals(scores, reps=5000):
    # For each background i and j compare marked i to clean j.
    # Reweight both axes together to preserve the matched structure.
    test = (
        pd.read_csv("results/field_groups.csv")
        .query("split=='test'")
        .sort_values("index")
    )
    np.testing.assert_array_equal(test["index"], np.arange(229))
    _, ids = np.unique(test.group, return_inverse=True)
    n = ids.max() + 1
    weights = (
        np.random.default_rng(42)
        .multinomial(n, np.full(n, 1 / n), size=reps)[:, ids]
        .astype(float)
    )
    weights /= weights.sum(1, keepdims=True)
    samples = {}
    points = {}
    for w, p in product([192, 276], [16, 8]):
        a = np.array([scores[w, p, s] for s in SEEDS])
        cmp = 0.5 + 0.5 * np.sign(a[:, 1::2, None] - a[:, None, ::2])
        kernel = cmp.mean(0)
        samples[w, p] = ((weights @ kernel) * weights).sum(1)
        points[w, p] = kernel.mean()
    records = []
    for left, right in [
        ((276, 16), (192, 16)),
        ((276, 8), (192, 8)),
        ((192, 8), (192, 16)),
        ((276, 8), (276, 16)),
    ]:
        delta = samples[left] - samples[right]
        records.append(
            [
                *left,
                *right,
                points[left] - points[right],
                *np.quantile(delta, [0.025, 0.975]),
            ]
        )
    return pd.DataFrame(
        records,
        columns=["width", "patch", "base_width", "base_patch", "delta", "lo", "hi"],
    )


def main():
    df, h, scores = read()
    diff = intervals(scores)
    avg = df.groupby(["width", "patch"]).mean(numeric_only=True).drop(columns="seed")
    avg["test_sd"] = df.groupby(["width", "patch"]).test_auc.std()
    avg["pass_both"] = (avg.test_recall >= 0.9) & (avg.test_fpr <= 0.05)
    chosen = avg.validation.idxmax()
    print("Validation choice", chosen)
    print(avg.round(5).T.to_string())
    print(diff.round(5).to_string(index=False))
    print("Max replay error", df.replay_error.max(), "hours", df.seconds.sum() / 3600)
    for suffix, table in [
        ("runs", df),
        ("curves", h),
        ("means", avg.reset_index()),
        ("contrasts", diff),
    ]:
        table.to_csv(f"results/vit_grid_{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
