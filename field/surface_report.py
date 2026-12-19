"""Replay published scores and compare all maps at a shared 24 by 24 resolution."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.model_selection import StratifiedKFold

from field.patch_report import spatial
from field.surface import ROOT, configs, schedule
from field.workshop import cutoff
from matrix.analyze import verify
from scale import models, train


def crossfit(y, s):
    # Each held-out prediction uses a cutoff estimated on the other two folds.
    outcomes = []
    for rep in range(30):
        pred = np.zeros(len(y), bool)
        for a, b in StratifiedKFold(3, shuffle=True, random_state=rep).split(s, y):
            pred[b] = s[b] >= cutoff(y[a], s[a])
        outcomes.append((pred[y == 1].mean(), pred[y == 0].mean()))
    return np.mean(outcomes, axis=0)


def evaluate(masks=False):
    ext = pd.read_csv("results/external.csv").label.to_numpy()
    if masks:
        targets = np.load("data/surface_masks.npz")
    else:
        audit = pd.read_csv("results/surface_spatial.csv")
    rows = []
    loc = []
    hashes = set()
    for arch in models.ARCHS:
        for arm, (side, stride) in configs(arch).items():
            for seed in train.SEEDS:
                f = ROOT / f"{arch}-{arm}-{seed}.json"
                d = json.loads(f.read_text())
                hashes.add(d["dataset"])
                assert (arch, arm, seed, side, stride) == tuple(
                    d[k] for k in ("arch", "arm", "seed", "side", "stride")
                )
                assert schedule(arch, arm) == (d["steps"], d["lr"], d["warmup"])
                verify(d, ext)
                assert [(a, b) for a, b, *_ in d["history"]] == [
                    (a, b * d["steps"] // 10) for a in (0, 1) for b in range(1, 11)
                ]
                peak = max(d["history"][10:], key=lambda h: h[4])
                assert peak[1] == d["selected"] and np.isclose(peak[4], d["validation"])
                npz = f.with_suffix(".npz")
                assert hashlib.sha256(npz.read_bytes()).hexdigest() == d["logit_hash"]
                z = np.load(npz)["logits"]
                grid = side // stride
                assert z.shape == (968, grid, grid) and np.isfinite(z).all()
                logits = (
                    logsumexp(4 * z.astype(float), axis=(1, 2)) - np.log(grid**2)
                ) / 4
                np.testing.assert_allclose(expit(logits), d["scores"], atol=2e-6)
                row = {
                    k: d[k]
                    for k in (
                        "arch",
                        "arm",
                        "seed",
                        "validation",
                        "threshold",
                        "selected",
                        "seconds",
                        "steps",
                    )
                }
                row["skipped"] = len(d["skipped"])
                row["cal_recall"], row["cal_fpr"] = crossfit(
                    ext, np.array(d["scores"][918:])
                )
                for split, ids in [
                    ("test", np.arange(461, 918, 2)),
                    ("external", 918 + np.flatnonzero(ext)),
                ]:
                    row.update({split + "_" + k: v for k, v in d[split].items()})
                    if masks:
                        y = (
                            targets["test" if split == "test" else "industrial"]
                            .reshape(-1, 24, 8, 24, 8)
                            .max((2, 4))
                        )
                        a = z[ids].repeat(24 // grid, 1).repeat(24 // grid, 2)
                        hits, ap = spatial(a, y)
                        loc.extend(
                            [arch, arm, seed, split, i, h, v]
                            for i, (h, v) in enumerate(zip(hits, ap))
                        )
                    else:
                        part = audit.query(
                            "arch==@arch and arm==@arm and seed==@seed and split==@split"
                        )
                        np.testing.assert_array_equal(part.piece, np.arange(len(ids)))
                        hits, ap = part.hit, part.ap
                    row[split + "_hit"] = hits.mean()
                    row[split + "_map"] = ap.mean()
                rows.append(row)
    assert len(hashes) == 1
    if masks:
        pd.DataFrame(
            loc, columns=["arch", "arm", "seed", "split", "piece", "hit", "ap"]
        ).to_csv("results/surface_spatial.csv", index=False)
    return pd.DataFrame(rows)


def contrasts():
    groups = (
        pd.read_csv("results/field_groups.csv")
        .query("split=='test'")
        .sort_values("index")
        .group
    )
    idx = np.unique(groups, return_inverse=True)[1]
    n = idx.max() + 1
    w = (
        np.random.default_rng(42)
        .multinomial(n, np.ones(n) / n, 5000)[:, idx]
        .astype(float)
    )
    w /= w.sum(1, keepdims=True)
    rows = []
    for arch in models.ARCHS:
        effects = {}
        for arm in configs(arch):
            s = np.stack(
                [
                    json.loads((ROOT / f"{arch}-{arm}-{seed}.json").read_text())[
                        "scores"
                    ][460:918]
                    for seed in train.SEEDS
                ]
            )
            pair = (0.5 + 0.5 * np.sign(s[:, 1::2, None] - s[:, None, ::2])).mean(0)
            effects[arm] = (pair.mean(), ((w @ pair) * w).sum(1))
        for a, b in [
            ("textures", "tiles"),
            ("normal", "textures"),
            ("normal", "tiles"),
            ("fine", "normal"),
            ("native", "normal"),
            ("native", "fine"),
            ("slow", "short"),
            ("normal", "slow"),
        ]:
            if a in effects and b in effects:
                rows.append(
                    [
                        arch,
                        a,
                        b,
                        effects[a][0] - effects[b][0],
                        *np.quantile(effects[a][1] - effects[b][1], [0.025, 0.975]),
                    ]
                )
    pd.DataFrame(
        rows, columns=["arch", "arm", "reference", "delta", "lo", "hi"]
    ).to_csv("results/surface_contrasts.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", action="store_true")
    df = evaluate(ap.parse_args().masks)
    df.to_csv("results/surface_runs.csv", index=False)
    means = df.drop(columns="seed").groupby(["arch", "arm"]).mean()
    means.to_csv("results/surface_means.csv")
    contrasts()
    print(means.round(4).to_string())
