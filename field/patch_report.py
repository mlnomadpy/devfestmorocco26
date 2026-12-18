"""Verify saved patch maps. Reconstruct the spatial audit using --masks."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.metrics import average_precision_score, roc_auc_score

from field.paired_report import paired_interval
from field.patch import ARMS, EXTRA, INTERVAL, PRETRAIN, ROOT, UPDATES
from matrix.analyze import verify
from scale.models import ARCHS
from scale.train import SEEDS
from v2.adapt import score


def map_scores(z):
    flat = z.astype(float).reshape(len(z), 144)
    cell = (z[:, :-1, :-1] + z[:, 1:, :-1] + z[:, :-1, 1:] + z[:, 1:, 1:]) / 4
    return {
        "smooth": expit((logsumexp(4 * flat, axis=1) - np.log(144)) / 4),
        "max": expit(flat.max(1)),
        "top8": expit(np.sort(flat, axis=1)[:, -8:].mean(1)),
        "square": expit(cell.max((1, 2))),
    }


def hit_rate(z, y):
    assert z.shape == y.shape and y.any((1, 2)).all()
    peak = z == z.max((1, 2), keepdims=True)
    return (peak * y).sum((1, 2)) / peak.sum((1, 2))


def spatial(z, y):
    hits = hit_rate(z, y)
    ap = np.array([average_precision_score(a.ravel(), b.ravel()) for a, b in zip(y, z)])
    return hits, ap


def evaluate(masks=False):
    ext = pd.read_csv("results/external.csv").label.to_numpy()
    if masks:
        targets = np.load("data/local_targets.npz")
    else:
        published = pd.read_csv("results/patch_spatial.csv")
    rows, spatial_rows, pool_rows = [], [], []
    domains = {"test": np.arange(461, 918, 2), "industrial": 918 + np.flatnonzero(ext)}
    hashes = set()
    for arch in ARCHS:
        for arm in (*ARMS, *EXTRA):
            for seed in SEEDS:
                key = f"{arch}-{arm}-{seed}"
                record = json.loads((ROOT / (key + ".json")).read_text())
                assert (record["arch"], record["arm"], record["seed"]) == (
                    arch,
                    arm,
                    seed,
                )
                hashes.add(tuple(record["hashes"]))
                verify(record, ext)
                stages = ([arm] if arm in PRETRAIN else []) + ["adapt"]
                history = record["history"]
                assert [(r[0], r[1]) for r in history] == [
                    (s, i)
                    for s in stages
                    for i in range(INTERVAL, UPDATES + 1, INTERVAL)
                ]
                assert record["updates"] == UPDATES * len(stages)
                best = max([r for r in history if r[0] == "adapt"], key=lambda r: r[4])
                assert best[1] == record["selected"] and np.isclose(
                    best[4], record["validation"]
                )
                file = ROOT / (key + ".npz")
                assert (
                    hashlib.sha256(file.read_bytes()).hexdigest()
                    == record["logit_hash"]
                )
                z = np.load(file)["logits"]
                assert z.shape == (968, 12, 12) and np.isfinite(z).all()
                pools = map_scores(z)
                np.testing.assert_allclose(record["scores"], pools["smooth"], atol=2e-6)
                for method, values in pools.items():
                    d = record if method == "smooth" else score(values, ext)
                    pool_rows.append(
                        [
                            arch,
                            arm,
                            seed,
                            method,
                            d["validation"],
                            d["test"]["auc"],
                            d["test"]["recall"],
                            d["test"]["fpr"],
                            d["external"]["auc"],
                        ]
                    )
                row = {
                    k: record[k]
                    for k in [
                        "arch",
                        "arm",
                        "seed",
                        "selected",
                        "seconds",
                        "updates",
                        "threshold",
                        "validation",
                    ]
                }
                for split in ["test", "external"]:
                    row.update({split + "_" + k: v for k, v in record[split].items()})
                s = np.array(record["scores"][460:918])
                row["partial_auc"] = roc_auc_score(np.arange(458) % 2, s, max_fpr=0.05)
                for domain, ids in domains.items():
                    if masks:
                        y = targets[domain]
                        hits, ap = spatial(z[ids], y)
                        center = y[:, 5:7, 5:7].mean((1, 2))
                        clean = (
                            hit_rate(z[ids - 1], y)
                            if domain == "test"
                            else np.full(len(y), np.nan)
                        )
                        for i, (h, v, area) in enumerate(zip(hits, ap, y.mean((1, 2)))):
                            spatial_rows.append(
                                [
                                    arch,
                                    arm,
                                    seed,
                                    domain,
                                    i,
                                    h,
                                    v,
                                    area,
                                    center[i],
                                    clean[i],
                                ]
                            )
                    else:
                        part = published.query(
                            "arch==@arch and arm==@arm and seed==@seed and domain==@domain"
                        )
                        np.testing.assert_array_equal(part.piece, np.arange(len(ids)))
                        hits, ap = part.hit, part.ap
                        center, clean = part.center, part.clean
                    row[domain + "_center"] = center.mean()
                    if domain == "test":
                        row["clean_hit"] = clean.mean()
                    row[domain + "_hit"] = hits.mean()
                    row[domain + "_map"] = ap.mean()
                rows.append(row)
    assert len(hashes) == 2 and len({a for a, b in hashes}) == 1
    if masks:
        published = pd.DataFrame(
            spatial_rows,
            columns=[
                "arch",
                "arm",
                "seed",
                "domain",
                "piece",
                "hit",
                "ap",
                "area",
                "center",
                "clean",
            ],
        )
        published.to_csv("results/patch_spatial.csv", index=False)
    pools = pd.DataFrame(
        pool_rows,
        columns=[
            "arch",
            "arm",
            "seed",
            "pool",
            "validation",
            "test_auc",
            "recall",
            "fpr",
            "external_auc",
        ],
    )
    df = pd.DataFrame(rows)
    means = df.groupby(["arch", "arm"]).mean(numeric_only=True).drop(columns="seed")
    means["test_sd"] = df.groupby(["arch", "arm"]).test_auc.std()
    means["pass_both"] = (means.test_recall >= 0.9) & (means.test_fpr <= 0.05)
    return df, means, published, pools


def differences(spatial_results):
    groups = (
        pd.read_csv("results/field_groups.csv")
        .query("split=='test'")
        .sort_values("index")
        .group.to_numpy()
    )
    rows = []
    for arch in ARCHS:
        for domain, ids in [("test", groups), ("industrial", np.arange(17))]:
            block = spatial_results.query("arch==@arch and domain==@domain")
            for left, right in [
                ("local", "image"),
                ("tiles", "local"),
                ("repeat", "local"),
                ("tiles", "repeat"),
                ("mixed", "tiles"),
                ("material", "tiles"),
            ]:
                for key in ("hit", "ap"):
                    a, b = [
                        block[block.arm == arm]
                        .pivot(index="seed", columns="piece", values=key)
                        .to_numpy()
                        for arm in (left, right)
                    ]
                    rows.append(
                        [arch, domain, left, right, key, *paired_interval(a - b, ids)]
                    )
    return pd.DataFrame(
        rows,
        columns=["arch", "domain", "arm", "baseline", "metric", "delta", "lo", "hi"],
    )


def auc_intervals():
    # Resample the same designs on both sides of the AUROC pair comparison.
    g = (
        pd.read_csv("results/field_groups.csv")
        .query("split=='test'")
        .sort_values("index")
    )
    ids = np.unique(g.group, return_inverse=True)[1]
    n = ids.max() + 1
    rng = np.random.default_rng(42)
    w = rng.multinomial(n, np.full(n, 1 / n), size=5000)[:, ids].astype(float)
    w /= w.sum(1, keepdims=True)
    rows = []
    for arch in ARCHS:
        point, rep = {}, {}
        for arm in (*ARMS, *EXTRA):
            values = np.array(
                [
                    json.loads((ROOT / f"{arch}-{arm}-{s}.json").read_text())["scores"][
                        460:918
                    ]
                    for s in SEEDS
                ]
            )
            pairs = (
                0.5 + 0.5 * np.sign(values[:, 1::2, None] - values[:, None, ::2])
            ).mean(0)
            point[arm] = pairs.mean()
            rep[arm] = ((w @ pairs) * w).sum(1)
        for a, b in [
            ("local", "image"),
            ("tiles", "local"),
            ("repeat", "local"),
            ("tiles", "repeat"),
            ("mixed", "tiles"),
            ("material", "tiles"),
            ("material", "mixed"),
        ]:
            rows.append(
                [
                    arch,
                    a,
                    b,
                    point[a] - point[b],
                    *np.quantile(rep[a] - rep[b], [0.025, 0.975]),
                ]
            )
    return pd.DataFrame(rows, columns=["arch", "arm", "baseline", "delta", "lo", "hi"])


def followups(loc):
    """Post-hoc ensemble and detection by annotated area on the simulated test."""
    ensembles, strata = [], []
    ext = pd.read_csv("results/external.csv").label.to_numpy()
    for arch in ARCHS:
        for arm in (*ARMS, *EXTRA):
            scores = []
            for seed in SEEDS:
                record = json.loads((ROOT / f"{arch}-{arm}-{seed}.json").read_text())
                scores.append(record["scores"])
                hit = np.asarray(record["scores"][461:918:2]) >= record["threshold"]
                table = loc.query(
                    "arch==@arch and arm==@arm and seed==@seed and domain=='test'"
                )
                cells = np.rint(table.area.to_numpy() * 144)
                for label, idx in [("up_to_15", cells <= 15), ("over_15", cells > 15)]:
                    strata.append(
                        [
                            arch,
                            arm,
                            seed,
                            label,
                            idx.sum(),
                            hit[idx].mean(),
                            table.hit.to_numpy()[idx].mean(),
                        ]
                    )
            d = score(np.mean(scores, axis=0), ext)
            row = {
                "arch": arch,
                "arm": arm,
                "validation": d["validation"],
                "threshold": d["threshold"],
            }
            for split in ("test", "external"):
                row.update({split + "_" + k: v for k, v in d[split].items()})
            ensembles.append(row)
    pd.DataFrame(ensembles).to_csv("results/patch_ensemble.csv", index=False)
    pd.DataFrame(
        strata, columns=["arch", "arm", "seed", "cells", "n", "recall", "hit"]
    ).to_csv("results/patch_area.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks", action="store_true")
    df, means, loc, pools = evaluate(parser.parse_args().masks)
    followups(loc)
    diff = differences(loc)
    auc_intervals().to_csv("results/patch_auc.csv", index=False)
    for name, t in [
        ("runs", df),
        ("means", means.reset_index()),
        ("contrasts", diff),
        ("pooling", pools),
    ]:
        t.to_csv("results/patch_" + name + ".csv", index=False)
    print(means.T.round(4).to_string())
    print(diff.query("domain=='test'").round(4).to_string(index=False))
    print("Hours", df.seconds.sum() / 3600)
    print("Covered fractions", loc.groupby("domain").area.mean())
    p = pools.groupby(["arch", "arm", "pool"]).mean(numeric_only=True)
    print(p.loc[p.groupby(level=[0, 1]).validation.idxmax()].round(4).to_string())


if __name__ == "__main__":
    main()
