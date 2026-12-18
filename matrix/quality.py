"""Measure what frozen features preserve on held-out paired validation designs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from scale.models import ARCHS
from scale.train import SEEDS

from .tasks import METHODS


def groups(field=False):
    g = pd.read_csv("results/field_groups.csv")
    if field:
        val = g.query("split == 'val'").sort_values("index")
        train = g.query("split == 'train'")
    else:
        old = pd.read_csv("results/backgrounds.csv")
        old = old.merge(g[["sha256", "group"]], on="sha256", validate="one_to_one")
        val = old.query("split == 'val'")
        train = old.query("split == 'train'")
    assert len(val) == 230
    return np.where(val.group.isin(train.group), -1, val.group)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cka(a, b):
    def gram(x):
        x = x - x.mean(0)
        return x @ x.T

    u, v = gram(a), gram(b)
    return float((u * v).sum() / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-30))


def crossfit(x, group):
    """Five disjoint group folds. Centering, neighbors and ridge use fit rows only."""
    y = np.arange(len(x)) % 2
    group = np.repeat(group, 2)
    ridge, knn = np.zeros((2, len(y)))
    for fit, hold in GroupKFold(5).split(x, y, group):
        mu = x[fit].mean(0)
        bank, query = unit(x[fit] - mu), unit(x[hold] - mu)
        sim = query @ bank.T
        ids = np.argsort(-sim, axis=1)[:, :10]
        weights = np.exp(np.take_along_axis(sim, ids, axis=1) / 0.07)
        knn[hold] = (weights * y[fit][ids]).sum(1) / weights.sum(1)
        dual = np.linalg.solve(bank @ bank.T + np.eye(len(fit)), 2 * y[fit] - 1)
        ridge[hold] = sim @ dual
    return {
        "ridge_auc": roc_auc_score(y, ridge),
        "knn_auc": roc_auc_score(y, knn),
        "paired_win": float((0.5 + 0.5 * np.sign(ridge[1::2] - ridge[::2])).mean()),
    }


def metrics(z, group):
    if len(z) != 4 * len(group) or not np.isfinite(z).all():
        raise ValueError(
            "Expected clean/marked pairs followed by the same pairs rotated"
        )
    mask = np.repeat(group >= 0, 2)
    x, rot = (a[mask].astype(float) for a in np.split(z, 2))
    clean, mark = unit(x[::2]), unit(x[1::2])
    defect = np.linalg.norm(clean - mark, axis=1)
    turn = np.linalg.norm(clean - unit(rot[::2]), axis=1)
    singular = np.linalg.svd(x - x.mean(0), compute_uv=False)
    energy = singular**2
    p = singular[singular > 0] / max(singular.sum(), 1e-30)
    return dict(
        n_pairs=len(clean),
        n_groups=len(np.unique(group[group >= 0])),
        centered_rank=float(np.exp(-p @ np.log(p))) if len(p) else 0.0,
        participation=float(energy.sum() ** 2 / max(energy @ energy, 1e-30)),
        rotation_cka=cka(x, rot),
        defect_p10=np.quantile(defect, 0.1),
        defect_median=np.median(defect),
        defect_p90=np.quantile(defect, 0.9),
        rotation_p10=np.quantile(turn, 0.1),
        rotation_p90=np.quantile(turn, 0.9),
        rotation_median=np.median(turn),
        defect_gt_rotation=np.mean(defect > turn),
        **crossfit(x, group[group >= 0]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--summarize",
        action="store_true",
        help="Rebuild associations from the saved per-encoder CSV",
    )
    ap.add_argument("--field", action="store_true")
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    tag = "field_matrix" if args.field else "matrix"
    dest = Path("results") / (tag + "_quality")
    folder = Path("data") / (tag + "_features")
    if args.summarize:
        return associations(tag, dest)
    group = groups(args.field)
    rows, hashes = [], set()
    for arch in ARCHS:
        for method in ["random", *METHODS]:
            for seed in SEEDS:
                f = folder / f"{arch}-{method}-{seed}.npz"
                if args.partial and not f.exists():
                    continue
                with np.load(f) as a:
                    hashes.add(str(a["data_hash"]))
                    rows.append(
                        dict(
                            arch=arch,
                            method=method,
                            seed=seed,
                            sha256=str(a["sha"]),
                            data_sha256=str(a["data_hash"]),
                            **metrics(a["z"], group),
                        )
                    )
    if len(hashes) != 1:
        raise ValueError("Expected exactly one input data hash")
    frame = pd.DataFrame(rows)
    print(len(frame), "encoders", hashes)
    if args.partial:
        print(frame.groupby(["arch", "method"]).ridge_auc.mean())
        return
    frame.to_csv(dest.with_suffix(".csv"), index=False)
    associations(tag, dest)


def associations(tag, dest):
    frame = pd.read_csv(dest.with_suffix(".csv"))
    data = pd.read_csv(f"results/{tag}_runs.csv")
    if frame.data_sha256.nunique() != 1 or len(frame) != len(ARCHS) * (
        len(METHODS) + 1
    ) * len(SEEDS):
        raise ValueError("Need a complete bank from one dataset")
    out = {}
    sensitivity = []
    for arch in ARCHS:
        block = frame[(frame.arch == arch) & (frame.method != "random")]
        means = block.groupby("method").mean(numeric_only=True).drop(columns="seed")
        for b in [32, 128, 512]:
            tgt = data.query("arch == @arch and stage == 'matched' and budget == @b")
            y = tgt.groupby("method").test_auc.mean().loc[means.index]
            expected = {(m, s) for m in METHODS for s in SEEDS}
            for f in (block, tgt):
                if len(f) != len(expected) or set(zip(f.method, f.seed)) != expected:
                    raise ValueError("Missing or duplicated method/seed")
            out[f"{arch}_{b}"] = {
                col: float(spearmanr(means[col], y).statistic)
                for col in means
                if means[col].nunique() > 1
            }
            for col, rho in out[f"{arch}_{b}"].items():
                dropped = [
                    float(spearmanr(means[col].drop(m), y.drop(m)).statistic)
                    for m in means.index
                ]
                sensitivity.append(
                    {
                        "arch": arch,
                        "budget": b,
                        "metric": col,
                        "rho": rho,
                        "leave_one_min": min(dropped),
                        "leave_one_max": max(dropped),
                    }
                )
    pd.DataFrame(sensitivity).to_csv(
        dest.with_name(tag + "_sensitivity.csv"), index=False
    )
    dest.with_suffix(".json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
