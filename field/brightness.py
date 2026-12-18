"""Compare a drawn mark with a global intensity change at the same mean brightness."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scale import models, train


def match_mean(images, reference):
    """Move each RGB image toward black or white to reach a target scalar mean."""
    x = images.astype(np.float32)
    old = x.mean((1, 2, 3), keepdims=True, dtype=np.float64)
    goal = reference.mean((1, 2, 3), keepdims=True, dtype=np.float64)
    endpoint = np.where(goal < old, 0.0, 255.0)
    w = np.divide(
        goal - old, endpoint - old, out=np.zeros_like(goal), where=endpoint != old
    )
    y = (x * (1 - w) + endpoint * w).astype(np.float32)
    np.testing.assert_allclose(
        y.mean((1, 2, 3), dtype=np.float64), goal.ravel(), atol=0.0001
    )
    return y


def control_images(images):
    clean, mark = images[::2], images[1::2]
    return np.concatenate(
        [clean, mark, match_mean(clean, mark), match_mean(mark, clean)]
    ).astype(np.float32)


def contrast(negative, positive):
    scores = np.r_[negative, positive]
    labels = np.repeat([0, 1], len(negative))
    return float(roc_auc_score(labels, scores)), float(
        0.5 + 0.5 * np.sign(positive - negative).mean()
    )


def darkness():
    """A scalar baseline that reads only whole-image darkness."""
    out = []
    for src in ["bench96", "field96"]:
        with np.load(f"data/{src}.npz") as d:
            for split in ["val", "test"]:
                levels = -d[split].mean((1, 2, 3))
                auc, win = contrast(levels[::2], levels[1::2])
                out.append([src, split, len(levels) // 2, auc, win])
    pd.DataFrame(
        out, columns=["dataset", "split", "pairs", "auc", "paired_win"]
    ).to_csv("results/darkness.csv", index=False)


def measure():
    src = Path("data/field96.npz")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    images = control_images(np.load(src)["test"])
    root = Path("results/paired_field")
    out = Path("results/brightness")
    out.mkdir(exist_ok=True)
    for arch in models.ARCHS:
        evaluate = train.build(arch, False)[2]
        for seed in train.SEEDS:
            enc, stats = models.init(arch, seed)
            template = ((enc, models.head(arch, False, seed)), stats)
            for b in train.BUDGETS:
                for arm in ["fixed_label", "alternating"]:
                    name = f"{arch}-{seed}-scratch-{b}"
                    path = Path("data/paired_field") / arm / (name + ".npz")
                    meta = json.loads((root / arm / (name + ".json")).read_text())
                    assert meta["data_sha256"] == sha
                    assert (
                        meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
                    )
                    params, state = train.restore(path, template)
                    scores = evaluate(params, state, images)
                    assert np.isfinite(scores).all()
                    raw = np.array(meta["scores"][460:918])
                    err = float(
                        np.max(abs(scores[:458].reshape(2, -1).T.ravel() - raw))
                    )
                    record = {
                        "arch": arch,
                        "seed": seed,
                        "budget": b,
                        "arm": arm,
                        "sha256": meta["sha256"],
                        "replay_max_error": err,
                        "scores": scores.tolist(),
                    }
                    (out / f"{arm}-{name}.json").write_text(
                        json.dumps(record, allow_nan=False)
                    )
                    print(arm, name, err, flush=True)


def report():
    rows = []
    for f in sorted(Path("results/brightness").glob("*.json")):
        record = json.loads(f.read_text())
        clean, mark, shade, restored = np.asarray(record.pop("scores")).reshape(4, 229)
        a, s, b, arm = [record[k] for k in ("arch", "seed", "budget", "arm")]
        meta = json.loads(
            (
                Path("results/paired_field") / arm / f"{a}-{s}-scratch-{b}.json"
            ).read_text()
        )
        assert record["sha256"] == meta["sha256"]
        original = np.array(meta["scores"][460:918])
        assert np.isclose(
            record["replay_max_error"],
            np.max(abs(np.stack([clean, mark], axis=1).ravel() - original)),
        )
        for k, x in [("original", mark), ("shade_only", shade), ("restored", restored)]:
            auc, win = contrast(clean, x)
            rows.append({**record, "condition": k, "auc": auc, "paired_win": win})
    df = pd.DataFrame(rows)
    assert (
        len(df) == 108
        and not df.duplicated(["arch", "seed", "arm", "budget", "condition"]).any()
    )
    df.to_csv("results/brightness.csv", index=False)
    print(
        df.query("budget==512")
        .groupby(["arch", "arm", "condition"])[["auc", "paired_win"]]
        .mean()
    )
    print("Worst replay discrepancy", df.replay_max_error.max())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--darkness-only", action="store_true")
    args = ap.parse_args()
    if args.darkness_only:
        darkness()
        raise SystemExit(0)
    if not args.summarize:
        measure()
    report()
