"""Audit the input transform without distributing the licensed source images."""

import hashlib
from pathlib import Path

import jax
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from benchmark import sample
from field.brightness import control_images
from field.width import normalize, pairs


def audit(x):
    labels = np.arange(len(x)) % 2
    raw = x.mean((1, 2, 3), dtype=np.float64)
    z = np.asarray(normalize(x))
    means = z.mean((1, 2, 3), dtype=np.float64)
    # Finite precision residuals are retained separately from visible differences.
    clean, marked, shade, restored = np.split(control_images(x), 4)
    a, b, c, d = [np.asarray(normalize(v)) for v in (clean, marked, shade, restored)]
    return {
        "images": len(x),
        "raw_auc": roc_auc_score(labels, -raw),
        "max_abs_normalized_mean": np.abs(means).max(),
        "mean_only_auc": roc_auc_score(labels, -means.round(4)),
        "residual_auc": roc_auc_score(labels, -means),
        "shade_mae": np.abs(a - c).mean(),
        "restored_mae": np.abs(b - d).mean(),
        "mark_mae": np.abs(a - b).mean(),
    }


def main():
    f = Path("data/field96.npz")
    src = dict(np.load(f))
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    rows = []
    for k in ["train", "val", "test"]:
        rows.append({"split": k, "sha256": sha, **audit(src[k])})
    batch = jax.jit(pairs)(
        src["train"][::2], sample(2148, 11)[:64] // 2, jax.random.key(77)
    )
    means = np.asarray(batch).mean((1, 2, 3), dtype=np.float64)
    print("Dynamic view check", np.abs(means).max())
    assert np.abs(means).max() < 5e-5
    df = pd.DataFrame(rows)
    assert (df.mean_only_auc == 0.5).all() and (df.mark_mae > df.shade_mae).all()
    df.to_csv("results/vit_grid_data.csv", index=False)
    print(df.drop(columns="sha256").to_string(index=False))


if __name__ == "__main__":
    main()
