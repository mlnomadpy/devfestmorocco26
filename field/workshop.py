"""Calibrate on a labeled workshop batch, then audit a separate random batch."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.stats import beta
from sklearn.metrics import roc_auc_score, roc_curve

from field import capture, patch, surface


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_model(weights, record):
    arch, side, stride = record["arch"], record["side"], record["stride"]
    init = patch.init(arch, record["seed"], side=side, stride=stride)
    leaves, tree = jax.tree.flatten(init)
    with np.load(weights, allow_pickle=False) as data:
        arrays = [data[f"arr_{i}"] for i in range(len(leaves))]
        if len(arrays) != len(data.files) or any(
            v.shape != ref.shape or not np.isfinite(v).all()
            for v, ref in zip(arrays, leaves)
        ):
            raise ValueError("Invalid checkpoint")
    chosen = tree.unflatten(arrays)
    predict = patch.build(arch, side=side, stride=stride)[2]

    def run(x):
        if side == 96:
            x = patch.half(x.astype(np.float32))
        return patch.evaluate(chosen, predict, x)[0]

    return run


def cutoff(y, s):
    if len(np.unique(y)) != 2:
        raise ValueError("Calibration needs confirmed examples from both classes")
    f, _, t = roc_curve(y, s, drop_intermediate=False)
    threshold = t[f <= 0.05][-1]
    return float(threshold) if np.isfinite(threshold) else 2.0


def interval(k, n):
    return [
        float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
    ]


def metrics(y, s, t):
    if set(y) != {0, 1}:
        raise ValueError("Both classes are needed for the audit")
    out = {"auc": float(roc_auc_score(y, s))}
    for key, c in [("recall", 1), ("false_alarm_rate", 0)]:
        n = int((y == c).sum())
        k = int(((y == c) & (s >= t)).sum())
        out[key] = {"count": k, "n": n, "rate": k / n, "interval95": interval(k, n)}
    return out


def photos(rows, folder):
    images = []
    hashes = set()
    for row in rows.itertuples():
        for name in [row.left_image, row.right_image]:
            with Image.open(folder / name) as im:
                a = np.asarray(
                    ImageOps.exif_transpose(im)
                    .convert("RGB")
                    .resize((192, 192), Image.Resampling.LANCZOS)
                )
            h = hashlib.sha256(a.tobytes()).hexdigest()
            if h in hashes:
                raise ValueError("Repeated photo content")
            hashes.add(h)
            images.append(a)
    return np.stack(images), hashes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calibrate", "audit"])
    ap.add_argument("manifest", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("lock", type=Path)
    args = ap.parse_args()
    df = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    capture.validate(df)
    if (df.apply(lambda c: c.str.strip()) == "").any().any():
        raise ValueError("Empty field")
    recpath = surface.ROOT / (args.weights.stem + ".json")
    rec = json.loads(recpath.read_text())
    key = digest(args.weights)
    isval = args.mode == "calibrate"
    part = df[df.split == ("val" if isval else "test")]
    if part.empty:
        raise ValueError("Missing requested split")
    if not isval and part.sampling.ne("random").any():
        raise ValueError("Use random test pieces")
    images, hashes = photos(part, args.manifest.parent)
    fields = ["piece_id", "batch", "design"]
    if not isval:
        locked = json.loads(args.lock.read_text())
        if locked["weights"] != key or locked["record"] != digest(recpath):
            raise ValueError("Model changed")
        if hashes.intersection(locked["photos"]) or any(
            set(part[k]).intersection(locked[k]) for k in fields
        ):
            raise ValueError("Overlap with calibration")
    run = load_model(args.weights, rec)
    # The two lights are repeated observations of one physical piece.
    s = run(images).reshape(-1, 2).max(1)
    valid = part.decision.to_numpy() != "uncertain"
    y = (part.decision.to_numpy()[valid] == "crack").astype(int)
    if isval:
        th = cutoff(y, s[valid])
        locked = dict(
            weights=key,
            record=digest(recpath),
            photos=sorted(hashes),
            threshold=th,
            **{k: sorted(set(part[k])) for k in fields},
        )
        with args.lock.open("x") as f:
            json.dump(locked, f, indent=2)
    else:
        th = locked["threshold"]
    report = dict(
        mode=args.mode,
        review_seconds=float(part.review_seconds.astype(float).sum()),
        pieces=len(part),
        uncertain=int((~valid).sum()),
        threshold=th,
        **metrics(y, s[valid], th),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
