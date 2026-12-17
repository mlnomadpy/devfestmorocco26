"""Factorial sensitivity test on frozen full classifiers. No fitting."""

import csv
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from PIL import Image

from prepare import D, crack
from scale import models, train

from .source import MANIFEST


def controls():
    val = np.load(D / "bench96.npz")
    z = val["test"][::2]
    with MANIFEST.open() as f:
        normals = [r for r in csv.DictReader(f) if r["role"] == "normal"]
    assert len(normals) == 230
    rng = np.random.default_rng(671)
    group = rng.permutation(len(normals))[: len(z)]

    def read(row):
        p = D / row["asset"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]
        with Image.open(p) as im:
            return np.asarray(
                im.convert("RGB").resize((96, 96), Image.Resampling.LANCZOS)
            )

    tile = np.stack([read(normals[i]) for i in group])
    out = {"real": val["external"]}
    seeds = rng.integers(0, 2**32, len(z))
    for domain, photos in [("pattern", z), ("factory", tile)]:
        out[domain + "_clean"] = photos
        for thin in [False, True]:

            def draw(a, seed, thin=thin):
                g = np.random.default_rng(seed)
                turn = g.integers(4)
                x = crack(Image.fromarray(np.rot90(a, -turn)), g, thin=thin)
                return np.rot90(np.asarray(x), turn)

            out[domain + ("_thin" if thin else "_thick")] = np.stack(
                [draw(a, k) for a, k in zip(photos, seeds)]
            )
    return out, val["labels"]


@jax.jit
def prob(params, x):
    raw, _ = models.predict(
        "resnet18", *params, x.astype(j.float32) / 127.5 - 1, False, False
    )
    return jax.nn.sigmoid(raw)


def run():
    panels, labels = controls()
    rows = []
    for seed in train.SEEDS:
        name = f"resnet18-{seed}-matched-512"
        record = json.loads(Path(f"results/scale/{name}.json").read_text())
        weight = D / "scale" / (name + ".npz")
        assert hashlib.sha256(weight.read_bytes()).hexdigest() == record["sha256"]
        init, stats = models.init("resnet18", seed)
        params = train.restore(
            weight, ((init, models.head("resnet18", False, seed)), stats)
        )
        cut = record["threshold"]
        for arm, x in panels.items():
            padded = np.pad(x, ((0, -len(x) % 32), (0, 0), (0, 0), (0, 0)))
            s = np.concatenate(
                [np.asarray(prob(params, b)) for b in padded.reshape(-1, 32, 96, 96, 3)]
            )[: len(x)]
            if arm == "real":
                print(
                    seed,
                    "max CPU vs T4 discrepancy",
                    abs(s - record["scores"][918:]).max(),
                    flush=True,
                )
            y = (
                labels
                if arm == "real"
                else np.full(len(s), int(not arm.endswith("clean")))
            )
            rows.extend(
                (seed, arm, i, int(a), float(b), cut)
                for i, (a, b) in enumerate(zip(y, s))
            )
            print(seed, arm, (s[y == 1] >= cut).sum(), flush=True)
    with Path("results/field_controls.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seed", "arm", "pair", "label", "score", "threshold"])
        w.writerows(rows)


if __name__ == "__main__":
    run()
