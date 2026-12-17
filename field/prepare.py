"""Construct a grouped benchmark, retaining the published files unchanged."""

import csv

import jax
import numpy as np
from PIL import Image
from scipy.fft import dctn

from .augment import render


def signatures(images):
    gray = np.stack(
        [
            np.asarray(Image.fromarray(im).convert("L").resize((32, 32)), float)
            for im in images
        ]
    )
    hashes = []
    for k in range(4):
        for flip in (False, True):
            a = np.rot90(gray, k, (1, 2))
            c = dctn(a[:, :, ::-1] if flip else a, axes=(1, 2), norm="ortho")[
                :, :8, :8
            ].reshape(len(a), 64)[:, 1:]
            hashes.append(
                np.packbits(c > np.median(c, axis=1, keepdims=True), axis=1)
                .view(np.uint64)
                .ravel()
            )
    return np.stack(hashes, axis=1)


def groups(images):
    hashes = signatures(images)
    parent = np.arange(len(images))
    for i in range(1, len(images)):
        # Match every orientation against every other, then take connected components.
        dist = np.bitwise_count(hashes[:i, :, None] ^ hashes[i, None, :]).min(
            axis=(1, 2)
        )
        for j in np.flatnonzero(dist <= 6):
            parent[parent == parent[i]] = parent[j]
    return parent


def partition(ids, seed=607):
    groups, counts = np.unique(ids, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    order = order[np.argsort(-counts[order], kind="stable")]
    left = np.array([1074, 230, 229])
    split = np.empty(len(ids), dtype=int)
    for i in order:
        prob = np.where(left >= counts[i], left, 0)
        if not prob.sum():
            raise ValueError("Cannot fit an entire group")
        b = rng.choice(3, p=prob / prob.sum())
        split[ids == groups[i]] = b
        left[b] -= counts[i]
    assert not left.any()
    return split


def main():
    src = np.load("data/bench96.npz")
    keys = ["train", "val", "test"]
    with open("results/backgrounds.csv") as f:
        original = list(csv.DictReader(f))
    records = [r for k in keys for r in original if r["split"] == k]
    clean = np.concatenate([src[k][::2] for k in keys])
    g = groups(clean)
    split = partition(g)
    with open("results/field_groups.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["sha256", "old_split", "group", "split", "index"])
        for b, k in enumerate(keys):
            for j, i in enumerate(np.flatnonzero(split == b)):
                w.writerow([records[i]["sha256"], records[i]["split"], g[i], k, j])
    arrays = {}
    fn = jax.jit(render)
    for b, k in enumerate(keys):
        x = clean[split == b]
        key = jax.random.key(655 + b)
        chunks = []
        for i in range(0, len(x), 32):
            block = x[i : i + 32]
            y, alpha = fn(block, np.ones(len(block), bool), jax.random.fold_in(key, i))
            assert np.all(np.asarray(alpha).sum((1, 2)) > 0)
            chunks.append(np.asarray(y))
        y = np.concatenate(chunks)
        assert (x != y).any((1, 2, 3)).all()
        arrays[k] = np.stack([x, y], axis=1).reshape(-1, 96, 96, 3)
    np.savez(
        "data/field96.npz", **arrays, external=src["external"], labels=src["labels"]
    )
    print(len(set(g)), "groups")


if __name__ == "__main__":
    main()
