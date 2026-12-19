"""Paired native resolution experiment with fixed grouped splits."""

import hashlib
import io
import zipfile
from pathlib import Path

import jax
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from field.augment import render
from prepare import fetch


def read(raw, digest):
    assert hashlib.sha256(raw).hexdigest() == digest
    return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")


def resize(im):
    return np.asarray(im.resize((192, 192), Image.Resampling.LANCZOS))


def poly():
    crops = []
    sources = pd.read_csv("results/surface_sources.csv")
    assert sources.sha256.nunique() == 32
    for r in sources.itertuples():
        im = read(fetch(r.url, "poly/" + r.asset + ".jpg", r.sha256), r.sha256)
        assert im.size == (1024, 1024)
        crops.extend(
            resize(im.crop((x, y, x + 320, y + 320)))
            for x, y in [
                (0, 0),
                (352, 0),
                (704, 0),
                (352, 352),
                (0, 704),
                (352, 704),
                (704, 704),
            ]
        )
    return np.stack(crops)


def main():
    archive = zipfile.ZipFile("data/z.zip")
    bg = pd.read_csv("results/backgrounds.csv").set_index("sha256")
    groups = pd.read_csv("results/field_groups.csv")
    assert not groups.groupby("group").split.nunique().gt(1).any()
    data = {}
    targets = {}
    for b, k in enumerate(["train", "val", "test"]):
        rows = groups[groups.split == k].sort_values("index")
        x = np.stack(
            [resize(read(archive.read(bg.loc[s, "path"]), s)) for s in rows.sha256]
        )
        if not b:
            data[k] = x
            continue
        y, alpha = jax.jit(
            lambda x, b=b: render(
                x, np.ones(len(x), bool), jax.random.key(9100 + b), scale=2
            )
        )(x)
        data[k] = np.stack([x, y], 1).reshape(-1, 192, 192, 3)
        targets[k] = np.asarray(alpha) >= 0.15
    src = pd.read_csv("results/field_inputs.csv")
    ext = pd.read_csv("results/external.csv")
    normal = src.query("role=='normal'").iloc[:224]
    assert set(normal.sha256).isdisjoint(ext.sha256)
    for k, t in [
        ("normal", normal),
        ("external", ext.rename(columns={"path": "asset"})),
    ]:
        data[k] = np.stack(
            [
                resize(read((Path("data") / r.asset).read_bytes(), r.sha256))
                for r in t.itertuples()
            ]
        )
    data["labels"] = ext.label.to_numpy()
    data["poly"] = poly()
    masks = []
    for f in ext[ext.label == 1].path:
        row = src.set_index("image").loc[f]
        im = read((Path("data") / row.asset).read_bytes(), row.sha256)
        masks.append(
            np.asarray(im.convert("L").resize((192, 192), Image.Resampling.BOX)) > 0
        )
    targets["industrial"] = np.stack(masks)
    np.savez_compressed("data/surface_masks.npz", **targets)
    np.savez_compressed("data/surface.npz", **data)
    print({k: v.shape for k, v in data.items()})


if __name__ == "__main__":
    main()
