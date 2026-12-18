"""Prepare a non-tile pretraining bank and audit-only 12 x 12 localization targets."""

import argparse
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

FLOWERS = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
DIGEST = "4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c"


def flower_bank(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected flower archive")
    bank = {}
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            if item.isfile() and item.name.lower().endswith(".jpg"):
                with Image.open(io.BytesIO(archive.extractfile(item).read())) as im:
                    bank[item.name] = np.asarray(
                        ImageOps.fit(
                            im.convert("RGB"), (96, 96), method=Image.Resampling.LANCZOS
                        )
                    )
    assert len(bank) == 3670
    x = np.stack([bank[k] for k in sorted(bank)])
    np.save("data/flowers96.npy", x)
    print(len(bank), hashlib.sha256(x.tobytes()).hexdigest())


def material_bank():
    manifest = pd.read_csv("results/field_inputs.csv")
    ext = pd.read_csv("results/external.csv")
    normal = manifest.query("role=='normal'")
    assert len(normal) == 230 and set(normal.sha256).isdisjoint(ext.sha256)
    bank = []
    for row in normal.itertuples():
        p = Path("data") / row.asset
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row.sha256
        with Image.open(p) as im:
            bank.append(
                np.asarray(im.convert("RGB").resize((96, 96), Image.Resampling.LANCZOS))
            )
    x = np.stack(bank)
    np.save("data/material96.npy", x)
    print(len(x), hashlib.sha256(x.tobytes()).hexdigest())


def targets():
    import jax

    from field.augment import render

    data = np.load("data/field96.npz")
    draw = jax.jit(render)
    masks = []
    for number, k in [(1, "val"), (2, "test")]:
        x = data[k][::2]
        key = jax.random.key(655 + number)
        chunks = []
        for i in range(0, len(x), 32):
            b = x[i : i + 32]
            y, alpha = draw(b, np.ones(len(b), bool), jax.random.fold_in(key, i))
            np.testing.assert_array_equal(y, data[k][1::2][i : i + len(b)])
            chunks.append(np.asarray(alpha))
        masks.append(
            np.concatenate(chunks).reshape(-1, 12, 8, 12, 8).max((2, 4)) >= 0.15
        )
    lookup = pd.read_csv("results/field_inputs.csv").set_index("image")
    ext = pd.read_csv("results/external.csv")
    industrial = []
    for f in ext.loc[ext.label == 1, "path"]:
        row = lookup.loc[f]
        path = Path("data") / row.asset
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256
        with Image.open(path) as im:
            industrial.append(
                np.asarray(im.convert("L").resize((12, 12), Image.Resampling.BOX)) > 0
            )
    for a in [*masks, np.array(industrial)]:
        print(a.shape, a.mean(), a.sum((1, 2)).min())
        assert a.any((1, 2)).all()
    np.savez_compressed(
        "data/local_targets.npz", val=masks[0], test=masks[1], industrial=industrial
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowers", type=Path)
    args = ap.parse_args()
    if args.flowers:
        flower_bank(args.flowers)
    else:
        material_bank()
        targets()
