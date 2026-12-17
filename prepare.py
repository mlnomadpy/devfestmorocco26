"""Fetch public sources, record hashes, and generate a reproducible proxy task."""

import csv
import hashlib
import io
import json
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn

D = Path("data")
Z = "https://www.kaggle.com/api/v1/datasets/download/anassiguedmi/moroccan-zellige"
M = "https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve/main/"


def fetch(url, name, sha=None):
    f = D / name
    f.parent.mkdir(exist_ok=True, parents=True)
    if not f.exists():
        tmp = f.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", url, "-o", str(tmp)], check=True
        )
        tmp.replace(f)
    raw = f.read_bytes()
    if sha and hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Unexpected version of {name}. Check upstream changes.")
    return raw


def external(size=32):
    meta = json.loads(
        fetch(
            M + "samples.json",
            "samples.json",
            "dbbbb94cee2ddec28c1eef318733d07df4d59b9cc066e62e6aeef386c1db281d",
        )
    )
    rows = [
        s
        for s in meta["samples"]
        if s["category"]["label"] == "tile"
        and s["split"] == "test"
        and s["defect"]["label"] in ("crack", "good")
    ]

    with open("results/external.csv") as f:
        expected = {r["path"]: r["sha256"] for r in csv.DictReader(f)}

    def read(s):
        key = s["filepath"]
        raw = fetch(M + key, key, expected[key])
        x = np.array(
            Image.open(io.BytesIO(raw))
            .convert("RGB")
            .resize((size, size), Image.Resampling.LANCZOS)
        )
        return (
            key,
            hashlib.sha256(raw).hexdigest(),
            int(s["defect"]["label"] == "crack"),
            x,
        )

    with ThreadPoolExecutor(5) as pool:
        records = list(pool.map(read, rows))
    with open("results/external.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["path", "sha256", "label"])
        w.writerows(r[:3] for r in records)
    return np.stack([r[3] for r in records]), np.array([r[2] for r in records])


def crack(im, rng, *, thin=False):
    # A kinked dark stroke on a 96px canvas, with an occasional side branch.
    out = im.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    points = [(int(rng.integers(25, 71)), int(rng.integers(0, 24)))]
    for _ in range(12):
        x, y = points[-1]
        points.append((x + int(rng.integers(-7, 8)), y + int(rng.integers(4, 9))))
    ink = (12, 10, 8, int(rng.integers(145, 245)))
    width = int(rng.integers(2, 5))
    draw.line(points, ink, 1 if thin else width)
    if rng.random() < 0.6:
        x, y = points[5]
        draw.line([(x, y), (x + 9, y + 4), (x + 14, y + 15), (x + 25, y + 18)], ink, 1 if thin else 2)
    return out


def prepare(size=32):
    raw = fetch(
        Z, "z.zip", "73ecb2235d12accde618a00f4055ae0043b520b9734dba717ffe31be67df84cd"
    )
    z = zipfile.ZipFile(io.BytesIO(raw))
    rng = np.random.default_rng(2026)
    kept = []
    records = []
    imgs = []
    for key in sorted(z.namelist()):
        buf = z.read(key)
        im = (
            ImageOps.exif_transpose(Image.open(io.BytesIO(buf)))
            .convert("RGB")
            .resize((96, 96))
        )
        a = np.asarray(im.convert("L").resize((32, 32)), float)
        b = dctn(a, norm="ortho")[:8, :8].flatten()[1:]
        h = int.from_bytes(np.packbits(b > np.median(b)), "big")
        if any((h - j).bit_count() <= 6 for j in kept):
            continue
        kept.append(h)
        imgs.append(im)
        records.append([key, hashlib.sha256(buf).hexdigest(), hex(h)])
    # Assign exactly 70/15/15 up to rounding.
    splits = np.array(["train", "val", "test"])[
        np.digitize(rng.permutation(len(imgs)) / len(imgs), [0.70, 0.85])
    ]
    arrays = {}
    with open("results/backgrounds.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["path", "sha256", "phash", "split"])
        w.writerows(r + [s] for r, s in zip(records, splits))
    for split in ["train", "val", "test"]:
        pairs = []
        for i in np.where(splits == split)[0]:
            k = int(rng.integers(4))
            for im in [imgs[i], crack(imgs[i], rng)]:
                pairs.append(
                    np.rot90(
                        np.asarray(im.resize((size, size), Image.Resampling.LANCZOS)), k
                    )
                )
        arrays[split] = np.stack(pairs)
    print({k: len(v) for k, v in arrays.items()}, flush=True)
    arrays["external"], arrays["labels"] = external(size)
    np.savez(D / ("bench.npz" if size == 32 else f"bench{size}.npz"), **arrays)


if __name__ == "__main__":
    prepare()
