"""Extract paired validation features from verified JAX checkpoints. No test images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scale import models, train
from v2.adapt import batches

from .run import duration, extract
from .tasks import METHODS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", action="store_true")
    ap.add_argument("--arch", nargs="+", choices=models.ARCHS, default=models.ARCHS)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=train.SEEDS)
    args = ap.parse_args()
    tag = "field_matrix" if args.field else "matrix"
    source = Path("data/field96.npz" if args.field else "data/bench96.npz")
    data_hash = digest(source)
    x = np.load(source)["val"]
    assert x.shape == (460, 96, 96, 3)
    views = np.concatenate([x, np.rot90(x, axes=(1, 2))])
    out = Path("data") / (tag + "_features")
    out.mkdir(exist_ok=True)
    funcs = {a: extract(a) for a in args.arch}
    for seed in args.seeds:
        init = {a: models.init(a, seed) for a in args.arch}
        for method in ["random", *args.methods]:
            for arch in args.arch:
                name = f"{arch}-{method}-{seed}"
                dest = out / (name + ".npz")
                weights = Path("data") / tag / (name + ".npz")
                sha = "random"
                if method != "random":
                    info = json.loads(
                        (Path("results") / tag / name / "pre.json").read_text()
                    )
                    sha = digest(weights)
                    if (
                        info["arch"],
                        info["method"],
                        info["seed"],
                        info["epochs"],
                        info["sha256"],
                    ) != (arch, method, seed, duration(arch, args.field), sha):
                        raise ValueError(f"Unexpected checkpoint for {name}")
                if dest.exists():
                    with np.load(dest) as old:
                        if (
                            str(old["data_hash"]) == data_hash
                            and str(old["sha"]) == sha
                        ):
                            continue
                enc = (
                    init[arch]
                    if method == "random"
                    else train.restore(weights, init[arch])
                )
                z = batches(funcs[arch], enc, views)[: len(views)]
                if not np.isfinite(z).all():
                    raise ValueError(name)
                tmp = dest.with_suffix(".tmp.npz")
                np.savez(tmp, z=z.astype(np.float32), data_hash=data_hash, sha=sha)
                tmp.replace(dest)
                print(name, flush=True)


if __name__ == "__main__":
    main()
