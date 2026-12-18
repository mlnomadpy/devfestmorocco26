"""Match the grouped scratch schedule while alternating labels per background."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as j
import numpy as np

from scale import models, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", nargs="+", choices=models.ARCHS, default=models.ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=train.SEEDS)
    parser.add_argument(
        "--budgets", nargs="+", type=int, choices=train.BUDGETS, default=train.BUDGETS
    )
    opts = parser.parse_args()
    source = Path("data/field96.npz")
    data = dict(np.load(source))
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    images = j.asarray(data["train"])
    for arch in opts.arch:
        trainer = train.build(arch, False, rotate=True, redraw=True)
        for seed in opts.seeds:
            init = models.init(arch, seed)
            for b in reversed(opts.budgets):
                for arm in ("fixed_label", "alternating"):
                    args = SimpleNamespace(
                        out=Path("results/paired_field") / arm,
                        weights=Path("data/paired_field") / arm,
                        alternate=arm == "alternating",
                        field=True,
                        data_sha256=sha,
                    )
                    for folder in (args.out, args.weights):
                        folder.mkdir(parents=True, exist_ok=True)
                    print(arm, arch, seed, b, flush=True)
                    train.fit(
                        arch, seed, "scratch", b, init, trainer, data, images, args
                    )


if __name__ == "__main__":
    main()
