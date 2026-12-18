"""Isolate initialization by reusing the scratch learning rate after pretraining."""

import argparse
from pathlib import Path
import numpy as np
import jax.numpy as j
from .models import ARCHS, init
from .train import SEEDS, BUDGETS, build, fit, restore


def main(args):
    data = dict(np.load(args.data))
    train = j.asarray(data["train"])
    for arch in args.arch:
        ft = build(arch, False)
        for seed in args.seeds:
            base = restore(
                args.weights / f"{arch}-{seed}-masked-0.npz", init(arch, seed)
            )
            for b in reversed(BUDGETS):
                fit(arch, seed, "matched", b, base, ft, data, train, args)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=ARCHS, nargs="+", default=ARCHS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--data", default="data/bench96.npz")
    ap.add_argument("--weights", type=Path, default=Path("data/scale"))
    ap.add_argument("--out", type=Path, default=Path("results/scale"))
    main(ap.parse_args())
