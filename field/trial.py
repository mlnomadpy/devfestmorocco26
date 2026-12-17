"""Factorial training study: same grouped data, schedule and evaluation for all arms."""

from pathlib import Path
from types import SimpleNamespace

import jax.numpy as j
import numpy as np

from scale import models, train


def main():
    data = dict(np.load("data/field96.npz"))
    images = j.asarray(data["train"])
    for redraw in (False, True):
        for rotate in (False, True):
            arm = ("dynamic" if redraw else "fixed") + ("-views" if rotate else "-base")
            args = SimpleNamespace(
                out=Path("results/field_trial") / arm,
                weights=Path("data/field_trial") / arm,
            )
            for p in [args.out, args.weights]:
                p.mkdir(parents=True, exist_ok=True)
            trainer = train.build("resnet18", False, rotate=rotate, redraw=redraw)
            for seed in train.SEEDS:
                print(arm, seed, flush=True)
                train.fit(
                    "resnet18",
                    seed,
                    "scratch",
                    512,
                    models.init("resnet18", seed),
                    trainer,
                    data,
                    images,
                    args,
                )
            print("FINISHED", arm, flush=True)


if __name__ == "__main__":
    main()
