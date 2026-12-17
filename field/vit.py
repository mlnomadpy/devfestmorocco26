"""Schedule control on the same grouped, augmented data."""

from pathlib import Path
from types import SimpleNamespace

import jax.numpy as j
import numpy as np

from scale import models, train


def main():
    data = dict(np.load("data/field96.npz"))
    images = j.asarray(data["train"])
    a = "vit_tiny"
    trainer = train.build(a, False, rotate=True, redraw=True)
    for extended in (False, True):
        arm = "vit300" if extended else "vit150"
        args = SimpleNamespace(
            field=extended,
            out=Path("results/field_trial") / arm,
            weights=Path("data/field_trial") / arm,
        )
        for p in [args.out, args.weights]:
            p.mkdir(parents=True, exist_ok=True)
        for seed in train.SEEDS:
            train.fit(
                a,
                seed,
                "scratch",
                512,
                models.init(a, seed),
                trainer,
                data,
                images,
                args,
            )


if __name__ == "__main__":
    main()
