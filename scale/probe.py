"""Secondary diagnostic using frozen pooled representations on CPU."""

import argparse, json, time
from pathlib import Path
import numpy as np
import jax
from jax import numpy as j
from benchmark import sample
from v2.adapt import batches, score, probe, diagnostics
from .models import init, encoder, ARCHS
from .train import restore, SEEDS, BUDGETS


def main(a):
    if jax.default_backend() != "cpu":
        raise RuntimeError("Use JAX_PLATFORMS=cpu for the published FP32 probe.")
    d = dict(np.load(a.data))
    a.out.mkdir(exist_ok=True, parents=True)
    for arch in a.arch:

        @jax.jit
        def get(w, x):
            p, state = w
            return encoder(arch)(p, state, x.astype(j.float32) / 127.5 - 1, False)[1]

        for seed in a.seeds:
            ids = sample(len(d["train"]), seed)[:512]
            images = np.concatenate(
                [
                    d["train"][ids],
                    d["val"],
                    d["test"],
                    d["external"],
                    d["val"][:, :, ::-1],
                ]
            )
            random = init(arch, seed)
            for mode in ["random", "masked"]:
                path = a.out / f"{arch}-{seed}-{mode}.json"
                if path.exists():
                    continue
                now = time.monotonic()
                enc = (
                    random
                    if mode == "random"
                    else restore(a.weights / f"{arch}-{seed}-masked-0.npz", random)
                )
                z = batches(get, enc, images)[: len(images)]
                bank, x, aug = z[:512], z[512:1480], z[1480:]
                row = {
                    "arch": arch,
                    "seed": seed,
                    "mode": mode,
                    "jax": jax.__version__,
                    "diagnostics": diagnostics(x[:460], aug),
                    "results": {},
                }
                for b in BUDGETS:
                    row["results"][b] = score(
                        np.asarray(probe(bank[:b], ids[:b] % 2, x)), d["labels"]
                    )
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(path)
                print(
                    arch,
                    seed,
                    mode,
                    "seconds",
                    round(time.monotonic() - now, 1),
                    flush=True,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bench96.npz")
    ap.add_argument("--weights", type=Path, default=Path("data/scale"))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--arch", nargs="+", choices=ARCHS, default=ARCHS)
    ap.add_argument("--out", type=Path, default=Path("results/probes"))
    main(ap.parse_args())
