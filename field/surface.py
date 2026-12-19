"""Control the background source, input resolution, grid and ViT schedule."""

import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from sklearn.metrics import roc_auc_score

from benchmark import sample
from field import patch
from scale import models, train
from v2.adapt import score

ROOT = Path("results/surface")
ARMS = {
    "tiles": (96, 8),
    "textures": (96, 8),
    "normal": (96, 8),
    "fine": (96, 4),
    "native": (192, 8),
}
BATCH = 16


def configs(arch):
    return {
        **ARMS,
        **({"short": (96, 8), "slow": (96, 8)} if arch == "vit_tiny" else {}),
    }


def schedule(arch, arm):
    if arch == "resnet18":
        return 800, 0.0006, 80
    if arm == "short":
        return 800, 0.0003, 80
    if arm == "slow":
        return 800, 0.00015, 160
    return 1600, 0.00015, 320


def indices(seed, arm, steps, adapt):
    rng = np.random.default_rng(seed + 700)
    if adapt:
        bank = sample(2148, seed)[:128] // 2
        return (
            np.stack([rng.permutation(bank) for _ in range(steps // 8)])
            .reshape(steps, BATCH)
            .astype(np.int32)
        )
    ix = rng.integers(1074, size=(steps, BATCH), dtype=np.int32)
    if arm != "tiles":
        ix[:, 8:] = (
            1074
            + 224 * (arm == "textures")
            + rng.integers(224, size=(steps, 8), dtype=np.int32)
        )
    return ix


def fit(arch, arm, seed, trainer, images, x, labels, digest):
    name = f"{arch}-{arm}-{seed}"
    path = ROOT / (name + ".json")
    if path.exists():
        d = json.loads(path.read_text())
        assert (
            d["dataset"] == digest
            and d["logit_hash"]
            == hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest()
        )
        return
    side, stride = configs(arch)[arm]
    steps, lr, warm = schedule(arch, arm)
    print("START", name, flush=True)
    start = time.monotonic()
    p, state = patch.init(arch, seed, side=side, stride=stride)
    opt, block, predict = trainer
    best = -1
    history = []
    skipped = []
    for adapt in [False, True]:
        carry = (p, state, opt.init(p))
        idx = j.asarray(indices(seed, arm, steps, adapt))
        keys = jax.random.split(jax.random.key(seed + (200 if adapt else 100)), steps)
        interval = steps // 10
        for i in range(0, steps, interval):
            sl = slice(i, i + interval)
            carry, (a, b, ok) = block(carry, images, idx[sl], keys[sl], j.array(2.0))
            good = np.asarray(ok)
            skipped.extend(
                [[int(adapt), int(t + i + 1)] for t in np.flatnonzero(~good)]
            )
            if len(skipped) > 8:
                raise FloatingPointError(name)
            p, state = carry[:2]
            val = None
            if adapt:
                s = patch.evaluate((p, state), predict, x[:460])[0]
                val = float(roc_auc_score(np.arange(460) % 2, s))
                if val > best:
                    best, selected, chosen = val, i + interval, (p, state)
            history.append(
                [
                    int(adapt),
                    i + interval,
                    float(np.asarray(a)[good].mean()),
                    float(np.asarray(b)[good].mean()),
                    val,
                    time.monotonic() - start,
                ]
            )
            if i in (0, 4 * interval, 9 * interval):
                print(name, history[-1], flush=True)
    s, z = patch.evaluate(chosen, predict, x)
    rec = score(s, labels)
    assert np.isclose(rec["validation"], best)
    maps = path.with_suffix(".npz")
    np.savez_compressed(maps, logits=z)
    if seed == 11:
        np.savez(Path("data") / (name + ".npz"), *jax.tree.leaves(chosen))
    rec.update(
        arch=arch,
        arm=arm,
        seed=seed,
        side=side,
        stride=stride,
        steps=steps,
        lr=lr,
        warmup=warm,
        history=history,
        skipped=skipped,
        selected=selected,
        dataset=digest,
        logit_hash=hashlib.sha256(maps.read_bytes()).hexdigest(),
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        seconds=time.monotonic() - start,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, allow_nan=False))
    tmp.replace(path)
    print("DONE", name, best, len(skipped), flush=True)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    f = Path("data/surface.npz")
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    data = dict(np.load(f))
    images = j.asarray(np.concatenate([data[k] for k in ["train", "normal", "poly"]]))
    x = np.concatenate([data[k] for k in ["val", "test", "external"]])
    inputs = {192: x, 96: patch.half(x.astype("float32"))}
    cache = {}
    print(jax.devices(), digest, flush=True)
    for seed in train.SEEDS:
        for arch in models.ARCHS:
            for arm, (side, stride) in configs(arch).items():
                steps, lr, warm = schedule(arch, arm)
                k = (arch, side, stride, steps, lr, warm)
                if k not in cache:
                    cache[k] = patch.build(
                        arch,
                        side=side,
                        stride=stride,
                        steps=steps,
                        peak=lr,
                        warmup=warm,
                    )
                fit(
                    arch,
                    arm,
                    seed,
                    cache[k],
                    images,
                    inputs[side],
                    data["labels"],
                    digest,
                )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
