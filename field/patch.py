"""Weak vs localized supervision and background transfer under equal update budgets."""

import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax
from jax import random as r
from sklearn.metrics import roc_auc_score

from benchmark import sample
from field.augment import render
from field.width import normalize
from scale import models, train
from v2.adapt import score

ROOT = Path("results/patch")
ARMS = ("image", "local", "tiles", "mixed")
EXTRA = ("material", "repeat")
PRETRAIN = ("tiles", "mixed", *EXTRA)
UPDATES = 800
INTERVAL = 80


def batch(images, ids, key, *, side=96, stride=8):
    a, b, c, d, e, f, g = r.split(key, 7)
    x = images[ids]
    n = len(x)
    shape = (n, 1, 1, 1)
    x = j.where(r.bernoulli(a, shape=shape), x.swapaxes(1, 2), x)
    x = j.where(r.bernoulli(b, shape=shape), x[:, ::-1], x)
    x = j.where(r.bernoulli(c, shape=shape), x[:, :, ::-1], x)
    native = x.shape[1]
    grid = side // stride
    cell = native // grid
    marked, mask = render(x, j.ones(n, j.int32), d, scale=native // 96)
    if native != side:
        x, marked = map(half, (x, marked))
    patch = mask.reshape(n, grid, cell, grid, cell).max((2, 4)) >= 0.15
    light = r.uniform(e, (2, n, 1, 1, 1), minval=-0.12, maxval=0.12)
    gradient = (
        light[0] * j.linspace(-1.0, 1.0, side)[None, :, None, None]
        + light[1] * j.linspace(-1.0, 1.0, side)[None, None, :, None]
    )
    gain = r.uniform(f, shape, minval=0.8, maxval=1.2)
    offset = r.uniform(g, (n, 1, 1, 3), minval=-0.1, maxval=0.1)

    def transform(v):
        return normalize(
            j.clip((v.astype(j.float32) / 127.5 - 1) * gain + offset + gradient, -1, 1)
        )

    return j.concatenate([transform(x), transform(marked)]), j.concatenate(
        [j.zeros_like(patch), patch]
    )


def half(x):
    return x.reshape(-1, 96, 2, 96, 2, 3).mean((2, 4))


def init(arch, seed, *, side=96, stride=8):
    enc, state = models.init(arch, seed, patch=stride, side=side)
    channels = (960 if stride == 4 else 896) if arch == "resnet18" else 192
    k1, k2 = r.split(r.key(seed + 123))
    head = (
        (r.normal(k1, (channels, 64)) / j.sqrt(float(channels)), j.zeros(64)),
        (r.normal(k2, (64, 1)) * 0.02, j.zeros(1)),
    )
    return (enc, head), state


def infer(arch, p, state, x, training, *, stride=8):
    enc, (l1, l2) = p
    if arch == "resnet18":
        taps, _, state = models.resnet(enc, state, x, training, pyramid=stride)
        features = j.concatenate(
            [j.repeat(j.repeat(y, k, 1), k, 2) for y, k in zip(taps, [1, 2, 4, 8])],
            axis=-1,
        )
    else:
        features, _, state = models.vit(enc, state, x, training)
    z = models.dense(jax.nn.gelu(models.dense(features, l1)), l2)[..., 0]
    return z, state


def pool(z):
    return (
        jax.nn.logsumexp(4 * z, axis=(1, 2)) - j.log(float(z.shape[1] * z.shape[2]))
    ) / 4


def losses(z, y):
    clean, mark = j.split(pool(z), 2)
    image = (
        jax.nn.softplus(clean) + jax.nn.softplus(-mark) + jax.nn.softplus(clean - mark)
    ).mean() / 2
    patch = (
        j.sum(jax.nn.softplus(-z) * y) / j.maximum(y.sum(), 1)
        + j.sum(jax.nn.softplus(z) * (~y)) / j.maximum((~y).sum(), 1)
    ) / 2
    return image, patch


def build(arch, *, side=96, stride=8, steps=UPDATES, peak=None, warmup=80):
    peak = peak or (0.0006 if arch == "resnet18" else 0.0003)
    schedule = optax.warmup_cosine_decay_schedule(
        peak * 0.02, peak, warmup, steps, peak * 0.01
    )
    opt = optax.chain(
        optax.clip_by_global_norm(1),
        optax.adamw(
            schedule,
            weight_decay=0.05,
            mask=lambda p: jax.tree.map(
                lambda v: (
                    v.ndim >= 2
                    and (arch == "resnet18" or v.ndim > 2 or v.shape[0] != 12)
                ),
                p,
            ),
        ),
    )

    @jax.jit
    def step_block(carry, images, idx, keys, weight):
        def step(carry, item):
            p, state, optimizer = carry
            x, y = batch(images, *item, side=side, stride=stride)

            def loss(params):
                z, new = infer(arch, params, state, x, True, stride=stride)
                a, b = losses(z, y)
                return a + weight * b, (new, a, b)

            (_, (new, a, b)), grad = jax.value_and_grad(loss, has_aux=True)(p)

            def advance(_):
                updates, next_opt = opt.update(grad, optimizer, p)
                return optax.apply_updates(p, updates), new, next_opt

            finite = j.isfinite(optax.global_norm(grad)) & j.isfinite(a + b)
            return jax.lax.cond(finite, advance, lambda _: carry, None), (a, b, finite)

        return jax.lax.scan(step, carry, (idx, keys))

    @jax.jit
    def predict(p, state, x):
        z, _ = infer(arch, p, state, normalize(x), False, stride=stride)
        return jax.nn.sigmoid(pool(z)), z

    return opt, step_block, predict


def evaluate(chosen, fn, x):
    padded = np.pad(x, ((0, -len(x) % 64), (0, 0), (0, 0), (0, 0)))
    outputs = [fn(*chosen, b) for b in padded.reshape(-1, 64, *x.shape[1:])]
    return tuple(
        np.concatenate([np.asarray(v) for v in items])[: len(x)]
        for items in zip(*outputs)
    )


def indices(seed, stage):
    if stage not in PRETRAIN:
        bank = sample(2148, seed)[:128] // 2
        rng = np.random.default_rng(seed)
        return (
            np.stack([rng.permutation(bank) for _ in range(UPDATES // 4)])
            .reshape(-1, 32)
            .astype(np.int32)
        )
    rng = np.random.default_rng(seed + 700)
    if stage == "repeat":
        bank = sample(2148, seed)[:128] // 2
        return rng.choice(bank, size=(UPDATES, 32)).astype(np.int32)
    out = rng.integers(1074, size=(UPDATES, 32), dtype=np.int32)
    if stage in ("mixed", "material"):
        out[:, 16:] = rng.integers(
            1074, 1074 + (230 if stage == "material" else 3670), size=(UPDATES, 16)
        )
    return out


def fit(arch, seed, arm, trainer, images, data, hashes):
    name = f"{arch}-{arm}-{seed}"
    path = ROOT / (name + ".json")
    if path.exists():
        assert (
            json.loads(path.read_text())["hashes"] == hashes
            and path.with_suffix(".npz").exists()
        )
        return
    print("START", name, flush=True)
    p, state = init(arch, seed)
    opt, block, predict = trainer
    history = []
    skipped = []
    best = -1
    start = time.monotonic()
    stages = ([arm] if arm in PRETRAIN else []) + ["adapt"]
    for stage in stages:
        carry = (p, state, opt.init(p))
        idx = j.asarray(indices(seed, stage))
        keys = r.split(r.key(seed + (200 if stage == "adapt" else 100)), UPDATES)
        weight = j.asarray(0.0 if arm == "image" else 2.0, j.float32)
        for i in range(INTERVAL, UPDATES + 1, INTERVAL):
            sl = slice(i - INTERVAL, i)
            carry, (a, b, finite) = block(carry, images, idx[sl], keys[sl], weight)
            for failed in np.flatnonzero(~np.asarray(finite)):
                skipped.append([stage, int(i - INTERVAL + failed + 1)])
                print("SKIP", name, skipped[-1], flush=True)
            if len(skipped) > 8:
                raise FloatingPointError(name)
            p, state = carry[:2]
            metric = None
            if stage == "adapt":
                val = evaluate((p, state), predict, data["val"])[0]
                metric = float(roc_auc_score(np.arange(len(val)) % 2, val))
                if metric > best:
                    best, selected, chosen = metric, i, (p, state)
            history.append(
                [
                    stage,
                    i,
                    float(a[finite].mean()),
                    float(b[finite].mean()),
                    metric,
                    time.monotonic() - start,
                ]
            )
            if i in (80, 400, 800):
                print(name, *history[-1], flush=True)
    x = np.concatenate([data[k] for k in ["val", "test", "external"]])
    s, z = evaluate(chosen, predict, x)
    record = score(s, data["labels"])
    assert np.isclose(record["validation"], best)
    maps = path.with_suffix(".npz")
    np.savez_compressed(maps, logits=z)
    record.update(
        arch=arch,
        arm=arm,
        seed=seed,
        selected=selected,
        history=history,
        skipped=skipped,
        updates=len(stages) * UPDATES,
        hashes=hashes,
        logit_hash=hashlib.sha256(maps.read_bytes()).hexdigest(),
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        optax=optax.__version__,
        seconds=time.monotonic() - start,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(path)
    print("DONE", name, selected, best, flush=True)


def main(material=False):
    ROOT.mkdir(exist_ok=True, parents=True)
    f = Path("data/field96.npz")
    data = dict(np.load(f))
    flowers = np.load("data/material96.npy" if material else "data/flowers96.npy")
    hashes = [
        hashlib.sha256(f.read_bytes()).hexdigest(),
        hashlib.sha256(flowers.tobytes()).hexdigest(),
    ]
    images = j.asarray(np.concatenate([data["train"][::2], flowers]))
    trainers = {a: build(a) for a in models.ARCHS}
    print(jax.devices(), hashes, flush=True)
    for seed in train.SEEDS:
        for arch in models.ARCHS:
            for arm in EXTRA if material else ARMS:
                fit(arch, seed, arm, trainers[arch], images, data, hashes)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--material", action="store_true")
    main(ap.parse_args().material)
