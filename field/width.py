"""Paired ViT width and patch comparison on grouped, brightness-normalized views."""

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
from field.augment import render, view
from field.brightness import control_images
from scale import models, train
from v2.adapt import score

EPOCHS = 600
STEP = 20
ROOT = Path("results/vit_grid")


def normalize(x):
    x = x.astype(j.float32)
    centered = x - x.mean((1, 2), keepdims=True)
    std = j.sqrt(j.mean(centered**2, (1, 2), keepdims=True))
    return centered / j.maximum(std, 1e-5)


def pairs(images, ids, key):
    clean = images[ids]
    a, b = r.split(key)
    mark = render(clean, j.ones(len(ids), j.int32), a)[0]
    # Same orientation, lighting and color jitter on both members of every pair.
    return j.concatenate((normalize(view(clean, b)), normalize(view(mark, b))))


def logits(p, x):
    enc, head = p
    return models.dense(models.vit(enc, (), x, True)[1], head)[:, 0]


def build():
    schedule = optax.warmup_cosine_decay_schedule(6e-6, 3e-4, 120, EPOCHS * 4, 3e-6)
    opt = optax.chain(
        optax.clip_by_global_norm(1),
        optax.adamw(
            schedule,
            weight_decay=0.05,
            mask=lambda p: jax.tree.map(
                lambda v: v.ndim >= 2 and (v.ndim > 2 or v.shape[0] != 12), p
            ),
        ),
    )

    @jax.jit
    def block(carry, images, idx, keys):
        def step(carry, item):
            p, state = carry
            ids, key = item
            x = pairs(images, ids, key)

            def loss(params):
                s = logits(params, x)
                neg, pos = j.split(s, 2)
                bce = (jax.nn.softplus(neg) + jax.nn.softplus(-pos)).mean() / 2
                rank = jax.nn.softplus(neg - pos).mean()
                return bce + 0.5 * rank, (bce, rank)

            (_, metrics), g = jax.value_and_grad(loss, has_aux=True)(p)
            updates, state = opt.update(g, state, p)
            return (optax.apply_updates(p, updates), state), metrics

        return jax.lax.scan(step, carry, (idx, keys))

    @jax.jit
    def predict(p, x):
        return jax.nn.sigmoid(logits(p, normalize(x)))

    return opt, block, predict


def evaluate(p, fn, x):
    padded = np.pad(x.astype(np.float32), ((0, -len(x) % 128), (0, 0), (0, 0), (0, 0)))
    return np.concatenate(
        [np.asarray(fn(p, b)) for b in padded.reshape(-1, 128, 96, 96, 3)]
    )[: len(x)]


def fit(width, patch, seed, d, images, trainer, sha):
    name = f"w{width}-p{patch}-s{seed}"
    path = ROOT / (name + ".json")
    if path.exists():
        old = json.loads(path.read_text())
        assert old["data_sha256"] == sha and old["max_epochs"] == EPOCHS
        return
    enc, _ = models.init("vit_tiny", seed, width=width, patch=patch)
    head = (r.normal(r.key(seed + 123), (width, 1)) * 0.01, j.zeros(1))
    p = (enc, head)
    opt, block, predict = trainer
    carry = (p, opt.init(p))
    bank = sample(2148, seed)[:512] // 2
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.permutation(bank) for _ in range(EPOCHS // 2)]).reshape(-1, 64)
    keys = r.split(r.key(seed + 200), len(idx))
    best = -1
    history = []
    print("START", name, flush=True)
    start = time.monotonic()
    for epoch in range(STEP, EPOCHS + 1, STEP):
        sl = slice((epoch - STEP) * 4, epoch * 4)
        carry, (bce, rank) = block(carry, images, j.asarray(idx[sl]), keys[sl])
        val = evaluate(carry[0], predict, d["val"])
        metric = float(roc_auc_score(np.arange(len(val)) % 2, val))
        history.append(
            [
                epoch,
                float(bce.mean()),
                float(rank.mean()),
                metric,
                time.monotonic() - start,
            ]
        )
        if metric > best:
            chosen = carry[0]
            selected = epoch
            best = metric
        if epoch == STEP or epoch % 100 == 0:
            print(name, *[round(k, 5) for k in history[-1]], flush=True)
        if epoch >= 400 and epoch - selected >= 120:
            break
    values = evaluate(
        chosen, predict, np.concatenate([d["val"], d["test"], d["external"]])
    )
    record = score(values, d["labels"])
    assert np.isclose(best, record["validation"])
    controls = evaluate(chosen, predict, control_images(d["test"]))
    record.update(
        width=width,
        patch=patch,
        seed=seed,
        selected=selected,
        history=history,
        params=sum(x.size for x in jax.tree.leaves(enc)),
        epochs=epoch,
        updates=epoch * 4,
        max_epochs=EPOCHS,
        controls=controls.tolist(),
        data_sha256=sha,
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        optax=optax.__version__,
        dtype=str(models.DT),
        seconds=time.monotonic() - start,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(path)
    print("DONE", name, selected, best, flush=True)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    src = Path("data/field96.npz")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    d = dict(np.load(src))
    images = j.asarray(d["train"][::2])
    trainer = build()
    print(jax.devices(), flush=True)
    for seed in train.SEEDS:
        for patch in [16, 8]:
            for width in [192, 276]:
                fit(width, patch, seed, d, images, trainer, sha)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
