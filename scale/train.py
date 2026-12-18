"""Matched 96px study. Run python -m scale.train from repository root."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import numpy as np
import optax
from jax import lax, nn
from jax import numpy as j
from jax import random as r
from sklearn.metrics import roc_auc_score

from benchmark import sample
from v2.adapt import score

from .models import ARCHS, DT, head, init, predict

SEEDS = (11, 23, 47)
BUDGETS = (32, 128, 512)
PRE_EPOCHS = 200
EPOCHS = 150


def augment(x, k):
    a, b, c, d = r.split(k, 4)
    n = len(x)
    shape = (n, 1, 1, 1)
    x = j.where(r.bernoulli(a, shape=shape), x[:, :, ::-1], x)
    x = j.where(r.bernoulli(b, shape=shape), x[:, ::-1], x)
    x = x.astype(j.float32) / 127.5 - 1
    return j.clip(
        x * r.uniform(c, shape, minval=0.8, maxval=1.2)
        + r.uniform(d, (n, 1, 1, 3), minval=-0.1, maxval=0.1),
        -1,
        1,
    )


def mask_input(x, k):
    n = len(x)
    mask = (
        r.permutation(
            k, j.broadcast_to(j.arange(36), (n, 36)), axis=1, independent=True
        )
        < 18
    )
    grid = x.reshape(n, 6, 16, 6, 16, 3)
    rgb = grid.mean((2, 4)).reshape(n, 36, 3)
    target = (j.clip(((rgb + 1) * 2).astype(j.int32), 0, 3) * j.array([16, 4, 1])).sum(
        -1
    )
    hidden = j.where(mask.reshape(n, 6, 1, 6, 1, 1), 0.0, grid)
    return hidden.reshape(x.shape), target, mask


def build(arch, pre, *, rotate=False, redraw=False):
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())

    @jax.jit
    def block(carry, train, idx, keys, rates):
        def step(carry, batch):
            p, stats, state = carry
            ids, key, rate = batch
            ka, km = r.split(key)
            if redraw:
                from field.augment import sample_images

                source = sample_images(train, ids, r.fold_in(key, 91))
            else:
                source = train[ids]
            if rotate:
                from field.augment import view

                x = view(source, ka)
            else:
                x = augment(source, ka)
            if pre:
                x, targets, mask = mask_input(x, km)

            def fn(w):
                raw, newstats = predict(arch, w, stats, x, True, pre)
                if pre:
                    ce = optax.softmax_cross_entropy_with_integer_labels(raw, targets)
                    objective = (ce * mask).sum() / mask.sum()
                else:
                    objective = optax.sigmoid_binary_cross_entropy(
                        raw, (ids % 2).astype(j.float32)
                    ).mean()
                return objective, newstats

            (value, newstats), g = jax.value_and_grad(fn, has_aux=True)(p)
            delta, state = opt.update(g, state, p)

            def update(w, u):
                decay = (
                    0.05
                    if w.ndim >= 2
                    and (arch == "resnet18" or w.ndim > 2 or w.shape[0] != 12)
                    else 0.0
                )
                return w - rate * (u + decay * w)

            return (jax.tree.map(update, p, delta), newstats, state), value

        return lax.scan(step, carry, (idx, keys, rates))

    @jax.jit
    def evaluation(p, stats, x, key):
        x = x.astype(j.float32) / 127.5 - 1
        if pre:
            x, targets, mask = mask_input(x, key)
        raw, _ = predict(arch, p, stats, x, False, pre)
        if pre:
            ce = optax.softmax_cross_entropy_with_integer_labels(raw, targets)
            return (ce * mask).sum(1) / 18
        return nn.sigmoid(raw)

    def evaluate(p, stats, images):
        padded = np.pad(images, ((0, -len(images) % 64), (0, 0), (0, 0), (0, 0)))
        return np.concatenate(
            [
                np.asarray(evaluation(p, stats, b, r.key(42 + i)))
                for i, b in enumerate(padded.reshape(-1, 64, 96, 96, 3))
            ]
        )[: len(images)]

    return opt, block, evaluate


def save(path, tree):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, *[np.asarray(x) for x in jax.tree.leaves(tree)])
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(path, like):
    with np.load(path, allow_pickle=False) as f:
        return jax.tree.structure(like).unflatten([j.asarray(f[k]) for k in f.files])


def epoch_ids(ids, epochs, seed, alternate=False):
    """Shuffle identical backgrounds in each arm. Flip parity only on odd epochs."""
    rng = np.random.default_rng(seed)
    return np.stack(
        [rng.permutation(ids) ^ (i % 2 if alternate else 0) for i in range(epochs)]
    )


def fit(arch, seed, mode, budget, start, trainer, data, train, args):
    pre = mode == "masked"
    name = f"{arch}-{seed}-{mode}-{budget}"
    dest = args.out / f"{name}.json"
    weights = args.weights / f"{name}.npz"
    if dest.exists() and weights.exists():
        return restore(weights, start) if pre else None
    enc, stats = start
    params = (enc, head(arch, pre, seed))
    opt, block, evaluate = trainer
    carry = (params, stats, opt.init(params))
    epochs = PRE_EPOCHS if pre else EPOCHS
    if getattr(args, "field", False) and arch == "vit_tiny":
        epochs *= 2
    ids = np.arange(len(train)) if pre else sample(len(train), seed)[:budget]
    size = 64 if pre else 32
    steps = len(ids) // size
    total = epochs * steps
    peak = (
        (0.0006 if arch == "resnet18" else 0.0003)
        if mode != "tuned"
        else (0.0002 if arch == "resnet18" else 0.0001)
    )
    schedule = optax.warmup_cosine_decay_schedule(
        peak * 0.02, peak, 10 * steps, total, peak * 0.01
    )
    rates = schedule(j.arange(total))
    alternate = getattr(args, "alternate", False)
    order = epoch_ids(ids, epochs, seed, alternate)
    idx = j.asarray(order[:, : steps * size].reshape(-1, size))
    keys = r.split(r.key(seed + (100 if pre else 200)), total)
    best = -np.inf
    history = []
    begin = time.perf_counter()
    stride = 33 if pre else 10
    every = steps * 10
    for offset in range(0, total, every):
        values = []
        for i in range(offset, offset + every, stride):
            sel = slice(i, i + stride)
            carry, v = block(carry, train, idx[sel], keys[sel], rates[sel])
            values.append(v)
        train_loss = float(j.concatenate(values).mean())
        epoch = (offset + every) // steps
        pred = evaluate(carry[0], carry[1], data["val"])
        metric = (
            -float(pred.mean())
            if pre
            else float(roc_auc_score(np.arange(len(pred)) % 2, pred))
        )
        if not np.isfinite([metric, train_loss]).all():
            raise FloatingPointError((name, epoch, metric, train_loss))
        if metric > best:
            best = metric
            chosen = (carry[0], carry[1])
            selected = epoch
        history.append(
            [epoch, train_loss, -metric if pre else metric, time.perf_counter() - begin]
        )
        if epoch in (10, 50, 100, 150, 200):
            print(name, epoch, *[round(x, 5) for x in history[-1][1:]], flush=True)
    (encoder, classifier), stats = chosen
    result = {
        "arch": arch,
        "seed": seed,
        "mode": mode,
        "budget": budget,
        "epochs": epochs,
        "updates": total,
        "history": history,
        "selected": selected,
        "params": sum(x.size for x in jax.tree.leaves(encoder)),
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "optax": optax.__version__,
        "dtype": str(DT),
        "peak": peak,
    }
    if hasattr(args, "alternate"):
        result.update(
            alternate=alternate,
            data_sha256=args.data_sha256,
            distinct_backgrounds=len(np.unique(ids // 2)),
        )
    if pre:
        result["sha256"] = save(weights, (encoder, stats))
    else:
        valtest = np.concatenate([data[k] for k in ["val", "test", "external"]])
        scores = evaluate((encoder, classifier), stats, valtest)
        result.update(score(scores, data["labels"]))
        result["sha256"] = save(weights, chosen)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(dest)
    print("Saved", name, selected, flush=True)
    if pre:
        return encoder, stats


def main(args):
    args.weights.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    data = dict(np.load(args.data))
    train = j.asarray(data["train"])
    print(jax.devices(), DT, flush=True)
    for arch in args.arch:
        pt = build(arch, True)
        ft = build(arch, False)
        for seed in args.seeds:
            start = init(arch, seed)
            pretrained = fit(arch, seed, "masked", 0, start, pt, data, train, args)
            for b in reversed(BUDGETS):
                for mode, base in [("scratch", start), ("tuned", pretrained)]:
                    fit(arch, seed, mode, b, base, ft, data, train, args)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=ARCHS, nargs="+", default=ARCHS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--data", default="data/bench96.npz")
    ap.add_argument("--weights", type=Path, default=Path("data/scale"))
    ap.add_argument("--out", type=Path, default=Path("results/scale"))
    main(ap.parse_args())
