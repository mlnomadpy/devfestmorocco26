"""Reproducible JAX training, adaptation and held-out scoring."""

import argparse
import csv
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax
from jax import nn, random
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from objectives import METHODS, D, augment, ce, encode, init, norm, objective

ALL = ["Random", "Supervised", "FixMatch"] + METHODS
BUDGETS = [32, 128, 512]


def sample(n, seed):
    rng = np.random.default_rng(seed)
    flip = rng.integers(2, size=n // 4)
    return (
        2 * rng.permutation(n // 2)[: len(flip) * 2]
        + np.stack([flip, 1 - flip], 1).flatten()
    )


tx = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(0.001))


@partial(jax.jit, static_argnums=0)
def update(m, p, teacher, anchor, state, opt, x, key, y, i, total):
    def loss(params):
        return objective(m, params, teacher, anchor, state, x, key, y, i, total)

    (val, state), g = jax.value_and_grad(loss, has_aux=True)(p)
    updates, opt = tx.update(g, opt, p)
    p = optax.apply_updates(p, updates)
    if m in [
        "I-JEPA",
        "V-JEPA",
        "BYOL",
        "MoCo",
        "data2vec",
        "DINO",
        "DINOv2",
        "DINOv3",
        "iBOT",
    ]:
        teacher = optax.incremental_update(p, teacher, 0.04)
    return p, teacher, state, opt, val


@jax.jit
def embed(p, x):
    return encode(p, x).mean(1)


def train(m, p, x, steps, seed):
    rng = np.random.default_rng(seed)
    opt = tx.init(p)
    t = anchor = p
    state = j.zeros((256, D)) if m == "MoCo" else j.zeros(16)
    y = np.zeros(len(x), np.int32)
    losses = []
    for i in range(steps):
        if m == "DeepCluster" and i % 40 == 0:
            from sklearn.cluster import KMeans

            y = KMeans(16, n_init=2, random_state=0).fit_predict(
                np.asarray(norm(embed(p, x)))
            )
        if m == "DINOv3" and i == steps // 2:
            anchor = t
        ix = rng.integers(len(x), size=32)
        p, t, state, opt, val = update(
            m,
            p,
            t,
            anchor,
            state,
            opt,
            x[ix],
            random.fold_in(random.key(seed + 100), i),
            y[ix],
            i,
            steps,
        )
        losses.append(val)
    if not np.isfinite(np.asarray(losses)).all():
        raise ValueError(m)
    return p


@partial(jax.jit, static_argnums=0)
def supervised(fix, p, opt, x, y, u, key):
    a, b, c = random.split(key, 3)

    def objective_fn(w):
        def logits(z):
            return encode(w, z).mean(1) @ w["cls"]

        loss = ce(logits(augment(x, a)), y)
        accept = j.array(0.0)
        if fix:
            probs = jax.lax.stop_gradient(nn.softmax(logits(augment(u, b))))
            accept = (probs.max(-1) >= 0.95).astype(j.float32)
            strong = (
                augment(u, c)
                .reshape(-1, 4, 4, 3, 8, 8)[:, :, ::-1, :, :, ::-1]
                .reshape(u.shape)
            )
            loss += j.mean(
                accept
                * optax.softmax_cross_entropy_with_integer_labels(
                    logits(strong), probs.argmax(-1)
                )
            )
        return loss, accept.mean()

    (_, accept), g = jax.value_and_grad(objective_fn, has_aux=True)(p)
    delta, opt = tx.update(g, opt, p)
    return optax.apply_updates(p, delta), opt, accept


@jax.jit
def probe(x, y, test):
    mean = x.mean(0)
    sd = x.std(0) + 1e-5
    x = (x - mean) / sd

    def loss(w):
        z = x @ w[:-1] + w[-1]
        return optax.sigmoid_binary_cross_entropy(z, y).mean() + 0.01 * j.sum(
            w[:-1] ** 2
        )

    w = jax.lax.fori_loop(
        0, 200, lambda i, w: w - 0.05 * jax.grad(loss)(w), j.zeros(D + 1)
    )
    return nn.sigmoid((test - mean) / sd @ w[:-1] + w[-1])


def evaluate(y, s, threshold):
    return [
        roc_auc_score(y, s),
        average_precision_score(y, s),
        (s[y == 1] >= threshold).mean(),
        (s[y == 0] >= threshold).mean(),
    ]


def run(args):
    data = np.load("data/bench.npz")

    def tokens(z):
        return (
            z.transpose(0, 3, 1, 2)
            .astype("float32")
            .reshape(-1, 3, 4, 8, 4, 8)
            .transpose(0, 2, 4, 1, 3, 5)
            .reshape(-1, 16, 192)
            / 127.5
            - 1
        )

    x = tokens(data["train"])
    test = tokens(np.concatenate([data[k] for k in ("val", "test", "external")]))
    ys = [np.arange(len(data[k])) % 2 for k in ("val", "test")] + [data["labels"]]
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        ids = sample(len(x), seed)
        np.savetxt(root / f"indices-{seed}.txt", ids[:512], fmt="%d")
        for m in args.methods:
            path = root / f"{m}-{seed}.csv"
            if args.resume and path.exists():
                continue
            p = init(seed, m)
            jax.block_until_ready(p)
            start = time.perf_counter()
            if m in METHODS:
                p = train(m, p, x, args.steps, seed)
            jax.block_until_ready(p)
            pre = time.perf_counter() - start if m in METHODS else 0
            rows = []
            raw = {}
            for budget in BUDGETS:
                tic = time.perf_counter()
                ix = ids[:budget]
                accept = ""
                if m in ("Supervised", "FixMatch"):
                    rng = np.random.default_rng(seed)
                    unlabeled = np.setdiff1d(np.arange(len(x)), ix)
                    w = p
                    opt = tx.init(w)
                    rates = []
                    for i in range(args.steps):
                        batch = rng.choice(ix, 32)
                        w, opt, rate = supervised(
                            m == "FixMatch",
                            w,
                            opt,
                            x[batch],
                            (batch % 2).astype("int32"),
                            x[rng.choice(unlabeled, 32)],
                            random.fold_in(random.key(seed + 100), i),
                        )
                        rates.append(rate)
                    scores = np.asarray(nn.softmax(embed(w, test) @ w["cls"])[:, 1])
                    if m == "FixMatch":
                        accept = np.mean(np.asarray(rates))
                else:
                    scores = np.asarray(probe(embed(p, x[ix]), ix % 2, embed(p, test)))
                assert np.isfinite(scores).all()
                elapsed = time.perf_counter() - tic
                pred = np.split(scores, np.cumsum([len(y) for y in ys[:-1]]))
                fpr, tpr, th = roc_curve(ys[0], pred[0], drop_intermediate=False)
                threshold = th[np.argmax(tpr - fpr)]
                for domain, y, s in zip(("val", "test", "external"), ys, pred):
                    raw[f"{budget}_{domain}"] = s
                    rows.append(
                        [
                            m,
                            seed,
                            args.steps,
                            budget,
                            domain,
                            pre,
                            elapsed,
                            accept,
                            threshold,
                            *evaluate(y, s, threshold),
                        ]
                    )
            np.savez_compressed(root / f"{m}-{seed}.npz", **raw)
            with path.open("w") as f:
                w = csv.writer(f)
                w.writerow(
                    ["method", "seed", "steps", "labels", "domain", "pre_s", "fit_eval_s", "accepted", "threshold", "auc", "ap", "recall", "fpr"]
                )
                w.writerows(rows)
            print(seed, m, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", choices=ALL, default=ALL)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47])
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--resume", action="store_true")
    run(ap.parse_args())
