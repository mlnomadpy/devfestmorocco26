"""Synthetic localization control. Requires paired training images only."""

import argparse, json, time
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
import optax
from sklearn.metrics import roc_curve, roc_auc_score


def init(seed):
    rng = np.random.default_rng(seed)
    widths = [(4, 3, 64)] + [(3, 64, 64)] * 6 + [(1, 64, 1)]
    return tuple(
        (
            j.asarray(rng.normal(size=(k, k, a, b)), j.float32)
            * np.sqrt(2 / (k * k * a)),
            j.zeros(b),
        )
        for k, a, b in widths
    )


def forward(p, images):
    x = images.astype(j.float32) / 127.5 - 1
    for i, (w, b) in enumerate(p):
        if i in (1, 3, 5):
            skip = x
        x = (
            jax.lax.conv_general_dilated(
                x,
                w,
                (4, 4) if i == 0 else (1, 1),
                "SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )
            + b
        )
        if i == len(p) - 1:
            return x[..., 0]
        x = jax.nn.gelu(
            (x - x.mean(-1, keepdims=True))
            * jax.lax.rsqrt(x.var(-1, keepdims=True) + 1e-5)
        )
        if i in (2, 4, 6):
            x = x + skip


def masks(pairs):
    changed = j.any(pairs[:, 0] != pairs[:, 1], axis=-1)
    y = changed.reshape(-1, 24, 4, 24, 4).mean((2, 4))
    return j.stack([j.zeros_like(y), y], 1).reshape(-1, 24, 24)


@jax.jit
def infer(p, images):
    # Average the 16 strongest local probabilities per image.
    prob = jax.nn.sigmoid(forward(p, images)).reshape(len(images), -1)
    return jax.lax.top_k(prob, 16)[0].mean(1)


def scores(p, images):
    padded = np.pad(images, ((0, -len(images) % 64), (0, 0), (0, 0), (0, 0)))
    return np.concatenate(
        [np.asarray(infer(p, b)) for b in padded.reshape(-1, 64, 96, 96, 3)]
    )[: len(images)]


def build(steps):
    tx = optax.adamw(optax.cosine_decay_schedule(0.001, steps, alpha=0.05))

    @jax.jit
    def block(carry, train, ids, keys):
        def step(carry, args):
            p, state = carry
            idx, key = args
            pairs = train[idx]
            a, b = jax.random.split(key)
            pairs = j.where(
                jax.random.bernoulli(a, shape=(16, 1, 1, 1, 1)),
                pairs[:, :, :, ::-1],
                pairs,
            )
            pairs = j.where(
                jax.random.bernoulli(b, shape=(16, 1, 1, 1, 1)),
                pairs[:, :, ::-1],
                pairs,
            )
            y = masks(pairs)

            def loss(w):
                logits = forward(w, pairs.reshape(-1, 96, 96, 3))
                return (
                    8 * y * jax.nn.softplus(-logits) + (1 - y) * jax.nn.softplus(logits)
                ).mean()

            value, grad = jax.value_and_grad(loss)(p)
            update, state = tx.update(grad, state, p)
            return (optax.apply_updates(p, update), state), value

        return jax.lax.scan(step, carry, (ids, keys))

    return tx, block


def fit(d, seed, budget, tx, block, out):
    rng = np.random.default_rng(seed)
    # Match benchmark.sample's prefix of distinct backgrounds.
    rng.integers(2, size=len(d["train"]) // 4)
    ids = rng.permutation(len(d["train"]) // 2)[: budget // 2]
    train = j.asarray(d["train"].reshape(-1, 2, 96, 96, 3)[ids])
    p = init(seed)
    carry = (p, tx.init(p))
    best = -1
    history = []
    yv = np.arange(len(d["val"])) % 2
    for i in range(10):
        idx = j.asarray(
            np.stack([rng.permutation(len(ids)) for _ in range(10)]).reshape(-1, 16)
        )
        keys = jax.random.split(jax.random.fold_in(jax.random.key(seed), i), len(idx))
        jax.block_until_ready((carry, train, idx, keys))
        start = time.perf_counter()
        carry, loss = block(carry, train, idx, keys)
        jax.block_until_ready((carry, loss))
        seconds = time.perf_counter() - start
        val = scores(carry[0], d["val"])
        auc = roc_auc_score(yv, val)
        if auc > best:
            best, chosen, valid, epoch = auc, carry[0], val, (i + 1) * 10
        history.append([(i + 1) * 10, float(loss.mean()), float(auc), seconds])
        print(seed, budget, history[-1], flush=True)
    fp, _, th = roc_curve(yv, valid, drop_intermediate=False)
    cutoff = float(th[fp <= 0.05][-1])
    if np.isposinf(cutoff):
        assert np.isfinite(valid).all() and np.max(valid) <= 1.0
        cutoff = 2.0
    r = dict(
        seed=seed,
        budget=budget,
        best_epoch=epoch,
        validation=valid.tolist(),
        threshold=cutoff,
        history=history,
        jax=jax.__version__,
        device=str(jax.devices()[0]),
        background_ids=ids.tolist(),
    )
    for name in ["test", "external"]:
        s = scores(chosen, d[name])
        y = d["labels"] if name == "external" else np.arange(len(s)) % 2
        r[name] = dict(
            auc=float(roc_auc_score(y, s)),
            recall=float((s[y == 1] >= cutoff).mean()),
            fpr=float((s[y == 0] >= cutoff).mean()),
            scores=s.tolist(),
        )
    dest = out / f"{budget}-{seed}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, allow_nan=False))
    tmp.replace(dest)
    print("Finished", budget, seed, r["test"]["auc"], r["external"]["auc"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bench96.npz")
    ap.add_argument("--out", type=Path, default=Path("results/local"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = dict(np.load(args.data))
    for budget in (512, 128, 32):
        tx, block = build(100 * budget // 32)
        for seed in (11, 23, 47):
            fit(data, seed, budget, tx, block, args.out)
