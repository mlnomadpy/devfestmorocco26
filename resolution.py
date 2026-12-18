"""JAX supervised positive control. Keep physical pairs together across folds."""

import argparse, time, json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
import optax
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from benchmark import sample


def init(seed):
    keys = iter(jax.random.split(jax.random.key(seed), 9))

    def kernel(k, a, b):
        return jax.random.normal(next(keys), (k, k, a, b)) * j.sqrt(2 / (k * k * a))

    return [
        kernel(5, 3, 24),
        kernel(3, 24, 32),
        kernel(3, 32, 48),
        kernel(3, 48, 64),
        kernel(3, 64, 64),
        kernel(1, 64, 1),
    ]


def forward(p, x):
    h = x.astype(j.float32) / 127.5 - 1
    for w, stride in zip(p[:-1], [2, 2, 2, 1, 1]):
        h = jax.lax.conv_general_dilated(
            h, w, (stride, stride), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        h = jax.nn.gelu(jax.nn.standardize(h, axis=-1))
    logits = h @ p[-1][0, 0]
    return (
        jax.scipy.special.logsumexp(logits * 2, axis=(1, 2, 3)) / 2
        - j.log(float(h.shape[1] * h.shape[2])) / 2
    )


def fit(a, d, seed, budget):
    start = time.monotonic()
    rng = np.random.default_rng(seed)
    ids = (
        sample(len(d["train"]), seed)[:budget] if budget else np.arange(len(d["train"]))
    )
    if a.paired:
        if not budget or budget % 32 or a.overfit:
            raise ValueError("Use a multiple of 32 and disable overfit")
        originals = 2 * (ids[: budget // 2] // 2)
        ids = np.column_stack((originals, originals + 1)).ravel()
    if a.overfit:
        ids = ids[:32]
    x = j.asarray(d["train"])
    p = init(seed)
    steps = int(np.ceil(len(ids) / 32))
    tx = optax.chain(
        optax.clip_by_global_norm(2.0),
        optax.adamw(optax.cosine_decay_schedule(0.001, steps * a.epochs, alpha=0.05)),
    )
    state = tx.init(p)

    @jax.jit
    def update(p, state, idx, key):
        b = x[idx]
        if a.paired:
            flip = j.repeat(
                jax.random.bernoulli(key, shape=(len(idx) // 2, 1, 1, 1)), 2, axis=0
            )
            b = j.where(flip, b[:, :, ::-1], b)
        elif not a.overfit:
            b = j.where(
                jax.random.bernoulli(key, shape=(len(idx), 1, 1, 1)), b[:, :, ::-1], b
            )

        def loss(w):
            logits = forward(w, b)
            loss = optax.sigmoid_binary_cross_entropy(logits, idx % 2).mean()
            if a.paired:
                loss += jax.nn.softplus(logits[::2] - logits[1::2]).mean()
            return loss

        value, grad = jax.value_and_grad(loss)(p)
        changes, state = tx.update(grad, state, p)
        return optax.apply_updates(p, changes), state, value

    @jax.jit
    def predict(p, b):
        return jax.nn.sigmoid(forward(p, b))

    def scores(p, data):
        n = len(data)
        return np.concatenate(
            [
                np.array(predict(p, b))
                for b in np.resize(data, (((n + 31) // 32), 32, *data.shape[1:]))
            ]
        )[:n]

    val = d["val"]
    yv = np.arange(len(val)) % 2
    best = -1
    hist = []
    chosen = p
    for epoch in range(1, a.epochs + 1):
        order = np.resize(rng.permutation(ids), steps * 32).reshape(steps, 32)
        if a.paired:
            order = rng.permutation(ids.reshape(-1, 2)).reshape(steps, 32)
        losses = []
        for i, idx in enumerate(order):
            p, state, l = update(
                p, state, idx, jax.random.key(seed + epoch * steps + i)
            )
            losses.append(l)
        if epoch in (1, 5, a.epochs) or epoch % 10 == 0:
            loss = float(np.mean(losses))
            tr = roc_auc_score(ids[:512] % 2, scores(p, d["train"][ids[:512]]))
            va = roc_auc_score(yv, scores(p, val))
            if va > best:
                best = va
                chosen = p
                pick = epoch
            hist.append([epoch, loss, tr, va, round(time.monotonic() - start, 2)])
            print(seed, budget, hist[-1], flush=True)
    if a.overfit:
        assert tr > 0.98, "Cannot fit 32 examples"
        return
    val_scores = scores(chosen, val)
    fpr, tpr, th = roc_curve(yv, val_scores, drop_intermediate=False)
    cutoff = float(th[np.flatnonzero(fpr <= 0.05)[-1]])
    if np.isposinf(cutoff):
        assert np.isfinite(val_scores).all() and np.max(val_scores) <= 1.0
        cutoff = 2.0
    record = dict(
        size=a.size,
        paired=a.paired,
        seed=seed,
        budget=len(ids),
        epochs=a.epochs,
        best_epoch=pick,
        validation=best,
        threshold=cutoff,
        history=hist,
        device=str(jax.devices()[0]),
        jax=jax.__version__,
    )
    for split in ["test", "external"]:
        s = scores(chosen, d[split])
        y = d["labels"] if split == "external" else np.arange(len(s)) % 2
        record[split] = dict(
            auc=roc_auc_score(y, s),
            ap=average_precision_score(y, s),
            recall=float((s[y == 1] >= cutoff).mean()),
            fpr=float((s[y == 0] >= cutoff).mean()),
            scores=s.tolist(),
        )
    path = Path(a.out)
    path.mkdir(exist_ok=True, parents=True)
    dest = path / f"cnn-{a.size}-{seed}-{len(ids)}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(dest)
    print(
        "Final",
        seed,
        len(ids),
        record["test"]["auc"],
        record["external"]["auc"],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, choices=[32, 96], default=96)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11])
    ap.add_argument("--budgets", type=int, nargs="+", default=[512])
    ap.add_argument("--paired", action="store_true")
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--out", default="results/resolution")
    a = ap.parse_args()
    if a.paired and a.out == "results/resolution":
        a.out = "results/paired"
    data = dict(np.load("data/bench96.npz" if a.size == 96 else "data/bench.npz"))
    print(jax.devices(), flush=True)
    for seed in a.seeds:
        for b in a.budgets:
            fit(a, data, seed, b)
