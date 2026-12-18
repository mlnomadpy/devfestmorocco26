"""Longer 96px JAX study. Only the 9 supported SSL objectives are used here."""

import time, json, argparse
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
import optax
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from scipy.special import softmax
from scipy.spatial.distance import pdist
from scipy.stats import entropy
from benchmark import sample, probe, embed
from objectives import init, objective, norm, D

METHODS = [
    "Random",
    "MAE",
    "SimCLR",
    "I-JEPA",
    "BYOL",
    "VICReg",
    "DINO",
    "BarlowTwins",
    "SimSiam",
    "MoCo",
]


def tokens(x):
    return (
        x.transpose(0, 3, 1, 2)
        .reshape(-1, 3, 12, 8, 12, 8)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(-1, 144, 192)
        .astype("float32")
        / 127.5
        - 1
    )


def build(m, epochs):
    tx = optax.chain(
        optax.clip_by_global_norm(2.0),
        optax.adamw(
            optax.warmup_cosine_decay_schedule(
                0.0001, 0.001, 67 * min(5, epochs - 1), epochs * 67, end_value=0.00002
            )
        ),
    )

    @jax.jit
    def epoch(carry, x, idx, keys):
        def step(carry, inputs):
            p, t, state, opt, i = carry
            ids, key = inputs

            def loss(w):
                return objective(m, w, t, t, state, x[ids], key, None, i, epochs * 67)

            (value, state), grad = jax.value_and_grad(loss, has_aux=True)(p)
            delta, opt = tx.update(grad, opt, p)
            p = optax.apply_updates(p, delta)
            if m in ("I-JEPA", "BYOL", "DINO", "MoCo"):
                t = optax.incremental_update(p, t, 0.04)
            return (p, t, state, opt, i + 1), value

        return jax.lax.scan(step, carry, (idx, keys))

    return tx, epoch


def grouped(epoch):
    """Run multiple epochs without transferring a scalar loss to Python per epoch."""

    @jax.jit
    def run(carry, train, indices, keys):
        def step(carry, inputs):
            carry, losses = epoch(carry, train, *inputs)
            return carry, losses.mean()

        return jax.lax.scan(step, carry, (indices, keys))

    return run


def schedule(seed, n, epochs):
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.permutation(n)[:2144].reshape(67, 32) for _ in range(epochs)])
    key = jax.random.key(seed + 100)
    keys = jax.vmap(lambda i: jax.random.split(jax.random.fold_in(key, i), 67))(
        j.arange(epochs)
    )
    return j.asarray(idx), keys


def evaluate(p, train, test, yext, seed):
    ids = sample(len(train), seed)[:512]
    z = embed(p, test)
    bank = embed(p, train[ids])
    v = np.asarray(z[:460])
    rank = float(np.exp(entropy(np.linalg.svd(v, compute_uv=False))))
    u = np.asarray(norm(v))
    uniform = float(np.log(np.exp(-2 * pdist(u, "sqeuclidean")).mean()))
    zz = np.asarray(norm(embed(p, j.clip(test[:460] * 1.15, -1, 1))))
    align = float(((u - zz) ** 2).sum(1).mean())
    yv = np.arange(460) % 2
    output = dict(rank=rank, uniformity=uniform, alignment=align, budgets={})
    sim = np.array(norm(z[460:918]) @ norm(bank).T)
    for b in [32, 128, 512]:
        pred = np.array(probe(bank[:b], ids[:b] % 2, z))
        s = pred[460:918]
        y = np.arange(458) % 2
        order = sim[:, :b].argsort(1)[:, -20:]
        knn = (
            softmax(np.take_along_axis(sim, order, 1) / 0.07, 1) * (ids[order] % 2)
        ).sum(1)
        fp, tp, th = roc_curve(yv, pred[:460], drop_intermediate=False)
        cutoff = float(th[np.flatnonzero(fp <= 0.05)[-1]])
        if np.isposinf(cutoff):
            assert np.isfinite(pred).all() and np.max(pred) <= 1.0
            cutoff = 2.0
        output["budgets"][b] = dict(
            validation=roc_auc_score(yv, pred[:460]),
            test=roc_auc_score(y, s),
            ap=average_precision_score(y, s),
            external=roc_auc_score(yext, pred[918:]),
            knn=roc_auc_score(y, knn),
            recall=float((s[y == 1] >= cutoff).mean()),
            fpr=float((s[y == 0] >= cutoff).mean()),
            scores=pred.tolist(),
        )
    return output


def main(a):
    d = np.load("data/bench96.npz")
    train = j.asarray(tokens(d["train"]))
    test = j.asarray(
        tokens(np.concatenate([d[k] for k in ("val", "test", "external")]))
    )
    root = Path(a.out)
    root.mkdir(exist_ok=True, parents=True)
    print(jax.devices(), flush=True)
    for m in a.methods:
        tx, epoch = build(m, a.epochs)
        run = grouped(epoch)
        for seed in a.seeds:
            path = root / f"{m}-{seed}.json"
            if path.exists() and json.loads(path.read_text())["epochs"] == a.epochs:
                continue
            p = init(seed, m, 144)
            state = j.zeros((256, D)) if m == "MoCo" else j.zeros(16)
            carry = (p, p, state, tx.init(p), j.array(0))
            start = time.monotonic()
            history = []
            if m != "Random":
                indices, keys = schedule(seed, len(train), a.epochs)
                for e in range(0, a.epochs, 10):
                    carry, losses = run(
                        carry, train, indices[e : e + 10], keys[e : e + 10]
                    )
                    values = np.asarray(losses)
                    if not np.isfinite(values).all():
                        raise ValueError((m, e))
                    history.extend(values.tolist())
                    print(
                        m,
                        seed,
                        len(history),
                        history[-1],
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
                p = carry[0]
            elapsed = time.monotonic() - start
            res = evaluate(p, train, test, d["labels"], seed)
            res.update(
                method=m,
                seed=seed,
                epochs=a.epochs,
                seconds=elapsed,
                history=history,
                jax=jax.__version__,
                device=str(jax.devices()[0]),
            )
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, allow_nan=False))
            tmp.replace(path)
            print("Final", m, seed, res["budgets"][512]["test"], flush=True)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default="results/longer")
    main(ap.parse_args())
