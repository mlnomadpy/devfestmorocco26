"""Run from repo root with python -m v2.pretrain. Only training images are loaded."""

import argparse, json, time
from pathlib import Path
import jax
import numpy as np
import optax
from jax import numpy as j, random as r, lax
from .model import D, init, tokens, norm, encode, DT
from .loss import loss, METHODS, EMA

B = 64
STEPS = 33
SEEDS = (11, 23, 47)


def save(path, p):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, *[np.asarray(x) for x in jax.tree.leaves(p)])
    tmp.replace(path)


def restore(path):
    spec = jax.tree.structure(init(0, "Random")["enc"])
    with np.load(path, allow_pickle=False) as f:
        return spec.unflatten([j.asarray(f[k]) for k in f.files])


def build(m, epochs):
    total = epochs * STEPS
    sched = optax.warmup_cosine_decay_schedule(
        0.00005, 0.0005, STEPS * 2, total, 0.00002
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.01)
    )

    @jax.jit
    def epoch(carry, train, labels, indices, keys, anchor):
        def step(carry, xs):
            p, t, aux, optimizer, i = carry
            idx, key = xs

            def fn(w):
                return loss(
                    m, w, t, anchor, aux, train[idx], key, i, total, labels[idx]
                )

            (value, aux), grad = jax.value_and_grad(fn, has_aux=True)(p)
            update, optimizer = tx.update(grad, optimizer, p)
            p = optax.apply_updates(p, update)
            if m in EMA:
                t = optax.incremental_update(
                    p, t, 0.002 + 0.019 * (1 + j.cos(j.pi * i / total))
                )
            return (p, t, aux, optimizer, i + 1), value

        return lax.scan(step, carry, (indices, keys))

    return tx, epoch


@jax.jit
def cluster(p, train, key):
    def extract(x):
        return encode(p, tokens(x.astype(j.float32) / 127.5 - 1)).mean(1)

    x = lax.map(extract, train.reshape(-1, 12, 96, 96, 3)).reshape(-1, D)
    x = norm(x - x.mean(0))
    centers = x[r.permutation(key, len(x))[:64]]
    for _ in range(8):
        idx = j.argmax(x @ centers.T, 1)
        centers = norm(nn_sum(x, idx))
    return idx


def nn_sum(x, idx):
    return jax.nn.one_hot(idx, 64).T @ x


def run(a):
    train = j.asarray(np.load(a.data)["train"])
    assert train.shape == (2148, 96, 96, 3)
    root = a.out
    root.mkdir(exist_ok=True, parents=True)
    print(jax.devices()[0].device_kind, DT, flush=True)
    for m in a.methods:
        tx, epoch = build(m, a.epochs)
        for seed in a.seeds:
            path = root / f"{m}-{seed}"
            path.mkdir(exist_ok=True)
            info = path / "training.json"
            if info.exists():
                assert json.loads(info.read_text())["epochs"] == a.epochs
                continue
            p = init(seed, m)
            anchor = p
            aux = j.zeros((1024, D)) if m == "MoCo" else j.zeros(64)
            carry = (p, p, aux, tx.init(p), j.array(0))
            rng = np.random.default_rng(seed)
            labels = j.zeros(len(train), j.int32)
            keys = r.split(r.key(seed + 1000), a.epochs * STEPS).reshape(
                a.epochs, STEPS
            )
            history = []
            start = time.perf_counter()
            for e in range(a.epochs):
                idx = rng.permutation(len(train))[: B * STEPS].reshape(STEPS, B)
                now = time.perf_counter()
                if m == "DeepCluster" and e % 4 == 0:
                    labels = cluster(carry[0]["enc"], train, r.fold_in(r.key(seed), e))
                if m == "DINOv3" and e == a.epochs // 2:
                    anchor = carry[1]
                carry, values = epoch(carry, train, labels, idx, keys[e], anchor)
                value = float(values.mean())
                if not np.isfinite(value):
                    raise FloatingPointError((m, seed, e))
                duration = time.perf_counter() - now
                history.append([e + 1, value, duration])
                if (e + 1) % 4 == 0 or e + 1 == a.epochs:
                    save(path / f"{e + 1}.npz", carry[0]["enc"])
                if e == 0 or (e + 1) % 8 == 0:
                    print(
                        m,
                        seed,
                        e + 1,
                        round(value, 5),
                        round(duration, 3),
                        round(time.perf_counter() - start, 2),
                        flush=True,
                    )
            tmp = info.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(
                        method=m,
                        seed=seed,
                        epochs=a.epochs,
                        history=history,
                        device=jax.devices()[0].device_kind,
                        jax=jax.__version__,
                        optax=optax.__version__,
                        params=sum(x.size for x in jax.tree.leaves(p["enc"])),
                    ),
                    allow_nan=False,
                )
            )
            tmp.replace(info)
    print("PRETRAINED", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--out", type=Path, default=Path("data/checkpoints"))
    ap.add_argument("--data", default="data/bench96.npz")
    run(ap.parse_args())
