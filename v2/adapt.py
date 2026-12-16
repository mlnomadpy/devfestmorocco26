"""Matched-label adaptation. Test and external labels only enter the final scorer."""

from pathlib import Path
import time, json, argparse
import jax
import numpy as np
import optax
from jax import lax, numpy as j, random as r, nn
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
from scipy.special import softmax
from scipy.spatial.distance import pdist
from scipy.stats import entropy
from benchmark import sample
from .pretrain import SEEDS, restore
from .loss import METHODS
from .model import init, encode, pool, tokens, view, D

BUDGETS = (32, 128, 512)
BASE = ["Random", "Supervised", "FixMatch", "Paired", "Dense"]
FT_STEPS = 256


def score(s, external):
    val = s[:460]
    yv = np.arange(460) % 2
    fp, _, th = roc_curve(yv, val, drop_intermediate=False)
    cut = th[fp <= 0.05][-1]
    # Tied top probabilities may make the all-negative ROC point the only valid one.
    if np.isposinf(cut):
        assert np.isfinite(s).all() and np.max(s) <= 1.0
        cut = 2.0
    out = dict(
        validation=roc_auc_score(yv, val), threshold=float(cut), scores=s.tolist()
    )
    for split, p, y in [
        ("test", s[460:918], np.arange(458) % 2),
        ("external", s[918:], external),
    ]:
        out[split] = dict(
            auc=roc_auc_score(y, p),
            ap=average_precision_score(y, p),
            recall=float((p[y == 1] >= cut).mean()),
            fpr=float((p[y == 0] >= cut).mean()),
        )
    return out


@jax.jit
def features(p, x):
    return pool(encode(p, tokens(x.astype(j.float32) / 127.5 - 1)))


def batches(fn, p, x):
    x = np.pad(x, ((0, -len(x) % 64), (0, 0), (0, 0), (0, 0)))
    return np.concatenate([np.asarray(fn(p, b)) for b in x.reshape(-1, 64, 96, 96, 3)])


@jax.jit
def probe(bank, labels, x):
    mean = bank.mean(0)
    scale = bank.std(0) + 1e-5
    data = (bank - mean) / scale

    def loss(w):
        return (
            optax.sigmoid_binary_cross_entropy(data @ w[:-1] + w[-1], labels).mean()
            + 0.01 * j.square(w[:-1]).sum()
        )

    # Hessian upper bound for a stable gradient step even for highly correlated channels.
    rate = 1 / (0.25 * (1 + j.square(data).sum() / len(data)) + 0.02)
    w = lax.fori_loop(
        0, 1000, lambda _, w: w - rate * jax.grad(loss)(w), j.zeros(bank.shape[1] + 1)
    )
    return nn.sigmoid((x - mean) / scale @ w[:-1] + w[-1])


def unit(z):
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)


def diagnostics(z, aug):
    u = unit(z)
    singular = np.linalg.svd(z, compute_uv=False)
    return dict(
        rank=float(np.exp(entropy(singular))),
        alignment=float(np.square(u - unit(aug)).sum(1).mean()),
        uniformity=float(np.log(np.exp(-2 * pdist(u, "sqeuclidean")).mean())),
    )


def frozen(enc, train, test, ids, ext):
    z = batches(features, enc, np.concatenate([train[ids], test, test[:460, :, ::-1]]))
    bank, x, aug = z[:512], z[512:1480], z[1480:1940]
    diag = diagnostics(x[:460], aug)
    sim = unit(x[460:918]) @ unit(bank).T
    result = {}
    for b in BUDGETS:
        y = ids[:b] % 2
        rec = score(np.asarray(probe(bank[:b], y, x)), ext)
        order = sim[:, :b].argsort(1)[:, -20:]
        votes = (
            softmax(np.take_along_axis(sim, order, axis=1) / 0.07, axis=1) * y[order]
        ).sum(1)
        rec["knn"] = roc_auc_score(np.arange(458) % 2, votes)
        result[b] = rec
    return dict(diagnostics=diag, budgets=result)


def logits(p, x, dense):
    h = encode(p["enc"], x)
    if dense:
        return (h @ p["head"][:D]) + p["bias"]
    # Smooth, differentiable local evidence plus global context.
    rep = j.concatenate(
        [
            h.mean(1),
            jax.scipy.special.logsumexp(h * 3, axis=1) / 3 - j.log(h.shape[1]) / 3,
        ],
        -1,
    )
    return rep @ p["head"] + p["bias"]


def make_train(mode):
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            optax.warmup_cosine_decay_schedule(0.00002, 0.0004, 16, FT_STEPS, 0.00001),
            weight_decay=0.01,
        ),
    )
    dense = mode == "Dense"

    @jax.jit
    def infer(p, x):
        raw = logits(p, tokens(x.astype(j.float32) / 127.5 - 1), dense)
        if dense:
            return lax.top_k(nn.sigmoid(raw), 8)[0].mean(1)
        return nn.sigmoid(raw)

    @jax.jit
    def block(carry, train, idx, keys):
        def step(carry, inputs):
            p, state = carry
            ids, key = inputs
            k1, k2, k3 = r.split(key, 3)
            images = train[ids]
            y = ids % 2
            a = view(images, k1)
            if mode in ("Paired", "Dense"):
                pairs = images.reshape(16, 2, 96, 96, 3)
                pairs = j.where(
                    r.bernoulli(k1, shape=(16, 1, 1, 1, 1)), pairs[:, :, :, ::-1], pairs
                )
                pairs = j.where(
                    r.bernoulli(k2, shape=(16, 1, 1, 1, 1)), pairs[:, :, ::-1], pairs
                )
                a = tokens(pairs.reshape(-1, 96, 96, 3).astype(j.float32) / 127.5 - 1)
                delta = j.any(
                    a[1::2].reshape(16, 144, 64, 3) != a[::2].reshape(16, 144, 64, 3),
                    axis=-1,
                ).mean(-1)
                target = j.stack([j.zeros_like(delta), delta], 1).reshape(-1, 144)

            def fn(p):
                raw = logits(p, a, dense)
                if dense:
                    return (
                        8 * target * nn.softplus(-raw) + (1 - target) * nn.softplus(raw)
                    ).mean(), j.array(0.0)
                value = optax.sigmoid_binary_cross_entropy(raw, y).mean()
                accepted = j.array(0.0)
                if mode == "Paired":
                    value += nn.softplus(raw[::2] - raw[1::2]).mean()
                if mode == "FixMatch":
                    unlabeled = train[r.randint(k2, (32,), 0, len(train))]
                    weak = lax.stop_gradient(
                        nn.sigmoid(logits(p, view(unlabeled, k3, False), False))
                    )
                    strong = logits(p, view(unlabeled, k3, True), False)
                    keep = j.maximum(weak, 1 - weak) >= 0.95
                    value += (
                        keep
                        * optax.sigmoid_binary_cross_entropy(
                            strong, (weak > 0.5).astype(j.float32)
                        )
                    ).mean()
                    accepted = keep.mean()
                return value, accepted

            (value, accepted), grad = jax.value_and_grad(fn, has_aux=True)(p)
            update, state = tx.update(grad, state, p)
            return (optax.apply_updates(p, update), state), (value, accepted)

        return lax.scan(step, carry, (idx, keys))

    return tx, block, infer


def fit(enc, train, test, ids, seed, mode, ext, trainer):
    tx, block, infer = trainer
    p = dict(
        enc=enc, head=r.normal(r.key(seed + 4), (2 * D,)) * 0.01, bias=j.array(0.0)
    )
    carry = (p, tx.init(p))
    rng = np.random.default_rng(seed)
    if mode in ("Paired", "Dense"):
        base = ids[: len(ids) // 2] // 2 * 2
        order = np.stack(
            [rng.permutation(base) for _ in range(FT_STEPS * 32 // len(ids))]
        )
        idx = np.stack([order, order + 1], -1).reshape(-1, 32)
    else:
        idx = np.stack(
            [rng.permutation(ids) for _ in range(FT_STEPS * 32 // len(ids))]
        ).reshape(-1, 32)
    keys = r.split(r.key(seed + 4000), FT_STEPS)
    hist = []
    best = -1
    start = time.perf_counter()
    for pos in range(0, FT_STEPS, 64):
        carry, (loss, accepted) = block(
            carry, train, idx[pos : pos + 64], keys[pos : pos + 64]
        )
        val = batches(infer, carry[0], test[:460])[:460]
        auc = roc_auc_score(np.arange(460) % 2, val)
        hist.append([pos + 64, float(loss.mean()), float(auc), float(accepted.mean())])
        if auc > best:
            chosen = carry[0]
            best = auc
            step = pos + 64
    result = score(batches(infer, chosen, test)[: len(test)], ext)
    result.update(history=hist, step=step, seconds=time.perf_counter() - start)
    return result


def timing(training):
    # Seed 11 pays compilation. Integrate the two warm runs at each prefix
    # so late extra work (e.g. Gram anchoring) does not inflate early cost.
    durations = np.asarray([[t for _, _, t in s["history"]] for s in training[1:]])
    return np.median(np.cumsum(durations, axis=1), axis=0)


def time_match(training, budget=6.0):
    times = timing(training)
    eligible = np.flatnonzero(times[3::4] <= budget)
    if not len(eligible):
        raise ValueError("Time budget shorter than one checkpoint interval")
    epoch = int((eligible[-1] + 1) * 4)
    return epoch, float(times[epoch - 1] / epoch)


def main(args):
    data = dict(np.load(args.data))
    train = data["train"]
    dev_train = j.asarray(train)
    test = np.concatenate([data[k] for k in ("val", "test", "external")])
    ext = data["labels"]
    assert test.shape == (968, 96, 96, 3)
    trainers = {m: make_train(m) for m in BASE[1:]}
    args.out.mkdir(exist_ok=True, parents=True)
    for m in args.methods:
        training = []
        if m in METHODS:
            for seed in SEEDS:
                training.append(
                    json.loads(
                        (args.checkpoints / f"{m}-{seed}" / "training.json").read_text()
                    )
                )
            epoch, cost = time_match(training)
        for i, seed in enumerate(SEEDS):
            dest = args.out / f"{m}-{seed}.json"
            if dest.exists():
                continue
            ids = sample(len(train), seed)[:512]
            result = dict(
                method=m,
                seed=seed,
                device=jax.devices()[0].device_kind,
                jax=jax.__version__,
            )
            if m in METHODS:
                path = args.checkpoints / f"{m}-{seed}"
                full = training[i]["epochs"]
                enc = restore(path / f"{full}.npz")
                result.update(
                    training=training[i],
                    matched_epoch=epoch,
                    matched_seconds=epoch * cost,
                    full_seconds=float(timing(training)[-1]),
                )
                result["matched"] = frozen(
                    restore(path / f"{epoch}.npz"), train, test, ids, ext
                )
            else:
                enc = init(seed, m)["enc"]
            if m == "Random" or m in METHODS:
                result["frozen"] = frozen(enc, train, test, ids, ext)
            if m != "Random":
                mode = "Supervised" if m in METHODS else m
                result["tuned"] = {}
                for b in BUDGETS:
                    result["tuned"][b] = fit(
                        enc, dev_train, test, ids[:b], seed, mode, ext, trainers[mode]
                    )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False))
            tmp.replace(dest)
            print("Scored", m, seed, flush=True)
    print("EVALUATED", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bench96.npz")
    ap.add_argument("--out", type=Path, default=Path("results/v2"))
    ap.add_argument("--checkpoints", type=Path, default=Path("data/checkpoints"))
    ap.add_argument(
        "--methods", nargs="+", choices=BASE + METHODS, default=BASE + METHODS
    )
    main(ap.parse_args())
