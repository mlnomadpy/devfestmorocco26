"""Full encoder sweep. Completion markers are written only after scoring."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import optax
from jax import lax, nn
from jax import numpy as j
from jax import random as r

from benchmark import sample
from scale import models, train
from v2.adapt import batches, diagnostics, probe, score

from .tasks import EMA, METHODS, init_heads, norm, objective

STEPS = 33
EPOCHS = 200


def dump(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(path)


def duration(a, field):
    return 400 if field and a == "vit_tiny" else EPOCHS


def build(a, m, *, field=False):
    total = STEPS * duration(a, field)
    peak = 0.0006 if a == "resnet18" else 0.0003
    schedule = optax.warmup_cosine_decay_schedule(
        0.02 * peak, peak, 330, total, 0.01 * peak
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())

    @jax.jit
    def epoch(carry, imgs, indices, keys, labels, anchor):
        def step(carry, inputs):
            w, stats, opt, t, state, i = carry
            idx, k = inputs

            if field:
                from field.augment import sample_images, view

                source = sample_images(imgs, idx, r.fold_in(k, 91))
            else:
                source = imgs[idx]
                view = train.augment

            def fn(p):
                return objective(
                    a,
                    m,
                    p,
                    stats,
                    t,
                    anchor,
                    state,
                    source,
                    k,
                    i,
                    total,
                    labels[idx],
                    augment_fn=view,
                )

            (loss, (stats, state)), g = jax.value_and_grad(fn, has_aux=True)(w)
            updates, opt = tx.update(g, opt, w)
            rate = schedule(i)

            def update(x, u):
                decay = (
                    0.05
                    if x.ndim >= 2
                    and (a == "resnet18" or x.ndim > 2 or x.shape[0] != 12)
                    else 0.0
                )
                return x - rate * (u + decay * x)

            w = jax.tree.map(update, w, updates)
            if m in EMA:
                t = optax.incremental_update(
                    w, t, 0.002 + 0.019 * (1 + j.cos(j.pi * i / total))
                )
            return (w, stats, opt, t, state, i + 1), loss

        return lax.scan(step, carry, (indices, keys))

    return tx, epoch


def extract(a):
    @jax.jit
    def features(enc, x):
        return models.encoder(a)(*enc, x.astype(j.float32) / 127.5 - 1, False)[1]

    return features


def cluster(z, seed):
    x = norm(j.asarray(z - z.mean(0)))
    centers = x[np.random.default_rng(seed).permutation(len(x))[:64]]
    for _ in range(10):
        idx = j.argmax(x @ centers.T, 1)
        centers = norm(nn.one_hot(idx, 64).T @ x)
    return idx


def frozen(enc, features, d, seed):
    ids = sample(2148, seed)[:512]
    images = np.concatenate(
        [d["train"][ids], d["val"], d["test"], d["external"], d["val"][:, :, ::-1]]
    )
    z = batches(features, enc, images)[: len(images)]
    bank, x, aug = z[:512], z[512:1480], z[1480:]
    result = {"diagnostics": diagnostics(x[:460], aug), "budgets": {}}
    for b in train.BUDGETS:
        result["budgets"][b] = score(
            np.asarray(probe(bank[:b], ids[:b] % 2, x)), d["labels"]
        )
    return result


def pretrain(
    a, m, seed, idxdata, images, features, trainer, folder, weight, *, field=False
):
    epochs = duration(a, field)
    info = folder / "pre.json"
    init, stats = models.init(a, seed)
    if info.exists() and weight.exists():
        if (
            hashlib.sha256(weight.read_bytes()).hexdigest()
            != json.loads(info.read_text())["sha256"]
        ):
            raise ValueError("corrupt encoder")
        return train.restore(weight, (init, stats))
    tx, epoch = trainer
    w = (init, init_heads(a, m, seed))
    state = j.zeros((1024, 128)) if m == "MoCo" else j.zeros(64)
    t = w if m in EMA else ()
    carry = (w, stats, tx.init(w), t, state, j.array(0, dtype=j.int32))
    anchor = t if m == "DINOv3" else ()
    labels = j.zeros(2148, j.int32)
    rng = np.random.default_rng(seed)
    keys = r.split(r.key(seed + 100), epochs * STEPS).reshape(epochs, STEPS)
    history = []
    start = time.monotonic()
    for e in range(epochs):
        if m == "DINOv3" and e == epochs // 2:
            anchor = carry[3]
        if m == "DeepCluster" and e % 5 == 0:
            z = batches(features, (carry[0][0], carry[1]), idxdata["train"])[:2148]
            labels = cluster(z, seed + e)
        indices = rng.permutation(2148)[: STEPS * 64].reshape(STEPS, 64)
        carry, values = epoch(carry, images, indices, keys[e], labels, anchor)
        value = float(values.mean())
        if not np.isfinite(value):
            raise FloatingPointError((a, m, seed, e))
        history.append([e + 1, value, time.monotonic() - start])
        if e == 0 or (e + 1) % 25 == 0:
            print("Epoch", a, m, seed, *history[-1], flush=True)
    enc = (carry[0][0], carry[1])
    digest = train.save(weight, enc)
    dump(
        info,
        {
            "arch": a,
            "method": m,
            "seed": seed,
            "sha256": digest,
            "epochs": epochs,
            "updates": STEPS * epochs,
            "history": history,
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "optax": optax.__version__,
            "dtype": str(models.DT),
        },
    )
    print("Encoder", folder, flush=True)
    return enc


def process(
    a, m, seed, folder, weights, images, data, features, trainer, ft, *, field=False
):
    folder.mkdir(parents=True, exist_ok=True)
    enc = pretrain(
        a,
        m,
        seed,
        data,
        images,
        features,
        trainer,
        folder,
        weights / (folder.name + ".npz"),
        field=field,
    )
    if not (folder / "frozen.json").exists():
        dump(folder / "frozen.json", frozen(enc, features, data, seed))
    args = SimpleNamespace(out=folder, weights=weights / folder.name, field=field)
    args.weights.mkdir(exist_ok=True)
    for b in reversed(train.BUDGETS):
        for mode in ["matched", "tuned"]:
            if not (folder / f"{a}-{seed}-{mode}-{b}.json").exists():
                train.fit(a, seed, mode, b, enc, ft, data, images, args)
    dump(folder / "done.json", {"method": m, "seed": seed, "arch": a})
    print("DONE", folder.name, flush=True)


def field_manifest(root, source):
    """Refuse mixed datasets or schedules in resumed grouped sweeps."""
    spec = {
        "data_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        "pretrain_epochs": {a: duration(a, True) for a in models.ARCHS},
        "adapt_epochs": {"resnet18": train.EPOCHS, "vit_tiny": 2 * train.EPOCHS},
        "redraw": True,
        "rotate": True,
    }
    root.mkdir(exist_ok=True, parents=True)
    path = root / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError(f"Grouped benchmark protocol changed in {root}")
    elif any(root.glob("*/pre.json")):
        raise ValueError("Existing grouped results lack a protocol manifest")
    else:
        dump(path, spec)


def run(args):
    field = getattr(args, "field", False)
    if field:
        args.data = "data/field96.npz"
        args.out = Path("results/field_matrix")
        args.weights = Path("data/field_matrix")
        field_manifest(args.out, args.data)
    data = dict(np.load(args.data))
    images = j.asarray(data["train"])
    args.weights.mkdir(exist_ok=True, parents=True)
    features = {a: extract(a) for a in args.arch}
    ft = {a: train.build(a, False, rotate=field, redraw=field) for a in args.arch}
    priority = [
        "MAE",
        "SimCLR",
        "I-JEPA",
        "DINO",
        "BYOL",
        "VICReg",
        "BEiT",
        "SimSiam",
        "MoCo",
        "AE",
        "DDPM",
        "iBOT",
        "DINOv2",
        "DINOv3",
        "BarlowTwins",
        "DeepCluster",
        "SwAV",
        "data2vec",
        "GAN",
        "V-JEPA",
        "CLIP",
        "SigLIP",
        "ALIGN",
        "4M",
        "4M-21",
    ]
    assert set(priority) == set(METHODS)
    skipped = set(args.skip.read_text().split()) if args.skip else set()
    # Reuse a single compiled training step across consecutive seeds.
    # Avoid retaining an unbounded cache of 50 executables.
    for m in sorted(args.methods, key=priority.index):
        for a in args.arch:
            trainer = None
            for seed in args.seeds:
                folder = args.out / f"{a}-{m}-{seed}"
                if folder.name in skipped or (folder / "done.json").exists():
                    continue
                if trainer is None:
                    trainer = build(a, m, field=field)
                print("START", folder.name, flush=True)
                process(
                    a,
                    m,
                    seed,
                    folder,
                    args.weights,
                    images,
                    data,
                    features[a],
                    trainer,
                    ft[a],
                    field=field,
                )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", choices=models.ARCHS, default=models.ARCHS)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--seeds", type=int, nargs="+", default=train.SEEDS)
    ap.add_argument("--data", default="data/bench96.npz")
    ap.add_argument("--weights", type=Path, default=Path("data/matrix"))
    ap.add_argument("--out", type=Path, default=Path("results/matrix"))
    ap.add_argument("--skip", type=Path)
    ap.add_argument(
        "--field",
        action="store_true",
        help="Use grouped splits and dynamic training views in isolated field directories",
    )
    run(ap.parse_args())
