"""Objective families. See V2.md for surrogate targets and scope."""

import jax
import jax.numpy as j
import optax
from jax import nn, random as r, lax
from objectives import METHODS as METHODS
from .model import D, N, encode, view, mlp, norm, std, linear

EMA = {
    "BYOL",
    "MoCo",
    "DINO",
    "iBOT",
    "DINOv2",
    "DINOv3",
    "I-JEPA",
    "V-JEPA",
    "data2vec",
}
stop = lax.stop_gradient
ce = optax.softmax_cross_entropy_with_integer_labels


def mask_for(m, key, b):
    if m in ("I-JEPA", "V-JEPA"):
        # A contiguous target block, sampled separately for each image.
        ij = r.randint(key, (b, 2, 1), 0, 6)
        ii = j.arange(N) // 12 - ij[:, 0]
        jj = j.arange(N) % 12 - ij[:, 1]
        return (ii >= 0) & (ii < 7) & (jj >= 0) & (jj < 7)
    order = r.permutation(
        key, j.broadcast_to(j.arange(N), (b, N)), axis=1, independent=True
    )
    return order < (108 if m == "MAE" else 72)


def codes(x):
    rgb = x.reshape(*x.shape[:2], 64, 3)
    color = (
        j.clip(((rgb.mean(2) + 1) * 2).astype(j.int32), 0, 3) * j.array([16, 4, 1])
    ).sum(-1)
    tex = j.clip((rgb.std(2).mean(-1) * 16).astype(j.int32), 0, 15)
    return color, tex


def reg(x):
    cov = j.cov(x.T)
    return (
        25 * nn.relu(1 - j.sqrt(j.diag(cov) + 1e-4)).mean()
        + j.square(cov * (1 - j.eye(D))).sum() / D
    )


def loss(m, p, t, anchor, state, images, key, step, total, labels):
    ka, kb, km, kn = r.split(key, 4)
    B = len(images)
    ids = j.arange(B)
    a = view(images, ka)
    b = view(images, kb)
    mask = mask_for(m, km, B)

    def hidden(x):
        return (mask * x).sum() / mask.sum()

    def z(w, y):
        return encode(w["enc"], y).mean(1)

    def project(w, y):
        return mlp(z(w, y), w["proj"])

    def soft(x, y):
        return -(stop(x) * nn.log_softmax(y)).sum(-1)

    if m == "AE":
        return j.square(mlp(encode(p["enc"], a), p["dec"]) - a).mean(), state
    if m == "GAN":
        u = mlp(r.normal(kn, (B, 64)), p["gen"][:2]).reshape(B, 6, 6, 64)
        fake = (
            j.tanh(linear(nn.gelu(u), p["gen"][2]))
            .reshape(B, 6, 6, 2, 2, 192)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(B, N, 192)
        )

        def score(w, x):
            return (z(w, x) @ w["proto"])[:, 0]

        d = nn.softplus(-score(p, a)) + nn.softplus(score(p, stop(fake)))
        g = nn.softplus(-score(jax.tree.map(stop, p), fake))
        return (d + g).mean(), state
    if m == "DDPM":
        time = r.uniform(km, (B, 1, 1), minval=0.001, maxval=0.999)
        eps = r.normal(kn, a.shape)
        noisy = j.cos(time * j.pi / 2) * a + j.sin(time * j.pi / 2) * eps
        return j.square(
            mlp(encode(p["enc"], noisy, time=time), p["dec"]) - eps
        ).mean(), state
    if m in ("MAE", "BEiT", "4M", "4M-21"):
        h = encode(p["enc"], a, mask)
        if m == "MAE":
            return hidden(j.square(mlp(h, p["dec"]) - std(a)).mean(-1)), state
        color, texture = codes(a)
        c = hidden(ce(h @ p["proto"], color))
        tx = hidden(ce(mlp(h, p["pred"])[..., :16], texture))
        return {"BEiT": c, "4M": tx, "4M-21": (c + tx) / 2}[m], state
    if m in ("I-JEPA", "data2vec", "V-JEPA"):
        target = a
        if m == "V-JEPA":
            grid = a.reshape(-1, 12, 12, 192)
            target = j.concatenate([grid[:, :, 1:], grid[:, :, -1:]], axis=2).reshape(
                a.shape
            )
        y = encode(t["enc"], target, average=m == "data2vec")
        diff = mlp(encode(p["enc"], a, mask), p["pred"]) - stop(y)
        return hidden(
            (j.abs(diff) if m == "V-JEPA" else optax.huber_loss(diff)).mean(-1)
        ), state
    if m == "DeepCluster":
        return ce(z(p, a) @ p["proto"], labels).mean(), state
    if m in ("CLIP", "ALIGN", "SigLIP"):
        c, _ = codes(a)
        freq = nn.one_hot(c, 64).mean(1)
        if m == "ALIGN":
            freq = j.where(r.bernoulli(kn, 0.2, (B, 1)), j.roll(freq, 1, axis=0), freq)
        logits = norm(project(p, a)) @ norm(freq @ p["tags"]).T / 0.07
        if m == "SigLIP":
            return nn.softplus(
                (1 - 2 * j.eye(B)) * (logits + p["bias"])
            ).sum() / B, state
        return (ce(logits, ids) + ce(logits.T, ids)).mean() / 2, state
    if m in ("DINO", "iBOT", "DINOv2", "DINOv3"):

        def logits(w, h):
            return norm(mlp(h, w["proj"])) @ norm(w["proto"].T).T

        ha = encode(p["enc"], a, None if m == "DINO" else mask)
        hb = encode(t["enc"], b)
        q = logits(t, hb.mean(1))
        out = soft(nn.softmax((q - state) / 0.05), logits(p, ha.mean(1)) / 0.1).mean()
        if m != "DINO":
            patch = logits(t, encode(t["enc"], a))
            out += hidden(soft(nn.softmax((patch - state) / 0.05), logits(p, ha) / 0.1))
        if m in ("DINOv2", "DINOv3"):
            h = norm(ha.mean(1))
            dist = 2 - 2 * h @ h.T + 10 * j.eye(B)
            out -= 0.05 * j.log(j.maximum(dist.min(1), 1e-6)).mean()
        if m == "DINOv3":

            def gram(w):
                h = norm(encode(w["enc"], a))
                return h @ h.swapaxes(1, 2)

            out += lax.cond(
                step >= total // 2,
                lambda: j.square(gram(p) - gram(anchor)).mean(),
                lambda: j.array(0.0),
            )
        return out, 0.9 * state + 0.1 * q.mean(0)
    u = project(p, a)
    if m == "MoCo":
        keys = j.concatenate([norm(project(t, b)), state])
        logits = norm(u) @ keys.T / 0.2
        return ce(
            j.where(j.arange(len(keys)) < (step + 1) * B, logits, -1e6), ids
        ).mean(), keys[:1024]
    v = project(p, b)
    if m == "VICReg":
        return 25 * j.square(u - v).mean() + reg(u) + reg(v), state
    u, v = std(u, 0), std(v, 0)
    if m == "SimCLR":
        h = norm(j.concatenate([u, v]))
        i = j.arange(2 * B)
        return ce(h @ h.T / 0.2 - j.eye(2 * B) * 1e4, (i + B) % (2 * B)).mean(), state
    if m in ("BYOL", "SimSiam"):
        ta, tb = (
            (std(project(t, a), 0), std(project(t, b), 0)) if m == "BYOL" else (u, v)
        )

        def sim(x, y):
            return (norm(mlp(x, p["pred"])) * stop(norm(y))).sum(-1).mean()

        return 1 - (sim(u, tb) + sim(v, ta)) / 2, state
    if m == "BarlowTwins":
        c = u.T @ v / B
        return j.square(j.diag(c) - 1).sum() + 0.005 * j.square(
            c * (1 - j.eye(D))
        ).sum(), state
    if m == "SwAV":

        def balance(h):
            q = nn.softmax(h / 0.05)
            for _ in range(4):
                q = q / (q.sum(0) + 1e-8)
                q = q / (q.sum(1, keepdims=True) + 1e-8)
            return q

        h, k = [norm(x) @ norm(p["proto"].T).T for x in (u, v)]
        return (soft(balance(h), k / 0.1) + soft(balance(k), h / 0.1)).mean() / 2, state
    raise ValueError(m)
