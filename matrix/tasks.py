"""Objective adaptations on native-grid ResNet-18 and ViT-Tiny/16."""

import jax
import jax.numpy as j
import numpy as np
import optax
from jax import lax, nn
from jax import random as r

from objectives import METHODS  # noqa: F401
from scale.models import dense, encoder
from scale.train import augment
from v2.loss import (
    EMA,  # noqa: F401
    norm,
    reg,
    std,
)

stop = lax.stop_gradient
ce = optax.softmax_cross_entropy_with_integer_labels


def init_heads(arch, m, seed):
    rng = np.random.default_rng(seed + 301)

    def w(x, y):
        return (
            j.asarray(rng.standard_normal((x, y)), j.float32) / np.sqrt(float(x)),
            j.zeros(y),
        )

    d = 512 if arch == "resnet18" else 192
    n = 4 if arch == "resnet18" else 1
    heads = {
        "local": w(d, 128 * n),
        "global": w(d, 128),
        "proj": (w(128, 512), w(512, 128)),
        "pred": (w(128, 256), w(256, 128)),
        "proto": w(128, 64),
        "tags": w(64, 128),
        "bias": j.array(-4.0),
        "time": w(1, 128),
    }
    if m in ("MAE", "AE", "DDPM"):
        heads["dec"] = (w(128, 256), w(256, 768))
    if m == "GAN":
        heads["gen"] = (w(64, 512), w(512, 36 * 64), w(64, 768))
    return heads


def patches(x):
    return (
        x.reshape(-1, 6, 16, 6, 16, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 36, 768)
    )


def unpatch(x):
    return (
        x.reshape(-1, 6, 6, 16, 16, 3)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(-1, 96, 96, 3)
    )


def masks(m, k, n):
    if m in ("I-JEPA", "V-JEPA"):
        ij = r.randint(k, (n, 2, 1), 0, 4)
        i = j.arange(36) // 6 - ij[:, 0]
        q = j.arange(36) % 6 - ij[:, 1]
        return (i >= 0) & (q >= 0) & (i < 3) & (q < 3)
    return r.permutation(
        k, j.broadcast_to(j.arange(36), (n, 36)), axis=1, independent=True
    ) < (27 if m == "MAE" else 18)


def mlp(x, params):
    return dense(nn.gelu(dense(x, params[0])), params[1])


def sinkhorn(logits):
    q = nn.softmax(logits / 0.05)
    for _ in range(4):
        q = q / (q.sum(0) + 1e-8)
        q = q / (q.sum(1, keepdims=True) + 1e-8)
    return stop(q)


def objective(
    arch,
    m,
    w,
    stats,
    teacher,
    anchor,
    state,
    images,
    key,
    step,
    total,
    labels,
    augment_fn=augment,
):
    ka, kb, km, kn = r.split(key, 4)
    n = len(images)
    ids = j.arange(n)
    a = augment_fn(images, ka)
    b = augment_fn(images, kb)
    mask = masks(m, km, n)
    raw = patches(a)
    hidden = unpatch(j.where(mask[..., None], 0.0, raw))
    h = w[1]

    def run(params, s, x, train):
        enc, heads = params
        grid, pooled, new = encoder(arch)(enc, s, x, train)
        local = dense(grid, heads["local"])
        if arch == "resnet18":
            local = local.reshape(-1, 3, 3, 2, 2, 128).transpose(0, 1, 3, 2, 4, 5)
        return std(local.reshape(-1, 36, 128)), dense(pooled, heads["global"]), new

    def teach(x):
        # Batch moments on current teacher views, never update student statistics here.
        return run(teacher, stats, x, True)[:2]

    def masked(y):
        return (mask * y).sum() / mask.sum()

    def soft(t, p):
        return -(stop(t) * nn.log_softmax(p)).sum(-1)

    def project(heads, z):
        return mlp(z, heads["proj"])

    if m == "GAN":
        g = h["gen"]
        fake = unpatch(
            j.tanh(
                dense(
                    nn.gelu(mlp(r.normal(kn, (n, 64)), g[:2]).reshape(n, 36, 64)), g[2]
                )
            )
        )

        def discriminate(weights, s, x):
            _, z, new = run(weights, s, x, True)
            return dense(z, weights[1]["proto"])[:, 0], new

        real, s = discriminate(w, stats, a)
        disc, s = discriminate(w, s, stop(fake))
        gen, _ = discriminate(jax.tree.map(stop, w), stats, fake)
        return (nn.softplus(-real) + nn.softplus(disc) + nn.softplus(-gen)).mean(), (
            s,
            state,
        )
    if m == "DDPM":
        time = r.uniform(km, (n, 1, 1), minval=0.001, maxval=0.999)
        noise = r.normal(kn, raw.shape)
        noisy = unpatch(j.cos(time * j.pi / 2) * raw + j.sin(time * j.pi / 2) * noise)
        z, _, s = run(w, stats, noisy, True)
        return j.square(mlp(z + dense(time, h["time"]), h["dec"]) - noise).mean(), (
            s,
            state,
        )
    if m in ("AE", "MAE", "BEiT", "4M", "4M-21"):
        z, _, s = run(w, stats, a if m == "AE" else hidden, True)
        if m == "AE":
            value = j.square(mlp(z, h["dec"]) - raw).mean()
        elif m == "MAE":
            value = masked(j.square(mlp(z, h["dec"]) - std(raw)).mean(-1))
        else:
            rgb = raw.reshape(n, 36, 256, 3)
            color = (
                j.clip(((rgb.mean(2) + 1) * 2).astype(j.int32), 0, 3)
                * j.array([16, 4, 1])
            ).sum(-1)
            texture = j.clip((rgb.std(2).mean(-1) * 16).astype(j.int32), 0, 15)
            c = masked(ce(dense(z, h["proto"]), color))
            t = masked(ce(mlp(z, h["pred"])[..., :16], texture))
            value = {"BEiT": c, "4M": t, "4M-21": (t + c) / 2}[m]
        return value, (s, state)
    if m in ("I-JEPA", "data2vec", "V-JEPA"):
        z, _, s = run(w, stats, hidden, True)
        target = a if m != "V-JEPA" else j.concatenate([a[:, :, 16:], a[:, :, -16:]], 2)
        y, _ = teach(target)
        if m == "data2vec":
            # Ensemble consistent features across photometric views.
            y2, _ = teach(j.clip(a * 1.15, -1, 1))
            y = (y + y2) / 2
        diff = mlp(z, h["pred"]) - stop(y)
        return masked(
            (j.abs(diff) if m == "V-JEPA" else optax.huber_loss(diff)).mean(-1)
        ), (s, state)
    if m in ("DINO", "iBOT", "DINOv2", "DINOv3"):

        def prot(heads, z):
            return norm(project(heads, z)) @ norm(heads["proto"][0].T).T

        za, u, s = run(w, stats, a if m == "DINO" else hidden, True)
        _, v = teach(b)
        q = prot(teacher[1], v)
        value = soft(nn.softmax((q - state) / 0.05), prot(h, u) / 0.1).mean()
        if m != "DINO":
            t, _ = teach(a)
            value += masked(
                soft(
                    nn.softmax((prot(teacher[1], t) - state) / 0.05), prot(h, za) / 0.1
                )
            )
        if m in ("DINOv2", "DINOv3"):
            f = norm(u)
            value -= (
                0.05
                * j.log(
                    j.maximum((2 - 2 * f @ f.T + 10 * j.eye(n)).min(1), 1e-6)
                ).mean()
            )
        if m == "DINOv3":

            def gram(params):
                z = norm(run(params, stats, a, True)[0])
                return z @ z.swapaxes(1, 2)

            value += lax.cond(
                step >= total // 2,
                lambda: j.square(gram(w) - gram(anchor)).mean(),
                lambda: j.array(0.0),
            )
        return value, (s, 0.9 * state + 0.1 * q.mean(0))
    _, z, s = run(w, stats, a, True)
    if m == "DeepCluster":
        return ce(dense(z, h["proto"]), labels).mean(), (s, state)
    u = project(h, z)
    if m in ("CLIP", "ALIGN", "SigLIP"):
        rgb = raw.reshape(n, 36, 256, 3).mean(2)
        code = (
            j.clip(((rgb + 1) * 2).astype(j.int32), 0, 3) * j.array([16, 4, 1])
        ).sum(-1)
        freq = nn.one_hot(code, 64).mean(1)
        if m == "ALIGN":
            freq = j.where(r.bernoulli(kn, 0.2, (n, 1)), j.roll(freq, 1, axis=0), freq)
        logits = norm(u) @ norm(dense(freq, h["tags"])).T / 0.07
        if m == "SigLIP":
            return nn.softplus((1 - 2 * j.eye(n)) * (logits + h["bias"])).sum() / n, (
                s,
                state,
            )
        return (ce(logits, ids) + ce(logits.T, ids)).mean() / 2, (s, state)
    if m == "MoCo":
        keys = j.concatenate([norm(project(teacher[1], teach(b)[1])), state])
        logits = norm(u) @ keys.T / 0.2
        return ce(
            j.where(j.arange(len(keys)) < (step + 1) * n, logits, -1e6), ids
        ).mean(), (s, keys[:1024])
    _, zb, s = run(w, s, b, True)
    v = project(h, zb)
    if m == "VICReg":
        return 25 * j.square(u - v).mean() + reg(u) + reg(v), (s, state)
    u, v = std(u, 0), std(v, 0)
    if m == "SimCLR":
        f = norm(j.concatenate([u, v]))
        i = j.arange(2 * n)
        value = ce(f @ f.T / 0.2 - 1e4 * j.eye(2 * n), (i + n) % (2 * n)).mean()
    elif m in ("BYOL", "SimSiam"):
        ta, tb = (
            (std(project(teacher[1], teach(x)[1]), 0) for x in (a, b))
            if m == "BYOL"
            else (u, v)
        )

        def sim(x, y):
            return (norm(mlp(x, h["pred"])) * stop(norm(y))).sum(-1).mean()

        value = 1 - (sim(u, tb) + sim(v, ta)) / 2
    elif m == "BarlowTwins":
        c = u.T @ v / n
        value = (
            j.square(j.diag(c) - 1).sum() + 0.005 * j.square(c * (1 - j.eye(128))).sum()
        )
    elif m == "SwAV":
        p, q = [norm(x) @ norm(h["proto"][0].T).T for x in (u, v)]
        value = (soft(sinkhorn(p), q / 0.1) + soft(sinkhorn(q), p / 0.1)).mean() / 2
    else:
        raise ValueError(m)
    return value, (s, state)
