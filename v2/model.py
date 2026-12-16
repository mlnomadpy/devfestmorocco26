"""Shared local + global encoder. NHWC images are patchified without interpolation."""

import numpy as np
import jax
import jax.numpy as j
from jax import nn, random as r, lax

D = 128
N = 144
DT = (
    (j.float16 if "T4" in jax.devices()[0].device_kind else j.bfloat16)
    if jax.default_backend() == "gpu"
    else j.float32
)


def init(seed, method):
    rng = np.random.default_rng(seed)

    def w(*shape):
        return j.asarray(
            rng.standard_normal(shape, dtype=np.float32)
            / np.sqrt(float(np.prod(shape[:-1]))),
            j.float32,
        )

    enc = dict(
        stem=w(192, D),
        pos=w(N, D) * 0.1,
        mask=w(1, D),
        time=w(1, D),
        blocks=tuple((w(3, 3, D, D), w(3, 3, D, D)) for _ in range(3)),
        attn=(w(D, D * 3), w(D, D)),
        ff=(w(D, D * 3), w(D * 3, D)),
    )
    p = dict(
        enc=enc,
        proj=(w(D, D * 2), w(D * 2, D)),
        pred=(w(D, D * 2), w(D * 2, D)),
        dec=(w(D, D * 2), w(D * 2, 192)),
        proto=w(D, 64),
        tags=w(64, D),
        bias=j.array(-4.0),
    )
    if method == "GAN":
        p["gen"] = (w(64, 512), w(512, 6 * 6 * 64), w(64, 4 * 192))
    return p


def tokens(x):
    return (
        x.reshape(-1, 12, 8, 12, 8, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, N, 192)
    )


def linear(x, w):
    return (x.astype(DT) @ w.astype(DT)).astype(j.float32)


def mlp(x, w):
    return linear(nn.gelu(linear(x, w[0])), w[1])


def norm(x):
    return x * lax.rsqrt(j.sum(x * x, -1, keepdims=True) + 1e-6)


def std(x, axis=-1):
    return (x - x.mean(axis, keepdims=True)) * lax.rsqrt(
        x.var(axis, keepdims=True) + 1e-5
    )


def conv(x, w):
    return lax.conv_general_dilated(
        x.astype(DT),
        w.astype(DT),
        (1, 1),
        "SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    ).astype(j.float32)


def encode(p, x, mask=None, time=None, average=False):
    h = linear(x, p["stem"])
    if mask is not None:
        h = j.where(mask[..., None], p["mask"], h)
    if time is not None:
        h = h + time * p["time"]
    h = (h + p["pos"]).reshape(-1, 12, 12, D)
    states = []
    for a, b in p["blocks"]:
        h = h + 0.5 * conv(nn.gelu(conv(std(h), a)), b)
        states.append(h.reshape(-1, N, D))
    h = states[-1]
    a, b = p["attn"]
    q, k, v = j.split(linear(std(h), a).reshape(-1, N, 3, 4, 32), 3, axis=2)
    y = nn.dot_product_attention(*(t.squeeze(2).astype(DT) for t in (q, k, v)))
    h = h + linear(y.reshape(-1, N, D), b)
    h = std(h + mlp(std(h), p["ff"]))
    if average:
        return (std(states[-2]) + std(states[-1]) + h) / 3
    return h


def view(images, key, strong=True):
    a, b, c, d = r.split(key, 4)
    shape = (len(images), 1, 1, 1)
    x = j.where(r.bernoulli(a, shape=shape), images[:, :, ::-1], images)
    x = j.where(r.bernoulli(b, shape=shape), x[:, ::-1], x)
    x = x.astype(j.float32) / 127.5 - 1
    if strong:
        x = j.clip(
            x * r.uniform(c, shape, minval=0.75, maxval=1.25)
            + r.uniform(d, shape[:-1] + (3,), minval=-0.15, maxval=0.15),
            -1,
            1,
        )
    return tokens(x)


def pool(z):
    # Keep the strongest 5% of spatial responses alongside the global descriptor.
    return j.concatenate([z.mean(1), lax.top_k(z.swapaxes(1, 2), 8)[0].mean(-1)], -1)
