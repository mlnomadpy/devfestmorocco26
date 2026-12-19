"""ImageNet-stem ResNet-18 and ViT-Tiny/16 for native 96px inputs."""

import jax
import jax.numpy as j
import numpy as np
from jax import lax, nn

ARCHS = ("resnet18", "vit_tiny")
DT = (
    j.float32
    if jax.default_backend() == "cpu"
    else (j.float16 if "T4" in jax.devices()[0].device_kind else j.bfloat16)
)


def init(arch, seed, *, width=192, patch=16, side=96):
    rng = np.random.default_rng(seed)

    def weight(shape, sd):
        return j.asarray(rng.normal(0, sd, shape), j.float32)

    def affine(c):
        return (j.ones(c), j.zeros(c))

    if arch == "resnet18":
        stats = []

        def layer(k, c, d):
            stats.append((j.zeros(d), j.ones(d)))
            return weight((k, k, c, d), np.sqrt(2 / (k * k * d))), affine(d)

        stem = layer(7, 3, 64)
        blocks = []
        c = 64
        for d in [64, 128, 256, 512]:
            for _ in range(2):
                blocks.append(
                    (layer(3, c, d), layer(3, d, d), layer(1, c, d) if c != d else None)
                )
                c = d
        return (stem, tuple(blocks)), tuple(stats)
    if arch != "vit_tiny":
        raise ValueError(arch)

    if width <= 0 or width % 3 or patch <= 0 or side <= 0 or side % patch:
        raise ValueError("Need three equal heads and patches that tile the input")
    count = (side // patch) ** 2 + 1

    def dense(c, d):
        return weight((12, c, d), 0.02), j.zeros((12, d))

    def ln():
        return j.ones((12, width)), j.zeros((12, width))

    p = {
        "stem": (
            weight((patch, patch, 3, width), 1 / np.sqrt(3 * patch**2)),
            j.zeros(width),
        ),
        "cls": weight((1, 1, width), 0.02),
        "pos": weight((1, count, width), 0.02),
        "blocks": (
            ln(),
            dense(width, 3 * width),
            dense(width, width),
            ln(),
            dense(width, 4 * width),
            dense(4 * width, width),
        ),
        "last": affine(width),
    }
    return p, ()


def conv(x, w, s, padding):
    return lax.conv_general_dilated(
        x.astype(DT),
        w.astype(DT),
        (s, s),
        padding,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    ).astype(j.float32)


def dense(x, p):
    w, b = p
    return (x.astype(DT) @ w.astype(DT)).astype(j.float32) + b


def resnet(p, state, x, train, *, pyramid=False):
    stats = iter(state)
    updates = []

    def layer(x, params, stride=1):
        w, (g, b) = params
        r = w.shape[0] // 2
        y = conv(x, w, stride, ((r, r), (r, r)))
        mu, var = next(stats)
        if train:
            m = y.mean((0, 1, 2))
            v = j.maximum(0.0, j.square(y).mean((0, 1, 2)) - m * m)
            updates.append((0.9 * mu + 0.1 * m, 0.9 * var + 0.1 * v))
        else:
            m, v = mu, var
        return (y - m) * lax.rsqrt(v + 1e-5) * g + b

    stem, blocks = p
    h = nn.relu(layer(x, stem, 2))
    h = lax.reduce_window(
        h, -j.inf, lax.max, (1, 3, 3, 1), (1, 2, 2, 1), ((0, 0), (1, 1), (1, 1), (0, 0))
    )
    taps = []
    for i, (a, b, projection) in enumerate(blocks):
        u = nn.relu(layer(h, a, 2 if projection else 1))
        u = layer(u, b)
        skip = layer(h, projection, 2) if projection else h
        h = nn.relu(u + skip)
        if pyramid and (i in (3, 5, 7) or (pyramid == 4 and i == 1)):
            taps.append(h)
    if pyramid:
        return tuple(taps), h.mean((1, 2)), tuple(updates) if train else state
    return h, h.mean((1, 2)), tuple(updates) if train else state


def ln(x, p):
    m = x.mean(-1, keepdims=True)
    return (x - m) * lax.rsqrt(j.square(x - m).mean(-1, keepdims=True) + 1e-6) * p[
        0
    ] + p[1]


def vit(p, state, x, train):
    w, b = p["stem"]
    patch, width = w.shape[0], w.shape[-1]
    side = x.shape[1] // patch
    tokens = side**2 + 1
    h = conv(x, w, patch, "VALID").reshape(-1, tokens - 1, width) + b
    h = j.concatenate([j.broadcast_to(p["cls"], (len(h), 1, width)), h], 1) + p["pos"]

    def block(x, w):
        n1, qkv, out, n2, f1, f2 = w
        q, k, v = j.split(dense(ln(x, n1), qkv), 3, axis=-1)
        a = nn.dot_product_attention(
            *(t.reshape(-1, tokens, 3, width // 3).astype(DT) for t in (q, k, v))
        )
        x = x + dense(a.reshape(-1, tokens, width), out)
        x = x + dense(nn.gelu(dense(ln(x, n2), f1), approximate=False), f2)
        return x, None

    h, _ = lax.scan(block, h, p["blocks"])
    h = ln(h, p["last"])
    return h[:, 1:].reshape(-1, side, side, width), h[:, 0], state


def encoder(arch):
    return {"resnet18": resnet, "vit_tiny": vit}[arch]


def head(arch, pretrain, seed):
    dim = 512 if arch == "resnet18" else 192
    out = (256 if arch == "resnet18" else 64) if pretrain else 1
    return jax.random.normal(jax.random.key(seed + 123), (dim, out)) * 0.01, j.zeros(
        out
    )


def predict(arch, params, stats, x, train, pretrain):
    enc, classifier = params
    h, z, state = encoder(arch)(enc, stats, x, train)
    if pretrain:
        y = dense(h, classifier)
        if arch == "resnet18":
            y = y.reshape(-1, 3, 3, 2, 2, 64).transpose(0, 1, 3, 2, 4, 5)
        return y.reshape(-1, 36, 64), state
    return dense(z, classifier)[:, 0], state
