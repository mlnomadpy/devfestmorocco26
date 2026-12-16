"""Functional JAX objectives on small RGB token grids. See METHODS.md for scope."""

import jax
import jax.numpy as j
import optax
from jax import lax, nn, random

D = 48
METHODS = [
    "AE",
    "GAN",
    "DDPM",
    "MAE",
    "BEiT",
    "I-JEPA",
    "data2vec",
    "V-JEPA",
    "SimCLR",
    "MoCo",
    "BYOL",
    "SimSiam",
    "BarlowTwins",
    "VICReg",
    "DeepCluster",
    "SwAV",
    "DINO",
    "iBOT",
    "DINOv2",
    "DINOv3",
    "CLIP",
    "ALIGN",
    "SigLIP",
    "4M",
    "4M-21",
]
stop = lax.stop_gradient


def init(seed, m, tokens=16):
    keys = iter(random.split(random.key(seed), 16))

    def mat(a, b):
        return random.normal(next(keys), (a, b)) / j.sqrt(float(a))

    p = dict(
        embed=mat(192, D),
        local=mat(D, D),
        global_=mat(D, D),
        pos=mat(tokens, D) * 0.1,
        proj=mat(D, D),
        pred=mat(D, D),
        head=mat(D, 16),
        dec=mat(D, 192),
        tag=mat(8, D),
        bias=j.array(-3.0),
        time=mat(1, D),
        cls=mat(D, 2),
    )
    if tokens == 144:
        p["spatial"] = mat(9 * D, D).reshape(3, 3, D, D)
    if m == "GAN":
        p.update(gen=mat(32, 96), out=mat(96, 3072))
    return p


def norm(x):
    return x / j.sqrt(j.sum(x * x, -1, keepdims=True) + 1e-7)


def standard(x, axis):
    return (x - x.mean(axis, keepdims=True)) / j.sqrt(x.var(axis, keepdims=True) + 1e-5)


def encode(p, x, mask=None, time=0, avg=False):
    h = nn.gelu(x @ p["embed"])
    if mask is not None:
        h = j.where(mask[:, :, None], 0.0, h)
    h = h + p["pos"] + time
    if h.shape[1] == 144:
        # Add spatial context on the 12 by 12 grid before the global mixer.
        grid = h.reshape(-1, 12, 12, D)
        ctx = jax.lax.conv_general_dilated(
            grid,
            p["spatial"],
            (1, 1),
            "SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        h = h + nn.gelu(ctx.reshape(h.shape))
    first = standard(h, -1)
    out = standard(
        h + nn.gelu(first @ p["local"] + first.mean(1, keepdims=True) @ p["global_"]),
        -1,
    )
    return 0.5 * (first + out) if avg else out


def augment(x, key):
    a, b = random.split(key)
    gain = random.uniform(a, (len(x), 1, 1), minval=0.8, maxval=1.2)
    return j.clip(x * gain + 0.04 * random.normal(b, x.shape), -1, 1)


def ce(logits, labels):
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


def H(t, s):
    return -(stop(t) * nn.log_softmax(s, -1)).sum(-1).mean()


def balance(p):
    q = nn.softmax(p / 0.08)
    for _ in range(4):
        q = q / (q.sum(0) + 1e-8)
        q = q / (q.sum(1, keepdims=True) + 1e-8)
    return q


def spread(a):
    z = a - a.mean(0)
    c = z.T @ z / (len(z) - 1)
    return (
        25 * nn.relu(1 - j.sqrt(j.diag(c) + 1e-4)).mean()
        + j.sum((c * (1 - j.eye(D))) ** 2) / D
    )


def codes(x):
    rgb = x.reshape(len(x), x.shape[1], 3, 64)
    color = (rgb.mean(-1) > 0).astype(j.int32) @ j.array([4, 2, 1])
    texture = j.clip((rgb.std(-1) * 8).mean(-1).astype(j.int32), 0, 7)
    return color, texture


def objective(m, p, teacher, anchor, state, x, key, labels, step, total):
    """Return loss and auxiliary state. x is a batch of flattened RGB patches."""
    akey, bkey, mkey, tkey = random.split(key, 4)
    a, b = augment(x, akey), augment(x, bkey)
    B = len(x)
    ids = j.arange(B)
    mask = random.permutation(
        mkey,
        j.broadcast_to(j.arange(x.shape[1]), (B, x.shape[1])),
        axis=1,
        independent=True,
    ) < (x.shape[1] * 3 // 4 if m == "MAE" else x.shape[1] // 2)

    def masked(loss):
        return (loss * mask).sum() / mask.sum()

    def proj(w, y):
        return standard(encode(w, y).mean(1) @ w["proj"], 0)

    if m == "AE":
        return j.mean((encode(p, x) @ p["dec"] - x) ** 2), state
    if m == "GAN":
        z = random.normal(mkey, (B, 32))
        fake = j.tanh(nn.gelu(z @ p["gen"]) @ p["out"]).reshape(x.shape)

        def score(w, y):
            return (encode(w, y).mean(1) @ w["head"])[:, 0]

        disc = (nn.softplus(-score(p, x)) + nn.softplus(score(p, stop(fake)))).mean()
        gen = nn.softplus(-score(jax.tree.map(stop, p), fake)).mean()
        return disc + gen, state
    if m == "DDPM":
        t = random.randint(tkey, (B, 1, 1), 1, 101) / 100
        noise = random.normal(mkey, x.shape)
        noisy = j.cos(t * j.pi / 2) * x + j.sin(t * j.pi / 2) * noise
        return j.mean(
            (encode(p, noisy, time=t @ p["time"]) @ p["dec"] - noise) ** 2
        ), state
    if m in ("MAE", "BEiT", "4M", "4M-21"):
        h = encode(p, x, mask)
        if m == "MAE":
            return masked(j.mean((h @ p["dec"] - x) ** 2, -1)), state
        c, t = codes(x)
        logits = h @ p["head"]
        color = masked(
            optax.softmax_cross_entropy_with_integer_labels(logits[:, :, :8], c)
        )
        texture = masked(
            optax.softmax_cross_entropy_with_integer_labels(logits[:, :, 8:], t)
        )
        return {"BEiT": color, "4M": texture, "4M-21": (texture + color) / 2}[m], state
    if m in ("I-JEPA", "V-JEPA", "data2vec"):
        target = (
            j.roll(x.reshape(B, 4, 4, 192), 1, axis=2).reshape(x.shape)
            if m == "V-JEPA"
            else x
        )
        err = encode(p, x, mask) @ p["pred"] - encode(
            teacher, target, avg=m == "data2vec"
        )
        return masked(
            (j.abs(err) if m == "V-JEPA" else optax.huber_loss(err)).mean(-1)
        ), state
    if m == "DeepCluster":
        return ce(encode(p, a).mean(1) @ p["head"], labels), state
    if m in ("CLIP", "ALIGN", "SigLIP"):
        c, _ = codes(x)
        tags = nn.one_hot(c, 8).sum(1).argmax(-1)
        scores = norm(encode(p, a).mean(1)) @ norm(p["tag"][tags]).T / 0.1
        if m == "SigLIP":
            return nn.softplus(
                (1 - 2 * j.eye(B)) * (scores + p["bias"])
            ).sum() / B, state
        return 0.5 * (ce(scores, ids) + ce(scores.T, ids)), state
    if m in ("DINO", "iBOT", "DINOv2", "DINOv3"):
        h = encode(p, a, None if m == "DINO" else mask)
        q = encode(teacher, b).mean(1) @ teacher["head"]
        loss = H(nn.softmax((q - state) / 0.07), h.mean(1) @ p["head"] / 0.15)
        if m != "DINO":
            patch = nn.softmax(encode(teacher, a) @ teacher["head"] / 0.07)
            loss -= masked((patch * nn.log_softmax(h @ p["head"] / 0.15)).sum(-1))
        if m in ("DINOv2", "DINOv3"):
            z = norm(h.mean(1))
            d = j.sum((z[:, None] - z[None, :]) ** 2, -1) + 10 * j.eye(B)
            loss -= 0.05 * j.log(d.min(1) + 1e-6).mean()
            if m == "DINOv3":

                def gram(y):
                    return norm(y) @ norm(y).swapaxes(1, 2)

                loss += (step >= total // 2) * j.mean(
                    (gram(encode(p, a)) - gram(encode(anchor, a))) ** 2
                )
        return loss, 0.9 * state + 0.1 * q.mean(0)
    u = proj(p, a)
    v = proj(p, b)
    if m == "MoCo":
        k = norm(proj(teacher, b))
        keys = j.concatenate([k, state])
        scores = norm(u) @ keys.T / 0.2
        return ce(
            j.where(j.arange(len(keys)) < (step + 1) * B, scores, -1e6), ids
        ), keys[:256]
    if m == "SimCLR":
        z = norm(j.concatenate([u, v]))
        return ce(
            z @ z.T / 0.2 - 1e4 * j.eye(2 * B), (j.arange(2 * B) + B) % (2 * B)
        ), state
    if m in ("BYOL", "SimSiam"):
        ta, tb = (
            (proj(teacher, a), proj(teacher, b)) if m == "BYOL" else (stop(u), stop(v))
        )
        sim = sum(
            (norm(y @ p["pred"]) * norm(t)).sum(-1).mean()
            for y, t in [(u, tb), (v, ta)]
        )
        return (2 - sim if m == "BYOL" else -sim / 2), state
    if m == "BarlowTwins":
        c = u.T @ v / B
        return j.sum((j.diag(c) - 1) ** 2) + 0.005 * j.sum(
            (c * (1 - j.eye(D))) ** 2
        ), state
    if m == "VICReg":
        r, s = [encode(p, y).mean(1) @ p["proj"] for y in (a, b)]
        return 25 * j.mean((r - s) ** 2) + spread(r) + spread(s), state
    if m == "SwAV":
        r, s = [norm(z) @ p["head"] for z in (u, v)]
        return (H(balance(r), s / 0.1) + H(balance(s), r / 0.1)) / 2, state
    raise ValueError(m)
