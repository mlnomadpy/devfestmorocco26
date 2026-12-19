"""Randomized fracture proxy and whole-piece training views at native resolution."""

import jax
import jax.numpy as j
from jax import random as r


def render(images, positive, key, *, scale=1):
    """Draw tapered subpixel fissures before generating either view."""
    n, h, w, _ = images.shape
    a, b, c = r.split(key, 3)
    u = r.uniform(a, (12, n, 1, 1))
    y, x = j.mgrid[:h, :w]
    x = x - w * (0.3 + 0.4 * u[0])
    y = y - h * (0.3 + 0.4 * u[1])
    angle = 2 * j.pi * u[2]
    along = j.cos(angle) * x + j.sin(angle) * y
    across = -j.sin(angle) * x + j.cos(angle) * y
    length = (0.18 + 0.46 * u[3]) * min(h, w)

    # A multi-scale random path, with a branch attached at its midpoint.
    def wander(k, t, count):
        knots = r.normal(k, (n, count))
        grid = j.linspace(-1.0, 1.0, count)
        return (
            jax.vmap(lambda v, z: j.interp(v, grid, z))(t, knots)
            - knots[:, count // 2, None, None]
        )

    t = along / length
    mid = across - 2.5 * scale * wander(b, t, 9) - 0.9 * scale * wander(c, t, 33)
    width = (0.55 + 2.45 * u[4] ** 2) * scale

    def ink(delta, time, diameter):
        taper = j.sqrt(j.maximum(0, 1 - time * time))
        return j.clip(0.5 + diameter * taper / 2 - j.abs(delta), 0, 1) * (
            j.abs(time) < 1
        )

    main = ink(mid, t, width)
    branch_t = along / (length * (0.25 + 0.6 * u[5]))
    branch = ink(
        across - j.where(u[6] < 0.5, -1, 1) * along * (0.5 + u[7]),
        branch_t,
        width * 0.65,
    )
    alpha = j.maximum(main, branch * (branch_t >= 0) * (u[8] < 0.45))
    alpha = alpha * positive[:, None, None]
    edge = j.maximum(0, j.roll(alpha, scale, axis=2) - alpha).at[:, :, :scale].set(0)
    base = images.astype(j.float32)
    out = (
        base * (1 - (alpha * (0.4 + 0.55 * u[9]))[..., None])
        + (edge * 22 * u[10])[..., None]
    )
    return j.clip(j.rint(out), 0, 255).astype(j.uint8), alpha


def sample_images(images, ids, key):
    # Class labels stay at the original even/odd indices. Never mark a marked copy.
    return render(images[ids - ids % 2], ids % 2, key)[0]


def view(x, key):
    """Uniform dihedral orientations plus global jitter and directional illumination."""
    from scale.train import augment

    a, b, c = r.split(key, 3)
    n, h, w, _ = x.shape
    if h != w:
        raise ValueError("Square inputs required")
    x = j.where(r.bernoulli(a, shape=(n, 1, 1, 1)), x.swapaxes(1, 2), x)
    x = augment(x, b)
    light = r.uniform(c, (2, n, 1, 1, 1), minval=-0.12, maxval=0.12)
    gradient = (
        light[0] * j.linspace(-1.0, 1.0, h)[None, :, None, None]
        + light[1] * j.linspace(-1.0, 1.0, w)[None, None, :, None]
    )
    return j.clip(x + gradient, -1, 1)
