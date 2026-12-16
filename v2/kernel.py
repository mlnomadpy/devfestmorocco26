"""Opt-in benchmark of fp32 row normalization. Training always defaults to XLA."""

import inspect, json, time
import numpy as np
import jax
from jax import numpy as j, lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pt
from .model import std

ROWS = 16
WIDTH = 128


def stats(x):
    centered = x - j.sum(x, axis=1, keepdims=True) / WIDTH
    inv = lax.rsqrt(j.sum(centered * centered, axis=1, keepdims=True) / WIDTH + 1e-5)
    return centered * inv, inv


def forward_kernel(x, out):
    out[...] = stats(x[...])[0]


def backward_kernel(x, dy, out):
    u, inv = stats(x[...])
    g = dy[...]
    out[...] = inv * (
        g
        - j.sum(g, axis=1, keepdims=True) / WIDTH
        - u * j.sum(g * u, axis=1, keepdims=True) / WIDTH
    )


def call(kernel, *args):
    x = args[0]
    if x.dtype != j.float32 or x.shape[-1] != WIDTH or x.size % (ROWS * WIDTH):
        raise ValueError("Expected float32 groups of 16 rows of width 128")
    mat = [a.reshape(-1, WIDTH) for a in args]
    block = pl.BlockSpec((ROWS, WIDTH), lambda i: (i, 0))
    kwargs = {}
    if jax.default_backend() == "cpu":
        kwargs["interpret"] = True
    elif hasattr(pt, "CompilerParams"):
        kwargs["compiler_params"] = pt.CompilerParams(num_warps=4)
    elif "backend" in inspect.signature(pl.pallas_call).parameters:
        kwargs["backend"] = "triton"
    fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(mat[0].shape, j.float32),
        grid=(mat[0].shape[0] // ROWS,),
        in_specs=[block] * len(args),
        out_specs=block,
        **kwargs,
    )
    return fn(*mat).reshape(x.shape)


@jax.custom_vjp
def row_norm(x):
    return call(forward_kernel, x)


def fwd(x):
    return row_norm(x), x


def bwd(x, dy):
    return (call(backward_kernel, x, dy),)


row_norm.defvjp(fwd, bwd)


def benchmark():
    if jax.default_backend() != "gpu":
        raise RuntimeError("Benchmark requires a GPU")
    x = jax.random.normal(jax.random.key(0), (64, 144, WIDTH))
    dy = jax.random.normal(jax.random.key(1), x.shape)
    record = dict(device=jax.devices()[0].device_kind, jax=jax.__version__)
    for label, mode in [("forward", False), ("backward", True)]:

        def compile_one(fn):
            def single(x, g):
                return jax.vjp(fn, x)[1](g)[0] if mode else fn(x)

            # Dependent iterations prevent dead-code elimination and amortize dispatch.
            def repeat(x, g):
                return lax.fori_loop(0, 100, lambda _, v: single(v, g) + x * 0.01, x)

            return jax.jit(single), jax.jit(repeat)

        ref, base = compile_one(std)
        opt, custom = compile_one(row_norm)
        a, b = jax.block_until_ready((ref(x, dy), opt(x, dy)))
        err = float(j.max(j.abs(a - b)))
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)
        jax.block_until_ready((base(x, dy), custom(x, dy)))
        times = {"xla": [], "pallas": []}
        for i in range(10):
            for name, fn in [("xla", base), ("pallas", custom)][
                :: 1 if i % 2 == 0 else -1
            ]:
                tic = time.perf_counter()
                fn(x, dy).block_until_ready()
                times[name].append((time.perf_counter() - tic) * 1e4)
        record[label] = dict(max_abs=err, microseconds=times)
    print(json.dumps(record))


if __name__ == "__main__":
    benchmark()
