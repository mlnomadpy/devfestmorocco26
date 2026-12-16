"""Compare original epoch dispatch with grouped scan on identical inputs."""

import json, time
import numpy as np
import jax
import jax.numpy as j
from longer import build, grouped, schedule, tokens, init


def measure(x):
    seed = 11
    p = init(seed, "SimSiam", 144)
    tx, epoch = build("SimSiam", 100)
    run = grouped(epoch)
    initial = (p, p, j.zeros(16), tx.init(p), j.array(0))
    ids, keys = schedule(seed, len(x), 10)
    jax.block_until_ready((initial, x, ids, keys))

    def single():
        carry = initial
        history = []
        rng = np.random.default_rng(seed)
        for e in range(10):
            idx = rng.permutation(len(x))[:2144].reshape(67, 32)
            k = jax.random.split(jax.random.fold_in(jax.random.key(seed + 100), e), 67)
            carry, v = epoch(carry, x, idx, k)
            history.append(float(v.mean()))
        return carry, np.asarray(history)

    def multi():
        i, k = schedule(seed, len(x), 10)
        return run(initial, x, i, k)

    a, b = jax.block_until_ready((single(), multi()))
    delta = float(np.max(np.abs(a[1] - np.asarray(b[1]))))
    dif = max(
        float(j.max(j.abs(u - v)))
        for u, v in zip(jax.tree.leaves(a[0][0]), jax.tree.leaves(b[0][0]))
    )
    times = {"epoch": [], "grouped": []}
    for i in range(6):
        for name, fn in [("epoch", single), ("grouped", multi)][
            :: 1 if i % 2 == 0 else -1
        ]:
            start = time.perf_counter()
            jax.block_until_ready(fn())
            times[name].append(time.perf_counter() - start)
    return dict(
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        times=times,
        max_loss_delta=delta,
        max_weight_delta=dif,
    )


if __name__ == "__main__":
    print(json.dumps(measure(j.asarray(tokens(np.load("data/bench96.npz")["train"])))))
