import unittest

import jax
import numpy as np
from jax import numpy as j
from jax import random as r

from matrix.run import build
from matrix.tasks import EMA, METHODS, init_heads, masks, patches, unpatch
from scale.models import ARCHS, init


class Matrix(unittest.TestCase):
    def test_grid(self):
        images = j.arange(2 * 96 * 96 * 3).reshape(2, 96, 96, 3)
        np.testing.assert_array_equal(images, unpatch(patches(images)))
        for m, count in [("I-JEPA", 9), ("V-JEPA", 9), ("MAE", 27), ("BEiT", 18)]:
            np.testing.assert_array_equal(
                masks(m, r.key(7), 4).sum(1), np.full(4, count)
            )

    def test_all_pretrain_steps(self):
        for field in (False, True):
            self.check_steps(field)

    def check_steps(self, field):
        for a in ARCHS:
            enc, stats = init(a, 11)
            for m in METHODS:
                with self.subTest(a=a, m=m):
                    p = enc, init_heads(a, m, 11)
                    t = p if m in EMA else ()
                    aux = j.zeros((1024, 128)) if m == "MoCo" else j.zeros(64)
                    opt, epoch = build(a, m, field=field)
                    carry = (p, stats, opt.init(p), t, aux, j.array(0, dtype=j.int32))
                    _, losses = jax.eval_shape(
                        epoch,
                        carry,
                        j.zeros((4, 96, 96, 3), j.uint8),
                        j.arange(4)[None],
                        r.split(r.key(1), 1),
                        j.zeros(4, j.int32),
                        t if m == "DINOv3" else (),
                    )
                    self.assertEqual(losses.shape, (1,))


class Audit(unittest.TestCase):
    def test_published_records(self):
        from matrix.analyze import ROOT, collect

        data, _ = collect(check=True, partial=True)
        self.assertEqual(len(data), 9 * len(list(ROOT.glob("*/done.json"))))
        self.assertFalse(
            data.duplicated(["arch", "method", "seed", "stage", "budget"]).any()
        )

    def test_paired_interval(self):
        from matrix.analyze import SEEDS, interval

        scores = {}
        for seed in SEEDS:
            for name, values in [("Scratch", [0.5, 0.5]), ("Perfect", [0.0, 1.0])]:
                scores["a", name, seed, "matched", 512] = np.tile(values, 229)
        result = interval(scores, "a", "Perfect", 512)
        np.testing.assert_allclose(list(result.values()), 0.5)

    def test_tied_cutoff(self):
        from matrix.analyze import verify
        from v2.adapt import score

        ext = np.arange(50) % 2
        result = score(np.ones(968), ext)
        self.assertEqual(result["threshold"], 2.0)
        self.assertEqual(result["test"]["recall"], 0.0)
        self.assertEqual(result["external"]["fpr"], 0.0)
        verify(result, ext)
