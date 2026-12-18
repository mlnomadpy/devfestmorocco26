import unittest

import jax
import jax.numpy as j
import numpy as np

from field.grid_report import count, intervals
from field.width import build, normalize
from scale import models


class WidthGrid(unittest.TestCase):
    def test_configs(self):
        for w, p, n in [
            (192, 16, 5493696),
            (192, 8, 5403840),
            (276, 16, 11235684),
            (276, 8, 11106516),
        ]:
            self.assertEqual(count(w, p), n)
            params, stats = models.init("vit_tiny", 11, width=w, patch=p)
            self.assertEqual(sum(a.size for a in jax.tree.leaves(params)), n)
            x = jax.ShapeDtypeStruct((2, 96, 96, 3), j.float32)
            a, b, _ = jax.eval_shape(models.vit, params, stats, x, False)
            self.assertEqual(a.shape, (2, 96 // p, 96 // p, w))
            self.assertEqual(b.shape, (2, w))
            opt, step, _ = build()
            tree = (params, (j.zeros((w, 1)), j.zeros(1)))
            jax.eval_shape(
                step,
                (tree, opt.init(tree)),
                jax.ShapeDtypeStruct((1074, 96, 96, 3), j.uint8),
                j.zeros((1, 64), j.int32),
                jax.random.split(jax.random.key(11), 1),
            )

    def test_legacy(self):
        old = models.init("vit_tiny", 11)
        now = models.init("vit_tiny", 11, width=192, patch=16)
        for a, b in zip(jax.tree.leaves(old), jax.tree.leaves(now)):
            np.testing.assert_array_equal(a, b)
        for kw in [{"width": 275}, {"patch": 7}]:
            with self.assertRaises(ValueError):
                models.init("vit_tiny", 11, **kw)

    def test_offset_and_scale(self):
        x = jax.random.normal(jax.random.key(3), (2, 96, 96, 3))
        y = normalize(x)
        np.testing.assert_allclose(y, normalize(x * 0.74 + 0.21), atol=2e-5)
        np.testing.assert_allclose(y.mean((1, 2)), 0.0, atol=1e-5)
        np.testing.assert_array_equal(normalize(j.zeros_like(x)), 0.0)

    def test_grouped_intervals(self):
        scores = {
            (w, p, s): np.tile([0, w == 276], 229)
            for w in [192, 276]
            for p in [16, 8]
            for s in [11, 23, 47]
        }
        frame = intervals(scores, 30)
        for key in ["lo", "hi", "delta"]:
            np.testing.assert_allclose(frame[key], [0.5, 0.5, 0, 0], atol=1e-10)
