import unittest

import jax
import jax.numpy as j
import numpy as np

from field import surface as s


class Surface(unittest.TestCase):
    def test_banks(self):
        t, m, n = [
            s.indices(11, k, 800, False) for k in ["tiles", "textures", "normal"]
        ]
        np.testing.assert_array_equal(t[:, :8], m[:, :8])
        np.testing.assert_array_equal(n[:, :8], m[:, :8])
        np.testing.assert_array_equal(m[:, 8:] - 224, n[:, 8:])
        self.assertLess(t.max(), 1074)
        self.assertTrue(n[:, 8:].min() >= 1074 and n.max() < 1298)
        a = s.indices(11, "fine", 1600, True)
        self.assertEqual(len(np.unique(a)), 128)
        np.testing.assert_array_equal(a[:800], s.indices(11, "normal", 800, True))

    def test_grids(self):
        for arch in s.models.ARCHS:
            for side, stride in sorted(set(s.configs(arch).values())):
                p, st = s.patch.init(arch, 11, side=side, stride=stride)
                opt, block, predict = s.patch.build(arch, side=side, stride=stride)
                spec = jax.ShapeDtypeStruct((2, side, side, 3), j.float32)
                self.assertEqual(
                    jax.eval_shape(predict, p, st, spec)[1].shape,
                    (2, side // stride, side // stride),
                )
                jax.eval_shape(
                    block,
                    (p, st, opt.init(p)),
                    jax.ShapeDtypeStruct((1522, 192, 192, 3), j.uint8),
                    j.zeros((1, 16), j.int32),
                    jax.random.split(jax.random.key(0), 1),
                    j.array(2.0),
                )

    def test_threshold(self):
        from field.workshop import cutoff, interval, metrics

        y = np.array([0] * 20 + [1] * 3)
        s = np.arange(23) / 22
        t = cutoff(y, s)
        self.assertEqual(t, 19 / 22)
        self.assertEqual(metrics(y, s, t)["false_alarm_rate"]["count"], 1)
        self.assertEqual(interval(0, 20)[0], 0.0)
        self.assertEqual(interval(3, 3)[1], 1.0)
        with self.assertRaises(ValueError):
            cutoff(y[:20], s[:20])

    def test_resolution_pair(self):
        key = jax.random.key(23)
        images = j.full((3, 192, 192, 3), 127, j.uint8)
        _, a = s.patch.batch(images, j.arange(3), key, side=96, stride=4)
        _, b = s.patch.batch(images, j.arange(3), key, side=192, stride=8)
        _, c = s.patch.batch(images, j.arange(3), key, side=96, stride=8)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a.reshape(-1, 12, 2, 12, 2).max((2, 4)), c)
