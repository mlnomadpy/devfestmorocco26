import unittest

import jax
import jax.numpy as j
import numpy as np

from field import patch
from field.patch_report import map_scores, spatial


class PatchStudy(unittest.TestCase):
    def test_sampling(self):
        for seed in patch.train.SEEDS:
            a, b = patch.indices(seed, "tiles"), patch.indices(seed, "mixed")
            np.testing.assert_array_equal(a[:, :16], b[:, :16])
            self.assertTrue((a < 1074).all())
            self.assertTrue(((b[:, 16:] >= 1074) & (b[:, 16:] < 4744)).all())
            fixed = patch.indices(seed, "adapt")
            self.assertEqual(len(np.unique(fixed)), 128)
            np.testing.assert_array_equal(
                np.unique(patch.indices(seed, "repeat")), np.unique(fixed)
            )
            material = patch.indices(seed, "material")
            np.testing.assert_array_equal(a[:, :16], material[:, :16])
            self.assertTrue(
                ((material[:, 16:] >= 1074) & (material[:, 16:] < 1304)).all()
            )
            np.testing.assert_array_equal(
                np.unique(fixed, return_counts=True)[1], np.full(128, 200)
            )

    def test_batch_alignment(self):
        clean = j.full((8, 96, 96, 3), 126, j.uint8)
        x, y = patch.batch(clean, j.arange(8), jax.random.key(41))
        self.assertEqual(x.shape, (16, 96, 96, 3))
        self.assertEqual(y.shape, (16, 12, 12))
        self.assertFalse(y[:8].any())
        self.assertTrue(y[8:].any((1, 2)).all())
        _, mask = patch.render(
            clean, j.ones(8, j.int32), jax.random.split(jax.random.key(41), 7)[3]
        )
        np.testing.assert_array_equal(
            y[8:], mask.reshape(8, 12, 8, 12, 8).max((2, 4)) >= 0.15
        )

    def test_pool_replay(self):
        z = np.random.default_rng(11).normal(size=(8, 12, 12)).astype("float32")
        np.testing.assert_allclose(
            map_scores(z)["smooth"], jax.nn.sigmoid(patch.pool(j.array(z))), atol=1e-6
        )
        for s in map_scores(np.zeros_like(z)).values():
            np.testing.assert_allclose(s, 0.5)

    def test_localization(self):
        target = np.zeros((3, 12, 12), bool)
        target[:, 1, 2] = True
        for a in spatial(target.astype(float), target):
            np.testing.assert_allclose(a, 1.0)
        for a in spatial(np.zeros_like(target, float), target):
            np.testing.assert_allclose(a, 1 / 144)
        logits = j.array(np.concatenate([np.zeros_like(target), target]))
        self.assertLess(patch.losses(20 * logits - 10, logits.astype(bool))[1], 0.001)

    def test_backbones(self):
        for arch in patch.models.ARCHS:
            p, state = patch.init(arch, 11)
            opt, block, predict = patch.build(arch)
            shapes = jax.eval_shape(
                predict, p, state, jax.ShapeDtypeStruct((64, 96, 96, 3), j.uint8)
            )
            self.assertEqual(shapes[1].shape, (64, 12, 12))
            jax.eval_shape(
                block,
                (p, state, opt.init(p)),
                jax.ShapeDtypeStruct((4744, 96, 96, 3), j.uint8),
                j.zeros((1, 32), j.int32),
                jax.random.split(jax.random.key(11), 1),
                j.array(2.0),
            )
