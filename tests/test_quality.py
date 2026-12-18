import unittest

import numpy as np

from benchmark import sample
from field.paired_report import paired_interval, paired_wins
from matrix.analyze import schedule
from matrix.quality import cka, groups, metrics
from scale.train import epoch_ids


class QualityTests(unittest.TestCase):
    def test_collapse(self):
        m = metrics(np.ones((80, 4)), np.arange(20))
        for k in ("centered_rank", "participation", "rotation_cka", "defect_median"):
            self.assertEqual(m[k], 0.0)
        for k in ("paired_win", "ridge_auc", "knn_auc"):
            self.assertEqual(m[k], 0.5)

    def test_orthogonal_invariance(self):
        x = np.random.default_rng(2).normal(size=(30, 5))
        self.assertAlmostEqual(cka(x, 4 * x[:, ::-1] + 7), 1.0)

    def test_readable_and_invisible_defect(self):
        x = np.repeat(np.eye(20), 2, axis=0)
        for size, expected in [(0, 0.5), (10, 1.0)]:
            data = np.c_[x, np.tile([0, size], 20)]
            z = np.vstack((data, data))
            m = metrics(z, np.arange(20))
            self.assertAlmostEqual(m["paired_win"], expected)
            self.assertAlmostEqual(m["ridge_auc"], expected)
            self.assertAlmostEqual(m["rotation_cka"], 1.0)

    def test_leakage_filter(self):
        self.assertEqual(sum(groups() >= 0), 208)
        self.assertEqual(sum(groups(True) >= 0), 230)

    def test_schedules(self):
        self.assertEqual(schedule("vit_tiny", False), (200, 150))
        self.assertEqual(schedule("vit_tiny", True), (400, 300))
        self.assertEqual(schedule("resnet18", True), (200, 150))

    def test_arms(self):
        for n in [32, 128, 512]:
            ids = sample(2148, 11)[:n]
            base = epoch_ids(ids, 6, 11)
            alt = epoch_ids(ids, 6, 11, True)
            np.testing.assert_array_equal(base // 2, alt // 2)
            np.testing.assert_array_equal(
                base ^ alt, np.repeat(np.arange(6)[:, None] % 2, n, axis=1)
            )
            self.assertEqual(len(np.unique(alt)), 2 * n)
            np.testing.assert_array_equal((alt % 2).sum(1), np.full(6, n // 2))

    def test_bootstrap(self):
        np.testing.assert_equal(paired_wins(np.array([0, 1, 1, 1, 1, 0])), [1, 0.5, 0])
        self.assertEqual(paired_interval(np.ones((3, 5)), [1, 1, 2, 3, 4]), [1, 1, 1])

    def test_envelope(self):
        from matrix.operating import envelope

        self.assertEqual(envelope(np.zeros(458)), (0, 229))
        self.assertEqual(envelope(np.tile([0, 1], 229)), (229, 0))
        scores = np.tile([0, 1], 229)
        scores[:24:2] = 1
        self.assertEqual(envelope(scores), (0, 12))

    def test_small_review_draws(self):
        from numpy.testing import assert_array_equal

        from matrix.screen import draws, small_knn

        x = np.tile([[1.0, 0.0], [0.0, 1.0]], (208, 1))
        for paired in (True, False):
            for n in [32, 128]:
                ids = next(draws(208, n, paired=paired))
                self.assertEqual(len(np.unique(ids)), n)
                self.assertEqual(len(np.unique(ids // 2)), n // 2 if paired else n)
                for fold in np.split(ids, 4):
                    self.assertEqual(sum(fold % 2), n // 8)
                    self.assertFalse(set(fold // 2) & set(np.setdiff1d(ids, fold) // 2))
                self.assertEqual(small_knn(x, ids), 1.0)
                assert_array_equal(ids, next(draws(208, n, paired=paired)))

    def test_resume_guard(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from matrix.run import field_manifest

        with TemporaryDirectory() as folder:
            source = Path(folder) / "a"
            target = Path(folder) / "out"
            source.write_bytes(b"one")
            field_manifest(target, source)
            field_manifest(target, source)
            source.write_bytes(b"two")
            with self.assertRaises(ValueError):
                field_manifest(target, source)

    def test_brightness_endpoints(self):
        from field.brightness import contrast, control_images

        rng = np.random.default_rng(82)
        x = rng.integers(0, 256, size=(6, 8, 8, 3), dtype=np.uint8)
        x[0] = 0
        x[2] = 255
        clean, mark, shade, restored = np.split(control_images(x), 4)
        self.assertTrue(np.all((shade >= 0) & (shade <= 255)))
        np.testing.assert_allclose(
            shade.mean((1, 2, 3)), mark.mean((1, 2, 3)), atol=1e-4
        )
        np.testing.assert_allclose(
            restored.mean((1, 2, 3)), clean.mean((1, 2, 3)), atol=1e-4
        )
        self.assertEqual(contrast(np.arange(8), np.arange(8)), (0.5, 0.5))

    def test_published_quality_grid(self):
        import pandas as pd

        q = pd.read_csv("results/matrix_quality.csv")
        self.assertEqual(len(q), 156)
        self.assertEqual((q.method == "random").sum(), 6)
        self.assertTrue((q.n_groups == 208).all())
        self.assertFalse(q.duplicated(["arch", "method", "seed"]).any())
        op = pd.read_csv("results/matrix_operating.csv")
        self.assertEqual(len(op), 1350)
        self.assertEqual(op.max_tp_at_11_fp.max(), 182)
        self.assertTrue((op.min_fp_at_207_tp > 11).all())
        d = pd.read_csv("results/matrix_screen.csv")
        self.assertEqual(len(d), 18000)
        self.assertTrue(d.auc.between(0, 1).all())
        self.assertEqual(set(d.sampling), {"one", "paired"})

    def test_seed_compilation_reuse(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        from matrix.run import run

        with TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root / "inputs.npz", train=np.zeros((1, 1)))
            args = SimpleNamespace(
                data=root / "inputs.npz",
                weights=root / "weights",
                out=root / "runs",
                arch=["resnet18"],
                seeds=[11, 23, 47],
                methods=["DDPM", "MAE"],
                skip=None,
            )
            with (
                patch("matrix.run.process") as step,
                patch("matrix.run.build") as build,
                patch("matrix.run.train.build"),
            ):
                run(args)
                self.assertEqual(step.call_count, 6)
                self.assertEqual(build.call_count, 2)
