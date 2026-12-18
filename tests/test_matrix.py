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
        import json
        from pathlib import Path
        import pandas as pd
        from matrix.analyze import ROOT, collect, select, summarize

        self.assertEqual(len(list(ROOT.glob("*/done.json"))), 150)
        data, scores = collect(check=True, partial=False)
        self.assertEqual(len(data), 1350)
        self.assertFalse(
            data.duplicated(["arch", "method", "seed", "stage", "budget"]).any()
        )
        committed_runs = pd.read_csv("results/matrix_runs.csv")
        self.assertEqual(len(committed_runs), 1350)
        pd.testing.assert_frame_equal(
            data, committed_runs, check_dtype=False, rtol=1e-12, atol=1e-12
        )
        avg = summarize(data)
        committed_means = pd.read_csv(
            "results/matrix_means.csv",
            index_col=["arch", "method", "stage", "budget"],
        )
        pd.testing.assert_frame_equal(
            avg, committed_means, check_dtype=False, rtol=1e-12, atol=1e-12
        )
        sel = select(avg, scores)
        committed_sel = json.loads(Path("results/matrix_selection.json").read_text())
        self.assertAlmostEqual(sel["spearman"], committed_sel["spearman"], places=12)
        for arch in ARCHS:
            self.assertEqual(sel[arch]["method"], committed_sel[arch]["method"])
            self.assertEqual(
                sel[arch]["frozen_method"], committed_sel[arch]["frozen_method"]
            )
            for b in (32, 128, 512):
                for k in ("diff", "low", "high"):
                    self.assertAlmostEqual(
                        sel[arch]["delta"][b][k],
                        committed_sel[arch]["delta"][str(b)][k],
                        places=12,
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
