import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from benchmark import ALL, BUDGETS, sample
from prepare import D


class Audit(unittest.TestCase):
    def test_backgrounds(self):
        a = pd.read_csv("results/backgrounds.csv")
        self.assertEqual(
            a.split.value_counts().to_dict(), dict(train=1074, val=230, test=229)
        )
        self.assertTrue(a.sha256.is_unique)
        hashes = [int(h, 16) for h in a.phash]
        self.assertTrue(
            all(
                (h - k).bit_count() > 6
                for i, h in enumerate(hashes)
                for k in hashes[:i]
            )
        )

    def test_budgets(self):
        for seed in (11, 23, 47):
            ids = sample(2148, seed)
            np.testing.assert_array_equal(
                ids[:512], np.loadtxt(f"results/runs/indices-{seed}.txt")
            )
            for b in BUDGETS:
                self.assertEqual(len(set(ids[:b] // 2)), b)
                self.assertEqual(sum(ids[:b] % 2), b // 2)

    def test_transfer(self):
        a = pd.read_csv("results/external.csv")
        self.assertEqual(a.label.value_counts().to_dict(), {0: 33, 1: 17})
        self.assertTrue(a.sha256.is_unique)
        if (D / "bench.npz").exists():
            for row in a.itertuples():
                self.assertEqual(
                    hashlib.sha256((D / row.path).read_bytes()).hexdigest(), row.sha256
                )
            d = np.load(D / "bench.npz")
            np.testing.assert_array_equal(a.label, d["labels"])
            for s in ("train", "val", "test"):
                self.assertTrue((d[s][::2] != d[s][1::2]).any((1, 2, 3)).all())

    def test_scores(self):
        for m in ALL:
            for seed in (11, 23, 47):
                p = Path(f"results/runs/{m}-{seed}")
                r = pd.read_csv(p.with_suffix(".csv"))
                self.assertEqual(len(r), 9)
                self.assertTrue((r.steps == 120).all())
                with np.load(p.with_suffix(".npz")) as scores:
                    for row in r.itertuples():
                        s = scores[f"{row.labels}_{row.domain}"]
                        y = (
                            pd.read_csv("results/external.csv").label.values
                            if row.domain == "external"
                            else np.arange(460 if row.domain == "val" else 458) % 2
                        )
                        self.assertAlmostEqual(roc_auc_score(y, s), row.auc)
                        self.assertAlmostEqual(average_precision_score(y, s), row.ap)
                        self.assertAlmostEqual(
                            row.threshold,
                            r[
                                (r.labels == row.labels) & (r.domain == "val")
                            ].threshold.iloc[0],
                        )
