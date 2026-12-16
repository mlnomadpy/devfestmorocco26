import json
from pathlib import Path
import unittest
import jax
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from longer import schedule
from benchmark import sample
from local_detector import masks


class Localization(unittest.TestCase):
    def test_mask(self):
        x = np.zeros((1, 2, 96, 96, 3), np.uint8)
        x[0, 1, 4:6, 8:12, 1] = 1
        m = np.asarray(masks(x))
        self.assertEqual(m[1, 1, 2], 0.5)
        self.assertEqual(m.sum(), 0.5)

    def test_schedule(self):
        idx, keys = schedule(11, 2148, 11)
        rng = np.random.default_rng(11)
        for i in range(11):
            np.testing.assert_array_equal(idx[i].ravel(), rng.permutation(2148)[:2144])
            k = jax.random.split(jax.random.fold_in(jax.random.key(111), i), 67)
            np.testing.assert_array_equal(
                jax.random.key_data(keys[i]), jax.random.key_data(k)
            )

    def test_decisions(self):
        external = pd.read_csv("results/external.csv").label.values
        for seed in (11, 23, 47):
            for budget in (32, 128, 512):
                r = json.loads(Path(f"results/local/{budget}-{seed}.json").read_text())
                np.testing.assert_array_equal(
                    r["background_ids"], sample(2148, seed)[: budget // 2] // 2
                )
                fp, _, th = roc_curve(
                    np.arange(460) % 2, r["validation"], drop_intermediate=False
                )
                cutoff = th[fp <= 0.05][-1]
                self.assertEqual(cutoff, r["threshold"])
                self.assertEqual(
                    r["best_epoch"], max(r["history"], key=lambda v: v[2])[0]
                )
                for split, y in [("test", np.arange(458) % 2), ("external", external)]:
                    d = r[split]
                    s = np.array(d["scores"])
                    self.assertAlmostEqual(roc_auc_score(y, s), d["auc"])
                    self.assertAlmostEqual((s[y == 1] >= cutoff).mean(), d["recall"])
                    self.assertAlmostEqual((s[y == 0] >= cutoff).mean(), d["fpr"])
