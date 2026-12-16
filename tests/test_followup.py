import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

EXTERNAL = pd.read_csv("results/external.csv").label.values


class Followup(unittest.TestCase):
    def test_frozen_probes(self):
        files = list(Path("results/longer").glob("*.json"))
        self.assertEqual(len(files), 30)
        y = np.arange(458) % 2
        for path in files:
            d = json.loads(path.read_text())
            self.assertEqual(len(d["history"]), 0 if d["method"] == "Random" else 100)
            self.assertTrue(np.isfinite(d["history"]).all())
            self.assertEqual(set(d["budgets"]), {"32", "128", "512"})
            for r in d["budgets"].values():
                s = np.array(r["scores"])
                self.assertEqual(s.shape, (968,))
                fpr, _, thresholds = roc_curve(
                    np.arange(460) % 2, s[:460], drop_intermediate=False
                )
                cutoff = thresholds[fpr <= 0.05][-1]
                test = s[460:918]
                self.assertAlmostEqual(roc_auc_score(EXTERNAL, s[918:]), r["external"])
                self.assertAlmostEqual(roc_auc_score(y, test), r["test"])
                self.assertAlmostEqual((test[y == 1] >= cutoff).mean(), r["recall"])
                self.assertAlmostEqual((test[y == 0] >= cutoff).mean(), r["fpr"])

    def test_cnn(self):
        for experiment in ("resolution", "paired"):
            for size in (32, 96):
                for seed in (11, 23, 47):
                    p = Path("results", experiment, f"cnn-{size}-{seed}-512.json")
                    d = json.loads(p.read_text())
                    self.assertEqual(d["epochs"], 100)
                    self.assertAlmostEqual(
                        roc_auc_score(EXTERNAL, d["external"]["scores"]),
                        d["external"]["auc"],
                    )
                    self.assertAlmostEqual(
                        roc_auc_score(np.arange(458) % 2, d["test"]["scores"]),
                        d["test"]["auc"],
                    )
