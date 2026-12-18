import unittest
import numpy as np
import pandas as pd
import jax
from jax import numpy as j, random as r
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from scale.models import init, head, encoder, predict
from scale.train import mask_input
from scale.analyze import ARCH, SEEDS, MODE, BUDGETS, load, bootstrap


class Backbones(unittest.TestCase):
    def test_structure(self):
        for arch, n, grid, d in [
            ("resnet18", 11176512, 3, 512),
            ("vit_tiny", 5493696, 6, 192),
        ]:
            p, stats = init(arch, 11)
            self.assertEqual(sum(x.size for x in jax.tree.leaves(p)), n)
            if arch == "resnet18":
                self.assertEqual(len(p[1]), 8)
                self.assertEqual(
                    [a[0].shape[-1] for a, _, _ in p[1]],
                    [64, 64, 128, 128, 256, 256, 512, 512],
                )
                self.assertEqual(len(stats), 20)
            else:
                self.assertEqual(p["blocks"][1][0].shape, (12, 192, 576))
                self.assertEqual(p["pos"].shape, (1, 37, 192))
            x = j.zeros((2, 96, 96, 3))
            h, z, _ = jax.eval_shape(lambda w: encoder(arch)(w, stats, x, False), p)
            self.assertEqual(h.shape, (2, grid, grid, d))
            self.assertEqual(z.shape, (2, d))
            for pre in (True, False):
                y, _ = jax.eval_shape(
                    lambda w: predict(
                        arch, (w, head(arch, pre, 11)), stats, x, True, pre
                    ),
                    p,
                )
                self.assertEqual(y.shape, (2, 36, 64) if pre else (2,))

    def test_hidden_targets(self):
        x = j.ones((3, 96, 96, 3))
        y, codes, m = mask_input(x, r.key(11))
        np.testing.assert_array_equal(m.sum(1), np.full(3, 18))
        self.assertTrue((np.array(codes) == 63).all())
        np.testing.assert_array_equal(
            y.reshape(3, 6, 16, 6, 16, 3).mean((2, 4, 5)).reshape(3, 36),
            1 - np.asarray(m, dtype=float),
        )


class Results(unittest.TestCase):
    def test_checkpoints(self):
        data, df = load()
        self.assertEqual(len(df), 54)
        self.assertEqual(len(set(d["sha256"] for d in data.values())), 60)
        for a in ARCH:
            for s in SEEDS:
                pt = data[a, "masked", 0, s]
                self.assertEqual(pt["updates"], 6600)
                self.assertEqual(
                    pt["selected"], min(pt["history"], key=lambda row: row[2])[0]
                )
                for b in BUDGETS:
                    scratch = data[a, "scratch", b, s]
                    self.assertEqual(scratch["peak"], data[a, "matched", b, s]["peak"])
                    self.assertAlmostEqual(
                        scratch["peak"], 3 * data[a, "tuned", b, s]["peak"]
                    )
                    for m in MODE:
                        d = data[a, m, b, s]
                        self.assertEqual(d["updates"], 150 * b // 32)
                        best = max(d["history"], key=lambda row: row[2])
                        self.assertEqual(d["selected"], best[0])
                        self.assertAlmostEqual(d["validation"], best[2])
        for d in data.values():
            self.assertTrue(np.isfinite(d["history"]).all())
            self.assertEqual(
                [x[0] for x in d["history"]], list(range(10, d["epochs"] + 1, 10))
            )

    def test_scores(self):
        ext = pd.read_csv("results/external.csv").label.values
        data, df = load()
        for d in data.values():
            if d["mode"] == "masked":
                continue
            s = np.asarray(d["scores"])
            self.assertEqual(len(s), 968)
            yv = np.arange(460) % 2
            f, _, th = roc_curve(yv, s[:460], drop_intermediate=False)
            cutoff = th[f <= 0.05][-1]
            self.assertEqual(cutoff, d["threshold"])
            self.assertAlmostEqual(d["validation"], roc_auc_score(yv, s[:460]))
            for split, y, v in [
                ("test", np.arange(458) % 2, s[460:918]),
                ("external", ext, s[918:]),
            ]:
                self.assertAlmostEqual(d[split]["auc"], roc_auc_score(y, v))
                self.assertAlmostEqual(d[split]["ap"], average_precision_score(y, v))
                self.assertAlmostEqual(d[split]["recall"], (v[y == 1] >= cutoff).mean())
                self.assertAlmostEqual(d[split]["fpr"], (v[y == 0] >= cutoff).mean())
        means = df.groupby(["arch", "mode", "budget"]).test_auc.mean()
        for row in bootstrap(data).itertuples():
            self.assertAlmostEqual(
                row.delta,
                means[row.arch, row.mode, row.budget]
                - means[row.arch, "scratch", row.budget],
            )


class Frozen(unittest.TestCase):
    def test_readouts(self):
        import json
        from pathlib import Path

        ext = pd.read_csv("results/external.csv").label.values
        for a in ARCH:
            for seed in SEEDS:
                for m in ["random", "masked"]:
                    d = json.loads(
                        Path(f"results/probes/{a}-{seed}-{m}.json").read_text()
                    )
                    self.assertEqual((a, seed, m), (d["arch"], d["seed"], d["mode"]))
                    self.assertTrue(np.isfinite(list(d["diagnostics"].values())).all())
                    for b in BUDGETS:
                        item = d["results"][str(b)]
                        q = np.asarray(item["scores"])
                        self.assertEqual(q.shape, (968,))
                        yv = np.arange(460) % 2
                        f, _, th = roc_curve(yv, q[:460], drop_intermediate=False)
                        cut = th[f <= 0.05][-1]
                        self.assertEqual(cut, item["threshold"])
                        for k, v, y in [
                            ("test", q[460:918], np.arange(458) % 2),
                            ("external", q[918:], ext),
                        ]:
                            self.assertAlmostEqual(roc_auc_score(y, v), item[k]["auc"])
                            self.assertAlmostEqual(
                                (v[y == 1] >= cut).mean(), item[k]["recall"]
                            )
                            self.assertAlmostEqual(
                                (v[y == 0] >= cut).mean(), item[k]["fpr"]
                            )

    def test_verify_digests(self):
        import json
        import tempfile
        from pathlib import Path
        from scale.train import save
        from scale.verify import verify

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp) / "records"
            wt_dir = Path(tmp) / "weights"
            rec_dir.mkdir()
            wt_dir.mkdir()
            digest = save(wt_dir / "sample.npz", [np.ones(4, dtype=np.float32)])
            (rec_dir / "sample.json").write_text(json.dumps({"sha256": digest}))
            verify(rec_dir, wt_dir, expected=1)
            with self.assertRaises(ValueError):
                verify(rec_dir, wt_dir, expected=2)
            (rec_dir / "sample.json").write_text(json.dumps({"sha256": "0" * 64}))
            with self.assertRaises(ValueError):
                verify(rec_dir, wt_dir, expected=1)
            (wt_dir / "sample.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                verify(rec_dir, wt_dir, expected=1)
