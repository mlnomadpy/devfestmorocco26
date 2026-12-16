import json
from pathlib import Path
import tempfile
import unittest
import jax
import numpy as np
from jax import numpy as j, random as r
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
import pandas as pd
from v2.model import init, tokens, std, D
from v2.loss import METHODS, mask_for, loss
from v2.pretrain import SEEDS, save, restore
from v2.adapt import BUDGETS, BASE, time_match
from v2.kernel import row_norm


class Architecture(unittest.TestCase):
    def test_masks(self):
        for method, count in [
            ("I-JEPA", 49),
            ("V-JEPA", 49),
            ("MAE", 108),
            ("BEiT", 72),
        ]:
            mask = mask_for(method, r.key(11), 5)
            np.testing.assert_array_equal(mask.sum(1), np.full(5, count))
            if count == 49:
                for target in np.asarray(mask).reshape(-1, 12, 12):
                    i, jj = np.where(target)
                    self.assertEqual((np.ptp(i), np.ptp(jj)), (6, 6))

    def test_patchorder(self):
        x = np.arange(96 * 96 * 3).reshape(1, 96, 96, 3)
        z = tokens(x)
        np.testing.assert_array_equal(z[0, 13].reshape(8, 8, 3), x[0, 8:16, 8:16])

    def test_pallas(self):
        x = r.normal(r.key(3), (32, 128))
        g = r.normal(r.key(4), x.shape)
        if jax.default_backend() != "cpu" and "T4" in jax.devices()[0].device_kind:
            self.skipTest("T4 Triton compilation unsupported")
        a, ga = jax.vjp(std, x)
        b, gb = jax.vjp(row_norm, x)
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(ga(g)[0], gb(g)[0], atol=2e-5, rtol=2e-5)

    def test_saved_encoder(self):
        p = init(11, "Random")["enc"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "enc.npz"
            save(path, p)
            actual = restore(path)
        for a, b in zip(jax.tree.leaves(p), jax.tree.leaves(actual), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_gradients_trace(self):
        for method in METHODS:
            p = init(11, method)
            aux = j.zeros((1024, D)) if method == "MoCo" else j.zeros(64)

            def fn(w):
                return loss(
                    method,
                    w,
                    p,
                    p,
                    aux,
                    j.zeros((4, 96, 96, 3), j.uint8),
                    r.key(4),
                    0,
                    32,
                    j.zeros(4, j.int32),
                )

            (value, state), grads = jax.eval_shape(
                jax.value_and_grad(fn, has_aux=True), p
            )
            self.assertEqual(value.shape, ())
            self.assertEqual(state.shape, aux.shape)
            self.assertEqual(jax.tree.structure(grads), jax.tree.structure(p))


class Scores(unittest.TestCase):
    def test_all_results(self):
        root = Path("results/v2")
        external = pd.read_csv("results/external.csv").label.values
        self.assertEqual(len(list(root.glob("*.json"))), 90)
        count = 0
        for m in METHODS + BASE:
            records = [
                json.loads((root / f"{m}-{seed}.json").read_text()) for seed in SEEDS
            ]
            if m in METHODS:
                e, cost = time_match([item["training"] for item in records])
                self.assertLessEqual(e * cost, 6)
                self.assertEqual(e % 4, 0)
            for seed, item in zip(SEEDS, records):
                self.assertEqual((item["method"], item["seed"]), (m, seed))
                if m in METHODS:
                    self.assertEqual(item["matched_epoch"], e)
                    self.assertEqual(len(item["training"]["history"]), 32)
                    self.assertTrue(np.isfinite(item["training"]["history"]).all())
                modes = (
                    ["frozen", "tuned", "matched"]
                    if m in METHODS
                    else ["frozen"]
                    if m == "Random"
                    else ["tuned"]
                )
                for mode in modes:
                    if mode != "tuned":
                        self.assertTrue(
                            np.isfinite(list(item[mode]["diagnostics"].values())).all()
                        )
                    for b in BUDGETS:
                        count += 1
                        rec = (
                            item[mode] if mode == "tuned" else item[mode]["budgets"]
                        )[str(b)]
                        if mode == "tuned":
                            self.assertEqual(
                                rec["step"], max(rec["history"], key=lambda x: x[2])[0]
                            )
                        s = np.array(rec["scores"])
                        self.assertEqual(len(s), 968)
                        self.assertTrue(np.isfinite(s).all())
                        yv = np.arange(460) % 2
                        self.assertAlmostEqual(
                            rec["validation"], roc_auc_score(yv, s[:460])
                        )
                        fp, _, th = roc_curve(yv, s[:460], drop_intermediate=False)
                        cutoff = th[fp <= 0.05][-1]
                        self.assertEqual(rec["threshold"], cutoff)
                        for split, y, v in [
                            ("test", np.arange(458) % 2, s[460:918]),
                            ("external", external, s[918:]),
                        ]:
                            d = rec[split]
                            self.assertAlmostEqual(d["auc"], roc_auc_score(y, v))
                            self.assertAlmostEqual(
                                d["ap"], average_precision_score(y, v)
                            )
                            self.assertAlmostEqual(
                                d["recall"], (v[y == 1] >= cutoff).mean()
                            )
                            self.assertAlmostEqual(
                                d["fpr"], (v[y == 0] >= cutoff).mean()
                            )
        self.assertEqual(count, 720)


class Inference(unittest.TestCase):
    def test_pair_difference(self):
        from v2.summarize import paired_interval

        scores = {}
        for seed in SEEDS:
            scores["example", "tuned", 32, seed] = np.arange(458) % 2
            scores["Supervised", "tuned", 32, seed] = np.zeros(458)
        np.testing.assert_allclose(
            paired_interval(scores, "example", "Supervised", "tuned", 32), 0.5
        )

    def test_time_cap(self):
        examples = [
            dict(
                epochs=32,
                history=[[i, 1, 15.0 if i <= 2 and seed==11 else 0.44] for i in range(1, 33)],
            )
            for seed in SEEDS
        ]
        epoch, cost = time_match(examples)
        self.assertEqual(epoch, 12)
        self.assertLessEqual(epoch * cost, 6)
        self.assertGreater((epoch + 4) * cost, 6)

    def test_target_needs_both_limits(self):
        from v2.summarize import qualify

        frame = pd.DataFrame(
            dict(test_recall=[0.91, 0.89, 0.95], test_fpr=[0.06, 0.03, 0.052]),
            index=BUDGETS,
        )
        self.assertIsNone(qualify(frame))
        frame.loc[512, "test_fpr"] = 0.05
        self.assertEqual(qualify(frame), 512)
