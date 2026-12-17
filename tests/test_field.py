import unittest

import jax.numpy as j
import numpy as np
import pandas as pd
from jax import random

from field.augment import sample_images, view
from matrix.run import duration


class Field(unittest.TestCase):
    def test_groups(self):
        df = pd.read_csv("results/field_groups.csv")
        self.assertEqual(df.groupby("group").split.nunique().max(), 1)
        self.assertEqual(sorted(df.split.value_counts()), [229, 230, 1074])
        self.assertEqual(duration("vit_tiny", True), 400)
        self.assertEqual(duration("vit_tiny", False), 200)

    def test_views(self):
        a = j.full((128, 16, 16, 3), 128, j.uint8).at[:, 2, 4, :].set(255)
        b = view(a, random.key(2))
        self.assertEqual(
            len(np.unique(np.argmax(np.asarray(b[..., 0]).reshape(128, -1), axis=1))), 8
        )

        def draw(k):
            return np.asarray(sample_images(a, j.arange(8), random.key(k)))

        np.testing.assert_array_equal(draw(1), draw(1))
        np.testing.assert_array_equal(draw(1)[::2], a[:8:2])
        self.assertFalse(np.array_equal(draw(1)[1::2], draw(2)[1::2]))

    def test_piece_manifest(self):
        from field.capture import validate

        cols = pd.read_csv("field/capture.csv").columns
        df = pd.DataFrame(
            [
                [
                    "A",
                    "F",
                    "B",
                    "D",
                    "test",
                    "random",
                    "x",
                    "y",
                    0.1,
                    "sound",
                    "crack",
                    "uncertain",
                    13,
                    "glare",
                ]
            ],
            columns=cols,
        )
        validate(df)
        with self.assertRaises(ValueError):
            validate(df.assign(sampling="enriched"))
        with self.assertRaises(ValueError):
            validate(
                pd.concat(
                    [
                        df,
                        df.assign(
                            piece_id="B", split="train", left_image="l", right_image="r"
                        ),
                    ]
                )
            )

    def test_archived_scores(self):
        import json
        from pathlib import Path

        from matrix.analyze import verify

        labels = pd.read_csv("results/external.csv").label.values
        for path in Path("results/field_trial").glob("*/*.json"):
            with self.subTest(path=path):
                record = json.loads(path.read_text())
                verify(record, labels)
                self.assertEqual(
                    record["selected"],
                    max(record["history"], key=lambda item: item[2])[0],
                )
                self.assertEqual(
                    record["epochs"], 300 if path.parent.name == "vit300" else 150
                )
