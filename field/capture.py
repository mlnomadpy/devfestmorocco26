"""Check the physical-piece manifest before fitting. No images are uploaded."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def validate(df):
    cols = pd.read_csv(Path(__file__).with_name("capture.csv")).columns
    if df.empty or not set(cols) <= set(df) or df[cols].isna().any().any():
        raise ValueError("Missing piece or field")
    if (
        df.piece_id.duplicated().any()
        or pd.concat([df.left_image, df.right_image]).duplicated().any()
    ):
        raise ValueError("Repeated physical piece or image path")
    for col in ("batch", "design"):
        if (df.groupby(col).split.nunique() > 1).any():
            raise ValueError(f"{col} crosses splits")
    for col, allowed in [
        ("split", {"train", "val", "test"}),
        ("sampling", {"random", "enriched"}),
    ] + [
        (k, {"crack", "sound", "uncertain"})
        for k in ["review_a", "review_b", "decision"]
    ]:
        if not set(df[col]) <= allowed:
            raise ValueError(col)
    if (df.loc[df.split == "test", "sampling"] != "random").any():
        raise ValueError("Natural-rate test must use random sampling")
    for col in ["review_seconds", "mm_per_pixel"]:
        x = df[col].astype(float)
        if not (np.isfinite(x) & (x > 0)).all():
            raise ValueError(col)


if __name__ == "__main__":
    validate(pd.read_csv(sys.argv[1], dtype=str))
    print("Manifest checks passed")
