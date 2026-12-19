"""Out-of-source diagnostics for one predeclared checkpoint per backbone."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from field.prepare import groups
from field.surface import ROOT
from field.surface_data import read, resize
from field.workshop import digest, load_model, metrics
from prepare import fetch

BANKS = {
    "magnetic": (
        "alex000kim/magnetic-tile-surface-defects",
        "e2dd542a07bf881d5a642f862502c25a4ea039c05e151b825a89a688b006023f",
    ),
    "tasin99": (
        "tasin99/crack-tiles",
        "4503c6f3468917fa2cd1e4807d7e7e1ef78381ef0af37c1dae0258bb14c7ee2f",
    ),
}


def prepare():
    frames = []
    arrays = []
    orig = np.load("data/surface.npz")
    source = np.concatenate(
        [
            orig["train"],
            orig["normal"],
            orig["poly"],
            orig["external"],
            orig["test"][::2],
            orig["val"][::2],
        ]
    )
    for key, (slug, sha) in BANKS.items():
        f = key + ".zip"
        fetch("https://www.kaggle.com/api/v1/datasets/download/" + slug, f, sha)
        rows = []
        images = []
        with zipfile.ZipFile("data/" + f) as archive:
            for name in sorted(archive.namelist()):
                if key == "magnetic":
                    if not name.endswith(".jpg") or not name.startswith(
                        ("MT_Free/", "MT_Crack/")
                    ):
                        continue
                    label = int(name.startswith("MT_Crack/"))
                else:
                    label = int(name.startswith("cracktile/cracktile/"))
                raw = archive.read(name)
                h = hashlib.sha256(raw).hexdigest()
                images.append(resize(read(raw, h)))
                rows.append([key, h, label])
        frames.extend(rows)
        arrays.extend(images)
    table = pd.DataFrame(frames, columns=["bank", "sha256", "label"])
    g = groups(np.concatenate([source, arrays]))
    table["group"] = g[len(source) :]
    keep = (
        ~table.group.isin(g[: len(source)])
        & ~table.group.duplicated()
        & (table.groupby("group").label.transform("nunique") == 1)
    )
    table["keep"] = keep
    print(table.groupby(["bank", "keep", "label"]).size())
    table.to_csv("results/transfer_sources.csv", index=False)
    np.save("data/transfer.npy", np.stack(arrays)[keep])


def score():
    table = pd.read_csv("results/transfer_sources.csv").query("keep").copy()
    x = np.load("data/transfer.npy")
    selection = pd.read_csv("results/surface_means.csv")
    rows = []
    for arch, part in selection.groupby("arch"):
        arm = part.loc[part.validation.idxmax(), "arm"]
        name = f"{arch}-{arm}-11"
        rec = json.loads((ROOT / (name + ".json")).read_text())
        weights = Path("data") / (name + ".npz")
        run = load_model(weights, rec)
        s = run(x)
        out = table.copy()
        out["score"] = s
        out["arch"] = arch
        out["arm"] = arm
        out["threshold"] = rec["threshold"]
        out["checkpoint"] = digest(weights)
        rows.append(out)
        print(name, flush=True)
    pd.concat(rows).to_csv("results/transfer_scores.csv", index=False)


def summarize():
    df = pd.read_csv("results/transfer_scores.csv")
    source = pd.read_csv("results/transfer_sources.csv").query("keep")
    sel = pd.read_csv("results/surface_means.csv")
    rows = []
    for (arch, arm), all_data in df.groupby(["arch", "arm"]):
        candidates = sel[sel.arch == arch]
        assert arm == candidates.loc[candidates.validation.idxmax(), "arm"]
        assert (
            all_data.sha256.tolist() == source.sha256.tolist()
            and all_data.label.tolist() == source.label.tolist()
        )
        rec = json.loads((ROOT / f"{arch}-{arm}-11.json").read_text())
        for bank, t in all_data.groupby("bank"):
            y = t.label.to_numpy()
            s = t.score.to_numpy()
            np.testing.assert_allclose(t.threshold, rec["threshold"])
            m = metrics(y, s, rec["threshold"])
            rows.append(
                [
                    bank,
                    arch,
                    arm,
                    m["auc"],
                    average_precision_score(y, s),
                    m["recall"]["count"],
                    y.sum(),
                    m["false_alarm_rate"]["count"],
                    len(y) - y.sum(),
                ]
            )
    result = pd.DataFrame(
        rows,
        columns=[
            "bank",
            "arch",
            "arm",
            "auc",
            "ap",
            "caught",
            "cracks",
            "alerts",
            "controls",
        ],
    )
    print(result.to_string(index=False))
    result.to_csv("results/transfer_summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "score", "summarize"])
    args = ap.parse_args()
    if args.mode == "prepare":
        prepare()
    else:
        if args.mode == "score":
            score()
        summarize()
