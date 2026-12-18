"""Measure label savings and cross-backbone rank stability from the full grid."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from scale.models import ARCHS
from scale.train import BUDGETS, SEEDS

from .tasks import METHODS

ROOT = Path("results/matrix")
STAGES = ("frozen", "matched", "tuned")
NAMES = {"resnet18": "ResNet-18", "vit_tiny": "ViT-Tiny/16"}


def read(path):
    return json.loads(path.read_text())


def verify(d, ext):
    s = np.asarray(d["scores"])
    assert s.shape == (968,) and np.isfinite(s).all()
    y = np.arange(460) % 2
    f, _, th = roc_curve(y, s[:460], drop_intermediate=False)
    cut = th[f <= 0.05][-1]
    if np.isposinf(cut):
        assert s.max() <= 1
        cut = 2.0
    np.testing.assert_allclose(
        [cut, roc_auc_score(y, s[:460])], [d["threshold"], d["validation"]]
    )
    for split, v, y in [
        ("test", s[460:918], np.arange(458) % 2),
        ("external", s[918:], ext),
    ]:
        p = d[split]
        measured = [
            roc_auc_score(y, v),
            average_precision_score(y, v),
            (v[y == 1] >= cut).mean(),
            (v[y == 0] >= cut).mean(),
        ]
        np.testing.assert_allclose(
            [p[k] for k in ("auc", "ap", "recall", "fpr")], measured
        )


def schedule(arch, field):
    factor = 2 if field and arch == "vit_tiny" else 1
    return 200 * factor, 150 * factor


def collect(check=False, partial=False, field=False):
    root = Path("results/field_matrix") if field else ROOT
    protocol = read(root / "protocol.json") if field and root.exists() else None
    rows = []
    ext = pd.read_csv("results/external.csv").label.values
    scores = {}
    for a in ARCHS:
        for m in METHODS:
            for s in SEEDS:
                folder = root / f"{a}-{m}-{s}"
                if partial and not (folder / "done.json").exists():
                    continue
                assert read(folder / "done.json") == {"method": m, "seed": s, "arch": a}
                pre = read(folder / "pre.json")
                assert (pre["method"], pre["arch"], pre["seed"]) == (m, a, s)
                pre_epochs, epochs = schedule(a, field)
                assert pre["epochs"] == pre_epochs and pre["updates"] == 33 * pre_epochs
                trace = np.array(pre["history"])
                assert trace.shape == (pre_epochs, 3) and np.isfinite(trace).all()
                assert (np.diff(trace[:, 2]) > 0).all() and (
                    trace[:, 0] == np.arange(1, pre_epochs + 1)
                ).all()
                frozen = read(folder / "frozen.json")
                for stage in STAGES:
                    for b in BUDGETS:
                        if stage == "frozen":
                            d = frozen["budgets"][str(b)]
                        else:
                            d = read(folder / f"{a}-{s}-{stage}-{b}.json")
                            assert (d["arch"], d["seed"], d["mode"], d["budget"]) == (
                                a,
                                s,
                                stage,
                                b,
                            )
                            assert (
                                d["epochs"] == epochs
                                and d["updates"] == epochs * b // 32
                            )
                            assert (
                                len(d["history"]) == epochs // 10
                                and np.isfinite(d["history"]).all()
                            )
                            best = max(d["history"], key=lambda x: x[2])
                            assert best[0] == d["selected"] and np.isclose(
                                best[2], d["validation"]
                            )
                        if check:
                            verify(d, ext)
                        scores[a, m, s, stage, b] = np.array(d["scores"][460:918])
                        row = dict(
                            arch=a,
                            method=m,
                            seed=s,
                            stage=stage,
                            budget=b,
                            validation=d["validation"],
                            threshold=d["threshold"],
                            selected=d.get("selected"),
                            pretrain_s=trace[-1, 2],
                            warm_epoch_s=np.median(np.diff(trace[9:, 2])),
                            final_loss=trace[-10:, 1].mean(),
                            **frozen["diagnostics"],
                        )
                        for split in ("test", "external"):
                            for k, v in d[split].items():
                                row[split + "_" + k] = v
                        rows.append(row)
        for s in SEEDS:
            for b in BUDGETS:
                source = Path(
                    "results/paired_field/fixed_label" if field else "results/scale"
                )
                f = source / f"{a}-{s}-scratch-{b}.json"
                if partial and not f.exists():
                    continue
                d = read(f)
                if field:
                    if (
                        protocol is not None
                        and protocol["data_sha256"] != d["data_sha256"]
                    ):
                        raise ValueError("Grouped baseline and encoder datasets differ")
                    assert d["epochs"] == schedule(a, True)[1] and not d["alternate"]
                    if check:
                        verify(d, ext)
                scores[a, "Scratch", s, "matched", b] = np.array(d["scores"][460:918])
    frame = pd.DataFrame(rows)
    if not partial:
        assert len(frame) == 1350
    return frame, scores


def interval(scores, a, m, b, stage="matched"):
    def wins(method, mode):
        x = np.asarray([scores[a, method, s, mode, b] for s in SEEDS])
        d = x[:, 1::2, None] - x[:, None, ::2]
        return ((d > 0) + 0.5 * (d == 0)).mean(0)

    delta = wins(m, stage) - wins("Scratch", "matched")
    w = np.random.default_rng(2026).multinomial(229, np.ones(229) / 229, 5000) / 229
    lo, hi = np.quantile(((w @ delta) * w).sum(1), [0.025, 0.975])
    return {"diff": float(delta.mean()), "low": float(lo), "high": float(hi)}


def summarize(df):
    index = ["arch", "method", "stage", "budget"]
    grouped = df.groupby(index)
    out = grouped.mean(numeric_only=True).drop(columns=["seed"])
    out["seed_sd"] = grouped.test_auc.std()
    out["runs"] = grouped.seed.nunique()
    return out


def qualify(d):
    ok = d[(d.test_recall >= 0.90) & (d.test_fpr <= 0.05)]
    return int(ok.index.min()) if len(ok) else None


def select(avg, scores, field=False):
    report = {}
    if field:
        scratch = (
            pd.read_csv("results/paired_field.csv").query("arm == 'fixed_label'").copy()
        )
        scratch["mode"] = "scratch"
    else:
        scratch = pd.read_csv("results/scale_runs.csv")
    for a in ARCHS:
        d = avg.loc[a]
        t = d.xs(("matched", 512), level=("stage", "budget"))
        tuned = d.xs(("tuned", 512), level=("stage", "budget"))
        m = t.validation.idxmax()
        frozen = d.xs(("frozen", 512), level=("stage", "budget"))
        baseline = (
            scratch[(scratch.arch == a) & (scratch["mode"] == "scratch")]
            .groupby("budget")
            .mean(numeric_only=True)
        )
        report[a] = {
            "method": m,
            "delta": {b: interval(scores, a, m, b) for b in BUDGETS},
            "pre_budget": qualify(d.loc[m, "matched", :]),
            "scratch_budget": qualify(baseline),
            "frozen_method": frozen.validation.idxmax(),
            "tuned_method": tuned.validation.idxmax(),
            "positive": int((t.test_auc > baseline.loc[512].test_auc).sum()),
            "tuned_better": int((tuned.test_auc > t.test_auc).sum()),
            "median": float(t.test_auc.median()),
            "frozen_vs_matched": float(
                spearmanr(frozen.test_auc, t.test_auc).statistic
            ),
            "matched_vs_tuned": float(spearmanr(t.test_auc, tuned.test_auc).statistic),
            "rank_vs_matched": float(spearmanr(t["rank"], t.test_auc).statistic),
            "rank_vs_frozen": float(
                spearmanr(frozen["rank"], frozen.test_auc).statistic
            ),
            "sim_vs_external": float(spearmanr(t.test_auc, t.external_auc).statistic),
        }
    for stage, key in [
        ("matched", "spearman"),
        ("frozen", "spearman_frozen"),
        ("tuned", "spearman_tuned"),
    ]:
        pivot = avg.xs((stage, 512), level=("stage", "budget")).test_auc.unstack(0)
        report[key] = float(spearmanr(pivot.resnet18, pivot.vit_tiny).statistic)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--field", action="store_true")
    a = ap.parse_args()
    prefix = "results/field_matrix" if a.field else "results/matrix"
    df, scores = collect(check=a.check, partial=a.partial, field=a.field)
    if not len(df):
        return
    if a.partial:
        print(df.groupby(["arch", "method"]).seed.nunique().unstack(0).to_string())
        return
    avg = summarize(df)
    df.to_csv(prefix + "_runs.csv", index=False)
    avg.to_csv(prefix + "_means.csv")
    sel = select(avg, scores, field=a.field)
    Path(prefix + "_selection.json").write_text(json.dumps(sel, indent=2) + "\n")
    print(json.dumps(sel, indent=2))


if __name__ == "__main__":
    main()
