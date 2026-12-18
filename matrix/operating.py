"""Diagnostic upper bound for archived scores at the 90% / 5% operating point."""

import numpy as np
from sklearn.metrics import roc_auc_score

from .analyze import collect


def envelope(scores):
    """Respect ties and the >= convention for the positive class."""
    x = np.asarray(scores)
    if x.shape != (458,) or not np.isfinite(x).all():
        raise ValueError("Expected 229 finite pairs")
    clean, defect = x[::2], x[1::2]
    max_tp = int((defect > np.sort(clean)[-12]).sum())
    min_fp = int((clean >= np.sort(defect)[-207]).sum())
    assert (max_tp >= 207) == (min_fp <= 11)
    return max_tp, min_fp


def main():
    df, scores = collect(check=True)
    vectors = [
        scores[r.arch, r.method, r.seed, r.stage, r.budget] for r in df.itertuples()
    ]
    out = df[
        ["arch", "method", "seed", "stage", "budget", "test_recall", "test_fpr"]
    ].copy()
    out[["max_tp_at_11_fp", "min_fp_at_207_tp"]] = np.array(
        [envelope(v) for v in vectors]
    )
    out["paired_win"] = [
        float(0.5 + 0.5 * np.sign(v[1::2] - v[::2]).mean()) for v in vectors
    ]
    out["partial_auc"] = [
        roc_auc_score(np.arange(458) % 2, v, max_fpr=0.05) for v in vectors
    ]
    # Scenario only. This prevalence is not an estimate for a real workshop.
    out["alerts_per_1000_at_1pct"] = 10 * out.test_recall + 990 * out.test_fpr
    out["misses_per_1000_at_1pct"] = 10 * (1 - out.test_recall)
    out.to_csv("results/matrix_operating.csv", index=False)
    print(
        out.groupby("arch").agg({"max_tp_at_11_fp": "max", "min_fp_at_207_tp": "min"})
    )


if __name__ == "__main__":
    main()
