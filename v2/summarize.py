"""Reconstruct all summary tables and the report figure from per-seed scores."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .adapt import METHODS, BASE, SEEDS, BUDGETS


def collect(root):
    rows = []
    outputs = {}
    for m in BASE + METHODS:
        for seed in SEEDS:
            d = json.loads((root / f"{m}-{seed}.json").read_text())
            for stage in ("frozen", "matched", "tuned"):
                if stage not in d:
                    continue
                res = d[stage]
                for b in BUDGETS:
                    rec = (res if stage == "tuned" else res["budgets"])[str(b)]
                    n = (
                        d.get("matched_epoch", 0)
                        if stage == "matched"
                        else d.get("training", {}).get("epochs", 0)
                    )
                    row = dict(
                        method=m,
                        seed=seed,
                        stage=stage,
                        labels=b,
                        epochs=n,
                        est_pretrain_s=d.get(
                            "matched_seconds" if stage == "matched" else "full_seconds",
                            0,
                        ),
                        validation=rec["validation"],
                        threshold=rec["threshold"],
                        knn=rec.get("knn"),
                        adapt_s=rec.get("seconds"),
                        chosen_step=rec.get("step"),
                        **res.get("diagnostics", {}),
                    )
                    for split in ("test", "external"):
                        for k, v in rec[split].items():
                            row[split + "_" + k] = v
                    rows.append(row)
                    outputs[m, stage, b, seed] = np.asarray(rec["scores"][460:918])
    frame = pd.DataFrame(rows)
    assert len(frame) == 720
    return frame, outputs


def paired_interval(outputs, chosen, base, stage, b):
    # AUROC is a weighted sum of wins across all positive-negative pairs.
    def wins(m, stage):
        matrices = []
        for seed in SEEDS:
            s = outputs[m, stage, b, seed]
            delta = s[1::2, None] - s[None, ::2]
            matrices.append((delta > 0) + 0.5 * (delta == 0))
        return np.mean(matrices, axis=0)

    diff = wins(chosen, stage) - wins(base, "frozen" if base == "Random" else "tuned")
    n = len(diff)
    counts = (
        np.random.default_rng(2026).multinomial(n, np.full(n, 1 / n), size=2000) / n
    )
    estimates = ((counts @ diff) * counts).sum(1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def qualify(curve):
    ok = curve[(curve.test_recall >= 0.90) & (curve.test_fpr <= 0.05)]
    return int(ok.index.min()) if len(ok) else None


def select(means, outputs):
    results = {}
    for stage in ("frozen", "matched", "tuned"):
        pick = (
            means.xs((stage, 512), level=("stage", "labels"))
            .loc[METHODS]
            .validation.idxmax()
        )
        base = "Supervised" if stage == "tuned" else "Random"
        ref = "tuned" if base == "Supervised" else "frozen"
        target = qualify(means.loc[pick, stage, :])
        baseline = qualify(means.loc[base, ref, :])
        results[stage] = dict(
            method=pick,
            base=base,
            first_budget=target,
            reference_budget=baseline,
            saving=baseline - target if target and baseline else None,
            delta={b: paired_interval(outputs, pick, base, stage, b) for b in BUDGETS},
        )
    return results


def plot(means, picks, report):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, stage, title in zip(
        axes,
        ["frozen", "matched", "tuned"],
        ["Frozen · 32 epochs", "Frozen · 6 s cap", "Full fine-tuning"],
    ):
        rec = picks[stage]
        ref = "tuned" if stage == "tuned" else "frozen"
        for method, mode, color, marker in [
            (rec["base"], ref, "#687a90", "s"),
            (rec["method"], stage, "#00776c", "o"),
        ]:
            curve = means.loc[method, mode, :]
            ax.plot(
                [0, 1, 2],
                curve.test_auc,
                marker=marker,
                color=color,
                linewidth=2,
                label=method,
            )
        ax.set_xticks([0, 1, 2], BUDGETS)
        ax.set_xlim(-0.15, 2.15)
        ax.set_xlabel("Training images")
        ax.set_title(title, color="#112a45", weight="bold")
        ax.axhline(0.5, color="#9facbc", linestyle=":")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    axes[0].set_ylabel("Simulated test AUROC")
    axes[0].set_ylim(0.4, 1.02)
    fig.tight_layout()
    fig.savefig(report / "v2curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def table(means, picks, report):
    lines = []
    for m in METHODS:
        a = means.loc[m, "frozen", 512]
        k = means.loc[m, "matched", 512]
        t = means.loc[m, "tuned", 512]
        lines.append(
            " & ".join(
                [
                    m,
                    f"{a.est_pretrain_s:.1f}",
                    f"{k.epochs:.0f}",
                    f"{k.test_auc:.3f}",
                    f"{a.test_auc:.3f}",
                    f"{a.knn:.3f}",
                    f"{t.test_auc:.3f}",
                    f"{t.external_auc:.3f}",
                    f"{100 * t.test_recall:.1f}",
                    f"{100 * t.test_fpr:.1f}",
                ]
            )
            + r"\\"
        )
    (report / "v2rows.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for stage, title in [
        ("frozen", "Frozen"),
        ("matched", "Time cap"),
        ("tuned", "Tuned"),
    ]:
        p = picks[stage]
        a = means.loc[p["method"], stage, 512]
        delta, low, high = p["delta"][512]
        lines.append(
            f"{title} & {p['method']} & {a.validation:.3f} & {a.test_auc:.3f} & {delta:+.3f} & [{low:+.3f}, {high:+.3f}]"
            + r"\\"
        )
    (report / "v2picks.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for m in BASE + [picks["tuned"]["method"]]:
        mode = "frozen" if m == "Random" else "tuned"
        curve = means.loc[m, mode, :]
        x = curve.loc[512]
        lines.append(
            " & ".join(
                [
                    m,
                    *[f"{v:.3f}" for v in curve.test_auc],
                    f"{x.external_auc:.3f}",
                    f"{100 * x.test_recall:.1f}",
                    f"{100 * x.test_fpr:.1f}",
                    f"{100 * x.external_recall:.1f}",
                ]
            )
            + r"\\"
        )
    (report / "v2controls.tex").write_text("\n".join(lines) + "\n")


def main():
    folder = Path("results")
    report = Path("report")
    frame, outputs = collect(folder / "v2")
    frame.to_csv(folder / "v2_scores.csv", index=False)
    means = (
        frame.drop(columns=["seed"])
        .groupby(["method", "stage", "labels"])
        .mean(numeric_only=True)
        .sort_index()
    )
    means["test_seed_sd"] = frame.groupby(["method", "stage", "labels"]).test_auc.std()
    means.to_csv(folder / "v2_means.csv")
    picks = select(means, outputs)
    (folder / "v2_selection.json").write_text(json.dumps(picks, indent=2) + "\n")
    tuned = picks["tuned"]
    m = tuned["method"]
    delta, lo, hi = tuned["delta"][512]
    direction = (
        "includes zero"
        if lo <= 0 <= hi
        else ("lies above zero" if lo > 0 else "lies below zero")
    )
    (report / "v2finding.tex").write_text(
        f"At 512 labels the paired interval for {m} after fine-tuning {direction}. "
        "The comparison concerns ranking on simulated marks. It cannot establish the number of workshop labels saved.\n"
    )

    def outcome(name, value):
        if value is None:
            return f"{name} missed the joint target at all three budgets. "
        return f"{name} first qualified with {value} images. "

    decision = outcome("Supervised training", tuned["reference_budget"]) + outcome(
        f"Fine-tuned {m}", tuned["first_budget"]
    )
    if tuned["saving"] is None:
        decision += "We cannot report a numerical reduction in training labels."
    else:
        decision += f"The simulated difference is {tuned['saving']} training images."
    (report / "v2decision.tex").write_text(decision + "\n")
    plot(means, picks, report)
    table(means, picks, report)
    print((report / "v2picks.tex").read_text())
    print((report / "v2controls.tex").read_text())


if __name__ == "__main__":
    main()
