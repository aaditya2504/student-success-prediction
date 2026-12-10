"""
Phase 2 experiments on the FULL dataset (395 students).

Usage:  python scripts/run_phase2.py            # full run, 5 folds x 5 repeats
        python scripts/run_phase2.py --quick    # 5 folds x 1 repeat, for a smoke test

Protocol
--------
* Repeated stratified 5-fold CV (5 repeats = 25 folds, seed 42). Every model
  sees the same folds, so comparisons are paired.
* Hyperparameters (MLP size/L2/dropout, selector method and k) were chosen
  beforehand on different folds (seed 7, see scripts/tune_phase2.py), so the
  reported folds were never used for tuning.
* All learned steps (feature selection, base models, meta-learner) are fit on
  the training fold only.

Outputs (results/):
  phase2_folds.csv        per-fold metrics for every model
  phase2_summary.md       mean ± std table and paired significance tests
  phase2_metrics.png      F1 and ROC-AUC by model
  feature_importance.png  scratch-RF importance on the full data, top 16 marked
  stacking_weights.txt    meta-learner coefficients on the full data
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from student_project.phase2 import (FeatureSelector, GBModel, MLPClassifier, RFModel, Selected,
                                    StackingClassifier, evaluate, forest_importance, load_full,
                                    paired_test, summarize)
from student_project.student_project import RandomForest

K, METHOD = 16, "forest"
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)


class Dummy:
    """Always predicts the training majority class (Phase 1 baseline)."""
    def __init__(self, s=None):
        pass

    def fit(self, X, y):
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.p_)
        return np.column_stack([1 - p, p])


gb = lambda s: GBModel(s)
rf = lambda s: RFModel(s)
mlp = lambda s: MLPClassifier(random_state=s)
fs = lambda make: (lambda s: Selected(FeatureSelector(K, METHOD, s), make(s)))

MODELS = {
    # Phase 1 baselines
    "Majority baseline": lambda s: Dummy(),
    "GB (Phase 1)": gb,
    "RF scratch (Phase 1)": rf,
    # Extension 1: feature selection
    "GB + FS": fs(gb),
    "RF + FS": fs(rf),
    # Extension 2: neural network
    "MLP": mlp,
    "MLP + FS": fs(mlp),
    # Extension 3: stacking (ablation without the MLP, then full)
    "Stack GB+RF + FS": fs(lambda s: StackingClassifier({"GB": gb, "RF": rf}, random_state=s)),
    "Stack GB+RF+MLP + FS": fs(lambda s: StackingClassifier({"GB": gb, "RF": rf, "MLP": mlp}, random_state=s)),
}

COMPARISONS = [
    ("GB (Phase 1)", "GB + FS"),
    ("RF scratch (Phase 1)", "RF + FS"),
    ("MLP", "MLP + FS"),
    ("GB (Phase 1)", "MLP + FS"),
    ("RF scratch (Phase 1)", "MLP + FS"),
    ("GB + FS", "Stack GB+RF+MLP + FS"),
    ("RF + FS", "Stack GB+RF+MLP + FS"),
    ("MLP + FS", "Stack GB+RF+MLP + FS"),
    ("Stack GB+RF + FS", "Stack GB+RF+MLP + FS"),
    ("RF scratch (Phase 1)", "Stack GB+RF+MLP + FS"),
]


def main():
    quick = "--quick" in sys.argv
    X_df, y = load_full()
    X = X_df.to_numpy()
    names = list(X_df.columns)
    print(f"Full dataset: {X.shape[0]} students, {X.shape[1]} features, at-risk rate {y.mean():.3f}")

    t = time.time()
    res = evaluate(MODELS, X, y, n_splits=5, n_repeats=1 if quick else 5, random_state=42)
    print(f"CV finished in {time.time() - t:.0f}s\n")
    res.to_csv(OUT / "phase2_folds.csv", index=False)

    summary = summarize(res)
    tests = pd.DataFrame([paired_test(res, a, b, m) for a, b in COMPARISONS for m in ("f1", "auc")])
    print(summary.to_string(), "\n")
    print(tests.round(4).to_string(index=False))

    # --- feature importance on full data, for interpretation ----------------
    rf_full = RandomForest(n_estimators=300, max_depth=6, random_state=42, max_features="sqrt").fit(X, y)
    imp = forest_importance(rf_full, X.shape[1])
    order = np.argsort(imp)[::-1]
    top = [names[i] for i in order[:K]]

    # --- stacking weights on full data --------------------------------------
    sel = FeatureSelector(K, METHOD, 42).fit(X, y)
    stack = StackingClassifier({"GB": gb, "RF": rf, "MLP": mlp}, random_state=42).fit(sel.transform(X), y)
    coefs = dict(zip(stack.names_, stack.meta_.coef_[0].round(3)))
    oof_corr = pd.DataFrame(stack.oof_, columns=stack.names_).corr().round(3)
    (OUT / "stacking_weights.txt").write_text(
        f"Meta-learner (logistic regression) coefficients on base-model probabilities:\n{coefs}\n"
        f"intercept: {stack.meta_.intercept_[0]:.3f}\n\n"
        f"Correlation of out-of-fold base-model probabilities:\n{oof_corr.to_string()}\n")
    print("\nStacking weights:", coefs)
    print("Selected features (full data):", [names[i] for i in sel.support_])

    # --- markdown summary -----------------------------------------------------
    md = ["# Phase 2 results (full dataset, 5x5 repeated stratified CV, seed 42)\n",
          f"{X.shape[0]} students, {X.shape[1]} features after preprocessing, at-risk rate {y.mean():.3f}. "
          f"Threshold 0.5 for F1/recall/precision. FS = top {K} features by scratch-RF importance, "
          "fit on each training fold.\n",
          "## Mean ± std over folds\n", summary.to_markdown(), "\n",
          "## Paired comparisons (Wilcoxon signed-rank over the same folds)\n",
          tests.round(4).to_markdown(index=False), "\n",
          f"## Top {K} features by scratch-RF importance (full data)\n",
          ", ".join(top), "\n",
          "## Stacking meta-learner\n", "```\n" + (OUT / "stacking_weights.txt").read_text() + "```\n"]
    (OUT / "phase2_summary.md").write_text("\n".join(md))

    plot(res, imp, names)
    print(f"\nWrote results to {OUT}/")


def plot(res, imp, names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures (pip install matplotlib)")
        return

    order = list(dict.fromkeys(res.model))
    g = res.groupby("model")[["f1", "auc"]]
    mean, std = g.mean().loc[order], g.std().loc[order]
    colors = ["#9aa0a6"] * 3 + ["#4c78a8"] * 2 + ["#f58518"] * 2 + ["#54a24b"] * 2

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, m, title in [(axes[0], "f1", "F1 (at-risk class)"), (axes[1], "auc", "ROC-AUC")]:
        ax.barh(range(len(order)), mean[m], xerr=std[m], color=colors, capsize=3)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.set_xlim(0, 0.85)
        for i, v in enumerate(mean[m]):
            ax.text(v + 0.01, i + 0.3, f"{v:.3f}", fontsize=8)
    axes[0].set_yticks(range(len(order)), order)
    fig.suptitle("Phase 2 on full dataset: mean ± std over 25 CV folds\n"
                 "grey = Phase 1, blue = + feature selection, orange = neural net, green = stacking")
    fig.tight_layout()
    fig.savefig(OUT / "phase2_metrics.png", dpi=150)

    idx = np.argsort(imp)[::-1][:25]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(range(len(idx)), imp[idx], color=["#4c78a8" if r < K else "#c7c7c7" for r in range(len(idx))])
    ax.set_yticks(range(len(idx)), [names[i] for i in idx])
    ax.invert_yaxis()
    ax.set_xlabel("Mean decrease in Gini impurity (scratch RandomForest, normalised)")
    ax.set_title(f"Top 25 features; blue = the {K} kept by feature selection")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=150)


if __name__ == "__main__":
    main()
