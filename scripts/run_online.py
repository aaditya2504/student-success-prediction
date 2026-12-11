"""
Online learning experiment on the full dataset (20 seeds, 0-19).

Each seed holds out 20% of students as a fixed test set; the rest arrive in
a random order, 60 first and then batches of 32. The main setting uses the
16 features chosen by the Phase 1 scratch random forest on the first 60
students; the all-feature run is kept as an ablation. Settings were picked
in tune_online.py on seeds 100-109.

    python scripts/run_online.py      # about 10 minutes

Writes results/online_runs.csv, online_summary.md and online_learning_curve.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from student_project.phase2 import load_full, stream_evaluate

SEEDS = range(20)
SETTINGS = {"top 16 (scratch-RF selection)": 16, "all 43": None}
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
ORDER = ["static", "online", "replay", "retrain"]
LABELS = {"static": "Static (base data only)", "online": "Online updates",
          "replay": "Online + replay buffer", "retrain": "Full retrain each batch"}


def paired(final, a, b, metric, label_a=None, label_b=None):
    from scipy.stats import wilcoxon
    A = final[final.strategy == a].sort_values("seed")[metric].to_numpy()
    B = final[final.strategy == b].sort_values("seed")[metric].to_numpy()
    d = B - A
    return dict(baseline=label_a or LABELS[a], model=label_b or LABELS[b], metric=metric,
                mean_diff=round(d.mean(), 4), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                seeds=len(d), p_value=round(wilcoxon(B, A).pvalue, 4) if np.any(d != 0) else 1.0)


def summarize(runs):
    last = runs.step.max()
    final = runs[runs.step == last]
    stream = runs[runs.step > 0]
    retrain_cost = final[final.strategy == "retrain"].cost.mean()
    fmt = lambda s: f"{s.mean():.3f} ± {s.std():.3f}"
    summary = pd.DataFrame({
        "final AUC": final.groupby("strategy").auc.agg(fmt),
        "final F1": final.groupby("strategy").f1.agg(fmt),
        "mean AUC over stream": stream.groupby("strategy").auc.mean().round(3),
        "training cost vs retrain": (final.groupby("strategy").cost.mean() / retrain_cost).round(3),
    }).loc[ORDER].rename(index=LABELS)
    tests = pd.DataFrame([paired(final, a, b, m) for a, b in
                          [("static", "online"), ("static", "replay"), ("online", "replay"), ("retrain", "replay")]
                          for m in ("auc", "f1")])
    curve = runs.groupby(["seen", "strategy"]).auc.mean().unstack()[ORDER].round(3).rename(columns=LABELS)
    return summary, tests, curve


def main():
    X, y = load_full()
    runs = pd.concat([stream_evaluate(X, y, seed, select_k=k).assign(features=name)
                      for name, k in SETTINGS.items() for seed in SEEDS], ignore_index=True)
    runs.to_csv(OUT / "online_runs.csv", index=False)

    last = runs.step.max()
    final = runs[runs.step == last]
    names = list(SETTINGS)
    cross = []
    for strategy in ("static", "replay", "retrain"):
        f = final[final.strategy == strategy]
        for metric in ("auc", "f1"):
            pair = pd.concat([f[f.features == names[1]].assign(strategy="a"),
                              f[f.features == names[0]].assign(strategy="b")])
            cross.append(paired(pair, "a", "b", metric, f"{LABELS[strategy]}, {names[1]}",
                                f"{LABELS[strategy]}, {names[0]}"))
    cross = pd.DataFrame(cross)

    md = [f"# Online learning results (full dataset, {len(SEEDS)} seeds)\n",
          f"Fixed 20% test set per seed ({int(round(0.2 * len(y)))} students). The other students arrive "
          "60 first, then in batches of 32. Online updates: 20 epochs per batch; replay buffer of 128 students. "
          "With feature selection, the scratch-forest selector is fit on the first 60 students only; the full "
          "retrain refits it on everyone seen. Training cost counts the network's sample-gradient evaluations "
          "on the rows it actually trains on (selector fitting not counted); the full-retrain total is 1.0.\n"]
    for name in names:
        summary, tests, curve = summarize(runs[runs.features == name])
        print(f"== Features: {name}\n{summary.to_string()}\n\n{tests.to_string(index=False)}\n\n{curve.to_string()}\n")
        md += [f"## Features: {name}\n", "### After all students have arrived\n", summary.to_markdown(), "\n",
               "### Paired comparisons on the final model (Wilcoxon signed-rank over seeds)\n",
               tests.to_markdown(index=False), "\n", "### Mean test AUC as students arrive\n",
               curve.to_markdown(), "\n"]
    print(f"== Feature selection vs all features (final model)\n{cross.to_string(index=False)}")
    md += ["## Feature selection vs all features (final model, paired over seeds)\n",
           cross.to_markdown(index=False), "\n"]
    (OUT / "online_summary.md").write_text("\n".join(md))
    plot(runs, names)
    print(f"\nWrote results to {OUT}/")


def plot(runs, names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figure")
        return
    colors = {"static": "#9aa0a6", "online": "#f58518", "replay": "#54a24b", "retrain": "#4c78a8"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, name in zip(axes, names):
        g = runs[runs.features == name].groupby(["strategy", "seen"]).auc
        mean, sem = g.mean(), g.sem()
        for s in ORDER:
            m, e = mean.loc[s], sem.loc[s]
            ax.plot(m.index, m.values, marker="o", ms=4, color=colors[s], label=LABELS[s],
                    ls="--" if s == "retrain" else "-")
            ax.fill_between(m.index, m - e, m + e, color=colors[s], alpha=0.15)
        ax.set_title(f"Features: {name}")
        ax.set_xlabel("Students seen so far")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test ROC-AUC (mean ± s.e. over 20 seeds)")
    axes[0].legend(loc="lower right")
    fig.suptitle("Learning as new students arrive")
    fig.tight_layout()
    fig.savefig(OUT / "online_learning_curve.png", dpi=150)


if __name__ == "__main__":
    main()
