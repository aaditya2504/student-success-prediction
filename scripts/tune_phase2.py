"""
Hyperparameter search on tuning folds (seed 7), kept separate from the
reported folds in run_phase2.py.

Settled on: MLP hidden=(32, 16), l2=0.03, dropout=0.3; forest-importance
selection with k=16; one selector shared by all stacked models.
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from student_project.phase2 import (FeatureSelector, GBModel, MLPClassifier, RFModel, Selected,
                                    StackingClassifier, evaluate, load_full)

SEED = 7
X, y = load_full()
X = X.to_numpy()


def report(fac, title):
    r = evaluate(fac, X, y, n_splits=5, n_repeats=2, random_state=SEED, verbose=False)
    s = r.groupby("model", sort=False)[["f1", "auc"]].mean().round(3)
    print(f"\n== {title} ==\n{s.to_string()}")


mlp_grid = {f"hidden={h} l2={l} dropout={d}":
            (lambda h, l, d: lambda s: MLPClassifier(hidden=h, l2=l, dropout=d, random_state=s))(h, l, d)
            for h, l, d in itertools.product([(16,), (32, 16), (64, 32)], [1e-3, 1e-2, 3e-2, 1e-1], [0.0, 0.3])}
report(mlp_grid, "MLP grid")

base = {"GB": lambda s: GBModel(s), "RF": lambda s: RFModel(s), "MLP": lambda s: MLPClassifier(random_state=s)}
fs_grid = {}
for n, mk in base.items():
    fs_grid[f"{n} all features"] = mk
    for meth, k in itertools.product(["mi", "forest"], [8, 12, 16, 20, 25]):
        fs_grid[f"{n} {meth} k={k}"] = (lambda mk, meth, k: lambda s: Selected(FeatureSelector(k, meth, s), mk(s)))(mk, meth, k)
report(fs_grid, "Feature selection")

fs = lambda mk: (lambda s: Selected(FeatureSelector(16, "forest", s), mk(s)))
report({
    "Stack, selector per base model": lambda s: StackingClassifier({n: fs(m) for n, m in base.items()}, random_state=s),
    "Stack, one shared selector": fs(lambda s: StackingClassifier(base, random_state=s)),
}, "Stacking variants")
