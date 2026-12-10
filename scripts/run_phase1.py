"""Phase 1 evaluation: Gradient Boosting vs from-scratch Random Forest.

Usage:  python scripts/run_phase1.py [--full]
Reports F1 and ROC-AUC on a stratified 70/30 validation split (seed 42),
plus mean and std over 10 random splits for a more reliable comparison.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "datasets" / ("student-mat.csv" if "--full" in sys.argv else "student-mat-mini.csv")
df = preprocess_data(load_data(path))
X, y = df.drop(columns="at_risk"), df["at_risk"]
print(f"Dataset: {path.name}  rows={len(df)}  features={X.shape[1]}  at-risk rate={y.mean():.3f}\n")

results = {"Dummy (majority)": [], "Gradient Boosting": [], "Random Forest (scratch)": []}
for seed in range(10):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    gb = train_gb_pipeline(Xtr, ytr, random_state=seed)
    rf = RandomForest(n_estimators=100, max_depth=6, random_state=seed).fit(Xtr.values, ytr.values)
    for name, pred, proba in [
        ("Dummy (majority)", dummy.predict(Xte), dummy.predict_proba(Xte)[:, 1]),
        ("Gradient Boosting", gb.predict(Xte), gb.predict_proba(Xte)[:, 1]),
        ("Random Forest (scratch)", rf.predict(Xte.values), rf.predict_proba(Xte.values)[:, 1]),
    ]:
        results[name].append((f1_score(yte, pred, zero_division=0), roc_auc_score(yte, proba)))

print(f"{'Model':26s}{'F1 mean±std':>16s}{'AUC mean±std':>16s}")
for name, r in results.items():
    r = np.array(r)
    print(f"{name:26s}{r[:,0].mean():>9.3f}±{r[:,0].std():.3f}{r[:,1].mean():>9.3f}±{r[:,1].std():.3f}")
