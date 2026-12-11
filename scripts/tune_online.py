"""
Pick the online-learning settings (epochs per batch, replay buffer size) on
tuning seeds 100-109, kept separate from the reported seeds in run_online.py.
Both feature sets are searched: the 16 columns chosen by the scratch forest
on the base students, and all 43.

Settled on: 20 epochs per batch and a replay buffer of 128 students for both;
256 was at most marginally better for twice the replay cost.
"""
import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from student_project.phase2 import load_full, stream_evaluate

X, y = load_full()
rows = []
for select_k, epochs, replay in itertools.product([16, None], [5, 10, 20], [64, 128, 256]):
    for seed in range(100, 110):
        r = stream_evaluate(X, y, seed, epochs=epochs, replay=replay, select_k=select_k, include_retrain=False)
        r = r[r.strategy.isin(["online", "replay"]) & (r.step > 0)]
        for name, g in r.groupby("strategy"):
            rows.append(dict(features="all 43" if select_k is None else f"top {select_k}",
                             epochs=epochs, replay=replay, strategy=name, mean_auc=g.auc.mean(),
                             final_auc=g[g.step == g.step.max()].auc.iloc[0]))
res = pd.DataFrame(rows).groupby(["features", "strategy", "epochs", "replay"])[["mean_auc", "final_auc"]].mean().round(3)
print(res.to_string())
