"""
Pick the online-learning settings (epochs per batch, replay buffer size) on
tuning seeds 100-109, kept separate from the reported seeds in run_online.py.

Settled on: 20 epochs per batch, replay buffer of 128 students (256 was barely
better for twice the replay cost).
"""
import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from student_project.phase2 import load_full, stream_evaluate

X, y = load_full()
rows = []
for epochs, replay in itertools.product([5, 10, 20], [64, 128, 256]):
    for seed in range(100, 110):
        r = stream_evaluate(X, y, seed, epochs=epochs, replay=replay)
        r = r[r.strategy.isin(["online", "replay"]) & (r.step > 0)]
        for name, g in r.groupby("strategy"):
            rows.append(dict(epochs=epochs, replay=replay, strategy=name,
                             mean_auc=g.auc.mean(), final_auc=g[g.step == g.step.max()].auc.iloc[0]))
res = pd.DataFrame(rows).groupby(["strategy", "epochs", "replay"])[["mean_auc", "final_auc"]].mean().round(3)
print(res.to_string())
